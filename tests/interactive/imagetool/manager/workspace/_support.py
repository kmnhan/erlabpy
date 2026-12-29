import contextlib
import gzip
import json
import pathlib
import typing
from collections.abc import Iterator, Mapping

import h5py
import hdf5plugin
import numpy as np
import pydantic
import xarray as xr

import erlab
import erlab.interactive.imagetool.manager._workspace._arrays as workspace_arrays
import erlab.interactive.imagetool.manager._workspace._format as workspace_format
import erlab.interactive.imagetool.manager._workspace._storage as workspace_storage
import erlab.interactive.imagetool.manager._workspace._store as workspace_store
from erlab._provenance._model import (
    FileLoadSource,
    FileReplayCall,
    ScriptInput,
    file_load,
)
from erlab.interactive import _persistence_constants

_IMAGE_ATTRS = {"itool_state": "{}", "itool_name": "", "itool_title": "Scan"}


def image_manifest_entry(object_id: str, *, uid: str, path: str) -> dict:
    return {
        "uid": uid,
        "kind": "imagetool",
        "path": path,
        "payload_object_id": object_id,
        "payload_path": workspace_store.WorkspaceStore.object_path(object_id),
        "payload_attrs": workspace_format._workspace_manifest_attrs(_IMAGE_ATTRS),
    }


def write_image(group: h5py.Group, data=((0.0,),), **kwargs) -> h5py.Dataset:
    """Create an unencoded ImageTool array with local netCDF dimensions."""
    group.attrs.update(_IMAGE_ATTRS)
    array = group.create_dataset(
        _persistence_constants.ITOOL_DATA_NAME, data=data, **kwargs
    )
    array.attrs["_Netcdf4Coordinates"] = np.arange(array.ndim, dtype=np.int32)
    for axis, size in enumerate(array.shape):
        name = f"dim_{axis}"
        scale = group.create_dataset(name, shape=(size,), dtype=float)
        scale.make_scale(name)
        scale.attrs["_Netcdf4Dimid"] = np.int32(axis)
        array.dims[axis].attach_scale(scale)
    return array


def _linear_edge(x, c0=0.01, c1=0.03):
    """Use an importable custom model for saved fits in private workers."""
    return c0 + c1 * x


def _released_workspace(tmp_path: pathlib.Path, name: str) -> pathlib.Path:
    """Unpack a private copy of a workspace from a released writer."""
    archive = pathlib.Path(__file__).with_name("released") / f"{name}.itws.gz"
    workspace = tmp_path / f"{name}.itws"
    workspace.write_bytes(gzip.decompress(archive.read_bytes()))
    return workspace


def assert_numpy_backed(data: xr.DataArray) -> None:
    """Check storage without forcing a lazy array to load."""
    assert isinstance(data.variable._data, (np.ndarray, np.generic))


def add_source_childtool(
    manager: typing.Any,
    tool: erlab.interactive.utils.ToolWindow,
    source: int | str,
    **kwargs: typing.Any,
) -> str:
    """Register a test ToolWindow that consumes durable displayed ImageTool data."""
    tool.set_script_inputs(
        (ScriptInput(name="data", data_role="displayed"),),
        primary_input="data",
    )
    return manager.add_childtool(
        tool,
        script_inputs={"data": source},
        **kwargs,
    )


class _AddedTimeChildState(pydantic.BaseModel):
    value: int = 0


class _AddedTimeChildTool(erlab.interactive.utils.ToolWindow[_AddedTimeChildState]):
    StateModel = _AddedTimeChildState
    tool_name = "added-time-child"

    def __init__(self, data: xr.DataArray) -> None:
        super().__init__()
        self._data = data
        self._last_inputs: dict[str, xr.DataArray] = {}
        self._status = _AddedTimeChildState()

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    @property
    def tool_status(self) -> _AddedTimeChildState:
        return self._status

    @tool_status.setter
    def tool_status(self, status: _AddedTimeChildState) -> None:
        self._status = status

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        primary = self.primary_input or "data"
        self._last_inputs = dict(inputs)
        self._data = inputs[primary]

    def _persistence_data_items(self) -> Mapping[str, xr.DataArray]:
        primary = self.primary_input or "data"
        items = {_persistence_constants.SAVED_TOOL_DATA_NAME: self._data}
        items.update(
            (name, value)
            for name, value in self._last_inputs.items()
            if name != primary
        )
        return items


class _WorkspaceSweepToolState(pydantic.BaseModel):
    value: int = 0
    mode: str = "idle"
    weights: list[float] = pydantic.Field(default_factory=list)
    options: dict[str, typing.Any] = pydantic.Field(default_factory=dict)


class _WorkspaceSweepChildTool(
    erlab.interactive.utils.ToolWindow[_WorkspaceSweepToolState]
):
    StateModel = _WorkspaceSweepToolState
    tool_name = "workspace-sweep-child"
    IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
        "workspace-sweep.primary": erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_primary_output_data",
        )
    }

    def __init__(
        self,
        data: xr.DataArray,
        *,
        extra_data: xr.DataArray | None = None,
    ) -> None:
        super().__init__()
        self._data = data
        self._extra_data = (
            extra_data
            if extra_data is not None
            else data.copy(deep=True).rename("extra")
        )
        self._status = _WorkspaceSweepToolState()

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    @property
    def extra_data(self) -> xr.DataArray:
        return self._extra_data

    @property
    def tool_status(self) -> _WorkspaceSweepToolState:
        return self._status

    @tool_status.setter
    def tool_status(self, status: _WorkspaceSweepToolState) -> None:
        self._status = status

    def _primary_output_data(self) -> xr.DataArray:
        return self._data

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        primary = self.primary_input or "data"
        self._data = inputs[primary]

    def _persistence_data_items(self) -> Mapping[str, xr.DataArray]:
        return {
            _persistence_constants.SAVED_TOOL_DATA_NAME: self._data,
            "auxiliary": self._extra_data,
        }

    def _restore_persistence_data_items(
        self, data_items: Mapping[str, xr.DataArray], ds: xr.Dataset
    ) -> None:
        del ds
        self._data = data_items[_persistence_constants.SAVED_TOOL_DATA_NAME].rename(
            self._data.name
        )
        self._extra_data = data_items["auxiliary"]


class _WorkspaceSweepFigureTool(_WorkspaceSweepChildTool):
    manager_collection = "figures"
    tool_name = "workspace-sweep-figure"


class _WorkspaceManagerReferenceFigureTool(_WorkspaceSweepFigureTool):
    tool_name = "workspace-manager-reference-figure"

    def __init__(self, data: xr.DataArray, *, reference_uid: str | None = None) -> None:
        super().__init__(data)
        self._reference_uid = reference_uid

    def _tool_data_reference_payload(
        self, variable_name: str, data: xr.DataArray
    ) -> dict[str, typing.Any] | None:
        del data
        if (
            not self._save_tool_data_references
            or variable_name != _persistence_constants.SAVED_TOOL_DATA_NAME
            or self._reference_uid is None
        ):
            return None
        allowed_uids = self._save_tool_data_reference_node_uids
        if allowed_uids is not None and self._reference_uid not in allowed_uids:
            return None
        return {"kind": "manager_node", "node_uid": self._reference_uid}


def _workspace_test_file_spec(path: pathlib.Path):
    return file_load(
        start_label="Load source",
        seed_code=f"derived = xr.load_dataarray({str(path)!r})",
        file_load_source=FileLoadSource(
            path=str(path),
            loader_label="xarray.load_dataarray",
            loader_text="xarray.load_dataarray",
            kwargs_text="",
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                selected_index=0,
            ),
        ),
    )


def _open_external_hdf5_imagetool_data(
    fname: pathlib.Path, *, chunks: str | None = None
) -> xr.DataArray:
    open_kwargs: dict[str, typing.Any] = {
        "engine": "h5netcdf",
        "phony_dims": "sort",
    }
    if chunks is not None:
        open_kwargs["chunks"] = chunks
    try:
        schema_version, _ = workspace_arrays._read_workspace_metadata(fname)
    except ValueError:
        schema_version = None
    if schema_version == workspace_format._current_workspace_schema_version():
        ds = xr.open_dataset(
            fname,
            group=_current_workspace_payload_path(fname),
            **open_kwargs,
        )
        data = ds[_persistence_constants.ITOOL_DATA_NAME]
        data.set_close(ds.close)
        return data
    tree = xr.open_datatree(fname, **open_kwargs)
    ds = typing.cast("xr.DataTree", tree["0/imagetool"]).to_dataset(inherit=False)
    data = ds[next(iter(ds.data_vars))]
    data.set_close(tree.close)
    return data


def _open_external_lazy_hdf5_imagetool_data(fname: pathlib.Path) -> xr.DataArray:
    return _open_external_hdf5_imagetool_data(fname, chunks="auto")


def _open_external_file_backed_hdf5_imagetool_data(
    fname: pathlib.Path,
) -> xr.DataArray:
    return _open_external_hdf5_imagetool_data(fname)


def _compute_first_value(darr: xr.DataArray) -> object:
    return darr.isel(dict.fromkeys(darr.dims, 0)).compute().item()


def _current_workspace_manifest(path: pathlib.Path) -> dict[str, typing.Any]:
    _, manifest = workspace_arrays._read_workspace_metadata(path)
    assert manifest is not None
    return manifest


def _current_workspace_manifest_entry(
    path: pathlib.Path, node_path: str = "0"
) -> dict[str, typing.Any]:
    for entry in workspace_format._iter_workspace_manifest_node_entries(
        _current_workspace_manifest(path)
    ):
        if entry.get("path") == node_path:
            return entry
    raise AssertionError(f"No saved payload for node path {node_path!r}")


def _current_workspace_payload_path(path: pathlib.Path, node_path: str = "0") -> str:
    payload_path = _current_workspace_manifest_entry(path, node_path).get(
        "payload_path"
    )
    assert isinstance(payload_path, str)
    return payload_path


def _assert_tool_results_stored_once(
    workspace: pathlib.Path,
    editor: str,
    *,
    previous: tuple[xr.DataArray, ...] = (),
    **results: xr.DataArray,
) -> None:
    """Check the editor payload and count each physical result array once."""
    path = _current_workspace_payload_path(workspace, f"0/childtools/{editor}")
    with h5py.File(workspace, "r") as saved:
        payload = saved[path]
        for name in results:
            assert name not in payload or payload[name].size == 0
    _assert_arrays_stored_once(workspace, *previous, *results.values())


def _assert_arrays_stored_once(workspace: pathlib.Path, *results: xr.DataArray) -> None:
    arrays = []

    def collect(_name, item):
        if isinstance(item, h5py.Dataset) and item.ndim >= 2:
            arrays.append(item[()])

    with h5py.File(workspace, "r") as saved:
        # visititems visits a dataset once even if several hard links point to it.
        saved.visititems(collect)
    for result in results:
        matches = sum(
            np.array_equal(values, result.values, equal_nan=True) for values in arrays
        )
        assert matches == 1


def _current_workspace_payload_attrs(
    path: pathlib.Path, node_path: str = "0"
) -> dict[typing.Any, typing.Any]:
    payload_attrs = _current_workspace_manifest_entry(path, node_path).get(
        "payload_attrs"
    )
    if payload_attrs is None:
        raise AssertionError(f"No saved payload attributes for node path {node_path!r}")
    return workspace_format._restore_workspace_manifest_attrs(payload_attrs)


def _legacy_tree_manifest(manager, version: int = 4) -> dict[str, typing.Any]:
    """Use the tree layout before the Manager wrote revision objects."""
    manifest, _, _ = manager._workspace_controller.saving._workspace_manifest()
    graph = manifest.pop("operation_graph")
    # The tool dataset embeds its accepted arrays, even if a current build
    # records them as checkpoints. No saved recipe may depend on the graph.
    assert not graph["recipes"]
    manifest["schema_version"] = version
    del manifest["provenance_revisions"]
    for entry in manifest["nodes"]:
        entry.pop("current_revision_id", None)
    return manifest


def _save_legacy_generation(
    manager, path: pathlib.Path, *, version: int = 7
) -> dict[str, typing.Any]:
    """Write a synthetic graph-free generation to exercise released import rules."""
    controller = manager._workspace_controller
    with contextlib.closing(
        controller.saving._workspace_save_snapshot(path)
    ) as snapshot:
        plan = snapshot.generation_plan
        manifest = plan.manifest
        graph = manifest.pop("operation_graph")
        assert not graph["recipes"]
        assert all(row["calculation"] is None for row in graph["revisions"].values())
        # Released writers stored live selections in the image attributes.
        for entry in workspace_format._iter_workspace_manifest_node_entries(manifest):
            node = manager._node_for_target(entry["uid"])
            if not node.is_imagetool or not node.has_source_binding:
                continue
            attrs = workspace_format._restore_workspace_manifest_attrs(
                entry["payload_attrs"]
            )
            if node.source_spec is not None:
                attrs[_persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR] = (
                    node.source_spec.model_dump_json()
                )
            if node.output_id is not None:
                attrs["manager_node_output_id"] = node.output_id
            attrs["manager_node_source_state"] = node.source_state
            attrs["manager_node_source_auto_update"] = node.source_auto_update
            entry["payload_attrs"] = workspace_format._workspace_manifest_attrs(attrs)
        manifest["schema_version"] = version
        for row in manifest["provenance_revisions"]:
            row.setdefault("provenance_spec", None)
            row.setdefault("primary_revision_id", None)
            row.pop("input_labels", None)
            row.pop("output_alias", None)
        with workspace_store.WorkspaceStore(path, create=True) as store:
            saved = workspace_storage._write_workspace_generation(
                store, plan, compression_mode=snapshot.compression_mode
            )
        controller._record_saved_workspace_code_trust(
            saved.manifest, trusted_lineage=snapshot.trusted_lineage
        )
        return saved.manifest


def _publish_workspace_manifest(
    path: pathlib.Path, manifest: Mapping[str, typing.Any]
) -> None:
    store = workspace_store.WorkspaceStore.active(path)
    owns_store = store is None
    if store is None:
        store = workspace_store.WorkspaceStore(path)
    try:
        store.publish(manifest)
    finally:
        if owns_store:
            store.close()


@contextlib.contextmanager
def _edit_current_workspace_payload_attrs(
    path: pathlib.Path, node_path: str = "0"
) -> Iterator[dict[typing.Any, typing.Any]]:
    manifest = _current_workspace_manifest(path)
    entry = next(
        (
            entry
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                manifest
            )
            if entry.get("path") == node_path
        ),
        None,
    )
    if entry is None:
        raise AssertionError(f"No saved payload for node path {node_path!r}")
    attrs = workspace_format._restore_workspace_manifest_attrs(
        entry.get("payload_attrs", {})
    )
    yield attrs
    entry["payload_attrs"] = workspace_format._workspace_manifest_attrs(attrs)
    _publish_workspace_manifest(path, manifest)


def _hdf5_filter_ids(dataset) -> list[int]:
    create_plist = dataset.id.get_create_plist()
    return [create_plist.get_filter(i)[0] for i in range(create_plist.get_nfilters())]


def _hdf5_blosc2_level_codec(dataset) -> tuple[int, int] | None:
    create_plist = dataset.id.get_create_plist()
    for index in range(create_plist.get_nfilters()):
        filter_id, _flags, cd_values, _name = create_plist.get_filter(index)
        if filter_id == hdf5plugin.Blosc2.filter_id:
            return cd_values[4], cd_values[6]
    return None


def _transaction_test_root_attrs(delta_save_count: int = 0) -> dict[str, object]:
    manifest: dict[str, object] = {
        "schema_version": 4,
        "root_order": [0],
        "nodes": [],
    }
    if delta_save_count > 0:
        manifest["transaction_protocol"] = "recoverable-delta-v1"
        manifest["delta_save_count"] = delta_save_count
    return {
        "imagetool_workspace_schema_version": 4,
        _persistence_constants.WORKSPACE_MANIFEST_ATTR: json.dumps(manifest),
    }


def _transaction_test_dataset(value: float, *, title: str) -> xr.Dataset:
    ds = xr.Dataset({"data": ("x", np.array([value], dtype=np.float64))})
    ds.attrs["itool_title"] = title
    return ds


def _write_transaction_test_workspace(fname: pathlib.Path, value: float = 1.0) -> None:
    workspace_arrays._write_workspace_dataset_group_to_file(
        fname,
        "0/imagetool",
        _transaction_test_dataset(value, title="old"),
    )
    with h5py.File(fname, "a") as h5_file:
        h5_file.attrs.update(_transaction_test_root_attrs())


def _assert_no_workspace_internal_groups(fname: pathlib.Path) -> None:
    with h5py.File(fname, "r") as h5_file:
        generation_groups = {
            _persistence_constants.WORKSPACE_OBJECTS_GROUP,
            _persistence_constants.WORKSPACE_STAGING_GROUP,
            _persistence_constants.WORKSPACE_GENERATIONS_GROUP,
        }
        assert not any(
            workspace_format._is_workspace_internal_group_name(name)
            and name not in generation_groups
            for name in h5_file
        )
        if _persistence_constants.WORKSPACE_STAGING_GROUP in h5_file:
            assert len(h5_file[_persistence_constants.WORKSPACE_STAGING_GROUP]) == 0


def _rich_workspace_attr_value() -> dict[str, typing.Any]:
    return {
        "X Motor": "EPU Gap",
        "Start": np.float64(20.0),
        "Bidirect": False,
        "raw": b"\xff",
        "points": np.array([1, 2, 3], dtype=np.int16),
        "window": (None, complex(1.0, -2.0)),
    }


def _assert_rich_workspace_attr(value: typing.Any) -> None:
    assert isinstance(value, dict)
    assert value["X Motor"] == "EPU Gap"
    assert value["Start"] == np.float64(20.0)
    assert value["Bidirect"] is False
    assert value["raw"] == b"\xff"
    np.testing.assert_array_equal(value["points"], np.array([1, 2, 3], dtype=np.int16))
    assert value["window"] == (None, complex(1.0, -2.0))


def _wait_for_workspace_cleanup(qtbot, controller) -> None:
    qtbot.wait_until(
        lambda: (
            controller._workspace_gc_worker is None
            and not controller._workspace_gc_requested
        ),
        timeout=5000,
    )


def _request_workspace_save_and_wait(
    qtbot,
    manager: erlab.interactive.imagetool.manager.ImageToolManager,
    *,
    native: bool = True,
) -> bool:
    results: list[bool] = []
    requested = manager._workspace_controller.save(
        native=native,
        on_finished=results.append,
    )
    if not requested:
        return bool(results and results[-1])
    qtbot.wait_until(lambda: bool(results), timeout=10000)
    return results[-1]


def _request_workspace_save_as_and_wait(
    qtbot,
    manager: erlab.interactive.imagetool.manager.ImageToolManager,
    *,
    native: bool = True,
) -> bool:
    results: list[bool] = []
    requested = manager._workspace_controller.save_as(
        native=native,
        on_finished=results.append,
    )
    if not requested:
        return bool(results and results[-1])
    qtbot.wait_until(lambda: bool(results), timeout=10000)
    return results[-1]
