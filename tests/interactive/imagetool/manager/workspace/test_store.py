from __future__ import annotations

import errno
import gc
import hashlib
import json
import os
import shutil
import threading
import typing
import uuid

import dask
import dask.array as da
import h5py
import numpy as np
import pytest
import xarray as xr

from erlab._provenance import Follow, ProvenanceGraph, Recipe
from erlab._provenance._checkpoint import protected_data
from erlab._provenance._document import GraphDocument
from erlab._provenance._execution import replay_script_provenance
from erlab._provenance._model import (
    ReplayStep,
    ScriptInput,
    full_data,
    parse_script_inputs,
    public_data,
    script,
    selection,
)
from erlab._provenance._operations import (
    AssignAttrsOperation,
    AssignScalarCoordOperation,
    IselOperation,
    ScriptCodeOperation,
    ShiftFromInputOperation,
    ThinOperation,
)
from erlab._provenance._revisions import (
    _InputLabel,
    _ProvenanceRevision,
    _ProvenanceRevisionStore,
    _RevisionCheckpoint,
    _RevisionCheckpointSource,
)
from erlab.interactive import _persistence_constants
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.dialogs import InterpolationDialog
from erlab.interactive.imagetool.manager._workspace import _arrays as workspace_arrays
from erlab.interactive.imagetool.manager._workspace import _format as workspace_format
from erlab.interactive.imagetool.manager._workspace import (
    _revisions as workspace_revisions,
)
from erlab.interactive.imagetool.manager._workspace import _storage as workspace_storage
from erlab.interactive.imagetool.manager._workspace import _store as workspace_store
from erlab.interactive.imagetool.manager._workspace._trust import (
    workspace_code_trust_manifest,
)
from erlab.utils import _netcdf
from tests.interactive.imagetool.manager.workspace._support import (
    image_manifest_entry,
    write_image,
)

if typing.TYPE_CHECKING:
    import pathlib


_IMAGE = _persistence_constants.ITOOL_DATA_NAME


def _add_image(file, object_id):
    write_image(
        file.create_group(workspace_store.WorkspaceStore.object_path(object_id))
    )


def _manifest(*object_ids: str) -> dict[str, object]:
    return {
        "schema_version": _persistence_constants.WORKSPACE_SCHEMA_VERSION,
        "operation_graph": GraphDocument.capture(ProvenanceGraph()).model_dump(
            mode="json"
        ),
        "nodes": [
            image_manifest_entry(object_id, uid=f"node-{index}", path=str(index))
            for index, object_id in enumerate(object_ids)
        ],
        "root_order": list(range(len(object_ids))),
    }


def test_provenance_revision_checkpoints_isolate_data_and_nested_inputs() -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray(np.arange(4.0), dims="x", attrs={"nested": {"value": 1}})
    first = registry.add(data, full_data())
    second = registry.add(data + 10, full_data())
    nested = script(
        ScriptCodeOperation(label="Nested", code="derived = other + 1"),
        start_label="Nested inputs",
        script_inputs=(ScriptInput(name="other", revision_id=second),),
    )
    spec = script(
        ScriptCodeOperation(label="Outer", code="derived = inner + 1"),
        start_label="Outer inputs",
        script_inputs=(
            ScriptInput(name="inner", provenance_spec=nested.model_dump(mode="json")),
        ),
    )
    third = registry.add(data + 20, spec, primary_revision_id=first)
    orphan = registry.add(data + 99)
    data.values[:] = -1
    data.attrs["nested"]["value"] = 2
    resolved = registry.resolve_data(first)
    np.testing.assert_array_equal(resolved.values, np.arange(4.0))
    assert resolved.attrs["nested"]["value"] == 1
    resolved.values[:] = -2
    np.testing.assert_array_equal(registry.resolve_data(first), np.arange(4.0))
    assert {record.revision_id for record in registry.reachable([third])} == {
        first,
        second,
        third,
    }
    assert orphan not in {record.revision_id for record in registry.reachable([third])}
    registry.discard_unreachable([third])
    assert orphan not in registry
    assert registry.get("missing") is None
    assert registry.has_data(first)
    with pytest.raises(ValueError, match="already exists"):
        registry.add(data, revision_id=first)
    rollback = registry.copy()
    registry.discard_unreachable(())
    assert rollback.get(first).checkpoint.source is None
    restored = rollback.resolve_data(first)
    np.testing.assert_array_equal(restored.values, np.arange(4.0))
    assert restored.attrs["nested"]["value"] == 1


def test_checkpoint_reuse_checks_input_identity_and_exact_values():
    store = _ProvenanceRevisionStore()
    data = xr.DataArray([0.0, 1.0], coords={"x": [0, 1]}, name="signal")
    producer = full_data()
    key = store.add(data, producer)

    def reused(other, spec=producer, *, previous=key):
        return (
            store.capture_rebuilt_input(
                store.stage(),
                other,
                ScriptInput(name="data", provenance_spec=spec),
                previous,
            )
            == previous
        )

    assert reused(data.copy())
    assert not reused(data.astype("float32"))
    assert not reused(data.copy(data=[-0.0, 1.0]))
    assert not reused(data.rename("other"))
    assert not reused(data.assign_coords(x=[0, 2]))
    assert not reused(data.assign_attrs(units="counts"))
    positions = np.array([2.0, 3.0])
    measured = data.assign_attrs(scan={"motors": [("x", positions)]})
    recorded = store.add(measured, producer)
    assert reused(measured.copy(), previous=recorded)
    positions[0] += 1
    assert not reused(measured, previous=recorded)
    assert not reused(data, public_data())
    assert not reused(data, previous=store.add(data.chunk({"x": 1}), producer))
    offset = data.assign_coords(offset=("x", [3.0, 4.0]))
    lazy_offset = offset.assign_coords(offset=offset.offset.chunk({"x": 1}))
    assert not reused(lazy_offset, previous=store.add(offset, producer))
    store.use_graph_history(key)
    assert not reused(data)


@pytest.mark.parametrize(("offset", "chunk"), [(0, 2), (1, 2), (0, 4)])
def test_replayed_lazy_input_reads_once_and_keeps_chunks(offset, chunk):
    reads = []

    @dask.delayed
    def load():
        reads.append(None)
        return np.arange(4.0) + offset

    original = xr.DataArray(np.arange(4.0), dims="x").chunk({"x": 2})
    current = original.copy(data=da.from_delayed(load(), (4,), float).rechunk(chunk))
    store = _ProvenanceRevisionStore()
    staged = store.stage()
    source = full_data()
    previous = store.add(original, source)
    key = store.capture_rebuilt_input(
        staged, current, ScriptInput(name="data", provenance_spec=source), previous
    )
    changed = offset != 0 or chunk != 2
    assert (key != previous) == changed
    assert staged.revision_ids == ({key} if changed else set())
    store.merge(staged)
    captured = store.resolve_data(key)
    assert captured.chunks == current.chunks
    np.testing.assert_array_equal(captured.values, np.arange(4.0) + offset)
    assert reads == [None]


@pytest.mark.parametrize("file_backed", [False, True])
def test_metadata_revision_shares_protected_values(file_backed) -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray(
        np.arange(24.0).reshape(2, 3, 4),
        dims=("x", "y", "z"),
        coords={"x": [1, 2], "offset": ("y", [1.0, 2.0, 3.0]), "temperature": 10.0},
        attrs={"nested": {"value": 1}},
    )
    data.x.attrs["nested"] = {"value": 2}
    data.encoding["nested"] = {"value": 3}
    original = data.copy(deep=True)
    source_revision = (
        registry.add(
            source=_RevisionCheckpointSource(
                "saved.itws", "checkpoint", lambda *_args: data
            )
        )
        if file_backed
        else registry.add(data)
    )
    operations = (
        AssignAttrsOperation(attrs={"sample": "test"}),
        AssignScalarCoordOperation(coord_name="temperature", value=20.0),
    )
    expected = data.assign_attrs(sample="test").assign_coords(temperature=20.0)
    expected = expected.transpose("z", "x", "y").copy(deep=True)
    revision = registry.add_metadata_edit(
        source_revision,
        expected,
        operations,
        full_data(*operations),
        source_owner_uid="test",
    )
    source_checkpoint = registry._data[source_revision]
    checkpoint = registry._data[revision]
    xr.testing.assert_identical(checkpoint, expected)
    assert np.shares_memory(checkpoint.data, source_checkpoint.data)
    assert np.shares_memory(checkpoint.offset.data, source_checkpoint.offset.data)
    assert not np.shares_memory(checkpoint.data, data.data)
    checkpoint.attrs["nested"]["value"] = 4
    checkpoint.x.attrs["nested"]["value"] = 5
    checkpoint.encoding["nested"]["value"] = 6
    xr.testing.assert_identical(source_checkpoint, original)
    assert source_checkpoint.x.attrs["nested"]["value"] == 2
    assert source_checkpoint.encoding["nested"]["value"] == 3
    resolved = registry.resolve_data(revision)
    resolved.values[...] = -1.0
    data.values[...] = -2.0
    np.testing.assert_array_equal(checkpoint.values, expected.values)


@pytest.mark.parametrize("invalid", ["empty", "value_operation", "shape", "dtype"])
def test_metadata_revision_rejects_invalid_checkpoint(invalid) -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    source_revision = registry.add(data)
    operations = (AssignAttrsOperation(attrs={"sample": "test"}),)
    if invalid == "empty":
        operations = ()
    elif invalid == "value_operation":
        operations = (IselOperation(),)
    elif invalid == "shape":
        data = data.isel(x=slice(1))
    else:
        data = data.astype(np.float32)
    with pytest.raises(ValueError, match="Metadata"):
        registry.add_metadata_edit(
            source_revision, data, operations, full_data(), source_owner_uid="test"
        )
    assert registry.revision_ids == {source_revision}


def test_revision_save_snapshot_borrows_values_and_isolates_metadata(monkeypatch):
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [1, 2], "offset": ("y", [3.0, 4.0, 5.0])},
        attrs={"nested": {"value": 1}},
    )
    data.offset.attrs["nested"] = {"value": 2}
    data.encoding["nested"] = {"value": 3}
    data.offset.encoding["nested"] = {"value": 4}
    revision_id = registry.add(data)

    def _no_mutable_copy(_revision_id):
        raise AssertionError("Saving must borrow the immutable checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(registry, "resolve_data", _no_mutable_copy)
        (write,) = workspace_revisions.revision_object_writes(
            registry, registry.reachable((revision_id,))
        )
    serialized = write.dataset[_persistence_constants.ITOOL_DATA_NAME]
    saved = registry._checkpoint_data_for_save(revision_id)
    captured = registry._data[revision_id]
    assert np.shares_memory(serialized.data, captured.data)
    assert np.shares_memory(serialized.offset.data, captured.offset.data)
    assert np.shares_memory(saved.data, captured.data)
    assert np.shares_memory(saved.offset.data, captured.offset.data)
    assert not np.shares_memory(saved.data, data.data)
    saved.attrs["nested"]["value"] = 10
    saved.offset.attrs["nested"]["value"] = 20
    saved.encoding["nested"]["value"] = 30
    saved.offset.encoding["nested"]["value"] = 40
    assert captured.attrs["nested"]["value"] == 1
    assert captured.offset.attrs["nested"]["value"] == 2
    assert captured.encoding["nested"]["value"] == 3
    assert captured.offset.encoding["nested"]["value"] == 4

    resolved = registry.resolve_data(revision_id)
    resolved.values[:] = -1
    resolved.offset.values[:] = -2
    data.values[:] = -3
    np.testing.assert_array_equal(saved.values, np.arange(6.0).reshape(2, 3))
    np.testing.assert_array_equal(saved.offset.values, [3.0, 4.0, 5.0])


@pytest.mark.parametrize("lazy", [False, True])
def test_graph_checkpoint_save_shares_buffers_and_keeps_lazy_data(lazy):
    class OffsetIndex(xr.Index):
        @classmethod
        def from_variables(cls, variables, *, options):
            return cls()

    def read():
        pytest.fail("A save snapshot must keep a deferred checkpoint lazy")

    values = (
        da.from_delayed(dask.delayed(read)(), shape=(2, 3), dtype=float)
        if lazy
        else np.arange(6.0).reshape(2, 3)
    )
    data = xr.DataArray(
        values, dims=("x", "y"), coords={"offset": ("y", [3.0, 4.0, 5.0])}
    ).set_xindex("offset", OffsetIndex)
    data.attrs["nested"] = {"value": 1}
    data.offset.encoding["nested"] = {"value": 2}
    captured = protected_data(data)
    graph = ProvenanceGraph()
    graph.adopt_checkpoint("scan", "original", captured)
    record = _ProvenanceRevision("original", None, checkpoint=_RevisionCheckpoint())
    (write,) = workspace_revisions.revision_object_writes(
        _ProvenanceRevisionStore(), (record,), graph=graph
    )
    serialized = write.dataset[_persistence_constants.ITOOL_DATA_NAME]
    assert np.shares_memory(serialized.offset.data, captured.offset.data)
    if lazy:
        assert serialized.chunks == captured.chunks
    else:
        assert np.shares_memory(serialized.data, captured.data)
        assert not serialized.data.flags.writeable
    saved = graph.checkpoint_snapshot("original")
    saved.attrs["nested"]["value"] = 10
    saved.offset.encoding["nested"]["value"] = 20
    assert captured.offset.encoding["nested"]["value"] == 2
    serialized.offset.encoding["nested"]["value"] = 30
    assert captured.attrs["nested"]["value"] == 1
    assert captured.offset.encoding["nested"]["value"] == 2
    graph.remove_entry("scan")
    assert not graph.has_revision("original")
    np.testing.assert_array_equal(serialized.offset.values, [3.0, 4.0, 5.0])


def test_workspace_collects_revisions_once_per_snapshot(
    manager_context, tmp_path, monkeypatch
):
    revisions = ProvenanceGraph.workspace_revision_ids
    calls = 0

    def collect_once(graph):
        nonlocal calls
        calls += 1
        return revisions.__get__(graph)

    with manager_context() as manager:
        data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        saver = manager._workspace_controller.saving
        monkeypatch.setattr(
            ProvenanceGraph, "workspace_revision_ids", property(collect_once)
        )
        graph = manager._operations.graph
        held = None
        for generation in (1, 2):
            manager._data_replace([data + generation], [node.index])
            manager._operations.observe(node)
            key = graph.current_revision(node.uid)
            # Approval can inspect the graph separately before serialization.
            snapshot = saver._workspace_generation_save_snapshot(
                manager._workspace_state.dirty_generation, fname=tmp_path / "scan.itws"
            )
            try:
                plan = snapshot.generation_plan
                assert calls == generation
                objects = {
                    entry["checkpoint_object_id"]
                    for entry in plan.manifest["provenance_revisions"]
                    if entry["checkpoint_object_id"] is not None
                }
                assert f"revision-{key}" in objects
                assert objects <= {item.object_id for item in plan.objects}
                if held is not None:
                    # A delayed console expression still owns the previous scan.
                    assert graph.has_revision(held.revision_id)
                    assert (
                        held.revision_id
                        not in plan.manifest["operation_graph"]["revisions"]
                    )
                    assert f"revision-{held.revision_id}" not in objects
                held = graph.capture(node.uid)
            finally:
                snapshot.close()


@pytest.mark.parametrize("release", ["discard", "rebind"])
def test_revision_save_snapshot_survives_checkpoint_release(tmp_path, release):
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [1, 2], "y": [3, 4, 5]},
    )
    revision_id = registry.add(data)
    writes = workspace_revisions.revision_object_writes(
        registry, registry.reachable((revision_id,))
    )

    def _no_read(*_args):
        raise AssertionError("The pending save must retain the captured values")

    if release == "discard":
        registry.discard_unreachable(())
    else:
        registry.bind_checkpoint_source(
            revision_id,
            _RevisionCheckpointSource("other.itws", "/checkpoint", _no_read),
        )
    assert revision_id not in registry._data
    gc.collect()
    path = tmp_path / "captured.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        workspace_storage._write_workspace_generation(
            store,
            workspace_storage._WorkspaceGenerationPlan(_manifest(), writes),
            compression_mode="none",
        )
    with workspace_arrays.open_workspace_dataset(
        path,
        workspace_store.WorkspaceStore.object_path(f"revision-{revision_id}"),
        chunks=None,
    ) as saved:
        xr.testing.assert_equal(
            saved[_persistence_constants.ITOOL_DATA_NAME],
            data.rename(_persistence_constants.ITOOL_DATA_NAME),
        )


def test_revision_save_copies_file_checkpoint_without_loading():
    registry = _ProvenanceRevisionStore()

    def _no_read(*_args):
        raise AssertionError("Saving a file checkpoint must not load its values")

    revision_id = registry.add(
        source=_RevisionCheckpointSource("source.itws", "/checkpoint", _no_read)
    )
    (write,) = workspace_revisions.revision_object_writes(
        registry, registry.reachable((revision_id,))
    )
    assert write.dataset is None
    assert write.source_file == "source.itws"
    assert write.source_path == "/checkpoint"
    with pytest.raises(ValueError, match="saved group"):
        registry._checkpoint_data_for_save(revision_id)
    metadata_only = registry.add()
    with pytest.raises(ValueError, match="no data checkpoint"):
        registry._checkpoint_data_for_save(metadata_only)


def test_refresh_retention_preserves_inputs_operation_states_and_temporary_roots():
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    original = registry.add(data, full_data())
    edited = registry.add(data + 1, primary_revision_id=original)
    refreshed = registry.add(
        data + 2, primary_revision_id=edited, primary_checkpoint_required=False
    )
    latest = registry.add(
        data + 3, primary_revision_id=refreshed, primary_checkpoint_required=False
    )
    pinned = registry.add(
        data + 10,
        script(
            start_label="Pinned input",
            root_input=ScriptInput(
                name="data", revision_id=edited, follow_source=False
            ),
        ),
    )
    with registry.retain((latest,)):
        registry.discard_unreachable((latest, pinned))
        assert all(registry.has_data(i) for i in (original, edited, refreshed, latest))
    registry.discard_unreachable((latest, pinned))
    assert registry.revision_ids == {original, edited, refreshed, latest, pinned}
    assert not registry.has_data(refreshed)
    assert registry.get(refreshed).primary_revision_id == edited
    xr.testing.assert_identical(registry.resolve_data(original), data)
    xr.testing.assert_identical(registry.resolve_data(edited), data + 1)
    xr.testing.assert_identical(registry.resolve_data(latest), data + 3)
    registry.discard_unreachable((latest,))
    assert not registry.has_data(edited)
    assert registry.has_data(original)  # Preserve the distinct operation boundary.


def test_workspace_retains_graph_result_and_inputs_across_refresh(
    qtbot, manager_context
):
    scan = xr.DataArray(
        np.arange(24.0).reshape(6, 4),
        dims=("x", "y"),
        coords={"x": np.arange(6), "y": np.arange(4)},
        name="scan",
    )
    grid = scan.isel(x=[1, 3], y=[0, 2]).rename("grid")
    with manager_context() as manager:
        for data in (scan, grid):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        source, target = (manager._node_for_target(i) for i in (0, 1))
        dialog = InterpolationDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.target_tabs.setCurrentIndex(1)
        dialog.target_tool_selector.set_current_uid(target.uid)
        dialog.accept()
        child = source._childtool_indices[-1]
        graph = manager._operations.graph
        store = manager._provenance_revisions
        scan_id, grid_id, result_id = (
            graph.current_revision(uid) for uid in (source.uid, target.uid, child)
        )
        with store.retain((scan_id,)):
            with store.retain((result_id,)):
                manager._data_replace(
                    [scan + 1, grid + 1], [source.index, target.index]
                )
                assert manager._operations.update(child)
                xr.testing.assert_identical(
                    store.resolve_data(result_id), scan.interp_like(grid)
                )
                xr.testing.assert_identical(store.resolve_data(scan_id), scan)
                xr.testing.assert_identical(store.resolve_data(grid_id), grid)

                intermediate = graph.current_revision(child)
                manager._data_replace([scan + 2], [source.index])
                assert manager._operations.update(child)
                assert intermediate not in store

                # An independent recorded result also needs the original grid.
                reader = manager.add_imagetool(
                    itool(grid, manager=False, execute=False),
                    provenance_spec=script(
                        start_label="Old grid",
                        root_input=ScriptInput(
                            name="grid", revision_id=grid_id, follow_source=False
                        ),
                    ),
                    show=False,
                )
            assert result_id not in store
            xr.testing.assert_identical(store.resolve_data(scan_id), scan)
        assert scan_id not in store
        xr.testing.assert_identical(store.resolve_data(grid_id), grid)
        manager._remove_imagetool(reader, preflight=False)
        assert grid_id not in store


def test_refresh_retention_roundtrip_keeps_metadata_without_reading_old_arrays(
    tmp_path,
):
    registry = _ProvenanceRevisionStore()
    old = registry.add(xr.DataArray(np.ones((2, 3)), dims=("x", "y")))
    latest = registry.add(
        xr.DataArray(np.zeros((2, 3)), dims=("x", "y")),
        primary_revision_id=old,
        primary_checkpoint_required=False,
    )
    registry.discard_unreachable((latest,))
    records = registry.reachable((latest,))
    manifest = _manifest()
    manifest["provenance_revisions"] = [
        workspace_revisions.revision_manifest_entry(record) for record in records
    ]
    path = tmp_path / "refresh.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        writes = workspace_revisions.revision_object_writes(registry, records)
        assert [item.object_id for item in writes] == [f"revision-{latest}"]
        workspace_storage._write_workspace_generation(
            store,
            workspace_storage._WorkspaceGenerationPlan(manifest, writes),
            compression_mode="none",
        )
    restored = _ProvenanceRevisionStore()
    workspace_revisions.restore_revision_store(restored, manifest, path)
    assert not restored.has_data(old)
    assert not restored.get(latest).primary_checkpoint_required
    assert restored.get(latest).primary_revision_id == old
    xr.testing.assert_identical(
        restored.resolve_data(latest).compute(), registry.resolve_data(latest)
    )


@pytest.mark.parametrize("metadata_first", [False, True])
def test_revision_import_merges_optional_checkpoint_without_changing_recipe(
    metadata_first, monkeypatch
):
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    registry = _ProvenanceRevisionStore()
    revision = registry.add(data, full_data())
    complete = workspace_revisions.revision_manifest_entry(registry.get(revision))
    metadata = {**complete, "checkpoint_object_id": None}
    restored = _ProvenanceRevisionStore()
    entries = (metadata, complete) if metadata_first else (complete, metadata)
    monkeypatch.setattr(
        workspace_revisions, "_read_revision_checkpoint", lambda *_args: data
    )
    for entry in entries:
        workspace_revisions.restore_revision_store(
            restored, {"provenance_revisions": [entry]}, "input.itws"
        )
    xr.testing.assert_identical(restored.resolve_data(revision), data)
    assert restored.get(revision).provenance_spec == full_data()


def test_revision_import_validates_saved_output_names():
    registry = _ProvenanceRevisionStore()
    spec = script(
        IselOperation(kwargs={"x": slice(1, 3)}),
        start_label="Crop",
        active_name="cropped",
    )
    key = registry.add(spec=spec, output_alias="cropped")
    entry = workspace_revisions.revision_manifest_entry(registry.get(key))

    def restore(record, *, legacy=False):
        manifest = {
            "schema_version": 7 if legacy else 8,
            "provenance_revisions": [record],
        }
        if not legacy:
            manifest["operation_graph"] = GraphDocument.capture(
                ProvenanceGraph()
            ).model_dump(mode="json")
        workspace_revisions.restore_revision_store(registry, manifest, "incoming.itws")

    restore(entry)
    assert entry.pop("output_alias") == "cropped"
    restore(entry, legacy=True)
    with pytest.raises(
        ValueError, match="Conflicting workspace provenance revision ID"
    ):
        restore(entry)
    with pytest.raises(
        ValueError, match="Conflicting workspace provenance revision ID"
    ):
        restore({**entry, "output_alias": "another_name"})
    with pytest.raises(ValueError, match="identifier"):
        restore({**entry, "output_alias": "not a name"})
    assert registry.get(key).output_alias == "cropped"


def test_revision_input_labels_round_trip_and_conflicts():
    registry = _ProvenanceRevisionStore()
    labels = (
        ("data", _InputLabel("counts", "Original scan", "at-load")),
        ("target", _InputLabel("coordinates", "Selected grid", None)),
    )
    key = registry.add(input_labels=labels)
    entry = workspace_revisions.revision_manifest_entry(registry.get(key))
    assert "provenance_spec" not in entry
    restored = _ProvenanceRevisionStore()

    def restore():
        workspace_revisions.restore_revision_store(
            restored,
            {
                "schema_version": 8,
                "operation_graph": GraphDocument.capture(ProvenanceGraph()).model_dump(
                    mode="json"
                ),
                "provenance_revisions": [entry],
            },
            "incoming.itws",
        )

    restore()
    restore()
    assert restored.input_labels(key) == labels
    entry["input_labels"]["data"][2] = "later"
    with pytest.raises(
        ValueError, match="Conflicting workspace provenance revision ID"
    ):
        restore()
    assert restored.input_labels(key) == labels


@pytest.mark.parametrize(
    "labels",
    [
        [],
        {"not a slot": ["counts", "Scan", None]},
        {"data": ["counts", "Scan"]},
        {"data": ["if", "Scan", None]},
        {"data": ["counts", " ", None]},
        {"data": ["counts", "Scan", ""]},
        {"data": ["counts", "Scan", 1]},
        {"data": ["scan", "Scan", None], "target": ["scan", "Grid", None]},
    ],
)
def test_revision_import_rejects_invalid_input_labels(labels):
    registry = _ProvenanceRevisionStore()
    manifest = {
        "schema_version": 8,
        "operation_graph": GraphDocument.capture(ProvenanceGraph()).model_dump(
            mode="json"
        ),
        "provenance_revisions": [
            {"revision_id": "scan"},
            {"revision_id": "aligned", "input_labels": labels},
        ],
    }
    with pytest.raises((TypeError, ValueError), match=r"input label|identifier"):
        workspace_revisions.restore_revision_store(registry, manifest, "incoming.itws")
    assert not registry.revision_ids


@pytest.mark.parametrize("slot", ["data", "unknown"])
def test_revision_input_labels_must_match_the_graph(slot):
    from erlab._provenance._operations import InterpolationFromInputOperation

    graph = ProvenanceGraph()
    data = xr.DataArray(np.arange(5.0), dims="x", coords={"x": np.arange(5.0)})
    graph.adopt_checkpoint("scan", "original", data)
    graph.adopt_checkpoint("grid", "coordinates", data[::2])
    graph.derive(
        "result",
        Recipe.bind(
            InterpolationFromInputOperation(), Follow("scan"), target=Follow("grid")
        ),
    )
    document = GraphDocument.capture(graph)
    entry = {
        "revision_id": graph.current_revision("result"),
        # A primary alias of "target" would hide the implicit grid name.
        "input_labels": {slot: ["target", "Scan", None]},
    }
    registry = _ProvenanceRevisionStore()
    with pytest.raises(ValueError, match="input label"):
        workspace_revisions.restore_revision_store(
            registry,
            {
                "operation_graph": document.model_dump(mode="json"),
                "provenance_revisions": [entry],
            },
            "incoming.itws",
            document=document,
        )
    assert not registry.revision_ids


@pytest.mark.parametrize("version", [7, 8])
def test_workspace_schema_determines_the_history_reader(version):
    store = _ProvenanceRevisionStore()
    manifest = {
        "schema_version": version,
        "provenance_revisions": [{"revision_id": "new", "provenance_spec": None}],
    }
    if version == 7:
        # No released schema 7 workspace contained an operation graph.
        manifest["operation_graph"] = GraphDocument.capture(
            ProvenanceGraph()
        ).model_dump(mode="json")
    with pytest.raises(ValueError, match="operation graph"):
        workspace_revisions.restore_revision_store(store, manifest, "incoming.itws")
    assert not store.revision_ids


def test_graph_history_has_one_owner_and_rejects_conflicting_imports(monkeypatch):
    from erlab._provenance import _revisions

    graph = ProvenanceGraph()
    graph.adopt_checkpoint("scan", "original", xr.DataArray(np.arange(6.0), dims="x"))
    thin = ThinOperation(mode="per_dim", factors={"x": 2})
    graph.derive("result", Recipe.bind(thin, Follow("scan")))
    key = graph.current_revision("result")
    document = GraphDocument.capture(graph)
    registry = _ProvenanceRevisionStore()
    registry.bind_graph(graph)
    registry.add(revision_id=key)
    with monkeypatch.context() as patch:
        patch.setattr(
            _revisions,
            "describe_applications",
            lambda *args: pytest.fail("Expanded history during collection or save"),
        )
        record = registry.get(key)
        assert record.provenance_spec is None
        assert registry.has_provenance(key)
        assert registry.checkpoint_revision_ids([key]) == {key}
        snapshot = registry.reachable([key])
        compact = [workspace_revisions.revision_manifest_entry(row) for row in snapshot]
    assert "provenance_spec" not in compact[0]
    exported = registry.recorded_spec(key)
    assert exported.operations == (thin,)
    exported.operations[0].factors["x"] = 3
    assert graph.revision(key).producer.operation == thin

    payload = document.model_dump(mode="json")
    manifest = {
        "schema_version": 8,
        "operation_graph": payload,
        "provenance_revisions": compact,
    }
    workspace_revisions.restore_revision_store(registry, manifest, "incoming.itws")
    # The same ID must still reject a different recorded calculation.
    index = payload["revisions"][key]["calculation"]
    payload["calculations"][index]["operation"] = ThinOperation(
        mode="per_dim", factors={"x": 3}
    ).model_dump(mode="json")
    with pytest.raises(
        ValueError, match="Conflicting workspace provenance revision ID"
    ):
        workspace_revisions.restore_revision_store(registry, manifest, "incoming.itws")
    assert registry.get(key) == record

    # A new description of the raw source cannot add a second calculation.
    registry.add(revision_id="original", spec=full_data())
    expanded = [
        workspace_revisions.revision_manifest_entry(row)
        for row in registry.reachable([key])
    ]
    result = next(row for row in expanded if row["revision_id"] == key)
    assert "provenance_spec" not in result


@pytest.mark.parametrize(
    "damage", ["missing", "explicit", "primary", "uid", "conflict", "auto"]
)
def test_window_history_requires_an_unambiguous_incoming_source(damage):
    graph = ProvenanceGraph()
    graph.adopt_checkpoint("scan", "original", xr.DataArray(np.arange(6.0), dims="x"))
    graph.derive(
        "result",
        Recipe.bind(ThinOperation(mode="per_dim", factors={"x": 2}), Follow("scan")),
    )
    key = graph.source_revision("result")
    document = GraphDocument.capture(graph)
    store = _ProvenanceRevisionStore()
    store.bind_graph(graph)
    spec = store.recorded_spec(key)
    # A matching revision already in the destination cannot stand in for
    # missing or inconsistent records in the file being imported.
    store.add(revision_id=key)
    attrs = {"manager_node_uid": "result"}
    rows = [{"revision_id": key, "checkpoint_object_id": f"revision-{key}"}]
    if damage == "missing":
        rows.clear()
    elif damage == "explicit":
        rows[0]["provenance_spec"] = spec.model_dump(mode="json")
    elif damage == "primary":
        rows[0]["primary_revision_id"] = "new"
    elif damage == "uid":
        attrs["manager_node_uid"] = "scan"
    elif damage == "auto":
        attrs["manager_node_source_auto_update"] = True
    elif damage == "conflict":
        attrs[_persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR] = (
            full_data().model_dump_json()
        )
    rows.append({"revision_id": "new", "provenance_spec": None})
    manifest = {
        "schema_version": 8,
        "operation_graph": document.model_dump(mode="json"),
        "provenance_revisions": rows,
        "nodes": [
            {
                "kind": "imagetool",
                "uid": "result",
                "parent_uid": "scan",
                "payload_attrs": workspace_format._workspace_manifest_attrs(attrs),
            }
        ],
    }
    with pytest.raises(ValueError, match="ImageTool history"):
        workspace_revisions.restore_revision_store(store, manifest, "incoming.itws")
    assert store.revision_ids == {key}
    assert store.get(key).provenance_spec is None
    assert store.recorded_spec(key) == spec


def test_publication_does_not_retain_a_second_recipe(manager_context):
    scan = xr.DataArray(np.arange(24.0).reshape(6, 4), dims=("x", "y"))
    thin = ThinOperation(mode="per_dim", factors={"x": 2})
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        operations = manager._operations
        store = operations.revisions
        result = operations.submit(
            thin,
            {"data": Follow(source.uid)},
            placement="detach",
            output_name="thinned",
        )
        key = operations.graph.current_revision(result)
        assert store.get(key).provenance_spec is None
        assert operations.graph.revision(key).producer.operation == thin
        xr.testing.assert_identical(store.resolve_data(key), scan.thin(x=2))
        source.slicer_area.replace_source_data(scan + 1)
        operations.update(result)
        assert key not in store
        updated = operations.graph.current_revision(result)
        assert store.get(updated).provenance_spec is None
        assert operations.graph.revision(updated).producer.operation == thin


def test_completed_save_does_not_restore_released_refresh_checkpoint():
    registry = _ProvenanceRevisionStore()
    old = registry.add(xr.DataArray([1.0]))
    saved = {
        "provenance_revisions": [
            workspace_revisions.revision_manifest_entry(registry.get(old))
        ]
    }
    current = registry.add(
        xr.DataArray([2.0]),
        primary_revision_id=old,
        primary_checkpoint_required=False,
    )
    registry.discard_unreachable((current,))
    workspace_revisions.bind_saved_revision_sources(registry, saved, "saved.itws")
    assert not registry.has_data(old)
    assert registry.has_data(current)


def test_refresh_retention_ignores_inputs_used_only_by_superseded_results():
    registry = _ProvenanceRevisionStore()
    old_input = registry.add(xr.DataArray([1.0]))
    new_input = registry.add(xr.DataArray([2.0]))
    old_result = registry.add(
        xr.DataArray([10.0]),
        script(
            start_label="Result",
            root_input=ScriptInput(name="data", revision_id=old_input),
        ),
    )
    new_result = registry.add(
        xr.DataArray([20.0]),
        script(
            start_label="Result",
            root_input=ScriptInput(name="data", revision_id=new_input),
        ),
        primary_revision_id=old_result,
        primary_checkpoint_required=False,
    )
    registry.discard_unreachable((new_result,))
    assert registry.revision_ids == {old_input, new_input, old_result, new_result}
    assert not registry.has_data(old_input)
    assert not registry.has_data(old_result)
    assert registry.has_data(new_input)
    assert registry.has_data(new_result)


def test_revision_import_rejects_invalid_checkpoint_retention_atomically():
    registry = _ProvenanceRevisionStore()
    with pytest.raises(TypeError, match="retention must be a boolean"):
        workspace_revisions.restore_revision_store(
            registry,
            {
                "provenance_revisions": [
                    {"revision_id": "valid"},
                    {"revision_id": "invalid", "primary_checkpoint_required": "false"},
                ]
            },
            "unused.itws",
        )
    assert registry.revision_ids == frozenset()


def test_released_input_normalization_preserves_resolved_fallback() -> None:
    store = _ProvenanceRevisionStore()
    complete = script(start_label="Resolved", seed_code="derived = data.isel(x=0)")
    source = selection(IselOperation(kwargs={"x": 0}))
    item = parse_script_inputs(
        [
            {
                "name": "selected",
                "source_spec": source.model_dump(mode="json"),
                "provenance_spec": complete.model_dump(mode="json"),
            }
        ]
    )[0]
    migrated = store.normalize_input(item)
    assert migrated.input_version == 2
    assert migrated.fallback_role == "resolved"
    assert migrated.revision_id is None
    assert migrated.resolved_revision_id is None
    assert migrated.parsed_source_spec() == source
    assert migrated.resolved_provenance_spec() == complete
    assert store.normalize_input(migrated) == migrated


def test_revision_retention_follows_root_and_selected_references() -> None:
    store = _ProvenanceRevisionStore()
    nested = script(
        start_label="Nested",
        root_input=ScriptInput(name="nested", revision_id="nested-raw"),
    )
    spec = script(
        start_label="Consumer",
        root_input=ScriptInput(
            name="data",
            revision_id="raw",
            resolved_revision_id="selected",
            provenance_spec=nested,
        ),
    )
    store.add(spec=spec, revision_id="consumer")
    store.add(revision_id="raw")
    store.add(
        spec=script(
            start_label="Selected",
            script_inputs=(ScriptInput(name="lost", revision_id="missing"),),
        ),
        revision_id="selected",
    )
    store.add(revision_id="nested-raw")
    orphan = store.add()
    store.discard_unreachable(["consumer"])
    assert store.revision_ids == {"consumer", "raw", "selected", "nested-raw"}
    assert (
        store.get("selected").provenance_spec.replay_inputs[0].revision_id == "missing"
    )
    assert orphan not in store


def test_revision_normalization_replaces_recipes_and_dependent_links() -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0], dims="x")
    source = registry.add(
        data,
        script(start_label="Released result", seed_code="derived = data + 1"),
        source_owner_uid="producer",
    )
    reads = []

    def read_checkpoint(*_args):
        reads.append(True)
        return data.isel(x=0)

    selected = registry.add(
        spec=script(
            start_label="Selected result",
            root_input=ScriptInput(name="data", revision_id=source),
        ),
        source=_RevisionCheckpointSource("source.itws", "/selected", read_checkpoint),
    )
    nested = script(
        start_label="Nested result",
        root_input=ScriptInput(name="data", revision_id=source),
    )
    relative_selection = selection(IselOperation(kwargs={"x": 0}))
    consumer = registry.add(
        data + 10,
        script(
            start_label="Consumer",
            script_inputs=(
                ScriptInput(
                    name="data",
                    revision_id=source,
                    resolved_revision_id=selected,
                    source_spec=relative_selection,
                    provenance_spec=nested,
                ),
            ),
        ),
    )
    history = registry.add(primary_revision_id=consumer)
    unrelated = registry.add(
        data + 99, script(start_label="Released result", seed_code="derived = data + 1")
    )
    original_records = dict(registry._records)
    original_manifest = {
        "provenance_revisions": [
            workspace_revisions.revision_manifest_entry(record)
            for record in original_records.values()
        ]
    }

    def normalize(spec):
        return (
            spec.model_copy(update={"start_label": "Normalized result"})
            if spec.start_label == "Released result"
            else spec
        )

    with registry.retain([history, unrelated]) as retained:
        with registry.normalize_provenance_revisions(
            normalize, roots=[history]
        ) as replacements:
            assert set(replacements) == {source, selected, consumer, history}
            assert not set(replacements.values()) & original_records.keys()
            assert retained == {history, unrelated}
            assert registry.retained_roots == {
                *replacements,
                *replacements.values(),
                unrelated,
            }
            assert registry.get(replacements[source]).provenance_spec.start_label == (
                "Normalized result"
            )
            selected_record = registry.get(replacements[selected])
            assert (
                selected_record.provenance_spec.root_input.revision_id
                == replacements[source]
            )
            consumer_record = registry.get(replacements[consumer])
            item = consumer_record.provenance_spec.script_inputs[0]
            assert item.revision_id == replacements[source]
            assert item.resolved_revision_id == replacements[selected]
            assert (
                item.parsed_provenance_spec().root_input.revision_id
                == replacements[source]
            )
            assert item.parsed_source_spec() == relative_selection
            assert (
                registry.get(replacements[history]).primary_revision_id
                == replacements[consumer]
            )
            assert {
                record.revision_id
                for record in registry.reachable([replacements[history]])
            } == set(replacements.values())
            for previous_id, revision_id in replacements.items():
                record = registry.get(revision_id)
                previous = original_records[previous_id]
                assert record.source_owner_uid == previous.source_owner_uid
                assert record.checkpoint is previous.checkpoint
                if previous_id in registry._data:
                    assert registry._data[revision_id] is registry._data[previous_id]
            assert not reads
        assert registry.retained_roots == {history, unrelated}

    for revision_id, record in original_records.items():
        assert registry._records[revision_id] is record
    assert registry._records[unrelated] is original_records[unrelated]
    workspace_revisions.restore_revision_store(
        registry, original_manifest, "preapproval.itws"
    )
    assert not reads
    registry.discard_unreachable(replacements.values())
    assert registry.revision_ids == set(replacements.values())
    with registry.normalize_provenance_revisions(
        normalize, roots=replacements.values()
    ) as unchanged:
        assert not unchanged


@pytest.mark.parametrize("failure", ["normalization", "publication"])
def test_revision_normalization_failure_keeps_original_records(failure) -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0], dims="x")
    original = registry.add(data, script(start_label="Released result"))
    dependent = registry.add(
        spec=script(start_label="Later result"), primary_revision_id=original
    )
    previous_records = dict(registry._records)
    previous_data = dict(registry._data)

    def normalize(spec):
        if failure == "normalization" and spec.start_label == "Later result":
            raise RuntimeError("Normalization failed")
        return spec.model_copy(update={"start_label": "Normalized result"})

    def publish() -> None:
        with registry.normalize_provenance_revisions(
            normalize, roots=[dependent]
        ) as replacements:
            assert set(replacements) == {original, dependent}
            raise RuntimeError("Publication failed")

    with registry.retain([dependent]) as retained:
        with pytest.raises(RuntimeError, match="failed"):
            publish()
        assert retained == {dependent}
        assert registry.retained_roots == {dependent}
    assert registry.revision_ids == previous_records.keys()
    for revision_id, record in previous_records.items():
        assert registry._records[revision_id] is record
    assert registry._data.keys() == previous_data.keys()
    for revision_id, captured in previous_data.items():
        assert registry._data[revision_id] is captured


@pytest.mark.parametrize("legacy", [False, True])
def test_bound_revision_keeps_checkpoint_and_canonical_metadata(legacy: bool) -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0], dims="x")
    seed = registry.add(data)
    spec = script(
        ScriptCodeOperation(label="Add one", code="derived = data + 1"),
        start_label="Calculation",
        primary_input="data",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="data",
                node_uid="original",
                node_snapshot_token="legacy-snapshot" if legacy else None,
                revision_id=None if legacy else seed,
            ),
        ),
    )
    revision_id = registry.add(data + 1, spec)
    before = workspace_revisions.revision_manifest_entry(registry.get(revision_id))
    bound_spec = spec.model_copy(
        update={
            "script_inputs": (
                spec.script_inputs[0].model_copy(update={"node_uid": "imported"}),
            )
        }
    )
    bound = registry.bind(revision_id, bound_spec)
    assert bound.provenance_spec == bound_spec
    assert bound.revision_id == revision_id
    assert bound.revision == registry.get(revision_id)
    xr.testing.assert_identical(registry.resolve_data(bound.revision_id), data + 1)
    assert (
        workspace_revisions.revision_manifest_entry(registry.get(revision_id)) == before
    )
    assert registry.bind(seed, None).provenance_spec is None
    with pytest.raises(KeyError):
        registry.bind("missing", None)


@pytest.mark.parametrize(
    "change", ["operation", "revision", "source", "follow", "snapshot"]
)
def test_bound_revision_rejects_recipe_changes(change: str) -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0], dims="x")
    seed = registry.add(data)
    item = ScriptInput(name="data", node_uid="original", revision_id=seed)
    spec = script(
        ScriptCodeOperation(label="Add one", code="derived = data + 1"),
        start_label="Calculation",
        primary_input="data",
        active_name="derived",
        script_inputs=(item,),
    )
    revision_id = registry.add(data + 1, spec)
    updates = {"node_uid": "imported"}
    if change == "revision":
        updates["revision_id"] = "different"
    elif change == "source":
        updates["source_spec"] = full_data(IselOperation(kwargs={"x": 0})).model_dump(
            mode="json"
        )
    elif change == "follow":
        updates["follow_source"] = False
    elif change == "snapshot":
        updates["node_snapshot_token"] = uuid.uuid4().hex
    candidate = spec.model_copy(
        update={"script_inputs": (item.model_copy(update=updates),)}
    )
    if change == "operation":
        candidate = candidate.model_copy(
            update={
                "steps": (
                    ReplayStep(
                        operation=ScriptCodeOperation(
                            label="Add one", code="derived = data + 2"
                        )
                    ),
                )
            }
        )
    with pytest.raises(ValueError, match="bound recipe"):
        registry.bind(revision_id, candidate)


def test_bound_revision_requires_explicit_legacy_normalization_seed() -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0], dims="x")
    seed = registry.add(data)
    legacy = full_data(IselOperation(kwargs={"x": slice(None)}))
    normalized = registry.normalize_provenance(legacy, replay_source_revision_id=seed)
    revision_id = registry.add(data, normalized)
    before = registry.revision_ids
    with pytest.raises(ValueError, match="bound recipe does not match"):
        registry.bind(revision_id, legacy)
    assert registry.bind(revision_id, normalized).provenance_spec == normalized
    assert registry.revision_ids == before


def test_bound_revision_keeps_loader_arguments_exact() -> None:
    from erlab._provenance._model import (
        FileDataSelection,
        FileLoadSource,
        FileReplayCall,
        file_load,
    )

    source = FileLoadSource(
        path="source.h5",
        loader_label="Loader",
        loader_text="loader",
        kwargs_text="",
        replay_call=FileReplayCall(
            kind="callable",
            target="xarray.open_dataarray",
            selection=FileDataSelection(kind="dataarray"),
            kwargs={"script_inputs": [{"revision_id": "value", "node_uid": "first"}]},
        ),
    )
    original = file_load(
        start_label="Load",
        seed_code="derived = xr.open_dataarray('source.h5')",
        file_load_source=source,
    )
    changed = original.model_copy(
        update={
            "file_load_source": source.model_copy(
                update={
                    "replay_call": source.replay_call.model_copy(
                        update={
                            "kwargs": {
                                "script_inputs": [
                                    {"revision_id": "value", "node_uid": "second"}
                                ]
                            }
                        }
                    )
                }
            )
        }
    )
    registry = _ProvenanceRevisionStore()
    revision_id = registry.add(xr.DataArray([1.0]), original)
    with pytest.raises(ValueError, match="bound recipe"):
        registry.bind(revision_id, changed)
    registry.add(revision_id="value")
    registry.discard_unreachable((revision_id,))
    assert registry.revision_ids == {revision_id}


def test_revision_capture_freezes_lazy_values_and_coordinates(tmp_path) -> None:
    registry = _ProvenanceRevisionStore()
    source = tmp_path / "source.npy"
    original = np.arange(6.0).reshape(2, 3)
    np.save(source, original)
    lazy = da.from_delayed(
        dask.delayed(np.load)(source), shape=original.shape, dtype=original.dtype
    )
    data = xr.DataArray(
        lazy,
        name="intensity",
        dims=("x", "eV"),
        coords={"offset": ("x", lazy[:, 0])},
        attrs={"nested": {"value": 1}},
    )
    revision_id = registry.add(data)
    assert isinstance(data.data, da.Array)
    assert isinstance(data.offset.data, da.Array)
    np.save(source, original + 100)
    data.attrs["nested"]["value"] = 2
    expected = xr.DataArray(
        original,
        name="intensity",
        dims=("x", "eV"),
        coords={"offset": ("x", original[:, 0])},
        attrs={"nested": {"value": 1}},
    )
    resolved = registry.resolve_data(revision_id)
    assert resolved.chunks == data.chunks
    assert resolved.offset.chunks == data.offset.chunks
    xr.testing.assert_identical(resolved, expected)
    resolved.data[:] = -1
    np.testing.assert_array_equal(resolved.values, np.full_like(original, -1))
    xr.testing.assert_identical(registry.resolve_data(revision_id), expected)


def test_revision_consumers_retain_ancestors_until_each_owner_releases() -> None:
    registry = _ProvenanceRevisionStore()
    parent = registry.add(xr.DataArray([1]))
    child = registry.add(xr.DataArray([2]), primary_revision_id=parent)
    other = registry.add(xr.DataArray([3]))
    with registry.retain([child]) as roots:
        with registry.retain([child, other]):
            roots.add(other)
            registry.discard_unreachable(())
            assert registry.revision_ids == {parent, child, other}
            assert registry.retained_roots == {child, other}
        roots.remove(other)
        registry.discard_unreachable(())
        assert registry.revision_ids == {parent, child}
        assert registry.retained_roots == {child}
    assert not registry.retained_roots
    registry.discard_unreachable(())
    assert not registry.revision_ids


def test_revision_consumer_releases_on_error_and_does_not_transfer_to_copy() -> None:
    registry = _ProvenanceRevisionStore()
    reads = []

    def _read(file_path, group_path, _load_data):
        reads.append((file_path, group_path))
        return xr.DataArray([1])

    revision_id = registry.add(
        source=_RevisionCheckpointSource("source.itws", "/checkpoint", _read)
    )

    def _failed_load():
        with registry.retain([revision_id]):
            snapshot = registry.copy()
            assert not snapshot.retained_roots
            snapshot.discard_unreachable(())
            assert not snapshot.revision_ids
            registry.discard_unreachable(())
            assert revision_id in registry
            raise RuntimeError("Failed load")

    with pytest.raises(RuntimeError, match="Failed load"):
        _failed_load()
    assert not reads
    assert not registry.retained_roots
    registry.discard_unreachable(())
    assert not registry.revision_ids


def test_revision_capture_validates_before_reading_and_keeps_failures_atomic() -> None:
    registry = _ProvenanceRevisionStore()
    reads = []

    def _fail_read():
        reads.append(True)
        raise OSError("Source is unavailable")

    data = xr.DataArray(
        da.from_delayed(dask.delayed(_fail_read)(), shape=(2, 3), dtype=float),
        dims=("x", "eV"),
    )
    with pytest.raises(OSError, match="Source is unavailable"):
        registry.add(data)
    assert reads == [True]
    assert registry.revision_ids == frozenset()
    assert not registry._data


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"revision_id": ""}, "Invalid provenance revision ID"),
        ({"revision_id": "a/b"}, "Invalid provenance revision ID"),
        ({"revision_id": "\x00"}, "Invalid provenance revision ID"),
        ({"revision_id": ".."}, "Invalid provenance revision ID"),
        (
            {
                "data": xr.DataArray([1]),
                "source": _RevisionCheckpointSource(
                    "source.itws",
                    "/checkpoint",
                    lambda *_args: xr.DataArray([2]),
                ),
            },
            "Supply revision data or a checkpoint source",
        ),
    ],
)
def test_revision_registration_rejects_ambiguous_checkpoints_and_inputs(
    kwargs, message
) -> None:
    registry = _ProvenanceRevisionStore()
    with pytest.raises(ValueError, match=message):
        registry.add(**kwargs)
    assert registry.revision_ids == frozenset()
    assert not registry._data


@pytest.mark.parametrize("keep_selected", [True, False])
def test_recorded_input_applies_the_saved_selection_once(keep_selected):
    data = xr.DataArray(np.arange(12.0), dims="x")
    selected = data.thin(x=3)
    store = _ProvenanceRevisionStore()
    graph = ProvenanceGraph(checkpoints=store)
    key = store.add(data)
    source = full_data(ThinOperation(mode="global", factor=3))
    item = ScriptInput(
        name="cut",
        revision_id=key,
        resolved_revision_id=store.add(selected) if keep_selected else None,
        source_spec=source,
        fallback_role="resolved",
        follow_source=False,
    )
    xr.testing.assert_identical(graph.resolve_recorded_input(item), selected)


def test_checkpoint_layout_uses_only_metadata_for_a_hidden_image():
    from dask.callbacks import Callback

    store = _ProvenanceRevisionStore()
    scan = xr.DataArray(np.ones((3, 4)), dims=("x", "y"), name="scan").chunk(x=1)

    def open_payload(_path, _group, load):
        assert not load
        return scan

    saved = store.add(
        source=_RevisionCheckpointSource(
            "saved.itws",
            "/image",
            open_payload,
            is_revision_group=False,
            in_memory=True,
        )
    )
    captured = store.add(scan)
    with Callback(pretask=lambda *_: pytest.fail("Read intensities for a label")):
        for key in (saved, captured):
            assert store.checkpoint_layout(key, pytest.fail) == (scan.name, scan.dims)

    # A record with a program but no array cannot stand in for the window.
    missing = store.add(spec=full_data(AssignAttrsOperation(attrs={"sample": "Au"})))
    with pytest.raises(ValueError, match="no data checkpoint"):
        store.graph_checkpoint(missing)
    with pytest.raises(ValueError, match="Missing saved array"):
        store.checkpoint_layout(missing, pytest.fail)


def test_checkpoint_source_rebinds_reader_and_owner_together() -> None:
    calls = []

    def read(file_path, group_path, _load_data):
        calls.append((file_path, group_path))
        return xr.DataArray([1.0 if file_path == "original.itws" else 2.0])

    registry = _ProvenanceRevisionStore()
    revision_id = registry.add(
        source=_RevisionCheckpointSource("original.itws", "/old", read)
    )
    xr.testing.assert_equal(registry.resolve_data(revision_id), xr.DataArray([1.0]))
    copied = registry.copy()
    registry.bind_checkpoint_source(
        revision_id, _RevisionCheckpointSource("copy.itws", "/new", read)
    )
    assert calls == [("original.itws", "/old")]
    xr.testing.assert_equal(registry.resolve_data(revision_id), xr.DataArray([2.0]))
    xr.testing.assert_equal(copied.resolve_data(revision_id), xr.DataArray([1.0]))
    assert calls == [("original.itws", "/old"), ("copy.itws", "/new")]


@pytest.mark.parametrize(
    "omitted",
    [None, "source_owner_uid", "primary_revision_id", "primary_checkpoint_required"],
    ids=["different-owner", "missing-owner", "missing-input", "missing-retention"],
)
def test_workspace_revision_restore_validates_all_records_before_adoption(
    omitted,
) -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0])
    parent = registry.add(data)
    current = registry.add(
        data,
        full_data(),
        primary_revision_id=parent,
        primary_checkpoint_required=False,
        source_owner_uid="owner",
    )
    original = registry.get(current)
    conflict = workspace_revisions.revision_manifest_entry(original)
    if omitted is None:
        conflict["source_owner_uid"] = "conflicting-owner"
    else:
        del conflict[omitted]
    manifest = {
        "provenance_revisions": [
            {"revision_id": "new", "checkpoint_object_id": "revision-new"},
            conflict,
        ]
    }
    with pytest.raises(
        ValueError, match="Conflicting workspace provenance revision ID"
    ):
        workspace_revisions.restore_revision_store(registry, manifest, "incoming.itws")
    assert registry.revision_ids == {parent, current}
    assert registry.get(current) == original
    assert registry.get(current).checkpoint.source is None
    xr.testing.assert_identical(registry.resolve_data(current), data)


def test_staged_revision_captures_merge_without_copying_or_reading_sources() -> None:
    registry = _ProvenanceRevisionStore()
    existing = registry.add(xr.DataArray([1.0, 2.0], dims="x"))
    staged = registry.stage()
    captured = staged.add(xr.DataArray([3.0, 4.0], dims="x"))
    reads = []

    def _read_checkpoint(file_path, group_path, _load_data):
        assert (file_path, group_path) == ("source.itws", "/checkpoint")
        reads.append(True)
        return xr.DataArray([5.0, 6.0], dims="x")

    lazy = staged.add(
        source=_RevisionCheckpointSource(
            "source.itws", "/checkpoint", _read_checkpoint
        ),
        primary_revision_id=existing,
    )
    assert captured not in registry
    assert lazy not in registry
    assert not reads
    registry.merge(staged)
    assert not reads
    assert registry.revision_ids == frozenset({existing, captured, lazy})
    assert registry._data[captured] is staged._data[captured]
    assert registry.get(lazy).primary_revision_id == existing
    xr.testing.assert_identical(
        registry.resolve_data(captured), xr.DataArray([3.0, 4.0], dims="x")
    )
    xr.testing.assert_identical(
        registry.resolve_data(lazy), xr.DataArray([5.0, 6.0], dims="x")
    )
    assert reads == [True]
    assert registry.stage().revision_ids == frozenset()


def test_staged_revision_merge_rejects_conflicts_before_changes() -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0], dims="x")
    existing = registry.add(data)
    staged = registry.stage()
    staged.add(data + 1)
    staged.add(data + 2, revision_id=existing)
    with pytest.raises(ValueError, match="already exist"):
        registry.merge(staged)
    assert registry.revision_ids == frozenset({existing})
    assert set(registry._data) == {existing}
    xr.testing.assert_identical(registry.resolve_data(existing), data)


def test_revision_lazy_checkpoint_cache_and_source_binding_are_isolated() -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0], dims="x", attrs={"nested": {"value": 1}})
    calls = []

    def read_checkpoint(
        file_path: str, group_path: str, _load_data: bool
    ) -> xr.DataArray:
        assert (file_path, group_path) == ("original.itws", "/checkpoint")
        calls.append("original")
        return data

    original_source = _RevisionCheckpointSource(
        "original.itws", "/checkpoint", read_checkpoint
    )
    revision_id = registry.add(source=original_source)
    assert registry.has_data(revision_id)
    assert not calls
    resolved = registry.resolve_data(revision_id)
    resolved.values[:] = -1
    resolved.attrs["nested"]["value"] = 2
    xr.testing.assert_identical(registry.resolve_data(revision_id), data)
    assert calls == ["original"]

    replacement = data + 10

    def read_replacement(
        file_path: str, group_path: str, _load_data: bool
    ) -> xr.DataArray:
        assert (file_path, group_path) == ("saved.itws", "/saved-checkpoint")
        calls.append("replacement")
        return replacement

    saved_source = _RevisionCheckpointSource(
        "saved.itws", "/saved-checkpoint", read_replacement
    )
    registry.bind_checkpoint_source(revision_id, saved_source)
    assert calls == ["original"]
    xr.testing.assert_identical(registry.resolve_data(revision_id), replacement)
    assert calls == ["original", "replacement"]
    checkpoint = registry.get(revision_id).checkpoint
    assert checkpoint.source is saved_source


def test_immutable_checkpoint_provider_keeps_array_reads_lazy() -> None:
    registry = _ProvenanceRevisionStore()
    reads = []

    def _read_values():
        reads.append(True)
        return np.arange(6.0).reshape(2, 3)

    def _open_checkpoint(*_args):
        return xr.DataArray(
            da.from_delayed(dask.delayed(_read_values)(), shape=(2, 3), dtype=float),
            dims=("x", "eV"),
            name="intensity",
        )

    revision_id = registry.add(
        source=_RevisionCheckpointSource(
            "immutable.itws", "/objects/checkpoint", _open_checkpoint
        ),
    )
    resolved = registry.resolve_data(revision_id)
    assert isinstance(resolved.data, da.Array)
    assert not reads
    np.testing.assert_array_equal(resolved.compute(), np.arange(6.0).reshape(2, 3))
    assert reads == [True]


@pytest.mark.parametrize(
    ("entries", "error", "message"),
    [
        ({}, TypeError, "must be a list"),
        ([None], TypeError, "must be an object"),
        ([{}], ValueError, "has no ID"),
        ([{"revision_id": 2}], ValueError, "has no ID"),
        (
            [{"revision_id": "source", "checkpoint_object_id": "other"}],
            ValueError,
            "not canonical",
        ),
        (
            [{"revision_id": "source", "primary_revision_id": []}],
            TypeError,
            "primary reference",
        ),
        ([{"revision_id": "source", "source_owner_uid": 2}], TypeError, "source owner"),
        (
            [{"revision_id": "source", "provenance_spec": {"kind": "unknown"}}],
            ValueError,
            None,
        ),
    ],
)
def test_revision_restore_rejects_malformed_metadata_without_reading_data(
    entries, error, message, monkeypatch
) -> None:
    def forbid_checkpoint_read(*args):
        pytest.fail("metadata validation must not read revision checkpoints")

    monkeypatch.setattr(
        workspace_revisions, "_read_revision_checkpoint", forbid_checkpoint_read
    )
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, dict) and entry.get("revision_id") == "source":
                entry.setdefault("checkpoint_object_id", "revision-source")
    registry = _ProvenanceRevisionStore()
    with pytest.raises(error, match=message):
        workspace_revisions.restore_revision_store(
            registry, {"provenance_revisions": entries}, "missing.itws"
        )
    assert registry.revision_ids == frozenset()


def test_restore_checks_compact_producer_cycles_before_publishing():
    def recipe(*inputs):
        return script(
            start_label="Compute result", active_name="result", script_inputs=inputs
        )

    def reference(name, revision):
        return ScriptInput(name=name, revision_id=revision)

    def import_recipe(revision, spec):
        entry = {
            "revision_id": revision,
            "provenance_spec": spec.model_dump(mode="json"),
        }
        workspace_revisions.restore_revision_store(
            store, {"provenance_revisions": [entry]}, "incoming.itws"
        )

    # An unavailable producer is allowed until a later import supplies its recipe.
    store = _ProvenanceRevisionStore()
    import_recipe("A", recipe(reference("missing", "B")))
    # Inline history needs no producer lookup. A bare revision reference
    # must have a distinct input even when its data are unavailable.
    with pytest.raises(ValueError, match="Cycle"):
        import_recipe("saved", recipe(reference("checkpoint", "saved")))
    import_recipe(
        "saved",
        recipe(
            ScriptInput(name="checkpoint", revision_id="raw"),
            ScriptInput(
                name="inline",
                revision_id="saved",
                provenance_spec=full_data(),
            ),
        ),
    )
    nested = ScriptInput(
        name="inline", provenance_spec=recipe(reference("source", "A"))
    )
    with pytest.raises(ValueError, match="Cycle"):
        import_recipe("B", recipe(nested))
    assert store.revision_ids == {"A", "saved"}


def test_recipe_only_revision_roundtrip_preserves_unavailable_inputs() -> None:
    registry = _ProvenanceRevisionStore()
    recipe = script(
        ScriptCodeOperation(label="Derived", code="derived = data + 1"),
        start_label="Unavailable data",
        script_inputs=(
            ScriptInput(name="data", revision_id="missing-source"),
            ScriptInput(name="other", revision_id="missing-source"),
        ),
    )
    revision_id = registry.add(
        spec=recipe,
        primary_revision_id="missing-prior",
    )
    records = registry.reachable([revision_id])
    manifest = {
        "provenance_revisions": [
            workspace_revisions.revision_manifest_entry(record) for record in records
        ]
    }
    assert workspace_revisions.revision_object_writes(registry, records) == ()
    restored = _ProvenanceRevisionStore()
    workspace_revisions.restore_revision_store(restored, manifest, "missing.itws")
    workspace_revisions.restore_revision_store(restored, manifest, "missing.itws")
    workspace_revisions.bind_saved_revision_sources(restored, manifest, "saved.itws")
    workspace_revisions.bind_saved_revision_sources(
        restored,
        {
            "provenance_revisions": [
                {"revision_id": "missing", "checkpoint_object_id": "revision-missing"}
            ]
        },
        "saved.itws",
    )
    assert restored.revision_ids == frozenset({revision_id})
    assert restored.get(revision_id).provenance_spec == recipe
    assert not restored.has_data(revision_id)
    with pytest.raises(ValueError, match="has no data checkpoint"):
        restored.resolve_data(revision_id)
    with pytest.raises(ValueError, match="without a data checkpoint"):
        restored.bind_checkpoint_source(
            revision_id,
            _RevisionCheckpointSource("saved.itws", "/checkpoint", lambda *_args: None),
        )


def test_provenance_revision_workspace_roundtrip_is_lazy_and_retains_objects(
    tmp_path, monkeypatch
) -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"private coordinate": ("x", [1.0, 2.0])},
        name="original",
        attrs={"nested": {"value": [1, 2]}},
    )
    first = registry.add(data, full_data())
    second = registry.add(data + 10, primary_revision_id=first)
    records = registry.reachable([second])
    manifest = _manifest()
    manifest["provenance_revisions"] = [
        workspace_revisions.revision_manifest_entry(record) for record in records
    ]
    path = tmp_path / "revisions.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        workspace_storage._write_workspace_generation(
            store,
            workspace_storage._WorkspaceGenerationPlan(
                manifest=manifest,
                objects=workspace_revisions.revision_object_writes(registry, records),
            ),
            compression_mode="none",
        )
        restored = _ProvenanceRevisionStore()

        def forbid_read(*_args, **_kwargs):
            pytest.fail("Unexpected workspace checkpoint read")

        with monkeypatch.context() as patch:
            patch.setattr(workspace_arrays, "open_workspace_dataset", forbid_read)
            patch.setattr(workspace_arrays, "load_workspace_dataset", forbid_read)
            workspace_revisions.restore_revision_store(restored, manifest, path)
            assert restored.has_data(first)
            writes = workspace_revisions.revision_object_writes(
                restored, restored.reachable([second])
            )
        assert all(
            item.dataset is None and item.source_file == str(path) for item in writes
        )
        # Rebuilding needs the values of this one scan. Compare them directly
        # without constructing a lazy array or retaining it in the registry.
        item = ScriptInput(name="scan", provenance_spec=full_data())
        with monkeypatch.context() as patch:
            patch.setattr(workspace_arrays, "open_workspace_dataset", forbid_read)
            assert (
                restored.capture_rebuilt_input(restored.stage(), data, item, first)
                == first
            )
        assert not restored._data
        xr.testing.assert_identical(restored.resolve_data(first).compute(), data)
        assert store.manifest_revision_object_ids(manifest) == {
            record.checkpoint_object_id for record in records
        }
        assert store.collect_garbage(max_objects=10) == 0
        with store.read_session() as h5_file:
            assert all(
                store.object_path(record.checkpoint_object_id) in h5_file
                for record in records
            )
        saved = store.current_generation().manifest
        assert saved["provenance_revisions"] == manifest["provenance_revisions"]
        destination = tmp_path / "copy.itws"
        with workspace_store.WorkspaceStore(destination, create=True) as copy_store:
            workspace_storage._write_workspace_generation(
                copy_store,
                workspace_storage._WorkspaceGenerationPlan(
                    manifest=manifest, objects=writes
                ),
                compression_mode="none",
            )
            copy_registry = _ProvenanceRevisionStore()
            workspace_revisions.restore_revision_store(
                copy_registry, manifest, destination
            )
            xr.testing.assert_identical(
                copy_registry.resolve_data(first).compute(), data
            )
            old_checkpoint_reader = workspace_revisions._read_revision_checkpoint

            def _read_only_new_location(path, group, load_data):
                assert path == str(destination)
                return old_checkpoint_reader(path, group, load_data)

            monkeypatch.setattr(
                workspace_revisions,
                "_read_revision_checkpoint",
                _read_only_new_location,
            )
            workspace_revisions.bind_saved_revision_sources(
                restored, manifest, destination
            )
            xr.testing.assert_identical(
                restored.resolve_data(second).compute(), data + 10
            )
        workspace_storage._compact_workspace_store(store)
        xr.testing.assert_identical(restored.resolve_data(first).compute(), data)
        with store.read_session() as h5_file:
            assert all(
                store.object_path(record.checkpoint_object_id) in h5_file
                for record in records
            )


def test_workspace_trust_covers_historical_revision_recipes() -> None:
    registry = _ProvenanceRevisionStore()
    recipe = script(
        ScriptCodeOperation(label="Historic", code="derived = data + 1"),
        start_label="Historic source",
    )
    first = registry.add(spec=recipe)
    second = registry.add(primary_revision_id=first)
    manifest = _manifest()
    manifest["provenance_revisions"] = [
        workspace_revisions.revision_manifest_entry(record)
        for record in registry.reachable([second])
    ]
    baseline = workspace_code_trust_manifest(manifest).canonical_bytes()
    assert b"revisions/" in baseline
    manifest["provenance_revisions"][0]["provenance_spec"] = script(
        ScriptCodeOperation(label="Changed", code="derived = data + 2"),
        start_label="Changed source",
    ).model_dump(mode="json")
    assert workspace_code_trust_manifest(manifest).canonical_bytes() != baseline


def test_revision_reimport_normalizes_metadata_and_compares_nan_values() -> None:
    registry = _ProvenanceRevisionStore()
    owner_snapshot = "old-owner"
    spec = script(
        start_label="Shift",
        active_name="shifted",
        primary_input="data",
        script_inputs=(
            ScriptInput(
                name="data", revision_id="source", node_snapshot_token=owner_snapshot
            ),
            ScriptInput(name="shift", revision_id="shift-source"),
        ),
        steps=(
            ReplayStep(
                operation=ShiftFromInputOperation(along="x"),
                input_bindings={"shift": "shift"},
            ),
        ),
    )

    def _forbid_checkpoint_read(*_args) -> xr.DataArray:
        raise AssertionError("metadata normalization read immutable data")

    source = _RevisionCheckpointSource(
        "immutable.itws", "/checkpoint", _forbid_checkpoint_read
    )
    revision_id = registry.add(
        spec=spec,
        source=source,
        primary_revision_id="prior",
        source_owner_uid="owner",
    )
    record = registry.get(revision_id)
    entry = workspace_revisions.revision_manifest_entry(record)
    assert entry["provenance_spec"]["script_inputs"][0]["node_snapshot_token"] is None
    manifest = json.loads(json.dumps({"provenance_revisions": [entry]}))
    workspace_revisions.restore_revision_store(registry, manifest, "unused.itws")
    assert registry.get(revision_id).checkpoint.source is source
    assert registry.get(revision_id).provenance_spec == registry.normalize_provenance(
        spec
    )
    assert spec.script_inputs[0].node_snapshot_token == owner_snapshot

    manifest["provenance_revisions"][0]["provenance_spec"]["steps"][0]["operation"][
        "cval"
    ] = 0.0
    with pytest.raises(
        ValueError, match="Conflicting workspace provenance revision ID"
    ):
        workspace_revisions.restore_revision_store(registry, manifest, "unused.itws")


def test_revision_save_as_evicts_cache_and_survives_original_file_removal(
    tmp_path,
) -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0], dims="x", name="source")
    revision_id = registry.add(data, source_owner_uid="owner")
    records = registry.reachable([revision_id])
    manifest = _manifest()
    manifest["provenance_revisions"] = [
        workspace_revisions.revision_manifest_entry(record) for record in records
    ]
    original = tmp_path / "original.itws"
    destination = tmp_path / "destination.itws"
    with workspace_store.WorkspaceStore(original, create=True) as store:
        workspace_storage._write_workspace_generation(
            store,
            workspace_storage._WorkspaceGenerationPlan(
                manifest=manifest,
                objects=workspace_revisions.revision_object_writes(registry, records),
            ),
            compression_mode="none",
        )
        workspace_revisions.bind_saved_revision_sources(registry, manifest, original)
        assert revision_id not in registry._data
        xr.testing.assert_identical(registry.resolve_data(revision_id).compute(), data)
        assert revision_id in registry._data
        with workspace_store.WorkspaceStore(destination, create=True) as target:
            workspace_storage._write_workspace_generation(
                target,
                workspace_storage._WorkspaceGenerationPlan(
                    manifest=manifest,
                    objects=workspace_revisions.revision_object_writes(
                        registry, registry.reachable([revision_id])
                    ),
                ),
                compression_mode="none",
            )
            workspace_revisions.bind_saved_revision_sources(
                registry, manifest, destination
            )
            assert revision_id not in registry._data
    original.unlink()
    xr.testing.assert_identical(registry.resolve_data(revision_id).compute(), data)
    restored = _ProvenanceRevisionStore()
    workspace_revisions.restore_revision_store(restored, manifest, destination)
    assert restored.get(revision_id).source_owner_uid == "owner"


def test_revision_retention_preserves_unavailable_input_references() -> None:
    registry = _ProvenanceRevisionStore()
    current = registry.add(
        xr.DataArray([1.0], dims="x"),
        spec=script(
            start_label="Unavailable",
            script_inputs=(
                ScriptInput(name="unavailable", revision_id="missing-input"),
            ),
        ),
        primary_revision_id="missing-prior",
    )
    records = registry.reachable([current])
    assert len(records) == 1
    assert records[0].provenance_spec.replay_inputs[0].revision_id == "missing-input"
    assert records[0].primary_revision_id == "missing-prior"
    registry.discard_unreachable([current])
    assert registry.has_data(current)
    assert not registry.has_data("missing-input")
    with pytest.raises(KeyError, match="missing-input"):
        registry.resolve_data("missing-input")


def test_revision_retention_includes_tool_inputs_and_current_role_caches(
    manager_context,
):
    from erlab.interactive.utils import ToolWindow

    data = xr.DataArray(np.ones((2, 3)), dims=("x", "y"))
    with manager_context() as manager:
        parent = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        tool = ToolWindow()
        tool.set_script_inputs((ScriptInput(name="data"),), primary_input="data")
        uid = manager.add_childtool(tool, script_inputs={"data": parent}, show=False)
        node = manager._node_for_target(uid)
        registry = manager._provenance_revisions
        current, displayed, stale, nested_id, tool_id, leased = (
            registry.add(data) for _ in range(6)
        )
        nested = script(
            start_label="Nested",
            active_name="inner",
            primary_input="inner",
            script_inputs=(ScriptInput(name="inner", revision_id=nested_id),),
        )
        tool.set_script_inputs(
            (
                ScriptInput(
                    name="data",
                    revision_id=tool_id,
                    provenance_spec=nested.model_dump(mode="json"),
                ),
            ),
            primary_input="data",
        )
        node.restore_revision_bindings(
            (
                current,
                {
                    "displayed": (node.snapshot_token_for_role("displayed"), displayed),
                    "source": ("superseded", stale),
                },
            )
        )
        expected = {
            current,
            displayed,
            nested_id,
            tool_id,
            *manager._node_for_target(parent).active_revision_ids(),
        }
        with registry.retain((leased,)):
            assert workspace_revisions.retained_revision_ids(manager) == expected | {
                leased
            }
        retained = workspace_revisions.retained_revision_ids(manager)
        assert retained == expected
        registry.discard_unreachable(retained)
        assert stale not in registry
        assert leased not in registry


@pytest.mark.parametrize("factory", [full_data, public_data, selection])
def test_revision_normalizes_legacy_source_kind_with_stored_python(factory) -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0], dims="x")
    source_id = registry.add(data)
    code = "derived = derived + 1"
    legacy = factory(ScriptCodeOperation(label="Legacy", code=code))
    normalized = registry.normalize_provenance(
        legacy, replay_source_revision_id=source_id
    )
    assert normalized is not None
    assert normalized.kind == "script"
    assert normalized.root_input.revision_id == source_id
    assert normalized.steps[-1].operation.code == code
    from erlab.interactive._code_trust import (
        issue_execution_capability,
        new_document_trust,
    )

    def _authorize(entries):
        return issue_execution_capability(new_document_trust(), entries)[1]

    xr.testing.assert_identical(
        replay_script_provenance(normalized, {"data": data}, authorize=_authorize),
        data + 1,
    )


def test_provenance_revision_migrates_only_the_known_legacy_owner_seed() -> None:
    registry = _ProvenanceRevisionStore()
    nested_snapshot = "unknown-nested-owner"
    owner_snapshot = "known-owner"
    nested = script(
        ScriptCodeOperation(label="Inner", code="derived = inner + 1"),
        start_label="Inner source",
        script_inputs=(ScriptInput(name="inner", node_snapshot_token=nested_snapshot),),
    )
    spec = script(
        ScriptCodeOperation(label="Outer", code="derived = outer + 1"),
        start_label="Outer source",
        script_inputs=(
            ScriptInput(
                name="outer",
                node_snapshot_token=owner_snapshot,
                provenance_spec=nested.model_dump(mode="json"),
            ),
        ),
    )
    reads = 0

    def _read_immutable_legacy_seed(*_args) -> xr.DataArray:
        nonlocal reads
        reads += 1
        return xr.DataArray([1.0, 2.0], dims="x")

    seed_id = registry.add(
        source=_RevisionCheckpointSource(
            "immutable.itws", "/checkpoint", _read_immutable_legacy_seed
        )
    )
    frozen = registry.normalize_provenance(spec, replay_source_revision_id=seed_id)
    assert frozen is not None
    assert reads == 0
    seed_id = frozen.script_inputs[0].revision_id
    assert seed_id is not None
    assert spec.script_inputs[0].revision_id is None
    inner = frozen.script_inputs[0].parsed_provenance_spec()
    assert inner is not None
    assert inner.script_inputs[0].revision_id is None
    assert inner.script_inputs[0].node_snapshot_token is None
    assert frozen.script_inputs[0].node_snapshot_token is None
    result = registry.add(
        xr.DataArray([10.0, 20.0], dims="x"),
        frozen,
    )
    assert {record.revision_id for record in registry.reachable([result])} == {
        result,
        seed_id,
    }
    np.testing.assert_array_equal(registry.resolve_data(seed_id), [1.0, 2.0])
    assert reads == 1
    record = registry.get(result)
    assert record is not None
    entry = workspace_revisions.revision_manifest_entry(record)
    assert entry["provenance_spec"]["script_inputs"][0]["revision_id"] == seed_id
    assert "replay_source_revision_id" not in entry
    manifest = {
        "provenance_revisions": [
            workspace_revisions.revision_manifest_entry(record)
            for record in registry.reachable([result])
        ]
    }
    workspace_revisions.restore_revision_store(registry, manifest, "unused.itws")


@pytest.mark.parametrize(
    "operation", [None, IselOperation(kwargs={"x": slice(1, None)})]
)
def test_provenance_revision_normalizes_live_source_to_exact_named_input(
    operation,
) -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0, 3.0], dims="x", coords={"x": [2.0, 4.0, 8.0]})
    seed_id = registry.add(data)
    legacy = full_data() if operation is None else full_data(operation)
    normalized = registry.normalize_provenance(
        legacy, replay_source_revision_id=seed_id
    )
    assert normalized is not None
    assert normalized.replay_primary_input == "data"
    assert normalized.root_input.revision_id == seed_id
    assert normalized.root_input.node_snapshot_token is None
    expected = data if operation is None else data.isel(x=slice(1, None))
    xr.testing.assert_identical(
        replay_script_provenance(normalized, {"data": data}), expected
    )
    assert registry.normalize_provenance(normalized) == normalized


def test_provenance_revision_names_implicit_script_source() -> None:
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray([1.0, 2.0], dims="x")
    seed_id = registry.add(data)
    legacy = script(
        start_label="Legacy source",
        seed_code="derived = data + 1",
        active_name="derived",
    )
    normalized = registry.normalize_provenance(
        legacy, replay_source_revision_id=seed_id
    )
    assert normalized is not None
    assert normalized.seed_code == legacy.seed_code
    assert [(item.name, item.revision_id) for item in normalized.script_inputs] == [
        ("data", seed_id)
    ]
    from erlab.interactive._code_trust import (
        issue_execution_capability,
        new_document_trust,
    )

    def _authorize(entries):
        return issue_execution_capability(new_document_trust(), entries)[1]

    xr.testing.assert_identical(
        replay_script_provenance(normalized, {"data": data}, authorize=_authorize),
        data + 1,
    )


def test_workspace_file_access_retry_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    waits = 0
    failed_attempts = 0

    def _temporarily_blocked() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise BlockingIOError(errno.EAGAIN, "busy")
        return "opened"

    def _waited() -> None:
        nonlocal waits
        waits += 1

    def _failed() -> None:
        nonlocal failed_attempts
        failed_attempts += 1

    monkeypatch.setattr(workspace_store.time, "sleep", lambda _delay: None)
    assert (
        workspace_store._wait_for_hdf5_access(
            _temporarily_blocked,
            on_wait=_waited,
            before_attempt=_waited,
            after_failed_attempt=_failed,
        )
        == "opened"
    )
    assert attempts == 2
    assert waits == 3
    assert failed_attempts == 1

    attempts = 0
    waits = 0
    assert (
        workspace_store._retry_file_access(_temporarily_blocked, on_wait=_waited)
        == "opened"
    )
    assert attempts == 2
    assert waits == 1

    permission_error = PermissionError(errno.EACCES, "denied")
    monkeypatch.setattr(workspace_store, "_FILE_ACCESS_RETRY_DELAYS", ())
    with pytest.raises(PermissionError, match="denied"):
        workspace_store._retry_file_access(
            lambda: (_ for _ in ()).throw(permission_error)
        )

    with pytest.raises(OSError, match="invalid"):
        workspace_store._wait_for_hdf5_access(
            lambda: (_ for _ in ()).throw(OSError(errno.EINVAL, "invalid"))
        )


def test_workspace_store_requires_manifest_text_and_checksum(tmp_path) -> None:
    with h5py.File(tmp_path / "malformed.itws", "w") as group:
        with pytest.raises(ValueError, match="no manifest"):
            workspace_store.WorkspaceStore._read_manifest(group)

        group.create_group("manifest")
        with pytest.raises(ValueError, match="not a dataset"):
            workspace_store.WorkspaceStore._read_manifest(group)

        del group["manifest"]
        group.create_dataset("manifest", data=[b"{}"])
        with pytest.raises(ValueError, match="not text"):
            workspace_store.WorkspaceStore._read_manifest(group)

        del group["manifest"]
        dataset = group.create_dataset("manifest", data=b"{}")
        dataset.attrs["sha256"] = "wrong"
        with pytest.raises(ValueError, match="checksum"):
            workspace_store.WorkspaceStore._read_manifest(group)


@pytest.mark.parametrize(
    ("manifest", "reason"),
    [
        ([], "not an object"),
        ({"schema_version": 4, "nodes": []}, "unsupported schema"),
        ({"schema_version": 5, "nodes": {}}, "not a list"),
        ({"schema_version": 5, "nodes": [None]}, "not an object"),
        ({"schema_version": 5, "nodes": [{}]}, "no payload object"),
        (
            {
                "schema_version": 5,
                "nodes": [{"payload_object_id": "data", "payload_path": "/bad"}],
            },
            "not canonical",
        ),
    ],
)
def test_workspace_store_manifest_validation_contract(
    tmp_path, manifest, reason
) -> None:
    raw = json.dumps(manifest).encode()
    with h5py.File(tmp_path / "invalid.itws", "w") as group:
        dataset = group.create_dataset("manifest", data=raw)
        dataset.attrs["sha256"] = hashlib.sha256(raw).hexdigest().encode()
        with pytest.raises(ValueError, match=reason):
            workspace_store.WorkspaceStore._read_manifest(group)


def test_workspace_store_value_validation_and_closed_state(
    tmp_path,
) -> None:
    path = tmp_path / "workspace.itws"
    with pytest.raises(ValueError, match="only when create is true"):
        workspace_store.WorkspaceStore(path, workspace_id="invalid")
    for object_id in ("", ".", "..", "nested/object", "\x00"):
        with pytest.raises(ValueError, match="one path component"):
            workspace_store.WorkspaceStore.object_path(object_id)

    assert workspace_store.WorkspaceStore.manifest_extension_object_ids(
        {
            "embedded_extension_sources": [
                {"object_id": ""},
                {"object_id": "."},
                {"object_id": ".."},
                {"object_id": "nested/object"},
                {"object_id": "\x00"},
                {
                    "script_name": "valid.py",
                    "source_hash": "a" * 64,
                    "object_id": f"extension-source-{'a' * 64}",
                },
                {"future": {"sources": [{"object_id": "extension-nested"}]}},
            ]
        }
    ) == {f"extension-source-{'a' * 64}"}

    store = workspace_store.WorkspaceStore(path, create=True)
    store.close()
    assert workspace_store.WorkspaceStore.active(path) is None
    with pytest.raises(RuntimeError, match="closed"):
        _ = store.h5_file
    with pytest.raises(RuntimeError, match="no readable handle"):
        _ = store.read_h5_file
    with pytest.raises(RuntimeError, match="closed"), store.read_session():
        pass
    with pytest.raises(RuntimeError, match="closed"):
        store.require_current_path()
    with pytest.raises(RuntimeError, match="closed"):
        store.replace_from(path, lambda _source, _target: None)


def test_workspace_store_rebinds_only_existing_legacy_payloads(tmp_path) -> None:
    path = tmp_path / "workspace.itws"

    class _Reader:
        def __init__(self, legacy_group_path: str | None) -> None:
            self.legacy_group_path = legacy_group_path
            self.object_ids: list[str] = []

        def _rebind_legacy_group_to_object(self, object_id: str) -> None:
            self.object_ids.append(object_id)

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP].create_group(
                "payload"
            )
        matching = _Reader("/legacy/tool")
        unrelated = _Reader("/other/tool")
        store.register_reader(matching)
        store.register_reader(unrelated)

        store.rebind_legacy_readers({"/legacy/tool": "payload"})
        assert matching.object_ids == ["payload"]
        assert unrelated.object_ids == []

        with pytest.raises(KeyError, match="missing"):
            store.rebind_legacy_readers({"/legacy/tool": "missing"})
        assert matching.object_ids == ["payload"]


@pytest.mark.parametrize("target_exists", [False, True])
def test_workspace_rebinding_validates_targets_without_attached_readers(
    tmp_path, target_exists
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        if target_exists:
            with store.write_session() as h5_file:
                h5_file.require_group(store.object_path("payload"))
            store.rebind_legacy_readers({"/legacy": "payload"})
        else:
            with pytest.raises(KeyError, match="payload"):
                store.rebind_legacy_readers({"/legacy": "payload"})


def test_workspace_validated_legacy_rebinding_does_not_open_file(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "workspace.itws"
    dataset = xr.Dataset({"data": ("x", np.arange(4.0))})
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            workspace_arrays._write_workspace_dataset_group_to_file(
                h5_file, "/legacy", dataset, compression_mode="none"
            )
            h5_file[store.object_path("payload")] = h5_file["legacy"]
        reader = workspace_arrays.WorkspaceFileManager(path, group_path="/legacy")
        try:
            with reader.read_session() as h5_file:
                assert "legacy" in h5_file.groups
            with monkeypatch.context() as patch:
                patch.setattr(
                    store,
                    "read_session",
                    lambda: pytest.fail("Validated rebinding must not read the file"),
                )
                store.rebind_legacy_readers({"/legacy": "payload"}, validate=False)
            assert reader.legacy_group_path is None
            assert reader._group_path == store.object_path("payload")
            assert store.leased_object_ids == {"payload"}
            with reader.read_session() as h5_file:
                values = (
                    h5_file.groups[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
                    .groups["payload"]
                    .variables["data"][:]
                )
            np.testing.assert_array_equal(values, dataset["data"].values)
        finally:
            reader.close()


def test_workspace_reader_attachment_does_not_block_legacy_rebinding(
    monkeypatch, tmp_path
) -> None:
    import contextlib

    path = tmp_path / "workspace.itws"
    attachment_started = threading.Event()
    store_locked = threading.Event()
    attachment_waiting = threading.Event()
    readers = []
    errors: list[BaseException] = []

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            h5_file.require_group(workspace_store.WorkspaceStore.object_path("payload"))
        legacy = workspace_arrays.WorkspaceFileManager(path, group_path="/legacy")
        original_attach = workspace_arrays.WorkspaceFileManager._attach_store
        original_read_session = store.read_session
        original_lock = store.lock

        class _ObservedStoreLock:
            def __enter__(self):
                if threading.current_thread() is attachment_thread:
                    attachment_waiting.set()
                if not original_lock.acquire(timeout=2):
                    raise TimeoutError("Reader attachment blocked legacy rebinding")
                return self

            def __exit__(self, *_args):
                original_lock.release()

        def _attach(reader, target):
            attachment_started.set()
            if not store_locked.wait(2):
                raise TimeoutError("Legacy rebinding did not acquire the store lock")
            original_attach(reader, target)

        @contextlib.contextmanager
        def _read_session(*args, **kwargs):
            if threading.current_thread() is rebind_thread:
                store_locked.set()
                if not attachment_waiting.wait(2):
                    raise TimeoutError(
                        "Reader attachment did not request the store lock"
                    )
            with original_read_session(*args, **kwargs) as h5_file:
                yield h5_file

        def _new_reader():
            try:
                readers.append(
                    workspace_arrays.WorkspaceFileManager(path, group_path="/other")
                )
            except BaseException as exc:
                errors.append(exc)

        def _rebind():
            try:
                store.rebind_legacy_readers({"/legacy": "payload"})
            except BaseException as exc:
                errors.append(exc)

        attachment_thread = threading.Thread(target=_new_reader)
        rebind_thread = threading.Thread(target=_rebind)
        with monkeypatch.context() as patch:
            patch.setattr(
                workspace_arrays.WorkspaceFileManager, "_attach_store", _attach
            )
            patch.setattr(store, "_lock", _ObservedStoreLock())
            patch.setattr(store, "read_session", _read_session)
            attachment_thread.start()
            try:
                assert attachment_started.wait(2)
                rebind_thread.start()
            finally:
                attachment_thread.join(3)
                if rebind_thread.ident is not None:
                    rebind_thread.join(3)
                store_locked.set()
                attachment_waiting.set()
        assert not attachment_thread.is_alive()
        assert not rebind_thread.is_alive()
        assert not errors
        assert legacy._object_id == "payload"
        assert len(readers) == 1
        assert readers[0]._store is store
        assert readers[0] in store._readers
        readers[0].close()
        legacy.close()


def test_workspace_reader_rejects_store_closed_before_attachment(
    monkeypatch, tmp_path
) -> None:
    path = tmp_path / "workspace.itws"
    store = workspace_store.WorkspaceStore(path, create=True)
    attachment_started = threading.Event()
    finish_attachment = threading.Event()
    original_attach = workspace_arrays.WorkspaceFileManager._attach_store
    errors: list[BaseException] = []

    def _attach(reader, target):
        attachment_started.set()
        if not finish_attachment.wait(2):
            raise TimeoutError("Reader attachment was not released")
        original_attach(reader, target)

    def _new_reader():
        try:
            workspace_arrays.WorkspaceFileManager(path)
        except BaseException as exc:
            errors.append(exc)

    with monkeypatch.context() as patch:
        patch.setattr(workspace_arrays.WorkspaceFileManager, "_attach_store", _attach)
        reader_thread = threading.Thread(target=_new_reader)
        reader_thread.start()
        try:
            assert attachment_started.wait(2)
            store.close()
        finally:
            finish_attachment.set()
            reader_thread.join(3)
            store.close()
    assert not reader_thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert str(errors[0]) == "Workspace store closed before reader attachment"
    reader = workspace_arrays.WorkspaceFileManager(path)
    try:
        with reader.read_session() as h5_file:
            assert h5_file.attrs[_persistence_constants.WORKSPACE_ID_ATTR]
    finally:
        reader.close()


def test_workspace_recovery_does_not_block_reader_attachment(
    monkeypatch, tmp_path
) -> None:
    path = tmp_path / "workspace.itws"
    recovery_started = threading.Event()
    attachment_waiting = threading.Event()
    errors: list[BaseException] = []
    readers = []
    original_path_lock = workspace_arrays._workspace_file_lock(path)
    original_path_check = workspace_storage._workspace_path_is_itws

    class _ObservedPathLock:
        def __enter__(self):
            if threading.current_thread() is attachment_thread:
                attachment_waiting.set()
            if not original_path_lock.acquire(timeout=2):
                raise TimeoutError("Workspace recovery blocked reader attachment")
            return self

        def __exit__(self, *_args):
            original_path_lock.release()

        def acquire(self, *args, **kwargs):
            return original_path_lock.acquire(*args, **kwargs)

        def release(self):
            original_path_lock.release()

    def _path_check(fname):
        if threading.current_thread() is recovery_thread:
            recovery_started.set()
            if not attachment_waiting.wait(2):
                raise TimeoutError("Reader attachment did not request the path lock")
        return original_path_check(fname)

    def _recover():
        try:
            workspace_storage._recover_workspace_transactions(path)
        except BaseException as exc:
            errors.append(exc)

    def _new_reader():
        try:
            readers.append(workspace_arrays.WorkspaceFileManager(path))
        except BaseException as exc:
            errors.append(exc)

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            h5_file.create_group("__itws_pending_orphan")
        recovery_thread = threading.Thread(target=_recover)
        attachment_thread = threading.Thread(target=_new_reader)
        with monkeypatch.context() as patch:
            observed_lock = _ObservedPathLock()
            patch.setattr(
                workspace_arrays, "_workspace_file_lock", lambda _path: observed_lock
            )
            patch.setattr(workspace_storage, "_workspace_path_is_itws", _path_check)
            recovery_thread.start()
            try:
                assert recovery_started.wait(2)
                attachment_thread.start()
                attachment_thread.join(3)
                recovery_thread.join(3)
            finally:
                attachment_waiting.set()
                recovery_thread.join(3)
                if attachment_thread.ident is not None:
                    attachment_thread.join(3)
        assert not attachment_thread.is_alive()
        assert not recovery_thread.is_alive()
        assert not errors
        assert len(readers) == 1
        assert readers[0]._store is store
        with store.read_session() as h5_file:
            assert "__itws_pending_orphan" not in h5_file
        readers[0].close()


def test_workspace_pending_reader_owns_historical_payload_before_gc(
    monkeypatch, tmp_path
) -> None:
    path = tmp_path / "workspace.itws"
    historical_path = workspace_store.WorkspaceStore.object_path("historical")
    values = np.arange(4.0)
    with workspace_store.WorkspaceStore(path, create=True) as previous:
        with previous.write_session() as h5_file:
            workspace_arrays._write_workspace_dataset_group_to_file(
                h5_file,
                historical_path,
                xr.Dataset({_IMAGE: ("x", values)}),
                compression_mode="none",
            )
            _add_image(h5_file, "current")
        previous.publish(_manifest("historical"))
        previous.publish(_manifest("current"))
        previous.publish(_manifest("current"))

    reader = workspace_arrays.WorkspaceFileManager(
        path, object_id="historical", group_path=historical_path
    )
    original_attach = workspace_arrays.WorkspaceFileManager._attach_store
    attachment_started = threading.Event()
    finish_attachment = threading.Event()
    collector_waiting = threading.Event()
    collection_finished = threading.Event()
    collection_blocked: list[bool] = []
    errors: list[BaseException] = []
    stores = []

    def _attach(pending_reader, target):
        stores.append(target)
        attachment_started.set()
        if not finish_attachment.wait(2):
            raise TimeoutError("Pending reader attachment was not released")
        original_attach(pending_reader, target)

    def _open_store():
        try:
            workspace_store.WorkspaceStore(path)
        except BaseException as exc:
            errors.append(exc)

    def _collect():
        try:
            stores[0].collect_garbage(max_objects=10)
        except BaseException as exc:
            errors.append(exc)
        finally:
            collection_finished.set()

    opening_thread = threading.Thread(target=_open_store)
    collector_thread = threading.Thread(target=_collect)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                workspace_arrays.WorkspaceFileManager, "_attach_store", _attach
            )
            opening_thread.start()
            assert attachment_started.wait(2)
            store = stores[0]
            original_lock = store.lock

            class _ObservedStoreLock:
                def __enter__(self):
                    acquired = original_lock.acquire(blocking=False)
                    if (
                        threading.current_thread() is collector_thread
                        and not collection_blocked
                    ):
                        collection_blocked.append(not acquired)
                        collector_waiting.set()
                    if not acquired and not original_lock.acquire(timeout=2):
                        raise TimeoutError("Pending reader attachment did not finish")
                    return self

                def __exit__(self, *_args):
                    original_lock.release()

                def __getattr__(self, name):
                    return getattr(original_lock, name)

            observed_lock = _ObservedStoreLock()
            patch.setattr(store, "_lock", observed_lock)
            patch.setattr(
                store, "_access_condition", threading.Condition(observed_lock)
            )
            collector_thread.start()
            assert collector_waiting.wait(2)
            # If publication released the store lock early, finish collection
            # before attachment so the historical data loss is deterministic.
            if not collection_blocked[0]:
                assert collection_finished.wait(2)
            finish_attachment.set()
            opening_thread.join(3)
            collector_thread.join(3)
        assert not opening_thread.is_alive()
        assert not collector_thread.is_alive()
        assert not errors
        assert reader._store is stores[0]
        with reader.read_session() as h5_file:
            actual = (
                h5_file.groups[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
                .groups["historical"]
                .variables[_IMAGE][:]
            )
        np.testing.assert_array_equal(actual, values)
    finally:
        finish_attachment.set()
        if opening_thread.ident is not None:
            opening_thread.join(3)
        if collector_thread.ident is not None:
            collector_thread.join(3)
        reader.close()
        for store in stores:
            store.close()


def test_workspace_compaction_allows_missing_optional_extension_source(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    source_hash = "a" * 64
    manifest = {
        "schema_version": _persistence_constants.WORKSPACE_SCHEMA_VERSION,
        "nodes": [],
        "embedded_extension_sources": [
            {
                "script_name": "missing.py",
                "source_hash": source_hash,
                "object_id": f"extension-source-{source_hash}",
            }
        ],
    }
    with workspace_store.WorkspaceStore(path, create=True) as store:
        store.publish(manifest)

        workspace_storage._compact_workspace_store(store)

        assert store.current_generation().manifest == manifest


def test_workspace_store_identity_helpers_decode_bytes() -> None:
    class _File:
        def __init__(self, value: object) -> None:
            self.attrs = {_persistence_constants.WORKSPACE_ID_ATTR: value}
            self.flush_count = 0

        def flush(self) -> None:
            self.flush_count += 1

    existing = _File(b"workspace-id")
    assert (
        workspace_store.WorkspaceStore._ensure_workspace_id(existing) == "workspace-id"
    )
    assert workspace_store.WorkspaceStore._workspace_id_from_file(existing) == (
        "workspace-id"
    )

    missing = _File(None)
    generated = workspace_store.WorkspaceStore._ensure_workspace_id(missing)
    assert generated
    assert missing.attrs[_persistence_constants.WORKSPACE_ID_ATTR] == generated
    assert missing.flush_count == 1
    assert workspace_store.WorkspaceStore._workspace_id_from_file(_File("")) is None
    assert (
        workspace_store.WorkspaceStore._workspace_id_from_file(_File(b"bytes-id"))
        == "bytes-id"
    )


def test_workspace_store_defers_missing_identity_until_publish(tmp_path) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True):
        pass
    with h5py.File(path, "a") as h5_file:
        del h5_file.attrs[_persistence_constants.WORKSPACE_ID_ATTR]
        h5_file.attrs["imagetool_workspace_schema_version"] = 4

    unchanged = path.read_bytes()
    with workspace_store.WorkspaceStore(path) as store:
        assert store.workspace_id is None
        workspace_store.WorkspaceStore.pin_serialized_reader(
            workspace_id=None,
            path=path,
            object_id="old-object",
            legacy_group_path="/legacy",
        )
        old_pins = store.serialized_reader_pin_snapshot()
        assert old_pins.object_ids == {"old-object"}
        assert old_pins.legacy_group_paths == {"/legacy"}
    assert path.read_bytes() == unchanged
    with h5py.File(path, "r") as h5_file:
        assert _persistence_constants.WORKSPACE_ID_ATTR not in h5_file.attrs

    with workspace_store.WorkspaceStore(path) as store:
        store.publish(_manifest())
        workspace_id = store.workspace_id
        assert store.serialized_reader_pin_snapshot() == old_pins
        workspace_store.WorkspaceStore.pin_serialized_reader(
            workspace_id=workspace_id,
            path=path,
            object_id="kept-object",
            legacy_group_path="/kept-legacy",
        )
        store.release_serialized_reader_pins(old_pins)
        kept = store.serialized_reader_pin_snapshot()
        assert kept.object_ids == {"kept-object"}
        assert kept.legacy_group_paths == {"/kept-legacy"}
        store.release_serialized_reader_pins(kept)
        assert store.serialized_reader_pin_snapshot().empty

    assert workspace_id
    with h5py.File(path, "r") as h5_file:
        assert h5_file.attrs[_persistence_constants.WORKSPACE_ID_ATTR] == workspace_id


def test_hdf5_error_filters_cover_platform_independent_messages() -> None:
    sharing_error = OSError("sharing violation")
    sharing_error.winerror = 32
    assert workspace_store._is_hdf5_file_contention_error(sharing_error)
    assert workspace_store._is_hdf5_file_lock_unavailable_error(
        OSError("HDF5 locking is disabled")
    )
    assert workspace_store._is_hdf5_file_lock_unavailable_error(
        OSError(errno.ENOSYS, "unsupported")
    )


def test_hdf5_access_does_not_retry_when_locking_is_unavailable() -> None:
    attempts = 0
    waits = 0

    def _open() -> None:
        nonlocal attempts
        attempts += 1
        raise OSError(errno.ENOSYS, "unable to lock file: function not implemented")

    def _wait() -> None:
        nonlocal waits
        waits += 1

    with pytest.raises(OSError, match="unable to lock file"):
        workspace_store._wait_for_hdf5_access(_open, on_wait=_wait)

    assert attempts == 1
    assert waits == 0


def test_workspace_store_rejects_non_lock_open_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        monkeypatch.setattr(
            workspace_store.h5py,
            "File",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                OSError(errno.EINVAL, "invalid HDF5 open")
            ),
        )
        with pytest.raises(OSError, match="invalid HDF5 open"):
            store._open_with_lock_detection("r")


def test_workspace_store_switches_when_required_locking_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    source_path = tmp_path / "source.itws"
    target_path = tmp_path / "target.itws"
    with workspace_store.WorkspaceStore(target_path, create=True):
        pass
    with workspace_store.WorkspaceStore(source_path, create=True) as source:
        monkeypatch.setattr(
            workspace_store,
            "_wait_for_hdf5_access",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                OSError(errno.ENOSYS, "locking is not supported")
            ),
        )

        source.switch_path(target_path)

        assert source.path == target_path.resolve()
        assert not source.locking_supported


def test_workspace_store_conflicted_guards(tmp_path) -> None:
    path = tmp_path / "workspace.itws"
    prepared = tmp_path / "prepared.itws"
    with workspace_store.WorkspaceStore(prepared, create=True):
        pass
    with workspace_store.WorkspaceStore(path, create=True) as store:
        store._mark_conflicted()
        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            store.require_current_path()
        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            store.replace_from(prepared, lambda _source, _target: None)


def test_workspace_store_missing_path_and_recovery_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        identity = typing.cast("tuple[int, int]", store._path_identity)
        path.unlink()
        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            store._require_path_identity(identity)
        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            store._require_path_state((*identity, 0, 0))

        monkeypatch.setattr(
            workspace_store.h5py,
            "File",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("unreadable")),
        )
        with pytest.raises(OSError, match="unreadable"):
            store._use_recovery_source(tmp_path / "missing-recovery.itws")
        assert store.conflicted


@pytest.mark.parametrize("locking", [True, False])
def test_failed_sync_retries_the_same_generation(tmp_path, monkeypatch, locking):
    path = tmp_path / "retry.itws"
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=dict(_manifest(), note="change"), objects=()
    )
    with workspace_store.WorkspaceStore(path, create=True) as store:
        store.publish(_manifest())
        store.publish(_manifest())
        store._locking_supported = locking
        sync = os.fsync
        calls = []

        def fail_once(fd):
            calls.append(os.fstat(fd))
            if len(calls) == 1:
                raise OSError(errno.EIO, "sync failed")
            sync(fd)

        def save():
            return workspace_storage._write_workspace_generation(
                store, plan, compression_mode="none"
            )

        monkeypatch.setattr(os, "fsync", fail_once)
        with pytest.raises(OSError, match="sync failed"):
            save()
        assert store.current_generation().sequence == (3 if locking else 2)
        saved = save()
        assert saved.sequence == 3
        assert saved.needs_gc
        assert any(os.path.samestat(info, path.stat()) for info in calls[1:])
        assert not store.collect_garbage()
        calls.clear()
        assert save() == saved
        assert not calls
        assert [item.sequence for item in store.generations()] == [2, 3]


def test_workspace_store_rejects_duplicate_owner_and_invalid_switch(
    tmp_path,
) -> None:
    import h5py

    source_path = tmp_path / "source.itws"
    target_path = tmp_path / "target.itws"
    invalid_path = tmp_path / "invalid.itws"
    with workspace_store.WorkspaceStore(source_path, create=True) as source:
        with pytest.raises(RuntimeError, match="active store"):
            workspace_store.WorkspaceStore(source_path)

        with h5py.File(invalid_path, "w"):
            pass
        with pytest.raises(ValueError, match="no stable identity"):
            source.switch_path(invalid_path)

        with (
            workspace_store.WorkspaceStore(target_path, create=True),
            pytest.raises(RuntimeError, match="active store"),
        ):
            source.switch_path(target_path)


def test_workspace_store_write_open_failure_restores_idle_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    path = tmp_path / "workspace.itws"
    prepared = tmp_path / ".workspace.itws.write-test"

    with workspace_store.WorkspaceStore(path, create=True) as store:
        store._locking_supported = False

        def _prepare() -> pathlib.Path:
            prepared.write_bytes(b"not-hdf5")
            return prepared

        monkeypatch.setattr(store, "_prepare_copy_on_write", _prepare)
        with pytest.raises(OSError, match="file signature"), store.write_session():
            pass

        assert not store.write_in_progress
        assert store._write_target_path is None
        assert not prepared.exists()

        store._path_identity = None
        with (
            pytest.raises(RuntimeError, match="no path identity"),
            store.write_session(),
        ):
            pass
        assert not store.write_in_progress


def test_workspace_store_replace_conflict_callbacks_quarantine_writes(
    tmp_path,
) -> None:
    path = tmp_path / "workspace.itws"
    prepared = tmp_path / "prepared.itws"
    with workspace_store.WorkspaceStore(prepared, create=True):
        pass
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            store.replace_from(
                prepared,
                lambda _source, _target: None,
                before_close=lambda: (_ for _ in ()).throw(
                    workspace_store.WorkspaceStoreConflictError("changed")
                ),
            )
        assert store.conflicted


def test_workspace_store_replace_detects_path_change_after_failure(
    tmp_path,
) -> None:
    path = tmp_path / "workspace.itws"
    prepared = tmp_path / "prepared.itws"
    with workspace_store.WorkspaceStore(prepared, create=True):
        pass
    with workspace_store.WorkspaceStore(path, create=True) as store:

        def _remove_then_fail(_source, target) -> None:
            target.unlink()
            raise RuntimeError("replace failed")

        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            store.replace_from(prepared, _remove_then_fail)
        assert store.conflicted


def test_workspace_store_replace_failure_keeps_recovery_error_quarantined(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    path = tmp_path / "workspace.itws"
    prepared = tmp_path / "prepared.itws"
    with workspace_store.WorkspaceStore(prepared, create=True):
        pass
    with workspace_store.WorkspaceStore(path, create=True) as store:
        monkeypatch.setattr(
            store,
            "_reopen_after_file_operation",
            lambda: (_ for _ in ()).throw(OSError("cannot reopen")),
        )
        monkeypatch.setattr(
            store,
            "_use_recovery_source",
            lambda _path: (_ for _ in ()).throw(OSError("cannot recover")),
        )

        with pytest.raises(RuntimeError, match="replace failed"):
            store.replace_from(
                prepared,
                lambda _source, _target: (_ for _ in ()).throw(
                    RuntimeError("replace failed")
                ),
            )
        assert store.conflicted


def test_workspace_store_reports_reopen_failure_after_successful_replace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    path = tmp_path / "workspace.itws"
    prepared = tmp_path / "prepared.itws"
    with workspace_store.WorkspaceStore(prepared, create=True):
        pass
    with workspace_store.WorkspaceStore(path, create=True) as store:
        monkeypatch.setattr(
            store,
            "_reopen_after_file_operation",
            lambda: (_ for _ in ()).throw(OSError("cannot reopen")),
        )

        with pytest.raises(workspace_store.WorkspaceStoreReopenError):
            store.replace_from(prepared, lambda source, target: source.replace(target))


def test_workspace_store_rejects_invalid_gc_limit(tmp_path) -> None:
    path = tmp_path / "workspace.itws"
    with (
        workspace_store.WorkspaceStore(path, create=True) as store,
        pytest.raises(ValueError, match="must be positive"),
    ):
        store.collect_garbage(max_objects=0)


def test_workspace_store_clears_only_unfinished_saves(tmp_path, monkeypatch) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            h5_file[_persistence_constants.WORKSPACE_STAGING_GROUP].create_group(
                "orphan"
            )
        store.clear_staging()
        assert len(store.h5_file[_persistence_constants.WORKSPACE_STAGING_GROUP]) == 0
        monkeypatch.setattr(
            store,
            "write_session",
            lambda: pytest.fail("Clean workspace opened for writing"),
        )
        store.clear_staging()


def test_workspace_store_publishes_valid_generations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            objects = h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
            _add_image(objects.file, "first")
            _add_image(objects.file, "second")
        first = store.publish(_manifest("first"))
        second = store.publish(_manifest("second"))

        read_names: list[str] = []
        read_manifest = workspace_store.WorkspaceStore._read_manifest.__func__

        def _record_read_manifest(cls, group, **kwargs):
            read_names.append(group.name)
            return read_manifest(cls, group, **kwargs)

        monkeypatch.setattr(
            workspace_store.WorkspaceStore,
            "_read_manifest",
            classmethod(_record_read_manifest),
        )
        assert first.sequence == 1
        assert second.sequence == 2
        assert store.current_generation() == second
        assert read_names == [
            f"/{_persistence_constants.WORKSPACE_GENERATIONS_GROUP}/{second.sequence:020d}"
        ]

        with store.write_session() as h5_file:
            generation_group = h5_file[
                f"{_persistence_constants.WORKSPACE_GENERATIONS_GROUP}/{second.sequence:020d}"
            ]
            generation_group["manifest"].attrs["sha256"] = "invalid"

        read_names.clear()
        assert store.current_generation() == first
        assert read_names == [
            f"/{_persistence_constants.WORKSPACE_GENERATIONS_GROUP}/{second.sequence:020d}",
            f"/{_persistence_constants.WORKSPACE_GENERATIONS_GROUP}/{first.sequence:020d}",
        ]


def test_workspace_store_separates_display_and_validates_ownership(tmp_path) -> None:
    path = tmp_path / "display.itws"
    manifest = _manifest("scan")
    layout = {"window_state": {"visible": True}, "metadata_editor": {"width": 100}}
    manifest["manager_layout"] = layout
    node = manifest["nodes"][0]
    window = json.dumps({"visible": False, "rect": [10, 20, 300, 400]})
    node["payload_attrs"] = workspace_format._workspace_manifest_attrs(
        {
            "itool_window_state": window,
            "manager_node_note": "sample",
            "itool_state": "{}",
            "itool_name": "",
            "itool_title": "Scan",
        }
    )
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            _add_image(h5_file, "scan")
        first = store.publish(manifest)
        assert first.manifest == manifest
        assert layout["window_state"] == {"visible": True}
        with pytest.raises(ValueError, match="ownership"):
            store.publish_display(
                first, windows={"foreign": window}, layout={"window_state": {}}
            )
        for invalid in (
            {},
            {"node-0": window, "foreign": window},
            {"node-0": '{"script":"bad"}'},
            {"node-0": '{"visible":true,"visible":false}'},
        ):
            saved = store.publish(manifest)
            with store.write_session() as h5_file:
                group = h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP][
                    f"{saved.sequence:020d}"
                ]
                root = json.loads(group["manifest"][()])
                body = json.loads(group["body"][()])
                assert root["windows"] == {"node-0": window}
                assert "operation_graph" in body
                assert "operation_graph" not in root
                assert body["manager_layout"] == {"metadata_editor": {"width": 100}}
                assert body["nodes"][0]["payload_attrs"][0] == [
                    node["payload_attrs"][0][0],
                    None,
                ]
                root["windows"] = invalid
                del group["manifest"]
                raw = json.dumps(root).encode()
                group.create_dataset("manifest", data=raw).attrs["sha256"] = (
                    hashlib.sha256(raw).hexdigest()
                )
            assert store.current_generation() == first


def test_encoding_rejects_invalid_window_tables():
    with pytest.raises(TypeError, match="nodes"):
        workspace_store.WorkspaceStore.encode_manifest(dict(_manifest(), nodes={}))

    manifest = _manifest("a", "b")
    attrs = workspace_format._workspace_manifest_attrs(
        {"itool_window_state": '{"visible":true}'}
    )
    for entry in manifest["nodes"]:
        entry.update(uid="repeated", payload_attrs=attrs)
    with pytest.raises(ValueError, match="UID"):
        workspace_store.WorkspaceStore.encode_manifest(manifest)
    manifest["nodes"][1].update(uid="unique", payload_attrs=attrs * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        workspace_store.WorkspaceStore.encode_manifest(manifest)


@pytest.mark.parametrize(
    ("body", "fields"),
    [
        ([], {}),
        ({}, {"unknown": True}),
        ({"nodes": {}}, {}),
        ({"nodes": [None]}, {}),
        ({"nodes": [], "manager_layout": []}, {}),
        ({"nodes": [], "provenance_revisions": {}}, {}),
        ({"nodes": [], "provenance_revisions": [None]}, {}),
        (
            {
                "nodes": [],
                "provenance_revisions": [
                    {"revision_id": "a", "checkpoint_object_id": "revision-b"}
                ],
            },
            {},
        ),
        ({"nodes": []}, {"layout": {"metadata_editor": {}}}),
        ({"nodes": []}, {"layout": {"right_splitter": 123}}),
        ({"nodes": [], "manager_layout": {"window_state": {}}}, {}),
    ],
)
def test_malformed_display_metadata_cannot_replace_a_commit(tmp_path, body, fields):
    path = tmp_path / "invalid.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        saved = store.publish(_manifest())
        raw = json.dumps(body).encode()
        root = {
            "schema_version": 8,
            "body_sha256": hashlib.sha256(raw).hexdigest(),
            "windows": {},
            "layout": {},
            **fields,
        }
        with pytest.raises(workspace_store._InvalidGeneration):
            store.publish(
                workspace_store._EncodedManifest(json.dumps(root).encode(), raw)
            )
        assert store.current_generation() == saved
        with store.read_session() as file:
            assert not len(file[_persistence_constants.WORKSPACE_STAGING_GROUP])


@pytest.mark.parametrize("damage", ["window_table", "root_json", "body_group"])
def test_recovery_skips_invalid_metadata(tmp_path, damage):
    path = tmp_path / "recovery.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as file:
            _add_image(file, "scan")
        saved = store.publish(_manifest("scan"))
        store.publish(_manifest())
        with store.write_session() as file:
            groups = file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
            latest = groups[max(groups)]
            if damage == "body_group":
                del latest["body"]
                latest.create_group("body")
            elif damage == "root_json":
                del latest["manifest"]
                store._write_metadata(latest, "manifest", b"{")
            else:
                # Matching checksums cannot make a malformed window table valid.
                manifest = json.loads(latest["body"][()])
                manifest["nodes"] = {}
                body = json.dumps(manifest).encode()
                root = json.loads(latest["manifest"][()])
                root["body_sha256"] = hashlib.sha256(body).hexdigest()
                del latest["body"], latest["manifest"]
                store._write_metadata(latest, "body", body)
                store._write_metadata(latest, "manifest", json.dumps(root).encode())

        assert store.current_generation() == saved
        assert not store.collect_garbage()
        assert store.generations() == (saved,)


@pytest.mark.parametrize(
    "changed", ["file", "mtime", "workspace_id", "sequence", "root"]
)
def test_display_save_rejects_changed_base(tmp_path, changed):
    path = tmp_path / "display.itws"
    manifest = dict(_manifest(), manager_layout={"main_splitter": "before"})
    with workspace_store.WorkspaceStore(path, create=True) as store:
        base = store.publish(manifest)
        if changed == "file":
            replacement = tmp_path / "replacement.itws"
            shutil.copyfile(path, replacement)
            replacement.replace(path)
        elif changed == "mtime":
            stamp = path.stat().st_mtime_ns + 1_000_000_000
            os.utime(path, ns=(stamp, stamp))
        elif changed == "sequence":
            store.publish(manifest)
        else:
            with store.write_session() as h5_file:
                if changed == "workspace_id":
                    h5_file.attrs[_persistence_constants.WORKSPACE_ID_ATTR] = (
                        uuid.uuid4().hex
                    )
                else:
                    groups = h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
                    group = groups[max(groups)]
                    root = json.loads(group["manifest"][()])
                    root["layout"]["main_splitter"] = "external"
                    del group["manifest"]
                    store._write_metadata(group, "manifest", json.dumps(root).encode())
        before = path.read_bytes()
        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            store.publish_display(base, windows={}, layout={"main_splitter": "new"})
        assert path.read_bytes() == before


def _checkpoint_plan(data=None):
    if data is None:
        # Equal lengths make an incorrect attachment indistinguishable by shape.
        data = xr.DataArray(
            np.arange(9.0).reshape(3, 3),
            dims=("x", "y"),
            coords={"x": [1, 2, 3], "sample angle": ("y", [3, 4, 5])},
            name="spectrum",
        ).chunk({"x": 1})
    revisions = _ProvenanceRevisionStore()
    key = revisions.add(data)
    records = revisions.reachable((key,))
    manifest = _manifest()
    manifest["provenance_revisions"] = [
        workspace_revisions.revision_manifest_entry(record) for record in records
    ]
    return workspace_storage._WorkspaceGenerationPlan(
        manifest, workspace_revisions.revision_object_writes(revisions, records)
    )


@pytest.mark.parametrize(
    "damage",
    [
        "soft-link",
        "coordinate",
        "private",
        "private-axis",
        "dimensions",
        "coordinate-dimensions",
        "orphan-axis",
        "wrong-axis",
        "external-data",
        "name",
        "coordinates",
        "missing-chunks",
        "chunks",
        "shape",
    ],
)
def test_incomplete_checkpoint_cannot_replace_recoverable_generation(tmp_path, damage):
    plan = _checkpoint_plan()
    with workspace_store.WorkspaceStore(
        tmp_path / "damaged.itws", create=True
    ) as store:
        first = store.publish(_manifest())
        saved = workspace_storage._write_workspace_generation(
            store, plan, compression_mode="none"
        )
        assert store.current_generation() == saved
        with store.write_session() as file:
            group = file[store.object_path(plan.objects[0].object_id)]
            key = _persistence_constants.ITOOL_DATA_NAME
            if damage == "soft-link":
                del group[key]
                group[key] = h5py.SoftLink("x")
            elif damage == "coordinate":
                del group["x"]
            elif damage == "private":
                del group[next(iter(set(group) - {key, "x", "y"}))]
            elif damage == "private-axis":
                attrs = group[key].attrs
                coords = json.loads(attrs[_netcdf.PRIVATE_COORDS_ATTR])
                coords[0]["dims"] = ["x"]
                attrs[_netcdf.PRIVATE_COORDS_ATTR] = json.dumps(coords)
            elif damage == "dimensions":
                del group[key].attrs["DIMENSION_LIST"]
            elif damage == "coordinate-dimensions":
                private = next(iter(set(group) - {key, "x", "y"}))
                del group[private].attrs["DIMENSION_LIST"]
            elif damage == "orphan-axis":
                # A dimension without coordinate values still has a scale.
                del group["y"]
            elif damage == "wrong-axis":
                group[key].dims[1].detach_scale(group["y"])
                group[key].dims[1].attach_scale(group["x"])
            elif damage == "external-data":
                original = group[key]
                attrs = dict(original.attrs)
                del attrs["DIMENSION_LIST"]
                del group[key]
                array = group.create_dataset(
                    key,
                    shape=original.shape,
                    dtype=original.dtype,
                    external=[("missing", 0, original.nbytes)],
                )
                array.attrs.update(attrs)
                array.dims[0].attach_scale(group["x"])
                array.dims[1].attach_scale(group["y"])
            elif damage == "name":
                group.attrs["revision_data_name"] = "{}"
            elif damage == "coordinates":
                group.attrs[
                    _persistence_constants.WORKSPACE_REVISION_COORDINATES_ATTR
                ] = "{}"
            elif damage == "missing-chunks":
                del group.attrs["revision_chunks"]
            elif damage == "chunks":
                group.attrs["revision_chunks"] = "[]"
            else:
                layouts = json.loads(group.attrs["revision_chunks"])
                for variable, layout in layouts:
                    if variable["value"] == key:
                        layout[0] = [4]
                group.attrs["revision_chunks"] = json.dumps(layouts)
        assert store.current_generation() == first
        assert store.generations() == (first,)
        with pytest.raises(workspace_store._InvalidGeneration):
            store.publish(plan.manifest)
        assert store.current_generation() == first
        assert not store.collect_garbage()
        assert store.generations() == (first,)
        with store.read_session() as file:
            assert store.object_path(plan.objects[0].object_id) in file


@pytest.mark.parametrize("label", ["polarization", "light polarization"])
def test_checkpoint_preserves_complex_values_and_fixed_width_labels(tmp_path, label):
    path = tmp_path / "dimensions.itws"
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3) * (1 + 2j),
        dims=("scan", "eV"),
        coords={label: ("scan", [b"left", b"right"])},
    ).chunk({"eV": 2, "scan": 1})
    plan = _checkpoint_plan(data)
    with workspace_store.WorkspaceStore(path, create=True) as store:
        saved = workspace_storage._write_workspace_generation(
            store, plan, compression_mode="none"
        )
        assert store.current_generation() == saved
        group = store.object_path(plan.objects[0].object_id)
    restored = workspace_revisions._read_revision_checkpoint(str(path), group, True)
    xr.testing.assert_identical(restored, data)
    assert restored.chunks == data.chunks
    assert restored[label].chunks == data[label].chunks


def test_released_checkpoint_keeps_its_layout_on_upgrade_and_save_as(tmp_path):
    original = xr.DataArray(np.arange(6.0), coords={"x": np.arange(6)})
    plan = _checkpoint_plan(original)
    path = tmp_path / "released.itws"
    plan.manifest.pop("operation_graph")
    plan.manifest["schema_version"] = 7
    del plan.objects[0].dataset.attrs["revision_chunks"]
    with workspace_store.WorkspaceStore(path, create=True) as store:
        saved = workspace_storage._write_workspace_generation(
            store, plan, compression_mode="none"
        )
    key = saved.manifest["provenance_revisions"][0]["revision_id"]
    for target in (path, tmp_path / "copy.itws"):
        revisions = _ProvenanceRevisionStore()
        workspace_revisions.restore_revision_store(revisions, saved.manifest, path)
        records = revisions.reachable((key,))
        manifest = _manifest()
        manifest["provenance_revisions"] = [
            workspace_revisions.revision_manifest_entry(row) for row in records
        ]
        upgrade = workspace_storage._WorkspaceGenerationPlan(
            manifest, workspace_revisions.revision_object_writes(revisions, records)
        )
        with workspace_store.WorkspaceStore(target, create=target != path) as store:
            saved = workspace_storage._write_workspace_generation(
                store, upgrade, compression_mode="none"
            )
            assert store.current_generation() == saved
            # Reusing the cached check must not waive a current layout requirement.
            manifest["provenance_revisions"][0].pop("legacy_layout")
            with pytest.raises(workspace_store._InvalidGeneration):
                store.publish(manifest)
        records = _ProvenanceRevisionStore()
        workspace_revisions.restore_revision_store(records, saved.manifest, target)
        xr.testing.assert_identical(records.resolve_data(key), original)


def test_checkpoint_checks_reused_only_for_unchanged_objects(tmp_path, monkeypatch):
    plan = _checkpoint_plan()
    checked = []
    verify = workspace_store.WorkspaceStore._check_revision

    def count(group, *, legacy_layout):
        checked.append(group.name)
        verify(group, legacy_layout=legacy_layout)

    monkeypatch.setattr(
        workspace_store.WorkspaceStore, "_check_revision", staticmethod(count)
    )
    path = tmp_path / "reuse.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        store.publish(_manifest())
        saved = workspace_storage._write_workspace_generation(
            store, plan, compression_mode="none"
        )
        object_path = store.object_path(plan.objects[0].object_id)
        assert checked == ["/" + object_path.strip("/")]
        assert (
            workspace_storage._write_workspace_generation(
                store, plan, compression_mode="none"
            )
            == saved
        )
        store.publish({**plan.manifest, "note": "updated"})
        assert not store.collect_garbage()
        assert len(checked) == 1

        # Reuse cannot cross an external write, even with the same object IDs.
        with h5py.File(path, "r+") as file:
            del file[object_path][_persistence_constants.ITOOL_DATA_NAME]
        with pytest.raises(workspace_store._InvalidGeneration):
            store.publish(plan.manifest)
        assert len(checked) == 2
        assert not store.collect_garbage()
        with store.read_session() as file:
            assert object_path in file
            assert len(file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]) == 2


@pytest.mark.parametrize("action", ["save", "display", "cleanup"])
def test_raw_writer_cannot_reuse_invalidated_checkpoints(tmp_path, action):
    plan = _checkpoint_plan()
    plan.manifest["manager_layout"] = {"main_splitter": "before"}
    with workspace_store.WorkspaceStore(
        tmp_path / "changed.itws", create=True
    ) as store:
        first = store.publish(_manifest())
        second = store.publish(dict(_manifest(), note="second"))
        latest = workspace_storage._write_workspace_generation(
            store, plan, compression_mode="none"
        )
        with store.write_session() as file:
            assert store.generations() == (first, second, latest)
            group = file[store.object_path(plan.objects[0].object_id)]
            del group[_persistence_constants.ITOOL_DATA_NAME]
            if action == "save":
                with pytest.raises(workspace_store._InvalidGeneration):
                    store.publish(plan.manifest)
            elif action == "cleanup":
                assert not store.collect_garbage()
        if action == "display":
            with pytest.raises(workspace_store._InvalidGeneration):
                store.publish_display(
                    latest, windows={}, layout={"main_splitter": "after"}
                )
        assert store.generations() == (first, second)


@pytest.mark.parametrize(
    "attribute",
    [
        "revision_data_name",
        "_Netcdf4Dimid",
        "_Netcdf4Coordinates",
        "_erlab_imagetool_private_coords",
        "coordinates",
    ],
)
def test_checkpoint_checks_read_only_metadata_and_propagate_io_errors(
    tmp_path, monkeypatch, attribute
):
    plan = _checkpoint_plan(
        xr.DataArray([1.0, 2.0], coords={"hv": 21.2, "sample temperature": 14.0})
    )
    with workspace_store.WorkspaceStore(tmp_path / "read.itws", create=True) as store:
        first = store.publish(_manifest())
        saved = workspace_storage._write_workspace_generation(
            store, plan, compression_mode="none"
        )
        with store.write_session() as file:
            file.create_group(store.object_path("unused"))
        read = h5py.Dataset.__getitem__
        read_attr = h5py.AttributeManager.__getitem__

        def metadata_only(dataset, *args, **kwargs):
            assert dataset.name.rsplit("/", 1)[1] in {"manifest", "body"}
            return read(dataset, *args, **kwargs)

        def unavailable(attrs, name):
            if name == attribute:
                raise KeyError("temporary read error")
            return read_attr(attrs, name)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", metadata_only)
        assert store.current_generation() == saved
        with monkeypatch.context() as patch:
            patch.setattr(h5py.AttributeManager, "__getitem__", unavailable)
            with pytest.raises(KeyError, match="temporary read error"):
                store.collect_garbage()
        assert store.generations() == (first, saved)
        with store.read_session() as file:
            assert store.object_path("unused") in file


def test_cleanup_preserves_objects_without_a_valid_generation(tmp_path):
    with workspace_store.WorkspaceStore(
        tmp_path / "damaged.itws", create=True
    ) as store:
        with store.write_session() as file:
            _add_image(file, "data")
        saved = store.publish(_manifest("data"))
        with store.write_session() as file:
            root = file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
            root[f"{saved.sequence:020d}"]["body"][()] = b"{}"
        assert not store.collect_garbage()
        with store.read_session() as file:
            assert store.object_path("data") in file
            assert len(file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]) == 1


@pytest.mark.parametrize(
    ("unreadable", "error"),
    [({2}, OSError), ({1, 2}, OSError), ({1}, ValueError), ({2}, KeyError)],
)
def test_cleanup_aborts_on_incomplete_reads(tmp_path, monkeypatch, unreadable, error):
    path = tmp_path / "unreadable.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as file:
            for key in ("first", "last", "obsolete"):
                _add_image(file, key)
        first = store.publish(_manifest("first"))
        last = store.publish(_manifest("last"))
        read = store._body_bytes

        def fail_read(group, checksum):
            if int(group.name.rsplit("/", 1)[1]) in unreadable:
                raise error("temporary read error")
            return read(group, checksum)

        with monkeypatch.context() as patch:
            patch.setattr(type(store), "_body_bytes", staticmethod(fail_read))
            with pytest.raises(error, match="temporary read error"):
                store.collect_garbage()

        assert store.generations() == (first, last)
        with store.read_session() as file:
            assert set(file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == {
                "first",
                "last",
                "obsolete",
            }
        assert not store.collect_garbage()
        with store.read_session() as file:
            assert set(file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == {
                "first",
                "last",
            }


def test_cleanup_preserves_both_generations_on_failed_checksum_read(
    tmp_path, monkeypatch
):
    with workspace_store.WorkspaceStore(tmp_path / "read.itws", create=True) as store:
        with store.write_session() as file:
            for name in ("first", "last"):
                _add_image(file, name)
        first = store.publish(_manifest("first"))
        last = store.publish(_manifest("last"))
        read = h5py.AttributeManager.__getitem__
        failed = False

        def fail_once(attrs, name):
            nonlocal failed
            if name == "sha256" and not failed:
                failed = True
                raise KeyError("temporary read error")
            return read(attrs, name)

        with monkeypatch.context() as patch:
            patch.setattr(h5py.AttributeManager, "__getitem__", fail_once)
            with pytest.raises(KeyError, match="temporary read error"):
                store.collect_garbage()
        assert store.generations() == (first, last)


@pytest.mark.parametrize("locking", [False, True])
@pytest.mark.parametrize("damage", ["body", "manifest", "dangling_link"])
def test_display_save_recovers_damaged_backup_and_keeps_pins(tmp_path, locking, damage):
    path = tmp_path / "repair.itws"
    manifest = dict(_manifest("live"), manager_layout={"main_splitter": "initial"})
    with workspace_store.WorkspaceStore(path, create=True) as store:
        store._locking_supported = locking
        with store.write_session() as h5_file:
            for obj in ("live", "leased", "exported", "obsolete"):
                _add_image(h5_file, obj)
        store.acquire_object("leased")
        store.pin_serialized_reader(
            workspace_id=store.workspace_id,
            path=path,
            object_id="exported",
            legacy_group_path=None,
        )
        try:
            store.publish(_manifest("live", "leased", "exported", "obsolete"))
            saved = store.publish(manifest)
            first = store.publish_display(
                saved, windows={}, layout={"main_splitter": "first"}
            )
            assert first.needs_gc
            assert not store.collect_garbage()
            with store.write_session() as h5_file:
                objects = h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
                assert set(objects) == {"live", "leased", "exported"}
                groups = h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
                backup = groups[min(groups)]
                if damage == "body":
                    backup["body"][()] = b"{}"
                elif damage == "dangling_link":
                    del backup["body"]
                    backup["body"] = h5py.SoftLink("/missing")
                else:
                    del backup["manifest"]
                    backup.create_group("manifest")
            assert store.current_generation() == first
            next_save = store.publish_display(
                first, windows={}, layout={"main_splitter": "second"}
            )
            assert store.generations() == (first, next_save)
            with store.write_session() as h5_file:
                groups = h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
                groups[max(groups)]["body"][()] = b"{}"
            recovered = store.current_generation()
            assert recovered == first
            assert recovered.root_checksum is None
            with pytest.raises(ValueError, match="body checksum"):
                store.publish_display(
                    next_save, windows={}, layout={"main_splitter": "third"}
                )
            assert store.current_generation() == recovered
        finally:
            store.release_object("leased")
            store.release_serialized_reader_pins(store.serialized_reader_pin_snapshot())


def test_workspace_store_reads_legacy_and_fixed_length_unicode_manifests(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "unicode.itws"
    manifest = _manifest()
    manifest["note"] = "한글 αβγ 🌏"
    legacy_manifest = dict(manifest, schema_version=7)
    legacy_text = json.dumps(legacy_manifest, ensure_ascii=False)
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            legacy = h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
            group = legacy.create_group("00000000000000000001")
            dataset = group.create_dataset(
                "manifest", data=legacy_text, dtype=h5py.string_dtype("utf-8")
            )
            dataset.attrs["sha256"] = hashlib.sha256(
                legacy_text.encode("utf-8")
            ).hexdigest()
        assert store.current_generation().manifest == legacy_manifest
        published = store.publish(manifest)
        assert published.sequence == 2
        assert published.manifest == manifest
        with store.read_session() as h5_file:
            current = h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP][
                "00000000000000000002"
            ]["manifest"]
            assert h5py.check_string_dtype(current.dtype).length is not None
            assert current.attrs.get_id("sha256").dtype == np.dtype("S64")
        with store.write_session() as h5_file:
            current = h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP][
                "00000000000000000002"
            ]["manifest"]
            current.attrs.modify("sha256", b"invalid")
        assert store.current_generation().sequence == 1
        assert store.current_generation().manifest == legacy_manifest


@pytest.mark.parametrize("version_storage", ["variable", "fixed", "short-fixed"])
def test_workspace_store_updates_existing_format_attrs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    version_storage: str,
) -> None:
    path = tmp_path / "format-attrs.itws"
    updated_version = "9.99.0.dev12345"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            del h5_file.attrs["erlab_version"]
            dtype = {
                "variable": h5py.string_dtype("utf-8"),
                "fixed": h5py.string_dtype("utf-8", length=64),
                "short-fixed": h5py.string_dtype("utf-8", length=3),
            }[version_storage]
            h5_file.attrs.create("erlab_version", b"old", dtype=dtype)
            h5_file.attrs.modify("imagetool_workspace_schema_version", 4)
        monkeypatch.setattr(workspace_store.erlab, "__version__", updated_version)
        store.publish(_manifest())
        with store.read_session() as h5_file:
            version = h5_file.attrs["erlab_version"]
            if isinstance(version, bytes):
                version = version.decode("utf-8")
            assert version == updated_version
            assert h5_file.attrs["imagetool_workspace_schema_version"] == (
                _persistence_constants.WORKSPACE_SCHEMA_VERSION
            )
            if version_storage == "variable":
                assert (
                    h5py.check_string_dtype(
                        h5_file.attrs.get_id("erlab_version").dtype
                    ).length
                    is None
                )
            elif version_storage == "fixed":
                assert h5_file.attrs.get_id("erlab_version").dtype.itemsize == 64


def test_workspace_store_reuses_space_for_changed_manifests(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "reused-manifests.itws"
    sizes = []
    with workspace_store.WorkspaceStore(path, create=True) as store:
        for index in range(80):
            manifest = _manifest()
            manifest["note"] = f"{index:04d}" + "x" * (64 * 1024)
            published = store.publish(manifest)
            assert published.sequence == index + 1
            assert not store.collect_garbage()
            sizes.append(path.stat().st_size)
        assert len(store.generations()) == 2
        assert store.current_generation().manifest == manifest
    # Three live manifests are needed briefly before cleanup. Repeated saves
    # must reuse their storage rather than retain each retired string's heap.
    assert max(sizes[10:]) <= max(sizes[:10]) + 32 * 1024


def test_workspace_store_reuses_collected_payload_space(tmp_path) -> None:
    path = tmp_path / "reused-payloads.itws"
    payload = np.zeros(1 << 20, dtype=np.uint8)
    offsets: list[int] = []
    with workspace_store.WorkspaceStore(path, create=True) as store:
        for index in range(16):
            object_id = f"payload-{index}"
            with store.write_session() as h5_file:
                dataset = write_image(
                    h5_file.require_group(store.object_path(object_id)), payload
                )
                offset = dataset.id.get_offset()
                assert offset is not None
                offsets.append(offset)
            store.publish(_manifest(object_id))
            store.collect_garbage(max_objects=100)
        assert len(store.generations()) == 2
        assert len(store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == 2
    assert len(set(offsets)) < len(offsets)
    assert path.stat().st_size < payload.nbytes * len(offsets) // 2


def test_workspace_store_rejects_generation_with_missing_object(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with pytest.raises(ValueError, match="payload object is missing"):
            store.publish(_manifest("missing"))

        assert store.generations() == ()
        assert len(store.h5_file[_persistence_constants.WORKSPACE_STAGING_GROUP]) == 0


def test_workspace_store_limits_writable_handle_to_write_session(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        assert store.h5_file.mode == "r"
        with store.write_session() as h5_file:
            assert h5_file.mode == "r+"
        assert store._h5_file is None
        assert store.h5_file.mode == "r"


def test_workspace_store_uses_copy_on_write_without_filesystem_locks(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"

    with workspace_store.WorkspaceStore(path, create=True) as store:
        store._locking_supported = False
        with store.write_session() as h5_file:
            assert h5_file.filename != str(path)
            h5_file.attrs["copy_on_write"] = True

        assert store.h5_file.attrs["copy_on_write"]
        assert set(tmp_path.iterdir()) == {path}


def test_workspace_store_discards_failed_copy_on_write(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"

    with workspace_store.WorkspaceStore(path, create=True) as store:
        store._locking_supported = False

        def _fail_write() -> None:
            with store.write_session() as h5_file:
                h5_file.attrs["must_not_publish"] = True
                raise RuntimeError("injected failure")

        with pytest.raises(RuntimeError, match="injected failure"):
            _fail_write()

        assert "must_not_publish" not in store.h5_file.attrs
        assert set(tmp_path.iterdir()) == {path}


def test_workspace_store_rejects_changed_copy_on_write_source(
    tmp_path: pathlib.Path,
) -> None:
    import h5py

    path = tmp_path / "workspace.itws"

    with workspace_store.WorkspaceStore(path, create=True) as store:
        store._locking_supported = False

        def _write_while_source_changes() -> None:
            with store.write_session() as staged:
                staged.attrs["staged"] = True
                with h5py.File(path, "r+", locking=False) as external:
                    external.attrs["external"] = True
                    external.create_dataset("external_payload", data=np.arange(1000))
                    external.flush()

        with pytest.raises(
            workspace_store.WorkspaceStoreConflictError,
            match="changed during save",
        ):
            _write_while_source_changes()

        assert store.conflicted
        assert store.recovery_path is not None
        assert store.read_h5_file.attrs["staged"]
        with h5py.File(path, "r", locking=False) as external:
            assert "staged" not in external.attrs
            assert external.attrs["external"]
        with (
            pytest.raises(
                workspace_store.WorkspaceStoreConflictError,
                match="no longer owns its path",
            ),
            store.write_session(),
        ):
            pass


def test_workspace_store_quarantines_failed_copy_on_write_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    import h5py

    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        store._locking_supported = False
        monkeypatch.setattr(
            store,
            "_use_recovery_source",
            lambda _path: (_ for _ in ()).throw(RuntimeError("cannot reopen")),
        )

        def _write_while_source_changes() -> None:
            with (
                store.write_session(),
                h5py.File(path, "r+", locking=False) as external,
            ):
                external.attrs["external"] = True
                external.flush()

        with pytest.raises(
            workspace_store.WorkspaceStoreConflictError,
            match="changed during save",
        ):
            _write_while_source_changes()

        assert store.conflicted
        assert store.recovery_path is None
        assert set(tmp_path.iterdir()) == {path}


def test_workspace_store_fast_path_does_not_copy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"

    with workspace_store.WorkspaceStore(path, create=True) as store:

        def _unexpected_copy() -> pathlib.Path:
            raise AssertionError("locking-supported writes must not copy the workspace")

        monkeypatch.setattr(store, "_prepare_copy_on_write", _unexpected_copy)
        with store.write_session() as h5_file:
            h5_file.attrs["direct"] = True

        assert store.h5_file.attrs["direct"]


def test_workspace_store_detects_unavailable_required_locking(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    original_file = workspace_store.h5py.File

    def _open_file(*args, **kwargs):
        if kwargs.get("locking") is True:
            raise OSError(errno.ENOSYS, "unable to lock file: not supported")
        return original_file(*args, **kwargs)

    monkeypatch.setattr(workspace_store.h5py, "File", _open_file)

    with workspace_store.WorkspaceStore(path, create=True) as store:
        assert not store.locking_supported
        with store.write_session() as h5_file:
            assert h5_file.filename != str(path)
            h5_file.attrs["safe_fallback"] = True

        assert store.h5_file.attrs["safe_fallback"]


def test_hdf5_contention_filter_does_not_treat_permissions_as_overlap() -> None:
    permission_error = PermissionError(errno.EACCES, "access denied")
    lock_error = BlockingIOError(errno.EAGAIN, "resource temporarily unavailable")

    assert not workspace_store._is_hdf5_file_contention_error(permission_error)
    assert workspace_store._is_hdf5_file_contention_error(lock_error)


def test_workspace_store_gc_retains_two_generations_and_leases(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            objects = h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
            for object_id in ("first", "second", "third"):
                _add_image(objects.file, object_id)
        store.publish(_manifest("first"))
        store.publish(_manifest("second"))
        store.acquire_object("first")
        store.publish(_manifest("third"))

        assert not store.collect_garbage(max_objects=10)
        assert set(store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == {
            "first",
            "second",
            "third",
        }
        assert len(store.generations()) == 2

        store.release_object("first")
        assert not store.collect_garbage(max_objects=10)
        assert set(store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == {
            "second",
            "third",
        }


def test_workspace_store_gc_respects_changes_between_batches(
    tmp_path, monkeypatch
) -> None:
    with workspace_store.WorkspaceStore(tmp_path / "gc.itws", create=True) as store:
        objects = _persistence_constants.WORKSPACE_OBJECTS_GROUP
        with store.write_session() as h5_file:
            for index in range(16):
                _add_image(h5_file, str(index))
        store.publish(_manifest("0"))
        store.publish(_manifest("1"))
        if not store.locking_supported:
            pytest.skip("Copy-on-write cleanup runs a single pass")
        scans = 0
        generations = store.generations

        def counted():
            nonlocal scans
            scans += 1
            return generations()

        monkeypatch.setattr(store, "generations", counted)
        assert store.collect_garbage(max_objects=2)
        with store.read_session() as h5_file:
            remaining = [name for name in h5_file[objects] if name not in {"0", "1"}]
            pinned, lease = remaining[-2:]
        store.acquire_object(lease)
        store.pin_serialized_reader(
            workspace_id=store.workspace_id,
            path=store.path,
            object_id=pinned,
            legacy_group_path=None,
        )
        assert store.collect_garbage(max_objects=2)
        assert scans == 1
        with store.read_session() as h5_file:
            assert {pinned, lease}.issubset(h5_file[objects])
            published = next(iter(set(h5_file[objects]) - {"0", "1", lease, pinned}))
        store.publish(_manifest(published))
        while store.collect_garbage(max_objects=2):
            pass
        with store.read_session() as h5_file:
            assert set(h5_file[objects]) == {"1", lease, pinned, published}
        store.release_object(lease)
        store.release_serialized_reader_pins(store.serialized_reader_pin_snapshot())
        assert not store.collect_garbage(max_objects=2)
        with store.read_session() as h5_file:
            assert set(h5_file[objects]) == {"1", published}


def test_workspace_store_gc_preserves_serialized_reader_objects(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            objects = h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
            for object_id in ("first", "second", "third"):
                _add_image(objects.file, object_id)
        first_generation = store.publish(_manifest("first"))
        workspace_store.WorkspaceStore.pin_serialized_reader(
            workspace_id=None,
            path=path,
            object_id="first",
            legacy_group_path=None,
        )
        store.publish(_manifest("second"))
        store.publish(_manifest("third"))

        assert not store.collect_garbage(max_objects=1)
        assert len(store.generations()) == 2
        assert set(store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == {
            "first",
            "second",
            "third",
        }
        pins = store.serialized_reader_pin_snapshot()
        assert pins.object_ids == {"first"}

    with workspace_store.WorkspaceStore(path) as reopened:
        assert reopened.serialized_reader_pin_snapshot() == pins
        assert reopened.current_generation().sequence > first_generation.sequence
        workspace_id = reopened.workspace_id
        reopened.release_serialized_reader_pins(pins)
        assert reopened.serialized_reader_pin_snapshot().empty
        assert not reopened.collect_garbage(max_objects=10)
        assert set(
            reopened.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
        ) == {
            "second",
            "third",
        }

    copied_path = tmp_path / "copied-workspace.itws"
    shutil.copy2(path, copied_path)
    with workspace_store.WorkspaceStore(copied_path) as copied:
        assert copied.workspace_id == workspace_id
        assert copied.serialized_reader_pin_snapshot().empty


def test_workspace_reader_export_waits_for_compaction_boundary(tmp_path) -> None:
    path = tmp_path / "workspace.itws"
    export_started = threading.Event()
    export_finished = threading.Event()
    export_errors: list[Exception] = []

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP].create_group(
                "obsolete"
            )

        def _export_reader() -> None:
            export_started.set()
            try:
                store.pin_serialized_reader_reference(
                    object_id="obsolete",
                    legacy_group_path=None,
                )
            except Exception as exc:
                export_errors.append(exc)
            finally:
                export_finished.set()

        with store.lock:
            export_thread = threading.Thread(target=_export_reader)
            export_thread.start()
            assert export_started.wait(timeout=2)
            assert not export_finished.wait(timeout=0.05)
            with store.write_session() as h5_file:
                del h5_file[
                    f"{_persistence_constants.WORKSPACE_OBJECTS_GROUP}/obsolete"
                ]

        export_thread.join(timeout=2)
        assert not export_thread.is_alive()
        assert len(export_errors) == 1
        assert isinstance(
            export_errors[0], workspace_store.WorkspaceReaderUnavailableError
        )
        assert store.serialized_reader_pin_snapshot().empty


def test_workspace_reader_export_rejects_unavailable_targets(tmp_path) -> None:
    path = tmp_path / "workspace.itws"
    store = workspace_store.WorkspaceStore(path, create=True)

    with pytest.raises(
        workspace_store.WorkspaceReaderUnavailableError,
        match="payload was compacted",
    ):
        store.pin_serialized_reader_reference(
            object_id=None,
            legacy_group_path="/missing-legacy",
        )

    store.close()
    with pytest.raises(
        workspace_store.WorkspaceReaderUnavailableError,
        match="workspace changed",
    ):
        store.pin_serialized_reader_reference(
            object_id=None,
            legacy_group_path=None,
        )


def test_workspace_store_gc_removes_malformed_generation_names(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            _add_image(h5_file, "current")
        store.publish(_manifest("current"))
        with store.write_session() as h5_file:
            h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP].create_group(
                "1"
            )

        assert not store.collect_garbage(max_objects=1)

        assert set(
            store.h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
        ) == {"00000000000000000001"}


def test_workspace_generation_write_blocks_concurrent_gc(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    object_written = threading.Event()
    release_write = threading.Event()
    gc_finished = threading.Event()
    errors: list[BaseException] = []

    with workspace_store.WorkspaceStore(path, create=True) as store:
        plan = workspace_storage._WorkspaceGenerationPlan(
            manifest=_manifest("pending"),
            objects=(
                workspace_storage._WorkspaceObjectWrite(
                    "pending", dataset=xr.Dataset()
                ),
            ),
        )

        monkeypatch.setattr(
            workspace_arrays, "_workspace_dataset_can_write_h5py", lambda _ds: False
        )

        def _delayed_write(h5_file, group_path, _ds, **_kwargs) -> None:
            write_image(h5_file.require_group(group_path))
            object_written.set()
            if not release_write.wait(2):
                raise TimeoutError("generation write was not released")

        monkeypatch.setattr(
            workspace_arrays,
            "_write_workspace_dataset_group_to_file",
            _delayed_write,
        )

        def _save() -> None:
            try:
                workspace_storage._write_workspace_generation(
                    store, plan, compression_mode="none"
                )
            except BaseException as exc:
                errors.append(exc)

        def _collect() -> None:
            try:
                store.collect_garbage(max_objects=1)
            except BaseException as exc:
                errors.append(exc)
            finally:
                gc_finished.set()

        save_thread = threading.Thread(target=_save)
        gc_thread = threading.Thread(target=_collect)
        save_thread.start()
        assert object_written.wait(2)
        gc_thread.start()
        try:
            assert not gc_finished.wait(0.05)
        finally:
            release_write.set()
        save_thread.join(2)
        gc_thread.join(2)

        assert not save_thread.is_alive()
        assert not gc_thread.is_alive()
        assert errors == []
        assert store.current_generation().manifest == _manifest("pending")
        assert (
            "pending" in store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
        )


def test_workspace_generation_removes_partial_object_after_write_error(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=_manifest("partial"),
        objects=(
            workspace_storage._WorkspaceObjectWrite(
                "partial", dataset=xr.Dataset({"data": ("x", np.arange(3))})
            ),
        ),
    )

    def _write_partial_then_fail(h5_file, group_path, _dataset, **_kwargs) -> None:
        h5_file.require_group(group_path)
        raise RuntimeError("write failed")

    monkeypatch.setattr(
        workspace_arrays,
        "_write_workspace_dataset_group_to_file",
        _write_partial_then_fail,
    )

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with pytest.raises(RuntimeError, match="write failed"):
            workspace_storage._write_workspace_generation(
                store, plan, compression_mode="none"
            )

        assert store.object_path("partial").strip("/") not in store.h5_file
        assert store.generations() == ()


def test_workspace_generation_removes_partial_object_after_copy_error(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    source_path = tmp_path / "source.itws"
    target_path = tmp_path / "target.itws"
    with workspace_store.WorkspaceStore(source_path, create=True) as source_store:
        with source_store.write_session() as h5_file:
            _add_image(h5_file, "source")
        source_store.publish(_manifest("source"))

    def _copy_partial_then_fail(
        _source_file,
        target_file,
        _source_path,
        target_group_path,
        _attrs,
        *,
        shared_groups=None,
    ) -> bool:
        target_file.require_group(target_group_path)
        raise RuntimeError("copy failed")

    monkeypatch.setattr(
        workspace_arrays,
        "_copy_workspace_h5_group_to_open_file",
        _copy_partial_then_fail,
    )
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=_manifest("copied"),
        objects=(
            workspace_storage._WorkspaceObjectWrite(
                "copied",
                source_file=str(source_path),
                source_path=workspace_store.WorkspaceStore.object_path("source"),
            ),
        ),
    )

    with workspace_store.WorkspaceStore(target_path, create=True) as target_store:
        with pytest.raises(RuntimeError, match="copy failed"):
            workspace_storage._write_workspace_generation(
                target_store, plan, compression_mode="none"
            )

        assert target_store.object_path("copied").strip("/") not in target_store.h5_file
        assert target_store.generations() == ()


def test_workspace_generation_removes_all_new_objects_after_plan_error(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=_manifest("written"),
        objects=(
            workspace_storage._WorkspaceObjectWrite(
                "written", dataset=xr.Dataset({"data": ("x", np.arange(3))})
            ),
            workspace_storage._WorkspaceObjectWrite("missing-source"),
        ),
    )

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with pytest.raises(ValueError, match="has no source"):
            workspace_storage._write_workspace_generation(
                store, plan, compression_mode="none"
            )

        assert (
            set(store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == set()
        )
        assert store.generations() == ()


def test_workspace_generation_removes_legacy_link_after_publish_error(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=_manifest("written"),
        objects=(
            workspace_storage._WorkspaceObjectWrite(
                "written", dataset=xr.Dataset({"data": ("x", np.arange(3))})
            ),
        ),
        preserved_groups=(
            workspace_storage._WorkspaceGroupCopy(
                source_file=str(path),
                source_path="/legacy",
                target_path="/legacy",
            ),
        ),
        legacy_reader_rebindings=(("/legacy", "written"),),
    )

    with workspace_store.WorkspaceStore(path, create=True) as store:

        def _fail_publish(_manifest) -> None:
            raise RuntimeError("publish failed")

        monkeypatch.setattr(store, "publish", _fail_publish)
        with pytest.raises(RuntimeError, match="publish failed"):
            workspace_storage._write_workspace_generation(
                store, plan, compression_mode="none"
            )

        assert "legacy" not in store.h5_file
        assert store.object_path("written").strip("/") not in store.h5_file
        assert store.generations() == ()


def test_workspace_generation_removes_in_place_object_link_after_publish_error(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=_manifest("written"),
        objects=(
            workspace_storage._WorkspaceObjectWrite(
                "written",
                source_file=str(path),
                source_path="/legacy",
            ),
        ),
        legacy_object_links=(("/legacy", "written"),),
    )

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            h5_file.create_group("legacy").create_dataset("data", data=np.arange(3))
        legacy_address = h5py.h5o.get_info(store.h5_file["/legacy"].id).addr

        def _fail_publish(_manifest) -> None:
            raise RuntimeError("publish failed")

        monkeypatch.setattr(store, "publish", _fail_publish)
        with pytest.raises(RuntimeError, match="publish failed"):
            workspace_storage._write_workspace_generation(
                store, plan, compression_mode="none"
            )

        assert "legacy" in store.h5_file
        assert h5py.h5o.get_info(store.h5_file["/legacy"].id).addr == legacy_address
        assert store.object_path("written").strip("/") not in store.h5_file
        assert store.generations() == ()


def test_workspace_generation_keeps_objects_referenced_by_committed_generation(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=_manifest("committed"),
        objects=(
            workspace_storage._WorkspaceObjectWrite(
                "committed", dataset=xr.Dataset({_IMAGE: ("x", np.arange(3))})
            ),
        ),
    )

    with workspace_store.WorkspaceStore(path, create=True) as store:
        original_publish = store.publish

        def _publish_then_fail(manifest) -> workspace_store._WorkspaceGeneration:
            original_publish(manifest)
            raise RuntimeError("post-publication failure")

        monkeypatch.setattr(store, "publish", _publish_then_fail)
        with pytest.raises(RuntimeError, match="post-publication failure"):
            workspace_storage._write_workspace_generation(
                store, plan, compression_mode="none"
            )

        assert store.current_generation().manifest == _manifest("committed")
        assert (
            "committed" in store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
        )


def test_workspace_store_shares_lazy_reader_and_generation_writer(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    dataset = xr.Dataset(
        {_IMAGE: (("x", "y"), np.arange(30, dtype=np.float64).reshape(5, 6))}
    )
    object_id = "payload"
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=_manifest(object_id),
        objects=(workspace_storage._WorkspaceObjectWrite(object_id, dataset=dataset),),
    )

    with workspace_store.WorkspaceStore(path, create=True) as store:
        workspace_storage._write_workspace_generation(
            store,
            plan,
            compression_mode="none",
        )
        opened = workspace_arrays.open_workspace_dataset(
            path,
            store.object_path(object_id),
            chunks={},
        )
        try:
            assert opened[_IMAGE].chunks is not None
            assert float(opened[_IMAGE].sum().compute()) == 435.0
            derived_id = "derived"
            derived = opened + 1
            import dask

            with dask.config.set(scheduler="processes"):
                workspace_storage._write_workspace_generation(
                    store,
                    workspace_storage._WorkspaceGenerationPlan(
                        manifest=_manifest(derived_id),
                        objects=(
                            workspace_storage._WorkspaceObjectWrite(
                                derived_id,
                                dataset=derived,
                            ),
                        ),
                    ),
                    compression_mode="none",
                )
            saved = workspace_arrays.open_workspace_dataset(
                path,
                store.object_path(derived_id),
                chunks={},
            )
            try:
                assert float(saved[_IMAGE].sum().compute()) == 465.0
                workspace_storage._compact_workspace_store(store)
                assert float(opened[_IMAGE].sum().compute()) == 435.0
                assert float(saved[_IMAGE].sum().compute()) == 465.0
            finally:
                saved.close()
            assert store.h5_file.id.valid
        finally:
            opened.close()


def test_standalone_lazy_reader_attaches_when_workspace_store_opens(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    object_id = "payload"
    dataset = xr.Dataset({_IMAGE: ("x", np.arange(5, dtype=np.float64))})
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=_manifest(object_id),
        objects=(workspace_storage._WorkspaceObjectWrite(object_id, dataset=dataset),),
    )
    with workspace_store.WorkspaceStore(path, create=True) as store:
        workspace_storage._write_workspace_generation(
            store, plan, compression_mode="none"
        )

    opened = workspace_arrays.open_workspace_dataset(
        path,
        workspace_store.WorkspaceStore.object_path(object_id),
        chunks={},
    )
    try:
        assert float(opened[_IMAGE].sum().compute()) == 10.0
        with workspace_store.WorkspaceStore(path) as store:
            assert object_id in store.leased_object_ids
            with store.write_session() as h5_file:
                h5_file.attrs["attached_reader"] = True
            assert float(opened[_IMAGE].sum().compute()) == 10.0
    finally:
        opened.close()


def test_workspace_lazy_array_uses_bounded_process_reads(
    tmp_path: pathlib.Path,
) -> None:
    import dask

    path = tmp_path / "workspace.itws"
    dataset = xr.Dataset(
        {_IMAGE: (("x", "y"), np.arange(30, dtype=np.float64).reshape(5, 6))}
    )
    object_id = "payload"
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=_manifest(object_id),
        objects=(workspace_storage._WorkspaceObjectWrite(object_id, dataset=dataset),),
    )

    with workspace_store.WorkspaceStore(path, create=True) as store:
        workspace_storage._write_workspace_generation(
            store, plan, compression_mode="none"
        )
        opened = workspace_arrays.open_workspace_dataset(
            path, store.object_path(object_id), chunks={"x": 2}
        )
        try:
            with dask.config.set(scheduler="processes"):
                result = opened[_IMAGE].sum().compute()
            assert float(result) == 435.0
            assert store.h5_file.mode == "r"
        finally:
            opened.close()


def test_workspace_lazy_array_uses_process_localcluster_without_copy(
    tmp_path: pathlib.Path,
) -> None:
    distributed = pytest.importorskip("distributed")

    path = tmp_path / "workspace.itws"
    dataset = xr.Dataset(
        {_IMAGE: (("x", "y"), np.arange(30, dtype=np.float64).reshape(5, 6))}
    )
    object_id = "payload"
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=_manifest(object_id),
        objects=(workspace_storage._WorkspaceObjectWrite(object_id, dataset=dataset),),
    )

    with workspace_store.WorkspaceStore(path, create=True) as store:
        workspace_storage._write_workspace_generation(
            store, plan, compression_mode="none"
        )
        opened = workspace_arrays.open_workspace_dataset(
            path, store.object_path(object_id), chunks={"x": 2}
        )
        try:
            with (
                distributed.LocalCluster(
                    n_workers=2,
                    threads_per_worker=1,
                    processes=True,
                    dashboard_address=None,
                ) as cluster,
                distributed.Client(cluster, set_as_default=False) as client,
            ):
                result = client.compute(opened[_IMAGE].sum()).result()
            assert float(result) == 435.0
            pins = store.serialized_reader_pin_snapshot()
            assert pins.object_ids == {object_id}
            store.release_serialized_reader_pins(pins)
            assert set(tmp_path.iterdir()) == {path}
        finally:
            opened.close()


def test_workspace_writer_waits_only_for_active_hdf5_reader(
    tmp_path: pathlib.Path,
) -> None:
    import h5py

    path = tmp_path / "workspace.itws"
    write_started = threading.Event()
    write_waiting = threading.Event()
    write_finished = threading.Event()
    errors: list[BaseException] = []

    with workspace_store.WorkspaceStore(path, create=True) as store:

        def _write() -> None:
            write_started.set()
            try:
                with store.write_session(on_contention=write_waiting.set) as h5_file:
                    h5_file.attrs["overlap_test"] = True
            except BaseException as exc:
                errors.append(exc)
            finally:
                write_finished.set()

        with h5py.File(path, "r", locking="best-effort"):
            writer = threading.Thread(target=_write)
            writer.start()
            assert write_started.wait(2)
            assert write_waiting.wait(2)
            assert not write_finished.is_set()
            assert store.generations() == ()

        writer.join(2)
        assert not writer.is_alive()
        assert write_finished.is_set()
        assert errors == []
        assert store.h5_file.attrs["overlap_test"]


def test_workspace_cleanup_can_defer_contention_and_retry_later(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    path = tmp_path / "workspace.itws"
    attempts = 0

    def _defer() -> None:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("cleanup deferred")

    def _unexpected_wait(_delay) -> None:
        pytest.fail("Deferred cleanup must not sleep before returning")

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            h5_file.require_group(store.object_path("obsolete"))
        store.publish(_manifest())

        with h5py.File(path, "r", locking="best-effort"):
            with monkeypatch.context() as patch:
                patch.setattr(workspace_store.time, "sleep", _unexpected_wait)
                with pytest.raises(RuntimeError, match="cleanup deferred"):
                    store.collect_garbage(on_contention=_defer)

            assert attempts == 1
            assert not store.write_in_progress
            assert not store._write_opening
            with store.read_session() as h5_file:
                assert store.object_path("obsolete") in h5_file

        assert not store.collect_garbage()
        with store.read_session() as h5_file:
            assert store.object_path("obsolete") not in h5_file


def test_workspace_store_reentrant_and_writer_owned_read_sessions(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.read_session() as outer, store.read_session() as inner:
            assert inner is outer

        with store.write_session() as writable, store.read_session() as reader:
            assert reader is writable


@pytest.mark.parametrize(
    "operation",
    [
        "construct",
        "get_variables",
        "get_attrs",
        "get_dimensions",
        "get_parent_dimensions",
        "get_encoding",
        "load",
        "tree",
    ],
)
@pytest.mark.parametrize("attached", [False, True])
def test_workspace_metadata_retains_handle_until_operation_finishes(
    tmp_path: pathlib.Path, monkeypatch, operation: str, attached: bool
) -> None:
    import xarray.backends.h5netcdf_ as h5netcdf_backend

    path = tmp_path / "workspace.itws"
    object_id = "payload"
    dataset = xr.Dataset(
        {_IMAGE: (("x", "y"), np.arange(6.0).reshape(2, 3))},
        coords={"x": np.arange(2), "y": np.arange(3)},
        attrs={"description": "metadata read"},
    )
    with workspace_store.WorkspaceStore(path, create=True) as owner:
        workspace_storage._write_workspace_generation(
            owner,
            workspace_storage._WorkspaceGenerationPlan(
                manifest=_manifest(object_id),
                objects=(
                    workspace_storage._WorkspaceObjectWrite(object_id, dataset=dataset),
                ),
            ),
            compression_mode="none",
        )
        if not attached:
            owner.close()
        manager = workspace_arrays.WorkspaceFileManager(
            path, object_id=object_id, group_path=owner.object_path(object_id)
        )
        other_reader = workspace_arrays.WorkspaceFileManager(path)
        closed: list[bool] = []
        errors: list[BaseException] = []

        def _collect_if_unlocked() -> None:
            lock = (
                owner.lock if attached else workspace_arrays._workspace_file_lock(path)
            )
            acquired = lock.acquire(blocking=False)
            closed.append(acquired)
            if acquired:
                try:
                    if attached:
                        owner.collect_garbage(max_objects=10)
                    else:
                        other_reader.close()
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    lock.release()

        def _probe_handle_lifetime() -> None:
            if closed:
                return
            collector = threading.Thread(target=_collect_if_unlocked)
            collector.start()
            collector.join(2)
            assert not collector.is_alive()
            assert not errors

        if operation == "construct":
            original_find_root = h5netcdf_backend.find_root_and_group

            def _find_root(group):
                _probe_handle_lifetime()
                return original_find_root(group)

            monkeypatch.setattr(h5netcdf_backend, "find_root_and_group", _find_root)
        elif operation == "tree":
            original_iter = workspace_arrays._iter_h5netcdf_group_paths

            def _iter_groups(group, path="/"):
                _probe_handle_lifetime()
                yield from original_iter(group, path)

            monkeypatch.setattr(
                workspace_arrays, "_iter_h5netcdf_group_paths", _iter_groups
            )

        backend = workspace_arrays._WorkspaceH5NetCDFStore(
            manager,
            group=owner.object_path(object_id),
            mode="r",
        )
        if operation not in {"construct", "tree"}:
            original_acquire = backend._acquire

            def _acquire(needs_lock=True):
                group = original_acquire(needs_lock)
                _probe_handle_lifetime()
                return group

            monkeypatch.setattr(backend, "_acquire", _acquire)
            getattr(backend, operation)()
        elif operation == "tree":
            with workspace_arrays.open_workspace_datatree(path, chunks={}) as tree:
                xr.testing.assert_equal(
                    tree[owner.object_path(object_id)].to_dataset(),
                    dataset,
                )

        assert closed == [False]
        if attached:
            assert not owner.collect_garbage(max_objects=10)
        else:
            other_reader.close()
        with workspace_arrays.open_workspace_dataset(
            path, owner.object_path(object_id), chunks={}
        ) as opened:
            xr.testing.assert_equal(opened.compute(), dataset)
        backend.close()


def test_workspace_metadata_reads_wait_during_established_write(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    metadata_started = threading.Event()
    metadata_finished = threading.Event()
    payload_finished = threading.Event()

    with workspace_store.WorkspaceStore(path, create=True) as store:

        def _read_metadata() -> None:
            metadata_started.set()
            store.generations()
            metadata_finished.set()

        def _read_payload() -> None:
            with store.read_session(allow_during_write=True) as h5_file:
                assert h5_file.id.valid
            payload_finished.set()

        with store.write_session():
            payload_reader = threading.Thread(target=_read_payload)
            payload_reader.start()
            assert payload_finished.wait(2)
            payload_reader.join(2)
            assert not payload_reader.is_alive()

            metadata_reader = threading.Thread(target=_read_metadata)
            metadata_reader.start()
            assert metadata_started.wait(2)
            assert not metadata_finished.wait(0.1)

        metadata_reader.join(2)
        assert metadata_finished.is_set()
        assert not metadata_reader.is_alive()


def test_workspace_writer_does_not_report_wait_without_overlap(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    waiting = threading.Event()

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session(on_contention=waiting.set) as h5_file:
            h5_file.attrs["direct_write"] = True

        assert not waiting.is_set()


def test_workspace_worker_reports_inaccessible_shared_path(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    group_path = workspace_store.WorkspaceStore.object_path("payload")
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            h5_file.require_group(group_path)
        manager = workspace_arrays.WorkspaceFileManager(
            path, object_id="payload", group_path=group_path
        )
        state = manager.__getstate__()
    path.unlink()
    worker_manager = workspace_arrays.WorkspaceFileManager.__new__(
        workspace_arrays.WorkspaceFileManager
    )
    worker_manager.__setstate__(state)

    with pytest.raises(
        workspace_arrays.WorkspaceWorkerAccessError,
        match="same readable file on every worker",
    ):
        worker_manager._read_bounded_variable("data", slice(None))


def test_workspace_worker_waits_for_overlapping_writer(
    tmp_path: pathlib.Path,
) -> None:
    import subprocess
    import sys

    path = tmp_path / "workspace.itws"
    group_path = workspace_store.WorkspaceStore.object_path("payload")
    dataset = xr.Dataset({"data": ("x", np.arange(4, dtype=np.float64))})

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            workspace_arrays._write_workspace_dataset_group_to_file(
                h5_file,
                group_path,
                dataset,
                compression_mode="none",
            )
        manager = workspace_arrays.WorkspaceFileManager(
            path,
            object_id="payload",
            group_path=group_path,
        )
        state = manager.__getstate__()
        code = """
import sys
from erlab.interactive.imagetool.manager._workspace import _arrays
m = _arrays.WorkspaceFileManager.__new__(_arrays.WorkspaceFileManager)
m.__setstate__((
    "erlab-workspace-bounded-reader-v1",
    sys.argv[1], sys.argv[1], sys.argv[2], "payload", sys.argv[3]
))
print("ready", flush=True)
print(float(m._read_bounded_variable("data", slice(None)).sum()), flush=True)
"""
        with store.write_session():
            reader = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    code,
                    str(path),
                    typing.cast("str", state[3]),
                    group_path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if reader.stdout is None:
                raise RuntimeError("Worker stdout is unavailable")
            assert reader.stdout.readline().strip() == "ready"
            assert reader.poll() is None

        stdout, stderr = reader.communicate(timeout=5)
        assert reader.returncode == 0, stderr
        assert float(stdout.strip()) == 6.0


def test_workspace_store_closes_cached_handles_before_fork(
    tmp_path: pathlib.Path,
) -> None:
    import multiprocessing

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("fork is unavailable")

    path = tmp_path / "workspace.itws"
    context = multiprocessing.get_context("fork")
    child_ready = context.Event()
    child_release = context.Event()

    def _wait_in_child() -> None:
        child_ready.set()
        child_release.wait(5)

    with workspace_store.WorkspaceStore(path, create=True) as store:
        _ = store.h5_file
        process = context.Process(target=_wait_in_child)
        process.start()
        try:
            assert child_ready.wait(2)
            with store.write_session() as h5_file:
                h5_file.attrs["written_after_fork"] = True
        finally:
            child_release.set()
            process.join(5)
        assert process.exitcode == 0
        assert store.h5_file.attrs["written_after_fork"]


def test_workspace_worker_rejects_different_file_at_shared_path(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    replacement = tmp_path / "replacement.itws"
    group_path = workspace_store.WorkspaceStore.object_path("payload")
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            h5_file.require_group(group_path)
        manager = workspace_arrays.WorkspaceFileManager(
            path, object_id="payload", group_path=group_path
        )
        state = manager.__getstate__()
    with workspace_store.WorkspaceStore(replacement, create=True):
        pass
    replacement.replace(path)
    worker_manager = workspace_arrays.WorkspaceFileManager.__new__(
        workspace_arrays.WorkspaceFileManager
    )
    worker_manager.__setstate__(state)

    with pytest.raises(
        workspace_store.WorkspaceStoreConflictError,
        match="identity changed",
    ):
        worker_manager._read_bounded_variable("data", slice(None))


def test_workspace_raw_reads_reuse_active_store_handle(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    with (
        workspace_store.WorkspaceStore(path, create=True) as store,
        workspace_arrays._open_workspace_h5_file_for_read(path) as h5_file,
    ):
        assert h5_file is store.h5_file


@pytest.mark.parametrize("schema", [7, 8])
def test_workspace_compaction_keeps_current_state_and_reopens_store(
    tmp_path: pathlib.Path,
    schema: int,
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            objects = h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
            write_image(objects.create_group("obsolete"), np.ones(2_000_000))
            write_image(
                objects.create_group("current"), np.arange(10, dtype=np.float64)
            )
        store.publish(_manifest("obsolete"))
        current = _manifest("current")
        if schema == 7:
            current.pop("operation_graph")
            current["schema_version"] = 7
        store.publish(current)
        size_before = path.stat().st_size
        workspace_id = store.workspace_id

        workspace_storage._compact_workspace_store(store)

        assert workspace_store.WorkspaceStore.active(path) is store
        assert store.workspace_id == workspace_id
        assert store.h5_file.id.valid
        assert set(store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == {
            "current"
        }
        generations = store.generations()
        assert len(generations) == 2
        assert generations[0].manifest == generations[1].manifest
        assert store.current_generation().manifest == current
        assert store.h5_file.attrs["imagetool_workspace_schema_version"] == schema
        assert path.stat().st_size < size_before


def test_workspace_store_active_waits_for_file_replacement(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    prepared_path = tmp_path / "prepared.itws"
    with workspace_store.WorkspaceStore(prepared_path, create=True) as prepared_store:
        with prepared_store.write_session() as h5_file:
            _add_image(h5_file, "prepared")
        prepared_store.publish(_manifest("prepared"))

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            _add_image(h5_file, "current")
        store.publish(_manifest("current"))
        replacement_started = threading.Event()
        allow_replacement = threading.Event()
        lookup_finished = threading.Event()
        lookup_result: list[workspace_store.WorkspaceStore | None] = []
        errors: list[BaseException] = []

        def _replace(source, destination) -> None:
            replacement_started.set()
            if not allow_replacement.wait(2):
                raise TimeoutError("replacement was not released")
            source.replace(destination)

        def _run_replacement() -> None:
            try:
                store.replace_from(prepared_path, _replace)
            except BaseException as exc:
                errors.append(exc)

        def _lookup_active_store() -> None:
            lookup_result.append(workspace_store.WorkspaceStore.active(path))
            lookup_finished.set()

        replacement_thread = threading.Thread(target=_run_replacement)
        lookup_thread = threading.Thread(target=_lookup_active_store)
        replacement_thread.start()
        assert replacement_started.wait(2)
        lookup_thread.start()
        try:
            assert not lookup_finished.wait(0.05)
        finally:
            allow_replacement.set()
        replacement_thread.join(2)
        lookup_thread.join(2)

        assert not replacement_thread.is_alive()
        assert not lookup_thread.is_alive()
        assert errors == []
        assert lookup_result == [store]
        assert store.current_generation().manifest == _manifest("prepared")


def test_workspace_store_reopens_after_failed_file_replacement(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    prepared_path = tmp_path / "prepared.itws"
    prepared_path.write_bytes(b"prepared")
    with workspace_store.WorkspaceStore(path, create=True) as store:
        store.publish(_manifest())

        def _fail_replace(_source, destination) -> None:
            raise PermissionError(f"Cannot replace {destination}")

        with pytest.raises(PermissionError, match="Cannot replace"):
            store.replace_from(prepared_path, _fail_replace)

        assert not store.conflicted
        assert workspace_store.WorkspaceStore.active(path) is store
        assert store.current_generation().manifest == _manifest()


def test_workspace_store_uses_prepared_recovery_if_original_cannot_reopen(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    prepared_path = tmp_path / "prepared.itws"
    with workspace_store.WorkspaceStore(prepared_path, create=True) as prepared_store:
        with prepared_store.write_session() as h5_file:
            _add_image(h5_file, "prepared")
        prepared_store.publish(_manifest("prepared"))

    with workspace_store.WorkspaceStore(path, create=True) as store:
        store.publish(_manifest())

        def _deny_reopen(*, create: bool, workspace_id: str | None = None) -> None:
            del workspace_id
            if create:
                raise AssertionError("Replacement recovery must not create a file")
            raise PermissionError(errno.EACCES, "reopen denied", path)

        monkeypatch.setattr(store, "_open", _deny_reopen)
        monkeypatch.setattr(workspace_store, "_FILE_ACCESS_RETRY_DELAYS", (0.0, 0.0))
        monkeypatch.setattr(workspace_store.time, "sleep", lambda _delay: None)

        def _fail_replace(_source, destination) -> None:
            raise PermissionError(f"Cannot replace {destination}")

        with pytest.raises(PermissionError, match="Cannot replace"):
            store.replace_from(prepared_path, _fail_replace)

        assert store.conflicted
        assert workspace_store.WorkspaceStore.active(path) is store
        assert store.current_generation().manifest == _manifest("prepared")


def test_workspace_store_retries_reopen_after_successful_replacement(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    prepared_path = tmp_path / "prepared.itws"
    with workspace_store.WorkspaceStore(prepared_path, create=True) as prepared_store:
        with prepared_store.write_session() as h5_file:
            _add_image(h5_file, "prepared")
        prepared_store.publish(_manifest("prepared"))

    with workspace_store.WorkspaceStore(path, create=True) as store:
        store.publish(_manifest())
        original_open = store._open
        reopen_attempts = 0
        delays: list[float] = []

        def _open_with_transient_denial(
            *, create: bool, workspace_id: str | None = None
        ) -> None:
            nonlocal reopen_attempts
            del workspace_id
            reopen_attempts += 1
            if reopen_attempts < 3:
                raise PermissionError(errno.EACCES, "reopen denied", path)
            original_open(create=create)

        monkeypatch.setattr(store, "_open", _open_with_transient_denial)
        monkeypatch.setattr(workspace_store, "_FILE_ACCESS_RETRY_DELAYS", (0.0, 0.0))
        monkeypatch.setattr(workspace_store.time, "sleep", delays.append)

        store.replace_from(
            prepared_path,
            lambda source, destination: source.replace(destination),
        )

        assert reopen_attempts == 3
        assert delays == [0.0, 0.0]
        assert workspace_store.WorkspaceStore.active(path) is store
        assert store.current_generation().manifest == _manifest("prepared")


def test_workspace_compaction_retains_prepared_recovery_file(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    recovery_path: pathlib.Path | None = None
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            _add_image(h5_file, "current")
        store.publish(_manifest("current"))

        def _deny_reopen(*, create: bool, workspace_id: str | None = None) -> None:
            del workspace_id
            if create:
                raise AssertionError("Replacement recovery must not create a file")
            raise PermissionError(errno.EACCES, "reopen denied", path)

        def _fail_replace(*_args, **_kwargs) -> None:
            raise PermissionError(errno.EACCES, "replace denied", path)

        monkeypatch.setattr(store, "_open", _deny_reopen)
        monkeypatch.setattr(workspace_storage, "_replace_workspace_file", _fail_replace)
        monkeypatch.setattr(workspace_store, "_FILE_ACCESS_RETRY_DELAYS", (0.0,))
        monkeypatch.setattr(workspace_store.time, "sleep", lambda _delay: None)

        with pytest.raises(PermissionError, match="replace denied"):
            workspace_storage._compact_workspace_store(store)

        recovery_path = store.recovery_path
        assert recovery_path is not None
        assert recovery_path.exists()
        assert store.conflicted
        assert store.current_generation().manifest == _manifest("current")

    assert recovery_path is not None
    assert not recovery_path.exists()


def test_workspace_compaction_does_not_overwrite_external_replacement(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    external_path = tmp_path / "external.itws"
    with workspace_store.WorkspaceStore(external_path, create=True) as external_store:
        with external_store.write_session() as h5_file:
            _add_image(h5_file, "external")
        external_store.publish(_manifest("external"))

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            _add_image(h5_file, "current")
        store.publish(_manifest("current"))
        original_release = store._release_handle
        replacement_installed = False

        def _release_and_replace_document() -> None:
            nonlocal replacement_installed
            original_release()
            if not replacement_installed:
                replacement_installed = True
                external_path.replace(path)

        monkeypatch.setattr(store, "_release_handle", _release_and_replace_document)

        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            workspace_storage._compact_workspace_store(store)

        assert store.conflicted
        assert workspace_store.WorkspaceStore.active(path) is store
        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            _ = store.h5_file
        store.close()
        with workspace_store.WorkspaceStore(path) as replacement_store:
            assert replacement_store.current_generation().manifest == _manifest(
                "external"
            )


def test_workspace_compaction_rejects_replacement_after_identity_check(
    monkeypatch, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "workspace.itws"
    external_path = tmp_path / "external.itws"
    with workspace_store.WorkspaceStore(external_path, create=True) as external_store:
        with external_store.write_session() as h5_file:
            _add_image(h5_file, "external")
        external_store.publish(_manifest("external"))

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            _add_image(h5_file, "current")
        store.publish(_manifest("current"))
        original_require_identity = store._require_path_identity

        def _replace_after_identity_check(expected: tuple[int, int]) -> None:
            original_require_identity(expected)
            external_path.replace(path)

        monkeypatch.setattr(
            store, "_require_path_identity", _replace_after_identity_check
        )

        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            workspace_storage._compact_workspace_store(store)

        assert store.conflicted
        assert store.current_generation().manifest == _manifest("current")
        store.close()
        with workspace_store.WorkspaceStore(path) as replacement_store:
            assert replacement_store.current_generation().manifest == _manifest(
                "external"
            )


def test_workspace_compaction_preserves_leased_and_serialized_payloads(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            objects = h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
            _add_image(objects.file, "leased")
            _add_image(objects.file, "serialized")
            _add_image(objects.file, "current")
        store.publish(_manifest("leased"))
        store.publish(_manifest("current"))
        store.acquire_object("leased")
        workspace_store.WorkspaceStore.pin_serialized_reader(
            workspace_id=store.workspace_id,
            path=path,
            object_id="serialized",
            legacy_group_path=None,
        )

        workspace_storage._compact_workspace_store(store)

        assert set(store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == {
            "current",
            "leased",
            "serialized",
        }

        confirmed_pins = store.serialized_reader_pin_snapshot()
        workspace_store.WorkspaceStore.pin_serialized_reader(
            workspace_id=store.workspace_id,
            path=path,
            object_id="serialized",
            legacy_group_path=None,
        )
        workspace_storage._compact_workspace_store(
            store,
            discard_serialized_reader_pins=confirmed_pins,
        )

        assert set(store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == {
            "current",
            "leased",
            "serialized",
        }

        discarded_pins = store.serialized_reader_pin_snapshot()
        workspace_storage._compact_workspace_store(
            store,
            discard_serialized_reader_pins=discarded_pins,
        )

        assert set(store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == {
            "current",
            "leased",
        }
        assert store.serialized_reader_pin_snapshot() == discarded_pins
        assert discarded_pins.object_ids == {"serialized"}
        store.release_serialized_reader_pins(discarded_pins)
        assert store.serialized_reader_pin_snapshot().empty
        store.release_object("leased")
        assert not store.collect_garbage(max_objects=1)
        remaining = set(store.h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP])
        assert remaining == {"current"}


def test_workspace_legacy_reader_candidates_do_not_open_file(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            h5_file.require_group("legacy/payload").create_dataset(
                "data", data=np.arange(4.0)
            )
            h5_file.require_group("empty")
            h5_file.create_dataset("not-a-group", data=np.arange(2.0))
            _add_image(h5_file, "current")

        readers = [
            workspace_arrays.WorkspaceFileManager(path, group_path=group_path)
            for group_path in (
                "/",
                "/legacy",
                "/legacy/payload",
                "/empty",
                "/missing",
                "/not-a-group",
            )
        ]
        readers.append(
            workspace_arrays.WorkspaceFileManager(
                path, object_id="current", group_path=store.object_path("current")
            )
        )
        try:
            with monkeypatch.context() as patch:
                patch.setattr(
                    store,
                    "read_session",
                    lambda: pytest.fail("Reader candidates must not open the file"),
                )
                assert store.leased_legacy_group_candidates == {
                    "/legacy",
                    "/legacy/payload",
                    "/empty",
                    "/missing",
                    "/not-a-group",
                }
            assert store.leased_legacy_group_paths == {"/legacy/payload"}
        finally:
            for reader in readers:
                reader.close()


def test_workspace_empty_legacy_reader_leases_do_not_open_file(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    path = tmp_path / "workspace.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            _add_image(h5_file, "current")
        reader = workspace_arrays.WorkspaceFileManager(
            path, object_id="current", group_path=store.object_path("current")
        )
        try:
            monkeypatch.setattr(
                store,
                "read_session",
                lambda: pytest.fail("Empty legacy leases must not open the file"),
            )
            assert not store.leased_legacy_group_candidates
            assert not store.leased_legacy_group_paths
        finally:
            reader.close()


def test_workspace_compaction_preserves_serialized_legacy_group(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    dataset = xr.Dataset({"data": ("x", np.arange(5, dtype=np.float64))})
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            workspace_arrays._write_workspace_dataset_group_to_file(
                h5_file, "legacy/imagetool", dataset, compression_mode="none"
            )
            _add_image(h5_file, "current")
        store.publish(_manifest("current"))
        manager = workspace_arrays.WorkspaceFileManager(
            path,
            group_path="/legacy/imagetool",
        )
        manager.__getstate__()
        del manager
        gc.collect()
        assert store.leased_legacy_group_paths == set()

        workspace_storage._compact_workspace_store(store)

        assert "legacy/imagetool" in store.h5_file
        opened = workspace_arrays.open_workspace_dataset(
            path, "legacy/imagetool", chunks={}
        )
        try:
            assert float(opened["data"].sum().compute()) == 10.0
        finally:
            opened.close()


def test_workspace_store_switch_keeps_preserved_lazy_readers(
    tmp_path: pathlib.Path,
) -> None:
    source_path = tmp_path / "source.itws"
    target_path = tmp_path / "target.itws"
    dataset = xr.Dataset({_IMAGE: ("x", np.arange(5, dtype=np.float64))})
    with workspace_store.WorkspaceStore(source_path, create=True) as source_store:
        with source_store.write_session() as h5_file:
            for group_path in (
                source_store.object_path("old"),
                source_store.object_path("current"),
                "/legacy/imagetool",
            ):
                workspace_arrays._write_workspace_dataset_group_to_file(
                    h5_file,
                    group_path,
                    dataset,
                    compression_mode="none",
                )
        source_store.publish(_manifest("current"))
        old_reader = workspace_arrays.open_workspace_dataset(
            source_path, source_store.object_path("old"), chunks={}
        )
        legacy_reader = workspace_arrays.open_workspace_dataset(
            source_path, "/legacy/imagetool", chunks={}
        )
        try:
            plan = workspace_storage._WorkspaceGenerationPlan(
                manifest=_manifest("current"),
                objects=(
                    workspace_storage._WorkspaceObjectWrite(
                        "current",
                        source_file=str(source_path),
                        source_path=source_store.object_path("current"),
                    ),
                    workspace_storage._WorkspaceObjectWrite(
                        "old",
                        source_file=str(source_path),
                        source_path=source_store.object_path("old"),
                    ),
                ),
                preserved_groups=(
                    workspace_storage._WorkspaceGroupCopy(
                        source_file=str(source_path),
                        source_path="/legacy/imagetool",
                        target_path="/legacy/imagetool",
                    ),
                ),
            )
            with workspace_store.WorkspaceStore(
                target_path, create=True
            ) as target_store:
                workspace_storage._write_workspace_generation(
                    target_store, plan, compression_mode="none"
                )

            source_store.switch_path(target_path)
            source_path.unlink()

            import dask

            with dask.config.set(scheduler="processes"):
                assert float(old_reader[_IMAGE].sum().compute()) == 10.0
                assert float(legacy_reader[_IMAGE].sum().compute()) == 10.0
        finally:
            old_reader.close()
            legacy_reader.close()


def test_workspace_store_rejects_replaced_document_path(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "workspace.itws"
    replacement = tmp_path / "replacement.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        with workspace_store.WorkspaceStore(replacement, create=True):
            pass
        path.unlink()
        replacement.rename(path)

        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            store.publish(_manifest())
        assert store.conflicted
        assert workspace_store.WorkspaceStore.active(path) is store
        with pytest.raises(workspace_store.WorkspaceStoreConflictError):
            _ = store.h5_file


@pytest.mark.parametrize(
    "replace_open_file",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                os.name == "nt", reason="Windows cannot replace an open HDF5 file"
            ),
        ),
    ],
)
def test_workspace_store_conflict_keeps_lazy_data_for_save_as(
    tmp_path: pathlib.Path,
    replace_open_file: bool,
) -> None:
    path = tmp_path / "workspace.itws"
    replacement = tmp_path / "replacement.itws"
    recovered = tmp_path / "recovered.itws"
    dataset = xr.Dataset({_IMAGE: ("x", np.arange(5, dtype=np.float64))})

    with workspace_store.WorkspaceStore(path, create=True) as store:
        with store.write_session() as h5_file:
            workspace_arrays._write_workspace_dataset_group_to_file(
                h5_file,
                store.object_path("current"),
                dataset,
                compression_mode="none",
            )
        store.publish(_manifest("current"))
        opened = workspace_arrays.open_workspace_dataset(
            path, store.object_path("current"), chunks={}
        )
        try:
            with workspace_store.WorkspaceStore(replacement, create=True) as other:
                with other.write_session() as h5_file:
                    _add_image(h5_file, "external")
                other.publish(_manifest("external"))
            if replace_open_file:
                replacement.replace(path)
            else:
                # Exercise stale identity recovery even where the OS prevents
                # replacement of a file with an open reader.
                replacement_stat = replacement.stat()
                store._path_identity = (
                    replacement_stat.st_dev,
                    replacement_stat.st_ino,
                )

            with pytest.raises(workspace_store.WorkspaceStoreConflictError):
                store.publish(_manifest("current"))

            assert store.conflicted
            assert float(opened[_IMAGE].sum().compute()) == 10.0
            plan = workspace_storage._WorkspaceGenerationPlan(
                manifest=_manifest("current"),
                objects=(
                    workspace_storage._WorkspaceObjectWrite(
                        "current",
                        source_file=str(path),
                        source_path=store.object_path("current"),
                    ),
                ),
            )
            with workspace_store.WorkspaceStore(recovered, create=True) as target:
                workspace_storage._write_workspace_generation(
                    target, plan, compression_mode="none"
                )

            store.switch_path(recovered)
            assert not store.conflicted
            assert float(opened[_IMAGE].sum().compute()) == 10.0
        finally:
            opened.close()

    with workspace_store.WorkspaceStore(
        path if replace_open_file else replacement
    ) as replacement_store:
        assert replacement_store.current_generation().manifest == _manifest("external")


@pytest.mark.parametrize("with_coordinates", [True, False])
def test_checkpoint_comparison_preserves_netcdf_values(tmp_path, with_coordinates):
    coords = {"x": [3, 4, 5]} if with_coordinates else {}
    data = xr.DataArray([2.0, 3.0, 4.0], dims="x", coords=coords)
    registry = _ProvenanceRevisionStore()
    key = registry.add(data, full_data())
    (write,) = workspace_revisions.revision_object_writes(
        registry, registry.reachable((key,))
    )
    path = tmp_path / "encoded.itws"
    encoding = (
        {"scale_factor": 0.5, "add_offset": 1.0, "_FillValue": -999, "dtype": "int16"}
        if with_coordinates
        else {"_FillValue": None}
    )
    write.dataset.to_netcdf(
        path,
        group="scan",
        engine="h5netcdf",
        encoding={_persistence_constants.ITOOL_DATA_NAME: encoding},
    )
    loaded = workspace_revisions._read_revision_checkpoint(
        str(path), "scan", load_data=True
    )
    xr.testing.assert_identical(loaded, data)


@pytest.mark.parametrize("load_data", [True, False])
@pytest.mark.parametrize("chunked", [True, False])
def test_checkpoint_restores_each_variables_calculation_chunks(
    tmp_path, chunked, load_data
):
    registry = _ProvenanceRevisionStore()
    data = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"))
    if chunked:
        data = data.chunk({"x": (1, 3), "y": (2, 1, 3)})
    data = data.assign_coords(
        offset=xr.DataArray(np.arange(4.0), dims="x").chunk({"x": (3, 1)}),
        sample=("y", np.arange(6)),
    )
    key = "calculated"
    registry.adopt_result(key, data, full_data(), "window")
    (write,) = workspace_revisions.revision_object_writes(
        registry, registry.reachable((key,))
    )
    path = tmp_path / "layout.h5"
    ds = write.dataset
    ds.to_netcdf(path, group="current", engine="h5netcdf")
    restored = workspace_revisions._read_revision_checkpoint(
        str(path), "current", load_data
    )
    assert restored.chunks == data.chunks
    assert restored.offset.chunks == data.offset.chunks
    assert restored.sample.chunks is None
    xr.testing.assert_identical(restored, data)
    del ds.attrs["revision_chunks"]
    legacy_path = tmp_path / "legacy.h5"
    ds.to_netcdf(legacy_path, group="legacy", engine="h5netcdf")
    legacy = workspace_revisions._read_revision_checkpoint(
        str(legacy_path), "legacy", load_data
    )
    assert (legacy.chunks is None) == load_data
    xr.testing.assert_identical(legacy, data)
