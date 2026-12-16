"""Manager workspaces written by released versions of ERLabPy."""

import gzip
import pathlib

import numpy as np
import pytest
import xarray as xr

import erlab
from erlab.interactive._mesh import MeshTool
from erlab.interactive.imagetool.manager._revisions import _RevisionCheckpointSource
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    select_child_tool,
    select_tools,
)
from tests.interactive.imagetool.manager.workspace._support import (
    _current_workspace_manifest,
)


def _released_workspace(tmp_path: pathlib.Path, name: str) -> pathlib.Path:
    """Unpack a private copy of a workspace from a released writer."""
    archive = pathlib.Path(__file__).with_name("released") / f"{name}.itws.gz"
    workspace = tmp_path / f"{name}.itws"
    workspace.write_bytes(gzip.decompress(archive.read_bytes()))
    return workspace


def _open(manager, path, *, replace=True, associate=True):
    assert manager._workspace_controller.loading._load_workspace_file(
        path, replace=replace, associate=associate, mark_dirty=False, select=False
    )
    return manager._operations.graph


def _reject_read(*args, **kwargs):
    pytest.fail("Reading a checkpoint during workspace recovery")


def test_released_duplicate_follows_its_own_parent(
    manager_context, tmp_path, monkeypatch
) -> None:
    original = _released_workspace(tmp_path, "v3.30.1-duplicate")
    saved = tmp_path / "saved.itws"
    scan = xr.DataArray(
        np.arange(24, dtype=np.float32).reshape(2, 3, 4) + 1,
        dims=("z", "x", "y"),
        coords={"z": [10.0, 11.0], "x": np.arange(3.0), "y": np.arange(4.0)},
        name="scan",
    )
    with manager_context() as manager:
        for path in (original, saved):
            with monkeypatch.context() as patch:
                patch.setattr(_RevisionCheckpointSource, "read_data", _reject_read)
                graph = _open(manager, path)
                roots = [manager._node_for_target(index) for index in (0, 1)]
                children = [node._childtool_indices[0] for node in roots]
                result = manager._node_for_target(2).uid
                first_key, second_key = map(graph.current_revision, children)
                assert first_key != second_key
                store = manager._provenance_revisions
                if path == original:
                    assert (
                        store.get(first_key).checkpoint
                        is store.get(second_key).checkpoint
                    )
                # The older writer recorded one ID for both interpolation inputs.
                application = graph.revision(graph.current_revision(result)).producer
                assert application.inputs == (
                    ("data", second_key),
                    ("target", first_key),
                )
                assert graph.followed_entries(result) == set(children)
                assert not graph.is_stale(result)
                for root, child in zip(roots, children, strict=True):
                    assert (
                        store.get(graph.current_revision(child)).source_owner_uid
                        == child
                    )
                    assert graph.followed_entries(child) == {root.uid}
                    assert root.imagetool is None
                    assert manager._child_node(child).imagetool is None
            if path == original:
                manager._workspace_controller.saving._save_workspace_document(saved)

        first, second = children
        for index, child in enumerate(children):
            changed = scan + 100 * (index + 1)
            manager.get_imagetool(index).slicer_area.replace_source_data(changed)
            assert graph.is_stale(child)
            assert not graph.is_stale(children[1 - index])
            graph.refresh(child)
            xr.testing.assert_identical(
                manager._child_node(child).current_source_data(), changed.isel(z=1)
            )
            if index == 0:
                xr.testing.assert_identical(
                    graph.data(graph.current_revision(second)), scan.isel(z=1)
                )
        xr.testing.assert_identical(
            graph.data(graph.current_revision(first)), (scan + 100).isel(z=1)
        )
        # Save again after the slices diverge. The displayed interpolation still
        # uses the old values until the user asks for a refresh.
        updated = tmp_path / "updated.itws"
        manager._workspace_controller.saving._save_workspace_document(updated)
        graph = _open(manager, updated)
        assert graph.is_stale(result)
        original_slice = scan.isel(z=1)
        xr.testing.assert_identical(
            graph.data(graph.current_revision(result)),
            original_slice.interp_like(original_slice),
        )
        graph.refresh(result)
        xr.testing.assert_identical(
            graph.data(graph.current_revision(result)),
            (scan + 200).isel(z=1).interp_like((scan + 100).isel(z=1)),
        )


@pytest.mark.parametrize("shared_revisions", [False, True])
def test_selected_import_of_migrated_duplicate_keeps_its_own_sources(
    manager_context, tmp_path, monkeypatch, shared_revisions
) -> None:
    original = _released_workspace(tmp_path, "v3.30.1-duplicate")
    saved = tmp_path / "migrated.itws"
    combined = tmp_path / "combined.itws"
    with manager_context() as manager:
        _open(manager, original, associate=False)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(saved)
        manifest = _current_workspace_manifest(saved)
        nodes = manifest["nodes"]
        assert all("current_revision_id" not in node for node in nodes)
        if not shared_revisions:
            # Unrelated windows can have the same IDs as the incoming windows.
            manager.remove_all_tools()
            other = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
            for node in nodes:
                manager.add_imagetool(
                    erlab.interactive.imagetool.ImageTool(other, _in_manager=True),
                    uid=node["uid"],
                    show=False,
                )
        existing = set(manager._tool_graph.nodes)
        # Import the second scan, its slice and the interpolation. The target
        # slice must stay closed even though its old ID exists in this Manager.
        selected = {
            node["path"] for node in nodes if node["path"].split("/")[0] in {"1", "2"}
        }
        with monkeypatch.context() as patch:
            patch.setattr(_RevisionCheckpointSource, "read_data", _reject_read)
            assert controller.loading._from_h5py_workspace_file(
                saved, manifest, replace=False, mark_dirty=True, selected_paths=selected
            )
            scan, result = (
                node
                for node in manager._tool_graph.root_wrappers.values()
                if node.uid not in existing
            )
            child = manager._child_node(scan._childtool_indices[0])
            graph = manager._operations.graph
            store = manager._provenance_revisions
            assert graph.followed_entries(child.uid) == {scan.uid}
            for node in (scan, child, result):
                key = graph.source_revision(node.uid)
                assert node.current_revision_id == key
                assert store.get(key).source_owner_uid == node.uid
            record = store.get(graph.current_revision(result.uid))
            source, target = record.provenance_spec.replay_inputs
            assert source.node_uid == child.uid
            assert target.node_uid not in manager._tool_graph.nodes
            assert store.get(target.revision_id).source_owner_uid == target.node_uid
            assert graph.followed_entries(result.uid) == {child.uid, target.node_uid}
            controller.saving._save_workspace_document(combined)
            graph = _open(manager, combined)

        assert manager.dependency_status_for_uid(result.uid) == "missing"
        values = manager._node_for_target(scan.uid).current_source_data()
        manager.get_imagetool(scan.uid).slicer_area.replace_source_data(values + 100)
        graph.refresh(result.uid)
        xr.testing.assert_identical(
            graph.data(graph.current_revision(result.uid)),
            (values + 100).isel(z=1).interp_like(values.isel(z=1)),
        )


def test_released_slice_reload_after_restoring_file(
    manager_context, tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    original = _released_workspace(tmp_path, "v3.29.1-slice")
    saved = tmp_path / "saved.itws"
    missing = tmp_path / "scan-329.h5"
    scan = xr.DataArray(
        np.arange(120, dtype=np.float32).reshape(3, 5, 8),
        dims=("z", "x", "y"),
        coords={"z": [3.0, 4.0, 5.0], "x": np.arange(5.0), "y": np.arange(8.0)},
        name="scan",
        attrs={"units": "counts"},
    )
    with manager_context() as manager:
        for path in (original, saved):
            with monkeypatch.context() as patch:
                patch.setattr(_RevisionCheckpointSource, "read_data", _reject_read)
                graph = _open(manager, path)
                source = manager._node_for_target(0)
                (uid,) = source._childtool_indices
                assert graph.followed_entries(uid) == {source.uid}
                assert missing.name in manager._operations.reload_problem(uid)
                assert source.imagetool is None
                assert manager._child_node(uid).imagetool is None
            if path == original:
                manager._workspace_controller.saving._save_workspace_document(saved)
                assert "operation_graph" in _current_workspace_manifest(saved)

        child = manager._child_node(uid)
        before = [graph.current_revision(key) for key in (source.uid, uid)]
        xr.testing.assert_identical(graph.data(before[0]), scan)
        xr.testing.assert_identical(graph.data(before[1]), scan.isel(z=1))
        changed = scan.copy(data=scan.values * 2).assign_coords(x=np.arange(5.0) * 2)
        changed.to_netcdf(missing, engine="h5netcdf")
        assert manager._operations.reload_problem(uid) is None
        choices = iter(("cancel", "replace"))
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda resets: next(choices),
        )
        assert not manager._operations.update(uid, reload=True)
        assert [graph.current_revision(key) for key in (source.uid, uid)] == before
        xr.testing.assert_identical(child.current_source_data(), scan.isel(z=1))
        assert manager._operations.update(uid, reload=True)
        xr.testing.assert_identical(source.current_source_data(), changed)
        xr.testing.assert_identical(child.current_source_data(), changed.isel(z=1))


@pytest.mark.parametrize(
    ("name", "slot", "role"),
    [
        ("v3.27.3-missing-shift", "shift", "source"),
        ("v3.30.1-missing-input", "target", "displayed"),
    ],
)
def test_released_workspace_with_closed_input(
    tmp_path, manager_context, monkeypatch, name, slot, role
) -> None:
    original = _released_workspace(tmp_path, name)
    saved = tmp_path / "saved.itws"
    copied = []
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
    with manager_context() as manager:
        monkeypatch.setattr(manager, "_prompt_replay_input_name", lambda _node: "data")
        workspace = manager._workspace_controller
        for path in (original, saved):
            _open(manager, path)
            source, result = manager._tool_graph.root_wrappers.values()
            spec = result.provenance_spec
            primary, missing = spec.replay_inputs
            assert primary.node_uid == source.uid
            assert primary.data_role == missing.data_role == role
            assert missing.name == slot
            assert missing.follow_source
            assert missing.node_uid is not None
            assert missing.node_uid not in manager._tool_graph.nodes
            assert manager.dependency_status_for_uid(result.uid) == "missing"
            reason = manager._reload_unavailable_reason_for_target(result.index)
            assert result.imagetool is None
            store = manager._provenance_revisions
            assert not store._data

            scan = source.current_source_data()
            if slot == "shift":
                # The older writer saved only the window reference.
                assert missing.revision_id is None
                assert reason
                assert missing.label in reason
                operand = xr.DataArray([0.0, 1.0, -1.0], dims="x", coords={"x": scan.x})
                expected = erlab.analysis.transform.shift(scan, -operand, along="eV")
            else:
                assert reason is None
                operand = store.resolve_data(missing.revision_id)
                assert operand.name == "grid"
                expected = scan.interp_like(operand)
            xr.testing.assert_identical(result.current_source_data(), expected)
            manager.tree_view.clearSelection()
            select_tools(manager, [result.index])
            manager._update_info()
            manager._metadata_copy_full_action.trigger()
            replay = _exec_generated_code(copied.pop(), {"data": scan, slot: operand})
            xr.testing.assert_identical(replay[spec.active_name], expected)
            if path == original:
                workspace.saving._save_workspace_document(saved)


def test_released_interpolation_edit_uses_saved_grid(
    tmp_path, manager_context, accept_dialog
) -> None:
    path = _released_workspace(tmp_path, "v3.30.1-missing-input")
    saved = tmp_path / "edited.itws"
    with manager_context() as manager:
        _open(manager, path)
        source, result = manager._tool_graph.root_wrappers.values()
        manager.get_imagetool(result.index)
        manager._set_metadata_node(result)
        grid_input = result.provenance_spec.replay_inputs[1]
        grid = manager._provenance_revisions.resolve_data(grid_input.revision_id)
        expected = source.current_source_data().interp_like(grid, method="nearest")
        assert not expected.identical(result.current_source_data())

        editor = manager._provenance_edit_controller
        row = result.derivation_display_rows[-1]
        assert editor.can_edit_row(row) == (True, "")
        accept_dialog(
            lambda: editor.edit_row(row),
            pre_call=lambda dialog: dialog.method_combo.setCurrentText("nearest"),
        )
        xr.testing.assert_identical(result.current_source_data(), expected)
        manager._workspace_controller.saving._save_workspace_document(saved)
        _open(manager, saved)
        _, edited = manager._tool_graph.root_wrappers.values()
        xr.testing.assert_identical(edited.current_source_data(), expected)
        assert edited.provenance_spec.replay_inputs[1] == grid_input
        assert manager.dependency_status_for_uid(edited.uid) == "missing"


def test_released_workspace_reloads_only_the_imported_scan(
    tmp_path, manager_context
) -> None:
    path = _released_workspace(tmp_path, "v3.30.1-missing-input")
    with manager_context() as manager:
        _open(manager, path, associate=False)
        _open(manager, path, replace=False, associate=False)
        _, original, scan, result = manager._tool_graph.root_wrappers.values()
        source, grid = result.provenance_spec.replay_inputs
        assert source.node_uid == scan.uid
        assert grid.node_uid != original.provenance_spec.replay_inputs[1].node_uid
        unchanged = original.current_source_data()
        manager.get_imagetool(scan.index).slicer_area.replace_source_data(
            scan.current_source_data() + 100
        )
        assert manager._lineage_controller._reload_target_with_continuations(
            result.index, ()
        )
        xr.testing.assert_identical(result.current_source_data(), unchanged + 100)
        xr.testing.assert_identical(original.current_source_data(), unchanged)
        assert result.provenance_spec.replay_inputs[1] == grid
        assert manager.dependency_status_for_uid(result.uid) == "missing"


def test_released_mesh_outputs_keep_accepted_values_until_refresh(
    accept_dialog, manager_context, monkeypatch, qtbot, tmp_path
) -> None:
    original = _released_workspace(tmp_path, "v3.30.1-tool-output")
    saved = tmp_path / "saved.itws"
    # v3.30.1 saved both output windows but only the current editor settings.
    # The user changed feather from 0 to 1 after opening the two outputs.
    x = np.arange(16)
    corrected = xr.DataArray(
        np.broadcast_to(1.0 + x[:, None], (16, 16)),
        coords={"alpha": x, "eV": x},
        name="scan",
    )
    mesh = corrected.copy(data=np.tile([0.5, 1.0, 2.0, 1.0], (16, 4)))

    with manager_context() as manager:
        workspace = manager._workspace_controller

        def open_outputs(path):
            _open(manager, path, associate=False)
            root = manager._node_for_target(0)
            (editor,) = root._childtool_indices
            tool = manager.get_childtool(editor)
            assert isinstance(tool, MeshTool)
            assert tool.feather_spin.value() == 1.0
            outputs = manager._child_node(editor)._childtool_indices
            for uid, expected, result in zip(
                outputs, (corrected, mesh), ("corrected", "mesh"), strict=True
            ):
                node = manager._child_node(uid)
                assert node.parent_uid == editor
                assert node.output_id == f"meshtool.{result}_output"
                assert node.provenance_spec.active_name == result
                assert node.provenance_spec.replay_inputs[0].node_uid == root.uid
                xr.testing.assert_allclose(node.current_public_data(), expected)
            return tool, outputs

        def check_missing_result(dialog):
            assert dialog.auto_update_check.isEnabled()
            assert not dialog.update_button.isVisible()
            assert dialog.save_button.isDefault()

        def update_now(dialog):
            assert dialog.update_button.isVisible()
            assert dialog.update_button.isEnabled()
            dialog.update_button.click()

        with monkeypatch.context() as patch:
            patch.setattr(
                erlab.analysis.mesh,
                "remove_mesh",
                lambda *args, **kwargs: pytest.fail("Repeated mesh removal"),
            )
            open_outputs(original)
            workspace.saving._save_workspace_document(saved)
            tool, (corr_uid, mesh_uid) = open_outputs(saved)
            child = manager._child_node(corr_uid)
            accept_dialog(
                child.show_source_update_dialog, pre_call=check_missing_result
            )
            assert child.source_state == "stale"
            assert not manager._lineage_controller._refresh_source_chain_to_uid(
                corr_uid
            )
            assert child.source_state == "unavailable"
            xr.testing.assert_allclose(child.current_public_data(), corrected)

        copied = []
        monkeypatch.setattr(manager, "_prompt_replay_input_name", lambda _: "scan")
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        select_child_tool(manager, mesh_uid)
        manager._update_info(uid=mesh_uid)
        manager._metadata_copy_full_action.trigger()
        (code,) = copied
        replay = _exec_generated_code(code, {"scan": corrected / mesh})
        xr.testing.assert_allclose(replay["corrected"], corrected)
        xr.testing.assert_allclose(replay["mesh"], mesh)

        tool.update()
        qtbot.waitUntil(lambda: child.source_state == "stale")
        for uid, result, previous in (
            (corr_uid, tool._corrected, corrected),
            (mesh_uid, tool._mesh, mesh),
        ):
            assert result is not None
            assert not np.allclose(result, previous)
            node = manager._child_node(uid)
            accept_dialog(node.show_source_update_dialog, accept_call=update_now)
            assert node.source_state == "fresh"
            xr.testing.assert_identical(node.current_public_data(), result)
