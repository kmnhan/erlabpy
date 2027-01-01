"""Manager workspaces written by released versions of ERLabPy."""

import json

import h5py
import numpy as np
import pytest
import xarray as xr

import erlab
from erlab._provenance._document import SelectedSteps
from erlab._provenance._operations import BoxcarFilterOperation, ThinOperation
from erlab._provenance._revisions import _RevisionCheckpointSource
from erlab.interactive import _persistence_constants
from erlab.interactive._mesh import MeshTool
from erlab.interactive.imagetool.manager._workspace._arrays import (
    _WorkspaceDatasetSharing,
)
from erlab.interactive.imagetool.manager._workspace._store import WorkspaceStore
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    copy_full_code_for_uid,
    select_child_tool,
    select_tools,
    set_transform_launch_mode,
)
from tests.interactive.imagetool.manager.workspace._support import (
    _current_workspace_manifest,
    _current_workspace_manifest_entry,
    _current_workspace_payload_attrs,
    _edit_current_workspace_payload_attrs,
    _released_workspace,
    _request_workspace_save_and_wait,
    _save_legacy_generation,
)


def _open(manager, path, *, replace=True, associate=True):
    assert manager._workspace_controller.loading._load_workspace_file(
        path, replace=replace, associate=associate, mark_dirty=False, select=False
    )
    return manager._operations.graph


def _reject_read(*args, **kwargs):
    pytest.fail("Reading a checkpoint during workspace recovery")


def _thin_console_result(qtbot, manager, tools, action):
    from erlab._provenance._model import script
    from erlab.interactive.imagetool.dialogs import ThinDialog

    result = manager._node_for_target(1)
    if action == "console":
        tools[1].replace(tools[1].thin(eV=2))
    elif action == "paste":
        manager._operations.paste(
            (result.uid,),
            SelectedSteps.from_program(
                script(
                    ThinOperation(mode="per_dim", factors={"eV": 2}), start_label="Scan"
                )
            ),
        )
    else:
        batch = action == "batch"
        if batch:
            scan = tools[0].data
            manager.add_imagetool(
                erlab.interactive.itool(scan + 1, manager=False, execute=False)
            )
            select_tools(manager, [1, 2])
        dialog = ThinDialog(
            result.slicer_area, batch_manager=manager if batch else None
        )
        qtbot.addWidget(dialog)
        dialog.dim_checks["eV"].setChecked(True)
        set_transform_launch_mode(dialog, "replace")
        dialog.accept()
        assert dialog.result() == dialog.DialogCode.Accepted
        if batch:
            xr.testing.assert_identical(tools[2].data, (scan + 1).thin(eV=2))


@pytest.mark.parametrize("origin", ["v3.30.1", "native"])
@pytest.mark.parametrize("action", ["dialog", "batch", "console", "paste"])
def test_replace_console_result_keeps_live_input(
    qtbot, manager_context, tmp_path, monkeypatch, origin, action
):
    from erlab.interactive._code_trust import approve_document_trust
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    with manager_context() as manager:
        workspace = manager._workspace_controller
        tools = ToolsNamespace(manager)
        if origin == "v3.30.1":
            path = _released_workspace(tmp_path, "v3.30.1-console")
            _open(manager, path)
            workspace._set_workspace_code_trust(
                approve_document_trust(
                    manager._workspace_state.code_trust,
                    current_workspace_code_trust_manifest(manager),
                )
            )
        else:
            path = tmp_path / "replaced.itws"
            monkeypatch.setattr(
                workspace, "_workspace_save_dialog", lambda **_: str(path)
            )
            data = xr.DataArray(
                np.arange(189.0).reshape(9, 21),
                coords={
                    "alpha": np.linspace(-1, 1, 9),
                    "eV": np.linspace(-0.1, 0.1, 21),
                },
                name="scan",
            )
            manager.add_imagetool(
                erlab.interactive.itool(data, manager=False, execute=False)
            )
            tools.itool(tools[0] * 2, manager=True, execute=False)
        scan = tools[0].data
        result = manager._node_for_target(1)
        uid = result.uid
        xr.testing.assert_identical(result.current_public_data(), scan * 2)
        _thin_console_result(qtbot, manager, tools, action)

        expected = (scan * 2).thin(eV=2)
        reviewed = current_workspace_code_trust_manifest(manager)
        for reopen, scale in ((False, 3), (True, 5)):
            if reopen:
                assert _request_workspace_save_and_wait(qtbot, manager, native=False)
                _open(manager, path)
            source = manager._node_for_target(0)
            result = manager._node_for_target(uid)
            xr.testing.assert_identical(result.current_public_data(), expected)
            source.slicer_area.replace_source_data(scan * scale)
            manager._flush_idle_work(force=True)
            assert manager.dependency_status_for_uid(uid) == "changed"
            assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
            expected = (scan * scale * 2).thin(eV=2)
            xr.testing.assert_identical(result.current_public_data(), expected)
            assert manager.dependency_status_for_uid(uid) == "current"
            graph = manager._operations.graph
            assert graph.followed_entries(uid) == {source.uid}
            step = graph.revision(graph.source_revision(uid)).producer
            assert isinstance(step.operation, ThinOperation)
            if origin == "v3.30.1":
                (previous,) = step.revisions_by_slot().values()
                program = manager._provenance_revisions.get(previous).provenance_spec
                (operand,) = program.replay_inputs
                assert operand.revision_id == graph.current_revision(source.uid)
            assert current_workspace_code_trust_manifest(manager) == reviewed


@pytest.mark.parametrize(
    ("action", "restore"),
    [
        ("dialog", "delete"),
        ("batch", "revert"),
        ("paste", "delete"),
        ("console", "revert"),
    ],
)
def test_restore_console_calculation_keeps_inputs_and_approval(
    qtbot, manager_context, unsigned_console_workspace, monkeypatch, action, restore
):
    from erlab._code_trust import CodeTrustReason
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace import _controller
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    path = unsigned_console_workspace
    with manager_context() as manager:
        _open(manager, path)
        monkeypatch.setattr(
            _controller, "confirm_code_trust", lambda *args, **kwargs: True
        )
        manager._workspace_controller.review_and_approve_workspace_code_trust()
        tools = ToolsNamespace(manager)
        scan = tools[0].data
        _thin_console_result(qtbot, manager, tools, action)
        assert _request_workspace_save_and_wait(qtbot, manager)
        _open(manager, path)
        reviewed = current_workspace_code_trust_manifest(manager)
        assert len(reviewed.entries) == 1
        source = manager._node_for_target(0)
        source.slicer_area.replace_source_data(scan * 3)
        manager._flush_idle_work(force=True)
        result = manager._node_for_target(1)
        manager._set_metadata_node(result)
        editor = manager._provenance_edit_controller
        program, thin = result.derivation_display_rows[-2:]
        if restore == "delete":
            assert editor.can_delete_row(thin)[0]
            editor.delete_row(thin)
        else:
            monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
            assert editor.can_revert_row(program)[0]
            editor.revert_row(program)
        manager._flush_idle_work(force=True)
        uid = result.uid
        xr.testing.assert_identical(result.current_public_data(), scan * 2)
        assert manager._operations.graph.followed_entries(uid) == {source.uid}
        assert manager.dependency_status_for_uid(uid) == "changed"
        assert current_workspace_code_trust_manifest(manager) == reviewed
        assert _request_workspace_save_and_wait(qtbot, manager)
        graph = _open(manager, path)
        assert manager._workspace_state.code_trust.reason == CodeTrustReason.SIGNATURE
        for scale in (3, 5):
            if scale == 5:
                manager.get_imagetool(0).slicer_area.replace_source_data(scan * scale)
                manager._flush_idle_work(force=True)
            assert graph.followed_entries(uid) == {source.uid}
            assert manager.dependency_status_for_uid(uid) == "changed"
            assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
            xr.testing.assert_identical(tools[1].data, scan * scale * 2)
            assert manager.dependency_status_for_uid(uid) == "current"
            assert current_workspace_code_trust_manifest(manager) == reviewed


def test_released_program_follows_scan_before_first_use(
    manager_context, unsigned_console_workspace, monkeypatch
):
    from erlab.interactive.imagetool.manager._workspace import _controller

    with manager_context() as manager:
        monkeypatch.setattr(_controller, "confirm_code_trust", _reject_read)
        graph = _open(manager, unsigned_console_workspace)
        source, result = manager._tool_graph.root_wrappers.values()
        assert graph.followers(source.uid) == (result.uid,)
        assert graph.followed_entries(result.uid) == {source.uid}
        assert not manager._provenance_revisions._data
        assert not graph.is_stale(result.uid)
        # A program reading one frame must leave later frames alone.
        area = manager.get_imagetool(0).slicer_area
        scan = area.displayed_data
        revisions = manager._provenance_revisions
        before = revisions.revision_ids
        area.replace_source_data(scan * 2)
        assert graph.is_stale(result.uid)
        assert revisions.revision_ids == before


@pytest.mark.parametrize("open_editor", [False, True])
@pytest.mark.parametrize("reopen", [False, True])
def test_update_through_an_unopened_program(
    manager_context, tmp_path, monkeypatch, accept_dialog, open_editor, reopen
):
    from erlab.interactive.imagetool.manager._workspace import _controller

    def update(dialog):
        assert dialog.update_button.isVisible()
        assert dialog.update_button.isEnabled()
        dialog.update_button.click()

    original = _released_workspace(tmp_path, "v3.30.1-console-derivative")
    with manager_context() as manager:
        graph = _open(manager, original)
        workspace = manager._workspace_controller
        if reopen:
            saved = tmp_path / "saved.itws"
            workspace.saving._save_workspace_document(saved)
            graph = _open(manager, saved)
        monkeypatch.setattr(_controller, "confirm_code_trust", _reject_read)
        program = manager._node_for_target(1)
        (editor,) = program._childtool_indices
        node = manager._child_node(editor)
        (output,) = node._childtool_indices
        if open_editor:
            manager.show_childtool(editor)
        source = manager.get_imagetool(0).slicer_area
        operation = BoxcarFilterOperation(size={"x": 3})
        expected = (operation.apply(source.displayed_data) * 2).T
        source.apply_filter_operation(operation, emit_edited=True)
        manager._flush_idle_work(force=True)
        with monkeypatch.context() as patch:
            patch.setattr(_RevisionCheckpointSource, "read_data", _reject_read)
            for uid in (program.uid, editor, output):
                assert graph.is_stale(uid)
                assert manager.dependency_status_for_uid(uid) == "changed"
            manager.tree_view.clearSelection()
            select_child_tool(manager, editor)
            manager._update_info()
            if not open_editor:
                assert node.tool_window is None
            assert node.source_state == "stale"
        monkeypatch.setattr(_controller, "confirm_code_trust", lambda *a, **kw: True)
        workspace.review_and_approve_workspace_code_trust()
        accept_dialog(manager.source_update_action.trigger, pre_call=update)
        xr.testing.assert_identical(manager.get_childtool(editor).tool_data, expected)
        assert not graph.is_stale(editor)
        assert node.source_state == "fresh"


def test_released_interpolation_and_concatenate_share_an_unfiltered_scan(
    manager_context, tmp_path
):
    original = _released_workspace(tmp_path, "v3.30.1-interpolate-concat")
    with manager_context() as manager:
        graph = _open(manager, original)
        (aligned,) = manager._node_for_target(0)._childtool_indices
        concat = manager._node_for_target(3).uid
        assert graph.has_recipe(aligned)
        assert graph.has_recipe(concat)
        assert not graph.is_stale(aligned)
        assert not graph.is_stale(concat)

        area = manager.get_imagetool(0).slicer_area
        expected = area.displayed_data.interp_like(
            manager.get_imagetool(2).slicer_area.displayed_data
        )
        area.apply_filter_operation(
            BoxcarFilterOperation(size={"x": 3}), emit_edited=True
        )
        manager._flush_idle_work(force=True)
        assert graph.is_stale(aligned)
        assert not graph.is_stale(concat)

        path = tmp_path / "filtered.itws"
        manager._workspace_controller.saving._save_workspace_document(path)
        graph = _open(manager, path)
        assert graph.is_stale(aligned)
        manager.get_imagetool(0).slicer_area.apply_filter_operation(
            None, emit_edited=True
        )
        manager._flush_idle_work(force=True)
        assert not graph.is_stale(aligned)
        assert not graph.is_stale(concat)
        xr.testing.assert_identical(
            manager._child_node(aligned).current_public_data(), expected
        )


@pytest.mark.parametrize("console_first", [False, True])
def test_same_unfiltered_scan_used_by_console_and_concatenate(
    manager_context, tmp_path, console_first
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    case = "console-concat" if console_first else "concat-console"
    original = _released_workspace(tmp_path, f"v3.30.1-{case}")
    saved = tmp_path / "saved.itws"
    with manager_context() as manager:

        def check(status):
            result = manager._node_for_target(2 if console_first else 3)
            concat = manager._node_for_target(3 if console_first else 2)
            assert manager.dependency_status_for_uid(result.uid) == status
            assert manager.dependency_status_for_uid(concat.uid) == "current"

        for path in (original, saved):
            _open(manager, path)
            result = manager._node_for_target(2 if console_first else 3)

            check("current")
            tools = ToolsNamespace(manager)
            _ = tools[0] + 1
            check("current")
            _ = tools[2 if console_first else 3] + 1
            check("current")
            area = manager.get_imagetool(0).slicer_area
            expected = area.displayed_data * 2
            area.apply_filter_operation(
                BoxcarFilterOperation(size={"x": 3}), emit_edited=True
            )
            manager._flush_idle_work(force=True)
            check("changed")
            area.apply_filter_operation(None, emit_edited=True)
            manager._flush_idle_work(force=True)
            check("current")
            xr.testing.assert_identical(result.current_public_data(), expected)
            if path == original:
                manager._workspace_controller.saving._save_workspace_document(saved)


@pytest.mark.parametrize("read_first", [False, True])
def test_replace_after_close_keeps_the_last_input(
    manager_context, unsigned_console_workspace, monkeypatch, read_first, tmp_path
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace import _controller

    with manager_context() as manager:
        graph = _open(manager, unsigned_console_workspace)
        workspace = manager._workspace_controller
        monkeypatch.setattr(_controller, "confirm_code_trust", lambda *a, **kw: True)
        workspace.review_and_approve_workspace_code_trust()
        source, result = manager._tool_graph.root_wrappers.values()
        tools = ToolsNamespace(manager)
        if read_first:
            _ = tools[1] + 1
        with monkeypatch.context() as patch:
            from erlab._provenance import _revisions

            patch.setattr(
                _revisions._RevisionCheckpointSource, "read_data", _reject_read
            )
            manager.remove_imagetool(0)
        assert graph.has_source(source.uid)
        before = result.current_public_data().copy(deep=True)
        tools[1].replace(tools[1].thin(eV=2))
        xr.testing.assert_identical(result.current_public_data(), before.thin(eV=2))
        assert graph.followers(source.uid) == (result.uid,)
        path = tmp_path / "closed.itws"
        workspace.saving._save_workspace_document(path)
        _open(manager, path)
        assert manager._operations.update(result.uid)
        xr.testing.assert_identical(tools[1].data, before.thin(eV=2))


@pytest.mark.parametrize("reset_filter", [False, True])
@pytest.mark.parametrize("reopen", [False, True])
def test_update_uses_last_display_of_removed_scan(
    manager_context,
    unsigned_console_workspace,
    monkeypatch,
    reset_filter,
    reopen,
    tmp_path,
):
    from erlab.interactive.imagetool.manager._workspace import _controller

    with manager_context() as manager:
        _open(manager, unsigned_console_workspace)
        workspace = manager._workspace_controller
        monkeypatch.setattr(_controller, "confirm_code_trust", lambda *a, **kw: True)
        workspace.review_and_approve_workspace_code_trust()
        source = manager.get_imagetool(0).slicer_area
        scan = source.displayed_data.copy(deep=True)
        if reset_filter:
            result = manager.get_imagetool(1)
            result.slicer_area.apply_filter_operation(
                BoxcarFilterOperation(size={"eV": 3})
            )
            result.mnb._reset_filters()
            xr.testing.assert_identical(result.slicer_area.displayed_data, scan * 2)

        operation = BoxcarFilterOperation(size={"alpha": 3})
        source.apply_filter_operation(operation)
        manager._flush_idle_work(force=True)
        expected = operation.apply(scan) * 2
        manager.remove_imagetool(0)
        manager._flush_idle_work(force=True)
        if reopen:
            path = tmp_path / "removed.itws"
            workspace.saving._save_workspace_document(path)
            _open(manager, path)
        select_tools(manager, [1])
        manager._update_info()
        assert not manager.reload_action.isVisible()
        assert manager._operations.update(manager._node_for_target(1).uid)
        xr.testing.assert_identical(
            manager._node_for_target(1).current_public_data(), expected
        )


@pytest.mark.parametrize("hidden", [False, True])
def test_upgrade_released_filter_once(manager_context, tmp_path, hidden):
    path = tmp_path / "filtered.itws"
    data = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        coords={"x": np.arange(4.0), "y": np.arange(5.0)},
        name="scan",
    )
    operation = BoxcarFilterOperation(size={"x": 3})
    expected = operation.apply(data)
    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.itool(data, manager=False, execute=False), show=not hidden
        )
        if hidden:
            manager._node_for_target(0).hide()
        _save_legacy_generation(manager, path)
    # Schema 7 kept just the operation in the viewer state.
    with _edit_current_workspace_payload_attrs(path) as attrs:
        state = json.loads(attrs["itool_state"])
        state["filter_operation"] = operation.model_dump(mode="json")
        attrs["itool_state"] = json.dumps(state)
    with manager_context() as manager:
        for upgrade in (True, False):
            graph = _open(manager, path)
            node = manager._node_for_target(0)
            assert (node.imagetool is None) is hidden
            assert graph.display_filter(node.uid).operation == operation
            xr.testing.assert_identical(node.data_for_role("source"), data)
            xr.testing.assert_identical(node.data_for_role("displayed"), expected)
            assert (node.imagetool is None) is hidden
            if upgrade:
                manager._workspace_controller.saving._save_workspace_document(path)
                state = json.loads(
                    _current_workspace_payload_attrs(path)["itool_state"]
                )
                assert "filter_operation" not in state
        xr.testing.assert_identical(
            manager.get_imagetool(0).slicer_area.displayed_data, expected
        )


def test_damaged_first_migration_recovers_released_generation(
    qtbot, manager_context, tmp_path, monkeypatch
) -> None:
    path = _released_workspace(tmp_path, "v3.29.1-slice")
    released = _current_workspace_manifest(path)
    with manager_context() as manager:
        _open(manager, path)
        manager._workspace_controller.saving._save_workspace_document(path)

    with h5py.File(path, "r+") as file:
        generations = file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
        latest = max(generations)
        generations[latest]["body"][()] = b"{}"
    damaged = path.read_bytes()
    recovered = tmp_path / "recovered.itws"
    with manager_context() as manager:
        _open(manager, path)
        assert manager._workspace_state.saved_manifest == released
        assert manager._workspace_state.schema_version == released["schema_version"]
        assert manager._workspace_state.save_as_only
        controller = manager._workspace_controller
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **kw: recovered
        )
        manager._mark_workspace_layout_dirty()
        assert _request_workspace_save_and_wait(qtbot, manager, native=False)
        repaired = controller._workspace_store.current_generation()
        assert repaired.manifest["schema_version"] == 8
        assert "operation_graph" in repaired.manifest

    assert path.read_bytes() == damaged
    with manager_context() as restored:
        _open(restored, recovered)
        assert not restored._workspace_state.save_as_only
        assert restored._workspace_state.saved_manifest == repaired.manifest
        assert len(restored._tool_graph.nodes) == len(released["nodes"])


def test_layout_save_repairs_interrupted_migration(
    qtbot, manager_context, tmp_path, monkeypatch
) -> None:
    path = _released_workspace(tmp_path, "v3.29.1-slice")

    def interrupt(*_args):
        raise OSError("header update failed")

    with manager_context() as manager:
        _open(manager, path)
        with monkeypatch.context() as patch:
            patch.setattr(
                WorkspaceStore, "_update_format_attrs", staticmethod(interrupt)
            )
            with pytest.raises(OSError, match="header update failed"):
                manager._workspace_controller.saving._save_workspace_document(path)

    before = path.read_bytes()
    with manager_context() as manager:
        _open(manager, path)
        assert path.read_bytes() == before
        assert manager._workspace_state.schema_version == 8
        store = manager._workspace_controller._workspace_store
        with store.read_session() as file:
            assert file.attrs["imagetool_workspace_schema_version"] == 7
        manager.resize(manager.width() + 25, manager.height() + 25)
        manager._mark_workspace_layout_dirty()
        assert _request_workspace_save_and_wait(qtbot, manager)
        with store.read_session() as file:
            assert file.attrs["imagetool_workspace_schema_version"] == 8
            assert file.attrs["erlab_version"] == str(erlab.__version__)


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
                assert tuple(application.revisions_by_slot().items()) == (
                    ("data", second_key),
                    ("target", first_key),
                )
                assert graph.followed_entries(result) == set(children)
                assert graph.declared_inputs(result) == ()
                assert not graph.is_stale(result)
                for root, child in zip(roots, children, strict=True):
                    assert (
                        store.get(graph.current_revision(child)).source_owner_uid
                        == child
                    )
                    assert graph.followed_entries(child) == {root.uid}
                    assert graph.declared_inputs(child) == ()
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
                saved, manifest, mode="import", mark_dirty=True, selected_paths=selected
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
            application = graph.revision(graph.current_revision(result.uid)).producer
            (source, source_id), (target, target_id) = application.operands
            assert source.entry_id == child.uid
            assert source_id == graph.current_revision(child.uid)
            assert target.entry_id not in manager._tool_graph.nodes
            assert store.get(target_id).source_owner_uid == target.entry_id
            assert graph.followed_entries(result.uid) == {child.uid, target.entry_id}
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


def test_released_visible_scan_uses_one_read_only_buffer(
    manager_context, tmp_path, monkeypatch
) -> None:
    path = _released_workspace(tmp_path, "v3.29.1-slice")
    with _edit_current_workspace_payload_attrs(path) as attrs:
        attrs.pop("itool_window_state", None)
        attrs["itool_visible"] = True
    tool = erlab.interactive.imagetool.ImageTool
    restore = tool.from_dataset
    signals = []

    def remember_signal(ds, **kwargs):
        signals.append(ds[_persistence_constants.ITOOL_DATA_NAME].data)
        return restore(ds, **kwargs)

    monkeypatch.setattr(tool, "from_dataset", remember_signal)
    with manager_context() as manager:
        _open(manager, path)
        (signal,) = signals
        assert not signal.flags.writeable
        assert np.shares_memory(
            signal, manager._node_for_target(0).current_source_data().data
        )


@pytest.mark.parametrize("mode", ["in-place", "save-as", "import", "visible-scan"])
def test_released_slice_note_reuses_scan_and_slice_variables(
    manager_context, tmp_path, monkeypatch, mode
) -> None:
    original = _released_workspace(tmp_path, "v3.29.1-slice")
    saved = tmp_path / "saved.itws" if mode in {"save-as", "import"} else original
    if mode == "visible-scan":
        with _edit_current_workspace_payload_attrs(original) as attrs:
            attrs.pop("itool_window_state", None)
            attrs["itool_visible"] = True

    read = h5py.Dataset.__getitem__

    def reject_signal_read(dataset, *args, **kwargs):
        if dataset.name.endswith(f"/{_persistence_constants.ITOOL_DATA_NAME}"):
            pytest.fail("Saving a note read the signal")
        return read(dataset, *args, **kwargs)

    def reject_checksum(_dataset):
        pytest.fail("Saving a note calculated a checksum of unchanged data")

    with manager_context() as manager:
        if mode == "import":
            assert manager._workspace_controller.loading._load_workspace_file(
                original, replace=False, associate=False, mark_dirty=True, select=False
            )
            graph = manager._operations.graph
        else:
            graph = _open(manager, original)
        source = manager._node_for_target(0)
        assert (source.imagetool is not None) == (mode == "visible-scan")
        source.note = "Measured before cooling"
        manager._mark_node_state_dirty(source.uid)
        with monkeypatch.context() as patch:
            patch.setattr(h5py.Dataset, "__getitem__", reject_signal_read)
            patch.setattr(
                _WorkspaceDatasetSharing, "_key", staticmethod(reject_checksum)
            )
            manager._workspace_controller.saving._save_workspace_document(saved)

        manifest = _current_workspace_manifest(saved)
        assert len(manifest["nodes"]) == 2
        with h5py.File(saved, "r") as file:
            for entry in manifest["nodes"]:
                uid = entry["uid"]
                node = manager._node_for_target(uid)
                assert (node.imagetool is not None) == (
                    mode == "visible-scan" and uid == source.uid
                )
                revision = graph.current_revision(uid)
                record = manager._provenance_revisions.get(revision)
                checkpoint = file[
                    WorkspaceStore.object_path(record.checkpoint_object_id)
                ]
                payload = file[entry["payload_path"]]
                assert checkpoint.id != payload.id
                assert set(checkpoint) == set(payload)
                for name in payload:
                    assert checkpoint[name].id == payload[name].id

        graph = _open(manager, saved)
        assert manager._node_for_target(0).note == "Measured before cooling"
        for entry in manifest["nodes"]:
            node = manager._node_for_target(entry["uid"])
            xr.testing.assert_identical(
                graph.data(graph.current_revision(node.uid)), node.current_source_data()
            )


@pytest.mark.parametrize("visible", [False, True], ids=["hidden", "visible"])
def test_released_slice_keeps_saved_axis_order_separate_from_checkpoint(
    manager_context, tmp_path, visible
) -> None:
    path = _released_workspace(tmp_path, "v3.29.1-slice")
    with _edit_current_workspace_payload_attrs(path) as attrs:
        attrs.pop("itool_window_state", None)
        attrs["itool_visible"] = visible
        state = json.loads(attrs["itool_state"])
        state["slice"]["dims"] = ["x", "z", "y"]
        attrs["itool_state"] = json.dumps(state)
    with manager_context() as manager:
        graph = _open(manager, path)
        source = manager._node_for_target(0)
        assert (source.imagetool is not None) == visible
        key = graph.current_revision(source.uid)
        expected = graph.data(key).load()
        assert expected.dims == ("z", "x", "y")
        if visible:
            assert source.slicer_area.data.dims == ("x", "z", "y")
        manager._workspace_controller.saving._save_workspace_document(path)
        graph = _open(manager, path)
        xr.testing.assert_identical(graph.data(key), expected)
        area = manager.get_imagetool(0).slicer_area
        xr.testing.assert_identical(area.displayed_data, expected)
        xr.testing.assert_identical(area.data, expected.transpose("x", "z", "y"))


def test_released_slice_replacement_keeps_the_original_input(
    manager_context, tmp_path
) -> None:
    path = _released_workspace(tmp_path, "v3.29.1-slice")
    with manager_context() as manager:
        graph = _open(manager, path)
        source = manager._node_for_target(0)
        (child,) = source._childtool_indices
        original = graph.current_revision(source.uid)
        scan = graph.data(original).load()
        replacement = scan.copy(data=scan.values + 1000)
        manager.get_imagetool(0).slicer_area.replace_source_data(replacement)
        manager._workspace_controller.saving._save_workspace_document(path)

        graph = _open(manager, path)
        assert graph.is_stale(child)
        xr.testing.assert_identical(graph.data(original), scan)
        xr.testing.assert_identical(
            manager._node_for_target(0).current_source_data(), replacement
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
                assert missing.name in manager._operations.graph.reload_problem(uid)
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
        assert manager._operations.graph.reload_problem(uid) is None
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
            assert reason
            assert result.imagetool is None
            store = manager._provenance_revisions
            assert not store._data

            scan = source.current_source_data()
            if slot == "shift":
                # The older writer saved only the window reference.
                assert missing.revision_id is None
                assert missing.label in reason
                operand = xr.DataArray([0.0, 1.0, -1.0], dims="x", coords={"x": scan.x})
                expected = erlab.analysis.transform.shift(scan, -operand, along="eV")
            else:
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
            if slot == "target":
                # The saved grid can still supply Update without a file on disk.
                manager.get_imagetool(source.index).slicer_area.replace_source_data(
                    scan + 10
                )
                assert manager._operations.update(result.uid)
                xr.testing.assert_identical(
                    result.current_source_data(), (scan + 10).interp_like(operand)
                )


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


def test_released_workspace_updates_only_the_imported_scan(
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
        assert manager._operations.update(result.uid)
        xr.testing.assert_identical(result.current_source_data(), unchanged + 100)
        xr.testing.assert_identical(original.current_source_data(), unchanged)
        assert result.provenance_spec.replay_inputs[1] == grid
        assert manager.dependency_status_for_uid(result.uid) == "missing"


@pytest.mark.parametrize("figure_first", [False, True])
def test_mixed_import_keeps_closed_figure_source_detached(
    tmp_path, manager_context, figure_first
) -> None:
    released = _released_workspace(tmp_path, "v3.30.1-missing-input")
    saved = tmp_path / "figure.itws"
    closed = tmp_path / "closed.itws"
    with manager_context() as manager:
        _open(manager, released, associate=False)
        scan = manager._node_for_target(0)
        original = scan.current_source_data() + 100
        manager.get_imagetool(0).slicer_area.replace_source_data(original)
        figure_uid = manager.create_figure_from_targets((0,), show=False)
        # Keep a snapshot after the scan changes and the source window closes.
        manager.get_imagetool(0).slicer_area.replace_source_data(original + 1)
        manager.remove_imagetool(1)
        manager._workspace_controller.saving._save_workspace_document(saved)
        _open(manager, saved, associate=False)
        manager.remove_imagetool(0)
        manager._workspace_controller.saving._save_workspace_document(closed)
        assert (
            manager._child_node(figure_uid).pending_workspace_tool_payload is not None
        )

    first, second = (closed, released) if figure_first else (released, closed)
    with manager_context() as manager:
        _open(manager, first, associate=False)
        _open(manager, second, replace=False, associate=False)
        (figure_uid,) = manager._figure_uids()
        figure = manager.get_childtool(figure_uid)
        (source,) = figure.source_states()
        xr.testing.assert_identical(figure.source_data()[source.name], original)
        assert not manager._figure_workflows._can_refresh_figure_source(
            figure_uid, source.name
        )


@pytest.mark.parametrize("save_as", [False, True])
def test_first_save_replaces_released_tool_inputs(manager_context, tmp_path, save_as):
    original = _released_workspace(tmp_path, "v3.30.1-derivative")
    saved = tmp_path / "converted.itws" if save_as else original
    with manager_context() as manager:
        graph = _open(manager, original)
        (editor,) = manager._node_for_target(0)._childtool_indices
        tool = manager.get_childtool(editor)
        (operand,) = graph.tracked_inputs(editor)
        expected = tool.tool_data.compute()
        # The editor has not yet run in this version. Saving still needs to
        # replace the released input binding, including on an unchanged tool.
        manager._workspace_controller.saving._save_workspace_document(saved)
        graph = _open(manager, saved)
        (restored,) = graph.tracked_inputs(editor)
        assert restored == operand
        xr.testing.assert_identical(graph.read_operand(restored), expected)


def _refresh_result(manager, index):
    manager.tree_view.clearSelection()
    select_tools(manager, [index])
    manager._update_info()
    assert manager.metadata_provenance_page.update_button.isEnabled()
    manager.metadata_provenance_page.update_button.click()
    manager._flush_idle_work(force=True)


@pytest.mark.parametrize("reopen", [False, True])
def test_refresh_through_a_filtered_selection_records_the_input(
    manager_context, tmp_path, reopen
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = _released_workspace(tmp_path, "v3.30.1-filtered-selection")
    with manager_context() as manager:
        graph = _open(manager, path)
        tools = ToolsNamespace(manager)
        (uid,) = manager._node_for_target(0)._childtool_indices
        original = manager.get_imagetool(uid).slicer_area.displayed_data.copy(deep=True)
        tools.itool(tools[0].children[0] * 2, manager=True)
        parent = manager.get_imagetool(0).slicer_area
        op = BoxcarFilterOperation(size={"alpha": 3})
        parent.apply_filter_operation(op, emit_edited=True)
        manager._flush_idle_work(force=True)
        _refresh_result(manager, 1)
        xr.testing.assert_allclose(tools[1].data, 2 * op.apply(original))
        if reopen:
            manager._workspace_controller.saving._save_workspace_document(path)
            graph = _open(manager, path)
            parent = manager.get_imagetool(0).slicer_area
        parent.apply_filter_operation(None, emit_edited=True)
        manager._flush_idle_work(force=True)
        _refresh_result(manager, 1)
        xr.testing.assert_allclose(tools[1].data, 2 * original)
        for target in (uid, manager._node_for_target(1).uid):
            assert graph.source_state(target) == "fresh"
            assert graph.dependency_status(target) == "current"


@pytest.mark.parametrize("read_first", [False, True])
@pytest.mark.parametrize("auto", [False, True])
def test_selection_recovers_when_a_dimension_returns(
    manager_context, tmp_path, accept_dialog, read_first, auto
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = _released_workspace(tmp_path, "v3.30.1-filtered-selection")
    with manager_context() as manager:
        _open(manager, path)
        (uid,) = manager._node_for_target(0)._childtool_indices
        child = manager._child_node(uid)
        original = manager.get_imagetool(uid).slicer_area.displayed_data.copy(deep=True)
        parent = manager.get_imagetool(0).slicer_area
        scan = parent.displayed_data.copy(deep=True)
        if read_first:
            _ = ToolsNamespace(manager)[0] * 2
        child._set_source_auto_update(auto)
        parent.replace_source_data(scan.rename(beta="hv"))
        manager._flush_idle_work(force=True)
        assert child.source_state == ("unavailable" if auto else "stale")
        xr.testing.assert_identical(child.slicer_area.displayed_data, original)
        parent.replace_source_data(scan + 1)
        manager._flush_idle_work(force=True)

        def update(dialog):
            assert dialog.update_button.isVisible()
            assert dialog.update_button.isEnabled()
            dialog.update_button.click()

        if not auto:
            assert child.source_state == "stale"
            accept_dialog(child.show_source_update_dialog, accept_call=update)
        xr.testing.assert_allclose(child.slicer_area.displayed_data, original + 1)
        assert child.source_state == "fresh"


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("save_first", [False, True])
def test_opening_a_released_editor_preserves_its_output(
    manager_context, tmp_path, monkeypatch, auto, save_first
):
    path = _released_workspace(tmp_path, "v3.30.1-derivative")
    with manager_context() as manager:
        graph = _open(manager, path)
        if save_first:
            manager._workspace_controller.saving._save_workspace_document(path)
            graph = _open(manager, path)
        (editor,) = manager._node_for_target(0)._childtool_indices
        parent = manager._child_node(editor)
        (uid,) = parent._childtool_indices
        output = manager._child_node(uid)
        output._set_source_auto_update(auto)
        assert parent.tool_window is None
        before = parent.snapshot_token
        assert graph.source_state(uid) == "fresh"
        monkeypatch.setattr(
            manager._operations,
            "submit_tool_output",
            lambda *args, **kwargs: pytest.fail(
                "Opening the editor recomputed its output"
            ),
        )
        manager.get_childtool(editor)
        manager._workspace_controller._drain_workspace_deferred_events()
        assert parent.snapshot_token == before
        assert graph.source_state(uid) == "fresh"
        assert graph.dependency_status(uid) == "current"


@pytest.mark.parametrize("action", ["refresh", "auto", "reopen"])
def test_rename_preserves_pending_output_update(
    manager_context, tmp_path, qtbot, action
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = _released_workspace(tmp_path, "v3.30.1-derivative")
    with manager_context() as manager:
        graph = _open(manager, path)
        (editor,) = manager._node_for_target(0)._childtool_indices
        manager.get_childtool(editor)
        (uid,) = manager._child_node(editor)._childtool_indices
        tools = ToolsNamespace(manager)
        original = manager.get_imagetool(uid).slicer_area.displayed_data.copy(deep=True)
        tools.itool(tools[0].children[0].children[0] * 2, manager=True)
        result = manager._node_for_target(1)
        if action == "auto":
            result._set_source_auto_update(True)
        scan = manager.get_imagetool(0).slicer_area
        scan.replace_source_data(scan.displayed_data * 2)
        manager._flush_idle_work(force=True)
        assert manager._lineage_controller._refresh_source_chain_to_uid(editor)
        manager._flush_idle_work(force=True)
        assert graph.source_state(uid) == "stale"
        model = manager.tree_view._model
        assert model.setData(model._row_index(uid), "renamed")
        manager._flush_idle_work(force=True)
        if action == "reopen":
            manager._workspace_controller.saving._save_workspace_document(path)
            graph = _open(manager, path)
        assert graph.source_state(uid) == "stale"
        assert graph.dependency_status(uid) == "changed"
        if action == "auto":
            # The output has Auto off. Its reader waits for the output.
            assert result.source_state == "stale"
            assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
            qtbot.wait_until(lambda: result.source_state == "fresh")
        else:
            _refresh_result(manager, 1)
        xr.testing.assert_allclose(tools[1].data, original * 4)
        assert graph.source_state(uid) == "fresh"
        assert manager.get_imagetool(uid).slicer_area.displayed_data.name == "renamed"


@pytest.mark.parametrize("case", ["filtered-selection", "derivative"])
@pytest.mark.parametrize("revert", [False, True])
def test_metadata_patch_on_a_pending_result(
    manager_context, tmp_path, monkeypatch, case, revert
):
    from erlab.interactive.imagetool.manager._metadata_editor import (
        MetadataCellEdit,
        MetadataField,
    )

    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *args: pytest.fail(str(args[-1])),
    )
    path = _released_workspace(tmp_path, f"v3.30.1-{case}")
    with manager_context() as manager:
        graph = _open(manager, path)
        scan = manager.get_imagetool(0).slicer_area
        (uid,) = manager._node_for_target(0)._childtool_indices
        if case == "derivative":
            editor = uid
            manager.get_childtool(editor)
            (uid,) = manager._child_node(editor)._childtool_indices
        area = manager.get_imagetool(uid).slicer_area
        if case == "filtered-selection":
            area.transpose_main_image()
        original = area.displayed_data.copy(deep=True)
        sources = graph.live_sources(uid)

        scan.replace_source_data(scan.displayed_data * 2)
        manager._flush_idle_work(force=True)
        if case == "derivative":
            assert manager._lineage_controller._refresh_source_chain_to_uid(editor)
        assert graph.source_state(uid) == "stale"

        field = MetadataField(kind="coordinate", name="temperature")
        for value in (10.0, 20.0):
            assert manager._metadata_editor.apply_edits(
                {uid: (MetadataCellEdit(field, value=value),)}
            )
            xr.testing.assert_identical(
                area.displayed_data, original.assign_coords(temperature=value)
            )
            assert graph.live_sources(uid) == sources
            assert graph.source_state(uid) == "stale"

        if revert:
            assert manager._metadata_editor.apply_edits(
                {uid: (MetadataCellEdit(field, revert=True),)}
            )
            xr.testing.assert_identical(area.displayed_data, original)

        manager._workspace_controller.saving._save_workspace_document(path)
        graph = _open(manager, path)
        assert graph.source_state(uid) == "stale"
        assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
        result = manager._child_node(uid).current_public_data()
        expected = original * 2
        if not revert:
            expected = expected.assign_coords(temperature=20.0)
        xr.testing.assert_allclose(result, expected)
        assert graph.live_sources(uid) == sources
        assert graph.source_state(uid) == "fresh"


@pytest.mark.parametrize("automatic", [False, True])
def test_layout_on_a_released_selection(
    manager_context, tmp_path, qtbot, monkeypatch, automatic
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = _released_workspace(tmp_path, "v3.30.1-filtered-selection")
    with manager_context() as manager:
        graph = _open(manager, path)
        (uid,) = manager._node_for_target(0)._childtool_indices
        node = manager._child_node(uid)
        area = manager.get_imagetool(uid).slicer_area
        original = area.displayed_data.copy(deep=True)
        node.name = "cut"
        revision = graph.current_revision(uid)
        area.transpose_main_image()
        expected = original.rename("cut")
        assert graph.current_revision(uid) == revision
        xr.testing.assert_identical(area.data, expected.T)
        xr.testing.assert_identical(area.displayed_data, expected)
        node._set_source_auto_update(automatic)
        manager._workspace_controller.saving._save_workspace_document(path)
        graph = _open(manager, path)
        node = manager._child_node(uid)
        assert node.source_auto_update == automatic
        xr.testing.assert_identical(node.current_public_data(), expected)

        inputs = {}

        def checkpoint_name(key, _reserved):
            inputs["initial"] = ToolsNamespace(manager).checkpoint(key)
            return "initial"

        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint_name)
        code = copy_full_code_for_uid(monkeypatch, manager, uid)
        replay = _exec_generated_code(code, inputs)
        xr.testing.assert_identical(
            replay[manager._operations.output_name(uid)], expected
        )

        parent = manager.get_imagetool(0).slicer_area
        parent.replace_source_data(parent.displayed_data + 3)
        manager._flush_idle_work(force=True)
        if not automatic:
            assert node.source_state == "stale"
            assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
        qtbot.wait_until(lambda: graph.source_state(uid) == "fresh")
        xr.testing.assert_identical(node.current_public_data(), expected + 3)
        manager._workspace_controller.saving._save_workspace_document(path)
        graph = _open(manager, path)
        xr.testing.assert_identical(
            manager._child_node(uid).current_public_data(), expected + 3
        )
        xr.testing.assert_identical(
            manager.get_imagetool(uid).slicer_area.data, expected.T + 3
        )
        assert graph.live_sources(uid) == (manager._node_for_target(0).uid,)
        assert graph.dependency_status(uid) == "current"


@pytest.mark.parametrize(
    "case", ["derivative", "linked", "linked-input", "tool-output"]
)
def test_layout_on_a_released_output(manager_context, tmp_path, case):
    label = "derivative" if case.startswith("linked") else case
    path = _released_workspace(tmp_path, f"v3.30.1-{label}")
    with manager_context() as manager:
        graph = _open(manager, path)
        (editor,) = manager._node_for_target(0)._childtool_indices
        expected = {}
        for uid in manager._child_node(editor)._childtool_indices:
            output = manager._child_node(uid)
            area = manager.get_imagetool(uid).slicer_area
            target = area
            before = area.displayed_data.copy(deep=True)
            state = output.source_state
            if case.startswith("linked"):
                if case == "linked":
                    index = manager.add_imagetool(
                        erlab.interactive.itool(before, manager=False, execute=False),
                        show=False,
                    )
                else:
                    # Swap the views of both the editor input and its result.
                    index = 0
                target = manager.get_imagetool(index).slicer_area
                manager.link_imagetools(index, uid)
            output_id = output.output_id
            snapshot = output.snapshot_token
            target.transpose_main_image()
            xr.testing.assert_identical(area.data, before.T)
            target.undo()
            xr.testing.assert_identical(area.data, before)
            target.redo()
            xr.testing.assert_identical(area.data, before.T)
            xr.testing.assert_identical(area.displayed_data, before)
            assert output.snapshot_token == snapshot
            assert output.source_state == state
            assert graph.live_sources(uid) == (editor,)
            assert output.output_id == output_id
            expected[uid] = before, state
        manager._workspace_controller.saving._save_workspace_document(path)
        graph = _open(manager, path)
        for uid, (data, state) in expected.items():
            area = manager.get_imagetool(uid).slicer_area
            xr.testing.assert_identical(area.displayed_data, data)
            xr.testing.assert_identical(area.data, data.T)
            assert graph.live_sources(uid) == (editor,)
            assert graph.source_state(uid) == state

        if case == "tool-output":
            tool = manager.get_childtool(editor)
            tool.update()
            for uid, result in zip(
                expected, (tool._corrected, tool._mesh), strict=True
            ):
                assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
                assert graph.has_recipe(uid)
                xr.testing.assert_identical(
                    manager._child_node(uid).current_public_data(), result
                )
                xr.testing.assert_identical(
                    manager.get_imagetool(uid).slicer_area.data, result.T
                )


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
def test_first_refresh_binds_a_released_output(
    manager_context, tmp_path, monkeypatch, qtbot, auto, deferred
):
    path = _released_workspace(tmp_path, "v3.30.1-derivative")
    with manager_context() as manager:
        workspace = manager._workspace_controller
        graph = _open(manager, path)
        if deferred:
            # Carry the unopened tool through migration before using it.
            workspace.saving._save_workspace_document(path)
            graph = _open(manager, path)
        (editor,) = manager._node_for_target(0)._childtool_indices
        parent = manager._child_node(editor)
        (output,) = parent._childtool_indices
        view = manager._child_node(output)
        source = manager.get_imagetool(0)
        expected = view.data_for_role("displayed").compute() * 2
        if deferred:
            assert view.imagetool is None
        else:
            display = BoxcarFilterOperation(size={"alpha": 3})
            area = manager.get_imagetool(output).slicer_area
            area.apply_filter_operation(display, emit_edited=True)
            expected = display.apply(expected)
        assert graph.live_sources(output) == (editor,)
        parent._set_source_auto_update(auto)
        view._set_source_auto_update(auto)
        assert parent.tool_window is None
        monkeypatch.setattr(
            view,
            "_resolved_output_payload",
            lambda: pytest.fail("Native Refresh read the output through the editor"),
        )
        source.slicer_area.replace_source_data(source.slicer_area._data * 2)
        workspace._drain_workspace_deferred_events()
        if not auto:
            assert manager._lineage_controller._refresh_source_chain_to_uid(output)
        qtbot.wait_until(lambda: graph.has_recipe(output), timeout=5000)
        assert graph.declared_selection(output) is None
        assert graph.auto_enabled(output) == auto
        xr.testing.assert_allclose(view.current_public_data(), expected)
        workspace.saving._save_workspace_document(path)
        graph = _open(manager, path)
        assert manager._child_node(editor).tool_window is None
        assert graph.image_input(output).entry_id == editor
        assert graph.auto_enabled(output) == auto
        xr.testing.assert_allclose(graph.data(graph.current_revision(output)), expected)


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
                if path == saved:
                    # The editor owns Auto. The graph owns freshness.
                    assert node.source_state == "stale"
                    attrs = _current_workspace_payload_attrs(
                        path, f"0/childtools/{editor}/childtools/{uid}"
                    )
                    assert "manager_node_source_state" not in attrs
                    assert "manager_node_source_auto_update" not in attrs
                    assert not node.source_auto_update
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
            assert manager._operations.graph.has_recipe(uid)
            assert manager._operations.graph.declared_selection(uid) is None
            xr.testing.assert_identical(node.current_public_data(), result)


def _replace_mesh_outputs(manager, monkeypatch):
    """Replace both saved callback outputs with results that follow the editor."""
    (editor,) = manager._node_for_target(0)._childtool_indices
    tool = manager.get_childtool(editor)
    tool.update()
    with monkeypatch.context() as patch:
        patch.setattr(tool, "_prompt_existing_output_imagetool", lambda: "update")
        tool._corr_itool()
        tool._mesh_itool()
    corrected, mesh = manager._child_node(editor)._childtool_indices
    manager._child_node(corrected)._set_source_auto_update(True)
    return editor, corrected, mesh


def test_released_mesh_outputs_keep_independent_graph_update_settings(
    manager_context, monkeypatch, qtbot, tmp_path
) -> None:
    original = _released_workspace(tmp_path, "v3.30.1-tool-output")
    saved = tmp_path / "graph.itws"
    with manager_context() as manager:
        graph = _open(manager, original, associate=False)
        editor, corr_uid, mesh_uid = _replace_mesh_outputs(manager, monkeypatch)
        tool = manager.get_childtool(editor)
        previous_mesh = tool._mesh
        tool.feather_spin.setValue(0.0)
        tool.update()
        corrected, mesh = tool._corrected, tool._mesh
        qtbot.waitUntil(lambda: not graph.is_stale(corr_uid))
        assert graph.is_stale(mesh_uid)
        assert not np.allclose(previous_mesh, mesh)

        def output_attrs(uid):
            return _current_workspace_payload_attrs(
                saved, f"0/childtools/{editor}/childtools/{uid}"
            )

        def save_and_reopen(*, mesh_stale):
            manager._workspace_controller.saving._save_workspace_document(saved)
            entries = _current_workspace_manifest(saved)["operation_graph"]["entries"]
            restored = _open(manager, saved)
            for uid, auto, stale, expected in (
                (corr_uid, True, False, corrected),
                (mesh_uid, False, mesh_stale, previous_mesh if mesh_stale else mesh),
            ):
                attrs = output_attrs(uid)
                assert "manager_node_output_id" not in attrs
                assert "manager_node_source_state" not in attrs
                assert "manager_node_source_auto_update" not in attrs
                assert entries[uid]["recipe"] is not None
                assert entries[uid]["auto"] is auto
                assert entries[uid]["stale"] is stale
                node = manager._child_node(uid)
                assert node.source_auto_update is auto
                assert node.source_state == ("stale" if stale else "fresh")
                xr.testing.assert_identical(node.current_public_data(), expected)
            return restored

        graph = save_and_reopen(mesh_stale=True)
        graph.refresh(mesh_uid)
        save_and_reopen(mesh_stale=False)


@pytest.mark.parametrize("mode", ["released", "updated", "reopened"])
def test_replacing_tool_output_detaches_the_released_callback(
    manager_context, monkeypatch, tmp_path, mode
):
    original = _released_workspace(tmp_path, "v3.30.1-tool-output")
    saved = tmp_path / "graph.itws"
    with manager_context() as manager:
        graph = _open(manager, original, associate=False)
        if mode == "released":
            (editor,) = manager._node_for_target(0)._childtool_indices
            corr_uid, mesh_uid = manager._child_node(editor)._childtool_indices
            manager._child_node(corr_uid)._set_source_auto_update(True)
        else:
            editor, corr_uid, mesh_uid = _replace_mesh_outputs(manager, monkeypatch)
        if mode == "reopened":
            manager._workspace_controller.saving._save_workspace_document(saved)
            graph = _open(manager, saved)
        child = manager._child_node(corr_uid)
        assert child.source_auto_update
        replacement = child.current_public_data() + 10
        manager.get_imagetool(corr_uid).slicer_area.replace_source_data(replacement)
        assert not graph.has_recipe(corr_uid)
        assert child.output_id is None
        assert not child.source_auto_update
        tool = manager.get_childtool(editor)
        tool.feather_spin.setValue(1.0)
        tool.update()
        manager._workspace_controller._drain_workspace_deferred_events()
        xr.testing.assert_identical(child.current_public_data(), replacement)
        mesh = manager._child_node(mesh_uid)
        assert mesh.source_state == "stale"
        manager.get_imagetool(mesh_uid).slicer_area.replace_source_data(replacement)
        assert mesh.source_state == "fresh"
        assert mesh.output_id is None
        manager._workspace_controller.saving._save_workspace_document(saved)
        attrs = _current_workspace_payload_attrs(
            saved, f"0/childtools/{editor}/childtools/{corr_uid}"
        )
        assert "manager_node_output_id" not in attrs
        assert "manager_node_source_state" not in attrs
        assert "manager_node_source_auto_update" not in attrs
        _open(manager, saved)
        restored = manager._child_node(corr_uid)
        assert restored.output_id is None
        xr.testing.assert_identical(restored.current_public_data(), replacement)


def test_hidden_mesh_output_keeps_updates_in_graph_free_exports(
    manager_context, monkeypatch, tmp_path
) -> None:
    original = _released_workspace(tmp_path, "v3.30.1-tool-output")
    saved = tmp_path / "hidden.itws"
    with manager_context() as manager:
        _open(manager, original, associate=False)
        editor, uid, _ = _replace_mesh_outputs(manager, monkeypatch)
        node_path = f"0/childtools/{editor}/childtools/{uid}"
        manager.get_imagetool(uid).hide()
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(saved)
        entry = _current_workspace_manifest_entry(saved, node_path)
        with h5py.File(saved, "r") as file:
            attrs = file[entry["payload_path"]].attrs
            assert "manager_node_source_state" not in attrs
            assert "manager_node_source_auto_update" not in attrs

        attrs = _current_workspace_payload_attrs(saved, node_path)
        assert "manager_node_source_state" not in attrs
        assert "manager_node_source_auto_update" not in attrs
        _open(manager, saved)
        node = manager._child_node(uid)
        assert node.imagetool is None
        controller.saving._save_workspace_document(saved)
        current = _current_workspace_manifest_entry(saved, node_path)
        assert current["payload_object_id"] == entry["payload_object_id"]
        attrs = _current_workspace_payload_attrs(saved, node_path)
        assert "manager_node_source_state" not in attrs
        assert "manager_node_source_auto_update" not in attrs

        # Import only the corrected output and its parents. The other copy
        # has the same saved IDs, but its Auto setting is independent.
        node._set_source_auto_update(False)
        controller.saving._save_workspace_document(tmp_path / "manual.itws")
        assert node.imagetool is None
        attrs = _current_workspace_payload_attrs(tmp_path / "manual.itws", node_path)
        assert "manager_node_source_state" not in attrs
        assert "manager_node_source_auto_update" not in attrs
        assert controller.loading._from_h5py_workspace_file(
            saved,
            _current_workspace_manifest(saved),
            mode="import",
            mark_dirty=True,
            selected_paths={"0", f"0/childtools/{editor}", node_path},
        )
        (copy_editor,) = manager._node_for_target(1)._childtool_indices
        (copy_uid,) = manager._child_node(copy_editor)._childtool_indices
        child = manager._child_node(copy_uid)
        assert child.source_auto_update
        assert not node.source_auto_update
        backup = controller.loading._workspace_replace_backup_for_load(saved)
        try:
            path = f"1/childtools/{copy_editor}/childtools/{copy_uid}/imagetool"
            assert backup.tree is not None
            attrs = backup.tree[path].attrs
            assert attrs["manager_node_source_state"] == "fresh"
            assert attrs["manager_node_source_auto_update"] is True
        finally:
            backup.close()
        assert child.imagetool is None
        exported = {}
        controller.saving._serialize_workspace_node(
            exported, child, "child", include_children=False
        )
        attrs = exported["child/imagetool"].attrs
        assert attrs["manager_node_source_state"] == "fresh"
        assert attrs["manager_node_source_auto_update"] is True


def test_failed_replace_keeps_callback_settings_with_matching_window_ids(
    manager_context, monkeypatch, tmp_path
) -> None:
    original = _released_workspace(tmp_path, "v3.30.1-tool-output")
    incoming = tmp_path / "rejected.itws"
    with manager_context() as manager:
        _open(manager, original, associate=False)
        _, uid, _ = _replace_mesh_outputs(manager, monkeypatch)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(incoming)
        manifest = _current_workspace_manifest(incoming)
        assert manifest["operation_graph"]["entries"][uid]["auto"]
        manifest["nodes"][0]["current_revision_id"] = "missing"

        graph = _open(manager, original, associate=False)
        assert not graph.has_recipe(uid)
        with pytest.raises(ValueError, match="revision"):
            controller.loading._from_h5py_workspace_file(
                incoming, manifest, mode="open", mark_dirty=False
            )
        restored = manager._child_node(uid)
        assert restored.source_state == "stale"
        assert not restored.source_auto_update


@pytest.mark.parametrize("memory", [False, True])
def test_pending_selection_preserves_edits_after_access_change(
    manager_context, tmp_path, memory
):
    from erlab.interactive.imagetool.manager._metadata_editor import (
        MetadataCellEdit,
        MetadataField,
    )

    path = _released_workspace(tmp_path, "v3.30.1-filtered-selection")
    with manager_context() as manager:
        graph = _open(manager, path)
        (uid,) = manager._node_for_target(0)._childtool_indices
        child = manager._child_node(uid)
        area = manager.get_imagetool(uid).slicer_area
        parent = manager.get_imagetool(0).slicer_area
        original = area.displayed_data.copy(deep=True)
        parent.replace_source_data(parent.displayed_data + 3)
        manager._flush_idle_work(force=True)
        assert graph.is_stale(uid)
        child.name = "cut"
        area.transpose_main_image()
        edit = MetadataCellEdit(
            MetadataField(kind="coordinate", name="temperature"), value=20.0
        )
        assert manager._metadata_editor.apply_edits({uid: (edit,)})
        area._set_chunks({str(original.dims[0]): 1})
        if memory:
            area.compute_act.trigger()
        expected = original.rename("cut").assign_coords(temperature=20.0)
        xr.testing.assert_identical(area.displayed_data, expected)
        xr.testing.assert_identical(area.data, expected.T)
        manager._workspace_controller.saving._save_workspace_document(path)
        graph = _open(manager, path)
        assert graph.is_stale(uid)
        assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
        area = manager.get_imagetool(uid).slicer_area
        xr.testing.assert_identical(area.displayed_data, expected + 3)
        xr.testing.assert_identical(area.data, expected.T + 3)
        assert area.data_chunked != memory
        assert graph.live_sources(uid) == (manager._node_for_target(0).uid,)
