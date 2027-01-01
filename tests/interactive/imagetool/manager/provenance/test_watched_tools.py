import functools
import json
import pathlib
import threading
import typing
from collections.abc import Callable

import numpy as np
import pytest
import xarray as xr

import erlab
import erlab.interactive.imagetool._highdim as imagetool_highdim
import erlab.interactive.imagetool.manager._details_panel as manager_details_panel
import erlab.interactive.imagetool.manager._widgets as manager_widgets
from erlab._provenance._model import FileDataSelection, ScriptInput, full_data
from erlab._provenance._operations import QSelAggregationOperation
from erlab.interactive import _persistence_constants
from erlab.interactive._fit1d import Fit1DTool
from erlab.interactive._fit2d import Fit2DTool
from erlab.interactive._mesh import MeshTool
from erlab.interactive.derivative import DerivativeTool
from erlab.interactive.fermiedge import GoldTool, ResolutionTool
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager import fetch
from erlab.interactive.imagetool.manager._server import CommandPacket, _query_zmq
from tests.interactive.imagetool.manager.helpers import (
    _assert_modelfit_code_replays_source,
    _exec_generated_code,
    configure_goldtool_child,
    copy_full_code_for_uid,
    make_fit2d_child,
    manager_preview_pixmap,
    metadata_detail_map,
    metadata_items,
    open_netcdf_scans,
    select_child_tool,
    select_metadata_rows,
    select_tools,
    trigger_menu_action,
    wait_for_idle_work,
)
from tests.interactive.imagetool.manager.workspace._support import (
    _assert_tool_results_stored_once,
)


def test_manager_reindex(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        # Open a tool with the manager
        itool([test_data, test_data, test_data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 3)

        assert manager._tool_graph.displayed_indices == [0, 1, 2]

        # Remove tool at index 1
        manager.remove_imagetool(1)
        qtbot.wait_until(lambda: manager.ntools == 2)

        assert manager._tool_graph.displayed_indices == [0, 2]

        # Reindex
        manager.reindex_action.trigger()
        qtbot.wait_until(
            lambda: manager._tool_graph.displayed_indices == [0, 1], timeout=5000
        )


def test_manager_server_show_remove(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        # Open a tool with the manager
        itool([test_data, test_data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        tool = manager.get_imagetool(0)
        tool.hide()
        for command in ("show-idx", "remove-idx"):
            reply = _query_zmq(
                CommandPacket(packet_type="command", command=command, command_arg=0)
            )
            assert reply.status == "ok"
            if command == "show-idx":
                qtbot.wait_until(tool.isVisible)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)


def test_manager_data_watched_update_replaces_existing_tool_source_data(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data(
            [test_data], {}, watched_var=("data", "kernel-0")
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = manager.get_imagetool(0)
        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.replay_source_data is None
        xr.testing.assert_identical(
            wrapper.data_for_role("source"), test_data.rename("data")
        )
        wrapper.set_detached_provenance(
            full_data(QSelAggregationOperation(dims=("alpha",))),
            replay_source_data=test_data,
        )
        updated = test_data.copy(deep=True)
        updated.data = np.asarray(updated.data) * 11

        with qtbot.wait_signal(tool.slicer_area.sigSourceDataReplaced):
            manager._data_watched_update("data", "kernel-0", updated)

        xr.testing.assert_identical(tool.slicer_area.data, updated.rename("data"))
        assert wrapper.provenance_spec is None
        manager._operations.observe(wrapper)
        graph = manager._operations.graph
        assert graph.watched_input(graph.current_revision(wrapper.uid)) is not None
        assert wrapper.replay_source_data is None
        xr.testing.assert_identical(
            wrapper.data_for_role("source"), updated.rename("data")
        )


def test_manager_high_dimensional_watched_data_errors_without_reduction_dialog(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    shape = (2, 3, 4, 5, 6)
    data = xr.DataArray(
        np.arange(np.prod(shape), dtype=float).reshape(shape),
        dims=("scan", "pol", "z", "y", "x"),
        coords={
            dim: np.arange(size, dtype=float)
            for dim, size in zip(("scan", "pol", "z", "y", "x"), shape, strict=True)
        },
        name="cube",
    )
    valid = xr.DataArray(
        np.arange(25, dtype=float).reshape(5, 5),
        dims=("y", "x"),
        name="valid",
    )
    create_errors: list[None] = []
    update_errors: list[tuple[object, ...]] = []

    class _ReductionDialog:
        def __init__(self, *_args: object) -> None:
            raise AssertionError("watched variables must not open reduction dialogs")

    def _critical(*args: object, **_kwargs: object) -> None:
        update_errors.append(args)

    monkeypatch.setattr(
        imagetool_highdim,
        "_HighDimensionalReductionDialog",
        _ReductionDialog,
    )
    monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", _critical)

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        monkeypatch.setattr(
            manager._data_ingress,
            "_error_creating_imagetool",
            lambda: create_errors.append(None),
        )

        manager._data_watched_update("cube", "kernel-0", data)
        assert manager.ntools == 0
        assert len(create_errors) == 1

        manager._data_ingress.receive_data(
            [valid], {}, watched_var=("valid", "kernel-1")
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        tool = manager.get_imagetool(0)
        previous = tool.slicer_area.data.copy(deep=True)
        manager._data_watched_update("valid", "kernel-1", data)
        xr.testing.assert_identical(tool.slicer_area.data, previous)
        assert update_errors


def test_manager_workspace_roundtrip_preserves_watched_binding(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data(
            [test_data],
            {},
            watched_var=("data", "watch:stable-data"),
            watched_metadata={
                "workspace_link_id": manager._operations.graph.link_id,
                "source_label": "notebook-a",
                "source_uid": "kernel-a",
                "connected": True,
            },
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        workspace_link_id = manager._operations.graph.link_id
        tree = manager._workspace_controller.saving._to_datatree()
        manifest, _, _ = manager._workspace_controller.saving._workspace_manifest()
        tree.attrs["imagetool_workspace_schema_version"] = 4
        tree.attrs[_persistence_constants.WORKSPACE_MANIFEST_ATTR] = json.dumps(
            manifest
        )
        assert manifest["workspace_link_id"] == workspace_link_id
        attrs = tree["0/imagetool"].attrs
        assert attrs["manager_node_watched_varname"] == "data"
        assert attrs["manager_node_watched_uid"] == "watch:stable-data"
        assert attrs["manager_node_watched_workspace_link_id"] == workspace_link_id
        assert attrs["manager_node_watched_source_label"] == "notebook-a"
        assert attrs["manager_node_watched_source_uid"] == "kernel-a"
        assert "manager_node_provenance_spec" not in attrs
        assert "<manager-replay-source-data>" not in tree["0/imagetool"]

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)
        manager._operations.graph.link_id = "different-workspace-link"

        manager._workspace_controller.loading._load_workspace_node(
            typing.cast("xr.DataTree", tree["0"])
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.watched
        assert wrapper._watched_varname == "data"
        assert wrapper._watched_uid == "watch:stable-data"
        assert wrapper._watched_workspace_link_id == workspace_link_id
        assert wrapper._watched_source_label == "notebook-a"
        assert wrapper._watched_source_uid == "kernel-a"
        assert wrapper._watched_connected is False
        assert wrapper.replay_source_data is None
        xr.testing.assert_identical(
            wrapper.data_for_role("source"), test_data.rename("data")
        )

        with qtbot.wait_signal(manager._sigReplyData) as blocker:
            manager._send_watch_info()
        assert blocker.args[0]["workspace_link_id"] == "different-workspace-link"
        assert blocker.args[0]["watched"][0]["workspace_link_id"] == workspace_link_id
        assert blocker.args[0]["watched"][0]["source_label"] == "notebook-a"
        assert blocker.args[0]["watched"][0]["source_uid"] == "kernel-a"

        manager._workspace_controller.loading._from_datatree(
            tree, replace=True, select=False
        )
        assert manager._operations.graph.link_id == workspace_link_id


@pytest.mark.parametrize("replace", [True, False], ids=["reopen", "import"])
@pytest.mark.parametrize("closed", [True, False], ids=["closed", "open"])
def test_watched_and_file_inputs_after_workspace_transfer(
    manager_context, qtbot, tmp_path, monkeypatch, accept_dialog, replace, closed
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._io import _MultiFileHandler

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    offset = (scan * 0 + 1).rename("offset")
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        manager.show()
        handler = _MultiFileHandler(
            manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
        )
        with qtbot.waitSignal(handler.sigFinished):
            handler.start()
        manager._data_watched_update("offset", "watch:offset", offset)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] - tools[1], manager=True, execute=False)
        origin, watched, result = (manager._node_for_target(i) for i in range(3))
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)

        def check_result(node, expected, status, *, live=None):
            graph = manager._operations.graph
            assert manager.dependency_status_for_uid(node.uid) == status
            assert (manager.dependency_status_badge_for_uid(node.uid) is not None) == (
                status != "current"
            )
            assert manager._operations.graph.reload_problem(node.uid) is None
            manager.tree_view.clearSelection()
            select_tools(manager, [node.index])
            manager._update_actions()
            assert manager.reload_action.isEnabled()
            xr.testing.assert_identical(node.slicer_area.displayed_data, expected)
            checkpoints = {}

            def checkpoint(key, _reserved):
                checkpoints["saved_offset"] = tools.checkpoint(key)
                return "saved_offset"

            monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
            manager._set_metadata_node(node)
            manager._metadata_copy_full_action.trigger()
            assert bool(checkpoints) == (live is None)
            inputs = checkpoints if live is None else {"offset": live}
            namespace = _exec_generated_code(copied.pop(), inputs)
            xr.testing.assert_identical(
                namespace[manager._operations.output_name(node.uid)], expected
            )
            return graph.revision(
                graph.current_revision(node.uid)
            ).producer.revisions_by_slot()

        original = check_result(result, scan - offset, "current", live=offset)
        changed = offset + 5
        manager._data_watched_update("offset", "watch:offset", changed)
        if closed:
            manager.remove_imagetool(origin.index)
        status = "missing" if closed else "changed"
        assert check_result(result, scan - offset, status) == original
        workspace = tmp_path / "watched.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace,
            replace=replace,
            associate=replace,
            mark_dirty=False,
            select=False,
        )
        graph = manager._operations.graph
        watched_index, result_index = manager._tool_graph.displayed_indices[-2:]
        source, target = (
            manager._node_for_target(i) for i in (watched_index, result_index)
        )
        assert source.watched
        assert not source._watched_connected
        assert source.uid in graph.followed_entries(target.uid)
        assert graph.is_stale(target.uid)
        used = check_result(target, scan - offset, status)
        summary = manager.dependency_input_summary_for_uid(target.uid)
        assert f"ImageTool {source.index}" in summary
        if closed:
            assert used["data"][:8] not in summary
            assert path.name in summary
        current = graph.current_revision(source.uid)
        assert used["other"] != current
        assert dict(graph.next_inputs(target.uid))["other"] == current

        latest = changed + 10
        manager._data_watched_update("offset", "watch:offset", latest)
        if replace:
            assert source._watched_connected
        else:
            assert not source._watched_connected
            assert graph.current_revision(source.uid) == current
            assert graph.is_stale(result.uid)
            assert watched.uid not in graph.followed_entries(target.uid)
        effective = latest if replace else changed
        replacement = tmp_path / "replacement.h5"
        updated = scan + 100
        updated.to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)

        assert manager._lineage_controller._refresh_source_chain_to_uid(target.uid)
        assert not graph.is_stale(target.uid)
        xr.testing.assert_identical(target.slicer_area.displayed_data, scan - effective)
        assert manager.dependency_status_for_uid(target.uid) == (
            "missing" if closed else "current"
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [target.index])
        manager._update_actions()
        accept_dialog(manager.reload_action.trigger)
        reloaded = check_result(
            target, updated - effective, "current", live=latest if replace else None
        )
        assert reloaded["data"] != used["data"]
        assert reloaded["other"] == graph.current_revision(source.uid)
        if not replace:
            xr.testing.assert_identical(
                result.slicer_area.displayed_data, scan - offset
            )


@pytest.mark.parametrize("metadata", [None, "before_filter", "after_filter"])
def test_watched_update_keeps_display_filter(manager_context, monkeypatch, metadata):
    import dask
    import dask.array as da

    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._metadata_editor import (
        MetadataCellEdit,
        MetadataField,
    )

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager._data_watched_update("scan", "watch:scan", scan)
        edit = MetadataCellEdit(
            MetadataField(kind="coordinate", name="angle"), value=1.5
        )
        if metadata == "before_filter":
            assert manager._metadata_editor.apply_edits({0: (edit,)})
        root = manager._node_for_target(0)
        root.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min")
        )
        if metadata == "after_filter":
            assert manager._metadata_editor.apply_edits({0: (edit,)})
            xr.testing.assert_identical(
                root.slicer_area.displayed_data,
                (scan - scan.min("x")).assign_coords(angle=1.5),
            )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        result = manager._node_for_target(1)
        graph = manager._operations.graph
        # The difference along x exceeds the range of the incoming integer dtype.
        raw = (scan * 20 - 100).astype(np.int8)
        reads = []

        @dask.delayed
        def read():
            reads.append(None)
            return raw.values

        incoming = raw.copy(
            data=da.from_delayed(read(), shape=raw.shape, dtype=raw.dtype)
        )
        manager._data_watched_update("scan", "watch:scan", incoming)
        assert len(reads) == 1
        replacement = raw.astype(np.float64)
        expected = replacement.assign_coords(angle=1.5) if metadata else replacement
        normalized = expected - expected.min("x")
        assert graph.is_stale(result.uid)
        xr.testing.assert_identical(root.slicer_area.displayed_data, normalized)
        xr.testing.assert_identical(
            graph.data(graph.source_revision(root.uid)), expected
        )
        assert manager._operations.update(result.uid)
        xr.testing.assert_identical(result.slicer_area.displayed_data, normalized * 2)
        assert not graph.is_stale(result.uid)

        assert graph.reload_problem(result.uid) is not None

        revisions = {uid: graph.current_revision(uid) for uid in graph.entry_ids}
        retained = manager._provenance_revisions.revision_ids
        messages = []
        monkeypatch.setattr(
            erlab.interactive.utils.MessageDialog,
            "critical",
            lambda *args: messages.append(args),
        )
        manager._data_watched_update(
            "scan", "watch:scan", replacement.rename(x="z").astype("int32")
        )
        assert len(messages) == 1
        assert retained == manager._provenance_revisions.revision_ids
        assert {
            uid: graph.current_revision(uid) for uid in graph.entry_ids
        } == revisions
        xr.testing.assert_identical(root.slicer_area.displayed_data, normalized)
        assert not graph.is_stale(result.uid)
        assert not root._watched_connected
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(
            manager._details_panel, "_checkpoint_name", lambda *_: "saved"
        )
        manager._set_metadata_node(result)
        manager._metadata_copy_full_action.trigger()
        replayed = _exec_generated_code(copied.pop(), {"saved": expected})
        xr.testing.assert_identical(
            replayed[manager._operations.output_name(result.uid)], normalized * 2
        )
        manager._data_watched_update("scan", "watch:scan", scan)
        assert root._watched_connected
        assert graph.is_stale(result.uid)


def test_manager_workspace_watched_attrs_skip_missing_workspace_link(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            watched_var=("data", "watch:stable-data"),
            watched_workspace_link_id=None,
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        attrs = manager._workspace_controller.saving._to_datatree()["0/imagetool"].attrs
        assert attrs["manager_node_watched_varname"] == "data"
        assert attrs["manager_node_watched_uid"] == "watch:stable-data"
        assert "manager_node_watched_workspace_link_id" not in attrs


def test_manager_watched_badge_color_groups_by_source_uid(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for varname, uid, source_uid in (
            ("left", "watch:left", "kernel-a"),
            ("right", "watch:right", "kernel-a"),
            ("other", "watch:other", "kernel-b"),
        ):
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
                watched_var=(varname, uid),
                watched_source_uid=source_uid,
            )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        left = manager._tool_graph.root_wrappers[0]
        right = manager._tool_graph.root_wrappers[1]
        other = manager._tool_graph.root_wrappers[2]

        assert (
            manager.color_for_watched_var_source(left).getRgb()[:3]
            == manager_widgets._WATCHED_VAR_COLORS[0]
        )
        assert (
            manager.color_for_watched_var_source(right).getRgb()[:3]
            == manager_widgets._WATCHED_VAR_COLORS[0]
        )
        assert (
            manager.color_for_watched_var_source(other).getRgb()[:3]
            == manager_widgets._WATCHED_VAR_COLORS[1]
        )


def test_manager_watched_badge_color_falls_back_to_source_label(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            watched_var=("left", "watch:left"),
            watched_source_label="notebook-a",
        )
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            watched_var=("right", "watch:right"),
            watched_source_label="notebook-a",
        )
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            watched_var=("other", "watch:other"),
            watched_source_label="notebook-b",
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        left = manager._tool_graph.root_wrappers[0]
        right = manager._tool_graph.root_wrappers[1]
        other = manager._tool_graph.root_wrappers[2]
        assert manager.color_for_watched_var_source(
            left
        ) == manager.color_for_watched_var_source(right)
        assert manager.color_for_watched_var_source(
            other
        ) != manager.color_for_watched_var_source(left)


def test_manager_watched_badge_color_uses_legacy_uid_suffix(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            watched_var=("left", "left legacy-kernel"),
        )
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            watched_var=("right", "right legacy-kernel"),
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        left = manager._tool_graph.root_wrappers[0]
        right = manager._tool_graph.root_wrappers[1]
        assert manager.color_for_watched_var_source(
            left
        ) == manager.color_for_watched_var_source(right)


def test_manager_watched_root_provenance_uses_variable_name(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = test_data.rename("source_array")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data(
            [source], {}, watched_var=("my_data", "kernel-0")
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        node = manager._tool_graph.root_wrappers[0]
        assert source.name == "source_array"
        assert node.name == "my_data"
        assert node.provenance_spec is None

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        monkeypatch.setattr(
            manager,
            "_prompt_replay_input_name",
            lambda _node: pytest.fail("watched roots should not prompt"),
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info(uid=node.uid)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        trigger_menu_action(menu, manager._metadata_copy_full_action)
        namespace = _exec_generated_code(
            copied[-1],
            {"my_data": source.copy(deep=True)},
        )
        derived = namespace["derived"]
        assert isinstance(derived, xr.DataArray)
        xr.testing.assert_identical(derived, manager.get_imagetool(0).slicer_area.data)


def test_manager_non_watched_full_code_prompts_for_source_variable(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data([test_data], {})
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        node = manager._tool_graph.root_wrappers[0]
        node.set_detached_provenance(
            full_data(QSelAggregationOperation(dims=("alpha",))),
            replay_source_data=None,
        )

        copied: list[str] = []
        prompted: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        monkeypatch.setattr(
            manager,
            "_prompt_replay_input_name",
            lambda prompt_node: prompted.append(prompt_node.uid) or "source_data",
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info(uid=node.uid)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        trigger_menu_action(menu, manager._metadata_copy_full_action)

        assert prompted == [node.uid]
        assert copied
        namespace = _exec_generated_code(
            copied[-1], {"source_data": test_data.copy(deep=True)}
        )
        xr.testing.assert_identical(namespace["derived"], test_data.qsel.mean("alpha"))


def test_manager_non_watched_full_code_prompt_cancel_does_not_copy(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data([test_data], {})
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        node = manager._tool_graph.root_wrappers[0]
        node.set_detached_provenance(
            full_data(QSelAggregationOperation(dims=("alpha",))),
            replay_source_data=None,
        )

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        monkeypatch.setattr(manager, "_prompt_replay_input_name", lambda _node: None)
        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info(uid=node.uid)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        trigger_menu_action(menu, manager._metadata_copy_full_action)

        assert copied == []


def test_manager_file_backed_full_code_uses_load_code(
    qtbot,
    monkeypatch,
    tmp_path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(
            test_data,
            manager=True,
            file_path=file_path,
            load_func=(
                xr.load_dataarray,
                {"engine": "h5netcdf"},
                FileDataSelection(kind="dataarray"),
            ),
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        node = manager._tool_graph.root_wrappers[0]
        node.set_detached_provenance(
            full_data(QSelAggregationOperation(dims=("alpha",))),
            replay_source_data=None,
        )

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        monkeypatch.setattr(
            manager,
            "_prompt_replay_input_name",
            lambda _node: pytest.fail("file-backed replay should not prompt"),
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info(uid=node.uid)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        trigger_menu_action(menu, manager._metadata_copy_full_action)

        assert copied
        namespace = _exec_generated_code(copied[-1], {})
        xr.testing.assert_identical(namespace["derived"], test_data.qsel.mean("alpha"))


def test_manager_data_ingress_validates_load_selection_metadata(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    selection = FileDataSelection(kind="dataarray")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        with pytest.raises(ValueError, match="loader and kwargs"):
            manager._data_ingress.receive_data(
                [test_data], {"load_func": (xr.load_dataarray,)}
            )
        with pytest.raises(TypeError, match="selection must be a FileDataSelection"):
            manager._data_ingress.receive_data(
                [test_data],
                {"load_func": (xr.load_dataarray, {}, 0)},
            )
        with pytest.raises(ValueError, match="only describe one prepared array"):
            manager._data_ingress.receive_data(
                [test_data, test_data],
                {"load_func": (xr.load_dataarray, {}, selection)},
            )
        with pytest.raises(ValueError, match="requires explicit load_selections"):
            manager._data_ingress.receive_data(
                [test_data],
                {"load_func": (xr.load_dataarray, {})},
            )
        with pytest.raises(TypeError, match="must be a sequence"):
            manager._data_ingress.receive_data(
                [test_data],
                {"load_func": (xr.load_dataarray, {}), "load_selections": 0},
            )
        with pytest.raises(ValueError, match="one selection per prepared array"):
            manager._data_ingress.receive_data(
                [test_data],
                {"load_func": (xr.load_dataarray, {}), "load_selections": ()},
            )
        with pytest.raises(TypeError, match="FileDataSelection instances"):
            manager._data_ingress.receive_data(
                [test_data],
                {"load_func": (xr.load_dataarray, {}), "load_selections": (0,)},
            )


def test_manager_file_backed_full_code_prefers_scan_number_loader(
    qtbot,
    monkeypatch,
    example_loader,
    example_data_dir: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = example_data_dir / "data_002.h5"
    data = erlab.io.loaders["example"].load(file_path)

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(
            data,
            manager=True,
            file_path=file_path,
            load_func=("example", {}, FileDataSelection(kind="dataarray")),
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        node = manager._tool_graph.root_wrappers[0]
        node.set_detached_provenance(
            full_data(QSelAggregationOperation(dims=("alpha",))),
            replay_source_data=None,
        )

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        monkeypatch.setattr(
            manager,
            "_prompt_replay_input_name",
            lambda _node: pytest.fail("file-backed replay should not prompt"),
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info(uid=node.uid)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        trigger_menu_action(menu, manager._metadata_copy_full_action)

        assert copied
        assert f"erlab.io.load(2, data_dir={str(example_data_dir)!r})" in copied[-1]
        namespace = _exec_generated_code(copied[-1], {})
        xr.testing.assert_identical(namespace["derived"], data.qsel.mean("alpha"))


def test_manager_watched_root_child_tool_copy_code_uses_variable_name(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data(
            [test_data], {}, watched_var=("my_data", "kernel-0")
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtool_indices) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("The watched variable supplies the recorded input"),
        )
        copied = copy_full_code_for_uid(monkeypatch, manager, child_uid)
        namespace = _exec_generated_code(
            copied,
            {"my_data": test_data.copy(deep=True)},
        )
        result = namespace["result"]
        assert isinstance(result, xr.DataArray)
        child_tool = manager.get_childtool(child_uid)
        assert isinstance(child_tool, DerivativeTool)
        xr.testing.assert_identical(result, child_tool.result)
        child_tool.open_itool()
        (uid,) = manager._child_node(child_uid)._childtool_indices
        copied = copy_full_code_for_uid(monkeypatch, manager, uid)
        namespace = _exec_generated_code(copied, {"my_data": test_data.copy(deep=True)})
        xr.testing.assert_identical(namespace["result"], child_tool.result.T)


def test_manager_watched_root_child_imagetool_copy_code_uses_variable_name(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        test_data = test_data.rename("original")
        manager._data_ingress.receive_data(
            [test_data], {}, watched_var=("my_data", "kernel-0")
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_new_window()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtool_indices) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child = manager._node_for_target(child_uid)
        graph = manager._operations.graph
        initial = graph.current_revision(child_uid)
        key = graph.recorded_lineage(initial)[0].revision_id
        prompts = []
        copied = []
        monkeypatch.setattr(
            manager_details_panel.QtWidgets.QInputDialog,
            "getText",
            lambda *args, **kwargs: prompts.append(kwargs["text"]) or ("saved", True),
        )
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)

        def check_copy(**inputs):
            manager._set_metadata_node(child)
            manager._metadata_copy_full_action.trigger()
            exec(copied.pop(), inputs)  # noqa: S102
            selected = inputs["selected"]
            expected = fetch(child_uid)
            xr.testing.assert_identical(selected, expected)
            assert selected.dtype == expected.dtype

        check_copy(my_data=test_data)
        assert not prompts

        updated = test_data.astype(np.float32) + 1
        manager._data_watched_update("my_data", "kernel-0", updated)
        assert graph.is_stale(child_uid)
        check_copy(my_data=updated, saved=ToolsNamespace(manager).checkpoint(key))
        assert prompts == ["source"]

        prompts.clear()
        graph.refresh(child_uid)
        check_copy(my_data=updated)
        assert not prompts

        # Rebinding the root can leave the same data revision installed.
        root = manager._tool_graph.root_wrappers[0]
        key = graph.recorded_lineage(graph.current_revision(child_uid))[0].revision_id
        saved = ToolsNamespace(manager).checkpoint(key)
        root.set_watched_binding("my_data", "kernel-0", connected=False)
        check_copy(saved=saved)
        root.set_watched_binding("other", "kernel-0")
        check_copy(saved=saved)
        assert prompts == ["source"] * 2


def test_watched_layout_history_uses_original_variable(manager_context, monkeypatch):
    scan = xr.DataArray(np.arange(24).reshape(4, 6), dims=("x", "y"), name="raw")
    with manager_context() as manager:
        manager._data_ingress.receive_data(
            [scan], {}, watched_var=("scan", "kernel-0"), show=False
        )
        root = manager._node_for_target(0)
        area = root.slicer_area
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("The watched input is current"),
        )
        for change in (lambda: area._set_chunks({"x": 2}), area.compute_act.trigger):
            change()
            manager._set_metadata_node(root)
            manager._metadata_copy_full_action.trigger()
            namespace = {"scan": scan}
            exec(copied.pop(), namespace)  # noqa: S102
            active = namespace[manager._operations.output_name(root.uid)]
            assert active.chunks == area._data.chunks
            assert active.dtype == area._data.dtype
            xr.testing.assert_identical(active, area.displayed_data)


@pytest.mark.parametrize("name", ["derived", "selected", "np", "other.value"])
def test_manager_watched_child_prompts_for_unsafe_name(
    name, manager_context, monkeypatch, test_data
):
    with manager_context() as manager:
        manager._data_ingress.receive_data(
            [test_data], {}, watched_var=(name, "kernel-0"), show=False
        )
        root = manager._tool_graph.root_wrappers[0]
        root.slicer_area.images[0].open_in_new_window()
        (child_uid,) = root._childtool_indices
        prompts = []
        monkeypatch.setattr(
            manager_details_panel.QtWidgets.QInputDialog,
            "getText",
            lambda *args, **kwargs: prompts.append(kwargs["text"]) or ("", False),
        )
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda _code: pytest.fail("Cancel must leave the clipboard unchanged"),
        )
        manager._set_metadata_node(manager._node_for_target(child_uid))
        manager._metadata_copy_full_action.trigger()
        assert len(prompts) == 1
        assert prompts[0] != name


def test_manager_watched_root_ftool_copy_code_1d_omits_duplicate_seed_and_noop_squeeze(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data(
            [test_data], {}, watched_var=("my_data", "kernel-0")
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_ftool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtool_indices) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child_tool = manager.get_childtool(child_uid)
        assert isinstance(child_tool, Fit2DTool)

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        child_tool.copy_code_1d()

        assert copied
        _assert_modelfit_code_replays_source(copied[-1], "my_data", test_data)


def test_manager_open_weighted_ftool_binds_replays_and_refreshes_inputs(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    x = np.linspace(-1.0, 1.0, 21)
    data = xr.DataArray(
        np.exp(-((x / 0.25) ** 2)),
        dims=("x",),
        coords={"x": x},
        name="data",
    )
    uncertainty = xr.DataArray(
        np.linspace(0.1, 0.2, x.size),
        dims=("x",),
        coords={"x": x},
        name="uncertainty",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data(
            [data], {}, watched_var=("data", "kernel-data")
        )
        manager._data_ingress.receive_data(
            [uncertainty], {}, watched_var=("uncertainty", "kernel-uncertainty")
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        data_node = manager._tool_graph.root_wrappers[0]
        uncertainty_node = manager._tool_graph.root_wrappers[1]
        child_uid = manager.open_weighted_ftool(data_node.uid, uncertainty_node.uid)

        assert child_uid is not None
        assert data_node._childtool_indices == [child_uid]
        child = manager.get_childtool(child_uid)
        assert isinstance(child, Fit1DTool)
        assert [(item.name, item.node_uid) for item in child.script_inputs] == [
            ("data", data_node.uid),
            ("uncertainty", uncertainty_node.uid),
        ]
        exposed = child.uncertainty
        exposed.data = exposed.values * 2
        xr.testing.assert_equal(child.uncertainty, uncertainty)
        copied = copy_full_code_for_uid(monkeypatch, manager, child_uid)
        replayed = _exec_generated_code(
            copied,
            {
                "data": data.copy(deep=True),
                "uncertainty": uncertainty.copy(deep=True),
            },
        )["result"]
        assert isinstance(replayed, xr.Dataset)
        xr.testing.assert_identical(
            replayed.modelfit_data, data.rename("modelfit_data")
        )
        xr.testing.assert_allclose(replayed.modelfit_weights, 1.0 / uncertainty)

        manager._flush_idle_work(force=True)
        qtbot.wait(0)
        assert child.source_state == "fresh"

        graph = manager._operations.graph
        updates = []
        child.sigDataChanged.connect(
            lambda: updates.append(graph.entry(child_uid).tracked_inputs)
        )
        child._set_source_auto_update(True)
        updated_uncertainty = uncertainty * 2.0
        manager._data_watched_update(
            "uncertainty", "kernel-uncertainty", updated_uncertainty
        )
        manager._flush_idle_work(force=True)
        qtbot.wait(0)

        (accepted,) = updates
        assert {item.name: item.revision_id for item in accepted} == {
            "data": graph.current_revision(data_node.uid),
            "uncertainty": graph.current_revision(uncertainty_node.uid),
        }
        xr.testing.assert_equal(child.tool_data, data)
        assert child.uncertainty is not None
        xr.testing.assert_equal(child.uncertainty, updated_uncertainty)

        # Closing a graph source retains its accepted revision for later updates.
        sigma_id = graph.current_revision(uncertainty_node.uid)
        manager.remove_imagetool(1)
        manager._data_watched_update("data", "kernel-data", data * 3)
        manager._flush_idle_work(force=True)
        qtbot.wait_until(lambda: len(updates) == 2, timeout=5000)
        assert graph.entry(child_uid).tracked_inputs[1].revision_id == sigma_id
        assert not graph.is_stale(child_uid)
        assert child.source_state == "fresh"
        assert data_node._childtool_indices == [child_uid]
        xr.testing.assert_equal(child.tool_data, data * 3)
        xr.testing.assert_equal(child.uncertainty, updated_uncertainty)


def test_manager_weighted_fit2d_reuses_parameter_outputs(
    qtbot, monkeypatch, manager_context
) -> None:
    x = np.linspace(-1.0, 1.0, 17)
    scan = xr.DataArray(
        np.stack([np.zeros_like(x), 2 + x, 3 + 4 * x, 1 - 2 * x]),
        dims=("y", "x"),
        coords={"y": np.arange(4), "x": x},
        name="scan",
    )
    sigma = xr.DataArray(
        np.linspace(0.1, 0.5, x.size), dims="x", coords={"x": x}, name="sigma"
    )
    with manager_context() as manager:
        for array in (scan, sigma):
            manager._data_ingress.receive_data(
                [array], {}, watched_var=(array.name, "kernel-0"), show=False
            )
        fit_uid = manager.open_weighted_ftool(0, 1)
        assert fit_uid is not None
        fit = manager.get_childtool(fit_uid)
        assert isinstance(fit, Fit2DTool)
        exposed = fit.uncertainty
        before = exposed.copy(deep=True)
        exposed.data = exposed.values * 2
        xr.testing.assert_identical(fit.uncertainty, before)
        fit.set_model(erlab.analysis.fit.models.PolynomialModel(degree=0))
        fit.scale_covar_check.setChecked(True)
        fit.y_index_spin.setValue(0)
        fit.nfev_spin.setValue(0)
        fit._run_fit_2d("up")
        qtbot.wait_until(lambda: not fit._fit_2d_sequence_active(), timeout=10000)
        fit.param_plot_combo.setCurrentText("c0")
        manager._flush_idle_work(force=True)

        # The first curve fits exactly. Its zero standard error rules out a weight.
        values, errors = fit._param_plot_dataarrays("c0")
        assert values[0] == 0
        assert np.isnan(errors[0])
        assert np.isfinite(errors[1:]).all()
        expected = (values.where(errors.notnull()), errors)
        graph = manager._operations.graph
        with monkeypatch.context() as patch:
            patch.setattr(
                type(scan.xlm.modelfit),
                "__call__",
                lambda *_args, **_kwargs: pytest.fail("Reuse the completed fit"),
            )
            patch.setattr(
                fit,
                "_prompt_existing_output_imagetool",
                lambda: pytest.fail("Reuse the weighted inputs without a prompt"),
            )
            fit.param_plot._open_parameter_values_in_ftool()
            fit_node = manager._child_node(fit_uid)
            outputs = tuple(fit_node._childtool_indices)
            for uid, array in zip(outputs, expected, strict=True):
                xr.testing.assert_identical(fetch(uid), array)
            fit.param_plot._open_parameter_values_in_ftool()
            assert tuple(fit_node._childtool_indices) == outputs
            assert len(manager._child_node(outputs[0])._childtool_indices) == 2

            preview = graph.current_revision(fit_uid)
            producer = graph.revision(preview).producer
            assert producer.operation.op == "fit_rows"
            assert {
                origin.slot: graph.recorded_lineage(key)[0].revision_id
                for origin, key in producer.operands
            } == {item.name: item.revision_id for item in fit.script_inputs}
            for uid, array in zip(outputs, expected, strict=True):
                selection = graph.revision(graph.current_revision(uid)).producer
                assert selection.operation.op == "fit_parameter_selection"
                assert selection.revisions_by_slot() == {"data": preview}
                graph.refresh(uid)
                xr.testing.assert_identical(fetch(uid), array)

        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("Both watched inputs are current"),
        )
        for uid, key, array in zip(
            outputs, ("parameter_values", "parameter_stderr"), expected, strict=True
        ):
            code = copy_full_code_for_uid(monkeypatch, manager, uid)
            result = _exec_generated_code(code, {"scan": scan, "sigma": sigma})
            xr.testing.assert_identical(result[key], array)

        # Copying the editor itself still returns the full fit dataset.
        editor_code = copy_full_code_for_uid(monkeypatch, manager, fit_uid)
        fitted = _exec_generated_code(editor_code, {"scan": scan, "sigma": sigma})[
            "result"
        ]
        xr.testing.assert_identical(fitted.modelfit_data, scan.rename("modelfit_data"))
        xr.testing.assert_allclose(
            fitted.modelfit_weights, 1 / sigma.broadcast_like(scan)
        )


def test_manager_open_weighted_ftool_rejects_invalid_uncertainty_input(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    uncertainty = xr.ones_like(test_data).rename("uncertainty")
    invalid_uncertainty = uncertainty.isel(alpha=slice(1, None))

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        monkeypatch.setattr(
            manager._actions_controller, "_show_operation_error", lambda *_: None
        )
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            show=False,
        )
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(
                invalid_uncertainty, _in_manager=True
            ),
            show=False,
        )

        data_node = manager._tool_graph.root_wrappers[0]
        invalid_node = manager._tool_graph.root_wrappers[1]
        assert manager.open_weighted_ftool(data_node.uid, invalid_node.uid) is None
        assert data_node._childtool_indices == []


def test_manager_selecting_unfit_ftool_child_does_not_warn(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data(
            [test_data], {}, watched_var=("my_data", "kernel-0")
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_ftool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtool_indices) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child_tool = manager.get_childtool(child_uid)
        assert isinstance(child_tool, Fit2DTool)

        warnings: list[tuple[str, str]] = []
        monkeypatch.setattr(
            child_tool,
            "_show_warning",
            lambda title, text: warnings.append((title, text)),
        )

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)

        qtbot.wait_until(
            lambda: "ftool_2d" in manager.text_box.toHtml().lower(), timeout=5000
        )
        assert "ftool_2d" in manager.text_box.toPlainText().lower()
        assert manager.preview_widget.isVisible()
        assert not manager_preview_pixmap(manager).isNull()
        assert metadata_detail_map(manager)["Kind"] == "ftool_2d"
        assert manager._metadata_copy_full_action.isVisible()
        assert not warnings


def test_manager_fit1d_child_side_panel(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(test_data, link=False, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent = manager._node_for_target(0)
        parent.slicer_area.profiles[0].open_in_ftool()
        (child_uid,) = parent._childtool_indices

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)

        qtbot.wait_until(
            lambda: "ftool_1d" in manager.text_box.toHtml().lower(), timeout=5000
        )
        assert "ftool_1d" in manager.text_box.toPlainText().lower()
        assert "not fit yet" in manager.text_box.toPlainText().lower()
        assert not manager.preview_widget.isVisible()
        assert metadata_detail_map(manager)["Kind"] == "ftool_1d"


def test_manager_fit2d_child_side_panel_live_refresh(
    qtbot,
    exp_decay_model,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(test_data, link=False, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        child_uid, child = make_fit2d_child(manager, 0, exp_decay_model)

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)

        qtbot.wait_until(
            lambda: "ftool_2d" in manager.text_box.toHtml().lower(), timeout=5000
        )
        old_html = manager.text_box.toHtml()
        new_index = (
            child.y_min_spin.value()
            if child._current_idx != child.y_min_spin.value()
            else child.y_max_spin.value()
        )
        child.y_index_spin.setValue(new_index)

        qtbot.wait_until(lambda: manager.text_box.toHtml() != old_html, timeout=5000)
        assert f"index {new_index}" in manager.text_box.toPlainText().lower()


def test_manager_goldtool_child_side_panel(
    qtbot,
    gold,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(gold, link=False, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        child = GoldTool(gold.copy(deep=True), data_name="gold_input")
        child.set_script_inputs(
            (ScriptInput(name="data", data_role="displayed"),),
            primary_input="data",
        )
        child_uid = manager.add_childtool(
            child,
            script_inputs={"data": 0},
            show=False,
        )
        configure_goldtool_child(child, qtbot, spline=True)

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)

        qtbot.wait_until(
            lambda: "goldtool" in manager.text_box.toHtml().lower(), timeout=5000
        )
        assert "goldtool" in manager.text_box.toPlainText().lower()
        assert manager.preview_widget.isVisible()
        assert not manager_preview_pixmap(manager).isNull()
        assert metadata_detail_map(manager)["Kind"] == "goldtool"


def test_manager_goldtool_child_side_panel_live_refresh(
    qtbot,
    gold,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(gold, link=False, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        child = GoldTool(gold.copy(deep=True), data_name="gold_input")
        child.set_script_inputs(
            (ScriptInput(name="data", data_role="displayed"),),
            primary_input="data",
        )
        child_uid = manager.add_childtool(
            child,
            script_inputs={"data": 0},
            show=False,
        )
        configure_goldtool_child(child, qtbot, spline=False)

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)

        qtbot.wait_until(
            lambda: "goldtool" in manager.text_box.toHtml().lower(), timeout=5000
        )
        old_html = manager.text_box.toHtml()
        child.params_tab.setCurrentIndex(1)

        qtbot.wait_until(lambda: manager.text_box.toHtml() != old_html, timeout=5000)
        assert "spline" in manager.text_box.toPlainText().lower()


def test_manager_restool_child_side_panel(
    qtbot,
    gold,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(gold, link=False, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        child = ResolutionTool(gold.copy(deep=True), data_name="gold_input")
        child.set_script_inputs(
            (ScriptInput(name="data", data_role="displayed"),),
            primary_input="data",
        )
        child_uid = manager.add_childtool(
            child,
            script_inputs={"data": 0},
            show=False,
        )

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)

        qtbot.wait_until(
            lambda: "restool" in manager.text_box.toHtml().lower(), timeout=5000
        )
        assert "restool" in manager.text_box.toPlainText().lower()
        assert manager.preview_widget.isVisible()
        assert not manager_preview_pixmap(manager).isNull()
        assert metadata_detail_map(manager)["Kind"] == "restool"


def test_manager_restool_child_side_panel_live_refresh(
    qtbot,
    gold,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(gold, link=False, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        child = ResolutionTool(gold.copy(deep=True), data_name="gold_input")
        child.set_script_inputs(
            (ScriptInput(name="data", data_role="displayed"),),
            primary_input="data",
        )
        child_uid = manager.add_childtool(
            child,
            script_inputs={"data": 0},
            show=False,
        )

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)

        qtbot.wait_until(
            lambda: "restool" in manager.text_box.toHtml().lower(), timeout=5000
        )
        old_html = manager.text_box.toHtml()
        step = max(child.x0_spin.singleStep(), 10**-child._x_decimals)
        new_value = min(child.x0_spin.value() + step, child.x1_spin.value())
        if new_value == child.x0_spin.value():
            new_value = max(child._x_range[0], child.x0_spin.value() - step)
        child.x0_spin.setValue(new_value)

        qtbot.wait_until(lambda: manager.text_box.toHtml() != old_html, timeout=5000)


def test_manager_meshtool_child_side_panel(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        manager.add_imagetool(
            itool(test_data, manager=False, execute=False), show=False
        )
        manager.get_imagetool(0).slicer_area.open_in_meshtool()
        (child_uid,) = manager._node_for_target(0)._childtool_indices
        child = manager.get_childtool(child_uid)
        assert isinstance(child, MeshTool)

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)

        assert manager.preview_widget.isVisible()
        assert not manager_preview_pixmap(manager).isNull()
        assert metadata_detail_map(manager)["Kind"] == "meshtool"

        old_html = manager.text_box.toHtml()
        child.order_spin.setValue(child.order_spin.value() + 1)

        qtbot.wait_until(lambda: manager.text_box.toHtml() != old_html, timeout=5000)


def test_manager_watched_1d_root_ftool_copy_code_omits_synthetic_squeeze(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(np.arange(5), dims=("x",), coords={"x": np.arange(5)})

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data(
            [data], {}, watched_var=("my_1d", "kernel-0")
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_ftool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtool_indices) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child_tool = manager.get_childtool(child_uid)

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        child_tool.copy_code()

        assert copied
        _assert_modelfit_code_replays_source(copied[-1], "my_1d", data)


def test_manager_watched_1d_profile_ftool_copy_code_omits_synthetic_selection(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(np.arange(5), dims=("x",), coords={"x": np.arange(5)})

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data(
            [data], {}, watched_var=("my_1d", "kernel-0")
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.profiles[0].open_in_ftool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtool_indices) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child_tool = manager.get_childtool(child_uid)
        assert isinstance(child_tool, Fit1DTool)

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        child_tool.copy_code()

        assert copied
        assert "stack_dim" not in copied[-1]
        _assert_modelfit_code_replays_source(copied[-1], "my_1d", data)


def test_manager_watched_update_to_1d_refreshes_copy_code_cleanup(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    updated = xr.DataArray(np.arange(5), dims=("x",), coords={"x": np.arange(5)})

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._data_ingress.receive_data(
            [test_data], {}, watched_var=("my_data", "kernel-0")
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        with qtbot.wait_signal(parent_tool.slicer_area.sigSourceDataReplaced):
            manager._data_watched_update("my_data", "kernel-0", updated)

        parent_tool.slicer_area.images[0].open_in_ftool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtool_indices) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child_tool = manager.get_childtool(child_uid)

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        child_tool.copy_code()

        assert copied
        _assert_modelfit_code_replays_source(copied[-1], "my_data", updated)


@pytest.mark.parametrize("action", ["duplicate", "reopen"])
def test_fit_on_a_disconnected_watch_uses_the_saved_frame(
    manager_context, qtbot, monkeypatch, action, tmp_path
):
    from tests.interactive.imagetool.manager.provenance._common import _reopen_history

    scan = xr.DataArray(np.arange(5), dims=("x",), coords={"x": np.arange(5)})
    with manager_context() as manager:
        manager._data_watched_update("my_1d", "kernel", scan)
        if action == "duplicate":
            index = manager.duplicate_imagetool(0)
            manager._data_watched_update("my_1d", "kernel", scan + 10)
            source = manager._node_for_target(index)
            assert not source.watched
        else:
            source = _reopen_history(manager, 0, tmp_path / "scan.itws")
            assert not source._watched_connected

        assert source.source_input_ndim == 1
        tool = manager.get_imagetool(source.index)
        saved = scan.astype(float).rename("my_1d")
        xr.testing.assert_identical(source.current_source_data(), saved)
        tool.slicer_area.images[0].open_in_ftool()
        qtbot.wait_until(lambda: len(source._childtool_indices) == 1)
        child = manager.get_childtool(source._childtool_indices[0])
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        child.copy_code()
        _assert_modelfit_code_replays_source(copied.pop(), "data", saved)


def test_manager_dependency_summary_names_missing_input(manager_context):
    from erlab._provenance._records import DeclaredInput, Follow

    with manager_context() as manager:
        manager._operations.graph.declare_inputs(
            "derived", (DeclaredInput(Follow("closed-parent"), name="data"),)
        )
        assert (
            manager.dependency_input_summary_for_uid("derived") == "data: Missing input"
        )


def test_manager_dntool_uses_completed_results_after_reopen(
    qtbot, manager_context, monkeypatch, tmp_path
):
    from erlab.analysis.image.ml import _denoise

    # Keep the worker and the public resampling path. Count only model inference.
    predictions = []

    def predict(_session, image, _tta, **kwargs):
        predictions.append(image.shape)
        return image

    monkeypatch.setattr(_denoise, "_load_session", lambda *a, **kw: (None, None))
    monkeypatch.setattr(_denoise, "_predict", predict)
    data = xr.DataArray(
        np.arange(1.0, 31.0).reshape(5, 6) ** 2,
        coords={"beta": np.arange(5.0), "eV": np.arange(6.0)},
        name="spectrum",
        attrs={"sample": "A"},
    )
    path = tmp_path / "scan.h5"
    data.to_netcdf(path, engine="h5netcdf")

    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        parent = manager._node_for_target(0)
        parent.slicer_area.main_image.open_in_dntool()
        (editor_uid,) = parent._childtool_indices
        tool = manager.get_childtool(editor_uid)
        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("Replay must read the original file"),
        )
        tool.tta_check.setChecked(False)
        tool.energy_spin.setValue(8)
        tool.angle_spin.setValue(10)

        def run(energy_pixels):
            tool.denoise()
            qtbot.wait_until(lambda: not tool._busy)
            manager._flush_idle_work(force=True)
            assert predictions == [(energy_pixels, 10)]
            predictions.clear()
            return tool.result.copy(deep=True)

        def check_code(uid, expected):
            code = copy_full_code_for_uid(monkeypatch, manager, uid)
            assert predictions == []
            namespace = {}
            exec(code, namespace)  # noqa: S102
            assert predictions == [tuple(expected.attrs["denoising_resize"])]
            predictions.clear()
            xr.testing.assert_identical(namespace["denoised"], expected)

        expected_input = tool.tool_data.copy(deep=True)
        original = run(8)
        # The edited grid has not produced a new result yet.
        tool.energy_spin.setValue(12)
        tool.open_btn.click()
        (uid,) = manager._child_node(editor_uid)._childtool_indices
        graph = manager._operations.graph
        assert graph.followed_entries(uid) == {editor_uid}
        assert not graph.is_stale(uid)
        xr.testing.assert_identical(fetch(uid), original)
        check_code(uid, original)
        check_code(editor_uid, original)

        updated = run(12)
        assert not np.allclose(updated, original)
        assert graph.is_stale(uid)
        xr.testing.assert_identical(fetch(uid), original)
        workspace = tmp_path / "denoising.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        _assert_tool_results_stored_once(
            workspace, editor_uid, previous=(original,), denoised=updated
        )
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=False, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        restored = manager.get_childtool(editor_uid)
        xr.testing.assert_identical(restored.result, updated)
        standalone = tmp_path / "denoise-tool.h5"
        restored.to_file(standalone)
        assert graph.is_stale(uid)
        xr.testing.assert_identical(fetch(uid), original)
        check_code(uid, original)
        graph.refresh(uid)
        assert not graph.is_stale(uid)
        xr.testing.assert_identical(fetch(uid), updated)
        check_code(uid, updated)

    exported = erlab.interactive.utils.ToolWindow.from_file(standalone)
    qtbot.addWidget(exported)
    xr.testing.assert_identical(exported.tool_data, expected_input)
    xr.testing.assert_identical(exported.result, updated)
    assert predictions == []


def test_manager_dntool_image_menu_source_and_result(qtbot, manager_context, tmp_path):
    from qtpy import QtWidgets

    pytest.importorskip("onnxruntime")
    from erlab._provenance._operations import DenoiseOperation
    from erlab.interactive._dntool import DenoiseTool

    data = xr.DataArray(
        np.arange(1.0, 31.0).reshape(5, 6),
        dims=("beta", "eV"),
        coords={"beta": np.arange(5.0), "eV": np.arange(6.0)},
        name="spectrum",
    )
    with manager_context() as manager:
        parent_tool = itool(data, manager=False, execute=False)
        manager.add_imagetool(parent_tool, show=False)
        image = parent_tool.slicer_area.images[0]
        menu = image.vb.getMenu(None)
        action = next(
            a for a in menu.actions() if a.objectName() == "itool_dntool_action"
        )
        expected_input = image.current_data.T
        action.trigger()
        parent_node = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent_node._childtool_indices) == 1)
        uid = parent_node._childtool_indices[0]
        tool = manager.get_childtool(uid)
        assert isinstance(tool, DenoiseTool)
        xr.testing.assert_identical(tool.tool_data, expected_input)
        assert tool.script_inputs[0].node_uid == parent_node.uid
        assert tool.source_state == "fresh"

        tool.energy_spin.setValue(8)
        tool.angle_spin.setValue(10)
        tool.tta_check.setChecked(False)
        tool.denoise()
        qtbot.wait_until(tool.open_btn.isEnabled)
        tool.open_btn.click()
        node = manager._child_node(uid)
        qtbot.wait_until(lambda: len(node._childtool_indices) == 1)
        output_uid = node._childtool_indices[0]
        output_node = manager._child_node(output_uid)
        assert output_node.output_id == tool.Output.RESULT
        output = manager.get_imagetool(output_uid)
        xr.testing.assert_identical(output.slicer_area.data, tool.result)
        spec = tool.output_imagetool_provenance(tool.Output.RESULT, tool.result)
        assert spec is not None
        assert any(isinstance(op, DenoiseOperation) for op in spec.operations)
        namespace = _exec_generated_code(
            spec.display_code(), {"data": data.copy(deep=True)}
        )
        xr.testing.assert_identical(namespace["result"], output.slicer_area.data)

        manager.tree_view.clearSelection()
        select_child_tool(manager, output_uid)
        manager._update_info(uid=output_uid)
        denoise_rows = []
        for index, item in enumerate(metadata_items(manager.metadata_derivation_list)):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if row.edit_ref is not None:
                row_spec = manager._provenance_edit_controller._display_spec_for_row(
                    output_node, row
                )
                if row_spec is not None and isinstance(
                    row_spec._operation_for_ref(row.edit_ref), DenoiseOperation
                ):
                    denoise_rows.append(index)
        assert len(denoise_rows) == 1
        select_metadata_rows(manager, denoise_rows)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert manager._metadata_copy_selected_action.isEnabled()
        assert manager._metadata_edit_step_action.isEnabled()
        manager._metadata_copy_selected_action.trigger()
        clipboard = QtWidgets.QApplication.clipboard()
        namespace = _exec_generated_code(clipboard.text(), {"data": tool.tool_data})
        xr.testing.assert_identical(namespace["denoised"], tool.result)
        copied = manager_details_panel._provenance_step_clipboard_payload(
            clipboard.mimeData()
        )
        assert copied is not None
        assert len(copied.operations) == 1
        assert isinstance(copied.operations[0], DenoiseOperation)

        output_node._set_source_auto_update(True)
        previous = tool.result.copy(deep=True)
        tool.undo()
        qtbot.wait_until(
            lambda: output_node.source_state == "unavailable", timeout=5000
        )
        # Undo clears the preview. Keep the last denoised scan in the output.
        xr.testing.assert_identical(output.slicer_area.data, previous)
        tool.redo()
        qtbot.wait_until(lambda: output_node.source_state == "fresh", timeout=5000)
        xr.testing.assert_identical(output.slicer_area.data, tool.result)

        updated = data * 2
        parent_tool.slicer_area.replace_source_data(updated)
        qtbot.wait_until(lambda: tool.source_state == "stale", timeout=5000)
        assert not manager._lineage_controller._refresh_source_chain_to_uid(output_uid)
        qtbot.wait_until(lambda: tool.source_state == "fresh", timeout=5000)
        xr.testing.assert_identical(
            tool.tool_data, updated.transpose(*tool.tool_data.dims)
        )
        expected = erlab.analysis.image.ml.denoise(
            tool.tool_data, along="beta", resize=(8, 10), tta=False
        )
        xr.testing.assert_identical(tool.result, expected)
        qtbot.wait_until(lambda: output.slicer_area.data.identical(expected))
        xr.testing.assert_identical(output.slicer_area.data, expected)

        tool.energy_spin.setValue(12)
        workspace = tmp_path / "denoising.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace)
        _assert_tool_results_stored_once(workspace, uid, denoised=expected)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace, replace=True, associate=False, mark_dirty=False, select=False
        )
        restored_parent = manager._tool_graph.root_wrappers[0]
        restored_uid = restored_parent._childtool_indices[0]
        restored = manager.get_childtool(restored_uid)
        assert isinstance(restored, DenoiseTool)
        assert restored.energy_spin.value() == 12
        assert restored._result_provenance()[0].resize == (8, 10)
        xr.testing.assert_identical(restored.result, expected)


def test_manager_dntool_image_menu_requires_energy(qtbot, manager_context, monkeypatch):
    from qtpy import QtWidgets

    from erlab.interactive._dntool import DenoiseTool

    errors = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", lambda *args: errors.append(args)
    )
    data = xr.DataArray(np.ones((5, 6)), dims=("x", "y"))
    with manager_context() as manager:
        parent_tool = itool(data, manager=False, execute=False)
        manager.add_imagetool(parent_tool, show=False)
        image = parent_tool.slicer_area.images[0]
        menu = image.vb.getMenu(None)
        action = next(
            a for a in menu.actions() if a.objectName() == "itool_dntool_action"
        )
        assert not action.isEnabled()
        action.trigger()
        assert errors == []
        assert manager._tool_graph.root_wrappers[0]._childtool_indices == []

        # The direct handler still rejects invalid data if called without the menu.
        image.open_in_dntool()
        assert len(errors) == 1
        assert manager._tool_graph.root_wrappers[0]._childtool_indices == []

        updated = xr.DataArray(np.arange(30.0).reshape(5, 6), dims=("eV", "y"))
        parent_tool.slicer_area.replace_source_data(updated)
        assert image.vb.getMenu(None) is menu
        assert action.isEnabled()
        action.trigger()
        parent_node = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent_node._childtool_indices) == 1)
        tool = manager.get_childtool(parent_node._childtool_indices[0])
        assert isinstance(tool, DenoiseTool)
        xr.testing.assert_identical(tool.tool_data, updated.T)


@pytest.mark.parametrize("indexed", [True, False])
def test_manager_dntool_cropped_selection(qtbot, manager_context, monkeypatch, indexed):
    from qtpy import QtCore, QtWidgets

    from erlab.interactive._dntool import DenoiseTool

    data = xr.DataArray(
        np.arange(1.0, 43.0).reshape(6, 7),
        dims=("beta", "eV"),
        coords={"beta": np.arange(6.0), "eV": np.arange(7.0)},
    )
    if not indexed:
        data = data.drop_vars("beta").expand_dims("scan", axis=-1)
        data = xr.concat([data, data * 2, data * 3], dim="scan")
    with manager_context() as manager:
        parent_tool = itool(data, manager=False, execute=False)
        manager.add_imagetool(parent_tool, show=False)
        area = parent_tool.slicer_area
        area.set_manual_limits({"beta": (1.0, 3.0), "eV": (2.0, 5.0)})
        image = area.main_image
        monkeypatch.setattr(
            QtWidgets.QApplication,
            "queryKeyboardModifiers",
            lambda: QtCore.Qt.KeyboardModifier.AltModifier,
        )
        menu = image.vb.getMenu(None)
        action = next(
            a for a in menu.actions() if a.objectName() == "itool_dntool_action"
        )
        expected = image.current_data.T
        if not indexed:
            selected = data.isel(beta=slice(1, 4), eV=slice(2, 6), scan=1)
            xr.testing.assert_identical(expected, selected.T)
        assert expected.size < data.size
        action.trigger()
        parent_node = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent_node._childtool_indices) == 1)
        tool = manager.get_childtool(parent_node._childtool_indices[0])
        assert isinstance(tool, DenoiseTool)
        xr.testing.assert_identical(tool.tool_data, expected)
        source = tool.script_inputs[0].parsed_source_spec()
        assert source is not None
        xr.testing.assert_identical(
            source.apply(area._tool_source_parent_data()), expected
        )


@pytest.mark.parametrize("detached", [False, True])
def test_manager_dntool_output_provenance_edit_and_copy(
    qtbot, manager_context, monkeypatch, detached
):
    from qtpy import QtWidgets

    from erlab._provenance._operations import DenoiseOperation
    from erlab.interactive._dntool import DenoiseTool
    from erlab.interactive.imagetool import dialogs

    @functools.wraps(erlab.analysis.image.ml.denoise)
    def denoise(data, resize, **kwargs):
        del kwargs
        return data + resize[0]

    monkeypatch.setattr(erlab.analysis.image.ml, "denoise", denoise)
    data = xr.DataArray(
        np.arange(1.0, 31.0).reshape(5, 6),
        dims=("beta", "eV"),
        coords={"beta": np.arange(5.0), "eV": np.arange(6.0)},
        name="data",
    )
    with manager_context() as manager:
        manager._data_ingress.receive_data([data], {}, watched_var=("data", "kernel-0"))
        qtbot.wait_until(lambda: manager.ntools == 1)
        parent_tool = manager.get_imagetool(0)
        menu = parent_tool.slicer_area.images[0].vb.getMenu(None)
        next(
            action
            for action in menu.actions()
            if action.objectName() == "itool_dntool_action"
        ).trigger()
        parent_node = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent_node._childtool_indices) == 1)
        tool = manager.get_childtool(parent_node._childtool_indices[0])
        assert isinstance(tool, DenoiseTool)
        tool.energy_spin.setValue(8)
        tool.angle_spin.setValue(10)
        tool.tta_check.setChecked(False)
        tool.denoise()
        qtbot.wait_until(tool.open_btn.isEnabled)
        before_uids = set(manager._tool_graph.nodes)
        if detached:
            tool.show()
            tool.images[1].open_itool()
        else:
            tool.open_btn.click()
        qtbot.wait_until(lambda: len(manager._tool_graph.nodes) == len(before_uids) + 1)
        output_uid = (set(manager._tool_graph.nodes) - before_uids).pop()
        output_node = manager._tool_graph.nodes[output_uid]
        output = manager.get_imagetool(output_uid)
        before = output.slicer_area.data.copy(deep=True)

        manager.tree_view.clearSelection()
        select_child_tool(manager, output_uid)
        manager._update_info(uid=output_uid)
        denoise_rows = []
        for index, item in enumerate(metadata_items(manager.metadata_derivation_list)):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if row.edit_ref is None:
                continue
            row_spec = manager._provenance_edit_controller._display_spec_for_row(
                output_node, row
            )
            if row_spec is not None and isinstance(
                row_spec._operation_for_ref(row.edit_ref), DenoiseOperation
            ):
                denoise_rows.append(index)
        assert len(denoise_rows) == 1
        select_metadata_rows(manager, denoise_rows)
        assert manager._build_metadata_derivation_menu() is not None
        assert manager._metadata_edit_step_action.isEnabled()

        edited = []

        def edit_denoise(dialog):
            assert dialog.energy_spin.value() == 8
            assert dialog.angle_spin.value() == 10
            assert dialog.along_combo.currentData() == "beta"
            assert not dialog.tta_check.isChecked()
            dialog.energy_spin.setValue(12)
            edited.append(True)
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(dialogs._DenoiseDialog, "exec", edit_denoise)
        manager._metadata_edit_step_action.trigger()
        assert edited == [True]
        expected = tool.tool_data + 12
        if detached:
            expected = expected.T
        else:
            # The edited output owns its new settings. Keep the editor unchanged.
            xr.testing.assert_identical(tool.result, before)
            graph = manager._operations.graph
            assert graph.has_recorded_derivation(output_uid)
            assert not graph.followed_entries(output_uid)
        assert not output.slicer_area.data.identical(before)
        xr.testing.assert_identical(output.slicer_area.data, expected)
        spec = output_node.displayed_provenance_spec
        assert spec is not None
        operations = [op for op in spec.operations if isinstance(op, DenoiseOperation)]
        assert len(operations) == 1
        assert operations[0].resize == (12, 10)
        copied = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda code: copied.append(code) or code,
        )
        monkeypatch.setattr(manager, "_prompt_replay_input_name", lambda _node: "data")
        manager._update_info(uid=output_uid)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert manager._metadata_copy_full_action.isEnabled()
        trigger_menu_action(menu, manager._metadata_copy_full_action)
        assert copied
        namespace = _exec_generated_code(copied[-1], {"data": data})
        assert spec.active_name is not None
        xr.testing.assert_identical(namespace[spec.active_name], expected)


@pytest.mark.parametrize("succeeds", [True, False], ids=["commit", "abort"])
def test_manager_dntool_source_refresh_is_responsive_and_atomic(
    qtbot, manager_context, monkeypatch, succeeds
):
    from qtpy import QtCore

    from erlab._provenance._operations import DenoiseOperation
    from erlab.interactive._dntool import DenoiseTool

    data = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        dims=("beta", "eV"),
        coords={"beta": np.arange(4), "eV": np.arange(5)},
        name="data",
    )
    entered = threading.Event()
    release = threading.Event()
    calls = []
    errors = []
    gui_thread = threading.get_ident()

    def evaluate(_operation, inputs):
        input_data = inputs["data"]
        calls.append((input_data.copy(deep=True), threading.get_ident()))
        if len(calls) > 1:
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Denoise test worker was not released")
            if not succeeds:
                raise ValueError("Failed source refresh")
        return input_data * 2

    monkeypatch.setattr(DenoiseOperation, "evaluate", evaluate)
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *args: errors.append(args),
    )
    with manager_context() as manager:
        parent = itool(data, manager=False, execute=False)
        parent_index = manager.add_imagetool(parent, show=False)
        tool = DenoiseTool(data)
        tool.set_script_inputs(
            (ScriptInput(name="data", data_role="source"),), primary_input="data"
        )
        uid = manager.add_childtool(
            tool, script_inputs={"data": parent_index}, show=False
        )
        tool.denoise()
        qtbot.wait_until(tool.open_btn.isEnabled)
        tool.open_btn.click()
        node = manager._child_node(uid)
        qtbot.wait_until(lambda: len(node._childtool_indices) == 1)
        output_uid = node._childtool_indices[0]
        output_node = manager._child_node(output_uid)
        output_node._set_source_auto_update(True)
        output = manager.get_imagetool(output_uid)
        previous_result = tool.result.copy(deep=True)
        previous_inputs = tool.script_inputs
        previous_snapshot = node.snapshot_token

        updated = data + 100
        parent.slicer_area.replace_source_data(updated)
        qtbot.wait_until(lambda: tool.source_state == "stale")
        try:
            assert not manager._operations.update(uid)
            qtbot.wait_until(entered.is_set)
            assert tool._source_refresh_deferred
            assert manager._operations.graph.pending_request(uid) is not None
            assert tool._input_state().pending is None
            assert tool.script_inputs == previous_inputs
            assert node.snapshot_token == previous_snapshot
            xr.testing.assert_identical(tool.tool_data, data)
            xr.testing.assert_identical(tool.result, previous_result)
            xr.testing.assert_identical(output.slicer_area.data, previous_result)
            processed = []
            QtCore.QTimer.singleShot(0, lambda: processed.append(threading.get_ident()))
            qtbot.wait_until(lambda: bool(processed))
            assert processed == [gui_thread]
            assert calls[-1][1] != gui_thread
        finally:
            release.set()

        qtbot.wait_until(lambda: not tool._busy)
        qtbot.wait_until(lambda: not tool._source_refresh_deferred)
        assert tool._input_state().pending is None
        assert len(calls) == 2
        if succeeds:
            qtbot.wait_until(lambda: tool.source_state == "fresh")
            expected = updated * 2
            qtbot.wait_until(lambda: output.slicer_area.data.identical(expected))
            xr.testing.assert_identical(tool.tool_data, updated)
            xr.testing.assert_identical(tool.result, expected)
            assert node.snapshot_token != previous_snapshot
            assert errors == []
        else:
            qtbot.wait_until(lambda: len(errors) == 1)
            assert tool.source_state == "stale"
            assert tool.script_inputs == previous_inputs
            assert node.snapshot_token == previous_snapshot
            xr.testing.assert_identical(tool.tool_data, data)
            xr.testing.assert_identical(tool.result, previous_result)
            xr.testing.assert_identical(output.slicer_area.data, previous_result)
        qtbot.wait_until(lambda: not manager._operations.graph.has_pending_refreshes)


@pytest.mark.parametrize("completion", ["finish", "restore_state", "close"])
def test_manager_dntool_source_refresh_uses_latest_queued_input(
    qtbot, manager_context, monkeypatch, completion
):
    from erlab._provenance._operations import DenoiseOperation
    from erlab.interactive._dntool import DenoiseTool

    data = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        dims=("beta", "eV"),
        coords={"beta": np.arange(4), "eV": np.arange(5)},
        name="data",
    )
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def evaluate(_operation, inputs):
        input_data = inputs["data"]
        calls.append(input_data.copy(deep=True))
        if len(calls) == 2:
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Denoise test worker was not released")
        return input_data * 2

    monkeypatch.setattr(DenoiseOperation, "evaluate", evaluate)
    with manager_context() as manager:
        parent = itool(data, manager=False, execute=False)
        parent_index = manager.add_imagetool(parent, show=False)
        tool = DenoiseTool(data)
        tool.set_script_inputs(
            (ScriptInput(name="data", data_role="source"),), primary_input="data"
        )
        uid = manager.add_childtool(
            tool, script_inputs={"data": parent_index}, show=False
        )
        pre_run_status = tool.tool_status.model_copy(deep=True)
        tool.denoise()
        qtbot.wait_until(tool.open_btn.isEnabled)
        tool.open_btn.click()
        node = manager._child_node(uid)
        qtbot.wait_until(lambda: len(node._childtool_indices) == 1)
        output_uid = node._childtool_indices[0]
        manager._child_node(output_uid)._set_source_auto_update(True)
        output = manager.get_imagetool(output_uid)
        accepted_inputs = tool.script_inputs
        accepted_provenance = tool._result_provenance()

        first = data + 100
        parent.slicer_area.replace_source_data(first)
        qtbot.wait_until(lambda: tool.source_state == "stale")
        latest = data + 200
        try:
            assert not manager._operations.update(uid)
            qtbot.wait_until(entered.is_set)
            graph = manager._operations.graph
            request = graph.pending_request(uid)
            assert request is not None
            tool._set_source_auto_update(True)
            parent.slicer_area.replace_source_data(latest)
            qtbot.wait_until(lambda: not graph.request_current(request))
            wait_for_idle_work(qtbot, manager)
            assert not manager._operations.graph.source_refresh_queued(uid, uid)
            assert tool._source_refresh_deferred
            xr.testing.assert_identical(tool.tool_data, data)
            xr.testing.assert_identical(output.slicer_area.data, data * 2)
            if completion == "restore_state":
                tool.tool_status = pre_run_status
            elif completion == "close":
                assert tool.close()
            if completion != "finish":
                assert not tool._source_refresh_deferred
                assert tool._input_state().pending is None
        finally:
            release.set()

        qtbot.wait_until(lambda: not manager._operations._pool.activeThreadCount())
        if completion != "finish":
            wait_for_idle_work(qtbot, manager)
            assert len(calls) == 2
            assert not tool._busy
            assert tool._denoise_task is None
            assert tool.script_inputs == accepted_inputs
            xr.testing.assert_identical(tool.tool_data, data)
            xr.testing.assert_identical(output.slicer_area.data, data * 2)
            if completion == "restore_state":
                assert tool.tool_status == pre_run_status
                assert tool._result_provenance() == ()
                with pytest.raises(ValueError, match="Denoise the data first"):
                    _ = tool.result
            else:
                xr.testing.assert_identical(tool.result, data * 2)
                assert tool._result_provenance() == accepted_provenance
            assert not manager._operations.graph.has_pending_refreshes
            return

        qtbot.wait_until(lambda: len(calls) == 3 and not tool._busy)
        qtbot.wait_until(lambda: tool.source_state == "fresh")
        expected = latest * 2
        qtbot.wait_until(lambda: output.slicer_area.data.identical(expected))
        xr.testing.assert_identical(calls[1], first)
        xr.testing.assert_identical(calls[2], latest)
        xr.testing.assert_identical(tool.tool_data, latest)
        xr.testing.assert_identical(tool.result, expected)
        graph = manager._operations.graph
        producer = graph.revision(graph.current_revision(uid)).producer
        assert producer.revisions_by_slot() == {
            "data": tool.script_inputs[0].revision_id
        }
        xr.testing.assert_identical(graph.data(producer.operands[0][1]), latest)
        assert not tool._source_refresh_deferred
        assert tool._input_state().pending is None
        qtbot.wait_until(lambda: not manager._operations.graph.has_pending_refreshes)


@pytest.mark.parametrize("watched", [True, False])
@pytest.mark.parametrize("layout", ["rename", "transpose", "chunk", "load"])
def test_frame_corrections_survive_layout(manager_context, watched, layout):
    from erlab.interactive.imagetool.manager._metadata_editor import (
        MetadataCellEdit,
        MetadataField,
    )

    scan = xr.DataArray(np.arange(24.0).reshape(6, 4), dims=("x", "y"), name="raw")
    with manager_context() as manager:

        def send(data):
            if watched:
                manager._data_watched_update("scan", "kernel", data)
            else:
                manager._data_replace([data], [0])
            manager._flush_idle_work(force=True)

        send(scan)
        source = manager._node_for_target(0)
        edit = MetadataCellEdit(MetadataField(kind="coordinate", name="hv"), 95.0)
        assert manager._metadata_editor.apply_edits({0: (edit,)})
        area = source.slicer_area
        if layout == "rename":
            source.name = "cut"
        elif layout == "transpose":
            area.transpose_main_image()
        else:
            area._set_chunks({"x": 2})
            if layout == "load":
                area.compute_act.trigger()
        send(scan + 10)
        expected = (scan + 10).assign_coords(hv=95.0)
        if watched:
            expected = expected.rename("scan")
        if layout == "rename":
            expected = expected.rename("cut")
        if layout == "transpose":
            assert area.array_slicer.physical_dims == ("y", "x")
        xr.testing.assert_identical(area.displayed_data, expected)
        assert area.data_chunked == (layout == "chunk")


def test_corrected_watch_releases_unused_frames(manager_context):
    from erlab.interactive.imagetool.manager._metadata_editor import (
        MetadataCellEdit,
        MetadataField,
    )

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="raw")
    with manager_context() as manager:
        manager._data_watched_update("scan", "kernel", scan)
        edit = MetadataCellEdit(MetadataField(kind="coordinate", name="hv"), 95.0)
        assert manager._metadata_editor.apply_edits({0: (edit,)})
        for frame in range(1, 65):
            manager._data_watched_update("scan", "kernel", scan + frame)
            manager._flush_idle_work(force=True)
        revisions = manager._provenance_revisions
        arrays = [
            revisions.resolve_data(k)
            for k in revisions.revision_ids
            if revisions.has_data(k)
        ]
        assert len(arrays) <= 2
        for array in arrays:
            np.testing.assert_array_equal(array.values, scan.values + 64)
        xr.testing.assert_identical(
            manager.get_imagetool(0).slicer_area.displayed_data,
            (scan + 64).rename("scan").assign_coords(hv=95.0),
        )


def test_watched_transpose_exports_the_physical_array(manager_context, monkeypatch):
    scan = xr.DataArray(np.arange(24).reshape(6, 4), dims=("x", "y"), name="raw")
    with manager_context() as manager:
        manager._data_watched_update("scan", "kernel", scan)
        node = manager._node_for_target(0)
        node.slicer_area.transpose_main_image()
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("Expected the watched variable"),
        )
        for name, frame in (("scan", scan), ("incoming", scan + 2)):
            if frame is not scan:
                manager._data_watched_update(name, "kernel", frame)
            node.name = "cut"
            manager._flush_idle_work(force=True)
            manager._set_metadata_node(node)
            manager._metadata_copy_full_action.trigger()
            assert len(copied) == 1
            namespace = _exec_generated_code(copied.pop(), {name: frame})
            shown = node.slicer_area.displayed_data
            assert node.slicer_area.array_slicer.physical_dims == ("y", "x")
            xr.testing.assert_identical(shown, frame.astype(float).rename("cut"))
            xr.testing.assert_identical(namespace["derived"], shown)


def test_watched_name_in_copied_child_is_the_recorded_name(
    manager_context, monkeypatch
):
    from erlab._provenance import Follow
    from erlab._provenance._operations import PythonOperation

    scan = xr.DataArray(np.full((4, 6), 5.0), dims=("x", "y"), name="raw")
    with manager_context() as manager:
        manager._data_watched_update("signal", "kernel", scan)
        parent = manager._node_for_target(0)
        child = manager._operations.submit(
            PythonOperation(code='data * (2 if data.name == "signal" else 3)'),
            {"data": Follow(parent.uid)},
            placement="nest",
            destination=parent.uid,
            output_name="derived",
        )
        expected = scan.rename("signal") * 2
        xr.testing.assert_identical(
            manager._child_node(child).current_source_data(), expected
        )
        parent.name = "reference"
        manager._flush_idle_work(force=True)
        assert manager._operations.graph.is_stale(child)
        code = copy_full_code_for_uid(monkeypatch, manager, child)
        result = _exec_generated_code(code, {"signal": scan})
        xr.testing.assert_identical(result["derived"], expected)


@pytest.mark.parametrize("watched", [True, False])
@pytest.mark.parametrize("observed", [True, False])
def test_frame_with_new_axes_resets_only_incompatible_layout(
    manager_context, watched, observed, monkeypatch
):
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *args: pytest.fail(str(args[-1])),
    )
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="raw")
    volume = xr.concat([scan, scan + 10], dim="z")
    with manager_context() as manager:

        def send(data):
            if watched:
                manager._data_watched_update("scan", "kernel", data)
            else:
                manager._data_replace([data], [0])
            manager._flush_idle_work(force=True)

        send(scan)
        node = manager._node_for_target(0)
        if observed:
            manager._operations.observe(node)
        node.name = "cut"
        node.slicer_area.transpose_main_image()
        send(volume)
        if watched:
            assert node.watched
        xr.testing.assert_identical(node.current_source_data(), volume.rename("cut"))
        assert node.slicer_area.array_slicer.physical_dims == volume.dims
        send(volume + 1)
        xr.testing.assert_identical(
            node.current_source_data(), (volume + 1).rename("cut")
        )


@pytest.mark.parametrize("watched", [True, False])
def test_new_frame_keeps_layout_out_of_calculations(manager_context, tmp_path, watched):
    from tests.interactive.imagetool.manager.provenance._common import _reopen_history

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="raw")
    with manager_context() as manager:

        def send(data):
            if watched:
                manager._data_watched_update("scan", "kernel", data)
            else:
                manager._data_replace([data], [0])
            manager._flush_idle_work(force=True)

        def check(node, expected):
            manager._set_metadata_node(node)
            for item in metadata_items(manager.metadata_derivation_list):
                row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
                assert row.operation is None
            xr.testing.assert_identical(
                node.current_source_data(), expected.rename("cut")
            )
            area = manager.get_imagetool(node.uid).slicer_area
            assert area.array_slicer.physical_dims == ("y", "x")

        send(scan)
        node = manager._node_for_target(0)
        manager._operations.observe(node)
        node.name = "cut"
        node.slicer_area.transpose_main_image()
        check(node, scan)
        send(scan + 10)
        check(node, scan + 10)
        check(_reopen_history(manager, 0, tmp_path / "scan.itws"), scan + 10)


@pytest.mark.parametrize("read_before_frame", [False, True])
def test_layout_before_reading_a_lazy_scan(manager_context, read_before_frame):
    import dask.array as da
    from dask.callbacks import Callback

    scan = xr.DataArray(
        da.zeros((8, 8, 20), chunks=(2, 2, 1)), dims=("x", "y", "z"), name="scan"
    )
    with manager_context() as manager:
        tool = erlab.interactive.imagetool.ImageTool(scan, auto_compute=False)
        manager.add_imagetool(tool, show=False)
        node = manager._node_for_target(0)
        blocks = []
        with Callback(pretask=lambda key, *_, blocks=blocks: blocks.append(key)):
            node.name = "cut"
            node.slicer_area.transpose_main_image()
        assert not any(isinstance(k, tuple) and k[1:] == (0, 0, 0) for k in blocks)
        if read_before_frame:
            manager._operations.observe(node)
        incoming = scan.compute() + 2
        node.slicer_area.replace_source_data(incoming)
        xr.testing.assert_identical(node.current_source_data(), incoming.rename("cut"))
        assert node.slicer_area.array_slicer.physical_dims == ("y", "x", "z")


@pytest.mark.parametrize("observed", [False, True])
def test_figure_can_use_watched_input_after_calculation(
    manager_context, observed, monkeypatch
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager._data_watched_update("scan", "watch:scan", scan)
        if observed:
            tools = ToolsNamespace(manager)
            tools.itool(tools[0] * 2, manager=True, execute=False)
            area = manager._node_for_target(0).slicer_area
            # A window still showing the previous frame cannot supply the values
            # for an input bound to an accepted revision.
            monkeypatch.setattr(
                area, "_accepted_data_for_dims", lambda _dims: scan + 10
            )
        _, sources, data = manager._figure_workflows._figure_sources_from_targets([0])
        (source,) = sources
        xr.testing.assert_identical(data[source.name], scan)
        assert source.node_uid == manager._node_for_target(0).uid


@pytest.mark.parametrize("reader", ["console", "selection", "notebook"])
def test_watched_readers_use_the_accepted_frame(manager_context, monkeypatch, reader):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager._data_watched_update("scan", "watch:scan", scan)
        tools = ToolsNamespace(manager)
        select_tools(manager, [0])
        node = manager._node_for_target(0)
        manager._operations.observe(node)
        monkeypatch.setattr(
            node.slicer_area, "_accepted_data_for_dims", lambda _dims: scan + 10
        )
        if reader == "console":
            actual = tools[0].data
        elif reader == "selection":
            (actual,) = tools.selected_data
        else:
            actual = manager._get_imagetool_data("watch:scan")
        xr.testing.assert_identical(actual, scan)


def test_watched_writeback_revokes_the_original_variable(manager_context, monkeypatch):
    import types

    from erlab._provenance._operations import BoxcarFilterOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._watcher._core import _Watcher

    scan = xr.DataArray(np.zeros((6, 4)), dims=("x", "y"), name="scan")
    scan[2] = 9.0
    expected = scan.copy()
    expected[1:4] = 3.0
    shell = types.SimpleNamespace(user_ns={"scan": scan})
    watcher = _Watcher(shell)
    watcher.watched_vars["scan"] = {"uid": "watch:scan"}
    with manager_context() as manager:
        manager._data_watched_update("scan", "watch:scan", scan)
        monkeypatch.setattr(
            erlab.interactive.imagetool.manager,
            "fetch",
            lambda uid, **_: manager._get_imagetool_data(uid),
        )
        root = manager._node_for_target(0)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)

        # Exercise the receive side synchronously, without a network race.
        def sync(name, uid, event):
            if event == "updated":
                watcher._apply_update_now(name, uid)

        manager._sigWatchedDataEdited.connect(sync)
        try:
            root.slicer_area.apply_filter_operation(
                BoxcarFilterOperation(size={"x": 3}), emit_edited=True
            )
        finally:
            manager._sigWatchedDataEdited.disconnect(sync)
        xr.testing.assert_identical(shell.user_ns["scan"], expected)
        tools.itool(tools[0] * 3, manager=True, execute=False)
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(
            manager._details_panel, "_checkpoint_name", lambda *_: "original"
        )
        monkeypatch.setattr(manager, "_prompt_replay_input_name", lambda *_: "original")
        for index, result in enumerate((expected, scan * 2, expected * 3)):
            node = manager._node_for_target(index)
            manager._set_metadata_node(node)
            manager._copy_full_derivation_code()
            values = _exec_generated_code(
                copied.pop(), {**shell.user_ns, "original": scan}
            )
            xr.testing.assert_identical(
                values[manager._operations.output_name(node.uid)], result
            )
        assert root._watched_connected
        manager._data_watched_update("scan", "watch:scan", scan * 4)
        manager._set_metadata_node(root)
        manager._copy_full_derivation_code()
        values = _exec_generated_code(copied.pop(), {"scan": scan * 4})
        xr.testing.assert_identical(
            values[manager._operations.output_name(root.uid)], expected * 4
        )


def test_unread_watched_frames_stay_lazy(manager_context, request):
    import dask.array as da
    from dask.callbacks import Callback

    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    with manager_context() as manager:
        option = "io/dask/compute_threshold"
        previous = erlab.interactive.options[option]
        request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
        erlab.interactive.options[option] = 0
        for value in (1.0, 2.0):
            array = da.full((16, 16, 16), value, chunks=(4, 4, 4))
            scan = xr.DataArray(array, dims=("x", "y", "z"), name="scan")
            blocks = []
            with Callback(pretask=lambda key, *_, blocks=blocks: blocks.append(key)):
                manager._data_watched_update("scan", "watch:scan", scan)
                manager._flush_idle_work(force=True)
            assert not blocks
            assert manager.get_imagetool(0).slicer_area.data_chunked
        tools = ToolsNamespace(manager)
        with Callback(pretask=lambda key, *_: blocks.append(key)):
            manager._operations.observe(manager._node_for_target(0))
            captured = tuple(blocks)
            assert len(captured) >= array.npartitions
            manager._operations.observe(manager._node_for_target(0))
            assert tuple(blocks) == captured
        tools.itool(tools[0] * 3, manager=True, execute=False)
        blocks.clear()
        with Callback(pretask=lambda key, *_: blocks.append(key)):
            manager._data_watched_update("scan", "watch:scan", scan + 1)
            assert len(blocks) >= array.npartitions
            captured = tuple(blocks)
            manager._operations.observe(manager._node_for_target(0))
            assert tuple(blocks) == captured
        assert tools[1].data.chunks == scan.chunks
        xr.testing.assert_identical(tools[1].data, scan * 3)
        assert manager._operations.update(tools[1].uid)
        xr.testing.assert_identical(tools[1].data, (scan + 1) * 3)
