"""Pending workspace data ownership and materialization tests."""

from __future__ import annotations

import contextlib
import json
import types
import typing

import h5py
import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab._provenance._files as imagetool_load_source
import erlab.interactive.imagetool.dialogs as imagetool_dialogs
import erlab.interactive.imagetool.manager._console as manager_console
import erlab.interactive.imagetool.manager._lineage as manager_lineage
import erlab.interactive.imagetool.manager._mainwindow as manager_mainwindow
import erlab.interactive.imagetool.manager._workspace._arrays as workspace_arrays
import erlab.interactive.imagetool.manager._workspace._loading as workspace_loading
import erlab.interactive.imagetool.manager._workspace._pending as workspace_pending
import erlab.interactive.imagetool.manager._workspace._revisions as workspace_revisions
import erlab.interactive.imagetool.manager._wrapper as manager_wrapper
import erlab.interactive.imagetool.viewer as imagetool_viewer
from erlab._provenance._files import _register_local_callable_loader
from erlab._provenance._model import (
    FileDataSelection,
    ScriptInput,
    ToolProvenanceOperation,
    compose_display_provenance,
    full_data,
    script,
    selection,
)
from erlab._provenance._operations import (
    BoxcarFilterOperation,
    GaussianFilterOperation,
    QSelAggregationOperation,
    SortCoordOrderOperation,
    SqueezeOperation,
)
from erlab.interactive import _persistence_constants
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager import replace_data
from erlab.interactive.imagetool.manager._revisions import (
    _ProvenanceRevisionStore,
    _RevisionCheckpointSource,
)
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    copy_full_code_for_uid,
    select_child_tool,
    select_tools,
    trigger_menu_action,
)

if typing.TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Mapping

    from erlab.interactive.imagetool.manager import ImageToolManager
    from erlab.interactive.imagetool.manager._workspace import (
        _controller as workspace_controller,
    )
from tests.interactive.imagetool.manager.workspace._support import (
    _AddedTimeChildTool,
    _current_workspace_manifest,
    _current_workspace_manifest_entry,
    _current_workspace_payload_attrs,
    _current_workspace_payload_path,
    _open_external_file_backed_hdf5_imagetool_data,
    _request_workspace_save_and_wait,
    _transaction_test_root_attrs,
    _WorkspaceManagerReferenceFigureTool,
    _WorkspaceSweepChildTool,
    add_source_childtool,
    assert_numpy_backed,
)


def test_workspace_dependency_rebase_updates_tool_data_references() -> None:
    saved_uid = "saved-source"
    actual_uid = "actual-source"
    script_input = ScriptInput(name="data", node_uid=saved_uid)
    references = {
        "<saved-tool-data>": {"kind": "manager_node", "node_uid": saved_uid},
        "legacy": {"kind": "parent_source", "node_uid": saved_uid},
    }

    class _PendingNode:
        tool_window = None
        pending_workspace_payload_kind = "tool"

        def active_revision_ids(self):
            return iter(())

        def __init__(self) -> None:
            self.attrs = {
                **erlab.interactive.utils.ToolWindow._saved_script_input_attrs(
                    (script_input,), "data"
                ),
                _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                    references
                ),
            }

        @property
        def pending_workspace_payload_attrs(self) -> dict[str, typing.Any]:
            return dict(self.attrs)

        @property
        def dependency_inputs(self) -> tuple[ScriptInput, ...]:
            return tuple(
                ScriptInput.model_validate(item)
                for item in json.loads(
                    self.attrs[_persistence_constants.TOOL_SCRIPT_INPUTS_ATTR]
                )
            )

        def update_pending_workspace_payload_attrs(
            self, attrs: dict[str, typing.Any]
        ) -> None:
            self.attrs = dict(attrs)

    class _LiveTool:
        def __init__(self) -> None:
            self.script_inputs = (script_input,)
            self.primary_input = "data"
            self.source_auto_update = False
            self.source_state = "fresh"

        def set_script_inputs(self, inputs, **_kwargs) -> None:
            self.script_inputs = tuple(inputs)

        def rebase_source_node_uids(self, _uid_map) -> None:
            return

    class _LiveNode:
        pending_workspace_payload_kind = None

        def active_revision_ids(self):
            return iter(())

        def __init__(self) -> None:
            self.tool_window = _LiveTool()
            self._workspace_tool_data_references = references

        @property
        def dependency_inputs(self):
            return self.tool_window.script_inputs

        def _set_workspace_tool_data_references(self, updated) -> None:
            self._workspace_tool_data_references = updated

    pending_node = _PendingNode()
    live_node = _LiveNode()
    nodes = {"pending": pending_node, "live": live_node}
    manager = types.SimpleNamespace(
        _node_for_target=nodes.__getitem__,
        _provenance_revisions=_ProvenanceRevisionStore(),
    )
    controller = manager_lineage._LineageController(typing.cast("typing.Any", manager))

    controller._rebase_node_dependency_refs(nodes, {saved_uid: actual_uid})

    assert pending_node.dependency_inputs[0].node_uid == actual_uid
    assert pending_node.attrs[_persistence_constants.TOOL_PRIMARY_INPUT_ATTR] == "data"
    pending_references = json.loads(
        pending_node.attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR]
    )
    assert pending_references["<saved-tool-data>"]["node_uid"] == actual_uid
    assert pending_references["legacy"]["node_uid"] == saved_uid
    assert live_node.tool_window.script_inputs[0].node_uid == actual_uid
    assert (
        live_node._workspace_tool_data_references["<saved-tool-data>"]["node_uid"]
        == actual_uid
    )


def test_manager_workspace_restore_hidden_memory_link_group_keeps_payload_pending(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset in (0, 100):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        manager.link_imagetools(0, 1, link_colors=False)
        fname = tmp_path / "hidden-memory-linked.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail("link restore should not materialize hidden memory payloads")

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        for index, wrapper in enumerate(wrappers):
            assert wrapper.pending_workspace_memory_payload == (
                fname.resolve(),
                _current_workspace_payload_path(fname, str(index)).lstrip("/"),
            )
            assert wrapper.imagetool is None
            assert wrapper.workspace_linked
            assert wrapper.workspace_link_colors is False

        assert wrappers[0].workspace_link_key == wrappers[1].workspace_link_key
        assert not manager.is_workspace_modified

        delegate = manager.tree_view._delegate
        delegate._link_icon_cache.clear()
        index = manager.tree_view._model.index(0, 0)
        option = delegate._option_for_index(manager.tree_view, index)
        canvas = QtGui.QPixmap(200, 32)
        canvas.fill(QtGui.QColor("white"))
        painter = QtGui.QPainter(canvas)
        try:
            delegate.paint(painter, option, index)
        finally:
            painter.end()

        link_color = manager.color_for_workspace_link_key(
            typing.cast("str", wrappers[0].workspace_link_key)
        )
        assert link_color.rgba() in delegate._link_icon_cache
        assert link_color != option.palette.color(QtGui.QPalette.ColorRole.Mid)


def test_manager_workspace_pending_child_link_badge_unlinks_without_materializing(
    qtbot,
    monkeypatch,
    accept_dialog,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=("x", "y"))
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        child_uids: list[str] = []
        for offset in (100.0, 200.0):
            child = itool(data + offset, manager=False, execute=False)
            assert isinstance(child, erlab.interactive.imagetool.ImageTool)
            child_uids.append(manager.add_imagetool_child(child, 0, show=False))
            child.hide()
        manager.link_imagetools(*child_uids, link_colors=False)

        fname = tmp_path / "pending-child-link-badge.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        child_nodes = [manager._child_node(uid) for uid in child_uids]
        assert all(node.imagetool is None for node in child_nodes)
        assert all(
            node.pending_workspace_memory_payload is not None for node in child_nodes
        )
        assert all(node.workspace_linked for node in child_nodes)

        view = manager.tree_view
        delegate = view._delegate
        child_index = view._model._row_index(child_uids[0])
        option = QtWidgets.QStyleOptionViewItem()
        delegate.initStyleOption(option, child_index)
        option.rect = QtCore.QRect(0, 0, 240, 25)
        option.widget = view
        _, _, link_rect, _ = delegate._compute_icons_info(option, child_nodes[0])
        assert link_rect is not None
        badge = delegate._badge_at(option, child_index, link_rect.center())
        assert badge is not None
        assert badge.kind == "link"

        delegate._link_icon_cache.clear()
        canvas = QtGui.QPixmap(option.rect.size())
        canvas.fill(QtGui.QColor("white"))
        painter = QtGui.QPainter(canvas)
        try:
            delegate.paint(painter, option, child_index)
        finally:
            painter.end()
        link_key = child_nodes[0].workspace_link_key
        assert link_key is not None
        link_color = manager.color_for_workspace_link_key(link_key)
        assert link_color.rgba() in delegate._link_icon_cache

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail("unlinking a child badge should not materialize hidden data")

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )
        accept_dialog(
            lambda: view._handle_badge_click(child_index, badge),
            accept_call=lambda dialog: dialog.unlink_button.click(),
        )

        assert all(node.imagetool is None for node in child_nodes)
        assert all(
            node.pending_workspace_memory_payload is not None for node in child_nodes
        )
        assert all(not node.workspace_linked for node in child_nodes)


@pytest.mark.parametrize("enabled", [False, True])
def test_manager_workspace_link_settings_preserve_pending_group(
    qtbot, monkeypatch, accept_dialog, tmp_path, manager_context, enabled
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for offset in (0.0, 100.0, 200.0):
            tool = itool(
                xr.DataArray(
                    np.arange(offset, offset + 25).reshape(5, 5), dims=("x", "y")
                ),
                manager=False,
                execute=False,
            )
            manager.add_imagetool(tool, show=False)
            tool.hide()
        manager.link_imagetools(0, 1, 2, link_colors=not enabled)
        fname = tmp_path / "pending-link-settings.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        nodes = [manager._tool_graph.root_wrappers[index] for index in range(3)]
        assert all(node.imagetool is None for node in nodes)
        pending = manager._workspace_controller.loading.pending
        original_materialize = pending._materialize_pending_workspace_payload
        materialized = []

        def _record_materialize(node):
            materialized.append(node.uid)
            return original_materialize(node)

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _record_materialize,
        )

        def _set_colors(dialog):
            assert dialog.link_colors_check.isChecked() is (not enabled)
            dialog.link_colors_check.setChecked(enabled)

        accept_dialog(
            lambda: manager._actions_controller.show_link_settings(nodes[1]),
            pre_call=_set_colors,
        )
        assert materialized == []
        assert all(node.imagetool is None for node in nodes)
        assert all(node.workspace_link_colors is enabled for node in nodes)
        assert all(node.uid in manager._workspace_state.dirty_state for node in nodes)
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert materialized == []

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        nodes = [manager._tool_graph.root_wrappers[index] for index in range(3)]
        assert all(node.workspace_link_colors is enabled for node in nodes)
        assert all(node.imagetool is None for node in nodes)
        source = manager.get_imagetool(0).slicer_area
        target = manager.get_imagetool(1).slicer_area
        assert source._linking_proxy.link_colors is enabled
        initial_gamma = target.colormap_properties["gamma"]
        source.set_colormap(gamma=2.0)
        assert target.colormap_properties["gamma"] == (
            2.0 if enabled else initial_gamma
        )
        assert nodes[2].imagetool is None

        def _invert_colors(dialog):
            assert dialog.link_colors_check.isChecked() is enabled
            dialog.link_colors_check.setChecked(not enabled)

        proxy = source._linking_proxy
        previous_gamma = target.colormap_properties["gamma"]
        accept_dialog(
            lambda: manager._actions_controller.show_link_settings(nodes[2]),
            pre_call=_invert_colors,
        )
        assert source._linking_proxy is proxy
        assert proxy.link_colors is (not enabled)
        assert all(node.workspace_link_colors is (not enabled) for node in nodes)
        assert nodes[2].imagetool is None
        source.set_colormap(gamma=3.0)
        assert target.colormap_properties["gamma"] == (
            previous_gamma if enabled else 3.0
        )
        assert nodes[2].imagetool is None


def test_manager_workspace_mixed_pending_link_badge_uses_group_color(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset in (0, 100):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()
        manager.link_imagetools(0, 1, link_colors=False)

        fname = tmp_path / "mixed-hidden-memory-linked.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        assert wrappers[0].pending_workspace_memory_payload is not None
        assert wrappers[1].pending_workspace_memory_payload is not None
        link_key = wrappers[0].workspace_link_key
        assert link_key is not None
        assert wrappers[1].workspace_link_key == link_key

        manager.get_imagetool(0)
        assert wrappers[0].imagetool is not None
        assert wrappers[0].slicer_area._linking_proxy is None
        assert wrappers[1].pending_workspace_memory_payload is not None

        delegate = manager.tree_view._delegate
        delegate._link_icon_cache.clear()
        index = manager.tree_view._model.index(0, 0)
        option = delegate._option_for_index(manager.tree_view, index)
        canvas = QtGui.QPixmap(200, 32)
        canvas.fill(QtGui.QColor("white"))
        painter = QtGui.QPainter(canvas)
        try:
            delegate.paint(painter, option, index)
        finally:
            painter.end()

        link_color = manager.color_for_workspace_link_key(link_key)
        assert link_color.rgba() in delegate._link_icon_cache
        assert link_color != option.palette.color(QtGui.QPalette.ColorRole.Mid)


def test_manager_workspace_link_badge_colors_do_not_depend_on_materialization(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset in (0, 100, 200, 300):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()
        manager.link_imagetools(0, 1, link_colors=False)
        manager.link_imagetools(2, 3, link_colors=False)

        fname = tmp_path / "pending-link-badge-colors.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(4)]
        first_key = wrappers[0].workspace_link_key
        second_key = wrappers[2].workspace_link_key
        assert first_key is not None
        assert second_key is not None
        assert first_key != second_key
        first_color = manager.color_for_workspace_link_key(first_key)
        second_color = manager.color_for_workspace_link_key(second_key)
        color_cache = manager._workspace_link_color_indices
        assert first_color != second_color
        assert color_cache is not None

        manager.get_imagetool(2)
        manager.get_imagetool(3)

        assert wrappers[0].pending_workspace_memory_payload is not None
        assert wrappers[1].pending_workspace_memory_payload is not None
        second_proxy = wrappers[2].slicer_area._linking_proxy
        assert second_proxy is not None
        assert manager.color_for_workspace_link_key(first_key) == first_color
        assert manager.color_for_workspace_link_key(second_key) == second_color
        assert manager.color_for_linker(second_proxy) == second_color
        assert manager._workspace_link_color_indices is color_cache


def test_manager_workspace_link_badge_color_cache_reuses_and_invalidates(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset in (0, 100, 200, 300):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
        manager.link_imagetools(0, 1, link_colors=False)
        manager.link_imagetools(2, 3, link_colors=False)

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(4)]
        first_key = wrappers[0].workspace_link_key
        second_key = wrappers[2].workspace_link_key
        assert first_key is not None
        assert second_key is not None

        reconcile_calls = 0
        original_reconcile = manager._reconcile_workspace_link_color_cache

        def _count_reconcile() -> dict[str, int]:
            nonlocal reconcile_calls
            reconcile_calls += 1
            return original_reconcile()

        monkeypatch.setattr(
            manager,
            "_reconcile_workspace_link_color_cache",
            _count_reconcile,
        )
        manager._invalidate_workspace_link_color_cache()

        first_color = manager.color_for_workspace_link_key(first_key)
        second_color = manager.color_for_workspace_link_key(second_key)
        color_cache = manager._workspace_link_color_indices
        assert first_color != second_color
        assert reconcile_calls == 1
        assert color_cache is not None
        for _ in range(3):
            assert manager.color_for_workspace_link_key(first_key) == first_color
            assert manager.color_for_workspace_link_key(second_key) == second_color
        assert manager._workspace_link_color_indices is color_cache
        assert reconcile_calls == 1

        with monkeypatch.context() as patch:
            patch.setattr(
                manager,
                "color_for_linker",
                lambda _proxy: pytest.fail(
                    "managed badge painting should use its structural link key"
                ),
            )
            index = manager.tree_view._model.index(2, 0)
            option = manager.tree_view._delegate._option_for_index(
                manager.tree_view, index
            )
            canvas = QtGui.QPixmap(200, 32)
            canvas.fill(QtGui.QColor("white"))
            painter = QtGui.QPainter(canvas)
            try:
                manager.tree_view._delegate.paint(painter, option, index)
            finally:
                painter.end()
        assert manager._workspace_link_color_indices is color_cache
        assert reconcile_calls == 1

        manager._actions_controller.unlink_imagetool_nodes(wrappers[:2])
        assert manager._workspace_link_color_cache_dirty
        assert manager.color_for_workspace_link_key(second_key) == second_color
        assert reconcile_calls == 2

        manager.link_imagetools(0, 1, link_colors=False)
        first_key = wrappers[0].workspace_link_key
        assert first_key is not None
        assert manager._workspace_link_color_cache_dirty
        assert manager.color_for_workspace_link_key(
            first_key
        ) != manager.color_for_workspace_link_key(second_key)
        assert reconcile_calls == 3


def test_manager_workspace_link_badge_colors_survive_member_removal(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset in range(5):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
        manager.link_imagetools(0, 2, 4, link_colors=False)
        manager.link_imagetools(1, 3, link_colors=False)

        first_key = manager._tool_graph.root_wrappers[0].workspace_link_key
        second_key = manager._tool_graph.root_wrappers[1].workspace_link_key
        assert first_key is not None
        assert second_key is not None
        first_color = manager.color_for_workspace_link_key(first_key)
        second_color = manager.color_for_workspace_link_key(second_key)
        assert first_color != second_color

        manager.remove_imagetool(0)

        assert manager._tool_graph.root_wrappers[2].workspace_link_key == first_key
        assert manager._tool_graph.root_wrappers[4].workspace_link_key == first_key
        assert manager._workspace_link_color_cache_dirty
        assert manager.color_for_workspace_link_key(first_key) == first_color
        assert manager.color_for_workspace_link_key(second_key) == second_color
        assert not manager._workspace_link_color_cache_dirty


def test_manager_workspace_link_badge_palette_exhaustion_recovers_free_color() -> None:
    palette_size = len(manager_mainwindow._LINKER_COLORS)
    assert palette_size > 1
    link_keys = [f"group-{index}" for index in range(palette_size + 1)]
    nodes = {
        f"node-{index}": types.SimpleNamespace(workspace_link_key=link_key)
        for index, link_key in enumerate(link_keys)
    }
    manager = types.SimpleNamespace(
        _tool_graph=types.SimpleNamespace(nodes=nodes),
        _workspace_link_color_indices={},
        _workspace_link_color_cache_dirty=True,
    )

    initial_indices = (
        manager_mainwindow.ImageToolManager._reconcile_workspace_link_color_cache(
            manager
        )
    )

    assert len(set(initial_indices.values())) == palette_size
    assert initial_indices[link_keys[0]] == initial_indices[link_keys[-1]]

    nodes.pop("node-1")
    recovered_indices = (
        manager_mainwindow.ImageToolManager._reconcile_workspace_link_color_cache(
            manager
        )
    )

    assert len(set(recovered_indices.values())) == palette_size
    assert recovered_indices[link_keys[-1]] == initial_indices[link_keys[1]]
    assert recovered_indices[link_keys[0]] == initial_indices[link_keys[0]]
    for link_key in link_keys[2:-1]:
        assert recovered_indices[link_key] == initial_indices[link_key]


def test_manager_update_actions_for_pending_memory_link_state_does_not_materialize(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset in (0, 100):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()

        fname = tmp_path / "pending-actions.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail("action refresh should not materialize hidden memory payloads")

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        assert all(
            wrapper.pending_workspace_memory_payload is not None for wrapper in wrappers
        )

        select_tools(manager, [0, 1])
        manager._update_actions()

        assert manager.link_action.isEnabled()
        assert not manager.unlink_action.isEnabled()
        assert all(
            wrapper.pending_workspace_memory_payload is not None for wrapper in wrappers
        )

        manager.link_imagetools(0, 1, link_colors=False)
        manager._update_actions()

        assert not manager.link_action.isEnabled()
        assert manager.unlink_action.isEnabled()
        assert all(
            wrapper.pending_workspace_memory_payload is not None for wrapper in wrappers
        )


def test_manager_pending_memory_reload_unavailable_does_not_materialize(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root = itool(
            xr.DataArray(
                np.arange(25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
            ),
            manager=False,
            execute=False,
        )
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "pending-reload.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail("reload availability should not materialize hidden memory data")

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        select_tools(manager, [0])
        reload_candidates = manager._lineage_controller._selected_reload_candidates()
        assert reload_candidates is not None
        assert reload_candidates[2] is not None
        manager._update_actions()

        assert manager.reload_action.isVisible()
        assert manager.reload_action.isEnabled()
        assert wrapper.pending_workspace_memory_payload is not None


def test_manager_pending_memory_file_source_reload_available_without_materializing(
    qtbot,
    monkeypatch,
    tmp_path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "reload-source.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root = itool(
            test_data,
            manager=False,
            execute=False,
            file_path=file_path,
            load_func=(
                xr.load_dataarray,
                {"engine": "h5netcdf"},
                FileDataSelection(kind="dataarray"),
            ),
        )
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "pending-file-source-reload.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None
        assert wrapper.imagetool is None

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail("reload availability should not materialize hidden memory data")

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        select_tools(manager, [0])
        reload_candidates = manager._lineage_controller._selected_reload_candidates()
        assert reload_candidates == ([0], {}, None)
        manager._update_actions()

        assert manager.reload_action.isVisible()
        assert manager.reload_action.isEnabled()
        assert wrapper.pending_workspace_memory_payload is not None
        assert wrapper.imagetool is None


def test_manager_pending_memory_child_routes_reload_to_file_source_parent(
    qtbot,
    monkeypatch,
    tmp_path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "parent-source.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root = itool(
            test_data,
            manager=False,
            execute=False,
            file_path=file_path,
            load_func=(
                xr.load_dataarray,
                {"engine": "h5netcdf"},
                FileDataSelection(kind="dataarray"),
            ),
        )
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        child_data = test_data.qsel.mean("alpha")
        child = itool(child_data, manager=False, execute=False)
        assert isinstance(child, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child,
            0,
            show=False,
            source_spec=full_data(QSelAggregationOperation(dims=("alpha",))),
            source_state="stale",
        )
        child.hide()

        fname = tmp_path / "pending-file-source-child-reload.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        child_node = manager._child_node(child_uid)
        assert wrapper.pending_workspace_memory_payload is not None
        assert child_node.pending_workspace_memory_payload is not None

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail("reload routing should not materialize hidden memory data")

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        select_child_tool(manager, child_uid)
        assert manager._lineage_controller._selected_reload_candidates() == (
            [0],
            {0: [child_uid]},
            None,
        )
        manager._update_actions()

        assert manager.reload_action.isVisible()
        assert manager.reload_action.isEnabled()

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        monkeypatch.setattr(
            manager,
            "_prompt_replay_input_name",
            lambda _node: pytest.fail("file-origin child replay should not prompt"),
        )
        manager._update_info()
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        trigger_menu_action(menu, manager._metadata_copy_full_action)
        assert copied
        namespace = _exec_generated_code(copied[-1], {})
        xr.testing.assert_identical(
            namespace["derived"].rename(None),
            child_data.rename(None),
        )
        assert wrapper.pending_workspace_memory_payload is not None
        assert child_node.pending_workspace_memory_payload is not None


def test_manager_pending_memory_child_source_change_marks_stale_not_unavailable(
    qtbot,
    tmp_path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root = itool(test_data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        child_data = test_data.qsel.mean("alpha")
        child = itool(child_data, manager=False, execute=False)
        assert isinstance(child, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child,
            0,
            show=False,
            source_spec=full_data(QSelAggregationOperation(dims=("alpha",))),
        )
        child.hide()

        fname = tmp_path / "pending-child-source-stale.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        child_node = manager._child_node(child_uid)
        assert child_node.pending_workspace_memory_payload is not None
        assert child_node.source_state == "fresh"

        updated = test_data.copy(deep=True)
        updated.data = np.asarray(updated.data) * 2
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        qtbot.wait_until(lambda: child_node.source_state == "stale", timeout=5000)
        assert child_node.pending_workspace_memory_payload is not None
        assert child_node.imagetool is None


def test_manager_pending_memory_output_child_source_change_marks_stale(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=np.float64).reshape((3, 4)),
        dims=["x", "y"],
        coords={"x": np.arange(3), "y": np.arange(4)},
        name="parent",
    )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        tool_window = _WorkspaceSweepChildTool(data)
        child_tool_uid = add_source_childtool(manager, tool_window, 0, show=False)
        output_data = tool_window.output_imagetool_data("workspace-sweep.primary")
        assert output_data is not None
        output_tool = itool(output_data, manager=False, execute=False)
        assert isinstance(output_tool, erlab.interactive.imagetool.ImageTool)
        output_uid = manager.add_imagetool_child(
            output_tool,
            child_tool_uid,
            show=False,
            output_id="workspace-sweep.primary",
            source_auto_update=True,
            source_state="fresh",
        )
        output_tool.hide()

        fname = tmp_path / "pending-output-child-source-change.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        output_node = manager._child_node(output_uid)
        parent_tool = manager.get_childtool(child_tool_uid)
        assert parent_tool is not None
        assert output_node.pending_workspace_memory_payload is not None
        assert output_node.imagetool is None
        assert output_node.source_auto_update is True

        def _fail_materialize_pending_payload(_node) -> bool:
            if _node is output_node or _node.is_imagetool:
                pytest.fail("hidden output child source change should not materialize")
            return True

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        typing.cast("_WorkspaceSweepChildTool", parent_tool)._data = data + 10.0

        monkeypatch.setattr(
            manager._child_node(child_tool_uid),
            "current_source_data",
            lambda: pytest.fail("The output does not require the full tool input"),
        )
        parent_tool._notify_data_changed()
        manager._flush_idle_work(force=True)
        assert output_node.source_state == "stale"
        assert output_node.pending_workspace_memory_payload is not None
        assert output_node.imagetool is None


def test_manager_link_imagetools_keeps_hidden_memory_payload_pending(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset in (0, 100):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()

        fname = tmp_path / "pending-link.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail("linking should not materialize hidden memory payloads")

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        manager.link_imagetools(0, 1, link_colors=False)

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        assert wrappers[0].workspace_link_key == wrappers[1].workspace_link_key
        for wrapper in wrappers:
            assert wrapper.pending_workspace_memory_payload is not None
            assert wrapper.workspace_linked
            assert wrapper.workspace_link_colors is False
            assert wrapper.uid in manager._workspace_state.dirty_state
            assert wrapper.uid not in manager._workspace_state.dirty_data


def test_manager_unlink_selected_keeps_hidden_memory_payload_pending(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset in (0, 100):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()
        manager.link_imagetools(0, 1, link_colors=False)

        fname = tmp_path / "pending-unlink.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail("unlinking should not materialize hidden memory payloads")

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        select_tools(manager, [0, 1])
        manager.unlink_selected(deselect=False)

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        for wrapper in wrappers:
            assert wrapper.pending_workspace_memory_payload is not None
            assert not wrapper.workspace_linked
            assert wrapper.uid in manager._workspace_state.dirty_state
            assert wrapper.uid not in manager._workspace_state.dirty_data


def test_manager_unlink_selected_prunes_pending_link_singleton(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset in (0, 100):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=("x", "y"),
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()
        manager.link_imagetools(0, 1, link_colors=False)

        fname = tmp_path / "pending-unlink-singleton.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail("unlinking should not materialize hidden memory payloads")

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        select_tools(manager, [0])
        manager.unlink_selected(deselect=False)

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        for wrapper in wrappers:
            assert wrapper.pending_workspace_memory_payload is not None
            assert not wrapper.workspace_linked
            assert wrapper.workspace_link_key is None
            assert wrapper.uid in manager._workspace_state.dirty_state
            assert wrapper.uid not in manager._workspace_state.dirty_data


def test_manager_remove_pending_linked_root_prunes_partner_without_materializing(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset in (0, 100):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=("x", "y"),
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()
        manager.link_imagetools(0, 1, link_colors=False)

        fname = tmp_path / "pending-remove-linked-root.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail(
                "removing linked rows should not materialize hidden memory data"
            )

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        removed_uid = manager._tool_graph.root_wrappers[0].uid
        manager.remove_imagetool(0)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        survivor = next(iter(manager._tool_graph.root_wrappers.values()))
        assert removed_uid not in manager._tool_graph.nodes
        assert survivor.pending_workspace_memory_payload is not None
        assert not survivor.workspace_linked
        assert survivor.workspace_link_key is None
        assert survivor.uid in manager._workspace_state.dirty_state
        assert survivor.uid not in manager._workspace_state.dirty_data

        manager._workspace_controller.saving._save_workspace_document(fname)
        manifest = _current_workspace_manifest(fname)
        assert all("link_group" not in entry for entry in manifest["nodes"])


def test_manager_remove_pending_linked_child_prunes_partner_without_materializing(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=("x", "y"))
        root = itool(root_data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        child_uids: list[str] = []
        for offset in (100, 200):
            child_data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=("x", "y"),
            )
            child = itool(child_data, manager=False, execute=False)
            assert isinstance(child, erlab.interactive.imagetool.ImageTool)
            child_uids.append(manager.add_imagetool_child(child, 0, show=False))
            child.hide()
        manager.link_imagetools(*child_uids, link_colors=False)

        fname = tmp_path / "pending-remove-linked-child.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        removed_node = manager._child_node(child_uids[0])
        pending = removed_node.pending_workspace_memory_payload
        attrs = removed_node.pending_workspace_payload_attrs
        assert pending is not None
        assert attrs is not None
        cached_slicer = erlab.interactive.imagetool.slicer.ArraySlicer(
            root_data, removed_node
        )
        removed_node._pending_workspace_link_slicer_cache = (
            pending,
            str(attrs["itool_state"]),
            cached_slicer,
        )

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail(
                "removing linked children should not materialize hidden memory data"
            )

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        manager._remove_childtool(child_uids[0])
        survivor = manager._child_node(child_uids[1])
        assert child_uids[0] not in manager._tool_graph.nodes
        assert removed_node._pending_workspace_link_slicer_cache is None
        qtbot.wait_until(
            lambda: not erlab.interactive.utils.qt_is_valid(cached_slicer),
            timeout=5000,
        )
        assert survivor.pending_workspace_memory_payload is not None
        assert not survivor.workspace_linked
        assert survivor.workspace_link_key is None
        assert survivor.uid in manager._workspace_state.dirty_state
        assert survivor.uid not in manager._workspace_state.dirty_data

        manager._workspace_controller.saving._save_workspace_document(fname)
        manifest = _current_workspace_manifest(fname)
        assert all("link_group" not in entry for entry in manifest["nodes"])


def test_manager_materializing_pending_linked_partner_uses_pending_state(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        coords = {"x": np.linspace(-1.0, 1.0, 5), "y": np.linspace(0.0, 0.4, 5)}
        for offset in (0, 100):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
                coords=coords,
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()
        manager.link_imagetools(0, 1, link_colors=False)

        fname = tmp_path / "pending-linked-partner-materialize-state.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        assert all(
            wrapper.pending_workspace_memory_payload is not None for wrapper in wrappers
        )

        loaded = manager.get_imagetool(0).slicer_area
        loaded.set_index(0, 3)
        qtbot.wait_until(
            lambda: wrappers[1].uid in manager._workspace_state.dirty_state,
            timeout=5000,
        )
        assert wrappers[1].pending_workspace_memory_payload is not None

        materialized_partner = manager.get_imagetool(1).slicer_area

        assert wrappers[1].pending_workspace_memory_payload is None
        assert materialized_partner.array_slicer.get_index(0, 0) == 3


def test_pending_workspace_link_payload_helper_fallbacks(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class PendingNode(QtCore.QObject):
        uid = "pending"
        is_imagetool = True

        def __init__(self, parent: QtCore.QObject) -> None:
            super().__init__(parent)
            self.attrs: dict[str, typing.Any] | None = None
            self.pending_workspace_memory_payload: tuple[pathlib.Path, str] | None = (
                tmp_path / "source.itws",
                "0/imagetool",
            )
            self._pending_workspace_link_slicer_cache = None

        @property
        def pending_workspace_payload_attrs(self) -> dict[str, typing.Any] | None:
            return None if self.attrs is None else dict(self.attrs)

        def update_pending_workspace_payload_attrs(
            self, attrs: Mapping[str, typing.Any]
        ) -> None:
            self.attrs = dict(attrs)

        def _clear_pending_workspace_link_slicer_cache(self) -> None:
            cache = self._pending_workspace_link_slicer_cache
            self._pending_workspace_link_slicer_cache = None
            if cache is not None and erlab.interactive.utils.qt_is_valid(cache[2]):
                cache[2].deleteLater()

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        controller = manager._workspace_controller
        loader = controller.loading
        data = xr.DataArray(
            np.arange(36, dtype=np.float64).reshape((6, 6)),
            dims=["x", "y"],
            coords={"x": np.arange(6.0), "y": np.arange(6.0)},
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        source = root.slicer_area
        source.array_slicer.set_index(0, 0, 2, update=False)

        node = PendingNode(manager)
        assert not loader.pending._update_pending_workspace_manual_limits(
            node, {"x": [0.0, 1.0]}
        )
        assert not loader.pending._apply_pending_workspace_link_operation(
            source,
            node,
            "set_index",
            {"axis": 0, "value": 1},
            tuple(data.dims),
            True,
            False,
            None,
            False,
        )

        for raw_state in (b"\xff", "{bad-json"):
            node.attrs = {"itool_state": raw_state}
            assert not loader.pending._update_pending_workspace_manual_limits(
                node, {"x": [0.0, 1.0]}
            )
            assert not loader.pending._apply_pending_workspace_link_operation(
                source,
                node,
                "set_index",
                {"axis": 0, "value": 1},
                tuple(data.dims),
                True,
                False,
                None,
                False,
            )

        node.attrs = {"itool_state": json.dumps({})}
        node.pending_workspace_memory_payload = None
        assert not loader.pending._update_pending_workspace_manual_limits(
            node, {"x": [0.0, 1.0]}
        )
        assert not loader.pending._apply_pending_workspace_link_operation(
            source,
            node,
            "set_index",
            {"axis": 0, "value": 1},
            tuple(data.dims),
            True,
            False,
            None,
            False,
        )

        node.pending_workspace_memory_payload = (
            tmp_path / "source.itws",
            "0/imagetool",
        )

        def _raise_payload_read(*_args, **_kwargs):
            raise OSError("missing payload")

        monkeypatch.setattr(
            controller.loading,
            "_read_workspace_imagetool_payload_dataset",
            _raise_payload_read,
        )
        assert not loader.pending._update_pending_workspace_manual_limits(
            node, {"x": [0.0, 1.0]}
        )
        assert not loader.pending._apply_pending_workspace_link_operation(
            source,
            node,
            "set_index",
            {"axis": 0, "value": 1},
            tuple(data.dims),
            True,
            False,
            None,
            False,
        )

        def _metadata_dataset(*_args, **_kwargs):
            return xr.Dataset({_persistence_constants.ITOOL_DATA_NAME: data})

        monkeypatch.setattr(
            controller.loading,
            "_read_workspace_imagetool_payload_dataset",
            _metadata_dataset,
        )
        node.attrs = {"itool_state": json.dumps({})}
        assert loader.pending._update_pending_workspace_manual_limits(
            node, {"x": [0.0, 1.0], "missing": [2.0, 3.0]}
        )
        assert json.loads(node.attrs["itool_state"])["manual_limits"] == {
            "x": [0.0, 1.0]
        }

        target_slicer = erlab.interactive.imagetool.slicer.ArraySlicer(data, manager)
        try:
            node.attrs = {
                "itool_state": json.dumps(
                    {"slice": target_slicer.state, "current_cursor": 0}
                )
            }
            assert not loader.pending._apply_pending_workspace_link_operation(
                source,
                node,
                "unknown_operation",
                {},
                tuple(data.dims),
                True,
                False,
                None,
                False,
            )
            assert loader.pending._apply_pending_workspace_link_operation(
                source,
                node,
                "set_index",
                {"axis": 0, "value": 1},
                tuple(data.dims),
                True,
                False,
                None,
                False,
            )
            updated_state = json.loads(node.attrs["itool_state"])
            assert updated_state["slice"]["indices"][0][0] == 1

            cached_slicer = node._pending_workspace_link_slicer_cache[2]
            updated_state["slice"]["indices"][0][0] = 4
            updated_state["slice"]["values"][0][0] = 4.0
            resynced_state_json = json.dumps(updated_state)
            node.attrs = {"itool_state": resynced_state_json}
            assert not loader.pending._apply_pending_workspace_link_operation(
                source,
                node,
                "unknown_operation",
                {},
                tuple(data.dims),
                True,
                False,
                None,
                False,
            )
            cache = node._pending_workspace_link_slicer_cache
            assert cache == (
                node.pending_workspace_memory_payload,
                resynced_state_json,
                cached_slicer,
            )
            assert cached_slicer.get_index(0, 0) == 4

            node._clear_pending_workspace_link_slicer_cache()
            with monkeypatch.context() as patch:
                patch.setattr(
                    controller.loading,
                    "_read_workspace_imagetool_payload_dataset",
                    lambda *_args, **_kwargs: xr.Dataset({"other": data}),
                )
                assert not loader.pending._apply_pending_workspace_link_operation(
                    source,
                    node,
                    "set_index",
                    {"axis": 0, "value": 1},
                    tuple(data.dims),
                    True,
                    False,
                    None,
                    False,
                )
            assert node._pending_workspace_link_slicer_cache is None

            with monkeypatch.context() as patch:
                patch.setattr(
                    erlab.interactive.imagetool.viewer_linking.SlicerLinkProxy,
                    "convert_args",
                    lambda _self, *_args, **_kwargs: None,
                )
                assert not loader.pending._apply_pending_workspace_link_operation(
                    source,
                    node,
                    "set_index",
                    {"axis": 0, "value": 1},
                    tuple(data.dims),
                    True,
                    False,
                    None,
                    False,
                )

            node._clear_pending_workspace_link_slicer_cache()
            with monkeypatch.context() as patch:
                patch.setattr(
                    loader.pending,
                    "_update_pending_link_state_for_operation",
                    lambda *_args, **_kwargs: True,
                )
                assert not loader.pending._apply_pending_workspace_link_operation(
                    source,
                    node,
                    "set_index",
                    {"axis": 0, "value": 1},
                    tuple(data.dims),
                    True,
                    False,
                    None,
                    False,
                )
        finally:
            node._clear_pending_workspace_link_slicer_cache()
            target_slicer.deleteLater()


def test_manager_pending_linked_partner_respects_link_color_setting(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        coords = {"x": np.linspace(-1.0, 1.0, 5), "y": np.linspace(0.0, 0.4, 5)}
        for offset in (0, 100):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
                coords=coords,
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()
        manager.link_imagetools(0, 1, link_colors=False)

        fname = tmp_path / "pending-linked-partner-color-state.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        original_partner_state = json.loads(
            _current_workspace_payload_attrs(fname, "1")["itool_state"]
        )
        new_cmap = (
            "viridis"
            if original_partner_state["color"]["cmap"] != "viridis"
            else "magma"
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        assert all(
            wrapper.pending_workspace_memory_payload is not None for wrapper in wrappers
        )
        materialized_calls = 0
        pending_payloads = manager._workspace_controller.loading.pending
        original_materialize = pending_payloads._materialize_pending_workspace_payload

        def _count_materialize(node):
            nonlocal materialized_calls
            materialized_calls += 1
            return original_materialize(node)

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _count_materialize,
        )

        loaded = manager.get_imagetool(0).slicer_area
        loaded.set_index(0, 3)
        loaded.set_colormap(cmap=new_cmap)
        qtbot.wait_until(
            lambda: wrappers[1].uid in manager._workspace_state.dirty_state,
            timeout=5000,
        )

        assert materialized_calls == 1
        assert wrappers[1].pending_workspace_memory_payload is not None
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert materialized_calls == 1
        assert wrappers[1].pending_workspace_memory_payload is not None

        saved_partner_state = json.loads(
            _current_workspace_payload_attrs(fname, "1")["itool_state"]
        )
        assert saved_partner_state["slice"]["indices"][0][0] == 3
        assert saved_partner_state["color"] == original_partner_state["color"]


def test_wrapper_pending_workspace_branch_helpers(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    monkeypatch.setattr(imagetool_load_source, "_LOCAL_CALLABLE_LOADERS", {})
    for loader in (xr.load_dataarray, xr.load_dataset, xr.load_datatree):
        _register_local_callable_loader(loader)
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(9, dtype=float).reshape(3, 3), dims=("x", "y"))
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        wrapper = manager._tool_graph.root_wrappers[0]

        assert wrapper.pending_workspace_payload_attrs is None
        wrapper.update_pending_workspace_payload_attrs({"itool_state": "{}"})
        assert wrapper.pending_workspace_payload_attrs is None
        assert wrapper.pending_workspace_preview_image() is None

        wrapper.set_pending_workspace_memory_payload(
            tmp_path / "source.itws", "0/imagetool"
        )
        assert wrapper._metadata_data() is None
        fields = {field.label: field.value for field in wrapper.metadata_fields}
        assert "Size" not in fields
        assert fields["Added"] == wrapper.added_time_display
        assert wrapper._pending_workspace_load_source_details() is None

        for raw_state in (b"\xff", "{not-json", json.dumps({"file_path": 1})):
            wrapper.update_pending_workspace_payload_attrs({"itool_state": raw_state})
            assert wrapper._pending_workspace_load_source_details() is None

        dataarray_selection = FileDataSelection(kind="dataarray")
        serialized_selection = dataarray_selection.model_dump(mode="json")
        assert wrapper._load_func_from_serialized_state("bad") is None
        assert wrapper._load_func_from_serialized_state(["bad", {}, None]) is None
        assert (
            wrapper._load_func_from_serialized_state(
                ["attacker.module:missing", {}, serialized_selection]
            )
            is None
        )
        assert (
            wrapper._load_func_from_serialized_state(
                ["attacker.module:callable", {}, serialized_selection]
            )
            is None
        )
        assert wrapper._load_func_from_serialized_state(
            ["xarray:load_dataarray", {}, serialized_selection]
        ) == (xr.load_dataarray, {}, dataarray_selection)
        assert wrapper._load_func_from_serialized_state(
            ["xarray:load_dataset", {}, serialized_selection]
        ) == (xr.load_dataset, {}, dataarray_selection)
        assert wrapper._load_func_from_serialized_state(
            ["xarray:load_datatree", {}, serialized_selection]
        ) == (xr.load_datatree, {}, dataarray_selection)
        assert wrapper._load_func_from_serialized_state(
            ["da30", {}, serialized_selection]
        ) == ("da30", {}, dataarray_selection)
        assert wrapper._load_func_from_serialized_state(["da30", {}, 0]) == (
            "da30",
            {},
            FileDataSelection(kind="parsed_index", value=0),
        )

        original_tool = wrapper._imagetool
        wrapper._imagetool = None
        try:
            with monkeypatch.context() as patch:
                patch.setattr(
                    wrapper,
                    "_load_source_details",
                    lambda: types.SimpleNamespace(load_code="data = 1"),
                )
                assert wrapper.load_source_code() == "data = 1"
                assert wrapper.load_source_code(assign="renamed") == "renamed = 1"
                with pytest.raises(ValueError, match="valid Python identifier"):
                    wrapper.load_source_code(assign="bad name")
                patch.setattr(
                    wrapper,
                    "_load_source_details",
                    lambda: types.SimpleNamespace(load_code="data ="),
                )
                assert wrapper.load_source_code(assign="renamed") is None
        finally:
            wrapper._imagetool = original_tool

        monkeypatch.setattr(
            wrapper, "materialize_pending_workspace_payload", lambda: False
        )
        with pytest.raises(ValueError, match="saved data"):
            wrapper.current_source_data()
        wrapper.show()

        manager._workspace_state.loading_depth = 1
        try:
            wrapper._handle_source_data_replaced(data)
        finally:
            manager._workspace_state.loading_depth = 0
        assert wrapper.pending_workspace_memory_payload is not None

        assert wrapper.load_source_code() is None
        assert wrapper.persistence_data_backing() == ("memory", ())
        wrapper._handle_source_data_replaced(data)
        assert wrapper.pending_workspace_memory_payload is None

        empty_node = manager_wrapper._ManagedWindowNode(
            manager,
            "empty-node",
            None,
            None,
            window_kind="imagetool",
            created_time="2026-01-02T03:04:05+00:00",
        )
        try:
            assert empty_node.info_text == ""
            assert empty_node.persistence_data_backing() == (None, ())
        finally:
            empty_node.deleteLater()


def test_pending_workspace_actions_and_color_branches(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for offset in (0, 100):
            data = xr.DataArray(
                np.arange(offset, offset + 16, dtype=float).reshape(4, 4),
                dims=("x", "y"),
            )
            tool = itool(data, manager=False, execute=False)
            assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(tool, show=False)

        manager.link_imagetools(0, 1, link_colors=True)
        link_key = manager._tool_graph.root_wrappers[0].workspace_link_key
        assert link_key is not None
        linked_color = manager.color_for_linker(manager._link_registry.linkers[0])
        assert manager.color_for_workspace_link_key(link_key) == linked_color
        assert (
            manager.color_for_workspace_link_key("unknown-link-key").getRgb()[:3]
            == (manager_mainwindow._LINKER_COLORS[0])
        )

        select_tools(manager, [0, 1])
        manager._unlink_selected_from_action()
        assert not manager._tool_graph.root_wrappers[0].workspace_linked
        assert not manager._tool_graph.root_wrappers[1].workspace_linked

        fake_node = types.SimpleNamespace(is_imagetool=False)
        with monkeypatch.context() as patch:
            patch.setattr(manager, "_node_for_target", lambda _target: fake_node)
            patch.setattr(manager, "_selected_imagetool_targets", lambda: ("bad",))
            patch.setattr(manager, "_child_node", lambda _uid: fake_node)
            with pytest.raises(KeyError, match="not an ImageTool"):
                manager.link_imagetools("bad", "also_bad")
            with pytest.raises(KeyError, match="not an ImageTool"):
                manager.unlink_selected(deselect=False)
            with pytest.raises(KeyError, match="not an ImageTool"):
                manager.promote_child_imagetool("bad")
            with pytest.raises(KeyError, match="not an ImageTool"):
                manager.get_imagetool("bad")

        fake_pending_node = types.SimpleNamespace(
            is_imagetool=True,
            materialize_pending_workspace_payload=lambda: False,
        )
        with monkeypatch.context() as patch:
            patch.setattr(manager, "_child_node", lambda _uid: fake_pending_node)
            with pytest.raises(RuntimeError, match="saved data"):
                manager.promote_child_imagetool("pending")
            patch.setattr(
                manager, "_node_for_target", lambda _target: fake_pending_node
            )
            with pytest.raises(ValueError, match="saved data"):
                manager.get_imagetool("pending")


def test_pending_workspace_reload_reason_branches(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        controller = manager._lineage_controller
        monkeypatch.setattr(
            manager_lineage,
            "can_reload_without_trust",
            lambda _spec, *, extension_status_resolver: False,
        )
        monkeypatch.setattr(
            manager_lineage, "has_file_load_source", lambda _spec: False
        )
        file_spec = types.SimpleNamespace(kind="file")
        monkeypatch.setattr(
            controller,
            "_file_load_source_unavailable_reason",
            lambda _spec, _label: "missing file",
        )
        assert (
            controller._pending_imagetool_reload_unavailable_reason(
                types.SimpleNamespace(
                    uid="pending",
                    provenance_spec=file_spec,
                    _load_source_details=lambda: None,
                )
            )
            == "missing file"
        )

        script_spec = types.SimpleNamespace(kind="script", replay_inputs=())
        monkeypatch.setattr(
            manager_lineage,
            "_script_replay_validation",
            lambda _spec, **_kwargs: types.SimpleNamespace(
                permissive_replayable=False,
            ),
        )
        replay_reason = controller._pending_imagetool_reload_unavailable_reason(
            types.SimpleNamespace(
                uid="pending",
                provenance_spec=script_spec,
                _load_source_details=lambda: None,
            )
        )
        assert replay_reason == "The recorded script steps cannot be reloaded."

        monkeypatch.setattr(
            manager_lineage,
            "_script_replay_validation",
            lambda _spec, **_kwargs: types.SimpleNamespace(
                permissive_replayable=True,
            ),
        )
        assert (
            controller._pending_imagetool_reload_unavailable_reason(
                types.SimpleNamespace(
                    provenance_spec=script_spec,
                    uid="pending",
                    _load_source_details=lambda: None,
                )
            )
            is None
        )

        missing_path = tmp_path / "missing.h5"
        missing_reason = controller._pending_imagetool_reload_unavailable_reason(
            types.SimpleNamespace(
                uid="pending",
                provenance_spec=None,
                _load_source_details=lambda: types.SimpleNamespace(
                    path=missing_path,
                    load_code=None,
                ),
            )
        )
        assert missing_reason is not None

        existing_path = tmp_path / "scan.h5"
        existing_path.write_bytes(b"")
        assert (
            controller._pending_imagetool_reload_unavailable_reason(
                types.SimpleNamespace(
                    uid="pending",
                    provenance_spec=None,
                    _load_source_details=lambda: types.SimpleNamespace(
                        path=existing_path,
                        load_code="data = load()",
                    ),
                )
            )
            is None
        )
        missing_loader_reason = controller._pending_imagetool_reload_unavailable_reason(
            types.SimpleNamespace(
                uid="pending",
                provenance_spec=None,
                _load_source_details=lambda: types.SimpleNamespace(
                    path=existing_path,
                    load_code=None,
                ),
            )
        )
        assert missing_loader_reason is not None
        assert missing_loader_reason != missing_reason


def test_pending_workspace_provenance_edit_materialization_failures(
    manager_context, monkeypatch, tmp_path
) -> None:
    from erlab._provenance._operations import NormalizeOperation

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        index = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        uid = manager.add_imagetool_child(
            itool(scan, manager=False, execute=False),
            index,
            source_spec=full_data(),
            show=False,
        )
        manager.get_imagetool(uid).hide()
        path = tmp_path / "pending.itws"
        workspace = manager._workspace_controller
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(uid)
        pending = node.pending_workspace_memory_payload
        assert pending is not None
        monkeypatch.setattr(
            node, "materialize_pending_workspace_payload", lambda: False
        )
        editor = manager._provenance_edit_controller
        operation = NormalizeOperation(dims=("x",), mode="min")
        with pytest.raises(RuntimeError, match="saved data"):
            editor._edit_active_filter(
                node, operation, imagetool_dialogs.DataFilterDialog
            )
        with pytest.raises(RuntimeError, match="workspace"):
            editor._validate_and_replace(node, "source", full_data(operation))
        assert node.pending_workspace_memory_payload is pending
        assert node.imagetool is None
        assert node.source_spec == full_data()


def test_manager_workspace_data_backing_snapshot_includes_pending_memory(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "pending-backing-snapshot.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail(
                "backing snapshot should not materialize hidden memory payloads"
            )

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )

        assert manager._workspace_controller.loading._workspace_data_backing_snapshot()[
            wrapper.uid
        ] == ("memory", ())
        assert wrapper.pending_workspace_memory_payload is not None


def test_manager_workspace_file_backed_data_can_load_into_memory(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source_file = tmp_path / "source.itws"
    source = xr.DataArray(
        np.arange(25, dtype=np.float64).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    workspace_arrays._write_workspace_dataset_group_to_file(
        source_file,
        "0/imagetool",
        source.to_dataset(name=_persistence_constants.ITOOL_DATA_NAME),
    )
    with h5py.File(source_file, "a") as h5_file:
        h5_file.attrs.update(_transaction_test_root_attrs())

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        file_backed = _open_external_file_backed_hdf5_imagetool_data(source_file)
        root = itool(file_backed, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        slicer_area = manager.get_imagetool(0).slicer_area
        assert slicer_area.data_file_backed
        assert slicer_area.data_loadable
        slicer_area._compute_chunked()

        assert_numpy_backed(slicer_area._data)
        assert not slicer_area.data_file_backed


def test_manager_workspace_load_keeps_hidden_memory_payload_pending(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(512 * 512, dtype=np.float64).reshape((512, 512)),
            dims=["x", "y"],
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "load-hidden-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        def _fail_h5py_payload_read(*_args, **_kwargs):
            pytest.fail("hidden memory payload should not use fake h5py data")

        monkeypatch.setattr(
            workspace_arrays,
            "_read_workspace_dataset_group_h5py",
            _fail_h5py_payload_read,
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload == (
            fname.resolve(),
            _current_workspace_payload_path(fname).lstrip("/"),
        )
        assert wrapper.imagetool is None
        index = manager.tree_view._model.index(0, 0)
        option = manager.tree_view._delegate._option_for_index(manager.tree_view, index)
        _, dask_rect, _, _ = manager.tree_view._delegate._compute_icons_info(
            option, wrapper
        )
        assert dask_rect is None


@pytest.mark.parametrize("accept", ["python", "dialog", "standalone"])
def test_hidden_filtered_workspace_input_keeps_both_revisions(
    tmp_path, manager_context, monkeypatch, accept
):
    values = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        coords={"x": [0, 1, 2], "y": [0, 1, 2, 3]},
        name="scan",
    )
    with manager_context() as manager:
        tool = itool(values, manager=False, execute=False)
        operation = BoxcarFilterOperation(size={"y": 3})
        if accept == "standalone":
            tool.slicer_area.apply_filter_operation(operation)
        with monkeypatch.context() as patch:
            patch.setattr(
                imagetool_viewer,
                "compose_full_provenance",
                lambda *_: pytest.fail("Projected an accepted filter into a script"),
            )
            manager.add_imagetool(tool, show=False)
            if accept == "python":
                tool.slicer_area.apply_filter_operation(operation)
            elif accept == "dialog":
                tool.slicer_area._accept_display_filter(operation)
        tool.hide()
        expected_display = tool.slicer_area.displayed_data
        assert not expected_display.identical(values)
        path = tmp_path / "filtered.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(0)
        assert node.imagetool is None
        assert node.uid in manager._operations.graph
        assert node.derivation_display_rows
        monkeypatch.setattr(
            manager._details_panel, "_checkpoint_name", lambda *_: "raw_scan"
        )
        code = copy_full_code_for_uid(monkeypatch, manager, node.uid)
        replay = _exec_generated_code(code, {"raw_scan": values})
        xr.testing.assert_identical(
            replay[manager._operations.output_name(node.uid)], expected_display
        )
        manager._refresh_dependency_dependents(node.uid)
        assert node.imagetool is None
        graph = manager._operations.graph
        source_id = graph.source_revision(node.uid)
        displayed_id = graph.current_revision(node.uid)
        assert displayed_id != source_id
        assert node.current_revision_id == source_id
        xr.testing.assert_identical(graph.data(source_id), values)
        xr.testing.assert_identical(graph.data(displayed_id), expected_display)

        # Interpolation checks the target without materializing its window.
        assert node.recorded_display_filter.operation == operation
        checked = []
        check = controller.loading.pending._pending_coordinate_check(checked.append)
        assert check(node) is None
        (target,) = checked
        xr.testing.assert_identical(target, expected_display)
        assert node.imagetool is None

        # The graph restores both roles without opening the scan.
        with monkeypatch.context() as patch:
            patch.setattr(
                _RevisionCheckpointSource,
                "read_data",
                lambda _: pytest.fail("Read a checkpoint while saving or reopening"),
            )
            for target in (path, tmp_path / "copy.itws"):
                controller.saving._save_workspace_document(target)
                manifest = _current_workspace_manifest(target)
                assert "current_revision_id" not in manifest["nodes"][0]
                entry = manifest["operation_graph"]["entries"][node.uid]
                assert entry["source"] == source_id
                assert entry["displayed"] == displayed_id
                state = json.loads(
                    _current_workspace_payload_attrs(target)["itool_state"]
                )
                assert (
                    not {"filter_operation", "filter_input_dims", "filter_execution"}
                    & state.keys()
                )
                assert controller.loading._load_workspace_file(
                    target, replace=True, associate=True, mark_dirty=False, select=False
                )
                node = manager._node_for_target(0)
                assert node.imagetool is None
                assert node.current_revision_id == source_id
                assert set(node.active_revision_ids()) == {source_id, displayed_id}

        xr.testing.assert_identical(node.data_for_role("source"), values)
        xr.testing.assert_identical(node.data_for_role("displayed"), expected_display)
        assert node.imagetool is None
        xr.testing.assert_identical(
            manager.get_imagetool(0).slicer_area.displayed_data, expected_display
        )


def test_legacy_hidden_source_defers_read_until_first_revision_save(
    manager_context, tmp_path, monkeypatch
):
    values = xr.DataArray(
        np.arange(3.0).reshape(3, 1),
        dims=("x", "y"),
        coords={"x": [0, 1, 2], "y": [0]},
        name="scan",
    )
    path = tmp_path / "legacy.itws"
    group = "0/imagetool"
    payload = values.T.to_dataset(name=_persistence_constants.ITOOL_DATA_NAME)
    assert workspace_arrays._write_workspace_dataset_group_h5py(path, group, payload)
    state = {
        "slice": {"dims": list(values.dims)},
        "filter_operation": BoxcarFilterOperation(size={"x": 3}).model_dump(
            mode="json"
        ),
    }
    with manager_context() as manager:
        node = manager_wrapper._ImageToolWrapper(
            manager, 0, "legacy", None, name=values.name, source_input_ndim=1
        )
        node.set_pending_workspace_memory_payload(
            path, group, payload_attrs={"itool_state": json.dumps(state)}
        )
        with monkeypatch.context() as patch:
            patch.setattr(
                workspace_arrays,
                "open_workspace_dataset",
                lambda *_args, **_kwargs: pytest.fail("Read during capture"),
            )
            revision = workspace_revisions.capture_legacy_source(node)
        assert node.imagetool is None
        node.clear_pending_workspace_payload()
        store = manager._provenance_revisions
        (write,) = workspace_revisions.revision_object_writes(
            store, store.reachable((revision,))
        )
        assert write.dataset is not None
        assert write.dataset[_persistence_constants.ITOOL_DATA_NAME].chunks is not None
        saved = tmp_path / "saved.itws"
        assert workspace_arrays._write_workspace_dataset_group_h5py(
            saved, write.object_id, write.dataset.compute()
        )
        actual = workspace_revisions._read_revision_checkpoint(
            str(saved), write.object_id
        )
        xr.testing.assert_identical(
            actual, values.assign_attrs(_erlab_promoted_from_1d_source=True)
        )


def test_pending_workspace_data_roles_match_materialized_filtered_nonuniform_data(
    qtbot, tmp_path
) -> None:
    data = xr.DataArray(
        np.arange(4 * 5 * 3, dtype=np.float64).reshape((4, 5, 3)),
        dims=("alpha", "eV", "sample_temp"),
        coords={
            "alpha": np.linspace(-2.0, 2.0, 4),
            "eV": np.linspace(-0.5, 0.5, 5),
            "sample_temp": np.array([249.4, 251.2, 253.8]),
        },
        name="pending_nonuniform_order",
    )
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    operation = BoxcarFilterOperation(size={"sample_temp": 3})
    tool.slicer_area.apply_filter_operation(operation)
    saved = tool.to_dataset()
    state = json.loads(saved.attrs["itool_state"])
    assert tuple(state["slice"]["dims"]) == (
        "alpha",
        "eV",
        "sample_temp_idx",
    )

    stored = xr.Dataset(
        {
            _persistence_constants.ITOOL_DATA_NAME: saved[
                _persistence_constants.ITOOL_DATA_NAME
            ].transpose("sample_temp", "eV", "alpha")
        },
        attrs=dict(saved.attrs),
    )
    fname = tmp_path / "pending-nonuniform-saved-dim-order.itws"
    assert workspace_arrays._write_workspace_dataset_group_h5py(
        fname, "0/imagetool", stored
    )
    node = types.SimpleNamespace(
        pending_workspace_memory_payload=(fname, "0/imagetool"),
        pending_workspace_payload_attrs=None,
        name=data.name,
        added_time_display="Today",
        _finalize_script_input_data=lambda data: data.copy(deep=False),
    )
    loader = workspace_loading._WorkspaceLoader(
        typing.cast("ImageToolManager", None),
        typing.cast("workspace_controller._WorkspaceController", None),
    )
    reference_datasets = {}
    try:
        pending_source = loader.pending._pending_workspace_lazy_source_data(
            node,
            data_role="source",
            reference_datasets=reference_datasets,
        )
        pending_displayed = loader.pending._pending_workspace_lazy_source_data(
            node,
            data_role="displayed",
            reference_datasets=reference_datasets,
        )
        assert pending_source.dims == data.dims
        assert pending_displayed.dims == pending_source.dims
        assert all(not str(dim).endswith("_idx") for dim in pending_source.dims)
        assert pending_source.chunks is not None
        pending_source = pending_source.compute()
        pending_displayed = pending_displayed.compute()
        info, size = loader.pending._pending_workspace_imagetool_info(node)
        assert info is not None
        assert size is not None
        assert size.startswith(erlab.utils.formatting.format_nbytes(data.nbytes))
        assert "sample_temp_idx" not in info
    finally:
        loader._close_workspace_reference_datasets(reference_datasets)
    assert node.pending_workspace_memory_payload == (fname, "0/imagetool")

    loader_cls = workspace_loading._WorkspaceLoader
    loaded_ds = loader_cls._read_workspace_imagetool_payload_dataset(
        fname, "0/imagetool", load_data=True
    )
    restored = erlab.interactive.imagetool.ImageTool.from_dataset(loaded_ds)
    qtbot.addWidget(restored)
    try:
        materialized_source, _state = restored.slicer_area.persistence_data_and_state()
        xr.testing.assert_identical(pending_source, materialized_source)
        xr.testing.assert_identical(
            pending_displayed, restored.slicer_area.displayed_data
        )
        xr.testing.assert_identical(
            restored.slicer_area.displayed_data,
            operation.apply(materialized_source),
        )
    finally:
        loaded_ds.close()


def test_pending_workspace_1d_roles_match_materialized_provenance_input(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(5, dtype=float),
        dims=("x",),
        coords={"x": np.arange(5, dtype=float)},
        name="watched_1d",
    )
    parent_spec = script(
        start_label="Start from watched variable 'watched_1d'",
        seed_code="derived = watched_1d",
    )
    source_spec = selection(SortCoordOrderOperation(), SqueezeOperation())

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = itool(data, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(
            tool,
            show=False,
            source_input_ndim=1,
            provenance_spec=parent_spec,
        )
        tool.hide()
        wrapper = manager._tool_graph.root_wrappers[0]
        materialized = {
            role: wrapper.data_for_role(role).copy(deep=True)
            for role in ("source", "displayed")
        }

        fname = tmp_path / "pending-1d-role-parity.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None
        loader = manager._workspace_controller.loading
        pending = {
            role: loader._workspace_tool_reference_source_data(
                0,
                data_role=role,
                owner_node=wrapper,
            ).compute()
            for role in ("source", "displayed")
        }
        for role in ("source", "displayed"):
            xr.testing.assert_identical(pending[role], materialized[role])
            composed = compose_display_provenance(
                parent_spec,
                source_spec,
                parent_data=pending[role],
            )
            assert composed is not None
            assert composed.display_code() is None
        manager.get_imagetool(0)
        for role in ("source", "displayed"):
            xr.testing.assert_identical(wrapper.data_for_role(role), pending[role])


@pytest.mark.parametrize("promoted", [False, True])
def test_detached_pending_workspace_marks_only_promoted_1d_data(
    promoted,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="source")
    if promoted:
        data = data.expand_dims("stack_dim", axis=-1)
    opened = xr.Dataset({_persistence_constants.ITOOL_DATA_NAME: data})

    with manager_context() as manager:
        pending = manager._workspace_controller.loading.pending
        for data_role in ("source", "displayed"):
            restored = pending._workspace_imagetool_source_data_from_payload(
                opened,
                attrs={},
                data_role=data_role,
                name="restored",
                source_input_ndim=1,
            )

            expected = data.rename("restored")
            if promoted:
                expected = expected.assign_attrs(_erlab_promoted_from_1d_source=True)
            xr.testing.assert_identical(restored, expected)


def test_pending_workspace_filter_validation(monkeypatch) -> None:
    pending_cls = workspace_pending._PendingWorkspacePayloads
    data = xr.DataArray(
        np.arange(6, dtype=np.float64).reshape((2, 3)),
        dims=("x", "y"),
    )

    assert pending_cls._apply_pending_workspace_filter(data, None) is data
    with pytest.raises(TypeError, match="Invalid pending filter operation"):
        pending_cls._apply_pending_workspace_filter(data, object())

    class _FakeOperation:
        def __init__(self, result: xr.DataArray) -> None:
            self._result = result

        def apply(self, _data: xr.DataArray) -> xr.DataArray:
            assert _data is data
            return self._result

    def _set_filter_result(result: xr.DataArray) -> None:
        monkeypatch.setattr(
            workspace_pending,
            "parse_tool_provenance_operation",
            lambda _payload: _FakeOperation(result),
        )

    _set_filter_result(data.mean("x"))
    with pytest.raises(ValueError, match="changed data dimensions"):
        pending_cls._apply_pending_workspace_filter(data, {})

    _set_filter_result(
        xr.DataArray(
            np.arange(8, dtype=np.float64).reshape((2, 4)),
            dims=("x", "y"),
        )
    )
    with pytest.raises(ValueError, match="changed data shape"):
        pending_cls._apply_pending_workspace_filter(data, {})

    _set_filter_result(data.transpose("y", "x"))
    filtered = pending_cls._apply_pending_workspace_filter(data, {})
    xr.testing.assert_identical(filtered, data)


def test_manager_workspace_open_coalesces_pending_memory_wait_dialogs(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(5)},
            name="saved",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "pending-wait-dialogs.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        messages: list[str] = []

        @contextlib.contextmanager
        def _record_wait_dialog(_parent, message):
            messages.append(message)
            yield types.SimpleNamespace(
                set_message=lambda updated: messages.append(updated)
            )

        monkeypatch.setattr(erlab.interactive.utils, "wait_dialog", _record_wait_dialog)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        wrapper = manager._tool_graph.root_wrappers[0]

        assert wrapper.pending_workspace_memory_payload is not None
        assert messages.count("Loading workspace...") == 1
        assert "Loading ImageTool data..." not in messages

        messages.clear()
        loader = manager._workspace_controller.loading
        assert loader.pending._materialize_pending_workspace_payload(wrapper)

        assert messages == ["Loading ImageTool data..."]


def test_hidden_workspace_toolwindows_restore_pending_until_shown(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=("x", "y"),
            name="source",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root_uid = manager._tool_graph.root_wrappers[0].uid
        root.hide()

        child = _AddedTimeChildTool(data.rename("child"))
        child._tool_display_name = "Hidden child"
        child_uid = add_source_childtool(manager, child, 0, show=False)
        child.hide()

        figure = _WorkspaceManagerReferenceFigureTool(
            data.rename("figure"),
            reference_uid=root_uid,
        )
        figure._tool_display_name = "Hidden figure"
        figure_uid = manager.add_figuretool(figure, show=False)
        figure.hide()

        fname = tmp_path / "hidden-toolwindows-pending.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        original_from_dataset = erlab.interactive.utils.ToolWindow.from_dataset.__func__
        constructed: list[str] = []

        def _record_from_dataset(cls, ds, *args, **kwargs):
            constructed.append(str(ds.attrs.get("tool_display_name", "")))
            return original_from_dataset(cls, ds, *args, **kwargs)

        monkeypatch.setattr(
            erlab.interactive.utils.ToolWindow,
            "from_dataset",
            classmethod(_record_from_dataset),
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        assert constructed == []
        root_node = manager._tool_graph.root_wrappers[0]
        child_node = manager._child_node(child_uid)
        figure_node = manager._child_node(figure_uid)

        assert root_node.pending_workspace_memory_payload is not None
        assert child_node.pending_workspace_tool_payload is not None
        assert child_node.tool_window is None
        assert child_node.type_badge_text == _AddedTimeChildTool.tool_name
        assert figure_node.pending_workspace_tool_payload is not None
        assert figure_node.tool_window is None
        assert figure_uid in manager._figure_uids()

        child_node._set_source_auto_update(True)
        child_node._set_source_state("stale")
        child_node.show()

        assert constructed == ["Hidden child"]
        assert child_node.pending_workspace_tool_payload is None
        assert child_node.tool_window is not None
        assert child_node.type_badge_text == _AddedTimeChildTool.tool_name
        assert child_node.tool_window.source_auto_update
        assert child_node.tool_window.source_state == "stale"
        assert root_node.pending_workspace_memory_payload is not None


def test_pending_workspace_toolwindow_restores_named_input_dependencies(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(4.0), dims="x", coords={"x": np.arange(4)}, name="data"
    )
    weights = xr.DataArray(
        np.arange(4.0) + 1.0,
        dims="x",
        coords={"x": np.arange(4)},
        name="weights",
    )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in (data, weights):
            root = itool(value, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()

        child = _AddedTimeChildTool(data)
        child.set_script_inputs(
            (
                ScriptInput(name="data", data_role="source"),
                ScriptInput(name="weights", data_role="source"),
            ),
            primary_input="data",
        )
        child.update_inputs({"data": data, "weights": weights})
        child_uid = manager.add_childtool(
            child,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )
        child.hide()

        workspace = tmp_path / "pending-named-input-tool.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )

        child_node = manager._child_node(child_uid)
        assert child_node.tool_window is None
        assert tuple(item.name for item in child_node.tool_script_inputs) == (
            "data",
            "weights",
        )
        assert {
            ref.name for ref in manager._operations.graph.declared_inputs(child_uid)
        } == {
            "data",
            "weights",
        }

        updated_weights = (weights * 3.0).rename("weights")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(1, updated_weights)
        qtbot.wait_until(lambda: child_node.source_state == "stale", timeout=5000)
        assert child_node.tool_window is None

        child_node.show()
        restored = child_node.tool_window
        assert isinstance(restored, _AddedTimeChildTool)
        assert restored.source_state == "stale"
        assert restored.primary_input == "data"

        assert manager._lineage_controller._refresh_tool_inputs(
            child_uid,
            allow_recorded=False,
        )
        assert restored.source_state == "fresh"
        xr.testing.assert_identical(restored.tool_data, data)
        xr.testing.assert_identical(restored._last_inputs["weights"], updated_weights)

        assert manager._workspace_controller.loading._load_workspace_file(
            workspace,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        child_node = manager._child_node(child_uid)
        assert child_node.tool_window is None
        manager.remove_imagetool(1)
        qtbot.wait_until(lambda: child_node.source_state == "unavailable", timeout=5000)
        assert child_node.tool_window is None

        child_node.show()
        restored = child_node.tool_window
        assert isinstance(restored, _AddedTimeChildTool)
        assert restored.source_state == "unavailable"


def test_pending_toolwindow_reference_availability_rejects_unsupported_kind(
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",), name="source")

    with manager_context() as manager:
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root_uid = manager._tool_graph.root_wrappers[0].uid

        child_uid = add_source_childtool(
            manager, _AddedTimeChildTool(data), 0, show=False
        )
        child_node = manager._child_node(child_uid)
        child_node.set_pending_workspace_payload(
            "tool",
            tmp_path / "source.itws",
            f"0/childtools/{child_uid}/tool",
            payload_attrs={
                _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                    {"data": {"kind": "manager_node", "node_uid": root_uid}}
                )
            },
        )
        saver = manager._workspace_controller.saving
        assert saver._pending_workspace_tool_reference_status(child_node)[0]

        child_node.update_pending_workspace_payload_attrs(
            {
                _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                    {"data": {"kind": "future_reference", "node_uid": root_uid}}
                )
            }
        )
        assert not (
            manager._workspace_controller.saving._pending_workspace_tool_reference_status(
                child_node
            )[0]
        )

        child_node.update_pending_workspace_payload_attrs(
            {
                _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                    {"data": {"kind": "manager_node", "node_uid": "missing"}}
                )
            }
        )
        assert not (
            manager._workspace_controller.saving._pending_workspace_tool_reference_status(
                child_node
            )[0]
        )


def test_manager_get_imagetool_materializes_hidden_memory_payload(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            name="saved",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "get-hidden-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None

        loaded = manager.get_imagetool(0).slicer_area

        assert wrapper.pending_workspace_memory_payload is None
        assert_numpy_backed(loaded._data)
        np.testing.assert_array_equal(loaded._data.values, data.values)


def test_duplicate_hidden_filter_keeps_its_own_calculation(
    tmp_path, manager_context, monkeypatch
):
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("x", "y"),
        coords={"x": np.arange(5), "y": np.arange(5)},
        name="saved",
    )
    with manager_context() as manager:
        root = itool(data, manager=False, execute=False)
        manager.add_imagetool(root, show=False)
        operation = BoxcarFilterOperation(size={"y": 3})
        root.slicer_area.apply_filter_operation(operation)
        filtered = root.slicer_area.displayed_data
        root.hide()

        workspace = manager._workspace_controller
        path = tmp_path / "hidden.itws"
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )

        original = manager._node_for_target(0)
        assert original.imagetool is None
        with monkeypatch.context() as patch:
            patch.setattr(
                imagetool_viewer,
                "compose_full_provenance",
                lambda *_: pytest.fail("Duplicating a graph entry built a script"),
            )
            duplicate = manager._node_for_target(manager.duplicate_imagetool(0))

        original.slicer_area.apply_filter_operation(None)
        graph = manager._operations.graph
        assert graph.display_filter(original.uid) is None
        assert graph.display_filter(duplicate.uid).operation == operation
        xr.testing.assert_identical(duplicate.slicer_area.displayed_data, filtered)

        copy_path = tmp_path / "copy.itws"
        workspace.saving._save_workspace_document(copy_path)
        assert workspace.loading._load_workspace_file(
            copy_path, replace=True, associate=True, mark_dirty=False, select=False
        )
        for index, expected in enumerate((data, filtered)):
            node = manager._node_for_target(index)
            xr.testing.assert_identical(node.data_for_role("source"), data)
            xr.testing.assert_identical(node.data_for_role("displayed"), expected)


@pytest.mark.parametrize("action", ["data", "snapshot", "replace"])
def test_manager_console_namespace_materializes_hidden_memory_payload(
    qtbot,
    tmp_path,
    action,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            name="saved",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "console-hidden-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None

        namespace = manager_console.ToolNamespace(wrapper)
        if action == "replace":
            data = data + 1
            namespace.replace(data)
            assert wrapper.pending_workspace_memory_payload is None
        loaded = namespace.snapshot() if action == "snapshot" else namespace.data

        assert wrapper.pending_workspace_memory_payload is None
        np.testing.assert_array_equal(loaded.values, data.values)


def test_manager_figure_operation_materializes_hidden_memory_payload(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            name="saved",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "figure-hidden-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None

        manager._figure_workflows._figure_operations_from_image_targets(
            (0,), ("saved",)
        )

        assert wrapper.pending_workspace_memory_payload is None
        np.testing.assert_array_equal(
            manager.get_imagetool(0).slicer_area._data.values,
            data.values,
        )


def test_manager_reload_selected_materializes_hidden_memory_payload(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            name="saved",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "reload-hidden-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None
        reloaded_values: list[np.ndarray] = []

        def _reload(area):
            reloaded_values.append(np.asarray(area._data.values).copy())
            return True

        monkeypatch.setattr(
            imagetool_viewer.ImageSlicerArea,
            "_reload",
            _reload,
        )
        monkeypatch.setattr(
            manager._lineage_controller,
            "_selected_reload_candidates",
            lambda: ([0], {}, None),
        )

        manager.reload_selected()

        assert wrapper.pending_workspace_memory_payload is None
        assert len(reloaded_values) == 1
        np.testing.assert_array_equal(reloaded_values[0], data.values)


def test_manager_active_filter_edit_materializes_hidden_memory_payload(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    restored: list[ToolProvenanceOperation] = []

    class _FilterDialog(imagetool_dialogs.DataFilterDialog):
        def __init__(self, slicer_area) -> None:
            QtWidgets.QDialog.__init__(self)
            self.slicer_area = slicer_area

        def restore_filter_operation(self, operation) -> None:
            restored.append(operation)

        def exec(self) -> int:
            return int(QtWidgets.QDialog.DialogCode.Rejected)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            name="saved",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "active-filter-hidden-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None
        operation = GaussianFilterOperation(sigma={"x": 1.0})

        manager._provenance_edit_controller._edit_active_filter(
            wrapper,
            operation,
            _FilterDialog,
        )

        assert wrapper.pending_workspace_memory_payload is None
        assert restored == [operation]
        assert_numpy_backed(wrapper.slicer_area._data)
        np.testing.assert_array_equal(wrapper.slicer_area._data.values, data.values)


def test_manager_workspace_show_materializes_hidden_memory_payload(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(5)},
            name="saved",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        root.slicer_area.set_index(1, 3)
        root.resize(533, 477)
        manager.add_imagetool(root, show=False)
        root.hide()
        saved_size = root.size()

        fname = tmp_path / "show-hidden-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None
        manager.show_imagetool(0)
        qtbot.wait_until(lambda: manager.get_imagetool(0).isVisible())
        QtWidgets.QApplication.processEvents()

        restored = manager.get_imagetool(0)
        assert restored.size() == saved_size
        loaded = restored.slicer_area
        assert wrapper.pending_workspace_memory_payload is None
        assert loaded.data_loadable is False
        assert_numpy_backed(loaded._data)
        np.testing.assert_array_equal(loaded._data.values, data.values)
        assert loaded.array_slicer.get_value(0, 1) == 3.0


def test_manager_workspace_child_tool_reference_materializes_only_child_data(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            name="parent",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root_node = manager._tool_graph.root_wrappers[0]
        root.hide()

        child_data = data.copy(deep=True).rename("child")
        child = _WorkspaceSweepChildTool(child_data)
        child_uid = add_source_childtool(manager, child, 0, show=False)

        fname = tmp_path / "pending-parent-child-reference.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        references = json.loads(
            _current_workspace_payload_attrs(fname, f"0/childtools/{child_uid}")[
                "tool_data_references"
            ]
        )
        reference = references[_persistence_constants.SAVED_TOOL_DATA_NAME]
        assert reference["kind"] == "manager_node"
        assert reference["node_uid"] == root_node.uid
        assert reference["node_snapshot_token"] == root_node.snapshot_token
        assert reference["data_role"] == "displayed"

        pending_payloads = manager._workspace_controller.loading.pending
        original_materialize = pending_payloads._materialize_pending_workspace_payload
        loader_cls = workspace_loading._WorkspaceLoader
        original_read = loader_cls._read_workspace_imagetool_payload_dataset

        def _fail_materialize_pending_payload(_node) -> bool:
            if _node.is_imagetool:
                pytest.fail("tool reference restore should not materialize parent data")
            return original_materialize(_node)

        def _fail_eager_pending_read(cls, workspace_path, payload_path, *, load_data):
            del cls
            if load_data:
                pytest.fail(
                    "tool reference restore should not eagerly load parent data"
                )
            return original_read(workspace_path, payload_path, load_data=load_data)

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )
        monkeypatch.setattr(
            loader_cls,
            "_read_workspace_imagetool_payload_dataset",
            classmethod(_fail_eager_pending_read),
        )
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None
        loaded_child = manager.get_childtool(child_uid)
        assert isinstance(loaded_child, _WorkspaceSweepChildTool)
        assert loaded_child.tool_data.name == child_data.name
        assert loaded_child.tool_data.dims == child_data.dims
        assert loaded_child.tool_data.chunks is None
        assert_numpy_backed(loaded_child.tool_data)
        np.testing.assert_array_equal(loaded_child.tool_data.values, child_data.values)


@pytest.mark.parametrize("first_use", ["save", "duplicate", "input", "metadata"])
def test_hidden_filter_captures_one_frame_on_first_use(
    manager_context, monkeypatch, tmp_path, first_use
):
    import dask.array as da
    from dask import delayed

    monkeypatch.setenv("ERLAB_INTERACTIVE_OPTIONS_PATH", str(tmp_path / "options.ini"))
    erlab.interactive.options["io/dask/compute_threshold"] = 0
    scan = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        coords={"x": np.arange(4.0), "y": np.arange(5.0)},
        name="scan",
    )
    reads = 0

    @delayed
    def acquire():
        nonlocal reads
        reads += 1
        return scan.values.copy() + 100 * (reads - 1)

    values = da.from_delayed(acquire(), scan.shape, scan.dtype)
    operation = BoxcarFilterOperation(size={"x": 3})
    source = scan.assign_coords(angle=1.5) if first_use == "metadata" else scan
    expected = operation.apply(source)
    path = tmp_path / "acquisition.itws"
    with manager_context() as manager:
        window = erlab.interactive.imagetool.ImageTool(
            scan.copy(data=values), _in_manager=True
        )
        window.slicer_area.apply_filter_operation(operation, update=False)
        manager.add_imagetool(window, show=False)
        assert reads == 0
        node = manager._node_for_target(0)
        controller = manager._workspace_controller
        if first_use == "duplicate":
            copy = manager._node_for_target(manager.duplicate_imagetool(0))
            xr.testing.assert_identical(copy.data_for_role("displayed"), expected)
        elif first_use == "input":
            captured = manager._script_input_for_node(node)
            assert captured.revision_id == manager._operations.graph.current_revision(
                node.uid
            )
            assert captured.provenance_spec is None
        elif first_use == "metadata":
            from erlab.interactive.imagetool.manager._metadata_editor import (
                MetadataCellEdit,
                MetadataField,
            )

            edit = MetadataCellEdit(
                MetadataField(kind="coordinate", name="angle"), value=1.5
            )
            assert manager._metadata_editor.apply_edits({0: (edit,)})
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(0)
        xr.testing.assert_identical(node.data_for_role("source"), source)
        xr.testing.assert_identical(node.data_for_role("displayed"), expected)
        assert reads == 1


def _add_filtered_scan(manager):
    scan = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        coords={"x": np.arange(4.0), "y": np.arange(5.0)},
        name="scan",
    )
    manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
    source = manager._node_for_target(0)
    source.slicer_area.apply_filter_operation(BoxcarFilterOperation(size={"x": 3}))
    expected = source.slicer_area.displayed_data.copy(deep=True)
    assert not expected.identical(scan)
    return source, expected


def test_import_visible_child_of_hidden_filtered_scan(manager_context, tmp_path):
    path = tmp_path / "child.itws"
    with manager_context() as manager:
        source, expected = _add_filtered_scan(manager)
        child = _WorkspaceSweepChildTool(expected)
        original = add_source_childtool(manager, child, 0, show=True)
        source.hide()
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)

        # The original IDs now refer to a different display in the open document.
        source.slicer_area.apply_filter_operation(None)
        assert controller.loading._load_workspace_file(
            path, replace=False, associate=False, mark_dirty=True, select=False
        )
        imported = manager._node_for_target(1)
        (uid,) = imported._childtool_indices
        assert uid != original
        assert manager._child_node(uid).window.isVisible()
        xr.testing.assert_equal(manager.get_childtool(uid).tool_data, expected)
        assert imported.imagetool is None


@pytest.mark.parametrize("when", ["open", "later", "removed", "import"])
def test_figure_reads_hidden_filtered_input(manager_context, tmp_path, when):
    path = tmp_path / "filtered-input.itws"
    with manager_context() as manager:
        node, expected = _add_filtered_scan(manager)
        manager.add_figuretool(
            _WorkspaceManagerReferenceFigureTool(expected, reference_uid=node.uid),
            show=when in {"open", "import"},
        )
        node.hide()
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        importing = when == "import"
        assert controller.loading._load_workspace_file(
            path,
            replace=not importing,
            associate=not importing,
            mark_dirty=importing,
            select=False,
        )
        source = manager._node_for_target(int(importing))
        assert source.imagetool is None
        if when == "removed":
            manager.remove_imagetool(0)
        figure = manager.get_childtool(manager._figure_uids()[-1])
        xr.testing.assert_equal(figure.tool_data, expected)
        if when != "removed":
            assert source.imagetool is None


@pytest.mark.parametrize("action", ["replace", "remove", "save_before", "save_after"])
def test_imported_figure_reads_its_saved_filter_before_refresh(
    tmp_path, manager_context, action
):
    original = tmp_path / "original.itws"
    combined = tmp_path / "combined.itws"
    with manager_context() as manager:
        source, expected = _add_filtered_scan(manager)
        manager.create_figure_from_targets((0,), show=False)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(original)

        # Import a second copy of the same scan, then change only that copy
        # while its figure is still hidden.
        assert controller.loading._load_workspace_file(
            original, replace=False, associate=False, mark_dirty=True, select=False
        )
        imported_uid = manager._node_for_target(1).uid
        assert imported_uid != source.uid
        _, figure_uid = manager._figure_uids()
        if action == "save_before":
            controller.saving._save_workspace_document(combined)
        replacement = expected + 100
        if action == "remove":
            manager.remove_imagetool(1)
        else:
            manager.get_imagetool(1).slicer_area.replace_source_data(replacement)
        assert (
            manager._child_node(figure_uid).pending_workspace_tool_payload is not None
        )
        if action == "save_after":
            controller.saving._save_workspace_document(combined)
            assert controller.loading._load_workspace_file(
                combined, replace=True, associate=True, mark_dirty=False, select=False
            )

        tool = manager.get_childtool(figure_uid)
        (state,) = tool.source_states()
        xr.testing.assert_identical(tool.source_data()[state.name], expected)
        if action != "remove":
            assert state.node_uid == imported_uid
            assert manager._figure_workflows._refresh_figure_source(
                figure_uid, state.name
            )
            xr.testing.assert_identical(tool.source_data()[state.name], replacement)


def test_manager_workspace_tool_reference_materializes_without_opening_source(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(5)},
            name="source",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()
        wrapper = manager._tool_graph.root_wrappers[0]

        figure_uid = manager.add_figuretool(
            _WorkspaceManagerReferenceFigureTool(
                data.copy(deep=False), reference_uid=wrapper.uid
            ),
            show=False,
        )

        fname = tmp_path / "pending-manager-node-reference.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        figure_attrs = _current_workspace_payload_attrs(fname, f"figures/{figure_uid}")
        references = json.loads(figure_attrs["tool_data_references"])
        with h5py.File(fname, "r") as h5_file:
            figure_group = h5_file[
                _current_workspace_payload_path(fname, f"figures/{figure_uid}")
            ]
            assert references[_persistence_constants.SAVED_TOOL_DATA_NAME] == {
                "kind": "manager_node",
                "node_uid": wrapper.uid,
            }
            assert figure_group[_persistence_constants.SAVED_TOOL_DATA_NAME].shape == (
                0,
            )

        pending_payloads = manager._workspace_controller.loading.pending
        original_materialize = pending_payloads._materialize_pending_workspace_payload
        loader_cls = workspace_loading._WorkspaceLoader
        original_read = loader_cls._read_workspace_imagetool_payload_dataset

        def _fail_materialize_pending_payload(_node) -> bool:
            if _node.is_imagetool:
                pytest.fail(
                    "tool reference restore should not open the source ImageTool"
                )
            return original_materialize(_node)

        def _fail_eager_pending_read(cls, workspace_path, payload_path, *, load_data):
            del cls
            if load_data:
                pytest.fail(
                    "tool reference restore should not eagerly open the source payload"
                )
            return original_read(workspace_path, payload_path, load_data=load_data)

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )
        monkeypatch.setattr(
            loader_cls,
            "_read_workspace_imagetool_payload_dataset",
            classmethod(_fail_eager_pending_read),
        )
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        loaded_wrapper = manager._tool_graph.root_wrappers[0]
        assert loaded_wrapper.pending_workspace_memory_payload is not None
        pending_preview = loaded_wrapper.pending_workspace_preview_image()
        assert pending_preview is not None
        assert not pending_preview[1].isNull()

        loaded_figure = manager.get_childtool(figure_uid)
        assert isinstance(loaded_figure, _WorkspaceManagerReferenceFigureTool)
        assert loaded_figure.tool_data.name == data.name
        assert loaded_figure.tool_data.dims == data.dims
        assert loaded_figure.tool_data.chunks is None
        assert_numpy_backed(loaded_figure.tool_data)
        np.testing.assert_array_equal(loaded_figure.tool_data.values, data.values)


def test_manager_workspace_embedded_child_tool_keeps_parent_payload_pending(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            name="parent",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        child_data = (data + 10.0).rename("embedded")
        child_uid = add_source_childtool(
            manager,
            _WorkspaceSweepChildTool(child_data),
            0,
            show=False,
        )
        manager._child_node(child_uid)._set_source_state("stale")

        fname = tmp_path / "pending-parent-embedded-child.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert "tool_data_references" not in _current_workspace_payload_attrs(
            fname, f"0/childtools/{child_uid}"
        )

        materialize_calls = 0
        pending_payloads = manager._workspace_controller.loading.pending
        original_materialize = pending_payloads._materialize_pending_workspace_payload

        def _count_materialize(node):
            nonlocal materialize_calls
            materialize_calls += 1
            return original_materialize(node)

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _count_materialize,
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert materialize_calls == 0
        assert wrapper.pending_workspace_memory_payload is not None
        loaded_child = manager.get_childtool(child_uid)
        assert isinstance(loaded_child, _WorkspaceSweepChildTool)
        assert loaded_child.source_state == "stale"
        assert loaded_child.tool_data.name == child_data.name
        assert loaded_child.tool_data.dims == child_data.dims
        np.testing.assert_array_equal(loaded_child.tool_data.values, child_data.values)


def test_manager_workspace_replacing_pending_memory_data_clears_pending_payload(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            name="original",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "replace-pending-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None

        replacement = xr.DataArray(
            np.full((5, 5), 42.0),
            dims=["x", "y"],
            name="replacement",
        )
        tool = manager.get_imagetool(0)
        tool.slicer_area.replace_source_data(replacement)

        assert wrapper.pending_workspace_memory_payload is None
        assert wrapper.uid in manager._workspace_state.dirty_data
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert wrapper.pending_workspace_memory_payload is None

        with h5py.File(fname, "r") as h5_file:
            group = h5_file[_current_workspace_payload_path(fname)]
            assert _current_workspace_payload_attrs(fname)["itool_name"] == (
                "replacement"
            )
            np.testing.assert_array_equal(
                group[_persistence_constants.ITOOL_DATA_NAME][...],
                replacement.values,
            )

        manager.show_imagetool(0)
        qtbot.wait_until(lambda: manager.get_imagetool(0).isVisible())
        loaded = manager.get_imagetool(0).slicer_area
        np.testing.assert_array_equal(loaded._data.values, replacement.values)


def test_manager_workspace_attr_update_keeps_pending_hidden_memory_unmaterialized(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            name="original",
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        fname = tmp_path / "save-pending-hidden-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None
        object_id = _current_workspace_manifest_entry(fname)["payload_object_id"]

        materialize_calls = 0
        pending_payloads = manager._workspace_controller.loading.pending
        original_materialize = pending_payloads._materialize_pending_workspace_payload

        def _count_materialize(node):
            nonlocal materialize_calls
            materialize_calls += 1
            return original_materialize(node)

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _count_materialize,
        )

        wrapper.name = "renamed"
        assert materialize_calls == 0
        assert wrapper.pending_workspace_memory_payload is not None

        assert _request_workspace_save_and_wait(qtbot, manager)
        assert materialize_calls == 0
        assert wrapper.pending_workspace_memory_payload is not None
        assert _current_workspace_manifest_entry(fname)["payload_object_id"] == (
            object_id
        )
        assert _current_workspace_payload_attrs(fname)["itool_name"] == "renamed"

        with h5py.File(fname, "r") as h5_file:
            group = h5_file[_current_workspace_payload_path(fname)]
            np.testing.assert_array_equal(
                group[_persistence_constants.ITOOL_DATA_NAME][...],
                data.values,
            )


@pytest.mark.parametrize("hidden", [False, True])
def test_restoring_a_filter_reads_the_accepted_values(
    manager_context, tmp_path, hidden
):
    from erlab._provenance._operations import NormalizeOperation

    line = np.ones(17, dtype=np.float32)
    line[:2] = [1e8, -1e8]
    scan = xr.DataArray(
        np.tile(line, (3, 1)), dims=("x", "y"), name="scan", attrs={"units": "counts"}
    )
    with manager_context() as manager:
        tool = itool(scan, manager=False, execute=False)
        manager.add_imagetool(tool, show=True)
        node = manager._node_for_target(0)
        with xr.set_options(use_numbagg=True, keep_attrs=True):
            operation = NormalizeOperation(dims=("y",), mode="area")
            tool.slicer_area.apply_filter_operation(operation)
            original = tool.slicer_area.displayed_data
        with xr.set_options(use_numbagg=False, keep_attrs=False):
            expected = operation.apply(scan)
            xr.testing.assert_identical(tool.slicer_area.displayed_data, original)
            graph = manager._operations.graph
            shown = graph.current_revision(node.uid)
            calculation = graph.revision(shown).producer
            root = graph.source_revision(node.uid)
            xr.testing.assert_identical(calculation.apply({root: scan}), expected)
            duplicate = manager.get_imagetool(manager.duplicate_imagetool(0))
            xr.testing.assert_identical(duplicate.slicer_area.displayed_data, original)
            if hidden:
                tool.hide()
            path = tmp_path / "filtered.itws"
            controller = manager._workspace_controller
            controller.saving._save_workspace_document(path)
            assert controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            node = manager._node_for_target(0)
            assert (node.imagetool is None) is hidden
            restored = node.data_for_role("displayed")
            xr.testing.assert_identical(restored, original)
            assert (node.imagetool is None) is hidden
            graph = manager._operations.graph
            xr.testing.assert_identical(graph.data(shown), original)
            replay = manager._provenance_edit_controller._replay_candidate_result(
                node, "display", node.displayed_provenance_spec
            )
            xr.testing.assert_identical(replay.data, expected)
            assert (node.imagetool is None) is hidden
            area = manager.get_imagetool(0).slicer_area
            xr.testing.assert_identical(area.displayed_data, original)


@pytest.mark.parametrize(
    "workflow", ["input", "result", "duplicate", "compute", "chunks", "auto_chunks"]
)
def test_dask_filter_replays_after_workspace_reopen(
    manager_context, monkeypatch, tmp_path, workflow
):
    import dask

    from erlab._provenance._operations import NormalizeOperation

    line = np.ones(17, dtype=np.float32)
    line[:2] = [1e8, -1e8]
    scan = xr.DataArray(
        np.tile(line, (3, 1)),
        dims=("x", "y"),
        coords={"x": np.arange(3.0), "y": np.arange(17.0)},
        name="scan",
    )
    grid = xr.zeros_like(scan).rename("grid")
    scan = scan.chunk({"x": 3, "y": 17})
    monkeypatch.setenv("ERLAB_INTERACTIVE_OPTIONS_PATH", str(tmp_path / "options.ini"))
    erlab.interactive.options["io/dask/compute_threshold"] = 256
    operation = NormalizeOperation(dims=("y",), mode="area")
    with manager_context() as manager, xr.set_options(use_numbagg=True):
        for array in (scan, grid):
            manager.add_imagetool(
                itool(array, manager=False, execute=False, auto_compute=False),
                show=False,
            )
        source, target = (manager._node_for_target(i) for i in (0, 1))
        if workflow in {"input", "duplicate"}:
            source.slicer_area.apply_filter_operation(operation)
        with contextlib.closing(
            imagetool_dialogs.InterpolationDialog(source.slicer_area)
        ) as dialog:
            dialog.target_tabs.setCurrentIndex(1)
            dialog.target_tool_selector.set_current_uid(target.uid)
            dialog.launch_mode_combo.setCurrentIndex(
                dialog.launch_mode_combo.findData("nest")
            )
            dialog.accept()
            assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        (uid,) = source._childtool_indices
        result = manager._child_node(uid)
        graph = manager._operations.graph
        recorded = graph.data(graph.source_revision(uid))
        if workflow not in {"input", "duplicate"}:
            visible_source = result.data_for_role("source")
            assert recorded.chunks is not None
            assert visible_source.chunks == recorded.chunks
            assert visible_source.dtype == recorded.dtype
            result.slicer_area.apply_filter_operation(operation)
            result_layout = recorded.chunks
            with xr.set_options(use_numbagg=False):
                if workflow == "compute":
                    result.slicer_area.compute_act.trigger()
                    result_layout = None
                elif workflow == "chunks":

                    def set_chunks(dialog):
                        dialog.result_chunks = {"y": (8, 9)}
                        return int(QtWidgets.QDialog.DialogCode.Accepted)

                    monkeypatch.setattr(
                        erlab.interactive.utils.ChunkEditDialog, "exec", set_chunks
                    )
                    result.slicer_area.chunk_act.trigger()
                    result_layout = ((3,), (8, 9))
                elif workflow == "auto_chunks":
                    with dask.config.set({"array.chunk-size": "32 B"}):
                        result_layout = recorded.chunk("auto").chunks
                        result.slicer_area.chunk_auto_act.trigger()
            if workflow != "result":
                assert graph.followed_entries(uid) == {source.uid, target.uid}
                assert result.data_for_role("source").chunks == result_layout
                assert graph.data(graph.source_revision(uid)).chunks == result_layout
                assert result.slicer_area._recorded_filter.operation == operation
        elif workflow == "duplicate":
            duplicate = manager._node_for_target(manager.duplicate_imagetool(0))
            recorded = graph.data(graph.current_revision(duplicate.uid))
            visible = duplicate.data_for_role("displayed")
            assert visible.chunks == recorded.chunks == scan.chunks
            xr.testing.assert_identical(visible.compute(), recorded.compute())
            (uid,) = duplicate._childtool_indices
            result = manager._child_node(uid)
        expected = result.data_for_role("displayed").compute()
        path = tmp_path / "normalize.itws"
        workspace = manager._workspace_controller
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )

        manager._set_metadata_node(manager._child_node(uid))
        tools = manager_console.ToolsNamespace(manager)
        namespace = {}
        copied = []

        def name_checkpoint(key, _reserved):
            data = tools.checkpoint(key)
            namespace[data.name] = data
            return data.name

        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", name_checkpoint)
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        manager._metadata_copy_full_action.trigger()
        assert namespace["scan"].chunks == scan.chunks
        assert namespace["grid"].chunks is None
        replayed = _exec_generated_code(copied.pop(), namespace)["interpolated"]
        xr.testing.assert_identical(replayed.compute(), expected)

        if workflow in {"compute", "chunks", "auto_chunks"}:
            target = manager.get_imagetool(1)
            target.slicer_area.replace_source_data(
                grid.assign_coords(y=np.linspace(0.25, 15.75, 17))
            )
            manager._operations.graph.refresh(uid)
            result = manager._child_node(uid)
            refreshed = result.data_for_role("displayed").compute()
            assert not refreshed.identical(expected)
            assert result.data_for_role("source").chunks == result_layout
            manager._set_metadata_node(result)
            manager._metadata_copy_full_action.trigger()
            replayed = _exec_generated_code(copied.pop(), namespace)["interpolated"]
            xr.testing.assert_identical(replayed.compute(), refreshed)
