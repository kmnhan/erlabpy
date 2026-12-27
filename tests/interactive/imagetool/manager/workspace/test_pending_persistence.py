"""Pending workspace persistence and rebinding tests."""

from __future__ import annotations

import contextlib
import json
import types
import typing

import h5py
import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtGui

import erlab
import erlab.interactive.imagetool.manager._workspace._arrays as workspace_arrays
import erlab.interactive.imagetool.manager._workspace._loading as workspace_loading
import erlab.interactive.imagetool.manager._workspace._pending as workspace_pending
import erlab.interactive.imagetool.manager._workspace._storage as workspace_storage
import erlab.interactive.imagetool.viewer_linking as imagetool_viewer_linking
from erlab._provenance._model import (
    FileDataSelection,
    ScriptInput,
    compose_display_provenance,
    compose_full_provenance,
    full_data,
    parse_script_inputs,
)
from erlab._provenance._operations import (
    AssignAttrsOperation,
    ImageToolSelectionSourceBinding,
    IselOperation,
    QSelAggregationOperation,
)
from erlab.interactive import _persistence_constants
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager._node_change import _ManagedNodeChange
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    adopt_workspace_path,
    select_tools,
    trigger_menu_action,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from erlab.interactive.imagetool.manager import ImageToolManager
    from erlab.interactive.imagetool.manager._workspace import (
        _controller as workspace_controller,
    )

from tests.interactive.imagetool.manager.workspace._support import (
    _AddedTimeChildTool,
    _compute_first_value,
    _current_workspace_manifest,
    _current_workspace_payload_attrs,
    _current_workspace_payload_path,
    _edit_current_workspace_payload_attrs,
    _open_external_lazy_hdf5_imagetool_data,
    _publish_workspace_manifest,
    _request_workspace_save_and_wait,
    _request_workspace_save_as_and_wait,
    _save_legacy_generation,
    _workspace_test_file_spec,
    _WorkspaceManagerReferenceFigureTool,
    _WorkspaceSweepFigureTool,
    add_source_childtool,
    assert_numpy_backed,
)


def test_pending_colormap_change_preserves_legacy_missing_fields(qtbot) -> None:
    data = xr.DataArray(np.arange(100.0).reshape(10, 10), dims=("x", "y"))
    source = erlab.interactive.imagetool.ImageTool(data, cmap="viridis")
    qtbot.addWidget(source)
    state = source.slicer_area.state
    # Workspace loading removes an unavailable map so the current default is used.
    state["color"].pop("cmap")

    workspace_pending._PendingWorkspacePayloads._update_pending_link_colormap_state(
        state, {"levels_robust": True, "update": True}
    )

    assert "cmap" not in state["color"]
    restored = erlab.interactive.imagetool.ImageTool(data, cmap="plasma", state=state)
    qtbot.addWidget(restored)
    assert restored.slicer_area.colormap == "plasma"
    assert restored.slicer_area.levels_robust
    assert not source.slicer_area.levels_robust


@pytest.mark.parametrize(
    ("changes", "error_type", "error_message"),
    [
        (
            {"current_revision_id": 42},
            TypeError,
            "Workspace current revision ID must be a string",
        ),
        (
            {"current_revision_id": "missing-revision"},
            ValueError,
            "Workspace current provenance revision is missing",
        ),
        (
            {"snapshot_only": "false"},
            TypeError,
            "Workspace snapshot flag must be a boolean",
        ),
        (
            {"snapshot_only": True, "current_revision_id": None},
            ValueError,
            "Workspace snapshot needs a current revision",
        ),
    ],
)
def test_workspace_invalid_current_revision_preserves_previous_document(
    qtbot,
    tmp_path,
    test_data,
    manager_context,
    changes,
    error_type,
    error_message,
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        index = manager.add_imagetool(root, show=False)
        node = manager._node_for_target(index)
        revision_id = node.revision_id_for_role("source")
        uid = node.uid
        path = tmp_path / "invalid-current-revision.itws"
        manager._workspace_controller.saving._save_workspace_document(path)
        manifest = _current_workspace_manifest(path)
        manifest["nodes"][0].update(changes)
        _publish_workspace_manifest(path, manifest)

        with pytest.raises(
            ValueError, match="No workspace windows could be loaded"
        ) as exc:
            manager._workspace_controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
        assert isinstance(exc.value.__cause__, error_type)
        assert str(exc.value.__cause__) == error_message
        assert manager.ntools == 1
        restored = manager._node_for_target(index)
        assert restored.uid == uid
        assert restored.current_revision_id == revision_id
        xr.testing.assert_identical(restored.data_for_role("source"), test_data)
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(revision_id).compute(), test_data
        )


def test_manager_save_updates_pending_linked_partner_state(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        for offset, y_step in ((0, 0.1), (100, -0.05)):
            data = xr.DataArray(
                np.arange(offset, offset + 25, dtype=np.float64).reshape((5, 5)),
                dims=["x", "y"],
                coords={"x": np.linspace(-1.0, 1.0, 5), "y": y_step * np.arange(5)},
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()
        manager.link_imagetools(0, 1, link_colors=False)

        fname = tmp_path / "pending-linked-partner-state.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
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
        loader = manager._workspace_controller.loading
        read_calls = 0
        original_read = loader._read_workspace_imagetool_payload_dataset

        def _count_read(*args, **kwargs):
            nonlocal read_calls
            read_calls += 1
            return original_read(*args, **kwargs)

        monkeypatch.setattr(
            loader,
            "_read_workspace_imagetool_payload_dataset",
            _count_read,
        )
        for value in (-0.5, 0.0, 0.5):
            loaded.set_value(0, value, update=False, uniform=True)
        qtbot.wait_until(
            lambda: wrappers[1].uid in manager._workspace_state.dirty_state,
            timeout=5000,
        )
        loaded.set_bin(axis=1, value=2)

        assert materialized_calls == 1
        assert read_calls == 1
        assert wrappers[1].pending_workspace_memory_payload is not None
        cache = wrappers[1]._pending_workspace_link_slicer_cache
        assert cache is not None
        cached_slicer = cache[2]
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert materialized_calls == 1
        assert wrappers[1].pending_workspace_memory_payload is not None

        saved_state = json.loads(
            _current_workspace_payload_attrs(fname, "1")["itool_state"]
        )
        assert saved_state["slice"]["indices"][0][0] == 3
        assert saved_state["slice"]["bins"][0] == [1, 4]

        manager.get_imagetool(1)
        assert wrappers[1]._pending_workspace_link_slicer_cache is None
        qtbot.wait_until(
            lambda: not erlab.interactive.utils.qt_is_valid(cached_slicer),
            timeout=5000,
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        reloaded_partner = manager.get_imagetool(1).slicer_area
        assert reloaded_partner.array_slicer.get_index(0, 0) == 3
        assert reloaded_partner.array_slicer.get_bins(0) == [1, 4]


def test_pending_linked_splitter_sizes_follow_undo_redo(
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
                dims=("x", "y"),
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()
        manager.link_imagetools(0, 1, link_colors=False)

        fname = tmp_path / "pending-linked-splitters.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        loaded = manager.get_imagetool(0).slicer_area
        loaded.flush_history()
        pending_attrs = wrappers[1].pending_workspace_payload_attrs
        assert pending_attrs is not None
        initial_sizes = json.loads(pending_attrs["itool_state"])["splitter_sizes"]
        changed_sizes = [[300, 100], *loaded.splitter_sizes[1:]]

        loaded._set_linked_splitter_sizes(changed_sizes, loaded.data.ndim)

        def pending_sizes() -> list[list[int]]:
            attrs = wrappers[1].pending_workspace_payload_attrs
            assert attrs is not None
            return json.loads(attrs["itool_state"])["splitter_sizes"]

        def proportions(sizes: list[int]) -> np.ndarray:
            return np.asarray(sizes) / sum(sizes)

        np.testing.assert_allclose(
            proportions(pending_sizes()[0]), proportions(changed_sizes[0])
        )
        assert wrappers[1].pending_workspace_memory_payload is not None

        loaded.undo()
        np.testing.assert_allclose(
            proportions(pending_sizes()[0]),
            proportions(initial_sizes[0]),
            atol=0.001,
        )

        loaded.redo()
        np.testing.assert_allclose(
            proportions(pending_sizes()[0]),
            proportions(changed_sizes[0]),
            atol=0.001,
        )

        partner = manager.get_imagetool(1).slicer_area
        loaded.undo()
        for area in (loaded, partner):
            np.testing.assert_allclose(
                proportions(area.splitter_sizes[0]),
                proportions(initial_sizes[0]),
                atol=0.001,
            )
        assert partner.redoable

        partner.redo()
        for area in (loaded, partner):
            np.testing.assert_allclose(
                proportions(area.splitter_sizes[0]),
                proportions(changed_sizes[0]),
                atol=0.001,
            )


@pytest.mark.parametrize("materialize_target_before_link", [False, True])
def test_link_selected_uses_pending_current_imagetool_layout(
    qtbot,
    tmp_path,
    materialize_target_before_link: bool,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for sizes in ([300, 100], [100, 300]):
            root = itool(
                xr.DataArray(np.zeros((5, 5)), dims=("x", "y")),
                manager=False,
                execute=False,
            )
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            splitter_sizes = root.slicer_area.splitter_sizes
            splitter_sizes[0] = list(sizes)
            root.slicer_area.splitter_sizes = splitter_sizes
            manager.add_imagetool(root, show=False)
            root.hide()

        fname = tmp_path / "pending-link-layout-source.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        source_attrs = wrappers[1].pending_workspace_payload_attrs
        assert source_attrs is not None
        expected_sizes = json.loads(source_attrs["itool_state"])["splitter_sizes"][0]
        target = (
            manager.get_imagetool(0).slicer_area
            if materialize_target_before_link
            else None
        )

        select_tools(manager, [0, 1])
        manager.tree_view.selectionModel().setCurrentIndex(
            manager.tree_view._model._row_index(1),
            QtCore.QItemSelectionModel.SelectionFlag.NoUpdate,
        )
        manager.link_selected(deselect=False)

        for wrapper in wrappers:
            updated_attrs = wrapper.pending_workspace_payload_attrs
            if updated_attrs is None:
                continue
            updated_sizes = json.loads(updated_attrs["itool_state"])["splitter_sizes"][
                0
            ]
            np.testing.assert_allclose(
                np.asarray(updated_sizes) / sum(updated_sizes),
                np.asarray(expected_sizes) / sum(expected_sizes),
                atol=0.01,
            )

        if target is None:
            target = manager.get_imagetool(0).slicer_area
        actual_sizes = target.splitter_sizes[0]
        np.testing.assert_allclose(
            np.asarray(actual_sizes) / sum(actual_sizes),
            np.asarray(expected_sizes) / sum(expected_sizes),
            atol=0.01,
        )
        assert wrappers[1].pending_workspace_memory_payload is not None
        assert not target.undoable


@pytest.mark.parametrize("materialize_target", [False, True])
def test_link_imagetools_handles_missing_pending_source_layout(
    qtbot,
    monkeypatch,
    tmp_path,
    materialize_target: bool,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for offset in (0, 100):
            root = itool(
                xr.DataArray(
                    np.arange(offset, offset + 25).reshape((5, 5)),
                    dims=("x", "y"),
                ),
                manager=False,
                execute=False,
            )
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            root.hide()

        fname = tmp_path / "missing-pending-source-layout.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        wrappers[0].update_pending_workspace_payload_attrs({"itool_state": "{"})
        target = manager.get_imagetool(1).slicer_area if materialize_target else None
        expected_sizes = target.splitter_sizes if target is not None else None
        apply_calls: list[
            tuple[
                tuple[erlab.interactive.imagetool.ImageSlicerArea, ...],
                list[list[int]],
                int,
            ]
        ] = []
        original_apply = imagetool_viewer_linking.apply_splitter_layout

        def record_apply(slicers, sizes, source_ndim) -> None:
            slicers = tuple(slicers)
            apply_calls.append((slicers, sizes, source_ndim))
            original_apply(slicers, sizes, source_ndim)

        monkeypatch.setattr(
            imagetool_viewer_linking, "apply_splitter_layout", record_apply
        )

        manager.link_imagetools(0, 1, link_colors=False)

        assert wrappers[0].workspace_link_key == wrappers[1].workspace_link_key
        if target is None:
            assert apply_calls == []
        else:
            assert len(apply_calls) == 1
            slicers, sizes, source_ndim = apply_calls[0]
            assert slicers == (target,)
            assert sizes == expected_sizes
            assert source_ndim == target.data.ndim


def test_materializing_restored_link_preserves_saved_layouts(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for sizes in ([300, 100], [100, 300]):
            root = itool(
                xr.DataArray(np.zeros((5, 5)), dims=("x", "y")),
                manager=False,
                execute=False,
            )
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            splitter_sizes = root.slicer_area.splitter_sizes
            splitter_sizes[0] = list(sizes)
            root.slicer_area.splitter_sizes = splitter_sizes
            root.hide()
        manager.link_imagetools(0, 1)

        # Linked tools saved before splitter synchronization could retain distinct
        # layouts. Recreate that valid legacy state without propagating the assignment.
        for index, sizes in enumerate(([300, 100], [100, 300])):
            area = manager.get_imagetool(index).slicer_area
            splitter_sizes = area.splitter_sizes
            splitter_sizes[0] = list(sizes)
            area.splitter_sizes = splitter_sizes

        fname = tmp_path / "restored-linked-layouts.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrappers = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        expected_sizes = []
        for wrapper in wrappers:
            attrs = wrapper.pending_workspace_payload_attrs
            assert attrs is not None
            expected_sizes.append(json.loads(attrs["itool_state"])["splitter_sizes"])

        areas = [manager.get_imagetool(index).slicer_area for index in range(2)]

        assert areas[0].is_linked
        assert areas[1].is_linked
        assert areas[0].splitter_sizes == expected_sizes[0]
        assert areas[1].splitter_sizes == expected_sizes[1]


def test_pending_link_state_operation_variants_update_saved_state(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(36, dtype=np.float64).reshape((6, 6)),
            dims=["x", "y"],
            coords={"x": np.arange(6.0), "y": np.arange(6.0)},
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        source = root.slicer_area
        controller = manager._workspace_controller
        loader = controller.loading

        def new_state(
            *, cursors: int = 1
        ) -> tuple[
            erlab.interactive.imagetool.slicer.ArraySlicer, dict[str, typing.Any]
        ]:
            array_slicer = erlab.interactive.imagetool.slicer.ArraySlicer(data, manager)
            for _ in range(cursors - 1):
                array_slicer.add_cursor(0, update=False)
            return array_slicer, {
                "slice": array_slicer.state,
                "current_cursor": 0,
                "cursor_colors": ["#ff0000"] * cursors,
            }

        array_slicer, state = new_state()
        try:
            assert not loader.pending._update_pending_link_state_for_operation(
                state,
                array_slicer,
                source,
                "_set_linked_splitter_sizes",
                {"sizes": [[1, 2]], "source_ndim": data.ndim + 1},
            )
            assert not loader.pending._update_pending_link_state_for_operation(
                state,
                array_slicer,
                source,
                "_set_linked_splitter_sizes",
                {"sizes": ((1, 2),), "source_ndim": data.ndim},
            )
            splitter_sizes = [[1, 2]]
            assert loader.pending._update_pending_link_state_for_operation(
                state,
                array_slicer,
                source,
                "_set_linked_splitter_sizes",
                {"sizes": splitter_sizes, "source_ndim": data.ndim},
            )
            assert state["splitter_sizes"] == splitter_sizes
            assert state["splitter_sizes"] is not splitter_sizes
            assert not loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "refresh", {}
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "view_all", {}
            )
            assert state["manual_limits"] == {}
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "center_all_cursors", {}
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "center_cursor", {}
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "set_current_cursor", {"cursor": 4}
            )
            assert state["current_cursor"] == 0
            assert not loader.pending._update_pending_link_state_for_operation(
                state,
                array_slicer,
                source,
                "set_axis_inverted",
                {"dim": "missing", "inverted": True},
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state,
                array_slicer,
                source,
                "set_axis_inverted",
                {"dim": "x", "inverted": True},
            )
            assert state["axis_inversions"] == {"x": True}
            assert loader.pending._update_pending_link_state_for_operation(
                state,
                array_slicer,
                source,
                "set_axis_inverted",
                {"dim": "x", "inverted": False},
            )
            assert state["axis_inversions"] == {}
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "set_index", {"axis": 0, "value": 4}
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "step_index", {"axis": 0, "value": -1}
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "step_index_all", {"axis": 1, "value": 1}
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state,
                array_slicer,
                source,
                "set_value",
                {"axis": 0, "value": 2.0, "uniform": True},
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "set_bin", {"axis": 0, "value": 3}
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "set_bin_all", {"axis": 1, "value": 3}
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "swap_axes", {"ax1": 0, "ax2": 1}
            )
            assert loader.pending._update_pending_link_state_for_operation(
                state,
                array_slicer,
                source,
                "set_colormap",
                {
                    "cmap": "magma",
                    "gamma": 0.5,
                    "reverse": True,
                    "high_contrast": True,
                    "zero_centered": True,
                    "levels_locked": True,
                    "levels": (1.0, 5.0),
                },
            )
            assert state["color"]["cmap"] == "magma"
            assert state["color"]["levels"] == [1.0, 5.0]
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "toggle_snap", {}
            )
            assert state["slice"]["snap_to_data"] is True
            assert array_slicer.snap_to_data is True
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "toggle_snap", {"value": False}
            )
            assert state["slice"]["snap_to_data"] is False
            assert array_slicer.snap_to_data is False
            assert not loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "unknown_operation", {}
            )
        finally:
            array_slicer.deleteLater()

        array_slicer, state = new_state(cursors=2)
        try:
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "add_cursor", {"color": None}
            )
            assert len(state["cursor_colors"]) == 3
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "add_cursor", {"color": "#123456"}
            )
            assert state["cursor_colors"][-1] == "#123456"
            state["current_cursor"] = 2
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "remove_cursor", {"index": 1}
            )
            assert state["current_cursor"] == 1
        finally:
            array_slicer.deleteLater()

        array_slicer, state = new_state(cursors=3)
        try:
            state["current_cursor"] = 0
            assert loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "remove_cursor", {"index": 0}
            )
            assert state["current_cursor"] == 0
            assert loader.pending._pending_link_default_cursor_color(
                source, 0, [QtGui.QColor(color).name() for color in source.COLORS]
            )
        finally:
            array_slicer.deleteLater()

        array_slicer, state = new_state()
        try:
            assert not loader.pending._update_pending_link_state_for_operation(
                state, array_slicer, source, "remove_cursor", {"index": 0}
            )
        finally:
            array_slicer.deleteLater()


def test_manager_save_updates_pending_linked_partner_manual_limits(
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

        fname = tmp_path / "pending-linked-partner-manual-limits.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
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

        expected_limits = {"x": [-0.5, 0.5], "y": [0.1, 0.3]}
        loaded = manager.get_imagetool(0).slicer_area
        axis = loaded.axes[0]
        loaded.manual_limits = {**expected_limits, "missing": [0.0, 1.0]}
        loaded.propagate_limit_change(axis)
        qtbot.wait_until(
            lambda: wrappers[1].uid in manager._workspace_state.dirty_state,
            timeout=5000,
        )

        assert materialized_calls == 1
        assert wrappers[1].pending_workspace_memory_payload is not None
        pending_attrs = wrappers[1].pending_workspace_payload_attrs
        assert pending_attrs is not None
        pending_state = json.loads(pending_attrs["itool_state"])
        assert pending_state["manual_limits"] == expected_limits
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert materialized_calls == 1
        assert wrappers[1].pending_workspace_memory_payload is not None

        saved_state = json.loads(
            _current_workspace_payload_attrs(fname, "1")["itool_state"]
        )
        assert saved_state["manual_limits"] == expected_limits

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        reloaded_partner = manager.get_imagetool(1).slicer_area
        assert reloaded_partner.manual_limits == expected_limits


def test_manager_pending_linked_partner_saves_color_when_linked(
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
        manager.link_imagetools(0, 1, link_colors=True)

        fname = tmp_path / "pending-linked-partner-color-linked.itws"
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

        manager.get_imagetool(0).slicer_area.set_colormap(cmap=new_cmap)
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
        assert saved_partner_state["color"]["cmap"] == new_cmap


@pytest.mark.parametrize("initial_robust", [False, True])
@pytest.mark.parametrize("link_colors", [False, True])
def test_manager_pending_linked_robust_levels_save_reopen(
    qtbot, monkeypatch, tmp_path, manager_context, initial_robust, link_colors
) -> None:
    with manager_context() as manager:
        values = np.arange(100, dtype=np.float64).reshape(10, 10)
        values[-1, -1] = 1.0e6
        for offset in (0.0, 100.0):
            tool = erlab.interactive.imagetool.ImageTool(
                xr.DataArray(values + offset, dims=("x", "y")),
                levels_robust=initial_robust,
            )
            manager.add_imagetool(tool, show=False)
            tool.hide()
        manager.link_imagetools(0, 1, link_colors=link_colors)
        fname = tmp_path / "pending-linked-robust.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        if not initial_robust:
            for index in range(2):
                with _edit_current_workspace_payload_attrs(fname, str(index)) as attrs:
                    state = json.loads(attrs["itool_state"])
                    state["color"].pop("levels_robust")
                    attrs["itool_state"] = json.dumps(state)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        nodes = [manager._tool_graph.root_wrappers[index] for index in range(2)]
        assert all(node.imagetool is None for node in nodes)
        group_keys = [node.workspace_link_key for node in nodes]
        assert group_keys[0] is not None
        assert group_keys[0] == group_keys[1]
        source = manager.get_imagetool(0).slicer_area
        assert source.levels_robust is initial_robust
        source.flush_history()
        proxy = source._linking_proxy
        changes = []
        original_notify = nodes[1]._notify_change

        def _record_change(change):
            changes.append(change)
            original_notify(change)

        monkeypatch.setattr(nodes[1], "_notify_change", _record_change)

        def _fail_materialize(_node):
            pytest.fail("A linked color update must keep the partner pending")

        pending = manager._workspace_controller.loading.pending
        with monkeypatch.context() as patch:
            patch.setattr(
                pending, "_materialize_pending_workspace_payload", _fail_materialize
            )
            source.set_colormap(levels_robust=not initial_robust)
            assert source.levels_robust is (not initial_robust)
            assert len(source._prev_states) == 1
            assert ("color", "levels_robust") in source._prev_states[-1].changed_paths
            qtbot.wait_until(
                lambda: nodes[0].uid in manager._workspace_state.dirty_state
            )
            assert (nodes[1].uid in manager._workspace_state.dirty_state) is link_colors
            assert nodes[1].imagetool is None
            assert nodes[1].pending_workspace_memory_payload is not None
            assert [node.workspace_link_key for node in nodes] == group_keys
            assert source._linking_proxy is proxy
            assert all(node.workspace_link_colors is link_colors for node in nodes)
            assert (
                any(change & _ManagedNodeChange.INFO for change in changes)
                is link_colors
            )
            expected_robust = not initial_robust if link_colors else initial_robust
            attrs = nodes[1].pending_workspace_payload_attrs
            assert attrs is not None
            partner_state = json.loads(attrs["itool_state"])
            assert partner_state["color"].get("levels_robust", False) is expected_robust
            assert _request_workspace_save_and_wait(qtbot, manager)
            assert nodes[1].imagetool is None

        saved_color = json.loads(
            _current_workspace_payload_attrs(fname, "1")["itool_state"]
        )["color"]
        assert saved_color.get("levels_robust", False) is expected_robust
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert all(
            node.imagetool is None
            for node in manager._tool_graph.root_wrappers.values()
        )
        partner_tool = manager.get_imagetool(1)
        partner_tool.show()
        partner = partner_tool.slicer_area
        assert partner.levels_robust is expected_robust
        assert partner.robust_levels_act.isChecked() is expected_robust
        image = partner.main_image.slicer_data_items[0]
        qtbot.wait_until(lambda: image.image is not None)
        finite_values = image.image[np.isfinite(image.image)]
        expected_limits = (
            np.percentile(finite_values, [2, 98])
            if expected_robust
            else [finite_values.min(), finite_values.max()]
        )
        np.testing.assert_allclose(image.getLevels(), expected_limits)


@pytest.mark.parametrize(
    "coordinate_kind", ["uniform", "nonuniform", "user_index", "squeezed"]
)
def test_pending_workspace_lazy_source_data_matches_saved_semantic_order(
    qtbot, tmp_path, coordinate_kind
) -> None:
    data = xr.DataArray(
        np.arange(2 * 3 * 4, dtype=np.float64).reshape((2, 3, 4)),
        dims=("x", "hv", "y"),
        coords={
            "x": np.array([0.0, 1.0]),
            "hv": np.array([10.0, 20.0, 30.0]),
            "y": np.array([-1.0, 0.0, 1.0, 2.0]),
        },
        name="pending_order",
    )
    if coordinate_kind in {"nonuniform", "squeezed"}:
        data = data.assign_coords(hv=[10.0, 20.0, 45.0])
        if coordinate_kind == "squeezed":
            data = data.expand_dims(singleton=[7], z=[0.0, 1.0])
    elif coordinate_kind == "user_index":
        data = data.rename(hv="scan_idx").assign_coords(
            scan_idx=[0.0, 1.0, 2.0], scan=("scan_idx", [10.0, 20.0, 45.0])
        )
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    saved = tool.to_dataset()
    stored_order = tuple(reversed(data.dims))
    if coordinate_kind == "squeezed":
        stored_order = ("singleton", *reversed(data.dims[1:]))

    stored = xr.Dataset(
        {
            _persistence_constants.ITOOL_DATA_NAME: saved[
                _persistence_constants.ITOOL_DATA_NAME
            ].transpose(*stored_order)
        },
        attrs=dict(saved.attrs),
    )
    fname = tmp_path / "pending-saved-dim-order.itws"
    assert workspace_arrays._write_workspace_dataset_group_h5py(
        fname, "0/imagetool", stored
    )
    node = types.SimpleNamespace(
        pending_workspace_memory_payload=(fname, "0/imagetool"),
        pending_workspace_payload_attrs=None,
        name="pending_order",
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
        assert pending_source.chunks is not None
        pending_source = pending_source.compute()
        pending_displayed = pending_displayed.compute()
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
    finally:
        loaded_ds.close()


def test_pending_workspace_saved_dim_order_handles_invalid_state() -> None:
    pending_cls = workspace_pending._PendingWorkspacePayloads
    data = xr.DataArray(
        np.arange(6, dtype=np.float64).reshape((2, 3)),
        dims=("x", "y"),
    )
    valid_state = {"slice": {"dims": ["y", "x"]}}

    reordered = pending_cls._pending_workspace_data_with_saved_dim_order(
        data, {"itool_state": json.dumps(valid_state).encode()}
    )
    assert reordered.dims == ("y", "x")
    np.testing.assert_array_equal(reordered.values, data.transpose("y", "x").values)

    assert (
        pending_cls._pending_workspace_data_with_saved_dim_order(
            data, {"itool_state": b"\xff"}
        )
        is data
    )
    assert (
        pending_cls._pending_workspace_data_with_saved_dim_order(
            data, {"itool_state": "{"}
        )
        is data
    )
    assert (
        pending_cls._pending_workspace_data_with_saved_dim_order(
            data, {"itool_state": "[]"}
        )
        is data
    )
    assert (
        pending_cls._pending_workspace_data_with_saved_dim_order(
            data, {"itool_state": json.dumps({"slice": []})}
        )
        is data
    )
    assert (
        pending_cls._pending_workspace_data_with_saved_dim_order(
            data, {"itool_state": json.dumps({"slice": {"dims": "xy"}})}
        )
        is data
    )


@pytest.mark.parametrize(
    "raw_state",
    [
        b"\xff",
        1,
        "{",
        "[]",
        "{}",
        json.dumps({"slice": {"dims": "xy"}, "splitter_sizes": []}),
        json.dumps({"slice": {"dims": ["x"]}, "splitter_sizes": [["bad"]]}),
        json.dumps({"slice": {"dims": ["x"]}, "splitter_sizes": [[1], "bad"]}),
    ],
    ids=[
        "invalid-utf8",
        "non-string",
        "invalid-json",
        "non-mapping",
        "missing-layout",
        "invalid-dims",
        "invalid-size",
        "invalid-row",
    ],
)
def test_pending_workspace_splitter_layout_rejects_invalid_state(
    raw_state: typing.Any,
) -> None:
    node = types.SimpleNamespace(
        pending_workspace_payload_attrs={"itool_state": raw_state}
    )

    assert (
        workspace_pending._PendingWorkspacePayloads._pending_workspace_splitter_layout(
            node
        )
        is None
    )


def test_pending_workspace_splitter_layout_update_validates_destination() -> None:
    class PendingNode:
        def __init__(self, state: typing.Any) -> None:
            self.attrs = {"itool_state": json.dumps(state)}
            self.cache_clear_count = 0

        @property
        def pending_workspace_payload_attrs(self) -> dict[str, typing.Any]:
            return dict(self.attrs)

        def update_pending_workspace_payload_attrs(
            self, attrs: dict[str, typing.Any]
        ) -> None:
            self.attrs = dict(attrs)

        def _clear_pending_workspace_link_slicer_cache(self) -> None:
            self.cache_clear_count += 1

    pending_cls = workspace_pending._PendingWorkspacePayloads
    node = PendingNode({"slice": [], "splitter_sizes": [[1, 2]]})
    assert not pending_cls._set_pending_workspace_splitter_layout(node, [[2, 1]], 2)

    node = PendingNode({"slice": {"dims": ["x"]}, "splitter_sizes": [[1, 2]]})
    assert not pending_cls._set_pending_workspace_splitter_layout(node, [[2, 1]], 2)
    assert not pending_cls._set_pending_workspace_splitter_layout(node, [[1, 2]], 1)

    sizes = [[2, 1]]
    assert pending_cls._set_pending_workspace_splitter_layout(node, sizes, 1)
    sizes[0][0] = 99
    assert json.loads(node.attrs["itool_state"])["splitter_sizes"] == [[2, 1]]
    assert node.cache_clear_count == 1


def test_pending_workspace_source_data_decodes_saved_state_attrs(
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data_name = _persistence_constants.ITOOL_DATA_NAME
    payload = xr.Dataset(
        {data_name: xr.DataArray(np.arange(3.0), dims=("x",), name=data_name)}
    )

    node = types.SimpleNamespace(
        name="restored",
        pending_workspace_payload_attrs={
            "itool_state": json.dumps({"filter_operation": None}).encode()
        },
        _finalize_script_input_data=lambda data: data.copy(deep=False),
    )
    with manager_context() as manager:
        loader = manager._workspace_controller.loading
        monkeypatch.setattr(
            loader,
            "_workspace_imagetool_reference_dataset",
            lambda *_args, **_kwargs: payload,
        )

        loaded = loader.pending._pending_workspace_lazy_source_data(node)
        assert loaded.name == "restored"
        np.testing.assert_array_equal(loaded.values, np.arange(3.0))

        node.pending_workspace_payload_attrs = {"itool_state": "{"}
        assert (
            loader.pending._pending_workspace_lazy_source_data(node).name == "restored"
        )

        node.pending_workspace_payload_attrs = {"itool_state": "[]"}
        assert (
            loader.pending._pending_workspace_lazy_source_data(node).name == "restored"
        )


def test_manager_pending_memory_file_source_full_code_uses_saved_load_code(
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

        node = manager._tool_graph.root_wrappers[0]
        node.set_detached_provenance(
            full_data(QSelAggregationOperation(dims=("alpha",))),
            replay_source_data=None,
        )

        fname = tmp_path / "pending-file-source-replay.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None
        assert wrapper.imagetool is None

        def _fail_materialize_pending_payload(_node) -> bool:
            pytest.fail("copying pending full code should not materialize data")

        monkeypatch.setattr(
            manager._workspace_controller.loading.pending,
            "_materialize_pending_workspace_payload",
            _fail_materialize_pending_payload,
        )
        monkeypatch.setattr(
            manager,
            "_prompt_replay_input_name",
            lambda _node: pytest.fail("file-origin replay should not prompt"),
        )
        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )

        select_tools(manager, [0])
        manager._update_info()
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        trigger_menu_action(menu, manager._metadata_copy_full_action)

        assert copied
        namespace = _exec_generated_code(copied[-1], {})
        xr.testing.assert_identical(
            namespace["derived"].rename(None),
            test_data.qsel.mean("alpha").rename(None),
        )
        assert wrapper.pending_workspace_memory_payload is not None
        assert wrapper.imagetool is None


def test_manager_replay_source_survives_pending_workspace_load_and_duplicate(
    qtbot,
    accept_dialog,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = xr.DataArray(np.arange(6.0), dims=("x",), name="source")
    provenance = full_data(
        AssignAttrsOperation(attrs={"order": "first"}),
        AssignAttrsOperation(attrs={"order": "second"}),
    )
    displayed = provenance.apply(source)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = itool(displayed, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(
            tool,
            show=False,
            provenance_spec=provenance,
            replay_source_data=source,
        )
        tool.hide()

        fname = tmp_path / "pending-replay-source.itws"
        _save_legacy_generation(manager, fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None
        graph = manager._operations.graph
        source_revision, first, _ = (
            step.revision_id
            for step in graph.recorded_lineage(graph.source_revision(wrapper.uid))
        )
        assert wrapper.provenance_spec.replay_inputs[0].revision_id == first
        assert not manager._provenance_revisions.has_data(first)
        assert manager._provenance_revisions.has_data(source_revision)
        select_tools(manager, [0])
        manager._update_info(uid=wrapper.uid)
        assert manager._provenance_edit_controller.can_reorder_steps()[0]

        manager.get_imagetool(0)
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(source_revision).compute(),
            source,
        )

        duplicate_index = typing.cast("int", manager.duplicate_imagetool(0))
        duplicate = manager._tool_graph.root_wrappers[duplicate_index]
        duplicate_history = graph.recorded_lineage(graph.source_revision(duplicate.uid))
        assert duplicate_history[0].revision_id == source_revision
        assert (
            duplicate.provenance_spec.replay_inputs[0].revision_id
            == duplicate_history[1].revision_id
        )
        # The two same-type steps must move by revision ID, even after import.
        select_tools(manager, [0])
        manager._update_info(uid=wrapper.uid)

        def reorder(dialog):
            assert dialog.current_view.move_current(1)
            dialog.apply_button.click()

        accept_dialog(
            manager._provenance_edit_controller.open_reorder_dialog, accept_call=reorder
        )
        changed = graph.source_revision(wrapper.uid)
        assert graph.data(changed).attrs["order"] == "first"
        assert (
            graph.data(graph.source_revision(duplicate.uid)).attrs["order"] == "second"
        )
        assert graph.recorded_lineage(changed)[0].revision_id == source_revision
        assert graph.has_recipe(wrapper.uid)


def test_generation_save_copies_pending_tools_without_construction(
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
        child._tool_display_name = "Pending child"
        child_uid = add_source_childtool(manager, child, 0, show=False)
        child.hide()

        figure = _WorkspaceManagerReferenceFigureTool(
            data.rename("figure"),
            reference_uid=root_uid,
        )
        figure._tool_display_name = "Pending figure"
        figure_uid = manager.add_figuretool(figure, show=False)
        figure.hide()

        fname = tmp_path / "pending-toolwindow-source.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        child_node = manager._child_node(child_uid)
        figure_node = manager._child_node(figure_uid)
        assert child_node.pending_workspace_tool_payload is not None
        assert figure_node.pending_workspace_tool_payload is not None

        def _fail_from_dataset(cls, ds, *args, **kwargs):
            del cls, ds, args, kwargs
            pytest.fail("pending ToolWindow save should not construct the tool")

        monkeypatch.setattr(
            erlab.interactive.utils.ToolWindow,
            "from_dataset",
            classmethod(_fail_from_dataset),
        )

        saved = tmp_path / "pending-toolwindow-copy.itws"
        manager._workspace_controller.saving._save_workspace_document(saved)

        assert child_node.pending_workspace_tool_payload is not None
        assert figure_node.pending_workspace_tool_payload is not None
        with h5py.File(saved, "r") as h5_file:
            assert (
                _current_workspace_payload_path(
                    saved, f"0/childtools/{child_uid}"
                ).lstrip("/")
                in h5_file
            )
            assert (
                _current_workspace_payload_path(saved, f"figures/{figure_uid}").lstrip(
                    "/"
                )
                in h5_file
            )


def test_import_rebases_pending_tool_selection_before_save_as(
    tmp_path, manager_context
) -> None:
    source = tmp_path / "selection.itws"
    copied = tmp_path / "combined.itws"
    scan = xr.DataArray(np.arange(20.0).reshape(5, 4), dims=("x", "y"), name="scan")
    selected = scan.isel(x=slice(1, None))
    spec = full_data(IselOperation(kwargs={"x": slice(1, None)}))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        original_uid = manager._node_for_target(0).uid
        child = _AddedTimeChildTool(selected)
        child.set_script_inputs(
            (
                ScriptInput(
                    name="counts",
                    data_role="source",
                    source_spec=spec.model_dump(mode="json"),
                ),
            ),
            primary_input="counts",
        )
        manager.add_childtool(child, script_inputs={"counts": 0}, show=False)
        manager._workspace_controller.saving._save_workspace_document(source)

    with manager_context() as manager:
        # The same ID already belongs to a different scan with the same shape.
        manager.add_imagetool(
            itool(scan + 100, manager=False, execute=False),
            uid=original_uid,
            show=False,
        )
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            source, replace=False, associate=False, mark_dirty=True, select=False
        )
        parent = manager._node_for_target(1)
        assert parent.uid != original_uid
        (child_uid,) = parent._childtool_indices
        node = manager._child_node(child_uid)
        assert node.pending_workspace_tool_payload is not None
        assert node.tool_script_inputs[0].node_uid == parent.uid
        controller.saving._save_workspace_document(copied)
        assert node.pending_workspace_tool_payload is not None
        attrs = _current_workspace_payload_attrs(copied, f"1/childtools/{child_uid}")
        references = json.loads(attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR])
        reference = references[_persistence_constants.SAVED_TOOL_DATA_NAME]
        assert "input_name" not in reference
        assert reference["node_uid"] == parent.uid
        assert reference["node_snapshot_token"] == parent.source_snapshot_token
        assert reference["data_role"] == "source"
        assert reference["source_spec"] == spec.model_dump(mode="json")

    source.unlink()
    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            copied, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager.get_childtool(child_uid)
        assert restored.primary_input == "counts"
        xr.testing.assert_identical(restored.tool_data, selected)


def test_generation_save_embeds_pending_tool_data_after_source_removal(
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
            dims=("x", "y"),
            coords={"x": np.arange(5), "y": np.arange(5)},
            name="source",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root_uid = manager._tool_graph.root_wrappers[0].uid

        figure_uid = manager.add_figuretool(
            _WorkspaceManagerReferenceFigureTool(
                data.rename("figure"), reference_uid=root_uid
            ),
            show=False,
        )
        fname = tmp_path / "removed-pending-reference.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        figure_node = manager._child_node(figure_uid)
        assert figure_node.pending_workspace_tool_payload is not None
        manager.remove_imagetool(0)

        assert _request_workspace_save_and_wait(qtbot, manager)
        assert figure_node.pending_workspace_tool_payload is None
        figure = manager.get_childtool(figure_uid)
        xr.testing.assert_identical(figure.tool_data, data.rename("figure"))

        with h5py.File(fname, "r") as h5_file:
            payload = h5_file[
                _current_workspace_payload_path(fname, f"figures/{figure_uid}")
            ]
            assert _persistence_constants.SAVED_TOOL_DATA_NAME in payload
            assert _persistence_constants.TOOL_DATA_REFERENCES_ATTR not in payload.attrs

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager.get_childtool(figure_uid)
        xr.testing.assert_identical(restored.tool_data, data.rename("figure"))


def test_generation_save_detaches_pending_figure_composer_from_removed_source(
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
            dims=("x", "y"),
            coords={"x": np.arange(5), "y": np.arange(5)},
            name="source",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        figure_uid = manager.create_figure_from_targets((0,), show=False)

        fname = tmp_path / "removed-figure-composer-source.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        figure_node = manager._child_node(figure_uid)
        assert figure_node.pending_workspace_tool_payload is not None
        manager.remove_imagetool(0)

        assert _request_workspace_save_and_wait(qtbot, manager)
        figure = manager.get_childtool(figure_uid)
        xr.testing.assert_identical(figure.tool_data, data)

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager.get_childtool(figure_uid)
        xr.testing.assert_identical(restored.tool_data, data)
        assert all(source.node_uid is None for source in restored.tool_status.sources)


def test_hidden_toolwindow_with_missing_saved_class_is_skipped(
    qtbot,
    monkeypatch,
    accept_dialog,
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

        child = _AddedTimeChildTool(data)
        child_uid = add_source_childtool(manager, child, 0, show=False)
        child.hide()

        fname = tmp_path / "missing-hidden-tool-class.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        with _edit_current_workspace_payload_attrs(
            fname, f"0/childtools/{child_uid}"
        ) as attrs:
            attrs["tool_cls_qualname"] = (
                "erlab.interactive._missing_tool_module:MissingTool"
            )

        skipped: list[tuple[str | None, Exception]] = []
        original_record = (
            manager._workspace_controller.loading._record_skipped_workspace_node
        )

        def _record_skipped(node_path: str | None, exc: Exception) -> None:
            skipped.append((node_path, exc))
            original_record(node_path, exc)

        monkeypatch.setattr(
            manager._workspace_controller.loading,
            "_record_skipped_workspace_node",
            _record_skipped,
        )

        loaded: list[bool] = []
        accept_dialog(
            lambda: loaded.append(
                manager._workspace_controller.loading._load_workspace_file(
                    fname,
                    replace=True,
                    associate=True,
                    mark_dirty=False,
                    select=False,
                )
            )
        )
        assert loaded == [True]
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        assert child_uid not in manager._tool_graph.nodes
        assert skipped
        assert skipped[0][0] == f"0/childtools/{child_uid}"
        assert isinstance(skipped[0][1], TypeError)


def test_pending_toolwindow_legacy_binding_is_materialized_by_saved_input_decoder(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(6.0).reshape(2, 3), dims=("x", "y"), name="source"
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root_node = manager._tool_graph.root_wrappers[0]
        binding = ImageToolSelectionSourceBinding(
            selection_mode="isel",
            selection_indexers={"x": 0},
            transpose_dims=("y",),
            squeeze=True,
        )
        attrs = {
            _persistence_constants.TOOL_SOURCE_BINDING_ATTR: json.dumps(
                binding.model_dump(mode="json")
            ),
            _persistence_constants.TOOL_SOURCE_STATE_ATTR: b"stale",
            _persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR: True,
        }

        loader = manager._workspace_controller.loading
        deferred = loader._workspace_tool_dataset_with_canonical_inputs(
            xr.Dataset(attrs=attrs),
            parent_target=0,
        )
        script_inputs = parse_script_inputs(
            deferred.attrs[_persistence_constants.TOOL_SCRIPT_INPUTS_ATTR]
        )
        assert len(script_inputs) == 1
        assert script_inputs[0].data_role == "displayed"
        assert script_inputs[0].node_uid == root_node.uid
        assert script_inputs[0].node_snapshot_token == root_node.snapshot_token
        assert script_inputs[0].source_spec is None
        assert _persistence_constants.TOOL_SOURCE_BINDING_ATTR in deferred.attrs

        assert bool(
            deferred.attrs.get(_persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR)
        )
        assert loader._workspace_tool_source_state_from_attrs(deferred.attrs) == "stale"

        source_parent_data, _resolver = loader._workspace_tool_restore_references(
            deferred,
            parent_target=0,
        )
        materialized_inputs, primary_input = (
            erlab.interactive.utils.ToolWindow._saved_script_input_metadata(
                deferred.attrs,
                source_parent_data=source_parent_data,
            )
        )
        assert primary_input == "data"
        assert materialized_inputs[0].data_role == "displayed"
        assert materialized_inputs[0].node_uid == root_node.uid
        assert materialized_inputs[0].node_snapshot_token == root_node.snapshot_token
        source_spec = materialized_inputs[0].parsed_source_spec()
        assert source_spec is not None
        xr.testing.assert_identical(source_spec.apply(data), data.isel(x=0))

        invalid_attrs = dict(deferred.attrs)
        invalid_attrs[_persistence_constants.TOOL_SOURCE_STATE_ATTR] = "not-valid"
        assert loader._workspace_tool_source_state_from_attrs(invalid_attrs) == "fresh"


def test_legacy_toolwindow_reload_applies_source_spec_once(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source_path = tmp_path / "legacy-toolwindow-source.nc"
    data = xr.DataArray(np.arange(5.0), dims="x", name="source")
    data.to_netcdf(source_path)
    parent_provenance = _workspace_test_file_spec(source_path)
    source_spec = full_data(IselOperation(kwargs={"x": slice(1, None)}))
    resolved = source_spec.apply(data)
    legacy_input_provenance = compose_display_provenance(
        parent_provenance,
        source_spec,
        parent_data=data,
    )
    assert legacy_input_provenance is not None

    legacy_tool = _AddedTimeChildTool(resolved)
    qtbot.addWidget(legacy_tool)
    legacy_ds = legacy_tool.to_dataset()
    legacy_ds.attrs[_persistence_constants.TOOL_SOURCE_SPEC_ATTR] = json.dumps(
        source_spec.model_dump(mode="json")
    )
    legacy_ds.attrs[_persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR] = (
        json.dumps(legacy_input_provenance.model_dump(mode="json"))
    )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(
            root,
            show=False,
            provenance_spec=parent_provenance,
        )

        child_uid = manager._workspace_controller.loading._load_workspace_tool_dataset(
            legacy_ds,
            parent_target=0,
        )
        assert isinstance(child_uid, str)
        child = manager._child_node(child_uid)
        assert child.tool_window is not None
        script_input = child.tool_window.script_inputs[0]
        fallback = script_input.resolved_provenance_spec()
        assert fallback == compose_full_provenance(parent_provenance, source_spec)

        monkeypatch.setattr(
            manager._lineage_controller,
            "_authorize_provenance_execution",
            lambda *_args, **_kwargs: pytest.fail(
                "file fallback must not request code authorization"
            ),
        )
        child.tool_window.set_script_inputs(
            (script_input.model_copy(update={"node_uid": "removed-parent"}),),
            primary_input=child.tool_window.primary_input,
            auto_update=child.tool_window.source_auto_update,
            state="stale",
        )
        assert manager._lineage_controller._refresh_tool_inputs(
            child_uid,
            allow_recorded=True,
        )

        xr.testing.assert_identical(child.tool_window.tool_data, resolved)
        assert child.tool_window.script_inputs[0].parsed_source_spec() == source_spec
        assert manager._lineage_controller._refresh_tool_inputs(
            child_uid,
            allow_recorded=True,
        )
        xr.testing.assert_identical(child.tool_window.tool_data, resolved)


def test_legacy_toolwindow_input_provenance_binds_live_parent(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(np.arange(5.0), dims="x", name="source")
    input_provenance = full_data().to_replay_spec()
    legacy_tool = _AddedTimeChildTool(data)
    qtbot.addWidget(legacy_tool)
    legacy_ds = legacy_tool.to_dataset()
    legacy_ds.attrs[_persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR] = (
        json.dumps(input_provenance.model_dump(mode="json"))
    )
    legacy_ds.attrs[_persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR] = True
    legacy_ds.attrs[_persistence_constants.TOOL_SOURCE_STATE_ATTR] = "fresh"

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root_node = manager._node_for_target(0)

        child_uid = manager._workspace_controller.loading._load_workspace_tool_dataset(
            legacy_ds,
            parent_target=0,
        )
        child = manager._child_node(child_uid)
        assert child.tool_window is not None
        script_input = child.tool_window.script_inputs[0]
        assert script_input.node_uid == root_node.uid
        assert script_input.node_snapshot_token == root_node.snapshot_token
        assert script_input.parsed_provenance_spec() == input_provenance

        updated = data + 10.0
        with qtbot.wait_signal(manager._sigDataReplaced):
            erlab.interactive.imagetool.manager.replace_data(0, updated)
        qtbot.wait_until(
            lambda: (
                child.tool_window is not None
                and child.tool_window.tool_data.identical(updated)
            ),
            timeout=5000,
        )
        assert child.tool_window.source_state == "fresh"


def test_manager_duplicate_pending_memory_uses_saved_payload(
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

        fname = tmp_path / "duplicate-hidden-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload is not None

        duplicate_index = manager.duplicate_imagetool(0)

        assert wrapper.pending_workspace_memory_payload is None
        duplicated = manager.get_imagetool(duplicate_index).slicer_area
        assert_numpy_backed(duplicated._data)
        np.testing.assert_array_equal(duplicated._data.values, data.values)


def test_manager_duplicate_pending_child_tool_uses_saved_payload(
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
            dims=("x", "y"),
            name="source",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        child_data = (data + 10.0).rename("child")
        child = _AddedTimeChildTool(child_data)
        child.tool_status = child.StateModel(value=7)
        child_uid = add_source_childtool(
            manager, child, 0, show=False, note="pending child note"
        )
        child.hide()

        fname = tmp_path / "duplicate-hidden-child-tool.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        root_node = manager._tool_graph.root_wrappers[0]
        child_node = manager._child_node(child_uid)
        assert root_node.pending_workspace_memory_payload is not None
        assert child_node.pending_workspace_tool_payload is not None
        assert child_node.tool_window is None

        duplicate_uid = manager.duplicate_childtool(child_uid)

        assert root_node.pending_workspace_memory_payload is not None
        assert child_node.pending_workspace_tool_payload is None
        loaded_child = child_node.tool_window
        assert isinstance(loaded_child, _AddedTimeChildTool)
        duplicate_node = manager._child_node(duplicate_uid)
        duplicate = duplicate_node.tool_window
        assert isinstance(duplicate, _AddedTimeChildTool)
        xr.testing.assert_identical(duplicate.tool_data, loaded_child.tool_data)
        assert duplicate.tool_status == loaded_child.tool_status
        assert duplicate_node.parent_uid == root_node.uid
        assert duplicate_node.note == "pending child note"
        assert duplicate_uid in manager._workspace_state.dirty_added
        assert child_uid not in manager._workspace_state.dirty_added


def test_manager_duplicate_pending_mixed_subtree_is_complete(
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
            dims=("x", "y"),
            name="root",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        image_data = (data + 10.0).rename("image child")
        image_child = itool(image_data, manager=False, execute=False)
        assert isinstance(image_child, erlab.interactive.imagetool.ImageTool)
        image_uid = manager.add_imagetool_child(image_child, 0, show=False)

        tool_data = (data + 20.0).rename("tool child")
        tool_child = _AddedTimeChildTool(tool_data)
        tool_child.tool_status = tool_child.StateModel(value=9)
        tool_uid = add_source_childtool(manager, tool_child, 0, show=False)

        for window in (root, image_child, tool_child):
            window.hide()
        fname = tmp_path / "duplicate-pending-mixed-subtree.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        original_root = manager._tool_graph.root_wrappers[0]
        original_image = manager._child_node(image_uid)
        original_tool = manager._child_node(tool_uid)
        assert original_root.pending_workspace_memory_payload is not None
        assert original_image.pending_workspace_memory_payload is not None
        assert original_tool.pending_workspace_tool_payload is not None

        duplicate_index = manager.duplicate_imagetool(0)

        assert isinstance(duplicate_index, int)
        assert manager.ntools == 2
        assert len(manager._tool_graph.nodes) == 6
        assert original_root.pending_workspace_memory_payload is None
        assert original_image.pending_workspace_memory_payload is None
        assert original_tool.pending_workspace_tool_payload is None

        duplicate_root = manager._tool_graph.root_wrappers[duplicate_index]
        assert len(duplicate_root._childtool_indices) == 2
        duplicate_children = [
            manager._child_node(uid) for uid in duplicate_root._childtool_indices
        ]
        duplicate_image = next(node for node in duplicate_children if node.is_imagetool)
        duplicate_tool_node = next(
            node for node in duplicate_children if not node.is_imagetool
        )
        original_root_tool = manager.get_imagetool(0)
        original_image_tool = manager.get_imagetool(original_image.uid)
        xr.testing.assert_identical(
            manager.get_imagetool(duplicate_index).slicer_area.data,
            original_root_tool.slicer_area.data,
        )
        xr.testing.assert_identical(
            manager.get_imagetool(duplicate_image.uid).slicer_area.data,
            original_image_tool.slicer_area.data,
        )
        loaded_tool = original_tool.tool_window
        assert isinstance(loaded_tool, _AddedTimeChildTool)
        duplicate_tool = duplicate_tool_node.tool_window
        assert isinstance(duplicate_tool, _AddedTimeChildTool)
        xr.testing.assert_identical(duplicate_tool.tool_data, loaded_tool.tool_data)
        assert duplicate_tool.tool_status == loaded_tool.tool_status
        assert set(manager._tool_graph.subtree_uids(duplicate_root.uid)) <= (
            manager._workspace_state.dirty_added
        )
        assert {
            original_root.uid,
            original_image.uid,
            original_tool.uid,
        }.isdisjoint(manager._workspace_state.dirty_added)


def test_manager_promote_pending_child_memory_uses_saved_payload(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        replay_source = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(5)},
            name="root",
        )
        root_provenance = full_data(
            AssignAttrsOperation(attrs={"root_step": "first"}),
            AssignAttrsOperation(attrs={"root_step": "second"}),
        )
        root_data = root_provenance.apply(replay_source)
        child_source_spec = full_data(AssignAttrsOperation(attrs={"child_step": True}))
        child_data = child_source_spec.apply(root_data)

        root = itool(root_data, manager=False, execute=False)
        child = itool(child_data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        assert isinstance(child, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(
            root,
            show=False,
            provenance_spec=root_provenance,
            replay_source_data=replay_source,
        )
        child_uid = manager.add_imagetool_child(
            child,
            0,
            show=False,
            source_spec=child_source_spec,
        )
        root.hide()
        child.hide()

        fname = tmp_path / "promote-child-hidden-memory.itws"
        _save_legacy_generation(manager, fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        child_node = manager._child_node(child_uid)
        root_node = manager._tool_graph.root_wrappers[0]
        assert child_node.pending_workspace_memory_payload is not None
        assert root_node.pending_workspace_memory_payload is not None
        graph = manager._operations.graph
        source_revision = graph.recorded_lineage(graph.source_revision(root_node.uid))[
            0
        ].revision_id

        with monkeypatch.context() as patch:
            patch.setattr(
                root_node, "materialize_pending_workspace_payload", lambda: False
            )
            promoted_index = manager.promote_child_imagetool(child_uid)
        assert root_node.pending_workspace_memory_payload is not None
        promoted = manager.get_imagetool(promoted_index).slicer_area
        promoted_node = manager._tool_graph.root_wrappers[promoted_index]

        assert promoted_node.pending_workspace_memory_payload is None
        xr.testing.assert_identical(promoted._data, child_data)
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(source_revision).compute(),
            replay_source,
        )
        assert promoted_node.provenance_spec is not None
        select_tools(manager, [promoted_index])
        manager._update_info(uid=promoted_node.uid)
        # The promoted child follows the root. Its only operation cannot
        # be moved into the root's two-step history.
        assert not manager._provenance_edit_controller.can_reorder_steps()[0]
        assert graph.followed_entries(promoted_node.uid) == {root_node.uid}
        xr.testing.assert_identical(
            graph.data(graph.source_revision(promoted_node.uid)), child_data
        )


def test_manager_save_as_rebinds_live_tool_reference_dataset(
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

        source = tmp_path / "reference-source.itws"
        target = tmp_path / "reference-target.itws"
        manager._workspace_controller.saving._save_workspace_document(source)
        assert manager._workspace_controller.loading._load_workspace_file(
            source, replace=True, associate=True, mark_dirty=False, select=False
        )
        loaded_wrapper = manager._tool_graph.root_wrappers[0]
        assert loaded_wrapper.pending_workspace_memory_payload is not None

        loaded_figure = manager.get_childtool(figure_uid)
        assert isinstance(loaded_figure, _WorkspaceManagerReferenceFigureTool)
        source_paths = workspace_arrays.dataarray_source_paths(loaded_figure.tool_data)
        assert str(source.resolve()) in source_paths

        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: target,
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)

        rebound_paths = workspace_arrays.dataarray_source_paths(loaded_figure.tool_data)
        assert str(target.resolve()) in rebound_paths
        assert str(source.resolve()) not in rebound_paths
        assert loaded_wrapper.pending_workspace_memory_payload == (
            target.resolve(),
            _current_workspace_payload_path(target).lstrip("/"),
        )
        np.testing.assert_array_equal(loaded_figure.tool_data.values, data.values)
        lock = workspace_storage._acquire_workspace_document_lock(source)
        lock.unlock()
        with pytest.raises(BlockingIOError):
            workspace_storage._acquire_workspace_document_lock(target)


def test_manager_save_as_rebinds_external_lazy_tool_data(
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

        source = tmp_path / "external-tool-source.itws"
        target = tmp_path / "external-tool-target.itws"
        external_path = tmp_path / "external-tool-data.h5"
        manager._workspace_controller.saving._save_workspace_document(source)
        assert manager._workspace_controller.loading._load_workspace_file(
            source, replace=True, associate=True, mark_dirty=False, select=False
        )
        loaded_figure = manager.get_childtool(figure_uid)
        assert isinstance(loaded_figure, _WorkspaceManagerReferenceFigureTool)

        external_data = data + 100.0
        xr.DataTree.from_dict(
            {"0/imagetool": external_data.to_dataset(name="data")}
        ).to_netcdf(external_path, engine="h5netcdf", invalid_netcdf=True)
        external = _open_external_lazy_hdf5_imagetool_data(external_path)
        try:
            loaded_figure.update_inputs({"data": external + 0.0})
            manager._workspace_controller._mark_node_data_dirty(figure_uid)
            monkeypatch.setattr(
                manager._workspace_controller,
                "_workspace_save_dialog",
                lambda **_kwargs: target,
            )

            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
            rebound = loaded_figure.tool_data
            assert workspace_arrays.dataarray_source_paths(rebound) == (
                str(target.resolve()),
            )
        finally:
            external.close()
        xr.backends.file_manager.FILE_CACHE.clear()
        external_path.unlink()
        assert _compute_first_value(rebound) == 100.0


def test_full_save_binding_refresh_skips_in_memory_tool_data(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(9.0).reshape((3, 3)), dims=("x", "y"))
        figure_uid = manager.add_figuretool(_WorkspaceSweepFigureTool(data), show=False)
        figure = manager.get_childtool(figure_uid)
        monkeypatch.setattr(
            figure,
            "to_dataset",
            lambda: pytest.fail("In-memory tool data must stay on the fast path"),
        )
        monkeypatch.setattr(
            workspace_arrays,
            "open_workspace_dataset",
            lambda *_args, **_kwargs: pytest.fail(
                "In-memory tool data must not be reopened after a full save"
            ),
        )

        manager._workspace_controller._refresh_workspace_tool_data_after_full_save(
            None,
            tmp_path / "saved.itws",
            exclude_data_uids=frozenset(),
            source_snapshot=[],
        )

        xr.testing.assert_identical(figure.tool_data, data)


def test_manager_save_as_rebinds_new_external_lazy_figure_data(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    external_path = tmp_path / "new-figure-data.h5"
    target = tmp_path / "new-figure-target.itws"
    data = xr.DataArray(np.arange(9.0).reshape((3, 3)), dims=("x", "y"))
    xr.DataTree.from_dict({"0/imagetool": data.to_dataset(name="data")}).to_netcdf(
        external_path, engine="h5netcdf", invalid_netcdf=True
    )
    external = _open_external_lazy_hdf5_imagetool_data(external_path)
    try:
        with manager_context() as manager:
            qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
            figure_uid = manager.add_figuretool(
                _WorkspaceSweepFigureTool(external + 0.0), show=False
            )
            node = manager._node_for_target(figure_uid)
            assert node._workspace_reference_datasets == {}
            monkeypatch.setattr(
                manager._workspace_controller,
                "_workspace_save_dialog",
                lambda **_kwargs: target,
            )

            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
            figure = manager.get_childtool(figure_uid)
            rebound = figure.tool_data
            assert workspace_arrays.dataarray_source_paths(rebound) == (
                str(target.resolve()),
            )
            external.close()
            xr.backends.file_manager.FILE_CACHE.clear()
            external_path.unlink()
            assert _compute_first_value(rebound) == 0.0
    finally:
        external.close()


def test_resaving_tool_switches_between_references_and_embedded_data(
    manager_context, tmp_path
):
    path = tmp_path / "references.itws"
    data = xr.DataArray(np.arange(25.0).reshape(5, 5), dims=("x", "y"), name="source")
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        source = manager._tool_graph.root_wrappers[0].uid
        uid = manager.add_figuretool(
            _WorkspaceManagerReferenceFigureTool(data.copy(), reference_uid=source),
            show=False,
        )
        controller = manager._workspace_controller
        for reference in (source, None, source):
            # A metadata edit can change how the same values are stored.
            tool = manager.get_childtool(uid)
            tool._reference_uid = reference
            controller._mark_node_state_dirty(uid)
            controller.saving._save_workspace_document(path)
            assert controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            restored = manager.get_childtool(uid)
            xr.testing.assert_equal(restored.tool_data, data)
            refs = manager._node_for_target(uid)._workspace_tool_data_references
            assert (_persistence_constants.SAVED_TOOL_DATA_NAME in refs) == (
                reference is not None
            )


def test_manager_save_as_rebind_failure_keeps_old_live_references(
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
            name="source",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()
        wrapper = manager._tool_graph.root_wrappers[0]
        first_figure_uid = manager.add_figuretool(
            _WorkspaceManagerReferenceFigureTool(
                data.copy(deep=False), reference_uid=wrapper.uid
            ),
            show=False,
        )
        failing_figure_uid = manager.add_figuretool(
            _WorkspaceManagerReferenceFigureTool(
                data.copy(deep=False), reference_uid=wrapper.uid
            ),
            show=False,
        )

        source = tmp_path / "reference-failure-source.itws"
        target = tmp_path / "reference-failure-target.itws"
        manager._workspace_controller.saving._save_workspace_document(source)
        assert manager._workspace_controller.loading._load_workspace_file(
            source, replace=True, associate=True, mark_dirty=False, select=False
        )
        loaded_wrapper = manager._tool_graph.root_wrappers[0]
        first_figure = manager.get_childtool(first_figure_uid)
        failing_figure = manager.get_childtool(failing_figure_uid)
        assert isinstance(first_figure, _WorkspaceManagerReferenceFigureTool)
        assert isinstance(failing_figure, _WorkspaceManagerReferenceFigureTool)
        original_first_paths = workspace_arrays.dataarray_source_paths(
            first_figure.tool_data
        )
        original_failing_paths = workspace_arrays.dataarray_source_paths(
            failing_figure.tool_data
        )
        assert str(source.resolve()) in original_first_paths
        assert str(source.resolve()) in original_failing_paths
        first_node = manager._node_for_target(first_figure_uid)
        failing_node = manager._node_for_target(failing_figure_uid)
        original_first_reference_keys = tuple(first_node._workspace_reference_datasets)
        original_failing_reference_keys = tuple(
            failing_node._workspace_reference_datasets
        )

        def _fail_replace(_data_items, _ds) -> None:
            raise RuntimeError("replacement failed")

        errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            failing_figure, "_replace_persistence_data_items", _fail_replace
        )
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: errors.append((title, text)),
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: target,
        )
        manager._workspace_controller._mark_node_state_dirty(failing_figure_uid)

        assert not _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        assert errors[-1] == (
            "Workspace file saved but live references were not updated",
            "The workspace file was saved, but live tool data could not be "
            "updated to use the saved file. Reopen the workspace to continue "
            "from the saved version.",
        )
        assert manager._workspace_state.path == target.resolve()
        assert manager.is_workspace_modified
        assert loaded_wrapper.pending_workspace_memory_payload == (
            target.resolve(),
            _current_workspace_payload_path(target).lstrip("/"),
        )
        assert (
            workspace_arrays.dataarray_source_paths(first_figure.tool_data)
            == original_first_paths
        )
        assert (
            workspace_arrays.dataarray_source_paths(failing_figure.tool_data)
            == original_failing_paths
        )
        assert (
            tuple(first_node._workspace_reference_datasets)
            == original_first_reference_keys
        )
        assert (
            tuple(failing_node._workspace_reference_datasets)
            == original_failing_reference_keys
        )

        with pytest.raises(BlockingIOError):
            workspace_storage._acquire_workspace_document_lock(source)
        with pytest.raises(BlockingIOError):
            workspace_storage._acquire_workspace_document_lock(target)


def test_manager_compact_does_not_rebind_live_tool_reference_dataset(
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

        source = tmp_path / "reference-compact-failure-source.itws"
        manager._workspace_controller.saving._save_workspace_document(source)
        assert manager._workspace_controller.loading._load_workspace_file(
            source, replace=True, associate=True, mark_dirty=False, select=False
        )
        loaded_figure = manager.get_childtool(figure_uid)
        assert isinstance(loaded_figure, _WorkspaceManagerReferenceFigureTool)
        assert not manager.is_workspace_modified
        original_paths = workspace_arrays.dataarray_source_paths(
            loaded_figure.tool_data
        )

        def _fail_replace(_data_items, _ds) -> None:
            raise RuntimeError("replacement failed")

        errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            loaded_figure, "_replace_persistence_data_items", _fail_replace
        )
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: errors.append((title, text)),
        )
        monkeypatch.setattr(
            erlab.interactive.utils,
            "wait_dialog",
            lambda *args, **kwargs: contextlib.nullcontext(),
        )

        assert manager.compact_workspace()
        assert errors == []
        assert manager._workspace_state.path == source.resolve()
        assert not manager.is_workspace_modified
        assert workspace_arrays.dataarray_source_paths(loaded_figure.tool_data) == (
            original_paths
        )


def test_manager_save_as_does_not_revive_stale_live_tool_references(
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

        source = tmp_path / "stale-reference-source.itws"
        target = tmp_path / "stale-reference-target.itws"
        manager._workspace_controller.saving._save_workspace_document(source)
        assert manager._workspace_controller.loading._load_workspace_file(
            source, replace=True, associate=True, mark_dirty=False, select=False
        )
        loaded_figure = manager.get_childtool(figure_uid)
        assert isinstance(loaded_figure, _WorkspaceManagerReferenceFigureTool)
        assert str(source.resolve()) in workspace_arrays.dataarray_source_paths(
            loaded_figure.tool_data
        )

        loaded_figure._reference_uid = None
        manager._workspace_controller._mark_node_state_dirty(figure_uid)
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: target,
        )

        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        rebound_paths = workspace_arrays.dataarray_source_paths(loaded_figure.tool_data)
        assert str(target.resolve()) in rebound_paths
        assert str(source.resolve()) not in rebound_paths
        assert (
            manager._node_for_target(figure_uid)._workspace_tool_data_references == {}
        )
        np.testing.assert_array_equal(loaded_figure.tool_data.values, data.values)


def test_manager_save_as_repoints_imported_pending_payload(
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
            name="imported",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.hide()

        source = tmp_path / "import-source.itws"
        target = tmp_path / "import-target.itws"
        manager._workspace_controller.saving._save_workspace_document(source)
        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        base_data = xr.DataArray(np.arange(4.0).reshape((2, 2)), dims=["x", "y"])
        base_root = itool(base_data, manager=False, execute=False)
        assert isinstance(base_root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(base_root, show=False)
        base = tmp_path / "import-base.itws"
        manager._workspace_controller.saving._save_workspace_document(base)
        adopt_workspace_path(manager, base)
        manager._workspace_controller._mark_workspace_clean()

        assert manager._workspace_controller.loading._load_workspace_file(
            source, replace=False, associate=False, mark_dirty=True, select=False
        )
        wrapper = next(
            node
            for node in manager._tool_graph.root_wrappers.values()
            if node.pending_workspace_memory_payload is not None
        )
        assert wrapper.pending_workspace_memory_payload == (
            source.resolve(),
            _current_workspace_payload_path(source).lstrip("/"),
        )
        payload_path = manager._workspace_controller.saving._workspace_payload_path(
            wrapper.uid
        )
        node_path = payload_path.rsplit("/", maxsplit=1)[0]

        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: target,
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        assert wrapper.pending_workspace_memory_payload == (
            target.resolve(),
            _current_workspace_payload_path(target, node_path).lstrip("/"),
        )

        source.unlink()
        manager.show_imagetool(wrapper.index)
        qtbot.wait_until(lambda: manager.get_imagetool(wrapper.index).isVisible())
        np.testing.assert_array_equal(
            manager.get_imagetool(wrapper.index).slicer_area._data.values,
            data.values,
        )


@pytest.mark.parametrize("finish", ["save_as", "close"])
def test_import_retains_reachable_revision_checkpoint_source(
    qtbot, monkeypatch, tmp_path, manager_context, finish
) -> None:
    from erlab._provenance._model import ToolProvenanceSpec
    from erlab.interactive.imagetool.manager._workspace import (
        _storage as workspace_storage,
    )

    source_path = tmp_path / "revision-source.itws"
    target_path = tmp_path / "revision-copy.itws"
    data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])
    with manager_context() as manager:
        source = itool(data, manager=False, execute=False)
        manager.add_imagetool(source, show=False)
        source_node = manager._tool_graph.root_wrappers[0]
        historical_id = source_node.revision_id_for_role("source")
        captured_id = manager._provenance_revisions.add(
            data + 1, primary_revision_id=historical_id
        )
        spec = ToolProvenanceSpec(
            kind="script",
            start_label="Saved",
            active_name="data",
            primary_input="data",
            script_inputs=(
                ScriptInput(name="data", revision_id=captured_id, follow_source=False),
            ),
        )
        derived = itool(data + 1, manager=False, execute=False)
        manager.add_imagetool(derived, show=False, provenance_spec=spec)
        manager.remove_imagetool(source_node.index)
        manager._workspace_controller.saving._save_workspace_document(source_path)

    with manager_context() as manager:
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            source_path,
            replace=False,
            associate=False,
            mark_dirty=True,
            select=False,
        )
        node = next(iter(manager._tool_graph.root_wrappers.values()))
        assert source_path.resolve() in controller._workspace_sources
        assert historical_id not in manager._provenance_revisions._data
        assert captured_id not in manager._provenance_revisions._data
        with pytest.raises(BlockingIOError):
            workspace_storage._acquire_workspace_document_lock(source_path)

        if node.pending_workspace_payload is not None:
            assert controller.loading.pending._materialize_pending_workspace_payload(
                node
            )
        assert not frozenset(node._workspace_sources)
        assert source_path.resolve() in controller._workspace_sources
        assert historical_id not in manager._provenance_revisions._data
        assert captured_id not in manager._provenance_revisions._data
        with pytest.raises(BlockingIOError):
            workspace_storage._acquire_workspace_document_lock(source_path)

        if finish == "save_as":
            monkeypatch.setattr(
                controller, "_workspace_save_dialog", lambda **_kwargs: target_path
            )
            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
            for revision_id, expected in (
                (historical_id, data),
                (captured_id, data + 1),
            ):
                record = manager._provenance_revisions.get(revision_id)
                assert record.checkpoint.source.file_path == str(target_path)
                xr.testing.assert_equal(
                    manager._provenance_revisions.resolve_data(revision_id), expected
                )
        else:
            manager.remove_imagetool(node.index)
            qtbot.wait_until(lambda: manager.ntools == 0)

        assert source_path.resolve() not in controller._workspace_sources
        lock = workspace_storage._acquire_workspace_document_lock(source_path)
        lock.unlock()
