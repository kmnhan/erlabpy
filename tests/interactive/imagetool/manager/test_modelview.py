import collections
import contextlib
import json
import logging
import pathlib
import tempfile
import types
import typing
from collections.abc import Callable, Mapping

import numpy as np
import pydantic
import pytest
import xarray
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive._options.core
import erlab.interactive.imagetool.manager._base as manager_base
import erlab.interactive.imagetool.manager._dependency as manager_dependency
import erlab.interactive.imagetool.manager._io as manager_io
import erlab.interactive.imagetool.manager._wrapper as manager_wrapper
import erlab.interactive.imagetool.viewer_linking as imagetool_viewer_linking
import erlab.interactive.imagetool.viewer_state as imagetool_viewer_state
from erlab._provenance import ProvenanceGraph
from erlab._provenance._model import (
    FileDataSelection,
    ScriptInput,
    ToolProvenanceSpec,
    full_data,
    script,
)
from erlab._provenance._operations import GaussianFilterOperation, ScriptCodeOperation
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager import ImageToolManager, load_in_manager
from erlab.interactive.imagetool.manager._dependency import _ManagerDependencyTracker
from erlab.interactive.imagetool.manager._dialogs import (
    _LinkSettingsDialog,
    _NameFilterDialog,
)
from erlab.interactive.imagetool.manager._lineage import _LineageController
from erlab.interactive.imagetool.manager._metadata import _ManagerDetailsRefreshQueue
from erlab.interactive.imagetool.manager._modelview import (
    _FIGURE_SOURCE_MIME,
    _MAX_TEXT_WIDTH_CACHE_SIZE,
    _MIME,
    _ImageToolWrapperItemDelegate,
    _ImageToolWrapperItemModel,
    _RowBadge,
)
from erlab.interactive.imagetool.manager._node_change import _ManagedNodeChange
from erlab.interactive.imagetool.manager._tool_graph import _ManagerToolGraph
from erlab.interactive.imagetool.manager._wrapper import _ImageToolWrapper
from tests.interactive.imagetool.manager.helpers import (
    assert_nonempty_tooltip,
    click_tree_view_pos,
    metadata_detail_map,
    select_child_tool,
    select_tools,
)

logger = logging.getLogger(__name__)


def test_details_refresh_queue_ignores_superseded_idle_request(qtbot) -> None:
    idle_callbacks: list[Callable[[], None]] = []
    flushed: list[set[str]] = []
    parent = QtCore.QObject()
    queue = _ManagerDetailsRefreshQueue(
        parent,
        lambda pending: flushed.append(set(pending)),
        idle_scheduler=lambda _key, callback: idle_callbacks.append(callback),
    )
    queue.set_interval(1)

    queue.schedule("node")
    qtbot.wait_until(lambda: len(idle_callbacks) == 1)
    stale_callback = idle_callbacks.pop()

    queue.schedule("node")
    stale_callback()
    assert flushed == []
    assert queue.pending_uids == {"node"}

    qtbot.wait_until(lambda: len(idle_callbacks) == 1)
    idle_callbacks.pop()()

    assert flushed == [{"node"}]
    assert not queue.pending_uids

    direct_flushed: list[set[str]] = []
    direct_parent = QtCore.QObject()
    direct_queue = _ManagerDetailsRefreshQueue(
        direct_parent,
        lambda pending: direct_flushed.append(set(pending)),
    )
    direct_queue.set_interval(1)
    direct_queue.schedule("direct-node")
    qtbot.wait_until(lambda: direct_flushed == [{"direct-node"}])


def _dependency_tracker(graph: types.SimpleNamespace) -> _ManagerDependencyTracker:
    operations = ProvenanceGraph()
    return _ManagerDependencyTracker(
        typing.cast("_ManagerToolGraph", graph), operation_graph=lambda: operations
    )


def test_dependency_tracker_uses_tool_script_inputs() -> None:
    source = script(
        start_label="Source",
        seed_code="source = data",
        active_name="source",
    )
    dependent = script(
        start_label="Dependent",
        seed_code="derived = source",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="source",
                label="Source",
                node_uid="source-uid",
                provenance_spec=source,
            ),
        ),
    )

    class _PassiveNode:
        is_imagetool = False
        has_replay_source = False
        provenance_revision = 0
        tool_script_inputs = dependent.script_inputs

        @property
        def tool_window(self):
            pytest.fail("dependency tracking must not inspect the ToolWindow")

    graph = types.SimpleNamespace(nodes={"dependent-uid": _PassiveNode()})
    tracker = _dependency_tracker(graph)

    refs = tracker.refs_for_uid("dependent-uid")

    assert len(refs) == 1
    assert refs[0].node_uid == "source-uid"


def test_dependency_tracker_uses_model_owned_provenance_inputs() -> None:
    dependent = script(
        start_label="Dependent",
        seed_code="derived = source",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="source",
                label="Source",
                node_uid="source-uid",
            ),
        ),
    )
    node = types.SimpleNamespace(
        is_imagetool=False,
        has_replay_source=False,
        provenance_revision=0,
        tool_script_inputs=(),
        provenance_spec=dependent,
    )
    graph = types.SimpleNamespace(nodes={"dependent-uid": node})
    tracker = _dependency_tracker(graph)

    refs = tracker.refs_for_uid("dependent-uid")

    assert len(refs) == 1
    assert refs[0].node_uid == "source-uid"


def test_dependency_tracker_handles_cycles_and_missing_nodes() -> None:
    def node(*inputs: ScriptInput):
        return types.SimpleNamespace(
            is_imagetool=False,
            has_replay_source=False,
            provenance_revision=0,
            tool_script_inputs=inputs,
        )

    graph = types.SimpleNamespace(
        nodes={
            "first": node(
                ScriptInput(name="second", node_uid="second"),
                ScriptInput(name="missing", node_uid="missing"),
            ),
            "second": node(ScriptInput(name="first", node_uid="first")),
        }
    )
    tracker = _dependency_tracker(graph)

    assert not tracker.transitively_depends_on("first", "absent")


def test_dependency_tracker_indexes_dependents_and_caches_status() -> None:
    initial_snapshot = "snapshot-1"
    source_spec = script(
        start_label="Source",
        seed_code="source = data",
        active_name="source",
    )
    dependent_spec = script(
        start_label="Dependent",
        seed_code="derived = source",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="source",
                label="Source",
                node_uid="source-uid",
                node_snapshot_token=initial_snapshot,
                provenance_spec=source_spec,
            ),
        ),
    )
    snapshot = [initial_snapshot]
    snapshot_calls: list[str] = []

    def _snapshot_token_for_role(role: str) -> str:
        snapshot_calls.append(role)
        return snapshot[0]

    source_node = types.SimpleNamespace(
        is_imagetool=True,
        tool_window=None,
        tool_script_inputs=(),
        provenance_spec=None,
        provenance_revision=0,
        snapshot_token_for_role=_snapshot_token_for_role,
    )
    dependent_node = types.SimpleNamespace(
        is_imagetool=True,
        has_replay_source=False,
        tool_window=None,
        tool_script_inputs=(),
        provenance_spec=dependent_spec,
        provenance_revision=0,
    )
    graph = types.SimpleNamespace(
        nodes={
            "source-uid": source_node,
            "dependent-uid": dependent_node,
        }
    )
    tracker = _dependency_tracker(graph)
    tracker.note_uid("source-uid")
    tracker.note_uid("dependent-uid")

    assert tracker.status_for_uid("dependent-uid") == "current"
    assert tracker.status_for_uid("dependent-uid") == "current"
    assert snapshot_calls == ["displayed"]

    snapshot[0] = "snapshot-2"
    assert tracker.dependent_uids("source-uid") == ["dependent-uid"]
    assert tracker.status_for_uid("dependent-uid") == "changed"
    assert snapshot_calls == ["displayed", "displayed"]

    graph.nodes.pop("source-uid")
    tracker.clear_uid("source-uid")
    assert tracker.dependent_uids("source-uid") == ["dependent-uid"]
    assert tracker.status_for_uid("dependent-uid") == "missing"

    snapshot[0] = initial_snapshot
    graph.nodes["source-uid"] = source_node
    tracker.note_uid("source-uid")
    assert tracker.status_for_uid("dependent-uid") == "current"

    tracker.queue_source_refresh("blocker-uid", "dependent-uid")
    tracker.clear_uid("dependent-uid")
    assert not tracker._pending_source_refresh_targets

    tracker._source_uids_by_dependent["orphan-dependent"] = {"orphan-source"}
    tracker._remove_reverse_refs("orphan-dependent")


def test_dependency_tracker_discards_failed_refresh_chain() -> None:
    graph = types.SimpleNamespace(nodes={})
    tracker = _dependency_tracker(graph)
    tracker.queue_source_refresh("upstream", "failed")
    tracker.queue_source_refresh("failed", "child")
    tracker.queue_source_refresh("child", "grandchild")
    tracker.queue_source_refresh("other-upstream", "grandchild")
    tracker.queue_source_refresh("unrelated", "kept")

    tracker.discard_source_refresh_chain("failed")

    assert not tracker.source_refresh_queued("upstream", "failed")
    assert not tracker.source_refresh_queued("failed", "child")
    assert not tracker.source_refresh_queued("child", "grandchild")
    assert not tracker.source_refresh_queued("other-upstream", "grandchild")
    assert tracker.source_refresh_queued("unrelated", "kept")


def test_dependency_tracker_drops_missing_uid_from_pending_index() -> None:
    node = types.SimpleNamespace(
        is_imagetool=True,
        tool_window=None,
        provenance_spec=None,
        provenance_revision=0,
    )
    graph = types.SimpleNamespace(nodes={"removed-uid": node})
    tracker = _dependency_tracker(graph)
    tracker.note_uid("removed-uid")

    graph.nodes.pop("removed-uid")

    assert tracker.refs_for_uid("removed-uid") == ()
    assert not tracker._unindexed_uids


def test_dependency_tracker_cache_follows_node_identity_and_revision(
    monkeypatch,
) -> None:
    def _dependent_spec(source_uid: str) -> ToolProvenanceSpec:
        return script(
            start_label="Dependent",
            seed_code="derived = source",
            active_name="derived",
            script_inputs=(
                ScriptInput(
                    name="source",
                    label="Source",
                    node_uid=source_uid,
                ),
            ),
        )

    node = types.SimpleNamespace(
        is_imagetool=True,
        has_replay_source=False,
        tool_window=None,
        tool_script_inputs=(),
        provenance_spec=_dependent_spec("source-a"),
        provenance_revision=0,
    )
    graph = types.SimpleNamespace(nodes={"dependent": node})
    tracker = _dependency_tracker(graph)
    ref_scans = 0
    original_refs = manager_dependency.script_inputs_dependency_refs

    def _record_refs(script_inputs, **kwargs):
        nonlocal ref_scans
        ref_scans += 1
        return original_refs(script_inputs, **kwargs)

    monkeypatch.setattr(
        manager_dependency,
        "script_inputs_dependency_refs",
        _record_refs,
    )

    assert tracker.refs_for_uid("dependent")[0].node_uid == "source-a"
    assert tracker.refs_for_uid("dependent")[0].node_uid == "source-a"
    assert ref_scans == 1

    node.provenance_spec = _dependent_spec("source-b")
    node.provenance_revision += 1
    assert tracker.refs_for_uid("dependent")[0].node_uid == "source-b"
    assert ref_scans == 2

    replacement = types.SimpleNamespace(
        is_imagetool=True,
        has_replay_source=False,
        tool_window=None,
        tool_script_inputs=(),
        provenance_spec=_dependent_spec("source-c"),
        provenance_revision=node.provenance_revision,
    )
    graph.nodes["dependent"] = replacement
    assert tracker.refs_for_uid("dependent")[0].node_uid == "source-c"
    assert ref_scans == 3


def test_dependency_tracker_does_not_scan_all_nodes_for_dependents() -> None:
    class _NoIterationDict(dict[str, object]):
        def __iter__(self):
            pytest.fail("dependent lookup must not scan all manager nodes")

    source_spec = script(
        start_label="Source",
        seed_code="source = data",
        active_name="source",
    )
    dependent_spec = script(
        start_label="Dependent",
        seed_code="derived = source",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="source",
                label="Source",
                node_uid="source-uid",
                provenance_spec=source_spec,
            ),
        ),
    )
    nodes = _NoIterationDict(
        {
            "source-uid": types.SimpleNamespace(
                is_imagetool=True,
                has_replay_source=False,
                tool_window=None,
                tool_script_inputs=(),
                provenance_spec=source_spec,
                provenance_revision=0,
            ),
            "dependent-b": types.SimpleNamespace(
                is_imagetool=True,
                has_replay_source=False,
                tool_window=None,
                tool_script_inputs=(),
                provenance_spec=dependent_spec,
                provenance_revision=0,
            ),
            "unrelated": types.SimpleNamespace(
                is_imagetool=True,
                has_replay_source=False,
                tool_window=None,
                tool_script_inputs=(),
                provenance_spec=None,
                provenance_revision=0,
            ),
            "dependent-a": types.SimpleNamespace(
                is_imagetool=True,
                has_replay_source=False,
                tool_window=None,
                tool_script_inputs=(),
                provenance_spec=dependent_spec,
                provenance_revision=0,
            ),
        }
    )
    graph = types.SimpleNamespace(nodes=nodes)
    tracker = _dependency_tracker(graph)
    for uid in ("source-uid", "dependent-b", "unrelated", "dependent-a"):
        tracker.note_uid(uid)

    assert tracker.dependent_uids("source-uid") == [
        "dependent-b",
        "dependent-a",
    ]
    assert tracker.dependent_uids("source-uid") == [
        "dependent-b",
        "dependent-a",
    ]


def test_tool_graph_structural_mutation_helpers_update_caches() -> None:
    class _ParentNode:
        def __init__(self) -> None:
            self._childtool_indices: list[str] = []
            self._childtools: dict[str, QtWidgets.QWidget] = {}

        def add_child_reference(
            self, uid: str, window: QtWidgets.QWidget | None
        ) -> None:
            if uid not in self._childtool_indices:
                self._childtool_indices.append(uid)
            if window is not None:
                self._childtools[uid] = window

        def remove_child_reference(self, uid: str) -> None:
            self._childtool_indices.remove(uid)
            self._childtools.pop(uid, None)

    node_changes: list[tuple[str | None, _ManagedNodeChange]] = []
    graph = _ManagerToolGraph(lambda uid, change: node_changes.append((uid, change)))
    parent = _ParentNode()
    graph.nodes["parent"] = typing.cast("_ImageToolWrapper", parent)

    generation = graph.structure_generation
    graph.add_child_reference("parent", "child", None)
    assert graph.structure_generation == generation + 1
    graph.add_child_reference("parent", "child", None)
    assert graph.structure_generation == generation + 1

    graph.remove_child_references("parent", ("missing", "child"))
    assert parent._childtool_indices == []

    child_uids = ["first", "second"]
    childtools = {"first": typing.cast("QtWidgets.QWidget", object())}
    graph.replace_child_references("parent", child_uids, childtools)
    child_uids.clear()
    childtools.clear()
    assert parent._childtool_indices == ["first", "second"]
    assert set(parent._childtools) == {"first"}

    child_order = ["second", "first"]
    graph.replace_child_order("parent", child_order)
    child_order.reverse()
    assert parent._childtool_indices == ["second", "first"]

    graph.remove_child_references("parent", ("second",))
    assert parent._childtool_indices == ["first"]

    figure = types.SimpleNamespace(
        uid="figure",
        is_imagetool=False,
        tool_window=types.SimpleNamespace(manager_collection="figures"),
    )
    graph.register_figure(typing.cast("typing.Any", figure))
    assert graph.is_figure_uid("figure")
    assert graph.nimagetools == 0

    child_window = object()
    child = types.SimpleNamespace(
        uid="child",
        parent_uid="parent",
        is_imagetool=True,
        window=child_window,
        tool_window=None,
    )
    graph.register_child(typing.cast("typing.Any", child))
    generation = graph.structure_generation
    assert graph.nimagetools == 1
    assert parent._childtools["child"] is child_window

    replacement_window = object()
    child.window = replacement_window
    graph.update_node_window_reference(typing.cast("typing.Any", child))
    assert parent._childtools["child"] is replacement_window
    assert graph.nimagetools == 1
    assert graph.structure_generation == generation

    child.window = None
    graph.update_node_window_reference(typing.cast("typing.Any", child))
    assert "child" not in parent._childtools

    invalid_child = types.SimpleNamespace(
        uid="invalid-child",
        tool_window=types.SimpleNamespace(manager_collection="figures"),
    )
    with pytest.raises(ValueError, match="register_figure"):
        graph.register_child(typing.cast("typing.Any", invalid_child))

    invalid_figure = types.SimpleNamespace(
        uid="invalid-figure",
        is_imagetool=False,
        tool_window=types.SimpleNamespace(manager_collection="tools"),
    )
    with pytest.raises(ValueError, match="figure tools"):
        graph.register_figure(typing.cast("typing.Any", invalid_figure))

    change_count = len(node_changes)
    presentation_change_count = sum(
        bool(change & _ManagedNodeChange.PRESENTATION) for _uid, change in node_changes
    )
    graph.notify_node_change("missing", _ManagedNodeChange.PRESENTATION)
    assert len(node_changes) == change_count

    graph.notify_node_change("child", _ManagedNodeChange.DEPENDENCY_INDEX)
    assert node_changes[-1] == ("child", _ManagedNodeChange.DEPENDENCY_INDEX)

    graph.notify_node_change("child", _ManagedNodeChange.PRESENTATION)
    assert node_changes[-1] == ("child", _ManagedNodeChange.PRESENTATION)
    assert (
        sum(
            bool(change & _ManagedNodeChange.PRESENTATION)
            for _uid, change in node_changes
        )
        == presentation_change_count + 1
    )


def test_tool_graph_registration_failures_do_not_mutate_cached_state() -> None:
    class _ParentNode:
        def __init__(self) -> None:
            self.uid = "root"
            self.index = 0
            self._childtool_indices: list[str] = []
            self._childtools: dict[str, object] = {}

        def add_child_reference(self, uid: str, window: object | None) -> None:
            self._childtool_indices.append(uid)
            if window is not None:
                self._childtools[uid] = window

    graph = _ManagerToolGraph()
    missing_parent_child = types.SimpleNamespace(
        uid="orphan",
        parent_uid="missing",
        is_imagetool=True,
        window=None,
        tool_window=None,
    )
    with pytest.raises(ValueError, match="Parent node UID"):
        graph.register_child(typing.cast("typing.Any", missing_parent_child))

    assert graph.nodes == {}
    assert graph.nimagetools == 0
    assert graph.structure_generation == 0

    parent = _ParentNode()
    graph.register_root(typing.cast("typing.Any", parent))
    generation = graph.structure_generation

    with pytest.raises(ValueError, match="index 0"):
        graph.register_root(
            typing.cast(
                "typing.Any",
                types.SimpleNamespace(uid="other-root", index=0),
            )
        )
    with pytest.raises(ValueError, match="'root'"):
        graph.register_root(
            typing.cast(
                "typing.Any",
                types.SimpleNamespace(uid="root", index=1),
            )
        )

    assert graph.root_wrappers == {0: parent}
    assert graph.nodes == {"root": parent}
    assert graph.nimagetools == 1
    assert graph.structure_generation == generation

    child = types.SimpleNamespace(
        uid="child",
        parent_uid="root",
        is_imagetool=True,
        window=None,
        tool_window=None,
    )
    graph.register_child(typing.cast("typing.Any", child))
    generation = graph.structure_generation

    with pytest.raises(ValueError, match="'child'"):
        graph.register_child(typing.cast("typing.Any", child))

    assert graph.nodes["child"] is child
    assert parent._childtool_indices == ["child"]
    assert graph.nimagetools == 2
    assert graph.structure_generation == generation


def test_tool_graph_replaces_root_order() -> None:
    graph = _ManagerToolGraph()
    graph.displayed_indices = [2, 1, 0]
    generation = graph.structure_generation

    graph.replace_root_order([1, 0])
    assert graph.displayed_indices == [1, 0]
    assert graph.structure_generation == generation + 1

    graph.replace_root_order([1, 0])
    assert graph.structure_generation == generation + 1


class _InfoRefreshToolState(pydantic.BaseModel):
    value: int = 0


class _InfoRefreshTool(erlab.interactive.utils.ToolWindow[_InfoRefreshToolState]):
    StateModel = _InfoRefreshToolState
    tool_name = "info-refresh"

    def __init__(
        self,
        data: xr.DataArray,
        *,
        source_spec: ToolProvenanceSpec | None = None,
    ) -> None:
        super().__init__()
        self._data = data
        self._status = _InfoRefreshToolState()
        self._info_text = "initial child info"
        self.info_text_requests = 0
        self.set_script_inputs(
            (
                ScriptInput(
                    name="data",
                    data_role="displayed",
                    source_spec=(
                        None
                        if source_spec is None
                        else source_spec.model_dump(mode="json")
                    ),
                ),
            ),
            primary_input="data",
        )

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    @property
    def tool_status(self) -> _InfoRefreshToolState:
        return self._status

    @tool_status.setter
    def tool_status(self, status: _InfoRefreshToolState) -> None:
        self._status = status

    @property
    def info_text(self) -> str:
        self.info_text_requests += 1
        return self._info_text

    def emit_info_text(self, text: str) -> None:
        self._info_text = text
        self.sigInfoChanged.emit()

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._data = inputs["data"]


def test_childtool_hover_preview_hides_missing_imageitem_pixmap(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeIndex:
        def internalPointer(self) -> str:
            return "child-1"

        def data(self, *, role: QtCore.Qt.ItemDataRole) -> str:
            assert role == QtCore.Qt.ItemDataRole.DisplayRole
            return "child"

    class _FakePreviewAction:
        def isChecked(self) -> bool:
            return True

    class _FakeImageItem:
        def getViewBox(self) -> object:
            return types.SimpleNamespace(rect=lambda: QtCore.QRectF(0.0, 0.0, 2.0, 4.0))

        def getPixmap(self) -> None:
            return None

    child_node = types.SimpleNamespace(
        uid="child-1",
        display_text="child",
        type_badge_text="",
        source_state="fresh",
        source_auto_update=False,
        is_imagetool=False,
        workspace_linked=False,
        imagetool=None,
        pending_workspace_tool_payload=None,
        tool_window=types.SimpleNamespace(
            preview_pixmap=None,
            preview_imageitem=_FakeImageItem(),
        ),
    )

    class _FakeManager:
        preview_action = _FakePreviewAction()

        def _child_node(self, uid: str) -> object:
            assert uid == "child-1"
            return child_node

        def dependency_status_for_uid(self, uid: str) -> None:
            assert uid == "child-1"
            return

    monkeypatch.setattr(
        erlab.interactive.utils,
        "qt_is_valid",
        lambda *objects: all(obj is not None for obj in objects),
    )
    view = QtWidgets.QTreeView()
    qtbot.addWidget(view)
    manager = _FakeManager()
    delegate = _ImageToolWrapperItemDelegate(
        typing.cast("ImageToolManager", manager),
        typing.cast("typing.Any", view),
    )
    option = QtWidgets.QStyleOptionViewItem()
    option.rect = QtCore.QRect(0, 0, 160, 28)
    option.widget = view
    option.state = QtWidgets.QStyle.StateFlag.State_MouseOver
    canvas = QtGui.QPixmap(160, 28)
    canvas.fill(QtGui.QColor("white"))
    painter = QtGui.QPainter(canvas)
    try:
        delegate._paint_childtool(
            painter,
            option,
            typing.cast("QtCore.QModelIndex", _FakeIndex()),
        )
    finally:
        painter.end()

    assert not delegate.preview_popup.isVisible()


def test_imagetool_preview_image_is_cached_until_node_changes(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        node = manager._tool_graph.root_wrappers[0]
        pixmap = QtGui.QPixmap(8, 4)
        pixmap.fill(QtGui.QColor("red"))
        calls: list[object] = []

        def _preview(imagetool, _fallback_ratio, _fallback_pixmap):
            calls.append(imagetool)
            return 0.5, pixmap

        monkeypatch.setattr(manager_wrapper, "_preview_from_imagetool", _preview)
        node._invalidate_preview_image_cache()

        first = node._preview_image
        assert node._preview_image is first
        assert calls == [node.imagetool]

        node._handle_imagetool_state_changed()
        assert node._preview_image is not first
        assert calls == [node.imagetool, node.imagetool]

        node._advance_snapshot_token()
        assert node._preview_image[1].cacheKey() == pixmap.cacheKey()
        assert calls == [node.imagetool, node.imagetool, node.imagetool]

        area = node.imagetool.slicer_area
        area.add_cursor()
        for cursor in (0, 1, 0):
            previous_calls = len(calls)
            area.set_current_cursor(cursor)
            preview = node._preview_image
            assert node._preview_image is preview
            assert len(calls) == previous_calls + 1

        missing_calls: list[object] = []

        def _missing_preview(imagetool, fallback_ratio, fallback_pixmap):
            missing_calls.append(imagetool)
            return fallback_ratio, fallback_pixmap

        monkeypatch.setattr(
            manager_wrapper,
            "_preview_from_imagetool",
            _missing_preview,
        )
        node._invalidate_preview_image_cache()

        assert node._preview_image[1].isNull()
        assert node._preview_image[1].isNull()
        assert missing_calls == [node.imagetool, node.imagetool]


def test_hover_popup_skips_unchanged_widget_updates(qtbot) -> None:
    class _Popup:
        def __init__(self) -> None:
            self._size = QtCore.QSize()
            self._position = QtCore.QPoint()
            self._visible = False
            self.calls: list[str] = []

        def size(self) -> QtCore.QSize:
            return self._size

        def setFixedSize(self, size: QtCore.QSize) -> None:
            self.calls.append("resize")
            self._size = QtCore.QSize(size)

        def setPixmap(self, _pixmap: QtGui.QPixmap) -> None:
            self.calls.append("pixmap")

        def pos(self) -> QtCore.QPoint:
            return self._position

        def move(self, position: QtCore.QPoint) -> None:
            self.calls.append("move")
            self._position = QtCore.QPoint(position)

        def isVisible(self) -> bool:
            return self._visible

        def show(self) -> None:
            self.calls.append("show")
            self._visible = True

        def hide(self) -> None:
            self.calls.append("hide")
            self._visible = False

    view = QtWidgets.QTreeView()
    qtbot.addWidget(view)

    class _Manager:
        pass

    manager = _Manager()
    delegate = _ImageToolWrapperItemDelegate(
        typing.cast("ImageToolManager", manager),
        typing.cast("typing.Any", view),
    )
    popup = _Popup()
    delegate.preview_popup = typing.cast("QtWidgets.QLabel", popup)
    option = QtWidgets.QStyleOptionViewItem()
    option.rect = QtCore.QRect(0, 0, 160, 28)
    option.widget = view
    pixmap = QtGui.QPixmap(8, 4)
    pixmap.fill(QtGui.QColor("red"))

    delegate._show_popup(0.5, pixmap, option)
    delegate._show_popup(0.5, pixmap, option)

    assert popup.calls == ["resize", "pixmap", "move", "show"]

    delegate._show_popup(float("nan"), pixmap, option)
    delegate._show_popup(float("nan"), pixmap, option)

    assert popup.calls == ["resize", "pixmap", "move", "show", "hide"]


def test_link_selected_aligns_to_current_imagetool(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for sizes in ([300, 100], [100, 300]):
            tool = itool(
                xr.DataArray(np.zeros((5, 5)), dims=("x", "y")),
                manager=False,
                execute=False,
            )
            assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
            splitter_sizes = tool.slicer_area.splitter_sizes
            splitter_sizes[0] = list(sizes)
            tool.slicer_area.splitter_sizes = splitter_sizes
            tool.slicer_area.flush_history()
            manager.add_imagetool(tool, show=False)

        select_tools(manager, [0, 1])
        selection_model = manager.tree_view.selectionModel()
        selection_model.setCurrentIndex(
            manager.tree_view._model._row_index(1),
            QtCore.QItemSelectionModel.SelectionFlag.NoUpdate,
        )
        source_sizes = manager.get_imagetool(1).slicer_area._splitters[0].sizes()

        manager.link_selected(deselect=False)

        target_sizes = manager.get_imagetool(0).slicer_area._splitters[0].sizes()
        np.testing.assert_allclose(
            np.asarray(target_sizes) / sum(target_sizes),
            np.asarray(source_sizes) / sum(source_sizes),
            atol=0.01,
        )
        for index in (0, 1):
            assert not manager.get_imagetool(index).slicer_area.undoable


def test_link_selected_aligns_to_current_child_imagetool(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.zeros((5, 5)), dims=("x", "y"))
        parent = itool(data, manager=False, execute=False)
        target = itool(data, manager=False, execute=False)
        child = itool(data, manager=False, execute=False)
        assert isinstance(parent, erlab.interactive.imagetool.ImageTool)
        assert isinstance(target, erlab.interactive.imagetool.ImageTool)
        assert isinstance(child, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(parent, show=False)
        manager.add_imagetool(target, show=False)
        child_uid = manager.add_imagetool_child(
            child,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )

        child_sizes = child.slicer_area.splitter_sizes
        child_sizes[0] = [300, 100]
        child.slicer_area.splitter_sizes = child_sizes
        target_sizes = target.slicer_area.splitter_sizes
        target_sizes[0] = [100, 300]
        target.slicer_area.splitter_sizes = target_sizes
        child.slicer_area.flush_history()
        target.slicer_area.flush_history()

        select_tools(manager, [1])
        select_child_tool(manager, child_uid)
        child_index = manager.tree_view._model._row_index(child_uid)
        manager.tree_view.selectionModel().setCurrentIndex(
            child_index,
            QtCore.QItemSelectionModel.SelectionFlag.NoUpdate,
        )

        manager.link_selected(deselect=False)

        np.testing.assert_allclose(
            np.asarray(target.slicer_area.splitter_sizes[0])
            / sum(target.slicer_area.splitter_sizes[0]),
            np.asarray(child.slicer_area.splitter_sizes[0])
            / sum(child.slicer_area.splitter_sizes[0]),
            atol=0.01,
        )
        assert not child.slicer_area.undoable
        assert not target.slicer_area.undoable


def test_link_action_color_linking_is_opt_in(qtbot, manager_context) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tools = []
        for gamma in (1.0, 2.0):
            tool = itool(
                xr.DataArray(np.arange(25.0).reshape(5, 5), dims=("x", "y")),
                manager=False,
                execute=False,
            )
            tool.slicer_area.set_colormap(gamma=gamma)
            manager.add_imagetool(tool, show=False)
            tools.append(tool)

        select_tools(manager, [0, 1])
        manager.link_action.trigger()
        proxy = tools[0].slicer_area._linking_proxy
        assert proxy is not None
        assert proxy.link_colors is False
        assert all(
            not node.workspace_link_colors
            for node in manager._tool_graph.nodes.values()
        )
        tools[0].slicer_area.set_colormap(gamma=3.0)
        assert tools[1].slicer_area.colormap_properties["gamma"] == 2.0
        tools[0].slicer_area.set_index(0, 3)
        assert tools[1].slicer_area.array_slicer.get_index(0, 0) == 3

        select_tools(manager, [0, 1])
        manager.link_selected(deselect=False)
        assert tools[0].slicer_area._linking_proxy.link_colors is True
        tools[0].slicer_area.set_colormap(gamma=4.0)
        assert tools[1].slicer_area.colormap_properties["gamma"] == 4.0


def test_link_settings_support_live_proxy_without_workspace_group(
    qtbot, accept_dialog, tmp_path, manager_context
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tools = []
        for _ in range(2):
            tool = itool(
                xr.DataArray(np.zeros((5, 5)), dims=("x", "y")),
                manager=False,
                execute=False,
            )
            manager.add_imagetool(tool, show=False)
            tools.append(tool)
        proxy = imagetool_viewer_linking.SlicerLinkProxy(
            *(tool.slicer_area for tool in tools), link_colors=False
        )
        manager._link_registry.append(proxy)
        node = manager._tool_graph.root_wrappers[0]
        manager._workspace_controller.saving._save_workspace_document(
            tmp_path / "live-link-settings.itws"
        )
        view = manager.tree_view
        index = view._model._row_index(0)
        option = view._delegate._option_for_index(view, index)
        _, _, link_rect, _ = view._delegate._compute_icons_info(option, node)
        assert link_rect is not None
        badge = view._delegate._badge_at(option, index, link_rect.center())
        assert badge is not None

        def _enable_colors(dialog):
            assert isinstance(dialog, _LinkSettingsDialog)
            assert not dialog.link_colors_check.isChecked()
            dialog.link_colors_check.setChecked(True)

        accept_dialog(
            lambda: view._handle_badge_click(index, badge),
            pre_call=_enable_colors,
        )
        assert proxy.link_colors is True
        assert all(
            member.workspace_link_key is None
            and member.uid in manager._workspace_state.dirty_state
            for member in manager._tool_graph.nodes.values()
        )
        link_metadata = (
            manager._workspace_controller.saving._workspace_link_metadata_by_uid()
        )
        assert set(link_metadata) == set(manager._tool_graph.nodes)
        assert {enabled for _, enabled in link_metadata.values()} == {True}
        tools[0].slicer_area.set_colormap(gamma=2.0)
        assert tools[1].slicer_area.colormap_properties["gamma"] == 2.0


def test_linked_child_imagetool_badge_is_interactive(
    qtbot,
    monkeypatch,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.zeros((5, 5)), dims=("x", "y"))
        tools: list[erlab.interactive.imagetool.ImageTool] = []
        for _ in range(3):
            tool = itool(data, manager=False, execute=False)
            assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(tool, show=False)
            tools.append(tool)

        child = itool(data, manager=False, execute=False)
        assert isinstance(child, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        manager.link_imagetools(1, 2, child_uid, link_colors=False)

        view = manager.tree_view
        model = view._model
        delegate = view._delegate
        root_index = model._row_index(0)
        child_index = model._row_index(child_uid)
        view.expand(root_index)
        qtbot.wait_until(lambda: not view.visualRect(child_index).isEmpty())

        child_node = manager._child_node(child_uid)
        option = delegate._option_for_index(view, child_index)
        _, dask_rect, link_rect, _ = delegate._compute_icons_info(option, child_node)
        assert dask_rect is None
        assert link_rect is not None

        status_rect, _, _ = delegate._compute_child_status_info(
            option,
            child_node,
            right_edge=delegate._right_badge_edge(dask_rect, link_rect),
        )
        assert status_rect is not None
        assert status_rect.right() < link_rect.left()
        assert (
            delegate._badge_at(option, child_index, link_rect.center()).kind == "link"
        )
        assert (
            delegate._badge_at(option, child_index, status_rect.center()).kind
            == "source_status"
        )

        editor = QtWidgets.QLineEdit(view)
        qtbot.addWidget(editor)
        delegate.updateEditorGeometry(editor, option, child_index)
        assert editor.geometry().right() < status_rect.left()

        with monkeypatch.context() as patch:
            patch.setattr(child_node, "_source_auto_update", False)
            patch.setattr(
                manager,
                "dependency_status_for_uid",
                lambda uid: "changed" if uid == child_uid else None,
            )
            dependency_rect, _, _ = delegate._compute_dependency_status_info(
                option,
                child_node,
                right_edge=delegate._right_badge_edge(dask_rect, link_rect),
            )
            assert dependency_rect is not None
            assert dependency_rect.right() < link_rect.left()

            dependency_editor = QtWidgets.QLineEdit(view)
            qtbot.addWidget(dependency_editor)
            delegate.updateEditorGeometry(dependency_editor, option, child_index)
            assert dependency_editor.geometry().right() < dependency_rect.left()

            dependency_canvas = QtGui.QPixmap(option.rect.size())
            dependency_canvas.fill(QtGui.QColor("white"))
            dependency_painter = QtGui.QPainter(dependency_canvas)
            try:
                delegate.paint(dependency_painter, option, child_index)
            finally:
                dependency_painter.end()

        delegate._link_icon_cache.clear()
        canvas = QtGui.QPixmap(option.rect.size())
        canvas.fill(QtGui.QColor("white"))
        painter = QtGui.QPainter(canvas)
        try:
            delegate.paint(painter, option, child_index)
        finally:
            painter.end()
        link_key = child_node.workspace_link_key
        assert link_key is not None
        link_color = manager.color_for_workspace_link_key(link_key)
        assert link_color.rgba() in delegate._link_icon_cache

        child.slicer_area.set_colormap(gamma=2.0)
        peer_gammas = [
            tool.slicer_area.colormap_properties["gamma"] for tool in tools[1:]
        ]

        def _enable_colors(dialog):
            assert isinstance(dialog, _LinkSettingsDialog)
            assert not dialog.link_colors_check.isChecked()
            dialog.link_colors_check.setChecked(True)

        accept_dialog(
            lambda: click_tree_view_pos(view, link_rect.center()),
            pre_call=_enable_colors,
            accept_call=lambda dialog: dialog.reject(),
        )
        proxy = child.slicer_area._linking_proxy
        assert proxy is not None
        assert proxy.link_colors is False
        assert child_node.workspace_link_colors is False
        assert child.slicer_area.is_linked
        assert all(tool.slicer_area.is_linked for tool in tools[1:])

        accept_dialog(
            lambda: click_tree_view_pos(view, link_rect.center()),
            pre_call=_enable_colors,
        )
        assert child.slicer_area._linking_proxy is proxy
        assert child_node.workspace_link_key == link_key
        assert proxy.link_colors is True
        for target in (1, 2, child_uid):
            member = manager._node_for_target(target)
            assert member.workspace_link_colors is True
        assert [
            tool.slicer_area.colormap_properties["gamma"] for tool in tools[1:]
        ] == peer_gammas
        child.slicer_area.set_colormap(gamma=3.0)
        assert all(
            tool.slicer_area.colormap_properties["gamma"] == 3.0 for tool in tools[1:]
        )

        def _disable_colors(dialog):
            assert dialog.link_colors_check.isChecked()
            dialog.link_colors_check.setChecked(False)

        accept_dialog(
            lambda: click_tree_view_pos(view, link_rect.center()),
            pre_call=_disable_colors,
        )
        assert proxy.link_colors is False
        assert all(
            not manager._node_for_target(target).workspace_link_colors
            for target in (1, 2, child_uid)
        )
        child.slicer_area.set_colormap(gamma=4.0)
        assert all(
            tool.slicer_area.colormap_properties["gamma"] == 3.0 for tool in tools[1:]
        )

        accept_dialog(
            lambda: click_tree_view_pos(view, link_rect.center()),
            accept_call=lambda dialog: dialog.unlink_button.click(),
        )
        assert not child.slicer_area.is_linked
        assert not child_node.workspace_linked
        assert all(tool.slicer_area.is_linked for tool in tools[1:])
        assert delegate._compute_icons_info(option, child_node)[2] is None


def test_link_badge_falls_back_to_live_linker(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for offset in (0.0, 10.0):
            tool = itool(
                xr.DataArray(
                    np.arange(offset, offset + 16).reshape(4, 4),
                    dims=("x", "y"),
                ),
                manager=False,
                execute=False,
            )
            assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(tool, show=False)
        manager.link_imagetools(0, 1, link_colors=False)

        wrapper = manager._tool_graph.root_wrappers[0]
        proxy = wrapper.slicer_area._linking_proxy
        assert proxy is not None
        link_key = wrapper.workspace_link_key
        assert link_key is not None
        linker_calls: list[object] = []
        original_color_for_linker = manager.color_for_linker

        def _record_linker(candidate):
            linker_calls.append(candidate)
            return original_color_for_linker(candidate)

        monkeypatch.setattr(manager, "color_for_linker", _record_linker)
        monkeypatch.setattr(
            _ImageToolWrapper,
            "workspace_linked",
            property(lambda _wrapper: True),
        )
        index = manager.tree_view._model.index(0, 0)

        def _paint() -> None:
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

        wrapper._workspace_link_key = None
        try:
            _paint()
            assert linker_calls == [proxy]
            assert len(manager.tree_view._delegate._link_icon_cache) == 1
            cached_icon = next(
                iter(manager.tree_view._delegate._link_icon_cache.values())
            )
            _paint()
            assert (
                next(iter(manager.tree_view._delegate._link_icon_cache.values()))
                is cached_icon
            )

            wrapper.slicer_area._linking_proxy = None
            try:
                _paint()
            finally:
                wrapper.slicer_area._linking_proxy = proxy
        finally:
            wrapper._workspace_link_key = link_key

        assert linker_calls == [proxy, proxy]


def test_drop_mimedata(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        # Add three tools
        logger.info("Adding three tools")
        itool([data, data, data], link=False, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        # Add three childtools to the first tool
        logger.info("Adding three childtools to the first tool")
        manager.get_imagetool(0).slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 1,
            timeout=5000,
        )
        logger.info("First childtool added")
        manager.get_imagetool(0).slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 2,
            timeout=5000,
        )
        logger.info("Second childtool added")
        manager.get_imagetool(0).slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 3,
            timeout=5000,
        )
        logger.info("Third childtool added")
        manager.hide_all()  # Prevent windows from obstructing the manager

        # Check mimedata
        model = typing.cast("_ImageToolWrapperItemModel", manager.tree_view.model())
        assert model.mimeTypes() == [_MIME, _FIGURE_SOURCE_MIME, "text/plain"]
        assert (
            model.supportedDragActions()
            == QtCore.Qt.DropAction.MoveAction | QtCore.Qt.DropAction.CopyAction
        )

        # Drop None
        assert not model.canDropMimeData(None, 0, 0, 0, QtCore.QModelIndex())

        # Drop invalid mime type
        mime = QtCore.QMimeData()
        mime.setData("wrong/type", QtCore.QByteArray(b"{}"))
        assert not model.dropMimeData(
            mime, QtCore.Qt.DropAction.MoveAction, 0, 0, QtCore.QModelIndex()
        )

        # Drop invalid payload (not json)
        mime = QtCore.QMimeData()
        mime.setData(_MIME, QtCore.QByteArray(b"not json"))
        assert not model.dropMimeData(
            mime, QtCore.Qt.DropAction.MoveAction, 0, 0, QtCore.QModelIndex()
        )

        mime = QtCore.QMimeData()

        # Drop invalid payload (missing keys)
        mime.setData(
            _MIME,
            QtCore.QByteArray(
                json.dumps({"invalid_key": "invalid_value"}).encode("utf-8")
            ),
        )
        assert not model.dropMimeData(
            mime, QtCore.Qt.DropAction.MoveAction, 0, 0, QtCore.QModelIndex()
        )

        # Drop with invalid action
        assert not model.dropMimeData(
            model.mimeData([model.index(0, 0)]),  # valid mimedata
            QtCore.Qt.DropAction.CopyAction,  # invalid action
            0,
            0,
            QtCore.QModelIndex(),
        )

        # Test single selection, top-level drops
        mime_single = model.mimeData([model.index(0, 0)])
        assert mime_single.text() == "tools[0]"
        assert manager.tree_view.figure_source_uids_from_mime(mime_single) == (
            model.index(0, 0).internalPointer().uid,
        )
        assert model.canDropMimeData(
            mime_single, QtCore.Qt.DropAction.MoveAction, 0, 0, QtCore.QModelIndex()
        )
        # No-op drop
        assert not model.dropMimeData(
            mime_single, QtCore.Qt.DropAction.MoveAction, 0, 0, QtCore.QModelIndex()
        )

        # Drop at the end
        assert model.dropMimeData(
            mime_single,
            QtCore.Qt.DropAction.MoveAction,
            model.rowCount(),
            0,
            QtCore.QModelIndex(),
        )

        # Check new order
        assert manager._tool_graph.displayed_indices == [1, 2, 0]
        assert model.mimeData([model.index(0, 0)]).text() == "tools[1]"

        # No-op drop (drop on itself)
        assert not model.dropMimeData(
            model.mimeData([model.index(0, 0)]),
            QtCore.Qt.DropAction.MoveAction,
            0,
            0,
            model.index(0, 0),
        )

        # Check unchanged
        assert manager._tool_graph.displayed_indices == [1, 2, 0]

        # Test move child tool
        parent_wrapper = model.manager._tool_graph.root_wrappers[0]
        child_uid: str = parent_wrapper._childtool_indices[0]
        old_order = list(parent_wrapper._childtool_indices)
        parent_index: QtCore.QModelIndex = model._row_index(0)
        child_index: QtCore.QModelIndex = model._row_index(child_uid)
        assert model.mimeData([child_index]).text() == "tools[0].children[0]"
        assert (
            manager.tree_view.figure_source_uids_from_mime(
                model.mimeData([child_index])
            )
            == ()
        )

        # Drop to different parent
        logger.info("Testing drop to different parent")
        assert not model.dropMimeData(
            model.mimeData([child_index]),
            QtCore.Qt.DropAction.MoveAction,
            0,
            0,
            model._row_index(1),  # Different parent
        )

        # Drop to different position in the same parent
        logger.info("Testing drop to different position in the same parent")
        assert model.dropMimeData(
            model.mimeData([child_index]),
            QtCore.Qt.DropAction.MoveAction,
            2,
            0,
            parent_index,
        )

        assert list(parent_wrapper._childtool_indices) == [
            old_order[1],
            old_order[0],
            old_order[2],
        ]
        assert (
            model.mimeData([model._row_index(child_uid)]).text()
            == "tools[0].children[1]"
        )

        # Test multiple selection
        logger.info("Testing multiple selection drop")
        mime_multiple = model.mimeData([model.index(0, 0), model.index(1, 0)])
        assert not mime_multiple.hasText()
        assert model.canDropMimeData(
            mime_multiple, QtCore.Qt.DropAction.MoveAction, 0, 0, QtCore.QModelIndex()
        )
        model.dropMimeData(
            mime_multiple, QtCore.Qt.DropAction.MoveAction, 0, 0, QtCore.QModelIndex()
        )

        # Test mixed top-level and childtool selection (should be rejected)
        logger.info("Testing mixed top-level and childtool selection drop")
        parent_wrapper = model.manager._tool_graph.root_wrappers[0]
        child_uid: str = parent_wrapper._childtool_indices[0]
        mime_mixed = model.mimeData([model._row_index(0), model._row_index(child_uid)])
        assert not mime_mixed.hasText()
        assert not model.dropMimeData(
            mime_mixed, QtCore.Qt.DropAction.MoveAction, 0, 0, QtCore.QModelIndex()
        )

        # Test invalid mimedata
        logger.info("Testing invalid mimedata decoding")
        invalid_mime = QtCore.QMimeData()
        invalid_mime.setData(
            _MIME,
            QtCore.QByteArray(json.dumps({"invalid": "dictionary"}).encode("utf-8")),
        )
        assert model._decode_mime(invalid_mime) is None

        logger.info("Testing invalid mimedata decoding with non-dict payload")
        invalid_mime = QtCore.QMimeData()
        invalid_mime.setData(
            _MIME,
            QtCore.QByteArray(json.dumps("not a dict").encode("utf-8")),
        )
        assert model._decode_mime(invalid_mime) is None

        logger.info("Testing invalid Figure Composer source mimedata decoding")
        assert model.decode_figure_source_mime(None) == ()
        invalid_source_mime = QtCore.QMimeData()
        invalid_source_mime.setData(_FIGURE_SOURCE_MIME, QtCore.QByteArray(b"not json"))
        assert model.decode_figure_source_mime(invalid_source_mime) == ()
        invalid_source_mime.setData(
            _FIGURE_SOURCE_MIME,
            QtCore.QByteArray(json.dumps("not a dict").encode("utf-8")),
        )
        assert model.decode_figure_source_mime(invalid_source_mime) == ()
        invalid_source_mime.setData(
            _FIGURE_SOURCE_MIME,
            QtCore.QByteArray(json.dumps({"uids": "not a list"}).encode("utf-8")),
        )
        assert model.decode_figure_source_mime(invalid_source_mime) == ()
        missing_child_index = model.createIndex(0, 0, "missing-child")
        missing_child_mime = model.mimeData([missing_child_index])
        assert _MIME not in missing_child_mime.formats()
        assert not missing_child_mime.hasText()


def test_figure_source_mime_filters_duplicates_and_malformed_rows(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeManager(QtWidgets.QWidget):
        pass

    manager = _FakeManager()
    qtbot.addWidget(manager)
    manager._tool_graph = _ManagerToolGraph()
    wrapper = _ImageToolWrapper(
        typing.cast("ImageToolManager", manager),
        index=0,
        uid="root-source",
        tool=None,
    )
    manager._tool_graph.displayed_indices = [0]
    manager._tool_graph.root_wrappers[0] = wrapper
    manager._tool_graph.nodes["root-source"] = wrapper
    model = _ImageToolWrapperItemModel(
        typing.cast("ImageToolManager", manager), manager
    )
    root_index = model.index(0, 0)
    root_uid = root_index.internalPointer().uid

    duplicate_source_mime = model.mimeData([root_index, root_index])
    assert model.decode_figure_source_mime(duplicate_source_mime) == (root_uid,)
    assert duplicate_source_mime.text() == "tools[0]"

    mixed_source_mime = QtCore.QMimeData()
    mixed_source_mime.setData(
        _FIGURE_SOURCE_MIME,
        QtCore.QByteArray(
            json.dumps({"uids": ["first", 1, "first", None, "second"]}).encode("utf-8")
        ),
    )
    assert model.decode_figure_source_mime(mixed_source_mime) == (
        "first",
        "second",
    )

    missing_child_index = model.createIndex(0, 0, "missing-child")
    malformed_pointer = object()
    malformed_parent = model.createIndex(0, 0, malformed_pointer)
    with monkeypatch.context() as context:
        context.setattr(
            type(model),
            "parent",
            lambda _self, _index: malformed_parent,
        )
        malformed_child_mime = model.mimeData([missing_child_index])
    assert malformed_child_mime.formats() == []


def test_treeview(qtbot, accept_dialog, test_data) -> None:
    manager = ImageToolManager()

    def _cleanup_manager(widget: ImageToolManager) -> None:
        widget._workspace_state.loading_depth += 1
        try:
            widget.remove_all_tools()
            widget._workspace_controller._mark_workspace_clean()
        finally:
            widget._workspace_state.loading_depth -= 1

    qtbot.addWidget(manager, before_close_func=_cleanup_manager)

    with qtbot.waitExposed(manager):
        manager.show()
        manager.activateWindow()

    qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

    test_data.qshow(manager=manager.manager_index)
    test_data.qshow(manager=manager.manager_index)
    qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

    manager.raise_()
    manager.activateWindow()

    model = manager.tree_view._model
    assert model.supportedDropActions() == QtCore.Qt.DropAction.MoveAction
    first_row_rect = manager.tree_view.visualRect(model.index(0, 0))

    # Click on first row
    qtbot.mousePress(
        manager.tree_view.viewport(),
        QtCore.Qt.MouseButton.LeftButton,
        pos=first_row_rect.center(),
    )
    assert manager.tree_view.selected_imagetool_indices == [0]

    # Show context menu
    manager.tree_view._show_menu(first_row_rect.center())
    menu = manager.tree_view._menu
    qtbot.wait_until(menu.isVisible)
    menu.close()
    QtWidgets.QApplication.processEvents()

    def _discard_changes(dialog: QtWidgets.QMessageBox) -> None:
        dialog.button(QtWidgets.QMessageBox.StandardButton.Discard).click()

    accept_dialog(manager.close, accept_call=_discard_changes)
    qtbot.wait_until(
        lambda: (
            not erlab.interactive.imagetool.manager.is_running(manager.manager_index)
        )
    )


def test_childtool_remove_during_tree_reset(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = erlab.interactive.utils.ToolWindow()
        tool.set_script_inputs(
            (ScriptInput(name="data", data_role="displayed"),),
            primary_input="data",
        )
        uid = manager.add_childtool(
            tool,
            script_inputs={"data": 0},
            show=False,
        )
        qtbot.wait_until(
            lambda: uid in manager._tool_graph.root_wrappers[0]._childtool_indices,
            timeout=5000,
        )

        # Child destruction callbacks can arrive while the parent row is absent.
        with manager.tree_view.bulk_remove_reset((0,)):
            assert manager._tool_graph.displayed_indices == []
            manager._remove_childtool(uid)
        qtbot.wait_until(
            lambda: uid not in manager._tool_graph.root_wrappers[0]._childtools,
            timeout=5000,
        )


def test_childtool_info_changed_debounces_manager_details_refresh(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        qtbot.wait_until(
            lambda: uid in manager._tool_graph.root_wrappers[0]._childtool_indices,
            timeout=5000,
        )
        selection_model = manager.tree_view.selectionModel()
        selection_model.clearSelection()
        select_child_tool(manager, uid)
        qtbot.wait_until(
            lambda: manager.tree_view.selected_childtool_uids == [uid],
            timeout=5000,
        )

        metadata_updates: list[str] = []
        original_set_metadata_node = manager._set_metadata_node

        def _record_metadata_rebuild(node) -> None:
            metadata_updates.append(node.uid)
            original_set_metadata_node(node)

        monkeypatch.setattr(manager, "_set_metadata_node", _record_metadata_rebuild)
        manager._details_refresh_queue.set_interval(1)
        child_node = manager._child_node(uid)
        tool._info_text = "updated child info"
        child_node._handle_tool_info_changed()
        tool._info_text = "updated child info again"
        child_node._handle_tool_info_changed()
        tool._info_text = "updated child info final"
        child_node._handle_tool_info_changed()

        assert "updated child info" not in manager.text_box.toPlainText()
        assert metadata_updates == []
        assert manager._interaction_gate.pending_keys.count(("node-change", uid)) == 1
        manager._flush_idle_work(force=True)
        assert metadata_updates == []
        assert manager._details_refresh_queue.pending_uids == {uid}
        qtbot.wait_until(lambda: metadata_updates == [uid], timeout=1000)
        assert metadata_updates == [uid]
        assert "updated child info final" in manager.text_box.toPlainText()


def test_childtool_info_text_is_cached_until_info_changes(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        child_node = manager._child_node(uid)
        tool.info_text_requests = 0
        child_node._invalidate_info_text_cache()

        assert child_node.info_text == "initial child info"
        assert child_node.info_text == "initial child info"
        assert tool.info_text_requests == 1

        tool.emit_info_text("updated child info")

        assert child_node.info_text == "updated child info"
        assert tool.info_text_requests == 2


def test_tree_refresh_does_not_invalidate_details_without_node_change(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        (test_data + 1).qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        select_tools(manager, [0])
        manager._flush_idle_work(force=True)

        metadata_updates: list[str] = []
        original_set_metadata_node = manager._set_metadata_node

        def _record_metadata_rebuild(node) -> None:
            metadata_updates.append(node.uid)
            original_set_metadata_node(node)

        monkeypatch.setattr(manager, "_set_metadata_node", _record_metadata_rebuild)

        manager.tree_view.refresh(1)
        manager._flush_idle_work(force=True)
        assert metadata_updates == []

        selected_uid = manager._tool_graph.root_wrappers[0].uid
        manager.tree_view.refresh(0)
        manager._flush_idle_work(force=True)
        assert metadata_updates == []

        manager.tree_view.refresh()
        manager._flush_idle_work(force=True)
        assert metadata_updates == []

        manager._tool_graph.notify_node_change(
            selected_uid,
            _ManagedNodeChange.INFO,
        )
        manager._flush_idle_work(force=True)
        manager._flush_idle_work(force=True)

        assert metadata_updates == [selected_uid]


def test_presentation_change_refreshes_only_relevant_multi_selection(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        (test_data + 1).qshow(manager=True)
        (test_data + 2).qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        select_tools(manager, [0, 1])
        manager._flush_idle_work(force=True)

        updates: list[str | None] = []
        original_update_info = manager._update_info

        def _record_update(*, uid: str | None = None) -> None:
            updates.append(uid)
            original_update_info(uid=uid)

        monkeypatch.setattr(manager, "_update_info", _record_update)

        manager._tool_graph.root_wrappers[2]._set_name("unselected", manual=False)
        manager._flush_idle_work(force=True)
        assert updates == []

        manager._tool_graph.root_wrappers[0]._set_name("selected", manual=False)
        manager._flush_idle_work(force=True)
        assert updates == [None]

        second_uid = manager._tool_graph.root_wrappers[1].uid
        manager._details_panel._metadata_multi_node_uids = ("missing", second_uid)
        manager._schedule_derivation_details_refresh(second_uid)
        manager._flush_idle_work(force=True)
        assert updates == [None, None]

        manager._tool_graph.notify_node_change(
            None,
            _ManagedNodeChange.PRESENTATION,
        )
        manager._flush_idle_work(force=True)
        assert updates == [None, None, None]


def test_presentation_changes_refresh_only_dependent_details(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        (test_data + 1).qshow(manager=True)
        (test_data + 2).qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        source = manager._tool_graph.root_wrappers[0]
        dependent = manager._tool_graph.root_wrappers[1]
        unrelated = manager._tool_graph.root_wrappers[2]
        dependent.set_displayed_provenance(
            script(
                start_label="Use source",
                seed_code="derived = source",
                active_name="derived",
                script_inputs=(
                    ScriptInput(
                        name="source",
                        label="Source",
                        node_uid=source.uid,
                        node_snapshot_token=source.snapshot_token,
                        provenance_spec=full_data(),
                    ),
                ),
            ),
            advance_snapshot=False,
        )
        select_tools(manager, [1])
        manager._flush_idle_work(force=True)
        manager._flush_idle_work(force=True)

        metadata_updates: list[str] = []
        original_set_metadata_node = manager._set_metadata_node

        def _record_metadata_rebuild(node) -> None:
            metadata_updates.append(node.uid)
            original_set_metadata_node(node)

        monkeypatch.setattr(manager, "_set_metadata_node", _record_metadata_rebuild)

        unrelated._set_name("unrelated", manual=False)
        manager._flush_idle_work(force=True)
        assert metadata_updates == []

        source._set_name("source", manual=False)
        manager._flush_idle_work(force=True)
        assert metadata_updates == [dependent.uid]


def test_dependency_refresh_batches_contiguous_rows_by_parent(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        (test_data + 1).qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        first_uid = manager.add_childtool(
            _InfoRefreshTool(test_data),
            script_inputs={"data": 0},
            show=False,
        )
        second_uid = manager.add_childtool(
            _InfoRefreshTool(test_data),
            script_inputs={"data": 0},
            show=False,
        )
        manager.add_childtool(
            _InfoRefreshTool(test_data),
            script_inputs={"data": 0},
            show=False,
        )
        sparse_uid = manager.add_childtool(
            _InfoRefreshTool(test_data),
            script_inputs={"data": 0},
            show=False,
        )
        other_parent_uid = manager.add_childtool(
            _InfoRefreshTool(test_data),
            script_inputs={"data": 1},
            show=False,
        )
        qtbot.wait_until(
            lambda: (
                len(manager._tool_graph.root_wrappers[0]._childtool_indices) == 4
                and len(manager._tool_graph.root_wrappers[1]._childtool_indices) == 1
            ),
            timeout=5000,
        )
        root_uids = [
            manager._tool_graph.root_wrappers[0].uid,
            manager._tool_graph.root_wrappers[1].uid,
        ]
        monkeypatch.setattr(
            manager._dependency_tracker,
            "dependent_uids",
            lambda uid: (
                [
                    *root_uids,
                    first_uid,
                    second_uid,
                    sparse_uid,
                    other_parent_uid,
                    "missing",
                ]
                if uid == "source"
                else []
            ),
        )

        emissions: list[tuple[str, int, int]] = []

        def _record_range(
            top: QtCore.QModelIndex,
            bottom: QtCore.QModelIndex,
            *_args: object,
        ) -> None:
            parent_index = top.parent()
            if not parent_index.isValid():
                emissions.append(("root", top.row(), bottom.row()))
                return
            parent = parent_index.internalPointer()
            if isinstance(parent, _ImageToolWrapper):  # pragma: no branch
                emissions.append((parent.uid, top.row(), bottom.row()))

        manager.tree_view._model.dataChanged.connect(_record_range)
        manager._refresh_dependency_dependents("source")

        assert emissions == [
            ("root", 0, 1),
            (root_uids[0], 0, 1),
            (root_uids[0], 3, 3),
            (root_uids[1], 0, 0),
        ]


def test_derivation_display_rows_are_cached_until_provenance_changes(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        wrapper = manager._tool_graph.root_wrappers[0]
        wrapper.set_displayed_provenance(full_data(), advance_snapshot=False)
        display_row_calls = 0
        original_display_rows = ToolProvenanceSpec.display_rows

        def _record_display_rows(spec, **kwargs):
            nonlocal display_row_calls
            display_row_calls += 1
            return original_display_rows(spec, **kwargs)

        monkeypatch.setattr(
            ToolProvenanceSpec,
            "display_rows",
            _record_display_rows,
        )

        first_rows = wrapper.derivation_display_rows
        second_rows = wrapper.derivation_display_rows

        assert second_rows is first_rows
        assert display_row_calls == 1
        provenance_revision = wrapper.provenance_revision

        wrapper._advance_snapshot_token()

        assert wrapper.derivation_display_rows is first_rows
        assert display_row_calls == 1
        assert wrapper.provenance_revision == provenance_revision

        wrapper.set_displayed_provenance(
            script(
                start_label="Updated provenance",
                seed_code="derived = data",
                active_name="derived",
            ),
            advance_snapshot=False,
        )

        assert wrapper.derivation_display_rows != first_rows
        assert display_row_calls == 2
        assert wrapper.provenance_revision == provenance_revision + 1


def test_derivation_display_rows_track_watched_binding_changes(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        parent_tool = itool(test_data, manager=False, execute=False)
        assert isinstance(parent_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(
            parent_tool,
            show=False,
            watched_var=("watched_data", "kernel-0"),
        )
        parent = manager._tool_graph.root_wrappers[0]

        child_tool = itool(test_data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
        )
        child = manager._child_node(child_uid)

        parent_rows = parent.derivation_display_rows
        child_rows = child.derivation_display_rows
        select_child_tool(manager, child_uid)
        manager._update_info()
        initial_count = manager.metadata_derivation_list.topLevelItemCount()

        parent.unwatch()
        manager._flush_idle_work(force=True)

        assert parent_rows
        assert parent.derivation_display_rows == ()
        assert len(child.derivation_display_rows) < len(child_rows)
        assert (
            manager.metadata_derivation_list.topLevelItemCount()
            == len(child.derivation_display_rows)
            < initial_count
        )


def test_derivation_display_rows_track_materialized_imagetool_state(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        parent_tool = itool(test_data, manager=False, execute=False)
        assert isinstance(parent_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(parent_tool, show=False)

        child_tool = itool(test_data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
        )
        child = manager._child_node(child_uid)
        child.window = None
        pending_rows = child.derivation_display_rows

        operation = GaussianFilterOperation(sigma={test_data.dims[0]: 1.0})
        restored_tool = itool(
            test_data.copy(deep=False),
            manager=False,
            execute=False,
        )
        assert isinstance(restored_tool, erlab.interactive.imagetool.ImageTool)
        restored_tool.slicer_area.apply_filter_operation(operation, update=False)

        child.window = restored_tool

        restored_rows = child.derivation_display_rows
        assert len(restored_rows) == len(pending_rows) + 1
        assert restored_rows[-1].entry == operation.derivation_entry()

        restored_tool.slicer_area.apply_filter_operation(None, update=False)

        assert child.derivation_display_rows == pending_rows


def test_managed_node_window_replacement_preserves_classification(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        parent = itool(test_data, manager=False, execute=False)
        assert isinstance(parent, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(parent, show=False)
        original_tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(
            original_tool, script_inputs={"data": 0}, show=False
        )
        node = manager._child_node(uid)
        replacement_tool = _InfoRefreshTool(test_data)
        node.window = replacement_tool

        assert node.tool_window is replacement_tool
        assert manager._parent_node(node)._childtools[uid] is replacement_tool
        node._handle_tool_window_destroyed(original_tool)
        assert manager._child_node(uid) is node

        replacement = itool(test_data, manager=False, execute=False)
        assert isinstance(replacement, erlab.interactive.imagetool.ImageTool)
        qtbot.addWidget(replacement)

        with pytest.raises(TypeError, match="cannot change its window type"):
            node.window = replacement

        class _FigureInfoRefreshTool(_InfoRefreshTool):
            manager_collection = "figures"

        figure_tool = _FigureInfoRefreshTool(test_data)
        qtbot.addWidget(figure_tool)
        with pytest.raises(TypeError, match="cannot change its collection"):
            node.window = figure_tool

        assert node.tool_window is replacement_tool
        assert manager._parent_node(node)._childtools[uid] is replacement_tool
        assert erlab.interactive.utils.qt_is_valid(replacement_tool)


def test_destroyed_managed_tool_releases_node_resources(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class _ReferenceDataset:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    with manager_context() as manager:
        parent = itool(test_data, manager=False, execute=False)
        assert isinstance(parent, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(parent, show=False)
        tool = _InfoRefreshTool(test_data)
        qtbot.addWidget(tool)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        node = manager._child_node(uid)
        reference_dataset = _ReferenceDataset()
        node._adopt_workspace_reference_datasets(
            {
                (pathlib.Path("workspace.itws"), "references/source"): typing.cast(
                    "xr.Dataset", reference_dataset
                )
            }
        )
        node._set_workspace_tool_data_references({"source": {"kind": "manager_node"}})
        node._tool_provenance_spec(flush_deferred_restore=False)
        assert node._tool_provenance_spec_cache

        original_qt_is_valid = erlab.interactive.utils.qt_is_valid
        monkeypatch.setattr(
            erlab.interactive.utils,
            "qt_is_valid",
            lambda *objects: (
                False
                if any(obj is tool for obj in objects)
                else original_qt_is_valid(*objects)
            ),
        )
        node._handle_tool_window_destroyed(tool)

        assert uid not in manager._tool_graph.nodes
        assert node._tool_window is None
        assert node._tool_provenance_revision_key is None
        assert not node._tool_provenance_spec_cache
        assert node._tool_window_destroyed_callback is None
        assert not node._workspace_reference_datasets
        assert not node._workspace_tool_data_references
        assert reference_dataset.closed


def test_tool_provenance_spec_is_cached_between_tool_signals(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        child_node = manager._child_node(uid)
        provenance = full_data()
        calls: list[bool] = []

        def _current_provenance_spec(*, flush_deferred_restore: bool = True):
            calls.append(flush_deferred_restore)
            return provenance

        monkeypatch.setattr(
            tool,
            "current_provenance_spec",
            _current_provenance_spec,
        )
        child_node._invalidate_tool_provenance_spec_cache()

        manager._set_metadata_node(child_node)
        manager._set_metadata_node(child_node)
        assert calls == [False]

        assert child_node.displayed_provenance_spec is provenance
        assert child_node.displayed_provenance_spec is provenance
        assert calls == [False, True]
        child_node._derivation_replay_graph()
        child_node._derivation_replay_graph()
        assert calls == [False, True, True, True]
        initial_rows = child_node.derivation_display_rows

        provenance = script(
            start_label="Updated tool provenance",
            seed_code="derived = data",
            active_name="derived",
        )
        tool._write_state()
        assert child_node.passive_displayed_provenance_spec is provenance
        assert child_node.displayed_provenance_spec is provenance
        assert child_node.derivation_display_rows != initial_rows
        assert calls == [False, True, True, True, False, True]

        tool.sigInfoChanged.emit()
        assert child_node.passive_displayed_provenance_spec is provenance
        assert calls == [False, True, True, True, False, True]

        tool.sigDataChanged.emit()
        assert child_node.displayed_provenance_spec is provenance
        assert calls == [False, True, True, True, False, True, True]


def test_tool_provenance_revision_recovers_from_missed_signal(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        child_node = manager._child_node(uid)
        provenance = full_data()
        calls: list[bool] = []

        def _current_provenance_spec(*, flush_deferred_restore: bool = True):
            calls.append(flush_deferred_restore)
            return provenance

        monkeypatch.setattr(
            tool,
            "current_provenance_spec",
            _current_provenance_spec,
        )
        child_node._invalidate_tool_provenance_spec_cache()
        assert child_node.passive_displayed_provenance_spec is provenance
        initial_node_revision = child_node.provenance_revision

        provenance = script(
            start_label="Updated tool provenance",
            seed_code="derived = data",
            active_name="derived",
        )
        tool.blockSignals(True)
        try:
            tool.set_script_inputs(
                (
                    tool.script_inputs[0].model_copy(
                        update={"provenance_spec": provenance.model_dump(mode="json")}
                    ),
                ),
                primary_input="data",
            )
        finally:
            tool.blockSignals(False)

        assert child_node.provenance_revision == initial_node_revision
        assert child_node.passive_displayed_provenance_spec is provenance
        assert child_node.provenance_revision == initial_node_revision + 1
        assert calls == [False, False]


def test_tool_input_change_reindexes_and_refreshes_dependency_metadata(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        (test_data + 1).qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        first_source = manager._tool_graph.root_wrappers[0]
        second_source = manager._tool_graph.root_wrappers[1]
        select_child_tool(manager, uid)
        manager._flush_idle_work(force=True)
        manager._flush_idle_work(force=True)

        assert manager.dependency_status_for_uid(uid) == "current"
        assert uid in manager._dependency_tracker.dependent_uids(first_source.uid)
        assert uid not in manager._dependency_tracker.dependent_uids(second_source.uid)
        assert "Inputs" in manager._metadata_detail_labels

        rebound_input = manager._lineage_controller._script_input_for_node(
            second_source,
            data_role="displayed",
        ).model_copy(
            update={
                "name": "data",
                "source_spec": tool.script_inputs[0].source_spec,
            }
        )
        tool.set_script_inputs((rebound_input,), primary_input="data")

        assert ("node-change", uid) in manager._interaction_gate.pending_keys
        manager._flush_idle_work(force=True)
        manager._details_refresh_queue.flush()

        assert manager.dependency_status_for_uid(uid) == "current"
        assert uid not in manager._dependency_tracker.dependent_uids(first_source.uid)
        assert uid in manager._dependency_tracker.dependent_uids(second_source.uid)
        assert "Inputs" in manager._metadata_detail_labels


def test_manager_node_change_job_handles_removed_and_figure_nodes() -> None:
    uid = "figure-uid"
    indexed_uids: list[str] = []
    refreshed_uids: list[str] = []
    manager = types.SimpleNamespace(
        _pending_node_changes={
            uid: (
                _ManagedNodeChange.DEPENDENCY_INDEX
                | _ManagedNodeChange.PROVENANCE_DISPLAY
            ),
            "removed-uid": _ManagedNodeChange.DEPENDENCY_INDEX,
        },
        _tool_graph=types.SimpleNamespace(
            nodes={uid: types.SimpleNamespace(tool_window=None)}
        ),
        _dependency_tracker=types.SimpleNamespace(
            refs_for_uid=indexed_uids.append,
        ),
        _is_figure_uid=lambda candidate_uid: candidate_uid == uid,
        _schedule_details_refresh=lambda target_uid, **_kwargs: refreshed_uids.append(
            target_uid
        ),
    )

    ImageToolManager._flush_managed_node_change(
        typing.cast("ImageToolManager", manager),
        "removed-uid",
    )
    ImageToolManager._flush_managed_node_change(
        typing.cast("ImageToolManager", manager),
        uid,
    )

    assert manager._pending_node_changes == {}
    assert indexed_uids == [uid]
    assert refreshed_uids == [uid]


def test_manager_signals_do_not_restart_interaction_delay(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        activity_calls: list[None] = []
        monkeypatch.setattr(
            manager._interaction_gate,
            "note_activity",
            lambda: activity_calls.append(None),
        )

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        child_node = manager._child_node(uid)
        child_node._handle_tool_info_changed()
        child_node._handle_tool_state_changed()
        child_node._handle_tool_data_changed()

        wrapper = manager._tool_graph.root_wrappers[0]
        wrapper._handle_imagetool_state_changed()
        wrapper._handle_imagetool_data_edited()
        wrapper._handle_imagetool_backing_changed()

        assert activity_calls == []


@pytest.mark.parametrize("operation", ["auto_chunk", "set_chunks", "load_memory"])
def test_imagetool_backing_changes_preserve_snapshot_references(
    qtbot,
    test_data,
    operation: str,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = itool(test_data, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(tool, show=False)
        wrapper = manager._tool_graph.root_wrappers[0]
        area = tool.slicer_area
        if operation != "auto_chunk":
            area._auto_chunk()
        area.swap_axes(0, 1)
        assert area.displayed_data.dims == ("eV", "alpha")

        figure_uid = manager.create_figure_from_targets((0,), show=False)
        assert figure_uid is not None
        figure_node = manager._child_node(figure_uid)
        figure = figure_node.tool_window
        assert figure is not None
        script_inputs = figure.script_inputs
        snapshot_token = wrapper.snapshot_token
        source_snapshot_token = wrapper.source_snapshot_token
        revision_id = wrapper.revision_id_for_role("displayed")
        original_data = wrapper.current_public_data().copy(deep=True)
        manager._flush_idle_work(force=True)
        manager._workspace_controller._mark_workspace_clean()

        if operation == "auto_chunk":
            area._auto_chunk()
        elif operation == "set_chunks":
            area._set_chunks({"alpha": 2, "eV": 3})
        else:
            area._compute_chunked()
        manager._flush_idle_work(force=True)

        assert wrapper.snapshot_token == snapshot_token
        assert wrapper.source_snapshot_token == source_snapshot_token
        # Calculations need the new chunks. Existing figures still show the
        # same values on the same axes and keep their snapshot references.
        graph = manager._operations.graph
        current = graph.source_revision(wrapper.uid)
        assert wrapper.current_revision_id == current
        assert wrapper.revision_id_for_role("displayed") == current
        assert current != revision_id
        assert graph.revision(current).producer.inputs == (("data", revision_id),)
        assert graph.data(current).chunks == area.displayed_data.chunks
        assert manager._workspace_state.dirty_data == {wrapper.uid}
        assert figure.script_inputs == script_inputs
        assert figure_node.source_state == "fresh"
        assert manager.dependency_status_for_uid(figure_uid) == "current"
        xr.testing.assert_identical(wrapper.current_public_data(), original_data)
        assert area.data_chunked == (operation != "load_memory")


def test_repeated_details_refresh_reuses_metadata_widgets_and_rows(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        wrapper = manager._tool_graph.root_wrappers[0]
        wrapper.set_detached_provenance(full_data(), replay_source_data=None)

        manager._set_metadata_node(wrapper)
        labels = dict(manager._metadata_detail_labels)
        first_item = manager.metadata_derivation_list.topLevelItem(0)
        assert first_item is not None

        manager._set_metadata_node(wrapper)

        assert manager._metadata_detail_labels == labels
        assert all(
            manager._metadata_detail_labels[key] is value
            for key, value in labels.items()
        )
        assert manager.metadata_derivation_list.topLevelItem(0) is first_item

        wrapper._advance_snapshot_token()
        manager._set_metadata_node(wrapper)

        assert manager.metadata_derivation_list.topLevelItem(0) is first_item

        manager._details_panel._flush_debounced_details_refreshes({wrapper.uid})
        assert manager._metadata_node_uid == wrapper.uid


def test_tool_preview_refresh_uses_one_restartable_timer(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        select_child_tool(manager, uid)
        requests: list[int] = []
        monkeypatch.setattr(
            tool,
            "request_preview_pixmap_update",
            lambda *, delay_ms: requests.append(delay_ms),
            raising=False,
        )
        manager._details_panel._ensure_tool_preview_update_timer().setInterval(0)
        manager._details_panel._run_scheduled_tool_preview_update()

        manager._details_panel._schedule_tool_preview_update(uid)
        manager._details_panel._schedule_tool_preview_update(uid)

        qtbot.wait_until(lambda: requests == [0], timeout=1000)


def test_copy_full_code_materializes_tool_provenance_on_demand(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data, source_spec=full_data())
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        child_node = manager._child_node(uid)
        source_node = manager._tool_graph.root_wrappers[0]
        source_provenance = script(
            start_label="Deferred source",
            seed_code="source = 1",
            active_name="source",
        )
        provenance = script(
            ScriptCodeOperation(label="Add one", code="derived = source + 1"),
            start_label="Deferred tool provenance",
            active_name="derived",
            script_inputs=(
                ScriptInput(
                    name="source",
                    label="Deferred source",
                    node_uid=source_node.uid,
                    node_snapshot_token=source_node.snapshot_token,
                    provenance_spec=source_provenance,
                ),
            ),
        )
        calls: list[bool] = []

        def _current_provenance_spec(*, flush_deferred_restore: bool = True):
            calls.append(flush_deferred_restore)
            return provenance if flush_deferred_restore else None

        monkeypatch.setattr(
            tool,
            "current_provenance_spec",
            _current_provenance_spec,
        )
        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda code: copied.append(code) or code,
        )
        child_node._invalidate_tool_provenance_spec_cache()

        assert child_node.passive_displayed_provenance_spec is None
        assert calls == [False]
        assert manager.dependency_status_for_uid(uid) == "current"
        assert uid in manager._dependency_tracker.dependent_uids(source_node.uid)

        select_child_tool(manager, uid)
        assert manager._metadata_full_code_available
        assert calls == [False, True]

        menu = manager._build_metadata_derivation_menu(include_row_actions=False)
        assert menu is not None
        assert manager._metadata_copy_full_action in menu.actions()
        manager._metadata_copy_full_action.trigger()
        manager._flush_idle_work(force=True)

        assert calls == [False, True, True]
        assert manager.dependency_status_for_uid(uid) == "current"
        assert uid in manager._dependency_tracker.dependent_uids(source_node.uid)
        namespace: dict[str, object] = {}
        exec(copied[0], namespace)  # noqa: S102
        assert namespace["derived"] == 2


def test_full_tool_provenance_promotion_refreshes_cached_derivation(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        child_node = manager._child_node(uid)
        provenance = script(
            start_label="Deferred tool provenance",
            seed_code="derived = 1",
            active_name="derived",
        )
        calls: list[bool] = []

        def _current_provenance_spec(*, flush_deferred_restore: bool = True):
            calls.append(flush_deferred_restore)
            return provenance if flush_deferred_restore else None

        monkeypatch.setattr(
            tool,
            "current_provenance_spec",
            _current_provenance_spec,
        )
        child_node._invalidate_tool_provenance_spec_cache()

        assert child_node.derivation_display_rows == ()
        assert calls == [False]

        select_child_tool(manager, uid)

        assert calls == [False, True]
        assert child_node.derivation_display_rows
        assert manager.metadata_derivation_list.topLevelItemCount() > 0


def test_repeated_stale_propagation_does_not_refresh_unchanged_child(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data, source_spec=full_data())
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        root = manager._tool_graph.root_wrappers[0]
        refreshed_uids: list[str | None] = []
        info_changes: list[None] = []
        tool.sigInfoChanged.connect(lambda: info_changes.append(None))
        monkeypatch.setattr(
            manager.tree_view,
            "refresh",
            lambda target_uid=None: refreshed_uids.append(target_uid),
        )

        manager._lineage_controller._propagate_source_state_from_uid(root.uid, "stale")
        assert tool.source_state == "stale"
        assert uid in refreshed_uids
        assert info_changes == [None]

        refreshed_uids.clear()
        info_changes.clear()
        manager._lineage_controller._propagate_source_state_from_uid(root.uid, "stale")
        assert refreshed_uids == []
        assert info_changes == []


def test_childtool_state_changed_marks_dirty_without_details_refresh(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        qtbot.wait_until(
            lambda: uid in manager._tool_graph.root_wrappers[0]._childtool_indices,
            timeout=5000,
        )
        select_child_tool(manager, uid)
        manager._update_info()

        metadata_updates: list[str] = []
        original_set_metadata_node = manager._set_metadata_node

        def _record_metadata_rebuild(node) -> None:
            metadata_updates.append(node.uid)
            original_set_metadata_node(node)

        monkeypatch.setattr(manager, "_set_metadata_node", _record_metadata_rebuild)
        manager._workspace_controller._mark_workspace_clean()

        tool.sigStateChanged.emit()

        assert uid in manager._workspace_state.dirty_state
        assert metadata_updates == []
        assert not (
            manager._pending_node_changes.get(uid, _ManagedNodeChange.NONE)
            & _ManagedNodeChange.INFO
        )

        child_node = manager._child_node(uid)
        manager._workspace_controller._mark_workspace_clean()
        original_node = manager._tool_graph.nodes[uid]
        try:
            manager._tool_graph.nodes[uid] = object()
            child_node._handle_tool_state_changed()
        finally:
            manager._tool_graph.nodes[uid] = original_node
        assert uid not in manager._workspace_state.dirty_state

        with monkeypatch.context() as patch:
            patch.setattr(erlab.interactive.utils, "qt_is_valid", lambda _obj: False)
            child_node._handle_tool_state_changed()
        assert uid not in manager._workspace_state.dirty_state


def test_manager_idle_queue_deduplicates_and_waits_for_idle(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._interaction_gate.set_quiet_interval(1)
        calls: list[str] = []

        manager._interaction_gate.note_activity()
        manager._queue_idle_work(("test", "work"), lambda: calls.append("old"))
        manager._queue_idle_work(("test", "work"), lambda: calls.append("new"))

        assert calls == []
        assert manager._interaction_gate.pending_keys == (("test", "work"),)
        qtbot.wait_until(lambda: calls == ["new"], timeout=1000)
        assert manager._interaction_gate.pending_keys == ()


def test_manager_idle_queue_stops_when_activity_resumes(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        calls: list[str] = []

        def first_callback() -> None:
            calls.append("first")
            manager._interaction_gate.note_activity()

        manager._queue_idle_work(("test", "first"), first_callback)
        manager._queue_idle_work(("test", "second"), lambda: calls.append("second"))

        qtbot.wait_until(lambda: calls == ["first"], timeout=1000)
        assert manager._interaction_gate.pending_keys == (("test", "second"),)

        manager._flush_idle_work(force=True)

        assert calls == ["first", "second"]
        assert manager._interaction_gate.pending_keys == ()


@pytest.mark.parametrize("forced", [False, True], ids=["idle", "forced"])
def test_manager_work_batch_defers_replaced_work(
    forced: bool,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        calls: list[str] = []
        gate = manager._interaction_gate

        def replace_second_callback() -> None:
            calls.append("first")
            manager._queue_idle_work(
                ("test", "second"),
                lambda: calls.append("new"),
            )

        def flush_batch() -> None:
            if forced:
                manager._flush_idle_work(force=True)
            else:
                gate._work_timer.stop()
                gate._run_pending_work()

        if forced:
            gate.set_quiet_interval(60_000)
            manager._interaction_gate.note_activity()
        manager._queue_idle_work(("test", "first"), replace_second_callback)
        manager._queue_idle_work(
            ("test", "second"),
            lambda: calls.append("old"),
        )

        flush_batch()

        assert calls == ["first"]
        assert gate.pending_keys == (("test", "second"),)

        flush_batch()

        assert calls == ["first", "new"]
        assert gate.pending_keys == ()


def test_manager_idle_batch_does_not_snapshot_full_backlog(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class _NoItemsOrderedDict(
        collections.OrderedDict[typing.Hashable, tuple[int, Callable[[], None]]]
    ):
        def items(self):
            pytest.fail("idle batches must not copy the complete pending queue")

    with manager_context() as manager:
        calls: list[str] = []
        gate = manager._interaction_gate
        gate._work_timer.stop()
        gate._pending_work = _NoItemsOrderedDict(gate._pending_work)
        manager._queue_idle_work(("test", "first"), lambda: calls.append("first"))
        manager._queue_idle_work(("test", "second"), lambda: calls.append("second"))
        gate._work_timer.stop()

        gate._run_pending_work()

        assert calls == ["first", "second"]
        assert gate.pending_keys == ()

        manager._queue_idle_work(("test", "discarded"), pytest.fail)
        gate.discard_work(("test", "discarded"))
        assert gate.pending_keys == ()

        def discard_remaining_work() -> None:
            calls.append("discard")
            gate.discard_work(("test", "remaining"))

        manager._queue_idle_work(("test", "discard"), discard_remaining_work)
        manager._queue_idle_work(("test", "remaining"), pytest.fail)
        gate._work_timer.stop()
        gate._run_pending_work()

        assert calls == ["first", "second", "discard"]
        assert gate.pending_keys == ()


@pytest.mark.parametrize("forced", [False, True], ids=["idle", "forced"])
def test_manager_work_batch_defers_same_callback_replacement(
    forced: bool,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        calls: list[str] = []
        gate = manager._interaction_gate

        def second_callback() -> None:
            calls.append("second")

        def replace_second_callback() -> None:
            calls.append("first")
            manager._queue_idle_work(("test", "second"), second_callback)

        def flush_batch() -> None:
            if forced:
                manager._flush_idle_work(force=True)
            else:
                gate._work_timer.stop()
                gate._run_pending_work()

        if forced:
            gate.set_quiet_interval(60_000)
            manager._interaction_gate.note_activity()
        manager._queue_idle_work(("test", "first"), replace_second_callback)
        manager._queue_idle_work(("test", "second"), second_callback)

        flush_batch()

        assert calls == ["first"]
        assert gate.pending_keys == (("test", "second"),)

        flush_batch()

        assert calls == ["first", "second"]
        assert gate.pending_keys == ()


def test_manager_idle_queue_perf_timing_logs(
    monkeypatch,
    caplog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    monkeypatch.setenv("ERLAB_MANAGER_PERF_TIMING", "1")
    caplog.set_level(
        logging.DEBUG,
        logger="erlab.interactive.imagetool.manager._interaction",
    )
    with manager_context() as manager:
        calls: list[str] = []
        manager._queue_idle_work(("test", "work"), lambda: calls.append("work"))
        manager._flush_idle_work(force=True)

        assert calls == ["work"]
        assert any(
            "Manager forced work flush ran 1 callbacks" in record.message
            for record in caplog.records
        )


def test_childtool_data_changed_deduplicates_descendant_refresh(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        qtbot.wait_until(
            lambda: uid in manager._tool_graph.root_wrappers[0]._childtool_indices,
            timeout=5000,
        )
        manager._workspace_controller._mark_workspace_clean()

        propagated_uids: list[str] = []
        refreshed_uids: list[str | None] = []
        monkeypatch.setattr(
            manager._lineage_controller,
            "_propagate_source_change_from_uid",
            lambda changed_uid: propagated_uids.append(changed_uid),
        )
        monkeypatch.setattr(
            manager.tree_view,
            "refresh",
            lambda target_uid=None: refreshed_uids.append(target_uid),
        )

        child_node = manager._child_node(uid)
        child_node._handle_tool_data_changed()
        child_node._handle_tool_data_changed()
        child_node._handle_tool_data_changed()

        assert manager._workspace_state.dirty_data == {uid}
        assert propagated_uids == []
        assert refreshed_uids == []
        assert (
            manager._interaction_gate.pending_keys.count(
                ("snapshot-token-refresh", uid)
            )
            == 1
        )
        assert (
            manager._interaction_gate.pending_keys.count(("tool-data-refresh", uid))
            == 1
        )

        manager._flush_idle_work(force=True)

        assert propagated_uids == [uid]
        assert refreshed_uids == [uid]


def test_childtool_update_burst_rebuilds_selected_details_once(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        qtbot.wait_until(
            lambda: uid in manager._tool_graph.root_wrappers[0]._childtool_indices,
            timeout=5000,
        )
        select_child_tool(manager, uid)
        qtbot.wait_until(
            lambda: not manager._interaction_gate.pending_keys,
            timeout=5000,
        )

        metadata_updates: list[str] = []
        original_set_metadata_node = manager._set_metadata_node

        def _record_metadata_rebuild(node) -> None:
            metadata_updates.append(node.uid)
            original_set_metadata_node(node)

        monkeypatch.setattr(manager, "_set_metadata_node", _record_metadata_rebuild)
        monkeypatch.setattr(
            manager._lineage_controller,
            "_propagate_source_change_from_uid",
            lambda _uid: None,
        )
        manager._interaction_gate.set_quiet_interval(60_000)
        manager._interaction_gate.note_activity()

        child_node = manager._child_node(uid)
        child_node._handle_tool_info_changed()
        child_node._handle_tool_info_changed()
        child_node._handle_tool_data_changed()
        child_node._handle_tool_data_changed()

        assert metadata_updates == []
        manager._flush_idle_work(force=True)
        manager._flush_idle_work(force=True)
        assert metadata_updates == []
        assert manager._details_refresh_queue.pending_uids == {uid}

        manager._details_refresh_queue.flush()
        assert metadata_updates == [uid]


def test_manager_interaction_gate_tracks_key_and_editor_focus_events(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._interaction_gate.set_quiet_interval(1)
        key_event = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_A,
            QtCore.Qt.KeyboardModifier.NoModifier,
            "a",
        )
        QtWidgets.QApplication.sendEvent(manager, key_event)

        assert manager._interaction_gate.is_active
        qtbot.wait_until(lambda: not manager._interaction_gate.is_active, timeout=1000)

        edit = QtWidgets.QLineEdit(manager)
        qtbot.addWidget(edit)
        focus_event = QtGui.QFocusEvent(QtCore.QEvent.Type.FocusIn)
        QtWidgets.QApplication.sendEvent(edit, focus_event)

        assert manager._interaction_gate.is_active


def _send_mouse_event(
    widget: QtWidgets.QWidget,
    event_type: QtCore.QEvent.Type,
    button: QtCore.Qt.MouseButton,
    buttons: QtCore.Qt.MouseButton,
) -> None:
    local_pos = QtCore.QPointF(widget.rect().center())
    global_pos = QtCore.QPointF(widget.mapToGlobal(widget.rect().center()))
    QtWidgets.QApplication.sendEvent(
        widget,
        QtGui.QMouseEvent(
            event_type,
            local_pos,
            global_pos,
            button,
            buttons,
            QtCore.Qt.KeyboardModifier.NoModifier,
        ),
    )


def test_manager_interaction_gate_waits_for_mouse_button_release(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._interaction_gate.set_quiet_interval(1)
        spin = QtWidgets.QSpinBox(manager)
        qtbot.addWidget(spin)
        spin.show()
        calls: list[str] = []

        qtbot.mousePress(spin, QtCore.Qt.MouseButton.LeftButton)
        qtbot.wait(10)
        manager._queue_idle_work(("test", "mouse-hold"), lambda: calls.append("done"))
        qtbot.wait(10)

        assert manager._interaction_gate.is_active
        assert calls == []
        assert manager._interaction_gate.pending_keys == (("test", "mouse-hold"),)

        qtbot.mouseRelease(spin, QtCore.Qt.MouseButton.LeftButton)
        qtbot.wait_until(lambda: calls == ["done"], timeout=1000)
        assert not manager._interaction_gate.is_active


def test_manager_interaction_gate_waits_for_double_click_release(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._interaction_gate.set_quiet_interval(1)
        spin = QtWidgets.QSpinBox(manager)
        qtbot.addWidget(spin)
        spin.show()
        calls: list[str] = []

        _send_mouse_event(
            spin,
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        _send_mouse_event(
            spin,
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        _send_mouse_event(
            spin,
            QtCore.QEvent.Type.MouseButtonDblClick,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        qtbot.wait(10)
        manager._queue_idle_work(
            ("test", "double-click-hold"), lambda: calls.append("done")
        )
        qtbot.wait(10)

        assert manager._interaction_gate.is_active
        assert calls == []

        _send_mouse_event(
            spin,
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        qtbot.wait_until(lambda: calls == ["done"], timeout=1000)
        assert not manager._interaction_gate.is_active


def test_manager_interaction_gate_keeps_hold_until_outside_release(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._interaction_gate.set_quiet_interval(1)
        spin = QtWidgets.QSpinBox(manager)
        qtbot.addWidget(spin)
        spin.show()
        outside_widget = QtWidgets.QWidget()
        qtbot.addWidget(outside_widget)
        calls: list[str] = []

        _send_mouse_event(
            spin,
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        QtWidgets.QApplication.sendEvent(
            manager, QtCore.QEvent(QtCore.QEvent.Type.WindowDeactivate)
        )
        qtbot.wait(10)
        manager._queue_idle_work(
            ("test", "window-deactivate-hold"), lambda: calls.append("done")
        )
        qtbot.wait(10)

        assert manager._interaction_gate.is_active
        assert calls == []

        _send_mouse_event(
            outside_widget,
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        qtbot.wait_until(lambda: calls == ["done"], timeout=1000)
        assert not manager._interaction_gate.is_active


@pytest.mark.parametrize(
    "cancel_event_type",
    [
        QtCore.QEvent.Type.ApplicationDeactivate,
        QtCore.QEvent.Type.UngrabMouse,
    ],
)
def test_manager_interaction_gate_cancels_lost_mouse_hold(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    cancel_event_type: QtCore.QEvent.Type,
) -> None:
    with manager_context() as manager:
        manager._interaction_gate.set_quiet_interval(1)
        spin = QtWidgets.QSpinBox(manager)
        qtbot.addWidget(spin)
        spin.show()
        calls: list[str] = []

        _send_mouse_event(
            spin,
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        manager._queue_idle_work(
            ("test", "cancel-mouse-hold"), lambda: calls.append("done")
        )
        event_target = (
            QtWidgets.QApplication.instance()
            if cancel_event_type == QtCore.QEvent.Type.ApplicationDeactivate
            else spin
        )
        if event_target is None:
            raise RuntimeError("QApplication is not available")
        QtWidgets.QApplication.sendEvent(event_target, QtCore.QEvent(cancel_event_type))

        qtbot.wait_until(lambda: calls == ["done"], timeout=1000)
        assert not manager._interaction_gate.is_active


def test_manager_interaction_gate_releases_hold_with_registered_window(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._interaction_gate.set_quiet_interval(1)
        held_root = QtWidgets.QWidget()
        held_spin = QtWidgets.QSpinBox(held_root)
        unrelated_root = QtWidgets.QWidget()
        qtbot.addWidget(held_root)
        qtbot.addWidget(unrelated_root)
        held_root.show()
        unrelated_root.show()
        manager._register_interaction_window(held_root)
        manager._register_interaction_window(unrelated_root)
        calls: list[str] = []

        _send_mouse_event(
            held_spin,
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        manager._queue_idle_work(
            ("test", "unregistered-mouse-hold"),
            lambda: calls.append("done"),
        )
        manager._unregister_interaction_window(unrelated_root)
        qtbot.wait(10)

        assert manager._interaction_gate.is_active
        assert calls == []

        manager._unregister_interaction_window(held_root)
        qtbot.wait_until(lambda: calls == ["done"], timeout=1000)
        assert not manager._interaction_gate.is_active


def test_manager_interaction_gate_releases_hold_when_window_is_deleted(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._interaction_gate.set_quiet_interval(1)
        held_root = QtWidgets.QWidget()
        held_spin = QtWidgets.QSpinBox(held_root)
        qtbot.addWidget(held_root)
        held_root.show()
        manager._register_interaction_window(held_root)
        calls: list[str] = []

        _send_mouse_event(
            held_spin,
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        manager._queue_idle_work(
            ("test", "deleted-window-mouse-hold"),
            lambda: calls.append("done"),
        )
        held_root.deleteLater()
        QtWidgets.QApplication.sendPostedEvents(
            held_root, QtCore.QEvent.Type.DeferredDelete
        )

        assert not erlab.interactive.utils.qt_is_valid(held_root)
        qtbot.wait_until(lambda: calls == ["done"], timeout=1000)
        assert not manager._interaction_gate.is_active
        manager._unregister_interaction_window(held_root)


def test_manager_interaction_gate_tracks_each_pressed_mouse_button(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._interaction_gate.set_quiet_interval(1)
        spin = QtWidgets.QSpinBox(manager)
        qtbot.addWidget(spin)
        spin.show()
        calls: list[str] = []

        _send_mouse_event(
            spin,
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        _send_mouse_event(
            spin,
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.LeftButton | QtCore.Qt.MouseButton.RightButton,
        )
        _send_mouse_event(
            spin,
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.RightButton,
        )
        qtbot.wait(10)
        manager._queue_idle_work(
            ("test", "multiple-mouse-buttons"), lambda: calls.append("done")
        )
        qtbot.wait(10)

        assert manager._interaction_gate.is_active
        assert calls == []

        _send_mouse_event(
            spin,
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        qtbot.wait_until(lambda: calls == ["done"], timeout=1000)
        assert not manager._interaction_gate.is_active


def test_manager_interaction_gate_skips_membership_for_irrelevant_events(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        membership_checks: list[object] = []
        with monkeypatch.context() as patch:
            patch.setattr(
                manager._interaction_gate,
                "_is_managed_object",
                lambda obj: membership_checks.append(obj) or True,
            )

            assert not manager._interaction_gate._event_marks_activity(
                manager, QtCore.QEvent(QtCore.QEvent.Type.Paint)
            )
            assert membership_checks == []

            mouse_move = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(),
                QtCore.QPointF(),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
            assert manager._interaction_gate._event_marks_activity(manager, mouse_move)
            assert membership_checks == [manager]

        class _DeletedWidget(QtWidgets.QWidget):
            def window(self) -> QtWidgets.QWidget:
                raise RuntimeError("wrapped C++ object was deleted")

        deleted = _DeletedWidget()
        qtbot.addWidget(deleted)
        assert not manager._interaction_gate._is_managed_object(deleted)


def test_tree_selection_queries_share_cached_model_indexes(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        select_tools(manager, [0])

        assert manager.tree_view.selected_imagetool_indices == [0]
        cached = manager.tree_view._selection_cache
        assert cached is not None
        assert manager.tree_view.selected_childtool_uids == []
        assert manager.tree_view._selection_cache is cached

        manager.tree_view.clearSelection()
        assert manager.tree_view._selection_cache == ((), ())
        assert manager.tree_view._selection_cache is not cached


def test_tree_selection_cache_tracks_root_reindexing(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        first = itool(test_data, manager=False, execute=False)
        second = itool(test_data.copy(deep=False), manager=False, execute=False)
        assert isinstance(first, erlab.interactive.imagetool.ImageTool)
        assert isinstance(second, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(first, show=False, index=1)
        manager.add_imagetool(second, show=False, index=2)
        selected_wrapper = manager._tool_graph.root_wrappers[1]
        select_tools(manager, [1])

        assert manager.tree_view.selected_imagetool_indices == [1]
        manager.reindex()

        assert manager._tool_graph.root_wrappers[0] is selected_wrapper
        assert manager.tree_view.selected_imagetool_indices == [0]


def test_childtool_info_changed_for_unselected_node_keeps_visible_details(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        qtbot.wait_until(
            lambda: uid in manager._tool_graph.root_wrappers[0]._childtool_indices,
            timeout=5000,
        )
        selection_model = manager.tree_view.selectionModel()
        selection_model.clearSelection()
        select_tools(manager, [0])
        manager._update_info()
        visible_html = manager.text_box.toHtml()
        manager._details_refresh_queue.set_interval(1)

        tool.emit_info_text("updated child info")

        assert manager._details_refresh_queue.pending_uids == frozenset()
        assert not manager._details_refresh_queue.is_active()
        assert manager.text_box.toHtml() == visible_html
        assert "updated child info" not in manager.text_box.toPlainText()


def test_childtool_repeated_info_changes_mark_state_dirty_once(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _InfoRefreshTool(test_data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        qtbot.wait_until(
            lambda: uid in manager._tool_graph.root_wrappers[0]._childtool_indices,
            timeout=5000,
        )
        manager._workspace_controller._mark_workspace_clean()

        tool.emit_info_text("first")
        tool.emit_info_text("second")
        tool.emit_info_text("third")

        assert manager._workspace_state.dirty_state == {uid}
        assert [
            event for event in manager._workspace_state.dirty_events if event.uid == uid
        ] == [manager._workspace_state.dirty_events[-1]]


def test_root_imagetool_repeated_history_changes_mark_state_dirty_once(
    qtbot,
    monkeypatch,
    tmp_path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        workspace = tmp_path / "normal.itws"
        manager._workspace_state.path = workspace
        manager._workspace_controller._mark_workspace_clean()
        file_path_calls: list[str] = []
        modified_calls: list[bool] = []
        monkeypatch.setattr(
            ImageToolManager,
            "setWindowFilePath",
            lambda _manager, path: file_path_calls.append(path),
        )
        monkeypatch.setattr(
            ImageToolManager,
            "setWindowModified",
            lambda _manager, modified: modified_calls.append(modified),
        )

        root = manager._tool_graph.root_wrappers[0]
        root._handle_imagetool_state_changed()
        root._handle_imagetool_state_changed()
        root._handle_imagetool_state_changed()

        assert manager._workspace_state.dirty_state == {root.uid}
        assert [
            event
            for event in manager._workspace_state.dirty_events
            if event.uid == root.uid
        ] == [manager._workspace_state.dirty_events[-1]]
        assert file_path_calls == []
        assert modified_calls == []

        manager._flush_idle_work(force=True)

        assert file_path_calls == []
        assert modified_calls == [True]


def test_remove_imagetool_removes_childtools() -> None:
    uid = "child-uid-0"
    removed_uids: list[str] = []
    removed_rows: list[int] = []
    refresh_calls: list[None] = []
    cleared_dependency_uids: list[str] = []
    closed_graph_uids: list[str] = []
    canceled_node_change_uids: list[str] = []
    nodes_at_checkpoint_cleanup: list[set[str]] = []

    class _DummyWrapper:
        def __init__(self):
            self.uid = "root-uid-0"
            self._childtool_indices = [uid]
            self.workspace_link_key = None
            self.disposed = False
            self.deleted = False

        def dispose(self):
            self.disposed = True
            return True

        def deleteLater(self):
            self.deleted = True

    wrapper = _DummyWrapper()
    tool_graph = _ManagerToolGraph()
    tool_graph.root_wrappers[0] = wrapper
    tool_graph.nodes[wrapper.uid] = wrapper
    manager = types.SimpleNamespace(
        _tool_graph=tool_graph,
        _workspace_controller=types.SimpleNamespace(
            local_provenance_change=contextlib.nullcontext,
            _discard_unreachable_provenance_revisions=lambda: (
                nodes_at_checkpoint_cleanup.append(set(tool_graph.nodes))
            ),
        ),
        _bulk_remove_depth=0,
        _cancel_managed_node_change=canceled_node_change_uids.append,
        _operations=types.SimpleNamespace(removed=closed_graph_uids.append),
        _mark_removed_subtree_dirty=lambda _uid: None,
        _mark_singleton_workspace_link_groups_dirty=lambda _link_keys: None,
        _remove_uid_target=lambda child_uid, **_kwargs: (
            removed_uids.append(child_uid) or {child_uid}
        ),
        _refresh_dependency_dependents=lambda _uid: None,
        _figure_workflows=types.SimpleNamespace(
            _refresh_figure_source_controls=lambda: refresh_calls.append(None)
        ),
        _dependency_tracker=types.SimpleNamespace(
            clear_uid=cleared_dependency_uids.append
        ),
        _workspace_state=types.SimpleNamespace(
            closing_document=False,
            loading_depth=0,
        ),
        tree_view=types.SimpleNamespace(
            imagetool_removed=lambda index: removed_rows.append(index)
        ),
    )

    assert ImageToolManager._remove_imagetool(manager, 0, preflight=False)
    assert removed_uids == [uid]
    assert removed_rows == [0]
    assert refresh_calls == [None]
    assert closed_graph_uids == [wrapper.uid]
    assert cleared_dependency_uids == [wrapper.uid]
    assert canceled_node_change_uids == [wrapper.uid]
    assert nodes_at_checkpoint_cleanup == [set()]
    assert wrapper.disposed
    assert wrapper.deleted
    assert manager._tool_graph.root_wrappers == {}
    assert manager._tool_graph.nodes == {}


def test_remove_imagetools_deduplicates_explicit_child_uids() -> None:
    uid0 = "child-uid-0"
    uid1 = "child-uid-1"

    manager = types.SimpleNamespace(
        _tool_graph=_ManagerToolGraph(),
        removed_indices=[],
        removed_uids=[],
    )
    manager._tool_graph.root_wrappers.update(
        {
            0: types.SimpleNamespace(uid="root-0", _childtool_indices=[uid0]),
            1: types.SimpleNamespace(uid="root-1", _childtool_indices=[uid1]),
        }
    )
    manager._bulk_remove_context = contextlib.nullcontext
    manager._prepare_managed_nodes_for_close = lambda _uids: True
    manager._remove_imagetool = lambda index, *, update_view=True, **_kwargs: (
        manager.removed_indices.append((index, update_view))
    )
    manager._remove_childtool = lambda uid, **_kwargs: manager.removed_uids.append(uid)
    manager._iter_descendant_uids = lambda uid: []

    ImageToolManager._remove_imagetools(manager, [0], child_uids=[uid0, uid1, uid1])
    assert manager.removed_indices == [(0, True)]
    assert manager.removed_uids == [uid1]


def test_remove_selected_confirms_asynchronously(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        test_data.qshow(manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = erlab.interactive.utils.ToolWindow()
        tool.set_script_inputs(
            (ScriptInput(name="data", data_role="displayed"),),
            primary_input="data",
        )
        uid = manager.add_childtool(
            tool,
            script_inputs={"data": 0},
            show=False,
        )
        qtbot.wait_until(
            lambda: uid in manager._tool_graph.root_wrappers[0]._childtool_indices,
            timeout=5000,
        )

        manager.tree_view.expandAll()
        select_tools(manager, [0])
        select_child_tool(manager, uid)

        called: list[tuple[list[int], list[str] | None, bool]] = []

        def _remove_imagetools_spy(
            indices: list[int],
            *,
            child_uids: list[str] | None = None,
            clear_view: bool = False,
        ) -> None:
            called.append((indices, child_uids, clear_view))

        original_remove_imagetools = manager._remove_imagetools
        manager._remove_imagetools = _remove_imagetools_spy

        manager.remove_selected()
        controller = manager._lineage_controller
        dialog = controller._remove_confirmation_dialog
        assert dialog is not None
        assert dialog.objectName() == "managerRemoveSelectedConfirmationDialog"
        assert dialog.parent() is manager
        assert dialog.isModal()
        assert dialog.icon() == QtWidgets.QMessageBox.Icon.Warning
        assert dialog.standardButtons() == (
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.Cancel
        )
        yes_button = dialog.button(QtWidgets.QMessageBox.StandardButton.Yes)
        assert dialog.defaultButton() == yes_button

        manager.remove_selected()
        assert controller._remove_confirmation_dialog is dialog

        calls_during_button_dispatch: list[
            list[tuple[list[int], list[str] | None, bool]]
        ] = []
        yes_button.clicked.connect(
            lambda: calls_during_button_dispatch.append(called.copy())
        )
        manager.tree_view.clearSelection()
        yes_button.click()

        assert calls_during_button_dispatch == [[]]
        assert called == []
        qtbot.wait_until(lambda: called == [([0], [uid], False)])
        assert controller._remove_confirmation_dialog is None
        assert controller._remove_confirmation_finished_callback is None
        qtbot.wait_until(lambda: not erlab.interactive.utils.qt_is_valid(dialog))

        select_tools(manager, [0])
        manager.remove_selected()
        cancel_dialog = controller._remove_confirmation_dialog
        assert cancel_dialog is not None
        cancel_dialog.button(QtWidgets.QMessageBox.StandardButton.Cancel).click()
        qtbot.wait_until(lambda: controller._remove_confirmation_dialog is None)
        assert called == [([0], [uid], False)]
        assert controller._remove_confirmation_finished_callback is None
        manager._remove_imagetools = original_remove_imagetools


def test_remove_selected_ignores_stale_finished_callback(qtbot) -> None:
    manager = QtWidgets.QWidget()
    qtbot.addWidget(manager)
    removed: list[tuple[list[int], list[str]]] = []
    manager._selected_imagetool_targets = lambda: [0]
    manager._selected_tool_uids = list
    manager._node_for_target = lambda _index: types.SimpleNamespace(
        _childtool_indices=[]
    )
    manager._remove_imagetools = lambda indices, *, child_uids: removed.append(
        (indices, child_uids)
    )
    controller = _LineageController(typing.cast("ImageToolManager", manager))

    controller.remove_selected()
    dialog = controller._remove_confirmation_dialog
    callback = controller._remove_confirmation_finished_callback
    assert dialog is not None
    assert callback is not None

    dialog.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(
        None, int(QtCore.QEvent.Type.DeferredDelete.value)
    )
    assert controller._remove_confirmation_dialog is None
    assert controller._remove_confirmation_finished_callback is None
    callback(QtWidgets.QMessageBox.StandardButton.Yes.value)

    assert removed == []
    assert not erlab.interactive.utils.qt_is_valid(dialog)


def test_select_loader_options_cancel_keeps_recent_filter(
    monkeypatch,
    example_loader,
) -> None:
    class _CancelNameFilterDialog:
        def __init__(
            self, parent, valid_loaders, *, loader_extensions=None, sample_paths=None
        ) -> None:
            assert valid_loaders == {
                "Example Raw Data (*.h5)": (erlab.io.loaders["example"].load, {})
            }
            assert loader_extensions == {"Example Raw Data (*.h5)": {}}
            assert sample_paths is None
            self.checked_name = None

        def check_filter(self, name_filter: str | None) -> None:
            self.checked_name = name_filter

        def exec(self) -> bool:
            assert self.checked_name == "Example Raw Data (*.h5)"
            return False

    monkeypatch.setattr(manager_base, "_NameFilterDialog", _CancelNameFilterDialog)
    manager = types.SimpleNamespace(
        _recent_loader_kwargs_by_filter={},
        _recent_loader_extensions_by_filter={"Example Raw Data (*.h5)": {}},
        _recent_name_filter="Previous",
        _manager_loader_name_for_callable=(
            manager_base._builtin_loader_name_for_callable
        ),
        _manager_loader_name_for_entry=lambda _name_filter, func: (
            manager_base._builtin_loader_name_for_callable(func)
        ),
        _shared_loader_state=lambda: ({}, {}),
    )

    selected = ImageToolManager._select_loader_options(
        manager,
        {"Example Raw Data (*.h5)": (erlab.io.loaders["example"].load, {})},
        "Example Raw Data (*.h5)",
    )

    assert selected is None
    assert manager._recent_name_filter == "Previous"


def _set_default_loader_option(monkeypatch, loader_name: str) -> None:
    options = erlab.interactive.options.model
    monkeypatch.setattr(
        erlab.interactive.options,
        "model",
        options.model_copy(
            update={"io": options.io.model_copy(update={"default_loader": loader_name})}
        ),
    )


def _manager_for_loader_preference(recent_filter: str | None = None):
    return types.SimpleNamespace(
        _recent_name_filter=recent_filter,
        effective_interactive_options=erlab.interactive.options.model,
    )


@pytest.mark.parametrize(
    ("default_loader", "recent_filter", "expected_filter"),
    [
        ("example", "xarray HDF5 Files (*.h5)", "xarray HDF5 Files (*.h5)"),
        ("example", None, "Example Raw Data (*.h5)"),
        ("example", "Missing (*.missing)", "Example Raw Data (*.h5)"),
        ("builtin:xarray-hdf5", None, "xarray HDF5 Files (*.h5)"),
        ("builtin:xarray-netcdf", None, None),
        ("None", None, None),
    ],
)
def test_preferred_name_filter_precedence(
    monkeypatch,
    example_loader,
    default_loader: str,
    recent_filter: str | None,
    expected_filter: str | None,
) -> None:
    _set_default_loader_option(monkeypatch, default_loader)
    example_filter = "Example Raw Data (*.h5)"
    xarray_filter = "xarray HDF5 Files (*.h5)"
    valid_loaders = {
        xarray_filter: (xr.load_dataarray, {"engine": "h5netcdf"}),
        example_filter: erlab.io.loaders["example"].file_dialog_methods[example_filter],
    }
    manager = _manager_for_loader_preference(recent_filter)

    assert (
        ImageToolManager._preferred_name_filter(manager, valid_loaders)
        == expected_filter
    )


def test_preferred_name_filter_uses_default_loader_method_order(monkeypatch) -> None:
    _set_default_loader_option(monkeypatch, "merlin")
    loader_methods = erlab.io.loaders["merlin"].file_dialog_methods
    first_filter = "ALS BL4.0.3 Data (*.pxt *.ibw)"
    second_filter = "ALS BL4.0.3 Single File (*.pxt)"
    valid_loaders = {
        second_filter: loader_methods[second_filter],
        first_filter: loader_methods[first_filter],
    }
    manager = _manager_for_loader_preference()

    assert (
        ImageToolManager._preferred_name_filter(manager, valid_loaders) == first_filter
    )


def test_preferred_name_filter_uses_workspace_default_loader(example_loader) -> None:
    example_filter = "Example Raw Data (*.h5)"
    valid_loaders = {
        example_filter: erlab.io.loaders["example"].file_dialog_methods[example_filter],
    }
    manager = types.SimpleNamespace(
        _recent_name_filter=None,
        effective_interactive_options=(
            erlab.interactive._options.core.model_with_workspace_overrides(
                erlab.interactive.options.model,
                {"io/default_loader": "example"},
            )
        ),
    )

    assert (
        ImageToolManager._preferred_name_filter(manager, valid_loaders)
        == example_filter
    )


def test_manager_new_imagetool_uses_workspace_options(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager._set_workspace_option_overrides(
            {
                "colors/cmap/name": "viridis",
                "colors/max_rendered_abs_value": 12.0,
            }
        )
        data = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=("x", "y"))

        assert manager._data_ingress.receive_data([data], {}, show=False) == [True]

        tool = manager.get_imagetool(0)
        assert tool.slicer_area._options_model.colors.cmap.name == "viridis"
        assert tool.slicer_area.colormap_properties["cmap"] == "viridis"
        assert tool.array_slicer.display_value_abs_limit == 12.0


def test_manager_new_ktool_uses_current_workspace_options(
    qtbot,
    anglemap,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    from erlab.interactive.kspace import KspaceTool

    fields = ("a", "b", "c", "alpha", "beta", "gamma")
    defaults = erlab.interactive.options.model.ktool.bz
    default_values = tuple(getattr(defaults, f"default_{name}") for name in fields)
    with manager_context() as manager:
        assert manager._data_ingress.receive_data([anglemap], {}, show=False) == [True]
        parent = manager.get_imagetool(0)
        children: list[tuple[KspaceTool, tuple[float, ...]]] = []

        for values in (
            (4.12, 5.23, 6.34, 80.0, 95.0, 110.0),
            (7.89, 8.12, 9.23, 85.0, 100.0, 115.0),
            default_values,
        ):
            manager._set_workspace_option_overrides(
                {}
                if values == default_values
                else {
                    f"ktool/bz/default_{name}": value
                    for name, value in zip(fields, values, strict=True)
                }
            )
            parent.slicer_area.open_in_ktool()
            child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[-1]
            child = manager.get_childtool(child_uid)
            assert isinstance(child, KspaceTool)
            children.append((child, values))

            for tool, expected in children:
                assert (
                    tuple(getattr(tool, f"{name}_spin").value() for name in fields)
                    == expected
                )


def test_manager_figure_generated_code_uses_workspace_stylesheets(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager._set_workspace_option_overrides(
            {"figure/stylesheets": ["classic", "missing-style"]}
        )
        data = xr.DataArray(
            np.arange(4.0).reshape(2, 2),
            dims=("x", "y"),
            name="data",
        )
        assert manager._data_ingress.receive_data([data], {}, show=False) == [True]

        uid = manager.create_figure_from_targets((0,), show=False)
        if uid is None:
            raise AssertionError("Figure Composer tool was not created")
        tool = manager._child_node(uid).tool_window
        if tool is None:
            raise AssertionError("Figure Composer tool window is missing")

        code = tool.generated_code()

        assert "plt.style.use(['classic'])" in code
        assert "# Skipped unavailable stylesheets: 'missing-style'" in code


def test_open_multiple_files_preselects_default_loader_filter(
    monkeypatch,
    tmp_path: pathlib.Path,
    example_loader,
) -> None:
    _set_default_loader_option(monkeypatch, "example")
    file_path = tmp_path / "data_002.h5"
    example_filter = "Example Raw Data (*.h5)"
    valid_loaders = {
        "xarray HDF5 Files (*.h5)": (xr.load_dataarray, {"engine": "h5netcdf"}),
        example_filter: erlab.io.loaders["example"].file_dialog_methods[example_filter],
    }
    dialogs = []

    class _CancelNameFilterDialog:
        def __init__(
            self, parent, valid_loaders, *, loader_extensions=None, sample_paths=None
        ) -> None:
            self.checked_name = None
            assert list(sample_paths or ()) == [file_path]
            dialogs.append(self)

        def check_filter(self, name_filter: str | None) -> None:
            self.checked_name = name_filter

        def exec(self) -> bool:
            return False

    manager = types.SimpleNamespace(
        _recent_loader_kwargs_by_filter={},
        _recent_loader_extensions_by_filter={},
        _recent_name_filter=None,
        _available_file_loaders=lambda _paths=None: valid_loaders,
        _manager_loader_name_for_callable=(
            manager_base._builtin_loader_name_for_callable
        ),
        _manager_loader_name_for_entry=lambda name_filter, func: (
            "builtin:xarray-hdf5"
            if name_filter == "xarray HDF5 Files (*.h5)"
            else manager_base._builtin_loader_name_for_callable(func)
        ),
        _shared_loader_state=lambda: ({}, {}),
        effective_interactive_options=erlab.interactive.options.model,
    )
    manager._preferred_name_filter = types.MethodType(
        ImageToolManager._preferred_name_filter, manager
    )
    manager._select_loader_options = types.MethodType(
        ImageToolManager._select_loader_options, manager
    )
    monkeypatch.setattr(manager_base, "_NameFilterDialog", _CancelNameFilterDialog)
    monkeypatch.setattr(
        erlab.interactive.utils,
        "file_loaders",
        lambda *_args: valid_loaders,
    )

    manager_io._DataIngressController(manager).open_multiple_files([file_path])

    assert dialogs[-1].checked_name == example_filter


def test_manager_open_preselects_default_loader_filter(
    monkeypatch,
    example_loader,
) -> None:
    _set_default_loader_option(monkeypatch, "example")
    example_filter = "Example Raw Data (*.h5)"
    default_directory = "/example/default"
    directories: list[str] = []
    selected_filters: list[str] = []
    real_file_dialog = QtWidgets.QFileDialog

    class _FakeFileDialog:
        AcceptMode = real_file_dialog.AcceptMode
        FileMode = real_file_dialog.FileMode
        Option = real_file_dialog.Option

        def __init__(self, parent) -> None:
            pass

        def setAcceptMode(self, mode) -> None:
            pass

        def setFileMode(self, mode) -> None:
            pass

        def setNameFilters(self, filters) -> None:
            pass

        def setOption(self, option) -> None:
            pass

        def selectNameFilter(self, selected_filter: str) -> None:
            selected_filters.append(selected_filter)

        def setDirectory(self, directory: str) -> None:
            directories.append(directory)

        def exec(self) -> bool:
            return False

    class _FakeManager(QtCore.QObject):
        def __init__(self) -> None:
            super().__init__()
            self._recent_name_filter = None
            self._recent_directory = None
            self.effective_interactive_options = erlab.interactive.options.model

        def _recent_or_default_directory(self) -> str | None:
            return self._recent_directory or default_directory

        def _available_file_loaders(self, paths=None):
            return erlab.interactive.utils.file_loaders(paths)

    manager = _FakeManager()
    manager._preferred_name_filter = types.MethodType(
        ImageToolManager._preferred_name_filter, manager
    )
    monkeypatch.setattr(QtWidgets, "QFileDialog", _FakeFileDialog)
    monkeypatch.setattr(
        erlab.interactive.utils,
        "file_loaders",
        lambda *_args: {
            "xarray HDF5 Files (*.h5)": (
                xr.load_dataarray,
                {"engine": "h5netcdf"},
            ),
            example_filter: erlab.io.loaders["example"].file_dialog_methods[
                example_filter
            ],
        },
    )

    manager_io._DataIngressController(manager).open(native=False)

    assert selected_filters == [example_filter]
    assert directories == [default_directory]


def test_managed_imagetool_open_uses_default_directory_before_recent(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    default_dir = tmp_path / "default"
    default_dir.mkdir()
    options = erlab.interactive.options.model
    monkeypatch.setattr(
        erlab.interactive.options,
        "model",
        options.model_copy(
            update={
                "io": options.io.model_copy(
                    update={"default_directory": str(default_dir)}
                )
            }
        ),
    )
    directories: list[str] = []
    real_file_dialog = QtWidgets.QFileDialog

    class _FakeFileDialog:
        AcceptMode = real_file_dialog.AcceptMode
        FileMode = real_file_dialog.FileMode
        Option = real_file_dialog.Option

        def __init__(self, parent) -> None:
            pass

        def setAcceptMode(self, mode) -> None:
            pass

        def setFileMode(self, mode) -> None:
            pass

        def setNameFilters(self, filters) -> None:
            pass

        def setOption(self, option) -> None:
            pass

        def selectNameFilter(self, selected_filter: str) -> None:
            pass

        def setDirectory(self, directory: str) -> None:
            directories.append(directory)

        def exec(self) -> bool:
            return False

    monkeypatch.setattr(QtWidgets, "QFileDialog", _FakeFileDialog)
    monkeypatch.setattr(
        erlab.interactive.utils,
        "file_loaders",
        lambda *_args: {"xarray HDF5 Files (*.h5)": (xr.load_dataarray, {})},
    )

    with manager_context() as manager:
        itool(xr.DataArray(np.arange(4).reshape((2, 2)), dims=["x", "y"]), manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        manager.get_imagetool(0)._open_file(native=False)

    assert directories == [str(default_dir)]


@pytest.mark.parametrize("mode", ["dragdrop", "ask"])
def test_manager_open_files(
    qtbot,
    accept_dialog,
    test_data,
    mode,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager, tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/data.h5"
        test_data.to_netcdf(filename, engine="h5netcdf")

        with qtbot.waitExposed(manager):
            manager.show()
            manager.activateWindow()

        if mode == "dragdrop":
            mime_data = QtCore.QMimeData()
            mime_data.setUrls([QtCore.QUrl.fromLocalFile(filename)])
            evt = QtGui.QDropEvent(
                QtCore.QPointF(0.0, 0.0),
                QtCore.Qt.DropAction.CopyAction,
                mime_data,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )

            # Simulate drag and drop
            def trigger_drop():
                return manager.dropEvent(evt)
        else:

            def trigger_drop():
                return load_in_manager([filename], loader_name=None)

        accept_dialog(trigger_drop)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        xarray.testing.assert_identical(
            manager.get_imagetool(0).slicer_area.data, test_data
        )

        # Try reload
        with qtbot.wait_signal(manager.get_imagetool(0).slicer_area.sigDataChanged):
            manager.get_imagetool(0).slicer_area.reload()

        # Simulate drag and drop with wrong filter, retry with correct filter
        # Dialogs created are:
        # select loader → failed alert → retry → select loader
        def _choose_wrong_filter(dialog: _NameFilterDialog):
            assert (
                next(iter(dialog._valid_loaders.keys())) == "xarray HDF5 Files (*.h5)"
            )
            dialog._button_group.buttons()[-1].setChecked(True)

        def _choose_correct_filter(dialog: _NameFilterDialog):
            dialog._button_group.buttons()[0].setChecked(True)

        accept_dialog(
            trigger_drop,
            pre_call=[_choose_wrong_filter, None, None, _choose_correct_filter],
            chained_dialogs=4,
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        xarray.testing.assert_identical(
            manager.get_imagetool(1).slicer_area.data, test_data
        )


def test_manager_file_open_uses_selected_dataset_variable(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    stack_size = 8 * 1024 * 1024
    monkeypatch.setattr("threading.stack_size", lambda: stack_size)
    loader_stack_sizes: list[int] = []
    file_path = tmp_path / "multi.h5"
    file_path.touch()
    initial_second = xr.DataArray(
        np.ones((4, 5)),
        dims=("u", "v"),
        coords={"u": np.arange(4), "v": np.arange(5)},
        name="second",
    )
    updated_second = xr.DataArray(
        np.full((4, 5), 2.0),
        dims=("u", "v"),
        coords={"u": np.arange(4), "v": np.arange(5)},
        name="second",
    )
    selection = FileDataSelection(
        kind="dataset_variable",
        value="second",
    )
    datasets = {
        "current": xr.Dataset(
            {
                "first": xr.DataArray(np.zeros((2, 3)), dims=("x", "y")),
                "second": initial_second,
            }
        )
    }

    def _load_multi(_path: pathlib.Path) -> xr.Dataset:
        loader_stack_sizes.append(QtCore.QThread.currentThread().stackSize())
        return datasets["current"]

    def _select_second(data, parent=None):
        assert parent is not None
        return (
            imagetool_viewer_state._PreparedInputData(
                data=data["second"],
                selection=selection,
                source_ndim=data["second"].ndim,
                source_dtype=np.dtype(data["second"].dtype),
            ),
        )

    monkeypatch.setattr(
        imagetool_viewer_state,
        "_select_input_dataarrays",
        _select_second,
    )

    with manager_context() as manager:
        manager.show()
        manager._data_ingress.add_from_multiple_files(
            [],
            [file_path],
            [],
            _load_multi,
            {},
            lambda _failed: None,
        )

        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        tool = manager.get_imagetool(0)

        assert loader_stack_sizes == [stack_size]
        xr.testing.assert_identical(tool.slicer_area.data, initial_second)
        assert tool.slicer_area._load_func is not None
        assert tool.slicer_area._load_func[2] == selection

        datasets["current"] = xr.Dataset(
            {
                "inserted": xr.DataArray(np.full((2, 3), 5.0), dims=("x", "y")),
                "second": updated_second,
                "first": xr.DataArray(np.zeros((2, 3)), dims=("x", "y")),
            }
        )
        with qtbot.wait_signal(tool.slicer_area.sigDataChanged):
            tool.slicer_area.reload()

        xr.testing.assert_identical(tool.slicer_area.data, updated_second)


@pytest.mark.parametrize("case", ["cancel", "selection_error", "failed_reject"])
def test_manager_multifile_handler_selection_failure_branches(
    monkeypatch,
    tmp_path: pathlib.Path,
    case: str,
) -> None:
    file_path = tmp_path / "multi.h5"
    queued_path = tmp_path / "queued.h5"
    data = xr.Dataset({"signal": xr.DataArray(np.ones((2, 3)), dims=("x", "y"))})

    class _StatusBar:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def showMessage(self, message: str) -> None:
            self.messages.append(message)

    class _Manager(QtCore.QObject):
        def __init__(self) -> None:
            super().__init__()
            self._status_bar = _StatusBar()
            self._recent_directory: str | None = None
            self.received: list[
                tuple[tuple[typing.Any, ...], dict[str, typing.Any]]
            ] = []
            self._data_ingress = types.SimpleNamespace(receive_data=self._receive_data)

        def _receive_data(self, *args, **kwargs) -> None:
            self.received.append((args, kwargs))

    class _MessageDialog:
        def __init__(self, *args, **kwargs) -> None:
            self.args = args
            self.kwargs = kwargs

        def setDetailedText(self, text: str) -> None:
            self.detail = text

        def adjustSize(self) -> None:
            self.adjusted = True

        def exec(self) -> QtWidgets.QDialog.DialogCode:
            if case == "failed_reject":
                return QtWidgets.QDialog.DialogCode.Rejected
            return QtWidgets.QDialog.DialogCode.Accepted

    manager = _Manager()
    handler = manager_io._MultiFileHandler(
        manager,
        [queued_path] if case == "failed_reject" else [],
        lambda _path: data,
        {},
    )
    finished: list[
        tuple[list[pathlib.Path], list[pathlib.Path], list[pathlib.Path]]
    ] = []
    handler.sigFinished.connect(
        lambda loaded, aborted, failed: finished.append((loaded, aborted, failed))
    )
    monkeypatch.setattr(erlab.interactive.utils, "MessageDialog", _MessageDialog)
    monkeypatch.setattr(
        erlab.interactive.utils, "single_shot", lambda _obj, _ms, func: func()
    )

    if case == "cancel":
        monkeypatch.setattr(
            imagetool_viewer_state,
            "_select_input_dataarrays",
            lambda _data, _parent: None,
        )
        handler._on_loaded(file_path, data, None)

        assert handler.canceled == [file_path]
        assert finished == [([], [file_path], [])]
    elif case == "selection_error":

        def _raise_selection_error(_data, _parent):
            raise ValueError("bad selection")

        monkeypatch.setattr(
            imagetool_viewer_state,
            "_select_input_dataarrays",
            _raise_selection_error,
        )
        handler._on_loaded(file_path, data, None)

        assert handler.failed == [file_path]
        assert finished == [([], [], [file_path])]
    else:
        handler._on_failed(file_path, "Traceback\nboom")

        assert handler.failed == [file_path]
        assert finished == [([], [queued_path], [file_path])]


@pytest.mark.parametrize(
    ("receive_result", "loaded", "failed"),
    [
        ([True], True, False),
        ([False], False, True),
        (RuntimeError("delivery failed"), False, True),
    ],
)
def test_manager_multifile_handler_records_delivery_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    receive_result: list[bool] | Exception,
    loaded: bool,
    failed: bool,
) -> None:
    file_path = tmp_path / "source.dat"
    prepared = types.SimpleNamespace(
        data=xr.DataArray([1.0]),
        selection=FileDataSelection(kind="dataarray"),
        operations=(),
        source_ndim=1,
        source_dtype="float64",
    )

    def receive_data(*_args, **_kwargs):
        if isinstance(receive_result, Exception):
            raise receive_result
        return receive_result

    class _Manager(QtCore.QObject):
        def __init__(self) -> None:
            super().__init__()
            self._data_ingress = types.SimpleNamespace(receive_data=receive_data)
            self._status_bar = types.SimpleNamespace(showMessage=lambda *_args: None)

    manager = _Manager()
    handler = manager_io._MultiFileHandler(
        typing.cast("typing.Any", manager),
        [],
        lambda _path: xr.DataArray([1.0]),
        {},
    )
    monkeypatch.setattr(handler, "_load_next", lambda: None)
    monkeypatch.setattr(
        erlab.interactive.utils,
        "single_shot",
        lambda _obj, _ms, callback: callback(),
    )
    monkeypatch.setattr(
        handler, "_on_failed", lambda path, _details: handler.failed.append(path)
    )

    handler._deliver_and_queue(file_path, (prepared,), None)

    assert (file_path in handler.loaded) is loaded
    assert (file_path in handler.failed) is failed


def test_extension_loader_owner_uses_bound_adapter_owner() -> None:
    class _Loader:
        script_name = "lab_loader.py"
        source_hash = "a" * 64
        loader_id = "load_data"

        def load(self, _path: pathlib.Path) -> xr.DataArray:
            return xr.DataArray([1.0])

    loader = _Loader()

    assert manager_io._extension_loader_owner(loader.load) is loader
    assert manager_io._extension_loader_owner(xr.load_dataarray) is None


@pytest.mark.parametrize("case", ["loader_cancel", "non_loader"])
def test_manager_open_loader_selection_branches(
    monkeypatch,
    tmp_path: pathlib.Path,
    example_loader,
    case: str,
) -> None:
    file_path = tmp_path / "data_002.h5"
    name_filter = "Example Raw Data (*.h5)"

    class _FakeFileDialog:
        AcceptMode = QtWidgets.QFileDialog.AcceptMode
        FileMode = QtWidgets.QFileDialog.FileMode
        Option = QtWidgets.QFileDialog.Option

        def __init__(self, parent) -> None:
            pass

        def setAcceptMode(self, mode) -> None:
            pass

        def setFileMode(self, mode) -> None:
            pass

        def setNameFilters(self, filters) -> None:
            pass

        def setOption(self, option) -> None:
            pass

        def selectNameFilter(self, selected_filter: str) -> None:
            pass

        def setDirectory(self, directory: str) -> None:
            pass

        def exec(self) -> bool:
            return True

        def selectedFiles(self) -> list[str]:
            return [str(file_path)]

        def selectedNameFilter(self) -> str:
            return name_filter

    def non_loader(*_args, **_kwargs) -> None:
        return None

    add_calls: list[tuple[tuple[typing.Any, ...], dict[str, typing.Any]]] = []
    select_calls: list[tuple[typing.Any, ...]] = []

    def _select_loader_options(*args, **kwargs):
        select_calls.append((*args, kwargs))

    class _FakeManager(QtCore.QObject):
        def __init__(self) -> None:
            super().__init__()
            self._recent_name_filter = None
            self._recent_directory = None
            self.effective_interactive_options = erlab.interactive.options.model
            self._select_loader_options = _select_loader_options

        def _recent_or_default_directory(self) -> str | None:
            return self._recent_directory

        def _available_file_loaders(self, paths=None):
            return erlab.interactive.utils.file_loaders(paths)

    manager = _FakeManager()
    manager._preferred_name_filter = types.MethodType(
        ImageToolManager._preferred_name_filter, manager
    )
    monkeypatch.setattr(QtWidgets, "QFileDialog", _FakeFileDialog)
    monkeypatch.setattr(
        erlab.interactive.utils,
        "file_loaders",
        lambda *_args: {
            name_filter: (
                erlab.io.loaders["example"].load
                if case == "loader_cancel"
                else non_loader,
                {},
            )
        },
    )

    ingress = manager_io._DataIngressController(manager)
    monkeypatch.setattr(
        ingress,
        "add_from_multiple_files",
        lambda *args, **kwargs: add_calls.append((args, kwargs)),
    )
    ingress.open(native=False)

    if case == "loader_cancel":
        assert len(select_calls) == 1
        assert list(select_calls[0][-1]["sample_paths"]) == [str(file_path)]
        assert add_calls == []
    else:
        assert select_calls == []
        assert len(add_calls) == 1


@pytest.mark.parametrize(
    "case",
    ["single_non_loader", "single_loader_cancel", "multiple_cancel", "multiple_accept"],
)
def test_open_multiple_files_loader_selection_branches(
    monkeypatch,
    tmp_path: pathlib.Path,
    example_loader,
    case: str,
) -> None:
    file_path = tmp_path / "data_002.h5"

    def non_loader(*_args, **_kwargs) -> None:
        return None

    loader_func = erlab.io.loaders["example"].load
    valid_loaders = {
        "single_non_loader": {"Plain Files (*.txt)": (non_loader, {"plain": True})},
        "single_loader_cancel": {"Example Raw Data (*.h5)": (loader_func, {})},
        "multiple_cancel": {
            "Example Raw Data (*.h5)": (loader_func, {}),
            "Plain Files (*.txt)": (non_loader, {}),
        },
        "multiple_accept": {
            "Example Raw Data (*.h5)": (loader_func, {}),
            "Plain Files (*.txt)": (non_loader, {"plain": True}),
        },
    }[case]
    select_result = {
        "single_non_loader": None,
        "single_loader_cancel": None,
        "multiple_cancel": None,
        "multiple_accept": ("Plain Files (*.txt)", non_loader, {"plain": True}),
    }[case]

    add_calls: list[
        tuple[
            list[pathlib.Path],
            list[pathlib.Path],
            list[pathlib.Path],
            Callable,
            dict[str, typing.Any],
        ]
    ] = []
    select_calls: list[tuple[list[str], str | None, list[pathlib.Path]]] = []

    def _select_loader_options(loaders, name_filter=None, *, sample_paths=None):
        select_calls.append((list(loaders), name_filter, list(sample_paths or ())))
        return select_result

    manager = types.SimpleNamespace(
        _recent_name_filter=None,
        _available_file_loaders=lambda _paths=None: valid_loaders,
        _select_loader_options=_select_loader_options,
    )
    ingress = manager_io._DataIngressController(manager)
    monkeypatch.setattr(
        ingress,
        "add_from_multiple_files",
        lambda loaded, queued, failed, func, kwargs, _: add_calls.append(
            (loaded, queued, failed, func, kwargs)
        ),
    )
    monkeypatch.setattr(
        erlab.interactive.utils,
        "file_loaders",
        lambda *_args: valid_loaders,
    )

    ingress.open_multiple_files([file_path])

    if case == "single_non_loader":
        assert select_calls == []
        assert manager._recent_name_filter == "Plain Files (*.txt)"
        assert add_calls == [
            ([], [file_path], [], non_loader, {"plain": True}),
        ]
    elif case == "single_loader_cancel":
        assert select_calls == [
            (["Example Raw Data (*.h5)"], "Example Raw Data (*.h5)", [file_path])
        ]
        assert add_calls == []
    elif case == "multiple_cancel":
        assert select_calls == [
            (["Example Raw Data (*.h5)", "Plain Files (*.txt)"], None, [file_path])
        ]
        assert add_calls == []
    else:
        assert select_calls == [
            (["Example Raw Data (*.h5)", "Plain Files (*.txt)"], None, [file_path])
        ]
        assert manager._recent_name_filter == "Plain Files (*.txt)"
        assert add_calls == [
            ([], [file_path], [], non_loader, {"plain": True}),
        ]


@pytest.mark.parametrize("entry_point", ["open", "drop"])
def test_manager_file_loads_with_loader_extensions(
    qtbot,
    accept_dialog,
    monkeypatch,
    example_loader,
    example_data_dir: pathlib.Path,
    entry_point: str,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = example_data_dir / "data_002.h5"
    name_filter = "Example Raw Data (*.h5)"

    def _file_loaders(*_args):
        return {name_filter: (erlab.io.loaders["example"].load, {})}

    def _set_loader_extensions(dialog: _NameFilterDialog) -> None:
        assert dialog.extensions_toggle.isVisible()
        assert not dialog.extensions_group.isVisible()
        dialog.extensions_toggle.setChecked(True)
        assert dialog.extensions_group.isVisible()
        dialog.loader_extension_lines["additional_coords"].setText("{'gui_extra': 7.0}")

    monkeypatch.setattr(erlab.interactive.utils, "file_loaders", _file_loaders)

    if entry_point == "open":
        monkeypatch.setattr(QtWidgets.QFileDialog, "exec", lambda self: True)
        monkeypatch.setattr(
            QtWidgets.QFileDialog, "selectedFiles", lambda self: [str(file_path)]
        )
        monkeypatch.setattr(
            QtWidgets.QFileDialog, "selectedNameFilter", lambda self: name_filter
        )

    with manager_context() as manager:
        if entry_point == "open":

            def _trigger_load():
                return manager.open(native=False)

        else:

            def _trigger_load():
                return manager._data_ingress.open_multiple_files([file_path])

        accept_dialog(_trigger_load, pre_call=_set_loader_extensions)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=10000)

        slicer_area = manager.get_imagetool(0).slicer_area
        assert float(slicer_area._data["gui_extra"]) == 7.0
        assert slicer_area._load_func is not None
        assert slicer_area._load_func[1]["loader_extensions"] == {
            "additional_coords": {"gui_extra": 7.0}
        }

        with qtbot.wait_signal(slicer_area.sigDataChanged, timeout=10000):
            slicer_area.reload()
        assert float(slicer_area._data["gui_extra"]) == 7.0

        tree = manager._workspace_controller.saving._to_datatree()
        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)
        accept_dialog(lambda: manager._from_datatree(tree))
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        restored_area = manager.get_imagetool(0).slicer_area
        assert restored_area._load_func is not None
        assert restored_area._load_func[1]["loader_extensions"] == {
            "additional_coords": {"gui_extra": 7.0}
        }
        with qtbot.wait_signal(restored_area.sigDataChanged, timeout=10000):
            restored_area.reload()
        assert float(restored_area._data["gui_extra"]) == 7.0


def test_manager_hover_tooltip(
    qtbot,
    accept_dialog,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    monkeypatch,
) -> None:
    with manager_context() as manager:
        manager.show()
        manager.activateWindow()

        itool([test_data, test_data, test_data], link=True, manager=True)

        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        manager.get_imagetool(0).slicer_area._auto_chunk()
        manager.get_imagetool(1).slicer_area._auto_chunk()
        manager.get_imagetool(2).slicer_area._auto_chunk()
        select_tools(manager, [0])
        manager._update_info()
        assert "Chunks" in metadata_detail_map(manager)

        view = manager.tree_view

        model = view._model
        delegate = view._delegate

        index = model.index(0, 0)  # first tool
        option = QtWidgets.QStyleOptionViewItem()
        delegate.initStyleOption(option, index)
        option.rect = view.visualRect(index)
        _, dask_rect, link_rect, _ = delegate._compute_icons_info(
            option, index.internalPointer()
        )

        text = None

        def fake_show_text(pos, s, *args, **kwargs):
            nonlocal text
            text = s

        monkeypatch.setattr(QtWidgets.QToolTip, "showText", fake_show_text)

        # Hover over dask icon
        pos = dask_rect.center()
        event = QtGui.QHelpEvent(
            QtCore.QEvent.Type.ToolTip, pos, view.viewport().mapToGlobal(pos)
        )
        handled = delegate.helpEvent(event, view, option, index)

        assert handled
        assert_nonempty_tooltip(text)

        popup_positions: list[QtCore.QPoint] = []
        dask_menu = manager.get_imagetool(0)._dask_menu
        monkeypatch.setattr(dask_menu, "popup", popup_positions.append)
        click_tree_view_pos(view, dask_rect.center())
        assert popup_positions == [view.viewport().mapToGlobal(dask_rect.bottomLeft())]
        assert manager.get_imagetool(0).slicer_area.data_chunked

        # Hover over link icon
        text = None
        pos = link_rect.center()
        event = QtGui.QHelpEvent(
            QtCore.QEvent.Type.ToolTip, pos, view.viewport().mapToGlobal(pos)
        )
        handled = delegate.helpEvent(event, view, option, index)

        assert handled
        assert_nonempty_tooltip(text)

        accept_dialog(
            lambda: click_tree_view_pos(view, link_rect.center()),
            accept_call=lambda dialog: dialog.reject(),
        )
        assert manager.get_imagetool(0).slicer_area.is_linked
        assert manager.get_imagetool(1).slicer_area.is_linked
        assert manager.get_imagetool(2).slicer_area.is_linked

        accept_dialog(
            lambda: click_tree_view_pos(view, link_rect.center()),
            accept_call=lambda dialog: dialog.unlink_button.click(),
        )
        assert not manager.get_imagetool(0).slicer_area.is_linked
        assert manager.get_imagetool(1).slicer_area.is_linked
        assert manager.get_imagetool(2).slicer_area.is_linked

        wrapper = manager._tool_graph.root_wrappers[0]
        wrapper.set_watched_binding("sample", "sample kernel", connected=False)
        option = QtWidgets.QStyleOptionViewItem()
        delegate.initStyleOption(option, index)
        option.rect = view.visualRect(index)
        _, _, _, watched_rect = delegate._compute_icons_info(option, wrapper)
        assert watched_rect is not None

        text = None
        pos = watched_rect.center()
        event = QtGui.QHelpEvent(
            QtCore.QEvent.Type.ToolTip, pos, view.viewport().mapToGlobal(pos)
        )
        handled = delegate.helpEvent(event, view, option, index)
        assert handled
        assert_nonempty_tooltip(text)

        click_tree_view_pos(view, watched_rect.center())
        assert view._badge_menu is not None
        refresh_action, stop_action = view._badge_menu.actions()
        assert not refresh_action.isEnabled()

        wrapper.set_watched_binding("sample", "sample kernel", connected=True)
        click_tree_view_pos(view, watched_rect.center())
        assert view._badge_menu is not None
        refresh_action, stop_action = view._badge_menu.actions()
        assert refresh_action.isEnabled()
        with qtbot.wait_signal(manager._sigWatchedDataEdited) as blocker:
            refresh_action.trigger()
        assert blocker.args == ["sample", "sample kernel", "updated"]

        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "question",
            lambda *args, **kwargs: QtWidgets.QMessageBox.StandardButton.Cancel,
        )
        stop_action.trigger()
        assert wrapper.watched
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "question",
            lambda *args, **kwargs: QtWidgets.QMessageBox.StandardButton.Yes,
        )
        with qtbot.wait_signal(manager._sigWatchedDataEdited) as blocker:
            stop_action.trigger()
        assert blocker.args == ["sample", "sample kernel", "removed"]
        assert not wrapper.watched
        assert wrapper.watched_metadata() == {}

        # Hover outside icons
        text = None
        pos = dask_rect.topRight() + QtCore.QPoint(2, 0)
        event = QtGui.QHelpEvent(
            QtCore.QEvent.Type.ToolTip, pos, view.viewport().mapToGlobal(pos)
        )
        handled = delegate.helpEvent(event, view, option, index)
        assert not handled
        assert text is None


def test_manager_child_imagetool_dask_badge(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    monkeypatch,
) -> None:
    with manager_context() as manager:
        manager.show()
        manager.activateWindow()

        parent_tool = itool(test_data, manager=False, execute=False)
        assert isinstance(parent_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(parent_tool, show=False)

        child_tool = itool(test_data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        child_tool.slicer_area._auto_chunk()
        assert child_tool.slicer_area.data_chunked

        view = manager.tree_view
        model = view._model
        delegate = view._delegate

        parent_index = model.index(0, 0)
        view.expand(parent_index)
        QtWidgets.QApplication.processEvents()

        child_index = model._row_index(child_uid)
        child_node = manager._child_node(child_uid)
        child_option = delegate._option_for_index(view, child_index)
        assert not child_option.rect.isEmpty()

        _, dask_rect, _, _ = delegate._compute_icons_info(child_option, child_node)
        assert dask_rect is not None
        status_rect, _, _ = delegate._compute_child_status_info(
            child_option, child_node, right_edge=dask_rect.left()
        )
        assert status_rect is not None
        assert not dask_rect.intersects(status_rect)

        editor = QtWidgets.QLineEdit(view.viewport())
        delegate.updateEditorGeometry(editor, child_option, child_index)
        assert editor.geometry().right() < status_rect.left()
        editor.deleteLater()

        dask_badge = delegate._badge_at(child_option, child_index, dask_rect.center())
        assert dask_badge is not None
        assert dask_badge.kind == "dask"

        status_badge = delegate._badge_at(
            child_option, child_index, status_rect.center()
        )
        assert status_badge is not None
        assert status_badge.kind == "source_status"

        text = None

        def fake_show_text(pos, s, *args, **kwargs):
            nonlocal text
            text = s

        monkeypatch.setattr(QtWidgets.QToolTip, "showText", fake_show_text)

        event = QtGui.QHelpEvent(
            QtCore.QEvent.Type.ToolTip,
            dask_rect.center(),
            view.viewport().mapToGlobal(dask_rect.center()),
        )
        handled = delegate.helpEvent(event, view, child_option, child_index)
        assert handled
        assert_nonempty_tooltip(text)

        def _mouse_move(pos: QtCore.QPoint) -> QtGui.QMouseEvent:
            global_pos = view.viewport().mapToGlobal(pos)
            return QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(pos),
                QtCore.QPointF(global_pos),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )

        requested_cursors: list[QtCore.Qt.CursorShape | None] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "set_widget_cursor",
            lambda widget, shape: requested_cursors.append(shape),
        )
        delegate.eventFilter(view.viewport(), _mouse_move(dask_rect.center()))
        assert requested_cursors == [QtCore.Qt.CursorShape.PointingHandCursor]

        popup_positions: list[QtCore.QPoint] = []
        monkeypatch.setattr(child_tool._dask_menu, "popup", popup_positions.append)
        click_tree_view_pos(view, dask_rect.center())
        assert popup_positions == [view.viewport().mapToGlobal(dask_rect.bottomLeft())]

        source_dialog_parents: list[ImageToolManager] = []
        monkeypatch.setattr(
            child_node,
            "show_source_update_dialog",
            lambda *, parent: source_dialog_parents.append(parent),
        )
        click_tree_view_pos(view, status_rect.center())
        assert source_dialog_parents == [manager]


def test_manager_badge_hit_testing_edge_paths(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        manager.activateWindow()

        itool(test_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        view = manager.tree_view
        model = view._model
        delegate = view._delegate
        index = model.index(0, 0)
        wrapper = manager._tool_graph.root_wrappers[0]

        manager.get_imagetool(0).slicer_area._auto_chunk()
        view.refresh(0)
        option = delegate._option_for_index(view, index)
        _, dask_rect, _, _ = delegate._compute_icons_info(option, wrapper)
        assert dask_rect is not None

        delegate._scaled_font(option.font, delegate.tool_type_font_scale)
        delegate._font_metrics(option.font)
        delegate._text_width(option.font, "cached")
        assert delegate._scaled_font_cache
        assert delegate._font_metrics_cache
        assert delegate._text_width_cache
        for value in range(_MAX_TEXT_WIDTH_CACHE_SIZE + 1):
            delegate._text_width(option.font, f"watched-{value}")
        assert len(delegate._text_width_cache) == _MAX_TEXT_WIDTH_CACHE_SIZE
        assert (option.font.key(), "watched-0") not in delegate._text_width_cache
        assert (
            option.font.key(),
            f"watched-{_MAX_TEXT_WIDTH_CACHE_SIZE}",
        ) in delegate._text_width_cache
        delegate.eventFilter(
            view.viewport(), QtCore.QEvent(QtCore.QEvent.Type.FontChange)
        )
        assert not delegate._scaled_font_cache
        assert not delegate._font_metrics_cache
        assert not delegate._text_width_cache

        assert delegate._badge_at(option, QtCore.QModelIndex(), QtCore.QPoint()) is None
        malformed_pointer = object()
        assert (
            delegate._badge_at(
                option,
                model.createIndex(0, 0, malformed_pointer),
                option.rect.center(),
            )
            is None
        )
        missing_child_index = model.createIndex(0, 0, "missing-child")
        assert (
            delegate._badge_at(option, missing_child_index, option.rect.center())
            is None
        )
        view._handle_badge_click(
            missing_child_index, _RowBadge("source_status", QtCore.QRect(), "")
        )
        for kind in ("dask", "link", "watched"):
            view._handle_badge_click(
                missing_child_index, _RowBadge(kind, QtCore.QRect(), "")
            )
        for kind in ("tool_type", "source_status"):
            view._handle_badge_click(index, _RowBadge(kind, QtCore.QRect(), ""))

        def _left_release(pos: QtCore.QPoint) -> QtGui.QMouseEvent:
            global_pos = view.viewport().mapToGlobal(pos)
            return QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                QtCore.QPointF(pos),
                QtCore.QPointF(global_pos),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )

        view.mouseReleaseEvent(_left_release(QtCore.QPoint(-10, -10)))
        view.mouseReleaseEvent(_left_release(option.rect.center()))

        def _mouse_move(pos: QtCore.QPoint) -> QtGui.QMouseEvent:
            global_pos = view.viewport().mapToGlobal(pos)
            return QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(pos),
                QtCore.QPointF(global_pos),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )

        requested_cursors: list[QtCore.Qt.CursorShape | None] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "set_widget_cursor",
            lambda widget, shape: requested_cursors.append(shape),
        )
        delegate.eventFilter(view.viewport(), _mouse_move(dask_rect.center()))
        assert requested_cursors[-1] == QtCore.Qt.CursorShape.PointingHandCursor

        delegate.eventFilter(view.viewport(), _mouse_move(option.rect.center()))
        assert requested_cursors[-1] is None

        delegate.eventFilter(view.viewport(), _mouse_move(QtCore.QPoint(-10, -10)))
        assert requested_cursors[-1] is None

        delegate.eventFilter(view.viewport(), QtCore.QEvent(QtCore.QEvent.Type.Leave))
        assert requested_cursors[-1] is None
        delegate.eventFilter(None, QtCore.QEvent(QtCore.QEvent.Type.Leave))
        delegate.eventFilter(None, _mouse_move(dask_rect.center()))

        fake_link_rect = QtCore.QRect(
            option.rect.left() + 4, option.rect.top() + 4, 16, 16
        )
        with monkeypatch.context() as patch:
            patch.setattr(
                delegate,
                "_compute_icons_info",
                lambda option_arg, wrapper_arg: (16, None, fake_link_rect, None),
            )
            patch.setattr(wrapper.slicer_area, "_linking_proxy", None)
            assert delegate._badge_at(option, index, fake_link_rect.center()) is None

        view._show_dask_badge_menu(
            types.SimpleNamespace(imagetool=None),
            QtCore.QRect(),
        )
        view._stop_watching_badge_target(wrapper)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(lambda: len(wrapper._childtool_indices) == 1, timeout=5000)
        child_uid = wrapper._childtool_indices[0]
        child_index = model._row_index(child_uid)
        child_node = manager._child_node(child_uid)
        child_option = delegate._option_for_index(view, child_index)
        assert (
            delegate._badge_at(child_option, child_index, child_option.rect.center())
            is None
        )

        source_dialog_parents: list[ImageToolManager] = []
        monkeypatch.setattr(
            child_node,
            "show_source_update_dialog",
            lambda *, parent: source_dialog_parents.append(parent),
        )
        view._handle_badge_click(
            child_index, _RowBadge("source_status", QtCore.QRect(), "")
        )
        assert source_dialog_parents == [manager]
