import ast
import contextlib
import enum
import functools
import json
import pathlib
import types
import typing
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError

import numpy as np
import pydantic
import pytest
import xarray
import xarray as xr
from pandas.errors import InvalidIndexError
from qtpy import QtCore, QtWidgets

import erlab
import erlab.interactive.imagetool.manager._widgets as manager_widgets
import erlab.interactive.imagetool.manager._wrapper as manager_wrapper
from erlab._provenance import (
    Application,
    EarlierStep,
    FileLoad,
    Follow,
    Pin,
    ProvenanceGraph,
)
from erlab._provenance._execution import reader_resolver, resolve_script_inputs
from erlab._provenance._model import (
    DerivationEntry,
    FileDataSelection,
    ScriptInput,
    ScriptInputDataRole,
    ToolProvenanceSpec,
    _ProvenanceDisplayRow,
    full_data,
    parse_tool_provenance_spec,
    script,
    selection,
    stamp_operation_group,
)
from erlab._provenance._operations import (
    AssignAttrsOperation,
    BoxcarFilterOperation,
    GaussianFilterOperation,
    InterpolationFromInputOperation,
    InterpolationOperation,
    IselOperation,
    QSelAggregationOperation,
    QSelOperation,
    ScriptCodeOperation,
    TransposeOperation,
    UniformInterpolationOperation,
)
from erlab._provenance._records import script_input_declarations
from erlab._provenance._revisions import _ProvenanceRevisionStore
from erlab.interactive import _persistence_constants
from erlab.interactive._fit2d import Fit2DTool
from erlab.interactive.derivative import DerivativeTool
from erlab.interactive.fermiedge import GoldTool
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.dialogs import (
    InterpolationDialog,
    ROIMaskDialog,
    ROIPathDialog,
    SelectionDialog,
    _UniformInterpolationDialog,
)
from erlab.interactive.imagetool.manager import fetch, replace_data
from erlab.interactive.imagetool.manager._dialogs import _RenameDialog
from erlab.interactive.imagetool.manager._io import _MultiFileHandler
from erlab.interactive.imagetool.manager._modelview import (
    _NODE_UID_ROLE,
    _ImageToolWrapperItemDelegate,
)
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    child_status_badge,
    click_child_status_badge,
    configure_goldtool_child,
    copy_full_code_for_uid,
    legacy_script_provenance,
    make_fit2d_child,
    menu_map_by_object_name,
    metadata_derivation_texts,
    metadata_detail_map,
    metadata_items,
    open_netcdf_scans,
    publish_legacy_result,
    select_child_tool,
    select_metadata_rows,
    select_tools,
    set_transform_launch_mode,
    show_legacy_script_result,
    trigger_menu_action,
    wait_for_idle_work,
)
from tests.interactive.imagetool.manager.provenance._common import (
    _legacy_two_input_spec,
    _manager_replay_file_spec,
    _reopen_history,
    _set_selection_point,
    _set_selection_range,
)
from tests.interactive.imagetool.manager.workspace._support import (
    _assert_tool_results_stored_once,
    _edit_current_workspace_payload_attrs,
    _save_legacy_generation,
)


class _ManagedInputTestState(pydantic.BaseModel):
    pass


class _ManagedSumTool(erlab.interactive.utils.ToolWindow[_ManagedInputTestState]):
    StateModel = _ManagedInputTestState
    tool_name = "managed-sum-test"

    def __init__(self, data: xr.DataArray, weights: xr.DataArray | None = None) -> None:
        super().__init__()
        self._input_data = data
        self._input_weights = xr.zeros_like(data) if weights is None else weights
        self._data = data + self._input_weights
        self._status = _ManagedInputTestState()
        self.set_script_inputs(
            (
                ScriptInput(name="data", data_role="source"),
                ScriptInput(name="weights", data_role="source"),
            ),
            primary_input="data",
        )

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    @property
    def tool_status(self) -> _ManagedInputTestState:
        return self._status

    @tool_status.setter
    def tool_status(self, status: _ManagedInputTestState) -> None:
        self._status = status

    def _persistence_data_items(self) -> Mapping[str, xr.DataArray]:
        return {
            "<saved-tool-data>": self._input_data,
            "weights": self._input_weights,
        }

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._input_data = inputs["data"]
        self._input_weights = inputs["weights"]
        self._data = self._input_data + self._input_weights


class _ReloadCountingManagedSumTool(_ManagedSumTool):
    def __init__(self, data: xr.DataArray) -> None:
        super().__init__(data)
        self.update_calls = 0

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self.update_calls += 1
        super().update_inputs(inputs)


@pytest.mark.parametrize("checkpoint_role", ["raw", "resolved"])
def test_resolve_captured_input_applies_source_spec(checkpoint_role: str) -> None:
    data = xr.DataArray(np.arange(4), dims="x")
    source_spec = selection(IselOperation(kwargs={"x": slice(1, 3)}))
    expected = source_spec.apply(data)
    store = _ProvenanceRevisionStore()
    script_input = ScriptInput(
        name="data",
        revision_id=store.add(data),
        resolved_revision_id=(
            store.add(expected) if checkpoint_role == "resolved" else None
        ),
        follow_source=False,
        source_spec=source_spec.model_dump(mode="json"),
    )
    resolve = reader_resolver(store)
    resolved = resolve(script_input)
    assert resolved is not None
    assert resolved.data_role == checkpoint_role
    assert resolved.script_input is script_input
    xr.testing.assert_identical(
        resolved.data, expected if checkpoint_role == "resolved" else data
    )
    rebuilt, _refreshed = resolve_script_inputs(
        (script_input,),
        live_input_resolver=resolve,
    )
    xr.testing.assert_identical(rebuilt["data"], expected)
    missing = script_input.model_copy(
        update={"revision_id": "missing", "resolved_revision_id": None}
    )
    assert resolve(missing) is None


@pytest.mark.parametrize("refresh_first", [False, True])
def test_duplicate_after_replace_follows_the_copied_parent(
    manager_context, unsigned_console_workspace, refresh_first
):
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        parent = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        child = manager.add_imagetool_child(
            itool(data * 2, manager=False, execute=False),
            parent,
            show=False,
            provenance_spec=legacy_script_provenance(
                manager,
                (parent,),
                operation_label="Double",
                operation_code="derived = data_0 * 2",
            ),
        )
        manager._operations.submit(
            TransposeOperation(),
            {"data": Follow(child)},
            placement="replace",
            destination=child,
            output_name="transposed",
        )
        if refresh_first:
            manager._node_for_target(parent).slicer_area.replace_source_data(data + 1)
            assert manager._operations.update(child)
        # The imported copy of the same expression has never been reviewed.
        workspace = manager._workspace_controller
        assert workspace.loading._load_workspace_file(
            unsigned_console_workspace,
            replace=False,
            associate=False,
            mark_dirty=True,
            select=False,
        )
        before = current_workspace_code_trust_manifest(manager)
        duplicate = manager._node_for_target(manager.duplicate_imagetool(parent))
        copied = manager._child_node(duplicate._childtool_indices[0])
        manager._node_for_target(parent).slicer_area.replace_source_data(data + 100)
        duplicate.slicer_area.replace_source_data(data + 10)

        graph = manager._operations.graph
        assert manager._operations.update(copied.uid)
        xr.testing.assert_identical(copied.current_source_data(), ((data + 10) * 2).T)
        assert graph.followed_entries(copied.uid) == {duplicate.uid}
        assert graph.is_stale(child)
        assert manager._operations.update(child)
        xr.testing.assert_identical(
            manager._child_node(child).current_source_data(), ((data + 100) * 2).T
        )
        assert current_workspace_code_trust_manifest(manager) == before
        assert workspace.issue_code_execution_capability(before.entries) is None


def test_duplicated_subtree_history_keeps_duplicated_source(
    qtbot, monkeypatch, manager_context
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:

        def window(value):
            return erlab.interactive.imagetool.ImageTool(value, _in_manager=True)

        def plus_one(node):
            return script(
                ScriptCodeOperation(label="Add one", code="derived = data + 1"),
                start_label="Calculation",
                primary_input="data",
                active_name="derived",
                script_inputs=(
                    manager._lineage_controller._script_input_for_node(
                        node, name="data"
                    ),
                ),
            )

        original = manager._node_for_target(
            manager.add_imagetool(window(data), show=False)
        )
        derived = manager._node_for_target(
            manager.add_imagetool_child(
                window(data + 1),
                original.uid,
                show=False,
                provenance_spec=plus_one(original),
            )
        )
        final_spec = plus_one(derived)
        manager.add_imagetool_child(
            window(data + 2), derived.uid, show=False, provenance_spec=final_spec
        )
        duplicate = manager._node_for_target(
            manager.duplicate_imagetool(original.index)
        )
        copied_derived = manager._child_node(duplicate._childtool_indices[0])
        target = manager._child_node(copied_derived._childtool_indices[0])
        historical_id = target.provenance_spec.replay_inputs[0].revision_id
        assert historical_id not in (None, final_spec.script_inputs[0].revision_id)
        # The first calculation on a copy must keep its unchanged inputs current.
        result = manager._operations.submit(
            TransposeOperation(),
            {"data": Follow(target.uid)},
            placement="detach",
            output_name="transposed",
        )
        for uid in (copied_derived.uid, target.uid, result):
            assert manager.dependency_status_for_uid(uid) == "current"
        original.slicer_area.replace_source_data(data + 100)
        assert manager.dependency_status_for_uid(result) == "current"
        duplicate.slicer_area.replace_source_data(data + 10)
        assert manager.dependency_status_for_uid(result) == "changed"
        select_child_tool(manager, target.uid)
        manager._update_info()
        row = next(
            row
            for row in target.derivation_display_rows
            if row.revision_id == historical_id
        )
        editor = manager._provenance_edit_controller
        monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
        monkeypatch.setattr(editor, "_show_unavailable", pytest.fail)
        monkeypatch.setattr(
            editor, "_show_failed", lambda title, exc: pytest.fail(f"{title}: {exc}")
        )
        assert editor.can_revert_row(row)[0]
        editor.revert_row(row)
        xr.testing.assert_identical(target.current_source_data(), data + 1)
        assert target.provenance_spec.replay_inputs[0].node_uid == duplicate.uid
        assert manager.dependency_status_for_uid(target.uid) == "changed"
        promoted_index = manager.promote_child_imagetool(target.uid)
        target = manager._node_for_target(promoted_index)
        manager.tree_view.clearSelection()
        select_tools(manager, [promoted_index])
        manager._update_info()
        assert not manager.reload_action.isVisible()
        manager.metadata_provenance_page.update_button.click()
        xr.testing.assert_identical(target.current_source_data(), data + 11)


def test_import_skips_loader_metadata_when_rebinding_inputs(monkeypatch, tmp_path):
    from erlab._provenance._revisions import _remap_provenance_revision_ids

    scan = ScriptInput(
        name="scan",
        revision_id="saved",
        provenance_spec=_manager_replay_file_spec(tmp_path / "scan.h5"),
    )
    spec = script(
        ScriptCodeOperation(label="Double", code="result = scan * 2"),
        start_label="Scan",
        active_name="result",
        script_inputs=(scan,),
    )
    store = _ProvenanceRevisionStore()

    def unexpected_read(self):
        pytest.fail("Rebinding an unrelated calculation parsed the file loader")

    monkeypatch.setattr(ScriptInput, "parsed_provenance_spec", unexpected_read)
    assert tuple(store.script_inputs(spec.replay_inputs)) == (scan,)
    assert _remap_provenance_revision_ids(spec, {"other": "copy"}) is spec


@pytest.mark.parametrize("transfer", ["duplicate", "import"])
def test_transfer_rebases_a_shared_revision_once(manager_context, tmp_path, transfer):
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        window = erlab.interactive.imagetool.ImageTool
        original = manager._node_for_target(
            manager.add_imagetool(window(data, _in_manager=True), show=False)
        )
        store = manager._provenance_revisions
        producer = script(
            ScriptCodeOperation(label="Double", code="result = raw * 2"),
            start_label="Double the input",
            active_name="result",
            script_inputs=(
                manager._lineage_controller._script_input_for_node(
                    original, name="raw"
                ),
            ),
        )
        revision = store.add(2 * data, producer, source_owner_uid=original.uid)
        spec = script(
            ScriptCodeOperation(label="Sum", code="result = left + right"),
            start_label="Sum",
            active_name="result",
            script_inputs=tuple(
                ScriptInput(name=name, revision_id=revision)
                for name in ("left", "right")
            ),
        )
        manager.add_imagetool_child(
            window(4 * data, _in_manager=True),
            original.uid,
            show=False,
            provenance_spec=spec,
        )
        if transfer == "duplicate":
            duplicate = manager._node_for_target(
                manager.duplicate_imagetool(original.index)
            )
        else:
            controller = manager._workspace_controller
            path = tmp_path / "shared.itws"
            controller.saving._save_workspace_document(path)
            assert controller.loading._load_workspace_file(
                path, replace=False, associate=False, mark_dirty=True, select=False
            )
            duplicate = manager._node_for_target(1)
        result = manager._child_node(duplicate._childtool_indices[0])
        left, right = result.provenance_spec.replay_inputs
        assert left.producer_revision_id == right.producer_revision_id
        assert left.producer_revision_id not in (revision, None)
        assert store.get(left.revision_id).source_owner_uid == duplicate.uid
        assert store.input_producer(left).replay_inputs[0].node_uid == duplicate.uid
        assert (
            store.get(revision).provenance_spec.replay_inputs[0].node_uid
            == original.uid
        )
        original.slicer_area.replace_source_data(data + 100)
        manager.get_imagetool(duplicate.index).slicer_area.replace_source_data(
            data + 10
        )
        reloaded = manager._operations.graph.replay_program(result.provenance_spec)
        xr.testing.assert_identical(reloaded.data, 4 * (data + 10))


@pytest.mark.parametrize("previous", ["original", "missing", "other-file", "refresh"])
def test_recover_edited_file_only_from_its_original_scan(tmp_path, previous):
    from erlab._provenance._migration import LegacyGraph
    from erlab._provenance._operations import ThinOperation

    scan = xr.DataArray(np.arange(24.0).reshape(6, 4), dims=("x", "eV"))
    path = tmp_path / "scan.nc"
    program = _manager_replay_file_spec(path, ThinOperation(mode="global", factor=2))
    store = _ProvenanceRevisionStore()
    graph = ProvenanceGraph(checkpoints=store)
    parent = None
    if previous != "missing":
        source = tmp_path / "other.nc" if previous == "other-file" else path
        parent = store.add(scan, _manager_replay_file_spec(source))
    result = scan[::2, ::2]
    current = store.add(
        result,
        program,
        primary_revision_id=parent,
        primary_checkpoint_required=previous != "refresh",
    )
    graph.adopt_checkpoint("result", current, store._captured_data(current))
    migrated = LegacyGraph(graph).recover({"result": current}, capture=pytest.fail)
    if previous == "original":
        assert migrated.entries["result"].source == current
        assert migrated.revisions[current].operands == (("data", parent),)
        assert migrated.revisions[parent].checkpointed
    else:
        assert migrated is None
        assert graph.initial_program("result") == program
    xr.testing.assert_identical(graph.data(current), result)


def test_input_plan_rejects_missing_captured_input() -> None:
    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())
    captured = ScriptInput(name="data", revision_id="missing", follow_source=False)
    plan = graph.plan_inputs((captured,), target_node_uid="owner")
    assert plan.unavailable_reason is not None


def test_input_plan_rejects_a_self_reference_and_a_closed_live_input():
    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())
    graph.add_source("owner", xr.DataArray([0.0]))
    owner = ScriptInput(name="data", node_uid="owner")
    assert graph.plan_inputs((owner,), target_node_uid="owner").unavailable_reason
    assert not graph.plan_inputs((owner,), target_node_uid="other").unavailable_reason
    graph.remove_entry("owner")
    plan = graph.plan_inputs((owner,), target_node_uid="other", allow_recorded=False)
    assert plan.unavailable_reason
    assert not plan.editors


def test_input_plan_checks_syntax_even_with_available_inputs() -> None:
    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())
    graph.add_source("source", xr.DataArray([0.0]))
    spec = script(
        ScriptCodeOperation(label="Invalid code", code="result = )"),
        start_label="Build result",
        active_name="result",
        script_inputs=(ScriptInput(name="data", node_uid="source"),),
    )
    plan = graph.plan_inputs((), target_node_uid="result", program=spec)
    assert plan.unavailable_reason is not None


def test_input_plan_accepts_multiple_captured_inputs() -> None:
    store = _ProvenanceRevisionStore()
    graph = ProvenanceGraph(checkpoints=store)
    inputs = tuple(
        ScriptInput(
            name=name, revision_id=store.add(xr.DataArray([value])), follow_source=False
        )
        for name, value in (("data", 1), ("other", 2))
    )
    plan = graph.plan_inputs(inputs, target_node_uid="owner")
    assert plan.unavailable_reason is None
    assert not plan.editors
    assert not plan.live_uids


class _ManagedUnaryTool(erlab.interactive.utils.ToolWindow[_ManagedInputTestState]):
    StateModel = _ManagedInputTestState
    tool_name = "managed-unary-test"

    def __init__(
        self, data: xr.DataArray, *, data_role: ScriptInputDataRole = "source"
    ) -> None:
        super().__init__()
        self._data = data
        self._status = _ManagedInputTestState()
        self.update_calls = 0
        self.set_script_inputs(
            (ScriptInput(name="data", data_role=data_role),),
            primary_input="data",
        )

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    @property
    def tool_status(self) -> _ManagedInputTestState:
        return self._status

    @tool_status.setter
    def tool_status(self, status: _ManagedInputTestState) -> None:
        self._status = status

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self.update_calls += 1
        self._data = inputs["data"]


@pytest.mark.parametrize("action", ["metadata", "restore"])
def test_automatic_named_input_refresh_uses_published_checkpoint(
    qtbot, manager_context, action
) -> None:
    from erlab.interactive.imagetool.manager._metadata_editor import (
        MetadataCellEdit,
        MetadataField,
    )
    from erlab.interactive.imagetool.manager._provenance_edit._controller import (
        _ProvenanceCandidate,
    )

    original = xr.DataArray(np.arange(24.0).reshape(2, 3, 4), dims=("x", "y", "z"))
    with manager_context() as manager:
        root = erlab.interactive.imagetool.ImageTool(original, _in_manager=True)
        qtbot.addWidget(root)
        manager.add_imagetool(root, show=False)
        parent = manager._node_for_target(0)
        store = manager._provenance_revisions
        original_revision = parent.revision_id_for_role("source")
        edits = {
            0: (
                MetadataCellEdit(
                    MetadataField(kind="attribute", name="sample"), value="test"
                ),
            )
        }
        if action == "restore":
            assert manager._metadata_editor.apply_edits(edits)
        tool = _ManagedUnaryTool(parent.current_source_data())
        qtbot.addWidget(tool)
        tool._set_source_auto_update(True)
        manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        parent_revisions = {
            revision_id
            for revision_id in store.revision_ids
            if store.get(revision_id).source_owner_uid == parent.uid
        }
        if action == "metadata":
            assert manager._metadata_editor.apply_edits(edits)
            expected = original.assign_attrs(sample="test")
        else:
            candidate = _ProvenanceCandidate(
                node=parent,
                scope="display",
                spec=full_data(),
                recorded_revision=store.bind(original_revision, None),
            )
            manager._provenance_edit_controller._apply_candidates(
                (candidate,), where="Restore"
            )
            expected = original
        qtbot.wait_until(lambda: tool.update_calls > 0, timeout=5000)
        wait_for_idle_work(qtbot, manager)
        assert tool.script_inputs[0].revision_id == parent.current_revision_id
        xr.testing.assert_identical(tool.tool_data, expected)
        current_parent_revisions = {
            revision_id
            for revision_id in store.revision_ids
            if store.get(revision_id).source_owner_uid == parent.uid
        }
        if action == "metadata":
            assert current_parent_revisions == {
                *parent_revisions,
                parent.current_revision_id,
            }
            assert np.shares_memory(
                store._data[parent.current_revision_id].data,
                store._data[original_revision].data,
            )
        else:
            assert parent.current_revision_id == original_revision
            # The last reader has already moved off the replaced checkpoint.
            assert current_parent_revisions == {original_revision}
            manager._workspace_controller._discard_unreachable_provenance_revisions()
            assert store.revision_ids.intersection(parent_revisions) == {
                original_revision
            }


class _DeferredManagedSumTool(_ManagedSumTool):
    def __init__(self, data: xr.DataArray) -> None:
        super().__init__(data)
        self.pending_inputs: dict[str, xr.DataArray] | None = None
        self.update_calls = 0
        self.defer_updates = True

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
        self.update_calls += 1
        if not self.defer_updates:
            return False
        self.pending_inputs = dict(inputs)
        self._defer_source_refresh()
        return False

    def finish_deferred_update(self) -> None:
        if self.pending_inputs is None:
            raise RuntimeError("No deferred inputs are pending")
        self._data = self.pending_inputs["data"] + self.pending_inputs["weights"]
        self.pending_inputs = None
        self.finalize_source_refresh()


def _add_deferred_intermediate_managed_chain(
    manager: erlab.interactive.imagetool.manager.ImageToolManager,
    data: xr.DataArray,
    weights: xr.DataArray,
) -> tuple[
    _DeferredManagedSumTool,
    _ManagedUnaryTool,
    _ManagedUnaryTool,
    str,
]:
    for value in (data, weights):
        root = itool(value, manager=False, execute=False)
        if not isinstance(root, erlab.interactive.imagetool.ImageTool):
            raise TypeError("Expected ImageTool test input")
        manager.add_imagetool(root, show=False)

    upstream = _DeferredManagedSumTool(data + weights)
    upstream_uid = manager.add_childtool(
        upstream,
        script_inputs={"data": 0, "weights": 1},
        show=False,
    )
    upstream.set_script_inputs(
        upstream.script_inputs,
        primary_input="data",
        auto_update=False,
    )

    intermediate = _ManagedUnaryTool(upstream.tool_data)
    intermediate_uid = manager.add_childtool(
        intermediate,
        script_inputs={"data": upstream_uid},
        show=False,
    )

    target = _ManagedUnaryTool(intermediate.tool_data)
    target_uid = manager.add_childtool(
        target,
        script_inputs={"data": intermediate_uid},
        show=False,
    )
    target.set_script_inputs(
        target.script_inputs,
        primary_input="data",
        auto_update=False,
    )
    return upstream, intermediate, target, target_uid


def _assert_queued_refresh_chain(manager, source_uid, intermediate, target_uid):
    intermediate_uid = manager._node_uid_from_window(intermediate)
    assert intermediate_uid is not None
    graph = manager._operations.graph
    assert graph.source_refresh_queued(source_uid, intermediate_uid)
    assert graph.source_refresh_queued(intermediate_uid, target_uid)


def test_elided_value_label_keeps_full_text_during_resize(qtbot) -> None:
    class _FallbackStyleLabel(manager_widgets._ElidedValueLabel):
        def style(self) -> QtWidgets.QStyle | None:
            return None

    label = _FallbackStyleLabel("/very/long/path/to/data/scan_with_long_name.h5")
    qtbot.addWidget(label)
    label.setMargin(2)
    label.setIndent(4)
    label.resize(90, label.sizeHint().height())
    label.show()

    assert label.text() == label.full_text
    assert label.toolTip() == label.full_text
    assert label.sizeHint().width() > label.minimumSizeHint().width()
    assert label.grab().isNull() is False
    assert label.text() == label.full_text

    label.setText(None)
    assert label.text() == ""
    assert label.full_text == ""
    assert not hasattr(label, "clicked")
    assert label.cursor().shape() != QtCore.Qt.CursorShape.PointingHandCursor
    assert label.textInteractionFlags() == (
        QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
    )


def test_manager_metadata_added_label_does_not_force_splitter_width(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    long_time = "2024-01-02 03:04:05 Pacific Daylight Time (-0700)"

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        manager._set_metadata_fields(
            [
                manager_wrapper._MetadataField(
                    "Added",
                    long_time,
                    monospace=True,
                )
            ]
        )
        manager._update_metadata_pane()

        label = manager._metadata_detail_labels["Added"]
        assert isinstance(label, manager_widgets._ElidedValueLabel)
        assert label.text() == long_time
        assert label.full_text == long_time
        assert label.toolTip() == long_time
        assert label.textInteractionFlags() == (
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        assert (
            label.sizePolicy().horizontalPolicy()
            == QtWidgets.QSizePolicy.Policy.Ignored
        )
        key_label = typing.cast(
            "QtWidgets.QLabel",
            manager.metadata_details_layout.itemAtPosition(0, 0).widget(),
        )
        assert key_label.alignment() == (
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        assert label.alignment() == (
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        assert label.sizeHint().width() < label.fontMetrics().horizontalAdvance(
            long_time
        )
        assert manager.metadata_details_widget.minimumSizeHint().width() < (
            label.fontMetrics().horizontalAdvance(long_time)
        )


def test_manager_metadata_derivation_list_has_visible_splitter(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    rows = [
        _ProvenanceDisplayRow(DerivationEntry(f"Step {index}", "derived = data", True))
        for index in range(8)
    ]

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        assert manager.right_splitter.count() == 3
        assert manager.right_splitter.widget(2) is manager.metadata_group
        assert (
            manager.metadata_details_widget.parentWidget()
            is manager.metadata_details_page
        )
        assert (
            manager.metadata_derivation_list.parentWidget()
            is manager.metadata_provenance_page
        )
        assert not isinstance(
            manager.metadata_derivation_list.parentWidget(), QtWidgets.QSplitter
        )

        manager._set_metadata_node(
            typing.cast(
                "typing.Any",
                types.SimpleNamespace(
                    uid="node",
                    display_text="Node",
                    note="",
                    has_note=False,
                    is_imagetool=True,
                    type_badge_text="",
                    tool_window=None,
                    displayed_provenance_spec=full_data(),
                    passive_displayed_provenance_spec=full_data(),
                    metadata_fields=[
                        manager_wrapper._MetadataField("Kind", "ImageTool")
                    ],
                    derivation_display_rows=rows,
                    derivation_display_rows_cache_key=("node", None, None),
                ),
            )
        )

        assert manager.metadata_group.isVisible()
        assert manager.inspector_tabs.currentWidget() is manager.metadata_details_page
        assert manager.metadata_details_widget.isVisible()
        assert not manager.metadata_derivation_list.isVisible()
        manager.inspector_tabs.setCurrentWidget(manager.metadata_provenance_page)
        QtWidgets.QApplication.processEvents()
        assert manager.metadata_derivation_list.isVisible()
        handle = manager.right_splitter.handle(2)
        assert handle is not None
        qtbot.wait_until(handle.isVisible, timeout=5000)
        tree = manager.metadata_derivation_list
        assert tree.alternatingRowColors()
        assert tree.visualItemRect(tree.topLevelItem(0)).height() > 0
        assert (
            manager.metadata_derivation_list.maximumHeight()
            == manager_widgets._QWIDGETSIZE_MAX
        )

        manager.resize(640, 700)
        manager.right_splitter.setSizes([200, 160, 260])
        QtWidgets.QApplication.processEvents()
        assert manager.right_splitter.sizes()[2] > (
            manager.metadata_derivation_list.minimumHeight()
        )
        before_right_sizes = manager.right_splitter.sizes()
        before_list_height = manager.metadata_derivation_list.height()
        manager.right_splitter.moveSplitter(
            before_right_sizes[0] + before_right_sizes[1] - 40, 2
        )
        QtWidgets.QApplication.processEvents()
        after_right_sizes = manager.right_splitter.sizes()
        assert after_right_sizes[2] > before_right_sizes[2]
        assert manager.metadata_derivation_list.height() > before_list_height


def test_manager_compact_file_suffix(tmp_path) -> None:
    paths = [
        tmp_path / "scan_a.h5",
        tmp_path / "scan_b.h5",
        tmp_path / "scan_c.h5",
    ]

    assert manager_wrapper._compact_file_suffix(paths) == " (scan_a, scan_b, +1)"


@pytest.mark.parametrize(
    "path",
    [
        pathlib.Path(r"C:\Users\name\data\scan.h5"),
        pathlib.Path(r"\\server\share\data\scan.h5"),
        pathlib.Path("C:/Users/name/data/scan.h5"),
        pathlib.Path("/Users/name/data/scan.h5"),
    ],
)
def test_manager_compact_file_suffix_accepts_cross_platform_paths(
    path: pathlib.Path,
) -> None:
    assert manager_wrapper._compact_file_suffix([path]) == " (scan)"


@pytest.mark.parametrize("reader", ["none", "console", "script"])
def test_watched_frames_keep_only_consumed_inputs(manager_context, tmp_path, reader):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager._data_watched_update("scan", "kernel", scan)
        if reader == "console":
            _ = (ToolsNamespace(manager)[0] * 2).data
        elif reader == "script":
            show_legacy_script_result(
                manager,
                scan * 2,
                (0,),
                data_role="displayed",
                operation_label="Double",
                operation_code="derived = data_0 * 2",
            )

        def check_frames():
            revisions = manager._provenance_revisions
            latest = manager.get_imagetool(0).slicer_area.displayed_data
            xr.testing.assert_allclose(latest, scan + 100)
            frames = [
                revisions.resolve_data(key)
                for key in revisions.revision_ids
                if revisions.has_data(key)
            ]
            assert len(frames) <= (3 if reader == "script" else 1)
            if reader == "script":
                assert any(scan.equals(data) for data in frames)
                xr.testing.assert_allclose(
                    manager.get_imagetool(1).slicer_area.displayed_data, 2 * scan
                )
            else:
                assert all(latest.equals(data) for data in frames)

        for frame in range(1, 101):
            manager._data_watched_update("scan", "kernel", scan + frame)
            manager._flush_idle_work(force=True)
        check_frames()
        _reopen_history(manager, 0, tmp_path / "watched.itws")
        check_frames()


def test_manager_childtool_from_filtered_parent_uses_display_provenance(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["alpha", "eV"],
        coords={"alpha": np.arange(5, dtype=float), "eV": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"alpha": 1.0})
    expected = operation.apply(data)

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.apply_filter_operation(operation)
        parent_tool.slicer_area.open_in_meshtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child = manager.get_childtool(child_uid)
        item = child.script_inputs[0]
        graph = manager._operations.graph
        assert item.data_role == "displayed"
        assert item.revision_id == graph.current_revision(
            manager._node_for_target(0).uid
        )
        assert item.parsed_provenance_spec() is None
        xr.testing.assert_identical(graph.data(item.revision_id), expected)
        input_provenance = manager._provenance_revisions.input_history(item)
        assert input_provenance is not None
        display_code = input_provenance.display_code()
        assert display_code is not None
        namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
        xr.testing.assert_identical(namespace["derived"], expected)


def test_manager_filtered_parent_updates_source_bound_child(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["alpha", "eV"],
        coords={"alpha": np.arange(5, dtype=float), "eV": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"alpha": 1.0})
    expected = operation.apply(data)

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        child_tool = itool(data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        child_node = manager._child_node(child_uid)

        root_tool.slicer_area.apply_filter_operation(operation, emit_edited=True)

        qtbot.wait_until(
            lambda: (
                child_node.source_state == "fresh"
                and fetch(child_uid).identical(expected)
            ),
            timeout=5000,
        )
        xr.testing.assert_identical(fetch(child_uid), expected)
        assert child_node.provenance_spec is not None
        (operand,) = child_node.provenance_spec.replay_inputs
        graph = manager._operations.graph
        assert operand.revision_id == graph.current_revision(child_node.parent_uid)

        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(manager, "_prompt_replay_input_name", lambda _: "scan")
        manager._set_metadata_node(child_node)
        manager._copy_full_derivation_code()
        (code,) = copied
        namespace = _exec_generated_code(code, {"scan": data.copy(deep=True)})
        xr.testing.assert_identical(namespace["derived"], expected)


def test_manager_filtered_source_bound_child_refresh_keeps_filter(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["alpha", "eV"],
        coords={"alpha": np.arange(5, dtype=float), "eV": np.arange(5, dtype=float)},
    )
    updated = data + 100.0
    operation = GaussianFilterOperation(sigma={"alpha": 1.0})
    expected = operation.apply(updated)

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        child_tool = itool(data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        child_node = manager._child_node(child_uid)
        child_tool.slicer_area.apply_filter_operation(operation, emit_edited=True)

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        qtbot.wait_until(
            lambda: (
                child_node.source_state == "fresh"
                and fetch(child_uid).identical(expected)
            ),
            timeout=5000,
        )
        xr.testing.assert_identical(fetch(child_uid), expected)
        display_spec = child_node.displayed_provenance_spec
        assert display_spec is not None
        display_code = display_spec.display_code()
        assert display_code is not None
        assert "gaussian_filter" in display_code
        namespace = _exec_generated_code(
            display_code, {"data": updated.copy(deep=True)}
        )
        xr.testing.assert_identical(namespace["derived"], expected)


def test_manager_filtered_source_bound_child_failed_refresh_keeps_filter(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    bad_update = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["u", "y"],
        coords={"u": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"x": 1.0})
    expected = operation.apply(data)

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        child_tool = itool(data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        child_node = manager._child_node(child_uid)
        child_tool.slicer_area.apply_filter_operation(operation, emit_edited=True)

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, bad_update)

        qtbot.wait_until(
            lambda: child_node.source_state == "unavailable",
            timeout=5000,
        )
        xr.testing.assert_identical(fetch(child_uid), expected)
        assert child_tool.slicer_area._accepted_filter_provenance_operation == operation


@pytest.mark.parametrize("managed", [False, True])
def test_accepted_filter_captures_mutable_arguments(manager_context, managed):
    data = xr.DataArray(np.arange(25.0).reshape(5, 5), dims=("x", "y"))
    with manager_context() as manager:
        tool = itool(data, manager=False, execute=False)
        if managed:
            manager.add_imagetool(tool, show=False)
        operation = BoxcarFilterOperation(size={"y": 3})
        tool.slicer_area.apply_filter_operation(operation)
        operation.size["y"] = 5
        if not managed:
            manager.add_imagetool(tool, show=False)

        uid = manager._node_for_target(0).uid
        accepted = manager._operations.graph.display_filter(uid)
        assert accepted.operation == BoxcarFilterOperation(size={"y": 3})
        assert (
            tool.slicer_area._accepted_filter_provenance_operation == accepted.operation
        )


def test_manager_duplicate_filtered_child_records_filter_once(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["alpha", "eV"],
        coords={"alpha": np.arange(5, dtype=float), "eV": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"alpha": 1.0})
    expected = operation.apply(data)

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        child_tool = itool(data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        child_tool.slicer_area.apply_filter_operation(operation, emit_edited=True)

        duplicated_uid = manager.duplicate_childtool(child_uid)
        duplicated_node = manager._child_node(duplicated_uid)
        duplicated_tool = manager.get_imagetool(duplicated_uid)

        assert duplicated_node.source_spec is not None
        assert [op.op for op in duplicated_node.source_spec.operations] == []
        displayed_source = duplicated_node.displayed_source_spec
        assert displayed_source is not None
        (view,) = displayed_source.operations
        assert view.operation == operation
        display_code = duplicated_node.displayed_provenance_spec.display_code()
        assert display_code is not None
        assert display_code.count("gaussian_filter") == 1
        xr.testing.assert_identical(duplicated_tool.slicer_area.data, expected)


def test_manager_workspace_roundtrip_filtered_child_records_filter_once(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["alpha", "eV"],
        coords={"alpha": np.arange(5, dtype=float), "eV": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"alpha": 1.0})

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        child_tool = itool(data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        child_tool.slicer_area.apply_filter_operation(operation, emit_edited=True)

        tree = manager._workspace_controller.saving._to_datatree()
        saved = typing.cast(
            "xr.DataTree", tree[f"0/childtools/{child_uid}/imagetool"]
        ).to_dataset(inherit=False)
        state = json.loads(saved.attrs["itool_state"])
        assert state["filter_operation"]["op"] == "gaussian_filter"
        source_payload = json.loads(saved.attrs["manager_node_live_source_spec"])
        assert source_payload["operations"] == []

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)
        for node in tree.values():
            manager._workspace_controller.loading._load_workspace_node(
                typing.cast("xr.DataTree", node)
            )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        loaded_node = manager._child_node(child_uid)
        displayed_source = loaded_node.displayed_source_spec
        assert displayed_source is not None
        (view,) = displayed_source.operations
        assert view.operation == operation

        updated = data + 10.0
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)
        expected = operation.apply(updated)
        qtbot.wait_until(
            lambda: fetch(child_uid).identical(expected),
            timeout=5000,
        )
        xr.testing.assert_identical(fetch(child_uid), expected)


def test_manager_operation_filter_preserves_output_binding(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    class _OutputToolState(pydantic.BaseModel):
        pass

    class _OutputTool(erlab.interactive.utils.ToolWindow[_OutputToolState]):
        StateModel = _OutputToolState
        tool_name = "output-dummy"

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data
            self._status = _OutputToolState()
            self.set_script_inputs(
                (ScriptInput(name="data", data_role="source"),),
                primary_input="data",
            )

        @property
        def tool_status(self) -> _OutputToolState:
            return self._status

        @tool_status.setter
        def tool_status(self, status: _OutputToolState) -> None:
            self._status = status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

        def output_imagetool_data(
            self, output_id: str | enum.Enum
        ) -> xr.DataArray | None:
            assert output_id == "out"
            return self._data + 10.0

        def output_imagetool_provenance(
            self, output_id: str | enum.Enum, data: xr.DataArray
        ) -> ToolProvenanceSpec | None:
            assert output_id == "out"
            del data
            return script(
                ScriptCodeOperation(label="Use output", code="result = data + 10"),
                start_label="Start from parent",
                active_name="result",
            )

    data = xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)),
        dims=["x", "y"],
        coords={"x": np.arange(3), "y": np.arange(4)},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        child = _OutputTool(data)
        child_uid = manager.add_childtool(
            child,
            script_inputs={"data": 0},
            show=False,
        )
        child_node = manager._child_node(child_uid)
        assert child_node.displayed_source_spec == child_node.source_spec
        initial_output = typing.cast("xr.DataArray", child.output_imagetool_data("out"))
        output_tool = itool(initial_output, manager=False, execute=False)
        assert isinstance(output_tool, erlab.interactive.imagetool.ImageTool)
        output_uid = manager.add_imagetool_child(
            output_tool,
            child_uid,
            show=False,
            provenance_spec=child.output_imagetool_provenance("out", initial_output),
            source_state="fresh",
            output_id="out",
        )
        operation = GaussianFilterOperation(sigma={"x": 1.0})
        output_tool.slicer_area.apply_filter_operation(operation, emit_edited=True)
        expected = operation.apply(initial_output)

        duplicated_uid = manager.duplicate_childtool(output_uid)
        duplicated_node = manager._child_node(duplicated_uid)
        assert duplicated_node.output_id == "out"
        assert duplicated_node.source_spec is None
        xr.testing.assert_identical(fetch(duplicated_uid), expected)

        tree = manager._workspace_controller.saving._to_datatree()
        saved = typing.cast(
            "xr.DataTree",
            tree[f"0/childtools/{child_uid}/childtools/{output_uid}/imagetool"],
        ).to_dataset(inherit=False)
        assert saved.attrs["manager_node_output_id"] == "out"
        state = json.loads(saved.attrs["itool_state"])
        assert state["filter_operation"]["op"] == "gaussian_filter"
        xr.testing.assert_identical(
            saved[_persistence_constants.ITOOL_DATA_NAME].rename(initial_output.name),
            initial_output,
        )


def test_manager_non_imagetool_node_displayed_provenance_uses_tool_provenance(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    class _StaticToolState(pydantic.BaseModel):
        value: int = 0

    class _StaticTool(erlab.interactive.utils.ToolWindow[_StaticToolState]):
        StateModel = _StaticToolState
        tool_name = "static-dummy"

        def __init__(
            self,
            data: xr.DataArray,
            provenance_spec: ToolProvenanceSpec,
        ) -> None:
            super().__init__()
            self._data = data
            self._status = _StaticToolState()
            self._provenance_spec = provenance_spec
            self.set_script_inputs(
                (ScriptInput(name="data", data_role="source"),),
                primary_input="data",
            )

        @property
        def tool_status(self) -> _StaticToolState:
            return self._status

        @tool_status.setter
        def tool_status(self, status: _StaticToolState) -> None:
            self._status = status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            self._data = inputs["data"]
            return True

        def current_provenance_spec(
            self, *, flush_deferred_restore: bool = True
        ) -> ToolProvenanceSpec | None:
            del flush_deferred_restore
            return self._provenance_spec

    data = xr.DataArray(np.arange(4.0), dims=("x",))
    provenance_spec = script(
        ScriptCodeOperation(label="Double data", code="result = data * 2"),
        start_label="Start from data",
        seed_code="data = source",
        active_name="result",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        child_uid = manager.add_childtool(
            _StaticTool(data, provenance_spec),
            script_inputs={"data": 0},
            show=False,
        )
        child_node = manager._child_node(child_uid)

        assert child_node.displayed_provenance_spec == provenance_spec


def test_manager_toolwindow_named_inputs_refresh_atomically(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class _MultiInputToolState(pydantic.BaseModel):
        value: int = 0

    class _MultiInputTool(erlab.interactive.utils.ToolWindow[_MultiInputToolState]):
        StateModel = _MultiInputToolState
        tool_name = "multi-input-dummy"

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data
            self._status = _MultiInputToolState()
            self.update_calls = 0
            self.set_script_inputs(
                (
                    ScriptInput(name="data", data_role="source"),
                    ScriptInput(name="weights", data_role="source"),
                ),
                primary_input="data",
            )

        @property
        def tool_status(self) -> _MultiInputToolState:
            return self._status

        @tool_status.setter
        def tool_status(self, status: _MultiInputToolState) -> None:
            self._status = status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self.update_calls += 1
            self._data = inputs["data"] + inputs["weights"]

    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("y", "x"),
        name="data",
    )
    weights = xr.ones_like(data).rename("weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in (data, weights, data + 100.0):
            root = itool(value, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

        rejected_tool = _MultiInputTool(data)
        qtbot.addWidget(rejected_tool)
        with pytest.raises(KeyError):
            manager.add_childtool(
                rejected_tool,
                script_inputs={"data": 0, "weights": "missing"},
                show=False,
            )
        assert all(item.node_uid is None for item in rejected_tool.script_inputs)
        with pytest.raises(ValueError, match="must match the ToolWindow"):
            manager.add_childtool(
                rejected_tool,
                script_inputs={"data": 0},
                show=False,
            )
        with pytest.raises(KeyError):
            manager.add_childtool(
                rejected_tool,
                script_inputs={"data": 0, "weights": 1},
                parent="missing",
                show=False,
            )
        with pytest.raises(ValueError, match="one of the named input targets"):
            manager.add_childtool(
                rejected_tool,
                script_inputs={"data": 0, "weights": 1},
                parent=2,
                show=False,
            )
        assert all(item.node_uid is None for item in rejected_tool.script_inputs)

        tool = _MultiInputTool(data + weights)
        child_uid = manager.add_childtool(
            tool,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )
        tool.set_script_inputs(
            tool.script_inputs,
            primary_input="data",
            auto_update=True,
        )

        child_node = manager._child_node(child_uid)
        assert child_node.parent_uid == manager._node_for_target(0).uid
        assert {
            ref.name for ref in manager._operations.graph.declared_inputs(child_uid)
        } == {
            "data",
            "weights",
        }

        observed = []
        graph = manager._operations.graph

        def record_update():
            observed.append(
                (
                    tool.source_state,
                    {
                        ref.name: ref.revision_id
                        for ref in graph.declared_inputs(child_uid)
                    },
                )
            )

        tool.sigDataChanged.connect(record_update)
        updated_weights = (weights * 3).rename("weights")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(1, updated_weights)
        qtbot.wait_until(lambda: tool.update_calls == 1, timeout=5000)
        assert observed == [
            (
                "fresh",
                {
                    "data": manager._node_for_target(0).current_revision_id,
                    "weights": manager._node_for_target(1).current_revision_id,
                },
            )
        ]
        xr.testing.assert_identical(tool.tool_data, data + updated_weights)
        assert tool.source_state == "fresh"

        auto_updated_data = (data + 10).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, auto_updated_data)
        wait_for_idle_work(qtbot, manager)
        assert tool.update_calls == 2
        xr.testing.assert_identical(tool.tool_data, auto_updated_data + updated_weights)
        assert tool.source_state == "fresh"

        tool.set_script_inputs(
            tool.script_inputs,
            primary_input="data",
            auto_update=False,
        )

        downstream = _ManagedUnaryTool(tool.tool_data)
        downstream_uid = manager.add_childtool(
            downstream,
            script_inputs={"data": child_uid},
            show=False,
        )
        downstream.set_script_inputs(
            downstream.script_inputs,
            primary_input="data",
            auto_update=True,
        )

        updated_data = (data + 20).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated_data)
        qtbot.wait_until(lambda: tool.source_state == "stale", timeout=5000)
        assert tool.update_calls == 2
        assert downstream.source_state == "stale"

        late_downstream = _ManagedUnaryTool(tool.tool_data)
        late_downstream_uid = manager.add_childtool(
            late_downstream,
            script_inputs={"data": child_uid},
            show=False,
        )
        assert late_downstream.source_state == "stale"

        assert manager._lineage_controller._refresh_source_chain_to_uid(downstream_uid)
        assert tool.update_calls == 3
        assert downstream.update_calls == 1
        xr.testing.assert_equal(tool.tool_data, updated_data + updated_weights)
        xr.testing.assert_identical(
            downstream.tool_data,
            updated_data + updated_weights,
        )
        assert downstream.source_state == "fresh"
        wait_for_idle_work(qtbot, manager)
        assert downstream.update_calls == 1

        tree_parent = _ManagedUnaryTool(updated_data)
        tree_parent_uid = manager.add_childtool(
            tree_parent,
            script_inputs={"data": 0},
            show=False,
        )
        nested_tool = _MultiInputTool(updated_data + updated_weights)
        manager.add_childtool(
            nested_tool,
            script_inputs={"data": tree_parent_uid, "weights": 1},
            show=False,
        )
        nested_tool.set_script_inputs(
            nested_tool.script_inputs,
            primary_input="data",
            auto_update=True,
        )
        wait_for_idle_work(qtbot, manager)

        nested_data = (updated_data + 5).rename("data")
        tree_parent._data = nested_data
        tree_parent.sigDataChanged.emit()
        wait_for_idle_work(qtbot, manager)
        assert nested_tool.update_calls == 1
        xr.testing.assert_identical(
            nested_tool.tool_data,
            nested_data + updated_weights,
        )

        manager.remove_imagetool(1)
        qtbot.wait_until(lambda: tool.source_state == "unavailable", timeout=5000)
        qtbot.wait_until(
            lambda: downstream.source_state == "unavailable",
            timeout=5000,
        )
        assert late_downstream.source_state == "unavailable"
        assert child_uid in manager._tool_graph.nodes
        assert downstream_uid in manager._tool_graph.nodes
        assert late_downstream_uid in manager._tool_graph.nodes


def test_managed_input_ancestor_refreshes_descendant_from_current_inputs(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in (data, weights):
            root = itool(value, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

        parent = _ManagedSumTool(data + weights)
        parent_uid = manager.add_childtool(
            parent,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )
        parent.set_script_inputs(
            parent.script_inputs,
            primary_input="data",
            auto_update=False,
        )

        descendant = _ManagedUnaryTool(parent.tool_data)
        descendant_uid = manager.add_childtool(
            descendant,
            script_inputs={"data": parent_uid},
            show=False,
        )
        descendant_node = manager._child_node(descendant_uid)

        updated_data = (data + 100.0).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated_data)
        qtbot.wait_until(lambda: parent.source_state == "stale", timeout=5000)
        qtbot.wait_until(
            lambda: descendant.source_state == "stale",
            timeout=5000,
        )

        assert manager._operations.graph.reload_problem(descendant_uid) is not None
        assert manager._lineage_controller._refresh_source_chain_to_uid(descendant_uid)
        xr.testing.assert_equal(parent.tool_data, updated_data + weights)
        xr.testing.assert_equal(descendant.tool_data, updated_data + weights)
        assert parent.source_state == "fresh"
        assert descendant.source_state == "fresh"

        manager.remove_imagetool(1)
        qtbot.wait_until(
            lambda: parent.source_state == "unavailable",
            timeout=5000,
        )
        assert descendant_node.graph.reload_target(descendant_uid) == descendant_uid
        assert manager._operations.graph.reload_problem(descendant_uid) is not None


@pytest.mark.parametrize("reload_mode", ["direct", "selected"])
def test_deferred_managed_reload_resumes_selected_descendant(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    reload_mode: str,
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        paths = (tmp_path / "data.h5", tmp_path / "weights.h5")
        for index, (value, path) in enumerate(
            zip((data, weights), paths, strict=True),
            start=1,
        ):
            value.to_netcdf(path, engine="h5netcdf")
            itool(
                value,
                manager=True,
                file_path=path,
                load_func=(
                    xr.load_dataarray,
                    {"engine": "h5netcdf"},
                    FileDataSelection(kind="dataarray"),
                ),
            )
            qtbot.wait_until(
                lambda expected_count=index: manager.ntools == expected_count,
                timeout=5000,
            )

        parent = _DeferredManagedSumTool(data + weights)
        parent_uid = manager.add_childtool(
            parent,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )
        parent.set_script_inputs(
            parent.script_inputs,
            primary_input="data",
            auto_update=False,
        )
        descendant = _ManagedUnaryTool(parent.tool_data)
        descendant_uid = manager.add_childtool(
            descendant,
            script_inputs={"data": parent_uid},
            show=False,
        )

        updated_data = (data + 100.0).rename("data")
        updated_data.to_netcdf(paths[0], engine="h5netcdf")
        assert manager._node_for_target(0).reload_source_data()
        qtbot.wait_until(lambda: parent.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: descendant.source_state == "stale", timeout=5000)

        if reload_mode == "direct":
            assert not manager._child_node(descendant_uid).reload_source_data()
        else:
            manager.tree_view.selectionModel().clearSelection()
            select_child_tool(manager, descendant_uid)
            manager.reload_selected()

        assert parent.pending_inputs is not None
        assert manager._operations.graph.source_refresh_queued(
            parent_uid, descendant_uid
        )

        parent.finish_deferred_update()

        qtbot.wait_until(lambda: parent.source_state == "fresh", timeout=5000)
        qtbot.wait_until(lambda: descendant.source_state == "fresh", timeout=5000)
        xr.testing.assert_equal(parent.tool_data, updated_data + weights)
        xr.testing.assert_equal(descendant.tool_data, updated_data + weights)
        assert not manager._operations.graph.has_pending_refreshes


def test_input_resolution_plan_classifies_each_live_fallback_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_input = ScriptInput(name="live", node_uid="live")
    recorded = script(
        ScriptCodeOperation(
            label="Use trusted code",
            code="import os\nresult = live + int(os.path.exists(os.devnull))",
        ),
        start_label="Build recorded input",
        active_name="result",
        script_inputs=(live_input,),
    )
    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())
    graph.add_source("live", xr.DataArray([2.0]))
    calls = []
    check = graph.open_input

    def count(binding):
        calls.append(binding)
        return check(binding)

    monkeypatch.setattr(graph, "open_input", count)
    plan = graph.plan_inputs(
        (ScriptInput(name="recorded", provenance_spec=recorded),),
        target_node_uid="target",
    )
    assert plan.unavailable_reason is None
    assert calls == [Follow("live")]


def test_pending_script_reload_rejects_missing_recorded_input() -> None:
    spec = script(
        start_label="Copy missing input",
        seed_code="result = missing",
        active_name="result",
        script_inputs=(ScriptInput(name="missing"),),
    )
    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())
    plan = graph.plan_inputs((), target_node_uid="pending", program=spec)
    assert plan.unavailable_reason is not None


def test_pending_script_reload_accepts_captured_revision() -> None:
    store = _ProvenanceRevisionStore()
    revision_id = store.add(xr.DataArray([1.0]))
    spec = script(
        start_label="Copy stored input",
        seed_code="result = data",
        active_name="result",
        script_inputs=(
            ScriptInput(name="data", revision_id=revision_id, follow_source=False),
        ),
    )
    graph = ProvenanceGraph(checkpoints=store)
    plan = graph.plan_inputs((), target_node_uid="pending", program=spec)
    assert plan.unavailable_reason is None


def test_owner_replay_source_does_not_resolve_nested_fallback_input() -> None:
    nested = script(
        start_label="Copy nested input",
        seed_code="nested = inner",
        active_name="nested",
        script_inputs=(ScriptInput(name="inner", node_snapshot_token=str(object())),),
    )
    spec = script(
        start_label="Copy recorded input",
        seed_code="result = data",
        active_name="result",
        script_inputs=(
            ScriptInput(
                name="data",
                provenance_spec=nested.model_dump(mode="json"),
            ),
        ),
    )
    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())
    plan = graph.plan_inputs((), target_node_uid="pending", program=spec)
    assert plan.unavailable_reason is not None


def test_deferred_live_managed_input_resumes_downstream_once(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in (data, weights):
            root = itool(value, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

        source = _DeferredManagedSumTool(data + weights)
        source_uid = manager.add_childtool(
            source,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )
        source.set_script_inputs(
            source.script_inputs,
            primary_input="data",
            auto_update=False,
        )
        downstream = _ManagedUnaryTool(source.tool_data)
        downstream_uid = manager.add_childtool(
            downstream,
            script_inputs={"data": source_uid},
            show=False,
        )
        downstream.set_script_inputs(
            downstream.script_inputs,
            primary_input="data",
            auto_update=True,
        )
        descendant = _ManagedUnaryTool(downstream.tool_data)
        descendant_uid = manager.add_childtool(
            descendant,
            script_inputs={"data": downstream_uid},
            show=False,
        )

        updated_data = (data + 100.0).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated_data)
        qtbot.wait_until(lambda: source.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: downstream.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: descendant.source_state == "stale", timeout=5000)

        assert not manager._lineage_controller._refresh_source_chain_to_uid(
            descendant_uid
        )
        assert source.pending_inputs is not None
        _assert_queued_refresh_chain(manager, source_uid, downstream, descendant_uid)
        assert source.update_calls == 1
        assert downstream.update_calls == 0

        assert not manager._lineage_controller._refresh_source_chain_to_uid(
            downstream_uid
        )
        assert source.update_calls == 1

        source.finish_deferred_update()

        expected = updated_data + weights
        qtbot.wait_until(lambda: source.source_state == "fresh", timeout=5000)
        qtbot.wait_until(lambda: downstream.source_state == "fresh", timeout=5000)
        qtbot.wait_until(lambda: descendant.source_state == "fresh", timeout=5000)
        wait_for_idle_work(qtbot, manager)
        xr.testing.assert_identical(source.tool_data, expected)
        xr.testing.assert_identical(downstream.tool_data, expected)
        xr.testing.assert_identical(descendant.tool_data, expected)
        assert downstream.update_calls == 1
        assert descendant.update_calls == 1
        assert not manager._operations.graph.has_pending_refreshes


@pytest.mark.parametrize("queued_update", ["deferred", "rejected"])
def test_deferred_managed_self_rerun_publication_order(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    queued_update: str,
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in (data, weights):
            root = itool(value, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

        source = _DeferredManagedSumTool(data + weights)
        source_uid = manager.add_childtool(
            source,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )
        source.set_script_inputs(
            source.script_inputs,
            primary_input="data",
            auto_update=True,
        )
        source_node = manager._child_node(source_uid)
        initial_snapshot = source_node.snapshot_token

        named = _ManagedUnaryTool(source.tool_data)
        named_uid = manager.add_childtool(
            named,
            script_inputs={"data": source_uid},
            show=False,
        )
        named.set_script_inputs(
            named.script_inputs,
            primary_input="data",
            auto_update=True,
        )

        tree_tool = itool(source.tool_data, manager=False, execute=False)
        assert isinstance(tree_tool, erlab.interactive.imagetool.ImageTool)
        tree_uid = manager.add_imagetool_child(
            tree_tool,
            source_uid,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        tree_updates: list[xr.DataArray] = []
        tree_tool.slicer_area.sigSourceDataReplaced.connect(tree_updates.append)

        first = (data + 100.0).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, first)
        qtbot.wait_until(lambda: source.update_calls == 1, timeout=5000)
        assert source._source_refresh_deferred is True

        latest = (data + 200.0).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, latest)
        qtbot.wait_until(
            lambda: manager._operations.graph.source_refresh_queued(
                source_uid,
                source_uid,
            ),
            timeout=5000,
        )

        dirty_uids: list[str] = []
        mark_node_data_dirty = manager._mark_node_data_dirty

        def record_node_data_dirty(uid: str) -> None:
            dirty_uids.append(uid)
            mark_node_data_dirty(uid)

        monkeypatch.setattr(manager, "_mark_node_data_dirty", record_node_data_dirty)
        if queued_update == "rejected":
            source.defer_updates = False
        source.finish_deferred_update()

        assert source.update_calls == 1
        qtbot.wait_until(lambda: source.update_calls == 2, timeout=5000)
        if queued_update == "rejected":
            wait_for_idle_work(qtbot, manager)
            expected = first + weights
            assert source._source_refresh_deferred is False
            assert source.source_state == "stale"
            assert source_node.snapshot_token != initial_snapshot
            assert dirty_uids.count(source_uid) == 1
            assert named.update_calls == 0
            assert tree_updates == []
            assert manager._operations.graph.dependency_status(named_uid) == "changed"
            xr.testing.assert_identical(source.tool_data, expected)
            xr.testing.assert_identical(named.tool_data, data + weights)
            xr.testing.assert_identical(fetch(tree_uid), data + weights)
            assert not manager._operations.graph.has_pending_refreshes
            return

        assert source._source_refresh_deferred is True
        assert source_node.snapshot_token == initial_snapshot
        assert source_uid not in dirty_uids
        assert named.update_calls == 0
        assert tree_updates == []
        xr.testing.assert_identical(named.tool_data, data + weights)
        xr.testing.assert_identical(fetch(tree_uid), data + weights)

        source.finish_deferred_update()

        qtbot.wait_until(lambda: named.update_calls == 1, timeout=5000)
        qtbot.wait_until(lambda: len(tree_updates) == 1, timeout=5000)
        wait_for_idle_work(qtbot, manager)
        expected = latest + weights
        xr.testing.assert_identical(source.tool_data, expected)
        xr.testing.assert_identical(named.tool_data, expected)
        xr.testing.assert_identical(fetch(tree_uid), expected)
        xr.testing.assert_identical(tree_updates[0], expected)
        assert named.update_calls == 1
        assert len(tree_updates) == 1
        assert source_node.snapshot_token != initial_snapshot
        assert dirty_uids.count(source_uid) == 1
        assert not manager._operations.graph.has_pending_refreshes


@pytest.mark.parametrize("manual_update", [False, True])
def test_deferred_managed_self_rerun_respects_disabled_auto_update(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    manual_update: bool,
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        source, _intermediate, target, target_uid = (
            _add_deferred_intermediate_managed_chain(manager, data, weights)
        )
        source_uid = manager._node_uid_from_window(source)
        assert source_uid is not None
        source.set_script_inputs(
            source.script_inputs,
            primary_input="data",
            auto_update=True,
        )

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, (data + 100.0).rename("data"))
        qtbot.wait_until(lambda: source.update_calls == 1, timeout=5000)
        assert source._source_refresh_deferred

        latest = (data + 200.0).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, latest)
        qtbot.wait_until(
            lambda: manager._operations.graph.source_refresh_queued(
                source_uid,
                source_uid,
            ),
            timeout=5000,
        )

        source._set_source_auto_update(False)
        if manual_update:
            assert not manager._lineage_controller._refresh_source_chain_to_uid(
                target_uid
            )

        source.finish_deferred_update()

        if not manual_update:
            wait_for_idle_work(qtbot, manager)
            assert source.update_calls == 1
            assert source.source_state == "stale"
            assert target.source_state == "stale"
            assert not manager._operations.graph.has_pending_refreshes
            return

        expected = latest + weights
        qtbot.wait_until(lambda: source.update_calls == 2, timeout=5000)
        assert source._source_refresh_deferred
        source.finish_deferred_update()
        qtbot.wait_until(lambda: target.source_state == "fresh", timeout=5000)
        xr.testing.assert_identical(source.tool_data, expected)
        xr.testing.assert_identical(target.tool_data, expected)
        assert source.update_calls == 2
        assert not manager._operations.graph.has_pending_refreshes


def test_deferred_reload_resumes_managed_target_after_intermediate_update(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        upstream, intermediate, target, target_uid = (
            _add_deferred_intermediate_managed_chain(manager, data, weights)
        )

        updated_data = (data + 100.0).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated_data)
        qtbot.wait_until(lambda: upstream.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: intermediate.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: target.source_state == "stale", timeout=5000)

        assert not manager._lineage_controller._refresh_source_chain_to_uid(target_uid)
        assert upstream.pending_inputs is not None
        upstream_uid = manager._node_uid_from_window(upstream)
        assert upstream_uid is not None
        _assert_queued_refresh_chain(manager, upstream_uid, intermediate, target_uid)

        upstream.finish_deferred_update()

        qtbot.wait_until(lambda: target.source_state == "fresh", timeout=5000)
        wait_for_idle_work(qtbot, manager)
        expected = updated_data + weights
        xr.testing.assert_identical(upstream.tool_data, expected)
        xr.testing.assert_identical(intermediate.tool_data, expected)
        xr.testing.assert_identical(target.tool_data, expected)
        assert intermediate.update_calls == 1
        assert target.update_calls == 1
        assert not manager._operations.graph.has_pending_refreshes


def test_deferred_abort_runs_newest_input_before_descendant_continuations(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        upstream, intermediate, target, target_uid = (
            _add_deferred_intermediate_managed_chain(manager, data, weights)
        )
        upstream_uid = manager._node_uid_from_window(upstream)
        assert upstream_uid is not None
        upstream.set_script_inputs(
            upstream.script_inputs,
            primary_input="data",
            auto_update=True,
        )
        upstream_node = manager._child_node(upstream_uid)
        initial_snapshot = upstream_node.snapshot_token

        first = (data + 100.0).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, first)
        qtbot.wait_until(lambda: upstream.update_calls == 1, timeout=5000)
        assert upstream._source_refresh_deferred is True
        assert not manager._lineage_controller._refresh_source_chain_to_uid(target_uid)
        _assert_queued_refresh_chain(manager, upstream_uid, intermediate, target_uid)

        latest = (data + 200.0).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, latest)
        qtbot.wait_until(
            lambda: manager._operations.graph.source_refresh_queued(
                upstream_uid, upstream_uid
            ),
            timeout=5000,
        )

        upstream.abort_source_refresh()

        assert upstream.update_calls == 2
        assert upstream._source_refresh_deferred is True
        assert upstream_node.snapshot_token == initial_snapshot
        assert intermediate.update_calls == 0
        assert target.update_calls == 0
        _assert_queued_refresh_chain(manager, upstream_uid, intermediate, target_uid)

        upstream.finish_deferred_update()

        expected = latest + weights
        qtbot.wait_until(lambda: target.source_state == "fresh", timeout=5000)
        xr.testing.assert_identical(upstream.tool_data, expected)
        xr.testing.assert_identical(intermediate.tool_data, expected)
        xr.testing.assert_identical(target.tool_data, expected)
        assert intermediate.update_calls == 1
        assert target.update_calls == 1
        assert not manager._operations.graph.has_pending_refreshes


@pytest.mark.parametrize("accept_close", [False, True])
def test_managed_close_cancels_only_its_own_deferred_refresh_chain(
    qtbot, manager_context, accept_close: bool
) -> None:
    class _ClosingTool(_DeferredManagedSumTool):
        allow_close = accept_close

        def closeEvent(self, event) -> None:
            if not self.allow_close:
                event.ignore()
                return
            super().closeEvent(event)

    data = xr.DataArray([[1.0, 2.0], [3.0, 4.0]], dims=("x", "y"))
    with manager_context() as manager:
        for values in (data, data + 10):
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(values), show=False
            )
        closing = _ClosingTool(data)
        independent = _DeferredManagedSumTool(data)
        targets = {}
        for tool in (closing, independent):
            uid = manager.add_childtool(
                tool, script_inputs={"data": 0, "weights": 1}, show=False
            )
            tool.set_script_inputs(
                tool.script_inputs, primary_input="data", auto_update=True
            )
            targets[tool] = uid

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, data + 100)
        qtbot.wait_until(lambda: closing.update_calls == independent.update_calls == 1)
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, data + 200)
        graph = manager._operations.graph
        qtbot.wait_until(
            lambda: all(
                graph.source_refresh_queued(uid, uid) for uid in targets.values()
            )
        )
        pending = {tool: tool._input_state() for tool in targets}
        assert closing.close() is accept_close
        wait_for_idle_work(qtbot, manager)

        assert closing.update_calls == independent.update_calls == 1
        assert independent._input_state() == pending[independent]
        assert graph.source_refresh_queued(targets[independent], targets[independent])
        if accept_close:
            assert closing._input_state().pending is None
            assert closing.active_script_inputs == closing.script_inputs
            assert not closing._source_refresh_deferred
            assert not graph.source_refresh_queued(targets[closing], targets[closing])
        else:
            assert closing._input_state() == pending[closing]
            assert closing._source_refresh_deferred
            assert graph.source_refresh_queued(targets[closing], targets[closing])

        # Close the rejected window during test cleanup without starting its rerun.
        closing.abort_source_refresh(resume_pending=False)
        independent.abort_source_refresh(resume_pending=False)
        closing.allow_close = True


def test_deferred_abort_discards_descendant_continuations_without_rerun(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        upstream, intermediate, target, target_uid = (
            _add_deferred_intermediate_managed_chain(manager, data, weights)
        )
        upstream_uid = manager._node_uid_from_window(upstream)
        assert upstream_uid is not None
        upstream_node = manager._child_node(upstream_uid)
        initial_snapshot = upstream_node.snapshot_token

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, (data + 100.0).rename("data"))
        qtbot.wait_until(lambda: target.source_state == "stale", timeout=5000)
        assert not manager._lineage_controller._refresh_source_chain_to_uid(target_uid)
        assert upstream._source_refresh_deferred is True
        _assert_queued_refresh_chain(manager, upstream_uid, intermediate, target_uid)

        upstream.abort_source_refresh()

        assert upstream_node.snapshot_token == initial_snapshot
        assert upstream.source_state == "stale"
        assert intermediate.source_state == "stale"
        assert target.source_state == "stale"
        assert intermediate.update_calls == 0
        assert target.update_calls == 0
        assert not manager._operations.graph.has_pending_refreshes


def test_deferred_reload_clears_managed_target_after_intermediate_failure(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        upstream, intermediate, target, target_uid = (
            _add_deferred_intermediate_managed_chain(manager, data, weights)
        )

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, data + 100.0)
        qtbot.wait_until(lambda: upstream.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: intermediate.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: target.source_state == "stale", timeout=5000)

        assert not manager._lineage_controller._refresh_source_chain_to_uid(target_uid)
        upstream_uid = manager._node_uid_from_window(upstream)
        assert upstream_uid is not None
        _assert_queued_refresh_chain(manager, upstream_uid, intermediate, target_uid)

        def fail_update(_inputs: Mapping[str, xr.DataArray]) -> None:
            raise RuntimeError("intermediate update failed")

        monkeypatch.setattr(intermediate, "update_inputs", fail_update)
        upstream.finish_deferred_update()

        qtbot.wait_until(
            lambda: intermediate.source_state == "unavailable", timeout=5000
        )
        assert target.source_state == "unavailable"
        assert target.update_calls == 0
        assert not manager._operations.graph.has_pending_refreshes


def test_deferred_managed_input_failure_clears_descendant_continuation(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in (data, weights):
            root = itool(value, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

        source = _DeferredManagedSumTool(data + weights)
        source_uid = manager.add_childtool(
            source,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )
        source.set_script_inputs(
            source.script_inputs,
            primary_input="data",
            auto_update=False,
        )
        target = _ManagedUnaryTool(source.tool_data)
        target_uid = manager.add_childtool(
            target,
            script_inputs={"data": source_uid},
            show=False,
        )
        target.set_script_inputs(
            target.script_inputs,
            primary_input="data",
            auto_update=True,
        )
        descendant = _ManagedUnaryTool(target.tool_data)
        descendant_uid = manager.add_childtool(
            descendant,
            script_inputs={"data": target_uid},
            show=False,
        )

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, data + 100.0)
        qtbot.wait_until(lambda: source.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: target.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: descendant.source_state == "stale", timeout=5000)

        assert not manager._lineage_controller._refresh_source_chain_to_uid(
            descendant_uid
        )
        _assert_queued_refresh_chain(manager, source_uid, target, descendant_uid)

        def fail_update(_inputs: Mapping[str, xr.DataArray]) -> None:
            raise RuntimeError("target update failed")

        monkeypatch.setattr(target, "update_inputs", fail_update)
        source.finish_deferred_update()

        qtbot.wait_until(lambda: target.source_state == "unavailable", timeout=5000)
        assert descendant.source_state == "unavailable"
        assert not manager._operations.graph.has_pending_refreshes


def test_failed_live_input_reload_does_not_detach_to_recorded_fallback(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")
    recorded_fallback = script(
        start_label="Create fallback data",
        seed_code="data = xr.DataArray([-1.0, -2.0], dims='x')",
        active_name="data",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in (data, weights):
            root = itool(value, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

        source = _ManagedSumTool(data + weights)
        source_uid = manager.add_childtool(
            source,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )
        source.set_script_inputs(
            source.script_inputs,
            primary_input="data",
            auto_update=False,
        )
        downstream = _ManagedUnaryTool(source.tool_data)
        downstream_uid = manager.add_childtool(
            downstream,
            script_inputs={"data": source_uid},
            show=False,
        )
        binding = downstream.script_inputs[0].model_copy(
            update={"provenance_spec": recorded_fallback.model_dump(mode="json")}
        )
        downstream.set_script_inputs(
            (binding,),
            primary_input="data",
            auto_update=False,
        )

        updated_data = (data + 100.0).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated_data)
        qtbot.wait_until(lambda: source.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: downstream.source_state == "stale", timeout=5000)
        original = downstream.tool_data
        problems = []
        monkeypatch.setattr(manager._operations, "show_reload_problem", problems.append)
        assert not manager._child_node(downstream_uid).reload_source_data()
        assert problems
        assert downstream.source_state == "stale"
        assert downstream.update_calls == 0
        assert downstream.script_inputs[0].node_uid == source_uid
        xr.testing.assert_identical(downstream.tool_data, original)


@pytest.mark.parametrize("indirect", [False, True], ids=["self", "through-tool"])
def test_managed_input_cycle_cannot_replace_a_working_binding(
    manager_context, tmp_path, indirect
):
    data = xr.DataArray([1.0, 2.0], dims="x")
    fallback = script(
        start_label="Create fallback data",
        seed_code="data = xr.DataArray([-1.0, -2.0], dims='x')",
        active_name="data",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        tool = _ManagedUnaryTool(data)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        source = manager._node_for_target(0).uid
        other = manager.add_childtool(
            _ManagedUnaryTool(data), script_inputs={"data": uid}, show=False
        )
        original = tool.script_inputs
        circular = original[0].model_copy(
            update={
                "node_uid": other if indirect else uid,
                "provenance_spec": fallback.model_dump(mode="json"),
            }
        )
        with pytest.raises(ValueError, match="cycle"):
            tool.set_script_inputs((circular,), primary_input="data", state="stale")
        assert tool.script_inputs == original
        assert tool.source_state == "fresh"
        assert tool.update_calls == 0
        xr.testing.assert_identical(tool.tool_data, data)
        for restored in (False, True):
            if restored:
                _reopen_history(manager, 0, tmp_path / "acyclic.itws")
            graph = manager._operations.graph
            assert graph.live_sources(uid) == (source,)
            assert graph.followers(source) == (uid,)
            assert graph.followers(uid) == (other,)
            assert not graph.followers(other)


def test_imagetool_rejects_a_circular_input_before_replacing_its_file(
    manager_context, qtbot, tmp_path
):
    path = tmp_path / "source.h5"
    with manager_context() as manager:
        data = _open_scan(manager, qtbot, path)
        node = manager._node_for_target(0)
        spec = script(
            start_label="Copy input",
            seed_code="derived = data",
            active_name="derived",
            script_inputs=(ScriptInput(name="data", node_uid=node.uid),),
        )
        initial = node.provenance_spec
        with pytest.raises(ValueError, match="cycle"):
            node.set_displayed_provenance(spec)
        assert node.provenance_spec == initial
        assert not manager._operations.graph.followers(node.uid)
        xr.testing.assert_identical(node.current_public_data(), data)
        (data + 10).to_netcdf(path, engine="h5netcdf")
        assert node.reload_source_data()
        xr.testing.assert_identical(node.current_public_data(), data + 10)


@pytest.mark.parametrize("child", [False, True], ids=["root", "child"])
def test_new_imagetool_rejects_a_self_reference_before_registration(
    manager_context, qtbot, child
):
    data = xr.DataArray([1.0, 2.0], dims="x")
    with manager_context() as manager:
        if child:
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
            add = functools.partial(manager.add_imagetool_child, parent=0)
        else:
            add = manager.add_imagetool
        original = tuple(manager._tool_graph.nodes)
        spec = script(
            start_label="Copy input",
            seed_code="derived = data",
            active_name="derived",
            script_inputs=(ScriptInput(name="data", node_uid="copy"),),
        )
        tool = itool(data, manager=False, execute=False)
        qtbot.addWidget(tool)
        previous = tool.provenance_spec
        with pytest.raises(ValueError, match="cycle"):
            add(tool, uid="copy", provenance_spec=spec, show=False)
        assert tool.provenance_spec == previous
        assert tuple(manager._tool_graph.nodes) == original
        assert not manager._operations.graph.followers("copy")
        assert not manager._operations.graph.has_source("copy")


def test_managed_input_state_keeps_unavailable_over_stale(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="weights")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in (data, weights):
            root = itool(value, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

        data_input = _ManagedUnaryTool(data)
        data_input_uid = manager.add_childtool(
            data_input,
            script_inputs={"data": 0},
            show=False,
        )

        dependent = _ManagedSumTool(data + weights)
        dependent_uid = manager.add_childtool(
            dependent,
            script_inputs={"data": data_input_uid, "weights": 1},
            show=False,
        )
        dependent.set_script_inputs(
            dependent.script_inputs,
            primary_input="data",
            auto_update=False,
        )
        downstream = _ManagedUnaryTool(dependent.tool_data)
        manager.add_childtool(
            downstream,
            script_inputs={"data": dependent_uid},
            show=False,
        )

        manager.remove_imagetool(1)
        qtbot.wait_until(
            lambda: dependent.source_state == "unavailable",
            timeout=5000,
        )
        qtbot.wait_until(
            lambda: downstream.source_state == "unavailable",
            timeout=5000,
        )

        updated_data = (data + 100.0).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated_data)
        qtbot.wait_until(lambda: data_input.source_state == "stale", timeout=5000)

        assert dependent.source_state == "unavailable"
        assert downstream.source_state == "unavailable"


def test_managed_inputs_refresh_once_after_sibling_outputs_update(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class _State(pydantic.BaseModel):
        pass

    class _OutputTool(erlab.interactive.utils.ToolWindow[_State]):
        StateModel = _State
        tool_name = "multi-output-dummy"

        def __init__(self) -> None:
            super().__init__()
            self._generation = 0
            self._status = _State()
            self.set_script_inputs(
                (ScriptInput(name="data", data_role="source"),),
                primary_input="data",
            )

        @property
        def tool_status(self) -> _State:
            return self._status

        @tool_status.setter
        def tool_status(self, status: _State) -> None:
            self._status = status

        @property
        def tool_data(self) -> xr.DataArray:
            return xr.DataArray([self._generation], dims="x")

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            del inputs

        def output_imagetool_data(
            self, output_id: str | enum.Enum
        ) -> xr.DataArray | None:
            offset = {"values": 0.0, "uncertainty": 10.0}[str(output_id)]
            return xr.DataArray(
                [self._generation + offset], dims="x", name=str(output_id)
            )

        def output_imagetool_provenance(
            self, output_id: str | enum.Enum, data: xr.DataArray
        ) -> ToolProvenanceSpec | None:
            del output_id, data
            return None

    class _ConsumerTool(erlab.interactive.utils.ToolWindow[_State]):
        StateModel = _State
        tool_name = "multi-input-consumer-dummy"

        def __init__(self) -> None:
            super().__init__()
            self._status = _State()
            self._data = xr.DataArray([10.0], dims="x")
            self.update_calls = 0
            self.seen: list[tuple[float, float]] = []
            self.set_script_inputs(
                (
                    ScriptInput(name="values", data_role="source"),
                    ScriptInput(name="uncertainty", data_role="source"),
                ),
                primary_input="values",
            )

        @property
        def tool_status(self) -> _State:
            return self._status

        @tool_status.setter
        def tool_status(self, status: _State) -> None:
            self._status = status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self.update_calls += 1
            self.seen.append(
                (
                    float(inputs["values"].item()),
                    float(inputs["uncertainty"].item()),
                )
            )
            self._data = inputs["values"] + inputs["uncertainty"]

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root = itool(xr.DataArray([0.0], dims="x"), manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        output_tool = _OutputTool()
        output_tool_uid = manager.add_childtool(
            output_tool,
            script_inputs={"data": 0},
            show=False,
        )
        output_uids: dict[str, str] = {}
        output_imagetools: list[erlab.interactive.imagetool.ImageTool] = []
        for output_id in ("values", "uncertainty"):
            output_data = typing.cast(
                "xr.DataArray", output_tool.output_imagetool_data(output_id)
            )
            output_imagetool = itool(output_data, manager=False, execute=False)
            assert isinstance(output_imagetool, erlab.interactive.imagetool.ImageTool)
            output_imagetools.append(output_imagetool)
            output_uids[output_id] = manager.add_imagetool_child(
                output_imagetool,
                output_tool_uid,
                show=False,
                source_auto_update=True,
                output_id=output_id,
            )

        consumer = _ConsumerTool()
        manager.add_childtool(
            consumer,
            script_inputs=output_uids,
            parent=output_uids["values"],
            show=False,
        )
        consumer.set_script_inputs(
            consumer.script_inputs,
            primary_input="values",
            auto_update=True,
        )

        output_tool._generation = 1
        output_tool.sigDataChanged.emit()
        qtbot.wait_until(
            lambda: float(fetch(output_uids["uncertainty"]).item()) == 11.0,
            timeout=5000,
        )
        qtbot.wait_until(lambda: consumer.update_calls == 1, timeout=5000)

        assert consumer.update_calls == 1
        assert consumer.seen == [(1.0, 11.0)]


def test_managed_input_reload_uses_live_data_without_code_authorization(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    recorded_spec = script(
        ScriptCodeOperation(
            label="Evaluate recorded expression",
            code=("import os\nwith open(os.devnull):\n    pass\nderived = data"),
        ),
        start_label="Start from data",
        active_name="derived",
        script_inputs=(ScriptInput(name="data", label="Input"),),
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False, provenance_spec=recorded_spec)

        tool = _ManagedUnaryTool(data)
        child_uid = manager.add_childtool(
            tool,
            script_inputs={"data": 0},
            show=False,
        )
        tool.set_script_inputs(
            tool.script_inputs,
            primary_input="data",
            state="stale",
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "issue_code_execution_capability",
            lambda *_args, **_kwargs: pytest.fail(
                "live managed input requested code authorization"
            ),
        )

        assert manager._lineage_controller._refresh_source_chain_to_uid(child_uid)
        assert tool.source_state == "fresh"


def test_manager_update_ignores_unreachable_unsafe_live_input_fallback(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    left = xr.DataArray([1.0, 2.0], dims="x")
    right = xr.DataArray([10.0, 20.0], dims="x")
    unsafe_fallback = script(
        ScriptCodeOperation(
            label="Create recorded right input",
            code=("import os\nright = xr.DataArray([100.0, 200.0], dims='x')"),
        ),
        start_label="Create right input",
        active_name="right",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in (left, right):
            root = itool(value, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

        left_input = manager._lineage_controller._script_input_for_node(
            manager._node_for_target(0)
        ).model_copy(update={"name": "left"})
        right_input = manager._lineage_controller._script_input_for_node(
            manager._node_for_target(1)
        ).model_copy(
            update={
                "name": "right",
                "provenance_spec": unsafe_fallback.model_dump(mode="json"),
            }
        )
        derived_spec = script(
            ScriptCodeOperation(label="Add live inputs", code="result = left + right"),
            start_label="Add live inputs",
            seed_code="result = left",
            active_name="result",
            script_inputs=(left_input, right_input),
        )
        derived = itool(left + right, manager=False, execute=False)
        assert isinstance(derived, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(
            derived,
            show=False,
            provenance_spec=derived_spec,
        )
        authorized_code: list[str] = []
        controller = manager._workspace_controller
        issue = controller.issue_code_execution_capability

        def authorize(entries, **kwargs):
            entries = tuple(entries() if callable(entries) else entries)
            authorized_code.extend(entry.code for entry in entries)
            return issue(entries, **kwargs)

        monkeypatch.setattr(controller, "issue_code_execution_capability", authorize)

        derived_node = manager._node_for_target(2)
        updated_left = left + 100.0
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated_left)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_node.uid) == "changed",
            timeout=5000,
        )

        assert manager._operations.update(derived_node.uid)
        xr.testing.assert_identical(
            derived_node.current_public_data().rename(None),
            (updated_left + right).rename(None),
        )
        assert authorized_code
        assert not any("import os" in code for code in authorized_code)


def test_managed_input_recorded_fallback_tracks_nested_live_dependency(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="data")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root_node = manager._node_for_target(0)

        nested_input = manager._lineage_controller._script_input_for_node(
            root_node
        ).model_copy(update={"name": "source"})
        fallback = script(
            ScriptCodeOperation(
                label="Increment source",
                code="derived = source + 1",
            ),
            start_label="Start from source",
            active_name="derived",
            script_inputs=(nested_input,),
        )

        tool = _ManagedUnaryTool(data)
        child_uid = manager.add_childtool(
            tool,
            script_inputs={"data": 0},
            show=False,
        )
        tool.set_script_inputs(
            (
                ScriptInput(
                    name="data",
                    label="Missing derived input",
                    node_uid="missing-node",
                    data_role="source",
                    provenance_spec=fallback,
                ),
            ),
            primary_input="data",
            auto_update=False,
            state="stale",
        )

        assert {
            ref.source.entry_id
            for ref in manager._operations.graph.declared_inputs(child_uid)
        } == {"missing-node"}
        assert manager._operations.update(child_uid)
        xr.testing.assert_identical(tool.tool_data, data + 1)

        refreshed_input = tool.script_inputs[0]
        assert refreshed_input.node_uid is None
        refreshed_fallback = refreshed_input.parsed_provenance_spec()
        assert refreshed_fallback is not None
        assert refreshed_fallback.script_inputs[0].node_uid == root_node.uid
        assert {
            ref.source.entry_id
            for ref in manager._operations.graph.declared_inputs(child_uid)
        } == {root_node.uid}

        updated = (data + 10).rename("data")
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)
        qtbot.wait_until(lambda: tool.source_state == "stale", timeout=5000)


def test_live_managed_input_fallback_includes_source_transform(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(6.0),
        dims="x",
        coords={"x": np.arange(6)},
        name="data",
    )
    path = tmp_path / "transformed-input.h5"
    data.to_netcdf(path, engine="h5netcdf")
    source_spec = selection(IselOperation(kwargs={"x": slice(1, 5, 2)}))

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        itool(
            data,
            manager=True,
            file_path=path,
            load_func=(
                xr.load_dataarray,
                {"engine": "h5netcdf"},
                FileDataSelection(kind="dataarray"),
            ),
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        root = manager._tool_graph.root_wrappers[0]
        script_input = manager._lineage_controller._script_input_for_node(
            root
        ).model_copy(
            update={
                "name": "data",
                "source_spec": source_spec.model_dump(mode="json"),
            }
        )

        resolved = reader_resolver(manager._provenance_revisions)(script_input)
        assert resolved is not None
        assert resolved.data_role == "raw"
        xr.testing.assert_equal(resolved.data, data)
        expected = source_spec.apply(data)

        recorded_input = resolved.script_input.model_copy(
            update={"node_uid": None, "node_snapshot_token": None}
        )
        rebuilt, _refreshed = resolve_script_inputs((recorded_input,))
        xr.testing.assert_identical(rebuilt["data"], expected)


def test_detached_managed_input_updates_from_owner_snapshot(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    shift = xr.DataArray([10.0, 20.0], dims="x")

    with manager_context() as manager:
        manager.show()
        itool([data, shift], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        data_node = manager._node_for_target(0)
        shift_node = manager._node_for_target(1)
        data_input = manager._lineage_controller._script_input_for_node(
            data_node,
            name="data",
            detached_input_uid=data_node.uid,
            data_role="source",
        )
        assert data_input.node_uid is None
        assert data_input.revision_id is not None
        assert not data_input.follow_source
        assert data_input.node_snapshot_token is None
        xr.testing.assert_equal(
            manager._provenance_revisions.resolve_data(data_input.revision_id).rename(
                None
            ),
            data.rename(None),
        )
        spec = script(
            ScriptCodeOperation(label="Add inputs", code="result = data + shift"),
            start_label="Add inputs",
            active_name="result",
            script_inputs=(
                data_input,
                manager._lineage_controller._script_input_for_node(
                    shift_node,
                    name="shift",
                    data_role="source",
                ),
            ),
        )
        publish_legacy_result(
            data_node,
            data + shift,
            spec,
            replay_source_data=None,
        )
        assert data_node.replay_source_data is None
        assert manager._operations.graph.followed_entries(data_node.uid) == {
            shift_node.uid
        }

        updated_shift = shift + 100.0
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(1, updated_shift)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(data_node.uid) == "changed",
            timeout=5000,
        )

        assert manager._operations.update(data_node.uid)
        xr.testing.assert_equal(
            data_node.current_public_data().rename(None),
            (data + updated_shift).rename(None),
        )
        refreshed_data_input = {
            item.name: item for item in data_node.provenance_spec.replay_inputs
        }["data"]
        assert refreshed_data_input.node_uid is None
        assert refreshed_data_input.node_snapshot_token is None
        assert refreshed_data_input.revision_id == data_input.revision_id


def test_detached_derived_input_ignores_frozen_fallback_dependencies(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = xr.DataArray([1.0, 2.0], dims="x")
    shift = xr.DataArray([10.0, 20.0], dims="x")
    derived = source + 1.0

    with manager_context() as manager:
        manager.show()
        itool([source, shift], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        derived_index = show_legacy_script_result(
            manager,
            derived,
            (0,),
            operation_label="Increment data",
            operation_code="derived = data_0 + 1",
            data_role="source",
        )
        assert derived_index == 2
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        source_node = manager._node_for_target(0)
        shift_node = manager._node_for_target(1)
        derived_node = manager._node_for_target(derived_index)
        replacement_spec = legacy_script_provenance(
            manager,
            (derived_index, 1),
            operation_label="Add inputs",
            operation_code="result = data + shift",
            active_name="result",
            detached_input_uid=derived_node.uid,
            data_role="source",
            input_names=("data", "shift"),
        )
        publish_legacy_result(
            derived_node,
            derived + shift,
            replacement_spec,
            replay_source_data=None,
        )
        captured = replacement_spec.script_inputs[0]
        assert captured.revision_id is not None
        assert not captured.follow_source
        assert captured.node_uid is None
        assert captured.node_snapshot_token is None
        assert derived_node.replay_source_data is None
        xr.testing.assert_equal(
            manager._provenance_revisions.resolve_data(captured.revision_id).rename(
                None
            ),
            derived.rename(None),
        )

        assert manager._operations.graph.followed_entries(derived_node.uid) == {
            shift_node.uid
        }

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, source + 100.0)
        assert manager.dependency_status_for_uid(derived_node.uid) == "current"
        assert not manager._operations.graph.depends_on(
            derived_node.uid, source_node.uid
        )

        assert derived_node.uid not in manager._operations.graph.followers(
            source_node.uid
        )
        assert manager._operations.graph.followed_entries(derived_node.uid) == {
            shift_node.uid
        }
        assert manager.dependency_status_for_uid(derived_node.uid) == "current"

        updated_shift = shift + 100.0
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(1, updated_shift)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_node.uid) == "changed",
            timeout=5000,
        )
        assert manager._operations.update(derived_node.uid)
        xr.testing.assert_equal(
            derived_node.current_public_data().rename(None),
            (derived + updated_shift).rename(None),
        )
        assert manager.dependency_status_for_uid(derived_node.uid) == "current"


def test_detached_replacement_uses_captured_revision_without_owner_seed(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")

    with manager_context() as manager:
        manager.show()
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        node = manager._node_for_target(0)
        detached = manager._lineage_controller._script_input_for_node(
            node,
            name="data",
            detached_input_uid=node.uid,
            data_role="source",
        )
        spec = script(
            ScriptCodeOperation(label="Increment data", code="result = data + 1"),
            start_label="Increment data",
            active_name="result",
            script_inputs=(detached,),
        )

        publish_legacy_result(
            node,
            data + 1,
            spec,
            replay_source_data=None,
        )

        assert node.replay_source_data is None
        assert detached.revision_id is not None
        assert not detached.follow_source
        xr.testing.assert_equal(
            manager._provenance_revisions.resolve_data(detached.revision_id),
            data,
        )
        xr.testing.assert_equal(node.current_public_data().rename(None), data + 1)
        assert node.provenance_spec == spec
        assert manager._operations.update(node.uid)
        xr.testing.assert_equal(node.current_public_data().rename(None), data + 1)


def test_detached_replacement_rejects_indirect_input_cycle(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")

    with manager_context() as manager:
        manager.show()
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        dependent_index = show_legacy_script_result(
            manager,
            data + 1.0,
            (0,),
            operation_label="Increment data",
            operation_code="derived = data_0 + 1",
            data_role="source",
        )
        assert dependent_index == 1
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        node = manager._node_for_target(0)
        dependent_node = manager._node_for_target(dependent_index)
        assert manager._operations.graph.depends_on(dependent_node.uid, node.uid)
        replacement_spec = legacy_script_provenance(
            manager,
            (0, dependent_index),
            operation_label="Add inputs",
            operation_code="result = data + other",
            active_name="result",
            detached_input_uid=node.uid,
            data_role="source",
            input_names=("data", "other"),
        )

        with pytest.raises(ValueError, match="dependency cycle"):
            publish_legacy_result(
                node,
                data + dependent_node.current_public_data(),
                replacement_spec,
                replay_source_data=data,
            )

        xr.testing.assert_identical(node.current_public_data().rename(None), data)
        assert node.provenance_spec is None
        assert node.replay_source_data is None


def test_failed_detached_replacement_preserves_source_binding(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("y", "x"))
    source_spec = full_data(AssignAttrsOperation(attrs={"source": "child"}))
    child_data = source_spec.apply(data)

    with manager_context() as manager:
        manager.show()
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        child = itool(child_data, manager=False, execute=False)
        assert isinstance(child, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child,
            0,
            show=False,
            source_spec=source_spec,
            source_auto_update=True,
        )
        node = manager._child_node(child_uid)
        detached = manager._lineage_controller._script_input_for_node(
            node,
            name="data",
            detached_input_uid=node.uid,
            data_role="source",
        )
        replacement_spec = script(
            ScriptCodeOperation(label="Increment data", code="result = data + 1"),
            start_label="Increment data",
            active_name="result",
            script_inputs=(detached,),
        )
        provenance_before = node.provenance_spec
        snapshot_before = node.snapshot_token
        dependency_refs_before = manager._operations.graph.declared_inputs(node.uid)

        def fail_replacement(*args, **kwargs):
            raise RuntimeError("replacement failed")

        monkeypatch.setattr(node, "_install_graph_source", fail_replacement)

        with pytest.raises(RuntimeError, match="replacement failed"):
            publish_legacy_result(
                node,
                child_data + 1,
                replacement_spec,
                replay_source_data=child_data,
            )

        xr.testing.assert_identical(node.current_public_data(), child_data)
        assert node.source_spec == source_spec
        assert node.has_source_binding
        assert node.source_auto_update
        assert node.output_id is None
        assert node.provenance_spec == provenance_before
        assert node.replay_source_data is None
        assert node.snapshot_token == snapshot_before
        assert (
            manager._operations.graph.declared_inputs(node.uid)
            == dependency_refs_before
        )


def test_managed_input_auto_refresh_uses_fresh_live_script_source(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    other = xr.DataArray([10.0, 20.0], dims="x")

    with manager_context() as manager:
        manager.show()
        itool([data, other], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert (
            show_legacy_script_result(
                manager,
                data + other,
                (0, 1),
                operation_label="Add inputs",
                operation_code="derived = data_0 + data_1",
            )
            == 2
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        tool = _ManagedUnaryTool(data + other)
        tool._set_source_auto_update(True)
        child_uid = manager.add_childtool(
            tool,
            script_inputs={"data": 2},
            show=False,
        )
        binding_before = tool.script_inputs[0]
        source = manager._tool_graph.root_wrappers[2]

        updated = data + 100.0
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(source.uid) == "changed",
            timeout=5000,
        )

        assert manager._operations.update(source.uid)
        expected = updated + other
        qtbot.wait_until(
            lambda: tool.source_state == "fresh" and tool.tool_data.equals(expected),
            timeout=5000,
        )
        xr.testing.assert_equal(tool.tool_data.rename(None), expected.rename(None))

        binding_after = tool.script_inputs[0]
        assert binding_after.node_snapshot_token == source.snapshot_token
        assert binding_after.node_snapshot_token != binding_before.node_snapshot_token
        fallback = binding_after.parsed_provenance_spec()
        assert fallback is not None
        assert fallback.script_inputs[
            0
        ].revision_id == manager._operations.graph.current_revision(
            manager._tool_graph.root_wrappers[0].uid
        )
        assert manager.dependency_status_for_uid(child_uid) == "current"


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("reopen", [False, True])
@pytest.mark.parametrize("workflow", ["original", "duplicate", "duplicate-after-read"])
def test_hidden_program_uses_an_earlier_calculation_without_its_window(
    manager_context, tmp_path, fixed, reopen, workflow
):
    from erlab._provenance._model import ReplayStep, recipe
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        # A fork keeps the calculation by revision, without the original window.
        doubled = manager._node_for_target(1)
        item = ScriptInput(
            name="data",
            revision_id=doubled.current_revision_id,
            follow_source=not fixed,
        )
        program = recipe(
            ReplayStep(operation=AssignAttrsOperation(attrs={"output": True})),
            start_label="Use an earlier result",
            active_name="derived",
            primary_input="data",
            script_inputs=(item,),
        )
        result = (scan * 2).assign_attrs(output=True)
        window = itool(result, manager=False, execute=False)
        if workflow == "original":
            index = manager.add_imagetool(window, show=False, provenance_spec=program)
            manager.remove_imagetool(1)
            source_index = 0
            output = manager._node_for_target(index).uid
        else:
            child = manager.add_imagetool_child(
                window, 0, show=False, provenance_spec=program
            )
            manager.remove_imagetool(1)
            if workflow == "duplicate-after-read":
                manager._operations.observe(manager._child_node(child))
            index = manager.duplicate_imagetool(0)
            source_index = index
            (output,) = manager._node_for_target(index)._childtool_indices
        if reopen:
            _reopen_history(manager, index, tmp_path / "earlier.itws")
        source = manager._node_for_target(source_index).uid
        graph = manager._operations.graph
        assert graph.live_sources(output) == (() if fixed else (source,))
        assert graph.followers(source) == (() if fixed else (output,))
        tools[source_index].replace(scan + 10)
        assert graph.dependency_status(output) == (None if fixed else "changed")
        assert manager._operations.update(output)
        expected = result if fixed else ((scan + 10) * 2).assign_attrs(output=True)
        xr.testing.assert_identical(
            manager._node_for_target(output).current_public_data(), expected
        )
        if workflow != "original":
            assert graph.dependency_status(child) == (None if fixed else "current")
            xr.testing.assert_identical(
                manager._child_node(child).current_public_data(), result
            )


@pytest.mark.parametrize("transpose", [False, True])
def test_replacing_a_script_result_only_changes_the_displayed_scan(
    manager_context, tmp_path, transpose
):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        index = show_legacy_script_result(
            manager,
            scan * 2,
            (0,),
            operation_label="Double",
            operation_code="derived = data_0 * 2",
        )
        node = manager._node_for_target(index)
        if transpose:
            node.slicer_area.transpose_main_image()
        view_dims = scan.T.dims if transpose else scan.dims
        node._set_source_auto_update(True)
        manual = scan + 10
        manager._data_replace([manual], [index])
        manager._flush_idle_work(force=True)

        # Further view changes must still use the original program on Update.
        node.slicer_area.transpose_main_image()
        assert not manager._operations.graph.frame_input(node.uid)[1]
        node.slicer_area.transpose_main_image()

        for reopen in (False, True):
            if reopen:
                node = _reopen_history(manager, index, tmp_path / "manual.itws")
                manager._flush_idle_work(force=True)
            graph = manager._operations.graph
            xr.testing.assert_identical(node.current_public_data(), manual)
            assert node.slicer_area.data.dims == view_dims
            assert not list(graph.recorded_inputs(node.uid))
            assert tuple(graph.update_inputs(node.uid)) == (
                ("data_0", Follow(manager._node_for_target(0).uid)),
            )
            assert graph.auto_enabled(node.uid)

        manager._data_replace([scan + 3], [0])
        manager._flush_idle_work(force=True)
        expected = (scan + 3) * 2
        xr.testing.assert_identical(node.current_public_data(), expected)
        assert node.slicer_area.data.dims == view_dims


def test_hidden_programs_follow_the_full_chain_before_first_use(
    manager_context, tmp_path, monkeypatch
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        for index in range(2):
            result = show_legacy_script_result(
                manager,
                scan * 2 ** (index + 1),
                (index,),
                operation_label="Double",
                operation_code=f"derived = data_{index} * 2",
            )
            manager.get_imagetool(result).hide()
        output = _reopen_history(manager, 2, tmp_path / "chain.itws")
        graph = manager._operations.graph
        source, middle = (manager._node_for_target(i) for i in (0, 1))
        assert graph.depends_on(output.uid, source.uid)
        assert graph.dependency_status(output.uid) == "current"
        assert middle.window is None

        def reject_title_lookup():
            pytest.fail("Built a file label for an unopened window")

        with monkeypatch.context() as patch:
            patch.setattr(middle, "_file_label_paths", reject_title_lookup)
            ToolsNamespace(manager)[0].replace(scan + 10)
            manager._flush_idle_work(force=True)
        assert middle.window is None
        assert graph.is_stale(middle.uid)
        assert graph.is_stale(output.uid)
        assert graph.dependency_status(output.uid) == "changed"
        assert manager._operations.update(output.uid)
        xr.testing.assert_identical(output.current_public_data(), (scan + 10) * 4)
        assert graph.dependency_status(output.uid) == "current"


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_closed_input_of_hidden_program_before_first_update(
    manager_context, tmp_path, fixed, shared
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        for data in (scan, scan * 2):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        source = manager._node_for_target(0).uid
        index = show_legacy_script_result(
            manager,
            scan * 3,
            (0, 1),
            operation_label="Sum",
            operation_code="derived = data_0 + data_1",
            detached_input_uid=source if fixed else None,
        )
        tools = ToolsNamespace(manager)
        if shared:
            tools.itool(tools[0] * 4, manager=True, execute=False)
        _reopen_history(manager, index, tmp_path / "initial.itws")
        tools[0].replace(scan + 100)
        manager.remove_imagetool(0)
        if shared:
            manager.remove_imagetool(3)
        tools[1].replace(scan * 2 + 20)
        result = _reopen_history(manager, index, tmp_path / "closed.itws")
        xr.testing.assert_identical(result.current_public_data(), scan * 3)
        assert manager._operations.update(result.uid)
        expected = (scan if fixed else scan + 100) + (scan * 2 + 20)
        xr.testing.assert_identical(result.current_public_data(), expected)
        manager.remove_imagetool(index)
        assert not manager._operations.graph.has_source(source)


@pytest.mark.parametrize("fixed", [True, False])
def test_chunk_preserves_legacy_script_inputs(manager_context, tmp_path, fixed):
    original = xr.DataArray(np.arange(12.0).reshape(4, 3), dims=("x", "y"))
    other = xr.ones_like(original)
    with manager_context() as manager:
        for data in (original, other):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        reference = manager._node_for_target(1)
        target = show_legacy_script_result(
            manager,
            original + other,
            (0, 1),
            operation_label="Add inputs",
            operation_code="derived = data_0 + data_1",
            detached_input_uid=reference.uid if fixed else None,
        )
        node = manager._node_for_target(target)
        node.slicer_area._set_chunks({"x": 2})
        graph = manager._operations.graph
        reference.slicer_area.replace_source_data(other * 10)
        manager._flush_idle_work(force=True)
        assert graph.is_stale(node.uid) is not fixed
        manager.remove_imagetool(1)
        node = _reopen_history(manager, target, tmp_path / "chunks.itws")
        manager.get_imagetool(0).slicer_area.replace_source_data(original * 2)
        assert manager._operations.update(node.uid)
        # A fixed operand keeps the original value. A followed window
        # supplies its last value even if it closed before the first refresh.
        expected = (original * 2 + (other if fixed else other * 10)).chunk({"x": 2})
        actual = node.slicer_area.displayed_data
        assert actual.chunks == expected.chunks
        xr.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("group", [False, True], ids=["direct", "selected"])
def test_managed_input_reload_refreshes_script_source_once(
    qtbot, tmp_path, manager_context, group
):
    with manager_context() as manager:
        other = _open_scan(manager, qtbot, tmp_path / "other.nc")
        data = (other + 10).rename("data")
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        source_index = show_legacy_script_result(
            manager,
            data + other,
            (0, 1),
            operation_label="Add inputs",
            operation_code="derived = data_0 + data_1",
        )
        consumer = _ManagedUnaryTool(data + other)
        consumer_uid = manager.add_childtool(
            consumer, script_inputs={"data": source_index}, show=False
        )
        consumer.set_script_inputs(
            consumer.script_inputs, primary_input="data", auto_update=True
        )
        if group:
            descendant = _ManagedUnaryTool(consumer.tool_data)
            descendant_uid = manager.add_childtool(
                descendant, script_inputs={"data": consumer_uid}, show=False
            )
        updated = data + 100
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(1, updated)
        source = manager._node_for_target(source_index)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(source.uid) == "changed"
        )
        if group:
            manager.tree_view.selectionModel().clearSelection()
            select_tools(manager, [source_index])
            select_child_tool(manager, descendant_uid)
            manager.reload_selected()
        else:
            assert manager._child_node(consumer_uid).reload_source_data()
        wait_for_idle_work(qtbot, manager)
        for tool in (consumer, descendant) if group else (consumer,):
            assert tool.source_state == "fresh"
            xr.testing.assert_equal(tool.tool_data, updated + other)
            assert tool.update_calls == 1


@pytest.mark.parametrize(
    ("target", "change_memory"),
    [
        ("script", False),
        ("script", True),
        ("consumer", False),
        ("consumer", True),
        ("both_roles", False),
    ],
)
def test_managed_reload_resumes_after_deferred_script_result_input(
    qtbot, tmp_path, manager_context, monkeypatch, change_memory, target
):
    path = tmp_path / "weights.nc"
    with manager_context() as manager:
        weights = _open_scan(manager, qtbot, path)
        data = (weights + 10).rename("data")
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        source = _DeferredManagedSumTool(data + weights)
        source_uid = manager.add_childtool(
            source,
            script_inputs={"data": 1, "weights": 0},
            show=False,
        )
        source.set_script_inputs(
            source.script_inputs,
            primary_input="data",
            auto_update=False,
        )

        def add_script(role):
            source_input = manager._lineage_controller._script_input_for_node(
                manager._child_node(source_uid), name="data", data_role=role
            )
            fallback = script(
                start_label="Create recorded fallback",
                seed_code="data = xr.DataArray([-1.0, -2.0], dims='x')",
                active_name="data",
            )
            derived_spec = script(
                ScriptCodeOperation(
                    label="Increment managed input", code="derived = data + 1.0"
                ),
                start_label="Start from managed input",
                active_name="derived",
                script_inputs=(
                    source_input.model_copy(
                        update={"provenance_spec": fallback.model_dump(mode="json")}
                    ),
                ),
            )
            index = manager.add_imagetool(
                itool(source.tool_data + 1.0, manager=False, execute=False),
                show=False,
                provenance_spec=derived_spec,
            )
            return manager._node_for_target(index)

        derived_node = add_script("displayed")
        scripts = [derived_node]
        if target == "both_roles":
            scripts.append(add_script("source"))
            for node in scripts:
                manager._operations.observe(node)
        consumer = _ManagedUnaryTool(derived_node.current_public_data())
        consumer_uid = manager.add_childtool(
            consumer,
            script_inputs={"data": derived_node.index},
            show=False,
        )
        consumer.set_script_inputs(
            consumer.script_inputs,
            primary_input="data",
            auto_update=False,
        )

        updated = data
        if change_memory:
            updated = (data + 100.0).rename("data")
            with qtbot.wait_signal(manager._sigDataReplaced):
                replace_data(1, updated)
            qtbot.wait_until(lambda: source.source_state == "stale", timeout=5000)
        latest_weights = weights + 30
        latest_weights.to_netcdf(path, engine="h5netcdf")
        reads = _track_scan_reads(manager, monkeypatch)
        reviews = []

        def confirm(windows, files):
            reviews.append((tuple(files), reads.copy()))
            return True

        monkeypatch.setattr(manager._lineage_controller, "confirm_disk_reload", confirm)
        graph = manager._operations.graph
        manager.tree_view.clearSelection()
        if target == "consumer":
            requested = (consumer_uid,)
            select_child_tool(manager, consumer_uid)
        else:
            requested = tuple(node.uid for node in scripts)
            select_tools(manager, [node.index for node in scripts])
        assert graph.reload_preview(requested) == (str(path),) * len(requested)
        if len(requested) > 1:
            assert graph.reload_preview(requested[::-1]) == (str(path), str(path))
        manager._update_actions()
        assert manager.reload_action.isVisible()
        assert manager.reload_action.isEnabled()
        manager.reload_action.trigger()
        assert reviews == [((str(path),), [])]
        assert source.pending_inputs is not None
        xr.testing.assert_identical(source.pending_inputs["weights"], latest_weights)
        assert graph.source_refresh_queued(source_uid, requested[0])
        assert consumer.update_calls == 0

        source.finish_deferred_update()

        expected = updated + latest_weights + 1.0
        qtbot.wait_until(lambda: derived_node.current_public_data().equals(expected))
        xr.testing.assert_identical(source.tool_data, updated + latest_weights)
        for node in scripts:
            xr.testing.assert_identical(node.current_public_data(), expected)
            assert node.provenance_spec is not None
            assert node.provenance_spec.replay_inputs[0].node_uid == source_uid
        if target == "consumer":
            qtbot.wait_until(lambda: consumer.source_state == "fresh")
            xr.testing.assert_identical(consumer.tool_data, expected)
        else:
            xr.testing.assert_identical(consumer.tool_data, data + weights + 1.0)
        assert reads == [str(path)]
        assert consumer.update_calls == int(target == "consumer")
        assert not graph.has_pending_refreshes


def test_managed_multi_input_reload_refreshes_all_file_sources_once(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="value")
    weights = xr.DataArray([10.0, 20.0], dims="x", name="value")
    paths = (tmp_path / "data.h5", tmp_path / "weights.h5")
    for value, path in zip((data, weights), paths, strict=True):
        value.to_netcdf(path, engine="h5netcdf")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for index, (value, path) in enumerate(
            zip((data, weights), paths, strict=True),
            start=1,
        ):
            itool(
                value,
                manager=True,
                file_path=path,
                load_func=(
                    xr.load_dataarray,
                    {"engine": "h5netcdf"},
                    FileDataSelection(kind="dataarray"),
                ),
            )
            qtbot.wait_until(
                lambda expected_count=index: manager.ntools == expected_count,
                timeout=5000,
            )

        tool = _ReloadCountingManagedSumTool(data + weights)
        child_uid = manager.add_childtool(
            tool,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )
        tool.set_script_inputs(
            tool.script_inputs,
            primary_input="data",
            auto_update=True,
        )

        updated_data = data + 100.0
        updated_weights = weights + 1000.0
        for value, path in zip((updated_data, updated_weights), paths, strict=True):
            value.to_netcdf(path, engine="h5netcdf")

        assert manager._child_node(child_uid).reload_source_data()

        xr.testing.assert_identical(fetch(0), updated_data)
        xr.testing.assert_identical(fetch(1), updated_weights)
        xr.testing.assert_equal(tool.tool_data, updated_data + updated_weights)
        assert tool.update_calls == 1


def test_set_data_replaces_a_live_calculation(manager_context):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        tools.itool(tools[1] + 1, manager=True, execute=False)
        parent, target, child = (manager._node_for_target(i) for i in range(3))
        graph = manager._operations.graph
        assert target.uid in graph.followers(parent.uid)

        target.slicer_area.set_data(scan + 10)
        assert target.uid not in graph.followers(parent.uid)
        assert child.source_state == "stale"
        xr.testing.assert_equal(
            graph.data(graph.current_revision(target.uid)), scan + 10
        )
        assert manager._operations.update(child.uid)
        xr.testing.assert_equal(child.current_source_data(), scan + 11)


def _open_in_place(area, path, *, chunked=False, rad2deg=False):
    from erlab._provenance._files import _capture_loader_file

    options = {"engine": "h5netcdf"}
    loader = xr.open_dataarray if chunked else xr.load_dataarray
    if chunked:
        options["chunks"] = "auto"
    backing = _capture_loader_file(path, loader, options)
    area.replace_source_data(
        loader(path, **options),
        file_path=path,
        load_func=(loader, options, FileDataSelection(kind="dataarray")),
        _file_backing=backing,
        rad2deg=rad2deg,
    )


def test_opening_a_file_replaces_the_result_before_notifying_readers(
    manager_context, tmp_path
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    path = tmp_path / "other.h5"
    other = (scan + 10).astype(np.int16).rename("other")
    other.to_netcdf(path, engine="h5netcdf")

    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        tools.itool(tools[1] * 3, manager=True, execute=False)
        parent, target, child = (manager._node_for_target(i) for i in range(3))
        graph = manager._operations.graph
        published = []

        def observe():
            published.append(
                (
                    graph.current_revision(target.uid),
                    graph.followed_entries(target.uid),
                    child.source_state,
                    target.slicer_area._source_input_dtype,
                )
            )

        area = target.slicer_area
        area.sigSourceDataChanged.connect(observe)
        _open_in_place(area, path)
        revision = graph.current_revision(target.uid)
        assert published == [(revision, set(), "stale", other.dtype)]
        assert target.uid not in graph.followers(parent.uid)
        record = graph.revision(revision)
        assert isinstance(record.producer, FileLoad)
        assert record.image_cast
        assert record.backing is not None
        assert manager._operations.update(child.uid)
        xr.testing.assert_equal(child.current_source_data(), other.astype(float) * 3)
        tools[0].replace(scan + 1)
        assert child.source_state == target.source_state == "fresh"
        (other + 20).to_netcdf(path, engine="h5netcdf")
        assert manager._operations.update(target.uid, reload=True)
        xr.testing.assert_identical(
            target.current_source_data(), (other + 20).astype(float)
        )


@pytest.mark.parametrize("reopen", [False, True])
def test_file_replay_converts_the_new_angle_grid(
    manager_context, tmp_path, monkeypatch, reopen
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    angles = np.array([0.0, 0.2, 0.4], dtype=np.float32)
    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        coords={"angle": angles, "eV": np.arange(4.0)},
        name="scan",
    )
    path = tmp_path / "angles.h5"
    scan.to_netcdf(path, engine="h5netcdf")

    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        _open_in_place(manager.get_imagetool(0).slicer_area, path, rad2deg=("angle",))
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        xr.testing.assert_identical(
            tools[1].data, scan.assign_coords(angle=np.rad2deg(angles)) * 2
        )

        if reopen:
            _reopen_history(manager, 1, tmp_path / "angles.itws")
        replacement = scan.assign_coords(angle=angles + 0.5)
        replacement.to_netcdf(path, engine="h5netcdf")
        monkeypatch.setattr(
            manager._lineage_controller,
            "_choose_reload_commit",
            lambda updates: "replace",
        )
        assert manager._operations.update(tools[1].uid, reload=True)
        expected = replacement.assign_coords(angle=np.rad2deg(angles + 0.5))
        xr.testing.assert_identical(tools[0].data, expected)
        xr.testing.assert_identical(tools[1].data, expected * 2)
        code = manager._node_for_target(0).load_source_code()
        assert code is not None
        xr.testing.assert_identical(_exec_generated_code(code, {})["data"], expected)


def test_rejecting_a_file_restores_the_selected_input(
    manager_context, tmp_path, monkeypatch
):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    path = tmp_path / "other.h5"
    (scan + 10).to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        uid = manager.add_imagetool_child(
            itool(scan, manager=False, execute=False),
            0,
            show=False,
            source_spec=full_data(),
        )
        parent = manager._node_for_target(0)
        node = manager._child_node(uid)
        graph = manager._operations.graph
        manager._operations.observe(node)
        manager._workspace_controller.saving._save_workspace_document(
            tmp_path / "saved.itws"
        )
        assert not manager.is_workspace_modified
        before = graph.current_revision(uid)
        area = node.slicer_area
        published = []
        area.sigSourceDataChanged.connect(lambda: published.append(True))
        install = area._install_data

        def change_file(*args, **kwargs):
            install(*args, **kwargs)
            if kwargs.get("file_path") is not None:
                path.unlink()

        monkeypatch.setattr(area, "_install_data", change_file)
        with pytest.raises(OSError, match=path.name):
            _open_in_place(area, path)
        assert published == []
        assert not manager.is_workspace_modified
        assert graph.current_revision(uid) == before
        assert graph.followed_entries(uid) == {parent.uid}
        assert area._file_path is None
        xr.testing.assert_identical(node.current_source_data(), scan)


def test_managed_input_reload_uses_detached_child_file_source(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", name="value")
    file_path = tmp_path / "detached-child.h5"
    data.to_netcdf(file_path, engine="h5netcdf")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        child = itool(
            data,
            manager=False,
            execute=False,
            file_path=file_path,
            load_func=(
                xr.load_dataarray,
                {"engine": "h5netcdf"},
                FileDataSelection(kind="dataarray"),
            ),
        )
        assert isinstance(child, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(child, 0, show=False)
        child_node = manager._child_node(child_uid)
        assert not child_node.has_source_binding

        consumer = _ManagedUnaryTool(data)
        consumer_uid = manager.add_childtool(
            consumer,
            script_inputs={"data": child_uid},
            show=False,
        )
        updated = data + 100.0
        updated.to_netcdf(file_path, engine="h5netcdf")

        consumer_node = manager._child_node(consumer_uid)
        assert consumer_node.reload_unavailable_reason() is None
        assert consumer_node.reload_source_data()

        xr.testing.assert_identical(fetch(child_uid), updated)
        xr.testing.assert_identical(consumer.tool_data, updated)
        assert consumer.update_calls == 1


@pytest.mark.parametrize("choice", ["new", "replace", "cancel"])
def test_reload_destination_controls_live_file_publication(
    qtbot, monkeypatch, tmp_path, manager_context, choice
):
    initial = xr.DataArray(
        np.zeros((2, 4)),
        dims=("x", "y"),
        coords={"x": [0.5, 1.5], "y": np.arange(4.0)},
        name="grid",
    )
    updated = initial.reindex(x=[0.25, 0.75, 1.25], fill_value=0.0)
    path = tmp_path / "grid.h5"
    initial.to_netcdf(path, engine="h5netcdf")
    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=initial.dims,
        coords={"x": [0.0, 1.0, 2.0], "y": initial.y},
        name="scan",
    )

    with manager_context() as manager:
        handler = _MultiFileHandler(
            manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
        )
        with qtbot.waitSignal(handler.sigFinished):
            handler.start()
        grid = manager._node_for_target(0)
        source = manager._node_for_target(
            manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        )
        dialog = InterpolationDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.target_tabs.setCurrentIndex(1)
        dialog.target_tool_selector.set_current_uid(grid.uid)
        set_transform_launch_mode(dialog, "detach")
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        original = manager._node_for_target(2)
        graph = manager._operations.graph
        graph.set_auto(original.uid, enabled=True)
        saved_grid = graph.source_revision(grid.uid)
        saved_result = graph.source_revision(original.uid)

        replacement = tmp_path / "replacement.h5"
        updated.to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        prompts = []

        def pick_destination(details):
            prompts.append(details)
            return choice

        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            pick_destination,
        )
        select_tools(manager, [original.index])
        manager.reload_selected()
        qtbot.wait(30)
        assert len(prompts) == 1
        assert manager.ntools == (4 if choice == "new" else 3)
        if choice == "replace":
            assert graph.source_revision(grid.uid) != saved_grid
            assert graph.source_revision(original.uid) != saved_result
            xr.testing.assert_identical(
                original.current_source_data(), scan.interp_like(updated)
            )
            return

        assert graph.source_revision(grid.uid) == saved_grid
        assert graph.source_revision(original.uid) == saved_result
        assert graph.entry(original.uid).auto
        xr.testing.assert_identical(
            original.current_source_data(), scan.interp_like(initial)
        )
        if choice == "cancel":
            return

        fork = manager._node_for_target(3)
        uid = fork.uid
        assert graph.followed_entries(uid) == {source.uid}
        assert graph.followed_entries(original.uid) == {source.uid, grid.uid}
        xr.testing.assert_identical(
            fork.current_source_data(), scan.interp_like(updated)
        )

        workspace = tmp_path / "fork.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        fork = manager._node_for_target(uid)
        assert graph.followed_entries(uid) == {source.uid}
        xr.testing.assert_identical(
            fork.current_source_data(), scan.interp_like(updated)
        )
        select_tools(manager, [fork.index])
        manager._update_info()
        with monkeypatch.context() as patch:
            copied = []
            patch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
            patch.setattr(manager._details_panel, "_checkpoint_name", lambda *_: "scan")
            manager._metadata_copy_full_action.trigger()
        (code,) = copied
        xr.testing.assert_identical(
            _exec_generated_code(code, {"scan": scan})["interpolated"],
            scan.interp_like(updated),
        )

        third_grid = updated.assign_coords(x=[0.4, 0.9, 1.4])
        third = tmp_path / "third.h5"
        third_grid.to_netcdf(third, engine="h5netcdf")
        third.replace(path)
        changed_scan = (scan + 100).rename(scan.name)
        manager._node_for_target(source.uid).slicer_area.replace_source_data(
            changed_scan
        )
        select_tools(manager, [fork.index])
        manager._update_info()
        manager.metadata_provenance_page.update_button.click()
        xr.testing.assert_identical(
            fork.current_source_data(), changed_scan.interp_like(updated)
        )


@pytest.mark.parametrize(
    ("choice", "selection"),
    [
        ("new", "direct"),
        ("new", "source-first"),
        ("new", "dependent-first"),
        ("replace", "dependent-first"),
        ("cancel", "source-first"),
    ],
)
def test_grouped_reload_respects_the_source_destination(
    qtbot, monkeypatch, tmp_path, manager_context, choice, selection
):
    scan = xr.DataArray(
        np.ones((3, 4)),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0, 2.0], "y": np.arange(4.0)},
        name="scan",
    )
    updated = scan.interp(x=[0.25, 0.75, 1.25, 1.75, 2.25])
    updated = xr.full_like(updated, 10.0)
    grid = xr.zeros_like(scan.interp(x=[0.5, 1.5])).rename("grid")
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")

    with manager_context() as manager:
        handler = _MultiFileHandler(
            manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
        )
        with qtbot.waitSignal(handler.sigFinished):
            handler.start()
        source = manager._node_for_target(0)
        source.slicer_area.transpose_act.trigger()

        grid_index = manager.add_imagetool(
            itool(grid, manager=False, execute=False), show=False
        )
        dialog = InterpolationDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.target_tabs.setCurrentIndex(1)
        dialog.target_tool_selector.set_current_uid(
            manager._node_for_target(grid_index).uid
        )
        set_transform_launch_mode(dialog, "detach")
        dialog.accept()
        result = manager._node_for_target(2)

        graph = manager._operations.graph
        source_before = graph.current_revision(source.uid)
        result_before = graph.current_revision(result.uid)
        assert graph.followed_entries(result.uid) == {
            source.uid,
            manager._node_for_target(grid_index).uid,
        }
        if selection == "dependent-first":
            root = QtCore.QModelIndex()
            assert manager.tree_view._model._apply_moves(None, [(2, 0)], root, root)

        replacement = tmp_path / "replacement.h5"
        updated.to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        prompts = []

        def choose_destination(details):
            prompts.append(details)
            return choice

        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            choose_destination,
        )
        if selection == "direct":
            assert source.slicer_area._reload()
        else:
            select_tools(manager, [source.index, result.index])
            assert manager.tree_view.selected_imagetool_indices == (
                [result.index, source.index]
                if selection == "dependent-first"
                else [source.index, result.index]
            )
            manager.reload_selected()

        assert len(prompts) == 1
        assert manager.ntools == (4 if choice == "new" else 3)
        if choice == "replace":
            assert graph.current_revision(source.uid) != source_before
            assert graph.current_revision(result.uid) != result_before
            xr.testing.assert_identical(
                result.current_source_data(), updated.interp_like(grid)
            )
        else:
            assert graph.current_revision(source.uid) == source_before
            assert graph.current_revision(result.uid) == result_before
            assert source.uid in graph.followed_entries(result.uid)
            xr.testing.assert_identical(source.slicer_area.data, scan.T)
            xr.testing.assert_identical(
                result.current_source_data(), scan.interp_like(grid)
            )
            if choice == "new":
                fork = manager._node_for_target(3)
                xr.testing.assert_identical(fork.current_source_data(), updated)
                assert fork.uid not in graph.followed_entries(result.uid)


def test_selected_script_results_dedupe_nested_file_reload(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = xr.DataArray(
        np.arange(12.0).reshape(6, 2),
        dims=("x", "y"),
        name="value",
    )
    source_path = tmp_path / "source.h5"
    source.to_netcdf(source_path, engine="h5netcdf")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        itool(
            source,
            manager=True,
            file_path=source_path,
            load_func=(
                xr.load_dataarray,
                {"engine": "h5netcdf"},
                FileDataSelection(kind="dataarray"),
            ),
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        child_uids: list[str] = []
        derived_targets: list[int] = []
        slices = (slice(0, 3), slice(3, 6))
        for indexer in slices:
            source_spec = selection(IselOperation(kwargs={"x": indexer}))
            child_data = source_spec.apply(source)
            child = itool(child_data, manager=False, execute=False)
            assert isinstance(child, erlab.interactive.imagetool.ImageTool)
            child_uid = manager.add_imagetool_child(
                child,
                0,
                show=False,
                source_spec=source_spec,
                source_auto_update=False,
            )
            child_uids.append(child_uid)

            script_input = manager._lineage_controller._script_input_for_node(
                manager._child_node(child_uid)
            )
            derived = itool(child_data, manager=False, execute=False)
            assert isinstance(derived, erlab.interactive.imagetool.ImageTool)
            derived_targets.append(
                manager.add_imagetool(
                    derived,
                    show=False,
                    provenance_spec=script(
                        ScriptCodeOperation(
                            label="Copy child input",
                            code=f"derived = {script_input.name}",
                        ),
                        start_label="Start from child input",
                        active_name="derived",
                        script_inputs=(script_input,),
                    ),
                )
            )

        root = manager._tool_graph.root_wrappers[0]
        (source + 50.0).to_netcdf(source_path, engine="h5netcdf")
        assert root.reload_source_data()
        qtbot.wait_until(
            lambda: all(
                manager._child_node(uid).source_state == "stale" for uid in child_uids
            ),
            timeout=5000,
        )

        graph = manager._operations.graph
        read_file = graph._read_file
        reads = []

        def read(origin, call):
            reads.append(pathlib.Path(origin.path))
            return read_file(origin, call)

        monkeypatch.setattr(graph, "_read_file", read)
        updated = source + 100.0
        updated.to_netcdf(source_path, engine="h5netcdf")
        manager.tree_view.selectionModel().clearSelection()
        select_tools(manager, derived_targets)
        monkeypatch.setattr(
            manager._operations.graph,
            "_update_failed",
            lambda exc: pytest.fail(str(exc)),
        )
        manager.reload_selected()

        assert reads == [source_path]
        for target, indexer in zip(derived_targets, slices, strict=True):
            xr.testing.assert_identical(fetch(target), updated.isel(x=indexer))


def test_selected_managed_tools_dedupe_shared_file_input(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    inputs = (
        xr.DataArray([1.0, 2.0], dims="x", name="value"),
        xr.DataArray([10.0, 20.0], dims="x", name="value"),
        xr.DataArray([100.0, 200.0], dims="x", name="value"),
    )
    paths = tuple(tmp_path / name for name in ("shared.h5", "left.h5", "right.h5"))
    for value, path in zip(inputs, paths, strict=True):
        value.to_netcdf(path, engine="h5netcdf")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for index, (value, path) in enumerate(
            zip(inputs, paths, strict=True),
            start=1,
        ):
            itool(
                value,
                manager=True,
                file_path=path,
                load_func=(
                    xr.load_dataarray,
                    {"engine": "h5netcdf"},
                    FileDataSelection(kind="dataarray"),
                ),
            )
            qtbot.wait_until(
                lambda expected_count=index: manager.ntools == expected_count,
                timeout=5000,
            )

        first = _ReloadCountingManagedSumTool(inputs[0] + inputs[1])
        first_uid = manager.add_childtool(
            first,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )
        second = _ReloadCountingManagedSumTool(inputs[0] + inputs[2])
        second_uid = manager.add_childtool(
            second,
            script_inputs={"data": 0, "weights": 2},
            show=False,
        )

        from unittest.mock import Mock

        graph = manager._operations.graph
        read = Mock(wraps=graph._read_file)
        monkeypatch.setattr(graph, "_read_file", read)

        updated = tuple(value + 1000.0 for value in inputs)
        for value, path in zip(updated, paths, strict=True):
            value.to_netcdf(path, engine="h5netcdf")

        manager.tree_view.selectionModel().clearSelection()
        select_child_tool(manager, first_uid)
        select_child_tool(manager, second_uid)
        manager.reload_selected()

        assert sorted(
            pathlib.Path(call.args[0].path) for call in read.call_args_list
        ) == sorted(paths)
        xr.testing.assert_equal(first.tool_data, updated[0] + updated[1])
        xr.testing.assert_equal(second.tool_data, updated[0] + updated[2])
        assert first.update_calls == 1
        assert second.update_calls == 1


@pytest.mark.parametrize("callback", [False, True], ids=["native", "callback"])
@pytest.mark.parametrize(
    "memory_first", [False, True], ids=["file-first", "memory-first"]
)
@pytest.mark.parametrize("rename", [False, True], ids=["original", "renamed"])
def test_reload_mixed_file_and_memory_inputs(
    manager_context, qtbot, tmp_path, monkeypatch, callback, memory_first, rename
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        weights = (scan * 2).rename("weights")
        manager.add_imagetool(
            itool(weights.copy(), manager=False, execute=False), show=False
        )
        tools = ToolsNamespace(manager)
        left, right = (1, 0) if memory_first else (0, 1)
        if callback:
            tool = _ReloadCountingManagedSumTool(scan + weights)
            uid = manager.add_childtool(
                tool, script_inputs={"data": left, "weights": right}, show=False
            )
        else:
            tools.itool(tools[left] + tools[right], manager=True, execute=False)
            uid = tools[2].uid
        if rename:
            manager._node_for_target(1).name = "calibration"
            weights = weights.rename("calibration")
        updated = scan + 100
        updated.to_netcdf(path, engine="h5netcdf")
        manager._flush_idle_work(force=True)
        reads = _track_scan_reads(manager, monkeypatch)
        graph = manager._operations.graph
        manager.tree_view.clearSelection()
        if callback:
            select_child_tool(manager, uid)
            tool._tool_file_menu.aboutToShow.emit()
            assert tool.reload_data_action.isEnabled()
        else:
            select_tools(manager, [2])
        manager._update_actions()
        assert manager.reload_action.isVisible()
        assert manager.reload_action.isEnabled()
        with monkeypatch.context() as patch:
            for index in (0, 1):
                patch.setattr(
                    manager._node_for_target(index), "_window_data", pytest.fail
                )
            assert graph.reload_preview((uid,)) == (str(path),)
            assert graph.reload_problem(uid) is None
        assert not reads

        reviews = []

        def confirm(windows, files):
            reviews.append((uid in windows, tuple(files), reads.copy()))
            return accept

        monkeypatch.setattr(manager._lineage_controller, "confirm_disk_reload", confirm)
        for accept in (False, True):
            manager.reload_action.trigger()
            manager._flush_idle_work(force=True)
            assert reviews == [(True, (str(path),), [])]
            reviews.clear()
            assert reads == ([str(path)] if accept else [])
            expected_scan = updated if accept else scan
            xr.testing.assert_identical(tools[0].data, expected_scan)
            xr.testing.assert_identical(tools[1].data, weights)
            actual = tool.tool_data if callback else tools[2].data
            xr.testing.assert_identical(actual, expected_scan + weights)
            if callback:
                assert tool.update_calls == int(accept)
        if callback:
            inputs = (updated, weights)
            xr.testing.assert_identical(tool._input_data, inputs[left])
            xr.testing.assert_identical(tool._input_weights, inputs[right])


@pytest.mark.parametrize("file_source", [False, True])
def test_reload_preview_reviews_each_callback_once(
    manager_context, qtbot, tmp_path, monkeypatch, file_source
):
    from unittest.mock import Mock

    path = tmp_path / "scan.nc"
    with manager_context() as manager:
        data = _open_scan(manager, qtbot, path)
        index = 0
        if not file_source:
            index = manager.add_imagetool(
                itool(data, manager=False, execute=False), show=False
            )
        callbacks = []
        for _ in range(4):
            uid = manager.add_childtool(
                _ManagedUnaryTool(data), script_inputs={"data": index}, show=False
            )
            callbacks.append(uid)
            spec = legacy_script_provenance(
                manager,
                (uid,),
                input_names=("data",),
                operation_label="Increment",
                operation_code="derived = data + 1",
            )
            data = data + 1
            index = manager.add_imagetool(
                itool(data, manager=False, execute=False),
                show=False,
                provenance_spec=spec,
            )
            manager._operations.observe(manager._node_for_target(index))
        graph = manager._operations.graph
        review = Mock(wraps=graph._review_editor)
        monkeypatch.setattr(graph, "_review_editor", review)
        target = manager._node_for_target(index).uid
        selected = (target, callbacks[-1], callbacks[0], target)
        expected = str(path) if file_source else None
        assert graph.reload_preview(selected) == (expected,) * len(selected)
        assert sorted(call.args[0] for call in review.call_args_list) == sorted(
            callbacks
        )


def test_native_reload_requires_a_file_for_each_selected_result(
    manager_context, qtbot, tmp_path, monkeypatch
):
    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        weights = (scan + 10).rename("weights")
        manager.add_imagetool(itool(weights, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[1] * 2, manager=True, execute=False)
        tools[2].tool.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min")
        )
        tools.itool(tools[0] + tools[2], manager=True, execute=False)
        tools.itool(tools[2] + 1, manager=True, execute=False)
        memory, mixed = tools[2].uid, tools[3].uid
        graph = manager._operations.graph
        sibling = tools[4].uid
        graph.set_auto(sibling, enabled=False)
        graph.set_auto(memory, enabled=False)
        graph.set_auto(mixed, enabled=False)
        original = graph.source_revision(memory)
        before = [graph.current_revision(tools[i].uid) for i in range(4)]
        (scan + 100).to_netcdf(path, engine="h5netcdf")
        reads = _track_scan_reads(manager, monkeypatch)
        monkeypatch.setattr(manager._operations, "show_reload_problem", lambda _: None)

        assert graph.reload_preview((memory, mixed)) == (None, str(path))
        assert graph.reload_problem(memory) is not None
        assert graph.request_reloads((memory,)) == (False, False)
        for targets in ((memory, mixed), (mixed, memory)):
            assert graph.request_reloads(
                targets, confirm=lambda *_: pytest.fail("No file for the weights")
            ) == (False, False)
        assert not reads
        assert [graph.current_revision(tools[i].uid) for i in range(4)] == before
        reviewed = []
        monkeypatch.setattr(
            manager._lineage_controller,
            "confirm_disk_reload",
            lambda windows, files: reviewed.append(set(windows)) or True,
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [3])
        manager._update_actions()
        manager.reload_action.trigger()
        assert reads == [str(path)]
        filtered = (weights - weights.min("x")) * 2
        xr.testing.assert_identical(tools[3].data, (scan + 100) + filtered)
        assert not graph.is_stale(sibling)
        assert graph.source_revision(memory) == original
        assert graph.current_revision(memory) == before[2]
        assert reviewed == [{tools[0].uid, mixed}]

        manager._data_replace([weights * 3], [1])
        assert graph.is_stale(memory)
        (scan + 200).to_netcdf(path, engine="h5netcdf")
        manager.reload_action.trigger()
        assert reads == [str(path), str(path)]
        assert reviewed[1:] == [{tools[0].uid, memory, mixed}]
        assert not graph.is_stale(memory)
        xr.testing.assert_identical(tools[3].data, (scan + 200) + filtered * 3)


def test_callback_reload_requires_a_file_only_for_the_requested_result(
    manager_context, qtbot, tmp_path, monkeypatch
):
    path = tmp_path / "scan.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        weights = (scan * 2).rename("weights")
        manager.add_imagetool(itool(weights, manager=False, execute=False), show=False)
        parent = _ManagedUnaryTool(weights)
        uid = manager.add_childtool(parent, script_inputs={"data": 1}, show=False)
        tool = _ReloadCountingManagedSumTool(weights + scan)
        target = manager.add_childtool(
            tool, script_inputs={"data": uid, "weights": 0}, show=False
        )
        graph = manager._operations.graph
        reads = _track_scan_reads(manager, monkeypatch)
        parent._tool_file_menu.aboutToShow.emit()
        assert not parent.reload_data_action.isEnabled()
        assert graph.reload_problem(uid) is not None
        source = manager._node_for_target(0).uid
        with monkeypatch.context() as patch:
            patch.setattr(manager._operations, "show_reload_problem", lambda _: None)
            assert graph.request_reloads((uid,)) == (False, False)
            for targets in ((source, uid), (uid, source)):
                graph.request_reloads(
                    targets, confirm=lambda *_: pytest.fail("No file for this tool")
                )

        path.unlink()
        issue = graph.reload_problem(target)
        assert issue is not None
        assert str(path) in issue
        assert not reads
        assert parent.update_calls == tool.update_calls == 0

        updated = scan + 100
        updated.to_netcdf(path, engine="h5netcdf")
        tool._tool_file_menu.aboutToShow.emit()
        assert tool.reload_data_action.isEnabled()
        reviewed = []
        monkeypatch.setattr(
            manager._lineage_controller,
            "confirm_disk_reload",
            lambda windows, files: reviewed.append(set(windows)) or True,
        )
        tool.reload_data_action.trigger()
        assert reviewed == [{source, target}]
        assert reads == [str(path)]
        assert tool.update_calls == 1
        assert parent.update_calls == 0
        xr.testing.assert_identical(parent.tool_data, weights)
        xr.testing.assert_identical(tool.tool_data, weights + updated)

        graph.set_auto(uid, enabled=False)
        graph.set_auto(target, enabled=False)
        manager._data_replace([weights * 2], [1])
        assert graph.is_stale(uid)
        tool.reload_data_action.trigger()
        assert reviewed[1:] == [{source, uid, target}]
        assert reads == [str(path), str(path)]
        assert parent.update_calls == 1
        assert tool.update_calls == 2
        xr.testing.assert_identical(tool.tool_data, weights * 2 + updated)


def test_managed_input_update_cancellation_preserves_state(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.add_imagetool(erlab.interactive.imagetool.ImageTool(data), show=False)
        tool = _ManagedUnaryTool(data)
        child_uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        captured = manager._provenance_revisions.add(data)
        recorded_spec = script(
            ScriptCodeOperation(label="Transform", code="derived = data + 1"),
            start_label="Start from data",
            active_name="derived",
            script_inputs=(
                ScriptInput(name="data", revision_id=captured, follow_source=False),
            ),
        )
        tool.set_script_inputs(
            (
                ScriptInput(
                    name="data", data_role="source", provenance_spec=recorded_spec
                ),
            ),
            primary_input="data",
            state="stale",
        )
        asked = []

        def _cancel_trust(*_args, **_kwargs) -> None:
            asked.append(True)

        monkeypatch.setattr(
            manager._workspace_controller,
            "issue_code_execution_capability",
            _cancel_trust,
        )

        assert not manager._operations.update(child_uid)
        assert asked == [True]
        assert tool.source_state == "stale"
        xr.testing.assert_identical(tool.tool_data, data)


def test_rolling_back_a_first_read_keeps_the_requested_update(manager_context):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool = _ManagedUnaryTool(scan)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        tool.set_script_inputs(tool.script_inputs, primary_input="data", state="stale")
        graph = manager._operations.graph
        assert uid not in graph
        assert graph.is_stale(uid)
        with contextlib.ExitStack() as rollback:
            manager._operations.observe(manager._node_for_target(uid), rollback)
            assert uid in graph
        assert uid not in graph
        assert graph.is_stale(uid)
        assert graph.live_sources(uid) == (manager._node_for_target(0).uid,)


@pytest.mark.parametrize("role", ["source", "displayed"])
@pytest.mark.parametrize("workflow", ["direct", "reopen", "import"])
def test_reading_a_scan_does_not_record_unused_frames(
    manager_context, tmp_path, workflow, role
):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        index = show_legacy_script_result(
            manager,
            scan * 2,
            (0,),
            data_role=role,
            operation_label="Double",
            operation_code="derived = data_0 * 2",
        )
        if workflow != "direct":
            path = tmp_path / "stream.itws"
            _reopen_history(manager, index, path)
            if workflow == "import":
                assert manager._workspace_controller.loading._load_workspace_file(
                    path, replace=False, associate=False, mark_dirty=False, select=False
                )
        source, result = tuple(manager._tool_graph.root_wrappers.values())[-2:]
        graph = manager._operations.graph
        (used,) = graph.declared_inputs(result.uid)
        assert used.source.role == role
        assert used.source.entry_id == source.uid
        assert source.revision_id_for_role("displayed") == used.revision_id
        assert not graph.is_stale(result.uid)
        registry = manager._provenance_revisions
        before = registry.revision_ids
        area = manager.get_imagetool(source.index).slicer_area
        for step in (1, 2, 3):
            area.replace_source_data(scan + step)
            assert graph.is_stale(result.uid)
            assert registry.revision_ids == before
        if workflow == "import":
            assert not graph.is_stale(manager._node_for_target(index).uid)
        xr.testing.assert_identical(registry.resolve_data(used.revision_id), scan)
        assert manager._operations.update(result.uid)
        xr.testing.assert_identical(result.current_public_data(), (scan + 3) * 2)


@pytest.mark.parametrize("role", ["source", "displayed"])
@pytest.mark.parametrize("replace", [False, True])
def test_first_unfiltered_capture_keeps_both_roles_on_one_revision(
    manager_context, role, replace
):
    from erlab._provenance._operations import NormalizeOperation

    scan = xr.DataArray(20 + np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        if replace:
            node.slicer_area.replace_source_data(scan * 2)
        first = node.revision_id_for_role(role)
        assert (
            node.revision_id_for_role("source")
            == node.revision_id_for_role("displayed")
            == first
        )

        area = node.slicer_area
        area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min"), emit_edited=True
        )
        assert node.revision_id_for_role("source") == first
        assert node.revision_id_for_role("displayed") != first
        area.apply_filter_operation(None, emit_edited=True)
        assert node.revision_id_for_role("displayed") == first


@pytest.mark.parametrize("kind", ["manual", "auto", "native"])
def test_tool_follows_only_the_manager_after_attachment(qtbot, manager_context, kind):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    original = itool(scan.copy(), manager=False, execute=False)
    qtbot.addWidget(original)
    tool = DerivativeTool(scan) if kind == "native" else _ManagedUnaryTool(scan)
    tool.set_script_inputs(
        (ScriptInput(name="data", data_role="source"),),
        primary_input="data",
        auto_update=kind != "manual",
    )
    original.slicer_area.add_tool_window(tool)

    with manager_context() as manager:
        source = itool(scan.copy(), manager=False, execute=False)
        manager.add_imagetool(source, show=False)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        original.slicer_area.replace_source_data(scan + 100)
        manager._flush_idle_work(force=True)
        assert tool.source_state == "fresh"
        xr.testing.assert_identical(tool.tool_data, scan)
        assert tool not in original.slicer_area._associated_tools_list
        with pytest.raises(ValueError, match="owner"):
            original.slicer_area.add_tool_window(tool)
        original.close()

        source.slicer_area.replace_source_data(scan + 1)
        manager._flush_idle_work(force=True)
        if kind == "manual":
            assert tool.source_state == "stale"
            assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
        assert tool.source_state == "fresh"
        xr.testing.assert_identical(tool.tool_data, scan + 1)
        assert manager._operations.graph.followed_entries(uid) == {
            manager._node_for_target(0).uid
        }


@pytest.mark.parametrize("native", [False, True])
def test_rejected_attachment_keeps_the_standalone_source(
    qtbot, manager_context, monkeypatch, native
):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    original = itool(scan.copy(), manager=False, execute=False)
    qtbot.addWidget(original)
    tool = DerivativeTool(scan) if native else _ManagedUnaryTool(scan)
    tool.set_script_inputs(
        (ScriptInput(name="data", data_role="source"),),
        primary_input="data",
        auto_update=True,
    )
    original.slicer_area.add_tool_window(tool)
    inputs = tool.script_inputs
    with manager_context() as manager:
        source = itool(
            scan + 1 if native else scan.copy(), manager=False, execute=False
        )
        manager.add_imagetool(source, show=False)
        if not native:
            # Reject the callback after it has been connected to the Manager.
            def reject():
                raise ValueError("rejected input")

            monkeypatch.setattr(
                manager._workspace_controller,
                "_prepare_tool_code_trust",
                lambda *args, **kwargs: reject,
            )
        with pytest.raises(ValueError, match="input"):
            manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        assert tool.script_inputs == inputs
        assert tool in original.slicer_area._associated_tools_list
        original.slicer_area.replace_source_data(scan + 2)
        xr.testing.assert_identical(tool.tool_data, scan + 2)


@pytest.mark.parametrize("native", [False, True])
def test_pending_request_before_attachment_survives_reopen(
    manager_context, tmp_path, native
):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool = DerivativeTool(scan) if native else _ManagedUnaryTool(scan)
        tool.set_script_inputs(
            tool.script_inputs or (ScriptInput(name="data"),),
            primary_input="data",
            state="stale",
        )
        assert tool.source_state == "stale"
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        assert tool.source_state == "stale"
        _reopen_history(manager, 0, tmp_path / "request.itws")
        graph = manager._operations.graph
        assert graph.is_stale(uid)
        assert graph.dependency_status(uid) == "current"
        assert manager.get_childtool(uid).source_state == "stale"
        assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
        assert not graph.is_stale(uid)


@pytest.mark.parametrize("action", ["duplicate", "chunk"])
@pytest.mark.parametrize("requested", [False, True])
def test_selection_keeps_its_accepted_snapshot(manager_context, requested, action):
    from erlab._provenance._operations import ChunkOperation, NormalizeOperation

    scan = xr.DataArray(20 + np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        uid = manager.add_imagetool_child(
            itool(scan, manager=False, execute=False),
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=False,
            source_state="stale" if requested else "fresh",
        )
        area = manager.get_imagetool(0).slicer_area
        area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min"), emit_edited=True
        )
        manager._flush_idle_work(force=True)
        assert manager._child_node(uid).source_state == "stale"
        if action == "duplicate":
            duplicate = manager._node_for_target(manager.duplicate_imagetool(0))
            (target,) = duplicate._childtool_indices
            area = duplicate.slicer_area
        else:
            target = uid
            manager._operations.change_calculation_layout(
                manager._child_node(uid), ChunkOperation(chunks={"x": 2})
            )
        assert manager.dependency_status_for_uid(target) == "changed"
        area.apply_filter_operation(None, emit_edited=True)
        manager._flush_idle_work(force=True)
        assert manager.dependency_status_for_uid(target) == "current"
        assert manager._child_node(target).source_state == (
            "stale" if requested else "fresh"
        )
        if action == "duplicate":
            assert manager._child_node(uid).source_state == "stale"


@pytest.mark.parametrize("edit", ["none", "transpose", "replace_filtered"])
@pytest.mark.parametrize("reopen", [False, True])
def test_reset_display_restores_selection_and_figure(
    manager_context, tmp_path, edit, reopen
):
    from erlab._provenance._operations import NormalizeOperation

    scan = xr.DataArray(
        20 + np.arange(12.0).reshape(3, 4),
        coords={"x": np.arange(3.0), "y": np.arange(4.0)},
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        area = manager.get_imagetool(0).slicer_area
        operation = NormalizeOperation(dims=("x",), mode="min")
        if edit == "transpose":
            area.transpose_main_image()
            xr.testing.assert_identical(area.data, scan.T)
        elif edit == "replace_filtered":
            area.apply_filter_operation(operation, emit_edited=True)
            scan = scan * 2
            area.replace_source_data(scan)
            area.apply_filter_operation(None, emit_edited=True)
        cut = scan.isel(y=slice(0, 2))
        child = manager.add_imagetool_child(
            itool(cut, manager=False, execute=False),
            0,
            show=False,
            source_spec=selection(IselOperation(kwargs={"y": slice(0, 2)})),
            source_auto_update=False,
        )
        figure = manager.create_figure_from_targets((0,), show=False)
        assert figure is not None

        def check(changed):
            for uid in (child, figure):
                assert manager._operations.graph.is_stale(uid) is changed
                assert manager.dependency_status_for_uid(uid) == (
                    "changed" if changed else "current"
                )
                assert manager._child_node(uid).source_state == (
                    "stale" if changed else "fresh"
                )

        check(False)
        area.apply_filter_operation(operation, emit_edited=True)
        manager._flush_idle_work(force=True)
        check(True)
        if reopen:
            _reopen_history(manager, 0, tmp_path / "filtered.itws")
            area = manager.get_imagetool(0).slicer_area
            check(True)
            assert manager._child_node(figure).tool_window is None
        area.apply_filter_operation(None, emit_edited=True)
        manager._flush_idle_work(force=True)
        check(False)
        xr.testing.assert_identical(
            manager.get_imagetool(child).slicer_area.displayed_data, cut
        )
        if reopen:
            assert manager._child_node(figure).tool_window is None


def test_auto_resumes_after_reset_of_another_input(manager_context):
    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(20 + np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        for value in (scan, xr.zeros_like(scan)):
            manager.add_imagetool(
                itool(value, manager=False, execute=False), show=False
            )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        tool = _ReloadCountingManagedSumTool(scan * 2)
        uid = manager.add_childtool(
            tool, script_inputs={"data": 2, "weights": 1}, show=False
        )
        tool.set_script_inputs(
            tool.script_inputs, primary_input="data", auto_update=True
        )
        area = manager.get_imagetool(0).slicer_area
        area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min"), emit_edited=True
        )
        tools[1].replace(scan)
        manager._flush_idle_work(force=True)
        assert tool.source_state == "stale"
        assert tool.update_calls == 0
        area.apply_filter_operation(None, emit_edited=True)
        manager._flush_idle_work(force=True)
        assert manager.dependency_status_for_uid(uid) == "current"
        assert tool.update_calls == 1
        xr.testing.assert_identical(tool.tool_data, scan * 3)


@pytest.mark.parametrize("requested", [False, True])
def test_duplicate_filtered_callback_keeps_only_requested_work(
    manager_context, requested
):
    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(20 + np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        tool = _ManagedUnaryTool(scan * 2)
        manager.add_childtool(tool, script_inputs={"data": 1}, show=False)
        area = manager.get_imagetool(0).slicer_area
        area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min"), emit_edited=True
        )
        if requested:
            tool.set_script_inputs(
                tool.script_inputs, primary_input="data", state="stale"
            )
        duplicate = manager._node_for_target(manager.duplicate_imagetool(1))
        (uid,) = duplicate._childtool_indices
        assert manager.dependency_status_for_uid(uid) == "changed"
        area.apply_filter_operation(None, emit_edited=True)
        manager._flush_idle_work(force=True)
        assert manager.dependency_status_for_uid(uid) == "current"
        assert manager.get_childtool(uid).source_state == (
            "stale" if requested else "fresh"
        )
        assert tool.source_state == ("stale" if requested else "fresh")


@pytest.mark.parametrize("native", [False, True])
def test_delta_save_records_a_request_while_an_input_is_stale(
    qtbot, manager_context, tmp_path, native
):
    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from tests.interactive.imagetool.manager.workspace._support import (
        _request_workspace_save_and_wait,
    )

    path = tmp_path / "request.itws"
    scan = xr.DataArray(20 + np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        tool = DerivativeTool(2 * scan) if native else _ManagedUnaryTool(2 * scan)
        if native:
            tool.set_script_inputs((ScriptInput(name="data"),), primary_input="data")
        uid = manager.add_childtool(tool, script_inputs={"data": 1}, show=False)
        _reopen_history(manager, 0, path)
        tool = manager.get_childtool(uid)
        area = manager.get_imagetool(0).slicer_area
        area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min"), emit_edited=True
        )
        manager._flush_idle_work(force=True)
        assert tool.source_state == "stale"
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert not manager.is_workspace_modified

        tool.set_script_inputs(tool.script_inputs, primary_input="data", state="stale")
        manager._flush_idle_work(force=True)
        assert manager.is_workspace_modified
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        manager.get_imagetool(0).slicer_area.apply_filter_operation(
            None, emit_edited=True
        )
        manager._flush_idle_work(force=True)
        assert manager.dependency_status_for_uid(uid) == "current"
        assert manager.get_childtool(uid).source_state == "stale"


@pytest.mark.parametrize("source", ["direct", "intermediate", "reopen", "import"])
@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize("request_at", ["never", "before", "during"])
def test_reset_filter_restores_callback_and_its_readers(
    manager_context, tmp_path, source, reader, request_at
):
    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(20 + np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        if source == "direct":
            tool = _ManagedUnaryTool(scan, data_role="displayed")
        else:
            tools = ToolsNamespace(manager)
            tools.itool(tools[0] * 2, manager=True, execute=False)
            tool = _ManagedUnaryTool(scan * 2)
        uid = manager.add_childtool(
            tool, script_inputs={"data": 0 if source == "direct" else 1}, show=False
        )
        graph = manager._operations.graph
        if reader:
            derivative = DerivativeTool(tool.tool_data)
            derivative.set_script_inputs(
                (ScriptInput(name="data"),), primary_input="data"
            )
            result = manager.add_childtool(
                derivative, script_inputs={"data": uid}, show=False
            )
        if request_at == "before":
            tool.set_script_inputs(
                tool.script_inputs, primary_input="data", state="stale"
            )
        area = manager._node_for_target(0).slicer_area
        area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min"), emit_edited=True
        )
        manager._flush_idle_work(force=True)
        assert tool.source_state == "stale"
        assert graph.dependency_status(uid) == "changed"
        if reader:
            assert graph.is_stale(result)
        if request_at == "during":
            tool.set_script_inputs(
                tool.script_inputs, primary_input="data", state="stale"
            )
        if source == "reopen":
            _reopen_history(manager, 0, tmp_path / "reset.itws")
            area = manager.get_imagetool(0).slicer_area
            graph = manager._operations.graph
        elif source == "import":
            path = tmp_path / "import.itws"
            controller = manager._workspace_controller
            controller.saving._save_workspace_document(path)
            assert controller.loading._load_workspace_file(
                path, replace=False, associate=False, mark_dirty=True, select=False
            )
            area = manager.get_imagetool(2).slicer_area
            (uid,) = manager._node_for_target(3)._childtool_indices
            if reader:
                (result,) = manager._child_node(uid)._childtool_indices
            assert graph.dependency_status(uid) == "changed"
        area.apply_filter_operation(None, emit_edited=True)
        manager._flush_idle_work(force=True)
        assert graph.dependency_status(uid) == "current"
        tool = manager.get_childtool(uid)
        requested = request_at != "never"
        assert tool.source_state == ("stale" if requested else "fresh")
        assert tool.update_calls == 0
        if reader:
            assert graph.is_stale(result) is requested


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("reopen", [False, True])
def test_callback_refreshes_through_an_earlier_calculation(
    manager_context, tmp_path, auto, reopen
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        revision = manager._node_for_target(1).current_revision_id
        source = manager._node_for_target(0).uid
        tool = _ManagedUnaryTool(data * 2)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        tool.set_script_inputs(
            (ScriptInput(name="data", data_role="source", revision_id=revision),),
            primary_input="data",
            auto_update=auto,
        )
        manager.remove_imagetool(1)
        if reopen:
            _reopen_history(manager, 0, tmp_path / "earlier.itws")
            tool = manager.get_childtool(uid)
        graph = manager._operations.graph
        for change in (10, 20):
            assert graph.live_sources(uid) == (source,)
            tools[0].replace(data + change)
            manager._flush_idle_work(force=True)
            if not auto:
                assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
            xr.testing.assert_identical(tool.tool_data, (data + change) * 2)
            assert graph.dependency_status(uid) == "current"


@pytest.mark.parametrize("menu", ["tool", "manager", "manager-with-source", "shortcut"])
def test_callback_reload_confirms_both_files_before_reading(
    manager_context, qtbot, tmp_path, monkeypatch, menu
):
    paths = [tmp_path / name for name in ("scan.nc", "weights.nc")]
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    weights = (scan * 2).rename("weights")
    scan.to_netcdf(paths[0], engine="h5netcdf")
    weights.to_netcdf(paths[1], engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, paths)
        tool = _ManagedSumTool(scan, weights)
        uid = manager.add_childtool(
            tool, script_inputs={"data": 0, "weights": 1}, show=False
        )
        manager.tree_view.clearSelection()
        if menu == "manager-with-source":
            select_tools(manager, [0])
        select_child_tool(manager, uid)
        if menu in ("manager", "manager-with-source"):
            manager._update_actions()
            action = manager.reload_action
        else:
            if menu == "tool":
                tool._tool_file_menu.aboutToShow.emit()
            action = tool.reload_data_action
        assert action.isVisible()
        assert action.isEnabled()
        updated = scan + 10, weights - 3
        for path, data in zip(paths, updated, strict=True):
            data.to_netcdf(path, engine="h5netcdf")
        reads = _track_scan_reads(manager, monkeypatch)
        reviews = []
        source, secondary = (manager._node_for_target(index) for index in (0, 1))
        files = sorted(map(str, paths))

        def confirm(windows, paths):
            reviews.append((set(windows), sorted(paths), reads.copy()))
            return accept

        monkeypatch.setattr(manager._lineage_controller, "confirm_disk_reload", confirm)
        for accept in (False, True):
            action.trigger()
            assert reviews == [({uid, source.uid, secondary.uid}, files, [])]
            reviews.clear()
            assert sorted(reads) == (files if accept else [])
            left, right = updated if accept else (scan, weights)
            xr.testing.assert_identical(source.current_source_data(), left)
            xr.testing.assert_identical(secondary.current_source_data(), right)
            xr.testing.assert_identical(tool.tool_data, left + right)
            assert tool.source_state == "fresh"
            for node in (source, secondary):
                assert (
                    manager._provenance_revisions.owner(node.current_revision_id)
                    == node.uid
                )


@pytest.mark.parametrize("menu", ["manager", "tool"])
@pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])
def test_reload_descendant_reads_both_callback_files(
    manager_context, qtbot, tmp_path, monkeypatch, accept_dialog, menu, closed
):
    scan_path, weights_path = tmp_path / "data.nc", tmp_path / "weights.nc"
    with manager_context() as manager:
        weights = _open_scan(manager, qtbot, weights_path)
        scan = _open_scan(manager, qtbot, scan_path)
        parent = _ManagedSumTool(scan, weights)
        uid = manager.add_childtool(
            parent, script_inputs={"data": 1, "weights": 0}, show=False
        )
        child = _ManagedUnaryTool(scan + weights)
        target = manager.add_childtool(child, script_inputs={"data": uid}, show=False)
        if closed:
            manager.remove_imagetool(0)
        (weights + 100).to_netcdf(weights_path, engine="h5netcdf")
        (scan + 10).to_netcdf(scan_path, engine="h5netcdf")
        manager._flush_idle_work(force=True)
        if menu == "manager":
            manager.tree_view.clearSelection()
            select_child_tool(manager, target)
            manager._update_actions()
            action = manager.reload_action
        else:
            child._tool_file_menu.aboutToShow.emit()
            action = child.reload_data_action
        assert action.isEnabled()
        reads = _track_scan_reads(manager, monkeypatch)

        def check_files(dialog):
            assert not reads
            assert str(scan_path) in dialog.informativeText()
            assert str(weights_path) in dialog.informativeText()

        accept_dialog(action.trigger, pre_call=check_files)
        manager._flush_idle_work(force=True)
        expected = (scan + 10) + (weights + 100)
        xr.testing.assert_identical(parent.tool_data, expected)
        xr.testing.assert_identical(child.tool_data, expected)
        assert child.update_calls == 1
        assert sorted(reads) == [str(scan_path), str(weights_path)]
        assert parent.source_state == child.source_state == "fresh"


@pytest.mark.parametrize(
    "also_select", [None, "scan", "sibling", "parent", "unrelated"]
)
def test_callback_reload_cannot_mix_a_scan_and_its_duplicate(
    manager_context, qtbot, tmp_path, monkeypatch, accept_dialog, also_select
):
    path, replacement = tmp_path / "scan.nc", tmp_path / "incoming.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        manager.duplicate_imagetool(0)
        first_uid = None
        primary = 0
        if also_select in ("sibling", "parent"):
            first = _ManagedUnaryTool(scan)
            first_uid = manager.add_childtool(
                first, script_inputs={"data": 0}, show=False
            )
            if also_select == "parent":
                primary = first_uid
        tool = _ReloadCountingManagedSumTool(scan * 2)
        uid = manager.add_childtool(
            tool, script_inputs={"data": primary, "weights": 1}, show=False
        )
        (scan + 10).to_netcdf(path, engine="h5netcdf")
        (scan + 30).to_netcdf(replacement, engine="h5netcdf")

        def replace_scan():
            if replacement.exists():
                replacement.replace(path)

        if also_select == "unrelated":
            other = tmp_path / "other.nc"
            _open_scan(manager, qtbot, other)
            (scan + 100).to_netcdf(other, engine="h5netcdf")
        manager.tree_view.clearSelection()
        if first_uid is not None:
            manager.get_childtool(first_uid).sigDataChanged.connect(replace_scan)
            select_child_tool(manager, first_uid)
        elif also_select == "unrelated":
            tool.sigDataChanged.connect(replace_scan)
            select_tools(manager, [2])
        else:
            area = manager.get_imagetool(0).slicer_area
            area.sigSourceDataChanged.connect(replace_scan)
            if also_select == "scan":
                select_tools(manager, [0])
        select_child_tool(manager, uid)
        manager._update_actions()
        action = manager.reload_action if also_select else tool.reload_data_action
        errors = []
        monkeypatch.setattr(manager._operations.graph, "_update_failed", errors.append)
        accept_dialog(action.trigger)
        assert not replacement.exists()
        # Publication can occur before or after the callback. Neither order
        # permits the callback to see the sum of two different versions.
        expected = (scan + 10) * 2 if tool.update_calls else scan * 2
        xr.testing.assert_identical(tool.tool_data, expected)
        if also_select == "unrelated":
            xr.testing.assert_identical(
                manager._node_for_target(2).current_source_data(), scan + 100
            )
        accept_dialog(action.trigger)
        xr.testing.assert_identical(tool.tool_data, (scan + 30) * 2)
        assert tool.source_state == "fresh"


def _rebind_weights_to_scan(manager, tool):
    weights = manager._lineage_controller._script_input_for_node(
        manager._node_for_target(0), name="weights", data_role="source"
    )
    tool.set_script_inputs(
        (tool.script_inputs[0], weights), primary_input="data", state="stale"
    )


@pytest.mark.parametrize("mode", ["stable", "changed", "rebind", "rebind-child"])
def test_deferred_callback_checks_files_before_accepting_reload(
    manager_context, qtbot, tmp_path, monkeypatch, accept_dialog, mode
):
    path, weights_path = tmp_path / "data.nc", tmp_path / "weights.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        weights = _open_scan(manager, qtbot, weights_path)
        parent = _DeferredManagedSumTool(scan + weights)
        uid = manager.add_childtool(
            parent, script_inputs={"data": 0, "weights": 1}, show=False
        )
        child = _ReloadCountingManagedSumTool(scan + 2 * weights)
        manager.add_childtool(
            child, script_inputs={"data": uid, "weights": 1}, show=False
        )
        expected_inputs = parent.script_inputs
        (scan + 10).to_netcdf(path, engine="h5netcdf")
        (weights + 100).to_netcdf(weights_path, engine="h5netcdf")
        graph = manager._operations.graph
        errors = []
        monkeypatch.setattr(graph, "_update_failed", errors.append)
        accept_dialog(child.reload_data_action.trigger)
        assert parent.pending_inputs is not None
        xr.testing.assert_identical(parent.pending_inputs["data"], scan + 10)
        xr.testing.assert_identical(parent.pending_inputs["weights"], weights + 100)
        assert child.update_calls == 0
        if mode == "changed":
            replacement = tmp_path / "incoming.nc"
            (weights + 200).to_netcdf(replacement, engine="h5netcdf")
            replacement.replace(weights_path)
        elif mode == "rebind":
            _rebind_weights_to_scan(manager, parent)
            expected_inputs = parent.script_inputs
        elif mode == "rebind-child":
            # Both files are in the confirmed scope, but the child now adds
            # the scan instead of the weights.
            _rebind_weights_to_scan(manager, child)
        parent.finish_deferred_update()
        manager._flush_idle_work(force=True)
        assert not graph.has_pending_refreshes
        if mode in ("changed", "rebind"):
            assert parent.script_inputs == expected_inputs
            assert parent.source_state != "fresh"
        else:
            assert not errors
            assert parent.source_state == "fresh"
        if mode == "stable":
            assert child.update_calls == 1
            xr.testing.assert_identical(
                child.tool_data, (scan + 10) + 2 * (weights + 100)
            )
        else:
            assert child.update_calls == 0
            xr.testing.assert_identical(child.tool_data, scan + 2 * weights)


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("selection", ["parent-and-child", "siblings", "independent"])
def test_selected_callbacks_share_a_deferred_parent(
    manager_context, qtbot, tmp_path, monkeypatch, selection, auto
):
    path, weights_path = tmp_path / "scan.nc", tmp_path / "weights.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        weights = _open_scan(manager, qtbot, weights_path)
        parent = _DeferredManagedSumTool(scan + weights)
        uid = manager.add_childtool(
            parent, script_inputs={"data": 0, "weights": 1}, show=False
        )
        node = manager._child_node(uid)
        before = node.snapshot_token
        child = _ManagedUnaryTool(parent.tool_data)
        child_uid = manager.add_childtool(
            child, script_inputs={"data": uid}, show=False
        )
        files = {str(path), str(weights_path)}
        if selection == "siblings":
            sibling = _ReloadCountingManagedSumTool(parent.tool_data + weights)
            sibling_uid = manager.add_childtool(
                sibling, script_inputs={"data": uid, "weights": 1}, show=False
            )
            sibling._set_source_auto_update(auto)
        elif selection == "independent":
            other_path = tmp_path / "other.nc"
            other = _open_scan(manager, qtbot, other_path) + 200
            other.to_netcdf(other_path, engine="h5netcdf")
            files.add(str(other_path))
        parent._set_source_auto_update(auto)
        child._set_source_auto_update(auto)

        (scan + 10).to_netcdf(path, engine="h5netcdf")
        (weights + 100).to_netcdf(weights_path, engine="h5netcdf")
        reviews, publications = [], []
        reads = _track_scan_reads(manager, monkeypatch)

        def confirm(windows, files):
            reviews.append((set(files), reads.copy()))
            return True

        monkeypatch.setattr(manager._lineage_controller, "confirm_disk_reload", confirm)
        # An observer can run a nested Qt event loop during publication.
        parent.sigDataChanged.connect(lambda: manager._flush_idle_work(force=True))
        child.sigDataChanged.connect(
            lambda: publications.append(child.script_inputs[0])
        )
        manager.tree_view.clearSelection()
        if selection == "independent":
            select_tools(manager, [2])
        else:
            select_child_tool(manager, sibling_uid if selection == "siblings" else uid)
        select_child_tool(manager, child_uid)
        manager._update_actions()
        assert manager.reload_action.isEnabled()
        manager.reload_action.trigger()
        assert parent.pending_inputs is not None
        manager._flush_idle_work(force=True)
        assert child.update_calls == 0
        if selection == "independent":
            xr.testing.assert_identical(fetch(2), other)
        parent.finish_deferred_update()
        wait_for_idle_work(qtbot, manager)

        expected = (scan + 10) + (weights + 100)
        xr.testing.assert_identical(parent.tool_data, expected)
        xr.testing.assert_identical(child.tool_data, expected)
        assert node.snapshot_token != before
        (accepted,) = publications
        assert accepted.node_snapshot_token == node.snapshot_token
        assert accepted.revision_id == node.current_revision_id
        assert child.update_calls == parent.update_calls == 1
        assert child.source_state == parent.source_state == "fresh"
        if selection == "siblings":
            xr.testing.assert_identical(sibling.tool_data, expected + (weights + 100))
            assert sibling.update_calls == 1
            assert sibling.source_state == "fresh"
        assert reviews == [(files, [])]
        assert sorted(reads) == sorted(files)
        assert not manager._operations.graph.has_pending_refreshes


@pytest.mark.parametrize("later", ["parent", "same child", "sibling"])
@pytest.mark.parametrize("replace_file", [False, True])
def test_later_reload_releases_waiting_children_once(
    manager_context, qtbot, tmp_path, monkeypatch, later, replace_file
):
    path, weights_path = tmp_path / "scan.nc", tmp_path / "weights.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        weights = _open_scan(manager, qtbot, weights_path)
        parent = _DeferredManagedSumTool(scan + weights)
        uid = manager.add_childtool(
            parent, script_inputs={"data": 0, "weights": 1}, show=False
        )
        children = [_ManagedUnaryTool(scan + weights) for _ in range(2)]
        for child in children:
            manager.add_childtool(child, script_inputs={"data": uid}, show=False)
            child._set_source_auto_update(False)
        parent._set_source_auto_update(False)
        reviews = []
        monkeypatch.setattr(
            manager._lineage_controller,
            "confirm_disk_reload",
            lambda windows, files: reviews.append(set(files)) or True,
        )
        reads = _track_scan_reads(manager, monkeypatch)
        (scan + 10).to_netcdf(path, engine="h5netcdf")
        errors = []
        monkeypatch.setattr(manager._operations.graph, "_update_failed", errors.append)
        children[0].reload_data_action.trigger()
        assert parent.pending_inputs is not None
        if replace_file:
            scan = scan + 20
            (scan + 10).to_netcdf(path, engine="h5netcdf")
        target = {"parent": parent, "same child": children[0], "sibling": children[1]}[
            later
        ]
        target.reload_data_action.trigger()
        assert len(reads) == 2
        parent.finish_deferred_update()
        manager._flush_idle_work(force=True)
        assert parent.update_calls == 2
        assert not any(child.update_calls for child in children)
        parent.finish_deferred_update()
        wait_for_idle_work(qtbot, manager)
        assert parent.update_calls == 2
        files = {str(path), str(weights_path)}
        assert reviews == [files, files]
        assert sorted(reads) == sorted([*files, *files])
        assert [type(error) for error in errors] == ([OSError] if replace_file else [])
        assert children[0].update_calls == 1
        assert children[1].update_calls == int(later == "sibling")
        xr.testing.assert_identical(children[0].tool_data, scan + 10 + weights)
        assert not manager._operations.graph.has_pending_refreshes


@pytest.mark.parametrize("through_child", [False, True])
def test_manual_reload_waits_for_pending_callback(
    manager_context, qtbot, tmp_path, monkeypatch, through_child
):
    path, weights_path = tmp_path / "data.nc", tmp_path / "weights.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        weights = _open_scan(manager, qtbot, weights_path)
        tool = _DeferredManagedSumTool(scan + weights)
        uid = manager.add_childtool(
            tool, script_inputs={"data": 0, "weights": 1}, show=False
        )
        child = _ManagedUnaryTool(scan + weights)
        manager.add_childtool(child, script_inputs={"data": uid}, show=False)
        tool._set_source_auto_update(False)
        (scan + 10).to_netcdf(path, engine="h5netcdf")
        (weights + 100).to_netcdf(weights_path, engine="h5netcdf")
        assert manager._node_for_target(0).reload_source_data()
        lineage = manager._lineage_controller
        assert not lineage._refresh_source_chain_to_uid(uid)
        xr.testing.assert_identical(tool.pending_inputs["weights"], weights)

        reads = _track_scan_reads(manager, monkeypatch)
        monkeypatch.setattr(lineage, "confirm_disk_reload", lambda windows, files: True)
        (child if through_child else tool).reload_data_action.trigger()
        assert not reads
        tool.finish_deferred_update()
        manager._flush_idle_work(force=True)
        assert sorted(reads) == sorted((str(path), str(weights_path)))
        xr.testing.assert_identical(tool.pending_inputs["weights"], weights + 100)
        tool.finish_deferred_update()
        manager._flush_idle_work(force=True)
        xr.testing.assert_identical(tool.tool_data, (scan + 10) + (weights + 100))
        assert tool.source_state == "fresh"
        if through_child:
            assert child.update_calls == 1
            xr.testing.assert_identical(child.tool_data, (scan + 10) + (weights + 100))
        assert not manager._operations.graph.has_pending_refreshes


@pytest.mark.parametrize("stale", [False, True], ids=["scan", "stale-calculation"])
def test_callback_reload_previews_an_unopened_script_input(
    manager_context, qtbot, tmp_path, monkeypatch, stale
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        tools = ToolsNamespace(manager)
        if stale:
            tools.itool(tools[0] * 2, manager=True, execute=False)
            index = show_legacy_script_result(
                manager,
                scan * 4,
                (1,),
                operation_label="Double",
                operation_code="derived = data_1 * 2",
            )
        else:
            index = _double_first_scan(manager, scan)
        tool = _ManagedUnaryTool(scan * 4 if stale else scan * 2)
        uid = manager.add_childtool(tool, script_inputs={"data": index}, show=False)
        graph = manager._operations.graph
        windows = {uid, tools[0].uid, tools[index].uid}
        if stale:
            manager._node_for_target(0).name = "calibration"
            assert graph.is_stale(tools[1].uid)
            windows.add(tools[1].uid)
        reads = _track_scan_reads(manager, monkeypatch)
        assert tools[index].uid not in graph
        assert graph.reload_preview((uid,)) == (str(path),)
        reviews = []

        def cancel(windows, paths):
            reviews.append((set(windows), paths))
            return False

        graph.request_reloads((uid,), confirm=cancel)
        assert reviews == [(windows, (str(path),))]
        assert not reads
        assert tool.update_calls == 0


@pytest.mark.parametrize("callback", [False, True], ids=["native", "callback"])
def test_reload_stops_if_an_operand_is_replaced_during_confirmation(
    manager_context, qtbot, tmp_path, monkeypatch, accept_dialog, callback
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, tmp_path / "scan.nc")
        weights = _open_scan(manager, qtbot, tmp_path / "weights.nc")
        tools = ToolsNamespace(manager)
        if callback:
            tool = _ManagedSumTool(scan, weights)
            manager.add_childtool(
                tool, script_inputs={"data": 0, "weights": 1}, show=False
            )
            action = tool.reload_data_action
        else:
            tools.itool(tools[0] + tools[1], manager=True, execute=False)
            action = tools[2].tool.slicer_area.reload_act

        reads = _track_scan_reads(manager, monkeypatch)
        incoming = weights + 30

        def replace(box):
            assert "scan.nc" in box.informativeText()
            assert "weights.nc" in box.informativeText()
            assert not reads
            tools[1].replace(incoming)

        accept_dialog(action.trigger, pre_call=replace)
        assert not reads
        xr.testing.assert_identical(tools[0].data, scan)
        xr.testing.assert_identical(tools[1].data, incoming)
        if callback:
            assert tool.source_state == "stale"
            xr.testing.assert_identical(tool.tool_data, scan + weights)
        else:
            assert manager._operations.graph.is_stale(tools[2].uid)
            xr.testing.assert_identical(tools[2].data, scan + weights)


def test_callback_reload_confirms_the_current_file_of_an_earlier_step(
    manager_context, qtbot, tmp_path, monkeypatch
):
    from erlab._provenance._operations import ArithmeticOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "new.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, tmp_path / "original.nc")
        second = _open_scan(manager, qtbot, path)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        revision = manager._node_for_target(2).current_revision_id
        tool = _ManagedUnaryTool(scan * 2)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        tool.set_script_inputs(
            (ScriptInput(name="data", data_role="source", revision_id=revision),),
            primary_input="data",
        )
        manager.remove_imagetool(2)
        # The earlier calculation still follows this window after Replace.
        manager._operations.submit(
            ArithmeticOperation.from_scalar("+", 1),
            {"data": Follow(tools[1].uid)},
            placement="replace",
            destination=tools[0].uid,
            output_name="updated",
        )
        latest = second + 10
        latest.to_netcdf(path, engine="h5netcdf")
        reads = _track_scan_reads(manager, monkeypatch)
        reviews = []

        def confirm(windows, files):
            reviews.append((set(windows), files, reads.copy()))
            return True

        monkeypatch.setattr(manager._lineage_controller, "confirm_disk_reload", confirm)
        tool.reload_data_action.trigger()
        assert reviews == [({uid, tools[0].uid, tools[1].uid}, (str(path),), [])]
        assert reads == [str(path)]
        xr.testing.assert_identical(tool.tool_data, (latest + 1) * 2)


@pytest.mark.parametrize("same_file", [False, True], ids=["new-file", "new-window"])
def test_callback_reload_rechecks_an_earlier_step_after_an_upstream_callback(
    manager_context, qtbot, tmp_path, monkeypatch, same_file
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.nc"
    weights = tmp_path / "weights.nc"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        _open_scan(manager, qtbot, weights)
        if same_file:
            manager.duplicate_imagetool(1)
        else:
            _open_scan(manager, qtbot, tmp_path / "other.nc")
        tools = ToolsNamespace(manager)
        tools.itool(tools[1] * 3, manager=True, execute=False)
        revision = manager._node_for_target(3).current_revision_id

        class ChangeWeights(_ManagedUnaryTool):
            def update_inputs(self, inputs):
                super().update_inputs(inputs)
                tools[1].replace(tools[2] + 1)

        parent = manager.add_childtool(
            ChangeWeights(scan), script_inputs={"data": 0}, show=False
        )
        tool = _ManagedSumTool(scan, scan * 3)
        uid = manager.add_childtool(
            tool, script_inputs={"data": parent, "weights": 3}, show=False
        )
        tool.set_script_inputs(
            (
                tool.script_inputs[0],
                ScriptInput(name="weights", data_role="source", revision_id=revision),
            ),
            primary_input="data",
        )
        manager.remove_imagetool(3)
        (scan + 10).to_netcdf(path, engine="h5netcdf")
        reads = _track_scan_reads(manager, monkeypatch)
        reviews = []

        def confirm(windows, files):
            reviews.append((set(windows), set(files), reads.copy()))
            return True

        monkeypatch.setattr(manager._lineage_controller, "confirm_disk_reload", confirm)
        tool.reload_data_action.trigger()
        approved = {uid, parent, tools[0].uid, tools[1].uid}
        assert reviews == [(approved, {str(path), str(weights)}, [])]
        assert reads == [str(path)]
        xr.testing.assert_identical(tools[1].data, scan + 1)
        xr.testing.assert_identical(tool.tool_data, scan * 4)


def test_callback_reloads_a_scan_once_for_direct_and_earlier_inputs(
    manager_context, qtbot, tmp_path, monkeypatch
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        revision = manager._node_for_target(1).current_revision_id
        tool = _ManagedSumTool(scan, scan * 2)
        uid = manager.add_childtool(
            tool, script_inputs={"data": 0, "weights": 1}, show=False
        )
        tool.set_script_inputs(
            (
                tool.script_inputs[0],
                ScriptInput(name="weights", data_role="source", revision_id=revision),
            ),
            primary_input="data",
        )
        manager.remove_imagetool(1)
        reads = _track_scan_reads(manager, monkeypatch)
        for change in (10, 20):
            reads.clear()
            (scan + change).to_netcdf(path, engine="h5netcdf")
            assert manager._lineage_controller._reload_target(uid)
            assert reads == [str(path)]
            xr.testing.assert_identical(tool.tool_data, (scan + change) * 3)
            assert manager._operations.graph.dependency_status(uid) == "current"


@pytest.mark.parametrize("workflow", ["live", "reopen", "reopen-with-reader"])
@pytest.mark.parametrize("fixed", [False, True])
def test_callback_uses_last_live_revision_after_its_secondary_input_closes(
    manager_context,
    tmp_path,
    workflow,
    fixed,
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    weights = data * 2
    with manager_context() as manager:
        for value in (data, weights):
            manager.add_imagetool(
                itool(value, manager=False, execute=False), show=False
            )
        tool = _ManagedSumTool(data, weights)
        uid = manager.add_childtool(
            tool, script_inputs={"data": 0, "weights": 1}, show=False
        )
        source = manager._node_for_target(1).uid
        if fixed:
            primary, secondary = tool.script_inputs
            tool.set_script_inputs(
                (primary, secondary.model_copy(update={"follow_source": False})),
                primary_input="data",
            )
        graph = manager._operations.graph
        readers = () if fixed else (uid,)
        assert graph.followers(source, selector="source") == readers
        if workflow == "reopen-with-reader":
            derivative = DerivativeTool(tool.tool_data)
            derivative.set_script_inputs(
                (ScriptInput(name="data"),), primary_input="data"
            )
            result = manager.add_childtool(
                derivative, script_inputs={"data": uid}, show=False
            )
            assert graph.followers(uid) == (result,)
        tools = ToolsNamespace(manager)
        tools[1].replace(weights + 100)
        manager.remove_imagetool(1)
        if workflow != "live":
            _reopen_history(manager, 0, tmp_path / "callback.itws")
            graph = manager._operations.graph
            assert graph.has_source(source) is not fixed
            assert manager._child_node(uid).materialize_pending_workspace_payload()
            tool = manager._child_node(uid).tool_window
        assert graph.has_source(source) is not fixed
        assert graph.followers(source, selector="source") == readers
        for step in (10, 20):
            tools[0].replace(data + step)
            manager._flush_idle_work(force=True)
            assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
            xr.testing.assert_identical(
                tool.tool_data, data + step + weights + (0 if fixed else 100)
            )


@pytest.mark.parametrize("calculation", ["scan", "native", "script"])
def test_callback_refresh_keeps_the_last_scan_until_reload(
    manager_context, qtbot, tmp_path, monkeypatch, calculation
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan_path, weights_path = tmp_path / "data.nc", tmp_path / "weights.nc"
    with manager_context() as manager:
        weights = _open_scan(manager, qtbot, weights_path)
        data = _open_scan(manager, qtbot, scan_path)
        tools = ToolsNamespace(manager)
        if calculation == "native":
            tools[0].replace(tools[0] * 2)
        elif calculation == "script":
            _double_first_scan(manager, weights)
        factor = 1 if calculation == "scan" else 2
        secondary = 2 if calculation == "script" else 0
        tool = _ManagedSumTool(data, weights * factor)
        uid = manager.add_childtool(
            tool, script_inputs={"data": 1, "weights": secondary}, show=False
        )
        controller = manager._lineage_controller
        (weights + 100).to_netcdf(weights_path, engine="h5netcdf")
        assert controller._reload_target(secondary)
        xr.testing.assert_identical(tools[secondary].data, (weights + 100) * factor)
        if secondary:
            manager.remove_imagetool(secondary)
        manager.remove_imagetool(0)
        (weights + 200).to_netcdf(weights_path, engine="h5netcdf")
        (data + 10).to_netcdf(scan_path, engine="h5netcdf")
        manager._flush_idle_work(force=True)
        assert controller._refresh_source_chain_to_uid(uid)
        xr.testing.assert_identical(tool.tool_data, data + (weights + 100) * factor)
        previous = tool.script_inputs[1]
        with monkeypatch.context() as reject:
            reject.setattr(tool, "update_inputs", lambda _inputs: False)
            assert not manager._child_node(uid).reload_source_data()
        assert tool.script_inputs[1] == previous
        xr.testing.assert_identical(tool.tool_data, data + (weights + 100) * factor)
        assert manager._child_node(uid).reload_source_data()
        xr.testing.assert_identical(
            tool.tool_data, data + 10 + (weights + 200) * factor
        )
        current = tool.script_inputs[1]
        assert current.node_uid is None
        assert manager._operations.graph.has_revision(current.revision_id)

        _reopen_history(manager, 1, tmp_path / "callback.itws")
        assert manager._child_node(uid).materialize_pending_workspace_payload()
        tool = manager._child_node(uid).tool_window
        (weights + 300).to_netcdf(weights_path, engine="h5netcdf")
        assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
        xr.testing.assert_identical(
            tool.tool_data, data + 10 + (weights + 200) * factor
        )
        assert manager._child_node(uid).reload_source_data()
        xr.testing.assert_identical(
            tool.tool_data, data + 10 + (weights + 300) * factor
        )


def test_duplicate_subtree_rebases_managed_input_dependencies(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    weights = xr.DataArray([3.0, 4.0], dims="x")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in (data, weights):
            root = itool(value, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

        tool = _ManagedSumTool(data, weights)
        original_uid = manager.add_childtool(
            tool,
            script_inputs={"data": 0, "weights": 1},
            show=False,
        )

        original_parent = manager._node_for_target(0)
        duplicated_index = manager.duplicate_imagetool(0)
        duplicated_parent = manager._node_for_target(duplicated_index)
        assert duplicated_parent.snapshot_token == original_parent.snapshot_token
        assert (
            duplicated_parent.source_snapshot_token
            == original_parent.source_snapshot_token
        )
        assert len(duplicated_parent._childtool_indices) == 1
        duplicated_uid = duplicated_parent._childtool_indices[0]
        duplicated_tool = manager.get_childtool(duplicated_uid)
        duplicated_inputs = {item.name: item for item in duplicated_tool.script_inputs}

        assert duplicated_inputs["data"].node_uid == duplicated_parent.uid
        assert (
            duplicated_inputs["data"].node_snapshot_token
            == duplicated_parent.snapshot_token
        )
        weights_node = manager._node_for_target(1)
        assert duplicated_inputs["weights"].node_uid == weights_node.uid
        assert (
            duplicated_inputs["weights"].node_snapshot_token
            == weights_node.snapshot_token
        )
        graph = manager._operations.graph
        assert graph.followers(duplicated_parent.uid) == (duplicated_uid,)
        assert graph.followers(original_parent.uid) == (original_uid,)
        assert set(graph.followers(weights_node.uid)) == {original_uid, duplicated_uid}
        assert manager.dependency_status_for_uid(duplicated_uid) == "current"
        assert duplicated_tool.source_state == "fresh"

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, data + 10.0)
        qtbot.wait_until(lambda: tool.source_state == "stale", timeout=5000)

        assert manager.dependency_status_for_uid(original_uid) == "changed"
        assert manager.dependency_status_for_uid(duplicated_uid) == "current"
        assert duplicated_tool.source_state == "fresh"


def test_manager_goldtool_output_itool_stales_when_fit_results_change(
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
        child.set_script_inputs((ScriptInput(name="data"),), primary_input="data")
        child_uid = manager.add_childtool(
            child,
            script_inputs={"data": 0},
            show=False,
        )
        configure_goldtool_child(child, qtbot, spline=False)
        child.open_itool()

        child_node = manager._child_node(child_uid)
        qtbot.wait_until(lambda: len(child_node._childtool_indices) == 1, timeout=5000)

        output_uid = child_node._childtool_indices[0]
        output_node = manager._child_node(output_uid)
        before = fetch(output_uid).copy(deep=True)

        child.params_poly.widgets["Degree"].setValue(2)

        qtbot.wait_until(lambda: output_node.source_state == "stale", timeout=5000)
        xr.testing.assert_identical(fetch(output_uid), before)
        graph = manager._operations.graph
        graph.refresh(output_uid)
        xr.testing.assert_identical(fetch(output_uid), child.corrected)


def test_manager_goldtool_spline_keeps_separate_target_after_reopen(
    qtbot, gold, manager_context, tmp_path, monkeypatch
) -> None:
    target = (gold.isel(alpha=slice(None, None, 2)) * 2).T
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        itool([gold, target], link=False, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2)
        tool = GoldTool(gold, data_corr=target)
        tool.set_script_inputs(
            (ScriptInput(name="data"), ScriptInput(name="data_corr")),
            primary_input="data",
        )
        editor = manager.add_childtool(
            tool, script_inputs={"data": 0, "data_corr": 1}, show=False
        )
        configure_goldtool_child(tool, qtbot, spline=True)
        tool.open_edge_itool()
        tool.open_itool()
        edge, corrected = manager._child_node(editor)._childtool_indices
        previous = tool.corrected
        graph = manager._operations.graph
        reference = graph.revision(graph.source_revision(edge)).producer
        correction = graph.revision(graph.source_revision(corrected)).producer
        model, shifted = reference.revisions_by_slot(), correction.revisions_by_slot()
        assert model["data"] == shifted["data"]
        assert model["target"] != shifted["target"]
        xr.testing.assert_identical(fetch(corrected), previous)
        tool.params_spl.widgets["lambda"].setValue(0.5)
        new_edge, new_corrected = tool.edge, tool.corrected
        path = tmp_path / "gold.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        monkeypatch.setattr(
            erlab.analysis.gold,
            "edge",
            lambda *a, **kw: pytest.fail("unexpected EDC fit"),
        )
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        assert manager._child_node(editor).materialize_pending_workspace_payload()
        assert graph.is_stale(edge)
        assert graph.is_stale(corrected)
        graph.refresh(edge)
        assert graph.is_stale(corrected)
        xr.testing.assert_identical(fetch(edge), new_edge)
        xr.testing.assert_identical(fetch(corrected), previous)
        graph.refresh(corrected)
        xr.testing.assert_identical(fetch(corrected), new_corrected)


def test_manager_ximageitem_open_itool_creates_independent_top_level_window(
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

        itool(test_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.open_in_meshtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child = typing.cast("typing.Any", manager.get_childtool(child_uid))
        assert child.main_image.data_array is not None

        child.main_image.open_itool()

        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        child_node = manager._child_node(child_uid)
        assert child_node._childtool_indices == []
        output_node = manager._tool_graph.root_wrappers[1]
        assert output_node.parent_uid is None
        assert output_node.output_id is None
        assert output_node.source_spec is None
        assert output_node.provenance_spec is not None
        assert output_node.provenance_spec.display_code() is not None
        xr.testing.assert_identical(fetch(1), child.main_image.data_array.T)

        monkeypatch.setattr(
            child,
            "_prompt_existing_output_imagetool",
            lambda: pytest.fail("unbound xImageItem opens should not prompt"),
        )
        updated = (child.main_image.data_array * 2).rename(
            child.main_image.data_array.name
        )
        child.main_image.setDataArray(updated)
        child.main_image.open_itool()

        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        assert child_node._childtool_indices == []
        second_output_node = manager._tool_graph.root_wrappers[2]
        assert second_output_node.parent_uid is None
        assert second_output_node.output_id is None
        assert second_output_node.source_spec is None
        assert second_output_node.provenance_spec is not None
        assert second_output_node.provenance_spec.display_code() is not None
        xr.testing.assert_identical(fetch(2), updated.T)


def test_manager_workspace_roundtrip_independent_unbound_imagetool(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()

        itool(test_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.open_in_meshtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child = typing.cast("typing.Any", manager.get_childtool(child_uid))
        expected = child.main_image.data_array.T.copy(deep=True)

        child.main_image.open_itool()
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        tree = manager._workspace_controller.saving._to_datatree()

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        for node in tree.values():
            manager._workspace_controller.loading._load_workspace_node(
                typing.cast("xr.DataTree", node)
            )

        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        matching_roots = [
            wrapper
            for index, wrapper in manager._tool_graph.root_wrappers.items()
            if wrapper.parent_uid is None
            and wrapper.source_spec is None
            and wrapper.provenance_spec is not None
            and wrapper.output_id is None
            and wrapper._childtool_indices == []
            and fetch(index).identical(expected)
        ]
        assert len(matching_roots) == 1
        assert matching_roots[0].provenance_spec is not None
        assert matching_roots[0].provenance_spec.display_code() is not None


def test_manager_metadata_uses_streamlined_child_derivation(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        data = xr.DataArray(
            np.arange(25).reshape((5, 5)),
            dims=["alpha", "eV"],
            coords={"alpha": np.arange(5), "eV": np.arange(5)},
        )
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.set_provenance_spec(
            script(
                start_label="Start from source data",
                seed_code="derived = source_data",
                active_name="derived",
            )
        )
        parent_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtool_indices) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        parent_node = manager._tool_graph.root_wrappers[0]
        original_current_source_data = type(parent_node).current_source_data

        def fail_parent_current_source_data(self):
            if self is parent_node:
                raise AssertionError(
                    "metadata rendering must not compute parent source data"
                )
            return original_current_source_data(self)

        monkeypatch.setattr(
            type(parent_node),
            "current_source_data",
            fail_parent_current_source_data,
        )
        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)

        child_node = manager._child_node(child_uid)
        displayed_spec = child_node.passive_displayed_provenance_spec
        assert displayed_spec is not None
        assert displayed_spec.kind == "script"
        assert len(displayed_spec.script_inputs) == 1
        graph = manager._operations.graph
        assert graph.live_sources(child_uid) == (parent_node.uid,)
        recorded = displayed_spec.script_inputs[0]
        assert recorded.revision_id is not None
        lineage = graph.recorded_lineage(recorded.revision_id)
        assert lineage[0].revision_id == graph.current_revision(parent_node.uid)
        assert not recorded.follow_source

        rows = [
            item.data(0, manager_widgets._METADATA_DERIVATION_ROW_ROLE)
            for item in metadata_items(manager.metadata_derivation_list)
        ]
        assert parent_node.uid in manager.metadata_provenance_page.sources.text()
        assert rows[-1].block_revision == graph.source_revision(child_uid)
        assert all(row.replay_ref.kind == "operation" for row in rows)

        monkeypatch.setattr(
            type(parent_node),
            "current_source_data",
            original_current_source_data,
        )
        copied = copy_full_code_for_uid(monkeypatch, manager, child_uid)
        namespace = _exec_generated_code(
            copied, {"source_data": parent_tool.slicer_area.data.copy(deep=True)}
        )
        result = namespace["result"]
        assert isinstance(result, xr.DataArray)
        xr.testing.assert_identical(result, manager.get_childtool(child_uid).result)
        assert ".isel()" not in copied
        assert "sort_coord_order" not in copied
        assert ".transpose(" in copied


def test_manager_nested_imagetool_refresh_updates_descendant_dependency(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    base = xr.DataArray(
        np.arange(16, dtype=float).reshape((4, 4)),
        dims=["x", "y"],
        coords={"x": np.arange(4), "y": np.arange(4)},
        name="scan",
    )
    initial_root_spec = selection(IselOperation(kwargs={"x": slice(0, 2)}))
    updated_root_spec = selection(IselOperation(kwargs={"x": slice(1, 3)}))

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_data = base.isel(x=slice(0, 2))
        root_tool = itool(root_data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False, provenance_spec=initial_root_spec)

        child_tool = itool(root_data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )

        grandchild_data = root_data.isel(y=slice(0, 2))
        grandchild_tool = itool(grandchild_data, manager=False, execute=False)
        assert isinstance(grandchild_tool, erlab.interactive.imagetool.ImageTool)
        grandchild_uid = manager.add_imagetool_child(
            grandchild_tool,
            child_uid,
            show=False,
            source_spec=selection(IselOperation(kwargs={"y": slice(0, 2)})),
            source_auto_update=True,
        )

        root_node = manager._tool_graph.root_wrappers[0]
        grandchild_node = manager._child_node(grandchild_uid)
        assert grandchild_node.provenance_spec is not None
        assert "slice(0, 2)" in typing.cast(
            "str", grandchild_node.provenance_spec.display_code()
        )

        publish_legacy_result(
            root_node,
            base.isel(x=slice(1, 3)),
            updated_root_spec,
            replay_source_data=base,
        )

        expected = base.isel(x=slice(1, 3), y=slice(0, 2))
        qtbot.wait_until(
            lambda: grandchild_node.current_public_data().identical(expected),
            timeout=5000,
        )
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(manager, "_prompt_replay_input_name", lambda _: "scan")
        manager._set_metadata_node(grandchild_node)
        manager._copy_full_derivation_code()
        (code,) = copied
        namespace = _exec_generated_code(code, {"scan": base})
        xr.testing.assert_identical(
            namespace["derived"],
            base.isel(x=slice(1, 3), y=slice(0, 2)),
        )


def test_manager_nested_imagetool_auto_update_can_be_disabled_from_auto_badge(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    base = xr.DataArray(
        np.arange(24, dtype=float).reshape((6, 4)),
        dims=["x", "y"],
        coords={"x": np.arange(6), "y": np.arange(4)},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_data = base.isel(x=slice(0, 2))
        root_tool = itool(root_data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(
            root_tool,
            show=False,
            provenance_spec=selection(IselOperation(kwargs={"x": slice(0, 2)})),
        )

        child_tool = itool(root_data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=False,
        )
        child_node = manager._child_node(child_uid)

        updated = base.isel(x=slice(2, 4))
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        qtbot.wait_until(lambda: child_node.source_state == "stale", timeout=5000)
        xr.testing.assert_identical(fetch(child_uid), root_data)

        def _enable_auto_update(dialog: QtWidgets.QDialog) -> None:
            dialog.auto_update_check.setChecked(True)  # type: ignore[attr-defined]

        def _update_now(dialog: QtWidgets.QDialog) -> None:
            dialog.update_button.click()  # type: ignore[attr-defined]

        click_child_status_badge(
            manager,
            child_uid,
            accept_dialog,
            pre_call=_enable_auto_update,
            accept_call=_update_now,
        )

        qtbot.wait_until(lambda: child_node.source_state == "fresh", timeout=5000)
        assert child_node.source_auto_update is True
        xr.testing.assert_identical(fetch(child_uid), updated)
        _, badge_text, _ = child_status_badge(manager, child_uid)
        assert badge_text == "Auto"

        def _disable_auto_update(dialog: QtWidgets.QDialog) -> None:
            dialog.auto_update_check.setChecked(False)  # type: ignore[attr-defined]

        click_child_status_badge(
            manager,
            child_uid,
            accept_dialog,
            pre_call=_disable_auto_update,
        )
        assert child_node.source_auto_update is False

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_actions()
        assert manager.source_update_action.isVisible()
        assert manager.source_update_action.isEnabled()

        unbound_tool = itool(updated.copy(deep=False), manager=False, execute=False)
        assert isinstance(unbound_tool, erlab.interactive.imagetool.ImageTool)
        unbound_uid = manager.add_imagetool_child(unbound_tool, 0, show=False)
        manager.tree_view.clearSelection()
        select_child_tool(manager, unbound_uid)
        manager._update_actions()
        assert not manager.source_update_action.isVisible()

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        select_child_tool(manager, unbound_uid)
        manager._update_actions()
        assert not manager.source_update_action.isVisible()

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_actions()
        assert manager.source_update_action.isVisible()
        select_tools(manager, [0])
        manager._update_actions()
        assert not manager.source_update_action.isVisible()

        updated2 = base.isel(x=slice(4, 6))
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated2)

        qtbot.wait_until(lambda: child_node.source_state == "stale", timeout=5000)
        xr.testing.assert_identical(fetch(child_uid), updated)


def test_manager_nested_stale_imagetool_marks_grandchildren_stale(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    base = xr.DataArray(
        np.arange(16, dtype=float).reshape((4, 4)),
        dims=["x", "y"],
        coords={"x": np.arange(4), "y": np.arange(4)},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_data = base.isel(x=slice(0, 2))
        root_tool = itool(root_data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(
            root_tool,
            show=False,
            provenance_spec=selection(IselOperation(kwargs={"x": slice(0, 2)})),
        )

        child_tool = itool(root_data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=False,
        )

        grandchild_tool = itool(
            root_data.isel(y=slice(0, 2)), manager=False, execute=False
        )
        assert isinstance(grandchild_tool, erlab.interactive.imagetool.ImageTool)
        grandchild_uid = manager.add_imagetool_child(
            grandchild_tool,
            child_uid,
            show=False,
            source_spec=selection(IselOperation(kwargs={"y": slice(0, 2)})),
            source_auto_update=True,
        )

        child_node = manager._child_node(child_uid)
        grandchild_node = manager._child_node(grandchild_uid)

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, base.isel(x=slice(1, 3)))

        qtbot.wait_until(lambda: child_node.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: grandchild_node.source_state == "stale", timeout=5000)


def test_manager_manual_nested_refresh_updates_stale_ancestors(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    base = xr.DataArray(
        np.arange(24, dtype=float).reshape((6, 4)),
        dims=["x", "y"],
        coords={"x": np.arange(6), "y": np.arange(4)},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_data = base.isel(x=slice(0, 2))
        root_tool = itool(root_data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(
            root_tool,
            show=False,
            provenance_spec=selection(IselOperation(kwargs={"x": slice(0, 2)})),
        )

        child_tool = itool(root_data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=False,
        )

        grandchild_tool = itool(
            root_data.isel(y=slice(0, 2)), manager=False, execute=False
        )
        assert isinstance(grandchild_tool, erlab.interactive.imagetool.ImageTool)
        grandchild_uid = manager.add_imagetool_child(
            grandchild_tool,
            child_uid,
            show=False,
            source_spec=selection(IselOperation(kwargs={"y": slice(0, 2)})),
            source_auto_update=False,
        )

        child_node = manager._child_node(child_uid)
        grandchild_node = manager._child_node(grandchild_uid)
        updated_root = base.isel(x=slice(2, 4))

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated_root)

        qtbot.wait_until(lambda: child_node.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: grandchild_node.source_state == "stale", timeout=5000)

        def _update_now(dialog: QtWidgets.QDialog) -> None:
            dialog.update_button.click()  # type: ignore[attr-defined]

        click_child_status_badge(
            manager,
            grandchild_uid,
            accept_dialog,
            accept_call=_update_now,
        )

        qtbot.wait_until(lambda: child_node.source_state == "fresh", timeout=5000)
        qtbot.wait_until(lambda: grandchild_node.source_state == "fresh", timeout=5000)
        assert child_node.source_auto_update is False
        assert grandchild_node.source_auto_update is False
        xr.testing.assert_identical(fetch(child_uid), updated_root)
        xr.testing.assert_identical(
            fetch(grandchild_uid), updated_root.isel(y=slice(0, 2))
        )


def test_manager_manual_nested_refresh_resumes_after_deferred_parent(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    class _DeferredToolState(pydantic.BaseModel):
        value: int = 0

    class _DeferredTool(erlab.interactive.utils.ToolWindow[_DeferredToolState]):
        StateModel = _DeferredToolState
        tool_name = "deferred-dummy"

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data
            self._status = _DeferredToolState()
            self.pending_data: xr.DataArray | None = None
            self.set_script_inputs(
                (ScriptInput(name="data", data_role="source"),),
                primary_input="data",
            )

        @property
        def tool_status(self) -> _DeferredToolState:
            return self._status

        @tool_status.setter
        def tool_status(self, status: _DeferredToolState) -> None:
            self._status = status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            self.pending_data = inputs["data"]
            self._defer_source_refresh()
            return False

        def finish_deferred_update(self) -> None:
            if self.pending_data is None:
                raise RuntimeError("No deferred data is pending")
            self._data = self.pending_data
            self.pending_data = None
            self.finalize_source_refresh()

    base = xr.DataArray(
        np.arange(24, dtype=float).reshape((6, 4)),
        dims=["x", "y"],
        coords={"x": np.arange(6), "y": np.arange(4)},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_data = base.isel(x=slice(0, 2))
        root_tool = itool(root_data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        parent_tool = _DeferredTool(root_data)
        parent_uid = manager.add_childtool(
            parent_tool,
            script_inputs={"data": 0},
            show=False,
        )

        leaf_tool = itool(root_data.isel(y=slice(0, 2)), manager=False, execute=False)
        assert isinstance(leaf_tool, erlab.interactive.imagetool.ImageTool)
        leaf_uid = manager.add_imagetool_child(
            leaf_tool,
            parent_uid,
            show=False,
            source_spec=selection(IselOperation(kwargs={"y": slice(0, 2)})),
            source_auto_update=False,
        )

        parent_node = manager._child_node(parent_uid)
        leaf_node = manager._child_node(leaf_uid)
        updated_root = base.isel(x=slice(2, 4))

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated_root)

        qtbot.wait_until(lambda: parent_node.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: leaf_node.source_state == "stale", timeout=5000)

        assert (
            manager._lineage_controller._refresh_source_chain_to_uid(leaf_uid) is False
        )
        assert parent_tool.pending_data is not None
        xr.testing.assert_identical(fetch(leaf_uid), root_data.isel(y=slice(0, 2)))

        parent_tool.finish_deferred_update()

        qtbot.wait_until(lambda: parent_node.source_state == "fresh", timeout=5000)
        qtbot.wait_until(lambda: leaf_node.source_state == "fresh", timeout=5000)
        xr.testing.assert_identical(parent_tool.tool_data, updated_root)
        xr.testing.assert_identical(fetch(leaf_uid), updated_root.isel(y=slice(0, 2)))
        assert not manager._operations.graph.has_pending_refreshes


def test_manager_meshtool_output_itools_use_distinct_output_ids(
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

        itool(test_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.open_in_meshtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child = typing.cast("typing.Any", manager.get_childtool(child_uid))
        monkeypatch.setattr(
            child,
            "_prompt_existing_output_imagetool",
            lambda: (_ for _ in ()).throw(AssertionError("prompt should not open")),
        )

        child.order_spin.setValue(1)
        child.n_pad_spin.setValue(0)
        child.roi_hw_spin.setValue(1)
        child.feather_spin.setValue(0.0)
        child.p0_spin0.setValue(1)
        child.p0_spin1.setValue(3)
        child.p1_spin0.setValue(1)
        child.p1_spin1.setValue(1)
        child.update()

        child._corr_itool()
        child_node = manager._child_node(child_uid)
        qtbot.wait_until(lambda: len(child_node._childtool_indices) == 1, timeout=5000)

        child._mesh_itool()
        qtbot.wait_until(lambda: len(child_node._childtool_indices) == 2, timeout=5000)

        corr_uid, mesh_uid = child_node._childtool_indices
        corr_node = manager._child_node(corr_uid)
        mesh_node = manager._child_node(mesh_uid)
        assert manager.ntools == 1
        assert corr_node.parent_uid == child_uid
        assert mesh_node.parent_uid == child_uid
        assert corr_node.output_id == "meshtool.corrected_output"
        assert mesh_node.output_id == "meshtool.mesh_output"
        assert corr_node.source_spec is None
        assert corr_node.provenance_spec is not None
        assert mesh_node.source_spec is None
        assert mesh_node.provenance_spec is not None
        xr.testing.assert_identical(fetch(corr_uid), child._corrected)
        xr.testing.assert_identical(fetch(mesh_uid), child._mesh)

        # A replacement keeps the tree position and releases the named output.
        from erlab.interactive.imagetool.manager._console import ToolsNamespace

        tools = ToolsNamespace(manager)
        corrected = tools[0].children[0].children[0]
        corrected.replace(tools[0] + 100.0)
        assert corr_node.parent_uid == child_uid
        assert corr_node.output_id is None
        assert manager._operations.graph.followed_entries(corr_uid) == {tools[0].uid}
        child._corr_itool()
        assert len(child_node._childtool_indices) == 3
        xr.testing.assert_identical(corrected.data, test_data + 100.0)


def test_manager_meshtool_keeps_both_accepted_results_after_reopen(
    qtbot, manager_context, monkeypatch, tmp_path
):
    from unittest.mock import patch

    from erlab._provenance._calculation import Calculation
    from erlab._provenance._operations import RemoveMeshOperation

    x = np.arange(32)
    base = np.exp(-((x[:, None] - 16) ** 2 + (x - 16) ** 2) / 200)
    cut = base * (1 + 0.1 * np.cos(2 * np.pi * x / 8))
    data = xr.DataArray(
        np.stack([cut, 1.05 * cut]),
        coords={"rep": [0, 1], "alpha": x, "eV": x},
        name="scan",
    )
    path = tmp_path / "mesh.h5"
    data.to_netcdf(path, engine="h5netcdf")
    run = Calculation.run
    calls = []

    def counted(work, *args, **kwargs):
        op = work.operations[-1]
        if isinstance(op, RemoveMeshOperation):
            calls.append(op.method)
        return run(work, *args, **kwargs)

    monkeypatch.setattr(Calculation, "run", counted)
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        parent = manager.get_imagetool(0)
        parent.slicer_area.open_in_meshtool()
        root = manager._tool_graph.root_wrappers[0]
        [editor] = root._childtool_indices
        tool = manager.get_childtool(editor)
        expected_input = tool.tool_data.copy(deep=True)
        tool.order_spin.setValue(1)
        tool.n_pad_spin.setValue(0)
        tool.roi_hw_spin.setValue(8)
        tool.p0_spin0.setValue(16)
        tool.p0_spin1.setValue(20)
        tool.p1_spin0.setValue(16)
        tool.p1_spin1.setValue(12)
        tool.method_combo.setCurrentText("constant")
        tool.update()
        original = (tool._corrected, tool._mesh)
        tool.method_combo.setCurrentText("gaussian")
        # Open the secondary output first. An edit to the controls has no effect.
        tool._mesh_itool()
        tool._corr_itool()
        mesh, corrected = manager._child_node(editor)._childtool_indices
        graph = manager._operations.graph
        assert calls == ["constant"]

        def check(uid, name, expected, method):
            xr.testing.assert_identical(fetch(uid), expected)
            view = graph.revision(graph.current_revision(uid)).producer
            result = graph.revision(view.operands[0][1])
            assert result.checkpointed
            xr.testing.assert_identical(graph.data(result.revision_id), expected)
            operation = result.producer.operation
            assert isinstance(operation, RemoveMeshOperation)
            assert (operation.output, operation.method) == (name, method)
            before = len(calls)
            code = copy_full_code_for_uid(monkeypatch, manager, uid)
            assert len(calls) == before
            namespace = {}
            with patch.object(
                erlab.analysis.mesh,
                "remove_mesh",
                wraps=erlab.analysis.mesh.remove_mesh,
            ) as remove:
                exec(code, namespace)  # noqa: S102
            remove.assert_called_once()
            assert remove.call_args.kwargs["method"] == method
            xr.testing.assert_identical(namespace[name], expected)
            return result.producer.operands

        assert check(corrected, "corrected", original[0], "constant") == check(
            mesh, "mesh", original[1], "constant"
        )
        tool.update()
        updated = (tool._corrected, tool._mesh)
        assert all(not a.identical(b) for a, b in zip(original, updated, strict=True))
        assert graph.is_stale(corrected)
        assert graph.is_stale(mesh)
        assert calls == ["constant", "gaussian"]
        tool.k_spin.setValue(0.8)
        workspace = tmp_path / "paired.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        _assert_tool_results_stored_once(
            workspace, editor, previous=original, corrected=updated[0], mesh=updated[1]
        )
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        assert manager._child_node(editor).materialize_pending_workspace_payload()
        restored = manager.get_childtool(editor)
        xr.testing.assert_identical(restored._corrected, updated[0])
        xr.testing.assert_identical(restored._mesh, updated[1])
        standalone = tmp_path / "mesh-tool.h5"
        restored.to_file(standalone)
        assert calls == ["constant", "gaussian"]
        check(mesh, "mesh", original[1], "constant")
        graph.refresh(mesh)
        assert not graph.is_stale(mesh)
        assert graph.is_stale(corrected)
        check(mesh, "mesh", updated[1], "gaussian")
        check(corrected, "corrected", original[0], "constant")
        graph.refresh(corrected)
        check(corrected, "corrected", updated[0], "gaussian")
        assert calls == ["constant", "gaussian"]

    exported = erlab.interactive.utils.ToolWindow.from_file(standalone)
    qtbot.addWidget(exported)
    xr.testing.assert_identical(exported.tool_data, expected_input)
    xr.testing.assert_identical(exported._corrected, updated[0])
    xr.testing.assert_identical(exported._mesh, updated[1])
    assert calls == ["constant", "gaussian"]


def test_manager_selection_dialog_opens_child_at_cursor(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(3 * 4 * 5 * 6).reshape((3, 4, 5, 6)).astype(float),
        dims=["alpha", "eV", "beta", "hv"],
        coords={
            "alpha": np.arange(3, dtype=float),
            "eV": np.arange(4, dtype=float),
            "beta": np.arange(5, dtype=float),
            "hv": np.linspace(20.0, 70.0, 6),
        },
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.set_index(3, 2)
        dialog = SelectionDialog(parent_tool.slicer_area)
        qtbot.addWidget(dialog)
        assert (
            dialog.launch_mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
            == "replace"
        )
        set_transform_launch_mode(dialog, "nest")

        dialog.accept()

        parent = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)
        child_uid = parent._childtool_indices[0]
        graph = manager._operations.graph
        assert graph.followed_entries(child_uid) == {parent.uid}
        result = graph.revision(graph.current_revision(child_uid))
        assert result.producer.revisions_by_slot() == {
            "data": graph.current_revision(parent.uid)
        }
        assert result.producer.operation == QSelOperation(kwargs={"hv": 40.0})
        expected = data.qsel(hv=40.0)
        xr.testing.assert_identical(
            manager._child_node(child_uid).slicer_area.displayed_data, expected
        )


@pytest.mark.parametrize("count", [1, 2])
def test_extend_selection_during_history_edit(manager_context, monkeypatch, count):
    """A second selection method adds a step to the same live calculation."""
    scan = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(4.0), "eV": np.arange(5.0)},
    )

    def add_range(dialog):
        _set_selection_range(dialog, dim="eV", method="sel", start=1.0, stop=3.0)
        return int(QtWidgets.QDialog.DialogCode.Accepted)

    monkeypatch.setattr(SelectionDialog, "exec", add_range)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        controller = manager._provenance_edit_controller
        graph = manager._operations.graph
        rows = []
        for _ in range(count):
            uid = manager._operations.submit(
                IselOperation(kwargs={"x": slice(1, 4)}),
                {"data": Follow(source.uid)},
                placement="detach",
                output_name="selected",
            )
            node = manager._tool_graph.nodes[uid]
            row = next(
                r
                for r in node.derivation_display_rows
                if r.application_id == graph.source_revision(uid)
            )
            rows.append((uid, row))

        source.slicer_area.replace_source_data(scan + 100)
        select_tools(manager, list(range(1, count + 1)))
        assert controller.can_edit_rows(rows) == (True, "")
        controller.edit_rows(rows)
        for uid, _ in rows:
            result = manager._tool_graph.nodes[uid]
            assert graph.followed_entries(uid) == {source.uid}
            xr.testing.assert_identical(result.current_public_data(), scan[1:, 1:4])
            assert graph.is_stale(uid)
            assert len(graph.editable_history(uid)) == 2
            graph.refresh(uid)
            xr.testing.assert_identical(
                result.current_public_data(), scan[1:, 1:4] + 100
            )


def test_manager_mixed_selection_reopen_preserves_result_if_last_step_fails(
    qtbot, manager_context, tmp_path, monkeypatch
) -> None:
    data = xr.DataArray(
        np.arange(4 * 5 * 6, dtype=float).reshape(4, 5, 6),
        dims=("angle", "eV", "hv"),
        coords={
            "angle": [0.0, 0.1, 0.4, 1.2],
            "eV": np.arange(5.0),
            "hv": np.arange(20.0, 26.0),
        },
        name="scan",
    )

    with manager_context() as manager:
        tool = itool(data, manager=False, execute=False)
        manager.add_imagetool(tool, show=False)
        parent = manager._node_for_target(0)
        dialog = SelectionDialog(parent.slicer_area)
        qtbot.addWidget(dialog)
        dialog.restore_transform_operation(IselOperation(kwargs={"angle": slice(1, 4)}))
        _set_selection_range(dialog, dim="eV", method="sel", start=1.0, stop=3.0)
        _set_selection_point(dialog, dim="hv", method="qsel", value=22.0)
        dialog.rows[2].width_check.setChecked(True)
        dialog.rows[2].width_spin.setValue(2.0)
        set_transform_launch_mode(dialog, "nest")
        dialog.accept()
        (uid,) = parent._childtool_indices

        updated = (data + 100.0).assign_coords(hv=data.hv + 1.0)
        parent.slicer_area.replace_source_data(updated.rename(hv="other"))
        path = tmp_path / "selection.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        child = manager._child_node(uid)
        graph = manager._operations.graph
        before = graph.current_revision(uid), graph.revision_ids
        with pytest.raises(ValueError, match="hv"):
            graph.refresh(uid)
        assert graph.is_stale(uid)
        assert (graph.current_revision(uid), graph.revision_ids) == before

        copied = []
        inputs = {}

        def name_checkpoint(key, _reserved):
            inputs["scan"] = graph.data(key)
            return "scan"

        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", name_checkpoint)

        def check_result(scan):
            expected = (
                scan.isel(angle=slice(1, 4))
                .sel(eV=slice(1.0, 3.0))
                .qsel(hv=22.0, hv_width=2.0)
            )
            xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
            _, *steps = graph.recorded_lineage(graph.current_revision(uid))
            assert [step.producer.operation.op for step in steps] == [
                "isel",
                "sel",
                "qsel",
            ]
            manager._set_metadata_node(child)
            inputs.clear()
            manager._metadata_copy_full_action.trigger()
            xr.testing.assert_identical(inputs["scan"], scan)
            result = _exec_generated_code(copied.pop(), inputs)
            xr.testing.assert_identical(result["selected"], expected)

        check_result(data)
        manager._node_for_target(0).slicer_area.replace_source_data(updated)
        graph.refresh(uid)
        assert not graph.is_stale(uid)
        check_result(updated)


@pytest.mark.parametrize("grid", ["custom", "uniform"])
def test_interpolation_reopens_stale_and_recovers_on_a_changed_grid(
    qtbot, manager_context, tmp_path, monkeypatch, grid
) -> None:
    scan = xr.DataArray(
        np.arange(20.0).reshape(5, 4),
        dims=("eV", "angle"),
        coords={"eV": [0.0, 0.25, 1.0, 2.0, 3.0], "angle": np.arange(4.0)},
        name="scan",
    )
    custom = [0.5, 1.0, 2.5]
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        if grid == "custom":
            dialog = InterpolationDialog(parent.slicer_area)
            operation = InterpolationOperation(coords={"eV": custom})
        else:
            dialog = _UniformInterpolationDialog(parent.slicer_area)
            operation = UniformInterpolationOperation(sizes={"eV": 4})
        qtbot.addWidget(dialog)
        dialog.restore_transform_operation(operation)
        set_transform_launch_mode(dialog, "nest")
        dialog.accept()
        (uid,) = parent._childtool_indices
        original = manager._operations.graph.current_revision(uid)

        parent.slicer_area.replace_source_data(
            scan.assign_coords(eV=[0.0, 0.25, 1.0, 1.0, 3.0])
        )
        path = tmp_path / "interpolation.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        assert graph.is_stale(uid)
        revisions = graph.revision_ids
        with pytest.raises(InvalidIndexError):
            graph.refresh(uid)
        assert graph.is_stale(uid)
        assert graph.current_revision(uid) == original
        assert graph.revision_ids == revisions

        def check_result(source, bounds):
            target = custom if grid == "custom" else np.linspace(*bounds, 4)
            expected = source.interp(eV=target)
            child = manager._child_node(uid)
            xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
            producer = graph.revision(graph.current_revision(uid)).producer
            assert producer.operation == operation
            ((origin, key),) = producer.operands
            assert origin.slot == "data"
            xr.testing.assert_identical(graph.data(key), source)
            namespace = {}

            def checkpoint(revision, _reserved):
                namespace["scan"] = graph.data(revision)
                return "scan"

            monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
            code = copy_full_code_for_uid(monkeypatch, manager, uid)
            xr.testing.assert_identical(namespace["scan"], source)
            result = _exec_generated_code(code, namespace)
            xr.testing.assert_identical(result["interpolated"], expected)

        check_result(scan, (0.0, 3.0))
        # The bounds are the first and last samples, even on an unordered grid.
        updated = (scan + 10.0).assign_coords(eV=[2.5, 4.0, 2.0, -1.0, 0.25])
        manager._node_for_target(0).slicer_area.replace_source_data(updated)
        graph.refresh(uid)
        assert not graph.is_stale(uid)
        check_result(updated, (2.5, 0.25))


@pytest.mark.filterwarnings(
    "ignore:Dimension.*not uniform, falling back to scipy:RuntimeWarning"
)
@pytest.mark.parametrize("missing", ["dimension", "coordinate"])
def test_roi_results_reopen_and_refresh_with_recorded_physical_vertices(
    qtbot, manager_context, tmp_path, monkeypatch, missing
) -> None:
    scan = xr.DataArray(
        np.arange(108.0).reshape(6, 6, 3),
        dims=("angle", "eV", "hv"),
        coords={
            "angle": [0.0, 0.5, 1.0, 2.0, 3.0, 4.0],
            "eV": np.arange(6.0),
            "hv": [20.0, 21.0, 22.0],
        },
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        plot = parent.slicer_area.main_image
        plot.add_roi()
        (roi,) = plot._roi_list
        # Display indices 1.5 and 4 map to angles 0.75 and 3 on this grid.
        roi.setPoints([(0.5, 0.5), (3.0, 0.5), (3.0, 4.5)], closed=True)
        roi.setPos(1.0, 0.0)
        path = ROIPathDialog(roi)
        path._step_spin.setValue(0.25)
        path._dim_name_line.setText("distance")
        mask = ROIMaskDialog(roi)
        mask._drop_check.setChecked(True)
        for dialog in (path, mask):
            qtbot.addWidget(dialog)
            set_transform_launch_mode(dialog, "nest")
            dialog.accept()
        path_uid, mask_uid = parent._childtool_indices
        plot.remove_roi(roi)
        parent.slicer_area.replace_source_data(
            scan.rename(angle="other")
            if missing == "dimension"
            else scan.drop_vars("angle")
        )
        workspace = tmp_path / "roi.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        for uid in (path_uid, mask_uid):
            assert graph.is_stale(uid)
            before = graph.current_revision(uid), graph.revision_ids
            with pytest.raises(ValueError, match="angle"):
                graph.refresh(uid)
            assert graph.is_stale(uid)
            assert (graph.current_revision(uid), graph.revision_ids) == before

        inputs = {}

        def checkpoint(key, _reserved):
            inputs["scan"] = graph.data(key)
            return "scan"

        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)

        def check_results(source):
            vertices = np.array([[0.75, 0.5], [3.0, 0.5], [3.0, 4.5]])
            profile = erlab.analysis.interpolate.slice_along_path(
                source,
                vertices={"angle": [0.75, 3.0, 3.0, 0.75], "eV": [0.5, 0.5, 4.5, 0.5]},
                step_size=0.25,
                dim_name="distance",
            )
            masked = erlab.analysis.mask.mask_with_polygon(
                source, vertices, dims=("angle", "eV"), drop=True
            )
            for uid, name, expected in (
                (path_uid, "path_slice", profile),
                (mask_uid, "masked", masked),
            ):
                child = manager._child_node(uid)
                xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
                inputs.clear()
                code = copy_full_code_for_uid(monkeypatch, manager, uid)
                xr.testing.assert_identical(inputs["scan"], source)
                result = _exec_generated_code(code, inputs)
                xr.testing.assert_identical(result[name], expected)

        check_results(scan)
        updated = (
            (scan + 100.0)
            .assign_coords(angle=[0.0, 1.0, 1.5, 2.5, 3.5, 4.0], eV=scan.eV + 0.25)
            .transpose("hv", "eV", "angle")
        )
        manager._node_for_target(0).slicer_area.replace_source_data(updated)
        graph.refresh(path_uid)
        assert not graph.is_stale(path_uid)
        assert graph.is_stale(mask_uid)
        graph.refresh(mask_uid)
        assert not graph.is_stale(mask_uid)
        check_results(updated)


def test_manager_batch_selection_replace_qsel_remains_editable(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(3 * 4 * 2, dtype=float).reshape((3, 4, 2)),
        dims=("x", "y", "z"),
        coords={
            "x": [0.0, 1.0, 2.0],
            "y": np.arange(4, dtype=float),
            "z": np.arange(2, dtype=float),
        },
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        first = itool(data, manager=False, execute=False)
        second = itool(data + 100.0, manager=False, execute=False)
        assert isinstance(first, erlab.interactive.imagetool.ImageTool)
        assert isinstance(second, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(first, show=False)
        manager.add_imagetool(second, show=False)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        select_tools(manager, [0, 1])
        dialog = SelectionDialog(first.slicer_area, batch_manager=manager)
        row = dialog.rows[0]
        row.use_check.setChecked(True)
        row.value_start_spin.setValue(1.0)

        assert manager.apply_batch_transform_dialog(dialog, "replace")
        xarray.testing.assert_identical(
            first.slicer_area._data.rename(None),
            data.qsel(x=1.0).rename(None),
        )

        select_tools(manager, [0, 1])
        dialog = SelectionDialog(first.slicer_area, batch_manager=manager)
        row = dialog.rows[0]
        row.use_check.setChecked(True)
        row.kind_combo.setCurrentIndex(
            row.kind_combo.findData("range", QtCore.Qt.ItemDataRole.UserRole)
        )
        row.value_start_spin.setValue(1.0)
        row.value_stop_spin.setValue(3.0)

        assert manager.apply_batch_transform_dialog(dialog, "replace")
        xarray.testing.assert_identical(
            first.slicer_area._data.rename(None),
            data.qsel(x=1.0).qsel(y=slice(1.0, 3.0)).rename(None),
        )

        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info()
        # The graph also shows the saved input above the two selection steps.
        select_metadata_rows(manager, [-2])
        selected_row = manager._selected_derivation_row()
        assert selected_row is not None
        assert manager._provenance_edit_controller.can_edit_row(selected_row) == (
            True,
            "",
        )

        def _edit_qsel(dialog: QtWidgets.QDialog) -> None:
            _set_selection_point(dialog, dim="x", method="qsel", value=2.0)

        accept_dialog(manager._edit_selected_derivation_step, pre_call=_edit_qsel)

        assert first.slicer_area._data.sizes["z"] == data.sizes["z"]
        xarray.testing.assert_identical(
            first.slicer_area._data.rename(None),
            data.qsel(x=2.0).qsel(y=slice(1.0, 3.0)).rename(None),
        )

        manager._update_info()
        select_metadata_rows(manager, [-1])
        selected_row = manager._selected_derivation_row()
        assert selected_row is not None
        assert manager._provenance_edit_controller.can_edit_row(selected_row) == (
            True,
            "",
        )

        def _edit_qsel_range(dialog: QtWidgets.QDialog) -> None:
            _set_selection_range(
                dialog,
                dim="y",
                method="qsel",
                start=0.0,
                stop=2.0,
            )

        accept_dialog(
            manager._edit_selected_derivation_step,
            pre_call=_edit_qsel_range,
        )

        xarray.testing.assert_identical(
            first.slicer_area._data.rename(None),
            data.qsel(x=2.0).qsel(y=slice(0.0, 2.0)).rename(None),
        )


@pytest.mark.parametrize(
    ("output_id", "expected_name"),
    [
        ("meshtool.corrected_output", "corrected"),
        ("meshtool.mesh_output", "mesh"),
    ],
)
def test_manager_meshtool_output_child_qsel_copy_code_tracks_selected_output_id(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    output_id: str,
    expected_name: str,
) -> None:

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(test_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.set_provenance_spec(
            script(
                start_label="Start from mesh data",
                seed_code="derived = mesh_data",
                active_name="derived",
            )
        )
        parent_tool.slicer_area.open_in_meshtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 1,
            timeout=5000,
        )

        child_uid = manager._tool_graph.root_wrappers[0]._childtool_indices[0]
        child = typing.cast("typing.Any", manager.get_childtool(child_uid))
        child.order_spin.setValue(1)
        child.n_pad_spin.setValue(0)
        child.roi_hw_spin.setValue(1)
        child.feather_spin.setValue(0.0)
        child.p0_spin0.setValue(1)
        child.p0_spin1.setValue(3)
        child.p1_spin0.setValue(1)
        child.p1_spin1.setValue(1)
        child.update()
        assert child._corrected is not None
        assert child._mesh is not None

        if output_id == "meshtool.corrected_output":
            child._corr_itool()
        else:
            child._mesh_itool()

        child_node = manager._child_node(child_uid)
        qtbot.wait_until(lambda: len(child_node._childtool_indices) == 1, timeout=5000)

        output_uid = child_node._childtool_indices[0]
        output_data = fetch(output_uid)
        nested_tool = itool(
            output_data.qsel(alpha=1, alpha_width=1), manager=False, execute=False
        )
        nested_uid = manager.add_imagetool_child(
            nested_tool,
            output_uid,
            show=False,
            source_spec=selection(QSelOperation(kwargs={"alpha": 1, "alpha_width": 1})),
            source_auto_update=True,
        )

        copied = copy_full_code_for_uid(monkeypatch, manager, nested_uid)
        assert "corrected, mesh =" in copied
        assert "era.mesh.remove_mesh(" in copied
        assert not any(
            line == f"derived = {expected_name}" for line in copied.splitlines()
        )
        assert ")[0]" not in copied
        assert ")[1]" not in copied
        assert f"derived = {expected_name}.qsel(alpha=1, alpha_width=1)" in copied
        namespace = _exec_generated_code(
            copied,
            {"mesh_data": parent_tool.slicer_area.data.copy(deep=True)},
        )
        generated = namespace["derived"]
        assert isinstance(generated, xr.DataArray)
        xr.testing.assert_identical(
            generated,
            output_data.qsel(alpha=1, alpha_width=1),
        )


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_manager_fit2d_output_itools_use_distinct_output_ids(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    t = np.linspace(0.0, 4.0, 25)
    y = np.arange(3)
    fit_input = xr.DataArray(
        np.stack([((1.0 + 0.5 * index) * np.exp(-t / 2.0)) for index in y]),
        dims=("y", "t"),
        coords={"y": y, "t": t},
        name="decay2d",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        from erlab._provenance._operations import ArithmeticOperation

        itool(fit_input - 1, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        parent = manager._node_for_target(0)
        manager._operations.submit(
            ArithmeticOperation.from_scalar("+", 1),
            {"data": Follow(parent.uid, "source")},
            placement="replace",
            destination=parent.uid,
            output_name="derived",
        )

        def checkpoint(key, _reserved):
            xr.testing.assert_identical(
                manager._operations.graph.data(key), fit_input - 1
            )
            return "decay_data"

        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)

        model = erlab.analysis.fit.models.PolynomialModel(degree=1)
        child_uid, child = make_fit2d_child(manager, 0, model)
        monkeypatch.setattr(
            child,
            "_prompt_existing_output_imagetool",
            lambda: (_ for _ in ()).throw(AssertionError("prompt should not open")),
        )

        first_param_name, second_param_name = list(child._params.keys())[:2]
        child.y_index_spin.setValue(child.y_min_spin.value())
        child._run_fit_2d("up")
        qtbot.wait_until(lambda: not child._fit_2d_sequence_active(), timeout=10000)

        first_param_index = child.param_plot_combo.findText(first_param_name)
        second_param_index = child.param_plot_combo.findText(second_param_name)
        assert first_param_index >= 0
        assert second_param_index >= 0

        child.param_plot_combo.setCurrentIndex(first_param_index)
        assert child.param_plot_combo.currentText() == first_param_name
        first_values = child._param_plot_dataarray(first_param_name, stderr=False)
        child.param_plot_combo.setCurrentIndex(second_param_index)
        assert child.param_plot_combo.currentText() == second_param_name
        second_values = child._param_plot_dataarray(second_param_name, stderr=False)
        assert not second_values.identical(first_values)

        child.param_plot_combo.setCurrentIndex(first_param_index)
        child.param_plot._show_parameter_values()
        child_node = manager._child_node(child_uid)
        qtbot.wait_until(lambda: len(child_node._childtool_indices) == 1, timeout=5000)

        child.param_plot_combo.setCurrentIndex(second_param_index)
        assert child.param_plot_combo.currentText() == second_param_name
        child.param_plot._show_parameter_values()
        qtbot.wait_until(lambda: len(child_node._childtool_indices) == 2, timeout=5000)

        child.param_plot_combo.setCurrentIndex(first_param_index)
        assert child.param_plot_combo.currentText() == first_param_name
        child.param_plot._show_parameter_stderr()
        qtbot.wait_until(lambda: len(child_node._childtool_indices) == 3, timeout=5000)

        first_values_uid, second_values_uid, stderr_uid = child_node._childtool_indices
        first_values_node = manager._child_node(first_values_uid)
        second_values_node = manager._child_node(second_values_uid)
        stderr_node = manager._child_node(stderr_uid)
        assert manager.ntools == 1
        assert first_values_node.parent_uid == child_uid
        assert second_values_node.parent_uid == child_uid
        assert stderr_node.parent_uid == child_uid
        assert first_values_node.output_id == Fit2DTool._parameter_output_id(
            Fit2DTool.Output.PARAMETER_VALUES, first_param_name
        )
        assert second_values_node.output_id == Fit2DTool._parameter_output_id(
            Fit2DTool.Output.PARAMETER_VALUES, second_param_name
        )
        assert stderr_node.output_id == Fit2DTool._parameter_output_id(
            Fit2DTool.Output.PARAMETER_STDERR, first_param_name
        )
        assert first_values_node.source_spec is None
        assert first_values_node.provenance_spec is not None
        assert second_values_node.source_spec is None
        assert second_values_node.provenance_spec is not None
        assert stderr_node.source_spec is None
        assert stderr_node.provenance_spec is not None
        xr.testing.assert_identical(fetch(first_values_uid), first_values)
        xr.testing.assert_identical(fetch(second_values_uid), second_values)
        xr.testing.assert_identical(
            fetch(stderr_uid),
            child._param_plot_dataarray(first_param_name, stderr=True),
        )
        child.param_plot_combo.setCurrentIndex(second_param_index)
        assert manager._operations.update(first_values_uid)
        xr.testing.assert_identical(fetch(first_values_uid), first_values)
        assert not fetch(first_values_uid).identical(second_values)

        values_code = copy_full_code_for_uid(monkeypatch, manager, first_values_uid)
        second_values_code = copy_full_code_for_uid(
            monkeypatch, manager, second_values_uid
        )
        stderr_code = copy_full_code_for_uid(monkeypatch, manager, stderr_uid)

        def includes_parent_offset(code: str) -> bool:
            return any(
                isinstance(node, ast.BinOp)
                and isinstance(node.left, ast.Name)
                and node.left.id == "decay_data"
                and isinstance(node.op, ast.Add)
                and isinstance(node.right, ast.Constant)
                and node.right.value == 1
                for node in ast.walk(ast.parse(code))
            )

        assert includes_parent_offset(values_code)
        assert includes_parent_offset(second_values_code)
        assert includes_parent_offset(stderr_code)

        for code, uid in (
            (values_code, first_values_uid),
            (second_values_code, second_values_uid),
            (stderr_code, stderr_uid),
        ):
            namespace = _exec_generated_code(code, {"decay_data": fit_input - 1})
            generated = namespace[manager._operations.output_name(uid)]
            xr.testing.assert_allclose(generated, fetch(uid))


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_manager_fit2d_parameter_outputs_survive_range_and_model_changes(
    qtbot, manager_context
) -> None:
    model = erlab.analysis.fit.models.PolynomialModel(degree=1)
    t = np.linspace(0.0, 4.0, 25)
    data = xr.DataArray(
        np.stack([1.0 + (index + 1.0) * t for index in range(3)]),
        dims=("y", "t"),
        coords={"y": np.arange(3), "t": t},
    )
    with manager_context() as manager:
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1)
        child_uid, child = make_fit2d_child(manager, 0, model)
        child._set_current_index(0)
        assert child._run_fit()
        qtbot.wait_until(lambda: not child._fit_running(), timeout=10000)
        child.param_plot_combo.setCurrentText("c1")
        child.param_plot._show_parameter_values()
        child.param_plot._show_parameter_stderr()
        child_node = manager._child_node(child_uid)
        qtbot.wait_until(lambda: len(child_node._childtool_indices) == 2)
        values_uid, errors_uid = child_node._childtool_indices
        values_node = manager._child_node(values_uid)
        errors_node = manager._child_node(errors_uid)
        output_ids = (
            Fit2DTool._parameter_output_id(Fit2DTool.Output.PARAMETER_VALUES, "c1"),
            Fit2DTool._parameter_output_id(Fit2DTool.Output.PARAMETER_STDERR, "c1"),
        )
        assert (values_node.output_id, errors_node.output_id) == output_ids

        child.param_plot_combo.setCurrentText("c0")
        child.y_min_spin.setValue(1)
        for node in (values_node, errors_node):
            assert manager._operations.update(node.uid)
            assert node.source_state == "fresh"
        np.testing.assert_array_equal(fetch(values_uid).y, [1, 2])
        # The only completed row is outside the selection.
        assert np.isnan(fetch(values_uid)).all()
        assert np.isnan(fetch(errors_uid)).all()
        graph = manager._operations.graph

        def refit(degree):
            before = graph.current_revision(child_uid)
            child.poly_degree_spin.setValue(degree)
            assert graph.current_revision(child_uid) == before
            child._set_current_index(1)
            child._run_fit_2d("up")
            qtbot.wait_until(lambda: not child._fit_2d_sequence_active(), timeout=10000)
            assert graph.current_revision(child_uid) != before

        refit(0)
        for node in (values_node, errors_node):
            with pytest.raises(ValueError, match="no parameter"):
                graph.refresh(node.uid)
            assert graph.is_stale(node.uid)
        refit(2)
        for node in (values_node, errors_node):
            assert manager._operations.update(node.uid)
            assert node.source_state == "fresh"
        np.testing.assert_array_equal(fetch(values_uid).y, [1, 2])
        np.testing.assert_allclose(fetch(values_uid), [2.0, 3.0])
        xr.testing.assert_allclose(
            fetch(errors_uid), child._param_plot_dataarray("c1", stderr=True)
        )
        assert tuple(child_node._childtool_indices) == (values_uid, errors_uid)
        assert (values_node.output_id, errors_node.output_id) == output_ids
        assert manager.ntools == 1


def test_manager_fit2d_auto_follows_partial_results(qtbot, manager_context) -> None:
    x = np.linspace(-1.0, 1.0, 21)
    scan = xr.DataArray(
        [1.0 + x + 0.01 * x**2, 2.0 - x + 0.01 * x**2, x**2 + x],
        dims=("y", "x"),
        coords={"x": x, "y": [1, 2, 3]},
    )
    scan.y.attrs["units"] = "deg"
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        fit = erlab.interactive.ftool(
            scan,
            model=erlab.analysis.fit.models.PolynomialModel(degree=1),
            execute=False,
        )
        fit.set_script_inputs((ScriptInput(name="data"),), primary_input="data")
        uid = manager.add_childtool(fit, script_inputs={"data": 0}, show=False)
        graph = manager._operations.graph

        def fit_row(index):
            fit._set_current_index(index)
            assert fit._run_fit()
            qtbot.wait_until(lambda: not fit._fit_running(), timeout=10000)
            manager._flush_idle_work(force=True)

        fit_row(0)
        fit.param_plot_combo.setCurrentText("c1")
        fit.param_plot._show_parameter_values()
        (output,) = manager._child_node(uid)._childtool_indices
        assert graph.has_recipe(output)
        assert graph.has_recorded_derivation(uid)
        partial = graph.tool_application(uid).operation
        assert [row.index for row in partial.rows] == [0]
        xr.testing.assert_identical(
            partial.apply(scan), graph.data(graph.current_revision(uid))
        )
        assert graph.revision(graph.current_revision(uid)).checkpointed
        initial = fetch(output)
        np.testing.assert_allclose(initial, [1.0, np.nan, np.nan])
        assert initial.y.attrs["units"] == "deg"
        graph.set_auto(output, enabled=True)
        fit_row(1)
        qtbot.wait_until(lambda: not graph.is_stale(output))
        np.testing.assert_allclose(fetch(output), [1.0, -1.0, np.nan])
        fit_row(2)
        qtbot.wait_until(lambda: not graph.is_stale(output))
        assert graph.has_recorded_derivation(uid)
        xr.testing.assert_identical(fetch(output), fit._param_plot_dataarray("c1"))


def test_manager_file_backed_fit2d_parameter_full_code_is_self_contained(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    t = np.linspace(0.0, 4.0, 25)
    y = np.arange(3)
    fit_input = xr.DataArray(
        np.stack([((1.0 + 0.5 * index) * np.exp(-t / 2.0)) for index in y]),
        dims=("y", "t"),
        coords={"y": y, "t": t},
        name="decay2d",
    )
    source_path = tmp_path / "decay.h5"
    workspace_path = tmp_path / "fit.itws"
    fit_input.to_netcdf(source_path, engine="h5netcdf")

    @contextlib.contextmanager
    def without_refitting():
        def unexpected_fit(*args, **kwargs):
            pytest.fail("Publishing a Fit2D result must not repeat the fit")

        with monkeypatch.context() as patch:
            patch.setattr(type(fit_input.xlm.modelfit), "__call__", unexpected_fit)
            yield

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        open_netcdf_scans(qtbot, manager, [source_path])

        model = erlab.analysis.fit.models.PolynomialModel(degree=1)
        child_uid, child = make_fit2d_child(manager, 0, model)
        child.timeout_spin.setValue(30.0)
        child.nfev_spin.setValue(0)

        def fit_rows():
            child.y_index_spin.setValue(child.y_min_spin.value())
            child._run_fit_2d("up")
            qtbot.wait_until(lambda: not child._fit_2d_sequence_active(), timeout=10000)
            manager._flush_idle_work(force=True)
            return child._param_plot_dataarrays("c1")

        original = fit_rows()
        child.param_plot_combo.setCurrentText("c1")
        with without_refitting():
            child.param_plot._show_parameter_values()
            child.param_plot._show_parameter_stderr()
            child_node = manager._child_node(child_uid)
            qtbot.wait_until(lambda: len(child_node._childtool_indices) == 2)
            output_uids = tuple(child_node._childtool_indices)
            child.param_plot_combo.setCurrentText("c0")
            manager._flush_idle_work(force=True)
            for uid, expected in zip(output_uids, original, strict=True):
                assert manager._operations.graph.has_recorded_derivation(uid)
                assert not manager._operations.graph.is_stale(uid)
                xr.testing.assert_identical(fetch(uid), expected)

        child.set_model(erlab.analysis.fit.models.PolynomialModel(degree=2))
        updated = fit_rows()
        for before, after in zip(original, updated, strict=True):
            assert np.isfinite(before).all()
            assert np.isfinite(after).all()
            assert not np.allclose(before, after)
        with without_refitting():
            snapshot = child.figure_parameter_source_snapshot()
            controller = manager._workspace_controller
            controller.saving._save_workspace_document(workspace_path)
            assert controller.loading._load_workspace_file(
                workspace_path,
                replace=True,
                associate=True,
                mark_dirty=False,
                select=False,
            )

        clipboard = []
        monkeypatch.setattr(
            erlab.interactive.utils, "copy_to_clipboard", clipboard.append
        )
        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("The Fit2D input must come from the saved file"),
        )

        def check_output(uid, key, expected):
            with without_refitting():
                xr.testing.assert_identical(fetch(uid), expected)
                manager._set_metadata_node(manager._child_node(uid))
                manager._metadata_copy_full_action.trigger()
            copied = clipboard.pop()
            assert any(
                isinstance(node, ast.Constant) and node.value == str(source_path)
                for node in ast.walk(ast.parse(copied))
            )
            namespace = _exec_generated_code(copied, {})
            xr.testing.assert_identical(namespace[key], expected)

        graph = manager._operations.graph
        for uid, key, before, after in zip(
            output_uids,
            ("parameter_values", "parameter_stderr"),
            original,
            updated,
            strict=True,
        ):
            check_output(uid, key, before)
            assert graph.has_recorded_derivation(uid)
            assert graph.is_stale(uid)
            with without_refitting():
                selection = graph.revision(graph.current_revision(uid)).producer
                old_table = graph.data(selection.operands[0][1])
                xr.testing.assert_identical(
                    selection.operation.apply(old_table), before
                )
                graph.refresh(uid)
            assert not graph.is_stale(uid)
            check_output(uid, key, after)

        # A promoted output can keep following the last accepted table
        # after the fit editor closes.
        promoted = manager.promote_child_imagetool(output_uids[0])
        manager._remove_childtool(child_uid)
        with without_refitting():
            graph.refresh(output_uids[0])
            xr.testing.assert_identical(fetch(promoted), updated[0])

    # The figure source must also carry the file input outside the Manager.
    spec = parse_tool_provenance_spec(snapshot.provenance_spec)
    assert spec is not None
    namespace = {}
    exec(spec.display_code(), namespace)  # noqa: S102
    xr.testing.assert_allclose(
        erlab.analysis.fit.parameter_dataset(namespace[spec.active_name]),
        snapshot.native_dataset,
    )


# The 3.30 contributor guide passes the array to the launcher. This
# extension supplies a Python expression and has no native calculation.
class _CallbackOutputTool(_ManagedUnaryTool):
    IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
        "out": erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_output",
            provenance=erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from parent",
                label="Use output",
                expression_method="_expression",
                assign="result",
            ),
        )
    }

    def _expression(self, *, primary_input, data):
        return f"{primary_input} + 10"

    def _output(self):
        return self.tool_data + 10.0

    def open_output(self):
        return self._launch_output_imagetool(self._output(), output_id="out")


def test_manager_output_refresh_updates_stale_parent_source(
    qtbot, manager_context, monkeypatch
) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)),
        dims=["x", "y"],
        coords={"x": np.arange(3), "y": np.arange(4)},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        child = _CallbackOutputTool(data)
        child_uid = manager.add_childtool(
            child,
            script_inputs={"data": 0},
            show=False,
        )

        initial_output = child._output()
        output_tool = child.open_output()
        output_uid = manager._node_uid_from_window(output_tool)
        assert output_uid is not None
        monkeypatch.setattr(
            child, "_prompt_existing_output_imagetool", lambda: "update"
        )
        assert child.open_output() is output_tool

        child_node = manager._child_node(child_uid)
        output_node = manager._child_node(output_uid)
        updated = data * 2.0

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        qtbot.wait_until(lambda: child_node.source_state == "stale", timeout=5000)
        qtbot.wait_until(lambda: output_node.source_state == "stale", timeout=5000)
        xr.testing.assert_identical(fetch(output_uid), initial_output)
        output_tool.slicer_area.transpose_main_image()
        assert output_node.source_state == "stale"

        def check_output(expected):
            xr.testing.assert_identical(fetch(output_uid), expected)
            xr.testing.assert_identical(output_tool.slicer_area.data, expected.T)

        check_output(initial_output)

        assert (
            manager._lineage_controller._refresh_source_chain_to_uid(output_uid) is True
        )
        assert child.update_calls == 1
        assert child.source_state == "fresh"
        assert output_node.source_state == "fresh"
        check_output(updated + 10.0)
        assert child.open_output() is output_tool
        check_output(updated + 10.0)

        def change_editor():
            child._notify_data_changed()
            return "update"

        errors = []
        monkeypatch.setattr(child, "_show_output_error", errors.append)
        monkeypatch.setattr(child, "_prompt_existing_output_imagetool", change_editor)
        assert child.open_output() is None
        assert len(errors) == 1
        assert output_node.source_state == "stale"
        check_output(updated + 10.0)

        def edit_during_prompt():
            manager._operations.submit(
                TransposeOperation(),
                {"data": Follow(manager._node_for_target(0).uid)},
                placement="replace",
                destination=output_uid,
                output_name="transposed",
            )
            return "update"

        errors.clear()
        monkeypatch.setattr(
            child, "_prompt_existing_output_imagetool", edit_during_prompt
        )
        assert child.open_output() is None
        assert len(errors) == 1
        assert manager._operations.graph.has_recipe(output_uid)
        xr.testing.assert_identical(fetch(output_uid), updated.T)


def test_manager_fit2d_unbound_output_itool_creates_independent_top_level_windows(
    qtbot,
    monkeypatch,
    exp_decay_model,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(test_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        child_uid, child = make_fit2d_child(manager, 0, exp_decay_model)
        initial = xr.DataArray(
            np.arange(4.0), dims=("x",), coords={"x": np.arange(4)}, name="initial"
        )
        updated = xr.DataArray(
            np.arange(4.0) + 10,
            dims=("x",),
            coords={"x": np.arange(4)},
            name="updated",
        )

        child._show_dataarray_in_itool(initial)
        child_node = manager._child_node(child_uid)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert child_node._childtool_indices == []
        first_output_node = manager._tool_graph.root_wrappers[1]
        assert first_output_node.parent_uid is None
        assert first_output_node.output_id is None
        assert first_output_node.source_spec is None
        assert first_output_node.provenance_spec is None
        assert not first_output_node.reloadable
        xr.testing.assert_identical(fetch(1), initial)
        monkeypatch.setattr(
            child,
            "_prompt_existing_output_imagetool",
            lambda: pytest.fail("unbound fit2d opens should not prompt"),
        )

        child._show_dataarray_in_itool(updated)

        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        assert child_node._childtool_indices == []
        second_output_node = manager._tool_graph.root_wrappers[2]
        assert second_output_node.parent_uid is None
        assert second_output_node.output_id is None
        assert second_output_node.source_spec is None
        assert second_output_node.provenance_spec is None
        assert not second_output_node.reloadable
        xr.testing.assert_identical(fetch(2), updated)


def test_manager_open_in_new_window_nests_image_tool_children(
    qtbot,
    monkeypatch,
    accept_dialog,
    tmp_path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        file_dir = tmp_path / ("very_long_directory_name_" * 4)
        file_dir.mkdir(parents=True)
        file_path = file_dir / "scan_with_a_long_name.h5"
        test_data.to_netcdf(file_path, engine="h5netcdf")

        # Copy Full Code needs the version read by the Manager, including
        # when a second tool consumes this plot.
        open_netcdf_scans(qtbot, manager, [file_path])

        parent = manager._tool_graph.root_wrappers[0]
        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info()
        root_index = manager.tree_view._model._row_index(0)
        assert root_index.data(_NODE_UID_ROLE) == parent.uid
        details = metadata_detail_map(manager)
        assert details["Kind"] == "ImageTool"
        assert details["File"] == str(file_path)
        assert "Chunks" not in details
        assert "Added" in details
        assert metadata_derivation_texts(manager) == [
            "Load data from file 'scan_with_a_long_name.h5'"
        ]
        assert manager._build_metadata_derivation_menu() is not None

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        file_label = manager._metadata_detail_labels["File"]
        assert file_label.toolTip() == str(file_path)
        file_label.setFixedWidth(84)
        qtbot.wait(10)
        assert getattr(file_label, "full_text", file_label.text()) == str(file_path)
        assert file_label.text() == str(file_path)
        assert metadata_detail_map(manager)["File"] == str(file_path)
        details_button = manager.metadata_details_widget.findChild(
            QtWidgets.QToolButton,
            "manager_metadata_file_details_button",
        )
        assert details_button is not None

        def _inspect_source_dialog(dialog: QtWidgets.QDialog) -> None:
            assert not dialog.findChildren(QtWidgets.QLineEdit)
            assert not dialog.findChildren(QtWidgets.QPlainTextEdit)
            assert (
                dialog.findChild(
                    QtWidgets.QLabel, "manager_load_source_path_value_label"
                ).text()  # type: ignore[union-attr]
                == str(file_path)
            )
            assert (
                dialog.findChild(
                    QtWidgets.QLabel, "manager_load_source_loader_value_label"
                ).text()  # type: ignore[union-attr]
            ).endswith("xarray.load_dataarray")
            assert (
                dialog.findChild(
                    QtWidgets.QLabel, "manager_load_source_arguments_value_label"
                ).text()  # type: ignore[union-attr]
                == 'engine="h5netcdf"'
            )
            dialog.copy_code_button.click()  # type: ignore[attr-defined]

        accept_dialog(
            lambda: qtbot.mouseClick(
                details_button,
                QtCore.Qt.MouseButton.LeftButton,
            ),
            pre_call=_inspect_source_dialog,
        )
        assert copied
        load_namespace = _exec_generated_code(copied[-1], {})
        xr.testing.assert_identical(
            load_namespace["data"],
            xr.load_dataarray(file_path, engine="h5netcdf"),
        )

        manager.get_imagetool(0).slicer_area.images[0].open_in_new_window()
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)

        child_uid = parent._childtool_indices[0]
        child_node = manager._child_node(child_uid)
        child_tool = manager.get_imagetool(child_uid)

        assert child_node.is_imagetool
        assert child_node.parent_uid == parent.uid
        assert not child_node.has_source_binding
        assert manager._operations.graph.followed_entries(child_uid) == {parent.uid}
        xr.testing.assert_identical(fetch(child_uid), child_tool.slicer_area._data)

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)
        child_index = manager.tree_view._model._row_index(child_uid)
        assert child_index.data(_NODE_UID_ROLE) == child_uid
        child_details = metadata_detail_map(manager)
        assert child_details["Kind"] == "ImageTool"
        assert "Added" in child_details
        assert child_details["File"] == str(file_path)
        assert "Chunks" not in child_details
        assert metadata_derivation_texts(manager)

        child_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(lambda: len(child_node._childtool_indices) == 1, timeout=5000)

        nested_uid = child_node._childtool_indices[0]
        nested_tool = manager.get_childtool(nested_uid)
        assert isinstance(nested_tool, DerivativeTool)

        manager.tree_view.clearSelection()
        select_child_tool(manager, nested_uid)
        manager._update_info(uid=nested_uid)
        nested_details = metadata_detail_map(manager)
        assert nested_details["Kind"] == nested_tool.tool_name
        assert "Added" in nested_details
        assert metadata_derivation_texts(manager)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("file-backed replay should not prompt"),
        )
        copied.clear()
        trigger_menu_action(menu, manager._metadata_copy_full_action)
        assert copied
        namespace = _exec_generated_code(copied[-1], {})
        result = namespace["result"]
        assert isinstance(result, xr.DataArray)
        xr.testing.assert_identical(result, nested_tool.result)


def test_manager_promote_action_enablement_and_menus(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(test_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent = manager._tool_graph.root_wrappers[0]
        manager.get_imagetool(0).slicer_area.images[0].open_in_new_window()
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)

        child_uid = parent._childtool_indices[0]
        child_tool = manager.get_imagetool(child_uid)
        child_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._child_node(child_uid)._childtool_indices) == 1,
            timeout=5000,
        )
        nested_uid = manager._child_node(child_uid)._childtool_indices[0]

        menus = menu_map_by_object_name(manager.menu_bar)
        assert manager.promote_action in menus["manager_edit_menu"].actions()
        assert manager.promote_action in manager.tree_view._menu.actions()

        manager.tree_view.clearSelection()
        manager._update_actions()
        assert not manager.promote_action.isEnabled()

        select_tools(manager, [0])
        manager._update_actions()
        assert not manager.promote_action.isEnabled()

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_actions()
        assert manager.promote_action.isEnabled()

        select_tools(manager, [0])
        manager._update_actions()
        assert not manager.promote_action.isEnabled()

        manager.tree_view.clearSelection()
        select_child_tool(manager, nested_uid)
        manager._update_actions()
        assert not manager.promote_action.isEnabled()

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_actions()
        assert manager.promote_action.isEnabled()


def test_manager_rename_action_enablement_for_child_selection(
    qtbot,
    accept_dialog,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(test_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent = manager._tool_graph.root_wrappers[0]
        manager.get_imagetool(0).slicer_area.images[0].open_in_new_window()
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)

        child_uid = parent._childtool_indices[0]
        child_tool = manager.get_imagetool(child_uid)
        child_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._child_node(child_uid)._childtool_indices) == 1,
            timeout=5000,
        )
        nested_uid = manager._child_node(child_uid)._childtool_indices[0]
        child_tool.slicer_area.images[0].open_in_new_window()
        qtbot.wait_until(
            lambda: len(manager._child_node(child_uid)._childtool_indices) == 2,
            timeout=5000,
        )
        nested_image_uid = next(
            uid
            for uid in manager._child_node(child_uid)._childtool_indices
            if manager._is_imagetool_target(uid)
        )

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_actions()
        assert manager.rename_action.isEnabled()

        select_tools(manager, [0])
        manager._update_actions()
        assert manager.rename_action.isEnabled()

        root_uid = parent.uid

        def _rename_mixed_targets(dialog: _RenameDialog) -> None:
            assert set(dialog._new_name_lines) == {root_uid, child_uid}
            dialog._new_name_lines[root_uid].setText("renamed_root")
            dialog._new_name_lines[child_uid].setText("renamed_child")

        accept_dialog(
            manager.rename_action.trigger,
            pre_call=_rename_mixed_targets,
        )
        assert parent.name == "renamed_root"
        assert manager._child_node(child_uid).name == "renamed_child"

        manager.tree_view.clearSelection()
        select_child_tool(manager, nested_uid)
        manager._update_actions()
        assert manager.rename_action.isEnabled()

        manager.rename_action.trigger()
        qtbot.wait_until(
            lambda: (
                manager.tree_view.state()
                == QtWidgets.QAbstractItemView.State.EditingState
            ),
            timeout=5000,
        )
        delegate = manager.tree_view.itemDelegate()
        assert isinstance(delegate, _ImageToolWrapperItemDelegate)
        assert isinstance(delegate._current_editor, QtWidgets.QLineEdit)
        delegate._current_editor.setText("renamed_child_tool")
        qtbot.keyClick(delegate._current_editor, QtCore.Qt.Key.Key_Return)
        qtbot.wait_until(
            lambda: (
                manager.get_childtool(nested_uid)._tool_display_name
                == "renamed_child_tool"
            ),
            timeout=5000,
        )

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        select_child_tool(manager, nested_uid)
        manager._update_actions()
        assert not manager.rename_action.isEnabled()

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        select_child_tool(manager, nested_image_uid)
        manager._update_actions()
        assert manager.rename_action.isEnabled()

        child_name = manager._child_node(child_uid).name
        nested_image_name = manager._child_node(nested_image_uid).name

        def _prepare_cancelled_rename(dialog: _RenameDialog) -> None:
            assert set(dialog._new_name_lines) == {child_uid, nested_image_uid}
            dialog._new_name_lines[child_uid].setText("cancelled_child")
            dialog._new_name_lines[nested_image_uid].setText("cancelled_nested")

        accept_dialog(
            manager.rename_action.trigger,
            pre_call=_prepare_cancelled_rename,
            accept_call=lambda dialog: dialog.reject(),
        )
        assert manager._child_node(child_uid).name == child_name
        assert manager._child_node(nested_image_uid).name == nested_image_name

        def _rename_nested_targets(dialog: _RenameDialog) -> None:
            dialog._new_name_lines[child_uid].setText("renamed_child_again")
            dialog._new_name_lines[nested_image_uid].setText("renamed_nested")

        accept_dialog(
            manager.rename_action.trigger,
            pre_call=_rename_nested_targets,
        )
        assert manager._child_node(child_uid).name == "renamed_child_again"
        assert manager._child_node(nested_image_uid).name == "renamed_nested"


def test_manager_batch_rename_tracks_uids_across_root_reindex(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        itool([test_data, test_data.copy(deep=True)], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        first = manager._tool_graph.root_wrappers[0]
        second = manager._tool_graph.root_wrappers[1]
        dialog = _RenameDialog(manager)
        qtbot.addWidget(dialog)
        dialog.set_names([first.uid, second.uid], [first.name, second.name])
        dialog._new_name_lines[first.uid].setText("removed")
        dialog._new_name_lines[second.uid].setText("surviving")

        manager.remove_imagetool(0)
        manager.reindex()
        dialog.accept()

        assert manager._tool_graph.root_wrappers[0].uid == second.uid
        assert manager._tool_graph.root_wrappers[0].name == "surviving"


def test_manager_promote_selected_cancel_keeps_nested_imagetool(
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

        itool(test_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent = manager._tool_graph.root_wrappers[0]
        manager.get_imagetool(0).slicer_area.images[0].open_in_new_window()
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)

        child_uid = parent._childtool_indices[0]
        select_child_tool(manager, child_uid)

        captured: dict[str, str] = {}

        def _cancel_prompt(
            dialog: QtWidgets.QMessageBox,
        ) -> QtWidgets.QMessageBox.StandardButton:
            captured["text"] = dialog.text()
            captured["info"] = dialog.informativeText()
            return QtWidgets.QMessageBox.StandardButton.Cancel

        monkeypatch.setattr(QtWidgets.QMessageBox, "exec", _cancel_prompt)

        manager.promote_action.trigger()

        assert captured["text"] == "Promote selected ImageTool to a top-level window?"
        assert "keep its inputs" in captured["info"]
        assert manager._operations.graph.followed_entries(child_uid) == {parent.uid}
        assert manager.ntools == 1
        assert parent._childtool_indices == [child_uid]
        assert manager._child_node(child_uid).parent_uid == parent.uid


def test_manager_promote_child_imagetool_rehomes_subtree_and_keeps_recipe(
    qtbot,
    monkeypatch,
    accept_dialog,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(60).reshape((3, 4, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={"x": np.arange(3), "y": np.arange(4), "z": np.arange(5)},
        name="scan",
    )
    file_path = tmp_path / "scan.h5"
    data.to_netcdf(file_path, engine="h5netcdf")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(
            data,
            manager=True,
            file_path=file_path,
            load_func=(
                xr.load_dataarray,
                {"engine": "h5netcdf"},
                FileDataSelection(kind="dataarray"),
            ),
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)

        def _nest_average(dialog) -> None:
            dialog.dim_checks["x"].setChecked(True)
            set_transform_launch_mode(dialog, "nest")

        accept_dialog(parent_tool.mnb._aggregate, pre_call=_nest_average)

        parent = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)

        child_uid = parent._childtool_indices[0]
        child_node = manager._child_node(child_uid)
        child_tool = manager.get_imagetool(child_uid)
        child_node.name = "averaged child"
        assert (
            manager_widgets._strip_workspace_modified_placeholder(
                child_tool.windowTitle()
            )
            == "averaged child"
        )
        child_before = fetch(child_uid).copy(deep=True)
        graph = manager._operations.graph
        original = graph.entry(child_uid)
        assert child_node.parent_uid == parent.uid
        assert graph.followed_entries(child_uid) == {parent.uid}

        child_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(lambda: len(child_node._childtool_indices) == 1, timeout=5000)
        nested_uid = child_node._childtool_indices[0]
        nested_before = manager._child_node(nested_uid).current_source_data().copy()

        select_child_tool(manager, child_uid)
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "exec",
            lambda _: QtWidgets.QMessageBox.StandardButton.Yes,
        )

        # A shortcut modifier must not toggle the promoted row off.
        tree = manager.tree_view
        qtbot.keyPress(
            tree, QtCore.Qt.Key.Key_Control, QtCore.Qt.KeyboardModifier.ControlModifier
        )
        try:
            manager.promote_action.trigger()
        finally:
            qtbot.keyRelease(tree, QtCore.Qt.Key.Key_Control)

        assert manager.ntools == 2
        promoted_index = 1
        promoted = manager._tool_graph.root_wrappers[promoted_index]
        assert promoted.uid == child_uid
        assert child_uid not in parent._childtool_indices
        assert promoted.parent_uid is None
        entry = graph.entry(child_uid)
        assert entry.revision_id == original.revision_id
        assert entry.recipe == original.recipe
        assert not entry.auto
        assert promoted.source_spec is None
        assert promoted.provenance_spec is not None
        assert promoted._childtool_indices == [nested_uid]
        assert manager._child_node(nested_uid).parent_uid == child_uid
        assert tree.currentIndex() == tree._model._row_index(promoted_index)
        assert tree.selected_imagetool_indices == [promoted_index]
        assert tree.selected_childtool_uids == []
        assert manager._root_wrapper_for_uid(nested_uid).index == promoted_index
        assert (
            manager.get_imagetool(promoted_index).windowTitle()
            == f"{promoted_index}: averaged child (scan)"
        )
        xr.testing.assert_identical(fetch(child_uid), child_before)
        assert graph.live_sources(nested_uid) == (child_uid,)
        xr.testing.assert_identical(
            manager._child_node(nested_uid).current_source_data(),
            nested_before,
        )

        manager._update_info()
        derivation = metadata_derivation_texts(manager)
        assert any("Aggregate" in line for line in derivation)

        updated = data.copy(deep=True)
        updated.data = np.asarray(updated.data) + 10
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        qtbot.wait_until(lambda: promoted.source_state == "stale")
        xr.testing.assert_identical(fetch(child_uid), child_before)
        assert manager._operations.update(child_uid)
        assert promoted.source_state == "fresh"
        xr.testing.assert_identical(
            fetch(child_uid), updated.qsel.mean("x").rename("averaged child")
        )


@pytest.mark.parametrize("replace_parent", [False, True])
@pytest.mark.parametrize(
    ("observed", "supplied"), [(False, False), (True, False), (False, True)]
)
def test_manager_promote_live_child_retains_replay_source(
    replace_parent,
    observed,
    supplied,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = xr.DataArray(np.arange(6.0), dims=("x",), name="source")
    source_spec = full_data(
        AssignAttrsOperation(attrs={"order": "first"}),
        AssignAttrsOperation(attrs={"order": "second"}),
    )

    with manager_context() as manager:
        parent_tool = itool(source, manager=False, execute=False)
        assert isinstance(parent_tool, erlab.interactive.imagetool.ImageTool)
        parent_index = manager.add_imagetool(parent_tool, show=False)
        parent = manager._node_for_target(parent_index)
        if observed:
            manager._operations.observe(parent)
        expected_source = parent.current_public_data().copy(deep=True)

        child_tool = itool(source_spec.apply(source), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            parent_index,
            show=False,
            source_spec=source_spec,
            provenance_spec=source_spec if supplied else None,
        )

        if replace_parent:
            manager._data_replace([source + 100], [parent_index])
            assert manager._operations.graph.is_stale(child_uid)
        promoted_index = manager.promote_child_imagetool(child_uid)
        promoted = manager._tool_graph.root_wrappers[promoted_index]
        assert promoted.replay_source_data is None
        assert promoted.provenance_spec is not None
        captured = promoted.provenance_spec.replay_inputs[0]
        assert captured.revision_id is not None
        assert not captured.follow_source
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(captured.revision_id),
            expected_source,
        )

        select_tools(manager, [promoted_index])
        manager._update_info(uid=promoted.uid)
        assert manager._provenance_edit_controller.can_reorder_steps()[0]


def test_stale_selection_without_a_recorded_input_can_only_update(manager_context):
    """A released selection can lack the frame that produced its displayed values."""
    original = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    incoming = original + 100
    spec = full_data(AssignAttrsOperation(attrs={"sample": "old"}))
    with manager_context() as manager:
        manager.add_imagetool(itool(incoming, manager=False, execute=False), show=False)
        uid = manager.add_imagetool_child(
            itool(spec.apply(original), manager=False, execute=False),
            0,
            show=False,
            source_spec=spec,
            provenance_spec=spec,
            source_state="stale",
        )
        graph = manager._operations.graph
        node = manager._node_for_target(uid)
        controller = manager._provenance_edit_controller
        assert controller._program_problem(node, spec, "display")
        with pytest.raises(RuntimeError, match="Live provenance"):
            graph.replay_edit(uid, "display", spec)
        xr.testing.assert_identical(node.current_source_data(), spec.apply(original))
        assert manager._operations.update(uid)
        xr.testing.assert_identical(node.current_source_data(), spec.apply(incoming))


def test_manager_replace_current_sets_provenance_on_provenance_free_root(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(60).reshape((3, 4, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={"x": np.arange(3), "y": np.arange(4), "z": np.arange(5)},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        root = manager._tool_graph.root_wrappers[0]
        root_tool = manager.get_imagetool(0)
        assert root.provenance_spec is None

        def _replace_average(dialog) -> None:
            dialog.dim_checks["x"].setChecked(True)
            set_transform_launch_mode(dialog, "replace")

        accept_dialog(root_tool.mnb._aggregate, pre_call=_replace_average)

        assert root.source_spec is None
        assert root.provenance_spec is not None
        derivation_code = root.provenance_spec.display_code()
        assert derivation_code.count("aggregated =") == 1
        namespace = _exec_generated_code(
            derivation_code,
            {"data": data.copy(deep=True)},
        )
        expected = data.qsel.mean("x")
        xr.testing.assert_identical(namespace["aggregated"], expected)
        xr.testing.assert_identical(fetch(0), expected)

        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info()
        derivation = metadata_derivation_texts(manager)
        assert derivation[-1] == "Aggregate"
        assert not manager.metadata_provenance_page.sources.isHidden()


@pytest.mark.parametrize("auto", [False, True])
def test_manager_aggregate_child_refreshes_from_parent(
    qtbot,
    accept_dialog,
    auto: bool,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(60).reshape((3, 4, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={"x": np.arange(3), "y": np.arange(4), "z": np.arange(5)},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)

        def _nest_sum(dialog) -> None:
            dialog.dim_checks["x"].setChecked(True)
            dialog.reducer_combo.setCurrentText("Sum")
            set_transform_launch_mode(dialog, "nest")

        accept_dialog(parent_tool.mnb._aggregate, pre_call=_nest_sum)

        parent = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)
        child_uid = parent._childtool_indices[0]
        child_node = manager._child_node(child_uid)

        graph = manager._operations.graph
        child_node._set_source_auto_update(auto)
        entry = graph.entry(child_uid)
        assert entry.auto == auto
        assert child_node.parent_uid == parent.uid
        assert entry.recipe.inputs == (("data", Follow(parent.uid, "displayed")),)
        assert entry.recipe.operation == QSelAggregationOperation(
            dims=("x",), func="sum"
        )
        expected = data.qsel.sum("x")
        xr.testing.assert_identical(fetch(child_uid), expected)

        updated = data + 10
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        if not auto:
            qtbot.wait_until(lambda: child_node.source_state == "stale")
            assert graph.current_revision(child_uid) == entry.revision_id
            xr.testing.assert_identical(fetch(child_uid), expected)
            assert manager._operations.update(child_uid)
        qtbot.wait_until(lambda: graph.current_revision(child_uid) != entry.revision_id)
        assert child_node.source_state == "fresh"
        assert not graph.is_stale(child_uid)
        xr.testing.assert_identical(fetch(child_uid), updated.qsel.sum("x"))


def test_manager_replace_transform_on_filtered_source_child_keeps_live_source(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((3, 4)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(3, dtype=float), "y": np.arange(4, dtype=float)},
        name="scan",
    )
    operation = GaussianFilterOperation(sigma={"x": 1.0})

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        child_tool = itool(data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        child_node = manager._child_node(child_uid)
        child_tool.slicer_area.apply_filter_operation(operation, emit_edited=True)

        def _replace_average(dialog) -> None:
            dialog.dim_checks["x"].setChecked(True)
            set_transform_launch_mode(dialog, "replace")

        accept_dialog(child_tool.mnb._aggregate, pre_call=_replace_average)

        filtered = operation.apply(data)
        expected = filtered.qsel.mean("x")
        xr.testing.assert_identical(fetch(child_uid), expected)
        assert child_node.source_spec is None
        graph = manager._operations.graph
        assert graph.followed_entries(child_uid) == {manager._node_for_target(0).uid}
        _, *steps = graph.recorded_lineage(graph.current_revision(child_uid))
        filtered, averaged = steps
        assert filtered.producer.operation.operation == operation
        assert averaged.producer.operation.op == "qsel_aggregate"

        updated = data + 10.0
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        qtbot.wait_until(lambda: child_node.source_state == "fresh")
        xr.testing.assert_identical(
            fetch(child_uid), operation.apply(updated).qsel.mean("x")
        )


@pytest.mark.parametrize("verified", [False, True])
@pytest.mark.parametrize("nonuniform", [False, True])
def test_manager_file_backed_replace_current_keeps_file_provenance(
    qtbot,
    monkeypatch,
    accept_dialog,
    tmp_path: pathlib.Path,
    test_data,
    nonuniform: bool,
    verified: bool,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    if nonuniform:
        test_data = test_data.assign_coords(alpha=[0.0, 0.25, 1.1, 3.0, 10.0])
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        if verified:
            open_netcdf_scans(qtbot, manager, [file_path])
        else:
            # A caller can attach a path to an array that differs from the file.
            test_data = test_data + 10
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

        root = manager._tool_graph.root_wrappers[0]
        root_tool = manager.get_imagetool(0)
        assert root.provenance_spec is not None
        assert root.provenance_spec.display_rows()[0].entry.label == (
            "Load data from file 'scan.h5'"
        )

        def _replace_average(dialog) -> None:
            dialog.dim_checks["alpha"].setChecked(True)
            set_transform_launch_mode(dialog, "replace")

        accept_dialog(root_tool.mnb._aggregate, pre_call=_replace_average)

        graph = manager._operations.graph
        source, result = graph.recorded_lineage(graph.current_revision(root.uid))
        assert isinstance(source.producer, FileLoad)
        assert (source.backing is not None) == verified
        assert pathlib.Path(source.producer.source.path) == file_path
        assert source.producer.call.selection == FileDataSelection(kind="dataarray")
        assert result.producer.revisions_by_slot() == {"data": source.revision_id}
        assert result.producer.operation == QSelAggregationOperation(
            dims=("alpha",), func="mean"
        )

        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info()
        assert metadata_derivation_texts(manager)[-2:] == [
            "Load data from file 'scan.h5'",
            "Aggregate",
        ]

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )
        inputs = {}

        def name_checkpoint(key, _reserved):
            assert not verified
            assert key == source.revision_id
            inputs["scan"] = graph.data(key)
            return "scan"

        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", name_checkpoint)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        trigger_menu_action(menu, manager._metadata_copy_full_action)
        (code,) = copied
        assert ("scan.h5" in code) == verified

        expected = test_data.astype(np.float64).qsel.mean("alpha")
        xr.testing.assert_identical(fetch(0), expected)
        xr.testing.assert_identical(
            _exec_generated_code(code, inputs)["aggregated"], expected
        )


@pytest.mark.parametrize("action", ["chunk", "compute"])
def test_file_layout_survives_workspace_and_reload(
    qtbot, monkeypatch, tmp_path, manager_context, request, action
):
    import dask

    scan = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        dims=("x", "y"),
        coords={"x": np.arange(4), "y": np.arange(6)},
        name="scan",
    )
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")

    with manager_context() as manager, dask.config.set({"array.chunk-size": "1 MiB"}):
        option = "io/dask/compute_threshold"
        previous = erlab.interactive.options[option]
        request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
        erlab.interactive.options[option] = 0
        handler = _MultiFileHandler(
            manager, [path], xr.open_dataarray, {"engine": "h5netcdf", "chunks": {}}
        )
        with qtbot.waitSignal(handler.sigFinished):
            handler.start()
        node = manager._node_for_target(0)
        uid = node.uid
        area = node.slicer_area
        assert area.data_chunked
        if action == "chunk":
            # The same saved target size must apply to the automatic axis on Reload.
            sizes = {"x": 2, "y": "auto"}
            with dask.config.set({"array.chunk-size": "32 B"}):
                chunks = scan.chunk(sizes).chunks
                area._set_chunks(sizes)
            assert chunks != scan.chunk(sizes).chunks
        else:
            area.compute_act.trigger()
            chunks = None

        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("The captured file version supplies the input"),
        )

        def check(expected):
            source = manager._node_for_target(uid)
            graph = manager._operations.graph
            origin, result = graph.recorded_lineage(graph.current_revision(uid))
            assert isinstance(origin.producer, FileLoad)
            assert origin.backing is not None
            assert result.producer.operation.op == action
            manager._set_metadata_node(source)
            manager._metadata_copy_full_action.trigger()
            code = copied.pop()
            replayed = _exec_generated_code(code, {})["derived"]
            for data in (source.data_for_role("source"), replayed):
                assert data.chunks == chunks
                xr.testing.assert_identical(data.compute(), expected)

            return code

        check(scan)
        workspace = tmp_path / "layout.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        previous_code = check(scan)
        replacement = tmp_path / "replacement.h5"
        updated = scan + 10
        updated.to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        with pytest.raises(OSError, match=r"scan\.h5.*changed"):
            _exec_generated_code(previous_code, {})
        assert manager._node_for_target(uid).reload_source_data()
        check(updated)


@pytest.mark.parametrize("reload", [False, True], ids=["refresh", "reload"])
def test_imported_hidden_legacy_input_updates_only_its_own_branch(
    manager_context, qtbot, tmp_path, reload
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(16.0).reshape(4, 4), dims=("x", "y"))
    cut = scan.isel(x=slice(1, 3))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        shared = manager._lineage_controller._script_input_for_node(
            source, name="data", data_role="source"
        )
        for dim in scan.dims:
            indexer = {dim: slice(1, 3)}
            spec = script(
                IselOperation(kwargs=indexer),
                start_label=f"Select two {dim} values",
                active_name="cropped",
                primary_input="data",
                script_inputs=(shared,),
            )
            index = manager.add_imagetool(
                itool(scan.isel(indexer), manager=False, execute=False),
                show=False,
                provenance_spec=spec,
            )
            # The first selection already has a saved checkpoint. The second
            # has its name only on the hidden window.
            if dim == "x":
                manager._node_for_target(index).revision_id_for_role("source")
        controller = manager._workspace_controller
        older = tmp_path / "older.itws"
        _save_legacy_generation(manager, older)
        assert controller.loading._load_workspace_file(
            older, replace=False, associate=False, mark_dirty=True, select=False
        )
        graph = manager._operations.graph
        imported, selected, sibling = (manager._node_for_target(i) for i in (3, 4, 5))
        for child in (selected, sibling):
            assert graph.has_recipe(child.uid)
            assert manager._operations.output_name(child.uid) == "cropped"
            assert graph.followed_entries(child.uid) == {imported.uid}
            producer = graph.revision(graph.current_revision(child.uid)).producer
            assert isinstance(producer, Application)
            assert producer.data_role == "source"
            assert producer.revisions_by_slot() == {
                "data": graph.source_revision(imported.uid)
            }
        tools = ToolsNamespace(manager)
        path = tmp_path / "offset.nc"
        xr.ones_like(cut).to_netcdf(path, engine="h5netcdf")
        open_netcdf_scans(qtbot, manager, [path])
        tools.itool(tools[selected.index] + tools[6], manager=True, execute=False)
        tools[imported.index].replace(scan + 10)
        combined = tmp_path / "combined.itws"
        selected.hide()
        sibling.hide()
        controller.saving._save_workspace_document(combined)
        assert controller.loading._load_workspace_file(
            combined, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        imported, older_result, sibling, offset, output = (
            manager._node_for_target(i) for i in (3, 4, 5, 6, 7)
        )
        assert older_result.imagetool is None
        assert manager._operations.output_name(older_result.uid) == "cropped"
        assert (
            graph.revision(graph.source_revision(older_result.uid)).producer.data_role
            == "source"
        )
        assert graph.live_sources(older_result.uid) == (imported.uid,)
        assert graph.followed_entries(output.uid) == {older_result.uid, offset.uid}
        assert graph.is_stale(output.uid)
        xr.full_like(cut, 101).to_netcdf(path, engine="h5netcdf")
        assert manager._operations.update(output.uid, reload=reload)
        assert not graph.is_stale(output.uid)
        assert graph.is_stale(sibling.uid)
        assert sibling.imagetool is None
        xr.testing.assert_equal(
            output.slicer_area.displayed_data, cut + (111 if reload else 11)
        )
        xr.testing.assert_equal(
            manager.get_imagetool(1).slicer_area.displayed_data, cut
        )


def _replay_node_history(node, inputs):
    manager = node.manager
    names = iter(inputs)
    copied = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        patch.setattr(manager, "_prompt_replay_input_name", lambda _: next(names, None))
        patch.setattr(
            manager._details_panel, "_checkpoint_name", lambda *_: next(names, None)
        )
        manager._set_metadata_node(node)
        manager._metadata_copy_full_action.trigger()
    (code,) = copied
    return _exec_generated_code(code, inputs)


@pytest.mark.parametrize("resolved", [False, True])
def test_imported_filtered_input_keeps_live_and_detached_selections(
    manager_context, tmp_path, resolved
):
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    scan = xr.DataArray(
        np.arange(20.0).reshape(5, 4),
        dims=("x", "y"),
        coords={"x": np.arange(5.0), "y": np.arange(4.0)},
        name="scan",
    )
    rows = IselOperation(kwargs={"x": slice(1, 4)})
    columns = IselOperation(kwargs={"y": slice(0, 2)})
    raw = scan.isel(x=slice(1, 4), y=slice(0, 2))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        # Released workspaces saved the viewer setting and a separate
        # script for the displayed input. Build those records directly.
        operation = BoxcarFilterOperation(size={"y": 3})
        filtered = operation.apply(scan)
        producer = full_data(operation).to_replay_spec()
        displayed_id = manager._provenance_revisions.add(
            filtered, producer, source_owner_uid=source.uid
        )
        saved = filtered.isel(x=slice(1, 4), y=slice(0, 2))
        assert not saved.equals(raw)
        for live in (True, False):
            item = ScriptInput(
                name="data",
                node_uid=source.uid if live else None,
                node_snapshot_token=source.snapshot_token if live else None,
                follow_source=live,
                revision_id=displayed_id,
                provenance_spec=producer,
                source_spec=selection(rows),
            )
            if resolved and not live:
                selected = filtered.isel(x=slice(1, 4))
                selected_id = manager._provenance_revisions.add(selected)
                item = item.model_copy(update={"resolved_revision_id": selected_id})
            spec = script(
                columns,
                start_label="Select two columns",
                active_name="selected",
                primary_input="data",
                script_inputs=(item,),
            )
            manager.add_imagetool(
                itool(saved, manager=False, execute=False),
                show=False,
                provenance_spec=spec,
            )
        if resolved:
            # Splitting a signed producer from a later transform would give
            # the reviewed code a new owner.
            manager.add_imagetool(
                itool(saved.T, manager=False, execute=False),
                show=False,
                provenance_spec=spec.append_operations(TransposeOperation()),
            )
        trusted = current_workspace_code_trust_manifest(manager).canonical_bytes()
        controller = manager._workspace_controller
        path = tmp_path / "filtered.itws"
        _save_legacy_generation(manager, path)
        with _edit_current_workspace_payload_attrs(path) as attrs:
            state = json.loads(attrs["itool_state"])
            state["filter_operation"] = operation.model_dump(mode="json")
            attrs["itool_state"] = json.dumps(state)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert (
            current_workspace_code_trust_manifest(manager).canonical_bytes() == trusted
        )
        source, live, pinned = (manager._node_for_target(i) for i in range(3))
        graph = manager._operations.graph
        assert not graph.has_recipe(live.uid)
        (binding,) = live.provenance_spec.replay_inputs
        assert binding.follow_source
        assert binding.node_uid == source.uid
        assert binding.data_role == "displayed"
        # The stored filter includes reviewed code. It stays at the
        # original input location, including when the result was pinned.
        assert not graph.has_recipe(pinned.uid)
        if resolved:
            transposed = manager._node_for_target(3)
            assert not graph.has_recipe(transposed.uid)
            replay = _replay_node_history(transposed, {"data": scan})
            xr.testing.assert_identical(replay["selected"], saved.T)
        for result in (live, pinned):
            window = manager.get_imagetool(result.index)
            xr.testing.assert_identical(window.slicer_area.displayed_data, saved)

        manager.get_imagetool(0).slicer_area.apply_filter_operation(
            None, emit_edited=True
        )
        manager._flush_idle_work(force=True)
        assert manager.dependency_status_for_uid(live.uid) == "changed"
        assert manager._operations.update(live.uid)
        xr.testing.assert_identical(live.slicer_area.displayed_data, raw)
        before = current_workspace_code_trust_manifest(manager).entries
        manager._operations.observe(pinned)
        assert manager._operations.update(pinned.uid)
        xr.testing.assert_identical(pinned.slicer_area.displayed_data, saved)
        if resolved:
            (recorded,) = manager._operations.history_spec(pinned).replay_inputs
            assert recorded.parsed_source_spec() == selection(rows)
            assert recorded.resolved_revision_id == selected_id
            # Reading the pinned program admits it to the graph. The transposed
            # copy keeps its own approval at the original window.
            after = current_workspace_code_trust_manifest(manager).entries
            assert len(before) == len(after) == 2
            (retained,) = [entry for entry in before if entry in after]
            assert retained.location.startswith(f"nodes/{transposed.uid}/")
            (moved,) = [entry for entry in after if entry != retained]
            owner = graph.producer_id(graph.source_revision(pinned.uid))
            assert moved.location.startswith(f"revisions/{owner}/")
            assert moved.execution_identity() == next(
                entry.execution_identity() for entry in before if entry != retained
            )
            replay = _replay_node_history(pinned, {"data": scan})
            xr.testing.assert_identical(replay["selected"], saved)
            _reopen_history(manager, pinned.index, tmp_path / "updated.itws")
            assert current_workspace_code_trust_manifest(manager).entries == after
            assert controller.issue_code_execution_capability(after) is not None


def _named_interpolation(manager, scan, grid, *, source_spec=None):
    for data in (scan, grid):
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
    spec = _legacy_two_input_spec(
        manager,
        (0, 1),
        InterpolationFromInputOperation(),
        active_name="aligned",
        input_names=("counts", "coordinates"),
        data_role="source",
    )
    if source_spec is None:
        return spec
    target = manager._node_for_target(1)
    item = manager._lineage_controller._script_input_for_node(
        target,
        name="coordinates",
        data_role="source",
        source_spec=source_spec,
        detached_input_uid=target.uid,
    )
    return spec.with_replay_inputs((spec.replay_inputs[0], item))


@pytest.mark.parametrize("fixed", [False, True], ids=["live", "selection"])
def test_imported_named_history_keeps_operand_names_and_roles(
    manager_context, tmp_path, fixed
):
    scan = xr.DataArray(np.arange(5.0), dims="x", coords={"x": np.arange(5.0)})
    grid = scan.isel(x=[0, 2, 4])
    with manager_context() as manager:
        selected = selection(IselOperation(kwargs={"x": slice(1, None)}))
        spec = _named_interpolation(
            manager, scan, grid, source_spec=selected if fixed else None
        )
        if fixed:
            # A saved selection can have a checkpoint but no graph of its own.
            item = spec.replay_inputs[1]
            grid = grid.isel(x=slice(1, None))
            selected_id = manager._provenance_revisions.add(grid)
            item = item.model_copy(update={"resolved_revision_id": selected_id})
            spec = spec.with_replay_inputs((spec.replay_inputs[0], item))
        manager.add_imagetool(
            itool(scan.interp_like(grid), manager=False, execute=False),
            show=False,
            provenance_spec=spec,
        )
        for name in ("original", "converted"):
            _reopen_history(
                manager, 2, tmp_path / f"{name}.itws", schema7=name == "original"
            )
            source, target, result = (manager._node_for_target(i) for i in range(3))
            graph = manager._operations.graph
            window = result.imagetool
            history = manager._operations.history_spec(result)
            assert history.active_name == "aligned"
            assert history.replay_primary_input == "counts"
            assert history.steps[0].input_bindings == {"target": "coordinates"}
            assert [
                (item.node_uid, item.data_role) for item in history.replay_inputs
            ] == [(source.uid, "source"), (None if fixed else target.uid, "source")]
            for recorded, original in zip(
                history.replay_inputs, spec.replay_inputs, strict=True
            ):
                assert recorded.label == original.label
                assert recorded.node_snapshot_token == original.node_snapshot_token
            if fixed:
                coordinates = history.replay_inputs[1]
                assert coordinates.parsed_source_spec() is None
                assert coordinates.revision_id == selected_id
                assert coordinates.resolved_revision_id == selected_id
                assert (
                    graph.revision(selected_id).producer.operation
                    == selected.operations[0]
                )
                assert dict(graph.entry(result.uid).recipe.inputs)["target"] == Pin(
                    selected_id
                )
                xr.testing.assert_identical(graph.data(selected_id), grid)
            assert result.imagetool is window
        if not fixed:
            grid = grid.assign_coords(x=[0.25, 1.5, 3.75])
            manager.get_imagetool(target.index).slicer_area.replace_source_data(grid)
            manager._flush_idle_work(force=True)
            assert (
                target.source_snapshot_token
                != spec.replay_inputs[1].node_snapshot_token
            )
        refreshed = graph.refresh(result.uid)
        xr.testing.assert_identical(graph.data(refreshed), scan.interp_like(grid))
        updated = manager._operations.history_spec(result)
        assert updated.replay_primary_input == "counts"
        assert updated.steps[0].input_bindings == {"target": "coordinates"}
        if fixed:
            assert updated.replay_inputs[1] == coordinates
            replay = _replay_node_history(
                result,
                {"counts": scan, "coordinates": scan.isel(x=[0, 2, 4])},
            )
            xr.testing.assert_identical(replay["aligned"], scan.interp_like(grid))
        else:
            assert (
                updated.replay_inputs[1].node_snapshot_token
                == target.source_snapshot_token
            )


def _add_interpolation_with_selected_grid(manager, scan, grid, *later_steps):
    spec = _named_interpolation(
        manager,
        scan,
        grid,
        source_spec=selection(IselOperation(kwargs={"x": slice(1, None)})),
    )
    if later_steps:
        spec = spec.append_operations(*later_steps)
    # The released writer also records a producer for the selected checkpoint.
    rebuilt = manager._operations.graph.replay_program(spec)
    rebuilt.commit_revisions(manager._provenance_revisions)
    manager.add_imagetool(
        itool(rebuilt.data, manager=False, execute=False),
        show=False,
        provenance_spec=rebuilt.provenance_spec,
    )


def test_fixed_selection_survives_refresh_edit_and_standalone_export(
    manager_context, tmp_path, qtbot
):
    scan = xr.DataArray(np.arange(5.0), dims="x", coords={"x": np.arange(5.0)})
    grid = scan.isel(x=[0, 2, 4])
    original = tmp_path / "original.itws"
    saved = tmp_path / "edited.itws"
    exported = tmp_path / "aligned.h5"
    with manager_context() as manager:
        _add_interpolation_with_selected_grid(manager, scan, grid)
        result = _reopen_history(manager, 2, original, schema7=True)
        graph = manager._operations.graph
        fixed = manager._operations.history_spec(result).replay_inputs[1]
        assert fixed.revision_id == fixed.resolved_revision_id
        assert fixed.source_spec is None
        selected = graph.revision(fixed.revision_id).producer
        assert selected.operation == IselOperation(kwargs={"x": slice(1, None)})
        raw = selected.operands[0][1]
        xr.testing.assert_identical(graph.data(raw), grid)
        xr.testing.assert_identical(
            graph.data(fixed.revision_id), grid.isel(x=slice(1, None))
        )
        refreshed = graph.refresh(result.uid)
        assert manager._operations.history_spec(result).replay_inputs[1] == fixed
        operation = InterpolationFromInputOperation(method="nearest")
        edited = graph.edit_application(result.uid, refreshed, operation)
        xr.testing.assert_identical(
            graph.data(edited), scan.interp_like(grid.isel(x=slice(1, None)))
        )
        result = _reopen_history(manager, 2, saved)
        assert manager._operations.history_spec(result).replay_inputs[1] == fixed
        manager.get_imagetool(2).to_file(exported)

        # Rebinding the same argument to the live grid must use the entire grid.
        graph = manager._operations.graph
        target = manager._node_for_target(1)
        manager._operations.observe(target)
        rebound = graph.edit_application(
            result.uid,
            graph.current_revision(result.uid),
            operation,
            changed_inputs={"target": Follow(target.uid)},
        )
        current = manager._operations.history_spec(result).replay_inputs[1]
        assert current.node_uid == target.uid
        assert current.source_spec is None
        xr.testing.assert_identical(graph.data(rebound), scan.interp_like(grid))

    original.unlink()
    saved.unlink()
    tool = erlab.interactive.imagetool.ImageTool.from_file(exported)
    qtbot.addWidget(tool)
    code = tool.provenance_spec.display_code()
    counts = scan * 10
    coordinates = grid.assign_coords(x=[0.25, 1.25, 3.75])
    expected = counts.interp_like(coordinates.isel(x=slice(1, None)), method="nearest")
    inputs = {"counts": counts, "coordinates": coordinates}
    for namespace in (inputs, {**inputs, "data": scan}):
        replay = _exec_generated_code(code, namespace)
        xr.testing.assert_identical(replay["aligned"], expected)


@pytest.mark.parametrize("grouped", [False, True], ids=["crop", "group"])
def test_imported_interpolation_keeps_named_selection_before_later_steps(
    manager_context, tmp_path, grouped
):
    scan = xr.DataArray(
        np.arange(20.0).reshape(5, 4),
        dims=("x", "y"),
        coords={"x": np.arange(5.0), "y": np.arange(4.0)},
    )
    grid = scan.isel(x=[0, 2, 4])
    crop = IselOperation(kwargs={"y": slice(0, 2)})
    suffix = (
        stamp_operation_group((crop, TransposeOperation()), kind="selection")
        if grouped
        else (crop,)
    )
    with manager_context() as manager:
        _add_interpolation_with_selected_grid(manager, scan, grid, *suffix)
        result = _reopen_history(manager, 2, tmp_path / "original.itws", schema7=True)
        counts = scan + 10
        expected = counts.interp_like(grid.isel(x=slice(1, None))).isel(y=slice(0, 2))
        if grouped:
            expected = expected.T
        # Repeated Refresh can use the same earlier interpolation recipe.
        # A saved graph must also retain its input names after reopening.
        for stage in ("import", "refresh", "reopen"):
            if stage == "reopen":
                result = _reopen_history(manager, 2, tmp_path / "converted.itws")
            manager._operations.graph.refresh(result.uid)
            replay = _replay_node_history(
                result, {"counts": counts, "coordinates": grid}
            )
            xr.testing.assert_identical(replay["aligned"], expected)


def test_interpolation_edit_keeps_recorded_grid_snapshot_until_refresh(
    manager_context, tmp_path
):
    scan = xr.DataArray(
        np.arange(5.0), dims="x", coords={"x": np.arange(5.0)}, name="scan"
    )
    grid = scan.isel(x=[1, 3]).assign_coords(x=[0.25, 2.25]).rename("grid")
    changed = grid.assign_coords(x=[1.25, 3.25]).rename("new_grid")
    with manager_context() as manager:
        for data in (scan, grid):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        source, target = (manager._node_for_target(i) for i in range(2))
        uid = manager._operations.submit(
            InterpolationFromInputOperation(),
            {"data": Follow(source.uid), "target": Follow(target.uid)},
            placement="detach",
            output_name="aligned",
        )
        recorded = (target.display_text, target.snapshot_token)
        target.slicer_area.replace_source_data(changed)
        manager._flush_idle_work(force=True)
        assert target.snapshot_token != recorded[1]
        result = _reopen_history(manager, uid, tmp_path / "stale.itws")
        target = manager._node_for_target(1)
        graph = manager._operations.graph
        assert graph.is_stale(uid)
        previous = graph.current_revision(uid)
        target_input = manager._operations.history_spec(result).replay_inputs[1]
        assert (target_input.label, target_input.node_snapshot_token) == recorded
        assert result.imagetool is None
        edited = graph.edit_application(
            uid, previous, InterpolationFromInputOperation(method="nearest")
        )
        history = manager._provenance_revisions.recorded_spec(edited)
        coordinates = history.replay_inputs[1]
        assert coordinates == target_input
        assert graph.is_stale(uid)
        xr.testing.assert_identical(
            result.current_source_data(), scan.interp_like(grid, method="nearest")
        )
        refreshed = graph.refresh(uid)
        current = manager._provenance_revisions.recorded_spec(refreshed).replay_inputs[
            1
        ]
        assert current.revision_id != coordinates.revision_id
        assert current.label == target.display_text
        assert current.node_snapshot_token == target.snapshot_token
        xr.testing.assert_identical(
            result.current_source_data(), scan.interp_like(changed, method="nearest")
        )


@pytest.mark.parametrize("grouped", [False, True], ids=["selection", "group"])
def test_imported_stale_interpolation_preserves_recorded_and_live_inputs(
    manager_context, tmp_path, monkeypatch, grouped
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(
        np.arange(24.0).reshape(6, 4),
        dims=("x", "y"),
        coords={"x": np.arange(6.0), "y": np.arange(4.0)},
        name="scan",
        attrs={"units": "counts"},
    )
    grid = scan.isel(x=[1, 3, 4], y=[0, 2]).rename("grid")
    changed = grid.assign_coords(x=[0.5, 1.5, 3.5])
    crop = IselOperation(kwargs={"x": slice(0, 2)})
    suffix = (
        stamp_operation_group((crop, TransposeOperation()), kind="selection")
        if grouped
        else (crop,)
    )

    def selected_scan(target):
        selected = scan.interp_like(target).isel(x=slice(0, 2))
        return selected.T if grouped else selected

    with manager_context() as manager:
        for data in (scan, grid):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        spec = _legacy_two_input_spec(
            manager,
            (0, 1),
            InterpolationFromInputOperation(),
            active_name="interpolated",
            detached_input_uid=source.uid,
            input_names=("counts", "coordinates"),
        )
        # Replace Current pins the original scan. Only the grid follows a window.
        old = selected_scan(grid)
        # Build the graph-free payload that a released workspace supplied.
        source.slicer_area._install_data(old, source_replaced=True)
        source.set_detached_provenance(
            spec.append_operations(*suffix), replay_source_data=scan
        )
        manager.get_imagetool(1).slicer_area.replace_source_data(changed)
        manager._flush_idle_work(force=True)
        assert manager.dependency_status_for_uid(source.uid) == "changed"
        controller = manager._workspace_controller
        older = tmp_path / "interpolation.itws"
        _save_legacy_generation(manager, older)
        for replace in (True, False):
            assert controller.loading._load_workspace_file(
                older,
                replace=replace,
                associate=replace,
                mark_dirty=not replace,
                select=False,
            )
        graph = manager._operations.graph
        for index in (0, 2):
            result = manager._node_for_target(index)
            target = manager._node_for_target(index + 1)
            assert graph.has_recipe(result.uid)
            assert graph.is_stale(result.uid)
            assert graph.followed_entries(result.uid) == {target.uid}
            bindings = [binding for _, binding, _ in graph.input_bindings(result.uid)]
            assert len(bindings) == len(suffix) + 2
            assert all(isinstance(item, EarlierStep) for item in bindings[:-2])
            assert isinstance(bindings[-2], Pin)
            assert bindings[-1] == Follow(target.uid)

        combined = tmp_path / "combined.itws"
        controller.saving._save_workspace_document(combined)
        assert controller.loading._load_workspace_file(
            combined, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        first, second = (manager._node_for_target(i) for i in (0, 2))
        assert graph.is_stale(first.uid)
        assert graph.is_stale(second.uid)
        assert graph.current_revision(first.uid) != graph.current_revision(second.uid)
        result_window = manager.get_imagetool(second.index)
        tools = ToolsNamespace(manager)
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)

        def check_result(target):
            expected = selected_scan(target)
            xr.testing.assert_identical(
                result_window.slicer_area.displayed_data, expected
            )
            # The imported selection must keep the two-input step that precedes it.
            rows = [row for row in second.derivation_display_rows if row.application_id]
            assert len(rows) == len(suffix) + 1
            assert isinstance(
                graph.revision(rows[0].application_id).producer.operation,
                InterpolationFromInputOperation,
            )
            inputs = {}

            def checkpoint(key, _reserved):
                name = f"input_{len(inputs)}"
                inputs[name] = tools.checkpoint(key)
                return name

            monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
            manager._set_metadata_node(second)
            manager._metadata_copy_full_action.trigger()
            assert len(inputs) == 2
            replay = _exec_generated_code(copied.pop(), inputs)
            xr.testing.assert_identical(replay["interpolated"], expected)

        check_result(grid)
        assert manager._operations.update(second.uid)
        assert not graph.is_stale(second.uid)
        check_result(changed)
        assert graph.is_stale(first.uid)
        xr.testing.assert_identical(
            manager.get_imagetool(0).slicer_area.displayed_data, old
        )


def _double_first_scan(manager, scan):
    return show_legacy_script_result(
        manager,
        scan * 2,
        (0,),
        operation_label="Double",
        operation_code="derived = data_0 * 2",
    )


@pytest.mark.parametrize("replace", [True, False], ids=["replace", "new"])
def test_refresh_through_recorded_windows(manager_context, tmp_path, replace):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4), coords={"x": np.arange(3), "y": np.arange(4)}
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        for index in range(4):
            show_legacy_script_result(
                manager,
                tools[index].data * 2,
                (index,),
                operation_label="Double",
                operation_code=f"derived = data_{index} * 2",
            )
        if replace:
            tools[4].replace(tools[4] + 1)
            last = 4
        else:
            tools.itool(tools[4] + 1, manager=True, execute=False)
            last = 5

        for reopen, scale in ((False, 3), (True, 5)):
            if reopen:
                _reopen_history(manager, last, tmp_path / "chain.itws")
            graph = manager._operations.graph
            uid = manager._node_for_target(last).uid
            intermediate = manager._node_for_target(2).uid
            assert graph.followed_entries(intermediate) == {
                manager._node_for_target(1).uid
            }
            assert manager.dependency_input_summary_for_uid(intermediate)
            assert not graph.is_stale(uid)
            tools[0].replace(scan * scale)
            assert graph.is_stale(uid)
            assert graph.auto_blockers(uid) == {manager._node_for_target(last - 1).uid}
            assert manager._operations.update(uid)
            for index in range(1, last):
                xr.testing.assert_identical(tools[index].data, scan * scale * 2**index)
            xr.testing.assert_identical(tools[last].data, scan * scale * 16 + 1)
            assert not graph.is_stale(uid)


@pytest.mark.parametrize("command", ["refresh", "reload"])
def test_graph_update_through_a_legacy_script(
    manager_context, qtbot, command, tmp_path, monkeypatch
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        script_index = _double_first_scan(manager, data)
        controller = manager._workspace_controller
        older = tmp_path / "recorded_code.itws"
        _save_legacy_generation(manager, older)
        assert controller.loading._load_workspace_file(
            older, replace=True, associate=True, mark_dirty=False, select=False
        )
        tools = ToolsNamespace(manager)
        path = tmp_path / "offset.nc"
        xr.full_like(data, 3).to_netcdf(path, engine="h5netcdf")
        open_netcdf_scans(qtbot, manager, [path])
        tools.itool(tools[script_index] + tools[2], manager=True, execute=False)
        graph = manager._operations.graph
        legacy = manager._node_for_target(script_index)
        output = manager._node_for_target(3)
        assert not graph.has_recipe(legacy.uid)
        assert graph.followed_entries(output.uid) == {legacy.uid, tools[2].uid}
        approved = current_workspace_code_trust_manifest(manager)

        tools[0].replace(data + 10)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(legacy.uid) == "changed"
        )
        assert graph.is_stale(legacy.uid)
        assert graph.is_stale(output.uid)
        assert graph.auto_blockers(output.uid) == {legacy.uid}
        with monkeypatch.context() as patch:
            patch.setattr(
                controller, "issue_code_execution_capability", lambda *_a, **_kw: None
            )
            assert not manager._operations.update(
                output.uid, reload=command == "reload"
            )
        assert graph.is_stale(legacy.uid)
        assert graph.is_stale(output.uid)
        xr.testing.assert_equal(output.slicer_area.displayed_data, data * 2 + 3)
        assert manager._operations.update(output.uid, reload=command == "reload")
        assert not graph.is_stale(output.uid)
        assert not graph.is_stale(legacy.uid)
        xr.testing.assert_equal(output.slicer_area.displayed_data, (data + 10) * 2 + 3)
        assert current_workspace_code_trust_manifest(manager) == approved

        # The script was recalculated as an intermediate result. Replace
        # must still keep its input when the next update starts downstream.
        tools[script_index].replace(tools[script_index] + 1)
        assert graph.followed_entries(legacy.uid) == {manager._node_for_target(0).uid}
        approved = current_workspace_code_trust_manifest(manager)
        assert len(approved.entries) == 1
        tools[0].replace(data + 20)
        assert manager._operations.update(legacy.uid)
        # Two revisions of one program are reachable until the last window updates.
        assert graph.is_stale(output.uid)
        assert current_workspace_code_trust_manifest(manager) == approved
        assert manager._operations.update(output.uid)
        xr.testing.assert_equal(legacy.slicer_area.displayed_data, (data + 20) * 2 + 1)
        xr.testing.assert_equal(output.slicer_area.displayed_data, (data + 20) * 2 + 4)


def _partly_reviewed_pair(manager, scan):
    from erlab.interactive._code_trust import untrusted_document_trust
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
    paused = _double_first_scan(manager, scan)
    manager._workspace_controller._set_workspace_code_trust(
        untrusted_document_trust(current_workspace_code_trust_manifest(manager))
    )
    approved = _double_first_scan(manager, scan)
    return paused, approved


@pytest.mark.parametrize("approved_first", [True, False])
def test_first_refresh_cannot_share_approval_between_identical_scripts(
    manager_context, approved_first
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        paused, approved = _partly_reviewed_pair(manager, scan)
        tools = ToolsNamespace(manager)
        order = (approved, paused) if approved_first else (paused, approved)
        for scale in (3, 5):
            tools[0].replace(scan * scale)
            for index in order:
                uid = manager._node_for_target(index).uid
                assert manager._operations.update(uid) == (index == approved)
            xr.testing.assert_identical(tools[approved].data, scan * scale * 2)
            xr.testing.assert_identical(tools[paused].data, scan * 2)


def test_queued_replace_reviews_its_own_input(manager_context, monkeypatch):
    from erlab._provenance._operations import ThinOperation
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        paused, approved = _partly_reviewed_pair(manager, scan)
        workspace = manager._workspace_controller
        operations = manager._operations
        decisions = []

        def thin(index):
            uid = manager._node_for_target(index).uid
            operations.submit(
                ThinOperation(mode="global", factor=2),
                {"data": Follow(uid)},
                placement="replace",
                destination=uid,
                output_name="thinned",
            )

        def observe():
            entries = current_workspace_code_trust_manifest(manager).entries
            decisions.append(
                sorted(
                    workspace.issue_code_execution_capability((entry,)) is not None
                    for entry in entries
                )
            )
            if len(decisions) == 1:
                operations.graph.dispatch(lambda: thin(approved))

        monkeypatch.setattr(workspace, "_notify_code_trust_changed", observe)
        thin(paused)
        assert decisions == [[False, True], [False, True]]
        for index in (paused, approved):
            assert operations.graph.has_recipe(manager._node_for_target(index).uid)


def test_replaced_script_auto_refresh_cannot_authorize_a_paused_copy(
    manager_context, qtbot, tmp_path
):

    from erlab.interactive._code_trust import untrusted_document_trust
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)

        def add_result():
            index = _double_first_scan(manager, scan)
            tools[index].replace(tools[index] + 1)
            return manager._node_for_target(index)

        paused = add_result()
        manager._workspace_controller._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        reviewed = add_result()
        graph = manager._operations.graph
        graph.set_auto(reviewed.uid, enabled=True)
        tools[0].replace(scan + 10)
        expected = (scan + 10) * 2 + 1
        qtbot.wait_until(lambda: reviewed.current_public_data().identical(expected))
        with pytest.raises(CancelledError):
            graph.refresh(paused.uid)
        xr.testing.assert_identical(paused.current_public_data(), scan * 2 + 1)

        # After Refresh, the program owner can outlive its first revision.
        # An imported copy must get its own owner even in that case.
        graph.set_auto(reviewed.uid, enabled=False)
        workspace = manager._workspace_controller
        path = tmp_path / "copies.itws"
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=False, associate=False, mark_dirty=True, select=False
        )
        tools[3].replace(scan * 5)
        manager._flush_idle_work(force=True)
        for index in (4, 5):
            with pytest.raises(CancelledError):
                graph.refresh(manager._node_for_target(index).uid)
        graph.refresh(reviewed.uid)
        xr.testing.assert_identical(reviewed.current_public_data(), expected)


def _mixed_update_state(manager, nodes):
    graph = manager._operations.graph
    return tuple(
        (
            graph.current_revision(node.uid),
            node.snapshot_token,
            node.source_state,
            manager.dependency_status_for_uid(node.uid),
        )
        for node in nodes
    )


@pytest.mark.parametrize("failure", ["install", "withdraw"])
def test_rejected_replay_of_replaced_script_keeps_history(
    manager_context, monkeypatch, failure
):

    from erlab.interactive._code_trust import untrusted_document_trust
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        index = _double_first_scan(manager, data)
        tools = ToolsNamespace(manager)
        tools[index].replace(tools[index] + 1)
        tools[0].replace(data + 10)
        manager._flush_idle_work(force=True)
        source, result = (manager._node_for_target(i) for i in (0, index))
        graph = manager._operations.graph
        workspace = manager._workspace_controller
        trust = manager._workspace_state.code_trust
        inventory = current_workspace_code_trust_manifest(manager)
        before = _mixed_update_state(manager, (source, result))
        revisions = manager._provenance_revisions.revision_ids
        install = result._install_graph_source

        def reject(*args, **kwargs):
            install(*args, **kwargs)
            if failure == "install":
                raise ValueError("failed installation")
            workspace._set_workspace_code_trust(untrusted_document_trust(inventory))

        with monkeypatch.context() as patch:
            patch.setattr(result, "_install_graph_source", reject)
            rejection = (
                pytest.raises(ValueError, match="failed installation")
                if failure == "install"
                else pytest.raises(CancelledError)
            )
            with rejection:
                graph.refresh(result.uid)

        assert _mixed_update_state(manager, (source, result)) == before
        assert manager._provenance_revisions.revision_ids == revisions
        assert current_workspace_code_trust_manifest(manager) == inventory
        xr.testing.assert_identical(result.current_public_data(), data * 2 + 1)
        if failure == "withdraw":
            assert workspace.issue_code_execution_capability(inventory.entries) is None
            workspace._set_workspace_code_trust(trust)
        graph.refresh(result.uid)
        xr.testing.assert_identical(result.current_public_data(), (data + 10) * 2 + 1)


def test_reload_rejects_mixed_versions_of_one_dataset(
    manager_context, qtbot, tmp_path, monkeypatch, accept_dialog
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.h5"
    replacement = tmp_path / "replacement.h5"
    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        coords={"x": np.arange(3.0), "y": np.arange(4.0)},
    )
    original = xr.Dataset({"a": scan + 1, "b": scan + 2})
    updated = original * 10
    original.to_netcdf(path, engine="h5netcdf")
    updated.to_netcdf(replacement, engine="h5netcdf")

    with manager_context() as manager:
        handler = _MultiFileHandler(
            manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
        )
        with qtbot.waitSignal(handler.sigFinished, timeout=10000):
            accept_dialog(handler.start)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] + tools[1], manager=True, execute=False)
        total = manager._node_for_target(2)
        # Closed inputs have no viewer to recheck their versions on publication.
        manager.remove_imagetool(0)
        manager.remove_imagetool(1)
        select_tools(manager, [total.index])
        graph = manager._operations.graph
        before = _mixed_update_state(manager, [total])
        revisions = graph.revision_ids
        read_file = graph._read_file
        reads = []

        def read(source, call):
            # The first variable has already passed its own file checks.
            if len(reads) == 1:
                replacement.replace(path)
            reads.append(call.selection.value)
            return read_file(source, call)

        monkeypatch.setattr(graph, "_read_file", read)
        accept_dialog(manager.reload_selected)
        assert sorted(reads) == ["a", "b"]
        assert graph.revision_ids == revisions
        assert _mixed_update_state(manager, [total]) == before
        xr.testing.assert_equal(total.current_source_data(), original.a + original.b)

        manager.reload_selected()
        assert sorted(reads[2:]) == ["a", "b"]
        xr.testing.assert_equal(total.current_source_data(), updated.a + updated.b)


def _open_scan(manager, qtbot, path):
    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        coords={"x": np.arange(3.0), "y": np.arange(4.0)},
        name="scan",
    )
    scan.to_netcdf(path, engine="h5netcdf")
    handler = _MultiFileHandler(
        manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
    )
    with qtbot.waitSignal(handler.sigFinished):
        handler.start()
    return scan


def test_figure_code_uses_the_accepted_scan_after_reopen(
    manager_context, qtbot, monkeypatch, tmp_path
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from tests.interactive.imagetool.manager.helpers import copy_full_code_for_uid

    with manager_context() as manager:
        manager.show()
        scan = _open_scan(manager, qtbot, tmp_path / "scan.nc")
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 3, execute=False, manager=True)
        uid = manager.create_figure_from_targets((1,), show=False)
        assert uid is not None
        manager._node_for_target(1).slicer_area.replace_source_data(scan + 50)
        path = tmp_path / "figure.itws"
        workspace = manager._workspace_controller
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        tool = manager.get_childtool(uid)
        (source,) = tool.source_states()
        xr.testing.assert_equal(tool.source_data()[source.name], 3 * scan)
        manager._figure_collection.select_uid(uid)
        code = copy_full_code_for_uid(monkeypatch, manager, uid)
        figure = _exec_generated_code(code, {})["fig"]
        (image,) = figure.axes[0].images
        np.testing.assert_array_equal(image.get_array(), 3 * scan.values.T)


def _open_mixed_sum(manager, qtbot, monkeypatch, path):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = _open_scan(manager, qtbot, path)
    script_index = _double_first_scan(manager, scan)
    tools = ToolsNamespace(manager)
    tools.itool(tools[script_index] + tools[0], manager=True, execute=False)
    changed = (scan + 10).assign_coords(x=scan.x + 0.5)
    replacement = path.with_name("changed.h5")
    changed.to_netcdf(replacement, engine="h5netcdf")
    replacement.replace(path)
    return tools, scan, changed, _track_scan_reads(manager, monkeypatch)


def _track_scan_reads(manager, monkeypatch):
    graph = manager._operations.graph
    read_file = graph._read_file
    reads = []

    def read(source, call):
        reads.append(source.path)
        return read_file(source, call)

    monkeypatch.setattr(graph, "_read_file", read)
    return reads


@pytest.mark.parametrize("command", ["imagetool", "manager"])
@pytest.mark.parametrize("history", ["original", "reverted", "closed"])
def test_reload_recorded_result_reads_the_current_file(
    manager_context, qtbot, tmp_path, monkeypatch, command, history
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        index = _double_first_scan(manager, scan)
        if history == "closed":
            manager.remove_imagetool(0)
        elif history == "reverted":
            tools = ToolsNamespace(manager)
            tools[index].replace(tools[index] + 1)
            node = manager._node_for_target(index)
            manager._set_metadata_node(node)
            editor = manager._provenance_edit_controller
            monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
            editor.revert_row(node.derivation_display_rows[-2])
        manager._flush_idle_work(force=True)
        for turn in (1, 2):
            if turn == 2:
                _reopen_history(manager, index, tmp_path / "recorded.itws")
            area = manager.get_imagetool(index).slicer_area
            expected = scan + turn * 10
            updated = tmp_path / "updated.h5"
            expected.to_netcdf(updated, engine="h5netcdf")
            updated.replace(path)
            if command == "imagetool":
                assert area.reloadable
                area.reload()
            else:
                manager.tree_view.clearSelection()
                select_tools(manager, [index])
                manager.reload_selected()
            xr.testing.assert_identical(area.displayed_data, expected * 2)
            if history != "closed":
                xr.testing.assert_identical(
                    manager.get_imagetool(0).slicer_area.displayed_data, expected
                )


@pytest.mark.parametrize("close_scan", [False, True])
def test_reload_a_closed_program_before_the_first_update(
    manager_context, qtbot, tmp_path, close_scan
):
    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        _double_first_scan(manager, scan)
        index = show_legacy_script_result(
            manager,
            scan * 3,
            (1, 0),
            operation_label="Sum",
            operation_code="derived = data_1 + data_0",
        )
        manager.remove_imagetool(1)
        if close_scan:
            manager.remove_imagetool(0)
        manager._flush_idle_work(force=True)
        for delta in (10, 20):
            if delta == 20:
                _reopen_history(manager, index, tmp_path / "closed.itws")
            updated = scan + delta
            updated.to_netcdf(path, engine="h5netcdf")
            # A closed result with a live parent stays fixed. The other
            # operand reads the file in both cases.
            area = manager.get_imagetool(index).slicer_area
            area.reload()
            doubled = (updated if close_scan else scan) * 2
            xr.testing.assert_identical(area.displayed_data, doubled + updated)


@pytest.mark.parametrize("recorded_sum", [False, True], ids=["native", "recorded"])
def test_reload_after_replace_uses_one_scan_through_closed_program(
    manager_context, qtbot, tmp_path, monkeypatch, recorded_sum
):
    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        tools, scan, _, reads = _open_mixed_sum(manager, qtbot, monkeypatch, path)
        if recorded_sum:
            manager.remove_imagetool(2)
            index = show_legacy_script_result(
                manager,
                scan * 3,
                (1, 0),
                operation_label="Sum",
                operation_code="derived = data_1 + data_0",
            )
        else:
            index = 2
        tools[index].replace(tools[index] + 1)
        graph = manager._operations.graph
        doubled = graph.producer_id(
            graph.source_revision(manager._node_for_target(1).uid)
        )
        for parent in (1, 0) if recorded_sum else (0, 1):
            manager.remove_imagetool(parent)
        manager._flush_idle_work(force=True)
        changed = scan + 10
        changed.to_netcdf(path, engine="h5netcdf")
        manager.tree_view.clearSelection()
        select_tools(manager, [index])
        manager.reload_selected()
        xr.testing.assert_identical(tools[index].data, changed * 3 + 1)
        assert reads == [str(path)]

        def reload_owners():
            graph = manager._operations.graph
            plan = graph.plan_update(
                manager._node_for_target(index).uid, command="reload"
            )
            return {graph.producer_id(step.revision_id) for step in plan.earlier_steps}

        # Reopen must keep the separate double and sum calculations. Inlining
        # the double would hide its graph owner even when the values match.
        owners = reload_owners()
        assert doubled in owners
        node = _reopen_history(manager, index, tmp_path / "closed.itws")
        assert reload_owners() == owners
        graph = manager._operations.graph
        updated = scan + 20
        updated.to_netcdf(path, engine="h5netcdf")
        xr.testing.assert_identical(
            graph.data(graph.refresh(node.uid)), changed * 3 + 1
        )
        manager.reload_selected()
        xr.testing.assert_identical(tools[index].data, updated * 3 + 1)
        assert reload_owners() == owners
        # Both calculations start at the same recorded file. Copy Full Code
        # must reconstruct the sum without asking for an intermediate array.
        replay = _replay_node_history(node, {})
        xr.testing.assert_identical(
            replay[manager._operations.output_name(node.uid)], tools[index].data
        )


@pytest.mark.parametrize("recorded", [False, True], ids=["native", "recorded"])
def test_reload_after_closing_a_reloaded_calculation(
    manager_context, qtbot, tmp_path, monkeypatch, recorded
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        scan = _open_scan(manager, qtbot, path)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        parent = show_legacy_script_result(
            manager,
            scan * 2 + 2,
            (1,),
            operation_label="Offset",
            operation_code="derived = data_1 + 2",
        )
        manager.remove_imagetool(0)
        manager.remove_imagetool(1)
        manager._flush_idle_work(force=True)
        changed = scan + 10
        changed.to_netcdf(path, engine="h5netcdf")
        manager.get_imagetool(parent).slicer_area.reload()
        xr.testing.assert_identical(tools[parent].data, changed * 2 + 2)

        # The program now reads the earlier double directly. Closing it
        # requires a new execution of that step on the next file version.
        if recorded:
            index = show_legacy_script_result(
                manager,
                changed * 2 + 5,
                (parent,),
                operation_label="Add",
                operation_code="derived = data_2 + 3",
            )
        else:
            tools.itool(tools[parent] + 3, manager=True, execute=False)
            index = 3
        manager.remove_imagetool(parent)
        manager._flush_idle_work(force=True)
        for delta in (20, 30):
            if delta == 30:
                _reopen_history(manager, index, tmp_path / "closed.itws")
            updated = scan + delta
            updated.to_netcdf(path, engine="h5netcdf")
            monkeypatch.setattr(
                manager._operations.graph,
                "_update_failed",
                lambda exc: pytest.fail(str(exc)),
            )
            assert manager._lineage_controller._reload_target(index)
            xr.testing.assert_identical(tools[index].data, updated * 2 + 5)
        node = manager._node_for_target(index)
        replay = _replay_node_history(node, {})
        xr.testing.assert_identical(
            replay[manager._operations.output_name(node.uid)], tools[index].data
        )


def test_closed_script_with_a_fixed_operand_keeps_its_result(
    manager_context, qtbot, tmp_path
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from tests.interactive.imagetool.manager.helpers import legacy_script_inputs

    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        scan = _open_scan(manager, qtbot, path)
        # Both slots used the same revision. Only one follows future scans.
        live, fixed = legacy_script_inputs(manager, (0, 0), input_names=("a", "b"))
        spec = script(
            ScriptCodeOperation(label="Sum", code="derived = a + b"),
            start_label="Sum",
            active_name="derived",
            script_inputs=(live, fixed.model_copy(update={"follow_source": False})),
        )
        manager.add_imagetool(
            itool(scan * 2, manager=False, execute=False),
            show=False,
            provenance_spec=spec,
        )
        tools.itool(tools[1] + tools[0], manager=True, execute=False)
        manager.remove_imagetool(0)
        manager.remove_imagetool(1)
        manager._flush_idle_work(force=True)
        for delta in (10, 20):
            if delta == 20:
                _reopen_history(manager, 2, tmp_path / "fixed.itws")
            changed = scan + delta
            changed.to_netcdf(path, engine="h5netcdf")
            graph = manager._operations.graph
            graph.reload(manager._node_for_target(2).uid)
            xr.testing.assert_identical(tools[2].data, scan * 2 + changed)


@pytest.mark.parametrize("source", ["inline", "by-revision", "graph"])
def test_replaced_script_keeps_nested_inputs_and_approval(
    manager_context, qtbot, monkeypatch, tmp_path, source
):
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        tools, scan, changed, _ = _open_mixed_sum(manager, qtbot, monkeypatch, path)
        reference = manager.add_imagetool(
            itool(scan + 40, manager=False, execute=False), show=False
        )
        # The inner and outer programs use the same variable for different scans.
        offset = legacy_script_provenance(
            manager,
            (reference,),
            operation_label="Reference",
            operation_code="derived = data_0 + 1",
            input_names=("data_0",),
        )
        if source == "inline":
            operand = ScriptInput(name="offset", provenance_spec=offset)
        else:
            if source == "graph":
                index = manager.add_imagetool(
                    itool(scan + 41, manager=False, execute=False),
                    show=False,
                    provenance_spec=offset,
                )
                window = manager._node_for_target(index)
                manager._operations.observe(window)
                key = manager._operations.graph.source_revision(window.uid)
            else:
                key = manager._provenance_revisions.add(scan + 41, offset)
            operand = ScriptInput(name="offset", revision_id=key)
        spec = script(
            ScriptCodeOperation(
                label="Subtract", code="derived = data_0 - offset.mean()"
            ),
            start_label="Difference",
            active_name="derived",
            script_inputs=(
                manager._lineage_controller._script_input_for_node(
                    manager._node_for_target(0), name="data_0"
                ),
                operand,
            ),
        )
        result = manager.add_imagetool(
            itool(scan - (scan + 41).mean(), manager=False, execute=False),
            show=False,
            provenance_spec=spec,
        )
        tools[result].replace(tools[result] + 1)
        uid = manager._node_for_target(result).uid
        manager.remove_imagetool(0)
        manager._flush_idle_work(force=True)
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _: "replace",
        )
        graph = manager._operations.graph
        assert manager._operations.update(uid, reload=True)
        xr.testing.assert_identical(
            tools[result].data, changed - (scan + 41).mean() + 1
        )

        _reopen_history(manager, result, tmp_path / "nested.itws")
        graph = manager._operations.graph
        approved = current_workspace_code_trust_manifest(manager)
        tools[reference].replace(scan + 50)
        assert manager._node_for_target(reference).uid in graph.followed_entries(uid)
        assert graph.is_stale(uid)
        graph.refresh(uid)
        xr.testing.assert_identical(
            tools[result].data, changed - (scan + 51).mean() + 1
        )
        assert current_workspace_code_trust_manifest(manager) == approved
        node = _reopen_history(manager, result, tmp_path / "refreshed.itws")
        assert current_workspace_code_trust_manifest(manager) == approved
        graph = manager._operations.graph
        graph.reload(uid)

        # Revert must restore the applied offset and still follow the reference.
        tools[reference].replace(scan + 60)
        editor = manager._provenance_edit_controller
        manager._set_metadata_node(node)
        monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
        editor.revert_row(node.derivation_display_rows[-2])
        xr.testing.assert_identical(tools[result].data, changed - (scan + 51).mean())
        assert graph.is_stale(uid)
        graph.refresh(uid)
        xr.testing.assert_identical(tools[result].data, changed - (scan + 61).mean())
        assert not graph.is_stale(uid)
        assert current_workspace_code_trust_manifest(manager) == approved


@pytest.mark.parametrize("source", ["inline", "by-revision", "pinned"])
def test_reload_a_closed_script_with_a_nested_file_input(
    manager_context, tmp_path, source
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        store = manager._provenance_revisions
        raw = ScriptInput(
            name="data",
            revision_id=store.add(scan, _manager_replay_file_spec(path)),
            follow_source=source != "pinned",
        )
        doubled = script(
            ScriptCodeOperation(label="Double", code="derived = data * 2"),
            start_label="Scan",
            active_name="derived",
            primary_input="data",
            script_inputs=(raw,),
        )
        operand = (
            ScriptInput(name="data", provenance_spec=doubled)
            if source == "inline"
            else ScriptInput(name="data", revision_id=store.add(scan * 2, doubled))
        )
        offset = script(
            ScriptCodeOperation(label="Add offset", code="derived = data + 3"),
            start_label="Double",
            active_name="derived",
            primary_input="data",
            script_inputs=(operand,),
        )
        manager.add_imagetool(
            itool(scan * 2 + 3, manager=False, execute=False),
            show=False,
            provenance_spec=offset,
        )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] + 1, manager=True, execute=False)
        manager.remove_imagetool(0)
        manager._flush_idle_work(force=True)
        for delta in (10, 20):
            if delta == 20:
                _reopen_history(manager, 1, tmp_path / "nested.itws")
            updated = scan + delta
            updated.to_netcdf(path, engine="h5netcdf")
            node = manager._node_for_target(1)
            assert manager._operations.graph.has_reload_file(node.uid) is (
                source != "pinned"
            )
            assert manager._operations.update(node.uid, reload=source != "pinned")
            expected = scan if source == "pinned" else updated
            xr.testing.assert_identical(tools[1].data, expected * 2 + 4)


@pytest.mark.parametrize("source", ["inline", "by-revision", "seed", "file"])
def test_replace_preserves_a_file_input_without_a_source_window(
    manager_context, tmp_path, source
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        coords={"x": np.arange(3.0), "y": np.arange(4.0)},
        name="scan",
    )
    path = tmp_path / "raw.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    producer = _manager_replay_file_spec(path)
    with manager_context() as manager:
        if source == "file":
            spec = _manager_replay_file_spec(path, TransposeOperation())
        elif source == "seed":
            spec = script(
                ScriptCodeOperation(label="Transpose", code="derived = derived.T"),
                start_label=producer.start_label,
                seed_code=producer.seed_code,
                active_name="derived",
                file_load_source=producer.file_load_source,
            )
        else:
            item = (
                ScriptInput(name="data", provenance_spec=producer)
                if source == "inline"
                else ScriptInput(
                    name="data",
                    revision_id=manager._provenance_revisions.add(scan, producer),
                )
            )
            spec = script(
                ScriptCodeOperation(label="Transpose", code="derived = data.T"),
                start_label="Scan",
                active_name="derived",
                primary_input="data",
                script_inputs=(item,),
            )
        manager.add_imagetool(
            itool(scan.T, manager=False, execute=False),
            show=False,
            provenance_spec=spec,
        )
        tools = ToolsNamespace(manager)
        tools[0].replace(tools[0] + 1)
        uid = manager._node_for_target(0).uid
        for reopened in (False, True):
            if reopened:
                _reopen_history(manager, 0, tmp_path / "replaced.itws")
            modified = scan * 3
            modified.to_netcdf(path, engine="h5netcdf")
            graph = manager._operations.graph
            xr.testing.assert_allclose(graph.data(graph.refresh(uid)), scan.T + 1)
            select_tools(manager, [0])
            manager.reload_selected()
            xr.testing.assert_allclose(tools[0].data, modified.T + 1)
            scan = modified


@pytest.mark.parametrize("saved", [True, False], ids=["saved-scan", "path-only"])
def test_refresh_combines_a_live_input_with_the_recorded_scan(
    manager_context, tmp_path, saved
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from tests.interactive.imagetool.manager.helpers import legacy_script_inputs

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        manager.add_imagetool(itool(scan * 4, manager=False, execute=False), show=False)
        producer = _manager_replay_file_spec(path)
        file_input = (
            ScriptInput(
                name="scan",
                revision_id=manager._provenance_revisions.add(scan, producer),
            )
            if saved
            else ScriptInput(name="scan", provenance_spec=producer)
        )
        (live,) = legacy_script_inputs(manager, (0,))
        spec = script(
            ScriptCodeOperation(label="Sum", code="derived = data_0 + scan"),
            start_label="Sum",
            active_name="derived",
            script_inputs=(live, file_input),
        )
        manager.add_imagetool(
            itool(scan * 5, manager=False, execute=False),
            show=False,
            provenance_spec=spec,
        )
        tools[1].replace(tools[1] + 1)
        uid = manager._node_for_target(1).uid
        for reopened in (False, True):
            if reopened:
                _reopen_history(manager, 1, tmp_path / "sum.itws")
            live_scan = scan * 6
            tools[0].replace(live_scan)
            changed = scan * 3
            changed.to_netcdf(path, engine="h5netcdf")
            graph = manager._operations.graph
            if saved or reopened:
                graph.refresh(uid)
                xr.testing.assert_identical(tools[1].data, live_scan + scan + 1)
            else:
                before = graph.current_revision(uid)
                with pytest.raises(ValueError, match="Reload"):
                    graph.refresh(uid)
                assert graph.current_revision(uid) == before
                xr.testing.assert_identical(tools[1].data, scan * 5 + 1)
            graph.reload(uid)
            xr.testing.assert_identical(tools[1].data, live_scan + changed + 1)
            scan = changed


@pytest.mark.parametrize("replace", [False, True], ids=["script", "replaced"])
def test_script_reloads_a_closed_file_independently(
    manager_context, qtbot, tmp_path, monkeypatch, replace
):
    def result(data):
        return data * 2 + 1 if replace else data * 2

    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        tools, scan, changed, reads = _open_mixed_sum(manager, qtbot, monkeypatch, path)
        if replace:
            tools[1].replace(tools[1] + 1)
        uid = manager._node_for_target(1).uid
        manager.remove_imagetool(0)
        manager._flush_idle_work(force=True)
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _: "replace",
        )
        graph = manager._operations.graph
        assert manager._operations.update(uid, reload=True)
        assert reads == [str(path)]
        assert not graph.followed_entries(uid)
        xr.testing.assert_identical(tools[1].data, result(changed))
        xr.testing.assert_identical(tools[2].data, scan * 3)

        _reopen_history(manager, 1, tmp_path / "closed.itws")
        graph = manager._operations.graph
        updated = changed * 5
        updated.to_netcdf(path, engine="h5netcdf")
        xr.testing.assert_identical(graph.data(graph.refresh(uid)), result(changed))
        xr.testing.assert_identical(graph.data(graph.reload(uid)), result(updated))
        xr.testing.assert_identical(tools[2].data, scan * 3)


@pytest.mark.parametrize("replace", [False, True], ids=["script", "replaced"])
def test_reload_in_new_window_preserves_review_without_approving_an_import(
    manager_context, qtbot, tmp_path, monkeypatch, unsigned_console_workspace, replace
):
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        tools, scan, changed, _ = _open_mixed_sum(manager, qtbot, monkeypatch, path)
        index = show_legacy_script_result(
            manager,
            scan * 4,
            (1,),
            operation_label="Double again",
            operation_code="derived = data_1 * 2",
        )
        if replace:
            tools[index].replace(tools[index] + 1)
        workspace = manager._workspace_controller
        reviewed = current_workspace_code_trust_manifest(manager)
        assert workspace.loading._load_workspace_file(
            unsigned_console_workspace,
            replace=False,
            associate=False,
            mark_dirty=True,
            select=False,
        )
        paused = tuple(
            entry
            for entry in current_workspace_code_trust_manifest(manager).entries
            if entry not in reviewed.entries
        )
        assert paused
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _: "new",
        )
        fork = manager.ntools
        manager.tree_view.clearSelection()
        select_tools(manager, [index])
        manager.reload_selected()
        uid = manager._node_for_target(fork).uid
        updated = changed * 5
        updated.to_netcdf(path, engine="h5netcdf")
        assert manager._operations.update(uid, reload=True)
        expected = updated * 4 + 1 if replace else updated * 4
        xr.testing.assert_identical(tools[fork].data, expected)
        xr.testing.assert_identical(tools[0].data, scan)
        assert workspace.issue_code_execution_capability(paused) is None


@pytest.mark.parametrize(
    ("index", "replace", "factor"),
    [(1, False, 2), (1, True, 2), (2, False, 3), (4, False, 8), (3, True, 4)],
    ids=["script", "replaced", "shared-file", "chain", "replaced-chain"],
)
def test_reload_in_new_window_retains_the_script_and_its_own_file(
    manager_context, qtbot, tmp_path, monkeypatch, index, replace, factor
):
    def result(data):
        return data * factor + 1 if replace else data * factor

    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        tools, scan, changed, reads = _open_mixed_sum(manager, qtbot, monkeypatch, path)
        # The final script can be several steps beyond the last open graph input.
        parent = 1
        for _ in range(3, index + 1):
            parent = show_legacy_script_result(
                manager,
                tools[parent].data * 2,
                (parent,),
                operation_label="Double again",
                operation_code=f"derived = data_{parent} * 2",
            )
        if replace:
            tools[index].replace(tools[index] + 1)
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _: "new",
        )
        fork = manager.ntools
        manager.tree_view.clearSelection()
        select_tools(manager, [index])
        manager.reload_selected()
        assert manager.ntools == fork + 1
        assert reads == [str(path)]
        uid = manager._node_for_target(fork).uid
        expected = result(changed)
        xr.testing.assert_identical(tools[fork].data, expected)
        assert not manager._operations.graph.followed_entries(uid)
        _reopen_history(manager, fork, tmp_path / "fork.itws")

        updated = changed * 5
        updated.to_netcdf(path, engine="h5netcdf")
        graph = manager._operations.graph
        xr.testing.assert_identical(graph.data(graph.refresh(uid)), expected)
        manager.reload_selected()
        xr.testing.assert_identical(tools[fork].data, result(updated))
        xr.testing.assert_identical(tools[0].data, scan)
        xr.testing.assert_identical(tools[2].data, scan * 3)
        assert not graph.followed_entries(uid)


@pytest.mark.parametrize("choice", ["cancel", "new"])
def test_graph_reload_shares_file_with_legacy_script(
    manager_context, qtbot, tmp_path, monkeypatch, choice
):
    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        tools, scan, changed, reads = _open_mixed_sum(manager, qtbot, monkeypatch, path)
        graph = manager._operations.graph
        nodes = [manager._node_for_target(i) for i in range(3)]
        source, legacy, output = nodes
        assert manager._operations.update(output.uid)
        assert not reads
        xr.testing.assert_equal(output.slicer_area.displayed_data, scan * 3)
        before = _mixed_update_state(manager, nodes)
        saved_revisions = graph.revision_ids, manager._provenance_revisions.revision_ids
        prompts = []
        decision = choice

        def choose(details):
            # If the Manager prompts separately for a prerequisite, allow
            # that step so we reach the decision about the final result.
            names = {name for name, _ in details}
            prompts.append((names, _mixed_update_state(manager, nodes)))
            return decision if output.display_text in names else "replace"

        monkeypatch.setattr(
            manager._lineage_controller, "_prompt_incompatible_reload_commit", choose
        )
        published = set()
        assert manager._operations.update(
            output.uid, reload=True, reloaded_uids=published
        ) == (choice == "new")
        assert reads == [str(path)]
        assert _mixed_update_state(manager, nodes) == before
        assert prompts == [({node.display_text for node in nodes}, before)]
        assert not published.intersection(node.uid for node in nodes)
        for factor, node in enumerate(nodes, 1):
            xr.testing.assert_equal(node.slicer_area.displayed_data, scan * factor)
        if choice == "cancel":
            assert manager.ntools == 3
            assert (
                graph.revision_ids,
                manager._provenance_revisions.revision_ids,
            ) == saved_revisions
        else:
            assert manager.ntools == 4
            fork = manager._node_for_target(3)
            assert not graph.followed_entries(fork.uid)
            xr.testing.assert_equal(fork.slicer_area.displayed_data, changed * 3)
            # The original windows still contain the old values. The fork
            # must use its own file revision and saved script result.
            assert manager._operations.update(fork.uid)
            xr.testing.assert_equal(fork.slicer_area.displayed_data, changed * 3)
            assert _mixed_update_state(manager, nodes) == before
            assert reads == [str(path)]

        decision = "replace"
        assert manager._operations.update(
            output.uid, reload=True, reloaded_uids=published
        )
        assert reads == [str(path), str(path)]
        assert published.issuperset(node.uid for node in nodes)
        xr.testing.assert_equal(source.slicer_area.displayed_data, changed)
        xr.testing.assert_equal(output.slicer_area.displayed_data, changed * 3)
        xr.testing.assert_equal(legacy.slicer_area.displayed_data, changed * 2)
        assert not any(graph.is_stale(node.uid) for node in nodes)

        def check_inputs(expected=changed):
            QtWidgets.QApplication.processEvents()
            wait_for_idle_work(qtbot, manager)
            assert manager.dependency_status_for_uid(legacy.uid) == "current"
            assert manager.dependency_status_for_uid(output.uid) == "current"
            (item,) = legacy.provenance_spec.replay_inputs
            assert item.revision_id == graph.current_revision(source.uid)
            # A graph revision identifies the input even after its window closes.
            assert item.node_snapshot_token is None
            xr.testing.assert_equal(graph.data(item.revision_id), expected)

        check_inputs()
        if choice == "cancel":
            return

        workspace = tmp_path / "mixed.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        source, legacy, output, fork = (manager._node_for_target(i) for i in range(4))
        check_inputs()
        # Changing the original scan updates only its live consumers.
        latest = changed + 100
        tools[0].replace(latest)
        qtbot.wait_until(lambda: graph.is_stale(output.uid))
        assert not graph.is_stale(fork.uid)
        assert manager._operations.update(output.uid)
        check_inputs(latest)
        xr.testing.assert_equal(legacy.slicer_area.displayed_data, latest * 2)
        xr.testing.assert_equal(output.slicer_area.displayed_data, latest * 3)
        assert manager._operations.update(fork.uid)
        assert not graph.followed_entries(fork.uid)
        xr.testing.assert_equal(fork.slicer_area.displayed_data, changed * 3)

        copied = []
        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("The new branch can reload its own scan."),
        )
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        manager._set_metadata_node(fork)
        manager._metadata_copy_full_action.trigger()
        replay = _exec_generated_code(copied.pop(), {})
        xr.testing.assert_equal(
            replay[manager._operations.output_name(fork.uid)], changed * 3
        )


@pytest.mark.parametrize("select_script", [True, False])
def test_grouped_reload_stages_shared_script_with_both_results(
    manager_context, qtbot, tmp_path, monkeypatch, select_script
):
    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        tools, scan, changed, reads = _open_mixed_sum(manager, qtbot, monkeypatch, path)
        tools.itool(tools[1] * 2, manager=True, execute=False)
        nodes = [manager._node_for_target(i) for i in range(4)]
        source, doubled, total, quadrupled = nodes
        graph = manager._operations.graph
        assert graph.followed_entries(total.uid) == {doubled.uid, source.uid}
        assert graph.followed_entries(quadrupled.uid) == {doubled.uid}
        before = _mixed_update_state(manager, nodes)
        store = manager._provenance_revisions
        revisions = graph.revision_ids, store.revision_ids
        names = {node.display_text for node in nodes}
        prompts = []

        def choose(details):
            affected = {name for name, _ in details}
            prompts.append((affected, _mixed_update_state(manager, nodes)))
            return choice if quadrupled.display_text in affected else "replace"

        monkeypatch.setattr(
            manager._lineage_controller, "_prompt_incompatible_reload_commit", choose
        )
        # Leave the file unselected. Open as New must fork the selected
        # script or, if only its two results are selected, both results.
        selected = [total.index, quadrupled.index]
        if select_script:
            selected.insert(0, doubled.index)
        for choice in ("cancel", "new", "replace"):
            manager.tree_view.clearSelection()
            select_tools(manager, selected)
            manager.reload_selected()
            QtWidgets.QApplication.processEvents()
            assert reads == [str(path)]
            assert prompts == [(names, before)]
            reads.clear()
            prompts.clear()
            if choice != "replace":
                assert _mixed_update_state(manager, nodes) == before
            for factor, node in enumerate(nodes, 1):
                expected = changed if choice == "replace" else scan
                xr.testing.assert_equal(
                    node.slicer_area.displayed_data, expected * factor
                )
            if choice == "cancel":
                assert manager.ntools == 4
                assert (graph.revision_ids, store.revision_ids) == revisions
                continue
            if not select_script:
                assert manager.ntools == 6
                for index, factor in [(4, 3), (5, 4)]:
                    fork = manager._node_for_target(index)
                    assert not graph.followed_entries(fork.uid)
                    xr.testing.assert_equal(
                        fork.slicer_area.displayed_data, changed * factor
                    )
                continue
            assert manager.ntools == 5
            fork = manager._node_for_target(4)
            xr.testing.assert_equal(fork.slicer_area.displayed_data, changed * 2)
            (recorded,) = fork.provenance_spec.replay_inputs
            assert recorded.node_uid is None
            assert not graph.followed_entries(fork.uid)
            assert recorded.revision_id != graph.current_revision(source.uid)
            xr.testing.assert_equal(store.resolve_data(recorded.revision_id), changed)

        assert not any(graph.is_stale(node.uid) for node in nodes)
        assert all(
            manager.dependency_status_for_uid(node.uid) == "current"
            for node in nodes[1:]
        )


@pytest.mark.parametrize("failure", ["install", "provenance"])
def test_graph_refresh_through_legacy_script_with_stale_input(
    manager_context, qtbot, monkeypatch, failure
):
    from erlab.interactive._code_trust._application import save_document_trust
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        script_index = show_legacy_script_result(
            manager,
            data * 4,
            (1,),
            operation_label="Double",
            operation_code="derived = data_1 * 2",
        )
        tools.itool(tools[script_index] + 3, manager=True, execute=False)
        graph = manager._operations.graph
        nodes = [manager._node_for_target(i) for i in range(4)]
        source, intermediate, legacy, output = nodes
        tools[0].replace(data + 10)
        qtbot.wait_until(lambda: graph.is_stale(output.uid))
        assert graph.is_stale(intermediate.uid)
        assert graph.is_stale(legacy.uid)

        controller = manager._workspace_controller
        if failure == "provenance":
            # A signed workspace checks the edited manifest on context exit.
            signed, stored = save_document_trust(
                manager._workspace_state.code_trust,
                current_workspace_code_trust_manifest(manager),
            )
            assert stored
            controller._set_workspace_code_trust(signed)
        trust = manager._workspace_state.code_trust
        before = _mixed_update_state(manager, nodes)
        store = manager._provenance_revisions
        revisions = graph.revision_ids, store.revision_ids
        old_inputs = legacy.provenance_spec.replay_inputs
        adopt = store.adopt_result

        def fail_after_install(*_args, **_kwargs):
            xr.testing.assert_equal(legacy.slicer_area.displayed_data, (data + 10) * 4)
            xr.testing.assert_equal(
                output.slicer_area.displayed_data, (data + 10) * 4 + 3
            )
            raise OSError("Failed to install the last result")

        def fail_last_row(revision_id, array, spec, owner, **kwargs):
            adopt(revision_id, array, spec, owner, **kwargs)
            if owner == output.uid:
                fail_after_install()

        with monkeypatch.context() as patch:
            if failure == "provenance":
                patch.setattr(
                    controller, "_commit_provenance_change", fail_after_install
                )
            else:
                patch.setattr(store, "adopt_result", fail_last_row)
            with pytest.raises(OSError, match="last result"):
                graph.refresh(output.uid)

        QtWidgets.QApplication.processEvents()
        assert manager._workspace_state.code_trust == trust
        assert _mixed_update_state(manager, nodes) == before
        assert (graph.revision_ids, store.revision_ids) == revisions
        assert legacy.provenance_spec.replay_inputs == old_inputs
        xr.testing.assert_equal(store.resolve_data(old_inputs[0].revision_id), data * 2)
        xr.testing.assert_equal(
            tools.checkpoint(graph.current_revision(legacy.uid)), data * 4
        )
        xr.testing.assert_equal(source.slicer_area.displayed_data, data + 10)
        xr.testing.assert_equal(intermediate.slicer_area.displayed_data, data * 2)
        xr.testing.assert_equal(legacy.slicer_area.displayed_data, data * 4)
        xr.testing.assert_equal(output.slicer_area.displayed_data, data * 4 + 3)

        assert manager._operations.update(output.uid, reload=False)
        xr.testing.assert_equal(
            intermediate.slicer_area.displayed_data, (data + 10) * 2
        )
        xr.testing.assert_equal(legacy.slicer_area.displayed_data, (data + 10) * 4)
        xr.testing.assert_equal(output.slicer_area.displayed_data, (data + 10) * 4 + 3)
        assert not graph.is_stale(output.uid)
        assert not graph.is_stale(legacy.uid)
        assert not graph.is_stale(intermediate.uid)


@pytest.mark.parametrize("command", ["refresh", "reload"])
def test_failed_update_through_legacy_script_retains_stale_inputs(
    manager_context, qtbot, tmp_path, monkeypatch, command
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(60.0).reshape(3, 4, 5), dims=("x", "y", "z"))
    path = tmp_path / "scale.nc"
    xr.full_like(scan.isel(x=0, drop=True), 2).to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        open_netcdf_scans(qtbot, manager, [path])
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * tools[1], manager=True, execute=False)
        script_index = show_legacy_script_result(
            manager,
            scan * 4,
            (2,),
            operation_label="Double",
            operation_code="derived = data_2 * 2",
        )
        tools.itool(tools[script_index].isel(x=2), manager=True, execute=False)
        nodes = [manager._node_for_target(i) for i in range(5)]
        source, scale, intermediate, legacy, output = nodes
        graph = manager._operations.graph
        # The first two calculations still work. Only the final cut is invalid.
        short = (scan + 10).isel(x=slice(2))
        tools[0].replace(short)
        qtbot.wait_until(lambda: graph.is_stale(output.uid))
        assert not graph.is_stale(scale.uid)
        assert all(graph.is_stale(node.uid) for node in nodes[2:])
        before = _mixed_update_state(manager, nodes)
        saved_revisions = graph.revision_ids, manager._provenance_revisions.revision_ids
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _: "replace",
        )
        with pytest.raises(IndexError):
            getattr(graph, command)(output.uid)
        assert _mixed_update_state(manager, nodes) == before
        assert (
            graph.revision_ids,
            manager._provenance_revisions.revision_ids,
        ) == saved_revisions
        xr.testing.assert_equal(source.slicer_area.displayed_data, short)
        xr.testing.assert_equal(intermediate.slicer_area.displayed_data, scan * 2)
        xr.testing.assert_equal(legacy.slicer_area.displayed_data, scan * 4)
        xr.testing.assert_equal(output.slicer_area.displayed_data, (scan * 4).isel(x=2))

        changed = scan + 20
        tools[0].replace(changed)
        assert manager._operations.update(output.uid, reload=command == "reload")
        xr.testing.assert_equal(intermediate.slicer_area.displayed_data, changed * 2)
        xr.testing.assert_equal(legacy.slicer_area.displayed_data, changed * 4)
        xr.testing.assert_equal(
            output.slicer_area.displayed_data, (changed * 4).isel(x=2)
        )
        assert not any(graph.is_stale(node.uid) for node in nodes)


def test_scan_updates_selected_inputs_without_repainting_stale_followers(
    manager_context,
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        for scan in (data, data + 10):
            manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] - tools[1], manager=True, execute=False)
        output = manager._node_for_target(2)
        select_tools(manager, [output.index])
        manager._flush_idle_work(force=True)
        page = manager.metadata_provenance_page
        model = manager.tree_view._model
        row = model._row_index(output.uid).row()
        repaints = []

        def record(top, bottom, *_args):
            if not top.parent().isValid():
                repaints.extend(range(top.row(), bottom.row() + 1))

        def replace(index, scan):
            tools[index].replace(scan)
            manager._flush_idle_work(key_prefix=("snapshot-token-refresh",), force=True)
            manager._flush_idle_work(force=True)

        model.dataChanged.connect(record)
        replace(0, data + 1)
        assert row in repaints
        assert output.source_state == "stale"
        first = page.sources.text()
        repaints.clear()
        replace(1, data + 11)
        assert page.sources.text() != first
        assert output.source_state == "stale"
        assert row not in repaints


def test_input_details_and_dependents_follow_a_pending_rebind(
    manager_context, tmp_path
):
    from erlab._provenance import Recipe
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        for scan in (data, data + 10, data + 20):
            manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] - tools[1], manager=True, execute=False)
        graph = manager._operations.graph
        source, previous, alternate, output = (
            manager._node_for_target(i) for i in range(4)
        )
        assert output.uid in graph.followers(previous.uid)
        manager._operations.observe(alternate)
        application = graph.revision(graph.current_revision(output.uid)).producer
        graph.set_recipe(
            output.uid,
            Recipe.bind(
                application.operation, Follow(source.uid), other=Follow(alternate.uid)
            ),
        )

        def check(first_index):
            source, previous, alternate, output = (
                manager._node_for_target(first_index + i) for i in range(4)
            )
            graph = manager._operations.graph
            uid = output.uid
            assert graph.dependency_status(uid) == "changed"
            assert uid not in graph.followers(previous.uid)
            assert uid in graph.followers(alternate.uid)
            assert graph.depends_on(uid, alternate.uid)
            assert not graph.depends_on(uid, previous.uid)
            assert graph.live_sources(uid) == (source.uid, alternate.uid)
            history = manager._operations.history_spec(output)
            primary, other = history.replay_inputs
            assert (primary.node_uid, other.node_uid) == (source.uid, previous.uid)
            assert other.revision_id == graph.current_revision(previous.uid)
            manager._set_metadata_node(output)
            assert (
                f"ImageTool {alternate.index}"
                in manager.dependency_input_summary_for_uid(uid)
            )
            page = manager.metadata_provenance_page
            assert alternate.uid in page.sources.text()
            assert previous.uid in page.sources.text()
            assert graph.current_revision(alternate.uid)[:8] not in page.sources.text()
            rows = manager._details_panel._current_derivation_display_rows(output)
            assert any(
                child.revision_id == graph.current_revision(previous.uid)
                for row in rows
                for child in row.children
            )
            xr.testing.assert_equal(
                output.data_for_role("displayed"), data - (data + 10)
            )
            return output

        check(0)
        path = tmp_path / "pending.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=False, associate=False, mark_dirty=True, select=False
        )
        imported = check(4)
        assert manager._operations.update(imported.uid)
        xr.testing.assert_equal(imported.data_for_role("displayed"), data - (data + 20))
        check(0)


def test_dependency_index_and_cycles_follow_recipes_without_expanding_input_details(
    manager_context, monkeypatch
):
    from erlab._provenance import Recipe
    from erlab.interactive.imagetool.manager._node_change import _ManagedNodeChange

    scan = xr.DataArray(np.arange(16.0).reshape(4, 4), dims=("x", "y"))

    def window(data):
        return itool(data, manager=False, execute=False)

    with manager_context() as manager:
        for data in (scan, scan + 10):
            manager.add_imagetool(window(data), show=False)
        parent, alternate = (manager._node_for_target(i) for i in (0, 1))
        child = manager.add_imagetool_child(
            window(scan), parent.index, show=False, source_spec=full_data()
        )
        legacy = manager.add_imagetool_child(
            window(scan), child, show=False, source_spec=full_data()
        )
        rows = IselOperation(kwargs={"x": slice(1, 3)})
        result = manager._operations.submit(
            rows,
            {"data": Follow(child)},
            then=(IselOperation(kwargs={"y": slice(0, 2)}),),
            placement="detach",
            output_name="cut",
        )
        graph = manager._operations.graph
        assert isinstance(graph.entry(result).recipe.inputs[0][1], EarlierStep)
        assert graph.depends_on(result, parent.uid)

        # The pending recipe takes over before the displayed child is replaced.
        manager._operations.observe(alternate)
        accepted = graph.current_revision(child)
        graph.set_recipe(child, Recipe.bind(rows, Follow(alternate.uid)))
        assert graph.current_revision(child) == accepted
        assert graph.declared_selection(child) is None
        assert graph.followed_entries(child) == {alternate.uid}
        assert manager._child_node(legacy).source_state == "stale"
        graph.set_checkpoint_stale(parent.uid, stale=True, unavailable=True)
        assert manager._child_node(legacy).source_state == "stale"
        manager._flush_idle_work(force=True)

        def unexpected_details(*args, **kwargs):
            pytest.fail("Dependency lookups requested the per-slot input details")

        with monkeypatch.context() as patch:
            patch.setattr(graph, "input_bindings", unexpected_details)
            patch.setattr(parent, "current_source_data", unexpected_details)
            manager._refresh_dependency_dependents(parent.uid)
            assert graph.followers(child) == (legacy, result)
            assert graph.live_sources(result) == (child,)
            assert graph.declared_inputs(result) == ()
            manager._tool_graph.notify_node_change(
                result, _ManagedNodeChange.PROVENANCE_DISPLAY
            )
            manager._flush_managed_node_change(result)
            assert graph.followers(alternate.uid) == (child,)
            assert graph.depends_on(result, alternate.uid)
            assert not graph.depends_on(result, parent.uid)

        manager._operations.observe(parent)
        graph.set_recipe(child, Recipe.bind(rows, Follow(parent.uid)))
        late_child = manager.add_imagetool_child(
            window(scan), child, show=False, source_spec=full_data()
        )
        assert graph.is_stale(late_child)
        assert manager._child_node(late_child).source_state == "stale"


def test_closed_grid_reload_checks_child_before_publishing_selection(
    manager_context, qtbot, tmp_path, monkeypatch
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        coords={"x": np.arange(3.0), "y": np.arange(4.0)},
        name="scan",
    )
    grid = scan.isel(x=[0, 2]).rename("grid")
    path = tmp_path / "grid.h5"
    grid.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        handler = _MultiFileHandler(
            manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
        )
        with qtbot.waitSignal(handler.sigFinished):
            handler.start()
        source, target = (manager._node_for_target(i) for i in (0, 1))
        dialog = InterpolationDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.target_tabs.setCurrentIndex(1)
        dialog.target_tool_selector.set_current_uid(target.uid)
        dialog.accept()
        (uid,) = source._childtool_indices
        graph = manager._operations.graph
        saved_grid = graph.current_revision(target.uid)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        other = manager._node_for_target(2)
        previous = graph.current_revision(other.uid)
        manager.remove_imagetool(1)
        path.unlink()
        changed = (scan + 10).rename("scan")
        source.slicer_area.replace_source_data(changed)
        node = manager._child_node(uid)
        manager.tree_view.clearSelection()
        select_tools(manager, [other.index])
        select_child_tool(manager, uid)
        manager._update_actions()
        manager._set_metadata_node(node)
        lineage = manager._lineage_controller
        problem = graph.reload_problem(node.uid)
        assert problem is not None
        assert path.name in problem
        assert node.slicer_area._reload_unavailable_reason() == problem
        assert not node.reloadable
        # The other selection only has an in-memory input.
        assert not manager.reload_action.isVisible()
        assert manager.dependency_status_tooltip_for_uid(uid)
        assert saved_grid[:8] not in manager.metadata_provenance_page.sources.text()
        assert manager.dependency_status_for_uid(uid) == "missing"
        assert manager._operations.graph.dependency_status(uid) == "missing"
        problems = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "_show_reload_unavailable_dialog",
            lambda _, reason: problems.append(reason),
        )
        before = graph.current_revision(uid)
        manager.reload_selected()
        assert problems == [problem]
        assert graph.current_revision(uid) == before
        assert graph.current_revision(other.uid) == previous
        item = lineage._script_input_for_node(node, name="cut")
        assert (
            manager._operations.graph.plan_inputs(
                (item,), mode="reload"
            ).unavailable_reason
            == problem
        )
        assert uid in graph.plan_inputs((item,)).live_uids
        manager.metadata_provenance_page.update_button.click()
        xr.testing.assert_identical(
            node.slicer_area.displayed_data, changed.interp_like(grid)
        )
        assert graph.input_ready(node.uid)
        new_grid = grid.assign_coords(x=[0.5, 1.5])
        new_grid.to_netcdf(path, engine="h5netcdf")
        assert node.reloadable
        assert graph.reload_problem(node.uid) is None
        monkeypatch.setattr(
            lineage, "_prompt_incompatible_reload_commit", lambda _: "replace"
        )
        assert manager._operations.update(uid, reload=True)
        xr.testing.assert_identical(
            node.slicer_area.displayed_data, changed.interp_like(new_grid)
        )
        assert manager.dependency_status_for_uid(uid) == "current"


def test_console_mixed_revisions_refresh_after_workspace_restore(
    manager_context, test_data, tmp_path, monkeypatch
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = test_data.astype(np.float64)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        earlier = tools[0] * 2
        tools[0].replace(scan + 10)
        tools.itool(tools[0] - earlier, manager=True, execute=False)

        graph = manager._operations.graph
        source, result = (manager._node_for_target(i).uid for i in (0, 1))
        assert graph.has_recorded_derivation(result)
        subtraction = graph.revision(graph.current_revision(result)).producer
        assert isinstance(subtraction, Application)
        assert subtraction.operation.symbol == "-"
        current = graph.current_revision(source)
        assert subtraction.revisions_by_slot()["data"] == current
        origin, key = subtraction.operands[1]
        assert origin.slot == "other"
        product = graph.revision(key).producer
        assert isinstance(product, Application)
        assert product.operation.symbol == "*"
        old = product.operands[0][1]
        assert old != current
        xr.testing.assert_identical(tools.checkpoint(old), scan)
        assert not graph.is_stale(result)

        tools[0].replace(scan + 20)
        workspace = tmp_path / "console.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        assert graph.is_stale(result)
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)

        def check(expected):
            node = manager._node_for_target(result)
            xr.testing.assert_identical(node.slicer_area.displayed_data, expected)
            inputs = {}

            def checkpoint(key, _reserved):
                name = f"scan_{len(inputs)}"
                inputs[name] = tools.checkpoint(key)
                return name

            monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
            manager._set_metadata_node(node)
            manager._metadata_copy_full_action.trigger()
            assert len(inputs) == 2
            replay = _exec_generated_code(copied.pop(), inputs)
            xr.testing.assert_identical(
                replay[manager._operations.output_name(result)], expected
            )

        check((scan + 10) - scan * 2)
        assert manager._operations.update(result)
        assert not graph.is_stale(result)
        check((scan + 20) - scan * 2)


@pytest.mark.parametrize("closed", [False, True])
def test_console_delayed_qshow_replaces_window(manager_context, test_data, closed):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = test_data.astype(np.float64)
    with manager_context() as manager:
        for data in (scan + 5, scan):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        window = manager.get_imagetool(0)
        target, source = (manager._node_for_target(i).uid for i in (0, 1))
        calculation = tools[1] + 1
        tools[1].replace(scan + 10)
        if closed:
            manager.remove_imagetool(1)
        calculation.qshow(manager=True, replace=0, execute=False)
        assert manager.ntools == (1 if closed else 2)
        assert manager.get_imagetool(0) is window
        xr.testing.assert_identical(window.slicer_area.displayed_data, scan + 1)
        graph = manager._operations.graph
        assert graph.has_recorded_derivation(target)
        assert graph.followed_entries(target) == (set() if closed else {source})
        assert graph.is_stale(target) is not closed
        if not closed:
            assert manager.dependency_status_for_uid(target) == "changed"
            assert manager._operations.update(target)
            assert manager.dependency_status_for_uid(target) == "current"
            xr.testing.assert_identical(window.slicer_area.displayed_data, scan + 11)


def test_console_concat_keeps_repeated_inputs(manager_context, test_data):
    from erlab.interactive.imagetool.manager._console import (
        ToolsNamespace,
        _resolve_console_namespace,
    )

    scan = test_data.astype(np.float64)
    with manager_context() as manager:
        for data in (scan, scan + 5):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        console_xr = _resolve_console_namespace({"xr": xr})["xr"]
        stack = console_xr.concat([tools[0], tools[1], tools[0]], dim="scan")
        tools.itool(stack, manager=True, execute=False)
        graph = manager._operations.graph
        first, second, result = (manager._node_for_target(i).uid for i in (0, 1, 2))
        assert graph.has_recorded_derivation(result)
        application = graph.revision(graph.current_revision(result)).producer
        assert isinstance(application, Application)
        a, b = graph.current_revision(first), graph.current_revision(second)
        assert tuple(application.revisions_by_slot().items()) == (
            ("data", a),
            ("other_0", b),
            ("other_1", a),
        )
        history = manager._provenance_revisions.recorded_spec(
            graph.current_revision(result)
        )
        assert tuple(
            (item.name, item.revision_id) for item in history.replay_inputs
        ) == tuple(application.revisions_by_slot().items())
        assert history.steps[0].input_bindings == {
            "other_0": "other_0",
            "other_1": "other_1",
        }
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            xr.concat([scan, scan + 5, scan], dim=xr.IndexVariable("scan", [0, 1, 2])),
        )


def test_console_replacement_keeps_live_dependencies_of_its_previous_revision(
    manager_context,
) -> None:
    from erlab._provenance._operations import InterpolationFromInputOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [0, 1], "y": [0, 1, 2]},
    )

    def window(data):
        return itool(data, manager=False, execute=False)

    with manager_context() as manager:
        source, grid = [
            manager._node_for_target(manager.add_imagetool(window(data), show=False))
            for data in (scan, scan.assign_coords(y=[0.0, 0.5, 2.0]))
        ]

        def interpolate(primary):
            return manager._node_for_target(
                manager._operations.submit(
                    InterpolationFromInputOperation(),
                    {
                        "data": Follow(primary.uid, "displayed"),
                        "target": Follow(grid.uid, "displayed"),
                    },
                    placement="detach",
                    output_name="interpolated",
                )
            )

        previous = interpolate(source)
        result = interpolate(previous)
        tools = ToolsNamespace(manager)
        tools[previous.index].data = tools[result.index]
        graph = manager._operations.graph
        assert graph.followed_entries(previous.uid) == {source.uid, grid.uid}
        assert graph.followed_entries(result.uid) == {previous.uid, grid.uid}
        changed = scan + 10
        tools[source.index].replace(changed)
        assert graph.is_stale(previous.uid)
        assert graph.is_stale(result.uid)
        assert manager._operations.update(previous.uid)
        expected = changed.interp_like(tools[grid.index].data)
        xr.testing.assert_identical(tools[previous.index].data, expected)
        assert not graph.is_stale(previous.uid)
        assert graph.is_stale(result.uid)


def test_tool_refresh_after_rebinding_leaves_its_tree_parent_alone(manager_context):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        for values in (scan, scan + 10):
            manager.add_imagetool(
                itool(values, manager=False, execute=False), show=False
            )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        tree_parent = manager._node_for_target(2)
        tool = _ManagedUnaryTool(scan * 2)
        uid = manager.add_childtool(tool, script_inputs={"data": 2}, show=False)
        other = manager._node_for_target(1)
        controller = manager._lineage_controller
        tool.set_script_inputs(
            (
                controller._script_input_for_node(
                    other, name="data", data_role="source"
                ),
            ),
            primary_input="data",
            state="stale",
        )
        tools[0].replace(scan + 20)
        manager._flush_idle_work(force=True)
        graph = manager._operations.graph
        assert manager._child_node(uid).parent_uid == tree_parent.uid
        assert graph.live_sources(uid) == (other.uid,)
        assert graph.is_stale(tree_parent.uid)
        assert controller._refresh_source_chain_to_uid(uid)
        xr.testing.assert_identical(tool.tool_data, scan + 10)
        assert graph.is_stale(tree_parent.uid)
        xr.testing.assert_identical(tree_parent.current_public_data(), scan * 2)


def test_nesting_does_not_capture_an_unrelated_parent(manager_context):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))

    def window(values):
        return itool(values, manager=False, execute=False)

    with manager_context() as manager:
        source, parent = [
            manager._node_for_target(manager.add_imagetool(window(data), show=False))
            for data in (scan, scan + 10)
        ]
        before = parent.current_revision_id
        result = manager._operations.submit(
            AssignAttrsOperation(attrs={"sample": "a"}),
            {"data": Follow(source.uid)},
            placement="nest",
            destination=parent.uid,
            output_name="tagged",
        )
        assert manager._child_node(result).parent_uid == parent.uid
        assert manager._operations.graph.followed_entries(result) == {source.uid}
        assert parent.current_revision_id == before
        parent.slicer_area.replace_source_data(scan + 20)
        assert not manager._operations.graph.is_stale(result)


@pytest.mark.parametrize("placement", ["nest", "detach", "replace"])
def test_managed_submission_uses_shift_source_roles_and_explicit_destination(
    qtbot, manager_context, placement
):
    from erlab._provenance._operations import NormalizeOperation
    from erlab.analysis.transform import shift
    from erlab.interactive.imagetool.dialogs import ShiftDialog

    signal = xr.DataArray(
        10.0 + np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    offsets = xr.DataArray([0.0, 0.1, -0.1], dims="x", coords={"x": np.arange(3)})

    def window(array):
        return itool(array, manager=False, execute=False)

    with manager_context() as manager:
        source, offset = [
            manager._node_for_target(manager.add_imagetool(window(array), show=False))
            for array in (signal, offsets)
        ]
        source.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("eV",), mode="min")
        )
        offset.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min")
        )
        dialog = ShiftDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.shift_source_combo.setCurrentIndex(
            dialog.shift_source_combo.findData(dialog._SOURCE_MANAGER)
        )
        dialog.shift_tool_selector.set_current_uid(offset.uid)
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        reference = manager._child_node(source._childtool_indices[-1])
        expected = shift(signal, -offsets, along="eV")
        xr.testing.assert_identical(reference.slicer_area.displayed_data, expected)

        # Replace or nest at the second operand, preserving argument order.
        operands = {
            "data": Follow(source.uid, "source"),
            "shift": Follow(offset.uid, "source"),
        }
        graph = manager._operations.graph
        uid = manager._operations.submit(
            reference.provenance_spec.steps[0].operation,
            operands,
            placement=placement,
            destination=None if placement == "detach" else offset.uid,
            output_name="shifted",
        )
        output = manager._node_for_target(uid)
        xr.testing.assert_identical(output.slicer_area.displayed_data, expected)
        assert (uid == offset.uid) == (placement == "replace")
        assert output.parent_uid == (offset.uid if placement == "nest" else None)
        assert graph.revision(graph.current_revision(uid)).producer.revisions_by_slot()[
            "data"
        ] == graph.source_revision(source.uid)
        history = manager._operations.history_spec(output)
        primary, shift_input = history.replay_inputs
        assert primary.data_role == shift_input.data_role == "source"
        assert shift_input.follow_source == (placement != "replace")
        assert shift_input.node_uid == (None if placement == "replace" else offset.uid)
        assert history.steps[0].input_bindings == {"shift": shift_input.name}
        xr.testing.assert_identical(graph.data(shift_input.revision_id), offsets)
        # Clearing a display-only filter leaves the raw input unchanged.
        source.slicer_area.apply_filter_operation(None)
        assert not graph.is_stale(uid)
        xr.testing.assert_identical(graph.data(graph.refresh(uid)), expected)


@pytest.mark.parametrize("bound", [False, True])
def test_dependency_index_reads_editor_inputs_without_generating_code(
    manager_context, monkeypatch, bound
):
    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        tool = _ManagedUnaryTool(data)
        if bound:
            uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        else:
            uid = manager._actions_controller._register_childtool(
                tool, 0, input_nodes=None, show=False
            )

        monkeypatch.setattr(
            tool,
            "current_provenance_spec",
            lambda **_: pytest.fail("The input index asked the editor for code"),
        )
        graph = manager._operations.graph
        manager._operations.register_inputs(manager._node_for_target(uid))
        expected = (manager._node_for_target(0).uid,) if bound else ()
        assert graph.live_sources(uid) == expected


@pytest.mark.parametrize(
    "binding", ["live", "revision", "fallback", "following_revision"]
)
def test_graph_uses_live_sources_of_each_named_input(binding: str) -> None:
    recorded_revision = "old"
    nested = ScriptInput(
        name="nested", node_uid="fallback", node_snapshot_token=recorded_revision
    )
    fallback = script(
        start_label="Nested input", active_name="result", script_inputs=(nested,)
    )
    source = ScriptInput(
        name="data",
        node_uid="direct" if binding == "live" else None,
        revision_id="captured"
        if binding in {"revision", "following_revision"}
        else None,
        follow_source=binding != "revision",
        node_snapshot_token="old" if binding == "live" else None,
        provenance_spec=fallback.model_dump(mode="json"),
    )
    spec = script(
        start_label="Use input", active_name="result", script_inputs=(source,)
    )
    versions = {}
    graph = ProvenanceGraph(snapshot_token=lambda uid, role: versions.get(uid))
    graph.declare_inputs("owner", script_input_declarations(spec.replay_inputs))
    expected = {
        "live": ["direct"],
        "revision": [],
        "fallback": ["fallback"],
        "following_revision": ["fallback"],
    }[binding]
    assert graph.live_sources("owner") == tuple(expected)
    assert graph.dependency_status("owner") == ("missing" if expected else None)
    if expected:
        uid = expected[0]
        for token, status in (
            ("old", "current"),
            ("new", "changed"),
            (None, "missing"),
            ("new", "changed"),
        ):
            versions[uid] = token
            graph.source_changed(uid)
            assert graph.dependency_status("owner") == status


def test_script_input_dependency_refs_capture_boundaries() -> None:
    fallback = script(
        start_label="Use source",
        active_name="live",
        script_inputs=(
            ScriptInput(name="live", node_uid="source", data_role="source"),
        ),
    )
    root = ScriptInput(name="data", provenance_spec=fallback)
    refs = script_input_declarations((root,))
    assert [(ref.source.entry_id, ref.source.role) for ref in refs] == [
        ("source", "source")
    ]
    assert not script_input_declarations(
        (root.model_copy(update={"revision_id": "retained", "follow_source": False}),)
    )
    direct = root.model_copy(update={"node_uid": "direct", "revision_id": "retained"})
    assert [ref.source.entry_id for ref in script_input_declarations((direct,))] == [
        "direct"
    ]
    assert not script_input_declarations(
        (direct.model_copy(update={"follow_source": False}),)
    )


def test_dependency_cycle_detection_ignores_immutable_fallback() -> None:
    native = ProvenanceGraph()
    fallback = script(
        start_label="Use owner",
        active_name="result",
        script_inputs=(ScriptInput(name="owner", node_uid="owner"),),
    )
    source = ScriptInput(name="data", provenance_spec=fallback.model_dump(mode="json"))
    native.declare_inputs("child", script_input_declarations((source,)))
    assert native.depends_on("child", "owner")
    fixed = source.model_copy(
        update={"revision_id": "retained", "follow_source": False}
    )
    native.declare_inputs("child", script_input_declarations((fixed,)))
    assert not native.depends_on("child", "owner")


@pytest.mark.parametrize(
    "outcome", ["accept", "reject", "fail", "deferred", "abort", "rebind"]
)
def test_rebuilt_tool_input_captures_follow_adoption(
    qtbot, monkeypatch, manager_context, outcome: str
) -> None:
    class _TransactionTool(_ManagedUnaryTool):
        pending_data: xr.DataArray | None = None

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool | None:
            if outcome == "reject":
                return False
            if outcome == "fail":
                raise ValueError("stop")
            if outcome in {"deferred", "abort", "rebind"}:
                self.pending_data = inputs["data"]
                self._defer_source_refresh()
                return False
            return super().update_inputs(inputs)

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data), show=False
        )
        tool = _TransactionTool(data)
        uid = manager.add_childtool(tool, script_inputs={"data": index}, show=False)
        raw = manager._node_for_target(index).revision_id_for_role("source")
        fallback = script(
            start_label="Recorded input",
            primary_input="raw",
            active_name="raw",
            script_inputs=(
                ScriptInput(name="raw", revision_id=raw, follow_source=False),
            ),
        )
        binding = ScriptInput(name="data", data_role="source", provenance_spec=fallback)
        tool.set_script_inputs((binding,), primary_input="data")
        store = manager._provenance_revisions
        initial = store.revision_ids
        refreshed = manager._operations.update(uid)
        assert refreshed is (outcome == "accept")
        if outcome == "accept":
            captured = tool.script_inputs[0].revision_id
            assert captured is not None
            assert captured not in initial
            assert store.has_data(captured)
            xr.testing.assert_identical(store.resolve_data(captured), data)
        else:
            assert store.revision_ids == initial
            assert tool.script_inputs == (binding,)
        if outcome in {"deferred", "abort", "rebind"}:
            assert tool._input_state().pending is not None
            transaction = tool._input_state().pending
            assert transaction is not None
            captured = transaction.script_inputs[0].revision_id
            assert captured is not None
            assert captured not in store
            if outcome == "abort":
                tool.abort_source_refresh()
                assert store.revision_ids == initial
                assert tool.script_inputs == (binding,)
            else:
                replacement = (
                    manager._operations.replace_workspace(store.copy(), link_id=None)
                    if outcome == "rebind"
                    else contextlib.nullcontext()
                )
                with replacement:
                    assert tool.pending_data is not None
                    tool._data = tool.pending_data
                    tool.finalize_source_refresh()
                assert tool.script_inputs[0].revision_id == captured
                assert manager._provenance_revisions.has_data(captured)
                if outcome == "rebind":
                    assert captured not in store
        assert tool._input_state().pending is None


@pytest.mark.parametrize("outcome", ["accept", "abort", "replace", "close"])
def test_pending_displayed_inputs_own_checkpoints_through_collection_and_save(
    manager_context, tmp_path, outcome: str
) -> None:
    from erlab.interactive.imagetool.manager._workspace._revisions import (
        retained_revision_ids,
    )
    from tests.interactive.imagetool.manager.workspace._support import (
        _current_workspace_manifest,
    )

    class _DeferredDisplayedInputTool(_ManagedUnaryTool):
        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            self.pending_data = inputs["data"]
            self._defer_source_refresh()
            return False

    data = xr.DataArray(np.arange(36.0).reshape(6, 6), dims=("x", "y"))
    with manager_context() as manager:
        source_index, unrelated = [
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data), show=False
            )
            for _ in range(2)
        ]
        source = manager._node_for_target(source_index)
        tool = _DeferredDisplayedInputTool(data, data_role="displayed")
        target_uid = manager.add_childtool(
            tool, script_inputs={"data": source_index}, show=False
        )
        accepted_inputs = tool.script_inputs
        source.slicer_area.apply_filter_operation(
            GaussianFilterOperation(sigma={"x": 0.5}), emit_edited=True
        )
        assert not manager._operations.update(target_uid)
        transaction = tool._input_state().pending
        assert transaction is not None
        captured = transaction.script_inputs[0].revision_id
        assert captured is not None
        expected = tool.pending_data.copy(deep=True)
        source.slicer_area.apply_filter_operation(
            GaussianFilterOperation(sigma={"x": 1.5}), emit_edited=True
        )
        assert source.revision_id_for_role("displayed") != captured
        graph = manager._operations.graph
        assert captured in graph.checkpoint_ids
        assert captured in retained_revision_ids(manager)
        manager.remove_imagetool(unrelated)
        assert manager._provenance_revisions.has_data(captured)

        workspace = tmp_path / "pending-inputs.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace)
        assert captured in {
            entry["revision_id"]
            for entry in _current_workspace_manifest(workspace)["provenance_revisions"]
        }
        assert tool._input_state().pending == transaction
        assert tool.script_inputs == accepted_inputs
        if outcome == "accept":
            tool._data = tool.pending_data
            tool.finalize_source_refresh()
            assert tool.script_inputs[0].revision_id == captured
            assert captured in retained_revision_ids(manager)
            xr.testing.assert_identical(
                manager._provenance_revisions.resolve_data(captured), expected
            )
        else:
            if outcome == "abort":
                tool.abort_source_refresh()
            elif outcome == "replace":
                tool.set_script_inputs(
                    accepted_inputs, primary_input="data", state="stale"
                )
            else:
                assert tool.close()
            assert captured not in retained_revision_ids(manager)
            assert captured not in graph.checkpoint_ids
            assert not manager._provenance_revisions.has_data(captured)
            assert tool.script_inputs == accepted_inputs
        assert tool._input_state().pending is None
        assert not tool._source_refresh_deferred


def test_failed_workspace_import_keeps_existing_accepted_input_transaction(
    qtbot, monkeypatch, manager_context, tmp_path
) -> None:
    class _DeferredInputTool(_ManagedUnaryTool):
        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            self.pending_data = inputs["data"]
            self._defer_source_refresh()
            return False

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data), show=False
        )
        incoming = tmp_path / "incoming.itws"
        manager._workspace_controller.saving._save_workspace_document(incoming)
        tool = _DeferredInputTool(data * 0)
        uid = manager.add_childtool(tool, script_inputs={"data": index}, show=False)
        raw = manager._node_for_target(index).revision_id_for_role("source")
        fallback = script(
            start_label="Recorded input",
            primary_input="raw",
            active_name="raw",
            script_inputs=(
                ScriptInput(name="raw", revision_id=raw, follow_source=False),
            ),
        )
        tool.set_script_inputs(
            (ScriptInput(name="data", data_role="source", provenance_spec=fallback),),
            primary_input="data",
        )
        assert not manager._operations.update(uid)
        transaction = tool._input_state().pending
        assert transaction is not None
        captured = transaction.script_inputs[0].revision_id
        assert captured is not None
        assert captured not in manager._provenance_revisions
        existing_uids = frozenset(manager._tool_graph.nodes)
        existing_store = manager._provenance_revisions
        accepted_node_revision: str | None = None

        def accept_then_fail(*_args, **_kwargs) -> None:
            nonlocal accepted_node_revision
            tool._data = tool.pending_data
            tool.finalize_source_refresh()
            accepted_node_revision = manager._child_node(uid).revision_id_for_role(
                "source"
            )
            assert manager._provenance_revisions.has_data(captured)
            raise RuntimeError("workspace import failed after pending input acceptance")

        loading = manager._workspace_controller.loading
        monkeypatch.setattr(loading, "_restore_workspace_link_groups", accept_then_fail)
        with pytest.raises(RuntimeError, match="after pending input acceptance"):
            loading._load_workspace_file(
                incoming,
                replace=False,
                associate=False,
                mark_dirty=True,
                select=False,
            )
        assert frozenset(manager._tool_graph.nodes) == existing_uids
        assert manager._provenance_revisions is existing_store
        assert tool.script_inputs[0].revision_id == captured
        assert tool.source_state == "fresh"
        assert tool._input_state().pending is None
        assert manager._provenance_revisions.has_data(captured)
        assert accepted_node_revision is not None
        assert manager._child_node(uid).current_revision_id == accepted_node_revision
        assert manager._provenance_revisions.has_data(accepted_node_revision)
        xr.testing.assert_identical(tool.tool_data, data)
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(captured), data
        )
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(accepted_node_revision), data
        )


def test_cancelled_live_replay_keeps_only_reusable_node_checkpoint(
    qtbot, monkeypatch, manager_context
) -> None:
    from erlab.interactive.imagetool.manager._workspace._revisions import (
        retained_revision_ids,
    )

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data), show=False
        )
        node = manager._node_for_target(index)
        spec = script(
            ScriptCodeOperation(label="Update", code="result = data + 1"),
            start_label="Update",
            active_name="result",
            script_inputs=(ScriptInput(name="data", node_uid=node.uid),),
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "issue_code_execution_capability",
            lambda *_args, **_kwargs: None,
        )
        initial = manager._provenance_revisions.revision_ids
        for _ in range(3):
            with pytest.raises(CancelledError):
                manager._operations.graph.replay_program(spec)
            added = manager._provenance_revisions.revision_ids - initial
            assert len(added) == 1
            assert added <= retained_revision_ids(manager)
            captured = next(iter(added))
            assert node.revision_id_for_role("displayed") == captured
            xr.testing.assert_identical(
                manager._provenance_revisions.resolve_data(captured), data
            )


def test_edit_managed_shift_uses_new_offset_window(qtbot, manager_context, monkeypatch):
    from erlab.analysis.transform import shift
    from erlab.interactive.imagetool.dialogs import ShiftDialog

    signal = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    offsets = xr.DataArray([0.0, 0.1, -0.1], dims="x", coords={"x": np.arange(3)})

    def window(data):
        return itool(data, manager=False, execute=False)

    with manager_context() as manager:
        source, initial, alternate = [
            manager._node_for_target(manager.add_imagetool(window(data), show=False))
            for data in (signal, offsets, -offsets)
        ]
        dialog = ShiftDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.shift_source_combo.setCurrentIndex(
            dialog.shift_source_combo.findData(dialog._SOURCE_MANAGER)
        )
        dialog.shift_tool_selector.set_current_uid(initial.uid)
        dialog.negate_check.setChecked(False)
        set_transform_launch_mode(dialog, "detach")
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        result = manager._node_for_target(3)
        uid = result.uid
        manager._set_metadata_node(result)
        graph = manager._operations.graph
        graph.set_auto(uid, enabled=True)
        row = next(
            row
            for row in result.derivation_display_rows
            if row.application_id == graph.source_revision(uid)
        )

        def select_offset(dialog):
            dialog.shift_source_combo.setCurrentIndex(
                dialog.shift_source_combo.findData(dialog._SOURCE_MANAGER)
            )
            dialog.shift_tool_selector.set_current_uid(alternate.uid)
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(ShiftDialog, "exec", select_offset)
        manager._provenance_edit_controller.edit_row(row)
        assert graph.followed_entries(uid) == {source.uid, alternate.uid}
        assert graph.entry(uid).auto
        xr.testing.assert_identical(
            result.slicer_area.displayed_data, shift(signal, -offsets, along="eV")
        )
        alternate.slicer_area.replace_source_data(0 * offsets)
        qtbot.wait_until(lambda: not graph.is_stale(uid))
        xr.testing.assert_identical(
            result.slicer_area.displayed_data, shift(signal, 0 * offsets, along="eV")
        )


def test_rename_before_first_hidden_read(manager_context, tmp_path):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="raw")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        show_legacy_script_result(
            manager,
            scan * 2,
            (0,),
            operation_label="Double",
            operation_code="derived = data_0 * 2",
        )
        manager.get_imagetool(0).hide()
        result = _reopen_history(manager, 1, tmp_path / "hidden.itws")
        graph = manager._operations.graph
        root = manager._node_for_target(0)
        assert root.window is None
        root.name = "spectrum"
        manager._flush_idle_work(force=True)
        assert graph.is_stale(result.uid)
        assert root.window is None
        xr.testing.assert_identical(
            root.data_for_role("displayed"), scan.rename("spectrum")
        )


@pytest.mark.parametrize("shown", [True, False])
@pytest.mark.parametrize("chunked", [True, False])
def test_workspace_reader_layout_is_private(manager_context, tmp_path, shown, chunked):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(
        np.arange(60.0).reshape(3, 4, 5), dims=("x", "y", "z"), name="raw"
    )
    if chunked:
        scan = scan.chunk({"x": (1, 2), "y": (1, 3), "z": (3, 2)})
    scan = scan.rename(x="photoelectron_emission_angle", z="sample_rotation_angle")
    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(scan, auto_compute=False), show=False
        )
        path = tmp_path / "lazy.itws"
        _reopen_history(manager, 0, path)
        tools = ToolsNamespace(manager)
        if shown:
            manager.get_imagetool(0)
        tools.itool(tools[0] * 2, execute=False, manager=True)
        for _ in range(2):
            for idx, expected in enumerate((scan, scan * 2)):
                node = manager._node_for_target(idx)
                size = next(
                    field.value
                    for field in node.metadata_fields
                    if field.label == "Size"
                )
                backing = "8 chunks" if chunked else "In memory"
                nbytes = erlab.utils.formatting.format_nbytes(scan.nbytes)
                assert size == f"{nbytes} · {backing}"
                area = manager.get_imagetool(idx).slicer_area
                graph = manager._operations.graph
                bound = graph.data(
                    graph.current_revision(manager._node_for_target(idx).uid)
                )
                xr.testing.assert_identical(bound, expected)
                assert area.displayed_data.chunks == bound.chunks == scan.chunks
            _reopen_history(manager, 0, path)


@pytest.mark.parametrize("command", ["replace", "reload"])
@pytest.mark.parametrize(
    ("storage", "rows", "next_rows"),
    [
        ("auto", 128, 512),
        ("auto", 512, 128),
        ("chunk", 512, 128),
        ("compute", 512, 640),
    ],
)
def test_fresh_frame_storage_after_duplicate_and_reopen(
    qtbot,
    manager_context,
    tmp_path,
    monkeypatch,
    request,
    command,
    storage,
    rows,
    next_rows,
):
    def scan(height):
        return xr.DataArray(
            np.arange(height * 256.0).reshape(height, 256), dims=("x", "y"), name="scan"
        )

    original, incoming = scan(rows), scan(next_rows) + 5
    path = tmp_path / "scan.h5"
    original.to_netcdf(path, engine="h5netcdf")
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    with manager_context() as manager:
        erlab.interactive.options[option] = 1
        reader = _MultiFileHandler(
            manager, [path], xr.open_dataarray, {"engine": "h5netcdf", "chunks": {}}
        )
        with qtbot.waitSignal(reader.sigFinished):
            reader.start()
        area = manager.get_imagetool(0).slicer_area
        assert area.data_chunked == (original.nbytes >= 1_000_000)
        if storage == "chunk":
            area._set_chunks({"x": 32})
        elif storage == "compute":
            area.compute_act.trigger()

        def check(data, expected):
            chunks = None
            if storage == "chunk":
                chunks = expected.chunk({"x": 32}).chunks
            elif storage == "auto" and expected.nbytes >= 1_000_000:
                chunks = expected.chunk().chunks
            assert data.chunks == chunks
            xr.testing.assert_identical(data.compute(), expected)

        # The accepted layout must survive a different threshold during exact replay.
        erlab.interactive.options[option] = 0 if original.nbytes < 1_000_000 else 2
        copy = manager.duplicate_imagetool(0)
        check(manager.get_imagetool(copy).slicer_area.displayed_data, original)
        _reopen_history(manager, copy, tmp_path / "layout.itws")
        area = manager.get_imagetool(copy).slicer_area
        check(area.displayed_data, original)
        erlab.interactive.options[option] = 1
        if command == "replace":
            area.replace_source_data(incoming.chunk())
        else:
            replacement = tmp_path / "updated.h5"
            incoming.to_netcdf(replacement, engine="h5netcdf")
            replacement.replace(path)
            monkeypatch.setattr(
                manager._lineage_controller,
                "_prompt_incompatible_reload_commit",
                lambda _: "replace",
            )
            area.reload()
        check(area.displayed_data, incoming)
        graph = manager._operations.graph
        uid = manager._node_for_target(copy).uid
        check(graph.data(graph.current_revision(uid)), incoming)


@pytest.mark.parametrize(
    ("threshold", "chunk"),
    [(1, False), (0, False), (0, True)],
    ids=["disable", "enable", "chunk"],
)
def test_standalone_reload_of_exported_calculation_uses_fresh_storage(
    qtbot, manager_context, tmp_path, request, threshold, chunk
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(48.0).reshape(6, 8), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    exported = tmp_path / "derived.itool"
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    with manager_context() as manager:
        erlab.interactive.options[option] = threshold
        options = {"engine": "h5netcdf", "chunks": {"y": 2}}
        reader = _MultiFileHandler(manager, [path], xr.open_dataarray, options)
        with qtbot.waitSignal(reader.sigFinished):
            reader.start()
        tools = ToolsNamespace(manager)
        if chunk:
            tools[0].tool.slicer_area._set_chunks({"x": 3})
        tools.itool(tools[0] * 2, manager=True, execute=False)
        manager.get_imagetool(1).to_file(exported)

    erlab.interactive.options[option] = 1 - threshold
    tool = erlab.interactive.imagetool.ImageTool.from_file(exported)
    qtbot.addWidget(tool)
    updated = scan + 100
    replacement = tmp_path / "updated.h5"
    updated.to_netcdf(replacement, engine="h5netcdf")
    replacement.replace(path)
    assert tool.slicer_area.reloadable
    with qtbot.waitSignal(tool.slicer_area.sigDataChanged):
        tool.slicer_area.reload()

    # The accepted storage must also survive a later change to the threshold.
    erlab.interactive.options[option] = threshold
    spec = tool.provenance_spec
    replayed = _exec_generated_code(spec.display_code(), {})[spec.active_name]
    expected = updated * 2
    if chunk:
        expected = expected.chunk({"x": 3, "y": 2})
    elif threshold:
        expected = expected.chunk({"y": 2})
    xr.testing.assert_identical(tool.slicer_area.displayed_data, expected)
    xr.testing.assert_identical(replayed, expected)
    assert tool.slicer_area.displayed_data.chunks == expected.chunks
    assert replayed.chunks == expected.chunks


@pytest.mark.parametrize("left", [0, 1], ids=["original-first", "duplicate-first"])
@pytest.mark.parametrize(
    "history", ["open", "original-closed", "both-closed", "reopened", "standalone"]
)
def test_reload_sum_of_original_and_rechunked_duplicate(
    qtbot, manager_context, tmp_path, request, monkeypatch, history, left
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(48.0).reshape(6, 8), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    updated = scan + 100
    replacement = tmp_path / "updated.h5"
    updated.to_netcdf(replacement, engine="h5netcdf")
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    # Only the original should load into memory. Chunk must keep the file's y blocks.
    chunks = {"x": 2, "y": 2}
    duplicate = updated.chunk(chunks).chunk({"x": 3})
    expected = updated + duplicate

    def check_sum(shown, code, name):
        # Replaying the accepted result must ignore the new preference.
        erlab.interactive.options[option] = 0
        replayed = _exec_generated_code(code, {})[name]
        xr.testing.assert_identical(shown, expected)
        xr.testing.assert_identical(replayed, expected)
        assert shown.chunks == replayed.chunks == expected.chunks

    with manager_context() as manager:
        erlab.interactive.options[option] = 0
        options = {"engine": "h5netcdf", "chunks": chunks}
        reader = _MultiFileHandler(manager, [path], xr.open_dataarray, options)
        with qtbot.waitSignal(reader.sigFinished):
            reader.start()
        manager.duplicate_imagetool(0)
        tools = ToolsNamespace(manager)
        tools[1].tool.slicer_area._set_chunks({"x": 3})
        tools.itool(tools[left] + tools[1 - left], manager=True, execute=False)
        if history == "standalone":
            exported = tmp_path / "sum.itool"
            manager.get_imagetool(2).to_file(exported)
        else:
            if history != "open":
                manager.remove_imagetool(0)
            if history in {"both-closed", "reopened"}:
                manager.remove_imagetool(1)
            if history == "reopened":
                _reopen_history(manager, 2, tmp_path / "sum.itws")
            replacement.replace(path)
            erlab.interactive.options[option] = 1
            reads = _track_scan_reads(manager, monkeypatch)
            assert manager._operations.update(tools[2].uid, reload=True)
            assert reads == [str(path)]
            if history == "open":
                xr.testing.assert_identical(tools[0].data, updated)
                assert tools[0].data.chunks is None
            if history in {"open", "original-closed"}:
                xr.testing.assert_identical(tools[1].data, duplicate)
                assert tools[1].data.chunks == duplicate.chunks
            code = copy_full_code_for_uid(monkeypatch, manager, tools[2].uid)
            check_sum(tools[2].data, code, "derived")
            # Update must retain the storage accepted by Reload even at threshold 0.
            assert manager._operations.update(tools[2].uid)
            xr.testing.assert_identical(tools[2].data, expected)
            assert tools[2].data.chunks == expected.chunks
            return

    tool = erlab.interactive.imagetool.ImageTool.from_file(exported)
    qtbot.addWidget(tool)
    replacement.replace(path)
    area = tool.slicer_area
    for _ in range(2):
        erlab.interactive.options[option] = 1
        with qtbot.waitSignal(area.sigDataChanged):
            area.reload()
        spec = tool.provenance_spec
        check_sum(area.displayed_data, spec.display_code(), spec.active_name)


@pytest.mark.parametrize("chunked", [0, 1], ids=["original", "duplicate"])
def test_shared_file_reload_keeps_independent_storage_choices(
    qtbot, manager_context, tmp_path, request, monkeypatch, chunked
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(
        np.arange(48, dtype=np.int16).reshape(6, 8), dims=("x", "y"), name="scan"
    )
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    with manager_context() as manager:
        erlab.interactive.options[option] = 0
        options = {"engine": "h5netcdf", "chunks": {"y": 2}}
        reader = _MultiFileHandler(manager, [path], xr.open_dataarray, options)
        with qtbot.waitSignal(reader.sigFinished):
            reader.start()
        tools = ToolsNamespace(manager)
        manager.rename_imagetool(0, "renamed")
        manager.duplicate_imagetool(0)
        tools[chunked].tool.slicer_area._set_chunks({"x": 3})
        for index in (0, 1):
            tools.itool(tools[index] * 2, manager=True, execute=False)

        for threshold in (1, 0):
            erlab.interactive.options[option] = threshold
            updated = scan + 10 * (threshold + 1)
            replacement = tmp_path / "updated.h5"
            updated.to_netcdf(replacement, engine="h5netcdf")
            replacement.replace(path)
            manager.tree_view.clearSelection()
            select_tools(manager, [2, 3])
            reads = _track_scan_reads(manager, monkeypatch)
            manager.reload_selected()
            assert reads == [str(path)]

            # Exact replay must ignore the new threshold until the next fresh read.
            erlab.interactive.options[option] = 1 - threshold
            _reopen_history(manager, 2, tmp_path / "layout.itws")
            for index in (0, 1):
                expected = updated.astype(float).rename("renamed").chunk({"y": 2})
                if index == chunked:
                    expected = expected.chunk({"x": 3})
                elif threshold:
                    expected = expected.compute()
                code = copy_full_code_for_uid(
                    monkeypatch, manager, tools[index + 2].uid
                )
                replayed = _exec_generated_code(code, {})["derived"]
                for data in (tools[index].data, tools[index + 2].data, replayed):
                    assert data.chunks == expected.chunks
                xr.testing.assert_identical(tools[index].data, expected)
                xr.testing.assert_identical(tools[index + 2].data, expected * 2)
                xr.testing.assert_identical(replayed, expected * 2)


@pytest.mark.parametrize("command", ["replace", "reload"])
def test_explicit_chunk_keeps_unselected_axes_lazy(
    qtbot, manager_context, tmp_path, request, monkeypatch, command
):
    from erlab._provenance import FileVersion

    scan = xr.DataArray(
        np.arange(72.0).reshape(6, 4, 3), dims=("x", "y", "z"), name="scan"
    )
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    incoming = scan + 10
    changed = tmp_path / "changed.h5"
    incoming.to_netcdf(changed, engine="h5netcdf")
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    with manager_context() as manager:
        erlab.interactive.options[option] = 0
        options = {"engine": "h5netcdf", "chunks": {"y": 2}}
        reader = _MultiFileHandler(manager, [path], xr.open_dataarray, options)
        with qtbot.waitSignal(reader.sigFinished):
            reader.start()
        area = manager.get_imagetool(0).slicer_area
        area._set_chunks({"x": 3})
        expected = incoming.chunk({"x": 3, "y": 2})
        assert area.displayed_data.chunks == expected.chunks
        erlab.interactive.options[option] = 1
        # Drawing a slice can read a plane, but should not load the entire scan.
        computed = []
        compute = xr.DataArray.compute

        def record(data, **kwargs):
            if data.ndim == 3 and data.chunks is not None:
                computed.append(data.chunks)
            return compute(data, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(xr.DataArray, "compute", record)
            if command == "replace":
                backing = FileVersion.capture(changed)
                area.replace_source_data(
                    xr.open_dataarray(changed, **options), _file_backing=backing
                )
            else:
                changed.replace(path)
                area.reload()
        assert not computed
        assert area.displayed_data.chunks == expected.chunks
        xr.testing.assert_identical(area.displayed_data.compute(), incoming)


def test_disabled_auto_compute_on_replacement_of_computed_file(
    manager_context, tmp_path, request
):
    import dask.array as da
    from dask import delayed

    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    scan = xr.DataArray(np.arange(24.0).reshape(6, 4), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        erlab.interactive.options[option] = 1
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        area = manager.get_imagetool(0).slicer_area
        _open_in_place(area, path, chunked=True)
        assert not area.data_chunked
        values = da.from_delayed(
            delayed(np.add)(scan.values, 5), shape=scan.shape, dtype=scan.dtype
        )
        incoming = scan.copy(data=values).chunk({"x": 2})
        area.replace_source_data(incoming, auto_compute=False)
        assert area.displayed_data.chunks == incoming.chunks
        xr.testing.assert_identical(area.displayed_data.compute(), scan + 5)


@pytest.mark.parametrize("in_place", [False, True])
def test_automatic_file_layout_stays_the_same_on_reload(
    manager_context, tmp_path, qtbot, monkeypatch, request, in_place
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(24.0).reshape(6, 4), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        option = "io/dask/compute_threshold"
        previous = erlab.interactive.options[option]
        request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
        erlab.interactive.options[option] = 256
        if in_place:
            manager.add_imagetool(
                itool(scan + 1, manager=False, execute=False), show=False
            )
            _open_in_place(manager.get_imagetool(0).slicer_area, path, chunked=True)
        else:
            reader = _MultiFileHandler(
                manager,
                [path],
                xr.open_dataarray,
                {"engine": "h5netcdf", "chunks": "auto"},
            )
            with qtbot.waitSignal(reader.sigFinished):
                reader.start()
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, execute=False, manager=True)
        monkeypatch.setattr(
            manager._lineage_controller,
            "_choose_reload_commit",
            lambda updates: "replace",
        )
        for reload in (False, True):
            if reload:
                assert manager._operations.update(tools[1].uid, reload=True)
            graph = manager._operations.graph
            origin = graph.recorded_lineage(graph.current_revision(tools[0].uid))[0]
            assert isinstance(origin.producer, FileLoad)
            assert origin.backing is not None
            for idx, expected in enumerate((scan, scan * 2)):
                data = tools[idx].data
                xr.testing.assert_identical(data, expected)
                assert data.chunks is None


@pytest.mark.parametrize("auto", [False, True])
def test_duplicate_slice_keeps_its_own_parent_after_layout(
    qtbot, manager_context, tmp_path, auto
):
    from erlab.interactive.imagetool.manager._metadata_editor import (
        MetadataCellEdit,
        MetadataField,
    )

    volume = xr.DataArray(
        np.arange(60.0).reshape(3, 4, 5), dims=("x", "y", "z"), coords={"hv": 20.0}
    )
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(volume, _in_manager=True), show=False
        )
        parent = manager._node_for_target(0)
        parent.slicer_area.images[0].open_in_new_window()
        qtbot.wait_until(lambda: bool(parent._childtool_indices))
        original = manager._child_node(parent._childtool_indices[0])
        before = original.current_source_data()
        original.slicer_area.transpose_main_image()
        duplicate = manager._node_for_target(manager.duplicate_imagetool(0))
        (uid,) = duplicate._childtool_indices
        child = manager._child_node(uid)
        child.slicer_area.transpose_main_image()
        graph = manager._operations.graph
        graph.set_auto(uid, enabled=auto)
        edit = MetadataCellEdit(MetadataField(kind="coordinate", name="hv"), 35.0)
        assert manager._metadata_editor.apply_edits({duplicate.index: (edit,)})
        if auto:
            qtbot.wait_until(lambda: not graph.is_stale(uid))
        else:
            assert graph.is_stale(uid)
            assert manager._operations.update(uid)
        expected = before.assign_coords(hv=35.0)
        xr.testing.assert_identical(child.current_source_data(), expected)
        xr.testing.assert_identical(original.current_source_data(), before)
        assert child.slicer_area.data.dims == expected.dims
        assert original.slicer_area.data.dims == before.T.dims
        assert graph.followed_entries(uid) == {duplicate.uid}
        assert uid in graph.followers(duplicate.uid)
        assert uid not in graph.followers(parent.uid)

        workspace = manager._workspace_controller
        path = tmp_path / "branches.itws"
        workspace.saving._save_workspace_document(path)
        for replace in (True, False):
            assert workspace.loading._load_workspace_file(
                path,
                replace=replace,
                associate=replace,
                mark_dirty=not replace,
                select=False,
            )
            root = manager._node_for_target(1 if replace else 3)
            copied = manager._child_node(root._childtool_indices[0])
            graph = manager._operations.graph
            assert graph.followed_entries(copied.uid) == {root.uid}
            xr.testing.assert_identical(copied.current_source_data(), expected)
            if replace:
                manager.get_imagetool(root.uid).slicer_area.replace_source_data(
                    volume + 100
                )
            else:
                manager._data_replace([volume + 100], [root.index])
            assert manager._operations.update(copied.uid)
            xr.testing.assert_identical(copied.current_source_data(), expected + 100)


def test_hidden_rename_skips_image_reads(manager_context, request):
    from dask.callbacks import Callback

    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    erlab.interactive.options[option] = 0
    scan = xr.DataArray(
        np.arange(128**2, dtype=float).reshape(128, 128), dims=("x", "y"), name="raw"
    ).chunk({"x": 32, "y": 32})
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        manager._operations.observe(node)
        assert node.uid in manager._operations.graph
        assert node.current_source_data().chunks == scan.chunks
        manager._flush_idle_work(force=True)
        tasks = []
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            node.name = "cut"
            manager._flush_idle_work(force=True)
        assert not tasks
        assert node.current_source_data().name == "cut"
        assert node.current_source_data().chunks == scan.chunks


def test_failed_promotion_restores_the_child_and_its_inputs(
    manager_context, monkeypatch
):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "eV"))
    spec = full_data(AssignAttrsOperation(attrs={"sample": "A"}))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        uid = manager.add_imagetool_child(
            itool(spec.apply(scan), manager=False, execute=False),
            0,
            show=False,
            source_spec=spec,
        )
        graph = manager._operations.graph
        child = manager._node_for_target(uid)
        window = child.imagetool
        before = graph.declared_inputs(uid)
        assert before
        assert graph.follows(uid, parent.uid)

        def fail(*args):
            raise RuntimeError("Cannot promote")

        with monkeypatch.context() as patch:
            patch.setattr(manager._operations, "promote", fail)
            with pytest.raises(RuntimeError, match="Cannot promote"):
                manager.promote_child_imagetool(uid)

        assert manager._child_node(uid) is child
        assert child.imagetool is window
        assert parent._childtool_indices == [uid]
        assert manager.tree_view._model._row_index(uid).isValid()
        assert graph.declared_inputs(uid) == before
        manager._data_replace([scan + 10], [0])
        assert graph.is_stale(uid)
        assert manager._operations.update(uid)
        xr.testing.assert_identical(child.current_source_data(), spec.apply(scan + 10))


@pytest.mark.parametrize("origin", ["selection", "callback", "native"])
def test_promote_then_close_parent_and_transfer(
    manager_context, qtbot, tmp_path, origin
):
    scan = xr.DataArray(
        np.arange(60.0).reshape(3, 4, 5), dims=("x", "y", "z"), name="scan"
    )
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        if origin == "native":
            parent.slicer_area.images[0].open_in_new_window()
            qtbot.wait_until(lambda: bool(parent._childtool_indices))
            (uid,) = parent._childtool_indices
        elif origin == "selection":
            spec = full_data(AssignAttrsOperation(attrs={"test": "value"}))
            uid = manager.add_imagetool_child(
                itool(spec.apply(scan), manager=False, execute=False),
                0,
                show=False,
                source_spec=spec,
            )
        else:
            tool = _CallbackOutputTool(scan)
            manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
            uid = manager._node_uid_from_window(tool.open_output())
        graph = manager._operations.graph
        before = manager._node_for_target(uid).current_source_data()
        if origin == "selection":
            manager._data_replace([scan + 100], [0])
            assert graph.is_stale(uid)
        graph.set_auto(uid, enabled=True)
        manager.promote_child_imagetool(uid)
        sources = graph.live_sources(uid)
        auto = graph.auto_enabled(uid)
        manager.remove_imagetool(0)
        path = tmp_path / "promoted.itws"
        workspace = manager._workspace_controller
        workspace.saving._save_workspace_document(path)
        for replace in (True, False):
            assert workspace.loading._load_workspace_file(
                path, replace=replace, associate=replace, mark_dirty=False, select=False
            )
            assert manager.ntools == (1 if replace else 2)
            for index in manager._tool_graph.displayed_indices:
                restored = manager._node_for_target(index)
                xr.testing.assert_identical(restored.current_source_data(), before)
                if origin != "native":
                    assert manager._operations.graph.live_sources(restored.uid) == ()
                else:
                    assert manager._operations.graph.has_recipe(restored.uid)
                if origin == "selection":
                    (captured,) = restored.provenance_spec.replay_inputs
                    assert not captured.follow_source
                    xr.testing.assert_identical(
                        manager._provenance_revisions.resolve_data(
                            captured.revision_id
                        ),
                        scan,
                    )
        assert auto == (origin == "native")
        assert sources == ((parent.uid,) if origin == "native" else ())


@pytest.mark.parametrize("mode", ["update", "auto", "reload", "watch"])
@pytest.mark.parametrize("extra_axis", [False, True])
def test_new_axes_reset_gui_order_and_keep_filter(
    qtbot, manager_context, tmp_path, monkeypatch, mode, extra_axis
):
    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "eV"), name="scan")
    incoming = (
        scan.expand_dims(angle=[1, 2], axis=-1) if extra_axis else scan.rename(eV="ky")
    )
    path = tmp_path / "axes.h5"
    with manager_context() as manager:
        monkeypatch.setattr(
            erlab.interactive.utils.MessageDialog,
            "critical",
            lambda *args: pytest.fail(str(args[1:])),
        )
        monkeypatch.setattr(
            manager._lineage_controller,
            "_choose_reload_commit",
            lambda updates: "replace",
        )
        tools = ToolsNamespace(manager)
        if mode == "reload":
            scan.to_netcdf(path, engine="h5netcdf")
            open_netcdf_scans(qtbot, manager, [path])
        elif mode == "watch":
            manager._data_watched_update("scan", "kernel", scan)
        else:
            manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        if mode in ("update", "auto"):
            tools.itool(tools[0] * 2, manager=True, execute=False)
        node = manager._node_for_target(manager.ntools - 1)
        area = node.slicer_area
        area.transpose_main_image()
        area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
        graph = manager._operations.graph
        if mode == "watch":
            manager._data_watched_update("scan", "kernel", incoming)
            assert node._watched_connected
        elif mode == "reload":
            new = tmp_path / "new.h5"
            incoming.to_netcdf(new, engine="h5netcdf")
            new.replace(path)
            assert manager._operations.update(node.uid, reload=True)
        else:
            graph.set_auto(node.uid, enabled=mode == "auto")
            manager._data_replace([incoming], [0])
            if mode == "auto":
                qtbot.wait_until(
                    lambda: (
                        not graph.is_stale(node.uid)
                        or graph.auto_error(node.uid) is not None
                    )
                )
                assert graph.auto_error(node.uid) is None
            else:
                assert manager._operations.update(node.uid)
            incoming = incoming * 2
        expected = incoming - incoming.min("x")
        xr.testing.assert_identical(area.displayed_data, expected)
        assert area.data.dims == expected.dims
        area.transpose_main_image()
        dims = expected.dims
        xr.testing.assert_identical(area.displayed_data, expected)
        view = expected.transpose(dims[1], dims[0], *dims[2:])
        assert area.data.dims == view.dims
        np.testing.assert_array_equal(area.data, view)


def test_external_selection_declared_before_first_read(manager_context, monkeypatch):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        graph = manager._operations.graph
        spec = full_data(AssignAttrsOperation(attrs={"test": "value"}))
        original = parent.current_source_data
        reads = []

        def read(role):
            assert role == "displayed"
            reads.append(graph.live_sources("child"))
            raise RuntimeError("Injected input failure")

        child = itool(spec.apply(scan), manager=False, execute=False)
        with monkeypatch.context() as patch:
            patch.setattr(parent, "_window_data", read)
            with pytest.raises(RuntimeError, match="Injected input failure"):
                manager.add_imagetool_child(
                    child, 0, uid="child", source_spec=spec, show=False
                )
        assert graph.live_sources("child") == ()
        assert not graph.has_followers(parent.uid)
        assert reads == [(parent.uid,)]
        manager.add_imagetool_child(child, 0, uid="child", source_spec=spec, show=False)
        assert graph.live_sources("child") == (parent.uid,)
        assert original().attrs == scan.attrs

        manager._operations.observe(parent)
        assert parent.uid in graph
        second = itool(spec.apply(scan), manager=False, execute=False)
        monkeypatch.setattr(parent, "_window_data", read)
        manager.add_imagetool_child(
            second, 0, uid="second", source_spec=spec, show=False
        )
        assert graph.live_sources("second") == (parent.uid,)
        assert reads == [(parent.uid,)]


@pytest.mark.parametrize(
    ("selection", "mode"),
    [
        ("direct", "synchronous"),
        ("direct", "worker"),
        ("direct", "memory"),
        ("direct", "changed-memory"),
        ("direct", "rebind"),
        ("nested", "synchronous"),
        ("nested", "worker"),
        ("nested", "changed-file"),
        ("nested", "abort"),
        ("manager-with-editor", "synchronous"),
        ("manager-with-editor", "worker"),
        ("manager-with-result", "synchronous"),
        ("manager-with-result", "worker"),
        ("manager-with-result", "auto"),
    ],
)
def test_callback_reload_resumes_after_worker_with_second_input(
    manager_context, qtbot, tmp_path, monkeypatch, selection, mode
):
    from erlab._provenance._calculation import Calculation

    path, weights_path = tmp_path / "scan.nc", tmp_path / "weights.nc"
    scan = xr.DataArray(np.arange(20.0).reshape(4, 5), dims=("x", "y"), name="scan")
    weights = (scan * 2).rename("weights")
    scan.to_netcdf(path, engine="h5netcdf")
    memory = mode in {"memory", "changed-memory"}
    paths = [path] if memory else [path, weights_path]
    if not memory:
        weights.to_netcdf(weights_path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, paths)
        if memory:
            manager.add_imagetool(
                itool(weights, manager=False, execute=False), show=False
            )
        manager.get_imagetool(0).slicer_area.images[0].open_in_dtool()
        source = manager._node_for_target(0)
        editor = source._childtool_indices[0]
        data = manager.get_childtool(editor).result
        total = _ReloadCountingManagedSumTool(data + weights)
        uid = manager.add_childtool(
            total, script_inputs={"data": editor, "weights": 1}, show=False
        )
        target = total
        windows = {uid, editor, source.uid}
        if not memory:
            windows.add(manager._node_for_target(1).uid)
        if selection == "nested":
            target = _ManagedUnaryTool(total.tool_data)
            windows.add(
                manager.add_childtool(target, script_inputs={"data": uid}, show=False)
            )
        elif selection == "manager-with-result":
            from erlab._provenance._operations import ArithmeticOperation

            result_uid = manager._operations.submit(
                ArithmeticOperation.from_scalar("+", 1),
                {"data": Follow(editor)},
                placement="detach",
                output_name="plus_one",
            )
            assert result_uid == manager._node_for_target(2).uid
            windows.add(result_uid)
            total._set_source_auto_update(mode == "auto")
        (scan * 2).to_netcdf(path, engine="h5netcdf")
        if not memory:
            (weights + 100).to_netcdf(weights_path, engine="h5netcdf")
        graph = manager._operations.graph
        reviews, jobs, errors = [], [], []
        reads = _track_scan_reads(manager, monkeypatch)

        def confirm(windows, files):
            reviews.append((set(windows), set(files), reads.copy()))
            return True

        monkeypatch.setattr(manager._lineage_controller, "confirm_disk_reload", confirm)
        monkeypatch.setattr(graph, "_update_failed", errors.append)
        if mode != "synchronous":
            monkeypatch.setattr(Calculation, "synchronous", False)
            monkeypatch.setattr(
                graph, "_schedule_tool", lambda job, run: jobs.append((job, run))
            )
        if selection in {"manager-with-editor", "manager-with-result"}:
            manager.tree_view.clearSelection()
            if selection == "manager-with-editor":
                select_child_tool(manager, editor)
            else:
                select_tools(manager, [2])
            select_child_tool(manager, uid)
            manager._update_actions()
            if selection == "manager-with-editor":
                assert set(manager.tree_view.selected_childtool_uids) == {editor, uid}
            assert manager.reload_action.isEnabled()
            manager.reload_action.trigger()
        else:
            target.reload_data_action.trigger()
        if mode != "synchronous":
            ((job, run),) = jobs
            assert target.update_calls == total.update_calls == 0
            run()
            if mode == "changed-file":
                (scan * 3).to_netcdf(path, engine="h5netcdf")
            elif mode == "changed-memory":
                with qtbot.wait_signal(manager._sigDataReplaced):
                    replace_data(1, weights + 100)
            elif mode == "abort":
                graph.abort_tool(job)
            elif mode == "rebind":
                _rebind_weights_to_scan(manager, total)
            graph.finish_worker(job)
        manager._flush_idle_work(force=True)
        assert reviews == [(windows, set(map(str, paths)), [])]
        assert len(jobs) == int(mode != "synchronous")
        if mode in {"changed-file", "changed-memory", "abort", "rebind"}:
            if mode == "rebind":
                assert total.script_inputs[1].node_uid == source.uid
                assert source.uid in graph.live_sources(uid)
                assert total.source_state == "stale"
            else:
                assert len(errors) == int(mode == "changed-file")
            assert target.update_calls == total.update_calls == 0
            xr.testing.assert_identical(target.tool_data, data + weights)
            assert graph.pending_request(editor) is None
            assert not graph.has_pending_refreshes
            return
        qtbot.wait_until(lambda: target.update_calls > 0)
        manager._flush_idle_work(force=True)
        assert not errors
        assert sorted(reads) == sorted(map(str, paths))
        expected = (data * 2) + (weights if memory else weights + 100)
        if selection == "manager-with-result":
            xr.testing.assert_equal(fetch(2), data * 2 + 1)
        xr.testing.assert_identical(total.tool_data, expected)
        xr.testing.assert_identical(target.tool_data, expected)
        assert target.update_calls == total.update_calls == 1
        assert target.source_state == total.source_state == "fresh"
        assert not graph.has_pending_refreshes
