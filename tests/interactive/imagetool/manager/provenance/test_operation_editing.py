import contextlib
import dataclasses
import functools
import hashlib
import pathlib
import types
import typing
import uuid
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtWidgets

import erlab
import erlab.interactive.imagetool.dialogs as imagetool_dialogs
import erlab.interactive.imagetool.manager._widgets as manager_widgets
from erlab._provenance import Application, FileLoad, Follow, Pin, _kspace_conversion
from erlab._provenance._document import SelectedSteps
from erlab._provenance._execution import ReplayResult
from erlab._provenance._model import (
    DerivationEntry,
    OperationGroupMarker,
    ReplayStep,
    ScriptInput,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _ProvenanceDisplayRow,
    _ProvenanceStepRef,
    full_data,
    public_data,
    recipe,
    script,
    selection,
    stamp_operation_group,
)
from erlab._provenance._operations import (
    AffineCoordOperation,
    ArithmeticOperation,
    AssignAttrsOperation,
    AssignScalarCoordOperation,
    ConcatOperation,
    DenoiseOperation,
    DivideByCoordOperation,
    ExtensionRoutineOperation,
    GaussianFilterOperation,
    ImageDerivativeOperation,
    InterpolationFromInputOperation,
    InterpolationOperation,
    IselOperation,
    KspaceConfigurationOperation,
    KspaceConvertOperation,
    KspaceSetNormalOperation,
    KspaceWorkFunctionOperation,
    LeadingEdgeOperation,
    ModelFitOperation,
    NormalizeOperation,
    PythonOperation,
    QSelAggregationOperation,
    QSelOperation,
    RemoveMeshOperation,
    ScriptCodeOperation,
    SelOperation,
    ShiftFromInputOperation,
    SortByOperation,
    ThinOperation,
    TransposeOperation,
    UniformInterpolationOperation,
    _ModelFitParameterSpec,
)
from erlab._provenance._records import DisplayFilter
from erlab._provenance._trust import (
    provenance_code_trust_entries,
    provenance_operation_code_trust_entries,
)
from erlab.interactive._fit1d import Fit1DTool
from erlab.interactive._fit2d import Fit2DTool
from erlab.interactive._mesh import MeshTool
from erlab.interactive.derivative import DerivativeTool
from erlab.interactive.fermiedge import GoldTool, ResolutionTool
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.dialogs import SelectionDialog
from erlab.interactive.imagetool.manager import fetch, replace_data
from erlab.interactive.imagetool.manager._io import _MultiFileHandler
from erlab.interactive.imagetool.manager._metadata_editor import (
    MetadataCellEdit,
    MetadataField,
)
from erlab.interactive.imagetool.manager._provenance_edit import (
    _controller as provenance_edit_controller,
)
from erlab.interactive.imagetool.manager._provenance_edit import (
    _editors as provenance_editors,
)
from erlab.interactive.imagetool.manager._provenance_edit._files import (
    _FileLoadEditDialog,
)
from erlab.interactive.imagetool.manager._wrapper import _ManagedWindowNode
from erlab.interactive.kspace import KspaceTool
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    open_netcdf_scans,
    publish_legacy_result,
    select_calculations,
    select_tools,
    set_transform_launch_mode,
    trigger_menu_action,
)
from tests.interactive.imagetool.manager.provenance._common import (
    _add_file_replay_tool,
    _authorize_execution,
    _authorize_local_edit,
    _fake_edit_controller,
    _fake_edit_node,
    _legacy_two_input_spec,
    _manager_provenance_file_spec,
    _manager_replay_file_spec,
    _provenance_paste_test_data,
    _reopen_history,
    _set_aggregate,
    _set_provenance_steps_clipboard,
    _set_selection_range,
)


@pytest.fixture
def linked_conversion(manager_context, anglemap):
    scan = anglemap.isel(alpha=slice(6), beta=slice(7), eV=slice(3)).rename("scan")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        parent.slicer_area.open_in_ktool()
        (editor,) = parent._childtool_indices
        tool = manager.get_childtool(editor)
        tool._offset_spins["wf"].setValue(4.7)
        tool.show_converted()
        (output,) = manager._child_node(editor)._childtool_indices
        yield manager, editor, output


def _edit_linked_conversion(manager, output, monkeypatch, edit):
    node = manager._child_node(output)
    graph = manager._operations.graph
    manager._set_metadata_node(node)
    row = next(
        row
        for row in node.derivation_display_rows
        if row.application_id is not None
        and isinstance(
            graph.revision(row.application_id).producer.operation,
            KspaceWorkFunctionOperation,
        )
    )
    monkeypatch.setattr(imagetool_dialogs.KspaceConversionDialog, "exec", edit)
    manager._provenance_edit_controller.edit_row(row)


@pytest.mark.parametrize("auto", [False, True])
def test_linked_conversion_preserves_history_on_reopen(
    linked_conversion, monkeypatch, qtbot, tmp_path, auto
):
    manager, editor, output = linked_conversion
    node = manager._child_node(output)
    graph = manager._operations.graph

    def edit(dialog):
        dialog._offset_spins["wf"].setValue(4.1)
        dialog.accept()
        return dialog.result()

    _edit_linked_conversion(manager, output, monkeypatch, edit)
    node._set_source_auto_update(auto)
    if auto:
        manager.promote_child_imagetool(output)
    expected = graph.data(graph.current_revision(output)).copy(deep=True)
    assert expected.kspace.analyzer_work_function == 4.1
    assert manager.get_childtool(editor)._work_function == 4.7
    path = tmp_path / "history.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    manager._child_node(editor).show()
    restored = manager._operations.graph
    revision = restored.current_revision(output)
    # Allow the restored preview and queued Auto work to run.
    qtbot.wait(500)
    assert restored.current_revision(output) == revision
    assert not restored.is_stale(output)
    restored.refresh(output)
    xr.testing.assert_identical(
        manager._node_for_target(output).current_source_data(), expected
    )

    tool = manager.get_childtool(editor)
    tool.resolution_supergroup.setChecked(True)
    tool._resolution_spins["kx"].setValue(0.03)
    if auto:
        qtbot.wait_until(lambda: not restored.is_stale(output))
    else:
        assert restored.is_stale(output)
        restored.refresh(output)
    converted = restored.data(restored.current_revision(output))
    assert converted.kspace.analyzer_work_function == 4.1
    assert converted.sizes["kx"] != expected.sizes["kx"]
    tool._offset_spins["wf"].setValue(4.3)
    xr.testing.assert_identical(
        restored.data(restored.refresh(output)), tool._converted_output()
    )


@pytest.mark.parametrize("auto", [False, True])
def test_undo_restores_each_linked_work_function(
    linked_conversion, monkeypatch, qtbot, auto, tmp_path
):
    manager, editor, output = linked_conversion
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    sibling = manager._operations.submit_tool_output(
        editor, tool.Output.CONVERTED, None
    )

    def edit(dialog):
        dialog._offset_spins["wf"].setValue(4.1)
        dialog.accept()
        return dialog.result()

    _edit_linked_conversion(manager, output, monkeypatch, edit)
    ids = (output, sibling)
    for uid in ids:
        manager._child_node(uid)._set_source_auto_update(auto)
    qtbot.wait_until(lambda: not tool._history_write_pending)
    original = {uid: graph.data(graph.current_revision(uid)) for uid in ids}
    assert [d.kspace.analyzer_work_function for d in original.values()] == [4.1, 4.7]

    def settle():
        if auto:
            qtbot.wait_until(lambda: all(not graph.is_stale(k) for k in ids))

    tool._offset_spins["wf"].setValue(4.4)
    tool._offset_spins["wf"].setValue(4.3)
    settle()
    manager.promote_child_imagetool(output)
    tool.undo()
    settle()
    for uid in ids:
        assert not graph.is_stale(uid)
        xr.testing.assert_identical(
            graph.data(graph.current_revision(uid)), original[uid]
        )
    tool.redo()
    settle()
    for uid in ids:
        data = graph.data(graph.refresh(uid))
        assert data.kspace.analyzer_work_function == 4.3
    tool.undo()
    controller = manager._workspace_controller
    path = tmp_path / "undo.itws"
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    for uid in ids:
        xr.testing.assert_identical(graph.data(graph.refresh(uid)), original[uid])


def test_linked_conversion_undo_preserves_independent_axis_settings(
    linked_conversion, monkeypatch, qtbot
):
    manager, editor, output = linked_conversion
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    tool.resolution_supergroup.setChecked(True)
    tool._resolution_spins["kx"].setValue(0.02)
    tool._resolution_spins["ky"].setValue(0.03)
    graph.refresh(output)
    sibling = manager._operations.submit_tool_output(
        editor, tool.Output.CONVERTED, None
    )

    def edit(dialog):
        dialog._resolution_spins["ky"].setValue(0.04)
        dialog.accept()
        return dialog.result()

    _edit_linked_conversion(manager, output, monkeypatch, edit)
    # Wait for the editor to record its initial grid as a separate undo step.
    qtbot.wait_until(lambda: not tool._history_write_pending)
    original = {
        key: graph.data(graph.current_revision(key)) for key in (output, sibling)
    }
    assert original[output].sizes["ky"] != original[sibling].sizes["ky"]

    def check_edit():
        for key in original:
            result = graph.data(graph.refresh(key))
            xr.testing.assert_equal(result.ky, original[key].ky)
            assert result.sizes["kx"] != original[key].sizes["kx"]

    tool._resolution_spins["kx"].setValue(0.05)
    check_edit()
    tool.undo()
    for key, expected in original.items():
        xr.testing.assert_identical(graph.data(graph.refresh(key)), expected)
    tool.redo()
    check_edit()


def test_undo_custom_sampling_keeps_an_independent_axis(
    linked_conversion, monkeypatch, qtbot
):
    manager, editor, output = linked_conversion
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    initial = graph.data(graph.current_revision(output))
    assert not tool.resolution_supergroup.isChecked()
    qtbot.wait_until(lambda: not tool._history_write_pending)
    tool.resolution_supergroup.setChecked(True)
    tool._resolution_spins["kx"].setValue(0.02)
    graph.refresh(output)
    qtbot.wait_until(lambda: not tool._history_write_pending)

    def edit(dialog):
        dialog._resolution_spins["ky"].setValue(0.04)
        dialog.accept()
        return dialog.result()

    _edit_linked_conversion(manager, output, monkeypatch, edit)
    edited = graph.data(graph.current_revision(output))
    tool.undo()
    restored = graph.data(graph.refresh(output))
    xr.testing.assert_identical(restored.kx, initial.kx)
    xr.testing.assert_identical(restored.ky, edited.ky)
    assert graph.revision(
        graph.current_revision(output)
    ).producer.operation.resolution == {"ky": 0.04}
    tool.redo()
    xr.testing.assert_identical(graph.data(graph.refresh(output)), edited)


def test_linked_scale_keeps_independent_calibration(
    linked_conversion, monkeypatch, qtbot
):
    manager, editor, output = linked_conversion
    tool = manager.get_childtool(editor)
    graph = manager._operations.graph
    sibling = manager._operations.submit_tool_output(
        editor, tool.Output.CONVERTED, None
    )

    def edit(dialog):
        dialog._normal_emission_spins["alpha"].setValue(1.5)
        dialog.accept()
        return dialog.result()

    _edit_linked_conversion(manager, output, monkeypatch, edit)
    qtbot.wait_until(lambda: not tool._history_write_pending)
    before = graph.data(graph.current_revision(output))
    assert before.attrs["xi_offset"] == pytest.approx(-1.5)

    def check_calibration():
        updated = graph.data(graph.refresh(output))
        assert updated.attrs["alpha_scale"] == 1.19
        assert updated.attrs["xi_offset"] == pytest.approx(-1.5)
        xr.testing.assert_identical(
            graph.data(graph.refresh(sibling)), tool._converted_output()
        )

    tool._angle_scale_spins["alpha"].setValue(1.19)
    check_calibration()
    tool.undo()
    xr.testing.assert_identical(graph.data(graph.refresh(output)), before)
    tool.redo()
    check_calibration()

    def adjust_normal(dialog):
        dialog._normal_emission_spins["alpha"].setValue(2.0)
        dialog.accept()
        return dialog.result()

    _edit_linked_conversion(manager, output, monkeypatch, adjust_normal)
    calibrated = graph.data(graph.current_revision(output))
    assert calibrated.attrs["xi_offset"] != before.attrs["xi_offset"]
    tool.undo()
    reverted = graph.data(graph.refresh(output))
    assert reverted.attrs.get("alpha_scale", 1.0) == 1.0
    assert reverted.attrs["xi_offset"] == pytest.approx(calibrated.attrs["xi_offset"])
    tool.redo()
    xr.testing.assert_allclose(graph.data(graph.refresh(output)), calibrated)


def test_linked_conversion_immediate_save_preserves_pending_edit(
    linked_conversion, tmp_path
):
    manager, editor, output = linked_conversion
    tool = manager.get_childtool(editor)
    original = manager._child_node(output).current_source_data().copy(deep=True)
    tool._offset_spins["delta"].setValue(5.0)
    tool.hide()
    path = tmp_path / "pending.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(path)
    expected = tool._converted_output()
    assert not expected.identical(original)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    assert graph.is_stale(output)
    xr.testing.assert_identical(graph.data(graph.current_revision(output)), original)
    xr.testing.assert_identical(graph.data(graph.refresh(output)), expected)


@pytest.mark.parametrize("watched", [False, True])
def test_manager_metadata_history_shares_protected_values(
    qtbot, monkeypatch, manager_context, watched, tmp_path
) -> None:
    source = xr.DataArray(
        np.arange(120.0).reshape(2, 3, 4, 5),
        dims=("x", "y", "z", "w"),
        coords={"temperature": 10.0},
        attrs={"nested": {"value": 1}},
        name="scan",
    )
    original = source.copy(deep=True)
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *_args: pytest.fail("Metadata edit failed"),
    )
    with manager_context() as manager:
        if watched:
            manager._data_watched_update("scan", "watched-uid", source)
            tool = manager.get_imagetool(0)
        else:
            tool = erlab.interactive.imagetool.ImageTool(source, _in_manager=True)
            manager.add_imagetool(tool, show=False)
        qtbot.addWidget(tool)
        node = manager._node_for_target(0)
        store = manager._provenance_revisions
        graph = manager._operations.graph
        expected = original
        for value in (20.0, 30.0):
            assert manager._metadata_editor.apply_edits(
                {
                    0: (
                        MetadataCellEdit(
                            MetadataField(kind="coordinate", name="temperature"),
                            value=value,
                        ),
                        MetadataCellEdit(
                            MetadataField(kind="attribute", name="sample"),
                            value=str(value),
                        ),
                    )
                }
            )
            expected = expected.assign_coords(temperature=value).assign_attrs(
                sample=str(value)
            )
            xr.testing.assert_identical(node.current_public_data(), expected)
            checkpoint = store._data[node.current_revision_id]
            xr.testing.assert_identical(checkpoint, expected)
            source_revision_id, steps = graph.frame_input(node.uid)
            assert len(steps) == 2
            captured = store._data[source_revision_id]
            assert np.shares_memory(checkpoint.data, captured.data)
            assert np.shares_memory(checkpoint.data, tool.slicer_area.data.data)
            checkpoint.attrs["nested"]["value"] = 2
            assert captured.attrs["nested"]["value"] == 1
            checkpoint.attrs["nested"]["value"] = 1
            xr.testing.assert_identical(graph.data(node.current_revision_id), expected)
        revision_id = node.current_revision_id
        source.values[...] = -1.0
        with pytest.raises(ValueError, match="read-only"):
            tool.slicer_area.data.values[...] = -1.0
        xr.testing.assert_identical(store.resolve_data(source_revision_id), original)
        xr.testing.assert_identical(graph.data(revision_id), expected)

        controller = manager._workspace_controller
        path = tmp_path / "metadata.itws"
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager._provenance_revisions
        xr.testing.assert_identical(restored.resolve_data(source_revision_id), original)
        xr.testing.assert_identical(restored.resolve_data(revision_id), expected)


@pytest.mark.parametrize("released", [False, True])
def test_metadata_evaluates_each_assignment_once(
    manager_context, monkeypatch, tmp_path, released
):
    scan = _provenance_paste_test_data("scan").isel(z=0, drop=True)
    calls = []
    apply = AssignAttrsOperation.apply

    def count(operation, data):
        calls.append(operation.attrs)
        return apply(operation, data)

    with manager_context() as manager:
        if released:
            path = tmp_path / "input.nc"
            scan.to_netcdf(path, engine="h5netcdf")
            _add_file_replay_tool(
                manager,
                scan.assign_attrs(sample="old"),
                _manager_replay_file_spec(
                    path, AssignAttrsOperation(attrs={"sample": "old"})
                ),
            )
        else:
            manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        monkeypatch.setattr(AssignAttrsOperation, "apply", count)
        edit = MetadataCellEdit(MetadataField(kind="attribute", name="sample"), "Au")
        assert manager._metadata_editor.apply_edits({0: (edit,)})
        assert calls == [{"sample": "Au"}]
        node = manager._node_for_target(0)
        graph = manager._operations.graph
        xr.testing.assert_identical(
            graph.data(graph.current_revision(node.uid)), scan.assign_attrs(sample="Au")
        )


def test_metadata_replaces_the_accepted_assignment_when_the_window_is_behind(
    manager_context, monkeypatch
):
    scan = _provenance_paste_test_data("scan")
    field = MetadataField(kind="attribute", name="sample")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        graph = manager._operations.graph
        for sample in ("Au", "Ag"):
            assert manager._metadata_editor.apply_edits(
                {0: (MetadataCellEdit(field, sample),)}
            )
            monkeypatch.setattr(node, "current_public_data", lambda: scan)
        _, assignments = graph.frame_input(node.uid)
        assert [step.attrs for step in assignments] == [{"sample": "Ag"}]
        xr.testing.assert_identical(
            graph.data(graph.current_revision(node.uid)), scan.assign_attrs(sample="Ag")
        )


def test_history_edit_cannot_replace_a_later_frame(manager_context, tmp_path):
    from erlab._provenance._graph import _SupersededEvaluation

    scan = _provenance_paste_test_data("scan").isel(z=0, drop=True)
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        manager._operations.observe(node)
        graph = manager._operations.graph
        editor = manager._provenance_edit_controller
        with (
            manager._extensions.execution.capture_replay_sources() as sources,
            contextlib.ExitStack() as approval,
        ):
            prepared = editor._validated_edit(
                node, "display", _manager_replay_file_spec(path), where="File edit"
            )
            # A different frame arrives while the other selected files are checked.
            node.slicer_area.replace_source_data(scan + 7)
            key = graph.current_revision(node.uid)
            before = manager._provenance_revisions.revision_ids
            with pytest.raises(_SupersededEvaluation):
                editor._publish_history((), (prepared,), sources, approval)
        assert graph.current_revision(node.uid) == key
        assert manager._provenance_revisions.revision_ids == before
        xr.testing.assert_identical(node.current_public_data(), scan + 7)


def test_metadata_on_a_calculation_preserves_refresh_and_revert(
    manager_context, monkeypatch
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = _provenance_paste_test_data("scan").isel(z=0, drop=True)
    temperature = MetadataField(kind="coordinate", name="temperature")
    sample = MetadataField(kind="attribute", name="sample")
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *_args: pytest.fail(str(_args[-1])),
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] + 1, manager=True, execute=False)
        root, result = (manager._node_for_target(i) for i in (0, 1))
        graph = manager._operations.graph
        calculate = graph.current_revision(result.uid)
        for value in (10.0, 20.0):
            if value == 20.0:
                tools[0].replace(scan + 4)
            assert manager._metadata_editor.apply_edits(
                {
                    1: (
                        MetadataCellEdit(temperature, value),
                        MetadataCellEdit(sample, str(value)),
                    )
                }
            )
            assert graph.followed_entries(result.uid) == {root.uid}
            assert len(graph.editable_history(result.uid)) == 3
            assert calculate in graph.editable_history(result.uid)
            assert graph.is_stale(result.uid) == (value == 20.0)
            xr.testing.assert_identical(
                result.current_public_data(),
                (scan + 1)
                .assign_coords(temperature=value)
                .assign_attrs(sample=str(value)),
            )
        assert manager._operations.update(result.uid)
        xr.testing.assert_identical(
            result.current_public_data(),
            (scan + 5).assign_coords(temperature=20.0).assign_attrs(sample="20.0"),
        )
        assert manager._metadata_editor.apply_edits(
            {
                1: (
                    MetadataCellEdit(temperature, revert=True),
                    MetadataCellEdit(sample, revert=True),
                )
            }
        )
        assert len(graph.editable_history(result.uid)) == 1
        assert graph.followed_entries(result.uid) == {root.uid}
        xr.testing.assert_identical(result.current_public_data(), scan + 5)


@pytest.mark.parametrize("mixed", [False, True])
def test_metadata_batch_rolls_back_after_last_install(
    manager_context, monkeypatch, mixed
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = _provenance_paste_test_data("scan")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        if mixed:
            tools = ToolsNamespace(manager)
            tools.itool(tools[0] + 1, manager=True, execute=False)
            normalize = NormalizeOperation(dims=("y",), mode="min")
            manager._node_for_target(1).slicer_area.apply_filter_operation(normalize)
        peer = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        targets = (1 if mixed else 0, peer)
        nodes = [manager._node_for_target(i) for i in targets]
        originals = [node.current_public_data().copy(deep=True) for node in nodes]
        graph = manager._operations.graph
        revisions = graph.revision_ids
        store = manager._provenance_revisions
        before = store.revision_ids
        field = MetadataField(kind="attribute", name="sample")
        edits = {index: (MetadataCellEdit(field, value="new"),) for index in targets}
        with monkeypatch.context() as patch:
            errors = []
            patch.setattr(
                erlab.interactive.utils.MessageDialog,
                "critical",
                lambda *_args: errors.append(_args[-1]),
            )
            patch.setattr(
                nodes[-1],
                "_install_graph_source",
                Mock(side_effect=RuntimeError("second window rejected")),
            )
            assert not manager._metadata_editor.apply_edits(edits)
            assert errors == ["second window rejected"]
        assert store.revision_ids == before
        assert graph.revision_ids == revisions
        for node, original in zip(nodes, originals, strict=True):
            xr.testing.assert_identical(node.current_public_data(), original)
        assert manager._metadata_editor.apply_edits(edits)
        for node, original in zip(nodes, originals, strict=True):
            xr.testing.assert_identical(
                node.current_public_data(), original.assign_attrs(sample="new")
            )
        if mixed:
            assert (
                nodes[0].slicer_area._accepted_filter_provenance_operation == normalize
            )
            xr.testing.assert_identical(
                nodes[0].data_for_role("source"), (scan + 1).assign_attrs(sample="new")
            )


@pytest.mark.parametrize(
    ("field", "first", "edited"),
    [
        (MetadataField(kind="attribute", name="sample"), "first", "second"),
        (MetadataField(kind="coordinate", name="hv"), 20.0, 35.0),
    ],
)
def test_editing_a_frame_correction_keeps_it_on_the_next_scan(
    manager_context, accept_dialog, field, first, edited
):
    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        coords={"hv": 15.0},
        attrs={"sample": "raw"},
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        assert manager._metadata_editor.apply_edits(
            {0: (MetadataCellEdit(field, first),)}
        )
        manager._set_metadata_node(node)
        (row,) = (row for row in node.derivation_display_rows if row.application_id)

        def change_setting(dialog):
            if field.kind == "attribute":
                assert isinstance(dialog, imagetool_dialogs.AssignAttrsDialog)
                index = next(
                    i
                    for i in range(dialog.table.rowCount())
                    if dialog._row_key(i) == field.name
                )
                dialog.table.item(index, 2).setText(str(edited))
            else:
                assert isinstance(dialog, imagetool_dialogs.AssignCoordsDialog)
                dialog._add_literal_edit.setText(str(edited))

        editor = manager._provenance_edit_controller
        accept_dialog(lambda: editor.edit_row(row), pre_call=change_setting)
        expected = (
            scan.assign_attrs(sample=edited)
            if field.kind == "attribute"
            else scan.assign_coords(hv=edited)
        )
        xr.testing.assert_identical(node.current_source_data(), expected)
        manager._data_replace([scan.copy(data=scan.values + 10)], [0])
        xr.testing.assert_identical(
            node.current_source_data(), expected.copy(data=scan.values + 10)
        )


def test_edited_selection_runs_its_filter_once(manager_context, monkeypatch):
    scan = xr.DataArray(np.arange(24.0).reshape(2, 3, 4) ** 2 + 1, dims=("z", "x", "y"))
    original = selection(IselOperation(kwargs={"z": 0}))
    new = IselOperation(kwargs={"z": 1})
    normalize = NormalizeOperation(dims=("x",), mode="min")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        child = manager.add_imagetool_child(
            itool(original.apply(scan), manager=False, execute=False),
            0,
            source_spec=original,
            show=False,
        )
        node = manager._node_for_target(child)
        node.slicer_area.apply_filter_operation(normalize)
        graph = manager._operations.graph
        manager._operations.observe(manager._node_for_target(0))
        editor = manager._provenance_edit_controller
        before = graph.workspace_version, graph.revision_ids, node.snapshot_token
        invalid = provenance_edit_controller._ProvenanceCandidate(
            node,
            "source",
            selection(new, DivideByCoordOperation(coord_name="missing")),
            active_filter_ref=_ProvenanceStepRef("operation", operation_index=1),
        )
        with monkeypatch.context() as patch:
            patch.setattr(
                node,
                "_stage_data_installation",
                lambda *_a, **_kw: pytest.fail("Rejected filter reached a window"),
            )
            with pytest.raises(ValueError, match="missing") as error:
                editor._apply_candidates((invalid,), where="Edit")
        from erlab._provenance._model import failure_message

        assert invalid.spec.operations[-1].derivation_label() in failure_message(
            error.value
        )
        assert before == (
            graph.workspace_version,
            graph.revision_ids,
            node.snapshot_token,
        )
        xr.testing.assert_equal(node.data_for_role("source"), original.apply(scan))

        candidate = provenance_edit_controller._ProvenanceCandidate(
            node, "source", selection(new, graph.display_filter(node.uid))
        )
        calls = []
        apply = NormalizeOperation.apply

        def count(operation, data):
            calls.append(data)
            return apply(operation, data)

        monkeypatch.setattr(NormalizeOperation, "apply", count)
        declare = Mock(wraps=graph.declare_inputs)
        monkeypatch.setattr(graph, "declare_inputs", declare)
        # A stale window description cannot remove a filter from a selection.
        monkeypatch.setattr(node.slicer_area, "_recorded_filter", None)
        editor._apply_candidates((candidate,), where="Edit")
        # The view must not infer the input again from its tree position.
        declare.assert_not_called()
        assert len(calls) == 1
        raw = scan.isel(z=1)
        shown = raw - raw.min("x")
        xr.testing.assert_equal(calls[0], raw)
        xr.testing.assert_equal(node.data_for_role("source"), raw)
        xr.testing.assert_equal(node.data_for_role("displayed"), shown)
        xr.testing.assert_equal(graph.data(graph.current_revision(node.uid)), shown)
        assert graph.declared_selection(node.uid).selection == (new,)
        assert node.source_spec == selection(new)


def test_recorded_restore_reuses_checkpoint_without_orphan(
    qtbot, manager_context
) -> None:
    original = xr.DataArray(np.arange(24.0).reshape(2, 3, 4), dims=("x", "y", "z"))
    with manager_context() as manager:
        tool = erlab.interactive.imagetool.ImageTool(original, _in_manager=True)
        qtbot.addWidget(tool)
        manager.add_imagetool(tool, show=False)
        node = manager._node_for_target(0)
        store = manager._provenance_revisions
        original_revision = node.revision_id_for_role("source")
        operation = AssignAttrsOperation(attrs={"sample": "test"})
        publish_legacy_result(
            node,
            operation.apply(original),
            full_data(operation),
            replay_source_data=original,
        )
        source_spec = public_data(QSelAggregationOperation(dims=("x",)))
        child_tool = erlab.interactive.imagetool.ImageTool(
            source_spec.apply(node.current_source_data()), _in_manager=True
        )
        qtbot.addWidget(child_tool)
        child_uid = manager.add_imagetool_child(
            child_tool, 0, show=False, source_spec=source_spec
        )
        revision_ids = store.revision_ids
        candidate = provenance_edit_controller._ProvenanceCandidate(
            node=node,
            scope="display",
            spec=full_data(),
            recorded_revision=store.bind(original_revision, None),
        )
        manager._provenance_edit_controller._apply_candidates(
            (candidate,), where="Restore"
        )
        assert store.revision_ids == revision_ids
        assert node.current_revision_id == original_revision
        xr.testing.assert_identical(node.current_public_data(), original)
        child = manager._node_for_target(child_uid)
        assert child.source_state == "stale"
        assert child.manager._operations.update(child.uid)
        xr.testing.assert_identical(
            child.current_public_data(), original.qsel.mean("x")
        )


@pytest.mark.parametrize("reopen_result", [False, True])
def test_reopened_filters_support_open_input_and_revert(
    manager_context, monkeypatch, tmp_path, reopen_result
) -> None:
    scan = _provenance_paste_test_data("scan").isel(z=0, drop=True)
    normalize = NormalizeOperation(dims=("x",), mode="min")
    with manager_context() as manager:
        uids = []
        for data in (scan, scan * 2):
            index = manager.add_imagetool(
                itool(data, manager=False, execute=False), show=False
            )
            node = manager._node_for_target(index)
            node.slicer_area._accept_display_filter(normalize)
            uids.append(node.uid)
        first, second = uids
        path = tmp_path / "active.itws"
        workspace = manager._workspace_controller
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        store = manager._provenance_revisions
        primary = graph.current_revision(first)
        other = graph.current_revision(second)
        manager._operations.submit(
            ConcatOperation(input_count=2, dim="series"),
            {"data": Follow(first), "other_0": Follow(second)},
            placement="replace",
            destination=first,
            output_name="combined",
        )
        assert not store.has_data(primary)
        if reopen_result:
            workspace.saving._save_workspace_document(path)
            assert workspace.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            graph = manager._operations.graph
            store = manager._provenance_revisions
        manager.get_imagetool(second).slicer_area._accept_display_filter(None)
        assert not store.has_data(other)
        node = manager._node_for_target(first)
        manager._set_metadata_node(node)
        editor = manager._provenance_edit_controller
        rows = node.derivation_display_rows
        operand = rows[-1].materialized_children()[0]
        row = next(row for row in rows if row.application_id == primary)
        with monkeypatch.context() as patch:
            patch.setattr(graph, "data", lambda key: pytest.fail(f"Read {key}"))
            assert editor.can_open_input_row(operand)[0]
            assert editor.can_revert_row(row)[0]
            assert not editor.can_revert_row(rows[-1])[0]
        editor.open_input_row(operand)
        opened = manager._node_for_target(manager._tool_graph.next_index - 1)
        xr.testing.assert_identical(
            opened.current_public_data(), normalize.apply(scan * 2)
        )
        # The new window is a reader of the exact filtered revision.
        assert graph.current_revision(opened.uid) == other
        manager.remove_imagetool(opened.index)
        assert not store.has_data(other)

        manager._set_metadata_node(node)
        monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
        editor.revert_row(row)
        assert graph.source_revision(first) == primary
        assert store.has_data(primary)
        xr.testing.assert_identical(store.resolve_data(primary), normalize.apply(scan))
        # Looking up the source does not give it an independent reader.
        assert node.revision_id_for_role("source") == primary
        manager._operations.submit(
            ThinOperation(mode="per_dim", factors={"y": 2}),
            {"data": Follow(first)},
            placement="replace",
            destination=first,
            output_name="thinned",
        )
        assert not store.has_data(primary)


@pytest.mark.parametrize("capture_before_reset", [True, False])
def test_legacy_history_keeps_filtered_input_after_graph_closes(
    manager_context, tmp_path, capture_before_reset
) -> None:
    scan = _provenance_paste_test_data("scan")
    normalize = NormalizeOperation(dims=("x",), mode="min")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        node.slicer_area._accept_display_filter(normalize)
        filtered = manager._operations.graph.current_revision(node.uid)
        result = manager._operations.submit(
            QSelAggregationOperation(dims=("z",)),
            {"data": Follow(node.uid)},
            placement="detach",
            output_name="aggregated",
        )
        if not capture_before_reset:
            node.slicer_area._accept_display_filter(None)
            assert not manager._provenance_revisions.has_data(filtered)

        # An independent window can take over the recorded inputs at either point.
        child = manager._node_for_target(result)
        manager.add_imagetool(
            itool(child.current_public_data(), manager=False, execute=False),
            provenance_spec=child.provenance_spec,
            show=False,
        )
        assert manager._provenance_revisions.has_data(filtered)
        workspace = manager._workspace_controller
        path = tmp_path / "shared.itws"
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        manager.remove_imagetool(1)
        manager.remove_imagetool(0)
        graph = manager._operations.graph
        assert not graph.entry_ids
        assert filtered in graph.checkpoint_ids
        store = manager._provenance_revisions
        xr.testing.assert_identical(store.resolve_data(filtered), normalize.apply(scan))
        # Save the independent reader without any of the original windows.
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        assert graph.revision(filtered).producer.operation == DisplayFilter(
            operation=normalize, input_dims=scan.dims
        )
        xr.testing.assert_identical(graph.data(filtered), normalize.apply(scan))
        manager.remove_all_tools()
        assert not graph.revision_ids


def test_reopened_replacement_edits_the_recorded_thin_input(
    qtbot, accept_dialog, manager_context, tmp_path
) -> None:
    scan = _provenance_paste_test_data("scan").assign_coords(z=np.arange(5.0))
    updated = (scan + 100).rename("scan")
    with manager_context() as manager:
        source = itool(scan, manager=False, execute=False)
        manager.add_imagetool(source, show=False)
        thin = imagetool_dialogs.ThinDialog(source.slicer_area)
        qtbot.addWidget(thin)
        thin.restore_transform_operation(
            ThinOperation(mode="per_dim", factors={"z": 2})
        )
        set_transform_launch_mode(thin, "detach")
        thin.accept()
        node = manager._node_for_target(1)
        graph = manager._operations.graph
        thin_id = graph.source_revision(node.uid)
        aggregate = imagetool_dialogs.AggregateDialog(node.slicer_area)
        qtbot.addWidget(aggregate)
        _set_aggregate(aggregate, dims=("x",), func="mean")
        set_transform_launch_mode(aggregate, "replace")
        aggregate.accept()
        aggregate_id = graph.source_revision(node.uid)
        source.slicer_area.replace_source_data(updated)
        manager.get_imagetool(1).hide()

        path = tmp_path / "stale.itws"
        workspace = manager._workspace_controller
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(1)
        graph = manager._operations.graph
        manager._set_metadata_node(node)
        rows = [row for row in node.derivation_display_rows if row.application_id]
        assert [row.application_id for row in rows] == [thin_id, aggregate_id]
        assert node.imagetool is None
        editor = manager._provenance_edit_controller
        assert all(editor.can_edit_row(row)[0] for row in rows)

        def change_factor(dialog):
            assert dialog.factor_spins["z"].value() == 2
            dialog.factor_spins["z"].setValue(3)

        accept_dialog(lambda: editor.edit_row(rows[0]), pre_call=change_factor)
        xr.testing.assert_identical(
            node.current_source_data(), scan.thin(z=3).qsel.mean("x")
        )
        assert manager._operations.output_name(node.uid) == "aggregated"
        assert graph.is_stale(node.uid)
        edited = [row for row in node.derivation_display_rows if row.application_id]
        thin_history = editor._display_spec_for_row(node, edited[0])
        assert thin_history.active_name == "thinned"
        graph.refresh(node.uid)
        xr.testing.assert_identical(
            node.current_source_data(), updated.thin(z=3).qsel.mean("x")
        )


def test_filtered_replacement_edit_and_paste_after_reopen(
    qtbot, accept_dialog, manager_context, monkeypatch, tmp_path
) -> None:
    scan = _provenance_paste_test_data("scan").assign_coords(z=np.arange(5.0))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source_uid = manager._node_for_target(0).uid
        uid = manager._operations.submit(
            ThinOperation(mode="per_dim", factors={"z": 2}),
            {"data": Follow(source_uid, role="displayed")},
            placement="detach",
            output_name="thinned",
        )
        node = manager._node_for_target(uid)
        graph = manager._operations.graph
        original = graph.current_revision(source_uid)
        normalize = NormalizeOperation(dims=("y",), mode="min")
        node.slicer_area.apply_filter_operation(normalize)
        filtered = graph.current_revision(uid)
        dialog = imagetool_dialogs.AggregateDialog(node.slicer_area)
        qtbot.addWidget(dialog)
        _set_aggregate(dialog, dims=("x",), func="mean")
        set_transform_launch_mode(dialog, "replace")
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        revision = graph.source_revision(uid)
        assert graph.revision(revision).producer.revisions_by_slot() == {
            "data": filtered
        }
        assert not manager._provenance_revisions.has_data(filtered)
        assert filtered not in manager._provenance_revisions._data

        workspace = tmp_path / "filtered.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        area = manager.get_imagetool(uid).slicer_area
        node = manager._node_for_target(uid)
        graph = manager._operations.graph
        assert graph.is_virtual(filtered)
        assert not manager._provenance_revisions.has_data(filtered)
        displayed = normalize.apply(scan.thin(z=2))
        xr.testing.assert_identical(graph.data(filtered), displayed)
        xr.testing.assert_identical(area.displayed_data, displayed.qsel.mean("x"))

        manager._set_metadata_node(node)
        editor = manager._provenance_edit_controller
        row = next(
            row
            for row in node.derivation_display_rows
            if row.application_id == revision
        )
        assert editor.can_edit_row(row) == (True, "")
        accept_dialog(
            lambda: editor.edit_row(row),
            pre_call=lambda dialog: _set_aggregate(dialog, dims=("x",), func="sum"),
        )
        edited = displayed.qsel.sum("x")
        xr.testing.assert_identical(area.displayed_data, edited)

        updated = (scan**2).rename(scan.name)
        manager.get_imagetool(source_uid).slicer_area.replace_source_data(updated)
        manager.tree_view.clearSelection()
        select_tools(manager, [node.index])
        manager._update_info()
        _set_provenance_steps_clipboard(
            (AssignAttrsOperation(attrs={"units": "counts"}),)
        )
        manager._metadata_paste_steps_action.trigger()
        expected = edited.assign_attrs(units="counts")
        xr.testing.assert_identical(area.displayed_data, expected)
        assert graph.followed_entries(uid) == {source_uid}
        assert graph.is_stale(uid)

        copied = []
        inputs = []

        def checkpoint(key, _reserved):
            inputs.append(key)
            return "scan"

        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        manager._metadata_copy_full_action.trigger()
        assert inputs == [original]
        (code,) = copied
        replay = _exec_generated_code(code, {"scan": scan})
        assert manager._operations.output_name(uid) == "derived"
        xr.testing.assert_identical(replay["derived"], expected)

        graph.refresh(uid)
        refreshed = normalize.apply(updated.thin(z=2)).qsel.sum("x")
        xr.testing.assert_identical(
            area.displayed_data, refreshed.assign_attrs(units="counts")
        )
        assert not graph.is_stale(uid)


def test_manager_provenance_native_transform_edit_mode_uses_dialog_operations(
    qtbot,
) -> None:
    data = xr.DataArray(
        np.arange(3 * 4 * 2, dtype=float).reshape((3, 4, 2)),
        dims=("x", "y", "z"),
        coords={"x": [0.0, 1.0, 2.0], "y": np.arange(4), "z": [0.0, 1.0]},
    )
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    dialog = imagetool_dialogs.AggregateDialog(
        tool.slicer_area,
        provenance_edit_mode=True,
    )

    assert not hasattr(dialog, "launch_mode_combo")
    provenance_edit_controller._ProvenanceEditController._restore_native_edit_dialog(
        dialog,
        (QSelAggregationOperation(dims=("y",), func="mean"),),
        "dims",
    )
    _set_aggregate(dialog, dims=("x",), func="sum")

    assert dialog.provenance_edit_operations() == [
        QSelAggregationOperation(dims=("x",), func="sum")
    ]


def test_manager_denoise_provenance_editor_restores_and_copies_parameters(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    data = xr.DataArray(np.arange(24.0).reshape(2, 3, 4), dims=("alpha", "beta", "eV"))
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    operation = DenoiseOperation(
        along="beta",
        resize=(8, 10),
        model_path=str(tmp_path / "custom.onnx"),
        tta=False,
        restore_scale=False,
        restore_size=False,
        num_threads=3,
        provider="coreml",
    )
    spec = full_data(operation)
    node = _fake_edit_node(spec)
    node.replay_source_data = xr.DataArray([1.0])
    controller = _fake_edit_controller(node)
    assert controller.can_edit_row(spec.display_rows()[1]) == (True, "")
    assert provenance_editors._dialog_class_for_operation(operation) is (
        imagetool_dialogs._DenoiseDialog
    )

    dialog = imagetool_dialogs._DenoiseDialog(
        tool.slicer_area, provenance_edit_mode=True
    )
    provenance_edit_controller._ProvenanceEditController._restore_native_edit_dialog(
        dialog, (operation,), None
    )
    assert dialog.provenance_edit_operations() == [operation]
    assert dialog.provider_combo.currentData() == "coreml"

    dialog.energy_spin.setValue(12)
    dialog.angle_spin.setValue(14)
    dialog.threads_spin.setValue(2)
    dialog.provider_combo.setCurrentIndex(dialog.provider_combo.findData("cpu"))
    dialog.tta_check.setChecked(True)
    dialog.scale_check.setChecked(True)
    dialog.size_check.setChecked(True)
    dialog.along_combo.setCurrentIndex(dialog.along_combo.findData("alpha"))
    expected = operation.model_copy(
        update={
            "along": "alpha",
            "resize": (12, 14),
            "tta": True,
            "restore_scale": True,
            "restore_size": True,
            "num_threads": 2,
            "provider": "cpu",
        }
    )
    assert dialog.provenance_edit_operations() == [expected]

    calls = []

    @functools.wraps(erlab.analysis.image.ml.denoise)
    def fake_denoise(input_data: xr.DataArray, **kwargs: typing.Any) -> xr.DataArray:
        calls.append(kwargs)
        return input_data + 7

    monkeypatch.setattr(erlab.analysis.image.ml, "denoise", fake_denoise)
    namespace = {"era": erlab.analysis, "data": data}
    exec(f"result = {dialog.make_code()}", namespace, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["result"], data + 7)
    assert calls == [expected.kwargs]


def test_manager_denoise_provenance_editor_model_picker(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    data = xr.DataArray(np.ones((3, 4)), dims=("beta", "eV"))
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    dialog = imagetool_dialogs._DenoiseDialog(
        tool.slicer_area, provenance_edit_mode=True
    )
    model_path = str(tmp_path / "custom.onnx")
    responses = iter((("", ""), (model_path, "ONNX models (*.onnx)"), ("", "")))
    calls = []

    def choose_file(parent, title, directory, name_filter):
        calls.append((parent, directory, name_filter))
        return next(responses)

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", choose_file)
    assert dialog.source_transform_operation().model_path is None
    assert dialog.use_bundled_model_btn.isHidden()
    dialog.choose_model_btn.click()
    assert dialog.source_transform_operation().model_path is None
    dialog.choose_model_btn.click()
    assert dialog.source_transform_operation().model_path == model_path
    assert dialog.model_label.toolTip() == QtCore.QDir.toNativeSeparators(model_path)
    assert not dialog.use_bundled_model_btn.isHidden()
    dialog.choose_model_btn.click()
    assert dialog.source_transform_operation().model_path == model_path
    assert calls[-1][1] == model_path
    assert calls[0][0] is dialog
    assert "*.onnx" in calls[0][2]
    dialog.use_bundled_model_btn.click()
    assert dialog.source_transform_operation().model_path is None
    assert dialog.use_bundled_model_btn.isHidden()


def test_manager_denoise_provenance_editor_restores_square_grid_and_checks_dimensions(
    qtbot,
) -> None:
    data = xr.DataArray(np.ones((3, 4)), dims=("beta", "eV"))
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    dialog = imagetool_dialogs._DenoiseDialog(
        tool.slicer_area, provenance_edit_mode=True
    )
    dialog.restore_transform_operation(DenoiseOperation(along="beta", resize=16))
    assert dialog.source_transform_operation().resize == (16, 16)
    with pytest.raises(ValueError, match=r"Dimension.*alpha.*not available"):
        dialog.restore_transform_operation(DenoiseOperation(along="alpha"))

    missing_energy = erlab.interactive.imagetool.ImageTool(data.rename(eV="x"))
    qtbot.addWidget(missing_energy)
    invalid_dialog = imagetool_dialogs._DenoiseDialog(
        missing_energy.slicer_area, provenance_edit_mode=True
    )
    with pytest.raises(ValueError, match="energy and angle dimensions"):
        invalid_dialog.source_transform_operation()


def test_manager_provenance_native_edit_mode_uses_dialog_accept_validation(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = xr.DataArray(
        np.arange(3 * 4, dtype=float).reshape((3, 4)),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(4)},
    )
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    dialog = imagetool_dialogs.AggregateDialog(
        tool.slicer_area,
        provenance_edit_mode=True,
    )
    _set_aggregate(dialog, dims=("x", "y"), func="mean")

    warnings_shown: list[tuple[object, ...]] = []

    def _record_warning(*args: object) -> QtWidgets.QMessageBox.StandardButton:
        warnings_shown.append(args)
        return QtWidgets.QMessageBox.StandardButton.Ok

    def _unexpected_provenance_accept() -> None:
        raise AssertionError("dialog validation must run before edit acceptance")

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)
    monkeypatch.setattr(
        dialog,
        "_accept_provenance_edit",
        _unexpected_provenance_accept,
    )
    dialog.buttonBox.accepted.emit()

    assert warnings_shown
    assert dialog.result() != int(QtWidgets.QDialog.DialogCode.Accepted)


def test_editing_concat_preserves_omitted_arguments(qtbot):
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    operation = ConcatOperation(input_count=2, dim="scan", join="inner")
    dialog = provenance_editors._ConcatOperationEditDialog(operation, parent)
    qtbot.addWidget(dialog)
    dialog._dim_line.setText("temperature")
    assert dialog.operation().kwargs == {"dim": "temperature", "join": "inner"}


def test_manager_concat_operation_editor_restores_and_validates_options(
    qtbot, monkeypatch
) -> None:
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    operation = ConcatOperation(
        input_count=3,
        dim="sample temperature",
        coords="all",
        compat="equals",
        join="inner",
        combine_attrs="drop",
        group=OperationGroupMarker(kind="action", id="concat", index=0, size=1),
    )
    dialog = provenance_editors._ConcatOperationEditDialog(
        operation, typing.cast("typing.Any", parent)
    )
    qtbot.addWidget(dialog)
    dialog.open()
    assert dialog.concat_kwargs() == operation.kwargs
    assert all(
        widget.isHidden()
        for widget in (
            dialog._result_combo,
            dialog._replace_target_combo,
            dialog._sources_combo,
        )
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *_args: warnings.append("invalid")
    )
    dialog._dim_line.clear()
    dialog.accept()
    assert dialog.result() != int(QtWidgets.QDialog.DialogCode.Accepted)
    dialog._dim_line.setText("run")
    dialog._concat_options["coords"].setCurrentText("different")
    dialog._concat_options["compat"].setCurrentText("override")
    dialog.accept()
    assert dialog.result() != int(QtWidgets.QDialog.DialogCode.Accepted)
    assert len(warnings) == 2
    dialog._concat_options["coords"].setCurrentText("minimal")
    dialog.accept()
    assert dialog.result() == int(QtWidgets.QDialog.DialogCode.Accepted)
    assert dialog.operation() == ConcatOperation(
        input_count=3,
        dim="run",
        coords="minimal",
        compat="override",
        join="inner",
        combine_attrs="drop",
        group=operation.group,
    )


@pytest.mark.parametrize("target_count", [1, 2])
@pytest.mark.parametrize("cancel", [False, True])
def test_manager_edit_concat_preserves_bound_inputs(
    qtbot, accept_dialog, manager_context, monkeypatch, target_count, cancel
) -> None:
    inputs = [
        xr.DataArray(
            np.arange(6.0).reshape(2, 3) + offset,
            dims=("y", "x"),
            coords={"y": [0, 1], "x": [0, 1, 2]},
            name="spectrum",
        )
        for offset in (0, 10)
    ]
    with manager_context() as manager:
        for data in inputs:
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data), show=False
            )
        nodes = []
        for index in range(target_count):
            manager.tree_view.clearSelection()
            select_tools(manager, [0, 1])
            accept_dialog(
                manager.concat_action.trigger,
                pre_call=lambda dialog: dialog._dim_line.setText("scan"),
            )
            nodes.append(manager._node_for_target(index + 2))
        manager.tree_view.clearSelection()
        select_tools(manager, [node.index for node in nodes])
        specs = [node.provenance_spec for node in nodes]
        snapshots = [node.snapshot_token for node in nodes]
        before = [node.current_source_data().copy(deep=True) for node in nodes]
        rows = [
            next(
                row
                for row in spec.display_rows()
                if row.edit_ref == _ProvenanceStepRef("operation", operation_index=0)
            )
            for spec in specs
        ]
        controller = manager._provenance_edit_controller
        monkeypatch.setattr(
            controller, "_show_unavailable", lambda reason: pytest.fail(reason)
        )
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda _title, exc: pytest.fail(str(exc)),
        )
        targets = tuple((node.uid, row) for node, row in zip(nodes, rows, strict=True))
        assert controller.can_edit_rows(targets) == (True, "")

        def configure(dialog: provenance_editors._ConcatOperationEditDialog) -> None:
            assert dialog.operation() == specs[0].operations[0]
            dialog._dim_line.setText("run")
            dialog._concat_options["combine_attrs"].setCurrentText("drop")

        edit = (
            (lambda: controller._edit_operation_row(nodes[0], rows[0]))
            if target_count == 1
            else lambda: controller.edit_rows(targets)
        )
        accept_dialog(
            edit,
            pre_call=configure,
            accept_call=(lambda dialog: dialog.reject()) if cancel else None,
        )
        for node, original, token, previous in zip(
            nodes, specs, snapshots, before, strict=True
        ):
            current = node.provenance_spec
            assert current.script_inputs == original.script_inputs
            assert current.primary_input == original.primary_input
            assert current.steps[0].input_bindings == original.steps[0].input_bindings
            assert current.operations[0].input_count == 2
            assert (
                provenance_code_trust_entries(current, location_prefix="edited") == ()
            )
            if cancel:
                assert current == original
                assert node.snapshot_token == token
                xr.testing.assert_identical(node.current_source_data(), previous)
            else:
                assert current.operations[0].dim == "run"
                expected = xr.concat(
                    inputs,
                    dim="run",
                    coords="minimal",
                    compat="override",
                    join="outer",
                    combine_attrs="drop",
                )
                xr.testing.assert_identical(node.current_source_data(), expected)
                code = current.display_code()
                namespace = _exec_generated_code(
                    code, {"data": inputs[0], "other_0": inputs[1]}
                )
                xr.testing.assert_identical(namespace["derived"], expected)
        for index, data in enumerate(inputs):
            xr.testing.assert_identical(
                manager._node_for_target(index).current_source_data(), data
            )


def test_edit_reopened_concat_keeps_fixed_and_closed_inputs(
    accept_dialog, manager_context, monkeypatch, tmp_path
) -> None:
    scan = _provenance_paste_test_data("scan").isel(z=0, drop=True)
    inputs = [scan, scan + 10, scan + 20]
    with manager_context() as manager:
        for data in inputs:
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        select_tools(manager, [0, 1, 2])

        def replace_second(dialog):
            dialog._result_combo.setCurrentIndex(
                dialog._result_combo.findData(dialog._RESULT_REPLACE)
            )
            dialog._replace_target_combo.setCurrentIndex(
                dialog._replace_target_combo.findData(1)
            )

        accept_dialog(manager.concat_action.trigger, pre_call=replace_second)
        first, result, last = (manager._node_for_target(i) for i in range(3))
        updated = scan + 30
        last.slicer_area.replace_source_data(updated)
        manager.remove_imagetool(last.index)
        result = _reopen_history(manager, result.uid, tmp_path / "concat.itws")
        graph = manager._operations.graph
        revision = graph.source_revision(result.uid)
        recorded = graph.revision(revision).producer
        row = next(
            row
            for row in result.derivation_display_rows
            if row.application_id == revision
        )
        editor = manager._provenance_edit_controller
        assert editor.can_edit_row(row) == (True, "")
        assert result.imagetool is None
        monkeypatch.setattr(
            editor, "_show_failed", lambda _, exc: pytest.fail(str(exc))
        )
        accept_dialog(
            lambda: editor.edit_row(row),
            pre_call=lambda dialog: dialog._dim_line.setText("run"),
        )
        edited = graph.revision(graph.source_revision(result.uid)).producer
        assert edited.operation.dim == "run"
        assert edited.operands == recorded.operands
        history = manager._operations.history_spec(result)
        assert [
            (item.node_uid, item.follow_source, item.data_role)
            for item in history.replay_inputs
        ] == [
            (first.uid, True, "source"),
            (None, False, "source"),
            (last.uid, True, "source"),
        ]
        assert graph.entry(result.uid).recipe.inputs == (
            ("data", Follow(first.uid, "source")),
            ("other_0", Pin(recorded.revisions_by_slot()["other_0"])),
            ("other_1", Follow(last.uid, "source")),
        )
        assert graph.is_stale(result.uid)
        xr.testing.assert_identical(
            result.current_source_data(), xr.concat(inputs, **edited.operation.kwargs)
        )
        graph.refresh(result.uid)
        xr.testing.assert_identical(
            result.current_source_data(),
            xr.concat([*inputs[:2], updated], **edited.operation.kwargs),
        )


def test_manager_concat_editor_keeps_complete_operation_groups() -> None:
    concat, selection_operation = stamp_operation_group(
        (ConcatOperation(input_count=2, dim="scan"), IselOperation(kwargs={"x": 0})),
        kind="action",
    )
    spec = recipe(
        ReplayStep(operation=concat, input_bindings={"other_0": "second"}),
        ReplayStep(operation=selection_operation),
        start_label="Concatenate and select",
        active_name="derived",
        script_inputs=(ScriptInput(name="first"), ScriptInput(name="second")),
        primary_input="first",
    )
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    row = next(
        row
        for row in spec.display_rows()
        if row.edit_ref == _ProvenanceStepRef("operation", operation_index=0)
    )
    assert controller.can_edit_row(row)[0] is False


@pytest.mark.parametrize("target_count", [1, 2])
def test_manager_invalid_concat_edit_preserves_all_targets(
    qtbot, accept_dialog, manager_context, monkeypatch, target_count
) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("y", "x"),
        coords={"y": [0, 1], "x": [0, 1, 2]},
    )
    with manager_context() as manager:
        sources = [
            data,
            data + 10,
            data + 20,
            (data + 30).assign_coords(y=[1, 2]),
        ]
        for value in sources:
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(value), show=False
            )
        nodes = []
        for pair in ((0, 1), (2, 3))[-target_count:]:
            target = manager.ntools
            manager.tree_view.clearSelection()
            select_tools(manager, list(pair))
            accept_dialog(manager.concat_action.trigger)
            nodes.append(manager._node_for_target(target))
        manager.tree_view.clearSelection()
        select_tools(manager, [node.index for node in nodes])
        specs = [node.provenance_spec for node in nodes]
        snapshots = [node.snapshot_token for node in nodes]
        previous = [node.current_source_data().copy(deep=True) for node in nodes]
        rows = [
            next(
                row
                for row in spec.display_rows()
                if row.edit_ref == _ProvenanceStepRef("operation", operation_index=0)
            )
            for spec in specs
        ]
        controller = manager._provenance_edit_controller
        targets = tuple((node.uid, row) for node, row in zip(nodes, rows, strict=True))
        assert controller.can_edit_rows(targets) == (True, "")
        failures: list[Exception] = []
        monkeypatch.setattr(
            controller, "_show_failed", lambda _title, exc: failures.append(exc)
        )
        monkeypatch.setattr(
            controller, "_show_unavailable", lambda reason: pytest.fail(reason)
        )
        if target_count == 1:
            with pytest.raises(provenance_edit_controller._ProvenanceReplayFailure):
                accept_dialog(
                    lambda: controller._edit_operation_row(nodes[0], rows[0]),
                    pre_call=lambda dialog: dialog._concat_options[
                        "join"
                    ].setCurrentText("exact"),
                )
        else:
            accept_dialog(
                lambda: controller.edit_rows(targets),
                pre_call=lambda dialog: dialog._concat_options["join"].setCurrentText(
                    "exact"
                ),
            )
            assert len(failures) == 1
        for node, spec, token, value in zip(
            nodes, specs, snapshots, previous, strict=True
        ):
            assert node.provenance_spec == spec
            assert node.snapshot_token == token
            xr.testing.assert_identical(node.current_source_data(), value)


def test_rebinding_one_shift_keeps_the_other_use_of_a_shared_offset(
    manager_context, monkeypatch
):
    data = xr.DataArray(
        np.arange(27.0).reshape(3, 9),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.arange(9.0)},
        name="scan",
    )
    offsets = xr.DataArray(
        [0.0, 1.0, -1.0], dims="x", coords={"x": np.arange(3)}, name="offsets"
    )
    alternate = offsets + 1
    with manager_context() as manager:
        for value in (data, offsets, alternate):
            manager.add_imagetool(
                itool(value, manager=False, execute=False), show=False
            )
        source, first, second = (manager._node_for_target(i) for i in range(3))
        step = ShiftFromInputOperation(along="eV", negate=False)
        recorded = _legacy_two_input_spec(
            manager,
            (0, 1),
            step,
            active_name="shifted",
            input_names=("data", "shift"),
            detached_input_uid=source.uid,
            data_role="source",
        )
        recorded = recorded.model_copy(update={"steps": recorded.steps * 2})
        shift = erlab.analysis.transform.shift
        original = shift(shift(data, offsets, along="eV"), offsets, along="eV")
        publish_legacy_result(source, original, recorded, replay_source_data=data)
        spec = source.provenance_spec
        row = next(
            row
            for row in spec.display_rows()
            if row.edit_ref == _ProvenanceStepRef("operation", operation_index=0)
        )

        def choose_offset(dialog):
            dialog.shift_tool_selector.set_current_uid(second.uid)
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(imagetool_dialogs.ShiftDialog, "exec", choose_offset)
        manager._provenance_edit_controller._edit_operation_row(source, row)
        expected = shift(shift(data, alternate, along="eV"), offsets, along="eV")
        xr.testing.assert_identical(source.current_source_data(), expected)
        assert manager._operations.graph.followed_entries(source.uid) == {
            first.uid,
            second.uid,
        }
        edited = source.provenance_spec
        copied = _exec_generated_code(
            edited.display_code(),
            {"data": data, "shift": offsets, "shift_1": alternate},
        )
        xr.testing.assert_identical(copied[edited.active_name], expected)


def test_manager_edit_bound_shift_rebinds_without_script_code(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: typing.Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
        name="data",
    )
    first_shift = xr.DataArray(
        [0.0, 0.1, -0.1], dims="x", coords={"x": np.arange(3)}, name="first"
    )
    second_shift = xr.DataArray(
        [0.1, 0.0, -0.1], dims="x", coords={"x": np.arange(3)}, name="second"
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        itool(data, link=False, manager=True)
        itool(first_shift, link=False, manager=True)
        itool(second_shift, link=False, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        source_node = manager._node_for_target(0)
        first_shift_node = manager._node_for_target(1)
        second_shift_node = manager._node_for_target(2)
        create_dialog = imagetool_dialogs.ShiftDialog(
            manager.get_imagetool(0).slicer_area
        )
        qtbot.addWidget(create_dialog)
        provenance_edit_controller._ProvenanceEditController._restore_bound_shift_dialog(
            create_dialog,
            ShiftFromInputOperation(negate=True, along="eV"),
            None,
        )
        create_dialog.shift_source_combo.setCurrentIndex(
            create_dialog.shift_source_combo.findData(
                create_dialog._SOURCE_MANAGER, QtCore.Qt.ItemDataRole.UserRole
            )
        )
        create_dialog.shift_tool_selector.set_current_uid(first_shift_node.uid)
        create_dialog.launch_mode_combo.setCurrentIndex(
            create_dialog.launch_mode_combo.findData(
                "replace", QtCore.Qt.ItemDataRole.UserRole
            )
        )
        create_dialog.accept()

        spec = source_node.provenance_spec
        assert spec is not None
        crop = IselOperation(kwargs={"x": slice(0, 2)})
        publish_legacy_result(
            source_node,
            crop.apply(fetch(0)),
            spec.append_operations(crop),
            replay_source_data=data,
        )
        spec = source_node.provenance_spec
        assert spec is not None
        row = next(
            row
            for row in spec.display_rows()
            if row.edit_ref is not None
            and isinstance(
                spec._operation_for_ref(row.edit_ref), ShiftFromInputOperation
            )
        )
        controller = manager._provenance_edit_controller
        original_data = fetch(0)
        original_spec = source_node.provenance_spec

        def reject_edit(_dialog: QtWidgets.QDialog) -> int:
            return int(QtWidgets.QDialog.DialogCode.Rejected)

        monkeypatch.setattr(imagetool_dialogs.ShiftDialog, "exec", reject_edit)
        controller._edit_operation_row(source_node, row)
        assert source_node.provenance_spec == original_spec
        xr.testing.assert_identical(fetch(0), original_data)

        def accept_second_shift(dialog: imagetool_dialogs.ShiftDialog) -> int:
            assert dialog.slicer_area.data.sizes["x"] == 3
            assert second_shift_node.uid in dialog.shift_tool_selector.candidate_uids
            dialog.shift_tool_selector.set_current_uid(second_shift_node.uid)
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(imagetool_dialogs.ShiftDialog, "exec", accept_second_shift)
        controller._edit_operation_row(source_node, row)

        rebound_spec = source_node.provenance_spec
        assert rebound_spec is not None
        rebound_operation = next(
            operation
            for operation in rebound_spec.operations
            if isinstance(operation, ShiftFromInputOperation)
        )
        assert isinstance(rebound_operation, ShiftFromInputOperation)
        assert not any(
            isinstance(operation, ScriptCodeOperation)
            for operation in rebound_spec.operations
        )
        assert rebound_spec.script_inputs[-1].node_uid == second_shift_node.uid
        xr.testing.assert_identical(
            fetch(0),
            erlab.analysis.transform.shift(data, -second_shift, along="eV").isel(
                x=slice(0, 2)
            ),
        )
        generated = _exec_generated_code(
            rebound_spec.display_code(),
            {"data": data, "shift": second_shift},
        )
        xr.testing.assert_identical(generated[rebound_spec.active_name], fetch(0))

        stale_spec = source_node.provenance_spec
        stale_data = fetch(0)
        after_accept = False
        original_candidate_data = imagetool_dialogs.ShiftDialog._candidate_data

        def select_stale_candidate(dialog: imagetool_dialogs.ShiftDialog) -> int:
            nonlocal after_accept
            dialog.shift_tool_selector.set_current_uid(first_shift_node.uid)
            after_accept = True
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        def reject_stale_candidate(
            dialog: imagetool_dialogs.ShiftDialog,
            manager: typing.Any,
            uid: str,
            source: xr.DataArray,
        ) -> xr.DataArray:
            if after_accept and uid == first_shift_node.uid:
                raise ValueError("The selected shift ImageTool is not current.")
            return original_candidate_data(dialog, manager, uid, source)

        monkeypatch.setattr(
            imagetool_dialogs.ShiftDialog, "exec", select_stale_candidate
        )
        monkeypatch.setattr(
            imagetool_dialogs.ShiftDialog,
            "_candidate_data",
            reject_stale_candidate,
        )
        with pytest.raises(ValueError, match="not current"):
            controller._edit_operation_row(source_node, row)
        assert source_node.provenance_spec == stale_spec
        xr.testing.assert_identical(fetch(0), stale_data)

        monkeypatch.setattr(
            imagetool_dialogs.ShiftDialog,
            "_candidate_data",
            original_candidate_data,
        )
        manager.remove_imagetool(2)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        def replace_missing_shift(dialog: imagetool_dialogs.ShiftDialog) -> int:
            dialog.shift_tool_selector.set_current_uid(first_shift_node.uid)
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(
            imagetool_dialogs.ShiftDialog, "exec", replace_missing_shift
        )
        controller._edit_operation_row(source_node, row)
        repaired_spec = source_node.provenance_spec
        assert repaired_spec is not None
        assert repaired_spec.script_inputs[-1].node_uid == first_shift_node.uid
        xr.testing.assert_identical(
            fetch(0),
            erlab.analysis.transform.shift(data, -first_shift, along="eV").isel(
                x=slice(0, 2)
            ),
        )


@pytest.fixture
def managed_bound_shift(qtbot, manager_context, tmp_path):
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
        name="scan",
    )
    offsets = xr.DataArray(
        [0.0, 0.1, -0.1], dims="x", coords={"x": np.arange(3)}, name="offsets"
    )
    path = tmp_path / "scan.nc"
    data.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        manager.add_imagetool(itool(offsets, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        offset = manager._node_for_target(1)
        dialog = imagetool_dialogs.ShiftDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.shift_source_combo.setCurrentIndex(
            dialog.shift_source_combo.findData(dialog._SOURCE_MANAGER)
        )
        dialog.shift_tool_selector.set_current_uid(offset.uid)
        set_transform_launch_mode(dialog, "detach")
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        yield manager, source, offset, manager._node_for_target(2), data, offsets


@pytest.mark.parametrize(
    "offset_change", ["recalibrated", "closed", "reopened", "explicit_rebind"]
)
def test_native_shift_edit_uses_recorded_offset(
    managed_bound_shift, monkeypatch, offset_change, tmp_path
) -> None:
    manager, source, offset, result, data, offsets = managed_bound_shift
    graph = manager._operations.graph
    original_revision = graph.source_revision(result.uid)
    original_application = graph.revision(original_revision).producer
    original_shift = original_application.revisions_by_slot()["shift"]

    updated_offsets = offsets + 0.05
    if offset_change == "recalibrated":
        updated_offsets = updated_offsets.assign_coords(x=offsets.x + 1)
    offset.slicer_area.replace_source_data(updated_offsets)
    updated_shift = graph.source_revision(offset.uid)
    if offset_change in {"closed", "reopened"}:
        manager.remove_imagetool(offset.index)
    if offset_change == "reopened":
        result = _reopen_history(manager, result.uid, tmp_path / "shift.itws")
        graph = manager._operations.graph
    assert graph.is_stale(result.uid)
    manager._set_metadata_node(result)
    row = next(
        row
        for row in result.derivation_display_rows
        if row.application_id == original_revision
    )
    assert manager._provenance_edit_controller.can_edit_row(row)[0]
    if offset_change == "reopened":
        assert result.imagetool is None
    monkeypatch.setattr(
        manager._provenance_edit_controller,
        "_show_failed",
        lambda _, exc: pytest.fail(str(exc)),
    )

    def edit(dialog: imagetool_dialogs.ShiftDialog) -> int:
        assert dialog.uses_recorded_shift
        assert dialog.shift_tool_selector.current_uid is None
        ok = dialog.buttonBox.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        assert ok is not None
        assert ok.isEnabled()
        if offset_change == "explicit_rebind":
            dialog.shift_source_combo.setCurrentIndex(
                dialog.shift_source_combo.findData(dialog._SOURCE_MANAGER)
            )
            assert not ok.isEnabled()
            dialog.shift_tool_selector.set_current_uid(offset.uid)
            assert ok.isEnabled()
        dialog.negate_check.setChecked(False)
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(imagetool_dialogs.ShiftDialog, "exec", edit)
    manager._provenance_edit_controller.edit_row(row)

    edited_revision = graph.source_revision(result.uid)
    assert edited_revision != original_revision
    applied = graph.revision(edited_revision).producer
    rebound = offset_change == "explicit_rebind"
    assert applied.revisions_by_slot()["shift"] == (
        updated_shift if rebound else original_shift
    )
    xr.testing.assert_identical(
        result.current_source_data(),
        erlab.analysis.transform.shift(
            data, updated_offsets if rebound else offsets, along="eV"
        ),
    )
    assert graph.is_stale(result.uid) != rebound
    assert graph.followed_entries(result.uid) == {source.uid, offset.uid}
    assert dict(graph.next_inputs(result.uid))["shift"] == updated_shift
    if offset_change in {"closed", "reopened"}:
        assert offset.uid not in graph
        assert manager._operations.update(result.uid)
        xr.testing.assert_identical(
            result.current_source_data(),
            erlab.analysis.transform.shift(data, updated_offsets, along="eV"),
        )


@pytest.mark.parametrize("route", ["window", "menu", "badge", "badge_cancel"])
def test_native_shift_reload_routes_keep_graph_recipe(
    qtbot, managed_bound_shift, accept_dialog, route, tmp_path
) -> None:
    manager, source, offset, result, data, offsets = managed_bound_shift
    graph = manager._operations.graph
    original_revision = graph.source_revision(result.uid)
    new_scan = data + 10
    new_scan.to_netcdf(tmp_path / "scan.nc", engine="h5netcdf")
    updated_offsets = offsets + 0.05
    offset.slicer_area.replace_source_data(updated_offsets)
    qtbot.wait_until(lambda: manager.dependency_status_for_uid(result.uid) == "changed")
    manager._set_metadata_node(result)
    assert not manager.metadata_provenance_page.sources.isHidden()

    if route == "window":
        assert result.reload_source_data()
    elif route == "menu":
        select_tools(manager, [result.index])
        manager.reload_selected()
    else:
        accept_dialog(
            result.show_source_update_dialog,
            accept_call=lambda dialog: (
                dialog.reject()
                if route == "badge_cancel"
                else dialog.update_button.click()
            ),
        )

    cancelled = route == "badge_cancel"
    assert graph.has_recipe(result.uid)
    assert graph.followed_entries(result.uid) == {source.uid, offset.uid}
    assert graph.is_stale(result.uid) == cancelled
    assert (graph.source_revision(result.uid) == original_revision) == cancelled
    manager._set_metadata_node(result)
    assert not manager.metadata_provenance_page.sources.isHidden()
    xr.testing.assert_identical(
        result.current_source_data(),
        erlab.analysis.transform.shift(
            new_scan if route in {"window", "menu"} else data,
            -(offsets if cancelled else updated_offsets),
            along="eV",
        ),
    )


@pytest.mark.parametrize("route", ["history", "file_details"])
@pytest.mark.parametrize(
    "action", ["unchanged", "change_path", "change_settings", "republished"]
)
def test_native_file_load_dialog_edits_its_recorded_revision(
    qtbot, manager_context, monkeypatch, tmp_path, route, action
) -> None:
    scan = xr.DataArray(
        np.arange(12, dtype=np.int16).reshape(3, 4),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(4)},
        name="scan",
    )
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        node = manager._node_for_target(0)

        def transpose():
            manager._operations.submit(
                TransposeOperation(),
                {"data": Follow(node.uid)},
                placement="replace",
                destination=node.uid,
                output_name="transposed",
            )

        transpose()
        graph = manager._operations.graph

        interim = tmp_path / "interim.nc"
        (scan + 100).to_netcdf(interim, engine="h5netcdf")
        interim.replace(path)
        select_tools(manager, [0])
        manager.reload_selected()

        original = graph.source_revision(node.uid)
        (original_load,) = graph.owned_file_loads(node.uid)
        assert isinstance(original_load.producer, FileLoad)
        assert original_load.image_cast
        xr.testing.assert_identical(
            node.current_source_data(), (scan + 100).T.astype(np.float64)
        )

        interim = tmp_path / "replacement.nc"
        (scan + 200).to_netcdf(interim, engine="h5netcdf")
        interim.replace(path)
        new_path = tmp_path / "other.nc"
        (scan + 300).to_netcdf(new_path, engine="h5netcdf")

        controller = manager._provenance_edit_controller
        manager._set_metadata_node(node)
        failures: list[Exception] = []
        monkeypatch.setattr(
            controller, "_show_failed", lambda _title, exc: failures.append(exc)
        )
        monkeypatch.setattr(
            QtWidgets.QMessageBox, "warning", lambda *args: pytest.fail(str(args[1:]))
        )

        republished = None

        def edit(dialog: _FileLoadEditDialog) -> int:
            nonlocal republished
            if action in {"change_path", "republished"}:
                dialog.path_edit.setText(str(new_path))
                if action == "republished":
                    transpose()
                    republished = graph.source_revision(node.uid)
                    assert graph.owned_file_loads(node.uid) == (original_load,)
            elif action == "change_settings":
                dialog.kwargs_edit.setText("engine='h5netcdf', mask_and_scale=False")
            dialog.accept()
            assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
            return dialog.result()

        monkeypatch.setattr(_FileLoadEditDialog, "exec", edit)
        if route == "history":
            row = next(
                row
                for row in node.derivation_display_rows
                if row.application_id == original_load.revision_id
            )
            assert controller.can_edit_row(row)[0]
            controller.edit_row(row)
        else:
            assert controller.can_edit_file_load_source(node, path)[0]
            controller.edit_file_load_source(node, path)

        assert graph.has_recipe(node.uid)
        applied = graph.revision(graph.source_revision(node.uid)).producer
        assert isinstance(applied, Application)
        assert isinstance(applied.operation, TransposeOperation)
        (load,) = graph.owned_file_loads(node.uid)
        assert isinstance(load.producer, FileLoad)
        assert load.image_cast
        if action == "change_path":
            assert not failures
            assert graph.source_revision(node.uid) != original
            assert pathlib.Path(load.producer.source.path) == new_path
            xr.testing.assert_identical(
                node.current_source_data(), (scan + 300).T.astype(np.float64)
            )
        elif action == "republished":
            assert republished is not None
            assert republished != original
            assert graph.source_revision(node.uid) == republished
            assert load == original_load
            xr.testing.assert_identical(
                node.current_source_data(), (scan + 100).astype(np.float64)
            )
            (failure,) = failures
            assert isinstance(failure, RuntimeError)
        else:
            assert graph.source_revision(node.uid) == original
            assert load == original_load
            xr.testing.assert_identical(
                node.current_source_data(), (scan + 100).T.astype(np.float64)
            )
            if action == "unchanged":
                assert not failures
            else:
                (failure,) = failures
                assert isinstance(failure, OSError)


def test_native_file_load_editor_preserves_and_edits_explicit_chunks(
    qtbot, accept_dialog, manager_context, monkeypatch, tmp_path, request
) -> None:
    scan = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        dims=("x", "y"),
        coords={"x": np.arange(4), "y": np.arange(6)},
        name="scan",
    )
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    original = {"engine": "h5netcdf", "chunks": {"x": 1}}
    edited = {"engine": "h5netcdf", "chunks": {"x": 2}}

    with manager_context() as manager:
        option = "io/dask/compute_threshold"
        previous = erlab.interactive.options[option]
        request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
        erlab.interactive.options[option] = 0
        reader = _MultiFileHandler(manager, [path], xr.open_dataarray, original)
        with qtbot.waitSignal(reader.sigFinished, timeout=10000):
            reader.start()
        node = manager._node_for_target(0)
        manager._set_metadata_node(node)
        controller = manager._provenance_edit_controller
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda title, exc: pytest.fail(f"{title}: {exc}"),
        )
        graph = manager._operations.graph
        initial = graph.source_revision(node.uid)
        row = next(
            row for row in node.derivation_display_rows if row.application_id == initial
        )

        def check_loader(dialog: _FileLoadEditDialog, expected) -> None:
            assert dialog.loader_options.checked_filter()[1:] == (
                xr.open_dataarray,
                expected,
            )

        monkeypatch.setattr(
            manager._extensions,
            "file_loaders",
            lambda *_args: pytest.fail("Unexpected extension search for a graph load"),
        )
        accept_dialog(
            lambda: controller.edit_row(row),
            pre_call=lambda dialog: check_loader(dialog, original),
        )
        assert graph.source_revision(node.uid) == initial
        assert node.current_source_data().chunks == ((1, 1, 1, 1), (6,))

        def edit_chunks(dialog: _FileLoadEditDialog) -> None:
            check_loader(dialog, original)
            dialog.kwargs_edit.setText("engine='h5netcdf', chunks={'x': 2}")

        accept_dialog(
            lambda: controller.edit_file_load_source(node, path), pre_call=edit_chunks
        )
        updated = graph.source_revision(node.uid)
        assert updated != initial
        load = graph.revision(updated).producer
        assert isinstance(load, FileLoad)
        assert load.call.kwargs == edited
        result = node.current_source_data()
        assert result.chunks == ((2, 2), (6,))
        xr.testing.assert_identical(result.compute(), scan)

        accept_dialog(
            lambda: controller.edit_file_load_source(node, path),
            pre_call=lambda dialog: check_loader(dialog, edited),
            accept_call=lambda dialog: dialog.reject(),
        )
        assert graph.source_revision(node.uid) == updated


@pytest.mark.parametrize(
    "route", ["live_details", "pending_details", "branch_details", "branch_history"]
)
def test_file_details_edits_only_the_interpolation_file_load_owner(
    qtbot, manager_context, monkeypatch, tmp_path, route
) -> None:
    grid_data = xr.DataArray(
        np.zeros((2, 4)),
        dims=("x", "y"),
        coords={"x": [0.5, 1.5], "y": np.arange(4.0)},
        name="grid",
    )
    fork_grid = grid_data.reindex(x=[0.25, 0.75, 1.25], fill_value=0.0)
    new_grid = grid_data.reindex(x=[0.2, 1.2], fill_value=0.0)
    path = tmp_path / "grid.nc"
    new_path = tmp_path / "new-grid.nc"
    grid_data.to_netcdf(path, engine="h5netcdf")
    new_grid.to_netcdf(new_path, engine="h5netcdf")
    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0, 2.0], "y": grid_data.y},
        name="scan",
    )

    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        grid = manager._node_for_target(0)
        source = manager._node_for_target(
            manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        )
        dialog = imagetool_dialogs.InterpolationDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.target_tabs.setCurrentIndex(1)
        dialog.target_tool_selector.set_current_uid(grid.uid)
        set_transform_launch_mode(dialog, "detach")
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        original = manager._node_for_target(2)
        graph = manager._operations.graph
        original_grid = graph.source_revision(grid.uid)
        original_result = graph.source_revision(original.uid)
        owner = grid
        selected = original

        if route == "pending_details":
            from erlab._provenance import Recipe

            # The file in the accepted result belongs to grid. The next
            # interpolation will use a different grid even if this edit succeeds.
            other_path = tmp_path / "other-grid.nc"
            fork_grid.to_netcdf(other_path, engine="h5netcdf")
            open_netcdf_scans(qtbot, manager, [other_path])
            alternate = manager._node_for_target(3)
            manager._operations.observe(alternate)
            graph.set_recipe(
                original.uid,
                Recipe.bind(
                    graph.entry(original.uid).recipe.operation,
                    Follow(source.uid),
                    target=Follow(alternate.uid),
                ),
            )
            assert grid.uid not in graph.followed_entries(original.uid)
        elif route != "live_details":
            updated_path = tmp_path / "fork-grid.nc"
            fork_grid.to_netcdf(updated_path, engine="h5netcdf")
            updated_path.replace(path)
            monkeypatch.setattr(
                manager._lineage_controller,
                "_prompt_incompatible_reload_commit",
                lambda _details: "new",
            )
            select_tools(manager, [original.index])
            manager.reload_selected()
            selected = owner = manager._node_for_target(3)

        controller = manager._provenance_edit_controller
        manager._set_metadata_node(selected)
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda title, exc: pytest.fail(f"{title}: {exc}"),
        )

        def edit(dialog: _FileLoadEditDialog) -> int:
            dialog.path_edit.setText(str(new_path))
            dialog.accept()
            assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
            return dialog.result()

        monkeypatch.setattr(_FileLoadEditDialog, "exec", edit)
        (owned_load,) = graph.owned_file_loads(owner.uid)
        if route == "branch_history":
            rows = manager._details_panel._flatten_derivation_rows(
                selected.derivation_display_rows
            )
            row = next(
                row for row in rows if row.application_id == owned_load.revision_id
            )
            assert controller.can_edit_row(row)[0]
            controller.edit_row(row)
        else:
            assert controller.can_edit_file_load_source(selected, path)[0]
            controller.edit_file_load_source(selected, path)

        (new_load,) = graph.owned_file_loads(owner.uid)
        assert isinstance(new_load.producer, FileLoad)
        assert pathlib.Path(new_load.producer.source.path) == new_path
        assert graph.source_revision(original.uid) == original_result
        xr.testing.assert_identical(
            original.current_source_data(), scan.interp_like(grid_data)
        )
        if route in {"live_details", "pending_details"}:
            assert graph.is_stale(original.uid)
            xr.testing.assert_identical(grid.current_source_data(), new_grid)
            if route == "pending_details":
                assert graph.followed_entries(original.uid) == {
                    source.uid,
                    alternate.uid,
                }
                assert manager._operations.update(original.uid)
                xr.testing.assert_identical(
                    original.current_source_data(), scan.interp_like(fork_grid)
                )
        else:
            assert graph.source_revision(grid.uid) == original_grid
            xr.testing.assert_identical(
                selected.current_source_data(), scan.interp_like(new_grid)
            )


@pytest.mark.parametrize("replace_during", ["file_load", "python", "review"])
def test_batch_file_edit_uses_one_version_for_native_and_replayed_inputs(
    qtbot, manager_context, monkeypatch, tmp_path, replace_during
):
    from erlab._provenance import _execution
    from erlab.extensions import _routine
    from erlab.interactive._code_trust._api import untrusted_document_trust

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    old, target, new = (tmp_path / f"{name}.nc" for name in ("old", "target", "new"))
    for offset, path in enumerate((old, target, new)):
        (scan + offset).to_netcdf(path, engine="h5netcdf")

    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [old])
        _add_file_replay_tool(manager, scan, _manager_replay_file_spec(old))
        native, replayed = (manager._node_for_target(i) for i in (0, 1))
        native.slicer_area.transpose_act.trigger()
        graph = manager._operations.graph
        (origin,) = graph.owned_file_loads(native.uid)
        change = graph.file_load_change(
            native.uid, origin.revision_id, str(target), origin.producer.call
        )
        updated = _manager_replay_file_spec(target)
        if replace_during != "file_load":
            updated = script(
                ScriptCodeOperation(label="Offset", code="derived = derived + 3"),
                start_label="Load scan",
                active_name="derived",
                seed_code=updated.seed_code,
                file_load_source=updated.file_load_source,
            )
        candidate = provenance_edit_controller._ProvenanceCandidate(
            replayed, "display", updated
        )
        workspace = manager._workspace_controller
        workspace._set_workspace_code_trust(untrusted_document_trust())
        trust = manager._workspace_state.code_trust

        def apply():
            manager._provenance_edit_controller._apply_candidates(
                [candidate], where="Edit", native_changes=[change]
            )

        owner, name = {
            "file_load": (_execution, "_load_file_source_data"),
            "python": (_routine, "run_stored_python"),
            "review": (workspace, "_commit_provenance_change"),
        }[replace_during]
        original = getattr(owner, name)

        def swap_file(*args, **kwargs):
            result = original(*args, **kwargs)
            new.replace(target)
            return result

        workspace._mark_workspace_clean()
        before = graph.revision_ids
        version = graph.workspace_version
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, swap_file)
            with pytest.raises(OSError, match="changed"):
                apply()
        assert manager._workspace_state.code_trust == trust
        assert graph.revision_ids == before
        assert graph.workspace_version == version
        assert not manager.is_workspace_modified
        xr.testing.assert_identical(native.current_source_data(), scan)
        assert native.slicer_area.array_slicer.physical_dims == ("y", "x")
        xr.testing.assert_identical(replayed.current_source_data(), scan)
        apply()
        xr.testing.assert_identical(native.current_source_data(), scan + 2)
        assert native.slicer_area.array_slicer.physical_dims == ("y", "x")
        expected = scan + 2 if replace_during == "file_load" else scan + 5
        xr.testing.assert_identical(replayed.current_source_data(), expected)


def test_native_file_history_edit_batches_native_and_legacy_peers(
    qtbot, manager_context, monkeypatch, tmp_path
) -> None:
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    paths = [tmp_path / f"{name}.nc" for name in ("focused", "native", "legacy")]
    new_dir = tmp_path / "replacement"
    new_dir.mkdir()
    for i, path in enumerate(paths):
        (scan + i).to_netcdf(path, engine="h5netcdf")
        (scan + i + 100).to_netcdf(new_dir / path.name, engine="h5netcdf")

    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, paths[:2])
        _add_file_replay_tool(manager, scan + 2, _manager_replay_file_spec(paths[2]))
        focused, native, legacy = [manager._node_for_target(i) for i in range(3)]
        for node in (focused, native):
            node.slicer_area.transpose_act.trigger()
        graph = manager._operations.graph
        assert graph.has_recipe(focused.uid)
        assert graph.has_recipe(native.uid)
        assert not graph.has_recipe(legacy.uid)
        (file,) = graph.owned_file_loads(focused.uid)
        row = next(
            row
            for row in focused.derivation_display_rows
            if row.application_id == file.revision_id
        )
        controller = manager._provenance_edit_controller
        manager._set_metadata_node(focused)
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda title, exc: pytest.fail(f"{title}: {exc}"),
        )

        def edit(dialog: _FileLoadEditDialog) -> int:
            dialog.path_edit.setText(str(new_dir / paths[0].name))
            dialog.batch_apply_check.setChecked(True)
            assert {peer.node.uid for peer in dialog.selected_batch_peers()} == {
                native.uid,
                legacy.uid,
            }
            dialog.accept()
            assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
            return dialog.result()

        monkeypatch.setattr(_FileLoadEditDialog, "exec", edit)
        controller.edit_row(row)

        for i, node in enumerate((focused, native)):
            (load,) = graph.owned_file_loads(node.uid)
            assert isinstance(load.producer, FileLoad)
            assert pathlib.Path(load.producer.source.path) == new_dir / paths[i].name
            xr.testing.assert_identical(node.current_source_data(), scan + i + 100)
            assert node.slicer_area.array_slicer.physical_dims == ("y", "x")
        (load,) = graph.owned_file_loads(legacy.uid)
        assert isinstance(load.producer, FileLoad)
        assert pathlib.Path(load.producer.source.path) == new_dir / paths[2].name
        xr.testing.assert_identical(legacy.current_source_data(), scan + 102)
        (scan + 202).to_netcdf(new_dir / paths[2].name, engine="h5netcdf")
        graph.reload(legacy.uid)
        xr.testing.assert_identical(legacy.current_source_data(), scan + 202)


@pytest.mark.parametrize("source_kind", ["live", "script", "file", "bound"])
@pytest.mark.parametrize("end_bound", [False, True])
def test_manager_edit_interpolation_modes_and_target_binding(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context,
    tmp_path: pathlib.Path,
    source_kind: str,
    end_bound: bool,
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3.0), "eV": np.linspace(-0.2, 0.2, 5)},
        name="data",
    )
    targets = [
        xr.DataArray(
            np.zeros((3, count)),
            dims=("x", "eV"),
            coords={"x": np.arange(3.0), "eV": np.linspace(-0.15, 0.15, count)},
        )
        for count in (4, 7)
    ]
    initial = (
        InterpolationFromInputOperation()
        if source_kind == "bound"
        else InterpolationOperation(coords={"eV": np.linspace(-0.1, 0.1, 4)})
    )
    crop = IselOperation(kwargs={"x": slice(0, 2)})
    with manager_context() as manager:
        indices = [
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(value), show=False
            )
            for value in (data, *targets)
        ]
        source = manager._node_for_target(indices[0])
        target = manager._node_for_target(indices[2])
        if source_kind == "bound":
            spec = _legacy_two_input_spec(
                manager,
                indices[:2],
                initial,
                active_name="interpolated",
                detached_input_uid=source.uid,
                input_names=("data", "target"),
            )
            transformed = initial.apply_with_inputs(data, {"target": targets[0]})
        else:
            if source_kind == "file":
                path = tmp_path / "source.h5"
                data.to_netcdf(path, engine="h5netcdf")
                spec = _manager_replay_file_spec(path, initial)
            elif source_kind == "script":
                spec = script(
                    initial,
                    start_label="Use source data",
                    seed_code="interpolated = data",
                    active_name="interpolated",
                )
            else:
                spec = full_data(initial)
            transformed = initial.apply(data)
        publish_legacy_result(
            source,
            crop.apply(transformed),
            spec.append_operations(crop),
            replay_source_data=data,
        )
        spec = source.provenance_spec
        assert spec is not None
        row = next(
            row
            for row in spec.display_rows()
            if row.edit_ref is not None
            and isinstance(
                spec._operation_for_ref(row.edit_ref),
                InterpolationOperation | InterpolationFromInputOperation,
            )
        )
        controller = manager._provenance_edit_controller
        assert controller._can_edit_row(source, row) == (True, "")
        before = source.current_source_data().copy(deep=True)
        monkeypatch.setattr(
            imagetool_dialogs.InterpolationDialog,
            "exec",
            lambda _dialog: int(QtWidgets.QDialog.DialogCode.Rejected),
        )
        controller._edit_operation_row(source, row)
        assert source.provenance_spec == spec
        xr.testing.assert_identical(source.current_source_data(), before)

        manual_values = np.linspace(-0.18, 0.18, 3)

        def accept_edit(dialog: imagetool_dialogs.InterpolationDialog) -> int:
            assert dialog.slicer_area.displayed_data.sizes == data.sizes
            if end_bound:
                dialog.restore_manager_target(
                    InterpolationFromInputOperation(
                        dimensions=("eV",), method="nearest"
                    ),
                    target.uid,
                )
            else:
                dialog.restore_transform_operation(
                    InterpolationOperation(
                        coords={"eV": manual_values}, method="nearest"
                    )
                )
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(imagetool_dialogs.InterpolationDialog, "exec", accept_edit)
        controller._edit_operation_row(source, row)
        rebound = source.provenance_spec
        assert rebound is not None
        assert not any(
            isinstance(operation, ScriptCodeOperation)
            for operation in rebound.operations
        )
        graph = manager._operations.graph
        assert graph.declared_inputs(source.uid) == ()
        assert graph.followed_entries(source.uid) == (
            {target.uid} if end_bound else set()
        )
        if end_bound:
            expected = data.interp(eV=targets[1].eV, method="nearest")
            assert any(item.node_uid == target.uid for item in rebound.replay_inputs)
            assert isinstance(rebound.operations[0], InterpolationFromInputOperation)
        else:
            expected = data.interp(eV=manual_values, method="nearest")
            assert not any(
                isinstance(operation, InterpolationFromInputOperation)
                for operation in rebound.operations
            )
            assert not any(item.name == "target" for item in rebound.replay_inputs)
        xr.testing.assert_identical(source.current_source_data(), crop.apply(expected))
        generated = _exec_generated_code(
            rebound.display_code(), {"data": data, "target": targets[1]}
        )
        xr.testing.assert_identical(
            generated[rebound.active_name or "derived"], source.current_source_data()
        )
        if end_bound:
            bound_row = next(
                row
                for row in rebound.display_rows()
                if row.edit_ref is not None
                and isinstance(
                    rebound._operation_for_ref(row.edit_ref),
                    InterpolationFromInputOperation,
                )
            )

            def accept_manual(dialog: imagetool_dialogs.InterpolationDialog) -> int:
                dialog.restore_transform_operation(
                    InterpolationOperation(
                        coords={"eV": manual_values}, method="nearest"
                    )
                )
                return int(QtWidgets.QDialog.DialogCode.Accepted)

            monkeypatch.setattr(
                imagetool_dialogs.InterpolationDialog, "exec", accept_manual
            )
            controller._edit_operation_row(source, bound_row)
            manual_spec = source.provenance_spec
            assert manual_spec is not None
            assert all(item.name != "target" for item in manual_spec.replay_inputs)
            assert not any(
                target.uid == item.node_uid for item in manual_spec.replay_inputs
            )
            xr.testing.assert_identical(
                source.current_source_data(),
                crop.apply(data.interp(eV=manual_values, method="nearest")),
            )


@pytest.mark.parametrize("reselect", [False, True])
def test_edit_hidden_interpolation_uses_recorded_coordinates_until_reselected(
    qtbot, manager_context, monkeypatch, tmp_path, reselect
) -> None:
    scan = _provenance_paste_test_data("scan").isel(z=0, drop=True)
    target = scan.isel(x=[0, 2]).assign_coords(x=[0.25, 1.75])
    with manager_context() as manager:
        for data in (scan, target):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        source, grid = (manager._node_for_target(i) for i in (0, 1))
        create = imagetool_dialogs.InterpolationDialog(source.slicer_area)
        qtbot.addWidget(create)
        create.target_tabs.setCurrentIndex(1)
        create.target_tool_selector.set_current_uid(grid.uid)
        set_transform_launch_mode(create, "detach")
        create.accept()
        assert create.result() == QtWidgets.QDialog.DialogCode.Accepted
        updated = target.assign_coords(x=[0.75, 1.25])
        grid.slicer_area.replace_source_data(updated)
        result = _reopen_history(manager, 2, tmp_path / "interp.itws")
        graph = manager._operations.graph
        row = next(
            row
            for row in result.derivation_display_rows
            if row.application_id == graph.source_revision(result.uid)
        )
        editor = manager._provenance_edit_controller
        assert editor.can_edit_row(row) == (True, "")
        assert result.imagetool is None

        def edit(dialog):
            xr.testing.assert_identical(dialog._target_data(), target)
            if reselect:
                dialog.target_tool_selector.set_current_uid(grid.uid)
                xr.testing.assert_identical(dialog._target_data(), updated)
            dialog.method_combo.setCurrentText("nearest")
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(
            editor, "_show_failed", lambda _, exc: pytest.fail(str(exc))
        )
        monkeypatch.setattr(imagetool_dialogs.InterpolationDialog, "exec", edit)
        editor.edit_row(row)
        assert graph.is_stale(result.uid) != reselect
        xr.testing.assert_identical(
            result.current_source_data(),
            scan.interp_like(updated if reselect else target, method="nearest"),
        )
        graph.refresh(result.uid)
        xr.testing.assert_identical(
            result.current_source_data(), scan.interp_like(updated, method="nearest")
        )


def test_manager_edit_interpolation_retains_recorded_target(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context,
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3.0), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    target_data = data.isel(eV=[0, 2, 4])
    operation = InterpolationFromInputOperation()
    with manager_context() as manager:
        indices = [
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(value), show=False
            )
            for value in (data, target_data)
        ]
        source = manager._node_for_target(indices[0])
        spec = _legacy_two_input_spec(
            manager,
            indices,
            operation,
            active_name="interpolated",
            detached_input_uid=source.uid,
            input_names=("data", "target"),
        )
        spec = spec.with_replay_inputs(
            tuple(
                item.model_copy(
                    update={
                        "node_uid": None,
                        "node_snapshot_token": None,
                        "follow_source": False,
                    }
                )
                if item.name == "target"
                else item
                for item in spec.replay_inputs
            )
        )
        publish_legacy_result(
            source, data.interp_like(target_data), spec, replay_source_data=data
        )
        spec = source.provenance_spec
        assert spec is not None
        recorded_target = spec.replay_inputs[-1]
        row = next(
            row
            for row in spec.display_rows()
            if row.edit_ref is not None
            and isinstance(
                spec._operation_for_ref(row.edit_ref), InterpolationFromInputOperation
            )
        )

        def accept_edit(dialog: imagetool_dialogs.InterpolationDialog) -> int:
            assert dialog.target_tool_selector.current_uid is None
            assert dialog._recorded_target is not None
            xr.testing.assert_identical(dialog._recorded_target, target_data)
            dialog.method_combo.setCurrentText("nearest")
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(imagetool_dialogs.InterpolationDialog, "exec", accept_edit)
        manager._provenance_edit_controller._edit_operation_row(source, row)
        changed = source.provenance_spec
        assert changed is not None
        assert changed.replay_inputs[-1] == recorded_target
        assert changed.steps[0].operation == InterpolationFromInputOperation(
            method="nearest"
        )
        xr.testing.assert_identical(
            source.current_source_data(),
            data.interp_like(target_data, method="nearest"),
        )


@pytest.mark.parametrize("failure", ["cycle", "stale", "selection_lost"])
def test_manager_interpolation_edit_preflight_keeps_existing_result(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context,
    failure: str,
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3.0), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    operation = InterpolationOperation(coords={"eV": np.linspace(-0.1, 0.1, 3)})
    with manager_context() as manager:
        indices = [
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(value), show=False
            )
            for value in (data, data.isel(eV=[0, 2, 4]))
        ]
        source = manager._node_for_target(indices[0])
        target = manager._node_for_target(indices[1])
        publish_legacy_result(
            source, operation.apply(data), full_data(operation), replay_source_data=data
        )
        before = source.provenance_spec
        assert before is not None
        before_data = source.current_source_data().copy(deep=True)
        row = next(row for row in before.display_rows() if row.edit_ref is not None)
        after_accept = False
        original_candidate_data = imagetool_dialogs.InterpolationDialog._candidate_data

        def candidate_data(dialog, *args):
            if after_accept and failure == "stale":
                raise ValueError("The selected interpolation target is not current.")
            return original_candidate_data(dialog, *args)

        monkeypatch.setattr(
            imagetool_dialogs.InterpolationDialog, "_candidate_data", candidate_data
        )
        original_operation = (
            imagetool_dialogs.InterpolationDialog.source_transform_operation
        )

        def operation_then_close_target(dialog):
            result = original_operation(dialog)
            if after_accept and failure == "selection_lost":
                dialog.target_tool_selector.set_current_uid(None)
            return result

        monkeypatch.setattr(
            imagetool_dialogs.InterpolationDialog,
            "source_transform_operation",
            operation_then_close_target,
        )

        def accept_edit(dialog: imagetool_dialogs.InterpolationDialog) -> int:
            nonlocal after_accept
            dialog.restore_manager_target(InterpolationFromInputOperation(), target.uid)
            after_accept = True
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(imagetool_dialogs.InterpolationDialog, "exec", accept_edit)
        if failure == "cycle":
            monkeypatch.setattr(
                manager._operations.graph,
                "depends_on",
                lambda *_args: True,
            )
        message = {
            "cycle": "dependency cycle",
            "stale": "not current",
            "selection_lost": "Select a compatible target",
        }[failure]
        with pytest.raises((RuntimeError, TypeError, ValueError), match=message):
            manager._provenance_edit_controller._edit_operation_row(source, row)
        assert source.provenance_spec == before
        xr.testing.assert_identical(source.current_source_data(), before_data)


@pytest.mark.parametrize("script_consumer", [False, True])
def test_manager_interpolation_edit_keeps_other_steps_target_binding(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context,
    script_consumer: bool,
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3.0), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    first_target = data.isel(eV=[0, 2, 4])
    second_target = data.isel(eV=[1, 3])
    operation = InterpolationFromInputOperation()
    with manager_context() as manager:
        manager._workspace_controller.local_code_edit = _authorize_local_edit
        indices = [
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(value), show=False
            )
            for value in (data, first_target, second_target)
        ]
        source = manager._node_for_target(indices[0])
        second_node = manager._node_for_target(indices[2])
        spec = _legacy_two_input_spec(
            manager,
            indices[:2],
            operation,
            active_name="interpolated",
            detached_input_uid=source.uid,
            input_names=("data", "target"),
        )
        if script_consumer:
            spec = spec.append_operations(
                ScriptCodeOperation(
                    label="Use target intensity",
                    code="interpolated = data + target.mean()",
                )
            )
            initial = data.interp_like(first_target) + first_target.mean()
        else:
            spec = spec.model_copy(update={"steps": (*spec.steps, spec.steps[0])})
            initial = data.interp_like(first_target).interp_like(first_target)
        original_target_input = spec.replay_inputs[-1]
        publish_legacy_result(
            source,
            initial,
            spec,
            replay_source_data=data,
        )
        spec = source.provenance_spec
        assert spec is not None
        row = next(
            row
            for row in spec.display_rows()
            if row.edit_ref == _ProvenanceStepRef("operation", operation_index=0)
        )

        def accept_edit(dialog: imagetool_dialogs.InterpolationDialog) -> int:
            dialog.restore_manager_target(operation, second_node.uid)
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(imagetool_dialogs.InterpolationDialog, "exec", accept_edit)
        manager._provenance_edit_controller._edit_operation_row(source, row)
        changed = source.provenance_spec
        assert changed is not None
        assert changed.steps[0].input_bindings == {"target": "target_1"}
        assert changed.steps[1].input_bindings == (
            {} if script_consumer else {"target": "target"}
        )
        assert (
            next(item for item in changed.replay_inputs if item.name == "target")
            == original_target_input
        )
        assert changed.replay_inputs[-1].node_uid == second_node.uid
        expected = (
            data.interp_like(second_target) + first_target.mean()
            if script_consumer
            else data.interp_like(second_target).interp_like(first_target)
        )
        xr.testing.assert_identical(source.current_source_data(), expected)
        copied = _exec_generated_code(
            changed.display_code(),
            {"data": data, "target": first_target, "target_1": second_target},
        )
        xr.testing.assert_identical(copied[changed.active_name], expected)


@pytest.mark.parametrize("bound", [False, True])
def test_manager_interpolation_multirow_editability(
    monkeypatch: pytest.MonkeyPatch, bound: bool
) -> None:
    operation = (
        InterpolationFromInputOperation()
        if bound
        else InterpolationOperation(coords={"x": [0.25, 0.75]})
    )
    spec = (
        recipe(
            ReplayStep(operation=operation, input_bindings={"target": "target"}),
            start_label="Interpolate data",
            active_name="interpolated",
            script_inputs=(ScriptInput(name="data"), ScriptInput(name="target")),
            primary_input="data",
        )
        if bound
        else full_data(operation)
    )
    first = _fake_edit_node(spec, uid="first")
    second = _fake_edit_node(spec, uid="second")
    controller = _fake_edit_controller(nodes={"first": first, "second": second})
    monkeypatch.setattr(
        controller, "_can_edit_row", lambda *_args, **_kwargs: (True, "")
    )
    row = next(row for row in spec.display_rows() if row.edit_ref is not None)
    expected = (
        (False, "Edit one bound interpolation step at a time.") if bound else (True, "")
    )
    assert controller.can_edit_rows((("first", row), ("second", row))) == expected


def test_manager_interpolation_edit_rejects_unavailable_or_invalid_step() -> None:
    operation = InterpolationFromInputOperation()
    ref = _ProvenanceStepRef("operation", operation_index=0)
    row = _ProvenanceDisplayRow(DerivationEntry("Interpolate", None), edit_ref=ref)
    spec = recipe(
        ReplayStep(operation=operation, input_bindings={"target": "target"}),
        start_label="Interpolate data",
        active_name="interpolated",
        script_inputs=(ScriptInput(name="data"), ScriptInput(name="target")),
        primary_input="data",
    )
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    node.imagetool = None
    with pytest.raises(RuntimeError, match="target is not available"):
        controller._edit_interpolation_operation_row(node, row, spec, ref, operation)
    node.imagetool = object()
    with pytest.raises(RuntimeError, match="target is not available"):
        controller._edit_interpolation_operation_row(
            node,
            row,
            spec,
            _ProvenanceStepRef("operation"),
            operation,
        )

    live_spec = full_data(operation)
    live_node = _fake_edit_node(live_spec)
    live_controller = _fake_edit_controller(live_node)
    live_row = next(row for row in live_spec.display_rows() if row.edit_ref is not None)
    allowed, reason = live_controller._can_edit_row(live_node, live_row)
    assert not allowed
    assert reason

    # A row can outlive the recipe data which supplied its target binding.
    missing = ToolProvenanceSpec.model_construct(
        kind="script", steps=(ReplayStep.model_construct(operation=operation),)
    )
    invalid_node = _fake_edit_node(typing.cast("typing.Any", missing))
    invalid_controller = _fake_edit_controller(invalid_node)
    allowed, reason = invalid_controller._can_edit_row(invalid_node, row)
    assert not allowed
    assert reason
    with pytest.raises(RuntimeError, match="has no target input"):
        invalid_controller._edit_interpolation_operation_row(
            invalid_node, row, typing.cast("typing.Any", missing), ref, operation
        )


def test_manager_interpolation_editor_constructor_failure_closes_temporary_tool(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(3, 2), dims=("x", "y"), coords={"x": np.arange(3.0)}
    )
    operation = InterpolationOperation(coords={"x": [0.25, 1.75]})
    spec = full_data(operation)
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    monkeypatch.setattr(
        controller,
        "_replay_candidate_result",
        lambda *_args: ReplayResult(data, spec),
    )
    closed = []
    deleted = []
    image_tool_cls = erlab.interactive.imagetool.ImageTool
    close = image_tool_cls.close
    delete_later = image_tool_cls.deleteLater

    def record_close(tool):
        closed.append(tool)
        return close(tool)

    def record_delete(tool):
        deleted.append(tool)
        return delete_later(tool)

    def failed_dialog(*_args, **_kwargs):
        raise RuntimeError("The target controls could not be created")

    monkeypatch.setattr(image_tool_cls, "close", record_close)
    monkeypatch.setattr(image_tool_cls, "deleteLater", record_delete)
    monkeypatch.setattr(imagetool_dialogs, "InterpolationDialog", failed_dialog)
    row = next(row for row in spec.display_rows() if row.edit_ref is not None)
    with pytest.raises(RuntimeError, match="controls could not be created"):
        controller._edit_interpolation_operation_row(
            node,
            row,
            spec,
            typing.cast("_ProvenanceStepRef", row.edit_ref),
            operation,
        )
    assert len(closed) == 1
    assert deleted == closed
    qtbot.wait_until(lambda: not erlab.interactive.utils.qt_is_valid(closed[0]))


def test_manager_interpolation_edit_avoids_existing_input_names(
    qtbot, monkeypatch: pytest.MonkeyPatch, manager_context
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3.0), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    correction = data + 1.0
    grid = data.isel(eV=[0, 2, 4])
    operation = InterpolationOperation(coords={"eV": np.linspace(-0.1, 0.1, 4)})
    with manager_context() as manager:
        manager._workspace_controller.local_code_edit = _authorize_local_edit
        indices = [
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(value), show=False
            )
            for value in (data, correction, grid)
        ]
        inputs = tuple(
            manager._lineage_controller._script_input_for_node(
                manager._node_for_target(index), name=name
            )
            for index, name in zip(indices[:2], ("data", "target"), strict=True)
        )
        original = script(
            operation,
            start_label="Use corrected data",
            seed_code="derived = data + target.mean()",
            active_name="derived",
            script_inputs=inputs,
        )
        prepared = data + correction.mean()
        result_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(operation.apply(prepared)),
            show=False,
            provenance_spec=original,
        )
        result_node = manager._node_for_target(result_index)
        target = manager._node_for_target(indices[2])
        row = next(row for row in original.display_rows() if row.edit_ref is not None)

        def accept_edit(dialog: imagetool_dialogs.InterpolationDialog) -> int:
            dialog.restore_manager_target(InterpolationFromInputOperation(), target.uid)
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(imagetool_dialogs.InterpolationDialog, "exec", accept_edit)
        manager._provenance_edit_controller._edit_interpolation_operation_row(
            result_node,
            row,
            original,
            typing.cast("_ProvenanceStepRef", row.edit_ref),
            operation,
        )
        changed = result_node.provenance_spec
        assert changed is not None
        assert changed.replay_primary_input == "data_1"
        assert changed.steps[0].input_bindings == {"target": "target_1"}
        assert changed.root_input is not None
        producer = changed.root_input.parsed_provenance_spec()
        assert producer is not None
        assert producer.replay_inputs == inputs
        copied = _exec_generated_code(
            changed.display_code(),
            {"data": data, "target": correction, "target_1": grid},
        )
        expected = prepared.interp_like(grid)
        xr.testing.assert_identical(copied[changed.active_name], expected)
        xr.testing.assert_identical(result_node.current_source_data(), expected)


@pytest.mark.parametrize("source_available", [False, True])
def test_manager_interpolation_promotion_pins_detached_replay_source(
    manager_context,
    source_available: bool,
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3.0), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    operation = InterpolationOperation(coords={"eV": np.linspace(-0.1, 0.1, 4)})
    original = full_data(operation)
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data),
            show=False,
        )
        node = manager._node_for_target(index)
        publish_legacy_result(
            node, operation.apply(data), original, replay_source_data=data
        )
        # A released detached recipe can have a separate input array.
        if source_available:
            node._replay_source_data = data
        graph = manager._operations.graph
        target = data.isel(eV=[0, 2, 4])
        manager.add_imagetool(itool(target, manager=False, execute=False), show=False)
        target_uid = manager._node_for_target(1).uid
        before = manager._provenance_revisions.revision_ids
        with contextlib.ExitStack() as undo:

            def change():
                return graph.change_operands(
                    node.uid,
                    None,
                    "display",
                    original,
                    _ProvenanceStepRef("operation", operation_index=0),
                    InterpolationFromInputOperation(),
                    {"target": target_uid},
                    undo,
                )

            if not source_available:
                with pytest.raises(RuntimeError, match="Live provenance"):
                    change()
            else:
                promoted = change()
                producer = promoted.root_input.parsed_provenance_spec()
                (captured,) = producer.replay_inputs
                assert not captured.follow_source
                assert captured.node_uid is None
                xr.testing.assert_identical(
                    manager._provenance_revisions.resolve_data(captured.revision_id),
                    data,
                )
                expected = data.interp_like(target)
                copied = _exec_generated_code(
                    promoted.display_code(), {"data": data, "target": target}
                )
                xr.testing.assert_identical(copied[promoted.active_name], expected)
                rebuilt = graph.replay_program(promoted, target_node_uid=node.uid).data
                xr.testing.assert_identical(rebuilt, expected)
        assert manager._provenance_revisions.revision_ids == before


def _selection_for_edit(manager):
    scan = xr.DataArray(np.arange(24.0).reshape(6, 4), dims=("x", "y"), name="scan")
    index = manager.add_imagetool(
        erlab.interactive.imagetool.ImageTool(scan), show=False
    )
    initial = full_data(IselOperation(kwargs={"x": slice(0, 3)}))
    uid = manager.add_imagetool_child(
        erlab.interactive.imagetool.ImageTool(initial.apply(scan)),
        index,
        source_spec=initial,
        show=False,
    )
    return scan, manager._node_for_target(index), manager._child_node(uid)


@pytest.mark.parametrize("layout", [False, True])
def test_selection_edit_accepts_the_input_it_used(manager_context, monkeypatch, layout):
    with manager_context() as manager:
        scan, parent, node = _selection_for_edit(manager)
        graph = manager._operations.graph
        graph.set_checkpoint_stale(node.uid, stale=True)
        if layout:
            node.name = "cut"
            node.slicer_area.transpose_main_image()
        parent.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="minmax"), emit_edited=True
        )
        assert graph.dependency_status(node.uid) == "changed"

        controller = manager._provenance_edit_controller
        row = next(
            row
            for row in node.derivation_display_rows
            if row.scope == "source" and row.edit_ref is not None
        )
        assert controller._can_edit_row(node, row)[0]
        edit = IselOperation(kwargs={"x": slice(2, 6)})
        monkeypatch.setattr(controller, "_edited_native_operations", lambda *_: (edit,))
        # The display is already in the graph. A late window read could
        # pair a different scan with the accepted revision ID.
        with monkeypatch.context() as patch:
            patch.setattr(parent, "current_source_data", lambda: scan + 100)
            controller._edit_operation_row(node, row)
        assert graph.source_state(node.uid) == "fresh"
        assert graph.dependency_status(node.uid) == "current"
        expected = edit.apply(parent.slicer_area.displayed_data)
        xr.testing.assert_identical(
            node.current_public_data(), expected.rename("cut") if layout else expected
        )
        if layout:
            assert node.slicer_area.array_slicer.physical_dims == expected.dims[::-1]

        parent.slicer_area.apply_filter_operation(None, emit_edited=True)
        assert graph.is_stale(node.uid)
        assert manager._lineage_controller._refresh_source_chain_to_uid(node.uid)
        expected = edit.apply(scan)
        xr.testing.assert_identical(
            node.current_public_data(), expected.rename("cut") if layout else expected
        )
        if layout:
            assert node.slicer_area.array_slicer.physical_dims == expected.dims[::-1]


@pytest.mark.parametrize("replace", [False, True])
def test_parent_read_or_replacement_during_selection_edit(
    manager_context, monkeypatch, replace
):
    from erlab._provenance._graph import _SupersededEvaluation

    with manager_context() as manager:
        scan, parent, node = _selection_for_edit(manager)
        controller = manager._provenance_edit_controller
        replay = manager._operations.graph.replay_edit

        def read_during_edit(*args, **kwargs):
            result = replay(*args, **kwargs)
            if replace:
                parent.slicer_area.replace_source_data(scan * 3)
            else:
                manager._operations.observe(parent)
            return result

        monkeypatch.setattr(manager._operations.graph, "replay_edit", read_during_edit)
        edited = full_data(IselOperation(kwargs={"x": slice(2, 6)}))
        if not replace:
            controller._validate_and_replace(node, "source", edited)
            xr.testing.assert_identical(node.current_public_data(), edited.apply(scan))
            assert node.source_state == "fresh"
            return
        with pytest.raises(_SupersededEvaluation):
            controller._validate_and_replace(node, "source", edited)
        assert node.source_state == "stale"
        xr.testing.assert_identical(node.current_public_data(), scan[:3])
        assert manager._lineage_controller._refresh_source_chain_to_uid(node.uid)
        xr.testing.assert_identical(node.current_public_data(), scan[:3] * 3)


def test_manager_interpolation_promotion_keeps_parent_source_binding(
    qtbot, monkeypatch: pytest.MonkeyPatch, manager_context
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3.0), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    operation = InterpolationOperation(coords={"eV": np.linspace(-0.1, 0.1, 4)})
    crop = IselOperation(kwargs={"x": slice(0, 2)})
    source_spec = full_data(operation, crop)
    display_filter = NormalizeOperation(dims=("eV",), mode="minmax")
    grid = data.isel(eV=[0, 2, 4])
    with manager_context() as manager:
        parent_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data), show=False
        )
        target_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(grid), show=False
        )
        child_uid = manager.add_imagetool_child(
            erlab.interactive.imagetool.ImageTool(source_spec.apply(data)),
            parent_index,
            show=False,
            source_spec=source_spec,
            source_state="fresh",
        )
        parent = manager._node_for_target(parent_index)
        target = manager._node_for_target(target_index)
        child = manager._node_for_target(child_uid)
        child.slicer_area.apply_filter_operation(display_filter)
        manual_values = np.linspace(-0.15, 0.15, 6)

        def accept_manual(dialog: imagetool_dialogs.InterpolationDialog) -> int:
            dialog.restore_transform_operation(
                InterpolationOperation(coords={"eV": manual_values})
            )
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(
            imagetool_dialogs.InterpolationDialog, "exec", accept_manual
        )
        displayed_source = child.displayed_source_spec
        assert displayed_source is not None
        edit_row = next(
            row
            for row in displayed_source.display_rows(scope="source")
            if row.edit_ref is not None
        )
        manager._provenance_edit_controller._edit_operation_row(child, edit_row)
        assert child.source_spec is not None
        assert child.parent_uid == parent.uid
        assert child.slicer_area._accepted_filter_provenance_operation == display_filter
        manual_expected = crop.apply(data.interp(eV=manual_values))
        xr.testing.assert_identical(child.data_for_role("source"), manual_expected)
        xr.testing.assert_identical(
            child.slicer_area.displayed_data, display_filter.apply(manual_expected)
        )

        def accept_edit(dialog: imagetool_dialogs.InterpolationDialog) -> int:
            dialog.restore_manager_target(InterpolationFromInputOperation(), target.uid)
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(imagetool_dialogs.InterpolationDialog, "exec", accept_edit)
        displayed_source = child.displayed_source_spec
        assert displayed_source is not None
        edit_row = next(
            row
            for row in displayed_source.display_rows(scope="source")
            if row.edit_ref is not None
        )
        manager._provenance_edit_controller._edit_operation_row(child, edit_row)
        assert child.source_spec is None
        assert child.parent_uid == parent.uid
        assert child.slicer_area._accepted_filter_provenance_operation == display_filter
        expected = crop.apply(data.interp_like(grid))
        xr.testing.assert_identical(child.data_for_role("source"), expected)
        xr.testing.assert_identical(
            child.slicer_area.displayed_data, display_filter.apply(expected)
        )
        dependencies = set(manager._operations.graph.live_sources(child.uid))
        assert dependencies == {parent.uid, target.uid}

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(parent_index, data + 10.0)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(child.uid) == "changed"
        )
        assert manager._operations.update(child.uid)
        updated = crop.apply((data + 10.0).interp_like(grid))
        xr.testing.assert_identical(child.data_for_role("source"), updated)
        xr.testing.assert_identical(
            child.slicer_area.displayed_data, display_filter.apply(updated)
        )
        assert manager.dependency_status_for_uid(child.uid) == "current"
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(target_index, data)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(child.uid) == "changed"
        )
        assert manager._operations.update(child.uid)
        updated = crop.apply((data + 10.0).interp_like(data))
        xr.testing.assert_identical(child.data_for_role("source"), updated)
        xr.testing.assert_identical(
            child.slicer_area.displayed_data, display_filter.apply(updated)
        )
        assert manager.dependency_status_for_uid(child.uid) == "current"


def test_manager_bound_shift_editability_rejects_invalid_and_multiple_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation = ShiftFromInputOperation(along="x")
    live_spec = full_data(operation)
    live_node = _fake_edit_node(live_spec)
    live_controller = _fake_edit_controller(live_node)
    live_row = live_spec.display_rows()[1]
    allowed, reason = live_controller._can_edit_row(live_node, live_row)
    assert not allowed
    assert reason

    ref = _ProvenanceStepRef("operation", operation_index=0)
    invalid_spec = ToolProvenanceSpec.model_construct(
        kind="script", steps=(ReplayStep.model_construct(operation=operation),)
    )
    invalid_node = _fake_edit_node(typing.cast("typing.Any", invalid_spec))
    invalid_controller = _fake_edit_controller(invalid_node)
    invalid_row = _ProvenanceDisplayRow(
        DerivationEntry("Shift", None),
        edit_ref=ref,
    )
    allowed, reason = invalid_controller._can_edit_row(invalid_node, invalid_row)
    assert not allowed
    assert reason

    step = ReplayStep(operation=operation, input_bindings={"shift": "shift"})
    spec = recipe(
        step,
        start_label="Shift data",
        active_name="shifted",
        script_inputs=(ScriptInput(name="data"), ScriptInput(name="shift")),
        primary_input="data",
    )
    first = _fake_edit_node(spec, uid="first")
    second = _fake_edit_node(spec, uid="second")
    controller = _fake_edit_controller(nodes={"first": first, "second": second})
    monkeypatch.setattr(
        controller,
        "_can_edit_row",
        lambda *_args, **_kwargs: (True, ""),
    )
    row = next(
        row
        for row in spec.display_rows()
        if row.edit_ref is not None
        and isinstance(spec._operation_for_ref(row.edit_ref), ShiftFromInputOperation)
    )
    assert controller.can_edit_rows((("first", row), ("second", row))) == (
        False,
        "Edit one bound shift step at a time.",
    )


def test_manager_bound_shift_edit_rejects_stale_model_state() -> None:
    operation = ShiftFromInputOperation(along="x")
    ref = _ProvenanceStepRef("operation", operation_index=0)
    valid_step = ReplayStep(
        operation=operation,
        input_bindings={"shift": "shift"},
    )
    valid_spec = recipe(
        valid_step,
        start_label="Shift data",
        active_name="shifted",
        script_inputs=(ScriptInput(name="data"), ScriptInput(name="shift")),
        primary_input="data",
    )
    controller = _fake_edit_controller()
    row = _ProvenanceDisplayRow(DerivationEntry("Shift", None), edit_ref=ref)

    unavailable_node = _fake_edit_node(valid_spec)
    unavailable_node.imagetool = None
    with pytest.raises(RuntimeError, match="target is not available"):
        controller._edit_bound_shift_operation_row(
            unavailable_node,
            row,
            valid_spec,
            ref,
            operation,
        )

    for stale_step in (ReplayStep.model_construct(operation=operation), valid_step):
        missing = ToolProvenanceSpec.model_construct(kind="script", steps=(stale_step,))
        with pytest.raises(RuntimeError, match="shift input"):
            controller._edit_bound_shift_operation_row(
                _fake_edit_node(missing), row, missing, ref, operation
            )


@pytest.mark.parametrize(
    ("uses_manager_shift", "selected_uid", "cycle", "dialog_error", "message"),
    [
        (False, "shift", False, False, "requires an ImageTool input"),
        (True, None, False, False, "Select a compatible shift ImageTool"),
        (True, "shift", True, False, "would create a dependency cycle"),
        (True, "shift", False, True, "dialog failed"),
    ],
)
def test_manager_bound_shift_edit_rejects_invalid_dialog_selection(
    monkeypatch: pytest.MonkeyPatch,
    uses_manager_shift: bool,
    selected_uid: str | None,
    cycle: bool,
    dialog_error: bool,
    message: str,
) -> None:
    operation = ShiftFromInputOperation(along="x")
    step = ReplayStep(operation=operation, input_bindings={"shift": "shift"})
    spec = recipe(
        step,
        start_label="Shift data",
        active_name="shifted",
        script_inputs=(
            ScriptInput(name="data"),
            ScriptInput(name="shift", node_uid="old-shift"),
        ),
        primary_input="data",
    )
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    monkeypatch.setattr(
        controller._manager._operations.graph, "depends_on", lambda *_args: cycle
    )
    prefix_data = xr.DataArray(np.arange(3.0), dims="x")
    monkeypatch.setattr(
        controller,
        "_replay_candidate_result",
        lambda *_args: ReplayResult(prefix_data, spec),
    )
    monkeypatch.setattr(
        controller,
        "_restore_bound_shift_dialog",
        lambda *_args: None,
    )

    class _TemporaryTool:
        slicer_area = object()

        def hide(self) -> None:
            pass

        def close(self) -> None:
            pass

        def deleteLater(self) -> None:
            pass

    class _Dialog:
        shift_tool_selector = types.SimpleNamespace(current_uid=selected_uid)

        def _bound_shift_operation(self):
            return operation

        @property
        def uses_manager_shift(self) -> bool:
            return uses_manager_shift

        def exec(self) -> int:
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        def _candidate_data(self, *_args) -> xr.DataArray:
            return xr.DataArray(0.0)

        def close(self) -> None:
            pass

        def deleteLater(self) -> None:
            pass

    monkeypatch.setattr(
        provenance_edit_controller.erlab.interactive.imagetool,
        "ImageTool",
        lambda _data: _TemporaryTool(),
    )

    def dialog_factory(*_args, **_kwargs) -> _Dialog:
        if dialog_error:
            raise RuntimeError("dialog failed")
        return _Dialog()

    monkeypatch.setattr(
        provenance_edit_controller.dialogs,
        "ShiftDialog",
        dialog_factory,
    )
    ref = _ProvenanceStepRef("operation", operation_index=0)
    row = _ProvenanceDisplayRow(DerivationEntry("Shift", None), edit_ref=ref)

    with pytest.raises((TypeError, ValueError, RuntimeError), match=message):
        controller._edit_bound_shift_operation_row(
            node,
            row,
            spec,
            ref,
            operation,
        )


@pytest.mark.parametrize(
    ("initial_override", "edited_override", "operation_type", "focus"),
    [
        (True, True, AssignScalarCoordOperation, "input_coordinates"),
        (True, False, KspaceWorkFunctionOperation, "work_function"),
        (False, True, KspaceSetNormalOperation, "normal_emission"),
        (False, False, KspaceConvertOperation, "bounds_resolution"),
    ],
    ids=["keep-hv", "remove-hv-conflict", "add-hv-conflict", "use-scan-hv"],
)
def test_native_kspace_edit_and_delete_keep_following_transform(
    qtbot,
    monkeypatch,
    manager_context,
    tmp_path,
    anglemap,
    initial_override,
    edited_override,
    operation_type,
    focus,
):
    scan = anglemap.isel(alpha=slice(4), beta=slice(5), eV=slice(3)).rename("scan")

    def set_override(editor, override):
        editor._input_coordinates_widget.set_data(
            editor.data,
            values={"hv": 52.0} if override else None,
            edited_names={"hv"} if override else (),
        )
        editor._input_coordinates_changed()

    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        dialog = imagetool_dialogs.KspaceConversionDialog(parent.slicer_area)
        qtbot.addWidget(dialog)
        set_override(dialog, initial_override)
        dialog._offset_spins["wf"].setValue(4.7)
        dialog._set_normal_emission_spins((1.0, -2.0))
        dialog.jacobian_check.setChecked(True)
        set_transform_launch_mode(dialog, "nest")
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        (uid,) = parent._childtool_indices
        child = manager._child_node(uid)
        thin = imagetool_dialogs.ThinDialog(child.slicer_area)
        qtbot.addWidget(thin)
        thin.restore_transform_operation(
            ThinOperation(mode="per_dim", factors={"eV": 2})
        )
        set_transform_launch_mode(thin, "replace")
        thin.accept()
        assert thin.result() == QtWidgets.QDialog.DialogCode.Accepted
        graph = manager._operations.graph
        controller = manager._provenance_edit_controller

        def fail(_title, exc):
            raise exc

        monkeypatch.setattr(controller, "_show_failed", fail)

        def conversion_row(member_type):
            manager._set_metadata_node(child)
            return next(
                row
                for row in child.derivation_display_rows
                if row.application_id is not None
                and isinstance(
                    graph.revision(row.application_id).producer.operation,
                    member_type,
                )
            )

        def expected(data, work_function, override):
            prepared = data.copy(deep=True)
            if override:
                prepared = prepared.assign_coords(hv=52.0)
            prepared.kspace.analyzer_work_function = work_function
            prepared.kspace.set_normal(alpha=1.0, beta=-2.0, delta=0.0)
            return prepared.kspace.convert(jacobian=True).thin(eV=2)

        xr.testing.assert_identical(
            child.current_source_data(), expected(scan, 4.7, initial_override)
        )
        updated = scan.copy(data=scan.data + 5).assign_coords(hv=41.0)
        parent.slicer_area.replace_source_data(updated)
        assert graph.is_stale(uid)
        workspace = manager._workspace_controller
        path = tmp_path / "stale-momentum.itws"
        workspace.saving._save_workspace_document(path)
        thin_id = graph.source_revision(uid)
        ((_, converted),) = graph.revision(thin_id).producer.operands
        group = graph.operation_group(uid, converted)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        parent = manager._node_for_target(0)
        child = manager._child_node(uid)
        assert graph.is_stale(uid)
        xr.testing.assert_identical(
            child.current_source_data(), expected(scan, 4.7, initial_override)
        )
        manager._set_metadata_node(child)
        rows = [item for item in child.derivation_display_rows if item.application_id]
        assert [item.application_id for item in rows] == [*group, thin_id]
        for member in rows[:-1]:
            assert controller.can_edit_row(member) == (True, "")
            assert controller.can_revert_row(member)[0] == (
                member.application_id == converted
            )
        focused = []
        monkeypatch.setattr(
            imagetool_dialogs.KspaceConversionDialog,
            "focus_operation_group_control",
            lambda _editor, control: focused.append(control),
        )

        def edit(editor):
            assert focused == [focus]
            assert editor.is_provenance_edit_mode
            xr.testing.assert_identical(editor.data, scan)
            assert editor._input_coordinates_widget.resolved_values["hv"] == (
                52.0 if initial_override else float(scan.hv)
            )
            assert editor._work_function == 4.7
            assert editor.normal_emission == (1.0, -2.0)
            assert editor.jacobian_check.isChecked()
            if initial_override != edited_override:
                # Overriding the scan's photon energy adds a step to the group.
                set_override(editor, edited_override)
            editor._offset_spins["wf"].setValue(4.1)
            editor.accept()
            return editor.result()

        monkeypatch.setattr(imagetool_dialogs.KspaceConversionDialog, "exec", edit)
        controller.edit_row(conversion_row(operation_type))
        assert graph.is_stale(uid)
        xr.testing.assert_identical(
            child.current_source_data(), expected(scan, 4.1, edited_override)
        )
        graph.refresh(uid)
        assert not graph.is_stale(uid)
        xr.testing.assert_identical(
            child.current_source_data(), expected(updated, 4.1, edited_override)
        )

        row = conversion_row(KspaceSetNormalOperation)
        assert controller.can_delete_row(row) == (True, "")
        controller.delete_row(row)
        xr.testing.assert_identical(child.current_source_data(), updated.thin(eV=2))
        assert graph.followed_entries(uid) == {parent.uid}
        assert len(graph.editable_history(uid)) == 1
        parent.slicer_area.replace_source_data(scan)
        graph.refresh(uid)
        xr.testing.assert_identical(child.current_source_data(), scan.thin(eV=2))


def test_manager_multi_provenance_grouped_edit_revert_and_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def kspace_group(alpha: float) -> tuple[ToolProvenanceOperation, ...]:
        return stamp_operation_group(
            (
                KspaceConfigurationOperation(configuration=2),
                KspaceSetNormalOperation(alpha=alpha, beta=2.0, delta=3.0),
                KspaceConvertOperation(bounds=None, resolution=None),
            ),
            kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
        )

    first_group = kspace_group(1.0)
    second_group = kspace_group(1.0)
    trailing = NormalizeOperation(dims=("x",), mode="area")
    first_spec = _manager_provenance_file_spec(
        pathlib.Path("scan.h5")
    ).append_replay_stage(full_data(*first_group, trailing))
    second_spec = _manager_provenance_file_spec(
        pathlib.Path("scan.h5")
    ).append_replay_stage(full_data(*second_group, trailing))
    first = _fake_edit_node(first_spec, uid="first", display_text="ImageTool 0")
    second = _fake_edit_node(second_spec, uid="second", display_text="ImageTool 1")
    nodes = {"first": first, "second": second}
    controller = _fake_edit_controller(
        nodes=nodes,
        metadata_uid=None,
        selected_targets=("first", "second"),
    )
    first_row = next(
        row
        for row in first_spec.display_rows()
        if row.edit_ref == _ProvenanceStepRef("operation", operation_index=2)
    )
    second_row = next(
        row
        for row in second_spec.display_rows()
        if row.edit_ref == _ProvenanceStepRef("operation", operation_index=2)
    )
    target_rows = (("first", first_row), ("second", second_row))
    assert controller.can_edit_rows(target_rows) == (True, "")
    assert controller.can_revert_rows(target_rows) == (True, "")
    assert controller.can_delete_rows(target_rows) == (True, "")

    captured: list[
        tuple[
            str,
            tuple[provenance_edit_controller._ProvenanceCandidate, ...],
        ]
    ] = []

    def capture_candidates(
        candidates: typing.Any,
        *,
        where: str,
        sessions: typing.Any,
        native_changes: typing.Any,
    ) -> None:
        assert not native_changes
        captured.append((where, tuple(candidates)))

    replacement_group = kspace_group(4.0)
    monkeypatch.setattr(
        controller,
        "_edited_multiple_row_operations",
        lambda _node, _row: replacement_group,
    )
    monkeypatch.setattr(
        controller,
        "_apply_candidates",
        capture_candidates,
    )

    controller.edit_rows(target_rows)

    assert captured[-1][0] == "validating the edited provenance step"
    edited_specs = tuple(candidate.spec for candidate in captured[-1][1])
    edited_group_ids = tuple(spec.operations[0].group.id for spec in edited_specs)
    assert edited_group_ids[0] != edited_group_ids[1]
    assert all(
        typing.cast("KspaceSetNormalOperation", spec.operations[1]).alpha == 4.0
        for spec in edited_specs
    )

    monkeypatch.setattr(controller, "_confirm_revert", lambda: True)
    controller.revert_rows(target_rows)
    assert captured[-1][0] == "validating the provenance revert target"
    assert all(len(candidate.spec.operations) == 3 for candidate in captured[-1][1])

    monkeypatch.setattr(controller, "_confirm_delete_multiple", lambda: True)
    controller.delete_rows(target_rows)
    assert captured[-1][0] == "validating the provenance delete target"
    assert all(
        candidate.spec.operations == (trailing,) for candidate in captured[-1][1]
    )

    captured_count = len(captured)
    monkeypatch.setattr(controller, "_confirm_delete_multiple", lambda: False)
    controller.delete_rows(target_rows)
    assert len(captured) == captured_count


def test_manager_multi_provenance_requires_complete_matching_groups() -> None:
    def kspace_group(configuration: int) -> tuple[ToolProvenanceOperation, ...]:
        return stamp_operation_group(
            (
                KspaceConfigurationOperation(configuration=configuration),
                KspaceSetNormalOperation(alpha=1.0, beta=2.0, delta=3.0),
                KspaceConvertOperation(bounds=None, resolution=None),
            ),
            kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
        )

    first_spec = _manager_provenance_file_spec(
        pathlib.Path("scan.h5")
    ).append_replay_stage(full_data(*kspace_group(1)))
    second_spec = _manager_provenance_file_spec(
        pathlib.Path("scan.h5")
    ).append_replay_stage(full_data(*kspace_group(2)))
    first = _fake_edit_node(first_spec, uid="first", display_text="ImageTool 0")
    second = _fake_edit_node(second_spec, uid="second", display_text="ImageTool 1")
    controller = _fake_edit_controller(
        nodes={"first": first, "second": second},
        metadata_uid=None,
        selected_targets=("first", "second"),
    )
    target_rows = tuple(
        (
            uid,
            next(
                row
                for row in spec.display_rows()
                if row.edit_ref == _ProvenanceStepRef("operation", operation_index=2)
            ),
        )
        for uid, spec in (("first", first_spec), ("second", second_spec))
    )

    for check in (
        controller.can_edit_rows,
        controller.can_revert_rows,
        controller.can_delete_rows,
    ):
        available, _reason = check(target_rows)
        assert not available


def test_manager_provenance_group_markers_define_atomic_actions() -> None:
    grouped = stamp_operation_group(
        (
            AffineCoordOperation(coord_name="x", scale=1.0, offset=1.0),
            AffineCoordOperation(coord_name="x", scale=2.0, offset=0.0),
        ),
        kind="test-atomic-group",
    )
    spec = _manager_provenance_file_spec(pathlib.Path("scan.h5")).append_replay_stage(
        full_data(
            *grouped,
            NormalizeOperation(dims=("x",), mode="area"),
        )
    )
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    group_rows = tuple(
        next(
            row
            for row in spec.display_rows()
            if row.replay_ref == _ProvenanceStepRef("operation", operation_index=index)
        )
        for index in range(2)
    )

    assert not controller.can_edit_row(group_rows[0])[0]
    assert not controller.can_edit_row(group_rows[1])[0]
    assert not controller.can_revert_row(group_rows[0])[0]
    assert controller.can_revert_row(group_rows[1]) == (True, "")
    assert controller.can_delete_row(group_rows[0]) == (True, "")
    assert controller.can_delete_row(group_rows[1]) == (True, "")

    for row in group_rows:
        action_block = controller._operation_action_block(
            spec,
            typing.cast("_ProvenanceStepRef", row.replay_ref),
            action="delete",
        )
        assert action_block is not None
        block_ref, _dialog_cls = action_block
        assert (block_ref.start, block_ref.stop) == (0, 2)


def test_manager_multi_provenance_group_guard_paths() -> None:
    script_operations = stamp_operation_group(
        (
            ScriptCodeOperation(label="First", code="derived = derived + 1"),
            ScriptCodeOperation(label="Second", code="derived = derived + 2"),
        ),
        kind="test-script-group",
    )
    complete_script = script(
        *script_operations,
        start_label="Start from a scalar",
        seed_code="derived = 0",
        active_name="derived",
    )
    partial_script = script(
        script_operations[0],
        start_label="Start from a scalar",
        seed_code="derived = 0",
        active_name="derived",
    )
    partial_node = _fake_edit_node(partial_script)
    partial_controller = _fake_edit_controller(partial_node)
    partial_row = partial_script.display_rows()[1]
    partial_ref = typing.cast("_ProvenanceStepRef", partial_row.replay_ref)

    assert not partial_controller.can_delete_row(partial_row)[0]
    assert (
        partial_controller._operation_block_comparison_key(
            partial_script,
            partial_ref,
        )
        is None
    )
    assert (
        partial_controller._operation_action_block(
            partial_script,
            partial_ref,
            action="delete",
        )
        is None
    )
    assert (
        partial_controller._operation_block_comparison_key(
            partial_script,
            _ProvenanceStepRef("operation"),
        )
        is None
    )

    complete_node = _fake_edit_node(complete_script)
    complete_controller = _fake_edit_controller(complete_node)
    complete_row = complete_script.display_rows()[1]
    complete_ref = typing.cast("_ProvenanceStepRef", complete_row.edit_ref)
    assert not complete_controller.can_edit_row(complete_row)[0]
    assert (
        complete_controller._operation_action_block(
            complete_script,
            complete_ref,
            action="edit",
        )
        is None
    )

    full_data_script_group = full_data(*script_operations)
    full_data_script_node = _fake_edit_node(full_data_script_group)
    full_data_script_node.replay_source_data = xr.DataArray([1.0])
    assert not _fake_edit_controller(full_data_script_node).can_edit_row(
        full_data_script_group.display_rows()[1]
    )[0]

    extension = ExtensionRoutineOperation(
        script_name="lab.py",
        source_hash="a" * 64,
        routine_id="scale",
        routine_name="Scale",
        parameters={"scale": 2.0},
    )
    extension_group = stamp_operation_group(
        (
            extension,
            NormalizeOperation(dims=("x",), mode="area"),
        ),
        kind="test-extension-group",
    )
    extension_spec = full_data(*extension_group)
    extension_node = _fake_edit_node(extension_spec)
    extension_node.replay_source_data = xr.DataArray([1.0])
    assert not _fake_edit_controller(extension_node).can_edit_row(
        extension_spec.display_rows()[1]
    )[0]

    invalid_ref = _ProvenanceStepRef("operation", operation_index=99)
    invalid_row = dataclasses.replace(
        partial_row,
        edit_ref=invalid_ref,
        replay_ref=invalid_ref,
    )
    assert not partial_controller._matching_operation_rows(
        ((partial_node, invalid_row),),
        action="delete",
    )
    assert not partial_controller._matching_operation_rows(
        ((partial_node, partial_row),),
        action="delete",
    )


def test_manager_multi_provenance_rejects_unavailable_dispatch_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_spec = _manager_provenance_file_spec(
        pathlib.Path("scan.h5")
    ).append_replay_stage(full_data(NormalizeOperation(dims=("x",), mode="area")))
    second_spec = _manager_provenance_file_spec(
        pathlib.Path("scan.h5")
    ).append_replay_stage(full_data(NormalizeOperation(dims=("x",), mode="minmax")))
    first = _fake_edit_node(first_spec, uid="first")
    second = _fake_edit_node(second_spec, uid="second")
    controller = _fake_edit_controller(
        nodes={"first": first, "second": second},
        metadata_uid=None,
        selected_targets=("first", "second"),
    )
    first_row = first_spec.display_rows()[-1]
    second_row = second_spec.display_rows()[-1]

    assert controller._row_targets((("missing", first_row),))[0] == ()
    assert (
        controller._row_targets((("first", first_row), ("first", first_row)))[0] == ()
    )

    unavailable: list[str] = []
    monkeypatch.setattr(controller, "_show_unavailable", unavailable.append)
    monkeypatch.setattr(
        controller,
        "_apply_multiple_rows",
        lambda *_args, **_kwargs: pytest.fail("mismatched rows must not apply"),
    )

    controller.edit_rows((("first", first_row), ("second", second_row)))

    assert len(unavailable) == 1


def test_manager_delete_rechecks_operation_block_before_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation = NormalizeOperation(dims=("x",), mode="area")
    spec = _manager_provenance_file_spec(pathlib.Path("scan.h5")).append_replay_stage(
        full_data(operation)
    )
    grouped = stamp_operation_group(
        (
            operation,
            NormalizeOperation(dims=("x",), mode="minmax"),
        ),
        kind="test-stale-group",
    )
    stale_spec = _manager_provenance_file_spec(
        pathlib.Path("scan.h5")
    ).append_replay_stage(full_data(grouped[0]))
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    specs = iter((spec, stale_spec))
    monkeypatch.setattr(
        controller,
        "_display_spec_for_row",
        lambda *_args, **_kwargs: next(specs),
    )
    unavailable: list[str] = []
    monkeypatch.setattr(controller, "_show_unavailable", unavailable.append)

    controller.delete_row(spec.display_rows()[-1])

    assert len(unavailable) == 1


def test_manager_multi_provenance_trust_and_preflight_failures_change_no_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation = ScriptCodeOperation(label="Offset", code="derived = derived + 1")
    replacement = operation.model_copy(update={"code": "derived = derived + 2"})
    spec = script(
        operation,
        start_label="Start from a scalar",
        seed_code="derived = 0",
        active_name="derived",
    )
    first = _fake_edit_node(spec, uid="first", display_text="ImageTool 0")
    second = _fake_edit_node(spec, uid="second", display_text="ImageTool 1")
    controller = _fake_edit_controller(
        nodes={"first": first, "second": second},
        metadata_uid=None,
        selected_targets=("first", "second"),
    )
    rows = tuple(
        next(
            row
            for row in spec.display_rows()
            if row.edit_ref == _ProvenanceStepRef("operation", operation_index=0)
        )
        for _uid in ("first", "second")
    )
    target_rows = (("first", rows[0]), ("second", rows[1]))
    monkeypatch.setattr(
        controller,
        "_edited_multiple_row_operations",
        lambda _node, _row: (replacement,),
    )
    validation_calls: list[str] = []
    applied: list[typing.Any] = []
    failures: list[Exception] = []
    local_edits: list[tuple[tuple[typing.Any, ...], tuple[typing.Any, ...]]] = []
    signal_count = 0
    authorization_token = object()

    @contextlib.contextmanager
    def authorize_local_edit(
        entries: tuple[typing.Any, ...],
        *,
        edited_entries: tuple[typing.Any, ...],
        **_kwargs: typing.Any,
    ):
        local_edits.append((entries, edited_entries))
        yield authorization_token

    def validate(
        node: typing.Any,
        _scope: typing.Any,
        _candidate: typing.Any,
        *,
        where: str,
        authorization: object | None,
        retain_active_filter: bool,
        active_filter_ref: _ProvenanceStepRef | None,
    ) -> typing.Any:
        del active_filter_ref
        assert retain_active_filter
        assert authorization is authorization_token
        validation_calls.append(node.uid)
        if node.uid == "second":
            raise RuntimeError(f"{where}: invalid data")
        return types.SimpleNamespace(node=node)

    def emit() -> None:
        nonlocal signal_count
        signal_count += 1

    monkeypatch.setattr(controller, "_validated_edit", validate)
    monkeypatch.setattr(
        controller,
        "_publish_history",
        lambda _changes, edits, *_: applied.extend(edits),
    )
    monkeypatch.setattr(
        controller._manager._workspace_controller,
        "local_code_edit",
        authorize_local_edit,
    )
    monkeypatch.setattr(
        controller,
        "_show_failed",
        lambda _title, exc: failures.append(exc),
    )
    controller._manager._sigDataReplaced.emit = emit

    controller.edit_rows(target_rows)

    assert validation_calls == ["first", "second"]
    assert len(local_edits) == 1
    assert tuple(len(group) for group in local_edits[0]) == (4, 2)
    assert applied == []
    assert signal_count == 0
    assert len(failures) == 1
    assert "ImageTool 1" in str(failures[0])
    assert first.displayed_provenance_spec == spec
    assert second.displayed_provenance_spec == spec

    @contextlib.contextmanager
    def deny_local_edit(*_args: typing.Any, **_kwargs: typing.Any):
        yield None

    monkeypatch.setattr(
        controller._manager._workspace_controller,
        "local_code_edit",
        deny_local_edit,
    )
    controller.edit_rows(target_rows)

    assert validation_calls == ["first", "second"]
    assert applied == []
    assert tuple(node.displayed_provenance_spec for node in (first, second)) == (
        spec,
        spec,
    )


def test_manager_multi_provenance_rejects_stale_edit_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation = NormalizeOperation(dims=("x",), mode="area")
    replacement = NormalizeOperation(dims=("x",), mode="minmax")
    spec = _manager_provenance_file_spec(pathlib.Path("scan.h5")).append_replay_stage(
        full_data(operation)
    )
    first = _fake_edit_node(spec, uid="first")
    second = _fake_edit_node(spec, uid="second")
    controller = _fake_edit_controller(
        nodes={"first": first, "second": second},
        metadata_uid=None,
        selected_targets=("first", "second"),
    )
    rows = tuple(
        next(
            row
            for row in spec.display_rows()
            if row.edit_ref == _ProvenanceStepRef("operation", operation_index=0)
        )
        for _uid in ("first", "second")
    )
    target_rows = (("first", rows[0]), ("second", rows[1]))
    unavailable: list[str] = []
    monkeypatch.setattr(controller, "_show_unavailable", unavailable.append)
    monkeypatch.setattr(
        controller,
        "_apply_candidates",
        lambda *_args, **_kwargs: pytest.fail(
            "a stale or canceled edit must not apply"
        ),
    )

    def make_stale(_node: typing.Any, _row: typing.Any) -> typing.Any:
        second.provenance_revision += 1
        return (replacement,)

    monkeypatch.setattr(controller, "_edited_multiple_row_operations", make_stale)
    controller.edit_rows(target_rows)
    assert len(unavailable) == 1

    monkeypatch.setattr(
        controller,
        "_edited_multiple_row_operations",
        lambda _node, _row: None,
    )
    controller.edit_rows(target_rows)
    assert len(unavailable) == 1


def test_manager_multi_provenance_session_capture_validates_targets() -> None:
    operation = NormalizeOperation(dims=("x",), mode="area")
    spec = _manager_provenance_file_spec(pathlib.Path("scan.h5")).append_replay_stage(
        full_data(operation)
    )
    row = spec.display_rows()[-1]

    empty_controller = _fake_edit_controller(nodes={}, metadata_uid=None)
    with pytest.raises(RuntimeError):
        empty_controller._row_sessions(())

    missing_spec = _fake_edit_node(None, uid="missing")
    missing_controller = _fake_edit_controller(
        nodes={"missing": missing_spec},
        metadata_uid=None,
        selected_targets=("missing",),
    )
    with pytest.raises(RuntimeError):
        missing_controller._row_sessions((("missing", row),))

    source_row = dataclasses.replace(row, scope="source")
    child = _fake_edit_node(
        spec,
        uid="child",
        source_display_spec=spec,
    )
    child_controller = _fake_edit_controller(
        nodes={"child": child},
        metadata_uid=None,
        selected_targets=("child",),
    )
    with pytest.raises(RuntimeError):
        child_controller._row_sessions((("child", source_row),))


def test_manager_multi_provenance_session_stale_guards() -> None:
    operation = NormalizeOperation(dims=("x",), mode="area")
    spec = _manager_provenance_file_spec(pathlib.Path("scan.h5")).append_replay_stage(
        full_data(operation)
    )
    first = _fake_edit_node(spec, uid="first")
    second = _fake_edit_node(spec, uid="second")
    nodes = {"first": first, "second": second}
    controller = _fake_edit_controller(
        nodes=nodes,
        metadata_uid=None,
        selected_targets=("first", "second"),
    )
    rows = (spec.display_rows()[-1], spec.display_rows()[-1])
    sessions = controller._row_sessions((("first", rows[0]), ("second", rows[1])))
    assert controller._row_sessions_current(sessions) == ""

    controller._manager._selected_imagetool_targets = lambda: ("missing",)
    assert controller._selected_imagetool_uids() == ()
    assert controller._row_sessions_current(sessions)
    controller._manager._selected_imagetool_targets = lambda: ("first", "second")

    nodes["second"] = _fake_edit_node(spec, uid="second")
    assert controller._row_sessions_current(sessions)
    nodes["second"] = second

    second.passive_displayed_provenance_spec = spec.append_operations(
        AssignAttrsOperation(attrs={"changed": True})
    )
    assert controller._row_sessions_current(sessions)
    second.passive_displayed_provenance_spec = spec

    second.snapshot_token = uuid.uuid4().hex
    assert controller._row_sessions_current(sessions)
    second.snapshot_token = sessions[1].versions[0].snapshot_token
    assert controller._row_sessions_current(sessions) == ""

    controller._manager._selected_imagetool_targets = lambda: ("first",)
    invalid_path_row = dataclasses.replace(rows[0], script_input_path=(99,))
    invalid_path_session = dataclasses.replace(
        sessions[0],
        row=invalid_path_row,
    )
    assert controller._row_sessions_current((invalid_path_session,))

    invalid_ref = _ProvenanceStepRef("operation", operation_index=99)
    invalid_ref_row = dataclasses.replace(
        rows[0],
        edit_ref=invalid_ref,
        replay_ref=invalid_ref,
    )
    invalid_ref_session = dataclasses.replace(
        sessions[0],
        row=invalid_ref_row,
    )
    assert controller._row_sessions_current((invalid_ref_session,))


def test_manager_multi_provenance_nested_session_spec_replacement() -> None:
    nested = full_data(NormalizeOperation(dims=("x",), mode="area"))
    root = script(
        start_label="Use recorded input",
        seed_code="derived = source",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="source",
                label="Source",
                provenance_spec=nested,
            ),
        ),
    )
    nested_row = dataclasses.replace(
        nested.display_rows()[-1],
        script_input_path=(0,),
    )
    node = _fake_edit_node(root)
    controller = _fake_edit_controller(node)
    session = controller._row_sessions((("node", nested_row),))[0]

    assert controller._session_display_spec(session) == nested
    replacement = full_data(NormalizeOperation(dims=("x",), mode="minmax"))
    candidate = controller._session_root_candidate(session, replacement)
    assert candidate.script_inputs[0].parsed_provenance_spec() == replacement


def test_manager_multi_provenance_rechecks_sessions_after_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation = ScriptCodeOperation(label="Offset", code="derived = derived + 1")
    replacement = operation.model_copy(update={"code": "derived = derived + 2"})
    spec = script(
        operation,
        start_label="Start from a scalar",
        seed_code="derived = 0",
        active_name="derived",
    )
    first = _fake_edit_node(spec, uid="first")
    second = _fake_edit_node(spec, uid="second")
    controller = _fake_edit_controller(
        nodes={"first": first, "second": second},
        metadata_uid=None,
        selected_targets=("first", "second"),
    )
    rows = (spec.display_rows()[1], spec.display_rows()[1])
    target_rows = (("first", rows[0]), ("second", rows[1]))
    monkeypatch.setattr(
        controller,
        "_edited_multiple_row_operations",
        lambda _node, _row: (replacement,),
    )
    applied: list[object] = []
    unavailable: list[str] = []

    def validate(node: typing.Any, *_args: typing.Any, **_kwargs: typing.Any) -> object:
        if node.uid == "second":
            node.snapshot_token = uuid.uuid4().hex
        return types.SimpleNamespace(node=node)

    monkeypatch.setattr(controller, "_validated_edit", validate)
    monkeypatch.setattr(
        controller,
        "_publish_history",
        lambda _changes, edits, *_: applied.extend(edits),
    )
    monkeypatch.setattr(controller, "_show_unavailable", unavailable.append)

    controller.edit_rows(target_rows)

    assert applied == []
    assert len(unavailable) == 1


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (QtWidgets.QMessageBox.StandardButton.Yes, True),
        (QtWidgets.QMessageBox.StandardButton.Cancel, False),
    ],
)
def test_manager_multi_delete_confirmation_paths(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    answer: QtWidgets.QMessageBox.StandardButton,
    expected: bool,
) -> None:
    manager = QtWidgets.QWidget()
    qtbot.addWidget(manager)
    controller = provenance_edit_controller._ProvenanceEditController(
        typing.cast("typing.Any", manager)
    )
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda _dialog: answer)

    assert controller._confirm_delete_multiple() is expected


@pytest.mark.parametrize(
    ("operation", "replacement", "editor_name"),
    [
        (
            ScriptCodeOperation(label="Offset", code="derived = derived + 1"),
            ScriptCodeOperation(label="Offset", code="derived = derived + 2"),
            "_edited_script_code_operation",
        ),
        (
            ExtensionRoutineOperation(
                script_name="lab.py",
                source_hash="a" * 64,
                routine_id="scale",
                routine_name="Scale",
                parameters={"scale": 2.0},
            ),
            ExtensionRoutineOperation(
                script_name="lab.py",
                source_hash="a" * 64,
                routine_id="scale",
                routine_name="Scale",
                parameters={"scale": 3.0},
            ),
            "_edited_extension_routine_operation",
        ),
    ],
)
@pytest.mark.parametrize("cancel", [False, True])
def test_manager_multi_operation_special_editor_paths(
    monkeypatch: pytest.MonkeyPatch,
    operation: ToolProvenanceOperation,
    replacement: ToolProvenanceOperation,
    editor_name: str,
    cancel: bool,
) -> None:
    spec = full_data(operation)
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    monkeypatch.setattr(
        controller,
        editor_name,
        lambda _operation: None if cancel else replacement,
    )

    edited = controller._edited_multiple_row_operations(
        node,
        spec.display_rows()[1],
    )

    if cancel:
        assert edited is None
    else:
        assert edited == (replacement,)


def test_manager_multi_operation_editor_rejects_stale_anchor() -> None:
    ref = _ProvenanceStepRef("operation", operation_index=0)
    row = _ProvenanceDisplayRow(
        DerivationEntry("Operation", None),
        edit_ref=ref,
        replay_ref=ref,
    )

    missing_spec_node = _fake_edit_node(None)
    missing_spec_controller = _fake_edit_controller(missing_spec_node)
    with pytest.raises(RuntimeError):
        missing_spec_controller._edited_multiple_row_operations(
            missing_spec_node,
            row,
        )

    spec = full_data(NormalizeOperation(dims=("x",), mode="area"))
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    missing_ref = _ProvenanceStepRef("operation", operation_index=99)
    with pytest.raises(RuntimeError):
        controller._edited_multiple_row_operations(
            node,
            dataclasses.replace(row, edit_ref=missing_ref, replay_ref=missing_ref),
        )


@pytest.mark.parametrize(
    ("code", "slots"),
    [
        ("abs(data)", ()),
        ("-data", ()),
        ("result = 10 - data", ()),
        ("data <= 0", ()),
        ("data - other", ("other",)),
        ("result = data > other", ("other",)),
    ],
)
def test_edited_arithmetic_uses_native_operands(code, slots):
    data = xr.DataArray([-1.0, 2.0], dims="x")
    inputs = dict.fromkeys(slots, data * 2)
    original = PythonOperation(code="data", slots=slots)
    edited = provenance_editors._edited_step_operation(original, code)
    assert isinstance(edited, ArithmeticOperation)
    assert edited.input_slots() == slots
    assert not provenance_operation_code_trust_entries(edited)
    statement = code if code.startswith("result") else f"result = {code}"
    expected = _exec_generated_code(statement, {"data": data, **inputs})["result"]
    xr.testing.assert_identical(edited.apply_with_inputs(data, inputs), expected)


@pytest.mark.parametrize(
    "code", ["other - data", "data ** 2", "data if other is None else other"]
)
def test_python_edit_keeps_input_order_and_approval(code):
    original = ArithmeticOperation(symbol="+")
    edited = provenance_editors._edited_step_operation(original, code)
    assert isinstance(edited, PythonOperation)
    assert provenance_editors._step_code(edited) == code
    assert edited.input_slots() == ("other",)
    entries = provenance_operation_code_trust_entries(edited)
    assert entries
    with pytest.raises(PermissionError):
        edited.apply_with_inputs(xr.DataArray(1), {"other": xr.DataArray(2)})
    with pytest.raises(ValueError, match="recorded inputs"):
        edited.apply_with_inputs(
            xr.DataArray(1), {}, authorization=_authorize_execution(entries)
        )


def test_python_step_uses_both_rebound_operands():
    step = PythonOperation(
        code="data, other = xr.broadcast(data, other)\nresult = data / other",
        slots=("other",),
    )
    scan = xr.DataArray([1.0, 2.0], coords={"x": [0, 1]})
    background = xr.DataArray([2.0, 3.0], coords={"x": [1, 2]})
    left, right = xr.broadcast(scan, background)
    code = step.replay_code(
        "scan", output_name="corrected", bound_inputs={"other": "background"}
    )
    ns = _exec_generated_code(code, {"scan": scan, "background": background, "xr": xr})
    xr.testing.assert_identical(ns["corrected"], left / right)
    assert ".copy(" not in code


def test_notebook_preserves_a_saved_intermediate_when_result_is_reassigned():
    step = PythonOperation(
        code=(
            "result = data + 1\nprevious = result\n"
            "result = result * 2\nresult = result - previous"
        )
    )
    scan = xr.DataArray([1.0, 2.0, 5.0])
    spec = script(
        step,
        primary_input="scan",
        active_name="corrected",
        script_inputs=(ScriptInput(name="scan"),),
        start_label="Run Python",
    )
    code = spec.display_code()
    assert code is not None
    copied = _exec_generated_code(code, {"scan": scan})
    xr.testing.assert_identical(copied["corrected"], scan + 1)


def test_python_edit_isolates_inputs_during_execution():
    step = PythonOperation(
        code="data[0] = 0\nother[1] = 0\nresult = data + other", slots=("other",)
    )
    left = xr.DataArray([1, 2])
    right = xr.DataArray([3, 4])
    expected = xr.DataArray([3, 2])
    result = step.apply_with_inputs(
        left,
        {"other": right},
        authorization=_authorize_execution(
            provenance_operation_code_trust_entries(step)
        ),
    )
    xr.testing.assert_identical(result, expected)
    xr.testing.assert_identical(left, xr.DataArray([1, 2]))
    xr.testing.assert_identical(right, xr.DataArray([3, 4]))

    code = step.replay_code(
        "left", output_name="combined", bound_inputs={"other": "right"}
    )
    namespace = _exec_generated_code(code, {"left": left, "right": right})
    xr.testing.assert_identical(namespace["combined"], expected)
    assert ".copy(" not in code


@pytest.mark.parametrize("route", ["full", "selected", "paste"])
@pytest.mark.parametrize(
    "edit_code",
    [
        "np.clip(data, 0, 2, out=data.values)",
        "row = data.values[0]\nrow.fill(0)\nresult = data",
        "row = data.values[0]\nrows = {'left': row}\n"
        "rows['left'][:] = 0\nresult = data",
    ],
    ids=["out", "fill", "dictionary"],
)
def test_edited_expression_keeps_the_original_for_the_next_step(
    manager_context, accept_dialog, monkeypatch, route, edit_code
):
    from erlab.interactive._code_trust import _ui
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    # Each edit clears only the first row.
    source = xr.DataArray(np.full((3, 4), 2.0), dims=("x", "y"), name="scan")
    source[0] = -4
    expected = source.clip(min=0, max=2) + source
    monkeypatch.setattr(_ui, "confirm_code_trust", lambda *_args, **_kwargs: True)
    with manager_context() as manager:
        manager.add_imagetool(
            itool(source.copy(), manager=False, execute=False), show=False
        )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        manager.tree_view.clearSelection()
        select_tools(manager, [1])
        manager._update_info()
        select_calculations(manager, 0)

        def edit(dialog):
            assert isinstance(dialog, provenance_editors._ScriptCodeEditDialog)
            dialog.code_edit.setPlainText(edit_code)

        menu = manager._build_metadata_derivation_menu()
        action = manager._metadata_edit_step_action
        assert action.isEnabled()
        accept_dialog(lambda: trigger_menu_action(menu, action), pre_call=edit)
        xr.testing.assert_identical(tools[0].data, source)
        tools.itool(tools[1] + tools[0], manager=True, execute=False)
        xr.testing.assert_identical(tools[2].data, expected)
        manager.tree_view.clearSelection()
        select_tools(manager, [2])
        manager._update_info()
        select_calculations(manager, 0, 1)
        menu = manager._build_metadata_derivation_menu()
        if route == "full":
            copied = []
            monkeypatch.setattr(
                erlab.interactive.utils, "copy_to_clipboard", copied.append
            )
            monkeypatch.setattr(
                manager._details_panel, "_checkpoint_name", lambda *_: "data"
            )
            trigger_menu_action(menu, manager._metadata_copy_full_action)
            code = copied.pop()
        else:
            clipboard = QtWidgets.QApplication.clipboard()
            clipboard.clear()
            trigger_menu_action(menu, manager._metadata_copy_selected_action)
            code = clipboard.text()
        original = source.copy()
        if route == "paste":
            index = manager.add_imagetool(
                itool(original, manager=False, execute=False), show=False
            )
            manager.tree_view.clearSelection()
            select_tools(manager, [index])
            manager._paste_provenance_steps_from_clipboard()
            result = tools[index].data
            assert not manager._operations.graph.followed_entries(tools[index].uid)
        else:
            result = _exec_generated_code(code, {"data": original})["derived"]
        xr.testing.assert_identical(result, expected)
        xr.testing.assert_identical(original, source)
        xr.testing.assert_identical(tools[0].data, source)


@pytest.mark.parametrize(
    ("code", "slots"),
    [("data +", ()), ("# comment", ()), ("data", ("data",)), ("data", ("class",))],
)
def test_python_edit_rejects_unusable_saved_step(code, slots):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PythonOperation(code=code, slots=slots)


@pytest.mark.parametrize("schema7", [False, True], ids=["current", "released"])
def test_edit_detached_python_uses_saved_input(
    manager_context, accept_dialog, tmp_path, schema7, monkeypatch
) -> None:
    source = xr.DataArray([1.0, 2.0], dims="x")
    code = "derived = derived + 1"
    spec = full_data(ScriptCodeOperation(label="Offset", code=code))
    with manager_context() as manager:
        manager.add_imagetool(
            itool(source + 1, manager=False, execute=False), show=False
        )
        node = manager._node_for_target(0)
        node.set_detached_provenance(spec, replay_source_data=source)
        node = _reopen_history(manager, 0, tmp_path / "script.itws", schema7=schema7)

        editor = manager._provenance_edit_controller

        def fail(_title, error):
            raise error

        monkeypatch.setattr(editor, "_show_failed", fail)
        row = node.derivation_display_rows[-1]
        assert editor.can_edit_row(row) == (True, "")
        assert node.replay_source_data is None
        seed = node.provenance_spec.root_input.revision_id
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(seed), source
        )

        def change_offset(dialog):
            assert isinstance(dialog, provenance_editors._ScriptCodeEditDialog)
            assert dialog.code() == code
            dialog.code_edit.setPlainText("derived = derived + 3")

        accept_dialog(lambda: editor.edit_row(row), pre_call=change_offset)
        xr.testing.assert_identical(node.current_source_data(), source + 3)
        assert node.provenance_spec.root_input.revision_id == seed
        assert node.provenance_spec.operations[-1].code == "derived = derived + 3"


def test_manager_script_code_editor_cancel_returns_no_replacement(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = QtWidgets.QWidget()
    qtbot.addWidget(manager)
    controller = provenance_edit_controller._ProvenanceEditController(
        typing.cast("typing.Any", manager)
    )
    monkeypatch.setattr(
        provenance_edit_controller._ScriptCodeEditDialog,
        "exec",
        lambda _dialog: int(QtWidgets.QDialog.DialogCode.Rejected),
    )

    assert (
        controller._edited_script_code_operation(
            ScriptCodeOperation(label="Offset", code="derived = derived + 1")
        )
        is None
    )

    operation = ScriptCodeOperation(label="Offset", code="derived = derived + 1")
    spec = full_data(operation)
    row = spec.display_rows()[1]
    node = _fake_edit_node(spec)
    edit_controller = _fake_edit_controller(node)
    monkeypatch.setattr(
        edit_controller,
        "_edited_script_code_operation",
        lambda _operation: None,
    )
    monkeypatch.setattr(
        edit_controller,
        "_validate_and_replace",
        lambda *_args, **_kwargs: pytest.fail("a canceled edit must not apply"),
    )

    edit_controller._edit_script_code_operation_row(
        node,
        row,
        spec,
        typing.cast("_ProvenanceStepRef", row.edit_ref),
        operation,
    )


@pytest.mark.parametrize("mode", ["empty", "error", "valid"])
def test_manager_provenance_base_edit_mode_accept_paths(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    data = xr.DataArray([1.0, 2.0], dims=("x",))
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)

    class _EditModeDialog(imagetool_dialogs._DataManipulationDialog):
        def provenance_edit_operations(
            self,
        ) -> list[ToolProvenanceOperation]:
            if mode == "empty":
                return []
            if mode == "error":
                raise RuntimeError("operation failure")
            return [IselOperation(kwargs={"x": 0})]

    dialog = _EditModeDialog(tool.slicer_area, provenance_edit_mode=True)
    warnings_shown: list[tuple[object, ...]] = []
    critical_shown: list[tuple[object, ...]] = []

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: (
            warnings_shown.append(args) or QtWidgets.QMessageBox.StandardButton.Ok
        ),
    )
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *args, **_kwargs: critical_shown.append(args),
    )

    dialog.accept()

    if mode == "valid":
        assert dialog.result() == int(QtWidgets.QDialog.DialogCode.Accepted)
        assert warnings_shown == []
        assert critical_shown == []
    else:
        assert dialog.result() != int(QtWidgets.QDialog.DialogCode.Accepted)
        assert bool(warnings_shown) is (mode == "empty")
        assert bool(critical_shown) is (mode == "error")


def test_manager_provenance_base_edit_operations_must_be_implemented(qtbot) -> None:
    data = xr.DataArray([1.0, 2.0], dims=("x",))
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    dialog = imagetool_dialogs._DataManipulationDialog(tool.slicer_area)

    with pytest.raises(NotImplementedError):
        dialog.provenance_edit_operations()


def test_manager_provenance_filter_edit_mode_accept_skips_preview_apply(qtbot) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",))
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    dialog = imagetool_dialogs.NormalizeDialog(
        tool.slicer_area,
        provenance_edit_mode=True,
    )
    dialog.dim_checks["x"].setChecked(True)

    assert not hasattr(dialog, "preview_button")

    dialog.accept()

    assert dialog.result() == int(QtWidgets.QDialog.DialogCode.Accepted)
    assert tool.slicer_area._accepted_filter_provenance_operation is None


def _failed_saved_edit(manager, accept_dialog, data, initial, *operations, edit):
    revision = manager._provenance_revisions.add(data)
    spec = script(
        *operations,
        start_label="Scan",
        active_name="scan",
        primary_input="scan",
        script_inputs=(
            ScriptInput(name="scan", revision_id=revision, follow_source=False),
        ),
    )
    target = manager.add_imagetool(
        erlab.interactive.imagetool.ImageTool(initial), show=False, provenance_spec=spec
    )
    node = manager._node_for_target(target)
    manager._set_metadata_node(node)
    original = node.snapshot_token
    row = next(
        row
        for row in node.provenance_spec.display_rows()
        if row.edit_ref == _ProvenanceStepRef("operation", operation_index=0)
    )
    messages = []

    def capture(dialog):
        messages.append((dialog.informativeText(), dialog.detailedText()))

    accept_dialog(
        lambda: manager._provenance_edit_controller.edit_row(row),
        chained_dialogs=2,
        pre_call=[edit, capture],
    )
    assert node.snapshot_token == original
    assert node.provenance_spec == spec
    xr.testing.assert_identical(node.current_source_data(), initial)
    (error,) = messages
    return error


def test_edit_reports_the_failing_step_in_a_saved_history(
    manager_context, accept_dialog
) -> None:
    data = xr.DataArray(
        np.arange(60.0).reshape(5, 3, 4),
        coords={"x": np.arange(5.0), "y": np.arange(3), "eV": np.arange(4)},
    )
    with manager_context() as manager:
        message, details = _failed_saved_edit(
            manager,
            accept_dialog,
            data,
            data.isel(x=4),
            SelOperation(kwargs={"x": slice(1.0, 4.0)}),
            IselOperation(kwargs={"x": 3}),
            edit=lambda dialog: _set_selection_range(
                dialog, dim="x", method="sel", start=1.0, stop=2.0
            ),
        )
    assert "isel" in message
    assert "out of bounds" in message
    assert "IndexError" in details


def test_edit_reports_a_deferred_calculation_error(
    manager_context, accept_dialog, monkeypatch
) -> None:
    from erlab.analysis.image.ml import _denoise

    data = xr.DataArray(np.ones((8, 8)), dims=("alpha", "eV"))
    operation = DenoiseOperation(resize=(8, 8), tta=False, num_threads=1)
    monkeypatch.setattr(_denoise, "_load_session", lambda *args, **kwargs: (None, None))

    def predict(session, image, tta, **kwargs):
        if tta:
            raise ValueError("Model unavailable")
        return image

    monkeypatch.setattr(_denoise, "_predict", predict)
    with manager_context() as manager:
        message, details = _failed_saved_edit(
            manager,
            accept_dialog,
            data.chunk(eV=2, alpha=3),
            operation.apply(data),
            operation,
            edit=lambda dialog: dialog.tta_check.setChecked(True),
        )
    assert "Denoise" in message
    assert "Model unavailable" in message
    assert "ValueError" in details


def test_manager_provenance_native_selection_edit_restores_slice_operations(
    qtbot,
) -> None:
    data = xr.DataArray(
        np.arange(3 * 4, dtype=float).reshape((3, 4)),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0, 2.0], "y": np.arange(4.0)},
    )
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    dialog = SelectionDialog(tool.slicer_area, provenance_edit_mode=True)

    assert not hasattr(dialog, "launch_mode_combo")
    provenance_edit_controller._ProvenanceEditController._restore_native_edit_dialog(
        dialog,
        (SelOperation(kwargs={"y": slice(1.0, 3.0)}),),
        None,
    )

    assert dialog.provenance_edit_operations() == [
        SelOperation(kwargs={"y": slice(1.0, 3.0)})
    ]


def _native_current_seed_data() -> xr.DataArray:
    return xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)) + 1.0,
        dims=("x", "eV"),
        coords={
            "x": [0.0, 1.0, 2.0],
            "eV": [-1.0, 0.0, 1.0, 2.0],
            "scale": ("x", [1.0, 2.0, 4.0]),
            "order": ("x", [2.0, 1.0, 3.0]),
            "meta": "scan",
        },
    )


@pytest.mark.parametrize(
    ("operation", "dialog_cls"),
    [
        pytest.param(
            NormalizeOperation(
                dims=("x",),
                mode="minmax",
                denominator_rtol=1e-7,
            ),
            imagetool_dialogs.NormalizeDialog,
            id="normalize",
        ),
        pytest.param(
            GaussianFilterOperation(sigma={"x": 0.25}),
            imagetool_dialogs.GaussianFilterDialog,
            id="gaussian",
        ),
        pytest.param(
            DivideByCoordOperation(coord_name="scale"),
            imagetool_dialogs.DivideByCoordDialog,
            id="divide_by_coord",
        ),
        pytest.param(
            SortByOperation(variables=("order",), ascending=False),
            imagetool_dialogs.SortByDialog,
            id="sortby",
        ),
    ],
)
def test_manager_terminal_current_data_edit_opens_without_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    operation: ToolProvenanceOperation,
    dialog_cls: type[imagetool_dialogs._DataManipulationDialog],
) -> None:
    base = _native_current_seed_data()
    current = operation.apply(base)
    spec = _manager_replay_file_spec(tmp_path / "source.h5", operation)
    node = _fake_edit_node(spec)
    node.current_source_data = lambda: current
    controller = _fake_edit_controller(node)
    monkeypatch.setattr(
        controller,
        "_replay_candidate_result",
        lambda *_args, **_kwargs: pytest.fail("opening the editor should not replay"),
    )

    captured: dict[str, typing.Any] = {}

    def exec_dialog(
        dialog: imagetool_dialogs._DataManipulationDialog,
    ) -> int:
        captured["dialog_cls"] = type(dialog)
        if isinstance(dialog, imagetool_dialogs.NormalizeDialog):
            captured["dims"] = tuple(
                dim for dim, check in dialog.dim_checks.items() if check.isChecked()
            )
            captured["mode"] = dialog._mode
            captured["denominator_rtol"] = dialog.denominator_rtol
        elif isinstance(dialog, imagetool_dialogs.GaussianFilterDialog):
            captured["dims"] = tuple(
                dim for dim, check in dialog.dim_checks.items() if check.isChecked()
            )
            captured["sigma"] = {
                dim: dialog._spin_value(dialog.sigma_spins[dim])
                for dim in dialog.sigma_spins
            }
        elif isinstance(dialog, imagetool_dialogs.DivideByCoordDialog):
            captured["coord_name"] = dialog._selected_coord_name
        elif isinstance(dialog, imagetool_dialogs.SortByDialog):
            captured["sort_keys"] = dialog._sort_keys
            captured["ascending"] = dialog.ascending_combo.currentData(
                QtCore.Qt.ItemDataRole.UserRole
            )
        return int(QtWidgets.QDialog.DialogCode.Rejected)

    monkeypatch.setattr(dialog_cls, "exec", exec_dialog)

    row = spec.display_rows()[1]
    assert row.edit_ref is not None
    dialog_match = provenance_editors._dialog_match_for_operation_ref(
        spec,
        row.edit_ref,
    )
    assert dialog_match is not None

    assert (
        controller._edited_native_operations(
            node,
            row,
            spec,
            dialog_match,
        )
        is None
    )

    assert captured["dialog_cls"] is dialog_cls
    if isinstance(operation, NormalizeOperation):
        assert captured["dims"] == ("x",)
        assert captured["mode"] == "minmax"
        assert captured["denominator_rtol"] == pytest.approx(1e-7)
    elif isinstance(operation, GaussianFilterOperation):
        assert captured["dims"] == ("x",)
        assert captured["sigma"]["x"] == pytest.approx(0.25)
    elif isinstance(operation, DivideByCoordOperation):
        assert captured["coord_name"] == "scale"
    elif isinstance(operation, SortByOperation):
        assert captured["sort_keys"] == ("order",)
        assert captured["ascending"] is False


@pytest.mark.parametrize(
    ("operation", "dialog"),
    [
        (
            NormalizeOperation(dims=("x",), mode="minmax", denominator_rtol=1e-7),
            imagetool_dialogs.NormalizeDialog,
        ),
        (
            AffineCoordOperation(coord_name="eV", scale=2.0, offset=0.5),
            imagetool_dialogs.AssignCoordsDialog,
        ),
    ],
)
def test_accepting_a_dialog_seeded_from_the_current_image_validates_the_file(
    monkeypatch, tmp_path, operation, dialog
):
    from unittest.mock import patch

    base = _native_current_seed_data()
    path = tmp_path / "source.h5"
    base.to_netcdf(path, engine="h5netcdf")
    spec = _manager_replay_file_spec(path, operation)
    node = _fake_edit_node(spec)
    current = operation.apply(base)
    node.current_source_data = lambda: current
    controller = _fake_edit_controller(node)
    graph = controller._manager._operations.graph
    monkeypatch.setattr(
        dialog, "exec", lambda _: int(QtWidgets.QDialog.DialogCode.Accepted)
    )
    monkeypatch.setattr(
        controller, "_show_failed", lambda *args, **kw: pytest.fail(str(args))
    )
    with (
        patch.object(graph, "replay_edit", wraps=graph.replay_edit) as replay,
        patch.object(controller, "_publish_history") as publish,
    ):
        controller.edit_row(spec.display_rows()[1])
    replay.assert_called_once()
    assert replay.call_args.args == (node.uid, "display", spec)
    publish.assert_called_once()
    assert [edit.entry_id for edit in publish.call_args.args[1]] == [node.uid]


@pytest.mark.parametrize(
    ("status", "expected_editable"),
    [
        ("ready", True),
        ("disabled", False),
        ("approval-required", False),
        ("missing-source", False),
        ("missing-capability", False),
        ("hash-mismatch", False),
        ("unsupported-api", False),
        ("validation-failed", False),
    ],
)
def test_manager_extension_routine_editability_requires_a_ready_descriptor(
    status: str,
    expected_editable: bool,
) -> None:
    operation = ExtensionRoutineOperation(
        script_name="lab.py",
        source_hash="a" * 64,
        routine_id="scale",
        routine_name="Scale",
        parameters={"scale": 2.0},
    )
    descriptor = erlab.extensions.RoutineDescriptor(
        id="scale",
        name="Scale",
        category="Lab",
        summary="",
        function_name="scale",
        parameters=(
            erlab.extensions.ParameterDescriptor(
                id="scale",
                kind=erlab.extensions.ParameterKind.NUMBER,
                required=False,
                default=2.0,
            ),
        ),
    )
    spec = full_data(operation)
    node = _fake_edit_node(spec)
    node.replay_source_data = xr.DataArray([1.0])
    controller = _fake_edit_controller(node)
    status_calls: list[tuple[str, str, str, str]] = []

    def capability_status(
        script_name: str,
        source_hash: str,
        kind: str,
        capability_id: str,
    ) -> str:
        status_calls.append((script_name, source_hash, kind, capability_id))
        return status

    controller._manager._extensions.__dict__.update(
        capability_status=capability_status,
        routine_descriptor=lambda *_args: descriptor,
    )

    editable, reason = controller.can_edit_row(spec.display_rows()[1])

    assert editable is expected_editable
    assert bool(reason) is not expected_editable
    assert status_calls == [("lab.py", "a" * 64, "routine", "scale")]


def test_manager_extension_routine_without_parameters_is_not_editable() -> None:
    operation = ExtensionRoutineOperation(
        script_name="lab.py",
        source_hash="a" * 64,
        routine_id="normalize",
        routine_name="Normalize",
        parameters={},
    )
    descriptor = erlab.extensions.RoutineDescriptor(
        id="normalize",
        name="Normalize",
        category="Lab",
        summary="",
        function_name="normalize",
    )
    spec = full_data(operation)
    node = _fake_edit_node(spec)
    node.replay_source_data = xr.DataArray([1.0])
    controller = _fake_edit_controller(node)
    controller._manager._extensions.__dict__.update(
        capability_status=lambda *_args: "ready",
        routine_descriptor=lambda *_args: descriptor,
    )

    editable, reason = controller.can_edit_row(spec.display_rows()[1])

    assert not editable
    assert reason


def test_manager_extension_routine_without_descriptor_is_not_editable() -> None:
    operation = ExtensionRoutineOperation(
        script_name="lab.py",
        source_hash="a" * 64,
        routine_id="normalize",
        routine_name="Normalize",
        parameters={"scale": 2.0},
    )
    spec = full_data(operation)
    node = _fake_edit_node(spec)
    node.replay_source_data = xr.DataArray([1.0])
    controller = _fake_edit_controller(node)
    controller._manager._extensions.__dict__.update(
        capability_status=lambda *_args: "ready",
        routine_descriptor=lambda *_args: None,
    )

    editable, reason = controller.can_edit_row(spec.display_rows()[1])

    assert not editable
    assert "descriptor" in reason


def test_closed_filter_rejects_validation_and_replay_uses_the_registered_source(
    manager_context,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    source = b"""import xarray as xr
from erlab.extensions import routine

@routine()
def scale(data: xr.DataArray, scale: float) -> xr.DataArray:
    return data * scale
"""
    operation = ExtensionRoutineOperation(
        script_name="lab.py",
        source_hash=hashlib.sha256(source).hexdigest(),
        routine_id="scale",
        routine_name="Scale",
        parameters={"scale": 2.0},
    )
    data = xr.DataArray([[1.0, 2.0], [3.0, 4.0]], dims=("x", "y"))
    spec = full_data(operation, AssignAttrsOperation(attrs={"units": "counts"}))
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        child = _ManagedWindowNode(
            manager,
            "closed",
            parent.uid,
            None,
            window_kind="imagetool",
            source_spec=spec,
        )
        manager._register_child_node(child)
        controller = manager._provenance_edit_controller
        assert controller._program_problem(child, spec, "source") is not None

        calls = []

        @contextlib.contextmanager
        def registered_source(name, digest, routine_id):
            calls.append((name, digest, routine_id))
            yield tmp_path / name, source

        monkeypatch.setattr(
            manager._extensions.execution, "routine_source", registered_source
        )
        # The closed window cannot accept a filter. Reject it before
        # acquiring the extension or preparing a new checkpoint.
        with pytest.raises(RuntimeError, match="ImageTool"):
            manager._operations.graph.prepare_edit(
                child.uid, "source", spec, display=operation
            )
        assert not calls
        result = controller._replay_candidate_result(child, "source", spec)
        lookup = (operation.script_name, operation.source_hash, "scale")
        assert calls == [lookup]
        xr.testing.assert_identical(
            result.data, (data * 2.0).assign_attrs(units="counts")
        )
        parent.slicer_area.apply_filter_operation(operation)
        xr.testing.assert_identical(parent.slicer_area.displayed_data, data * 2)
        assert calls == [lookup, lookup]


def test_manager_extension_operation_edit_raises_when_descriptor_is_unavailable() -> (
    None
):
    operation = ExtensionRoutineOperation(
        script_name="lab.py",
        source_hash="a" * 64,
        routine_id="scale",
        routine_name="Scale",
        parameters={"scale": 2.0},
    )
    spec = full_data(operation)
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    controller._manager._extensions.__dict__.update(
        capability_status=lambda *_args: "ready",
        routine_descriptor=lambda *_args: None,
    )
    row = spec.display_rows()[1]
    assert row.edit_ref is not None

    with pytest.raises(RuntimeError, match="descriptor"):
        controller._edit_extension_routine_operation_row(
            node,
            row,
            spec,
            row.edit_ref,
            operation,
        )


@pytest.mark.parametrize("watched", [False, True])
def test_manager_paste_detached_untrusted_script_propagates_cancel(
    manager_context, watched
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    local = script(
        ScriptCodeOperation(
            label="Trusted step",
            code="derived = globals()['data']",
        ),
        start_label="Run script",
        active_name="derived",
    )

    def cancel(_entries):
        raise manager_widgets._TrustedProvenanceReplayCancelled

    with manager_context() as manager:
        if watched:
            manager._data_watched_update("scan", "kernel", data)
        else:
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        before = node.current_public_data().copy(deep=True)
        revisions = manager._provenance_revisions.revision_ids
        bindings = node.snapshot_revision_bindings()
        with pytest.raises(manager_widgets._TrustedProvenanceReplayCancelled):
            manager._operations.paste(
                (node.uid,), SelectedSteps.from_program(local), review=cancel
            )
        xr.testing.assert_identical(node.current_public_data(), before)
        assert node.uid not in node.graph
        assert manager._provenance_revisions.revision_ids == revisions
        assert node.snapshot_revision_bindings() == bindings


def test_paste_cannot_replace_a_frame_received_during_code_approval(manager_context):
    from erlab._provenance._graph import _SupersededEvaluation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    program = script(
        ScriptCodeOperation(label="Offset", code="derived = derived + 3"),
        start_label="Start from data",
        active_name="derived",
    )
    with manager_context() as manager:
        manager._data_watched_update("scan", "kernel", scan)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        node = manager._node_for_target(0)

        def approve(_entries):
            manager._data_watched_update("scan", "kernel", scan + 10)

        with pytest.raises(_SupersededEvaluation):
            manager._operations.paste(
                (node.uid,), SelectedSteps.from_program(program), review=approve
            )
        xr.testing.assert_identical(node.current_public_data(), scan + 10)
        assert node.graph.is_stale(manager._node_for_target(1).uid)


def test_manager_extension_routine_editor_preserves_identity_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation = ExtensionRoutineOperation(
        script_name="lab.py",
        source_hash="a" * 64,
        routine_id="scale",
        routine_name="Scale",
        parameters={"scale": 2.0},
    )
    descriptor = erlab.extensions.RoutineDescriptor(
        id="scale",
        name="Scale",
        category="Lab",
        summary="",
        function_name="scale",
        parameters=(
            erlab.extensions.ParameterDescriptor(
                id="scale",
                kind=erlab.extensions.ParameterKind.NUMBER,
                required=False,
                default=2.0,
            ),
        ),
    )
    spec = full_data(operation)
    node = _fake_edit_node(spec)
    node.replay_source_data = xr.DataArray([1.0])
    controller = _fake_edit_controller(node)
    controller._manager._extensions.__dict__.update(
        capability_status=lambda *_args: "ready",
        routine_descriptor=lambda *_args: descriptor,
    )
    initial_values: list[dict[str, typing.Any]] = []
    accepted = True

    class ParameterDialog:
        parameters: typing.ClassVar[dict[str, float]] = {"scale": 3.0}

        def __init__(
            self,
            descriptor_arg: erlab.extensions.RoutineDescriptor,
            _parent: object,
            values: dict[str, typing.Any] | None = None,
        ) -> None:
            assert descriptor_arg is descriptor
            initial_values.append(dict(values or {}))

        def exec(self) -> int:
            return int(
                QtWidgets.QDialog.DialogCode.Accepted
                if accepted
                else QtWidgets.QDialog.DialogCode.Rejected
            )

    monkeypatch.setattr(
        provenance_edit_controller,
        "_ExtensionParameterDialog",
        ParameterDialog,
    )
    candidates: list[ToolProvenanceSpec] = []
    monkeypatch.setattr(
        controller,
        "_validate_and_replace",
        lambda _node, _scope, candidate, **_kwargs: candidates.append(candidate),
    )
    row = spec.display_rows()[1]

    controller.edit_row(row)

    assert initial_values == [{"scale": 2.0}]
    replacement = candidates[0].operations[0]
    assert isinstance(replacement, ExtensionRoutineOperation)
    assert (
        replacement.model_copy(update={"parameters": operation.parameters}) == operation
    )
    assert replacement.parameters == {"scale": 3.0}

    accepted = False
    controller.edit_row(row)
    assert len(candidates) == 1


def test_manager_terminal_current_data_edit_seed_rejects_grouped_operations() -> None:
    data = _native_current_seed_data()
    operation = NormalizeOperation(dims=("x",), mode="minmax")
    operations: tuple[ToolProvenanceOperation, ...] = (
        operation,
        SortByOperation(variables=("x",)),
    )
    from erlab._provenance._metadata import editor_coordinates

    seed = editor_coordinates(operations, lambda: data)
    assert seed is None


@pytest.mark.parametrize(
    ("operation", "current_data"),
    [
        pytest.param(
            NormalizeOperation(dims=("missing",), mode="minmax"),
            _native_current_seed_data(),
            id="normalize-missing-dim",
        ),
        pytest.param(
            GaussianFilterOperation(sigma={"missing": 0.25}),
            _native_current_seed_data(),
            id="gaussian-missing-dim",
        ),
        pytest.param(
            GaussianFilterOperation(sigma={"x": 0.25}),
            _native_current_seed_data().isel(x=slice(0, 1)),
            id="gaussian-degenerate-coord",
        ),
        pytest.param(
            GaussianFilterOperation(sigma={"x": 0.25}),
            _native_current_seed_data().assign_coords(x=["a", "b", "c"]),
            id="gaussian-nonnumeric-coord",
        ),
        pytest.param(
            DivideByCoordOperation(coord_name="missing"),
            _native_current_seed_data(),
            id="divide-by-missing-coord",
        ),
        pytest.param(
            DivideByCoordOperation(coord_name="label"),
            _native_current_seed_data().assign_coords(label=("x", ["a", "b", "c"])),
            id="divide-by-nonnumeric-coord",
        ),
        pytest.param(
            SortByOperation(variables=("missing",)),
            _native_current_seed_data(),
            id="sortby-missing-key",
        ),
    ],
)
def test_manager_terminal_current_data_edit_seed_rejects_invalid_metadata(
    operation: ToolProvenanceOperation,
    current_data: xr.DataArray,
) -> None:
    from erlab._provenance._metadata import editor_coordinates

    seed = editor_coordinates((operation,), lambda: current_data)
    assert seed is None


def test_manager_affine_coord_edit_opens_without_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    base = xr.DataArray(
        np.arange(6, dtype=float).reshape((2, 3)),
        dims=("x", "y"),
        coords={
            "x": [0.0, 1.0],
            "y": [10.0, 20.0, 30.0],
            "hv": 21.2,
        },
    )
    operation = AffineCoordOperation(
        coord_name="y",
        scale=2.0,
        offset=0.5,
        offset_coord="hv",
        offset_coord_sign=-1,
    )
    current = operation.apply(base)
    spec = _manager_replay_file_spec(tmp_path / "source.h5", operation)
    node = _fake_edit_node(spec)
    node.current_source_data = lambda: current
    controller = _fake_edit_controller(node)
    monkeypatch.setattr(
        controller,
        "_replay_candidate_result",
        lambda *_args, **_kwargs: pytest.fail("opening the editor should not replay"),
    )

    captured: dict[str, typing.Any] = {}

    def exec_dialog(dialog: imagetool_dialogs.AssignCoordsDialog) -> int:
        captured["coord_name"] = dialog.current_coord_name
        captured["scale"] = float(dialog.coord_widget.scale_spin.value())
        captured["offset"] = float(dialog.coord_widget.offset_spin.value())
        captured["offset_coord"] = dialog.coord_widget.affine_offset_coord
        captured["offset_coord_sign"] = dialog.coord_widget.affine_offset_coord_sign
        captured["reference_coord"] = dialog.coord_widget._old_coord.copy()
        captured["dialog_coord"] = dialog.slicer_area.data["y"].values.copy()
        return int(QtWidgets.QDialog.DialogCode.Rejected)

    monkeypatch.setattr(
        imagetool_dialogs.AssignCoordsDialog,
        "exec",
        exec_dialog,
    )

    row = spec.display_rows()[1]
    assert row.edit_ref is not None
    dialog_match = provenance_editors._dialog_match_for_operation_ref(
        spec,
        row.edit_ref,
    )
    assert dialog_match is not None

    assert (
        controller._edited_native_operations(
            node,
            row,
            spec,
            dialog_match,
        )
        is None
    )

    assert captured["coord_name"] == "y"
    assert captured["scale"] == 2.0
    assert captured["offset"] == 0.5
    assert captured["offset_coord"] == "hv"
    assert captured["offset_coord_sign"] == -1
    np.testing.assert_allclose(captured["reference_coord"], base.y.values)
    np.testing.assert_allclose(captured["dialog_coord"], base.y.values)


@pytest.mark.parametrize(
    ("operations", "current_data"),
    [
        pytest.param(
            (
                AffineCoordOperation(
                    coord_name="y",
                    scale=2.0,
                    offset=0.5,
                ),
                SortByOperation(variables=("y",)),
            ),
            xr.DataArray(
                np.arange(6, dtype=float).reshape((2, 3)),
                dims=("x", "y"),
                coords={"x": [0.0, 1.0], "y": [20.5, 40.5, 60.5]},
            ),
            id="grouped-operations",
        ),
        pytest.param(
            (
                AffineCoordOperation(
                    coord_name="y",
                    scale=2.0,
                    offset=0.5,
                ),
            ),
            xr.DataArray(
                np.arange(6, dtype=float).reshape((2, 3)),
                dims=("x", "y"),
                coords={"x": [0.0, 1.0], "y": [10.0 + 0.0j, 20.0 + 0.0j, 30.0 + 0.0j]},
            ),
            id="complex-coordinate",
        ),
        pytest.param(
            (
                AffineCoordOperation(
                    coord_name="y",
                    scale=2.0,
                    offset=0.5,
                ),
            ),
            xr.DataArray(
                np.arange(6, dtype=float).reshape((2, 3)),
                dims=("x", "y"),
                coords={"x": [0.0, 1.0], "y": [10.0, np.inf, 30.0]},
            ),
            id="nonfinite-coordinate",
        ),
        pytest.param(
            (
                AffineCoordOperation(
                    coord_name="missing",
                    scale=2.0,
                    offset=0.5,
                ),
            ),
            xr.DataArray(
                np.arange(6, dtype=float).reshape((2, 3)),
                dims=("x", "y"),
                coords={"x": [0.0, 1.0], "y": [10.0, 20.0, 30.0]},
            ),
            id="missing-coordinate",
        ),
        pytest.param(
            (
                AffineCoordOperation(
                    coord_name="y",
                    scale=2.0,
                    offset=0.5,
                    offset_coord="y",
                ),
            ),
            xr.DataArray(
                np.arange(6, dtype=float).reshape((2, 3)),
                dims=("x", "y"),
                coords={"x": [0.0, 1.0], "y": [10.0, 20.0, 30.0]},
            ),
            id="self-referential-offset-coordinate",
        ),
    ],
)
def test_manager_affine_coord_edit_seed_rejects_unsafe_current_data(
    operations: tuple[ToolProvenanceOperation, ...],
    current_data: xr.DataArray,
) -> None:
    from erlab._provenance._metadata import editor_coordinates

    seed = editor_coordinates(operations, lambda: current_data)
    assert seed is None


@pytest.mark.parametrize(
    ("operations", "current_data"),
    [
        pytest.param(
            (
                AffineCoordOperation(
                    coord_name="y",
                    scale=2.0,
                    offset=0.5,
                ),
                TransposeOperation(dims=("y", "x")),
            ),
            xr.DataArray(
                np.arange(6, dtype=float).reshape((2, 3)),
                dims=("x", "y"),
                coords={"x": [0.0, 1.0], "y": [20.5, 40.5, 60.5]},
            ).transpose("y", "x"),
            id="nonterminal",
        ),
        pytest.param(
            (
                AffineCoordOperation(
                    coord_name="y",
                    scale=0.0,
                    offset=0.5,
                ),
            ),
            xr.DataArray(
                np.arange(6, dtype=float).reshape((2, 3)),
                dims=("x", "y"),
                coords={"x": [0.0, 1.0], "y": [0.5, 0.5, 0.5]},
            ),
            id="zero-scale",
        ),
    ],
)
def test_manager_affine_coord_edit_falls_back_to_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    operations: tuple[ToolProvenanceOperation, ...],
    current_data: xr.DataArray,
) -> None:
    replay_data = xr.DataArray(
        np.arange(6, dtype=float).reshape((2, 3)),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0], "y": [10.0, 20.0, 30.0]},
    )
    spec = _manager_replay_file_spec(tmp_path / "source.h5", *operations)
    node = _fake_edit_node(spec)
    node.current_source_data = lambda: current_data
    controller = _fake_edit_controller(node)
    replayed: list[ToolProvenanceSpec] = []

    def replay_candidate_result(
        _node: typing.Any,
        _scope: typing.Literal["display", "source"],
        candidate: ToolProvenanceSpec,
        **_kwargs: typing.Any,
    ) -> ReplayResult:
        replayed.append(candidate)
        return ReplayResult(replay_data, candidate)

    monkeypatch.setattr(controller, "_replay_candidate_result", replay_candidate_result)
    monkeypatch.setattr(
        imagetool_dialogs.AssignCoordsDialog,
        "exec",
        lambda _dialog: int(QtWidgets.QDialog.DialogCode.Rejected),
    )

    row = spec.display_rows()[1]
    assert row.edit_ref is not None
    dialog_match = provenance_editors._dialog_match_for_operation_ref(
        spec,
        row.edit_ref,
    )
    assert dialog_match is not None

    assert (
        controller._edited_native_operations(
            node,
            row,
            spec,
            dialog_match,
        )
        is None
    )
    assert len(replayed) == 1


@pytest.mark.parametrize(
    "case",
    ["nonterminal", "nested", "current-source-unavailable", "leading-edge-missing-dim"],
)
def test_manager_terminal_current_data_edit_falls_back_to_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    case: str,
) -> None:
    replay_data = _native_current_seed_data()
    operation: ToolProvenanceOperation
    if case == "nonterminal":
        operation = NormalizeOperation(dims=("x",), mode="minmax")
        operations: tuple[ToolProvenanceOperation, ...] = (
            operation,
            TransposeOperation(dims=("eV", "x")),
        )
        current_data = operation.apply(replay_data).transpose(
            "eV",
            "x",
        )
        dialog_cls = imagetool_dialogs.NormalizeDialog
    elif case in ("nested", "current-source-unavailable"):
        operation = NormalizeOperation(dims=("x",), mode="minmax")
        operations = (operation,)
        current_data = replay_data + 10 if case == "nested" else None
        dialog_cls = imagetool_dialogs.NormalizeDialog
    else:
        operation = LeadingEdgeOperation(
            dim="eV",
            fraction=0.25,
            direction="negative",
        )
        operations = (operation,)
        current_data = operation.apply(replay_data)
        dialog_cls = imagetool_dialogs.LeadingEdgeDialog

    spec = _manager_replay_file_spec(tmp_path / "source.h5", *operations)
    node = _fake_edit_node(spec)
    if current_data is None:
        node.current_source_data = lambda: (_ for _ in ()).throw(
            RuntimeError("missing current data")
        )
    else:
        node.current_source_data = lambda: current_data
    controller = _fake_edit_controller(node)
    replayed: list[ToolProvenanceSpec] = []

    def replay_candidate_result(
        _node: typing.Any,
        _scope: typing.Literal["display", "source"],
        candidate: ToolProvenanceSpec,
        **_kwargs: typing.Any,
    ) -> ReplayResult:
        replayed.append(candidate)
        return ReplayResult(replay_data, candidate)

    monkeypatch.setattr(controller, "_replay_candidate_result", replay_candidate_result)
    monkeypatch.setattr(
        dialog_cls,
        "exec",
        lambda _dialog: int(QtWidgets.QDialog.DialogCode.Rejected),
    )

    row = spec.display_rows()[1]
    if case == "nested":
        row = dataclasses.replace(row, script_input_path=(0,))
    assert row.edit_ref is not None
    dialog_match = provenance_editors._dialog_match_for_operation_ref(
        spec,
        row.edit_ref,
    )
    assert dialog_match is not None

    assert (
        controller._edited_native_operations(
            node,
            row,
            spec,
            dialog_match,
        )
        is None
    )
    assert len(replayed) == 1


def test_manager_provenance_edit_controller_native_dialog_error_branches() -> None:
    controller = _fake_edit_controller()
    operation = NormalizeOperation(dims=("x",), mode="area")
    spec = full_data(QSelAggregationOperation(dims=("x",), func="mean"))
    row = _ProvenanceDisplayRow(
        DerivationEntry("Aggregate", None),
    )

    with pytest.raises(RuntimeError, match="Active display filter"):
        controller._edit_active_filter(
            typing.cast("typing.Any", _fake_edit_node(full_data())),
            operation,
            imagetool_dialogs.AggregateDialog,
        )
    with pytest.raises(ValueError, match="No provenance operations"):
        controller._edited_native_operations(
            typing.cast("typing.Any", _fake_edit_node(spec)),
            row,
            spec,
            provenance_editors._OperationDialogMatch(
                imagetool_dialogs.AggregateDialog,
                0,
                0,
            ),
        )


def test_manager_provenance_native_operation_editor_cancel_and_replay_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _fake_edit_controller()
    data = xr.DataArray(np.arange(4.0), dims=("x",))
    operation = IselOperation(kwargs={"x": 0})
    spec = full_data(operation)
    row = _ProvenanceDisplayRow(
        DerivationEntry("isel", None),
        edit_ref=_ProvenanceStepRef("operation", operation_index=0),
    )
    dialog_match = provenance_editors._OperationDialogMatch(
        SelectionDialog,
        0,
        1,
    )
    replayed_specs: list[ToolProvenanceSpec] = []

    def _replay_candidate_result(
        _node: typing.Any,
        _scope: typing.Literal["display", "source"],
        candidate: ToolProvenanceSpec,
        **_kwargs: typing.Any,
    ) -> ReplayResult:
        replayed_specs.append(candidate)
        return ReplayResult(data, candidate)

    monkeypatch.setattr(
        controller,
        "_replay_candidate_result",
        _replay_candidate_result,
    )
    monkeypatch.setattr(
        QtWidgets.QDialog,
        "exec",
        lambda _dialog: int(QtWidgets.QDialog.DialogCode.Rejected),
    )

    assert (
        controller._edited_native_operations(
            typing.cast("typing.Any", _fake_edit_node(spec)),
            row,
            spec,
            dialog_match,
        )
        is None
    )
    assert replayed_specs == [full_data()]

    def _raise_replay_cancelled(
        *_args: object,
        **_kwargs: object,
    ) -> tuple[xr.DataArray, ToolProvenanceSpec]:
        raise manager_widgets._TrustedProvenanceReplayCancelled

    monkeypatch.setattr(
        controller,
        "_replay_candidate_result",
        _raise_replay_cancelled,
    )
    with pytest.raises(manager_widgets._TrustedProvenanceReplayCancelled):
        controller._edited_native_operations(
            typing.cast("typing.Any", _fake_edit_node(spec)),
            row,
            spec,
            dialog_match,
        )

    monkeypatch.setattr(
        controller,
        "_replay_candidate_result",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("replay failed")),
    )
    with pytest.raises(provenance_edit_controller._ProvenanceReplayFailure) as exc:
        controller._edited_native_operations(
            typing.cast("typing.Any", _fake_edit_node(spec)),
            row,
            spec,
            dialog_match,
        )
    assert "opening the provenance editor" in str(exc.value)


def test_manager_provenance_restore_native_edit_dialog_rejects_bad_dialogs(
    qtbot,
) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",))
    tool = erlab.interactive.imagetool.ImageTool(data)
    qtbot.addWidget(tool)
    filter_dialog = imagetool_dialogs.NormalizeDialog(tool.slicer_area)
    base_dialog = imagetool_dialogs._DataManipulationDialog(tool.slicer_area)
    filter_operation = NormalizeOperation(dims=("x",), mode="area")

    provenance_edit_controller._ProvenanceEditController._restore_native_edit_dialog(
        filter_dialog,
        (filter_operation,),
        None,
    )

    assert filter_dialog.provenance_edit_operations() == [filter_operation]

    with pytest.raises(ValueError, match="one operation"):
        provenance_edit_controller._ProvenanceEditController._restore_native_edit_dialog(
            filter_dialog,
            (
                NormalizeOperation(dims=("x",), mode="area"),
                NormalizeOperation(dims=("x",), mode="min"),
            ),
            None,
        )
    with pytest.raises(TypeError, match="transform or filter"):
        provenance_edit_controller._ProvenanceEditController._restore_native_edit_dialog(
            base_dialog,
            (IselOperation(kwargs={"x": 0}),),
            None,
        )


@pytest.mark.parametrize(
    "operation",
    [
        QSelOperation(kwargs={"x": slice(0.0, 2.0)}),
        SelOperation(kwargs={"y": slice(1.0, 3.0)}),
        IselOperation(kwargs={"y": slice(1, 3)}),
    ],
)
def test_manager_provenance_slice_selection_rows_remain_editable(
    manager_context,
    operation: ToolProvenanceOperation,
) -> None:
    scan = xr.DataArray(
        np.arange(20.0).reshape(4, 5), coords={"x": np.arange(4), "y": np.arange(5)}
    )
    spec = selection(operation)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        uid = manager.add_imagetool_child(
            itool(spec.apply(scan), manager=False, execute=False),
            0,
            source_spec=spec,
            show=False,
        )
        node = manager._child_node(uid)
        manager._set_metadata_node(node)
        row = next(
            row
            for row in node.derivation_display_rows
            if row.scope == "source" and row.edit_ref is not None
        )
        available, reason = manager._provenance_edit_controller.can_edit_row(row)
        assert available, reason


def test_manager_provenance_validation_rejects_highdim_reorder_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
    )
    expand = ScriptCodeOperation(
        label="Expand dimensions",
        code="derived = derived.expand_dims(a=2, b=2, c=2)",
    )
    reduce = ScriptCodeOperation(
        label="Reduce added dimensions",
        code=(
            "derived = derived.mean([dim for dim in ('a', 'b', 'c') "
            "if dim in derived.dims])"
        ),
    )
    original = script(
        expand,
        reduce,
        start_label="Start from source",
        seed_code="derived = data",
        active_name="derived",
    )
    reordered = original.model_copy(update={"steps": tuple(reversed(original.steps))})
    node = _fake_edit_node(original)
    node.replay_source_data = source
    controller = _fake_edit_controller(node)
    applied_edits: list[typing.Any] = []
    monkeypatch.setattr(
        controller,
        "_publish_history",
        lambda _changes, edits, *_: applied_edits.extend(edits),
    )

    with pytest.raises(provenance_edit_controller._ProvenanceReplayFailure) as failure:
        controller._validate_and_replace(
            typing.cast("typing.Any", node),
            "display",
            reordered,
            where="validating the reordered provenance",
        )
    assert isinstance(failure.value.cause, ValueError)
    assert applied_edits == []


def test_code_free_edit_does_not_read_parent_for_approval() -> None:
    node = _fake_edit_node(
        full_data(), image_source_uid="hidden", source_display_spec=full_data()
    )
    controller = _fake_edit_controller(node)
    candidate = selection(IselOperation(kwargs={"x": 1}))
    assert controller._provenance_local_edit_entries(node, "source", candidate) == (
        (),
        (),
    )


def test_edit_rejects_replay_without_a_source() -> None:
    node = _fake_edit_node(full_data())
    controller = _fake_edit_controller(node)
    spec = selection(IselOperation(kwargs={"x": 1}))
    with pytest.raises(RuntimeError, match="Live provenance"):
        controller._replay_candidate_result(
            typing.cast("typing.Any", node),
            "display",
            spec,
        )
    unsupported = spec.model_copy(update={"kind": "bad"})
    with pytest.raises(RuntimeError, match="Unsupported provenance kind"):
        controller._replay_candidate_result(
            typing.cast("typing.Any", node),
            "display",
            unsupported,
        )


def test_selection_edit_keeps_the_filter_and_its_input_order(manager_context):
    active = NormalizeOperation(dims=("x",), mode="area")
    with manager_context() as manager:
        data = xr.DataArray(np.arange(6.0).reshape(2, 3) + 1, dims=("x", "y"))
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        graph = manager._operations.graph
        assert graph.active_filter_ref(node.uid, full_data(active)) is None
        node.slicer_area.apply_filter_operation(active)
        node.slicer_area.transpose_main_image()
        spec = node.displayed_provenance_spec
        assert spec is not None
        ref = graph.active_filter_ref(node.uid, spec)
        assert ref is not None
        view = DisplayFilter(operation=active, input_dims=data.dims)
        assert spec._operation_for_ref(ref) == view
        base, applied = graph._split_active_filter(node.uid, spec)
        assert applied == view
        assert view not in base.operations
        assert not base.operations or base.operations[-1] != spec.operations[-1]


def test_tool_provenance_spec_row_reference_helpers_cover_edge_branches() -> None:
    isel = IselOperation(kwargs={"x": 0})
    sel = SelOperation(kwargs={"y": 1.0})
    spec = selection(isel, sel)
    start_ref = _ProvenanceStepRef("start")
    first_ref = _ProvenanceStepRef("operation", operation_index=0)
    missing_ref = _ProvenanceStepRef("operation", operation_index=20)
    script_input_ref = _ProvenanceStepRef(
        "script_input",
        script_input_index=0,
    )

    assert spec._operation_for_ref(start_ref) is None
    assert spec._operation_for_ref(first_ref) == isel
    assert spec._operation_for_ref(missing_ref) is None
    with pytest.raises(ValueError, match="Expected an operation"):
        spec._replace_operation_ref(start_ref, ())
    assert spec._replace_operation_ref(first_ref, (sel,)).operations == (sel, sel)
    assert spec._prefix_through_ref(start_ref).operations == ()
    with pytest.raises(ValueError, match="cannot be replayed"):
        spec._prefix_through_ref(script_input_ref)
    assert spec._prefix_before_ref(start_ref).operations == ()
    assert spec._prefix_before_ref(first_ref).operations == ()

    file_spec = _manager_provenance_file_spec(
        pathlib.Path("scan.h5")
    ).append_replay_stage(full_data(isel, sel))
    stage_ref = _ProvenanceStepRef(
        "operation",
        operation_index=1,
    )
    assert file_spec._operation_for_ref(stage_ref) == sel
    assert file_spec._prefix_through_ref(_ProvenanceStepRef("file_load")).steps == ()
    assert file_spec._prefix_before_ref(stage_ref).operations == (isel,)


def _analysis_tool_provenance_cases() -> tuple[
    tuple[
        str,
        type,
        tuple[ToolProvenanceOperation, ...],
        str,
    ],
    ...,
]:
    kspace_operations = stamp_operation_group(
        (
            KspaceConfigurationOperation(configuration=2),
            KspaceSetNormalOperation(alpha=1.0, beta=2.0, delta=3.0),
            KspaceConvertOperation(bounds=None, resolution=None),
        ),
        kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
    )
    model_fit = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={
            "c0": _ModelFitParameterSpec(value=0.0),
            "c1": _ModelFitParameterSpec(value=1.0),
        },
        method="leastsq",
        parameter="c1",
        output="value",
    )
    remove_mesh = RemoveMeshOperation(
        first_order_peaks=((5, 5), (5, 7), (5, 3)),
        order=1,
        n_pad=0,
        roi_hw=2,
        output="corrected",
    )
    return (
        (
            DerivativeTool.tool_name,
            DerivativeTool,
            (
                UniformInterpolationOperation(sizes={"x": 5}),
                GaussianFilterOperation(sigma={"x": 1.0}),
                ImageDerivativeOperation(
                    method="diffn",
                    kwargs={"coord": "x", "order": 2},
                ),
                TransposeOperation(),
            ),
            "result",
        ),
        (
            KspaceTool.tool_name,
            KspaceTool,
            kspace_operations,
            "converted",
        ),
        (
            GoldTool.tool_name,
            GoldTool,
            (
                ScriptCodeOperation(
                    label="Fit and correct current data",
                    code="corrected = derived",
                ),
            ),
            "corrected",
        ),
        (
            ResolutionTool.tool_name,
            ResolutionTool,
            (
                ScriptCodeOperation(
                    label="Fit the current averaged edge distribution",
                    code="result = derived",
                ),
            ),
            "result",
        ),
        (
            Fit1DTool.tool_name,
            Fit1DTool,
            (
                ScriptCodeOperation(
                    label="Fit current data with the current model",
                    code="result = derived",
                ),
            ),
            "result",
        ),
        (
            Fit2DTool.tool_name,
            Fit2DTool,
            (
                IselOperation(kwargs={"y": slice(0, 3)}),
                model_fit,
            ),
            "parameter_values",
        ),
        (
            f"{Fit2DTool.tool_name}-stderr",
            Fit2DTool,
            (
                IselOperation(kwargs={"y": slice(0, 3)}),
                model_fit.model_copy(update={"output": "stderr"}),
            ),
            "parameter_stderr",
        ),
        (
            f"{MeshTool.tool_name}-corrected",
            MeshTool,
            (remove_mesh,),
            "corrected",
        ),
        (
            f"{MeshTool.tool_name}-mesh",
            MeshTool,
            (remove_mesh.model_copy(update={"output": "mesh"}),),
            "mesh",
        ),
    )


@pytest.mark.parametrize("file_backed", [False, True], ids=["memory", "file"])
@pytest.mark.parametrize(
    ("case_name", "tool_cls", "operations", "active_name"),
    _analysis_tool_provenance_cases(),
    ids=[case[0] for case in _analysis_tool_provenance_cases()],
)
def test_analysis_tool_provenance_prefixes_are_editable_and_replayable(
    case_name: str,
    tool_cls: type,
    operations: tuple[ToolProvenanceOperation, ...],
    active_name: str,
    file_backed: bool,
) -> None:
    assert tool_cls.COPY_PROVENANCE is not None
    file_spec = _manager_provenance_file_spec(pathlib.Path("scan.h5"))
    seed_code = (
        typing.cast("str", file_spec.seed_code) if file_backed else "derived = data"
    )
    file_load_source = file_spec.file_load_source if file_backed else None
    if file_load_source is not None:
        file_load_source = file_load_source.model_copy(
            update={"load_code": seed_code.replace("derived =", "data =", 1)}
        )
    spec = script(
        *operations,
        start_label=f"Start from current {case_name} input data",
        seed_code=seed_code,
        active_name=active_name,
        file_load_source=file_load_source,
    )
    node = _fake_edit_node(spec)
    if not file_backed:
        node.replay_source_data = xr.DataArray(
            np.arange(5.0),
            dims=("x",),
        )
    controller = _fake_edit_controller(node)

    rows = list(spec.display_rows())
    for row in rows:
        rows.extend(row.children)

    for row in rows:
        if row.replay_ref is not None:
            prefix = spec._prefix_through_ref(row.replay_ref)
            assert controller._program_problem(node, prefix) is None, (
                f"{case_name} row {row.replay_ref!r} has a non-replayable prefix"
            )
        if row.edit_ref is None:
            continue
        if row.edit_ref.kind == "file_load":
            should_be_editable = True
        else:
            operation = spec._operation_for_ref(row.edit_ref)
            should_be_editable = (
                isinstance(operation, ScriptCodeOperation)
                and operation.copyable
                and operation.code is not None
            ) or provenance_editors._dialog_match_for_operation_ref(
                spec,
                row.edit_ref,
            ) is not None
        if should_be_editable:
            assert controller.can_edit_row(row) == (True, "")
        if row.replay_ref is None or row.replay_ref.kind != "operation":
            continue
        action_block = controller._operation_action_block(
            spec,
            row.replay_ref,
            action="delete",
        )
        assert action_block is not None
        block_ref, _dialog_cls = action_block
        deletion_candidate = spec._replace_operation_range_ref(
            row.replay_ref,
            block_ref.start,
            block_ref.stop,
            (),
        )
        should_be_deletable = (
            controller._program_problem(node, deletion_candidate) is None
        )
        assert controller.can_delete_row(row)[0] is should_be_deletable


@pytest.mark.parametrize("mode", ["native", "script", "mixed"])
@pytest.mark.parametrize("failure", ["install", "manifest", "observer"])
def test_history_batch_commits_windows_and_revisions_together(
    manager_context, monkeypatch, mode, failure
):
    from erlab._provenance import HistoryChange
    from erlab._provenance._operations import ArithmeticOperation
    from erlab.interactive._code_trust._api import untrusted_document_trust
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    scan = _provenance_paste_test_data("scan").isel(z=0, drop=True)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        graph = manager._operations.graph
        editor = manager._provenance_edit_controller
        store = manager._provenance_revisions
        workspace = manager._workspace_controller
        manager._operations.observe(manager._node_for_target(0))
        source = manager._lineage_controller._script_input_for_node(
            manager._node_for_target(0), name="scan"
        )
        nodes = []
        changes = []
        candidates = []
        for index in (1, 2):
            if mode == "native" or (mode == "mixed" and index == 1):
                tools.itool(tools[0] + 1, manager=True, execute=False)
                node = manager._node_for_target(index)
                changes.append(
                    HistoryChange(
                        node.uid,
                        graph.current_revision(node.uid),
                        "edit",
                        ArithmeticOperation.from_scalar("+", 5),
                    )
                )
            else:
                manager.add_imagetool(
                    itool(scan + 1, manager=False, execute=False), show=False
                )
                node = manager._node_for_target(index)
                # Only the last checkpoint has already supplied another calculation.
                if index == 2:
                    manager._operations.observe(node)
                candidate = script(
                    ScriptCodeOperation(label="Offset", code="derived = scan + 5"),
                    start_label="Use scan",
                    active_name="derived",
                    primary_input="scan",
                    script_inputs=(source,),
                )
                candidates.append(
                    provenance_edit_controller._ProvenanceCandidate(
                        node, "display", candidate
                    )
                )
            nodes.append(node)
        child = manager._child_node(
            manager.add_imagetool_child(
                itool(scan + 1, manager=False, execute=False),
                nodes[-1].index,
                source_spec=full_data(),
                show=False,
            )
        )
        workspace._set_workspace_code_trust(untrusted_document_trust())
        trust = manager._workspace_state.code_trust
        workspace._mark_workspace_clean()
        before = store.revision_ids
        version = graph.workspace_version
        entries = graph.entry_ids
        original = [(node.current_revision_id, node.snapshot_token) for node in nodes]

        dirty_at_first_signal = []
        for node in nodes:
            node.slicer_area.sigDataChanged.connect(
                lambda: dirty_at_first_signal.append(
                    set(manager._workspace_state.dirty_data)
                )
            )

        def apply():
            editor._apply_candidates(candidates, where="Edit", native_changes=changes)

        def fail(*args, **kwargs):
            raise RuntimeError("injected failure")

        with monkeypatch.context() as patch:
            if failure == "observer":
                patch.setattr(manager, "_flush_deferred_workspace_ui_refreshes", fail)
                apply()
            else:
                if failure == "manifest":
                    patch.setattr(workspace, "_commit_provenance_change", fail)
                else:
                    patch.setattr(nodes[-1], "set_displayed_provenance", fail)
                with pytest.raises(RuntimeError, match="injected failure"):
                    apply()
                assert not dirty_at_first_signal
                assert manager._workspace_state.code_trust == trust
                assert not manager.is_workspace_modified
                assert graph.workspace_version == version
                assert graph.entry_ids == entries
                assert child.source_state == "fresh"
                assert store.revision_ids == before
                for node, (key, token) in zip(nodes, original, strict=True):
                    assert node.snapshot_token == token
                    assert node.current_revision_id == key
                    if node.uid in entries:
                        assert graph.current_revision(node.uid) == key
                    xr.testing.assert_equal(node.current_public_data(), scan + 1)
        if failure != "observer":
            apply()
        assert len(dirty_at_first_signal) == len(nodes)
        assert {node.uid for node in nodes} <= dirty_at_first_signal[0]
        assert {node.uid for node in nodes} <= manager._workspace_state.dirty_data
        assert child.source_state == "stale"
        assert manager._workspace_state.code_trust.manifest_identity == (
            current_workspace_code_trust_manifest(manager).canonical_bytes()
        )
        for node, (key, _token) in zip(nodes, original, strict=True):
            accepted = graph.current_revision(node.uid)
            assert accepted != key
            assert node.current_revision_id == accepted
            xr.testing.assert_equal(graph.data(accepted), scan + 5)
            xr.testing.assert_equal(node.current_public_data(), scan + 5)
