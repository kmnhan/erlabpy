"""Every named ImageTool result must work from its recorded calculation."""

import contextlib
import dataclasses
import json
import shutil
import threading

import h5py
import numpy as np
import pytest
import xarray as xr

import erlab
from erlab._provenance import Follow
from erlab._provenance._model import ScriptInput, parse_tool_provenance_spec, selection
from erlab._provenance._operations import (
    BoxcarFilterOperation,
    ConcatOperation,
    ExtensionRoutineOperation,
    IselOperation,
    NormalizeOperation,
    ReductionOperation,
    RenameOperation,
)
from erlab.interactive import _persistence_constants, _saved_tools
from erlab.interactive._dntool import DenoiseTool
from erlab.interactive._fit1d import Fit1DTool
from erlab.interactive._fit2d import Fit2DTool
from erlab.interactive._mesh import MeshTool
from erlab.interactive.derivative import DerivativeTool
from erlab.interactive.fermiedge import GoldTool, ResolutionTool
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager._workspace import _format as workspace_format
from erlab.interactive.imagetool.manager._workspace._store import WorkspaceStore
from erlab.interactive.kspace import KspaceTool, KspaceToolGUI
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    adopt_workspace_path,
)
from tests.interactive.imagetool.manager.workspace._support import (
    _current_workspace_payload_path,
    _request_workspace_save_and_wait,
    _request_workspace_save_as_and_wait,
    _wait_for_workspace_cleanup,
    add_source_childtool,
)

_OUTPUTS = {
    DerivativeTool: (DerivativeTool.Output.RESULT,),
    DenoiseTool: (DenoiseTool.Output.RESULT,),
    MeshTool: (MeshTool.Output.CORRECTED, MeshTool.Output.MESH),
    KspaceTool: (KspaceTool.Output.CONVERTED,),
    GoldTool: (GoldTool.Output.CORRECTED, GoldTool.Output.EDGE),
    Fit2DTool: (
        Fit2DTool.Output.PARAMETER_VALUES,
        Fit2DTool.Output.PARAMETER_STDERR,
        Fit2DTool.Output.PARAMETER_VALUES_FOR_WEIGHTED_FIT,
    ),
}


def test_all_builtin_calculations_have_a_workflow():
    declared = set()
    registered = set()
    for key in _saved_tools._BUILTIN_TOOL_MODULES:
        cls = _saved_tools.resolve_saved_tool_class(key)
        declared.update((cls, output) for output in cls._image_output_definitions())
        if key != _saved_tools.FIGURE_COMPOSER_TOOL_ID and cls is not KspaceToolGUI:
            registered.add(cls)
    assert registered == {*_OUTPUTS, Fit1DTool, ResolutionTool}
    base = erlab.interactive.utils.ToolWindow
    for cls in registered:
        assert cls.update_inputs is base.update_inputs
        assert cls._launch_output_imagetool is base._launch_output_imagetool
        assert cls._initial_calculation is not base._initial_calculation
        assert cls._uses_graph()
    assert declared == {
        (cls, output) for cls, outputs in _OUTPUTS.items() for output in outputs
    }


def _fit_reference(tool, qtbot):
    tool.params_poly.widgets["Degree"].setValue(2)
    tool.params_edge.widgets["# CPU"].setValue(1)
    tool.params_poly.widgets["Shift coords"].setChecked(False)
    tool.params_roi.modify_roi(x0=-13.5, x1=13.5, y0=-0.204, y1=0.276)
    tool.perform_edge_fit()
    qtbot.wait_until(lambda: tool.result is not None, timeout=20000)


def _delayed_scan(scan, *, reads=None):
    """Read the instrument buffer at execution time, like a deferred loader."""
    import dask.array as da
    from dask import delayed

    @delayed
    def read():
        if reads is not None:
            reads.append(True)
        return scan.values.copy()

    return scan.copy(data=da.from_delayed(read(), shape=scan.shape, dtype=scan.dtype))


def _output_tool(cls, anglemap, gold, *, deferred=False):
    if cls is KspaceTool:
        data = anglemap.isel(alpha=slice(6), beta=slice(7), eV=slice(3))
    elif cls is GoldTool:
        data = gold
    elif cls is Fit2DTool:
        x = np.linspace(-1, 1, 21)
        data = xr.DataArray(
            [1 + x + 0.01 * x**2, 2 - x + 0.01 * x**2, x**2 + x],
            coords={"y": [1, 2, 3], "x": x},
        )
    elif cls is MeshTool:
        x = np.arange(32)
        envelope = np.exp(-((x[:, None] - 16) ** 2 + (x - 16) ** 2) / 200)
        data = xr.DataArray(
            envelope * (1 + 0.1 * np.cos(2 * np.pi * x / 8)),
            coords={"alpha": x, "eV": x},
        )
    else:
        data = xr.DataArray(
            np.arange(1.0, 31.0).reshape(5, 6) ** 2,
            coords={"beta": np.arange(5.0), "eV": np.arange(6.0)},
        )
    data = data.rename("scan").copy(deep=True)
    operand = _delayed_scan(data) if deferred else data
    if cls is Fit2DTool:
        tool = erlab.interactive.ftool(
            operand,
            model=erlab.analysis.fit.models.PolynomialModel(degree=1),
            execute=False,
        )
    else:
        tool = cls(operand, data_name="scan")
    return tool, data


def _start_denoising(tool, monkeypatch):
    from erlab.analysis.image.ml import _denoise

    monkeypatch.setattr(_denoise, "_load_session", lambda *a, **kw: (None, None))

    def predict(_, image, tta, **kwargs):
        assert image.shape == (8, 10)
        assert not tta
        return 2 * image

    monkeypatch.setattr(_denoise, "_predict", predict)
    tool.tta_check.setChecked(False)
    tool.energy_spin.setValue(8)
    tool.angle_spin.setValue(10)
    tool.denoise()


def _calculate(tool, qtbot, monkeypatch):
    cls = type(tool)
    if cls is Fit2DTool:
        # These tests need three successful fits, including on deferred inputs.
        tool.timeout_spin.setValue(10)
        for i in range(3):
            tool._set_current_index(i)
            assert tool._run_fit()
            qtbot.wait_until(lambda: not tool._fit_running(), timeout=15000)
            assert tool._result_ds_full[i].modelfit_results.item().success
    elif cls is GoldTool:
        _fit_reference(tool, qtbot)
    elif cls is DenoiseTool:
        _start_denoising(tool, monkeypatch)
        qtbot.wait_until(tool.open_btn.isEnabled)
        # Unapplied controls must not change the accepted run or its code.
        tool.angle_spin.setValue(12)
    elif cls is MeshTool:
        tool.order_spin.setValue(1)
        tool.n_pad_spin.setValue(0)
        tool.roi_hw_spin.setValue(8)
        tool.p0_spin0.setValue(16)
        tool.p0_spin1.setValue(20)
        tool.p1_spin0.setValue(16)
        tool.p1_spin1.setValue(12)
        tool.method_combo.setCurrentText("constant")
        tool.update()


@pytest.fixture(autouse=True)
def _fail_unexpected_dialog(monkeypatch):
    def unexpected_dialog(_parent, title, message, *args, **kwargs):
        pytest.fail(f"{title}: {message}")

    # An unexpected modal dialog would hide the exception until CI times out.
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog, "critical", unexpected_dialog
    )


@pytest.fixture(params=list(_OUTPUTS), ids=lambda cls: cls.__name__)
def calculation(request, qtbot, manager_context, monkeypatch, anglemap, gold):
    cls = request.param
    if cls in (GoldTool, Fit2DTool):
        request.getfixturevalue("_collect_qt_cycles_before_refit")
    with manager_context() as manager:
        tool, data = _output_tool(cls, anglemap, gold)
        source = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        assert not tool._is_in_manager()
        editor = add_source_childtool(manager, tool, source, show=False)
        _calculate(tool, qtbot, monkeypatch)
        outputs = _OUTPUTS[cls]
        if cls is Fit2DTool:
            outputs = tuple(tool._parameter_output_id(key, "c1") for key in outputs)
        results = {}
        for key in outputs:
            expected = tool.output_imagetool_data(key)
            window = tool._launch_output_imagetool(output_id=key)
            uid = manager._node_uid_from_window(window)
            assert uid is not None
            assert manager._operations.graph.has_recipe(uid)
            results[uid] = expected.copy(deep=True)
        assert len(results) == len(outputs)
        yield manager, editor, results


def _copy_output(manager, monkeypatch, uid):
    inputs = {}

    def checkpoint(key, _reserved):
        name = f"scan_{len(inputs)}"
        inputs[name] = manager._operations.graph.data(key)
        return name

    copied = []
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
    monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
    manager._set_metadata_node(manager._node_for_target(uid))
    manager._metadata_copy_full_action.trigger()
    return copied.pop(), inputs


def _check_export(manager, monkeypatch, uid, expected):
    replay = _exec_generated_code(*_copy_output(manager, monkeypatch, uid))
    xr.testing.assert_allclose(replay[manager._operations.output_name(uid)], expected)


@pytest.fixture
def script_requests(monkeypatch):
    """Observe attempts to recover an editor's inputs using the standalone API."""
    from erlab._provenance import _document

    requests = []
    describe = _document.tool_input_descriptions

    def record(operands):
        inputs, primary = describe(operands)
        requests.append(tuple(item.name for item in inputs))
        return inputs, primary

    monkeypatch.setattr(_document, "tool_input_descriptions", record)
    return requests


@pytest.mark.parametrize(
    "calculation", [DerivativeTool, Fit2DTool, GoldTool], indirect=True
)
@pytest.mark.parametrize("dirty", [False, True])
def test_failed_workspace_replacement_retains_calculation(
    calculation, dirty, tmp_path, monkeypatch, script_requests
):
    manager, editor, results = calculation
    previous = manager._operations.graph
    accepted = previous.entry(editor)
    report = previous.tool_report(editor)
    controller = manager._workspace_controller
    manager._node_for_target(editor).show()
    controller._drain_workspace_deferred_events()
    current = tmp_path / "current.itws"
    controller.saving._save_workspace_document(current)
    adopt_workspace_path(manager, current)
    controller._mark_workspace_clean()
    if dirty:
        controller._mark_node_state_dirty(editor)
    assert manager.is_workspace_modified == dirty

    broken = tmp_path / "broken.itws"
    with h5py.File(broken, "w") as h5:
        h5.attrs["imagetool_workspace_schema_version"] = 4
        h5.create_group("0")
    with pytest.raises(ValueError, match="No workspace windows"):
        controller.loading._load_workspace_file(
            broken, replace=True, associate=True, mark_dirty=False, select=False
        )

    assert manager._operations.graph is previous
    assert previous.entry(editor) == accepted
    restored = manager.get_childtool(editor)
    assert restored._input_owner.graph is previous
    assert not restored._script_inputs
    if report is not None:
        xr.testing.assert_identical(previous.tool_report(editor), report)
    for uid, expected in results.items():
        _check_export(manager, monkeypatch, uid, expected)
    assert manager.is_workspace_modified == dirty
    controller.saving._save_workspace_document(tmp_path / "restored.itws")
    assert not script_requests


@pytest.fixture
def native_only(monkeypatch):
    from erlab._provenance._settings import ExecutionSettings
    from erlab.extensions._routine import routine_processes

    def unexpected(*args, **kwargs):
        pytest.fail("A built-in tool requested an interpreter or its settings")

    monkeypatch.setattr(ExecutionSettings, "capture", unexpected)
    monkeypatch.setattr(routine_processes, "run", unexpected)


@pytest.mark.usefixtures("native_only")
@pytest.mark.parametrize("promote", [False, True])
@pytest.mark.parametrize("auto", [False, True])
def test_recorded_output_owns_calculation(
    calculation, promote, auto, monkeypatch, tmp_path
):
    manager, editor, results = calculation
    graph = manager._operations.graph
    for uid, expected in results.items():
        if promote:
            manager.promote_child_imagetool(uid)
        manager._node_for_target(uid)._set_source_auto_update(auto)
        xr.testing.assert_identical(graph.data(graph.current_revision(uid)), expected)
        others = {other: graph.entry(other) for other in results if other != uid}
        manager._operations.submit(
            RenameOperation(name="first"),
            {"data": Follow(uid, "source")},
            placement="replace",
            destination=uid,
            output_name="derived",
        )
        change = graph.operation_change(
            uid, graph.source_revision(uid), (RenameOperation(name="edited"),)
        )
        graph.change_history([change])
        results[uid] = expected.rename("edited")
        assert {other: graph.entry(other) for other in others} == others

    def state():
        current = manager._operations.graph
        return {
            uid: (
                current.entry(uid),
                tuple(current.input_bindings(uid)),
                current.is_stale(uid),
            )
            for uid in (editor, *results)
        }

    before = state()
    controller = manager._workspace_controller
    path = tmp_path / "recorded.itws"

    def unexpected(*args, **kwargs):
        pytest.fail(
            "A passive action asked the editor to publish or supply a calculation"
        )

    tool = manager.get_childtool(editor)
    cls = type(tool)
    # An editor restored from an older file might carry stale input metadata.
    # All named outputs must keep the operands accepted by the graph.
    original_inputs = tool.script_inputs
    assert original_inputs
    monkeypatch.setattr(tool, "_script_inputs", (ScriptInput(name="unrelated"),))
    monkeypatch.setattr(tool, "_primary_input", "unrelated")
    assert tool.script_inputs == original_inputs
    manager._node_for_target(editor).hide()
    accepted = graph.tool_result_revisions(editor)
    report = graph.tool_report(editor)
    for key in accepted.values():
        assert not manager._provenance_revisions.has_data(key)
        if report is not None:
            assert graph.revision(key).checkpointed
    refresh = graph.plan_update(editor, command="refresh")
    for method in (
        "current_provenance_spec",
        "_accepted_result_items",
        "_graph_output_operations",
        "_graph_output_step",
        "_graph_output_inputs",
        "output_imagetool_data",
        "output_imagetool_provenance",
    ):
        monkeypatch.setattr(cls, method, unexpected)
    assert not hasattr(cls, "_graph_preview")
    monkeypatch.setattr(type(graph), "update_tool_output", unexpected)

    # Display notifications and snapshot changes cannot submit a result.
    manager.get_childtool(editor).sigDataChanged.emit()
    owner = manager._child_node(editor)
    owner._advance_snapshot_token(defer_refresh=True)
    assert manager._operations.current_history(owner) == graph.current_revision(editor)
    assert owner.passive_displayed_provenance_spec is not None
    assert owner.persistence_provenance_spec is None
    manager._set_metadata_node(owner)
    assert state() == before
    with monkeypatch.context() as redraw:
        if cls is GoldTool:
            redraw.setattr(erlab.analysis.gold, "poly_from_edge", unexpected)
            redraw.setattr(erlab.analysis.gold, "spline_from_edge", unexpected)
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        # Opening the document must suffice to inspect and export all results.
        restored = manager._operations.graph
        assert manager._node_for_target(editor).tool_window is None
        assert state() == before
        assert restored.tracked_inputs(editor)
        assert restored.tool_result_revisions(editor) == accepted
        if report is not None:
            xr.testing.assert_identical(restored.tool_report(editor), report)
        assert restored.plan_update(editor, command="refresh") == refresh
        exported = {uid: _copy_output(manager, monkeypatch, uid) for uid in results}
        assert manager._node_for_target(editor).tool_window is None

        tool = manager.get_childtool(editor)
        # The editor belongs to this workspace even without a default Manager.
        redraw.setattr(erlab.interactive.imagetool.manager, "_manager_instance", None)
        assert tool._is_in_manager()
        monkeypatch.setattr(tool, "_prompt_existing_output_imagetool", lambda: "update")
        for uid in results:
            output_id = manager._node_for_target(uid).output_id
            with pytest.raises(ValueError, match="output_id"):
                tool._launch_output_imagetool(results[uid], output_id=output_id)
            reopened = tool._launch_output_imagetool(output_id=output_id)
            assert manager._node_uid_from_window(reopened) == uid
        manager._child_node(editor).show()
        tool.repaint()
        if isinstance(tool, Fit2DTool):
            tool.param_plot_combo.setCurrentText("c0")
            tool._update_param_plot()
        if isinstance(tool, GoldTool):
            tool.params_poly.widgets["Residuals"].click()
        if isinstance(tool, KspaceTool):
            tool.width_spin.setValue(tool.width_spin.maximum())
            tool.update()
        controller._drain_workspace_deferred_events()
        manager._flush_idle_work(force=True)
        manager.get_childtool(editor).hide()
        controller.saving._save_workspace_document(path)
    assert state() == before
    # Running the copied Python can intentionally repeat the reference fit.
    for uid, expected in results.items():
        replay = _exec_generated_code(*exported[uid])
        xr.testing.assert_allclose(
            replay[manager._operations.output_name(uid)], expected
        )
    if promote:
        manager._remove_childtool(editor, preflight=False)
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert editor not in manager._tool_graph.nodes
    restored = manager._operations.graph
    for uid, expected in results.items():
        if promote:
            _check_export(manager, monkeypatch, uid, expected)
        previous = restored.current_revision(uid)
        assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
        refreshed = restored.current_revision(uid)
        assert refreshed != previous
        xr.testing.assert_identical(restored.data(refreshed), expected)
        xr.testing.assert_identical(
            manager._node_for_target(uid).current_source_data(), expected
        )


@pytest.mark.parametrize(
    "calculation", [KspaceTool, GoldTool, DerivativeTool], indirect=True
)
def test_edit_is_visible_to_listeners_before_the_next_event(calculation):
    manager, editor, results = calculation
    uid = next(iter(results))
    tool = manager.get_childtool(editor)
    graph = manager._operations.graph
    observed = []

    def inspect():
        observed.append(graph.is_stale(uid))

    assert not graph.is_stale(uid)
    if isinstance(tool, GoldTool):
        tool.sigUpdated.connect(inspect)
        tool.params_poly.widgets["Shift coords"].click()
    elif isinstance(tool, KspaceTool):
        tool.sigProvenanceChanged.connect(inspect)
        tool._offset_spins["delta"].setValue(5.0)
    else:
        tool.sigProvenanceChanged.connect(inspect)
        tool.tab_widget.setCurrentIndex(1)

    assert observed
    assert all(observed)
    xr.testing.assert_allclose(
        graph.data(graph.refresh(uid)),
        tool.output_imagetool_data(manager._node_for_target(uid).output_id),
    )


@pytest.mark.parametrize("calculation", [DerivativeTool], indirect=True)
def test_late_notification_does_not_replace_a_calculation(calculation):
    manager, editor, _ = calculation
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    original = graph.current_revision(editor)
    tool.finalize_source_refresh()
    assert graph.current_revision(editor) == original
    assert not hasattr(tool, "_install_calculation")
    with pytest.raises(RuntimeError, match="managed"):
        tool._notify_data_changed()
    assert graph.pending_request(editor) is None
    assert graph.current_revision(editor) == original


@pytest.mark.parametrize("calculation", [Fit2DTool, GoldTool], indirect=True)
def test_manager_cannot_replace_report_after_submission(
    calculation, monkeypatch, qtbot
):
    manager, editor, _ = calculation
    graph = manager._operations.graph
    node = manager._node_for_target(editor)
    expected = graph.tool_report(editor)
    monkeypatch.setattr(
        node.tool_window,
        "_calculation_report",
        lambda: pytest.fail("Publication read the editor again after submission"),
    )
    previous = graph.current_revision(editor)
    # Suppressing window bookkeeping cannot silently drop the result.
    with node._suspend_snapshot_updates():
        graph.apply_tool(editor, *graph.tool_steps(editor))
        qtbot.wait_until(lambda: graph.pending_request(editor) is None, timeout=20000)
    assert graph.current_revision(editor) != previous
    xr.testing.assert_identical(graph.tool_report(editor), expected)


@pytest.mark.parametrize("calculation", [DerivativeTool], indirect=True)
def test_publication_rejects_a_result_that_needs_an_unrequested_operand(calculation):
    manager, editor, _ = calculation
    graph = manager._operations.graph
    prior = graph.current_revision(editor)
    with pytest.raises(ValueError, match="operand"):
        graph.apply_tool(editor, ConcatOperation(dim="run", input_count=2))
    assert graph.current_revision(editor) == prior


@pytest.mark.parametrize(
    "calculation",
    [Fit2DTool, GoldTool, MeshTool, DenoiseTool, DerivativeTool],
    indirect=True,
)
def test_editor_keeps_last_result_on_rejected_publication(
    calculation, monkeypatch, qtbot
):
    manager, editor, results = calculation
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    original = graph.entry(editor)
    report = graph.tool_report(editor)
    accepted = graph.tool_steps(editor)
    observed = []
    tool.sigDataChanged.connect(lambda: observed.append(graph.current_revision(editor)))
    rejected = []

    def reject(*args):
        rejected.append(graph.pending_request(editor))
        raise ValueError("Rejected result")

    monkeypatch.setattr(graph, "_stage_tool_result", reject)
    failures = []
    monkeypatch.setattr(graph, "_update_failed", failures.append)
    if isinstance(tool, (Fit2DTool, GoldTool, DenoiseTool)):
        graph.apply_tool(editor, *accepted)
        qtbot.wait_until(lambda: graph.pending_request(editor) is None, timeout=20000)
        assert len(failures) == 1
    else:
        with pytest.raises(ValueError, match="Rejected result"):
            graph.apply_tool(editor, *accepted)
    (request,) = rejected
    assert not graph.request_current(request)
    assert not observed
    assert graph.entry(editor) == original
    assert graph.tool_steps(editor) == accepted
    if report is not None:
        xr.testing.assert_identical(graph.tool_report(editor), report)
    for uid, expected in results.items():
        assert not graph.is_stale(uid)
        output = manager._node_for_target(uid).output_id
        xr.testing.assert_allclose(tool.output_imagetool_data(output), expected)


def test_reverting_filter_preserves_accepted_run(calculation, monkeypatch, tmp_path):
    manager, editor, results = calculation
    controller = manager._workspace_controller
    source = manager._node_for_target(0)
    source_uid = source.uid
    scan = source.current_public_data().copy(deep=True)
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    (item,) = tool.script_inputs
    assert item.revision_id is not None
    ids = (editor, *results)
    before = {uid: graph.current_revision(uid) for uid in ids}
    for uid in ids:
        manager._node_for_target(uid)._set_source_auto_update(False)

    def unexpected(*args, **kwargs):
        pytest.fail("Reverting the input should retain the completed calculation")

    monkeypatch.setattr(tool, "update_inputs", unexpected)
    source.slicer_area.apply_filter_operation(
        BoxcarFilterOperation(size={scan.dims[0]: 3}), emit_edited=True
    )
    controller._drain_workspace_deferred_events()
    assert all(graph.is_stale(uid) for uid in ids)
    source.slicer_area.undo()
    controller._drain_workspace_deferred_events()
    xr.testing.assert_identical(source.current_public_data(), scan)

    def check():
        current = manager._operations.graph
        assert current.followed_entries(editor) == {source_uid}
        assert (
            manager.get_childtool(editor).script_inputs[0].revision_id
            == item.revision_id
        )
        assert manager.dependency_status_for_uid(editor) == "current"
        for uid, revision in before.items():
            assert current.current_revision(uid) == revision
            assert not current.is_stale(uid)
            assert manager._node_for_target(uid).source_state == "fresh"
        for uid, expected in results.items():
            xr.testing.assert_identical(current.data(before[uid]), expected)

    check()
    path = tmp_path / "reverted.itws"
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    check()


@pytest.mark.parametrize("calculation", [KspaceTool], indirect=True)
def test_reverting_filter_preserves_an_independent_invalidation(calculation, tmp_path):
    manager, editor, results = calculation
    tool = manager.get_childtool(editor)
    tool.set_script_inputs(
        tool.script_inputs, primary_input=tool.primary_input, state="stale"
    )
    controller = manager._workspace_controller
    path = tmp_path / "invalidated.itws"
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    source = manager._node_for_target(0).slicer_area
    assert graph.is_stale(editor)
    source.apply_filter_operation(
        BoxcarFilterOperation(size={"alpha": 3}), emit_edited=True
    )
    source.undo()
    controller._drain_workspace_deferred_events()
    assert graph.is_stale(editor)
    assert all(graph.is_stale(uid) for uid in results)
    assert manager._operations.update(editor)
    assert not graph.is_stale(editor)


@pytest.mark.parametrize("calculation", [KspaceTool], indirect=True)
@pytest.mark.parametrize("state", ["fresh", "stale", "unavailable"])
def test_setting_input_state_while_a_filter_is_active(calculation, state):
    manager, editor, results = calculation
    controller = manager._workspace_controller
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    source = manager._node_for_target(0).slicer_area
    source.apply_filter_operation(
        BoxcarFilterOperation(size={"alpha": 3}), emit_edited=True
    )
    controller._drain_workspace_deferred_events()
    assert tool.source_state == "stale"

    tool.set_script_inputs(
        tool.script_inputs, primary_input=tool.primary_input, state=state
    )
    assert graph.is_stale(editor)
    assert tool.source_state == manager._node_for_target(editor).source_state

    source.undo()
    controller._drain_workspace_deferred_events()
    assert tool.source_state == state
    for uid in (editor, *results):
        assert graph.is_stale(uid) == (state != "fresh")


@pytest.mark.parametrize("calculation", [GoldTool, Fit2DTool], indirect=True)
def test_completed_refit_publishes_inputs_once(calculation, qtbot, monkeypatch):
    manager, editor, _ = calculation
    tool = manager.get_childtool(editor)
    tool._set_source_auto_update(False)
    tool.refit_on_source_update_check.setChecked(True)
    graph = manager._operations.graph
    source = manager._node_for_target(0)
    before = graph.current_revision(editor)
    published = []

    def inspect():
        (used,) = graph.entry(editor).tracked_inputs
        assert not tool._source_refresh_deferred
        assert tool.script_inputs[0].revision_id == used.revision_id
        xr.testing.assert_identical(tool._recorded_report(), graph.tool_report(editor))
        published.append((graph.current_revision(editor), used.revision_id))

    monkeypatch.setattr(
        tool,
        "_append_persistence_payload",
        lambda ds: pytest.fail("Refitting should not serialize the previous report"),
    )
    tool.sigDataChanged.connect(inspect)
    source.slicer_area.apply_filter_operation(
        BoxcarFilterOperation(size={tool.tool_data.dims[0]: 3}), emit_edited=True
    )
    manager._workspace_controller._drain_workspace_deferred_events()
    assert not manager._operations.update(editor)
    qtbot.wait_until(lambda: not tool._source_refresh_deferred, timeout=20000)
    assert graph.current_revision(editor) != before
    assert published == [
        (graph.current_revision(editor), graph.current_revision(source.uid))
    ]
    assert not graph.is_stale(editor)


@pytest.mark.parametrize("calculation", [GoldTool, Fit2DTool], indirect=True)
def test_reverted_refit_restores_the_accepted_scan(calculation, monkeypatch, tmp_path):
    manager, editor, results = calculation
    tool = manager.get_childtool(editor)
    tool._set_source_auto_update(False)
    tool.refit_on_source_update_check.setChecked(True)
    graph = manager._operations.graph
    source = manager._node_for_target(0).slicer_area
    scan = tool.tool_data.copy(deep=True)
    before = {uid: graph.current_revision(uid) for uid in (editor, *results)}
    jobs = []
    monkeypatch.setattr(
        graph, "_schedule_tool", lambda request, run: jobs.append(request)
    )
    source.apply_filter_operation(
        BoxcarFilterOperation(size={scan.dims[0]: 3}), emit_edited=True
    )
    controller = manager._workspace_controller
    controller._drain_workspace_deferred_events()
    assert not manager._operations.update(editor)
    assert tool._source_refresh_deferred
    # A callback without this worker's request cannot complete the pending fit.
    tool.finalize_source_refresh()
    assert graph.current_revision(editor) == before[editor]
    assert tool._source_refresh_deferred
    pending = tmp_path / "pending.itws"
    controller.saving._save_workspace_document(pending)
    source.undo()
    controller._drain_workspace_deferred_events()
    (job,) = jobs
    assert not graph.request_current(job)
    graph.abort_tool(job)

    def check(*, stale):
        current = manager._operations.graph
        accepted = manager.get_childtool(editor)
        xr.testing.assert_identical(accepted.tool_data, scan)
        for uid, revision in before.items():
            assert current.current_revision(uid) == revision
            assert current.is_stale(uid) == stale
        for uid, expected in results.items():
            output = manager._node_for_target(uid).output_id
            xr.testing.assert_allclose(accepted.output_imagetool_data(output), expected)

    check(stale=False)
    path = tmp_path / "cancelled.itws"
    controller.saving._save_workspace_document(path)
    for saved in (pending, path):
        assert controller.loading._load_workspace_file(
            saved, replace=True, associate=True, mark_dirty=False, select=False
        )
        check(stale=saved == pending)


@pytest.mark.parametrize(
    ("calculation", "action"),
    [
        (Fit2DTool, "single"),
        (Fit2DTool, "repeat"),
        (Fit2DTool, "rows"),
        (GoldTool, "edge"),
    ],
    indirect=["calculation"],
)
def test_late_editor_fit_cannot_abort_a_view_refresh(
    calculation, action, monkeypatch, qtbot
):
    manager, editor, results = calculation
    tool = manager.get_childtool(editor)
    tool.refit_on_source_update_check.setChecked(True)
    for uid in (editor, *results):
        manager._node_for_target(uid)._set_source_auto_update(False)

    graph = manager._operations.graph
    view = next(iter(results))
    jobs = []
    monkeypatch.setattr(manager._operations._pool, "start", jobs.append)
    if isinstance(tool, Fit2DTool):
        if action == "repeat":
            tool._run_fit_multiple(2)
        elif action == "rows":
            tool._set_current_index(0)
            tool._run_fit_2d("up")
        else:
            assert tool._run_fit()
        button = tool.fit_button
    else:
        tool.perform_edge_fit()
        button = tool.params_edge.widgets["go"]
    first = graph.pending_request(editor)
    assert first is not None
    (run,) = jobs
    jobs.clear()
    source = manager._node_for_target(0)
    source.slicer_area.replace_source_data(source.current_public_data() * 2)
    manager._workspace_controller._drain_workspace_deferred_events()
    graph.refresh(view)
    # The graph can release a cancelled calculation before the stale
    # worker exits. Its late completion must leave the new request alone.
    second = graph.pending_request(editor)
    assert second is not None
    assert second is not first
    (refresh,) = jobs
    run()
    from qtpy import QtCore

    QtCore.QCoreApplication.sendPostedEvents(
        manager._operations, QtCore.QEvent.Type.MetaCall
    )
    assert graph.pending_request(editor) is second
    assert not button.isEnabled()
    refresh()
    qtbot.wait_until(lambda: not graph.is_stale(view))
    if isinstance(tool, Fit2DTool):
        np.testing.assert_allclose(graph.data(graph.current_revision(view)), [2, -2, 2])
    else:
        assert tool.params_edge.widgets["go"].isEnabled()
        xr.testing.assert_identical(
            tool.tool_data, source.current_public_data().transpose(*tool.tool_data.dims)
        )


@pytest.mark.parametrize("calculation", [DenoiseTool], indirect=True)
def test_denoising_started_in_editor_rejects_changed_operand(calculation, monkeypatch):
    manager, editor, results = calculation
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    jobs = []
    monkeypatch.setattr(
        graph, "_schedule_tool", lambda request, run: jobs.append((request, run))
    )
    before = graph.entry(editor)
    accepted = tool.result.copy(deep=True)
    tool.angle_spin.setValue(10)
    tool.denoise()
    ((request, run),) = jobs
    source = manager._node_for_target(0)
    source.slicer_area.replace_source_data(tool.tool_data * 3)
    manager._workspace_controller._drain_workspace_deferred_events()
    run()
    graph.finish_worker(request)
    assert graph.entry(editor) == before
    assert all(graph.is_stale(uid) for uid in (editor, *results))
    xr.testing.assert_identical(tool.result, accepted)


@pytest.mark.parametrize("calculation", [DenoiseTool], indirect=True)
@pytest.mark.parametrize("cancel", [False, True])
def test_manual_refresh_while_worker_finishes(calculation, monkeypatch, cancel):
    manager, editor, results = calculation
    view = next(iter(results))
    graph = manager._operations.graph
    for uid in (editor, view):
        manager._node_for_target(uid)._set_source_auto_update(False)
    source = manager._node_for_target(0).slicer_area
    scan = source.displayed_data
    before = [graph.current_revision(uid) for uid in (editor, view)]
    jobs = []
    monkeypatch.setattr(
        graph, "_schedule_tool", lambda request, run: jobs.append((request, run))
    )

    source.replace_source_data(scan * 2)
    assert not manager._operations.update(editor)
    request, run = jobs[0]
    run()
    # A view can request Refresh before Qt delivers the worker's completion.
    if not cancel:
        source.replace_source_data(scan * 3)
    assert not manager._operations.update(view)
    if cancel:
        manager.get_childtool(editor).abort_source_refresh()
    graph.finish_worker(request)
    manager._workspace_controller._drain_workspace_deferred_events()
    assert [graph.current_revision(uid) for uid in (editor, view)] == before
    if cancel:
        assert len(jobs) == 1
        return
    assert len(jobs) == 2
    request, run = jobs[1]
    run()
    graph.finish_worker(request)
    assert not graph.is_stale(view)
    tool = manager.get_childtool(editor)
    xr.testing.assert_identical(tool.tool_data, scan * 3)
    xr.testing.assert_identical(
        manager._node_for_target(view).current_public_data(), tool.result
    )


@pytest.mark.parametrize("calculation", [DenoiseTool], indirect=True)
@pytest.mark.parametrize("action", ["undo", "new", "stop"])
def test_superseded_denoising_keeps_the_accepted_scan(
    calculation, monkeypatch, qtbot, action
):
    manager, editor, results = calculation
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    tool._set_source_auto_update(True)
    source = manager._node_for_target(0).slicer_area
    accepted = tool.result.copy(deep=True)
    scan = tool.tool_data.copy(deep=True)
    before = {uid: graph.current_revision(uid) for uid in (editor, *results)}
    changes = []
    tool.sigDataChanged.connect(lambda: changes.append(graph.current_revision(editor)))
    jobs = []
    monkeypatch.setattr(
        graph, "_schedule_tool", lambda request, run: jobs.append((request, run))
    )
    source.apply_filter_operation(
        BoxcarFilterOperation(size={"beta": 3}), emit_edited=True
    )
    qtbot.wait_until(lambda: len(jobs) == 1)
    assert tool._source_refresh_deferred
    request, run = jobs[0]
    run()
    if action == "undo":
        # A second change queues a rerun while the first worker is busy.
        source.apply_filter_operation(
            BoxcarFilterOperation(size={"beta": 5}), emit_edited=True
        )
        manager._workspace_controller._drain_workspace_deferred_events()
        source.undo()
        source.undo()
    else:
        source.replace_source_data(scan * 3)
    manager._workspace_controller._drain_workspace_deferred_events()
    if action == "stop":
        tool._set_source_auto_update(False)

    graph.finish_worker(request)
    manager._workspace_controller._drain_workspace_deferred_events()
    assert not changes
    xr.testing.assert_identical(tool.tool_data, scan)
    xr.testing.assert_identical(tool.result, accepted)
    for uid, key in before.items():
        assert graph.current_revision(uid) == key
        assert graph.is_stale(uid) == (action != "undo")
    if action == "new":
        qtbot.wait_until(lambda: len(jobs) == 2)
        request, run = jobs[1]
        run()
        graph.finish_worker(request)
        assert changes == [graph.current_revision(editor)]
        assert not graph.is_stale(editor)
        xr.testing.assert_identical(tool.tool_data, scan * 3)
    elif action == "undo":
        tool.angle_spin.setValue(10)
        tool.denoise()
        assert len(jobs) == 2
        request, run = jobs[-1]
        run()
        graph.finish_worker(request)
        assert changes
        assert graph.current_revision(editor) != before[editor]
        assert changes == [graph.current_revision(editor)]
        manager._workspace_controller._drain_workspace_deferred_events()
        assert len(jobs) == 2
    assert not tool._source_refresh_deferred


@pytest.mark.parametrize("calculation", [Fit2DTool], indirect=True)
@pytest.mark.parametrize("auto", [False, True])
def test_fitted_range_history(calculation, auto, qtbot, monkeypatch, tmp_path):
    manager, editor, results = calculation
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    for uid in results:
        manager._node_for_target(uid)._set_source_auto_update(auto)

    def check(selection):
        current = manager.get_childtool(editor)
        snapshot = current.figure_parameter_source_snapshot()
        table = graph.data(graph.current_revision(editor)).isel(y=selection)
        xr.testing.assert_allclose(
            snapshot.dataset, erlab.analysis.fit.parameter_dataset(table)
        )
        if auto:
            qtbot.wait_until(lambda: all(not graph.is_stale(k) for k in results))
        for uid, expected in results.items():
            if not auto and graph.is_stale(uid):
                assert manager._operations.update(uid)
            xr.testing.assert_identical(
                graph.data(graph.current_revision(uid)), expected.isel(y=selection)
            )

    qtbot.wait_until(lambda: not tool._history_write_pending)
    fitted = graph.current_revision(editor)
    # The view range must not submit another fit or change the fitted table.
    tool.y_min_spin.setValue(1)
    assert graph.pending_request(editor) is None
    assert graph.current_revision(editor) == fitted
    check(slice(1, None))
    tool.undo()
    assert tool.y_min_spin.value() == 0
    tool.param_plot_combo.setCurrentText("c1")
    assert tool.param_plot_combo.currentText() == "c1"
    monkeypatch.setattr(tool, "_prompt_existing_output_imagetool", lambda: "new")
    tool.param_plot._show_parameter_values()
    new = manager._child_node(editor)._childtool_indices[-1]
    assert new not in results
    xr.testing.assert_identical(
        graph.data(graph.current_revision(new)), next(iter(results.values()))
    )
    check(slice(None))
    tool.redo()
    check(slice(1, None))
    tool.undo()
    controller = manager._workspace_controller
    path = tmp_path / "rows.itws"
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    check(slice(None))
    tool = manager.get_childtool(editor)
    tool._flush_restore_work()
    tool.y_min_spin.setValue(1)
    assert graph.pending_request(editor) is None
    assert graph.current_revision(editor) == fitted
    check(slice(1, None))
    tool.y_min_spin.setValue(0)
    check(slice(None))
    for uid, expected in results.items():
        _check_export(manager, monkeypatch, uid, expected)


@pytest.mark.parametrize("cls", [*_OUTPUTS, Fit1DTool, ResolutionTool])
def test_reusing_the_original_buffer_cannot_change_a_calculation(
    manager_context, anglemap, gold, cls, tmp_path, script_requests, monkeypatch
):
    if cls is KspaceTool:
        data = anglemap.isel(alpha=slice(6), beta=slice(7), eV=slice(3))
    elif cls is Fit1DTool:
        data = gold.mean("alpha")
    else:
        data = gold
    scan = data.rename("scan").copy(deep=True)
    axis = scan.coords[scan.dims[0]]
    axis.attrs["calibration"] = np.array([1.0, 0.0])
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        if cls in (Fit1DTool, Fit2DTool):
            tool = erlab.interactive.ftool(
                scan,
                model=erlab.analysis.fit.models.PolynomialModel(degree=1),
                execute=False,
            )
        else:
            tool = cls(scan, data_name="scan")
        # A native admission has a declaration and a source. It must not ask
        # the Manager to create a second, bound script input.
        monkeypatch.setattr(
            manager._lineage_controller,
            "_script_input_for_node",
            lambda *a, **kw: pytest.fail("Converted a native input into a script"),
        )
        bound = []
        bind = tool._bind_calculation_inputs

        def bind_once(inputs):
            bound.append(tuple(inputs))
            bind(inputs)

        monkeypatch.setattr(tool, "_bind_calculation_inputs", bind_once)
        uid = add_source_childtool(manager, tool, 0, show=False)
        assert bound == [("data",)]
        graph = manager._operations.graph
        (operand,) = graph.tracked_inputs(uid)
        expected = graph.read_operand(operand)
        displayed = tool.tool_data.copy(deep=True)
        scan.values[:] *= 5
        scan.attrs["changed"] = True
        axis.attrs["calibration"][1] = 2.17
        xr.testing.assert_identical(tool.tool_data, displayed)

        def check(editor):
            current = manager.get_childtool(editor)
            actual = current._calculation_inputs()["data"].transpose(*expected.dims)
            xr.testing.assert_identical(actual, expected)
            assert not actual.values.flags.writeable

            # Replacing a DataArray's storage bypasses NumPy's write flag.
            exposed = current.tool_data
            previous = exposed.copy(deep=True)
            exposed.data = exposed.values * 5
            exposed.attrs["changed"] = True
            xr.testing.assert_identical(current.tool_data, previous)

        check(uid)
        duplicate = manager.duplicate_childtool(uid)
        check(duplicate)
        manager._node_for_target(uid).hide()
        manager._node_for_target(duplicate).show()
        controller = manager._workspace_controller
        path = tmp_path / "inputs.itws"
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        check(uid)
        check(duplicate)
        assert not script_requests


@pytest.mark.parametrize("follow", [True, False])
def test_admission_uses_only_live_dependencies_for_freshness(manager_context, follow):
    scan = xr.DataArray(
        np.arange(30.0).reshape(5, 6) ** 2,
        coords={"alpha": np.arange(5.0), "eV": np.arange(6.0)},
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        original = manager._node_for_target(0)
        derived = _renamed_child(manager, original.uid)
        original.slicer_area.replace_source_data(scan * 2)
        manager._workspace_controller._drain_workspace_deferred_events()
        graph = manager._operations.graph
        assert graph.is_stale(derived)

        tool = DerivativeTool(manager._node_for_target(derived).current_public_data())
        tool.set_script_inputs(
            (ScriptInput(name="data", follow_source=follow),), primary_input="data"
        )
        editor = manager.add_childtool(
            tool, script_inputs={"data": derived}, show=False
        )
        assert graph.is_stale(editor) == follow
        assert graph.dependency_status(editor) == ("changed" if follow else None)


@pytest.mark.parametrize("name", ["uncertainty", "weights"])
@pytest.mark.parametrize("rows", [False, True], ids=["fit1d", "fit2d"])
@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_fit_owns_weighting_without_a_second_window(
    manager_context, tmp_path, qtbot, monkeypatch, rows, name
):
    x = np.linspace(-1, 1, 21)
    scan = xr.DataArray(1 + x + 0.1 * x**2, coords={"x": x}, name="scan")
    supplied = xr.DataArray(1.5 + x, coords={"x": x}, name="sigma")
    expected = supplied.copy(deep=True)
    operand = _delayed_scan(supplied) if rows else supplied
    if rows:
        scan = xr.concat([scan, scan + 1], dim=xr.IndexVariable("y", [0, 1]))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool = erlab.interactive.ftool(
            scan,
            model=erlab.analysis.fit.models.PolynomialModel(degree=1),
            uncertainty=operand if name == "uncertainty" else None,
            uncertainty_name="sigma",
            execute=False,
        )
        if name == "weights":
            tool._set_direct_weights(operand, weights_name="original_weights")
        supplied.values[::2] *= 10
        editor = add_source_childtool(manager, tool, 0, show=False)

        def check():
            graph = manager._operations.graph
            current = manager.get_childtool(editor)
            current._flush_restore_work()
            value = (
                current.uncertainty
                if name == "uncertainty"
                else current._direct_weights_for_persistence()
            )
            xr.testing.assert_identical(value, expected)
            _, fixed = graph.tracked_inputs(editor)
            assert fixed.name == name
            assert fixed.node_uid is None
            xr.testing.assert_identical(graph.read_operand(fixed), expected)

        check()
        controller = manager._workspace_controller
        manager._node_for_target(0).slicer_area.replace_source_data(scan * 2)
        controller._drain_workspace_deferred_events()
        assert manager._operations.update(editor)
        check()
        path = tmp_path / "fit.itws"
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        check()

        restored = manager.get_childtool(editor)
        xdata = 2 * (1 + x + 0.1 * x**2)
        weights = 1 / expected if name == "uncertainty" else expected
        slope, intercept = np.polyfit(x, xdata, 1, w=weights.values)
        graph = manager._operations.graph
        if rows:
            restored._set_current_index(0)
            restored._run_fit_2d("up")
            qtbot.wait_until(
                lambda: not restored._fit_2d_sequence_active(), timeout=10000
            )
            key = restored._parameter_output_id(restored.Output.PARAMETER_VALUES, "c1")
            view = restored._launch_output_imagetool(output_id=key)
            output = manager._node_uid_from_window(view)
            result = graph.data(graph.current_revision(output))
            np.testing.assert_allclose(result, [slope, slope], rtol=1e-5)
            if name == "uncertainty":
                assert graph.has_recorded_derivation(editor)
            _check_export(manager, monkeypatch, output, result)
        else:
            assert restored._run_fit()
            qtbot.wait_until(lambda: not restored._fit_running(), timeout=10000)
            result = graph.data(graph.current_revision(editor))
            np.testing.assert_allclose(result, intercept + slope * x, rtol=1e-5)

        snapshot = restored.figure_fit_source_snapshot()
        spec = parse_tool_provenance_spec(snapshot.provenance_spec)
        scope = {
            item.name: graph.read_operand(item) for item in graph.tracked_inputs(editor)
        }
        replay = _exec_generated_code(spec.operations[-1].code, scope)["result"]
        xr.testing.assert_allclose(
            replay.modelfit_best_fit, snapshot.native_dataset.modelfit_best_fit
        )

        restored.refit_on_source_update_check.setChecked(True)
        source = manager._node_for_target(0)
        source.slicer_area.replace_source_data(scan * 3)
        controller._drain_workspace_deferred_events()
        target = output if rows else editor
        detached = _native_copy(graph)
        assert detached.refresh(target) is not None
        expected_result = 1.5 * result
        np.testing.assert_allclose(
            detached.data(detached.current_revision(target)), expected_result, rtol=1e-5
        )
        assert not manager._operations.update(target)
        qtbot.wait_until(lambda: not graph.is_stale(target), timeout=10000)
        check()
        np.testing.assert_allclose(
            graph.data(graph.current_revision(target)), expected_result, rtol=1e-5
        )
        if rows:
            _check_export(
                manager, monkeypatch, target, graph.data(graph.current_revision(target))
            )
        snapshot = restored.figure_fit_source_snapshot()
        spec = parse_tool_provenance_spec(snapshot.provenance_spec)
        scope = {
            item.name: graph.read_operand(item) for item in graph.tracked_inputs(editor)
        }
        replay = _exec_generated_code(spec.operations[-1].code, scope)["result"]
        xr.testing.assert_allclose(
            replay.modelfit_best_fit, snapshot.native_dataset.modelfit_best_fit
        )


def _standalone_result(tool):
    """Read a standalone result before the Manager can change its contents."""
    if isinstance(tool, Fit2DTool):
        return tool._param_plot_dataarray("c1")
    if isinstance(tool, Fit1DTool):
        return tool._last_result_ds.modelfit_best_fit
    if isinstance(tool, ResolutionTool):
        return tool._result_ds.modelfit_best_fit
    if isinstance(tool, GoldTool):
        return erlab.analysis.gold.edge_model_data(tool.result)
    if isinstance(tool, MeshTool):
        return tool._corrected
    return tool.result


def _check_attached_result(manager, editor, tool, expected):
    graph = manager._operations.graph
    result = graph.data(graph.current_revision(editor))
    if isinstance(tool, Fit2DTool):
        result = result.sel(param="c1", statistic="value", drop=True)
    xr.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "cls",
    [cls for cls in _OUTPUTS if cls is not KspaceTool] + [Fit1DTool, ResolutionTool],
)
@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
@pytest.mark.parametrize("deferred", [False, True])
def test_cannot_bind_a_completed_run_to_a_reused_buffer(
    manager_context, qtbot, anglemap, gold, monkeypatch, cls, deferred
):
    with manager_context() as manager:
        if cls in (Fit1DTool, ResolutionTool):
            tool, scan = _curve_tool(cls, gold, deferred=deferred)
            assert tool._run_fit() if cls is Fit1DTool else tool.do_fit()
            qtbot.wait_until(lambda: not tool._fit_running(), timeout=10000)
        else:
            tool, scan = _output_tool(cls, anglemap, gold, deferred=deferred)
            _calculate(tool, qtbot, monkeypatch)
        result = _standalone_result(tool).copy(deep=True)
        original = scan.copy(deep=True)
        scan.values[:] *= 5
        if deferred:
            scan, original = scan.chunk(), original.chunk()
        manager.add_imagetool(
            itool(scan, manager=False, execute=False, auto_compute=False), show=False
        )
        with pytest.raises(ValueError, match="input"):
            add_source_childtool(manager, tool, 0, show=False)
        manager.add_imagetool(
            itool(original, manager=False, execute=False, auto_compute=False),
            show=False,
        )
        editor = add_source_childtool(manager, tool, 1, show=False)
        graph = manager._operations.graph
        xr.testing.assert_identical(
            graph.read_operand(graph.tracked_inputs(editor)[0]), original
        )
        _check_attached_result(manager, editor, tool, result)


def test_replacing_a_standalone_scan_owns_the_new_values(qtbot):
    scan = xr.DataArray(
        np.arange(30.0).reshape(5, 6) ** 2,
        coords={"angle": np.arange(5.0), "eV": np.arange(6.0)},
    )
    tool = DerivativeTool(scan * 0.5)
    qtbot.addWidget(tool)
    tool.update_inputs({"data": _delayed_scan(scan)})
    expected = scan.copy(deep=True)
    scan.values[:] *= 5
    xr.testing.assert_identical(tool.tool_data, expected)


@pytest.mark.parametrize(
    "cls", [Fit1DTool, Fit2DTool, GoldTool, ResolutionTool, DenoiseTool]
)
@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_register_after_the_standalone_worker_finishes(
    manager_context, qtbot, anglemap, gold, monkeypatch, cls
):
    with manager_context() as manager:
        if cls in (Fit1DTool, ResolutionTool):
            tool, scan = _curve_tool(cls, gold)
        else:
            tool, scan = _output_tool(cls, anglemap, gold)
        qtbot.addWidget(tool)
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool.set_script_inputs((ScriptInput(name="data"),), primary_input="data")
        pending = []
        if isinstance(tool, Fit1DTool):
            # There is no thread between two fits, but the run is still active.
            monkeypatch.setattr(tool, "_defer_next_fit_step", pending.append)
            if isinstance(tool, Fit2DTool):
                tool._set_current_index(0)
                tool._run_fit_2d("up")
            else:
                tool._run_fit_multiple(2)
            qtbot.wait_until(lambda: bool(pending), timeout=10000)
        elif isinstance(tool, GoldTool):
            tool.params_edge.widgets["# CPU"].setValue(1)
            tool.perform_edge_fit()
        elif isinstance(tool, ResolutionTool):
            assert tool.do_fit()
        else:
            _start_denoising(tool, monkeypatch)

        with pytest.raises(ValueError, match="running"):
            manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        assert tool._calculation_node is None

        if isinstance(tool, Fit1DTool):
            while tool._fit_running_multi:
                qtbot.wait_until(
                    lambda: bool(pending) or not tool._fit_running_multi, timeout=10000
                )
                if pending:
                    pending.pop()()
        elif isinstance(tool, GoldTool):
            qtbot.wait_until(lambda: tool.result is not None, timeout=20000)
        elif isinstance(tool, ResolutionTool):
            qtbot.wait_until(lambda: not tool._fit_running(), timeout=20000)
        else:
            qtbot.wait_until(tool.open_btn.isEnabled, timeout=20000)
        expected = _standalone_result(tool).copy(deep=True)
        if isinstance(tool, Fit2DTool):
            assert [row is not None for row in tool._result_ds_full] == [
                True
            ] * scan.sizes["y"]
        with monkeypatch.context() as no_repeat:
            from erlab._provenance import _fit

            no_repeat.setattr(
                _fit,
                "fit_curve",
                lambda *a, **kw: pytest.fail("Repeated an accepted fit"),
            )
            editor = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        graph = manager._operations.graph
        _check_attached_result(manager, editor, tool, expected)
        assert graph.has_recorded_derivation(editor)
        if isinstance(tool, Fit2DTool):
            assert all(row is not None for row in tool._result_ds_full)
        operation = graph.tool_application(editor).operation
        replay = operation.apply(scan)
        xr.testing.assert_allclose(replay, graph.data(graph.current_revision(editor)))


def test_external_derivative_cannot_claim_a_builtin_recipe(
    manager_context, monkeypatch, anglemap
):
    scan = anglemap.isel(eV=1)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool = DerivativeTool(scan)
        expected = tool.result.copy(deep=True)
        exposed = tool.result
        exposed.data = exposed.values * 5
        xr.testing.assert_identical(tool.result, expected)
        tool.result = expected * 5
        with pytest.raises(ValueError, match="derivative"):
            add_source_childtool(manager, tool, 0, show=False)
        tool.update_result()
        add_source_childtool(manager, tool, 0, show=False)
        window = tool._launch_output_imagetool(output_id=tool.Output.RESULT)
        _check_export(
            manager, monkeypatch, manager._node_uid_from_window(window), expected.T
        )


@pytest.mark.parametrize(
    "mismatch",
    [
        None,
        "values",
        "name",
        "dtype",
        "coordinate_dtype",
        "signed_zero",
        "chunks",
        "order",
    ],
)
def test_admission_checks_actual_selection(
    manager_context, qtbot, monkeypatch, mismatch
):
    scan = xr.DataArray(
        np.arange(1.0, 91.0).reshape(3, 5, 6) ** 2,
        coords={"alpha": [0.0, 1.0, 2.0], "beta": np.arange(5.0), "eV": np.arange(6.0)},
        name="scan",
    )
    scan.values[1, 0, 0] = 0.0
    selected = scan.isel(alpha=1)
    if mismatch == "values":
        selected = selected * 5
    elif mismatch == "order":
        selected = selected.T
    elif mismatch == "name":
        selected = selected.rename("other")
    elif mismatch == "chunks":
        selected = selected.chunk({"eV": -1})
    elif mismatch == "dtype":
        selected = selected.astype(np.float32)
    elif mismatch == "coordinate_dtype":
        selected = selected.assign_coords(eV=selected.eV.astype(np.float32))
    elif mismatch == "signed_zero":
        selected = selected.copy()
        selected.values[0, 0] = -0.0
    spec = selection(IselOperation(kwargs={"alpha": 1}))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool = DerivativeTool(selected)
        item = ScriptInput(name="data", source_spec=spec.model_dump(mode="json"))
        tool.set_script_inputs((item,), primary_input="data")
        if mismatch:
            qtbot.addWidget(tool)
            issuer = tool._code_trust_capability_issuer
            with pytest.raises(ValueError, match="input"):
                manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
            assert tool._calculation_node is None
            assert tool._code_trust_capability_issuer is issuer
            assert not manager._node_for_target(0)._childtool_indices
            assert tool.script_inputs == (item,)
            return

        # Figure registration cannot bypass the scan and selection checks.
        with pytest.raises(ValueError, match="figure"):
            manager.add_figuretool(tool, show=False)
        assert not tool._is_in_manager()
        editor = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        graph = manager._operations.graph
        # One editor cannot publish results for two independent graph entries.
        with pytest.raises(ValueError, match="already managed"):
            manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        assert manager._node_uid_from_window(tool) == editor
        (operand,) = graph.tracked_inputs(editor)
        accepted = graph.read_operand(operand)
        xr.testing.assert_equal(accepted, selected)
        # A producer may reuse the original buffer after handing off a scan.
        selected.values[:] *= 5
        tool.update_preprocess()
        xr.testing.assert_equal(tool.tool_data, accepted)
        output = tool.Output.RESULT
        expected = tool.output_imagetool_data(output)
        window = tool._launch_output_imagetool(output_id=output)
        _check_export(
            manager, monkeypatch, manager._node_uid_from_window(window), expected
        )


@pytest.mark.parametrize("visible", [False, True])
def test_restore_selection_without_script_inputs(
    manager_context, tmp_path, monkeypatch, visible
):
    from erlab._provenance import _document
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    scan = xr.DataArray(
        np.arange(90.0).reshape(3, 5, 6) ** 2,
        coords={"alpha": np.arange(3.0), "beta": np.arange(5.0), "eV": np.arange(6.0)},
        name="scan",
        attrs={"units": "counts"},
    )
    path = tmp_path / "selected.itws"
    spec = selection(ReductionOperation(method="mean", dim="alpha", keep_attrs=True))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        with xr.set_options(keep_attrs=True):
            selected = spec.apply(scan)
            tool = DerivativeTool(selected)
            tool.set_script_inputs(
                (ScriptInput(name="data", source_spec=spec.model_dump(mode="json")),),
                primary_input="data",
            )
            uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=visible)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        manager.remove_all_tools()

        def unexpected(*args, **kwargs):
            pytest.fail("Restoring a graph operand reconstructed a script input")

        monkeypatch.setattr(_document, "tool_input_descriptions", unexpected)
        monkeypatch.setattr(type(spec), "apply", unexpected)
        with xr.set_options(keep_attrs=False):
            assert controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            assert (manager._node_for_target(uid).tool_window is not None) == visible
            before = current_workspace_code_trust_manifest(manager)
            restored = manager.get_childtool(uid)
            xr.testing.assert_identical(restored.tool_data, selected)
            assert not restored._script_inputs
            assert current_workspace_code_trust_manifest(manager) == before
            controller.saving._save_workspace_document(tmp_path / "again.itws")


@pytest.mark.parametrize("visible", [True, False])
@pytest.mark.parametrize("cls", [DenoiseTool, DerivativeTool])
def test_restore_selection_uses_managed_extension(
    manager_context, tmp_path, monkeypatch, visible, cls
):
    scan = xr.DataArray(
        np.arange(30.0).reshape(5, 6),
        coords={"alpha": np.arange(5.0), "eV": np.arange(6.0)},
        name="scan",
    )
    from erlab._provenance._settings import ExecutionSettings
    from erlab.interactive.imagetool.manager._extensions._execution import (
        _validate_script_snapshot,
    )

    script = tmp_path / "normalize.py"
    script.write_text(
        """import xarray as xr
from erlab.extensions import routine

@routine(name="Normalize")
def normalize(data: xr.DataArray) -> xr.DataArray:
    return data / 2
"""
    )
    with manager_context() as manager:
        catalog = manager._extensions.catalog
        records, digest = catalog.store.register_script(script)
        _validate_script_snapshot(
            catalog.store,
            catalog.store.resolve_script(script.name, digest),
            expected_record_generation=records.extensions[
                script.name
            ].record_generation,
            settings=ExecutionSettings.capture(),
        )
        catalog.refresh()
        routine = ExtensionRoutineOperation(
            script_name=script.name,
            source_hash=digest,
            routine_id="normalize",
            routine_name="Normalize",
            parameters={},
        )
        runs = []
        source = manager._extensions.execution.routine_source

        def resolve(name, source_hash, routine_id):
            runs.append((name, source_hash, routine_id))
            return source(name, source_hash, routine_id)

        monkeypatch.setattr(manager._extensions.execution, "routine_source", resolve)
        lookup = (script.name, digest, "normalize")
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool = cls(scan / 2)
        spec = selection(routine)
        tool.set_script_inputs(
            (ScriptInput(name="data", source_spec=spec.model_dump(mode="json")),),
            primary_input="data",
        )
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=visible)
        assert runs == [lookup]
        results = manager._operations.graph.tool_result_revisions(uid)
        assert bool(results) == (cls is DerivativeTool)
        (requirement,) = manager._extensions.collect_workspace_requirements()
        assert requirement.referencing_nodes == (uid,)
        assert requirement.source_hash == routine.source_hash

        path = tmp_path / "selection.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        manager.remove_all_tools()
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert (manager._node_for_target(uid).tool_window is not None) == visible
        restored = manager.get_childtool(uid)
        xr.testing.assert_equal(restored.tool_data, scan / 2)
        assert runs == [lookup, lookup]


def test_attach_before_first_run_retains_the_original_input(manager_context, tmp_path):
    scan = xr.DataArray(
        np.arange(30.0).reshape(5, 6),
        coords={"beta": np.arange(5.0), "eV": np.arange(6.0)},
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        captured = manager._lineage_controller._script_input_for_node(
            parent, name="data"
        )
        tool = DenoiseTool(scan)
        tool.set_script_inputs((captured,), primary_input="data")
        parent.slicer_area.replace_source_data(scan * 2)
        # Released workspaces register all windows before adopting the
        # recorded inputs, which may already differ from the live source.
        editor = manager._actions_controller._register_childtool(
            tool, 0, input_nodes=None, show=False
        )
        manager._operations.attach_tool(manager._child_node(editor))
        controller = manager._workspace_controller

        def check():
            graph = manager._operations.graph
            assert not graph.tool_result_revisions(editor)
            assert graph.is_stale(editor)
            assert manager.get_childtool(editor).source_state == "stale"
            xr.testing.assert_identical(graph.data(captured.revision_id), scan)

        check()
        path = tmp_path / "pending-input.itws"
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        check()


@pytest.mark.parametrize("calculation", [DerivativeTool], indirect=True)
def test_tool_cannot_redirect_an_accepted_input(calculation):
    manager, editor, _ = calculation
    tool = manager.get_childtool(editor)
    (item,) = tool.script_inputs
    detached = item.model_copy(update={"node_uid": None, "follow_source": False})
    with pytest.raises(ValueError, match="input"):
        tool.set_script_inputs((detached,), primary_input=tool.primary_input)
    assert tool.script_inputs == (item,)
    assert manager._operations.graph.followed_entries(editor) == {item.node_uid}


@pytest.mark.parametrize(
    "calculation", [GoldTool, DenoiseTool, MeshTool, DerivativeTool], indirect=True
)
@pytest.mark.parametrize("visible", [False, True])
def test_only_graph_restores_accepted_settings(calculation, tmp_path, visible):
    manager, editor, _ = calculation
    controller = manager._workspace_controller
    tool = manager.get_childtool(editor)
    tool.setVisible(visible)
    graph = manager._operations.graph
    accepted = graph.tool_application(editor)
    previous = graph.data(graph.current_revision(editor))
    steps = graph.tool_steps(editor)
    path = tmp_path / "settings.itws"
    controller.saving._save_workspace_document(path)
    with WorkspaceStore(path) as store:
        rows = store.current_generation().manifest["nodes"]
    saved = next(node for node in rows if node["uid"] == editor)
    attrs = workspace_format._restore_workspace_manifest_attrs(saved["payload_attrs"])
    assert {"mesh_operation", "mesh_execution"}.isdisjoint(attrs)
    state = json.loads(attrs["tool_state"])
    assert {"fit_operation", "fit_options", "applied", "execution_options"}.isdisjoint(
        state
    )

    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    restored = manager.get_childtool(editor)
    restored._flush_restore_work()
    graph = manager._operations.graph
    assert graph.tool_steps(editor) == steps
    assert graph.tool_application(editor).operation == accepted.operation
    xr.testing.assert_identical(restored._recorded_preview_data(), previous)
    if isinstance(restored, DenoiseTool):
        assert restored.angle_spin.value() == 12
        assert graph.tool_steps(editor)[-1].resize == (8, 10)


@pytest.mark.parametrize("calculation", [GoldTool], indirect=True)
@pytest.mark.parametrize("visible", [False, True])
def test_gold_editor_cannot_supply_another_report(calculation, tmp_path, visible):
    manager, editor, _ = calculation
    controller = manager._workspace_controller
    tool = manager.get_childtool(editor)
    tool.setVisible(visible)
    path = tmp_path / "gold.itws"
    controller.saving._save_workspace_document(path)
    with WorkspaceStore(path) as store:
        manifest = store.current_generation().manifest
    saved = next(node for node in manifest["nodes"] if node["uid"] == editor)
    attrs = workspace_format._restore_workspace_manifest_attrs(saved["payload_attrs"])
    state = json.loads(attrs["tool_state"])
    assert "fit_snapshot" not in state
    snapshot = tool.tool_status.fit_snapshot
    snapshot.edge_center[0] += 1
    state["fit_snapshot"] = snapshot.model_dump(mode="json")
    attrs["tool_state"] = json.dumps(state)
    saved["payload_attrs"] = workspace_format._workspace_manifest_attrs(attrs)
    before = manager._operations.graph.entry_ids
    with pytest.raises(ValueError, match="Duplicate calculation"):
        controller.loading._from_h5py_workspace_file(
            path, manifest, mode="import", mark_dirty=True
        )
    assert manager._operations.graph.entry_ids == before


@pytest.mark.parametrize("calculation", [DerivativeTool], indirect=True)
@pytest.mark.parametrize("change", ["role", "selection", "reference", "extra_slot"])
def test_tool_cannot_change_a_graph_input_at_import(calculation, tmp_path, change):
    manager, editor, _ = calculation
    controller = manager._workspace_controller
    path = tmp_path / "conflict.itws"
    controller.saving._save_workspace_document(path)
    with WorkspaceStore(path) as store:
        manifest = store.current_generation().manifest
    saved = next(node for node in manifest["nodes"] if node["uid"] == editor)
    attrs = workspace_format._restore_workspace_manifest_attrs(saved["payload_attrs"])
    key = _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR
    assert key not in attrs
    assert _persistence_constants.TOOL_PRIMARY_INPUT_ATTR not in attrs
    assert _persistence_constants.TOOL_SOURCE_STATE_ATTR not in attrs
    assert _persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR not in attrs
    references = _persistence_constants.TOOL_DATA_REFERENCES_ATTR
    data_key = _persistence_constants.SAVED_TOOL_DATA_NAME
    assert json.loads(attrs[references])[data_key] == {"kind": "graph_input"}
    tool = manager.get_childtool(editor)
    (item,) = tool.script_inputs
    if change == "extra_slot":
        attrs[references] = json.dumps(
            {
                **json.loads(attrs[references]),
                "second": {"kind": "graph_input"},
            }
        )
    elif change == "reference":
        attrs[references] = json.dumps(
            {data_key: {"kind": "manager_node", "node_uid": editor}}
        )
    else:
        forged = item.model_dump(mode="json")
        if change == "role":
            forged["data_role"] = "source"
        else:
            forged["source_spec"] = selection(
                IselOperation(kwargs={"beta": slice(1, 4)})
            ).model_dump(mode="json")
        attrs[key] = json.dumps([forged])
    saved["payload_attrs"] = workspace_format._workspace_manifest_attrs(attrs)
    before = manager._operations.graph.entry_ids
    with pytest.raises(ValueError, match="input"):
        controller.loading._from_h5py_workspace_file(
            path, manifest, mode="import", mark_dirty=True
        )
    assert manager._operations.graph.entry_ids == before


@pytest.mark.parametrize("calculation", [MeshTool, GoldTool, Fit2DTool], indirect=True)
def test_new_input_without_a_result_survives_reopen(calculation, qtbot, tmp_path):
    manager, editor, results = calculation
    tool = manager.get_childtool(editor)
    if isinstance(tool, GoldTool | Fit2DTool):
        tool.refit_on_source_update_check.setChecked(False)
    controller = manager._workspace_controller
    source = manager._node_for_target(0)
    source_uid = source.uid
    source.slicer_area.replace_source_data(source.current_public_data() * 2)
    controller._drain_workspace_deferred_events()
    assert manager._operations.update(editor, automatic=True)

    def check():
        graph = manager._operations.graph
        assert not graph.tool_result_revisions(editor)
        assert not graph.is_stale(editor)
        assert manager._node_for_target(editor).source_state == "fresh"
        (used,) = graph.entry(editor).tracked_inputs
        assert used.revision_id == graph.current_revision(source_uid)
        for uid, expected in results.items():
            assert graph.is_stale(uid)
            assert graph.plan_update(uid, command="refresh").blocked == (editor,)
            xr.testing.assert_identical(
                graph.data(graph.current_revision(uid)), expected
            )

    check()
    path = tmp_path / "new-input.itws"
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    check()
    tool = manager.get_childtool(editor)
    if isinstance(tool, MeshTool):
        tool.update()
    elif isinstance(tool, GoldTool):
        tool.perform_edge_fit()
        qtbot.wait_until(lambda: tool.result is not None, timeout=20000)
    else:
        assert tool._run_fit()
        qtbot.wait_until(lambda: not tool._fit_running())
    graph = manager._operations.graph
    assert len(graph.tool_result_revisions(editor)) == (
        2 if isinstance(tool, MeshTool) else 1
    )
    for uid in results:
        assert manager._operations.update(uid)
        xr.testing.assert_identical(
            graph.data(graph.current_revision(uid)),
            tool.output_imagetool_data(manager._node_for_target(uid).output_id),
        )


@contextlib.contextmanager
def _reject_installation(graph, monkeypatch):
    install = graph._install

    @contextlib.contextmanager
    def reject(updates):
        with install(updates):
            raise ValueError("Rejected change")
        yield

    with monkeypatch.context() as patch:
        patch.setattr(graph, "_install", reject)
        with pytest.raises(ValueError, match="Rejected change"):
            yield


@pytest.mark.parametrize("calculation", [Fit2DTool], indirect=True)
@pytest.mark.parametrize("action", ["transpose", "reset"])
def test_rejected_clear_preserves_the_editor(calculation, monkeypatch, action):
    from qtpy import QtWidgets

    manager, editor, _ = calculation
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    original = graph.entry(editor)
    scan = tool._data_full
    fits = tuple(tool._result_ds_full)
    status = tool._saved_tool_status()
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *args, **kwargs: QtWidgets.QMessageBox.StandardButton.Yes,
    )
    change = tool._reset_params_all if action == "reset" else tool._do_transpose
    with _reject_installation(graph, monkeypatch):
        change()
    assert graph.entry(editor) == original
    assert tool._data_full is scan
    assert tool._saved_tool_status() == status
    assert all(a is b for a, b in zip(fits, tool._result_ds_full, strict=True))


@pytest.mark.parametrize("calculation", [Fit2DTool], indirect=True)
def test_transpose_from_a_listener_runs_after_delivery(calculation):
    manager, editor, _ = calculation
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    old = tool._data_full.dims
    new = old[::-1]
    observations = []

    def transpose_again():
        observations.append(tool._data_full.dims)
        if len(observations) == 1:
            tool._do_transpose()
            observations.append(tool._data_full.dims)

    tool.sigDataChanged.connect(transpose_again)
    try:
        tool._do_transpose()
    finally:
        tool.sigDataChanged.disconnect(transpose_again)

    assert observations == [new, new, old]
    assert tool._data_full.dims == old
    assert not graph.tool_result_revisions(editor)


@pytest.mark.parametrize("calculation", [Fit2DTool], indirect=True)
@pytest.mark.parametrize("supersede", [False, True])
def test_transpose_retry_uses_only_the_latest_layout(
    calculation, monkeypatch, qtbot, supersede
):
    from qtpy import QtCore

    manager, editor, _ = calculation
    tool = manager.get_childtool(editor)
    graph = manager._operations.graph
    original = tool._data_full
    rebuild = tool._transpose_full_data
    draws = []

    def fail_once(*args, **kwargs):
        rebuild(*args, **kwargs)
        draws.append(tool._data_full.dims)
        if len(draws) == 1:
            raise RuntimeError("failed after drawing the axes")

    monkeypatch.setattr(tool, "_transpose_full_data", fail_once)
    tool._do_transpose()
    assert not tool.isEnabled()
    first = graph.current_revision(editor)
    if supersede:
        tool._do_transpose()
        assert graph.current_revision(editor) == first
        assert tool.isEnabled()
    # Drain the queued retry even if the newer edit has already enabled the tool.
    QtCore.QCoreApplication.processEvents()
    qtbot.wait_until(tool.isEnabled)
    expected = original if supersede else original.transpose()
    assert draws == [original.dims[::-1], expected.dims]
    xr.testing.assert_identical(tool._data_full, expected)


@pytest.mark.parametrize("calculation", [Fit2DTool], indirect=True)
def test_transpose_discards_accepted_fit(calculation, tmp_path, qtbot, monkeypatch):
    manager, editor, results = calculation
    tool = manager.get_childtool(editor)
    expected = tool._data_full.transpose()
    controller = manager._workspace_controller
    path = tmp_path / "transposed.itws"
    monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **kw: path)
    seen = []
    finished = []

    def save():
        if not seen:
            seen.append(tool._data_full.dims)
            controller.save(native=False, on_finished=finished.append)

    tool.sigDataChanged.connect(save)
    try:
        tool._do_transpose()
        qtbot.wait_until(lambda: bool(finished), timeout=10000)
    finally:
        tool.sigDataChanged.disconnect(save)
    assert finished == [True]
    _wait_for_workspace_cleanup(qtbot, controller)
    assert seen == [expected.dims]

    def check():
        graph = manager._operations.graph
        assert all(ds is None for ds in tool._result_ds_full)
        assert not graph.tool_result_revisions(editor)
        for uid, expected in results.items():
            assert graph.is_stale(uid)
            xr.testing.assert_identical(
                graph.data(graph.current_revision(uid)), expected
            )

    check()
    xr.testing.assert_identical(tool._data_full, expected)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    tool = manager.get_childtool(editor)
    xr.testing.assert_identical(tool._data_full, expected)
    check()
    tool.y_min_spin.setValue(1)
    check()
    tool.undo()
    check()


@pytest.mark.parametrize("calculation", [GoldTool], indirect=True)
def test_reverting_gold_shift_keeps_followers_current(calculation, tmp_path):
    manager, editor, results = calculation
    corrected, edge = results
    tool = manager.get_childtool(editor)
    follower = manager._operations.submit(
        RenameOperation(name="dependent"),
        {"data": Follow(corrected)},
        placement="nest",
        destination=corrected,
        output_name="dependent",
    )
    manager._node_for_target(corrected)._set_source_auto_update(True)
    manager._node_for_target(follower)._set_source_auto_update(True)
    graph = manager._operations.graph
    recorded = {
        key: graph.current_revision(key) for key in (editor, corrected, edge, follower)
    }

    shift = tool.params_poly.widgets["Shift coords"]
    shift.click()
    assert graph.is_stale(corrected)
    assert graph.is_stale(follower)
    assert not graph.is_stale(edge)
    tool.undo()
    assert not shift.isChecked()
    assert not graph.is_stale(follower)
    tool.redo()
    assert shift.isChecked()
    assert graph.is_stale(follower)
    shift.click()

    def check_current():
        current = manager._operations.graph
        for key, revision in recorded.items():
            assert not current.is_stale(key)
            assert current.current_revision(key) == revision
            assert manager._node_for_target(key).source_state == "fresh"
        xr.testing.assert_identical(
            current.data(recorded[follower]), results[corrected].rename("dependent")
        )

    check_current()
    path = tmp_path / "reverted.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    manager._node_for_target(follower).show()
    controller._drain_workspace_deferred_events()
    check_current()


@pytest.mark.parametrize(
    ("calculation", "missing"),
    [
        (GoldTool, GoldTool._PERSISTED_FIT_ALONG_VAR),
        (GoldTool, GoldTool._PERSISTED_EDGE_CENTER_VAR),
        (GoldTool, GoldTool._PERSISTED_EDGE_STDERR_VAR),
        (Fit2DTool, Fit2DTool._PERSISTED_FIT_RESULT_VAR),
    ],
    indirect=["calculation"],
)
def test_recover_fit_and_keep_its_report(
    calculation, tmp_path, qtbot, missing, monkeypatch
):
    manager, editor, results = calculation
    controller = manager._workspace_controller
    path = tmp_path / "fit.itws"
    controller.saving._save_workspace_document(path)
    first = _current_workspace_payload_path(path, f"0/childtools/{editor}")
    tool = manager.get_childtool(editor)
    if isinstance(tool, GoldTool):
        tool.params_poly.widgets["Degree"].setValue(3)
    else:
        tool._set_current_index(1)
        tool.domain_min_line.setValue(-0.5)
        assert tool._run_fit()
        qtbot.wait_until(lambda: not tool._fit_running(), timeout=10000)
    controller.saving._save_workspace_document(path)
    path = shutil.copyfile(path, tmp_path / "damaged.itws")
    last = _current_workspace_payload_path(path, f"0/childtools/{editor}")
    assert first != last
    with h5py.File(path, "r+") as file:
        del file[last][missing]
        assert missing in file[first]
        assert WorkspaceStore.read_generation(file).sequence == 1

    def check(saved):
        assert controller.loading._load_workspace_file(
            saved, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager.get_childtool(editor)
        restored._flush_restore_work()
        if isinstance(restored, GoldTool):
            assert restored.result is not None
            assert restored.params_poly.widgets["Degree"].value() == 2
        else:
            assert all(ds is not None for ds in restored._result_ds_full)
        graph = manager._operations.graph
        for uid, expected in results.items():
            xr.testing.assert_identical(
                graph.data(graph.current_revision(uid)), expected
            )

    check(path)
    assert manager._workspace_state.save_as_only
    recovered = tmp_path / "recovered.itws"
    monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **kw: recovered)
    manager._mark_workspace_layout_dirty()
    assert _request_workspace_save_and_wait(qtbot, manager, native=False)
    _wait_for_workspace_cleanup(qtbot, controller)
    check(recovered)
    assert not manager._workspace_state.save_as_only


@pytest.mark.parametrize("calculation", [Fit2DTool, GoldTool], indirect=True)
@pytest.mark.parametrize("visible", [False, True])
def test_save_as_relocates_the_graph_report(
    calculation, qtbot, tmp_path, monkeypatch, visible
):
    manager, editor, results = calculation
    controller = manager._workspace_controller
    source = tmp_path / "source.itws"
    target = tmp_path / "new.itws"
    tool = manager.get_childtool(editor)
    for uid in results:
        manager._node_for_target(uid).hide()
    tool.setVisible(visible)
    expected = manager._operations.graph.tool_report(editor)
    assert expected is not None
    controller.saving._save_workspace_document(source)

    def unexpected(self):
        pytest.fail("The workspace must load the graph report directly")

    monkeypatch.setattr(type(tool), "_calculation_report", unexpected)
    assert controller.loading._load_workspace_file(
        source, replace=True, associate=True, mark_dirty=False, select=False
    )
    node = manager._node_for_target(editor)
    assert (node.tool_window is not None) == visible
    monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **kw: target)
    assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
    _wait_for_workspace_cleanup(qtbot, controller)
    source.unlink()
    xr.testing.assert_identical(manager._operations.graph.tool_report(editor), expected)
    assert (node.tool_window is not None) == visible


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_save_as_rebinds_sample_without_replacing_fit(
    manager_context, qtbot, monkeypatch, tmp_path, gold
):
    external = tmp_path / "sample.nc"
    destination = tmp_path / "new.itws"
    sample = (gold * 3).rename("sample")
    sample.to_netcdf(external, engine="h5netcdf")
    with manager_context() as manager:
        controller = manager._workspace_controller
        manager.add_imagetool(itool(gold, manager=False, execute=False), show=False)
        controller.saving._save_workspace_document(tmp_path / "first.itws")
        with xr.open_dataarray(external, engine="h5netcdf", chunks={}) as lazy:
            manager.add_imagetool(
                itool(lazy, manager=False, execute=False, auto_compute=False),
                show=False,
            )
            tool = GoldTool(gold, data_corr=lazy)
            tool.set_script_inputs(
                (ScriptInput(name="data"), ScriptInput(name="data_corr")),
                primary_input="data",
            )
            uid = manager.add_childtool(
                tool, script_inputs={"data": 0, "data_corr": 1}, show=False
            )
            assert tool.data_corr.chunks == lazy.chunks
            _fit_reference(tool, qtbot)
            graph = manager._operations.graph
            fit = graph.current_revision(uid)
            expected = tool.corrected.compute()
            errors = []
            monkeypatch.setattr(
                controller, "_show_workspace_post_save_binding_error", errors.append
            )
            monkeypatch.setattr(
                controller, "_workspace_save_dialog", lambda **kw: destination
            )
            saved = _request_workspace_save_as_and_wait(qtbot, manager, native=False)
            _wait_for_workspace_cleanup(qtbot, controller)
            assert not errors
            assert saved
        external.unlink()
        assert graph.current_revision(uid) == fit
        xr.testing.assert_allclose(tool.data_corr.compute(), sample)
        xr.testing.assert_allclose(tool.corrected.compute(), expected)


@pytest.mark.parametrize("calculation", [MeshTool], indirect=True)
@pytest.mark.parametrize("damage", ["editor", "second-result"])
def test_recover_both_arrays_from_one_accepted_run(calculation, tmp_path, damage):
    manager, editor, results = calculation
    path = tmp_path / "mesh.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(path)
    tool = manager.get_childtool(editor)
    tool.roi_hw_spin.setValue(7)
    tool.update()
    graph = manager._operations.graph
    second = graph.tool_result_revisions(editor)[MeshTool.Output.MESH]
    controller.saving._save_workspace_document(path)
    path = shutil.copyfile(path, tmp_path / "damaged.itws")
    payload = _current_workspace_payload_path(path, f"0/childtools/{editor}")
    with h5py.File(path, "r+") as file:
        if damage == "editor":
            del file[payload][_persistence_constants.SAVED_TOOL_DATA_NAME]
        else:
            group = WorkspaceStore.object_path(f"revision-{second}")
            del file[group][_persistence_constants.ITOOL_DATA_NAME]
        assert WorkspaceStore.read_generation(file).sequence == 1

    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    restored = manager._operations.graph
    keys = restored.tool_result_revisions(editor)
    for name, data in zip((None, MeshTool.Output.MESH), results.values(), strict=True):
        xr.testing.assert_identical(restored.data(keys[name]), data)


@pytest.mark.parametrize("calculation", [MeshTool], indirect=True)
def test_reused_payload_requires_the_references_the_reader_uses(calculation, tmp_path):
    manager, editor, results = calculation
    controller = manager._workspace_controller
    original = tmp_path / "mesh.itws"
    controller.saving._save_workspace_document(original)
    path = shutil.copyfile(original, tmp_path / "same-arrays.itws")
    ref_key = _persistence_constants.TOOL_DATA_REFERENCES_ATTR
    with WorkspaceStore(path) as store:
        generation = store.current_generation()
        manifest = generation.manifest
        owner = next(row for row in manifest["nodes"] if row["uid"] == editor)
        image = next(row for row in manifest["nodes"] if row["kind"] == "imagetool")
        for row, key in ((owner, "tool_state"), (image, "itool_state")):
            saved = row["payload_attrs"]
            metadata = workspace_format._restore_workspace_manifest_attrs(saved)
            del metadata[key]
            row["payload_attrs"] = workspace_format._workspace_manifest_attrs(metadata)
            with pytest.raises(ValueError, match="state"):
                store.publish(manifest)
            row["payload_attrs"] = saved
        payload = owner["payload_path"]
        attrs = workspace_format._restore_workspace_manifest_attrs(
            owner["payload_attrs"]
        )
        references = json.loads(attrs[ref_key])
        for broken in (
            {k: v for k, v in references.items() if k != "mesh"},
            dict(references, mesh={"kind": "invalid"}),
            dict(references, mesh={"kind": "manager_node"}),
            {},
        ):
            owner["payload_attrs"] = workspace_format._workspace_manifest_attrs(
                attrs | {ref_key: json.dumps(broken)}
            )
            with pytest.raises(ValueError, match="reference"):
                store.publish(manifest)
        assert store.current_generation().sequence == generation.sequence

    # A reused object's original attributes can differ from the current manifest.
    with h5py.File(path, "r+") as file:
        del file[payload].attrs[ref_key]
        assert WorkspaceStore.read_generation(file).sequence == generation.sequence
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    tool = manager.get_childtool(editor)
    corrected, mesh = results.values()
    xr.testing.assert_identical(tool._corrected, corrected)
    xr.testing.assert_identical(tool._mesh, mesh)


@pytest.mark.parametrize("calculation", [MeshTool], indirect=True)
def test_update_existing_rechecks_the_binding_after_the_prompt(
    calculation, monkeypatch
):
    manager, editor, results = calculation
    corrected, mesh = results
    tool = manager.get_childtool(editor)
    graph = manager._operations.graph
    previous = graph.entry(mesh)
    replacement = results[corrected] + 10
    window = manager.get_imagetool(corrected)

    def replace_while_prompt_is_open():
        window.slicer_area.replace_source_data(replacement)
        assert not graph.has_recipe(corrected)
        return "update"

    monkeypatch.setattr(
        tool, "_prompt_existing_output_imagetool", replace_while_prompt_is_open
    )
    errors = []
    monkeypatch.setattr(tool, "_show_output_error", errors.append)
    assert tool._launch_output_imagetool(output_id=tool.Output.CORRECTED) is None
    assert len(errors) == 1
    xr.testing.assert_identical(window.slicer_area.data, replacement)
    assert not graph.has_recipe(corrected)
    assert graph.entry(mesh) == previous


@pytest.mark.parametrize("calculation", [KspaceTool], indirect=True)
def test_update_existing_conversion_checks_the_recorded_grid(calculation, monkeypatch):
    manager, editor, results = calculation
    (uid,) = results
    tool = manager.get_childtool(editor)
    graph = manager._operations.graph
    tool._offset_spins["wf"].setValue(4.1)
    assert graph.is_stale(uid)

    # The grid in History may be smaller than the one in the editor.
    from erlab._provenance import _kspace_memory

    estimate = tool._output_conversion_estimate()
    low = dataclasses.replace(estimate.memory, available_bytes=1)
    monkeypatch.setattr(
        tool,
        "_output_conversion_estimate",
        lambda: dataclasses.replace(estimate, memory=low),
    )
    monkeypatch.setattr(tool, "_prompt_existing_output_imagetool", lambda: "update")
    errors = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *args, **kwargs: errors.append(args),
    )
    tool.show_converted()
    assert not errors
    assert not graph.is_stale(uid)
    revision = graph.current_revision(uid)
    assert graph.data(revision).kspace.analyzer_work_function == 4.1

    # A refused conversion must leave the previous result in place.
    from unittest.mock import patch

    tool._offset_spins["wf"].setValue(4.2)
    refusal = _kspace_memory.KspaceConversionMemoryError(
        dataclasses.replace(estimate, memory=low)
    )
    with patch.object(
        _kspace_memory, "validate_kspace_conversion_memory", side_effect=refusal
    ) as convert:
        tool.show_converted()
        convert.assert_called_once()
    assert len(errors) == 1
    assert graph.is_stale(uid)
    assert graph.current_revision(uid) == revision


def _reject_editor_callback(monkeypatch, manager):
    def unexpected(*args, **kwargs):
        pytest.fail("A native calculation requested an opaque tool callback")

    monkeypatch.setattr(manager._operations, "apply_editor_inputs", unexpected)


def _renamed_child(manager, parent):
    return manager._operations.submit(
        RenameOperation(name="dependent"),
        {"data": Follow(parent)},
        placement="nest",
        destination=parent,
        output_name="dependent",
    )


def _replace_scan(graph, uid, data):
    from erlab._provenance._graph import CapturedCheckpoint

    graph.replace_frames(
        [CapturedCheckpoint(uid, "replacement", data)],
        mode="independent",
        on_commit=lambda: None,
    )


def _native_copy(graph, **options):
    from erlab._provenance import ProvenanceGraph
    from erlab._provenance._document import GraphDocument

    restored = ProvenanceGraph(**options)
    GraphDocument.capture(graph).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
        reports={
            uid: report
            for uid in graph.entry_ids
            if (report := graph.tool_report(uid)) is not None
        },
    )
    return restored


@pytest.fixture(scope="module")
def headless_refresh(pytestconfig):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from erlab._provenance._document import GraphDocument
    from tests.interactive.imagetool.manager.provenance import _headless

    with ProcessPoolExecutor(
        1,
        mp_context=multiprocessing.get_context("spawn"),
    ) as worker:
        # Pytest's importlib loader can find the test helper without putting
        # the checkout on sys.path. The spawned interpreter needs it at startup.
        with pytest.MonkeyPatch.context() as patch:
            patch.syspath_prepend(pytestconfig.rootpath)
            worker.submit(_headless.block_gui).result(timeout=60)

        def run(graph, editor, views=(), source=None):
            return worker.submit(
                _headless.refresh,
                GraphDocument.capture(graph).model_dump_json(),
                {
                    key: graph.checkpoint_snapshot(key).compute()
                    for key in graph.checkpoint_ids
                },
                {
                    uid: report
                    for uid in graph.entry_ids
                    if (report := graph.tool_report(uid)) is not None
                },
                editor,
                tuple(views),
                source,
            ).result(timeout=60)

        yield run


@pytest.mark.parametrize("calculation", list(_OUTPUTS), indirect=True)
def test_run_accepted_calculation_in_detached_graph(calculation, headless_refresh):
    manager, editor, results = calculation
    tool = manager.get_childtool(editor)
    if isinstance(tool, (Fit2DTool, GoldTool)):
        tool.refit_on_source_update_check.setChecked(True)
    for uid in (editor, *results):
        manager._node_for_target(uid)._set_source_auto_update(False)
    graph = manager._operations.graph
    source = manager._node_for_target(0).uid
    scan = graph.data(graph.current_revision(source))
    updated = headless_refresh(graph, editor, results, source)
    if isinstance(tool, MeshTool):
        assert updated is None
        return
    actual = updated[next(iter(results))]
    if isinstance(tool, Fit2DTool):
        np.testing.assert_allclose(actual, [2, -2, 2])
    elif isinstance(tool, GoldTool):
        xr.testing.assert_allclose(
            actual,
            erlab.analysis.gold.correct_with_edge(
                scan * 2, updated[editor], shift_coords=False
            ),
        )
    elif isinstance(tool, KspaceTool):
        xr.testing.assert_identical(updated[editor], scan * 2)
    elif isinstance(tool, DenoiseTool):
        xr.testing.assert_allclose(
            actual, graph.tool_application(editor).operation.apply(scan * 2)
        )
    else:
        xr.testing.assert_allclose(actual, 2 * next(iter(results.values())))


@pytest.mark.parametrize("calculation", [Fit2DTool], indirect=True)
def test_refit_timeout_stops_at_the_last_iteration(calculation, monkeypatch):
    from types import SimpleNamespace

    from erlab._provenance import _fit

    manager, editor, _ = calculation
    tool = manager.get_childtool(editor)
    tool.refit_on_source_update_check.setChecked(True)
    graph = _native_copy(manager._operations.graph)
    graph.adopt_checkpoint(manager._node_for_target(0).uid, "new", tool.tool_data * 2)

    # Loading a completed curve can finish after the optimizer's timeout.
    elapsed = 0.0
    fit = _fit.fit_curve

    def load_curve(*args, **kwargs):
        nonlocal elapsed
        result = fit(*args, **kwargs)
        elapsed += 100
        return result

    monkeypatch.setattr(_fit, "time", SimpleNamespace(perf_counter=lambda: elapsed))
    monkeypatch.setattr(_fit, "fit_curve", load_curve)
    graph.refresh(editor)
    assert not graph.is_stale(editor)
    assert elapsed == 300


@pytest.mark.parametrize("reopened", [False, True])
def test_custom_fit_never_changes_other_calculations(
    manager_context, qtbot, tmp_path, reopened
):
    import os
    from unittest.mock import patch

    import lmfit

    from erlab._provenance._operations import ArithmeticOperation
    from erlab.extensions._routine import routine_processes
    from tests.interactive.imagetool.manager.provenance._headless import blocking_line

    directory = str(tmp_path)
    manager_pid = os.getpid()
    line = blocking_line(directory, manager_pid)
    with manager_context() as manager, xr.set_options(arithmetic_join="inner"):
        x = np.linspace(-1, 1, 31)
        scan = xr.DataArray(2 + x + 0.01 * x**2, coords={"x": x}, name="scan")
        tool = erlab.interactive.ftool(scan, model=lmfit.Model(line), execute=False)
        # The model holds a different alignment policy while the Manager adds arrays.
        tool.timeout_spin.setValue(10)
        index = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        editor = add_source_childtool(manager, tool, index, show=False)
        tool.refit_on_source_update_check.setChecked(True)
        if reopened:
            assert tool._run_fit()
            qtbot.wait_until(lambda: not tool._fit_running(), timeout=15000)
            saved = tmp_path / "fit.itws"
            workspace = manager._workspace_controller
            workspace.saving._save_workspace_document(saved)
            assert workspace.loading._load_workspace_file(
                saved, replace=True, associate=True, mark_dirty=False, select=False
            )
            manager.get_imagetool(index).slicer_area.replace_source_data(scan * 2)
            workspace._drain_workspace_deferred_events()

        graph = manager._operations.graph
        inputs = []
        arrays = []
        for shift in (0, 1):
            data = xr.DataArray(
                np.arange(9.0).reshape(3, 3) + 10 * shift,
                coords={"y": range(3), "x": range(shift, shift + 3)},
            )
            idx = manager.add_imagetool(
                itool(data, manager=False, execute=False), show=False
            )
            inputs.append(manager._node_for_target(idx).uid)
            arrays.append(data)
        expected = arrays[0] + arrays[1]
        op = ArithmeticOperation(symbol="+")
        (slot,) = op.input_slots()
        (tmp_path / "armed").touch()
        try:
            if reopened:
                graph.refresh(editor)
            else:
                assert tool._run_fit()
            qtbot.wait_until((tmp_path / "started").exists, timeout=15000)
            with patch.object(
                routine_processes, "run", wraps=routine_processes.run
            ) as run:
                result = manager._operations.submit(
                    op,
                    {"data": Follow(inputs[0]), slot: Follow(inputs[1])},
                    placement="detach",
                    output_name="total",
                )
                run.assert_not_called()
        finally:
            (tmp_path / "release").touch()
        qtbot.wait_until(lambda: graph.pending_request(editor) is None, timeout=15000)
        assert graph.tool_report(editor) is not None
        assert not graph.is_stale(editor)
        xr.testing.assert_identical(
            graph.data(graph.current_revision(result)), expected
        )
        xr.testing.assert_identical(graph.data(graph.refresh(result)), expected)
        evaluations = (tmp_path / "evaluations").read_text().splitlines()
        assert evaluations
        assert str(manager_pid) not in evaluations


def test_refit_checks_expression_approval_before_reading_and_publishing(
    manager_context, qtbot, gold, monkeypatch
):
    from concurrent.futures import CancelledError

    from erlab._provenance._graph import Installation
    from erlab.analysis.fit import _serialization
    from erlab.interactive._code_trust import (
        issue_complete_execution_capability,
        trusted_location_document_trust,
        untrusted_document_trust,
    )

    def authorize(entries):
        return issue_complete_execution_capability(trust, entries)[1]

    with manager_context() as manager:
        tool, scan = _curve_tool(Fit1DTool, gold)
        tool._params["c0"].set(expr="2 * c1")
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        editor = add_source_childtool(manager, tool, 0, show=False)
        tool.refit_on_source_update_check.setChecked(True)
        assert tool._run_fit()
        qtbot.wait_until(lambda: not tool._fit_running(), timeout=10000)
        jobs = []
        graph = _native_copy(
            manager._operations.graph,
            authorize=authorize,
            schedule_tool=lambda request, run: jobs.append((request, run)),
        )
        graph.adopt_checkpoint(manager._node_for_target(0).uid, "changed", scan * 3)
        before = graph.current_revision(editor)
        report = graph.tool_report(editor)
        trust = untrusted_document_trust()
        with monkeypatch.context() as patch:
            patch.setattr(
                _serialization,
                "deserialize_dataset",
                lambda *_: pytest.fail("unapproved fit"),
            )
            with pytest.raises(CancelledError):
                graph.refresh(editor)
        assert not jobs

        def revoke():
            nonlocal trust
            trust = untrusted_document_trust()

        for phase in ("worker", "review"):
            trust = trusted_location_document_trust()
            graph.refresh(editor)
            request, run = jobs.pop()
            run()
            with monkeypatch.context() as patch:
                if phase == "worker":
                    revoke()
                else:
                    patch.setattr(
                        graph,
                        "_install",
                        lambda updates: contextlib.nullcontext(
                            Installation(review=revoke)
                        ),
                    )
                graph.finish_worker(request)
            assert graph.current_revision(editor) == before
            xr.testing.assert_identical(graph.tool_report(editor), report)
            assert graph.is_stale(editor)

        # The operation contains the constraint. A refit must not read the old report.
        (name,) = report.data_vars
        blob = report[name]
        reads = []
        graph.reencode_tool_report(
            editor, name, blob.values.tobytes(), _delayed_scan(blob, reads=reads)
        )
        trust = trusted_location_document_trust()
        graph.refresh(editor)
        request, run = jobs.pop()
        run()
        graph.finish_worker(request)
        assert not reads
        x = scan.x.values + 2
        expected = (3 * scan.values @ x) / (x @ x)
        np.testing.assert_allclose(
            graph.data(graph.current_revision(editor)), expected * x
        )


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_sparse_refit_preserves_gaps_ranges_and_constraints(
    manager_context, qtbot, tmp_path
):
    with manager_context() as manager:
        source, scan, _ = _open_fit_scan(manager, tmp_path)
        model = erlab.analysis.fit.models.PolynomialModel(degree=1)
        tool = erlab.interactive.ftool(scan, model=model, execute=False)
        editor = add_source_childtool(manager, tool, source, show=False)
        for i in (0, 2):
            tool._set_current_index(i)
            if i == 2:
                tool.domain_min_line.setValue(0)
                tool._params["c1"].set(value=1.0, max=1.5)
            assert tool._run_fit()
            qtbot.wait_until(lambda: not tool._fit_running(), timeout=10000)
        tool.refit_on_source_update_check.setChecked(True)
        tool._set_current_index(1)
        key = tool._parameter_output_id(tool.Output.PARAMETER_VALUES, "c1")
        view = manager._node_uid_from_window(
            tool._launch_output_imagetool(output_id=key)
        )
        graph = _native_copy(manager._operations.graph)
        _replace_scan(graph, manager._node_for_target(source).uid, 2 * scan)
        assert graph.refresh(view) is not None
        np.testing.assert_allclose(
            graph.data(graph.current_revision(view)), [2.0, np.nan, 1.5], rtol=1e-5
        )
        from erlab.analysis.fit._serialization import deserialize_dataset

        report = deserialize_dataset(
            graph.tool_report(editor)[tool._PERSISTED_FIT_RESULT_VAR]
        )
        np.testing.assert_array_equal(report[tool._PERSISTED_FIT_INDEX_DIM], [0, 2])
        np.testing.assert_allclose(report[tool._FIT_RANGE_MIN_COORD], [-1, 0])


def _fit_rows(manager, qtbot, scan, source):
    tool = erlab.interactive.ftool(
        scan, model=erlab.analysis.fit.models.PolynomialModel(degree=1), execute=False
    )
    editor = add_source_childtool(manager, tool, source, show=False)
    # This exercises publication across many rows, independent of fit speed.
    tool.timeout_spin.setValue(10)
    tool._set_current_index(0)
    tool._run_fit_2d("up")
    qtbot.wait_until(lambda: not tool._fit_2d_sequence_active(), timeout=30000)
    key = tool._parameter_output_id(tool.Output.PARAMETER_VALUES, "c1")
    output = manager._node_uid_from_window(tool._launch_output_imagetool(output_id=key))
    assert output is not None
    return editor, output


def _open_file_scan(manager, tmp_path, scan):
    from erlab._provenance._model import FileDataSelection

    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    source = manager.add_imagetool(
        itool(
            scan,
            manager=False,
            execute=False,
            file_path=path,
            load_func=(
                xr.load_dataarray,
                {"engine": "h5netcdf"},
                FileDataSelection(kind="dataarray"),
            ),
        ),
        show=False,
    )
    return source, scan, path


def _open_fit_scan(manager, tmp_path):
    x = np.linspace(-1, 1, 21)
    scan = xr.DataArray(
        [1 + x, 2 + x, 3 + x], coords={"y": [1, 2, 3], "x": x}, name="scan"
    )
    return _open_file_scan(manager, tmp_path, scan)


@pytest.mark.parametrize(
    "name", ["goldtool", "restool", "ftool", "dtool", "dntool", "meshtool", "ktool"]
)
def test_tool_launch_uses_the_committed_scan(manager_context, monkeypatch, name):
    scan = xr.DataArray(
        np.arange(30.0).reshape(5, 6),
        coords={"alpha": np.arange(5.0), "eV": np.arange(6.0)},
        name="scan",
    )
    with manager_context() as manager:
        index = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        node = manager._node_for_target(index)
        manager._operations.observe(node)
        area = node.slicer_area
        # Neither the tentative plot values nor the window's cached frame
        # can supply a constructor whose input will follow this revision.
        area.apply_func(lambda data: data + 100, preview=True)
        monkeypatch.setattr(area, "_accepted_data_for_dims", lambda _dims: scan + 10)
        monkeypatch.setattr(
            area.array_slicer,
            "xslice",
            lambda *args: pytest.fail("Recomputed the plot selection"),
        )
        received = []
        monkeypatch.setattr(
            erlab.interactive, name, lambda data, **kwargs: received.append(data)
        )
        monkeypatch.setattr(area, "add_tool_window", lambda widget: None)
        target = area if name in {"ktool", "meshtool"} else area.main_image
        getattr(target, f"open_in_{name}")()
        (actual,) = received
        expected = scan.T if name in {"dtool", "dntool"} else scan
        xr.testing.assert_identical(actual, expected)


def test_calculation_uses_the_accepted_input_after_window_cache_changes(
    manager_context, monkeypatch
):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        index = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        source = manager._node_for_target(index)
        operations = manager._operations
        operations.observe(source)
        graph = operations.graph
        accepted = graph.current_revision(source.uid)
        monkeypatch.setattr(source, "_snapshot_token", "another-view")
        monkeypatch.setattr(source, "_source_snapshot_token", "another-view")
        monkeypatch.setattr(source, "_window_data", lambda *a, **kw: scan + 100)

        child = _renamed_child(manager, source.uid)

        xr.testing.assert_identical(_value(graph, child), scan.rename("dependent"))
        assert graph.current_revision(source.uid) == accepted


def test_rename_reads_the_graph_input(manager_context, tmp_path, monkeypatch):
    with manager_context() as manager:
        index, scan, _ = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        manager._operations.observe(source)
        graph = manager._operations.graph
        before = graph.current_revision(source.uid)
        store = manager._operations.revisions
        original = store._captured_data

        def substitute(revision):
            data = original(revision)
            if revision != before:
                return data.copy(data=np.full_like(data, 999.0))
            return data

        monkeypatch.setattr(store, "_captured_data", substitute)
        source.name = "renamed"
        assert graph.current_revision(source.uid) != before
        xr.testing.assert_identical(
            graph.data(graph.current_revision(source.uid)), scan.rename("renamed")
        )


def test_window_title_observes_accepted_name(manager_context, tmp_path):
    with manager_context() as manager:
        index, _, _ = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        graph = manager._operations.graph
        manager._operations.observe(source)
        events = []

        def observe(_title):
            events.append(graph.data(graph.current_revision(source.uid)).name)

        source.imagetool.windowTitleChanged.connect(observe)
        try:
            source.name = "renamed"
        finally:
            source.imagetool.windowTitleChanged.disconnect(observe)
        assert events
        assert set(events) == {"renamed"}


@pytest.mark.parametrize("filtered", [False, True])
def test_rename_hidden_recorded_source(
    manager_context, tmp_path, monkeypatch, filtered
):
    from erlab._provenance._revisions import _RevisionCheckpointSource

    reads = []
    read = _RevisionCheckpointSource.read_data

    def read_data(self, **kwargs):
        reads.append(self.group_path)
        return read(self, **kwargs)

    with manager_context() as manager:
        index, scan, _ = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        uid = source.uid
        manager._operations.observe(source)
        expected = scan
        if filtered:
            operation = BoxcarFilterOperation(size={"x": 3})
            source.slicer_area.apply_filter_operation(operation)
            expected = operation.apply(scan)
        source.imagetool.hide()
        workspace = manager._workspace_controller
        path = tmp_path / "rename.itws"
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(uid)
        assert node.imagetool is None
        with monkeypatch.context() as patch:
            patch.setattr(_RevisionCheckpointSource, "read_data", read_data)
            node.name = "first"
            node.name = "accepted"
            manager._flush_idle_work(force=True)
        assert node.imagetool is None
        assert not reads
        workspace.saving._save_workspace_document(path)
        assert node.imagetool is None
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        xr.testing.assert_identical(
            graph.data(graph.source_revision(uid)), scan.rename("accepted")
        )
        _check_layout(manager, [uid], expected.rename("accepted"))
        assert not manager.get_imagetool(uid).isVisible()


def test_transpose_reopened_linked_windows(linked_scans, tmp_path):
    manager, nodes, scan = linked_scans
    uids = [node.uid for node in nodes]
    workspace = manager._workspace_controller
    for node in nodes:
        node.imagetool.hide()
    path = tmp_path / "hidden.itws"
    workspace.saving._save_workspace_document(path)
    assert workspace.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    first = manager.get_imagetool(uids[0]).slicer_area
    assert manager._node_for_target(uids[1]).imagetool is None
    first.swap_axes(0, 1)
    _check_layout(manager, uids, scan, swapped=True)
    manager.get_imagetool(uids[2]).slicer_area.undo()
    _check_layout(manager, uids, scan)
    assert not manager.get_imagetool(uids[1]).isVisible()


def test_linked_layout_skips_unrelated_history(linked_scans):
    manager, nodes, scan = linked_scans
    first, second, other = (node.slicer_area for node in nodes)
    first.swap_axes(0, 1)
    other.flush_history()
    second.undo()
    _check_layout(manager, [node.uid for node in nodes[:2]], scan)
    _check_layout(manager, [nodes[2].uid], scan, swapped=True)
    assert not other.redoable


@pytest.mark.parametrize("restore", [False, True])
def test_view_order_keeps_the_same_calculation(manager_context, tmp_path, restore):
    with manager_context() as manager:
        index, scan, _ = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        uid = _renamed_child(manager, source.uid)
        graph = manager._operations.graph
        graph.set_auto(uid, enabled=restore)
        before = graph.current_revision(source.uid), graph.current_revision(uid)
        area = source.slicer_area

        def check(view):
            xr.testing.assert_identical(area.data, view)
            assert (
                graph.current_revision(source.uid),
                graph.current_revision(uid),
            ) == before
            assert not graph.is_stale(uid)
            assert graph.auto_enabled(uid) == restore
            xr.testing.assert_identical(source.current_public_data(), scan)
            xr.testing.assert_identical(_value(graph, source.uid), scan)

        if restore:
            original = area.state
            other = manager.duplicate_imagetool(index)
            donor = manager.get_imagetool(other).slicer_area
            donor.transpose_main_image()
            area.state = donor.state
            check(scan.T)
            area.state = original
            check(scan)
        else:
            area.transpose_main_image()
            check(scan.T)
            area.undo()
            check(scan)
            area.redo()
            check(scan.T)


def test_linked_undo_after_watch_changes_grid(manager_context):
    scan = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        coords={"x": [0, 1, 2, 3], "y": np.arange(5)},
    )
    incoming = (scan + 20).assign_coords(x=[0, 1, 2, 4]).rename("b")
    with manager_context() as manager:
        manager._data_watched_update("a", "first", scan.rename("a"))
        manager._data_watched_update("b", "second", scan.rename("b"))
        manager.link_imagetools(0, 1)
        first, second = (manager._node_for_target(i) for i in (0, 1))
        for node in first, second:
            manager._operations.observe(node)
        first.slicer_area.transpose_main_image()
        assert second.slicer_area.array_slicer.physical_dims == scan.T.dims
        manager._data_watched_update("b", "second", incoming)
        second.slicer_area.undo()
        for node, expected in ((first, scan.rename("a")), (second, incoming)):
            xr.testing.assert_identical(node.current_public_data(), expected)
            xr.testing.assert_identical(
                _value(manager._operations.graph, node.uid), expected
            )


def test_managed_transpose_restores_annotations_on_undo(manager_context, tmp_path):
    with manager_context() as manager:
        index, scan, _ = _open_fit_scan(manager, tmp_path)
        area = manager.get_imagetool(index).slicer_area
        plot = area.main_image
        plot.set_guidelines(3)
        plot.add_roi()
        area.swap_axes(0, 1)
        assert not plot.is_guidelines_visible
        assert not plot._roi_list
        area.undo()
        assert plot.is_guidelines_visible
        assert len(plot._roi_list) == 1
        xr.testing.assert_identical(area.displayed_data, scan)
        area.redo()
        assert not plot.is_guidelines_visible
        assert not plot._roi_list


@pytest.mark.parametrize("linked", [False, True])
def test_untracked_transpose_does_not_capture_the_whole_scan(manager_context, linked):
    import dask.array as da
    from dask.callbacks import Callback

    scan = xr.DataArray(da.zeros((8, 8, 20), chunks=(2, 2, 1)), dims=("x", "y", "z"))
    with manager_context() as manager:
        tool = erlab.interactive.imagetool.ImageTool(scan, auto_compute=False)
        manager.add_imagetool(tool, show=False)
        if linked:
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(scan, auto_compute=False),
                show=False,
            )
            manager.link_imagetools(0, 1)
        blocks = []
        with Callback(pretask=lambda key, *_: blocks.append(key)):
            tool.slicer_area.swap_axes(0, 1)
            tool.slicer_area.undo()
        # A central slice never includes a corner block.
        assert not any(isinstance(k, tuple) and k[1:] == (0, 0, 0) for k in blocks)
        assert tool.slicer_area.displayed_data.dims == scan.dims
        assert not manager._operations.graph.entry_ids


@pytest.mark.parametrize("nonuniform", [False, True], ids=["1d", "nonuniform"])
def test_linked_spectra_swap_together(manager_context, nonuniform):
    scan = xr.DataArray(np.arange(11.0), coords={"x": np.arange(11)})
    if nonuniform:
        scan = scan.expand_dims(y=5)
    other = scan.assign_coords(x=scan.x**2) if nonuniform else scan
    with manager_context() as manager:
        for data in (scan, other):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        manager.link_imagetools(0, 1)
        first, second = (manager.get_imagetool(i).slicer_area for i in (0, 1))
        before = first.array_slicer.physical_dims
        observed = []

        def capture():
            observed.append(
                (second.array_slicer.physical_dims, first.undoable, second.undoable)
            )

        first.sigDisplayedLayoutChanged.connect(capture)
        first.transpose_main_image()
        assert observed == [(before[::-1], True, True)]
        second.undo()
        assert (
            first.array_slicer.physical_dims
            == second.array_slicer.physical_dims
            == before
        )
        assert not manager._operations.graph.entry_ids


@pytest.fixture
def linked_scans(manager_context, tmp_path):
    with manager_context() as manager:
        indices = []
        nodes = []
        for k in range(3):
            folder = tmp_path / str(k)
            folder.mkdir()
            index, scan, _ = _open_fit_scan(manager, folder)
            node = manager._node_for_target(index)
            manager._operations.observe(node)
            nodes.append(node)
            indices.append(index)
        manager.link_imagetools(*indices)
        yield manager, nodes, scan


def _check_layout(manager, uids, expected, *, swapped=False):
    graph = manager._operations.graph
    for uid in uids:
        manager.get_imagetool(uid)
        area = manager._node_for_target(uid).slicer_area
        xr.testing.assert_identical(area.data, expected.T if swapped else expected)
        xr.testing.assert_identical(area.displayed_data, expected)
        xr.testing.assert_identical(graph.data(graph.current_revision(uid)), expected)


@pytest.mark.parametrize("action", ["transpose", "undo", "redo"])
def test_linked_layout_save_from_first_signal(
    linked_scans, action, qtbot, tmp_path, monkeypatch
):
    manager, nodes, scan = linked_scans
    uids = [node.uid for node in nodes]
    area = nodes[0].slicer_area
    area.set_index(1, 4)
    area.set_bin(1, 3)
    if action != "transpose":
        area.transpose_act.trigger()
    if action == "redo":
        area.undo_act.trigger()
    expected = scan if action == "undo" else scan.transpose()
    saved = tmp_path / "linked.itws"
    workspace = manager._workspace_controller
    monkeypatch.setattr(workspace, "_workspace_save_dialog", lambda **kw: saved)
    observed = []
    history = []
    finished = []

    def save(*_):
        if not observed:
            observed.extend(node.slicer_area.data.copy() for node in nodes)
            history.extend(node.slicer_area.redoable for node in nodes)
            workspace.save(native=False, on_finished=finished.append)

    signals = (
        area.sigDisplayedLayoutChanged,
        area.sigSourceDataReplaced,
        area.sigDataChanged,
    )
    for signal in signals:
        signal.connect(save)
    try:
        getattr(area, action + "_act").trigger()
        qtbot.wait_until(lambda: bool(finished))
    finally:
        for signal in signals:
            signal.disconnect(save)
    assert finished == [True]
    _wait_for_workspace_cleanup(qtbot, workspace)
    _check_layout(manager, uids, scan, swapped=action != "undo")
    assert workspace.loading._load_workspace_file(
        saved, replace=True, associate=True, mark_dirty=False, select=False
    )
    _check_layout(manager, uids, scan, swapped=action != "undo")
    for value in observed:
        xr.testing.assert_identical(value, expected)
    assert history == [action == "undo"] * len(nodes)
    for uid in uids:
        slicer = manager._node_for_target(uid).slicer_area.array_slicer
        axis = slicer.physical_dims.index("x")
        assert slicer.get_indices(0)[axis] == 4
        assert slicer.get_bins(0)[axis] == 3


@pytest.mark.parametrize("history", [False, True])
def test_nested_linked_transpose_keeps_both_commands(linked_scans, history):
    manager, nodes, scan = linked_scans
    uids = [node.uid for node in nodes]
    first, second, last = [node.slicer_area for node in nodes]
    called = []

    def again(*_):
        if not called:
            called.append(True)
            second.transpose_act.trigger()

    signals = (
        (second.sigHistoryChanged,)
        if history
        else (
            first.sigDisplayedLayoutChanged,
            first.sigSourceDataReplaced,
            first.sigDataChanged,
        )
    )
    for signal in signals:
        signal.connect(again)
    try:
        first.transpose_act.trigger()
    finally:
        for signal in signals:
            signal.disconnect(again)
    assert called
    _check_layout(manager, uids, scan)
    last.undo_act.trigger()
    _check_layout(manager, uids, scan, swapped=True)
    assert first.redoable
    first.redo_act.trigger()
    _check_layout(manager, uids, scan)


@pytest.mark.parametrize("undo", [False, True])
def test_linked_transpose_rejects_the_last_window(linked_scans, monkeypatch, undo):
    manager, nodes, scan = linked_scans
    first = nodes[0].slicer_area
    if undo:
        first.swap_axes(0, 1)
    operations = manager._operations
    uids = [node.uid for node in nodes]
    previous = [operations.graph.current_revision(uid) for uid in uids]
    observed = []
    installed = []
    for node in nodes:
        area = node.slicer_area
        area.sigDisplayedLayoutChanged.connect(lambda: observed.append(True))
        target = area if undo else area.array_slicer
        method = "_apply_history_entry" if undo else "swap_axes"
        original = getattr(target, method)

        def reject(*args, original=original, uid=node.uid, **kwargs):
            original(*args, **kwargs)
            installed.append(uid)
            if len(installed) == len(nodes):
                raise ValueError("reject last window")

        monkeypatch.setattr(target, method, reject)
    action = first.undo if undo else first.transpose_main_image
    with pytest.raises(ValueError, match="reject last window"):
        action()
    assert set(installed) == set(uids)
    assert not observed
    assert all(node.slicer_area.undoable == undo for node in nodes)
    assert all(not node.slicer_area.redoable for node in nodes)
    assert previous == [operations.graph.current_revision(uid) for uid in uids]
    _check_layout(manager, uids, scan, swapped=undo)


@pytest.mark.parametrize("action", ["rename", "transpose", "twice"])
def test_layout_from_reload_observer(manager_context, tmp_path, action):
    with manager_context() as manager:
        index, scan, path = _open_fit_scan(manager, tmp_path)
        node = manager._node_for_target(index)
        child = _renamed_child(manager, node.uid)
        area = node.slicer_area
        called = []

        def edit(*_):
            if called:
                return
            called.append(True)
            if action == "rename":
                manager.rename_imagetool(index, "edited")
            else:
                area.transpose_act.trigger()
                if action == "twice":
                    area.transpose_act.trigger()

        updated = scan + 10
        updated.to_netcdf(path, engine="h5netcdf")
        area.sigSourceDataReplaced.connect(edit)
        try:
            assert manager._operations.update(child, reload=True)
        finally:
            area.sigSourceDataReplaced.disconnect(edit)
        assert called
        expected = updated.rename("edited") if action == "rename" else updated
        swapped = action == "transpose"
        _check_layout(manager, [node.uid], expected, swapped=swapped)
        if action != "rename":
            area.undo_act.trigger()
            _check_layout(manager, [node.uid], expected, swapped=not swapped)
            area.redo_act.trigger()
            _check_layout(manager, [node.uid], expected, swapped=swapped)


@pytest.mark.parametrize("save", ["new", "clean", "dirty"])
def test_save_from_first_source_notification(
    manager_context, qtbot, tmp_path, monkeypatch, save
):
    from tests.interactive.imagetool.manager.helpers import select_child_tool

    with manager_context() as manager:
        index, scan, path = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        child = _renamed_child(manager, source.uid)
        uids = source.uid, child
        workspace = manager._workspace_controller
        saved = tmp_path / "reload.itws"
        monkeypatch.setattr(workspace, "_workspace_save_dialog", lambda **kw: saved)
        if save != "new":
            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
            _wait_for_workspace_cleanup(qtbot, workspace)
        manager.tree_view.clearSelection()
        select_child_tool(manager, child)
        if save == "dirty":
            (scan + 5).to_netcdf(path, engine="h5netcdf")
            manager.reload_selected()

        observed = []
        finished = []

        def save_now(_data):
            graph = manager._operations.graph
            observed.append(tuple(graph.current_revision(k) for k in uids))
            workspace.save(native=False, on_finished=finished.append)

        source.slicer_area.sigSourceDataReplaced.connect(save_now)
        (scan + 10).to_netcdf(path, engine="h5netcdf")
        manager.reload_selected()
        qtbot.wait_until(lambda: bool(finished))
        assert finished == [True]
        _wait_for_workspace_cleanup(qtbot, workspace)
        graph = manager._operations.graph
        accepted = tuple(graph.current_revision(k) for k in uids)
        assert workspace.loading._load_workspace_file(
            saved, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        for uid, name in zip(uids, ("scan", "dependent"), strict=True):
            expected = (scan + 10).rename(name)
            manager.get_imagetool(uid)
            xr.testing.assert_identical(
                manager._node_for_target(uid).current_public_data(), expected
            )
            xr.testing.assert_identical(
                graph.data(graph.current_revision(uid)), expected
            )
            assert not graph.is_stale(uid)
        assert observed == [accepted]


@pytest.mark.parametrize("accept", [False, True])
def test_save_while_installing_waits_for_all_results(
    manager_context, qtbot, tmp_path, monkeypatch, accept
):
    from tests.interactive.imagetool.manager.helpers import select_child_tool

    with manager_context() as manager:
        index, scan, path = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        child = _renamed_child(manager, source.uid)
        controller = manager._workspace_controller
        saved = tmp_path / "interrupted.itws"
        monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **kw: saved)
        manager.tree_view.clearSelection()
        select_child_tool(manager, child)
        requested = []
        finished = []
        errors = []
        operations = manager._operations
        install = operations._install_row

        def interrupt(*args, **kwargs):
            install(*args, **kwargs)
            if not requested:
                requested.append(
                    controller.save_as(native=False, on_finished=finished.append)
                )
                if not accept:
                    raise RuntimeError("rejected after requesting save")

        monkeypatch.setattr(operations, "_install_row", interrupt)
        monkeypatch.setattr(operations.graph, "_update_failed", errors.append)
        (scan + 10).to_netcdf(path, engine="h5netcdf")
        nodes = source, manager._node_for_target(child)
        observed = []

        def record(*_args):
            observed.append(
                tuple(
                    (
                        operations.graph.current_revision(node.uid),
                        node.current_public_data().item(0),
                    )
                    for node in nodes
                )
            )

        signals = (
            manager.tree_view._model.dataChanged,
            source.slicer_area.sigViewOptionChanged,
            source.slicer_area.sigIndexChanged,
            source.slicer_area.sigTwinChanged,
        )
        for signal in signals:
            signal.connect(record)
        manager.reload_selected()
        for signal in signals:
            signal.disconnect(record)
        qtbot.wait_until(lambda: bool(finished))
        assert requested == finished == [True]
        if accept:
            expected = tuple(
                (operations.graph.current_revision(node.uid), scan.item(0) + 10)
                for node in nodes
            )
            assert set(observed) == {expected}
        else:
            assert not observed
        assert len(errors) == int(not accept)
        _wait_for_workspace_cleanup(qtbot, controller)
        assert controller.loading._load_workspace_file(
            saved, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        for uid, name in ((source.uid, "scan"), (child, "dependent")):
            expected = (scan + 10 if accept else scan).rename(name)
            manager.get_imagetool(uid)
            xr.testing.assert_identical(
                manager._node_for_target(uid).current_public_data(), expected
            )
            xr.testing.assert_identical(
                graph.data(graph.current_revision(uid)), expected
            )


def test_filtered_reload_draws_each_result_once(manager_context, tmp_path, monkeypatch):
    from tests.interactive.imagetool.manager.helpers import select_child_tool

    with manager_context() as manager:
        index, scan, path = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        area = source.slicer_area
        operation = BoxcarFilterOperation(size={"x": 3})
        area.apply_filter_operation(operation)
        child = _renamed_child(manager, source.uid)
        manager.tree_view.clearSelection()
        select_child_tool(manager, child)
        image = area.main_image.slicer_data_items[0]
        fetch = image.fetch_new_data
        reads = []

        def read():
            result = fetch()
            reads.append(result[1])
            return result

        monkeypatch.setattr(image, "fetch_new_data", read)
        for offset in (1, 2, 3):
            updated = scan + offset
            updated.to_netcdf(path, engine="h5netcdf")
            manager.reload_selected()
            expected = operation.apply(updated)
            assert len(reads) == 1
            np.testing.assert_allclose(reads.pop(), expected.values.T)
            xr.testing.assert_allclose(
                manager._node_for_target(child).current_public_data(), expected
            )


@pytest.mark.parametrize("failure", [1, 2, 3])
def test_rejected_installation_keeps_image_history(
    manager_context, tmp_path, monkeypatch, failure
):
    from tests.interactive.imagetool.manager.helpers import select_child_tool

    with manager_context() as manager:
        index, scan, path = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        source.slicer_area.apply_filter_operation(BoxcarFilterOperation(size={"x": 3}))
        leaves = [_renamed_child(manager, source.uid) for _ in range(2)]
        areas = [
            source.slicer_area,
            *(manager._node_for_target(uid).slicer_area for uid in leaves),
        ]
        source.slicer_area.transpose_main_image()
        accepted = source.slicer_area._accepted_filter_data
        public = source.current_public_data()
        areas[-1].add_cursor(color="cyan")
        centers = [list(area.current_indices) for area in areas]
        signals = []
        for area in areas:
            area.set_index(0, 0)
            area.set_index(1, 0)
            area.undo()
            assert area.undoable
            assert area.redoable
            area.sigSourceDataReplaced.connect(signals.append)

        def image(area):
            return area.main_image.slicer_data_items[area.current_cursor].image

        before = [image(area).copy() for area in areas]
        during = []
        manager.tree_view.clearSelection()
        for uid in leaves:
            select_child_tool(manager, uid)
        (scan + 10).to_netcdf(path, engine="h5netcdf")
        install = manager._operations._install_row

        def fail(*args, **kwargs):
            install(*args, **kwargs)
            during.append([image(area) for area in areas])
            if len(during) == failure:
                raise RuntimeError("failed to install")

        monkeypatch.setattr(manager._operations, "_install_row", fail)
        errors = []
        monkeypatch.setattr(manager._operations.graph, "_update_failed", errors.append)
        manager.reload_selected()
        (error,) = errors
        assert isinstance(error, RuntimeError)
        assert str(error) == "failed to install"
        assert len(during) == failure
        for frame in during:
            for displayed, original in zip(frame, before, strict=True):
                np.testing.assert_array_equal(displayed, original)
        xr.testing.assert_identical(source.current_public_data(), public)
        assert np.shares_memory(
            accepted.data, source.slicer_area._accepted_filter_data.data
        )
        for area, original, center in zip(areas, before, centers, strict=True):
            np.testing.assert_array_equal(image(area), original)
            assert area.undoable
            assert area.redoable
            area.redo()
            assert area.current_indices[1] == 0
            area.undo()
            area.undo()
            assert list(area.current_indices) == center
        assert not signals


def _reload_independent_result(manager, qtbot, monkeypatch, uid):
    from tests.interactive.imagetool.manager.helpers import select_child_tool

    graph = manager._operations.graph
    previous = graph.current_revision(uid)
    scheduled = []
    schedule = graph._schedule_tool

    def submit(request, run):
        scheduled.append(request.entry_id)
        return schedule(request, run)

    with monkeypatch.context() as patch:
        patch.setattr(graph, "_schedule_tool", submit)
        manager.tree_view.clearSelection()
        select_child_tool(manager, uid)
        manager.reload_selected()
        qtbot.wait_until(lambda: graph.current_revision(uid) != previous, timeout=20000)
    assert scheduled == [uid]
    return graph.data(graph.current_revision(uid))


@pytest.mark.parametrize("worker_first", [False, True])
def test_independent_reload_keeps_all_selected_results(
    manager_context, qtbot, monkeypatch, tmp_path, worker_first
):
    from tests.interactive.imagetool.manager.helpers import select_child_tool

    with manager_context() as manager:
        tool, scan = _output_tool(DenoiseTool, None, None)
        source, _, path = _open_file_scan(manager, tmp_path, scan)
        editor = add_source_childtool(manager, tool, source, show=False)
        tool.size_check.setChecked(False)
        _calculate(tool, qtbot, monkeypatch)
        window = tool._launch_output_imagetool(output_id=tool.Output.RESULT)
        view = manager._node_uid_from_window(window)
        dependent = _renamed_child(manager, manager._node_for_target(source).uid)
        graph = manager._operations.graph
        original = {uid: graph.current_revision(uid) for uid in graph.entry_ids}
        # Only the resampled grid loses coordinates.
        extra = scan.isel(beta=[-1]).assign_coords(beta=[5.0])
        extended = xr.concat([scan, extra], dim="beta")
        extended.to_netcdf(path, engine="h5netcdf")
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda resets: "new",
        )
        manager.tree_view.clearSelection()
        for uid in (view, dependent) if worker_first else (dependent, view):
            select_child_tool(manager, uid)
        insertions = []
        manager.tree_view.model().rowsInserted.connect(
            lambda *_: insertions.append(set(graph.entry_ids) - original.keys())
        )
        manager.reload_selected()
        qtbot.wait_until(lambda: graph.pending_request(editor) is None)
        for uid, revision in original.items():
            assert graph.current_revision(uid) == revision
        opened = {
            graph.data(graph.current_revision(uid)).name: uid
            for uid in set(graph.entry_ids) - original.keys()
        }
        assert set(opened) == {"scan_denoised", "dependent"}
        assert insertions == [set(opened.values())] * 2
        assert all(manager.get_imagetool(uid).isVisible() for uid in opened.values())
        new = opened["scan_denoised"]
        assert not graph.followed_entries(new)
        manager.remove_imagetool(source)
        controller = manager._workspace_controller
        saved = tmp_path / "independent.itws"
        controller.saving._save_workspace_document(saved)
        assert controller.loading._load_workspace_file(
            saved, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        assert editor not in graph
        latest = extended + 7
        latest.to_netcdf(path, engine="h5netcdf")
        result = _reload_independent_result(manager, qtbot, monkeypatch, new)
        expected = erlab.analysis.image.ml.denoise(
            latest, resize=(8, 10), along="beta", tta=False, restore_size=False
        )
        xr.testing.assert_allclose(result, expected)
        _check_export(manager, monkeypatch, new, expected)


def test_reload_checks_the_resampled_grid_after_denoising(
    manager_context, qtbot, monkeypatch, accept_dialog, tmp_path
):
    from erlab._provenance._document import GraphDocument
    from tests.interactive.imagetool.manager.helpers import select_child_tool

    with manager_context() as manager:
        tool, scan = _output_tool(DenoiseTool, None, None)
        source, _, path = _open_file_scan(manager, tmp_path, scan)
        editor = add_source_childtool(manager, tool, source, show=False)
        tool.size_check.setChecked(False)
        _calculate(tool, qtbot, monkeypatch)
        window = tool._launch_output_imagetool(output_id=tool.Output.RESULT)
        view = manager._node_uid_from_window(window)
        area = window.slicer_area
        area.set_index(0, 1)
        area.set_index(1, 2)
        graph = manager._operations.graph
        original = GraphDocument.capture(graph)
        grid = area.displayed_data.copy(deep=True)
        # The source keeps every angle. The denoised image has new pixel centers.
        extra = scan.isel(beta=[-1]).assign_coords(beta=[5.0])
        xr.concat([scan, extra], dim="beta").to_netcdf(path, engine="h5netcdf")
        manager.tree_view.clearSelection()
        select_child_tool(manager, view)
        accept_dialog(manager.reload_selected, accept_call=lambda box: box.reject())
        qtbot.wait_until(lambda: graph.pending_request(editor) is None)
        assert GraphDocument.capture(graph) == original
        assert list(area.array_slicer.get_indices(0)) == [1, 2]
        xr.testing.assert_identical(area.displayed_data, grid)


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_open_reloaded_edge_separately_keeps_original_fit(
    manager_context, qtbot, gold, accept_dialog, tmp_path, monkeypatch
):
    from tests.interactive.imagetool.manager.helpers import select_child_tool

    reference = gold.rename("reference")
    sample = (2 * reference).rename("sample")
    with manager_context() as manager:
        target = manager.add_imagetool(
            itool(sample, manager=False, execute=False), show=False
        )
        source, _, path = _open_file_scan(manager, tmp_path, reference)
        tool = GoldTool(reference, data_corr=sample)
        tool.set_script_inputs(
            (ScriptInput(name="data"), ScriptInput(name="data_corr")),
            primary_input="data",
        )
        editor = manager.add_childtool(
            tool,
            script_inputs={"data": source, "data_corr": target},
            parent=target,
            show=False,
        )
        _fit_reference(tool, qtbot)
        tool.open_edge_itool()
        (edge,) = manager._child_node(editor)._childtool_indices
        tool.refit_on_source_update_check.setChecked(True)
        manager.remove_imagetool(source)
        graph = manager._operations.graph
        revisions = {key: graph.current_revision(key) for key in graph.entry_ids}
        report = graph.tool_report(editor)
        coefficients = graph.data(revisions[editor])
        original = tool.edge.copy(deep=True)
        replacement = reference.assign_coords(alpha=reference.alpha + 0.125)
        replacement.to_netcdf(path, engine="h5netcdf")
        manager.tree_view.clearSelection()
        select_child_tool(manager, edge)
        # Open as New is the default action on a changed grid.
        accept_dialog(manager.reload_selected, timeout=20)
        qtbot.wait_until(lambda: graph.pending_request(editor) is None)
        (new,) = set(graph.entry_ids) - revisions.keys()

        def check():
            current = manager._operations.graph
            for key, revision in revisions.items():
                assert current.current_revision(key) == revision
                assert not current.is_stale(key)
            xr.testing.assert_identical(current.tool_report(editor), report)
            xr.testing.assert_identical(current.data(revisions[editor]), coefficients)
            restored = manager.get_childtool(editor)
            restored._flush_restore_work()
            xr.testing.assert_identical(restored.tool_data, reference)
            xr.testing.assert_identical(restored.edge, original)
            result = current.data(current.current_revision(new))
            np.testing.assert_array_equal(result.alpha, replacement.alpha)
            assert not current.followed_entries(new)

        check()
        controller = manager._workspace_controller
        saved = tmp_path / "two-edges.itws"
        controller.saving._save_workspace_document(saved)
        assert controller.loading._load_workspace_file(
            saved, replace=True, associate=True, mark_dirty=False, select=False
        )
        check()
        manager.remove_imagetool(target)
        graph = manager._operations.graph
        assert editor not in graph
        previous = graph.current_revision(new)
        edge = graph.data(previous)
        latest = replacement.assign_coords(eV=replacement.eV + 0.01)
        latest.to_netcdf(path, engine="h5netcdf")
        result = _reload_independent_result(manager, qtbot, monkeypatch, new)
        assert float((result - edge).mean()) == pytest.approx(0.01, abs=0.001)
        _check_export(manager, monkeypatch, new, result)


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_independent_parameter_map_refits_after_reopen(
    manager_context, qtbot, tmp_path, monkeypatch
):
    from tests.interactive.imagetool.manager.helpers import select_child_tool

    with manager_context() as manager:
        source, scan, path = _open_fit_scan(manager, tmp_path)
        editor, output = _fit_rows(manager, qtbot, scan, source)
        manager.get_childtool(editor).refit_on_source_update_check.setChecked(True)
        graph = manager._operations.graph
        original = set(graph.entry_ids)
        manager.tree_view.clearSelection()
        select_child_tool(manager, output)
        (2 * scan).to_netcdf(path, engine="h5netcdf")
        with monkeypatch.context() as patch:
            patch.setattr(
                manager._lineage_controller,
                "_choose_reload_commit",
                lambda views: "new" if output in views else "replace",
            )
            manager.reload_selected()
            qtbot.wait_until(
                lambda: graph.pending_request(editor) is None, timeout=10000
            )
        (new,) = set(graph.entry_ids) - original
        np.testing.assert_allclose(graph.data(graph.current_revision(new)), 2.0)
        manager.remove_imagetool(source)
        controller = manager._workspace_controller
        saved = tmp_path / "parameter.itws"
        controller.saving._save_workspace_document(saved)
        assert controller.loading._load_workspace_file(
            saved, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        assert editor not in graph
        latest = scan * 3
        latest.to_netcdf(path, engine="h5netcdf")
        result = _reload_independent_result(manager, qtbot, monkeypatch, new)
        np.testing.assert_allclose(result, 3.0)
        _check_export(manager, monkeypatch, new, result)


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_reload_selected_fits_and_open_changed_scan_separately(
    manager_context, qtbot, monkeypatch, tmp_path
):
    from tests.interactive.imagetool.manager.helpers import select_child_tool

    with manager_context() as manager:
        source, scan, path = _open_fit_scan(manager, tmp_path)
        views = []
        editors = []
        for _ in range(2):
            editor, output = _fit_rows(manager, qtbot, scan, source)
            manager.get_childtool(editor).refit_on_source_update_check.setChecked(True)
            views.append(output)
            editors.append(editor)
        manager.tree_view.clearSelection()
        for uid in views:
            select_child_tool(manager, uid)
        graph = manager._operations.graph
        original = [graph.current_revision(uid) for uid in views]
        notifications = []

        def observe():
            notifications.append(
                (
                    [graph.current_revision(view) for view in views],
                    [graph.pending_request(editor) for editor in editors],
                )
            )

        for editor in editors:
            manager.get_childtool(editor).sigDataChanged.connect(observe)
        reads = []
        read = graph._read_file

        def load(source, call):
            reads.append(source.path)
            return read(source, call)

        monkeypatch.setattr(graph, "_read_file", load)
        _reject_editor_callback(monkeypatch, manager)
        errors = []
        monkeypatch.setattr(
            erlab.interactive.utils.MessageDialog,
            "critical",
            lambda *args, **kw: errors.append(args),
        )
        updated = (scan * 2).assign_coords(x=scan.x + 1)
        updated.to_netcdf(path, engine="h5netcdf")
        choice = "new"
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda *_: choice,
        )
        manager.reload_selected()
        assert not errors
        assert manager.ntools == 2
        xr.testing.assert_identical(
            manager._node_for_target(1).current_public_data(), updated
        )
        xr.testing.assert_identical(
            manager._node_for_target(source).current_public_data(), scan
        )
        assert original == [graph.current_revision(uid) for uid in views]
        manager.tree_view.clearSelection()
        for uid in views:
            select_child_tool(manager, uid)
        choice = "replace"
        manager.reload_selected()
        qtbot.wait_until(
            lambda: (
                bool(errors)
                or all(
                    graph.current_revision(uid) != old
                    for uid, old in zip(views, original, strict=True)
                )
            ),
            timeout=15000,
        )
        assert not errors
        assert reads == [str(path)] * 2
        current = [graph.current_revision(uid) for uid in views]
        assert notifications == [(current, [None, None])] * 2
        for uid in views:
            assert not graph.is_stale(uid)
            result = graph.data(graph.current_revision(uid))
            np.testing.assert_allclose(result.values, [2, 2, 2])
        xr.testing.assert_identical(
            manager._node_for_target(source).current_public_data(), updated
        )


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
@pytest.mark.parametrize("finish", ["cancel", "worker", "install"])
def test_incomplete_reload_keeps_saved_group(
    manager_context, qtbot, tmp_path, monkeypatch, finish
):
    from erlab._provenance._document import GraphDocument

    with manager_context() as manager:
        source, scan, path = _open_fit_scan(manager, tmp_path)
        first, second = [_fit_rows(manager, qtbot, scan, source) for _ in range(2)]
        for editor, view in (first, second):
            manager.get_childtool(editor).refit_on_source_update_check.setChecked(True)
            manager._node_for_target(editor)._set_source_auto_update(False)
            manager._node_for_target(view)._set_source_auto_update(False)
        graph = manager._operations.graph
        before = GraphDocument.capture(graph)
        reports = {uid: graph.tool_report(uid) for uid in (first[0], second[0])}
        for uid in reports:
            tool = manager.get_childtool(uid)
            tool._flush_pending_history_changes()
            assert not tool.normalize_check.isChecked()
            tool.normalize_check.setChecked(True)
            tool._flush_pending_history_changes()
            assert tool.undoable
        errors = []
        monkeypatch.setattr(
            erlab.interactive.utils.MessageDialog,
            "critical",
            lambda *args, **kwargs: errors.append((args, kwargs)),
        )
        jobs = []
        dispatch = graph._schedule_tool

        def pause_second(request, run):
            jobs.append((request, run))
            return dispatch(request, run) if len(jobs) == 1 else None

        if finish == "worker":
            from erlab._provenance._calculation import Calculation

            calculate = Calculation.run

            def fail_second(work, *args, **kwargs):
                if len(jobs) == 2:
                    raise ValueError("Rejected result")
                return calculate(work, *args, **kwargs)

            monkeypatch.setattr(Calculation, "run", fail_second)
        monkeypatch.setattr(graph, "_schedule_tool", pause_second)
        (scan * 2).to_netcdf(path, engine="h5netcdf")
        assert graph.reload(first[1], additional=(second[1],)) is None
        qtbot.wait_until(lambda: len(jobs) == 2 or bool(errors), timeout=20000)
        assert not errors
        assert GraphDocument.capture(graph) == before
        saved = tmp_path / "paused.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(saved)
        request, run = jobs[-1]
        signals = []
        for uid in reports:
            manager.get_childtool(uid).sigDataChanged.connect(
                lambda: signals.append(True)
            )
        if finish == "cancel":
            graph.abort_tool(request)
        elif finish == "worker":
            run()
            graph.finish_worker(request)
        else:
            install = manager._operations._stage_revision

            def reject(node, *args):
                install(node, *args)
                if node.uid == request.entry_id:
                    raise ValueError("Failed to install the second fit")

            monkeypatch.setattr(manager._operations, "_stage_revision", reject)
            run()
            graph.finish_worker(request)
        assert len(errors) == int(finish != "cancel")
        assert not signals
        assert not graph.request_current(request)
        assert GraphDocument.capture(graph) == before
        xr.testing.assert_identical(
            manager._node_for_target(source).current_public_data(), scan
        )
        for editor, view in (first, second):
            xr.testing.assert_identical(graph.tool_report(editor), reports[editor])
            tool = manager.get_childtool(editor)
            assert tool.normalize_check.isChecked()
            tool.undo()
            assert not tool.normalize_check.isChecked()
            xr.testing.assert_identical(tool.tool_data, scan)
            np.testing.assert_allclose(
                [
                    row.modelfit_results.item().params["c1"].value
                    for row in tool._result_ds_full
                ],
                [1, 1, 1],
            )
            np.testing.assert_allclose(
                manager._node_for_target(view).current_public_data(), [1, 1, 1]
            )
        assert controller.loading._load_workspace_file(
            saved, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager._operations.graph
        assert GraphDocument.capture(restored) == before
        for uid, report in reports.items():
            xr.testing.assert_identical(restored.tool_report(uid), report)
            xr.testing.assert_identical(manager.get_childtool(uid).tool_data, scan)


@pytest.mark.parametrize("finish", ["complete", "cancel", "changed_file", "script"])
@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_reload_defers_source_until_fit_acceptance(
    manager_context, qtbot, monkeypatch, tmp_path, finish
):
    from erlab._provenance._calculation import Calculation
    from tests.interactive.imagetool.manager.helpers import show_legacy_script_result

    with manager_context() as manager:
        source, scan, path = _open_fit_scan(manager, tmp_path)
        if finish == "script":
            source = show_legacy_script_result(
                manager,
                scan,
                (source,),
                operation_label="Copy",
                operation_code="derived = data_0.copy()",
            )
        editor, output = _fit_rows(manager, qtbot, scan, source)
        root = manager._node_for_target(source)
        tool = manager.get_childtool(editor)
        tool.refit_on_source_update_check.setChecked(True)
        graph = manager._operations.graph
        before = {uid: graph.entry(uid) for uid in (root.uid, editor, output)}
        accepted = graph.tool_report(editor)
        errors = []
        monkeypatch.setattr(
            tool, "_show_error", lambda *args, **kw: errors.append(args)
        )
        monkeypatch.setattr(
            erlab.interactive.utils.MessageDialog,
            "critical",
            lambda *args, **kw: errors.append(args),
        )
        if finish != "script":
            _reject_editor_callback(monkeypatch, manager)
        gate = threading.Event()
        run = Calculation.run

        def wait(worker, *args, **kwargs):
            gate.wait(15)
            return run(worker, *args, **kwargs)

        monkeypatch.setattr(Calculation, "run", wait)
        (scan * 2).to_netcdf(path, engine="h5netcdf")
        try:
            assert not manager._node_for_target(editor).reload_source_data()
            assert not errors
            assert tool._source_refresh_deferred
            assert not manager._extensions.execution._replay_source_captures
            assert {uid: graph.entry(uid) for uid in before} == before
            xr.testing.assert_identical(root.current_public_data(), scan)
            if finish == "cancel":
                tool.cancel_fit_button.click()
            elif finish == "changed_file":
                (scan * 3).to_netcdf(path, engine="h5netcdf")
        finally:
            gate.set()
        qtbot.wait_until(lambda: not tool._source_refresh_deferred, timeout=15000)
        controller = manager._workspace_controller
        controller._drain_workspace_deferred_events()
        assert bool(errors) == (finish == "changed_file"), errors
        if finish in ("complete", "script"):
            assert graph.entry(editor).tracked_inputs[
                0
            ].revision_id == graph.current_revision(root.uid)
            assert graph.current_revision(editor) != before[editor].revision_id
            assert graph.is_stale(output)
        else:
            assert {uid: graph.entry(uid) for uid in before} == before
            xr.testing.assert_identical(graph.tool_report(editor), accepted)
        assert not graph.is_stale(editor)
        expected = scan * 2 if finish in ("complete", "script") else scan
        xr.testing.assert_identical(root.current_public_data(), expected)
        xr.testing.assert_identical(tool.tool_data, expected)
        saved = tmp_path / "reload.itws"
        controller.saving._save_workspace_document(saved)
        assert controller.loading._load_workspace_file(
            saved, replace=True, associate=True, mark_dirty=False, select=False
        )
        xr.testing.assert_identical(manager.get_childtool(editor).tool_data, expected)


@contextlib.contextmanager
def _pause_fit(monkeypatch, after):
    """Block after a real optimizer call, while its result is still private."""
    from erlab._provenance import _fit

    reached = threading.Event()
    resume = threading.Event()
    fit = _fit.fit_curve
    count = 0

    def run(*args, **kwargs):
        nonlocal count
        result = fit(*args, **kwargs)
        count += 1
        if count == after:
            reached.set()
            if not resume.wait(30):
                raise TimeoutError("The test did not release the fit")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(_fit, "fit_curve", run)
        try:
            yield reached.is_set, resume.set
        finally:
            resume.set()


@pytest.mark.parametrize(
    "finish",
    ["complete", "cancel", "failure", "superseded", "report_error"],
)
@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_save_during_sequence_uses_one_completed_fit(
    manager_context, qtbot, monkeypatch, tmp_path, finish
):
    x = np.linspace(-1, 1, 81)
    scan = xr.DataArray(
        [j + x + 0.1 * x**2 for j in range(18)],
        coords={"y": np.arange(18), "x": x},
        name="scan",
    )
    with manager_context() as manager:
        source = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        editor, output = _fit_rows(manager, qtbot, scan, source)
        graph = manager._operations.graph
        accepted = graph.current_revision(editor)
        original = graph.data(graph.current_revision(output))
        np.testing.assert_allclose(original, 1)
        tool = manager.get_childtool(editor)
        tool._set_current_index(0)
        tool.domain_min_line.setValue(-0.2)
        # The editor may discard its local encoding. The accepted report
        # must remain available from the graph throughout the next run.
        tool._invalidate_fit_result_payload()
        finished = []
        tool.sigFitFinished.connect(
            lambda _: finished.append(graph.current_revision(editor))
        )
        from erlab._provenance import _fit
        from erlab.analysis.fit import _serialization

        controller = manager._workspace_controller
        path = tmp_path / "during-fit.itws"
        errors = []
        monkeypatch.setattr(graph, "_update_failed", errors.append)
        source_area = manager._node_for_target(source).slicer_area

        def fail(*args, **kwargs):
            raise ValueError("Fit interrupted")

        with _pause_fit(monkeypatch, 7) as (paused, resume):
            tool._run_fit_2d("up")
            qtbot.wait_until(paused, timeout=15000)
            assert not finished
            assert graph.current_revision(editor) == accepted
            controller.saving._save_workspace_document(path)
            if finish == "cancel":
                tool.cancel_fit_button.click()
            elif finish == "superseded":
                source_area.apply_filter_operation(
                    BoxcarFilterOperation(size={"x": 3}), emit_edited=True
                )
                controller._drain_workspace_deferred_events()
                assert graph.is_stale(editor)
            with monkeypatch.context() as patch:
                if finish == "failure":
                    patch.setattr(_fit, "fit_curve", fail)
                elif finish == "report_error":
                    patch.setattr(_serialization, "serialize_dataset", fail)
                with xr.set_options(use_bottleneck=False):
                    resume()
                    qtbot.wait_until(
                        lambda: graph.pending_request(editor) is None, timeout=15000
                    )
                    qtbot.wait_until(
                        lambda: manager._operations._pool.activeThreadCount() == 0,
                        timeout=15000,
                    )
        assert bool(errors) == (finish in {"failure", "report_error"})
        assert finished == (
            [graph.current_revision(editor)] if finish == "complete" else []
        )
        if finish == "superseded":
            assert graph.is_stale(editor)
            source_area.undo()
            controller._drain_workspace_deferred_events()

        def check(expected):
            restored = manager.get_childtool(editor)
            restored._flush_restore_work()
            current = manager._operations.graph
            assert not current.is_stale(output)
            np.testing.assert_allclose(
                [
                    restored._fit_result_params(ds)["c1"].value
                    for ds in restored._result_ds_full
                ],
                expected,
            )
            xr.testing.assert_allclose(restored._param_plot_dataarray("c1"), expected)
            xr.testing.assert_allclose(
                manager._node_for_target(output).current_public_data(), expected
            )
            _check_export(manager, monkeypatch, output, expected)

        if finish == "complete":
            assert graph.current_revision(editor) != accepted
            assert manager._operations.update(output)
            updated = graph.data(graph.current_revision(output))
            np.testing.assert_allclose(updated, 1.08)
            check(updated)
        else:
            assert graph.current_revision(editor) == accepted
            check(original)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager._operations.graph.current_revision(editor) == accepted
        check(original)


@pytest.mark.parametrize("calculation", [Fit2DTool], indirect=True)
def test_unapplied_model_keeps_the_fitted_rows(calculation, monkeypatch, tmp_path):
    manager, editor, outputs = calculation
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    output = next(iter(outputs))
    accepted = graph.current_revision(editor)
    previous = graph.data(graph.current_revision(output))
    assert all(
        row.model_kwargs["degree"] == 1
        for row in graph.tool_application(editor).operation.rows
    )
    tool.poly_degree_spin.setValue(2)
    assert graph.current_revision(editor) == accepted
    assert not graph.is_stale(output)
    tool.y_min_spin.setValue(1)
    assert manager._operations.update(output)
    path = tmp_path / "draft-model.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    restored = manager.get_childtool(editor)
    restored._flush_restore_work()
    assert restored.poly_degree_spin.value() == 2
    current = manager._operations.graph
    assert all(
        row.model_kwargs["degree"] == 1
        for row in current.tool_application(editor).operation.rows
    )
    expected = previous.isel(y=slice(1, None))
    xr.testing.assert_allclose(current.data(current.current_revision(output)), expected)
    _check_export(manager, monkeypatch, output, expected)


def _fit_derived_scan(manager, qtbot):
    x = np.linspace(-1, 1, 21)
    scan = xr.DataArray(
        [1 + x + 0.01 * x**2, 2 - x + 0.01 * x**2, x**2 + x],
        coords={"y": [1, 2, 3], "x": x},
        name="scan",
    )
    manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
    source = _renamed_child(manager, manager._node_for_target(0).uid)
    editor, output = _fit_rows(
        manager, qtbot, manager._node_for_target(source).current_public_data(), source
    )
    return source, editor, output


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_duplicate_stale_fit_keeps_the_accepted_scan(
    manager_context, qtbot, tmp_path, monkeypatch
):
    original = tmp_path / "stale.itws"
    copied = tmp_path / "copy.itws"
    with manager_context() as manager:
        source, editor, output = _fit_derived_scan(manager, qtbot)
        for uid in (source, editor, output):
            manager._node_for_target(uid)._set_source_auto_update(False)
        scan = manager._node_for_target(source).current_public_data().copy(deep=True)
        graph = manager._operations.graph
        expected = graph.data(graph.current_revision(output))
        parent = manager._node_for_target(0)
        parent.slicer_area.replace_source_data(parent.current_public_data() * 2)
        assert manager._operations.update(source)
        assert graph.is_stale(editor)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(original)
        assert controller.loading._load_workspace_file(
            original, replace=True, associate=True, mark_dirty=False, select=False
        )
        index = manager.duplicate_imagetool(0)
        _, selected, fit, view = manager._tool_graph.subtree_uids(
            manager._node_for_target(index).uid
        )
        manager.remove_imagetool(0)
        graph = manager._operations.graph
        (operand,) = graph.tracked_inputs(fit)
        assert operand.node_uid == selected
        assert operand.revision_id != graph.current_revision(selected)
        xr.testing.assert_identical(
            graph.checkpoint_snapshot(operand.revision_id), scan
        )
        controller.saving._save_workspace_document(copied)

    original.unlink()
    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            copied, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        assert graph.is_stale(fit)
        assert graph.is_stale(view)
        (operand,) = graph.tracked_inputs(fit)
        xr.testing.assert_identical(
            graph.checkpoint_snapshot(operand.revision_id), scan
        )
        _check_export(manager, monkeypatch, view, expected)


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
@pytest.mark.parametrize("action", ["duplicate", "import"])
def test_duplicate_derived_fit_keeps_executable_rows(
    manager_context, qtbot, tmp_path, monkeypatch, action
):
    with manager_context() as manager:
        source, first, _ = _fit_derived_scan(manager, qtbot)
        controller = manager._workspace_controller
        if action == "duplicate":
            duplicate = manager.duplicate_imagetool(0)
        else:
            manager._node_for_target(first).show()
            branch = tmp_path / "original.itws"
            controller.saving._save_workspace_document(branch)
            assert controller.loading._load_workspace_file(
                branch, replace=False, associate=False, mark_dirty=True, select=False
            )
            duplicate = 1
        _, branch_source, editor, output = manager._tool_graph.subtree_uids(
            manager._node_for_target(duplicate).uid
        )
        graph = manager._operations.graph
        assert branch_source != source
        assert graph.tracked_inputs(editor)[0].node_uid == branch_source
        expected = graph.data(graph.current_revision(output)).isel(y=slice(1, None))
        tool = manager.get_childtool(editor)
        tool._flush_restore_work()
        assert graph.has_recorded_derivation(editor)
        tool.y_min_spin.setValue(1)
        assert manager._operations.update(output)

        def check():
            graph = manager._operations.graph
            assert graph.has_recorded_derivation(editor)
            _check_export(manager, monkeypatch, output, expected)
            copied = manager.get_childtool(editor)
            copied._flush_restore_work()
            row = copied.figure_fit_source_snapshot(
                {"dimension": "y", "index": 1, "coordinate": 2}
            )
            spec = parse_tool_provenance_spec(row.provenance_spec)
            (source_input,) = spec.replay_inputs
            (operand,) = graph.tracked_inputs(editor)
            assert source_input.node_uid == operand.node_uid
            assert source_input.revision_id == operand.revision_id

        check()
        path = tmp_path / "copied-fit.itws"
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        check()


@pytest.mark.parametrize(
    ("calculation", "action"),
    [
        (Fit2DTool, "refresh_without_refit"),
        (GoldTool, "refresh_without_refit"),
        (MeshTool, "refresh_without_refit"),
        (Fit2DTool, "cancel_refit"),
        (GoldTool, "cancel_refit"),
    ],
    indirect=["calculation"],
)
def test_incomplete_update_preserves_result(
    calculation,
    qtbot,
    monkeypatch,
    tmp_path,
    action,
):
    manager, editor, results = calculation
    tool = manager.get_childtool(editor)
    if not isinstance(tool, MeshTool):
        tool.refit_on_source_update_check.setChecked(action == "cancel_refit")
    graph = manager._operations.graph
    before = graph.entry(editor)
    scan = tool.tool_data.copy(deep=True)
    source = manager._node_for_target(0).slicer_area
    source.apply_filter_operation(
        BoxcarFilterOperation(size={scan.dims[0]: 3}), emit_edited=True
    )
    controller = manager._workspace_controller
    controller._drain_workspace_deferred_events()
    if action == "refresh_without_refit":
        monkeypatch.setattr(
            erlab.interactive.utils.MessageDialog,
            "critical",
            lambda *args, **kwargs: None,
        )
        manager._set_metadata_node(manager._node_for_target(next(iter(results))))
        manager.metadata_provenance_page.update_button.click()
    else:
        assert not manager._operations.update(editor)
        assert tool._source_refresh_deferred
        if isinstance(tool, Fit2DTool):
            accepted = graph.tool_application(editor)
            spec = tool._model_fit_provenance((accepted.operation,))
            (operand,) = spec.replay_inputs
            assert operand.revision_id == before.tracked_inputs[0].revision_id
            tool.cancel_fit_button.click()
        else:
            tool.progress.canceled.emit()
        assert not tool._source_refresh_deferred
    controller._drain_workspace_deferred_events()

    def check():
        current = manager._operations.graph
        assert current.entry(editor) == before
        assert current.is_stale(editor)
        restored = manager.get_childtool(editor)
        restored._flush_restore_work()
        xr.testing.assert_identical(restored.tool_data, scan)
        for uid, expected in results.items():
            assert current.is_stale(uid)
            key = manager._node_for_target(uid).output_id
            xr.testing.assert_allclose(restored.output_imagetool_data(key), expected)

    check()
    tool.hide()
    path = tmp_path / "refit.itws"
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    if action == "refresh_without_refit":
        graph = manager._operations.graph
        uid = next(iter(results))
        assert manager._node_for_target(editor).tool_window is None
        with pytest.raises(ValueError, match="run the calculation"):
            graph.refresh(uid)
        assert manager._node_for_target(editor).tool_window is None
        assert graph.plan_update(uid, command="refresh").blocked == (editor,)
    check()


@pytest.mark.parametrize("calculation", [Fit2DTool, GoldTool], indirect=True)
@pytest.mark.parametrize("auto", [False, True])
def test_refresh_nested_fit_from_graph(calculation, qtbot, tmp_path, monkeypatch, auto):
    manager, editor, results = calculation
    first = next(iter(results))
    follower = _renamed_child(manager, first)
    for uid in (editor, *results):
        manager._node_for_target(uid).hide()
    for uid in (editor, first, follower):
        manager._node_for_target(uid)._set_source_auto_update(auto)
    controller = manager._workspace_controller
    path = tmp_path / "hidden-fit.itws"
    controller.saving._save_workspace_document(path)
    # Only the next update policy changes in this delta.
    tool = manager.get_childtool(editor)
    tool.refit_on_source_update_check.setChecked(True)
    if isinstance(tool, Fit2DTool):
        tool._set_current_index(0 if auto else 2)
    controller._drain_workspace_deferred_events()
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    before = graph.current_revision(editor)
    assert manager._node_for_target(editor).tool_window is None
    assert graph.tool_report(editor) is not None

    _reject_editor_callback(monkeypatch, manager)
    errors = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *a, **kw: errors.append(a),
    )
    source = manager._node_for_target(0)
    source.slicer_area.replace_source_data(source.current_public_data() * 2)
    controller._drain_workspace_deferred_events()
    if not auto:
        assert graph.plan_update(follower, command="refresh").entries == (
            editor,
            first,
            follower,
        )
        manager._set_metadata_node(manager._node_for_target(follower))
        manager.metadata_provenance_page.update_button.click()
    qtbot.wait_until(
        lambda: (
            not graph.is_stale(follower)
            or bool(errors)
            or graph.auto_error(editor) is not None
        ),
        timeout=15000,
    )
    assert not errors
    assert graph.auto_error(editor) is None
    assert graph.entry(editor).auto == auto
    assert graph.current_revision(editor) != before
    assert not graph.is_stale(first)
    assert not graph.is_stale(editor)
    actual = graph.data(graph.current_revision(follower))
    if isinstance(tool, Fit2DTool):
        np.testing.assert_allclose(actual.values, [2, -2, 2])
    _check_export(manager, monkeypatch, follower, actual)
    assert manager._node_for_target(editor).tool_window is None
    refreshed = tmp_path / "refreshed.itws"
    accepted = graph.tool_report(editor)
    scan = source.current_public_data()
    controller.saving._save_workspace_document(refreshed)
    assert manager._node_for_target(editor).tool_window is None
    assert controller.loading._load_workspace_file(
        refreshed, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    xr.testing.assert_identical(graph.tool_report(editor), accepted)
    xr.testing.assert_identical(graph.data(graph.current_revision(follower)), actual)
    restored = manager.get_childtool(editor)
    restored._flush_restore_work()
    xr.testing.assert_identical(restored.tool_data, scan)
    output = restored.output_imagetool_data(manager._node_for_target(first).output_id)
    xr.testing.assert_identical(actual, output.rename("dependent"))


@pytest.mark.parametrize("calculation", [GoldTool, Fit2DTool], indirect=True)
def test_refit_ignores_unsubmitted_controls(calculation, qtbot, tmp_path):
    from erlab._provenance._document import GraphDocument

    manager, editor, results = calculation
    tool = manager.get_childtool(editor)
    tool.refit_on_source_update_check.setChecked(True)
    for uid in (editor, *results):
        manager._node_for_target(uid).hide()
        manager._node_for_target(uid)._set_source_auto_update(False)
    controller = manager._workspace_controller
    graph = manager._operations.graph
    accepted = graph.tool_application(editor).operation
    before = GraphDocument.capture(graph)
    if isinstance(tool, GoldTool):
        tool.params_roi.modify_roi(x0=-9, x1=9, y0=-0.204, y1=0.276)
    else:
        tool.poly_degree_spin.setValue(0)
    assert GraphDocument.capture(graph) == before
    path = tmp_path / "draft.itws"
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    source = manager._node_for_target(0)
    source.slicer_area.replace_source_data(source.current_public_data() * 2)
    controller._drain_workspace_deferred_events()
    manager._operations.update(editor)
    qtbot.wait_until(lambda: not graph.is_stale(editor), timeout=20000)
    current = graph.tool_application(editor)
    assert current is not None
    if isinstance(tool, GoldTool):
        assert current.operation.angle_range == accepted.angle_range
    else:
        assert current.operation == accepted
    assert manager._node_for_target(editor).tool_window is None

    # A window opened during the next worker must observe the same reservation.
    source.slicer_area.replace_source_data(source.current_public_data() * 1.5)
    controller._drain_workspace_deferred_events()
    assert not manager._operations.update(editor)
    restored = manager.get_childtool(editor)
    submit = (
        restored.params_edge.widgets["go"]
        if isinstance(restored, GoldTool)
        else restored.fit_button
    )
    assert not submit.isEnabled()
    restored.abort_source_refresh()
    assert submit.isEnabled()
    assert graph.is_stale(editor)


@pytest.mark.parametrize("calculation", [GoldTool], indirect=True)
def test_manual_failure_after_worker_reports_once(calculation, qtbot, monkeypatch):
    from erlab._provenance._document import GraphDocument

    manager, editor, results = calculation
    first = next(iter(results))
    last = manager._operations.submit(
        IselOperation(kwargs={"alpha": results[first].sizes["alpha"] - 1}),
        {"data": Follow(first)},
        placement="nest",
        destination=first,
        output_name="last",
    )
    for uid in (editor, *results, last):
        manager._node_for_target(uid)._set_source_auto_update(False)
    manager.get_childtool(editor).refit_on_source_update_check.setChecked(True)
    source = manager._node_for_target(0)
    source.slicer_area.replace_source_data(
        source.current_public_data().isel(alpha=slice(None, -1))
    )
    manager._workspace_controller._drain_workspace_deferred_events()
    graph = manager._operations.graph
    before = GraphDocument.capture(graph)
    errors = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *args, **kw: errors.append(args),
    )
    manager._set_metadata_node(manager._node_for_target(last))
    manager.metadata_provenance_page.update_button.click()
    qtbot.wait_until(
        lambda: bool(errors) or graph.auto_error(last) is not None, timeout=20000
    )
    assert len(errors) == 1
    assert "isel" in errors[0][2]
    assert "out of bounds" in errors[0][2]
    assert graph.auto_error(last) is None
    assert GraphDocument.capture(graph) == before


@pytest.mark.parametrize("calculation", [DenoiseTool], indirect=True)
@pytest.mark.parametrize("manual", [None, "editor", "view"])
def test_auto_failure_is_reported_once_and_retries_on_change(
    calculation, qtbot, monkeypatch, manual
):
    manager, editor, results = calculation
    graph = manager._operations.graph
    source = manager._node_for_target(0).slicer_area
    scan = source.displayed_data
    before = graph.current_revision(editor)
    jobs = []
    monkeypatch.setattr(
        graph, "_schedule_tool", lambda request, run: jobs.append((request, run))
    )
    errors = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *a, **kw: errors.append(a),
    )
    graph.set_auto(editor, enabled=True)
    source.replace_source_data(scan * 2)
    qtbot.wait_until(lambda: len(jobs) == 1)
    request, run = jobs[0]
    if manual:
        target = editor if manual == "editor" else next(iter(results))
        assert not manager._operations.update(target)

    def fail(*args, **kwargs):
        raise ValueError("failed scan")

    from erlab.analysis.image.ml import _denoise

    with monkeypatch.context() as patch:
        patch.setattr(_denoise, "_predict", fail)
        run()
    graph.finish_worker(request)
    graph.finish_worker(request)
    manager._workspace_controller._drain_workspace_deferred_events()
    assert len(errors) == int(manual is not None)
    reason = graph.auto_error(editor)
    assert reason is not None
    assert "failed scan" in reason
    assert "Denoise" in reason
    if manual:
        assert reason in errors[0][2]
    assert graph.current_revision(editor) == before
    assert len(jobs) == 1
    source.replace_source_data(scan * 3)
    qtbot.wait_until(lambda: len(jobs) == 2)
    request, run = jobs[1]
    run()
    graph.finish_worker(request)
    assert graph.auto_error(editor) is None
    assert not graph.is_stale(editor)
    xr.testing.assert_identical(manager.get_childtool(editor).tool_data, scan * 3)


def test_kspace_prompt_rejects_a_changed_scan(manager_context, anglemap, monkeypatch):
    import erlab.interactive.kspace as kspace
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    with manager_context() as manager:
        index = manager.add_imagetool(
            itool(anglemap, manager=False, execute=False), show=False
        )
        area = manager.get_imagetool(index).slicer_area
        prompt = kspace.prompt_kspace_input_coordinates

        def replace_during_prompt(*args, **kwargs):
            selection = prompt(*args, **kwargs)
            ToolsNamespace(manager)[index].replace(anglemap + 1)
            return selection

        monkeypatch.setattr(
            kspace, "prompt_kspace_input_coordinates", replace_during_prompt
        )
        with pytest.raises(ValueError, match="scan changed"):
            area.open_in_ktool()
        assert not manager._node_for_target(index)._childtool_indices
        xr.testing.assert_identical(area.displayed_data, anglemap + 1)


@pytest.mark.parametrize("action", ["cancel", "reject", "open"])
@pytest.mark.parametrize("source", ["signed", "delayed"])
def test_kspace_open_captures_a_single_accepted_input(
    manager_context, anglemap, tmp_path, monkeypatch, qtbot, action, source
):
    import erlab.interactive.kspace as kspace

    with manager_context() as manager:
        scan = anglemap.rename("scan")
        reads = []
        if source == "signed":
            index = _signed_script_input(manager, scan, tmp_path / "program.itws")
        else:
            data = _delayed_scan(scan, reads=reads)
            index = manager.add_imagetool(
                itool(data, manager=False, execute=False, auto_compute=False),
                show=False,
            )
        area = manager.get_imagetool(index).slicer_area
        node = manager._node_for_target(index)
        graph = manager._operations.graph
        manager._flush_idle_work(force=True)
        entries = graph.entry_ids
        revisions = graph.revision_ids
        stored = manager._provenance_revisions.revision_ids
        trust = manager._workspace_state.code_trust
        reads.clear()
        if action == "cancel":
            monkeypatch.setattr(
                kspace, "prompt_kspace_input_coordinates", lambda *a, **kw: None
            )
            area.open_in_ktool()
        elif action == "reject":
            opened = []
            attach = area.add_tool_window

            def observe(tool):
                assert not tool.isVisible()
                opened.append(tool)
                attach(tool)

            monkeypatch.setattr(area, "add_tool_window", observe)
            with _reject_installation(graph, monkeypatch):
                area.open_in_ktool()
            (rejected,) = opened
            qtbot.wait_until(
                lambda: not erlab.interactive.utils.qt_is_valid(rejected), timeout=1500
            )
        else:
            area.open_in_ktool()
            (editor,) = node._childtool_indices
            qtbot.wait_until(manager.get_childtool(editor).isVisible)
            xr.testing.assert_identical(_value(graph, editor), scan)
        if source == "delayed":
            assert len(reads) == (0 if action == "cancel" else 1)
        if action != "open":
            assert not node._childtool_indices
            assert graph.entry_ids == entries
            assert graph.revision_ids == revisions
            assert manager._provenance_revisions.revision_ids == stored
            assert manager._workspace_state.code_trust == trust


@pytest.mark.parametrize("source", ["memory", "reopened", "derived"])
def test_kspace_editor_shares_chunked_scan(manager_context, anglemap, tmp_path, source):
    import gc
    import weakref

    from qtpy import QtCore

    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = anglemap.rename("scan").chunk(eV=1)
    derived = source == "derived"
    data = xr.concat([scan, scan * 2], dim="run") if derived else scan
    with manager_context() as manager:
        manager.add_imagetool(
            itool(data, manager=False, execute=False, auto_compute=False), show=False
        )
        if derived:
            tools = ToolsNamespace(manager)
            tools.itool(tools[0].isel(run=0), manager=True, execute=False)

        def count_arrays(path):
            manager._workspace_controller.saving._save_workspace_document(path)
            arrays = set()

            def collect(_name, obj):
                if isinstance(obj, h5py.Dataset) and obj.shape == scan.shape:
                    arrays.add(h5py.h5o.get_info(obj.id).addr)

            with h5py.File(path) as file:
                file.visititems(collect)
            return len(arrays)

        parent = tmp_path / "parent.itws"
        before = count_arrays(parent)
        assert before > 0
        if source == "reopened":
            assert manager._workspace_controller.loading._load_workspace_file(
                parent, replace=True, associate=True, mark_dirty=False, select=False
            )
        node = manager._node_for_target(1 if derived else 0)
        node.slicer_area.open_in_ktool()
        first = parent if source == "reopened" else tmp_path / "first.itws"
        assert count_arrays(first) == before
        node.slicer_area.open_in_ktool()
        assert len(node._childtool_indices) == 2
        second = tmp_path / "second.itws"
        assert count_arrays(second) == before
        editors = tuple(node._childtool_indices)
        windows = [weakref.ref(manager.get_childtool(uid)) for uid in editors]
        assert manager._workspace_controller.loading._load_workspace_file(
            second, replace=True, associate=True, mark_dirty=False, select=False
        )
        QtCore.QCoreApplication.sendPostedEvents(
            None, QtCore.QEvent.Type.DeferredDelete.value
        )
        if any(window() is not None for window in windows):
            gc.collect()
        assert all(window() is None for window in windows)
        graph = manager._operations.graph
        for editor in editors:
            restored = graph.data(graph.current_revision(editor))
            xr.testing.assert_allclose(restored, scan)
            assert restored.chunks == scan.chunks


def test_kspace_replays_chunked_file(manager_context, anglemap, tmp_path, monkeypatch):
    from erlab._provenance import FileVersion
    from erlab._provenance._model import FileDataSelection

    settings = {"chunks": {"eV": 1}, "engine": "h5netcdf"}
    path = tmp_path / "map.h5"
    scan = anglemap.rename("scan")
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager, xr.open_dataarray(path, **settings) as data:
        source = {
            "auto_compute": False,
            "load_func": (
                xr.open_dataarray,
                settings,
                FileDataSelection(kind="dataarray"),
            ),
            "file_path": path,
            "_file_backing": FileVersion.capture(path),
        }
        manager.add_imagetool(
            itool(data, manager=False, execute=False, **source), show=False
        )
        parent = manager._node_for_target(0)
        counts = []
        read = h5py.Dataset.__getitem__

        def record_read(dataset, index, *args, **kwargs):
            result = read(dataset, index, *args, **kwargs)
            if dataset.name == "/scan":
                counts.append(np.size(result))
            return result

        monkeypatch.setattr(h5py.Dataset, "__getitem__", record_read)
        parent.slicer_area.open_in_ktool()
        opened = sum(counts)
        (uid,) = parent._childtool_indices
        parent.slicer_area.replace_source_data(data.copy(deep=True), **source)
        manager._workspace_controller._drain_workspace_deferred_events()
        counts.clear()
        assert manager._operations.update(uid)
        assert max(opened, sum(counts)) < scan.size, (opened, sum(counts))
        tool = manager.get_childtool(uid)
        window = tool._launch_output_imagetool(output_id=tool.Output.CONVERTED)
        view = manager._node_uid_from_window(window)
        graph = manager._operations.graph
        _check_export(
            manager, monkeypatch, view, graph.data(graph.current_revision(view))
        )
        assert graph.data(graph.current_revision(uid)).chunks == data.chunks
        assert tool.tool_data.chunks == data.chunks


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
@pytest.mark.parametrize(
    ("follow", "close_first"), [(False, False), (True, False), (True, True)]
)
def test_gold_correction_owns_the_sample_binding(
    manager_context, qtbot, monkeypatch, tmp_path, gold, follow, close_first
):
    reference = gold.rename("reference")
    sample = (reference.isel(alpha=slice(None, None, 2)) * 2).T.rename("sample")
    with manager_context() as manager:
        for scan in (reference, sample):
            manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool = GoldTool(reference, data_corr=sample)
        tool.set_script_inputs(
            (
                ScriptInput(name="data"),
                ScriptInput(name="data_corr", follow_source=follow),
            ),
            primary_input="data",
        )
        editor = manager.add_childtool(
            tool, script_inputs={"data": 0, "data_corr": 1}, show=False
        )
        exposed = tool.data_corr
        exposed.data = exposed.values * 2
        xr.testing.assert_equal(tool.data_corr, sample)
        monkeypatch.setattr(
            GoldTool,
            "_graph_output_inputs",
            lambda *_: pytest.fail("The graph already owns the correction target"),
        )
        _fit_reference(tool, qtbot)
        tool.open_edge_itool()
        (edge,) = manager._child_node(editor)._childtool_indices
        tool.refit_on_source_update_check.setChecked(True)
        graph = manager._operations.graph
        fit = graph.current_revision(editor)
        edge_revision = graph.current_revision(edge)
        expected = tool.corrected.copy(deep=True)
        if not close_first:
            tool.open_itool()
        target = manager._node_for_target(1)
        original = target.revision_id_for_role("displayed")
        target.slicer_area.replace_source_data(sample * 3)
        controller = manager._workspace_controller
        controller._drain_workspace_deferred_events()
        assert not graph.is_stale(editor)
        assert not graph.is_stale(edge)
        new_sample = target.revision_id_for_role("displayed")
        assert new_sample != original
        if close_first:
            manager.remove_imagetool(1)
            xr.testing.assert_allclose(tool.corrected, expected * 3)
            tool.open_itool()
        _, corrected = manager._child_node(editor)._childtool_indices
        assert graph.is_stale(corrected) == (follow and not close_first)
        original_fit = GoldTool.perform_edge_fit
        monkeypatch.setattr(
            GoldTool, "perform_edge_fit", lambda self: pytest.fail("Unexpected refit")
        )

        def check():
            current = manager._operations.graph
            assert current.current_revision(editor) == fit
            assert current.current_revision(edge) == edge_revision
            slot, binding, revision = tuple(current.input_bindings(corrected))[-1]
            assert slot == "target"
            assert isinstance(binding, Follow) == follow
            assert revision == (new_sample if follow else original)
            assert manager._operations.update(corrected)
            result = expected * 3 if follow else expected
            xr.testing.assert_allclose(
                current.data(current.current_revision(corrected)), result
            )
            assert not current.is_stale(edge)
            _check_export(manager, monkeypatch, corrected, result)
            restored = manager.get_childtool(editor)
            restored._flush_restore_work()
            xr.testing.assert_allclose(restored.corrected, result)
            xr.testing.assert_allclose(
                restored.data_corr, sample * 3 if follow else sample
            )

        check()
        filename = tmp_path / "edge.h5"
        tool.to_file(filename)
        # pytest-qt holds weak references. Save also delivers queued restore events.
        copies = (
            GoldTool.from_dataset(tool.to_dataset()),
            GoldTool.from_file(filename),
            tool.duplicate(),
        )
        for copy in copies:
            qtbot.addWidget(copy)
            copy._flush_restore_work()
            xr.testing.assert_allclose(copy.data_corr, sample * 3 if follow else sample)
            xr.testing.assert_allclose(
                copy.corrected, expected * 3 if follow else expected
            )
            assert copy.script_inputs[1].revision_id == (
                new_sample if follow else original
            )

        path = tmp_path / "correction.itws"
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        check()

        # A new reference fit must leave the correction's binding intact.
        monkeypatch.setattr(GoldTool, "perform_edge_fit", original_fit)
        graph = manager._operations.graph
        restored = manager.get_childtool(editor)
        restored.perform_edge_fit()
        qtbot.wait_until(lambda: graph.current_revision(editor) != fit, timeout=20000)
        assert manager._operations.update(corrected)
        refreshed = graph.data(graph.current_revision(corrected))
        xr.testing.assert_allclose(refreshed, expected * 3 if follow else expected)
        xr.testing.assert_allclose(restored.corrected, refreshed)
        _check_export(manager, monkeypatch, corrected, refreshed)


@pytest.mark.parametrize("calculation", list(_OUTPUTS), indirect=True)
def test_direct_update_cannot_replace_managed_data(calculation, monkeypatch):
    manager, editor, results = calculation
    tool = manager.get_childtool(editor)
    graph = manager._operations.graph
    initial = graph.entry(editor)
    data = tool.tool_data.copy(deep=True)
    inputs = tool.validate_update_inputs({"data": data * 5})
    with pytest.raises(RuntimeError, match="managed"):
        tool.update_inputs(inputs)
    with pytest.raises(RuntimeError, match="managed"):
        tool._apply_inputs(inputs, tool.script_inputs)
    if isinstance(tool, GoldTool):
        with pytest.raises(RuntimeError, match="managed"):
            tool.data = inputs["data"]
    xr.testing.assert_identical(data, tool.tool_data)
    assert graph.entry(editor) == initial
    if isinstance(tool, DerivativeTool):
        tool.data.data = data.values * 5
        tool.update_preprocess()
        tool.processed_data.data = data.values * 5
        tool.update_result()
    if isinstance(tool, KspaceTool):
        tool.data.data = data.values * 5
        tool.update()
    xr.testing.assert_identical(data, tool.tool_data)
    for uid, expected in results.items():
        key = manager._child_node(uid).output_id
        exposed = tool.output_imagetool_data(key)
        exposed.data = exposed.values * 5
        xr.testing.assert_allclose(tool.output_imagetool_data(key), expected)
        assert manager._operations.update(uid)
        xr.testing.assert_allclose(graph.data(graph.current_revision(uid)), expected)
        _check_export(manager, monkeypatch, uid, expected)


@pytest.mark.parametrize("calculation", [DenoiseTool, DerivativeTool], indirect=True)
def test_managed_result_is_a_view(calculation):
    manager, editor, _ = calculation
    tool = manager.get_childtool(editor)
    expected = tool.result.copy(deep=True)
    tool.result.data = expected.values * 5
    xr.testing.assert_identical(tool.result, expected)
    if isinstance(tool, DerivativeTool):
        with pytest.raises(RuntimeError, match="managed"):
            tool.result = expected * 5
    else:
        applied = tool.tool_status.applied
        applied.resize = (16, 20)
        assert tool.tool_status.applied.resize == (8, 10)
        assert manager._operations.graph.tool_steps(editor)[-1].resize == (8, 10)


@pytest.mark.parametrize("spline", [False, True])
def test_supplied_edge_positions_do_not_claim_a_fit(
    manager_context, gold, monkeypatch, tmp_path, spline
):
    with manager_context() as manager:
        manager.add_imagetool(itool(gold, manager=False, execute=False), show=False)
        tool = GoldTool(gold, data_name="gold")
        tool.params_tab.setCurrentIndex(int(spline))
        center = 0.09 + 1e-4 * gold.alpha**2
        tool.post_fit(center, xr.full_like(center, 0.001))
        expected = tool.edge.copy(deep=True)
        model = erlab.analysis.gold.edge_model_data(tool.result)
        editor = add_source_childtool(manager, tool, 0, show=False)
        view = tool._launch_output_imagetool(output_id=tool.Output.EDGE)
        uid = manager._node_uid_from_window(view)
        graph = manager._operations.graph
        assert not graph.has_recorded_derivation(editor)
        xr.testing.assert_identical(graph.data(graph.current_revision(uid)), expected)
        _check_export(manager, monkeypatch, uid, expected)
        path = tmp_path / "external.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        _check_export(manager, monkeypatch, uid, expected)
        restored = manager.get_childtool(editor)
        xr.testing.assert_identical(restored.edge, expected)
        xr.testing.assert_identical(
            erlab.analysis.gold.edge_model_data(restored.result), model
        )


@pytest.mark.parametrize("calculation", [GoldTool], indirect=True)
def test_gold_model_access_cannot_change_the_accepted_fit(calculation, qtbot):
    manager, editor, _ = calculation
    tool = manager.get_childtool(editor)
    polynomial = tool.result
    expected = polynomial.modelfit_coefficients.copy(deep=True)
    polynomial.modelfit_coefficients.values[:] += 1
    xr.testing.assert_identical(tool.result.modelfit_coefficients, expected)

    tool.params_tab.setCurrentIndex(1)
    graph = manager._operations.graph
    qtbot.wait_until(lambda: graph.pending_request(editor) is None, timeout=15000)
    model = graph.data(graph.current_revision(editor))
    expected_edge = tool.edge.copy(deep=True)
    spline = tool.edge_func
    spline.c[:] += 1
    tool.result.c[:] += 2
    xr.testing.assert_identical(tool._recorded_preview_data(), model)
    xr.testing.assert_identical(tool.edge, expected_edge)
    np.testing.assert_allclose(tool.result(tool.data.alpha.values), expected_edge)


@pytest.mark.parametrize("calculation", [GoldTool], indirect=True)
def test_gold_submission_freezes_both_fit_stages(calculation, monkeypatch):
    from qtpy import QtCore

    manager, editor, _ = calculation
    tool = manager.get_childtool(editor)
    graph = manager._operations.graph
    submitted = []
    monkeypatch.setattr(
        graph, "_schedule_tool", lambda request, run: submitted.append((request, run))
    )
    tool.perform_edge_fit()
    ((request, run),) = submitted
    degree = tool.params_poly.widgets["Degree"]
    assert degree.value() == 2
    with QtCore.QSignalBlocker(degree):
        degree.setValue(3)
    run()
    graph.finish_worker(request)
    assert graph.pending_request(editor) is None
    assert degree.value() == 3
    assert graph.tool_application(editor).operation.degree == 2
    assert tool.result.sizes["param"] == 3


@pytest.mark.parametrize("calculation", [GoldTool], indirect=True)
def test_only_the_requested_worker_can_replace_the_edge_fit(calculation, qtbot):
    manager, editor, _ = calculation
    tool = manager.get_childtool(editor)
    graph = manager._operations.graph
    accepted = graph.current_revision(editor)
    centers = tool.edge_center.copy(deep=True)
    errors = tool.edge_stderr.copy(deep=True)
    with pytest.raises(RuntimeError, match="managed"):
        tool.post_fit(centers + 1, errors)
    with pytest.raises(RuntimeError, match="managed"):
        tool.result = None
    status = tool.tool_status
    status.fit_snapshot.edge_center[0] += 1
    with pytest.raises(RuntimeError, match="managed"):
        tool.tool_status = status
    tool.edge_center.data = centers.values + 1
    tool.edge_stderr.data = errors.values * 2
    xr.testing.assert_identical(tool.edge_center, centers)
    xr.testing.assert_identical(tool.edge_stderr, errors)
    assert graph.current_revision(editor) == accepted
    # Only the edge model changes.
    tool.params_poly.widgets["Degree"].setValue(3)
    qtbot.wait_until(lambda: graph.pending_request(editor) is None, timeout=15000)
    assert graph.current_revision(editor) != accepted


@pytest.mark.parametrize(
    "calculation", [DerivativeTool, KspaceTool, DenoiseTool], indirect=True
)
def test_save_from_update_listener_reopens(calculation, qtbot, tmp_path, monkeypatch):
    manager, editor, results = calculation
    controller = manager._workspace_controller
    path = tmp_path / "listener.itws"
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    tool = manager.get_childtool(editor)
    graph = manager._operations.graph
    (output,) = results
    source = manager._node_for_target(0)
    source.slicer_area.replace_source_data(source.current_public_data() * 2)
    controller._drain_workspace_deferred_events()
    assert graph.is_stale(editor)
    requested = []
    finished = []

    def save():
        if requested or tool.source_state != "fresh":
            return
        requested.append(graph.current_revision(editor))
        controller.save(native=False, on_finished=finished.append)

    signal = (
        tool.sigInfoChanged if isinstance(tool, KspaceTool) else tool.sigDataChanged
    )
    signal.connect(save)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                tool,
                "_restore_input_state",
                lambda *_: pytest.fail("The graph must be the only input binding"),
            )
            manager._operations.update(output)
            qtbot.wait_until(lambda: bool(requested), timeout=10000)
    finally:
        signal.disconnect(save)
    assert requested
    qtbot.wait_until(lambda: bool(finished), timeout=10000)
    assert finished == [True]
    assert (
        not manager.get_childtool(editor)
        ._calculation_inputs()["data"]
        .values.flags.writeable
    )
    _wait_for_workspace_cleanup(qtbot, controller)
    expected = graph.data(graph.current_revision(output))
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    current = manager._operations.graph
    assert requested == [current.current_revision(editor)]
    assert not current.is_stale(editor)
    assert not current.is_stale(output)
    xr.testing.assert_identical(
        current.data(current.current_revision(output)), expected
    )
    _check_export(manager, monkeypatch, output, expected)


@pytest.mark.parametrize(
    "calculation", [DerivativeTool, KspaceTool, DenoiseTool], indirect=True
)
@pytest.mark.parametrize("auto", [False, True])
def test_refresh_through_hidden_tool(calculation, qtbot, tmp_path, monkeypatch, auto):
    manager, editor, results = calculation
    (output,) = results
    follower = _renamed_child(manager, output)
    for uid in (editor, output, follower):
        manager._node_for_target(uid)._set_source_auto_update(auto)
    controller = manager._workspace_controller
    path = tmp_path / "hidden.itws"
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    assert manager._node_for_target(editor).tool_window is None
    _reject_editor_callback(monkeypatch, manager)
    source = manager._node_for_target(0)
    original = graph.current_revision(output)
    source.slicer_area.replace_source_data(source.current_public_data() * 2)
    controller._drain_workspace_deferred_events()
    errors = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *args, **kwargs: errors.append(args),
    )
    if not auto:
        manager._set_metadata_node(manager._node_for_target(follower))
        assert manager.metadata_provenance_page.update_button.isEnabled()
        manager.metadata_provenance_page.update_button.click()
    assert not errors
    qtbot.wait_until(lambda: not graph.is_stale(follower), timeout=5000)
    assert graph.current_revision(output) != original
    assert not graph.is_stale(editor)
    assert not graph.is_stale(output)
    assert manager._node_for_target(editor).tool_window is None
    expected = graph.data(graph.current_revision(output)).rename("dependent")
    xr.testing.assert_identical(graph.data(graph.current_revision(follower)), expected)
    _check_export(manager, monkeypatch, follower, expected)


def test_attach_uses_accepted_scan_in_editor_order(manager_context, gold, monkeypatch):
    scan = gold.transpose("eV", ...)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool = ResolutionTool(scan.copy(deep=True), data_name="scan")
        monkeypatch.setattr(
            tool,
            "validate_update_inputs",
            lambda *args: pytest.fail(
                "A standalone update cannot supply graph operands"
            ),
        )
        uid = add_source_childtool(manager, tool, 0, show=False)
        graph = manager._operations.graph
        (item,) = graph.tracked_inputs(uid)
        xr.testing.assert_identical(graph.read_operand(item), scan)
        xr.testing.assert_identical(tool.tool_data, scan.T)


@pytest.mark.parametrize("profile", [False, True], ids=["resolution", "fit1d"])
def test_revert_input_without_image_output(manager_context, tmp_path, gold, profile):
    with manager_context() as manager:
        manager.add_imagetool(itool(gold, manager=False, execute=False), show=True)
        source = manager._node_for_target(0)
        if profile:
            source.slicer_area.profiles[0].open_in_ftool()
            (editor,) = source._childtool_indices
        else:
            editor = add_source_childtool(
                manager,
                ResolutionTool(gold.copy(deep=True), data_name="scan"),
                0,
                show=False,
            )
        tool = manager.get_childtool(editor)
        (operand,) = tool.script_inputs
        source.slicer_area.apply_filter_operation(
            BoxcarFilterOperation(size={gold.dims[0]: 3}), emit_edited=True
        )
        controller = manager._workspace_controller
        controller._drain_workspace_deferred_events()
        assert tool.source_state == "stale"
        source.slicer_area.undo()
        controller._drain_workspace_deferred_events()

        def check():
            graph = manager._operations.graph
            assert graph.has_calculation(editor)
            assert not graph.is_stale(editor)
            assert (
                graph.entry(editor).tracked_inputs[0].revision_id == operand.revision_id
            )
            assert manager.get_childtool(editor).source_state == "fresh"

        check()
        path = tmp_path / "reverted.itws"
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        check()


def _curve_tool(cls, gold, *, deferred=False):
    if cls is Fit1DTool:
        x = np.linspace(-1, 1, 31)
        scan = xr.DataArray(2 + x + 0.01 * x**2, coords={"x": x}, name="scan")
        tool = erlab.interactive.ftool(
            _delayed_scan(scan) if deferred else scan,
            model=erlab.analysis.fit.models.PolynomialModel(degree=1),
            execute=False,
        )
    else:
        scan = gold.copy(deep=True)
        tool = ResolutionTool(
            _delayed_scan(scan) if deferred else scan, data_name="scan"
        )
        # A fresh headless process may compile fitting code on its first run.
        tool.timeout_spin.setValue(10)
        tool.res_spin.setValue(0.02)

    return tool, scan


def _reject_input_change(manager, editor, monkeypatch):
    graph = manager._operations.graph
    tool = manager.get_childtool(editor)
    if not isinstance(tool, (MeshTool, DenoiseTool)):
        tool.refit_on_source_update_check.setChecked(False)
    source = manager._node_for_target(0)
    data = tool.tool_data.copy(deep=True)
    previous = tool._recorded_preview_data()
    entry = graph.entry(editor)
    report = graph.tool_report(editor)
    source.slicer_area.replace_source_data(source.current_public_data() * 2)
    manager._workspace_controller._drain_workspace_deferred_events()

    with _reject_installation(graph, monkeypatch):
        graph.refresh(editor)
    assert graph.entry(editor) == entry
    assert graph.is_stale(editor)
    xr.testing.assert_identical(tool.tool_data, data)
    if previous is not None:
        xr.testing.assert_identical(tool._recorded_preview_data(), previous)
    if report is not None:
        xr.testing.assert_identical(tool._calculation_report(), report)


@pytest.mark.parametrize("calculation", [Fit2DTool, GoldTool, MeshTool], indirect=True)
def test_rejected_input_keeps_result_without_refit(calculation, monkeypatch):
    manager, editor, _ = calculation
    _reject_input_change(manager, editor, monkeypatch)


def test_rejected_input_keeps_scan_before_denoising(manager_context, monkeypatch):
    scan = xr.DataArray(
        np.arange(30.0).reshape(5, 6),
        coords={"beta": np.arange(5.0), "eV": np.arange(6.0)},
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        editor = add_source_childtool(manager, DenoiseTool(scan), 0, show=False)
        _reject_input_change(manager, editor, monkeypatch)


@pytest.mark.parametrize("cls", [Fit1DTool, ResolutionTool])
def test_rejected_input_keeps_curve_without_refit(
    manager_context, qtbot, monkeypatch, gold, cls
):
    tool, scan = _curve_tool(cls, gold)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        editor = add_source_childtool(manager, tool, 0, show=False)
        assert tool._run_fit() if cls is Fit1DTool else tool.do_fit()
        qtbot.wait_until(lambda: not tool._fit_running(), timeout=10000)
        _reject_input_change(manager, editor, monkeypatch)


@pytest.mark.parametrize("cls", [Fit1DTool, ResolutionTool])
def test_rejected_fit_keeps_accepted_curve(
    manager_context, qtbot, monkeypatch, gold, cls
):
    tool, scan = _curve_tool(cls, gold)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        editor = add_source_childtool(manager, tool, 0, show=False)
        graph = manager._operations.graph
        start = tool._run_fit if cls is Fit1DTool else tool.do_fit
        assert start()
        qtbot.wait_until(lambda: not tool._fit_running(), timeout=10000)
        expected = tool._recorded_preview_data()
        report = graph.tool_report(editor)
        before = graph.entry(editor)
        submitted = []

        def reject(*args):
            submitted.append(graph.pending_request(editor))
            raise ValueError("Rejected curve")

        monkeypatch.setattr(graph, "_stage_tool_result", reject)
        failures = []
        monkeypatch.setattr(graph, "_update_failed", failures.append)
        if cls is Fit1DTool:
            monkeypatch.setattr(tool, "_show_error", lambda *a, **kw: None)
            tool.domain_min_line.setValue(-0.2)
        else:
            tool.res_spin.setValue(0.03)
        assert start()
        qtbot.wait_until(lambda: not tool._fit_running(), timeout=10000)
        (request,) = submitted
        assert not graph.request_current(request)
        assert graph.entry(editor) == before
        xr.testing.assert_identical(graph.tool_report(editor), report)
        assert len(failures) == 1
        xr.testing.assert_identical(tool._recorded_preview_data(), expected)
        xr.testing.assert_identical(tool._calculation_report(), report)


@pytest.mark.parametrize("cls", [Fit1DTool, ResolutionTool])
def test_accept_fit_without_image_output(
    manager_context, qtbot, tmp_path, gold, cls, script_requests, headless_refresh
):
    tool, scan = _curve_tool(cls, gold)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        editor = add_source_childtool(manager, tool, 0, show=False)
        graph = manager._operations.graph
        assert graph.has_calculation(editor)
        assert graph.entry(editor).preview_unavailable
        with pytest.raises(RuntimeError, match="Update"):
            tool.update_inputs({"data": scan * 2})
        tool.refit_on_source_update_check.setChecked(True)
        assert tool._run_fit() if cls is Fit1DTool else tool.do_fit()
        qtbot.wait_until(lambda: not tool._fit_running(), timeout=10000)

        def curve(window):
            ds = window._last_result_ds if cls is Fit1DTool else window._result_ds
            return ds.modelfit_best_fit

        original_scan = tool.tool_data
        original = curve(tool)
        before = graph.current_revision(editor)
        xr.testing.assert_allclose(graph.data(before), original)
        report = graph.tool_report(editor)
        assert report is not None
        controller = manager._workspace_controller
        source = manager._node_for_target(0)
        source_uid = source.uid
        if cls is Fit1DTool:
            tool.poly_degree_spin.setValue(2)
        else:
            tool.live_check.setChecked(False)
            tool.res_spin.setValue(0.06)
        source.slicer_area.replace_source_data(source.current_public_data() * 2)
        controller._drain_workspace_deferred_events()
        assert graph.is_stale(editor)
        detached = headless_refresh(graph, editor)
        xr.testing.assert_allclose(detached[editor], original * 2, rtol=1e-4)
        assert not manager._operations.update(editor)
        assert tool._source_refresh_deferred
        submit = tool.fit_button if cls is Fit1DTool else tool.go_btn
        assert not submit.isEnabled()
        assert tool._cancel_fit(wait=True)
        assert submit.isEnabled()
        assert graph.is_stale(editor)
        assert graph.current_revision(editor) == before
        xr.testing.assert_identical(graph.tool_report(editor), report)
        xr.testing.assert_allclose(curve(tool), original)
        xr.testing.assert_allclose(tool.tool_data, original_scan)
        tool.hide()
        path = tmp_path / "fit.itws"
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        assert manager._node_for_target(editor).tool_window is None
        assert not script_requests
        xr.testing.assert_identical(graph.tool_report(editor), report)
        xr.testing.assert_allclose(graph.data(before), original)
        assert graph.plan_update(editor, command="refresh").entries == (editor,)
        assert graph.tool_result_revisions(editor) == {None: before}
        assert graph.tracked_inputs(editor)[0].revision_id != graph.current_revision(
            source_uid
        )
        assert manager._node_for_target(editor).tool_window is None
        assert not manager._operations.update(editor)
        qtbot.wait_until(lambda: not graph.is_stale(editor), timeout=10000)
        assert manager._node_for_target(editor).tool_window is None
        restored = manager.get_childtool(editor)
        restored._flush_restore_work()
        assert graph.current_revision(editor) != before
        assert graph.tool_report(editor) is not None
        assert graph.entry(editor).tracked_inputs[
            0
        ].revision_id == graph.current_revision(source_uid)
        xr.testing.assert_allclose(
            graph.data(graph.current_revision(editor)), curve(restored)
        )
        xr.testing.assert_allclose(curve(restored), original * 2, rtol=1e-4)
        if cls is ResolutionTool:
            assert float(restored.redchi_val.text()) == pytest.approx(
                restored._result_ds.modelfit_stats.sel(fit_stat="redchi").item(),
                abs=5.1e-5,
            )
        source = manager._node_for_target(source_uid)
        source.slicer_area.replace_source_data(source.current_public_data() * 1.5)
        controller._drain_workspace_deferred_events()
        assert not manager._operations.update(editor)
        qtbot.wait_until(lambda: not graph.is_stale(editor), timeout=10000)
        xr.testing.assert_allclose(curve(restored), original * 3, rtol=1e-4)
        if cls is Fit1DTool:
            assert restored.poly_degree_spin.value() == 2
        else:
            assert restored.res_spin.value() == pytest.approx(0.06)


@pytest.mark.parametrize("finish", ["cancel", "complete", "supersede"])
@pytest.mark.parametrize("rows", [False, True], ids=["fit1d", "fit2d"])
@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
def test_repeated_fit_publishes_one_result(
    manager_context, qtbot, monkeypatch, tmp_path, rows, finish
):
    x = np.linspace(-1, 1, 61)
    scan = xr.DataArray(2 + x + 0.1 * x**2, coords={"x": x}, name="scan")
    if rows:
        scan = xr.concat([scan, scan + 1], dim=xr.IndexVariable("y", [0, 1]))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool = erlab.interactive.ftool(
            scan,
            model=erlab.analysis.fit.models.PolynomialModel(degree=1),
            execute=False,
        )
        editor = add_source_childtool(manager, tool, 0, show=False)
        assert tool._run_fit()
        qtbot.wait_until(lambda: not tool._fit_running(), timeout=10000)
        graph = manager._operations.graph
        old = graph.current_revision(editor)
        report = graph.tool_report(editor)
        assert report is not None
        original = tool._last_result_ds
        publications = []
        tool.sigFitFinished.connect(
            lambda _: publications.append(graph.current_revision(editor))
        )
        tool.domain_min_line.setValue(-0.2)
        controls = tool.centralWidget()
        path = tmp_path / "between.itws"
        controller = manager._workspace_controller
        with _pause_fit(monkeypatch, 1) as (paused, resume):
            tool._run_fit_multiple(2)
            qtbot.wait_until(paused, timeout=15000)
            assert publications == []
            assert graph.current_revision(editor) == old
            xr.testing.assert_identical(graph.tool_report(editor), report)
            controller.saving._save_workspace_document(path)
            if finish == "cancel":
                tool.cancel_fit_button.click()
            elif finish == "supersede":
                source = manager._node_for_target(0)
                source.slicer_area.replace_source_data(source.current_public_data() * 2)
                controller._drain_workspace_deferred_events()
            resume()
            qtbot.wait_until(
                lambda: graph.pending_request(editor) is None, timeout=15000
            )
            qtbot.wait_until(
                lambda: manager._operations._pool.activeThreadCount() == 0,
                timeout=15000,
            )
        assert tool.centralWidget() is controls
        if finish == "complete":
            assert publications == [graph.current_revision(editor)]
            assert tool._params["c1"].value == pytest.approx(1.08)
            assert publications[0] != old
            assert tool._last_result_ds.modelfit_coefficients.sel(
                param="c1"
            ).item() == pytest.approx(1.08)
        else:
            assert not publications
            assert graph.current_revision(editor) == old
            xr.testing.assert_identical(tool._last_result_ds, original)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager.get_childtool(editor)
        restored._flush_restore_work()
        xr.testing.assert_allclose(
            restored._last_result_ds.modelfit_coefficients,
            original.modelfit_coefficients,
        )


@pytest.mark.parametrize("cls", [*_OUTPUTS, Fit1DTool, ResolutionTool])
def test_editor_computes_its_recorded_result(
    manager_context, qtbot, monkeypatch, anglemap, gold, cls
):
    from erlab._provenance._calculation import Calculation

    with manager_context() as manager:
        if cls in (Fit1DTool, ResolutionTool):
            tool, data = _curve_tool(cls, gold)
        else:
            tool, data = _output_tool(cls, anglemap, gold)
        source = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        results = []
        run = Calculation.run

        def compute(work, *args, **kwargs):
            result = run(work, *args, **kwargs)
            results.append((work.operations, result))
            return result

        monkeypatch.setattr(Calculation, "run", compute)
        editor = add_source_childtool(manager, tool, source, show=False)
        if cls is DerivativeTool:
            tool.tab_widget.setCurrentIndex(1)
        elif cls in (Fit1DTool, ResolutionTool):
            assert tool._run_fit() if cls is Fit1DTool else tool.do_fit()
            qtbot.wait_until(lambda: not tool._fit_running(), timeout=15_000)
        else:
            _calculate(tool, qtbot, monkeypatch)
        graph = manager._operations.graph
        assert results
        steps, accepted = results[-1]
        assert graph.tool_application(editor).operation == steps[-1]
        xr.testing.assert_identical(
            graph.data(graph.current_revision(editor)), accepted.data
        )
        if accepted.report is not None:
            xr.testing.assert_identical(graph.tool_report(editor), accepted.report)


def _derivative(manager):
    tool, scan = _output_tool(DerivativeTool, None, None)
    idx = manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
    editor = add_source_childtool(manager, tool, idx, show=False)
    manager._node_for_target(editor)._set_source_auto_update(False)
    return tool, scan, editor, manager._node_for_target(idx)


def _value(graph, uid):
    return graph.data(graph.current_revision(uid))


def _reopen(manager, path):
    assert manager._workspace_controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    return manager._operations.graph


@pytest.mark.parametrize("existing", [False, True])
def test_save_from_preview(qtbot, manager_context, monkeypatch, tmp_path, existing):
    with manager_context() as manager:
        tool, _, uid, _ = _derivative(manager)
        controller = manager._workspace_controller
        graph = manager._operations.graph
        path = tmp_path / "image.itws"
        monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **kw: path)
        if existing:
            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
            _wait_for_workspace_cleanup(qtbot, controller)
        finished, seen = [], []

        def save():
            if not seen:
                seen.append(
                    (
                        graph.tool_application(uid).operation.method,
                        _value(graph, uid).copy(deep=True),
                    )
                )
                controller.save(native=False, on_finished=finished.append)

        tool.images[1].sigImageChanged.connect(save)
        tool.tab_widget.setCurrentIndex(1)
        qtbot.wait_until(lambda: bool(finished))
        assert finished == [True]
        _wait_for_workspace_cleanup(qtbot, controller)
        assert not manager._workspace_state.dirty_events
        expected = tool.result.copy(deep=True)
        graph = _reopen(manager, path)
        restored = manager.get_childtool(uid)
        restored.show()
        restored._flush_restore_work()
        assert graph.tool_application(uid).operation.method == "scaled_laplace"
        xr.testing.assert_allclose(_value(graph, uid), expected)
        xr.testing.assert_allclose(restored.result, expected)
        assert seen[0][0] == "scaled_laplace"
        xr.testing.assert_allclose(seen[0][1], expected)


def test_edit_from_child_during_draw(manager_context, qtbot, tmp_path, monkeypatch):
    with manager_context() as manager:
        tool, _, uid, _ = _derivative(manager)
        graph = manager._operations.graph
        controller = manager._workspace_controller
        path = tmp_path / "nested.itws"
        monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **kw: path)
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        _wait_for_workspace_cleanup(qtbot, controller)
        events, finished = [], []

        def edit_again():
            if not events:
                events.append(graph.current_revision(uid))
                tool.tab_widget.setCurrentIndex(2)
                controller.save(native=False, on_finished=finished.append)

        tool.images[0].sigImageChanged.connect(edit_again)
        tool.tab_widget.setCurrentIndex(1)
        assert events
        qtbot.wait_until(lambda: graph.current_revision(uid) != events[0], timeout=2000)
        expected = _value(graph, uid)
        assert tool.tab_widget.currentIndex() == 2
        before = tool.result.copy(deep=True)
        qtbot.wait_until(lambda: bool(finished))
        assert finished == [True]
        _wait_for_workspace_cleanup(qtbot, controller)
        assert not manager._workspace_state.dirty_events
        graph = _reopen(manager, path)
        restored = manager.get_childtool(uid)
        restored.show()
        restored._flush_restore_work()
        xr.testing.assert_allclose(_value(graph, uid), expected)
        xr.testing.assert_allclose(restored.result, expected)
        xr.testing.assert_allclose(before, expected)


def test_stale_apply_and_follow(manager_context, monkeypatch, tmp_path):
    with manager_context() as manager:
        tool, scan, uid, source = _derivative(manager)
        graph = manager._operations.graph
        accepted = graph.tracked_inputs(uid)[0].revision_id
        expected_input = tool._processed_data.copy(deep=True)
        source.slicer_area.replace_source_data(2 * scan, emit_edited=True)
        assert graph.is_stale(uid)
        tool.tab_widget.setCurrentIndex(1)
        expected = erlab.analysis.image.scaled_laplace(
            expected_input, factor=tool.lapl_factor_spin.value()
        )
        assert graph.is_stale(uid)
        assert graph.tracked_inputs(uid)[0].revision_id == accepted
        xr.testing.assert_allclose(_value(graph, uid), expected)
        xr.testing.assert_allclose(tool.result, expected)
        path = tmp_path / "stale.itws"
        manager._workspace_controller.saving._save_workspace_document(path)
        graph = _reopen(manager, path)
        assert graph.is_stale(uid)
        assert manager._node_for_target(uid).tool_window is None
        xr.testing.assert_allclose(_value(graph, uid), expected)
        graph.refresh(uid)
        xr.testing.assert_allclose(_value(graph, uid), 2 * expected)
        assert not graph.is_stale(uid)


def _attach_fit(manager, tmp_path):
    index, scan, path = _open_fit_scan(manager, tmp_path)
    tool = erlab.interactive.ftool(
        scan, model=erlab.analysis.fit.models.PolynomialModel(degree=1), execute=False
    )
    editor = add_source_childtool(manager, tool, index, show=False)
    tool.refit_on_source_update_check.setChecked(True)
    return tool, editor, scan, path, manager._node_for_target(index).uid


def _fit_row(tool, graph, editor, index, qtbot):
    tool._set_current_index(index)
    if index == 2:
        tool.domain_min_line.setValue(0)
        tool._params["c1"].set(value=1.0, max=1.5)
    previous = graph.current_revision(editor)
    assert tool._run_fit()
    qtbot.wait_until(lambda: graph.current_revision(editor) != previous, timeout=15000)


@pytest.mark.parametrize("reject", [False, True])
def test_installed_fit_cannot_change_reused_rows(
    manager_context, qtbot, tmp_path, monkeypatch, reject
):
    from erlab._provenance._fit import FIT_ROWS
    from erlab._provenance._operations import FitRow
    from erlab.analysis.fit._serialization import deserialize_dataset

    with manager_context() as manager:
        tool, uid, _, _, _ = _attach_fit(manager, tmp_path)
        graph = manager._operations.graph
        rows = []
        evaluate = FitRow.evaluate

        def count(row, *args, **kwargs):
            rows.append(row.index)
            return evaluate(row, *args, **kwargs)

        monkeypatch.setattr(FitRow, "evaluate", count)
        _fit_row(tool, graph, uid, 0, qtbot)
        install = manager._operations._install_row
        delivered, failures = [], []
        expected = _value(graph, uid).isel(y=0)

        def remember(update, *args, **kwargs):
            install(update, *args, **kwargs)
            delivered.append(update.calculation.result)
            if reject:
                raise ValueError("Rejected second row")

        with monkeypatch.context() as patch:
            patch.setattr(manager._operations, "_install_row", remember)
            patch.setattr(graph, "_update_failed", failures.append)
            tool._set_current_index(1)
            assert tool._run_fit()
            qtbot.wait_until(lambda: graph.pending_request(uid) is None, timeout=15000)
        assert len(failures) == int(reject)
        (result,) = delivered
        for params in result.previous_params:
            if params is not None:
                params["c1"].set(value=12.0)
        result.fit.modelfit_results.values[0].params["c1"].set(value=23.0)
        _fit_row(tool, graph, uid, 2, qtbot)
        assert rows == [0, 1, 2]
        xr.testing.assert_identical(_value(graph, uid).isel(y=0), expected)
        report = deserialize_dataset(graph.tool_report(uid)[FIT_ROWS].values)
        assert report.modelfit_results.values[0].params["c1"].value == pytest.approx(
            1.0
        )


@pytest.mark.parametrize("end", ["complete", "cancel", "supersede", "reject"])
def test_pending_fit_is_private(manager_context, qtbot, tmp_path, monkeypatch, end):
    from erlab._provenance._graph import _Publication

    with manager_context() as manager:
        tool, uid, scan, _, src = _attach_fit(manager, tmp_path)
        graph = manager._operations.graph
        _fit_row(tool, graph, uid, 0, qtbot)
        held, failures, commits = [], [], []
        original = _Publication.commit

        def count(changes, *args, **kwargs):
            if uid in changes.entries:
                commits.append(changes.entries[uid].revision_id)
            return original(changes, *args, **kwargs)

        monkeypatch.setattr(_Publication, "commit", count)
        monkeypatch.setattr(
            graph, "_schedule_tool", lambda request, run: held.append((request, run))
        )
        monkeypatch.setattr(graph, "_update_failed", failures.append)
        old = graph.current_revision(uid)
        report = graph.tool_report(uid)
        tool._set_current_index(2)
        assert tool._run_fit()
        ((request, run),) = held
        assert graph.current_revision(uid) == old
        run()
        path = tmp_path / "during.itws"
        manager._workspace_controller.saving._save_workspace_document(path)
        if end == "cancel":
            graph.abort_tool(request)
        elif end == "supersede":
            manager._node_for_target(src).slicer_area.replace_source_data(scan * 3)
        elif end == "reject":

            def fail(*a, **kw):
                raise ValueError("injected preparation failure")

            monkeypatch.setattr(manager._operations, "_install_row", fail)
        graph.finish_worker(request)
        graph.finish_worker(request)
        assert len(commits) == int(end == "complete")
        assert (graph.current_revision(uid) != old) == (end == "complete")
        if end != "complete":
            xr.testing.assert_identical(graph.tool_report(uid), report)
            assert tool._result_ds_full[2] is None
        if end == "reject":
            assert len(failures) == 1
        graph = _reopen(manager, path)
        xr.testing.assert_identical(graph.tool_report(uid), report)
        assert graph.current_revision(uid) == old


def test_sparse_work_only_for_changed_rows(
    manager_context, qtbot, monkeypatch, tmp_path
):
    from erlab._provenance import _fit

    with manager_context() as manager:
        tool, editor, scan, _, source = _attach_fit(manager, tmp_path)
        graph = manager._operations.graph
        rows = []
        original = _fit._fit_along

        def count(data, *args, **kwargs):
            rows.append(int(data.y))
            return original(data, *args, **kwargs)

        monkeypatch.setattr(_fit, "_fit_along", count)
        _fit_row(tool, graph, editor, 0, qtbot)
        _fit_row(tool, graph, editor, 2, qtbot)
        assert rows == [1, 3]
        accepted = graph.current_revision(editor)
        tool.y_min_spin.setValue(1)
        assert graph.pending_request(editor) is None
        assert rows == [1, 3]
        assert graph.current_revision(editor) == accepted
        assert _value(graph, editor).sizes["y"] == scan.sizes["y"]
        manager._node_for_target(source).slicer_area.replace_source_data(
            scan * 2, emit_edited=True
        )
        graph.refresh(editor)
        qtbot.wait_until(lambda: graph.pending_request(editor) is None)
        assert rows == [1, 3, 1, 3]
        np.testing.assert_allclose(
            erlab.analysis.fit.select_parameter(_value(graph, editor), "c1"),
            [2.0, np.nan, 1.5],
            rtol=1e-5,
        )


def test_worker_cannot_complete_twice(manager_context, tmp_path, monkeypatch):
    from erlab._provenance._calculation import Calculation

    with manager_context() as manager:
        tool, uid, _, _, _ = _attach_fit(manager, tmp_path)
        graph = manager._operations.graph
        calls, held = [], []
        original = Calculation.run

        def observed(self, *args, **kwargs):
            calls.append(self)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Calculation, "run", observed)
        monkeypatch.setattr(
            graph, "_schedule_tool", lambda request, run: held.append((request, run))
        )
        assert tool._run_fit()
        ((request, run),) = held
        run()
        run()
        graph.finish_worker(request)
        run()
        assert len(calls) == 1
        assert graph.pending_request(uid) is None


def test_cancel_from_fit_controls(manager_context, qtbot, tmp_path, monkeypatch):
    with manager_context() as manager:
        tool, uid, _, _, _ = _attach_fit(manager, tmp_path)
        graph = manager._operations.graph
        before = graph.current_revision(uid)
        held = []
        monkeypatch.setattr(
            graph, "_schedule_tool", lambda request, run: held.append((request, run))
        )
        tool._run_fit_2d("up")
        assert tool._fit_2d_sequence_active()
        assert tool._cancel_fit(wait=True)
        request, run = held[0]
        run()
        graph.finish_worker(request)
        assert graph.pending_request(uid) is None
        assert graph.current_revision(uid) == before


@pytest.mark.parametrize("reject", [False, True])
@pytest.mark.parametrize("installed", [False, True])
def test_save_during_admission(
    qtbot, manager_context, monkeypatch, tmp_path, reject, installed
):
    with manager_context() as manager:
        tool, scan = _output_tool(DerivativeTool, None, None)
        qtbot.addWidget(tool)
        idx = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        controller = manager._workspace_controller
        graph = manager._operations.graph
        path = tmp_path / "initial.itws"
        monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **kw: path)
        finished, observed = [], []
        initial = (manager._node_for_target(idx).uid,)
        owner, method = (
            (manager._operations, "_check_routines")
            if installed
            else (graph, "read_operand")
        )
        original = getattr(owner, method)

        def save(*args, **kwargs):
            observed.append(graph.entry_ids)
            controller.save(native=False, on_finished=finished.append)
            if reject:
                raise ValueError("rejected selection")
            return original(*args, **kwargs)

        with monkeypatch.context() as scoped:
            scoped.setattr(owner, method, save)
            if reject:
                with pytest.raises(ValueError, match="rejected selection"):
                    add_source_childtool(manager, tool, idx, show=False)
                assert tool._calculation_node is None
                assert not manager._node_for_target(idx)._childtool_indices
            else:
                uid = add_source_childtool(manager, tool, idx, show=False)
                expected = _value(graph, uid).copy(deep=True)
        qtbot.wait_until(lambda: bool(finished))
        _wait_for_workspace_cleanup(qtbot, controller)
        assert finished == [True]
        assert observed == [initial]
        graph = _reopen(manager, path)
        children = manager._node_for_target(idx)._childtool_indices
        if reject or not installed:
            assert not children
            assert set(graph.entry_ids) <= set(initial)
        else:
            assert tuple(children) == (uid,)
            assert graph.tool_application(uid) is not None
            xr.testing.assert_identical(_value(graph, uid), expected)


def test_install_cannot_edit_the_graph_snapshot(manager_context, monkeypatch):
    with manager_context() as manager:
        tool, _, uid, _ = _derivative(manager)
        graph = manager._operations.graph
        before = tool.result.copy(deep=True)
        original = manager._operations._install_row

        def tamper(update, *args, **kwargs):
            original(update, *args, **kwargs)
            update.data.data = np.zeros_like(update.data)
            update.calculation.application.operation.kwargs.clear()
            update.calculation.steps[-1].kwargs.clear()
            update.calculation.result.data.attrs["leak"] = True

        monkeypatch.setattr(manager._operations, "_install_row", tamper)
        graph.apply_tool(uid, *graph.tool_steps(uid))
        assert graph.tool_application(uid).operation.kwargs
        xr.testing.assert_identical(_value(graph, uid), before)


def test_host_cannot_change_input_selection(manager_context, monkeypatch, qtbot):
    from erlab._provenance._model import ScriptInput, selection
    from erlab._provenance._operations import IselOperation

    with manager_context() as manager:
        original, scan = _output_tool(DerivativeTool, None, None)
        qtbot.addWidget(original)
        stack = xr.concat([scan, scan * 10], dim=xr.IndexVariable("angle", [0, 1]))
        manager.add_imagetool(itool(stack, manager=False, execute=False), show=False)
        tool = DerivativeTool(stack.isel(angle=0), data_name="scan")
        spec = selection(IselOperation(kwargs={"angle": 0}))
        tool.set_script_inputs(
            (ScriptInput(name="data", source_spec=spec.model_dump(mode="json")),),
            primary_input="data",
        )
        install = manager._operations._install_row

        def change_selection(update, *args):
            install(update, *args)
            (operand,) = update.calculation.entry.tracked_inputs
            operand.selection[0].kwargs["angle"] = 1

        monkeypatch.setattr(manager._operations, "_install_row", change_selection)
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        graph = manager._operations.graph
        (item,) = graph.tracked_inputs(uid)
        xr.testing.assert_identical(graph.read_operand(item), stack.isel(angle=0))
        before = _value(graph, uid)
        graph.apply_tool(uid, *graph.tool_steps(uid))
        xr.testing.assert_identical(_value(graph, uid), before)


def test_newer_revision_recovers_before_draw_retry(manager_context, monkeypatch, qtbot):
    with manager_context() as manager:
        tool, _, uid, _ = _derivative(manager)
        graph = manager._operations.graph

        def fail(*args, **kwargs):
            raise RuntimeError("simulated paint failure")

        with monkeypatch.context() as patch:
            patch.setattr(tool, "_show_preview", fail)
            tool.tab_widget.setCurrentIndex(1)
            assert not tool.isEnabled()
        failed = graph.current_revision(uid)
        tool.tab_widget.setCurrentIndex(2)
        assert failed != graph.current_revision(uid)
        qtbot.wait_until(tool.isEnabled, timeout=1000)
        xr.testing.assert_allclose(tool.result, _value(graph, uid))


@pytest.mark.parametrize("calculation", [GoldTool], indirect=True)
def test_removing_gold_fit_from_history_keeps_results_on_rejection(
    calculation, monkeypatch
):
    manager, editor, _ = calculation
    tool = manager.get_childtool(editor)
    graph = manager._operations.graph
    tool._flush_pending_history_write()
    before = tool.tool_status
    assert before.fit_operation is not None
    target = before.model_copy(
        update={
            "fit_operation": None,
            "fit_snapshot": None,
            "refit_on_source_update": not before.refit_on_source_update,
        }
    )
    with _reject_installation(graph, monkeypatch):
        tool._restore_history_state(target)
    assert tool.tool_status == before
    assert graph.tool_application(editor).operation == before.fit_operation

    tool._restore_history_state(target)
    assert not graph.tool_result_revisions(editor)
    assert tool.result is None
    assert tool.tool_status.fit_operation is None
    assert graph.recalculate_on_update(editor) is target.refit_on_source_update
    assert tool.isEnabled()


def test_rejected_undo_preserves_result_controls_and_history(
    manager_context, qtbot, monkeypatch
):
    with manager_context() as manager:
        tool, scan = _output_tool(DenoiseTool, None, None)
        index = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        uid = add_source_childtool(manager, tool, index, show=False)
        graph = manager._operations.graph
        _start_denoising(tool, monkeypatch)
        qtbot.wait_until(tool.open_btn.isEnabled)
        tool._flush_pending_history_write()
        before = tool.tool_status
        result = tool.result
        key = graph.current_revision(uid)
        target = tool._prev_states[-2]
        assert target.applied is None
        assert target.parameters != before.parameters
        with _reject_installation(graph, monkeypatch):
            tool.undo()

        assert graph.current_revision(uid) == key
        xr.testing.assert_identical(tool.result, result)
        assert tool.tool_status == before
        assert tool.undoable
        assert not tool.redoable
        tool.undo()
        assert not graph.tool_result_revisions(uid)
        assert tool._result is None
        assert tool.tool_status.parameters == target.parameters
        assert tool.redoable


def test_clear_while_stale_never_installs_a_new_input(
    manager_context, qtbot, monkeypatch, tmp_path
):
    with manager_context() as manager:
        tool, scan = _output_tool(DenoiseTool, None, None)
        index = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        uid = add_source_childtool(manager, tool, index, show=False)
        manager._node_for_target(uid)._set_source_auto_update(False)
        before = tool.tool_status
        graph = manager._operations.graph
        _calculate(tool, qtbot, monkeypatch)
        accepted = graph.tracked_inputs(uid)
        source = manager._node_for_target(index)
        source.slicer_area.replace_source_data(2 * scan, emit_edited=True)
        tool.tool_status = before
        assert graph.tool_application(uid) is None
        assert graph.tracked_inputs(uid) == accepted
        assert graph.is_stale(uid)
        assert tool._result is None
        file = tmp_path / "clear.itws"
        manager._workspace_controller.saving._save_workspace_document(file)
        graph = _reopen(manager, file)
        assert graph.tool_application(uid) is None
        assert graph.is_stale(uid)


@pytest.mark.parametrize("reopen", [True, False])
def test_model_edit_uses_accepted_edge(
    manager_context, monkeypatch, qtbot, gold, tmp_path, reopen
):
    from erlab._provenance._operations import GoldFitOperation

    with manager_context() as manager:
        tool, scan = _output_tool(GoldTool, None, gold)
        idx = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        uid = add_source_childtool(manager, tool, idx, show=False)
        _fit_reference(tool, qtbot)
        graph = manager._operations.graph
        if reopen:
            path = tmp_path / "gold-model.itws"
            manager._workspace_controller.saving._save_workspace_document(path)
            graph = _reopen(manager, path)
            tool = manager.get_childtool(uid)
            tool.show()
            tool._flush_restore_work()
        old = graph.tool_application(uid)
        report = graph.tool_report(uid)

        calls = []
        fit_edge = GoldFitOperation.fit_edge

        def counted(*args, **kwargs):
            calls.append(1)
            return fit_edge(*args, **kwargs)

        monkeypatch.setattr(GoldFitOperation, "fit_edge", counted)
        tool.params_roi.modify_roi(x0=-10, x1=10, y0=-0.15, y1=0.18)
        with xr.set_options(use_bottleneck=False):
            tool.params_poly.widgets["Degree"].setValue(3)
        qtbot.wait_until(lambda: graph.pending_request(uid) is None, timeout=15000)
        assert not calls
        assert graph.tool_application(uid).operation == old.operation.model_copy(
            update={"degree": 3}
        )
        assert tool.result.sizes["param"] == 4
        xr.testing.assert_identical(report, graph.tool_report(uid))


@pytest.mark.parametrize(
    ("direction", "fill"), [("up", "Previous"), ("down", "Extrapolate")]
)
def test_fit_sequence_seeds_come_from_the_scan(
    manager_context, qtbot, tmp_path, direction, fill
):
    with manager_context() as manager:
        tool, uid, scan, _, source = _attach_fit(manager, tmp_path)
        graph = manager._operations.graph
        indices = [0, 1, 2] if direction == "up" else [2, 1, 0]
        tool.fill_mode_combo.setCurrentText(fill)
        tool._set_current_index(indices[0])
        tool._params["c1"].set(value=0.2)
        tool._run_fit_2d(direction)
        qtbot.wait_until(lambda: graph.pending_request(uid) is None, timeout=10000)

        def check(scale, result):
            fits = {
                int(idx): fit
                for idx, fit in zip(
                    result.coords[ROW_INDEX].values,
                    result.modelfit_results.values,
                    strict=True,
                )
            }
            assert len(fits) == 3
            previous = fits[indices[0]].params["c1"].value
            assert previous == pytest.approx(scale)
            assert fits[indices[1]].init_params["c1"].value == pytest.approx(previous)
            first = fits[indices[0]].params["c0"].value
            second = fits[indices[1]].params["c0"].value
            expected = 2 * second - first if fill == "Extrapolate" else second
            assert fits[indices[2]].init_params["c0"].value == pytest.approx(
                expected, abs=1e-6
            )

        from erlab._provenance._fit import FIT_ROWS, ROW_INDEX
        from erlab.analysis.fit._serialization import deserialize_dataset

        check(1.0, deserialize_dataset(graph.tool_report(uid)[FIT_ROWS].values))
        other = _native_copy(graph)
        _replace_scan(other, source, 2 * scan)
        other.refresh(uid)
        check(2.0, deserialize_dataset(other.tool_report(uid)[FIT_ROWS].values))


def test_fit_limit_does_not_hide_optimizer_failure(manager_context, qtbot, monkeypatch):
    from erlab._provenance import _fit

    tool, scan = _curve_tool(Fit1DTool, None)
    with manager_context() as manager:
        source = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        uid = add_source_childtool(manager, tool, source, show=False)
        graph = manager._operations.graph
        tool.nfev_spin.setValue(2)
        assert tool._run_fit()
        qtbot.wait_until(lambda: graph.pending_request(uid) is None, timeout=10000)
        assert graph.tool_application(uid) is not None
        accepted = graph.current_revision(uid)
        report = graph.tool_report(uid)
        failures = []
        fit = _fit.fit_curve

        def fail_early(*args, **kwargs):
            result = fit(*args, **kwargs)
            model = result.modelfit_results.item()
            assert model.nfev < kwargs["max_nfev"]
            model.success = False
            return result

        monkeypatch.setattr(_fit, "fit_curve", fail_early)
        monkeypatch.setattr(graph, "_update_failed", failures.append)
        tool.nfev_spin.setValue(500)
        assert tool._run_fit()
        qtbot.wait_until(lambda: graph.pending_request(uid) is None, timeout=10000)
        assert len(failures) == 1
        assert graph.current_revision(uid) == accepted
        xr.testing.assert_identical(graph.tool_report(uid), report)


def _signed_script_input(manager, scan, path):
    from erlab._code_trust import CodeTrustReason
    from tests.interactive.imagetool.manager.helpers import legacy_script_provenance

    source = manager.add_imagetool(
        itool(scan + 1, manager=False, execute=False), show=False
    )
    index = manager.add_imagetool(
        itool(scan, manager=False, execute=False),
        show=False,
        provenance_spec=legacy_script_provenance(
            manager,
            (source,),
            operation_label="Subtract",
            operation_code="derived = data_0 - 1",
        ),
    )
    manager._workspace_controller.saving._save_workspace_document(path)
    _reopen(manager, path)
    assert manager._workspace_state.code_trust.reason == CodeTrustReason.SIGNATURE
    return index


def test_update_uses_the_admitted_program_without_a_window_cache(
    manager_context, tmp_path
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    with manager_context() as manager:
        scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
        index = _signed_script_input(manager, scan, tmp_path / "program.itws")
        manager.get_imagetool(index)
        node = manager._node_for_target(index)
        graph = manager._operations.graph
        tools = ToolsNamespace(manager)
        tools[0].replace(scan + 10)
        assert manager._operations.update(node.uid)
        xr.testing.assert_identical(node.current_public_data(), scan + 9)
        accepted = graph.initial_program(node.uid)
        assert accepted is not None
        node._provenance_spec = None
        assert manager._operations.history_spec(node) == accepted
        assert node.persistence_provenance_spec == accepted
        tools[0].replace(scan + 20)
        graph.refresh(node.uid)
        xr.testing.assert_identical(node.current_public_data(), scan + 19)
        assert graph.dependency_status(node.uid) == "current"


@pytest.mark.parametrize("action", ["close", "reject"])
def test_program_keeps_its_revision_when_an_output_closes_or_fails(
    manager_context, monkeypatch, tmp_path, action
):
    from erlab._provenance._operations import ThinOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    with manager_context() as manager:
        scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
        index = _signed_script_input(manager, scan, tmp_path / "program.itws")
        node = manager._node_for_target(index)
        uid = node.uid
        operations = manager._operations
        tools = ToolsNamespace(manager)
        tools[0].replace(scan + 10)
        assert operations.update(uid)
        original = current_workspace_code_trust_manifest(manager)
        key = operations.graph.current_revision(uid)
        if action == "close":
            tools.itool(tools[index] + 1, manager=True, execute=False)
            manager.remove_imagetool(index + 1)
        else:
            with _reject_installation(operations.graph, monkeypatch):
                operations.submit(
                    ThinOperation(mode="global", factor=2),
                    {"data": Follow(uid)},
                    placement="replace",
                    destination=uid,
                    output_name="thinned",
                )
        assert key in manager._provenance_revisions.revision_ids
        assert operations.graph.current_revision(uid) == key
        assert current_workspace_code_trust_manifest(manager) == original
        tools[0].replace(scan + 20)
        assert operations.update(uid)
        xr.testing.assert_identical(node.current_public_data(), scan + 19)


@pytest.mark.parametrize("action", ["replace", "filter", "refresh", "console"])
def test_first_use_of_signed_input_waits_for_publication(
    manager_context, monkeypatch, tmp_path, action
):
    from erlab._provenance._operations import ThinOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    with manager_context() as manager:
        scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
        index = _signed_script_input(manager, scan, tmp_path / "program.itws")
        window = manager.get_imagetool(index)
        uid = manager._node_for_target(index).uid
        operations = manager._operations
        if action == "refresh":
            ToolsNamespace(manager)[0].replace(scan + 10)
        manager._flush_idle_work(force=True)
        source = manager._node_for_target(0).uid
        assert operations.graph.followers(source) == (uid,)
        before = operations.graph.dependency_status(uid)
        trust = manager._workspace_state.code_trust
        workspace = manager._workspace_controller
        revisions = manager._provenance_revisions.revision_ids
        published = []
        failures = []

        def apply():
            if action == "console":
                result = ToolsNamespace(manager)[index] + 1
                xr.testing.assert_identical(result.data, scan + 1)
            elif action == "filter":
                window.slicer_area.apply_filter_operation(
                    BoxcarFilterOperation(size={"x": 3})
                )
            elif action == "refresh":
                return operations.update(uid)
            else:
                operations.submit(
                    ThinOperation(mode="global", factor=2),
                    {"data": Follow(uid)},
                    placement="replace",
                    destination=uid,
                    output_name="thinned",
                )
            return True

        def reject(*args, **kwargs):
            raise ValueError("Rejected first calculation")

        def record_publication():
            graph = operations.graph
            published.append(graph.current_revision(uid) if uid in graph else None)

        monkeypatch.setattr(workspace, "_notify_code_trust_changed", record_publication)
        with monkeypatch.context() as patch:
            if action == "console":
                patch.setattr(workspace, "_commit_provenance_change", reject)
            elif action == "filter":
                patch.setattr(window.slicer_area, "_stage_display_filter", reject)
            else:
                patch.setattr(operations, "_check_routines", reject)
            if action == "refresh":
                patch.setattr(operations, "_update_failed", failures.append)
                assert not apply()
                assert len(failures) == 1
                assert isinstance(failures[0], ValueError)
            else:
                with pytest.raises(ValueError, match="Rejected first calculation"):
                    apply()
        assert uid not in operations.graph
        assert operations.graph.followers(source) == (uid,)
        assert operations.graph.live_sources(uid) == (source,)
        assert operations.graph.dependency_status(uid) == before
        assert manager._provenance_revisions.revision_ids == revisions
        assert not published
        assert manager._workspace_state.code_trust == trust
        assert apply()
        assert published == [operations.graph.current_revision(uid)]
        manifest = current_workspace_code_trust_manifest(manager)
        assert manager._workspace_state.code_trust.manifest == manifest
        assert len(manifest.entries) == 1
        assert workspace.issue_code_execution_capability(manifest.entries) is not None


@pytest.mark.parametrize("follow", [True, False], ids=["live", "fixed"])
@pytest.mark.parametrize("stage", ["inputs", "node", "window", "connected", "review"])
def test_failed_editor_binding_does_not_admit_a_window(
    manager_context, qtbot, monkeypatch, tmp_path, stage, follow
):
    from qtpy import QtWidgets

    with manager_context() as manager:
        tool, scan = _output_tool(DerivativeTool, None, None)
        qtbot.addWidget(tool)
        tool.set_script_inputs(
            (ScriptInput(name="data", data_role="displayed", follow_source=follow),),
            primary_input="data",
        )
        index = _signed_script_input(manager, scan, tmp_path / "input.itws")
        graph = manager._operations.graph
        workspace = manager._workspace_controller
        parent = manager._node_for_target(index)
        entries = graph.entry_ids
        revisions = graph.revision_ids
        checkpoints = manager._provenance_revisions.revision_ids
        bindings = parent.snapshot_revision_bindings()
        trust = manager._workspace_state.code_trust
        owner, method = {
            "inputs": (tool, "_bind_calculation_inputs"),
            "node": (manager, "_register_child_node"),
            "window": (manager, "_register_interaction_window"),
            "connected": (manager._operations, "_check_routines"),
            "review": (manager._workspace_controller, "_commit_provenance_change"),
        }[stage]
        bind = getattr(owner, method)
        issuer = tool._code_trust_capability_issuer
        shortcuts = tool.findChildren(QtWidgets.QShortcut)
        original = tool.tool_data
        attempts = []

        def reject(*args, **kwargs):
            bind(*args, **kwargs)
            attempts.append(tool._calculation_node)
            if len(attempts) == 1:
                raise ValueError("Rejected editor attachment")

        notifications = []
        with monkeypatch.context() as patch:
            patch.setattr(owner, method, reject)
            patch.setattr(
                workspace,
                "_notify_code_trust_changed",
                lambda: notifications.append(manager._workspace_state.code_trust),
            )
            # A log or error dialog can keep the traceback alive after rollback.
            with pytest.raises(ValueError, match="Rejected editor attachment") as error:
                manager.add_childtool(tool, script_inputs={"data": index}, show=False)
        assert error.value.__traceback__ is not None
        assert graph.entry_ids == entries
        assert graph.revision_ids == revisions
        assert manager._provenance_revisions.revision_ids == checkpoints
        assert parent.snapshot_revision_bindings() == bindings
        assert not parent._childtool_indices
        assert tool._calculation_node is None
        assert attempts
        assert all(attempt is None for attempt in attempts)
        assert tool._code_trust_capability_issuer is issuer
        assert not notifications
        assert manager._workspace_state.code_trust == trust
        assert tool.findChildren(QtWidgets.QShortcut) == shortcuts
        xr.testing.assert_identical(tool.tool_data, original)
        uid = manager.add_childtool(tool, script_inputs={"data": index}, show=False)
        assert tuple(parent._childtool_indices) == (uid,)
        xr.testing.assert_identical(_value(graph, uid), tool.result)


def test_editor_observers_use_committed_inputs_and_permissions(
    manager_context, monkeypatch
):
    from erlab.interactive._code_trust import untrusted_document_trust

    with manager_context() as manager, monkeypatch.context() as patch:
        tool, scan = _output_tool(DerivativeTool, None, None)
        index = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        parent = manager._node_for_target(index)
        manager._workspace_state.code_trust = untrusted_document_trust()
        graph = manager._operations.graph
        actions, results, approvals = [], [], []

        def approval_changed():
            approvals.append(
                (
                    tool._input_owner,
                    tuple(
                        (item.node_uid, item.revision_id) for item in tool.script_inputs
                    ),
                    tool._current_document_trust()
                    == manager._workspace_state.code_trust,
                )
            )

        def observe():
            owner = tool._input_owner
            return (
                graph.current_revision(owner.uid) if owner else None,
                tool._code_trust_capability_issuer is not None,
                owner is not None and owner.uid in manager._workspace_state.dirty_added,
                tuple(parent._childtool_indices),
            )

        patch.setattr(tool, "_code_trust_changed", approval_changed)

        def action_changed():
            actions.append(observe())

        def data_changed():
            results.append(observe())

        tool.reload_data_action.changed.connect(action_changed)
        tool.sigDataChanged.connect(data_changed)
        try:
            uid = add_source_childtool(manager, tool, index, show=False)
        finally:
            tool.reload_data_action.changed.disconnect(action_changed)
            tool.sigDataChanged.disconnect(data_changed)
        expected = (graph.current_revision(uid), True, True, (uid,))
        assert actions
        assert all(state == expected for state in actions)
        assert results == [expected]
        node = manager._node_for_target(uid)
        expected_inputs = ((parent.uid, graph.current_revision(parent.uid)),)
        assert approvals == [(node, expected_inputs, True)]


def test_workspace_approval_observes_the_committed_edit(manager_context, monkeypatch):
    from erlab.interactive._code_trust import untrusted_document_trust

    with manager_context() as manager, monkeypatch.context() as patch:
        tool, _, uid, _ = _derivative(manager)
        graph = manager._operations.graph
        before = graph.current_revision(uid)
        manager._workspace_state.code_trust = untrusted_document_trust()
        controller = manager._workspace_controller
        review = controller._commit_provenance_change
        reviewed, observed = [], []

        def inspect(*args, **kwargs):
            reviewed.append(graph.current_revision(uid))
            return review(*args, **kwargs)

        def approval_changed():
            observed.append(graph.current_revision(uid))

        patch.setattr(controller, "_commit_provenance_change", inspect)
        patch.setattr(tool, "_code_trust_changed", approval_changed)
        tool.tab_widget.setCurrentIndex(1)
        current = graph.current_revision(uid)
        assert current != before
        assert reviewed == [current]
        assert observed == [current]


@pytest.mark.parametrize("action", ["restore", "clear"])
def test_window_installs_the_graph_filter(manager_context, monkeypatch, action):
    from erlab._provenance._records import DisplayFilter

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        index = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        node = manager._node_for_target(index)
        area = node.slicer_area
        operations = manager._operations
        op = BoxcarFilterOperation(size={"x": 3})
        if action == "restore":
            # A saved filter can refer to an earlier scan's dimension order.
            operations.submit_filters(
                {node.uid: DisplayFilter(operation=op, input_dims=("a", "b"))}
            )
            expected = op.apply(scan)
        else:
            area.apply_filter_operation(op)
            monkeypatch.setattr(area, "_recorded_filter", None)
            monkeypatch.setattr(area, "_applied_func", None)
            operations.submit_filters({node.uid: None})
            expected = scan
        graph = operations.graph
        assert area._recorded_filter == graph.display_filter(node.uid)
        xr.testing.assert_identical(_value(graph, node.uid), expected)
        xr.testing.assert_identical(area.displayed_data, expected)


def test_restore_filter_uses_one_graph_calculation(manager_context, monkeypatch):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        index = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        source = manager._node_for_target(index)
        uid = _renamed_child(manager, source.uid)
        area = manager._node_for_target(uid).slicer_area
        graph = manager._operations.graph
        op = BoxcarFilterOperation(size={"x": 3})
        expected = op.apply(scan.rename("dependent"))
        area.apply_filter_operation(op)
        state = area.state
        area.apply_filter_operation(None)
        calls = []
        evaluate = BoxcarFilterOperation.evaluate

        def count(operation, operands):
            calls.append(operation)
            return evaluate(operation, operands)

        monkeypatch.setattr(BoxcarFilterOperation, "evaluate", count)
        area.state = state
        assert calls == [op]
        assert graph.display_filter(uid).operation == op
        xr.testing.assert_identical(_value(graph, uid), expected)
        xr.testing.assert_identical(area.displayed_data, expected)


def test_auto_chunk_signals_see_the_filtered_image(manager_context, tmp_path):
    with manager_context() as manager:
        index, scan, _ = _open_fit_scan(manager, tmp_path)
        area = manager.get_imagetool(index).slicer_area
        area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
        expected = scan - scan.min("x")
        observed = []

        def capture(*_):
            observed.append(area.data.copy(deep=True))

        for signal in (
            area.sigCursorCountChanged,
            area.sigCurrentCursorChanged,
            area.sigCursorColorsChanged,
            area.sigBinChanged,
            area.sigTwinChanged,
            area.sigDataBackingChanged,
            area.sigIndexChanged,
        ):
            signal.connect(capture)
        area._auto_chunk()
        assert area.data_chunked
        assert observed
        for image in observed:
            xr.testing.assert_allclose(image, expected)


def test_accepted_filter_never_imports_plot_pixels(manager_context, tmp_path):
    with manager_context() as manager:
        index, scan, _ = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        graph = manager._operations.graph
        area = source.slicer_area
        manager._operations.observe(source)
        op = BoxcarFilterOperation(size={"x": 3})
        correct = op.apply(scan)
        area.apply_filter_operation(op, preview=True)
        assert area._applied_filter_data is not None
        area._applied_filter_data = xr.full_like(area._applied_filter_data, 999.0)
        area._accept_display_filter(op, reuse_preview=True)
        xr.testing.assert_allclose(_value(graph, source.uid), correct)
        xr.testing.assert_allclose(source.current_public_data(), correct)


def test_override_of_connected_child_follows_next_scan(
    manager_context, qtbot, tmp_path
):
    with manager_context() as manager:
        index, scan, _ = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        uid = _renamed_child(manager, source.uid)
        child = manager._child_node(uid)
        child._set_source_auto_update(True)
        override = (scan + 10).rename("manual")
        manager._data_replace([override], [uid])
        manager._flush_idle_work(force=True)
        graph = manager._operations.graph
        xr.testing.assert_identical(child.current_public_data(), override)
        assert not list(graph.recorded_inputs(uid))
        assert graph.live_sources(uid) == (source.uid,)
        assert graph.auto_enabled(uid)
        manager._data_replace([scan + 3], [index])
        manager._flush_idle_work(force=True)
        qtbot.wait_until(lambda: graph.source_state(uid) == "fresh")
        xr.testing.assert_identical(
            child.current_public_data(), (scan + 3).rename("dependent")
        )


@pytest.mark.parametrize("undo_child", [False, True])
def test_linked_auto_update_retains_undo(manager_context, tmp_path, qtbot, undo_child):
    with manager_context() as manager:
        index, scan, _ = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        uid = _renamed_child(manager, source.uid)
        child = manager._child_node(uid)
        child._set_source_auto_update(True)
        manager.link_imagetools(index, uid)
        source.slicer_area.transpose_main_image()
        manager._flush_idle_work(force=True)
        qtbot.wait_until(lambda: child.source_state == "fresh")
        for node in source, child:
            assert node.slicer_area.data.dims == scan.T.dims
        (child if undo_child else source).slicer_area.undo()
        for node in source, child:
            assert node.slicer_area.data.dims == scan.dims
        source.slicer_area.redo()
        for node in source, child:
            assert node.slicer_area.data.dims == scan.T.dims


def test_layout_and_undo_keep_dependents_fresh(manager_context, tmp_path):
    with manager_context() as manager:
        index, scan, _ = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        uid = _renamed_child(manager, source.uid)
        graph = manager._operations.graph
        revision = graph.current_revision(source.uid)
        for _ in range(3):
            source.slicer_area.transpose_main_image()
            assert graph.current_revision(source.uid) == revision
            assert not graph.is_stale(uid)
            source.slicer_area.undo()
            assert not graph.is_stale(uid)
        xr.testing.assert_identical(source.slicer_area.displayed_data, scan)
        assert len(graph.recorded_lineage(graph.source_revision(source.uid))) == 1


def test_calculated_child_status_action_updates_data(
    manager_context, tmp_path, monkeypatch
):
    from qtpy import QtWidgets

    with manager_context() as manager:
        index, scan, _ = _open_fit_scan(manager, tmp_path)
        source = manager._node_for_target(index)
        uid = _renamed_child(manager, source.uid)
        node = manager._child_node(uid)
        source.slicer_area.replace_source_data(scan + 3)
        manager._flush_idle_work(force=True)
        assert node.source_state == "stale"

        def accept(dialog):
            dialog.auto_update_check.setChecked(True)
            dialog.update_button.click()
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(
            erlab.interactive.utils._ToolSourceUpdateDialog, "exec", accept
        )
        node.show_source_update_dialog()
        manager._flush_idle_work(force=True)
        assert node.source_auto_update
        xr.testing.assert_identical(
            node.current_public_data(), (scan + 3).rename("dependent")
        )
