import contextlib
import datetime
import errno
import hashlib
import json
import os
import pathlib
import shutil
import sys
import threading
import time
import types
import typing
import warnings
from collections.abc import Callable, Iterator

import h5py
import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive.imagetool.manager._widgets as manager_widgets
import erlab.interactive.imagetool.manager._workspace._arrays as workspace_arrays
import erlab.interactive.imagetool.manager._workspace._format as workspace_format
import erlab.interactive.imagetool.manager._workspace._saving as workspace_saving
import erlab.interactive.imagetool.manager._workspace._state as workspace_state
import erlab.interactive.imagetool.manager._workspace._storage as workspace_storage
import erlab.interactive.imagetool.manager._workspace._store as workspace_store
from erlab._provenance import Follow, ProvenanceGraph
from erlab._provenance._document import GraphDocument, SelectedSteps
from erlab._provenance._model import (
    FileDataSelection,
    ReplayStep,
    ScriptInput,
    ToolProvenanceSpec,
    full_data,
    parse_tool_provenance_spec,
    script,
    stamp_operation_group,
)
from erlab._provenance._operations import (
    ArithmeticOperation,
    AssignAttrsOperation,
    ExtensionRoutineOperation,
    GaussianFilterOperation,
    ImageToolSelectionSourceBinding,
    InterpolationFromInputOperation,
    IselOperation,
    NormalizeOperation,
    QSelAggregationOperation,
    ScriptCodeOperation,
    ShiftFromInputOperation,
    ThinOperation,
)
from erlab._provenance._records import DisplayFilter
from erlab._provenance._revisions import _ProvenanceRevisionStore
from erlab.interactive import _persistence_constants
from erlab.interactive._figurecomposer import FigureComposerTool, FigureSourceState
from erlab.interactive._options.schema import AppOptions
from erlab.interactive.derivative import DerivativeTool
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager import ImageToolManager
from erlab.interactive.imagetool.manager._extensions._models import (
    _WorkspaceScriptRequirement,
)
from erlab.interactive.imagetool.manager._metadata_editor import (
    MetadataCellEdit,
    MetadataField,
)
from erlab.interactive.imagetool.manager._operation_graph import _ManagedOperations
from erlab.interactive.imagetool.manager._workspace import (
    _controller as workspace_controller,
)
from erlab.interactive.kspace import KspaceTool
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    action_map_by_object_name,
    adopt_workspace_path,
    copy_full_code_for_uid,
    select_child_tool,
    select_tools,
)
from tests.interactive.imagetool.manager.workspace._support import (
    _AddedTimeChildTool,
    _assert_no_workspace_internal_groups,
    _assert_rich_workspace_attr,
    _assert_tool_results_stored_once,
    _compute_first_value,
    _current_workspace_manifest,
    _current_workspace_payload_attrs,
    _current_workspace_payload_path,
    _edit_current_workspace_payload_attrs,
    _legacy_tree_manifest,
    _open_external_file_backed_hdf5_imagetool_data,
    _open_external_lazy_hdf5_imagetool_data,
    _released_workspace,
    _request_workspace_save_and_wait,
    _request_workspace_save_as_and_wait,
    _rich_workspace_attr_value,
    _save_legacy_generation,
    _wait_for_workspace_cleanup,
    _workspace_test_file_spec,
    _write_transaction_test_workspace,
    add_source_childtool,
    assert_numpy_backed,
)


@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize("legacy_null", [False, True])
def test_workspace_figure_preserves_shift_nan_provenance(
    qtbot, tmp_path, manager_context, visible, legacy_null
) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(2, 6),
        dims=("y", "x"),
        coords={"y": [0, 1], "x": np.arange(6.0)},
        name="shifted",
    )
    operation = ShiftFromInputOperation(along="x")
    shifted = operation.apply_with_inputs(data, {"shift": xr.DataArray(1.0)})
    spec = script(
        start_label="Shift ImageTool data",
        active_name="shifted",
        script_inputs=(ScriptInput(name="data"), ScriptInput(name="shift")),
        primary_input="data",
        steps=(ReplayStep(operation=operation, input_bindings={"shift": "shift"}),),
    )
    path = tmp_path / "shifted-figure.itws"
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(shifted, _in_manager=True),
            show=False,
        )
        source = manager._node_for_target(index)
        figure = FigureComposerTool.from_sources(
            {"shifted": shifted},
            sources=(
                FigureSourceState(
                    name="shifted",
                    node_uid=source.uid,
                    node_snapshot_token=source.snapshot_token,
                    provenance_spec=spec.model_dump(mode="json"),
                ),
            ),
            operations=(),
            primary_source="shifted",
        )
        uid = manager.add_figuretool(figure, show=visible)
        manager._workspace_controller.saving._save_workspace_document(path)
        attrs = _current_workspace_payload_attrs(path, f"figures/{uid}")
        state = json.loads(attrs["tool_state"])
        assert np.isnan(
            state["sources"][0]["provenance_spec"]["steps"][0]["operation"]["cval"]
        )
        if legacy_null:
            state["sources"][0]["provenance_spec"]["steps"][0]["operation"]["cval"] = (
                None
            )
            with _edit_current_workspace_payload_attrs(path, f"figures/{uid}") as attrs:
                attrs["tool_state"] = json.dumps(state)

        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._child_node(uid)
        assert node.materialize_pending_workspace_payload()
        restored = node.tool_window
        assert isinstance(restored, FigureComposerTool)
        history = parse_tool_provenance_spec(
            restored.source_states()[0].provenance_spec
        )
        assert history is not None
        assert np.isnan(history.steps[0].operation.cval)
        xr.testing.assert_identical(restored.source_data()["shifted"], shifted)
        manager._workspace_controller._mark_node_state_dirty(uid)
        manager._workspace_controller.saving._save_workspace_document(path)
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )


def _released_editor(tmp_path, name, visible):
    path = _released_workspace(tmp_path, f"v3.30.1-{name}")
    manifest = _current_workspace_manifest(path)
    (editor,) = (
        entry
        for entry in workspace_format._iter_workspace_manifest_node_entries(manifest)
        if entry["path"].startswith("0/childtools/")
    )
    if visible:
        with _edit_current_workspace_payload_attrs(path, editor["path"]) as attrs:
            attrs["tool_window_state"] = json.dumps({"visible": True})
    return path, editor["uid"]


@pytest.mark.parametrize("visible", [False, True])
def test_first_output_from_released_editor(
    manager_context, monkeypatch, tmp_path, qtbot, visible
):
    path, uid = _released_editor(tmp_path, "kspace", visible)
    with manager_context() as manager:
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert (manager._child_node(uid).tool_window is not None) == visible
        scan = manager._node_for_target(0).current_public_data()
        editor = KspaceTool(scan, data_name="scan")
        qtbot.addWidget(editor)
        expected = editor.output_imagetool_data(editor.Output.CONVERTED)
        restored = manager.get_childtool(uid)
        assert uid in manager._operations.graph
        monkeypatch.setattr(
            restored,
            "_initial_calculation",
            lambda: pytest.fail("Opening a view read the tool input again"),
        )
        result = restored._launch_output_imagetool(output_id=restored.Output.CONVERTED)
        xr.testing.assert_allclose(result.slicer_area._data, expected)


def test_declared_result_saved_without_recipe_or_output_window(
    qtbot, tmp_path, manager_context, test_data
) -> None:
    from erlab.interactive.utils import ToolImageOutputDefinition, ToolWindow

    class _CalibrationTool(_AddedTimeChildTool):
        IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
            "calibration.error": ToolImageOutputDefinition(
                data_method="_error_data", result_key="error", additional_result=True
            ),
            "calibration.result": ToolImageOutputDefinition(
                data_method="_calibrated_data", result_key="calibrated"
            ),
            "calibration.plot": ToolImageOutputDefinition(data_method="_plot_data"),
        }
        result: xr.DataArray | None = None
        error: xr.DataArray | None = None
        plot_calls = 0

        def _bind_calculation_inputs(self, inputs):
            self._data = inputs["data"]

        def _calibrated_data(self):
            return self.result

        def _error_data(self):
            return self.error

        def _plot_data(self):
            self.plot_calls += 1
            return None if self.result is None else self.result + 1

        def _graph_output_step(self, output_id):
            if output_id == "calibration.plot":
                return ArithmeticOperation(symbol="+", scalar=1)
            return super()._graph_output_step(output_id)

        def _restore_persistence_data_items(self, data_items, ds):
            self.result = data_items.get("calibrated")
            self.error = data_items.get("error")

    expected = (test_data * 2.5).rename("corrected")
    error = (test_data * 0.1).rename("uncertainty")
    workspace = tmp_path / "calibration.itws"
    standalone = tmp_path / "calibration.h5"
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            show=False,
        )
        scan = manager.get_imagetool(index).slicer_area.displayed_data
        tool = _CalibrationTool(scan)
        uid = add_source_childtool(manager, tool, index, show=True)
        controller = manager._workspace_controller
        manager._operations.observe(manager._child_node(uid))
        controller.saving._save_workspace_document(workspace)
        assert "calibrated" not in tool.to_dataset()
        assert tool._launch_output_imagetool(output_id="calibration.result") is None
        graph = manager._operations.graph
        # A listener can inspect the accepted calculation as soon as it is shown.
        observed = []
        tool.sigInfoChanged.connect(
            lambda: observed.append(graph.tool_result_revisions(uid))
        )
        tool._import_results(
            calibrated=expected.copy(deep=True), error=error.copy(deep=True)
        )
        assert observed[0] == graph.tool_result_revisions(uid)
        controller.saving._save_workspace_document(workspace)
        assert not manager._child_node(uid)._childtool_indices
        assert tool.plot_calls == 0
        revision = graph.current_revision(uid)
        assert revision in graph.checkpoint_ids
        xr.testing.assert_identical(graph.data(revision), expected)
        extra = dict(graph.entry(uid).outputs)["calibration.error"]
        assert graph.revision(extra).checkpointed
        xr.testing.assert_identical(graph.data(extra), error)

        # Closing the last view must leave both accepted arrays in the graph.
        view = tool._launch_output_imagetool(output_id="calibration.error")
        manager._remove_childtool(manager._node_uid_from_window(view), preflight=False)
        assert graph.tool_result_revisions(uid) == {
            None: revision,
            "calibration.error": extra,
        }
        controller.saving._save_workspace_document(workspace)
        _assert_tool_results_stored_once(
            workspace, uid, calibrated=expected, error=error
        )
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=False, mark_dirty=False, select=False
        )
        restored = manager.get_childtool(uid)
        xr.testing.assert_identical(restored.result, expected)
        xr.testing.assert_identical(restored.error, error)
        restored.to_file(standalone)
        plot = restored._launch_output_imagetool(output_id="calibration.plot")
        graph = manager._operations.graph
        plot_uid = manager._node_uid_from_window(plot)
        assert graph.has_recipe(plot_uid)
        assert graph.followed_entries(plot_uid) == {uid}
        xr.testing.assert_identical(plot.slicer_area.data, expected + 1)
        assert restored.plot_calls == 0
        restored._import_results()
        controller.saving._save_workspace_document(workspace)
        assert manager._operations.graph.entry(uid).preview_unavailable
        assert restored.plot_calls == 0
        assert restored._launch_output_imagetool(output_id="calibration.plot") is None
        xr.testing.assert_identical(plot.slicer_area.data, expected + 1)

    workspace.unlink()
    exported = ToolWindow.from_file(standalone)
    qtbot.addWidget(exported)
    xr.testing.assert_identical(exported.tool_data, scan)
    xr.testing.assert_identical(exported.result, expected)
    xr.testing.assert_identical(exported.error, error)
    standalone_plot = exported._launch_output_imagetool(output_id="calibration.plot")
    qtbot.addWidget(standalone_plot)
    xr.testing.assert_identical(standalone_plot.slicer_area.data, expected + 1)
    assert exported.plot_calls == 1


@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize("embedded", [False, True])
def test_tool_result_checkpoint_before_first_output(
    qtbot, tmp_path, manager_context, monkeypatch, visible, embedded
) -> None:
    from erlab.analysis.image.ml import _denoise
    from erlab.interactive._dntool import DenoiseTool

    def unexpected(*args, **kwargs):
        pytest.fail("A saved result must not be encoded as a tool blob or recalculated")

    monkeypatch.setattr(_denoise, "_predict", unexpected)
    copy = tmp_path / "copy.itws"
    with manager_context() as manager:
        controller = manager._workspace_controller
        if embedded:
            # Read the numerical result that v3.30.1 stored in the editor.
            path, uid = _released_editor(tmp_path, "denoise", visible)
            payload = _current_workspace_payload_path(path, f"0/childtools/{uid}")
            with h5py.File(path) as saved:
                expected = erlab.interactive.utils._tool_data_from_blob(
                    xr.DataArray(saved[payload]["denoised"][...])
                )
            assert controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            assert (manager._child_node(uid).tool_window is not None) == visible
            xr.testing.assert_identical(manager.get_childtool(uid).result, expected)
        else:
            path = tmp_path / "tool.itws"
            data = xr.DataArray(
                np.arange(30.0).reshape(5, 6) ** 2,
                coords={"beta": np.arange(5.0), "eV": np.arange(6.0)},
                name="spectrum",
            )
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
                show=False,
            )
            tool = DenoiseTool(data, data_name="spectrum")
            uid = add_source_childtool(manager, tool, 0, show=visible)
            with monkeypatch.context() as patch:
                patch.setattr(_denoise, "_load_session", lambda *a, **kw: (None, None))
                patch.setattr(_denoise, "_predict", lambda _, image, *a, **kw: image)
                tool.tta_check.setChecked(False)
                tool.energy_spin.setValue(8)
                tool.angle_spin.setValue(10)
                tool.denoise()
                qtbot.wait_until(tool.open_btn.isEnabled)
            expected = tool.result.copy(deep=True)
        assert not manager._child_node(uid)._childtool_indices
        with monkeypatch.context() as patch:
            patch.setattr(erlab.interactive.utils, "_tool_data_to_blob", unexpected)
            controller.saving._save_workspace_document(path)
        _assert_tool_results_stored_once(path, uid, denoised=expected)
        attrs = _current_workspace_payload_attrs(path, f"0/childtools/{uid}")
        references = json.loads(attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR])
        assert references["denoised"] == {"kind": "graph_result"}
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._child_node(uid)
        assert (node.pending_workspace_tool_payload is None) == visible
        manager._node_for_target(0).show()
        qtbot.wait_until(lambda: manager.is_workspace_modified)

        def no_rebuild(*args, **kwargs):
            raise AssertionError("Showing a scan revisited stored calculations")

        with monkeypatch.context() as patch:
            patch.setattr(GraphDocument, "capture", no_rebuild)
            patch.setattr(workspace_store.WorkspaceStore, "_check_revision", no_rebuild)
            patch.setattr(workspace_store.WorkspaceStore, "_check_window", no_rebuild)
            assert _request_workspace_save_and_wait(qtbot, manager)
            _wait_for_workspace_cleanup(qtbot, controller)
        controller.saving._save_workspace_document(copy)
        assert (node.pending_workspace_tool_payload is None) == visible
        _assert_tool_results_stored_once(copy, uid, denoised=expected)
        assert node.materialize_pending_workspace_payload()
        restored = manager.get_childtool(uid)
        xr.testing.assert_identical(restored.result, expected)
        restored.open_itool()
        (output,) = node._childtool_indices
        xr.testing.assert_identical(
            manager.get_imagetool(output).slicer_area.data, expected
        )
        if visible:
            # A script input also retains the output. The view still uses
            # the same accepted array even with a second history reader.
            manager._lineage_controller._script_input_for_node(
                manager._child_node(output)
            )
        controller.saving._save_workspace_document(copy)
        _assert_tool_results_stored_once(copy, uid, denoised=expected)

        # Import the first save with the original IDs already in use. The
        # editor must find its own checkpoint before and after ID rebasing.
        assert controller.loading._load_workspace_file(
            path, replace=False, associate=False, mark_dirty=True, select=False
        )
        (imported,) = manager._node_for_target(1)._childtool_indices
        graph = manager._operations.graph
        assert graph.current_revision(imported) != graph.current_revision(uid)
        assert manager._child_node(imported).materialize_pending_workspace_payload()
        xr.testing.assert_identical(manager.get_childtool(imported).result, expected)


def test_manager_workspace_saves_added_time_for_all_node_kinds(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    root_added = datetime.datetime(
        2024, 1, 2, 3, 4, 5, tzinfo=datetime.timezone(datetime.timedelta(hours=9))
    )
    child_added = datetime.datetime(
        2024, 1, 3, 4, 5, 6, tzinfo=datetime.timezone(datetime.timedelta(hours=-5))
    )
    tool_added = datetime.datetime(2024, 1, 4, 5, 6, 7, tzinfo=datetime.UTC)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            show=False,
            created_time=root_added,
        )
        child_uid = manager.add_imagetool_child(
            erlab.interactive.imagetool.ImageTool(test_data + 1, _in_manager=True),
            root_index,
            show=False,
            created_time=child_added,
        )
        tool_uid = add_source_childtool(
            manager,
            _AddedTimeChildTool(test_data),
            root_index,
            show=False,
            created_time=tool_added,
        )

        fname = tmp_path / "added-time.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

    manifest = _current_workspace_manifest(fname)
    attrs_by_uid = {
        str(entry["uid"]): workspace_format._restore_workspace_manifest_attrs(
            entry["payload_attrs"]
        )
        for entry in workspace_format._iter_workspace_manifest_node_entries(manifest)
    }
    root_uid = next(
        str(entry["uid"])
        for entry in workspace_format._iter_workspace_manifest_node_entries(manifest)
        if entry["path"] == "0"
    )
    assert attrs_by_uid[root_uid]["manager_node_added_at"] == root_added.isoformat(
        timespec="seconds"
    )
    assert attrs_by_uid[child_uid]["manager_node_added_at"] == child_added.isoformat(
        timespec="seconds"
    )
    assert attrs_by_uid[tool_uid]["manager_node_added_at"] == tool_added.isoformat(
        timespec="seconds"
    )


@pytest.mark.parametrize("rewrite", [False, True])
def test_migrate_singleton_attributes(manager_context, tmp_path, rewrite):
    path = tmp_path / "singleton.itws"
    scan = xr.DataArray(
        np.arange(20.0).reshape(5, 4), coords={"x": np.arange(5), "y": np.arange(4)}
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        _save_legacy_generation(manager, path)

    # The released h5py writer stored actual scalars and vectors directly.
    payload = _current_workspace_payload_path(path, "0")
    with h5py.File(path, "r+") as file:
        for name in (_persistence_constants.ITOOL_DATA_NAME, "x"):
            attrs = file[payload][name].attrs
            attrs["temperature"] = 3.25
            attrs["offsets"] = np.array([3.25], dtype=np.float32)

    with manager_context() as manager:
        controller = manager._workspace_controller

        def reopen():
            assert controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            data = manager._node_for_target(0).current_public_data()
            for var in (data, data.x):
                assert np.isscalar(var.attrs["temperature"])
                assert var.attrs["temperature"] == 3.25
                np.testing.assert_array_equal(
                    var.attrs["offsets"],
                    np.array([3.25], dtype=np.float32),
                    strict=True,
                )
            return data

        original = reopen()
        if rewrite:
            manager._node_for_target(0).slicer_area.replace_source_data(
                original.copy(deep=True)
            )
        controller.saving._save_workspace_document(path)
        reopen()


def test_manager_workspace_restores_hidden_ktool_added_coordinates_and_angle_scales(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    options_model = AppOptions(ktool={"show_angle_scale_controls": False})
    data = xr.DataArray(
        np.arange(25.0).reshape((5, 5)),
        dims=("alpha", "eV"),
        coords={
            "alpha": np.linspace(-2.0, 2.0, 5),
            "eV": np.linspace(-1.0, -0.1, 5),
            "beta": 0.0,
            "xi": 0.0,
            "hv": 21.2,
        },
        attrs={"configuration": int(erlab.constants.AxesConfiguration.Type1)},
    )
    data.kspace.work_function = 4.5
    source_data = data.drop_vars("xi")

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = itool(source_data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(
            root,
            show=False,
            provenance_spec=full_data().to_replay_spec(),
        )

        kspace_tool = KspaceTool(
            source_data,
            data_name="scan",
            options_model=options_model,
            _input_coordinates={"hv": 21.2, "beta": 0.0, "xi": 0.0},
            _input_coordinate_edited_names=("xi",),
        )
        kspace_tool._angle_scale_spins["alpha"].setValue(1.25)
        kspace_tool._angle_scale_spins["beta"].setValue(0.75)
        expected = kspace_tool._converted_output()
        tool_uid = add_source_childtool(manager, kspace_tool, 0, show=False)

        workspace_path = tmp_path / "hidden-ktool-scales.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        saved_attrs = _current_workspace_payload_attrs(
            workspace_path, f"0/childtools/{tool_uid}"
        )
        references = json.loads(
            saved_attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR]
        )
        assert references[_persistence_constants.SAVED_TOOL_DATA_NAME] == {
            "kind": "graph_input"
        }
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        restored = manager.get_childtool(tool_uid)
        assert isinstance(restored, KspaceTool)
        layout = restored.offsets_group.layout()
        assert all(
            not layout.isRowVisible(spin)
            for spin in restored._angle_scale_spins.values()
        )
        assert layout.isRowVisible(restored._angle_scale_summary)
        assert restored.data.kspace.alpha_scale == pytest.approx(1.25)
        assert restored.data.kspace.beta_scale == pytest.approx(0.75)
        xr.testing.assert_allclose(restored._converted_output(), expected)
        code = restored.copy_code()
        assert "alpha_scale=1.25" in code
        assert "beta_scale=0.75" in code
        replay = _exec_generated_code(code, {"data": source_data})
        xr.testing.assert_allclose(replay["data_kconv"], expected)

        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        restored_again = manager.get_childtool(tool_uid)
        assert isinstance(restored_again, KspaceTool)
        assert restored_again.data.kspace.alpha_scale == pytest.approx(1.25)
        assert restored_again.data.kspace.beta_scale == pytest.approx(0.75)


@pytest.mark.parametrize("placement", ["detach", "nest"])
def test_save_from_first_inserted_row_reopens_all_results(
    manager_context, qtbot, tmp_path, monkeypatch, placement
):
    from erlab.interactive.imagetool.manager._operation_graph import OperationTarget

    with manager_context() as manager:
        controller = manager._workspace_controller
        path = tmp_path / "batch.itws"
        monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **kw: path)
        sources = [xr.DataArray(np.arange(12.0).reshape(3, 4) + i) for i in (0, 10)]
        targets = []
        for scan in sources:
            index = manager.add_imagetool(
                itool(scan, manager=False, execute=False), show=False
            )
            uid = manager._node_for_target(index).uid
            targets.append(
                OperationTarget(
                    (ArithmeticOperation.from_scalar("*", 2),),
                    {"data": Follow(uid)},
                    uid if placement == "nest" else None,
                )
            )
        finished = []
        inserted = manager.tree_view.model().rowsInserted

        def save_first(*args):
            inserted.disconnect(save_first)
            controller.save_as(native=False, on_finished=finished.append)

        inserted.connect(save_first)
        results = manager._operations.submit_many(
            targets, placement=placement, output_name="doubled"
        )
        qtbot.wait_until(lambda: bool(finished))
        assert finished == [True]
        _wait_for_workspace_cleanup(qtbot, controller)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        for uid, scan in zip(results, sources, strict=True):
            assert manager.get_imagetool(uid).isVisible()
            xr.testing.assert_equal(graph.data(graph.current_revision(uid)), 2 * scan)


def test_manager_workspace_layout_only_save_updates_root_manifest_only(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()
        root = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "layout-only.itws"
        controller = manager._workspace_controller
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_: str(fname)
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager)
        _wait_for_workspace_cleanup(qtbot, controller)

        manager.resize(manager.width() + 40, manager.height() + 30)
        qtbot.wait_until(lambda: manager.is_workspace_modified, timeout=5000)
        assert manager._workspace_state.layout_modified
        assert manager._workspace_controller._dirty_details_text()
        manager._mark_workspace_layout_dirty()

        def unexpected(*_args, **_kwargs):
            raise AssertionError("Manager geometry caused a full workspace save")

        monkeypatch.setattr(
            controller.saving, "_workspace_generation_save_snapshot", unexpected
        )

        assert _request_workspace_save_and_wait(qtbot, manager)
        assert not manager.is_workspace_modified

        manifest = _current_workspace_manifest(fname)
        assert "delta_save_count" not in manifest
        assert (
            manifest["manager_layout"]
            == manager._workspace_controller.saving._workspace_layout_snapshot()
        )


@pytest.mark.parametrize("read_first", [False, True])
def test_manager_workspace_restores_revision_history_without_recipe_execution(
    qtbot, tmp_path, test_data, manager_context, monkeypatch, read_first
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        index = manager.add_imagetool(root, show=False)
        node = manager._node_for_target(index)
        if read_first:
            item = manager._lineage_controller._script_input_for_node(node)
        first = node.revision_id_for_role("source")
        if read_first:
            assert first == item.revision_id
        expected_first = manager._provenance_revisions.resolve_data(first)
        node.slicer_area.replace_source_data(test_data + 10)
        assert node.current_revision_id is not None
        orphan = manager._provenance_revisions.add(test_data + 99)
        path = tmp_path / "history.itws"
        second = node.current_revision_id
        manager._workspace_controller.saving._save_workspace_document(path)
        assert node.current_revision_id == second
        assert manager._provenance_revisions.revision_ids == {first, second}
        assert second is not None
        manifest = _current_workspace_manifest(path)
        assert manifest["schema_version"] == 8
        assert not manifest["operation_graph"]["entries"]
        assert manifest["nodes"][0]["current_revision_id"] == second
        assert {entry["revision_id"] for entry in manifest["provenance_revisions"]} == {
            first,
            second,
        }
        assert orphan not in {
            entry["revision_id"] for entry in manifest["provenance_revisions"]
        }

        def _forbid_replay(*args, **kwargs):
            raise AssertionError("workspace load executed provenance")

        monkeypatch.setattr(ToolProvenanceSpec, "apply", _forbid_replay)
        manager.remove_all_tools()
        assert not manager._provenance_revisions.revision_ids
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager._node_for_target(0)
        assert restored.current_revision_id == second
        xr.testing.assert_identical(restored.data_for_role("source"), test_data + 10)
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(first).compute(), expected_first
        )
        records = manager._provenance_revisions.reachable([second])
        assert len(records) == 2
        assert all(
            record.checkpoint.source.file_path == str(path) for record in records
        )


@pytest.mark.parametrize("chunked", [False, True])
def test_workspace_preserves_scan_values_with_netcdf_attributes(
    manager_context, tmp_path, chunked
) -> None:
    scan = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        coords={"x": np.arange(4.0), "y": np.arange(6.0)},
        name="scan",
        attrs={"scale_factor": 2.0, "add_offset": 4.0, "missing_value": 0.0},
    )
    scan.x.attrs.update({"scale_factor": 3.0, "_FillValue": 0.0})
    scan.y.attrs["units"] = "seconds since start"
    expected = scan.isel(y=slice(None, None, 2))
    path = tmp_path / "scan.itws"
    with manager_context() as manager:
        source = scan.chunk({"y": 2}) if chunked else scan
        window = itool(source, manager=False, execute=False, auto_compute=False)
        index = manager.add_imagetool(window, show=False)
        operations = manager._operations
        operations.submit(
            ThinOperation(mode="per_dim", factors={"y": 2}),
            {"data": Follow(manager._node_for_target(index).uid)},
            placement="detach",
            output_name="thinned",
        )
        workspace = manager._workspace_controller
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )

        graph = manager._operations.graph
        for index, data in enumerate((scan, expected)):
            node = manager._node_for_target(index)
            xr.testing.assert_identical(node.current_public_data(), data)
            xr.testing.assert_identical(
                graph.data(graph.current_revision(node.uid)), data
            )
        child = manager._node_for_target(1)
        assert manager._operations.update(child.uid)
        xr.testing.assert_identical(child.current_public_data(), expected)


@pytest.mark.parametrize("released_links", [False, True])
def test_workspace_separates_coordinate_links_from_metadata(
    manager_context, tmp_path, released_links
):
    path = tmp_path / "coordinates.itws"
    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        coords={"x": np.arange(3.0), "y": np.arange(4.0), "hv": 21.2},
        attrs={} if released_links else {"coordinates": "x y"},
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(
            itool(scan.copy(), manager=False, execute=False), show=False
        )
        manager._workspace_controller.saving._save_workspace_document(path)
    if released_links:
        payload = _current_workspace_payload_path(path, "0")
        with h5py.File(path, "r+") as file:
            array = file[payload][_persistence_constants.ITOOL_DATA_NAME]
            array.attrs["coordinates"] = "x y hv"
    workspace_arrays._read_workspace_header(path)
    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert not manager._workspace_state.save_as_only
        xr.testing.assert_identical(
            manager._node_for_target(0).current_public_data(), scan
        )


def test_workspace_rejects_an_image_binding_that_conflicts_with_the_graph(
    manager_context, test_data
) -> None:
    with manager_context() as manager:
        index = manager.add_imagetool(
            itool(test_data, manager=False, execute=False), show=False
        )
        uid = add_source_childtool(
            manager, _AddedTimeChildTool(test_data), index, show=False
        )
        image = manager._node_for_target(index)
        child = manager._child_node(uid)
        manager._operations.observe(image)
        manager._operations.observe(child)
        graph = manager._operations.graph
        child.current_revision_id = graph.source_revision(uid)
        saving = manager._workspace_controller.saving

        manifest, _, _ = saving._workspace_manifest()
        assert "current_revision_id" not in manifest["nodes"][0]
        assert manifest["nodes"][1]["current_revision_id"] == graph.source_revision(uid)

        image.current_revision_id = manager._provenance_revisions.add(test_data)
        with pytest.raises(ValueError, match="Conflicting ImageTool source revision"):
            saving._workspace_manifest()


def test_workspace_keeps_live_selection_settings_for_a_graph_checkpoint(
    manager_context, tmp_path
) -> None:
    scan = xr.DataArray(
        np.arange(24.0).reshape(2, 3, 4),
        coords={"z": np.arange(2), "x": np.arange(3), "y": np.arange(4)},
        name="scan",
    )
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(scan, _in_manager=True), show=False
        )
        uid = manager.add_imagetool_child(
            erlab.interactive.imagetool.ImageTool(scan.isel(z=1), _in_manager=True),
            index,
            show=False,
            source_spec=full_data(IselOperation(kwargs={"z": 1})),
            source_state="stale",
            source_auto_update=True,
        )
        # Observing the selected data only captures a checkpoint. The parent
        # selection still controls updates, even after the child opens lazily.
        manager._operations.observe(manager._child_node(uid))
        controller = manager._workspace_controller
        for path in (tmp_path / "live.itws", tmp_path / "hidden.itws"):
            controller.saving._save_workspace_document(path)
            graph = _current_workspace_manifest(path)["operation_graph"]
            assert graph["entries"][uid]["recipe"] is None
            attrs = _current_workspace_payload_attrs(path, f"0/childtools/{uid}")
            assert "manager_node_source_state" not in attrs
            assert graph["pending_updates"][uid] == "stale"
            assert "manager_node_source_auto_update" not in attrs
            assert "manager_node_live_source_spec" not in attrs
            assert "auto" not in graph["declarations"][uid]
            assert graph["entries"][uid]["auto"] is True
            assert controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            child = manager._child_node(uid)
            assert child.imagetool is None
            assert child.source_state == "stale"
            assert child.source_auto_update

        manager.get_imagetool(uid)
        manager.get_imagetool(0).slicer_area.replace_source_data(scan + 10)
        manager._flush_idle_work(force=True)
        assert child.source_state == "fresh"
        xr.testing.assert_identical(child.current_source_data(), (scan + 10).isel(z=1))


def test_retained_display_keeps_the_calculation_without_its_source_checkpoint(
    manager_context,
) -> None:
    scan = xr.DataArray(np.arange(24.0).reshape(6, 4), dims=("x", "y"))
    thin = ThinOperation(mode="per_dim", factors={"x": 2})
    normalize = NormalizeOperation(dims=("y",), mode="min")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        operations = manager._operations
        result = operations.submit(
            thin,
            {"data": Follow(source.uid, "source")},
            placement="detach",
            output_name="thinned",
        )
        manager.get_imagetool(result).slicer_area._accept_display_filter(normalize)
        original = operations.graph.source_revision(source.uid)
        thinned = operations.graph.source_revision(result)
        displayed = operations.graph.current_revision(result)
        history = operations.revisions.recorded_history({displayed: "result"})
        assert set(history.revisions) == {original, thinned, displayed}
        assert operations.revisions._records[displayed].provenance_spec is None
        assert operations.revisions._records[thinned].provenance_spec is None

    # The detached document has the complete calculation without retaining
    # either a workspace reader or a second copy of the source values.
    namespace = {"data": scan}
    exec(history.as_spec().display_code(), namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["result"], normalize.apply(scan.thin(x=2)))


def test_workspace_rejects_competing_filter_settings(tmp_path, manager_context):
    path = tmp_path / "conflict.itws"
    scan = xr.DataArray(np.arange(24.0).reshape(6, 4) + 1, dims=("x", "y"))
    with manager_context() as manager:
        tool = itool(scan, manager=False, execute=False)
        manager.add_imagetool(tool, show=False)
        tool.slicer_area._accept_display_filter(
            NormalizeOperation(dims=("y",), mode="min")
        )
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        manifest = _current_workspace_manifest(path)
        attrs = _current_workspace_payload_attrs(path)
        state = json.loads(attrs["itool_state"])
        state["filter_operation"] = NormalizeOperation(
            dims=("y",), mode="area"
        ).model_dump(mode="json")
        attrs["itool_state"] = json.dumps(state)
        manifest["nodes"][0]["payload_attrs"] = (
            workspace_format._workspace_manifest_attrs(attrs)
        )
        with pytest.raises(ValueError, match="filter"):
            controller.loading._from_h5py_workspace_file(
                path, manifest, mode="import", mark_dirty=True
            )
        assert manager.ntools == 1


def test_workspace_reimport_keeps_replaced_filter_virtual(
    manager_context, tmp_path, monkeypatch
) -> None:
    scan = xr.DataArray(np.arange(24.0).reshape(2, 3, 4), dims=("z", "x", "y"))
    path = tmp_path / "filtered.itws"
    with manager_context() as manager:
        tool = itool(scan, manager=False, execute=False)
        index = manager.add_imagetool(tool, show=False)
        uid = manager._node_for_target(index).uid
        normalize = NormalizeOperation(dims=("y",), mode="min")
        tool.slicer_area._accept_display_filter(normalize)
        filtered = manager._operations.graph.current_revision(uid)
        manager._operations.submit(
            QSelAggregationOperation(dims=("x",), func="mean"),
            {"data": Follow(uid)},
            placement="replace",
            destination=uid,
            output_name="aggregated",
        )
        tool.hide()
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph
        store = manager._provenance_revisions
        assert graph.is_virtual(filtered)
        assert not store.has_data(filtered)
        assert store.recorded_spec(filtered).operations == (
            DisplayFilter(operation=normalize, input_dims=scan.dims),
        )
        assert store.get(filtered).provenance_spec is None
        assert graph.display_filter(uid) is None
        xr.testing.assert_identical(graph.data(filtered), normalize.apply(scan))
        xr.testing.assert_equal(
            graph.data(graph.current_revision(uid)), normalize.apply(scan).mean("x")
        )

        # Import must leave the original filter under graph ownership.
        manifest = _current_workspace_manifest(path)
        assert "current_revision_id" not in manifest["nodes"][0]
        record = next(
            item
            for item in manifest["provenance_revisions"]
            if item["revision_id"] == filtered
        )
        assert "provenance_spec" not in record
        with monkeypatch.context() as patch:
            patch.setattr(
                graph, "data", lambda key: pytest.fail(f"Read {key} during import")
            )
            assert controller.loading._from_h5py_workspace_file(
                path, manifest, mode="import", mark_dirty=True
            )
        assert manager.ntools == 2
        assert graph.is_virtual(filtered)
        assert store.is_graph_owned(filtered)
        assert not store.has_data(filtered)


@pytest.mark.parametrize("grouped", [False, True])
def test_workspace_reuses_graph_history_on_import_and_resave(
    manager_context, tmp_path, grouped, monkeypatch
) -> None:
    from erlab._provenance import _revisions
    from erlab.interactive.imagetool.manager._workspace._revisions import (
        retained_revision_ids,
    )

    def check_shared_history(uid):
        graph = manager._operations.graph
        store = manager._provenance_revisions
        last = graph.source_revision(uid)
        first = graph.revision(last).producer.operands[0][1]
        applied = graph._revisions[first].record.producer
        assert store.get(first).provenance_spec is None
        assert store.get(last).provenance_spec is None
        steps, _ = graph.history_block(last)
        assert len(steps) == (2 if grouped else 1)
        # Collect the same input IDs without rebuilding the displayed recipe.
        expected = {key for _, key in steps[0].operands}
        with monkeypatch.context() as patch:
            patch.setattr(
                _revisions,
                "describe_applications",
                lambda *_args: pytest.fail("Retention expanded a saved recipe"),
            )
            assert expected <= retained_revision_ids(manager)
        # An editor cannot mutate the parameter retained in the native graph.
        exported = graph.revision(first).producer
        exported.operation.factors["z"] = 3
        assert applied.operation.factors["z"] == 2
        assert graph.revision(first).producer.operation == thin

    scan = xr.DataArray(
        np.arange(60.0).reshape(3, 4, 5),
        coords={"x": np.arange(3), "y": np.arange(4), "z": np.arange(5)},
        name="scan",
    )
    path = tmp_path / "profile.itws"
    resaved = tmp_path / "resaved.itws"
    thin = ThinOperation(mode="per_dim", factors={"z": 2})
    mean = QSelAggregationOperation(dims=("x",), func="mean")
    if grouped:
        thin, mean = stamp_operation_group((thin, mean), kind="thin_and_average")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        result = manager._operations.submit(
            thin,
            {"data": Follow(source.uid, "source")},
            then=(mean,),
            placement="detach",
            output_name="profile",
        )
        graph = manager._operations.graph
        result_id = graph.source_revision(result)
        thin_id = graph.revision(result_id).producer.operands[0][1]
        source_id = graph.source_revision(source.uid)
        label = source.display_text
        token = source.source_snapshot_token
        manager.get_imagetool(result).hide()
        controller = manager._workspace_controller
        check_shared_history(result)
        controller.saving._save_workspace_document(path)

        # The graph already knows every live and closed input to rebind.
        with monkeypatch.context() as guard:
            guard.setattr(
                manager._provenance_revisions,
                "recorded_spec",
                lambda key: pytest.fail(f"Rendered a script for {key} during import"),
            )
            assert controller.loading._load_workspace_file(
                path, replace=False, associate=False, mark_dirty=True, select=False
            )
        imported = manager._node_for_target(3)
        check_shared_history(imported.uid)
        manager.get_imagetool(2).slicer_area.replace_source_data(scan + 100)
        graph.refresh(imported.uid)
        check_shared_history(imported.uid)
        xr.testing.assert_identical(
            imported.current_source_data(), (scan + 100).thin(z=2).qsel.mean("x")
        )
        assert graph.source_revision(result) == result_id

        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        store = manager._provenance_revisions
        check_shared_history(result)
        last = store.recorded_spec(result_id)
        assert last.active_name == "profile"
        if grouped:
            assert last.operations == (thin, mean)
            first = last
        else:
            assert last.operations == (mean,)
            assert last.replay_inputs[0].revision_id == thin_id
            first = store.recorded_spec(thin_id)
            assert first.operations == (thin,)
        operand = first.replay_inputs[0]
        assert operand.revision_id == source_id
        assert (operand.label, operand.node_snapshot_token) == (label, token)
        controller.saving._save_workspace_document(resaved)

    for saved in (path, resaved):
        manifest = _current_workspace_manifest(saved)
        window = next(node for node in manifest["nodes"] if node["uid"] == result)
        saved_entry = manifest["operation_graph"]["entries"][result]
        assert {"parent", "order"}.isdisjoint(saved_entry)
        assert window["parent_uid"] is None
        assert saved_entry["source"] == result_id
        assert {"current_revision_id", "history_from_source"}.isdisjoint(window)
        assert manifest["schema_version"] == 8
        assert _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR not in (
            _current_workspace_payload_attrs(saved, window["path"])
        )
        records = {
            item["revision_id"]: item for item in manifest["provenance_revisions"]
        }
        assert records[source_id]["checkpoint_object_id"] is not None
        assert records[thin_id]["checkpoint_object_id"] is None
        assert "provenance_spec" not in records[thin_id]
        assert "provenance_spec" not in records[result_id]
        assert records[result_id]["source_owner_uid"] == result
        assert records[thin_id]["input_labels"]["data"] == ["data", label, token]
        assert records[result_id]["output_alias"] == "profile"


def test_reused_window_reads_its_recorded_history(tmp_path, manager_context) -> None:
    scan = xr.DataArray(np.arange(24.0).reshape(6, 4), dims=("x", "y"))
    path = tmp_path / "hidden.itws"
    key = _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        result = manager._operations.submit(
            ThinOperation(mode="per_dim", factors={"x": 2}),
            {"data": Follow(manager._node_for_target(0).uid)},
            placement="detach",
            output_name="thinned",
        )
        manager.get_imagetool(result).hide()
        controller = manager._workspace_controller
        original = manager._node_for_target(result).provenance_spec
        controller.saving._save_workspace_document(path)
        payload = _current_workspace_payload_path(path, "1")
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(result)
        assert node.imagetool is None
        assert node.provenance_spec == original
        # A legacy payload cannot override a graph result on resave.
        attrs = node.pending_workspace_payload_attrs
        attrs[key] = original.model_copy(
            update={"start_label": "Reference scan"}
        ).model_dump_json()
        node.update_pending_workspace_payload_attrs(attrs)
        controller.saving._save_workspace_document(path)
        assert node.imagetool is None
        entry = _current_workspace_manifest(path)["nodes"][1]
        assert entry["payload_path"] == payload
        assert key not in _current_workspace_payload_attrs(path, "1")
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager._node_for_target(result).provenance_spec == original


def test_workspace_shared_interpolation_history_keeps_direct_revision_edges(
    qtbot, tmp_path, manager_context, monkeypatch
):
    from erlab.interactive.imagetool.manager._io import _MultiFileHandler

    scan = xr.DataArray(
        np.arange(12.0).reshape(4, 3),
        dims=("x", "y"),
        coords={"x": [0, 1, 2, 3], "y": [0, 1, 2]},
        name="scan",
    )
    grid = scan.assign_coords(x=[0.0, 0.5, 2.5, 3.0]).rename("grid")
    operation = InterpolationFromInputOperation()
    with manager_context() as manager:
        uids = []
        for array in (scan, grid):
            path = tmp_path / f"{array.name}.h5"
            array.to_netcdf(path, engine="h5netcdf")
            handler = _MultiFileHandler(
                manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
            )
            with qtbot.waitSignal(handler.sigFinished, timeout=10000):
                handler.start()
            uids.append(manager._node_for_target(len(uids)).uid)

        expected = [scan, grid]
        applications = 5
        for _ in range(applications):
            # Each new result reuses the previous two, so expanding either edge
            # recursively would store the same history more than once.
            uids.append(
                manager._operations.submit(
                    operation,
                    {
                        "data": Follow(uids[-2], "displayed"),
                        "target": Follow(uids[-1], "displayed"),
                    },
                    placement="detach",
                    output_name="interpolated",
                )
            )
            expected.append(expected[-2].interp_like(expected[-1]))

        graph = manager._operations.graph
        ids = [graph.current_revision(uid) for uid in uids]
        manager._node_for_target(uids[0]).slicer_area.replace_source_data(scan + 100)
        qtbot.wait_until(lambda: graph.is_stale(uids[-1]))
        workspace = tmp_path / "shared.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace)
        manifest = _current_workspace_manifest(workspace)
        records = {
            entry["revision_id"]: entry for entry in manifest["provenance_revisions"]
        }
        saved_graph = manifest["operation_graph"]
        calls = saved_graph["calculations"]
        serialized = operation.model_dump(mode="json")
        assert all("history_from_source" not in node for node in manifest["nodes"])
        for index, revision in enumerate(ids[2:], start=2):
            assert "provenance_spec" not in records[revision]
            step = saved_graph["revisions"][revision]
            assert step["operands"] == [
                ["data", ids[index - 2]],
                ["target", ids[index - 1]],
            ]
            assert calls[step["calculation"]]["operation"] == serialized
        assert (
            sum(call.get("operation") == serialized for call in calls) == applications
        )

        # Replacing the document must not publish freshness changes from the
        # outgoing graph into a new one with the very same window IDs.
        retired = []
        monkeypatch.setattr(graph, "_source_state_changed", retired.append)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert not retired
        assert not graph.entry_ids
        restored_graph = manager._operations.graph
        assert all(restored_graph.is_stale(uid) for uid in uids[2:])
        restored = manager._node_for_target(uids[-1])
        xr.testing.assert_identical(restored.data_for_role("source"), expected[-1])
        manager._set_metadata_node(restored)
        copied = []
        monkeypatch.setattr(
            manager,
            "_prompt_replay_input_name",
            lambda node: pytest.fail("Both inputs have file origins"),
        )
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        manager._copy_full_derivation_code()
        (code,) = copied
        assert code.count(".interp_like(") == applications
        xr.testing.assert_identical(
            _exec_generated_code(code, {})["interpolated"], expected[-1]
        )


@pytest.mark.parametrize("source_change", ["overwrite", "delete"])
def test_manager_workspace_captures_lazy_input_before_source_changes(
    qtbot, tmp_path, manager_context, source_change
) -> None:
    import dask.array as da
    from dask import delayed

    expected = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0], "y": [0.0, 1.0, 2.0]},
        name="sample",
    )
    source_path = tmp_path / "sample.npy"
    np.save(source_path, expected.values)
    source = expected.copy(
        data=da.from_delayed(
            delayed(np.load)(source_path), shape=expected.shape, dtype=float
        )
    )
    with manager_context() as manager:
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(
                source, auto_compute=False, _in_manager=True
            ),
            show=False,
        )
        node = manager._node_for_target(target)
        assert node.data_for_role("source").chunks is not None
        captured = node.revision_id_for_role("source")
        assert node.data_for_role("source").chunks is not None
        node.slicer_area.replace_source_data(expected + 10)
        if source_change == "overwrite":
            np.save(source_path, expected.values + 100)
        else:
            source_path.unlink()
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(captured), expected
        )
        destination = tmp_path / "captured.itws"
        manager._workspace_controller.saving._save_workspace_document(destination)
        assert manager._workspace_controller.loading._load_workspace_file(
            destination, replace=True, associate=True, mark_dirty=False, select=False
        )
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(captured).compute(), expected
        )


@pytest.mark.parametrize("reopen_first", [False, True])
@pytest.mark.parametrize("released", [False, True])
def test_manager_reload_retains_exact_pinned_input_and_shares_current_checkpoint(
    tmp_path, test_data, manager_context, monkeypatch, released, reopen_first
):
    path = tmp_path / "refreshed.itws"
    source = tmp_path / "scan.h5"
    test_data.to_netcdf(source, engine="h5netcdf")
    with manager_context() as manager:
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(
                test_data,
                _in_manager=True,
                file_path=None if released else source,
                load_func=None
                if released
                else (
                    xr.load_dataarray,
                    {"engine": "h5netcdf"},
                    FileDataSelection(kind="dataarray"),
                ),
            ),
            provenance_spec=_workspace_test_file_spec(source) if released else None,
            show=False,
        )
        node = manager._node_for_target(target)
        registry = manager._provenance_revisions
        first = node.revision_id_for_role("source")
        expected = registry.resolve_data(first)
        pinned_input = ScriptInput(name="data", revision_id=first, follow_source=False)
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data + 100, _in_manager=True),
            show=False,
            provenance_spec=script(
                ScriptCodeOperation(label="Offset", code="derived = data + 100"),
                start_label="Pinned input",
                root_input=pinned_input,
                active_name="derived",
            ),
        )
        # A reader can be saved before the first reload of its input.
        if reopen_first:
            manager._workspace_controller.saving._save_workspace_document(path)
            assert manager._workspace_controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            registry = manager._provenance_revisions
            xr.testing.assert_identical(registry.resolve_data(first), expected)
            manager.get_imagetool(0)
            node = manager._node_for_target(0)
        slicer = node.slicer_area
        revisions = []
        for increment in (10, 20, 30):
            (test_data + increment).to_netcdf(source, engine="h5netcdf")
            assert slicer._reload()
            xr.testing.assert_identical(
                slicer._persistence_data(), expected + increment
            )
            revisions.append(node.current_revision_id)
            assert registry.get(revisions[-1]).primary_revision_id is None
        manager._workspace_controller.saving._save_workspace_document(path)
        assert registry.can_resolve(first)
        xr.testing.assert_identical(registry.resolve_data(first), expected)
        assert all(not registry.has_data(i) for i in revisions[:-1])
        assert registry.can_resolve(revisions[-1])
        manifest = _current_workspace_manifest(path)
        entry = next(n for n in manifest["nodes"] if n["uid"] == node.uid)
        with h5py.File(path, "r") as file:
            checkpoint = file[f"/__itws_objects/revision-{revisions[-1]}"]
            payload = file[entry["payload_path"]]
            name = _persistence_constants.ITOOL_DATA_NAME
            assert checkpoint[name].id == payload[name].id
        monkeypatch.setattr(
            ToolProvenanceSpec,
            "apply",
            lambda *_args, **_kwargs: pytest.fail("Restoring inputs executed a recipe"),
        )
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        registry = manager._provenance_revisions
        xr.testing.assert_identical(registry.resolve_data(first).compute(), expected)
        xr.testing.assert_identical(
            registry.resolve_data(revisions[-1]).compute(), expected + 30
        )
        assert all(not registry.has_data(i) for i in revisions[:-1])
        resolved = manager._operations.graph.resolve_recorded_input(pinned_input)
        xr.testing.assert_identical(resolved.compute(), expected)


@pytest.mark.parametrize("workspace_schema", [3, 4, 5])
@pytest.mark.parametrize("imported", [False, True])
def test_manager_workspace_normalizes_legacy_seed_on_load_and_save(
    qtbot, tmp_path, test_data, manager_context, monkeypatch, workspace_schema, imported
) -> None:
    source = erlab.interactive.imagetool.ImageTool(test_data + 1, _in_manager=True)
    qtbot.addWidget(source)
    dataset = source.to_dataset()
    source.close()
    dataset.attrs["itool_visible"] = False
    dataset.attrs.pop("itool_window_state", None)
    owner_snapshot = "legacy-owner"
    spec = script(
        ScriptCodeOperation(label="Add", code="derived = data + 1"),
        start_label="Legacy source",
        active_name="derived",
        script_inputs=(ScriptInput(name="data", node_snapshot_token=owner_snapshot),),
    )
    dataset.attrs[_persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR] = json.dumps(
        spec.model_dump(mode="json")
    )
    dataset.attrs["manager_node_uid"] = "legacy-node"
    blob_name = _persistence_constants.WORKSPACE_REPLAY_SOURCE_BLOB_NAME
    dataset[blob_name] = erlab.interactive.utils._tool_data_to_blob(
        test_data, blob_name
    )
    source_path = tmp_path / "legacy.itws"
    if workspace_schema in {3, 4}:
        tree = xr.DataTree.from_dict({"0/imagetool": dataset})
        workspace_format._set_legacy_workspace_schema(tree.attrs)
        if workspace_schema == 4:
            tree.attrs["imagetool_workspace_schema_version"] = 4
            tree.attrs[_persistence_constants.WORKSPACE_MANIFEST_ATTR] = json.dumps(
                {
                    "schema_version": 4,
                    "root_order": [0],
                    "nodes": [
                        {
                            "uid": "legacy-node",
                            "path": "0",
                            "kind": "imagetool",
                            "data_backing": "memory",
                        }
                    ],
                }
            )
        tree.to_netcdf(source_path, engine="h5netcdf", invalid_netcdf=True)
        tree.close()
    else:
        object_id = "legacy-payload"
        manifest = {
            "schema_version": workspace_schema,
            "root_order": [0],
            "nodes": [
                {
                    "uid": "legacy-node",
                    "path": "0",
                    "kind": "imagetool",
                    "data_backing": "memory",
                    "payload_object_id": object_id,
                    "payload_path": workspace_store.WorkspaceStore.object_path(
                        object_id
                    ),
                    "payload_attrs": workspace_format._workspace_manifest_attrs(
                        dataset.attrs
                    ),
                }
            ],
        }
        with workspace_store.WorkspaceStore(source_path, create=True) as store:
            workspace_storage._write_workspace_generation(
                store,
                workspace_storage._WorkspaceGenerationPlan(
                    manifest=manifest,
                    objects=(
                        workspace_storage._WorkspaceObjectWrite(
                            object_id, dataset=dataset
                        ),
                    ),
                ),
                compression_mode="none",
            )
    reads = 0
    original_decode = erlab.interactive.utils._tool_data_from_blob

    def _count_seed_reads(blob):
        nonlocal reads
        reads += 1
        return original_decode(blob)

    monkeypatch.setattr(
        erlab.interactive.utils, "_tool_data_from_blob", _count_seed_reads
    )
    normalize = _ProvenanceRevisionStore.normalize_provenance

    def _collect_before_node_registration(registry, *args, **kwargs):
        normalized = normalize(registry, *args, **kwargs)
        seed_id = kwargs.get("replay_source_revision_id")
        if seed_id is not None:
            assert seed_id in registry.retained_roots
            registry.discard_unreachable(())
            assert registry.has_data(seed_id)
        return normalized

    monkeypatch.setattr(
        _ProvenanceRevisionStore,
        "normalize_provenance",
        _collect_before_node_registration,
    )
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        def _forbid_replay(*args, **kwargs):
            raise AssertionError("migration executed a recipe")

        monkeypatch.setattr(ToolProvenanceSpec, "apply", _forbid_replay)
        assert manager._workspace_controller.loading._load_workspace_file(
            source_path,
            replace=not imported,
            associate=not imported,
            mark_dirty=imported,
            select=False,
        )
        node = manager._node_for_target(0)
        canonical = node.provenance_spec
        assert canonical is not None
        seed_id = canonical.replay_inputs[0].revision_id
        assert seed_id is not None
        assert canonical.replay_inputs[0].node_snapshot_token is None
        assert node.replay_source_data is None
        assert reads == 1
        if imported:
            controller = manager._workspace_controller
            if node.pending_workspace_payload is not None:
                assert (
                    controller.loading.pending._materialize_pending_workspace_payload(
                        node
                    )
                )
            assert source_path.resolve() not in controller._workspace_sources
            lock = workspace_storage._acquire_workspace_document_lock(source_path)
            try:
                with workspace_store.WorkspaceStore(source_path, create=True) as writer:
                    workspace_storage._write_workspace_generation(
                        writer,
                        workspace_storage._WorkspaceGenerationPlan(
                            manifest={"root_order": [], "nodes": []}, objects=()
                        ),
                        compression_mode="none",
                    )
            finally:
                lock.unlock()
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(seed_id), test_data
        )
        destination = tmp_path / "canonical.itws"
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **kwargs: destination,
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        assert reads == 1
        saved = _current_workspace_manifest(destination)
        attrs = workspace_format._restore_workspace_manifest_attrs(
            saved["nodes"][0]["payload_attrs"]
        )
        assert _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR not in attrs
        saved_spec = json.loads(
            attrs[_persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR]
        )
        assert saved_spec["script_inputs"][0]["revision_id"] == seed_id
        assert saved_spec["script_inputs"][0]["node_snapshot_token"] is None
        registry_ids = {entry["revision_id"] for entry in saved["provenance_revisions"]}
        assert manager._workspace_controller.loading._load_workspace_file(
            destination, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert reads == 1
        node = manager._node_for_target(0)
        assert node.provenance_spec.replay_inputs[0].revision_id == seed_id
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(seed_id).compute(), test_data
        )
        second_save = tmp_path / "canonical-again.itws"
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **kwargs: second_save,
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        assert {
            entry["revision_id"]
            for entry in _current_workspace_manifest(second_save)[
                "provenance_revisions"
            ]
        } == registry_ids
        assert reads == 1


@pytest.mark.parametrize("save_mode", ["first", "repeat", "save_as", "pending_state"])
def test_workspace_save_preserves_watched_root_replay(
    qtbot, monkeypatch, tmp_path, manager_context, save_mode
) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(3)},
        name="scan",
    ).assign_coords(angle=0.0)
    path = tmp_path / "watched.itws"
    with manager_context() as manager:
        manager._data_watched_update("scan", "watched-source", data)
        controller = manager._workspace_controller
        if save_mode == "pending_state":
            manager.get_imagetool(0).hide()
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: str(path)
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)

        node = manager._node_for_target(0)
        assert node.provenance_spec is None
        assert manager._operations.graph.watch(node.uid).variable == "scan"
        encoded_attrs = []
        encode_attrs = workspace_format._workspace_manifest_attrs

        def record_encode(attrs):
            encoded = encode_attrs(attrs)
            encoded_attrs.append(encoded)
            return encoded

        monkeypatch.setattr(
            workspace_format, "_workspace_manifest_attrs", record_encode
        )
        if save_mode == "save_as":
            path = tmp_path / "watched-copy.itws"
            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        elif save_mode == "pending_state":
            assert controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            node = manager._node_for_target(0)
            assert node.imagetool is None
            node.note = "Reviewed"
            with monkeypatch.context() as pending_patch:
                pending_patch.setattr(
                    node,
                    "materialize_pending_workspace_payload",
                    lambda: pytest.fail("Saving metadata must not read pending data"),
                )
                assert _request_workspace_save_and_wait(qtbot, manager, native=False)
            assert node.imagetool is None
        elif save_mode == "repeat":
            assert _request_workspace_save_and_wait(qtbot, manager, native=False)
            assert encoded_attrs == []

        attrs = _current_workspace_payload_attrs(path)
        for key in (
            _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR,
            _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR,
        ):
            assert key not in attrs
        assert node._provenance_spec is None
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager._node_for_target(0)
        assert restored.watched
        assert restored._provenance_spec is None
        # Reopening a workspace cannot reconnect a notebook variable.
        assert manager._operations.graph.watch(restored.uid) is None
        assert restored.provenance_spec is None
        xr.testing.assert_identical(restored.data_for_role("source"), data)

        edits = (
            MetadataCellEdit(
                MetadataField(kind="attribute", name="sample"), value="reference"
            ),
            MetadataCellEdit(MetadataField(kind="coordinate", name="angle"), value=1.5),
        )
        assert manager._metadata_editor.apply_edits({0: edits})
        select_tools(manager, [0])
        manager._update_info(uid=restored.uid)
        assert manager._provenance_edit_controller.can_reorder_steps()[0]
        xr.testing.assert_identical(
            manager._provenance_edit_controller._replay_candidate_result(
                restored, "display", restored.provenance_spec
            ).data,
            data.assign_attrs(sample="reference").assign_coords(angle=1.5),
        )


@pytest.mark.parametrize("legacy", ["same", "different", "invalid"])
def test_reused_imagetool_payload_keeps_one_history(
    tmp_path, manager_context, legacy
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"), name="scan")
    history = full_data(AssignAttrsOperation(attrs={"sample": "gold"}))
    manager_key = _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR
    itool_key = _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR
    path = tmp_path / "history.itws"
    with manager_context() as manager:
        tool = itool(history.apply(data), manager=False, execute=False)
        manager.add_imagetool(tool, show=False, provenance_spec=history)
        tool.hide()
        controller = manager._workspace_controller
        old = _save_legacy_generation(manager, path)
        object_id = old["nodes"][0]["payload_object_id"]
        with _edit_current_workspace_payload_attrs(path) as attrs:
            assert manager_key not in attrs
            attrs[manager_key] = attrs[itool_key]
            if legacy == "different":
                attrs[itool_key] = full_data().model_dump_json()
            elif legacy == "invalid":
                attrs[manager_key] = "{"

        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(0)
        assert node.imagetool is None
        assert node.provenance_spec == history
        assert manager_key not in node.pending_workspace_payload_attrs

        # No edits. Even an identical legacy copy must leave the active manifest.
        controller.saving._save_workspace_document(path)
        assert node.imagetool is None
        assert (
            _current_workspace_manifest(path)["nodes"][0]["payload_object_id"]
            == object_id
        )
        attrs = _current_workspace_payload_attrs(path)
        assert manager_key not in attrs
        assert json.loads(attrs[itool_key]) == history.model_dump(mode="json")
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager.get_imagetool(0).provenance_spec == history


def test_workspace_adoption_normalizes_legacy_seed_before_pure_save(
    qtbot, tmp_path, test_data, manager_context
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = erlab.interactive.imagetool.ImageTool(test_data + 1, _in_manager=True)
        index = manager.add_imagetool(root, show=False)
        node = manager._node_for_target(index)
        path = tmp_path / "legacy-live-seed.itws"
        manager._workspace_controller.saving._save_workspace_document(path)
        adopt_workspace_path(manager, path)
        object_id = _current_workspace_manifest(path)["nodes"][0]["payload_object_id"]

        # Adopt the old representation at the node boundary, before saving.
        node.set_displayed_provenance(
            script(
                ScriptCodeOperation(label="Add", code="derived = data + 1"),
                start_label="Legacy source",
                active_name="derived",
            ),
            advance_snapshot=False,
            replay_source_data=test_data,
        )
        adopted = node.provenance_spec
        revision_ids = manager._provenance_revisions.revision_ids
        manager._workspace_controller.saving._save_workspace_document(path)
        assert node.provenance_spec == adopted
        assert manager._provenance_revisions.revision_ids == revision_ids

        spec = node.provenance_spec
        seed_id = spec.replay_inputs[0].revision_id
        assert seed_id is not None
        assert node.replay_source_data is None
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(seed_id).compute(), test_data
        )
        xr.testing.assert_identical(node.data_for_role("source"), test_data + 1)
        manifest = _current_workspace_manifest(path)
        assert manifest["nodes"][0]["payload_object_id"] == object_id
        attrs = _current_workspace_payload_attrs(path)
        assert _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR not in attrs
        saved_spec = json.loads(
            attrs[_persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR]
        )
        assert saved_spec == spec.model_dump(mode="json")
        revision_ids = manager._provenance_revisions.revision_ids
        manager._workspace_controller.saving._save_workspace_document(path)
        assert manager._provenance_revisions.revision_ids == revision_ids

        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager._node_for_target(0)
        assert restored.provenance_spec.replay_inputs[0].revision_id == seed_id
        assert restored.pending_workspace_memory_payload is not None
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(seed_id).compute(), test_data
        )


def test_manager_workspace_standalone_app_only_save_updates_root_manifest_only(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()
        root = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "standalone-only.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        manager.show_ptable()
        ptable = manager.ptable_window
        ptable.hv_edit.setText("150")
        qtbot.wait_until(lambda: manager.is_workspace_modified, timeout=5000)
        assert manager._workspace_state.layout_modified

        def _forbid_node_serialization(*_args, **_kwargs):
            raise AssertionError("standalone-only save serialized a node")

        monkeypatch.setattr(
            manager._workspace_controller.saving,
            "_serialize_workspace_node",
            _forbid_node_serialization,
        )

        assert _request_workspace_save_and_wait(qtbot, manager)
        assert not manager.is_workspace_modified

        manifest = _current_workspace_manifest(fname)
        assert "delta_save_count" not in manifest
        assert manifest["standalone_apps"]["apps"]["ptable"]["photon_energy"] == "150"


def test_manager_workspace_unlink_removes_saved_link_group(
    qtbot,
    tmp_path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool([test_data, test_data], link=False, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        fname = tmp_path / "unlinked.itws"
        manager.link_imagetools(0, 1)
        manager._workspace_controller.saving._save_workspace_document(fname)

        select_tools(manager, [0, 1])
        manager.unlink_selected()
        assert manager.is_workspace_modified
        manager._workspace_controller.saving._save_workspace_document(fname)

        manifest = _current_workspace_manifest(fname)
        assert all("link_group" not in entry for entry in manifest["nodes"])

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert not manager.get_imagetool(0).slicer_area.is_linked
        assert not manager.get_imagetool(1).slicer_area.is_linked
        assert not manager.is_workspace_modified


def test_manager_load_workspace_dataset_ignores_invalid_saved_metadata(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2.0), "y": np.arange(2.0)},
    )
    saved = itool(data, manager=False, execute=False)
    qtbot.addWidget(saved)
    assert isinstance(saved, erlab.interactive.imagetool.ImageTool)
    ds = saved.to_dataset()
    ds.attrs["manager_node_uid"] = "loaded"
    ds.attrs["manager_node_provenance_spec"] = "{not-json"
    ds.attrs["manager_node_live_source_spec"] = "{not-json"
    ds.attrs["manager_node_live_source_binding"] = "{not-json"

    with manager_context() as manager:
        target = (
            manager._workspace_controller.loading._load_workspace_imagetool_dataset(
                ds, parent_target=None, node_path="-1"
            )
        )

        assert target in manager._tool_graph.root_wrappers
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        binding = ImageToolSelectionSourceBinding(
            selection_mode="isel",
            selection_indexers={"x": 0},
        )
        bound_ds = saved.to_dataset()
        bound_ds.attrs["manager_node_uid"] = "bound"
        bound_ds.attrs.pop("manager_node_live_source_spec", None)
        bound_ds.attrs["manager_node_live_source_binding"] = json.dumps(
            binding.model_dump(mode="json")
        )
        bound_ds.attrs.pop("itool_name", None)

        bound_target = (
            manager._workspace_controller.loading._load_workspace_imagetool_dataset(
                bound_ds, parent_target=None, node_path="-2"
            )
        )

        assert not manager._node_for_target(bound_target).has_source_binding
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)


@pytest.mark.parametrize(
    ("mark_method", "event_field"),
    [
        ("mark_layout_dirty", "layout"),
        ("mark_options_dirty", "options"),
        ("mark_context_dirty", "context"),
    ],
)
def test_workspace_state_repeated_non_node_dirty_during_save(
    mark_method: str,
    event_field: str,
) -> None:
    state = workspace_state._ManagerWorkspaceState()
    mark_dirty = getattr(state, mark_method)

    assert mark_dirty()
    assert state.dirty_generation == 1
    assert len(state.dirty_events) == 1
    assert getattr(state.dirty_events[0], event_field)
    assert not mark_dirty()
    assert state.dirty_generation == 1
    assert len(state.dirty_events) == 1

    state.save_in_progress = True

    assert mark_dirty()
    assert state.dirty_generation == 2
    assert len(state.dirty_events) == 2
    assert state.dirty_events[-1].generation == 2
    assert getattr(state.dirty_events[-1], event_field)


def test_workspace_state_snapshot_isolates_saved_manifest() -> None:
    state = workspace_state._ManagerWorkspaceState()
    state.saved_manifest = {"nodes": [{"uid": "saved", "payload_path": "/saved"}]}
    state.saved_extension_object_ids = frozenset({"extension-source"})
    snapshot = state.snapshot()

    state.saved_manifest["nodes"][0]["payload_path"] = "/changed"
    state.saved_extension_object_ids = frozenset()
    assert snapshot["saved_manifest"] == {
        "nodes": [{"uid": "saved", "payload_path": "/saved"}]
    }
    state.restore(snapshot)
    assert state.saved_extension_object_ids == frozenset({"extension-source"})
    assert state.saved_manifest == snapshot["saved_manifest"]
    assert state.saved_manifest is not None
    state.saved_manifest["nodes"][0]["payload_path"] = "/changed-again"
    assert snapshot["saved_manifest"] == {
        "nodes": [{"uid": "saved", "payload_path": "/saved"}]
    }


def test_workspace_export_preserves_cache_until_document_changes(
    qtbot, monkeypatch, tmp_path, manager_context
) -> None:
    path = tmp_path / "current.itws"
    exported_path = tmp_path / "exported.itws"
    data = xr.DataArray(np.arange(30.0).reshape(5, 6), dims=("x", "y"))
    with manager_context() as manager:
        controller = manager._workspace_controller
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: str(path)
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        _wait_for_workspace_cleanup(qtbot, controller)
        state = manager._workspace_state
        original_manifest = _current_workspace_manifest(path)
        assert state.saved_manifest == original_manifest

        root.slicer_area.replace_source_data(
            data + 10, auto_compute=False, emit_edited=True
        )
        controller.saving._save_workspace_document(exported_path, mark_clean=False)
        assert state.path == path.resolve()
        assert state.saved_manifest == original_manifest
        assert _current_workspace_manifest(path) == original_manifest
        assert _current_workspace_manifest(exported_path) != original_manifest

        adopt_workspace_path(manager, exported_path)
        assert state.path == exported_path.resolve()
        assert state.saved_manifest is None
        assert state.saved_extension_object_ids == frozenset()


def test_workspace_script_state_owns_verified_and_explicit_sources() -> None:
    source = b"from erlab.extensions import routine\n"
    source_hash = hashlib.sha256(source).hexdigest()
    requirement = _WorkspaceScriptRequirement(
        script_name="Gaussian_Tools.py",
        capability_id="normalize",
        capability_name="Normalize",
        capability_kind="routine",
        source_hash=source_hash,
        extension_api_version=1,
        referencing_nodes=("loaded", "failed"),
    )
    scripts = workspace_state._WorkspaceScriptState((requirement,))
    scripts.remember_verified_source(
        requirement.script_name,
        source_hash,
        source,
        explicit=True,
    )

    snapshot = scripts.copy()
    assert snapshot == scripts
    assert scripts != object()
    scripts.rebase_nodes({"loaded": "loaded-import", "failed": "failed-import"})
    scripts.remove_node_references(("loaded-import",))
    scripts.remap_script("gaussian_tools.py", source_hash, "filters.py")

    assert scripts.requirements[0].script_name == "filters.py"
    assert scripts.requirements[0].referencing_nodes == ("failed-import",)
    assert ("filters.py", source_hash) in scripts.verified_sources
    assert scripts.explicit_sources == {("filters.py", source_hash)}
    assert scripts.source_manifest_value(frozenset()) == [
        {
            "script_name": "filters.py",
            "source_hash": source_hash,
            "object_id": f"extension-source-{source_hash}",
        }
    ]
    assert snapshot.requirements == (requirement,)
    assert snapshot.explicit_sources == {("Gaussian_Tools.py", source_hash)}
    assert snapshot != scripts

    with pytest.raises(ValueError, match="does not match its hash"):
        scripts.remember_verified_source("bad.py", "0" * 64, source)


@pytest.mark.parametrize(
    ("first_name", "second_name"),
    [
        ("Gaussian.py", "gaussian.py"),
        (
            "caf\N{LATIN SMALL LETTER E WITH ACUTE}.py",
            "cafe\N{COMBINING ACUTE ACCENT}.py",
        ),
    ],
)
def test_workspace_script_state_rejects_ambiguous_filenames_atomically(
    first_name: str,
    second_name: str,
) -> None:
    first = _WorkspaceScriptRequirement(
        script_name=first_name,
        capability_id="first",
        capability_name="First",
        capability_kind="routine",
        source_hash="a" * 64,
        extension_api_version=1,
    )
    second = first.model_copy(
        update={
            "script_name": second_name,
            "capability_id": "second",
            "capability_name": "Second",
        }
    )

    with pytest.raises(ValueError, match="ambiguous filenames"):
        workspace_state._WorkspaceScriptState((first, second))

    scripts = workspace_state._WorkspaceScriptState((first,))
    with pytest.raises(ValueError, match="ambiguous filenames"):
        scripts.merge(workspace_state._WorkspaceScriptState((second,)))
    assert scripts.requirements == (first,)


def test_workspace_script_state_rejects_invalid_verified_source_merges() -> None:
    source = b"source\n"
    source_hash = hashlib.sha256(source).hexdigest()
    entry = workspace_format._WorkspaceEmbeddedScriptEntry(
        script_name="script.py",
        source_hash=source_hash,
        object_id=f"extension-source-{source_hash}",
    )

    with pytest.raises(ValueError, match="key does not match"):
        workspace_state._WorkspaceScriptState(
            verified_sources={("other.py", source_hash): (entry, source)}
        )
    with pytest.raises(ValueError, match="must have verified bytes"):
        workspace_state._WorkspaceScriptState(
            explicit_sources={("script.py", source_hash)}
        )


def test_workspace_script_state_rejects_merge_and_rename_collisions() -> None:
    source = b"source\n"
    source_hash = hashlib.sha256(source).hexdigest()
    scripts = workspace_state._WorkspaceScriptState()
    scripts.remember_verified_source("first.py", source_hash, source)
    scripts.remember_verified_source("second.py", source_hash, source)
    with pytest.raises(ValueError, match="already uses"):
        scripts.remap_script("first.py", source_hash, "second.py")


def test_workspace_script_state_manifest_composition_and_name_conflicts() -> None:
    source = b"source\n"
    source_hash = hashlib.sha256(source).hexdigest()
    requirement = _WorkspaceScriptRequirement(
        script_name="Script.py",
        capability_id="routine",
        capability_name="Routine",
        capability_kind="routine",
        source_hash=source_hash,
        extension_api_version=1,
    )
    scripts = workspace_state._WorkspaceScriptState((requirement,))

    assert scripts.remember_verified_source("script.py", source_hash, source) is None
    entry = scripts.remember_verified_source("Script.py", source_hash, source)
    assert entry is not None
    assert scripts.requirement_manifest_value((requirement,)) == [
        requirement.model_dump(mode="json"),
    ]
    assert scripts.source_manifest_value({("Script.py", source_hash)}) == [
        entry.model_dump(mode="json"),
    ]
    assert scripts.source_manifest_value(frozenset()) == []


def test_workspace_script_state_validation_and_merge_boundaries() -> None:
    source = b"source\n"
    source_hash = hashlib.sha256(source).hexdigest()
    entry = workspace_format._WorkspaceEmbeddedScriptEntry(
        script_name="script.py",
        source_hash=source_hash,
        object_id=f"extension-source-{source_hash}",
    )

    with pytest.raises(ValueError, match="does not match its hash"):
        workspace_state._WorkspaceScriptState(
            verified_sources={("script.py", source_hash): (entry, b"different")}
        )
    scripts = workspace_state._WorkspaceScriptState()
    scripts.remember_verified_source("script.py", source_hash, source)
    other_source = b"other\n"
    other_hash = hashlib.sha256(other_source).hexdigest()
    scripts.remember_verified_source("other.py", other_hash, other_source)
    scripts.remap_script("script.py", source_hash, "renamed.py")
    assert set(scripts.verified_sources) == {
        ("renamed.py", source_hash),
        ("other.py", other_hash),
    }


def test_workspace_save_snapshot_selects_and_preserves_extension_objects(
    tmp_path: pathlib.Path,
) -> None:
    source_path = tmp_path / "source.itws"
    target_path = tmp_path / "target.itws"
    included_source = b"included\n"
    included_hash = hashlib.sha256(included_source).hexdigest()
    excluded_source = b"excluded\n"
    excluded_hash = hashlib.sha256(excluded_source).hexdigest()
    carried_source = b"carried\n"
    carried_hash = hashlib.sha256(carried_source).hexdigest()
    included_key = ("included.py", included_hash)
    excluded_key = ("excluded.py", excluded_hash)
    scripts = workspace_state._WorkspaceScriptState()
    included_entry = scripts.remember_verified_source(*included_key, included_source)
    excluded_entry = scripts.remember_verified_source(*excluded_key, excluded_source)
    if included_entry is None or excluded_entry is None:
        raise RuntimeError("Expected verified source entries")
    carried_entry = workspace_format._WorkspaceEmbeddedScriptEntry(
        script_name="carried.py",
        source_hash=carried_hash,
        object_id=f"extension-source-{carried_hash}",
    )

    current_manifest = {
        "schema_version": 6,
        "nodes": [],
        "embedded_extension_sources": [carried_entry.model_dump(mode="json")],
    }
    manifest = {
        "schema_version": _persistence_constants.WORKSPACE_SCHEMA_VERSION,
        "nodes": [],
        "operation_graph": GraphDocument.capture(ProvenanceGraph()).model_dump(
            mode="json"
        ),
        "provenance_revisions": [],
        "embedded_extension_sources": [
            included_entry.model_dump(mode="json"),
            excluded_entry.model_dump(mode="json"),
            carried_entry.model_dump(mode="json"),
        ],
    }
    with workspace_store.WorkspaceStore(source_path, create=True) as source_store:
        with source_store.write_session() as h5_file:
            group = h5_file.require_group(
                source_store.object_path(carried_entry.object_id)
            )
            group.attrs["erlab_object_kind"] = "extension-python-source-v1"
            group.create_dataset(
                "source",
                data=np.frombuffer(carried_source, dtype=np.uint8),
            )
        source_store.publish(current_manifest)

        state = workspace_state._ManagerWorkspaceState()
        state.path = source_path.resolve()
        state.saved_manifest = source_store.current_generation().manifest
        state.saved_extension_object_ids = frozenset({carried_entry.object_id})
        manager = types.SimpleNamespace(
            _operations=types.SimpleNamespace(graph=ProvenanceGraph()),
            _provenance_revisions=_ProvenanceRevisionStore(),
            _workspace_state=state,
            _tool_graph=types.SimpleNamespace(nodes={}),
        )
        saver = workspace_saving._WorkspaceSaver(
            manager,
            types.SimpleNamespace(
                _workspace_store=source_store,
                _workspace_sources={},
            ),
        )
        saver._workspace_script_snapshot = lambda: (
            (),
            scripts,
            frozenset({included_key}),
        )
        saver._workspace_manifest = lambda **_kwargs: (
            json.loads(json.dumps(manifest)),
            (),
            GraphDocument.model_validate(manifest["operation_graph"]),
        )
        saver._workspace_stale_reference_rewrite_uids = lambda _uids: frozenset()
        saver._workspace_compression_mode = lambda: "none"
        saver._serialized_tool_data_references = lambda _datasets: ()

        snapshot = saver._workspace_generation_save_snapshot(3, fname=target_path)

    writes = {item.object_id: item for item in snapshot.generation_plan.objects}
    assert set(writes) == {included_entry.object_id, carried_entry.object_id}
    assert writes[included_entry.object_id].blob == included_source
    assert writes[carried_entry.object_id].source_file == str(source_path)
    assert writes[carried_entry.object_id].source_path == source_store.object_path(
        carried_entry.object_id
    )
    assert snapshot.embedded_script_sources == (
        (included_entry.script_name, included_hash, included_source),
    )
    snapshot.close()


def test_committed_generation_merges_embedded_source_into_live_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedded_source = b"EMBEDDED = 1\n"
    embedded_hash = hashlib.sha256(embedded_source).hexdigest()
    later_source = b"LATER = 2\n"
    later_hash = hashlib.sha256(later_source).hexdigest()
    scripts = workspace_state._WorkspaceScriptState()
    scripts.remember_verified_source("later.py", later_hash, later_source)
    revisions = _ProvenanceRevisionStore()
    unused_revision_id = revisions.add(xr.DataArray([1.0]))
    retained_revision_id = revisions.add(xr.DataArray([2.0]))
    state = workspace_state._ManagerWorkspaceState()
    state.path = pathlib.Path("workspace.itws")
    state.extension_scripts = scripts
    state.schema_version = 0
    manager = types.SimpleNamespace(
        _workspace_state=state,
        _provenance_revisions=revisions,
        _tool_graph=types.SimpleNamespace(nodes={}),
    )
    manager._operations = _ManagedOperations(manager, revisions)
    displayed = xr.DataArray([3.0])
    graph_revision_id = revisions.add(displayed, graph_owned=True)
    manager._operations.graph.adopt_checkpoint("scan", graph_revision_id, displayed)
    controller = workspace_controller._WorkspaceController.__new__(
        workspace_controller._WorkspaceController
    )
    controller._manager = manager
    rebound: list[tuple[dict[str, str], bool]] = []
    controller.saving = workspace_saving._WorkspaceSaver(manager, controller)
    controller._workspace_store = types.SimpleNamespace(
        closed=False,
        rebind_legacy_readers=lambda mappings, *, validate: rebound.append(
            (mappings, validate)
        ),
    )
    monkeypatch.setattr(
        controller,
        "_commit_saved_tool_data_references",
        lambda _snapshot: None,
    )
    monkeypatch.setattr(
        controller,
        "_repoint_saved_pending_workspace_payloads",
        lambda *_args, **_kwargs: None,
    )
    snapshot = workspace_saving._WorkspaceSaveSnapshot(
        generation=0,
        generation_plan=workspace_storage._WorkspaceGenerationPlan(
            manifest={"schema_version": 6, "nodes": []},
            objects=(),
            legacy_reader_rebindings=(("/legacy/imagetool", "payload"),),
        ),
        compression_mode="none",
        trusted_lineage=True,
        embedded_script_sources=(("embedded.py", embedded_hash, embedded_source),),
    )

    with revisions.retain((retained_revision_id,)):
        controller._adopt_committed_workspace_generation(
            pathlib.Path("workspace.itws"),
            snapshot,
            manifest=snapshot.generation_plan.manifest,
        )

    assert set(scripts.verified_sources) == {
        ("embedded.py", embedded_hash),
        ("later.py", later_hash),
    }
    assert rebound == [({"/legacy/imagetool": "payload"}, False)]
    assert manager._workspace_state.saved_manifest == snapshot.generation_plan.manifest
    assert unused_revision_id not in revisions
    assert retained_revision_id in revisions
    xr.testing.assert_identical(revisions.resolve_data(graph_revision_id), displayed)
    assert (
        manager._workspace_state.schema_version
        == _persistence_constants.WORKSPACE_SCHEMA_VERSION
    )


def test_workspace_save_and_compaction_route_save_as_only_documents() -> None:
    callbacks: list[typing.Callable[[bool], None] | None] = []
    manager = types.SimpleNamespace(
        _workspace_state=types.SimpleNamespace(
            save_as_only=True,
            save_in_progress=False,
        )
    )
    controller = workspace_controller._WorkspaceController(manager)
    controller._current_workspace_document_path = lambda: pathlib.Path("workspace.itws")
    controller.save_as = lambda **kwargs: (
        callbacks.append(kwargs.get("on_finished")) or True
    )

    assert controller.save(native=False)
    assert callbacks == [None]
    assert controller.compact_workspace()
    compact_callback = callbacks[-1]
    if compact_callback is None:
        raise TypeError("Expected a compaction callback")

    compacted: list[None] = []
    controller.compact_workspace = lambda: compacted.append(None) or True
    compact_callback(False)
    assert compacted == []
    manager._workspace_state.save_as_only = False
    compact_callback(True)
    assert compacted == [None]


def test_committed_save_retains_always_embedded_source_for_later_save(
    qtbot,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    script_path = tmp_path / "always.py"
    script_source = b"VALUE = 1\n"
    script_path.write_bytes(script_source)
    source_hash = hashlib.sha256(script_source).hexdigest()
    workspace_path = tmp_path / "always.itws"

    with manager_context() as manager:
        catalog, _registered_hash = manager._extensions.catalog.store.register_script(
            script_path
        )
        record = catalog.extensions[script_path.name.casefold()]
        manager._extensions.catalog.store.update_script(
            record.script_name,
            expected_record_generation=record.record_generation,
            embed_policy="always",
        )
        manager._extensions.catalog.refresh()
        tool = itool(xr.DataArray([1.0]), manager=False, execute=False)
        if not isinstance(tool, erlab.interactive.imagetool.ImageTool):
            raise TypeError("Expected an ImageTool")
        manager.add_imagetool(tool, show=False)
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: workspace_path,
        )

        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        assert (script_path.name, source_hash) in (
            manager._workspace_state.extension_scripts.verified_sources
        )
        script_path.unlink()
        manager._workspace_state.mark_layout_dirty()
        assert _request_workspace_save_and_wait(qtbot, manager, native=False)

    source_entries = _current_workspace_manifest(workspace_path)[
        "embedded_extension_sources"
    ]
    assert source_entries == [
        {
            "script_name": script_path.name,
            "source_hash": source_hash,
            "object_id": f"extension-source-{source_hash}",
        }
    ]
    recovered_source, kind = workspace_storage._read_workspace_blob(
        workspace_path,
        source_entries[0]["object_id"],
    )
    assert recovered_source == script_source
    assert kind == "extension-python-source-v1"


def test_manager_close_save_path_updates_file_path(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._workspace_state.path = tmp_path / "close-save.itws"
        manager._workspace_state.structure_modified = True
        save_closing_states: list[bool] = []
        save_callbacks: list[Callable[[bool], None]] = []
        file_path_calls: list[str] = []
        close_calls: list[str] = []

        def _save(
            *, native: bool = True, on_finished: Callable[[bool], None] | None = None
        ) -> bool:
            save_closing_states.append(manager._workspace_state.closing_document)
            if on_finished is not None:
                save_callbacks.append(on_finished)
            return True

        with monkeypatch.context() as patch:
            patch.setattr(
                ImageToolManager,
                "setWindowFilePath",
                lambda _manager, path: file_path_calls.append(path),
            )
            patch.setattr(
                QtWidgets.QMessageBox,
                "exec",
                lambda _msg_box: QtWidgets.QMessageBox.StandardButton.Save,
            )
            patch.setattr(manager._workspace_controller, "save", _save)
            patch.setattr(manager, "close", lambda: close_calls.append("close") or True)
            event = QtGui.QCloseEvent()
            manager.closeEvent(event)
            assert not event.isAccepted()
            manager._workspace_controller._mark_workspace_clean()
            save_callbacks[0](True)

        assert save_closing_states == [True]
        assert file_path_calls == [str(manager._workspace_state.path)]
        assert close_calls == ["close"]
        assert not manager._workspace_state.closing_document


def test_manager_workspace_save_as_locked_target_does_not_write(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    fname = tmp_path / "locked-save-as.itws"
    _write_transaction_test_workspace(fname)
    lock = workspace_storage._acquire_workspace_document_lock(fname)
    operation_errors: list[tuple[typing.Any, ...]] = []
    try:
        with manager_context() as manager:
            monkeypatch.setattr(
                manager._workspace_controller,
                "_workspace_save_dialog",
                lambda *args, **kwargs: str(fname),
            )
            monkeypatch.setattr(
                manager._workspace_controller.saving,
                "_save_workspace_document",
                lambda *args, **kwargs: pytest.fail(
                    "Save As should lock the target before writing"
                ),
            )
            monkeypatch.setattr(
                manager,
                "_show_operation_error",
                lambda *args, **kwargs: operation_errors.append(args),
            )

            assert not manager._workspace_controller.save_as(native=False)
    finally:
        lock.unlock()

    assert operation_errors


def test_manager_workspace_save_as_reports_snapshot_error(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    fname = tmp_path / "write-error.itws"
    operation_errors: list[tuple[typing.Any, ...]] = []

    with manager_context() as manager:
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda *args, **kwargs: str(fname),
        )
        monkeypatch.setattr(
            manager._workspace_controller.saving,
            "_workspace_generation_save_snapshot",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda *args, **kwargs: operation_errors.append(args),
        )

        assert not manager._workspace_controller.save_as(native=False)

    assert operation_errors == [
        (
            "Error while saving workspace",
            "An error occurred while saving the workspace file.",
        )
    ]


def test_manager_workspace_save_as_rejects_h5_target(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    fname = tmp_path / "workspace.h5"
    warnings: list[tuple[typing.Any, ...]] = []

    with manager_context() as manager:
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda *args, **kwargs: str(fname),
        )
        monkeypatch.setattr(
            QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args)
        )

        assert not manager._workspace_controller.save_as(native=False)

    assert len(warnings) == 1
    assert warnings[0][1:] == (
        "Workspace Not Saved",
        "ImageTool Manager saves workspaces as .itws files.",
    )
    assert not fname.exists()


def test_manager_workspace_load_locks_before_recovery(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    fname = tmp_path / "locked-load.itws"
    _write_transaction_test_workspace(fname)
    lock = workspace_storage._acquire_workspace_document_lock(fname)
    recovery_calls: list[pathlib.Path] = []
    try:
        monkeypatch.setattr(
            workspace_storage,
            "_recover_workspace_transactions",
            lambda path: (
                recovery_calls.append(pathlib.Path(path))
                or pytest.fail("Load should lock the workspace before recovery")
            ),
        )
        with manager_context() as manager, pytest.raises(BlockingIOError):
            manager._workspace_controller.loading._load_workspace_file(
                fname,
                replace=True,
                associate=True,
                mark_dirty=False,
                select=False,
            )
    finally:
        lock.unlock()

    assert recovery_calls == []


def test_manager_workspace_path_lock_contract(
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class _FakeLock:
        def __init__(self) -> None:
            self.unlock_count = 0

        def unlock(self) -> None:
            self.unlock_count += 1

    with manager_context() as manager:
        current = (tmp_path / "current.itws").resolve()
        manager._workspace_state.path = current
        lock = _FakeLock()

        from erlab.interactive.imagetool.manager._widgets import (
            _WorkspaceDocumentAccess,
            _WorkspaceDocumentLock,
        )

        access = _WorkspaceDocumentAccess(current, _WorkspaceDocumentLock(lock))
        manager._workspace_controller._set_workspace_path(
            current, workspace_access=access
        )
        assert lock.unlock_count == 0
        access.release()
        assert lock.unlock_count == 1
        with pytest.raises(RuntimeError, match="pre-acquired document lock"):
            manager._workspace_controller._set_workspace_path(tmp_path / "other.itws")


def test_manager_open_recent_menu_stays_disabled_while_save_in_progress(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    workspace = tmp_path / "recent.itws"
    workspace.touch()

    with manager_context() as manager:
        manager._workspace_controller._record_recent_workspace(workspace)
        assert manager.open_recent_menu.isEnabled()

        manager._workspace_state.save_in_progress = True
        manager._workspace_controller._refresh_open_recent_menu_action()
        assert not manager.open_recent_menu.isEnabled()
        manager._workspace_controller._populate_open_recent_menu()
        assert not manager.open_recent_menu.isEnabled()
        assert "manager_recent_workspace_action_0" in action_map_by_object_name(
            manager.open_recent_menu
        )

        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "warning",
            lambda *_args, **_kwargs: pytest.fail(
                "Open Recent should not show dialogs during workspace save"
            ),
        )
        assert not manager.open_recent_workspace(tmp_path / "missing.itws")

        manager._workspace_state.save_in_progress = False
        manager._workspace_controller._refresh_open_recent_menu_action()
        assert manager.open_recent_menu.isEnabled()


def test_manager_compact_workspace_edge_paths(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        monkeypatch.setattr(manager._workspace_controller, "save_as", lambda: True)
        assert manager.compact_workspace()

        manager._workspace_state.path = tmp_path / "workspace.itws"
        manager._workspace_state.save_in_progress = True
        assert not manager.compact_workspace()
        manager._workspace_state.save_in_progress = False

        operation_errors: list[tuple[typing.Any, ...]] = []
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda *args: operation_errors.append(args),
        )

        assert not manager.compact_workspace()
        assert operation_errors == [
            (
                "Error while compacting workspace",
                "The workspace file is not open. Reopen it and try again.",
            )
        ]


@pytest.mark.parametrize(
    ("button_role", "expected"),
    [
        (QtWidgets.QMessageBox.ButtonRole.DestructiveRole, True),
        (QtWidgets.QMessageBox.ButtonRole.RejectRole, False),
    ],
)
def test_workspace_compaction_dask_warning_choices(
    qtbot,
    accept_dialog,
    button_role: QtWidgets.QMessageBox.ButtonRole,
    expected: bool,
) -> None:
    controller = workspace_controller._WorkspaceController.__new__(
        workspace_controller._WorkspaceController
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    results: list[bool] = []

    def _choose_button(dialog: QtWidgets.QMessageBox) -> None:
        button = next(
            button
            for button in dialog.buttons()
            if dialog.buttonRole(button) == button_role
        )
        button.click()

    accept_dialog(
        lambda: results.append(
            controller._confirm_compaction_with_exported_readers(parent)
        ),
        accept_call=_choose_button,
    )

    assert results == [expected]


def test_manager_compaction_warns_only_for_exported_readers(
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    path = tmp_path / "workspace.itws"
    compacted: list[workspace_store.WorkspaceStore] = []
    with (
        manager_context() as manager,
        workspace_store.WorkspaceStore(path, create=True) as store,
    ):
        controller = manager._workspace_controller
        manager._workspace_state.path = path.resolve()
        manager._workspace_state.schema_version = (
            workspace_format._current_workspace_schema_version()
        )
        controller._workspace_store = store
        monkeypatch.setattr(
            erlab.interactive.utils,
            "wait_dialog",
            lambda *args, **kwargs: contextlib.nullcontext(),
        )
        discarded: list[tuple[frozenset[str], frozenset[str]]] = []

        def _compact(
            current_store: workspace_store.WorkspaceStore,
            *,
            discard_serialized_reader_pins=None,
        ) -> None:
            compacted.append(current_store)
            snapshot = (
                discard_serialized_reader_pins
                or workspace_store._SerializedReaderPinSnapshot({}, {})
            )
            discarded.append(
                (
                    snapshot.object_ids,
                    snapshot.legacy_group_paths,
                )
            )
            if snapshot.object_ids:
                workspace_store.WorkspaceStore.pin_serialized_reader(
                    workspace_id=store.workspace_id,
                    path=path,
                    object_id="new-export",
                    legacy_group_path=None,
                )
                workspace_store.WorkspaceStore.pin_serialized_reader(
                    workspace_id=store.workspace_id,
                    path=path,
                    object_id="exported",
                    legacy_group_path=None,
                )

        monkeypatch.setattr(workspace_storage, "_compact_workspace_store", _compact)
        confirmations: list[QtWidgets.QWidget] = []
        monkeypatch.setattr(
            controller,
            "_confirm_compaction_with_exported_readers",
            lambda parent: confirmations.append(parent) or False,
        )

        assert manager.compact_workspace()
        assert compacted == [store]
        assert discarded == [(frozenset(), frozenset())]
        assert confirmations == []

        workspace_store.WorkspaceStore.pin_serialized_reader(
            workspace_id=store.workspace_id,
            path=path,
            object_id="exported",
            legacy_group_path=None,
        )
        assert not manager.compact_workspace()
        assert compacted == [store]
        assert len(confirmations) == 1
        assert store.serialized_reader_pin_snapshot().object_ids == {"exported"}

        monkeypatch.setattr(
            controller,
            "_confirm_compaction_with_exported_readers",
            lambda _parent: True,
        )
        assert manager.compact_workspace()
        assert compacted == [store, store]
        assert discarded[-1] == (frozenset({"exported"}), frozenset())
        pins = store.serialized_reader_pin_snapshot()
        assert pins.object_ids == {"exported", "new-export"}
        store.release_serialized_reader_pins(pins)

        controller._workspace_store = None
        manager._workspace_state.path = None


def test_manager_compact_workspace_detaches_store_that_cannot_reopen(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    path = tmp_path / "workspace.itws"
    with (
        manager_context() as manager,
        workspace_store.WorkspaceStore(path, create=True) as store,
    ):
        manager._workspace_state.path = path.resolve()
        manager._workspace_state.schema_version = (
            workspace_format._current_workspace_schema_version()
        )
        manager._workspace_controller._workspace_store = store
        operation_errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "wait_dialog",
            lambda *args, **kwargs: contextlib.nullcontext(),
        )
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: operation_errors.append((title, text)),
        )

        def _fail_after_replacement(
            current_store: workspace_store.WorkspaceStore,
            **_kwargs,
        ) -> None:
            current_store._close_handle()
            raise workspace_store.WorkspaceStoreReopenError(path)

        monkeypatch.setattr(
            workspace_storage, "_compact_workspace_store", _fail_after_replacement
        )
        workspace_store.WorkspaceStore.pin_serialized_reader(
            workspace_id=store.workspace_id,
            path=path,
            object_id="exported",
            legacy_group_path=None,
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_confirm_compaction_with_exported_readers",
            lambda _parent: True,
        )

        assert not manager.compact_workspace()
        assert len(operation_errors) == 1
        pins = store.serialized_reader_pin_snapshot()
        assert pins.object_ids == {"exported"}
        assert manager._workspace_controller._workspace_store is None
        assert workspace_store.WorkspaceStore.active(path) is None
        store.release_serialized_reader_pins(pins)
        manager._workspace_state.path = None


def test_manager_compact_workspace_reduces_internal_holes(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    old_compression = erlab.interactive.options["io/workspace/compression"]
    erlab.interactive.options["io/workspace/compression"] = "none"
    try:
        with manager_context() as manager:
            qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
            rng = np.random.default_rng(1234)
            data = xr.DataArray(
                rng.integers(0, 256, size=(2048, 2048), dtype=np.uint8),
                dims=("x", "y"),
            )
            updated = xr.DataArray(
                rng.integers(0, 256, size=(2048, 2048), dtype=np.uint8),
                dims=("x", "y"),
            )

            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            uid = manager._tool_graph.root_wrappers[0].uid

            fname = tmp_path / "hole-repack.itws"
            manager._workspace_controller.saving._save_workspace_document(fname)
            adopt_workspace_path(manager, fname)
            manager._workspace_controller._mark_workspace_clean()
            size_full = fname.stat().st_size

            manager.get_imagetool(0).slicer_area.replace_source_data(
                updated,
                auto_compute=False,
            )
            manager._workspace_controller._mark_node_data_dirty(uid)
            assert _request_workspace_save_and_wait(qtbot, manager)
            size_incremental = fname.stat().st_size

            monkeypatch.setattr(
                erlab.interactive.utils,
                "wait_dialog",
                lambda *args, **kwargs: contextlib.nullcontext(),
            )
            assert manager.compact_workspace()
            size_compact = fname.stat().st_size

            assert size_incremental > size_full + data.nbytes // 2
            assert size_compact < size_incremental - data.nbytes // 2
            _assert_no_workspace_internal_groups(fname)
    finally:
        erlab.interactive.options["io/workspace/compression"] = old_compression


def test_manager_compact_workspace_upgrades_previous_schema(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    path = tmp_path / "previous-schema.itws"
    calls: list[str] = []
    with (
        manager_context() as manager,
        workspace_store.WorkspaceStore(path, create=True) as store,
    ):
        manager._workspace_state.path = path.resolve()
        manager._workspace_state.schema_version = (
            workspace_format._current_workspace_schema_version() - 1
        )
        manager._workspace_controller._workspace_store = store
        monkeypatch.setattr(
            erlab.interactive.utils,
            "wait_dialog",
            lambda *args, **kwargs: contextlib.nullcontext(),
        )
        monkeypatch.setattr(
            manager._workspace_controller.saving,
            "_save_workspace_document",
            lambda *_args, **_kwargs: calls.append("save"),
        )
        monkeypatch.setattr(
            workspace_storage,
            "_compact_workspace_store",
            lambda current_store, **_kwargs: calls.append(
                "compact" if current_store is store else "wrong-store"
            ),
        )

        assert manager.compact_workspace()
        assert calls == ["save", "compact"]

        manager._workspace_controller._workspace_store = None
        manager._workspace_state.path = None


def test_manager_workspace_save_dialog_paths(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    calls: list[tuple[str, object]] = []
    original_file_dialog = QtWidgets.QFileDialog

    class _FakeFileDialog:
        AcceptMode = original_file_dialog.AcceptMode
        FileMode = original_file_dialog.FileMode
        Option = original_file_dialog.Option
        exec_result = 0

        def __init__(self, _parent, caption: str) -> None:
            calls.append(("caption", caption))

        def setAcceptMode(self, mode) -> None:
            calls.append(("accept", mode))

        def setFileMode(self, mode) -> None:
            calls.append(("file_mode", mode))

        def setNameFilter(self, name_filter: str) -> None:
            calls.append(("filter", name_filter))

        def setDefaultSuffix(self, suffix: str) -> None:
            calls.append(("suffix", suffix))

        def selectFile(self, fname: str) -> None:
            calls.append(("select", fname))

        def setDirectory(self, directory: str) -> None:
            calls.append(("directory", directory))

        def setOption(self, option) -> None:
            calls.append(("option", option))

        def exec(self) -> int:
            return self.exec_result

        def selectedFiles(self) -> list[str]:
            return [str(tmp_path / "selected.itws")]

    monkeypatch.setattr(QtWidgets, "QFileDialog", _FakeFileDialog)
    with manager_context() as manager:
        assert (
            manager._workspace_controller._workspace_save_dialog(
                native=False, selected_file=tmp_path / "explicit.itws"
            )
            is None
        )
        assert ("select", str(tmp_path / "explicit.itws")) in calls

        _FakeFileDialog.exec_result = 1
        manager._workspace_state.path = tmp_path / "bound.itws"
        assert manager._workspace_controller._workspace_save_dialog(native=True) == str(
            tmp_path / "selected.itws"
        )
        assert ("select", str(tmp_path / "bound.itws")) in calls

        manager._workspace_state.path = None
        manager._recent_directory = None
        default_dir = tmp_path / "default"
        default_dir.mkdir()
        erlab.interactive.options.model = AppOptions().model_copy(
            update={
                "io": AppOptions().io.model_copy(
                    update={"default_directory": str(default_dir)}
                )
            }
        )
        assert manager._workspace_controller._workspace_save_dialog(native=True) == str(
            tmp_path / "selected.itws"
        )
        assert ("directory", str(default_dir)) in calls

        manager._recent_directory = str(tmp_path)
        assert manager._workspace_controller._workspace_save_dialog(native=True) == str(
            tmp_path / "selected.itws"
        )
        assert ("directory", str(tmp_path)) in calls


def test_manager_dirty_workspace_save_choice_save_branch(
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._workspace_state.path = pathlib.Path("dirty.itws")
        manager._workspace_state.structure_modified = True
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "exec",
            lambda _msg_box: QtWidgets.QMessageBox.StandardButton.Save,
        )

        assert (
            manager._workspace_controller._dirty_workspace_save_choice(
                "Save before continuing."
            )
            == "save"
        )


def test_manager_legacy_itws_schema_save_helpers(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "exec",
            lambda _msg_box: QtWidgets.QMessageBox.StandardButton.Ok,
        )
        manager._workspace_controller._show_legacy_workspace_upgrade_message(
            tmp_path / "legacy-schema.itws"
        )

        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: None,
        )
        assert (
            manager._workspace_controller._save_legacy_workspace_as_current(
                tmp_path / "legacy-schema.itws"
            )
            is None
        )

        dirty_reasons: list[str] = []
        monkeypatch.setattr(
            manager._workspace_controller,
            "_save_legacy_workspace_as_current",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_mark_workspace_structure_dirty",
            dirty_reasons.append,
        )
        manager._workspace_controller._associate_loaded_workspace_file(
            tmp_path / "legacy-schema.itws",
            _persistence_constants.WORKSPACE_LEGACY_SCHEMA_VERSION - 1,
        )

        assert manager._workspace_state.path is None
        assert dirty_reasons == ["Legacy workspace needs conversion"]


class _DeferredWorkspaceSaveWorker:
    def __init__(
        self,
        _fname: str | os.PathLike[str],
        snapshot: workspace_saving._WorkspaceSaveSnapshot,
        *,
        store: workspace_store.WorkspaceStore | None = None,
        reader_closers: tuple[Callable[[], None], ...] = (),
    ) -> None:
        self.signals = workspace_saving._WorkspaceSaveWorkerSignals()
        self._fname = pathlib.Path(_fname)
        self._snapshot = snapshot
        self._store = store
        self._reader_closers = reader_closers

    def finish(
        self,
        *,
        elapsed: float = 0.0,
        error: workspace_saving._WorkspaceSaveError | None = None,
    ) -> None:
        self._snapshot.close_data()
        self.signals.finished.emit(elapsed, error)


class _DeferredWorkspaceSaveThreadPool:
    def __init__(self) -> None:
        self.workers: list[_DeferredWorkspaceSaveWorker] = []

    def start(self, worker: _DeferredWorkspaceSaveWorker) -> None:
        self.workers.append(worker)


def _install_deferred_workspace_save_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> _DeferredWorkspaceSaveThreadPool:
    pool = _DeferredWorkspaceSaveThreadPool()
    monkeypatch.setattr(
        QtCore.QThreadPool, "globalInstance", staticmethod(lambda: pool)
    )
    monkeypatch.setattr(
        workspace_saving, "_WorkspaceSaveWorker", _DeferredWorkspaceSaveWorker
    )
    return pool


def _bind_dirty_workspace_for_save_test(
    manager: erlab.interactive.imagetool.manager.ImageToolManager,
    tmp_path: pathlib.Path,
) -> pathlib.Path:
    fname = tmp_path / "background-save.itws"
    fname.touch()
    manager._workspace_state.path = fname.resolve()
    manager._workspace_controller._mark_workspace_clean()
    manager._workspace_state.mark_layout_dirty()
    return fname


def _workspace_save_test_snapshot(
    manager: erlab.interactive.imagetool.manager.ImageToolManager,
) -> workspace_saving._WorkspaceSaveSnapshot:
    return workspace_saving._WorkspaceSaveSnapshot(
        generation=manager._workspace_state.dirty_generation,
        generation_plan=workspace_storage._WorkspaceGenerationPlan(
            manifest={"schema_version": 5, "nodes": []},
            objects=(),
        ),
        compression_mode="none",
        trusted_lineage=True,
    )


def test_workspace_save_worker_reports_missing_backing_source(tmp_path) -> None:
    missing_source = tmp_path / "deleted-source.itws"
    target = tmp_path / "target.itws"
    object_id = "missing"
    snapshot = workspace_saving._WorkspaceSaveSnapshot(
        generation=0,
        generation_plan=workspace_storage._WorkspaceGenerationPlan(
            manifest={
                "schema_version": 5,
                "nodes": [
                    {
                        "uid": "node",
                        "kind": "imagetool",
                        "path": "0",
                        "payload_object_id": object_id,
                        "payload_path": workspace_store.WorkspaceStore.object_path(
                            object_id
                        ),
                    }
                ],
            },
            objects=(
                workspace_storage._WorkspaceObjectWrite(
                    object_id,
                    source_file=str(missing_source),
                    source_path="0/imagetool",
                ),
            ),
        ),
        compression_mode="none",
        trusted_lineage=True,
    )
    worker = workspace_saving._WorkspaceSaveWorker(target, snapshot)
    results: list[tuple[float, workspace_saving._WorkspaceSaveError | None]] = []
    receiver = workspace_saving._WorkspaceSaveResultReceiver(
        callback=lambda elapsed, error: results.append((elapsed, error)),
        parent=worker.signals,
    )
    worker.signals.finished.connect(receiver.finish)

    worker.run()

    assert len(results) == 1
    _elapsed, error = results[0]
    assert isinstance(error, workspace_saving._WorkspaceSaveError)
    assert error.missing_source_path == str(missing_source)
    assert error.traceback_text


@pytest.mark.parametrize(
    ("exception_factory", "error_field"),
    [
        (
            lambda path: workspace_storage._WorkspacePublicationConflictError(path),
            "publication_conflict_path",
        ),
        (
            lambda _path: workspace_store.WorkspaceStoreConflictError("changed"),
            "publication_conflict_path",
        ),
        (
            lambda path: PermissionError(errno.EACCES, "access denied", path),
            "access_denied_path",
        ),
    ],
)
def test_workspace_save_worker_classifies_publication_errors(
    monkeypatch, tmp_path, exception_factory, error_field
) -> None:
    target = tmp_path / "target.itws"
    snapshot = workspace_saving._WorkspaceSaveSnapshot(
        generation=0,
        generation_plan=workspace_storage._WorkspaceGenerationPlan(
            manifest={"schema_version": 5, "nodes": []},
            objects=(),
        ),
        compression_mode="none",
        trusted_lineage=True,
    )
    monkeypatch.setattr(
        workspace_storage,
        "_write_workspace_generation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(exception_factory(target)),
    )
    worker = workspace_saving._WorkspaceSaveWorker(target, snapshot)
    results: list[workspace_saving._WorkspaceSaveError | None] = []
    receiver = workspace_saving._WorkspaceSaveResultReceiver(
        callback=lambda _elapsed, error: results.append(error),
        parent=worker.signals,
    )
    worker.signals.finished.connect(receiver.finish)

    worker.run()

    assert len(results) == 1
    error = results[0]
    assert isinstance(error, workspace_saving._WorkspaceSaveError)
    assert getattr(error, error_field) == str(target)


@pytest.mark.parametrize("contended", [False, True])
def test_workspace_save_worker_closes_readers_only_after_contention(
    monkeypatch,
    tmp_path,
    contended: bool,
) -> None:
    target = tmp_path / "target.itws"
    snapshot = workspace_saving._WorkspaceSaveSnapshot(
        generation=0,
        generation_plan=workspace_storage._WorkspaceGenerationPlan(
            manifest={"schema_version": 5, "nodes": []},
            objects=(),
        ),
        compression_mode="none",
        trusted_lineage=True,
    )
    close_calls: list[None] = []

    published = workspace_store._WorkspaceGeneration(
        1, {"schema_version": 8, "nodes": []}
    )

    def _write(*_args, on_contention=None, **_kwargs):
        assert close_calls == []
        if contended:
            assert on_contention is not None
            on_contention()
        return published

    monkeypatch.setattr(workspace_storage, "_write_workspace_generation", _write)
    worker = workspace_saving._WorkspaceSaveWorker(
        target,
        snapshot,
        reader_closers=(lambda: close_calls.append(None),),
    )
    waiting: list[None] = []
    worker.signals.waiting.connect(lambda: waiting.append(None))

    worker.run()

    assert snapshot.generation_plan.manifest is published.manifest
    assert close_calls == ([None] if contended else [])
    assert waiting == ([None] if contended else [])


def _figure_manifest(object_id: str) -> dict:
    return {
        "schema_version": 7,
        "nodes": [
            {
                "uid": "figure",
                "kind": "tool",
                "payload_attrs": workspace_format._workspace_manifest_attrs(
                    {
                        "tool_state": "{}",
                        "tool_title": "Figure",
                        "tool_cls_qualname": FigureComposerTool._qual_name(),
                    }
                ),
                "path": "figures/figure",
                "payload_object_id": object_id,
                "payload_path": workspace_store.WorkspaceStore.object_path(object_id),
            }
        ],
    }


@pytest.mark.parametrize("background_worker", [False, True])
@pytest.mark.parametrize(
    ("repair", "fail_compact", "pin_old_payload"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
    ],
)
def test_workspace_save_reclaims_repaired_payloads(
    monkeypatch,
    tmp_path,
    background_worker: bool,
    repair: bool,
    fail_compact: bool,
    pin_old_payload: bool,
) -> None:
    name = _persistence_constants.SAVED_TOOL_DATA_NAME
    path = tmp_path / "repaired.itws"

    source_closed: list[bool] = []
    repaired = xr.Dataset({name: xr.DataArray([1.0, 2.0], dims="x")})
    repaired.set_close(lambda: source_closed.append(True))
    snapshot = workspace_saving._WorkspaceSaveSnapshot(
        generation=0,
        generation_plan=workspace_storage._WorkspaceGenerationPlan(
            manifest=_figure_manifest("repaired"),
            objects=(
                workspace_storage._WorkspaceObjectWrite("repaired", dataset=repaired),
            ),
        ),
        compression_mode="none",
        trusted_lineage=True,
        repair_embedded_figure_data=repair,
    )
    compact_calls: list[bool] = []
    compact = workspace_storage._compact_workspace_store

    def compact_repaired(store) -> None:
        assert source_closed == [True]
        compact_calls.append(True)
        if fail_compact:
            raise OSError("Test repair compaction failure")
        compact(store)

    monkeypatch.setattr(workspace_storage, "_compact_workspace_store", compact_repaired)
    with workspace_store.WorkspaceStore(path, create=True) as store:
        workspace_storage._write_workspace_generation(
            store,
            workspace_storage._WorkspaceGenerationPlan(
                manifest=_figure_manifest("old"),
                objects=(
                    workspace_storage._WorkspaceObjectWrite(
                        "old",
                        dataset=xr.Dataset(
                            {name: xr.DataArray(np.zeros(256_000, dtype=np.uint8))}
                        ),
                    ),
                ),
            ),
            compression_mode="none",
        )
        original_size = path.stat().st_size
        if pin_old_payload:
            store.pin_serialized_reader(
                workspace_id=store.workspace_id,
                path=path,
                object_id="old",
                legacy_group_path=None,
            )

        if background_worker:
            worker = workspace_saving._WorkspaceSaveWorker(path, snapshot, store=store)
            results: list[workspace_saving._WorkspaceSaveError | None] = []
            receiver = workspace_saving._WorkspaceSaveResultReceiver(
                callback=lambda _elapsed, error: results.append(error),
                parent=worker.signals,
            )
            worker.signals.finished.connect(receiver.finish)
            worker.run()
            assert len(results) == 1
            if fail_compact:
                assert results[0] is not None
                assert "Test repair compaction failure" in results[0].traceback_text
            else:
                assert results == [None]
        else:
            state = workspace_state._ManagerWorkspaceState()
            controller = types.SimpleNamespace(
                _workspace_store=store,
                _workspace_save_context=contextlib.nullcontext,
                _discard_unreachable_provenance_revisions=lambda: None,
                _adopt_committed_workspace_generation=lambda *_args, **_kwargs: None,
                _record_saved_workspace_code_trust=lambda *_args, **_kwargs: None,
                _mark_workspace_clean=lambda: None,
            )
            saver = workspace_saving._WorkspaceSaver(
                typing.cast(
                    "ImageToolManager", types.SimpleNamespace(_workspace_state=state)
                ),
                typing.cast("workspace_controller._WorkspaceController", controller),
            )
            monkeypatch.setattr(
                saver,
                "_workspace_generation_save_snapshot",
                lambda *_a, **_kw: snapshot,
            )
            monkeypatch.setattr(
                saver, "_close_workspace_idle_readers", lambda *_a: None
            )
            context = (
                pytest.raises(OSError, match="Test repair compaction failure")
                if fail_compact
                else contextlib.nullcontext()
            )
            with context:
                saver._save_workspace_document(
                    path,
                    document_access=typing.cast(
                        "manager_widgets._WorkspaceDocumentAccess",
                        types.SimpleNamespace(path=path),
                    ),
                )
            assert state.saving_depth == 0

        assert compact_calls == ([True] if repair else [])
        assert (
            store.current_generation().manifest["nodes"][0]["payload_object_id"]
            == "repaired"
        )
        with store.read_session() as h5_file:
            np.testing.assert_array_equal(
                h5_file[f"{store.object_path('repaired')}/{name}"][()], [1.0, 2.0]
            )
            assert (store.object_path("old") in h5_file) == (
                not repair or fail_compact or pin_old_payload
            )
        if repair and not fail_compact and not pin_old_payload:
            assert path.stat().st_size < original_size // 2
            generations = store.generations()
            assert len(generations) == 2
            assert generations[0].manifest == generations[1].manifest
        pins = store.serialized_reader_pin_snapshot()
        assert pins.object_ids == ({"old"} if pin_old_payload else set())
        store.release_serialized_reader_pins(pins)
    snapshot.close()


@pytest.mark.parametrize("external_reader", [False, True])
def test_workspace_repair_releases_only_snapshot_owned_readers(
    monkeypatch, tmp_path, external_reader: bool
) -> None:
    name = _persistence_constants.SAVED_TOOL_DATA_NAME
    path = tmp_path / "snapshot-readers.itws"

    with workspace_store.WorkspaceStore(path, create=True) as store:
        workspace_storage._write_workspace_generation(
            store,
            workspace_storage._WorkspaceGenerationPlan(
                manifest=_figure_manifest("old"),
                objects=(
                    workspace_storage._WorkspaceObjectWrite(
                        "old", dataset=xr.Dataset({name: ("x", np.arange(32.0))})
                    ),
                ),
            ),
            compression_mode="none",
        )
        old_path = store.object_path("old")
        opened = workspace_arrays.open_workspace_dataset(path, old_path, chunks=None)
        captured = opened.isel(x=slice(0, 2))
        captured.set_close(opened.close)
        snapshot = workspace_saving._WorkspaceSaveSnapshot(
            generation=0,
            generation_plan=workspace_storage._WorkspaceGenerationPlan(
                manifest=_figure_manifest("repaired"),
                objects=(
                    workspace_storage._WorkspaceObjectWrite(
                        "repaired", dataset=captured
                    ),
                ),
            ),
            compression_mode="none",
            trusted_lineage=True,
            repair_embedded_figure_data=True,
        )
        del captured, opened
        held = (
            workspace_arrays.open_workspace_dataset(path, old_path, chunks=None)
            if external_reader
            else None
        )
        assert "old" in store.leased_object_ids
        compact = workspace_storage._compact_workspace_store

        def compact_after_release(current_store) -> None:
            assert all(
                item.dataset is None for item in snapshot.generation_plan.objects
            )
            assert ("old" in current_store.leased_object_ids) == external_reader
            compact(current_store)

        monkeypatch.setattr(
            workspace_storage, "_compact_workspace_store", compact_after_release
        )
        worker = workspace_saving._WorkspaceSaveWorker(path, snapshot, store=store)
        results: list[workspace_saving._WorkspaceSaveError | None] = []
        receiver = workspace_saving._WorkspaceSaveResultReceiver(
            callback=lambda _elapsed, error: results.append(error),
            parent=worker.signals,
        )
        worker.signals.finished.connect(receiver.finish)

        worker.run()

        assert results == [None]
        with store.read_session() as h5_file:
            assert (old_path in h5_file) == external_reader
            np.testing.assert_array_equal(
                h5_file[f"{store.object_path('repaired')}/{name}"][()], [0.0, 1.0]
            )
        if held is not None:
            np.testing.assert_array_equal(held[name].values, np.arange(32.0))
            held.close()
        snapshot.close()


@pytest.mark.parametrize("contended", [False, True])
def test_workspace_gc_worker_defers_contention_and_reports_errors(contended) -> None:
    closed: list[None] = []

    class _Store:
        write_lock = threading.RLock()

        def collect_garbage(
            self,
            *,
            max_objects,
            on_contention,
        ):
            if contended:
                on_contention()
            raise RuntimeError("cleanup failed")

    worker = workspace_saving._WorkspaceGcWorker(
        typing.cast("workspace_store.WorkspaceStore", _Store()),
        reader_closers=(lambda: closed.append(None),),
    )
    results: list[tuple[bool, str | None]] = []
    worker.signals.finished.connect(
        lambda more, error: results.append((more, typing.cast("str | None", error)))
    )

    worker.run()

    assert closed == ([None] if contended else [])
    assert len(results) == 1
    assert not results[0][0]
    if contended:
        assert results[0][1] is None
    else:
        assert results[0][1] is not None
        assert "cleanup failed" in results[0][1]


def test_workspace_gc_worker_deletes_a_bounded_batch(tmp_path) -> None:
    with workspace_store.WorkspaceStore(
        tmp_path / "workspace.itws", create=True
    ) as store:
        store.publish({"schema_version": 7, "nodes": []})
        with store.write_session() as h5_file:
            for index in range(256):
                h5_file.create_group(store.object_path(f"unused-{index}"))
        worker = workspace_saving._WorkspaceGcWorker(store)
        results = []
        worker.signals.finished.connect(
            lambda more, error: results.append((more, error))
        )
        worker.run()
        with store.read_session() as h5_file:
            left = len(h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP])
        if store.locking_supported:
            assert 0 < left < 255
            assert results == [(True, None)]
        else:
            assert left == 0
            assert results == [(False, None)]


def test_workspace_gc_worker_defers_another_writer(tmp_path) -> None:
    path = tmp_path / "workspace.itws"
    locked = threading.Event()
    release = threading.Event()

    with workspace_store.WorkspaceStore(path, create=True) as store:
        store.publish({"schema_version": 7, "nodes": []})
        with store.write_session() as h5_file:
            h5_file.require_group(store.object_path("obsolete"))

        def _hold_write_lock() -> None:
            with store.write_lock:
                locked.set()
                release.wait(5)

        holder = threading.Thread(target=_hold_write_lock)
        holder.start()
        try:
            assert locked.wait(2)
            worker = workspace_saving._WorkspaceGcWorker(store)
            results: list[tuple[bool, str | None]] = []
            worker.signals.finished.connect(
                lambda more, error: results.append((more, error))
            )
            worker.run()
            assert results == [(False, None)]
            with store.read_session() as h5_file:
                assert store.object_path("obsolete") in h5_file
        finally:
            release.set()
            holder.join(2)
        assert not holder.is_alive()

        worker.run()
        assert results == [(False, None), (False, None)]
        with store.read_session() as h5_file:
            assert store.object_path("obsolete") not in h5_file


def test_pending_workspace_tool_attrs_update_script_inputs() -> None:
    saver = workspace_saving._WorkspaceSaver.__new__(workspace_saving._WorkspaceSaver)
    pending_base = {
        "tool_display_name": "old",
        "tool_title": "prefix old",
        _persistence_constants.TOOL_SOURCE_BINDING_ATTR: "stale",
        _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR: "legacy",
        _persistence_constants.TOOL_PRIMARY_INPUT_ATTR: "data",
    }
    saver._pending_workspace_node_attrs = types.MethodType(
        lambda _self, _node, _attrs, *, kind: dict(pending_base),
        saver,
    )
    script_input = ScriptInput(name="data", node_uid="source", source_spec=full_data())
    node = types.SimpleNamespace(
        pending_workspace_payload_attrs={},
        name="new",
        tool_script_inputs=(script_input,),
        tool_primary_input="data",
        source_state="stale",
        source_auto_update=True,
    )

    attrs = saver._pending_workspace_tool_attrs(node)

    assert attrs["tool_title"] == "prefix new"
    assert json.loads(attrs[_persistence_constants.TOOL_SCRIPT_INPUTS_ATTR]) == [
        script_input.model_dump(mode="json")
    ]
    assert attrs[_persistence_constants.TOOL_PRIMARY_INPUT_ATTR] == "data"
    assert _persistence_constants.TOOL_SOURCE_SPEC_ATTR not in attrs
    assert _persistence_constants.TOOL_SOURCE_BINDING_ATTR not in attrs
    assert _persistence_constants.TOOL_SOURCE_STATE_ATTR not in attrs
    assert attrs[_persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR] is True
    assert _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR not in attrs

    pending_base.clear()
    pending_base.update(
        {
            _persistence_constants.TOOL_SOURCE_SPEC_ATTR: json.dumps(
                full_data().model_dump(mode="json")
            ),
            _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                {_persistence_constants.SAVED_TOOL_DATA_NAME: {"kind": "parent_source"}}
            ),
        }
    )
    attrs = saver._pending_workspace_tool_attrs(node)
    assert _persistence_constants.TOOL_SOURCE_SPEC_ATTR in attrs

    node.name = "plain"
    node.tool_script_inputs = ()
    pending_base.clear()
    attrs = saver._pending_workspace_tool_attrs(node)

    assert attrs["tool_title"] == "plain"
    assert _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR not in attrs
    assert _persistence_constants.TOOL_PRIMARY_INPUT_ATTR not in attrs
    assert _persistence_constants.TOOL_SOURCE_STATE_ATTR not in attrs
    assert _persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR not in attrs


def test_workspace_reference_uid_detection() -> None:
    references = {
        "parent": {"kind": "parent_source"},
        "node": {"kind": "manager_node", "node_uid": "source"},
        "other": {"kind": "external"},
    }
    controller_type = workspace_controller._WorkspaceController
    includes_uids = controller_type._workspace_tool_references_include_uids

    assert not includes_uids(references, (), parent_uid="parent")
    assert includes_uids(references, {"parent"}, parent_uid="parent")
    assert includes_uids(references, {"source"}, parent_uid=None)
    assert not includes_uids(references, {"missing"}, parent_uid=None)


def test_close_only_readers_of_the_target_workspace(manager_context, tmp_path):
    path = tmp_path / "opened.itws"
    closed = []
    data = xr.DataArray(np.arange(12.0).reshape(3, 4))
    data.encoding["source"] = str(path)
    data.set_close(lambda: closed.append(path))
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        saver = manager._workspace_controller.saving
        saver._close_workspace_idle_readers("")
        saver._close_workspace_idle_readers(tmp_path / "other.itws")
        assert not closed
        saver._close_workspace_idle_readers(path)
        assert closed == [path]


@pytest.mark.parametrize("registered", [False, True], ids=["selection", "routine"])
def test_manager_node_reference_validation_applies_source_spec(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    registered,
    monkeypatch,
    tmp_path,
) -> None:
    data = xr.DataArray(np.arange(4.0), dims="x", name="source")
    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
            show=False,
        )
        node = manager._tool_graph.root_wrappers[0]
        if registered:
            source = b"""import xarray as xr
from erlab.extensions import routine

@routine()
def tail(data: xr.DataArray) -> xr.DataArray:
    return data.isel(x=slice(1, None))
"""
            op = ExtensionRoutineOperation(
                script_name="select.py",
                source_hash=hashlib.sha256(source).hexdigest(),
                routine_id="tail",
                routine_name="Tail",
                parameters={},
            )

            @contextlib.contextmanager
            def routine_source(name, digest, routine_id):
                assert (name, digest, routine_id) == (
                    op.script_name,
                    op.source_hash,
                    op.routine_id,
                )
                yield tmp_path / name, source

            monkeypatch.setattr(
                manager._extensions.execution, "routine_source", routine_source
            )
            source_spec = full_data(op)
        else:
            source_spec = full_data(IselOperation(kwargs={"x": slice(1, None)}))
        owner_tool = _AddedTimeChildTool(data.isel(x=slice(1, None)))
        owner_tool.set_script_inputs(
            (
                ScriptInput(
                    name="data",
                    source_spec=source_spec.model_dump(mode="json"),
                ),
            ),
            primary_input="data",
        )
        owner_uid = manager.add_childtool(
            owner_tool,
            script_inputs={"data": 0},
            show=False,
        )
        owner_node = manager._child_node(owner_uid)
        reference = {
            "kind": "manager_node",
            "node_uid": node.uid,
            "node_snapshot_token": node.snapshot_token,
            "input_name": "data",
            "source_spec": source_spec.model_dump(mode="json"),
        }

        controller = manager._workspace_controller
        assert controller._tool_data_reference_matches_current_data(
            reference,
            data.isel(x=slice(1, None)),
            owner_node=owner_node,
        )
        assert not controller._tool_data_reference_matches_current_data(
            reference,
            data,
            owner_node=owner_node,
        )

        with owner_tool._save_tool_data_reference_context(manager._tool_graph.nodes):
            saved = owner_tool.to_dataset()
        refs = owner_tool._saved_tool_data_references(saved)
        assert (
            refs[_persistence_constants.SAVED_TOOL_DATA_NAME]["kind"] == "manager_node"
        )
        restored = _AddedTimeChildTool.from_dataset(
            saved,
            _tool_data_reference_resolver=lambda ref: data,
            _routine_source=manager._extensions.execution.routine_source,
        )
        try:
            xr.testing.assert_identical(restored.tool_data, owner_tool.tool_data)
        finally:
            restored.close()


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("Saved figure", "Saved figure.*missing-source"),
        ("", "Could not read this saved tool"),
    ],
)
def test_serialize_workspace_node_rejects_invalid_pending_tool(name, error) -> None:
    manager = types.SimpleNamespace(
        _tool_graph=types.SimpleNamespace(nodes={}),
        _workspace_state=types.SimpleNamespace(dirty_data=set()),
    )
    controller = types.SimpleNamespace(
        _tool_data_reference_matches_current_snapshot=lambda _reference: False
    )
    saver = workspace_saving._WorkspaceSaver(manager, controller)
    reference = {"data": {"kind": "manager_node", "node_uid": "missing-source"}}
    pending = types.SimpleNamespace(
        is_imagetool=False,
        pending_workspace_payload=("workspace.itws", "/tool"),
        pending_workspace_payload_attrs=(
            {_persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(reference)}
            if name
            else None
        ),
        display_text=name,
        parent_uid=None,
        uid="figure-uid",
        materialize_pending_workspace_payload=lambda: False,
    )
    with pytest.raises(ValueError, match=error):
        saver._serialize_workspace_node({}, pending, "0", include_children=False)


def test_serialize_workspace_node_skips_unsavable_tool() -> None:
    saver = workspace_saving._WorkspaceSaver(
        types.SimpleNamespace(), types.SimpleNamespace()
    )
    unsavable = types.SimpleNamespace(
        is_imagetool=False,
        pending_workspace_payload=None,
        tool_window=types.SimpleNamespace(can_save_and_load=lambda: False),
    )
    constructor: dict[str, xr.Dataset] = {}
    saver._serialize_workspace_node(constructor, unsavable, "0", include_children=False)
    assert constructor == {}


@pytest.mark.parametrize(
    ("attrs", "parent_uid", "nodes", "expected"),
    [
        (None, None, {}, ()),
        (
            {_persistence_constants.TOOL_DATA_REFERENCES_ATTR: b"\xff"},
            None,
            {},
            (),
        ),
        (
            {_persistence_constants.TOOL_DATA_REFERENCES_ATTR: "not-json"},
            None,
            {},
            (),
        ),
        (
            {_persistence_constants.TOOL_DATA_REFERENCES_ATTR: "[]"},
            None,
            {},
            (),
        ),
        (
            {
                _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                    {
                        "invalid": None,
                        "parent": {"kind": "parent_source"},
                        "external": {"kind": "external"},
                        "empty": {"kind": "manager_node", "node_uid": ""},
                        "available": {
                            "kind": "manager_node",
                            "node_uid": "available-source",
                        },
                    }
                ).encode()
            },
            "missing-parent",
            {"available-source": object()},
            ("missing-parent",),
        ),
        (
            {
                _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                    {"parent": {"kind": "parent_source"}}
                )
            },
            "available-parent",
            {"available-parent": object()},
            (),
        ),
    ],
)
def test_pending_workspace_unavailable_reference_uids(
    attrs,
    parent_uid,
    nodes,
    expected,
) -> None:
    saver = workspace_saving._WorkspaceSaver.__new__(workspace_saving._WorkspaceSaver)
    saver._manager = types.SimpleNamespace(
        _tool_graph=types.SimpleNamespace(nodes=nodes)
    )
    saver._controller = types.SimpleNamespace(
        _tool_data_reference_matches_current_snapshot=lambda reference: (
            reference.get("node_uid") in nodes
        )
    )
    node = types.SimpleNamespace(
        pending_workspace_payload_attrs=attrs,
        parent_uid=parent_uid,
    )

    assert saver._pending_workspace_tool_reference_status(node)[1] == expected


@pytest.fixture
def workspace_gc_manager(qapp) -> Iterator[QtCore.QObject]:
    manager = QtCore.QObject()
    try:
        yield manager
    finally:
        # Receiver callbacks retain the controller and its manager. Delete the
        # receivers while this fixture still keeps their parent alive.
        QtWidgets.QApplication.sendPostedEvents(
            None, int(QtCore.QEvent.Type.DeferredDelete.value)
        )
        manager.deleteLater()
        QtWidgets.QApplication.sendPostedEvents(
            None, int(QtCore.QEvent.Type.DeferredDelete.value)
        )


def test_workspace_gc_controller_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    workspace_gc_manager: QtCore.QObject,
) -> None:
    controller = workspace_controller._WorkspaceController.__new__(
        workspace_controller._WorkspaceController
    )
    manager = workspace_gc_manager
    manager._workspace_state = types.SimpleNamespace(
        save_in_progress=False, document_id="document", path=None
    )
    controller._manager = manager
    controller._workspace_gc_requested = False
    controller._workspace_gc_worker = None
    controller._workspace_gc_receiver = None
    controller._workspace_save_after_gc = None
    controller._workspace_store = None
    controller._start_workspace_gc()

    controller._workspace_gc_requested = True
    controller._start_workspace_gc()
    assert not controller._workspace_gc_requested

    path = tmp_path / "workspace.itws"
    store = types.SimpleNamespace(closed=False, path=path)
    controller._workspace_store = store
    controller._current_workspace_document_path = types.MethodType(
        lambda _self: path, controller
    )
    controller.saving = types.SimpleNamespace(
        _workspace_reader_closers=lambda _path: ()
    )
    controller._workspace_gc_requested = True
    monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", lambda: None)
    controller._start_workspace_gc()
    assert controller._workspace_gc_worker is None

    class _Pool:
        def __init__(self) -> None:
            self.workers = []

        def start(self, worker) -> None:
            self.workers.append(worker)

    pool = _Pool()
    scheduled: list[tuple[int, typing.Callable[[], None]]] = []
    monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", lambda: pool)
    monkeypatch.setattr(
        QtCore.QTimer,
        "singleShot",
        lambda delay, callback: scheduled.append((delay, callback)),
    )
    controller._start_workspace_gc()
    pool.workers[-1].signals.finished.emit(False, "cleanup failed")
    assert not controller._workspace_gc_requested
    assert controller._workspace_gc_worker is None
    # A completed worker cannot schedule more cleanup or use its retired receiver.
    pool.workers[-1].signals.finished.emit(True, None)
    assert not controller._workspace_gc_requested
    assert scheduled == []

    controller._workspace_gc_requested = True
    controller._start_workspace_gc()
    pool.workers[-1].signals.finished.emit(True, None)
    assert controller._workspace_gc_requested
    assert scheduled[-1] == (0, controller._start_workspace_gc)

    class _FailingPool:
        @staticmethod
        def start(_worker) -> None:
            raise RuntimeError("cannot start")

    controller._workspace_gc_worker = None
    controller._workspace_gc_receiver = None
    controller._workspace_gc_requested = True
    monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", _FailingPool)
    controller._start_workspace_gc()
    assert controller._workspace_gc_requested
    assert controller._workspace_gc_worker is None


@pytest.mark.parametrize("outcome", ["more", "error", "stale"])
def test_workspace_gc_completion_resumes_or_rejects_pending_save(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    outcome,
    workspace_gc_manager: QtCore.QObject,
) -> None:
    path = tmp_path / "workspace.itws"
    manager = workspace_gc_manager
    state = types.SimpleNamespace(
        save_in_progress=False,
        save_as_only=False,
        document_id="document",
        path=path,
    )
    manager._workspace_state = state
    manager._status_bar = types.SimpleNamespace(showMessage=lambda *_args: None)
    action_states: list[bool] = []
    manager._update_actions = lambda: action_states.append(state.save_in_progress)
    controller = workspace_controller._WorkspaceController(manager)
    controller._workspace_store = types.SimpleNamespace(closed=False, path=path)
    controller._workspace_gc_requested = True
    monkeypatch.setattr(
        controller.saving, "_workspace_reader_closers", lambda _path: ()
    )
    workers: list[workspace_saving._WorkspaceGcWorker] = []
    pool = types.SimpleNamespace(start=workers.append)
    scheduled: list[typing.Callable[[], None]] = []
    monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", lambda: pool)
    monkeypatch.setattr(
        QtCore.QTimer,
        "singleShot",
        lambda _delay, callback: scheduled.append(callback),
    )

    controller._start_workspace_gc()
    finished: list[bool] = []
    on_finished = finished.append
    assert controller.save(native=False, on_finished=on_finished, restore_focus=False)
    assert state.save_in_progress
    assert controller._workspace_save_after_gc is not None

    resumed: list[dict[str, typing.Any]] = []
    monkeypatch.setattr(controller, "save", lambda **kwargs: resumed.append(kwargs))
    if outcome == "stale":
        state.document_id = "replacement-document"
    error = "cleanup failed" if outcome == "error" else None
    workers[0].signals.finished.emit(True, error)

    assert controller._workspace_gc_worker is None
    assert controller._workspace_gc_receiver is None
    assert controller._workspace_save_after_gc is None
    assert not state.save_in_progress
    assert action_states == [True, False]
    assert scheduled == []
    assert controller._workspace_gc_requested == (outcome == "more")
    if outcome == "stale":
        assert resumed == []
        assert finished == [False]
    else:
        assert resumed == [
            {
                "native": False,
                "on_finished": on_finished,
                "restore_focus": False,
            }
        ]
        assert finished == []


def test_manager_async_save_request_error_paths(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    critical_calls: list[tuple[typing.Any, ...]] = []

    def _critical(*args, **kwargs) -> int:
        critical_calls.append(args)
        return int(QtWidgets.QDialog.DialogCode.Accepted)

    monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", _critical)
    with manager_context() as manager:
        manager._show_workspace_save_worker_error(
            workspace_saving._WorkspaceSaveError("Traceback text")
        )
        assert critical_calls[-1][2] == (
            "An error occurred while saving the workspace file."
        )

        missing_error = workspace_saving._WorkspaceSaveError(
            traceback_text="Missing source traceback",
            missing_source_path=str(tmp_path / "deleted-source.itws"),
        )
        manager._show_workspace_save_worker_error(missing_error)
        assert len(critical_calls) == 2

        manager._show_workspace_save_worker_error(
            workspace_saving._WorkspaceSaveError(
                traceback_text="Conflict traceback",
                publication_conflict_path=str(tmp_path / "changed.itws"),
            )
        )
        manager._show_workspace_save_worker_error(
            workspace_saving._WorkspaceSaveError(
                traceback_text="Access traceback",
                access_denied_path=str(tmp_path / "denied.itws"),
            )
        )
        assert len(critical_calls) == 4

        manager._workspace_state.path = tmp_path / "workspace.itws"
        manager._workspace_state.save_in_progress = True
        assert not manager._workspace_controller.save()

        manager._workspace_state.save_in_progress = False
        operation_errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: operation_errors.append((title, text)),
        )
        monkeypatch.setattr(
            manager._workspace_controller.saving,
            "_workspace_save_snapshot",
            lambda _path: (_ for _ in ()).throw(RuntimeError("snapshot failed")),
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_restore_focus_after_workspace_save",
            lambda _origin: None,
        )
        callback_results: list[bool] = []
        assert not manager._workspace_controller.save(
            on_finished=callback_results.append
        )
        assert callback_results == [False]
        assert operation_errors == [
            (
                "Error while saving workspace",
                "An error occurred while saving the workspace file.",
            )
        ]

        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: None,
        )
        assert not manager._workspace_controller.save_as()


def test_manager_save_action_runs_workspace_save_in_background(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        operation_errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: operation_errors.append((title, text)),
        )
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=("x", "y"))
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        select_tools(manager, [0])
        manager._update_actions()
        assert manager.offload_action.isEnabled()
        fname = _bind_dirty_workspace_for_save_test(manager, tmp_path)
        assert manager.workspace_path == str(fname.resolve())
        monkeypatch.setattr(
            manager._workspace_controller.saving,
            "_workspace_save_snapshot",
            lambda _path: _workspace_save_test_snapshot(manager),
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "save_as",
            lambda **_kwargs: pytest.fail("Save action unexpectedly used Save As"),
        )

        manager.save_action.trigger()

        assert len(pool.workers) == 1
        assert manager._workspace_state.save_in_progress
        assert not manager.save_action.isEnabled()
        assert not manager.save_as_action.isEnabled()
        assert not manager.compact_workspace_action.isEnabled()
        assert not manager.import_workspace_action.isEnabled()
        assert manager.is_workspace_modified
        manager._update_actions()
        assert not manager.offload_action.isEnabled()
        manager.tree_view.deselect_all()
        manager._update_actions()
        assert not manager.offload_action.isEnabled()

        pool.workers[0].finish()
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        assert manager.save_action.isEnabled()
        assert manager.save_as_action.isEnabled()
        assert manager.compact_workspace_action.isEnabled()
        assert manager.import_workspace_action.isEnabled()
        assert not manager.offload_action.isEnabled()
        assert not manager.is_workspace_modified
        assert not operation_errors
        manager._workspace_state.path = None


def test_manager_background_workspace_save_keeps_new_changes_and_queues_followup(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        operation_errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: operation_errors.append((title, text)),
        )
        _fname = _bind_dirty_workspace_for_save_test(manager, tmp_path)
        monkeypatch.setattr(
            manager._workspace_controller.saving,
            "_workspace_save_snapshot",
            lambda _path: _workspace_save_test_snapshot(manager),
        )

        assert manager._workspace_controller.save()
        manager._workspace_controller._mark_workspace_options_dirty()
        assert not manager._workspace_controller.save()

        assert len(pool.workers) == 1
        pool.workers[0].finish()
        qtbot.wait_until(lambda: len(pool.workers) == 2)
        assert manager._workspace_state.save_in_progress
        assert manager.is_workspace_modified

        pool.workers[1].finish()
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)
        assert not manager.is_workspace_modified
        assert not operation_errors
        manager._workspace_state.path = None


@pytest.mark.parametrize("changed_data", [False, True])
def test_manager_second_save_keeps_gui_responsive_while_file_access_is_blocked(
    qtbot, monkeypatch, tmp_path, manager_context, changed_data
) -> None:
    import threading
    import traceback

    path = tmp_path / "cloud-workspace.itws"
    data = xr.DataArray(
        np.arange(30.0).reshape(5, 6),
        dims=("x", "y"),
        coords={"x": np.arange(5.0), "y": np.arange(6.0)},
    )
    with manager_context() as manager:
        controller = manager._workspace_controller
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: str(path)
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        _wait_for_workspace_cleanup(qtbot, controller)
        store = controller._workspace_store
        assert store is not None
        store._release_handle()

        gui_thread = threading.get_ident()
        gui_file_access: list[str] = []
        worker_waiting = threading.Event()
        release_file = threading.Event()
        expired_wait: list[None] = []
        wait_for_access = workspace_store._wait_for_hdf5_access

        def _wait_for_access(operation, **kwargs):
            def _open():
                if threading.get_ident() == gui_thread:
                    # Record this instead of blocking the test's GUI thread.
                    gui_file_access.append("".join(traceback.format_stack(limit=12)))
                elif not release_file.is_set():
                    worker_waiting.set()
                    if not release_file.wait(5):
                        expired_wait.append(None)
                        release_file.set()
                return operation()

            return wait_for_access(_open, **kwargs)

        monkeypatch.setattr(workspace_store, "_wait_for_hdf5_access", _wait_for_access)
        errors = []
        monkeypatch.setattr(manager, "_show_workspace_save_worker_error", errors.append)
        monkeypatch.setattr(
            manager, "_show_operation_error", lambda *args: errors.append(args)
        )
        if changed_data:
            root.slicer_area.replace_source_data(
                data + 10, auto_compute=False, emit_edited=True
            )
        results: list[bool] = []
        heartbeat: list[bool] = []
        try:
            assert controller.save(native=False, on_finished=results.append)
            qtbot.wait_until(worker_waiting.is_set)
            QtCore.QTimer.singleShot(
                0, lambda: heartbeat.append(not release_file.is_set())
            )
            qtbot.wait_until(lambda: bool(heartbeat))
            assert heartbeat == [True]
            assert manager._workspace_state.save_in_progress
            assert results == []

            root.slicer_area.replace_source_data(
                data + 20, auto_compute=False, emit_edited=True
            )
            assert not controller.save(native=False)
            assert manager.is_workspace_modified
        finally:
            release_file.set()
            qtbot.wait_until(
                lambda: (
                    not manager._workspace_state.save_in_progress
                    and controller._background_save_worker is None
                ),
                timeout=10000,
            )

        qtbot.wait_until(
            lambda: (
                not manager.is_workspace_modified
                and controller._workspace_gc_worker is None
                and not controller._workspace_gc_requested
            ),
            timeout=10000,
        )
        assert results == [True]
        assert errors == []
        assert expired_wait == []
        assert not gui_file_access, "\n".join(gui_file_access)
        with workspace_arrays.open_workspace_dataset(
            path, _current_workspace_payload_path(path), chunks=None
        ) as saved:
            np.testing.assert_array_equal(
                saved[_persistence_constants.ITOOL_DATA_NAME].values, data.values + 20
            )


@pytest.mark.parametrize("pending", [False, True])
def test_manager_saved_figure_comparison_keeps_gui_responsive(
    qtbot, monkeypatch, tmp_path, manager_context, pending
) -> None:
    import threading
    import traceback

    path = tmp_path / "cloud-figure.itws"
    data = xr.DataArray(
        np.arange(30.0).reshape(5, 6),
        dims=("x", "y"),
        coords={"x": np.arange(5.0), "y": np.arange(6.0)},
        name="cut",
    )
    captured = data.copy(deep=True)
    captured.values[0, 0] = -1.0
    with manager_context() as manager:
        controller = manager._workspace_controller
        source_index = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        source = manager._node_for_target(source_index)
        figure = FigureComposerTool.from_sources(
            {"cut": captured},
            sources=(
                FigureSourceState(
                    name="cut",
                    node_uid=source.uid,
                    node_snapshot_token=source.snapshot_token,
                ),
            ),
            operations=(),
            primary_source="cut",
        )
        figure_uid = manager.add_figuretool(figure, show=False)
        source._advance_snapshot_token()
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: str(path)
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        _wait_for_workspace_cleanup(qtbot, controller)
        if pending:
            assert controller.loading._load_workspace_file(
                path,
                replace=True,
                associate=True,
                mark_dirty=False,
                select=False,
            )
            assert (
                manager._child_node(figure_uid).pending_workspace_tool_payload
                is not None
            )
        figure_path = f"figures/{figure_uid}"
        saved = workspace_arrays._read_workspace_dataset_group_h5py(
            path,
            _current_workspace_payload_path(path, figure_path),
            preferred_data_name=_persistence_constants.SAVED_TOOL_DATA_NAME,
        )
        assert saved is not None
        assert not FigureComposerTool._saved_tool_data_references(saved)
        np.testing.assert_array_equal(
            saved[_persistence_constants.SAVED_TOOL_DATA_NAME].values, captured.values
        )
        saved.close()
        store = controller._workspace_store
        assert store is not None
        store._release_handle()

        gui_thread = threading.get_ident()
        gui_file_access: list[str] = []
        comparison_threads: list[int] = []
        repair_type = workspace_saving.figure_repair._WorkspaceFigureRepair
        repair_saved = repair_type._repair_saved_workspace_figure_dataset

        def _repair_saved(self, *args, **kwargs):
            comparison_threads.append(threading.get_ident())
            return repair_saved(self, *args, **kwargs)

        monkeypatch.setattr(
            repair_type, "_repair_saved_workspace_figure_dataset", _repair_saved
        )
        worker_waiting = threading.Event()
        release_file = threading.Event()
        expired_wait: list[None] = []
        wait_for_access = workspace_store._wait_for_hdf5_access

        def _wait_for_access(operation, **kwargs):
            def _open():
                if threading.get_ident() == gui_thread:
                    gui_file_access.append("".join(traceback.format_stack(limit=12)))
                elif not release_file.is_set():
                    worker_waiting.set()
                    if not release_file.wait(5):
                        expired_wait.append(None)
                        release_file.set()
                return operation()

            return wait_for_access(_open, **kwargs)

        monkeypatch.setattr(workspace_store, "_wait_for_hdf5_access", _wait_for_access)
        results: list[bool] = []
        heartbeat: list[bool] = []
        try:
            assert controller.save(native=False, on_finished=results.append)
            assert not gui_file_access, "\n".join(gui_file_access)
            qtbot.wait_until(worker_waiting.is_set)
            QtCore.QTimer.singleShot(
                0, lambda: heartbeat.append(not release_file.is_set())
            )
            qtbot.wait_until(lambda: bool(heartbeat))
            assert heartbeat == [True]
            assert manager._workspace_state.save_in_progress
            assert results == []
        finally:
            release_file.set()
            qtbot.wait_until(lambda: bool(results), timeout=10000)

        qtbot.wait_until(
            lambda: (
                controller._workspace_gc_worker is None
                and not controller._workspace_gc_requested
            ),
            timeout=10000,
        )
        assert results == [True]
        assert expired_wait == []
        assert not gui_file_access, "\n".join(gui_file_access)
        assert comparison_threads
        assert gui_thread not in comparison_threads
        saved = workspace_arrays._read_workspace_dataset_group_h5py(
            path,
            _current_workspace_payload_path(path, figure_path),
            preferred_data_name=_persistence_constants.SAVED_TOOL_DATA_NAME,
        )
        assert saved is not None
        assert not FigureComposerTool._saved_tool_data_references(saved)
        np.testing.assert_array_equal(
            saved[_persistence_constants.SAVED_TOOL_DATA_NAME].values, captured.values
        )
        saved.close()


@pytest.mark.parametrize("reused_source", [False, True])
def test_manager_async_figure_repair_deduplicates_equal_saved_data(
    qtbot, monkeypatch, tmp_path, manager_context, reused_source
) -> None:
    import threading

    path = tmp_path / "async-figure-repair.itws"
    data = xr.DataArray(
        np.random.default_rng(0).random((128, 128)),
        dims=("x", "y"),
        coords={"x": np.arange(128.0), "y": np.arange(128.0)},
        attrs={"units": "counts"},
        name="cut",
    )
    data.values[0, 0] = np.nan
    with manager_context() as manager:
        controller = manager._workspace_controller
        source_index = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        source = manager._node_for_target(source_index)
        figure_uid = manager.create_figure_from_targets((source_index,), show=False)
        assert figure_uid is not None
        source._advance_snapshot_token()
        figure_path = f"figures/{figure_uid}"
        original_size = None
        if reused_source:
            # Reproduce an older workspace with duplicate embedded Figure data.
            with monkeypatch.context() as context:
                context.setattr(
                    controller.saving,
                    "_repair_workspace_figure_dataset",
                    lambda _node, _ds: (
                        workspace_saving.figure_repair._WorkspaceFigureRepairResult()
                    ),
                )
                controller.saving._save_workspace_document(path)
            saved = workspace_arrays._read_workspace_dataset_group_h5py(
                path,
                _current_workspace_payload_path(path, figure_path),
                preferred_data_name=_persistence_constants.SAVED_TOOL_DATA_NAME,
            )
            assert saved is not None
            assert saved[_persistence_constants.SAVED_TOOL_DATA_NAME].size == data.size
            assert not FigureComposerTool._saved_tool_data_references(saved)
            saved.close()
            original_size = path.stat().st_size
            assert controller.loading._load_workspace_file(
                path,
                replace=True,
                associate=True,
                mark_dirty=False,
                select=False,
            )
            source = manager._node_for_target(source_index)
            # A layout edit must not bypass the pending data repair.
            manager._mark_workspace_layout_dirty()
            assert manager._workspace_state.display_only

        comparison_threads: list[int] = []
        compare = workspace_saving._WorkspaceSaver._workspace_figure_arrays_identical

        def _compare(*args, **kwargs):
            comparison_threads.append(threading.get_ident())
            return compare(*args, **kwargs)

        monkeypatch.setattr(
            workspace_saving._WorkspaceSaver,
            "_workspace_figure_arrays_identical",
            staticmethod(_compare),
        )
        if reused_source:
            assert _request_workspace_save_and_wait(qtbot, manager, native=False)
        else:
            monkeypatch.setattr(
                controller, "_workspace_save_dialog", lambda **_kwargs: str(path)
            )
            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        _wait_for_workspace_cleanup(qtbot, controller)
        assert comparison_threads
        assert threading.get_ident() not in comparison_threads
        if original_size is not None:
            assert path.stat().st_size < original_size

        saved = workspace_arrays._read_workspace_dataset_group_h5py(
            path,
            _current_workspace_payload_path(path, figure_path),
            preferred_data_name=_persistence_constants.SAVED_TOOL_DATA_NAME,
        )
        assert saved is not None
        references = FigureComposerTool._saved_tool_data_references(saved)
        assert saved[_persistence_constants.SAVED_TOOL_DATA_NAME].size == 0
        reference = references[_persistence_constants.SAVED_TOOL_DATA_NAME]
        assert reference["node_uid"] == source.uid
        assert reference["node_snapshot_token"] == source.snapshot_token
        saved.close()
        with workspace_arrays.open_workspace_dataset(
            path, _current_workspace_payload_path(path), chunks=None
        ) as saved_source:
            np.testing.assert_array_equal(
                saved_source[_persistence_constants.ITOOL_DATA_NAME].values, data.values
            )


def test_manager_save_waits_for_cleanup_without_blocking_gui(
    qtbot, monkeypatch, tmp_path, manager_context
) -> None:
    import threading

    path = tmp_path / "cleanup-in-progress.itws"
    data = xr.DataArray(np.arange(30.0).reshape(5, 6), dims=("x", "y"))
    with manager_context() as manager:
        controller = manager._workspace_controller
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: str(path)
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        _wait_for_workspace_cleanup(qtbot, controller)
        store = controller._workspace_store
        assert store is not None
        cleanup_waiting = threading.Event()
        release_cleanup = threading.Event()
        expired_wait: list[None] = []
        collect_garbage = store.collect_garbage

        def _collect_garbage(**kwargs):
            cleanup_waiting.set()
            if not release_cleanup.wait(5):
                expired_wait.append(None)
                release_cleanup.set()
            return collect_garbage(**kwargs)

        monkeypatch.setattr(store, "collect_garbage", _collect_garbage)
        snapshots: list[None] = []
        save_snapshot = controller.saving._workspace_save_snapshot

        def _save_snapshot(*args, **kwargs):
            snapshots.append(None)
            return save_snapshot(*args, **kwargs)

        monkeypatch.setattr(
            controller.saving, "_workspace_save_snapshot", _save_snapshot
        )
        root.slicer_area.replace_source_data(
            data + 10, auto_compute=False, emit_edited=True
        )
        results: list[bool] = []
        heartbeat: list[bool] = []
        controller._schedule_workspace_gc()
        try:
            qtbot.wait_until(cleanup_waiting.is_set)
            assert controller.save(native=False, on_finished=results.append)
            assert snapshots == []
            assert manager._workspace_state.save_in_progress
            QtCore.QTimer.singleShot(
                0, lambda: heartbeat.append(not release_cleanup.is_set())
            )
            qtbot.wait_until(lambda: bool(heartbeat))
            assert heartbeat == [True]
            root.slicer_area.replace_source_data(
                data + 20, auto_compute=False, emit_edited=True
            )
            assert results == []
        finally:
            release_cleanup.set()
            qtbot.wait_until(lambda: bool(results), timeout=10000)

        qtbot.wait_until(
            lambda: (
                controller._workspace_gc_worker is None
                and not controller._workspace_gc_requested
            ),
            timeout=10000,
        )
        assert results == [True]
        assert snapshots == [None]
        assert expired_wait == []
        assert not manager.is_workspace_modified
        with workspace_arrays.open_workspace_dataset(
            path, _current_workspace_payload_path(path), chunks=None
        ) as saved:
            np.testing.assert_array_equal(
                saved[_persistence_constants.ITOOL_DATA_NAME].values, data.values + 20
            )


def test_manager_background_workspace_save_keeps_duplicate_layout_change_dirty(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        _fname = _bind_dirty_workspace_for_save_test(manager, tmp_path)
        monkeypatch.setattr(
            manager._workspace_controller.saving,
            "_workspace_save_snapshot",
            lambda _path: _workspace_save_test_snapshot(manager),
        )

        assert manager._workspace_controller.save()
        assert len(pool.workers) == 1
        snapshot_generation = pool.workers[0]._snapshot.generation
        assert manager._workspace_state.mark_layout_dirty()
        assert manager._workspace_state.dirty_generation > snapshot_generation

        pool.workers[0].finish()
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        assert manager.is_workspace_modified
        assert manager._workspace_state.layout_modified
        manager._workspace_state.path = None


def test_manager_background_full_save_preserves_post_snapshot_data_edit(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        operation_errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: operation_errors.append((title, text)),
        )
        data = xr.DataArray(
            np.arange(25.0).reshape((5, 5)),
            dims=("x", "y"),
            coords={"x": np.arange(5.0), "y": np.arange(5.0)},
            name="source",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        fname = tmp_path / "post-snapshot-edit.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller.loading._rebind_workspace_backed_imagetools(
            fname, targets=[0], chunks={}
        )
        slicer_area = root.slicer_area
        assert slicer_area.data_chunked
        manager._workspace_controller._mark_workspace_clean()

        manager._workspace_controller._mark_node_data_dirty(uid)
        assert manager._workspace_controller.save()
        assert len(pool.workers) == 1
        assert manager._workspace_state.save_in_progress
        snapshot_generation = pool.workers[0]._snapshot.generation

        replacement = xr.DataArray(
            np.full((5, 5), 42.0),
            dims=("x", "y"),
            coords={"x": np.arange(5.0), "y": np.arange(5.0)},
            name="source",
        )
        slicer_area.replace_source_data(
            replacement,
            auto_compute=False,
            emit_edited=True,
        )
        assert any(
            event.uid == uid and event.data and event.generation > snapshot_generation
            for event in manager._workspace_state.dirty_events
        )

        pool.workers[0].finish()
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        np.testing.assert_array_equal(slicer_area._data.values, replacement.values)
        assert not slicer_area.data_chunked
        assert manager.is_workspace_modified
        assert uid in manager._workspace_state.dirty_data
        assert not operation_errors
        manager._workspace_state.path = None


def test_manager_background_save_as_preserves_post_snapshot_data_edit(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25.0).reshape((5, 5)),
            dims=("x", "y"),
            name="source",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        source_path = tmp_path / "source.itws"
        target_path = tmp_path / "target.itws"
        manager._workspace_controller.saving._save_workspace_document(source_path)
        adopt_workspace_path(manager, source_path)
        manager._workspace_controller.loading._rebind_workspace_backed_imagetools(
            source_path, chunks={}
        )
        manager._workspace_controller._mark_workspace_clean()
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: target_path,
        )

        assert manager._workspace_controller.save_as(native=False)
        assert len(pool.workers) == 1
        worker = pool.workers[0]
        snapshot_generation = worker._snapshot.generation

        replacement = xr.full_like(data, 42.0)
        root.slicer_area.replace_source_data(
            replacement,
            auto_compute=False,
            emit_edited=True,
        )
        assert any(
            event.uid is not None and event.generation > snapshot_generation
            for event in manager._workspace_state.dirty_events
        )

        with workspace_store.WorkspaceStore(worker._fname, create=True) as store:
            workspace_storage._write_workspace_generation(
                store,
                worker._snapshot.generation_plan,
                compression_mode=worker._snapshot.compression_mode,
            )
        worker.finish()
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        assert manager.workspace_path == str(target_path.resolve())
        np.testing.assert_array_equal(root.slicer_area._data.values, replacement.values)
        assert manager.is_workspace_modified


def test_manager_background_save_as_preserves_post_snapshot_non_node_changes(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25.0).reshape((5, 5)),
            dims=("x", "y"),
            name="source",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        source_path = tmp_path / "source.itws"
        target_path = tmp_path / "target.itws"
        manager._workspace_controller.saving._save_workspace_document(source_path)
        adopt_workspace_path(manager, source_path)
        manager._workspace_controller._mark_workspace_clean()
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: target_path,
        )

        assert manager._workspace_controller.save_as(native=False)
        assert len(pool.workers) == 1
        worker = pool.workers[0]
        snapshot_generation = worker._snapshot.generation

        assert manager._workspace_state.mark_layout_dirty()
        assert manager._workspace_state.mark_options_dirty()
        assert manager._workspace_state.mark_context_dirty()
        post_save_events = [
            event
            for event in manager._workspace_state.dirty_events
            if event.generation > snapshot_generation
        ]
        assert any(event.layout for event in post_save_events)
        assert any(event.options for event in post_save_events)
        assert any(event.context for event in post_save_events)

        with workspace_store.WorkspaceStore(worker._fname, create=True) as store:
            workspace_storage._write_workspace_generation(
                store,
                worker._snapshot.generation_plan,
                compression_mode=worker._snapshot.compression_mode,
            )
        worker.finish()
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        assert manager.workspace_path == str(target_path.resolve())
        assert manager.is_workspace_modified
        assert manager._workspace_state.layout_modified
        assert manager._workspace_state.options_modified
        assert manager._workspace_state.context_modified


def test_manager_background_save_as_preserves_change_from_final_event_drain(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = itool(
            xr.DataArray(np.arange(9.0).reshape((3, 3)), dims=("x", "y")),
            manager=False,
            execute=False,
        )
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        source_path = tmp_path / "source.itws"
        target_path = tmp_path / "target.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(source_path)
        adopt_workspace_path(manager, source_path)
        controller._mark_workspace_clean()
        monkeypatch.setattr(
            controller,
            "_workspace_save_dialog",
            lambda **_kwargs: target_path,
        )

        assert controller.save_as(native=False)
        worker = pool.workers[0]
        original_drain = controller._drain_workspace_deferred_events
        drain_count = 0

        def _drain_and_edit_on_final_call() -> None:
            nonlocal drain_count
            original_drain()
            drain_count += 1
            if drain_count == 2:
                assert manager._workspace_state.mark_layout_dirty()

        monkeypatch.setattr(
            controller,
            "_drain_workspace_deferred_events",
            _drain_and_edit_on_final_call,
        )
        with workspace_store.WorkspaceStore(worker._fname, create=True) as store:
            workspace_storage._write_workspace_generation(
                store,
                worker._snapshot.generation_plan,
                compression_mode=worker._snapshot.compression_mode,
            )
        worker.finish()
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        assert drain_count == 2
        assert manager.workspace_path == str(target_path.resolve())
        assert manager.is_workspace_modified
        assert manager._workspace_state.layout_modified


def test_manager_background_save_as_repoints_post_snapshot_pending_edit(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        imported_data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=("x", "y"),
            name="imported",
        )
        imported_tool = itool(imported_data, manager=False, execute=False)
        assert isinstance(imported_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(imported_tool, show=False)
        imported_tool.hide()

        source = tmp_path / "import-source.itws"
        target = tmp_path / "import-target.itws"
        manager._workspace_controller.saving._save_workspace_document(source)
        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        base_data = xr.DataArray(np.arange(4.0).reshape((2, 2)), dims=("x", "y"))
        base_tool = itool(base_data, manager=False, execute=False)
        assert isinstance(base_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(base_tool, show=False)
        base = tmp_path / "base.itws"
        manager._workspace_controller.saving._save_workspace_document(base)
        adopt_workspace_path(manager, base)
        manager._workspace_controller._mark_workspace_clean()

        assert manager._workspace_controller.loading._load_workspace_file(
            source,
            replace=False,
            associate=False,
            mark_dirty=True,
            select=False,
        )
        wrapper = next(
            node
            for node in manager._tool_graph.root_wrappers.values()
            if node.pending_workspace_memory_payload is not None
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

        assert manager._workspace_controller.save_as(native=False)
        assert len(pool.workers) == 1
        worker = pool.workers[0]
        snapshot_generation = worker._snapshot.generation

        pending_attrs = wrapper.pending_workspace_payload_attrs
        assert pending_attrs is not None
        pending_attrs["post_snapshot_marker"] = True
        wrapper.update_pending_workspace_payload_attrs(pending_attrs)
        assert manager._workspace_controller._mark_node_state_dirty(wrapper.uid)
        assert any(
            event.uid == wrapper.uid and event.generation > snapshot_generation
            for event in manager._workspace_state.dirty_events
        )

        with workspace_store.WorkspaceStore(worker._fname, create=True) as target_store:
            workspace_storage._write_workspace_generation(
                target_store,
                worker._snapshot.generation_plan,
                compression_mode=worker._snapshot.compression_mode,
            )
        worker.finish()
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        assert wrapper.pending_workspace_memory_payload == (
            target.resolve(),
            _current_workspace_payload_path(target, node_path).lstrip("/"),
        )
        updated_attrs = wrapper.pending_workspace_payload_attrs
        assert updated_attrs is not None
        assert updated_attrs["post_snapshot_marker"] is True
        assert manager.is_workspace_modified

        source.unlink()
        manager.show_imagetool(wrapper.index)
        qtbot.wait_until(lambda: manager.get_imagetool(wrapper.index).isVisible())
        np.testing.assert_array_equal(
            manager.get_imagetool(wrapper.index).slicer_area._data.values,
            imported_data.values,
        )


def test_manager_background_workspace_save_failure_restores_state(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        operation_errors: list[tuple[str, str]] = []
        trust_records: list[dict[str, typing.Any]] = []
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: operation_errors.append((title, text)),
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_record_saved_workspace_code_trust",
            lambda manifest, **_kwargs: trust_records.append(manifest),
        )
        _fname = _bind_dirty_workspace_for_save_test(manager, tmp_path)
        errors: list[workspace_saving._WorkspaceSaveError] = []
        monkeypatch.setattr(
            manager._workspace_controller.saving,
            "_workspace_save_snapshot",
            lambda _path: _workspace_save_test_snapshot(manager),
        )

        monkeypatch.setattr(manager, "_show_workspace_save_worker_error", errors.append)

        assert manager._workspace_controller.save()
        assert manager._workspace_state.save_in_progress

        pool.workers[0].finish(
            error=workspace_saving._WorkspaceSaveError("worker boom"),
        )
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        assert errors
        assert "worker boom" in errors[-1].traceback_text
        assert manager.save_action.isEnabled()
        assert manager.save_as_action.isEnabled()
        assert manager.compact_workspace_action.isEnabled()
        assert manager.import_workspace_action.isEnabled()
        assert manager.is_workspace_modified
        assert not operation_errors
        assert not trust_records
        manager._workspace_controller._mark_workspace_clean()
        manager._workspace_state.path = None


def test_manager_save_slot_requests_async_save(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        operation_errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: operation_errors.append((title, text)),
        )
        _fname = _bind_dirty_workspace_for_save_test(manager, tmp_path)
        monkeypatch.setattr(
            manager._workspace_controller.saving,
            "_workspace_save_snapshot",
            lambda _path: _workspace_save_test_snapshot(manager),
        )

        assert manager.save() is None
        assert len(pool.workers) == 1
        assert manager._workspace_state.save_in_progress
        assert manager.is_workspace_modified

        pool.workers[0].finish()
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        assert not manager._workspace_state.save_in_progress
        assert not manager.is_workspace_modified
        assert not operation_errors
        manager._workspace_state.path = None


def test_manager_close_ignored_while_workspace_save_in_progress(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._workspace_state.save_in_progress = True
        event = QtGui.QCloseEvent()
        try:
            manager.closeEvent(event)
            assert not event.isAccepted()
        finally:
            manager._workspace_state.save_in_progress = False


def test_open_multiple_files_workspace_locks_before_recovery(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    fname = tmp_path / "locked-dropped.itws"
    _write_transaction_test_workspace(fname)
    lock = workspace_storage._acquire_workspace_document_lock(fname)
    lock_calls: list[pathlib.Path] = []
    recovery_calls: list[pathlib.Path] = []
    try:
        monkeypatch.setattr(
            workspace_storage,
            "_recover_workspace_transactions",
            lambda path: (
                recovery_calls.append(pathlib.Path(path))
                or pytest.fail("Dropped workspace should lock before recovery")
            ),
        )
        monkeypatch.setattr(
            workspace_controller,
            "_show_workspace_file_lock_error",
            lambda _parent, locked_fname: lock_calls.append(pathlib.Path(locked_fname)),
        )
        monkeypatch.setattr(
            erlab.interactive.utils,
            "file_loaders",
            lambda *args, **kwargs: pytest.fail(
                "locked workspace should not fall through to loaders"
            ),
        )

        with manager_context() as manager:
            manager._data_ingress.open_multiple_files([fname], try_workspace=True)
    finally:
        lock.unlock()

    assert recovery_calls == []
    assert lock_calls == [fname]


def test_manager_workspace_generation_save_open_replaces_and_binds_path(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        child = itool(data + 1, manager=False, execute=False)
        assert isinstance(child, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(child, 0, show=False)

        fname = tmp_path / "bound.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        assert manager.workspace_path == str(fname.resolve())
        assert not manager.is_workspace_modified

        attrs, generation = workspace_arrays._read_workspace_header(fname)
        assert (
            attrs["imagetool_workspace_schema_version"]
            == _persistence_constants.WORKSPACE_SCHEMA_VERSION
        )
        assert generation is not None
        manifest = generation.manifest
        assert (
            manifest["schema_version"]
            == _persistence_constants.WORKSPACE_SCHEMA_VERSION
        )
        assert {node["uid"] for node in manifest["nodes"]} >= {
            manager._tool_graph.root_wrappers[0].uid,
            child_uid,
        }

        extra = itool(data + 2, manager=False, execute=False)
        assert isinstance(extra, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(extra, show=False)
        assert manager.ntools == 2

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        assert manager.workspace_path == str(fname.resolve())
        assert not manager.is_workspace_modified
        assert manager._tool_graph.root_wrappers[0]._childtool_indices == [child_uid]
        assert manager.get_imagetool(0).slicer_area._data.chunks is None
        assert _compute_first_value(manager.get_imagetool(0).slicer_area._data) == 0


def test_manager_opens_schema_5_immutable_generation_workspace(
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    fname = tmp_path / "schema-5.itws"
    data = xr.DataArray(
        np.arange(9).reshape(3, 3), dims=("x", "y"), coords={"x": np.arange(3)}
    )

    with manager_context() as manager:
        tool = itool(data, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(tool, show=False)
        _save_legacy_generation(manager, fname, version=5)

        extra = itool(data + 1, manager=False, execute=False)
        assert isinstance(extra, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(extra, show=False)

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager.ntools == 1
        xr.testing.assert_identical(manager._get_imagetool_data(0), data)


def test_manager_workspace_import_ignored_while_save_in_progress(
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._workspace_state.save_in_progress = True
        monkeypatch.setattr(
            QtWidgets,
            "QFileDialog",
            lambda *_args, **_kwargs: pytest.fail(
                "Import should not open a file dialog during workspace save"
            ),
        )

        assert not manager.import_workspace(native=False)

        manager._workspace_state.save_in_progress = False


def test_manager_workspace_load_ignored_while_save_in_progress(
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager._workspace_state.save_in_progress = True
        monkeypatch.setattr(
            QtWidgets,
            "QFileDialog",
            lambda *_args, **_kwargs: pytest.fail(
                "Open should not show a file dialog during workspace save"
            ),
        )

        assert not manager.load(native=False)

        manager._workspace_state.save_in_progress = False


def test_manager_workspace_save_as_preserves_live_in_memory_windows(
    qtbot,
    accept_dialog,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    dask_options = erlab.interactive.options.model.io.dask
    old_threshold = dask_options.compute_threshold
    object.__setattr__(dask_options, "compute_threshold", 0)
    try:
        with manager_context() as manager:
            qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
            data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            child = itool(data + 1.0, manager=False, execute=False)
            assert isinstance(child, erlab.interactive.imagetool.ImageTool)
            child_uid = manager.add_imagetool_child(child, 0, show=False)

            def _load_workspace_file_should_not_run(*args, **kwargs):
                raise AssertionError("Save As should not reload the saved workspace")

            monkeypatch.setattr(
                manager._workspace_controller.loading,
                "_load_workspace_file",
                _load_workspace_file_should_not_run,
            )

            new_fname = tmp_path / "new.itws"

            def _go_to_file(dialog: QtWidgets.QFileDialog):
                dialog.setDirectory(str(tmp_path))
                dialog.selectFile(str(new_fname))
                focused = dialog.focusWidget()
                if isinstance(focused, QtWidgets.QLineEdit):
                    focused.setText(new_fname.name)

            accept_dialog(lambda: manager.save_as(native=False), pre_call=_go_to_file)
            qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

            assert manager.workspace_path == str(new_fname.resolve())
            assert not manager.is_workspace_modified
            assert manager.get_imagetool(0) is root
            assert manager._child_node(child_uid).imagetool is child
            assert manager._tool_graph.root_wrappers[0]._childtool_indices == [
                child_uid
            ]
            assert root.slicer_area._data.chunks is None
            assert child.slicer_area._data.chunks is None
    finally:
        object.__setattr__(dask_options, "compute_threshold", old_threshold)


@pytest.mark.parametrize("copy_errno", [None, errno.EACCES, errno.EIO])
def test_manager_save_as_copies_or_falls_back_to_reused_groups(
    qtbot, monkeypatch, tmp_path, manager_context, copy_errno
) -> None:
    data = xr.DataArray(
        np.arange(24.0).reshape(2, 3, 4),
        dims=("x", "y", "z"),
        coords={"x": [1.0, 2.0], "y": [10.0, 20.0, 30.0], "z": np.arange(4.0)},
        name="source",
        attrs={"units": "counts"},
    )
    source = tmp_path / "source.itws"
    destination = tmp_path / "destination.itws"
    if copy_errno is not None:
        destination.write_bytes(b"existing destination")
    with manager_context() as manager:
        controller = manager._workspace_controller
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        controller.saving._save_workspace_document(source)
        adopt_workspace_path(manager, source)
        controller.loading._rebind_workspace_backed_imagetools(source, chunks={})
        controller._mark_workspace_clean()
        original_source = source.read_bytes()
        with h5py.File(source, "r") as h5_file:
            source_id = h5_file.attrs[_persistence_constants.WORKSPACE_ID_ATTR]

        copy_file = shutil.copyfile
        copy_group = workspace_storage._copy_workspace_group
        copies: list[tuple[pathlib.Path, pathlib.Path]] = []
        copied_groups: list[str] = []

        def _copy_file(src, dst):
            copies.append((pathlib.Path(src), pathlib.Path(dst)))
            if copy_errno is not None:
                pathlib.Path(dst).write_bytes(b"partial copy")
                raise OSError(copy_errno, "Injected workspace copy error", dst)
            return copy_file(src, dst)

        def _copy_group(*args, **kwargs):
            copied_groups.append(kwargs["source_path"])
            return copy_group(*args, **kwargs)

        monkeypatch.setattr(
            workspace_storage.workspace_file_copy,
            "_copy_native",
            lambda *_args, **_kwargs: False,
        )
        monkeypatch.setattr(
            workspace_storage.workspace_file_copy.shutil, "copyfile", _copy_file
        )
        monkeypatch.setattr(
            workspace_storage,
            "_copy_workspace_group",
            _copy_group,
        )
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: destination
        )
        errors = []
        monkeypatch.setattr(manager, "_show_workspace_save_worker_error", errors.append)

        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        assert not errors
        assert copies
        if copy_errno is None:
            assert len(copies) == 1
            assert not copied_groups
        else:
            assert copied_groups
        assert copies[0][0] == source
        assert copies[0][1].parent == destination.parent
        assert not copies[0][1].exists()
        assert source.read_bytes() == original_source
        assert manager.workspace_path == str(destination.resolve())
        with h5py.File(destination, "r") as h5_file:
            assert h5_file.attrs[_persistence_constants.WORKSPACE_ID_ATTR] != source_id
        rebound = root.slicer_area._data
        assert rebound.chunks is not None
        assert workspace_arrays.dataarray_source_paths(rebound) == (
            str(destination.resolve()),
        )
        source.unlink()
        xr.testing.assert_identical(rebound.compute(), data)


def test_manager_save_as_copy_programming_error_preserves_source_and_destination(
    qtbot, monkeypatch, tmp_path, manager_context
) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(4)},
        name="source",
    )
    source = tmp_path / "source.itws"
    destination = tmp_path / "destination.itws"
    destination.write_bytes(b"existing destination")
    with manager_context() as manager:
        controller = manager._workspace_controller
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        controller.saving._save_workspace_document(source)
        adopt_workspace_path(manager, source)
        controller.loading._rebind_workspace_backed_imagetools(source, chunks={})
        controller._mark_workspace_clean()
        original_source = source.read_bytes()
        copies: list[pathlib.Path] = []

        def _fail_copy(_src, dst):
            copies.append(pathlib.Path(dst))
            pathlib.Path(dst).write_bytes(b"partial copy")
            raise ValueError("Injected workspace copy failure")

        monkeypatch.setattr(
            workspace_storage.workspace_file_copy,
            "_copy_native",
            lambda *_args, **_kwargs: False,
        )
        monkeypatch.setattr(
            workspace_storage.workspace_file_copy.shutil, "copyfile", _fail_copy
        )
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: destination
        )
        errors = []
        monkeypatch.setattr(manager, "_show_workspace_save_worker_error", errors.append)

        assert not _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        assert len(copies) == 1
        assert not copies[0].exists()
        assert not list(tmp_path.glob(f".{destination.name}.tmp-*"))
        assert destination.read_bytes() == b"existing destination"
        assert source.read_bytes() == original_source
        assert manager.workspace_path == str(source.resolve())
        assert len(errors) == 1
        assert "Injected workspace copy failure" in errors[0].traceback_text
        xr.testing.assert_identical(root.slicer_area._data.compute(), data)


def test_manager_offload_to_workspace_save_as_rebinds_root_as_dask(
    qtbot,
    accept_dialog,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25.0).reshape((5, 5)), dims=["x", "y"], name="source"
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        select_tools(manager, [0])
        manager._update_actions()
        assert manager.offload_action.isEnabled()
        assert root.slicer_area._data.chunks is None

        fname = tmp_path / "offload.itws"

        def _go_to_file(dialog: QtWidgets.QFileDialog):
            dialog.setDirectory(str(tmp_path))
            dialog.selectFile(str(fname))
            focused = dialog.focusWidget()
            if isinstance(focused, QtWidgets.QLineEdit):
                focused.setText(fname.name)

        results: list[bool] = []
        accept_dialog(
            lambda: results.append(manager.offload_to_workspace([0], native=False)),
            pre_call=_go_to_file,
        )

        assert results == [True]
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)
        assert manager.workspace_path == str(fname.resolve())
        assert not manager.is_workspace_modified

        rebound = manager.get_imagetool(0).slicer_area._data
        assert rebound.chunks is not None
        assert workspace_arrays._normalized_file_path(
            rebound.encoding.get("source")
        ) == (str(fname.resolve()))
        assert _compute_first_value(rebound) == 0.0

        manager._update_actions()
        assert not manager.offload_action.isEnabled()


def test_manager_workspace_load_reopens_offloaded_data_as_dask(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "offload-reopen.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        assert manager.offload_to_workspace([0], native=False)
        assert root.slicer_area._data.chunks is not None
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        loaded = manager.get_imagetool(0).slicer_area._data
        assert loaded.chunks is not None
        assert workspace_arrays._normalized_file_path(
            loaded.encoding.get("source")
        ) == (str(fname.resolve()))
        assert _compute_first_value(loaded) == 0.0


def test_manager_offload_keeps_rebind_events_inside_one_transaction(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        fname = tmp_path / "offload-transaction.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        controller._mark_workspace_clean()

        original_rebind = controller.loading._rebind_workspace_backed_imagetools
        transaction_states: list[tuple[bool, int]] = []

        def _rebind(*args, **kwargs) -> None:
            transaction_states.append(
                (
                    manager._workspace_state.save_in_progress,
                    manager._workspace_state.loading_depth,
                )
            )
            original_rebind(*args, **kwargs)
            assert not controller._mark_node_data_dirty(uid)

        monkeypatch.setattr(
            controller.loading,
            "_rebind_workspace_backed_imagetools",
            _rebind,
        )

        assert manager.offload_to_workspace([0], native=False)

        assert transaction_states == [(True, 1)]
        assert root.slicer_area._data.chunks is not None
        assert not manager._workspace_state.save_in_progress
        assert not manager.is_workspace_modified


def test_manager_workspace_import_reopens_offloaded_data_as_dask(
    qtbot,
    accept_dialog,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    fname = tmp_path / "offload-import.itws"
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()
        assert manager.offload_to_workspace([0], native=False)
        assert root.slicer_area._data.chunks is not None

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        loaded: list[bool] = []
        accept_dialog(
            lambda: loaded.append(
                manager._workspace_controller.loading._load_workspace_file(
                    fname,
                    replace=False,
                    associate=False,
                    mark_dirty=True,
                    select=True,
                )
            )
        )

        assert loaded == [True]
        loaded_data = manager.get_imagetool(0).slicer_area._data
        assert loaded_data.chunks is not None
        assert workspace_arrays._normalized_file_path(
            loaded_data.encoding.get("source")
        ) == str(fname.resolve())
        assert _compute_first_value(loaded_data) == 0.0


def test_manager_workspace_save_rehomes_imported_dask_data(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = tmp_path / "source.itws"
    target = tmp_path / "target.itws"
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        imported_data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])
        imported = itool(imported_data, manager=False, execute=False)
        assert isinstance(imported, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(imported, show=False)
        manager._workspace_controller.saving._save_workspace_document(source)
        adopt_workspace_path(manager, source)
        manager._workspace_controller._mark_workspace_clean()
        assert manager.offload_to_workspace([0], native=False)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        existing = itool(
            xr.DataArray(np.ones((2, 2)), dims=["x", "y"]),
            manager=False,
            execute=False,
        )
        assert isinstance(existing, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(existing, show=False)
        manager._workspace_controller.saving._save_workspace_document(target)
        adopt_workspace_path(manager, target)
        manager._workspace_controller._mark_workspace_clean()

        assert manager._workspace_controller.loading._load_workspace_file(
            source,
            replace=False,
            associate=False,
            mark_dirty=True,
            select=False,
        )
        imported = manager.get_imagetool(1).slicer_area._data
        assert imported.chunks is not None
        assert source.resolve() in (manager._workspace_controller._workspace_sources)
        with pytest.raises(BlockingIOError):
            workspace_storage._acquire_workspace_document_lock(source)

        assert _request_workspace_save_and_wait(qtbot, manager)
        rebound = manager.get_imagetool(1).slicer_area._data
        assert rebound.chunks is not None
        assert workspace_arrays._normalized_file_path(
            rebound.encoding.get("source")
        ) == str(target.resolve())
        assert _compute_first_value(rebound) == 0.0
        assert source.resolve() not in (
            manager._workspace_controller._workspace_sources
        )
        lock = workspace_storage._acquire_workspace_document_lock(source)
        lock.unlock()


def test_manager_workspace_load_reopens_offloaded_spaced_coord_data_as_dask(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25.0).reshape((5, 5)),
            dims=["x", "y"],
            coords={
                "x": np.arange(5.0),
                "y": np.arange(5.0),
                "Fake Motor": ("x", np.linspace(10.0, 20.0, 5)),
            },
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "offload-spaced-coord.itws"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            manager._workspace_controller.saving._save_workspace_document(fname)
        assert not any("space in its name" in str(item.message) for item in caught)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        assert manager.offload_to_workspace([0], native=False)
        assert root.slicer_area._data.chunks is not None
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        loaded = manager.get_imagetool(0).slicer_area._data
        assert loaded.chunks is not None
        assert "Fake Motor" in loaded.coords
        np.testing.assert_allclose(
            np.asarray(loaded.coords["Fake Motor"]),
            np.asarray(data.coords["Fake Motor"]),
        )


def test_manager_offload_to_workspace_saves_dirty_workspace_before_rebind(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "dirty-offload.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        updated = data + 10.0
        root.slicer_area.replace_source_data(
            updated, auto_compute=False, emit_edited=True
        )
        uid = manager._tool_graph.root_wrappers[0].uid
        assert manager._interaction_gate.has_work(("snapshot-token-refresh", uid))
        assert manager.is_workspace_modified

        original_save = manager._workspace_controller.save
        save_calls: list[bool] = []

        def _save(
            *,
            native: bool = True,
            on_finished: Callable[[bool], None] | None = None,
        ) -> bool:
            save_calls.append(native)
            return original_save(native=native, on_finished=on_finished)

        monkeypatch.setattr(manager._workspace_controller, "save", _save)

        assert manager.offload_to_workspace([0], native=False)
        assert save_calls == [False]
        qtbot.wait_until(
            lambda: root.slicer_area._data.chunks is not None,
            timeout=30000,
        )

        rebound = manager.get_imagetool(0).slicer_area._data
        assert rebound.chunks is not None
        assert _compute_first_value(rebound) == 10.0
        assert not manager._interaction_gate.has_work(("snapshot-token-refresh", uid))
        assert not manager.is_workspace_modified

        with h5py.File(fname, "r") as h5_file:
            saved = h5_file[_current_workspace_payload_path(fname)][
                _persistence_constants.ITOOL_DATA_NAME
            ]
            assert saved[0, 0] == 10.0


def test_manager_compute_offloaded_workspace_data_marks_backing_dirty(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        fname = tmp_path / "compute-offloaded.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        assert manager.offload_to_workspace([0], native=False)
        assert root.slicer_area._data.chunks is not None
        assert not manager.is_workspace_modified

        root.slicer_area._compute_chunked()

        assert root.slicer_area._data.chunks is None
        assert uid in manager._workspace_state.dirty_data
        assert manager.is_workspace_modified

        select_tools(manager, [0])
        manager._update_actions()
        assert manager.offload_action.isEnabled()

        assert _request_workspace_save_and_wait(qtbot, manager)
        assert not manager.is_workspace_modified

        with h5py.File(fname, "r") as h5_file:
            saved = h5_file[_current_workspace_payload_path(fname)][
                _persistence_constants.ITOOL_DATA_NAME
            ]
            assert saved.chunks is None


def test_manager_offload_to_workspace_save_cancel_or_failure_noop(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: None,
        )
        assert not manager.offload_to_workspace([0], native=False)
        assert manager.workspace_path is None
        assert root.slicer_area._data.chunks is None

        fname = tmp_path / "failure-offload.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()
        manager._workspace_controller._mark_node_data_dirty(
            manager._tool_graph.root_wrappers[0].uid
        )

        monkeypatch.setattr(
            manager._workspace_controller, "save", lambda **_kwargs: False
        )
        assert not manager.offload_to_workspace([0], native=False)
        assert root.slicer_area._data.chunks is None


def test_manager_offload_to_workspace_edge_paths(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        calls: list[list[int]] = []
        monkeypatch.setattr(manager, "_selected_imagetool_targets", lambda: [0])
        monkeypatch.setattr(
            manager,
            "offload_to_workspace",
            lambda targets: calls.append(list(targets)) or True,
        )
        manager.offload_selected_to_workspace()
        assert calls == [[0]]

    with manager_context() as manager:
        assert not manager.offload_to_workspace([])

    fake_node = types.SimpleNamespace(
        is_imagetool=True,
        imagetool=object(),
        slicer_area=types.SimpleNamespace(data_chunked=False),
        pending_workspace_memory_payload=None,
    )

    with manager_context() as manager:
        monkeypatch.setattr(manager, "_node_for_target", lambda _target: fake_node)
        monkeypatch.setattr(
            manager._workspace_controller, "save_as", lambda **_kwargs: False
        )
        assert not manager.offload_to_workspace([0], native=False)

    with manager_context() as manager:
        workspace = tmp_path / "offload-error.itws"
        manager._workspace_state.path = workspace
        monkeypatch.setattr(manager, "_node_for_target", lambda _target: fake_node)
        monkeypatch.setattr(
            manager._workspace_controller,
            "_active_managed_window",
            lambda: typing.cast("typing.Any", None),
        )
        monkeypatch.setattr(
            erlab.interactive.utils,
            "wait_dialog",
            lambda *_args, **_kwargs: contextlib.nullcontext(),
        )
        monkeypatch.setattr(
            manager._workspace_controller.loading,
            "_rebind_workspace_backed_imagetools",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        errors: list[tuple[str, str]] = []
        restored: list[object | None] = []
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, message: errors.append((title, message)),
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_restore_focus_after_workspace_save",
            restored.append,
        )

        assert not manager.offload_to_workspace([0], native=False)
        assert errors == [
            (
                "Error while offloading to workspace",
                "An error occurred while reconnecting data from the workspace file.",
            )
        ]
        assert restored == [None]
        assert not manager._workspace_state.save_in_progress


def test_manager_offload_to_workspace_preserves_child_source_state(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False, provenance_spec=full_data())

        child = itool(data.copy(deep=False), manager=False, execute=False)
        assert isinstance(child, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child,
            0,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        child_node = manager._child_node(child_uid)

        fname = tmp_path / "child-offload.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        assert manager.offload_to_workspace([0], native=False)
        assert manager.get_imagetool(0).slicer_area._data.chunks is not None
        assert child_node.source_state == "fresh"
        assert child.slicer_area._data.chunks is None

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_actions()
        assert manager.offload_action.isEnabled()

        assert manager.offload_to_workspace([child_uid], native=False)
        assert child.slicer_area._data.chunks is not None
        assert child_node.source_state == "fresh"
        assert _compute_first_value(child.slicer_area._data) == 0.0

        manager._update_actions()
        assert not manager.offload_action.isEnabled()


def test_manager_manual_chunk_edits_persist_on_next_workspace_save(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        fname = tmp_path / "manual-chunks.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        root.slicer_area._set_chunks({"x": 2, "y": 3})

        assert root.slicer_area._data.chunks == ((2, 2, 1), (3, 2))
        assert uid in manager._workspace_state.dirty_data
        assert manager.is_workspace_modified

        with h5py.File(fname, "r") as h5_file:
            saved = h5_file[_current_workspace_payload_path(fname)][
                _persistence_constants.ITOOL_DATA_NAME
            ]
            assert saved.chunks is None

        assert _request_workspace_save_and_wait(qtbot, manager)
        assert not manager.is_workspace_modified

        with h5py.File(fname, "r") as h5_file:
            saved = h5_file[_current_workspace_payload_path(fname)][
                _persistence_constants.ITOOL_DATA_NAME
            ]
            assert saved.chunks == (2, 3)

        opened = workspace_arrays.open_workspace_dataset(
            fname,
            _current_workspace_payload_path(fname),
            chunks={},
        )
        try:
            rebound = opened[_persistence_constants.ITOOL_DATA_NAME]
            assert rebound.chunks == ((2, 2, 1), (3, 2))
        finally:
            opened.close()


def test_manager_workspace_full_save_preserves_non_dask_data(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    dask_options = erlab.interactive.options.model.io.dask
    old_threshold = dask_options.compute_threshold
    object.__setattr__(dask_options, "compute_threshold", 0)
    try:
        with manager_context() as manager:
            qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
            data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)
            assert root.slicer_area._data.chunks is None

            fname = tmp_path / "full-save.itws"
            manager._workspace_controller.saving._save_workspace_document(fname)
            adopt_workspace_path(manager, fname)
            manager._workspace_controller._mark_workspace_clean()

            assert _request_workspace_save_and_wait(qtbot, manager)
            assert root.slicer_area._data.chunks is None
            assert _compute_first_value(root.slicer_area._data) == 0.0
    finally:
        object.__setattr__(dask_options, "compute_threshold", old_threshold)


def test_manager_workspace_save_as_preserves_external_non_dask_file_backed_data(
    qtbot,
    accept_dialog,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

        old_fname = tmp_path / "old.h5"
        new_fname = tmp_path / "new.itws"
        xr.DataTree.from_dict({"0/imagetool": data.to_dataset(name="data")}).to_netcdf(
            old_fname, engine="h5netcdf", invalid_netcdf=True
        )
        source = _open_external_file_backed_hdf5_imagetool_data(old_fname)
        assert source.chunks is None

        root = itool(source, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        live_data = manager.get_imagetool(0).slicer_area._data
        old_source = str(old_fname.resolve())
        assert (
            workspace_arrays._normalized_file_path(live_data.encoding.get("source"))
            == old_source
        )

        def _go_to_file(dialog: QtWidgets.QFileDialog):
            dialog.setDirectory(str(tmp_path))
            dialog.selectFile(str(new_fname))
            focused = dialog.focusWidget()
            if isinstance(focused, QtWidgets.QLineEdit):
                focused.setText(new_fname.name)

        accept_dialog(lambda: manager.save_as(native=False), pre_call=_go_to_file)
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        rebound = manager.get_imagetool(0).slicer_area._data
        new_source = str(new_fname.resolve())
        rebound_source = workspace_arrays._normalized_file_path(
            rebound.encoding.get("source")
        )
        assert rebound_source == old_source
        assert rebound_source != new_source
        assert rebound.chunks is None

        assert _compute_first_value(rebound) == 0.0


@pytest.mark.parametrize("fail_rebind", [False, True])
def test_manager_workspace_save_as_rebinds_workspace_non_dask_file_backed_data(
    qtbot,
    accept_dialog,
    monkeypatch,
    tmp_path,
    fail_rebind,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        old_fname = tmp_path / "old.itws"
        new_fname = tmp_path / "new.itws"
        manager._workspace_controller.saving._save_workspace_document(old_fname)
        adopt_workspace_path(manager, old_fname)
        manager._workspace_controller.loading._rebind_workspace_backed_imagetools(
            old_fname, targets=[0], chunks=None
        )

        live_data = manager.get_imagetool(0).slicer_area._data
        old_source = str(old_fname.resolve())
        assert (
            workspace_arrays._normalized_file_path(live_data.encoding.get("source"))
            == old_source
        )
        assert live_data.chunks is None

        def _go_to_file(dialog: QtWidgets.QFileDialog):
            dialog.setDirectory(str(tmp_path))
            dialog.selectFile(str(new_fname))
            focused = dialog.focusWidget()
            if isinstance(focused, QtWidgets.QLineEdit):
                focused.setText(new_fname.name)

        errors = []
        if fail_rebind:

            def _fail_tool_rebind(*_args, **_kwargs):
                raise workspace_controller._WorkspacePostSaveBindingError(
                    "later failure"
                )

            monkeypatch.setattr(
                manager._workspace_controller,
                "_refresh_workspace_tool_data_after_full_save",
                _fail_tool_rebind,
            )
            monkeypatch.setattr(
                manager, "_show_operation_error", lambda *args: errors.append(args)
            )
        accept_dialog(lambda: manager.save_as(native=False), pre_call=_go_to_file)
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        rebound = manager.get_imagetool(0).slicer_area._data
        if fail_rebind:
            assert errors
            assert workspace_arrays.dataarray_source_paths(rebound) == (old_source,)
            with pytest.raises(BlockingIOError):
                workspace_storage._acquire_workspace_document_lock(old_fname)
            with pytest.raises(BlockingIOError):
                workspace_storage._acquire_workspace_document_lock(new_fname)
            assert _compute_first_value(rebound) == 0.0
            return
        assert not errors
        new_source = str(new_fname.resolve())
        assert (
            workspace_arrays._normalized_file_path(rebound.encoding.get("source"))
            == new_source
        )
        assert rebound.chunks is None

        lock = workspace_storage._acquire_workspace_document_lock(old_fname)
        lock.unlock()
        with pytest.raises(BlockingIOError):
            workspace_storage._acquire_workspace_document_lock(new_fname)
        old_fname.unlink()
        assert _compute_first_value(rebound) == 0.0


def test_manager_workspace_save_as_preserves_manually_chunked_file_backed_data(
    qtbot,
    accept_dialog,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

        old_fname = tmp_path / "old.h5"
        new_fname = tmp_path / "new.itws"
        xr.DataTree.from_dict({"0/imagetool": data.to_dataset(name="data")}).to_netcdf(
            old_fname, engine="h5netcdf", invalid_netcdf=True
        )
        source = _open_external_file_backed_hdf5_imagetool_data(old_fname)
        assert source.chunks is None

        root = itool(source, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.slicer_area.replace_source_data(
            root.slicer_area._data.chunk({"x": 2, "y": 2}),
            auto_compute=False,
        )
        assert root.slicer_area._data.chunks is not None

        def _go_to_file(dialog: QtWidgets.QFileDialog):
            dialog.setDirectory(str(tmp_path))
            dialog.selectFile(str(new_fname))
            focused = dialog.focusWidget()
            if isinstance(focused, QtWidgets.QLineEdit):
                focused.setText(new_fname.name)

        accept_dialog(lambda: manager.save_as(native=False), pre_call=_go_to_file)
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

        rebound = manager.get_imagetool(0).slicer_area._data
        assert rebound.chunks is not None
        assert workspace_arrays._normalized_file_path(
            rebound.encoding.get("source")
        ) == str(new_fname.resolve())

        source.close()
        old_fname.unlink()
        assert _compute_first_value(rebound) == 0.0


def test_manager_workspace_save_as_rebinds_lazy_data_to_new_document(
    qtbot,
    accept_dialog,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    dask_options = erlab.interactive.options.model.io.dask
    old_threshold = dask_options.compute_threshold
    object.__setattr__(dask_options, "compute_threshold", 0)
    try:
        with manager_context() as manager:
            qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
            data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

            old_fname = tmp_path / "old.h5"
            new_fname = tmp_path / "new.itws"
            xr.DataTree.from_dict(
                {"0/imagetool": data.to_dataset(name="data")}
            ).to_netcdf(old_fname, engine="h5netcdf", invalid_netcdf=True)
            old_lazy = _open_external_lazy_hdf5_imagetool_data(old_fname)
            root.slicer_area.replace_source_data(old_lazy + 0, auto_compute=False)
            assert _compute_first_value(old_lazy) == 0
            uid = manager._tool_graph.root_wrappers[0].uid

            def _load_workspace_file_should_not_run(*args, **kwargs):
                raise AssertionError("Save As should not reload the saved workspace")

            monkeypatch.setattr(
                manager._workspace_controller.loading,
                "_load_workspace_file",
                _load_workspace_file_should_not_run,
            )
            rebind_calls: list[str] = []
            rebind_data = (
                manager._workspace_controller.loading._workspace_rebind_data_for_uid
            )

            def _record_rebind(fname, node_uid: str, *, chunks, payload_path=None):
                rebind_calls.append(node_uid)
                return rebind_data(
                    fname, node_uid, chunks=chunks, payload_path=payload_path
                )

            monkeypatch.setattr(
                manager._workspace_controller.loading,
                "_workspace_rebind_data_for_uid",
                _record_rebind,
            )

            def _go_to_file(dialog: QtWidgets.QFileDialog):
                dialog.setDirectory(str(tmp_path))
                dialog.selectFile(str(new_fname))
                focused = dialog.focusWidget()
                if isinstance(focused, QtWidgets.QLineEdit):
                    focused.setText(new_fname.name)

            accept_dialog(lambda: manager.save_as(native=False), pre_call=_go_to_file)
            qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)

            assert manager.workspace_path == str(new_fname.resolve())
            rebound = manager.get_imagetool(0).slicer_area._data
            assert rebound.chunks is not None
            assert workspace_arrays._normalized_file_path(
                rebound.encoding.get("source")
            ) == str(new_fname.resolve())
            assert rebind_calls == [uid]
            old_lazy.close()
            old_fname.unlink()
            assert _compute_first_value(rebound) == 0
    finally:
        object.__setattr__(dask_options, "compute_threshold", old_threshold)


def test_manager_workspace_save_as_retargets_private_dask_without_rebind(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        old_fname = tmp_path / "private-reader-old.itws"
        new_fname = tmp_path / "private-reader-new.itws"
        manager._workspace_controller.saving._save_workspace_document(old_fname)
        adopt_workspace_path(manager, old_fname)
        manager._workspace_controller.loading._rebind_workspace_backed_imagetools(
            old_fname, targets=[0], chunks={}
        )
        manager._workspace_controller._mark_workspace_clean()

        live_data = root.slicer_area._data
        assert live_data.chunks is not None
        assert workspace_arrays.dataarray_source_paths(live_data) == (
            str(old_fname.resolve()),
        )

        def _fail_rebind(*_args, **_kwargs) -> None:
            raise AssertionError("private workspace readers must not be reopened")

        monkeypatch.setattr(
            manager._workspace_controller.loading,
            "_rebind_workspace_backed_imagetools",
            _fail_rebind,
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: new_fname,
        )

        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)

        rebound = root.slicer_area._data
        assert rebound is live_data
        assert workspace_arrays.dataarray_source_paths(rebound) == (
            str(new_fname.resolve()),
        )
        old_fname.unlink()
        assert _compute_first_value(rebound) == 0


def test_workspace_full_save_external_dask_rebind_rolls_back_on_later_failure(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])
        external_fname = tmp_path / "rollback-external.h5"
        workspace_fname = tmp_path / "rollback.itws"
        xr.DataTree.from_dict({"0/imagetool": data.to_dataset(name="data")}).to_netcdf(
            external_fname, engine="h5netcdf", invalid_netcdf=True
        )
        external = _open_external_lazy_hdf5_imagetool_data(external_fname)

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root.slicer_area.replace_source_data(external + 0, auto_compute=False)
        original_data = root.slicer_area._data
        original_dask_name = original_data.data.name
        original_source_paths = workspace_arrays.dataarray_source_paths(original_data)
        original_name = manager._tool_graph.root_wrappers[0].name
        backing_snapshot = (
            manager._workspace_controller.loading._workspace_data_backing_snapshot()
        )
        uid = manager._tool_graph.root_wrappers[0].uid
        manager._workspace_controller.saving._save_workspace_document(workspace_fname)

        rebind_calls: list[str] = []
        rebind_data = (
            manager._workspace_controller.loading._workspace_rebind_data_for_uid
        )

        def _record_rebind(fname, node_uid: str, *, chunks, payload_path=None):
            rebind_calls.append(node_uid)
            return rebind_data(
                fname, node_uid, chunks=chunks, payload_path=payload_path
            )

        monkeypatch.setattr(
            manager._workspace_controller.loading,
            "_workspace_rebind_data_for_uid",
            _record_rebind,
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_refresh_workspace_tool_data_after_full_save",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                workspace_controller._WorkspacePostSaveBindingError("later failure")
            ),
        )

        with pytest.raises(
            workspace_controller._WorkspacePostSaveBindingError,
            match="later failure",
        ):
            manager._workspace_controller._refresh_workspace_payload_bindings_after_full_save(
                workspace_fname,
                backing_snapshot=backing_snapshot,
                old_workspace_path=None,
            )

        assert rebind_calls == [uid]
        restored_data = root.slicer_area._data
        assert restored_data.data.name == original_dask_name
        assert (
            workspace_arrays.dataarray_source_paths(restored_data)
            == original_source_paths
        )
        assert manager._tool_graph.root_wrappers[0].name == original_name
        assert _compute_first_value(restored_data) == 0
        external.close()


def test_manager_workspace_save_clears_deferred_dirty_events(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        fname = tmp_path / "deferred-dirty.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        QtCore.QTimer.singleShot(
            0, lambda: manager._workspace_controller._mark_node_state_dirty(uid)
        )
        manager._workspace_controller._mark_node_state_dirty(uid)
        assert manager.is_workspace_modified
        assert not root.isWindowModified()

        manager._flush_idle_work(force=True)

        assert root.isWindowModified()

        focus_restored: list[QtWidgets.QWidget | None] = []
        monkeypatch.setattr(
            manager._workspace_controller, "_active_managed_window", lambda: root
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_restore_focus_after_workspace_save",
            lambda origin: focus_restored.append(origin),
        )
        assert _request_workspace_save_and_wait(qtbot, manager)
        manager._workspace_controller._drain_workspace_deferred_events()
        assert not manager.is_workspace_modified
        assert not root.isWindowModified()
        assert focus_restored == [root]


def test_manager_workspace_save_during_active_interaction_uses_dirty_state(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        fname = tmp_path / "active-save.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        manager._interaction_gate.note_activity()
        manager._workspace_controller._mark_node_state_dirty(uid)

        assert manager.is_workspace_modified
        assert not root.isWindowModified()

        assert _request_workspace_save_and_wait(qtbot, manager)

        assert not manager.is_workspace_modified
        assert not root.isWindowModified()

        manager._flush_idle_work(force=True)

        assert not manager.is_workspace_modified
        assert not root.isWindowModified()


def test_manager_workspace_save_drain_does_not_force_deferred_delete(
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager, monkeypatch.context() as save_drain_patch:
        event_types: list[int] = []
        idle_flushes: list[dict[str, object]] = []
        save_drain_patch.setattr(
            QtWidgets.QApplication,
            "sendPostedEvents",
            lambda _receiver, event_type: event_types.append(event_type),
        )
        save_drain_patch.setattr(
            QtWidgets.QApplication, "processEvents", lambda *_args, **_kwargs: None
        )
        save_drain_patch.setattr(
            manager, "_flush_idle_work", lambda **kwargs: idle_flushes.append(kwargs)
        )

        manager._workspace_controller._drain_workspace_deferred_events()

        assert event_types == [int(QtCore.QEvent.Type.MetaCall.value)] * 6
        assert idle_flushes == [{"force": True}]


def test_manager_workspace_state_save_reuses_immutable_payload(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        fname = tmp_path / "state-delta.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()
        before_manifest = _current_workspace_manifest(fname)
        before_entry = next(
            entry
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                before_manifest
            )
            if entry.get("uid") == uid
        )
        manager._workspace_controller._mark_node_state_dirty(uid)

        monkeypatch.setattr(
            workspace_arrays,
            "_write_workspace_dataset_group_to_file",
            lambda *args, **kwargs: pytest.fail(
                "state-only save must not write a payload object"
            ),
        )
        assert _request_workspace_save_and_wait(qtbot, manager)
        after_manifest = _current_workspace_manifest(fname)
        after_entry = next(
            entry
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                after_manifest
            )
            if entry.get("uid") == uid
        )
        assert after_entry["payload_object_id"] == before_entry["payload_object_id"]
        assert "payload_attrs" in after_entry
        assert not manager.is_workspace_modified
        assert not root.isWindowModified()


def test_workspace_save_as_snapshot_preserves_live_history(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        source_path = tmp_path / "source.itws"
        manager._workspace_controller.saving._save_workspace_document(source_path)
        adopt_workspace_path(manager, source_path)
        manager._workspace_controller.loading._rebind_workspace_backed_imagetools(
            source_path, chunks={}
        )
        manager._workspace_controller._mark_workspace_clean()
        old_data = root.slicer_area._data
        old_entry = next(
            entry
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                _current_workspace_manifest(source_path)
            )
            if entry.get("uid") == uid
        )
        old_object_id = typing.cast("str", old_entry["payload_object_id"])

        store = manager._workspace_controller._workspace_store
        assert store is not None
        with store.write_session() as h5_file:
            workspace_arrays._write_workspace_dataset_group_to_file(
                h5_file,
                "/legacy/imagetool",
                data.to_dataset(name="data"),
                compression_mode="none",
            )
        legacy_data = workspace_arrays.open_workspace_dataset(
            source_path, "/legacy/imagetool", chunks={}
        )
        root.slicer_area.replace_source_data(data + 100, auto_compute=False)
        manager._workspace_controller._mark_node_data_dirty(uid)

        snapshot = (
            manager._workspace_controller.saving._workspace_generation_save_snapshot(
                manager._workspace_state.dirty_generation,
                fname=tmp_path / "target.itws",
            )
        )
        try:
            object_ids = {item.object_id for item in snapshot.generation_plan.objects}
            assert old_object_id in object_ids
            assert snapshot.generation_plan.preserved_groups == (
                workspace_storage._WorkspaceGroupCopy(
                    source_file=str(source_path.resolve()),
                    source_path="/legacy/imagetool",
                    target_path="/legacy/imagetool",
                ),
            )
            assert _compute_first_value(old_data) == 0
            assert float(legacy_data["data"].sum().compute()) == 300.0
        finally:
            snapshot.close()
            legacy_data.close()


def test_manager_workspace_save_does_not_close_live_workspace_handles(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        fname = tmp_path / "live-handles.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()
        manager._workspace_controller._mark_node_state_dirty(uid)

        assert _request_workspace_save_and_wait(qtbot, manager)

        manager._workspace_controller._mark_node_data_dirty(uid)
        assert _request_workspace_save_and_wait(qtbot, manager)


def test_manager_workspace_save_preserves_live_lazy_readers_during_write(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "live-lazy.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        root = manager.get_imagetool(0)
        uid = manager._tool_graph.root_wrappers[0].uid
        root.slicer_area.replace_source_data(
            manager._workspace_controller.loading._workspace_rebind_data_for_uid(
                fname, uid, chunks="auto"
            ),
            auto_compute=False,
        )
        live_data = root.slicer_area._data
        assert live_data.chunks is not None
        assert _compute_first_value(live_data) == 0.0

        manager._workspace_controller._mark_node_state_dirty(uid)
        original_write = workspace_storage._write_workspace_generation
        computed_values: list[object] = []

        def _slow_write_workspace_generation(*args, **kwargs):
            time.sleep(0.05)
            return original_write(*args, **kwargs)

        def _compute_live_data() -> None:
            computed_values.append(live_data.isel({"x": 1, "y": 1}).compute().item())

        monkeypatch.setattr(
            workspace_storage,
            "_write_workspace_generation",
            _slow_write_workspace_generation,
        )
        QtCore.QTimer.singleShot(10, _compute_live_data)

        assert _request_workspace_save_and_wait(qtbot, manager)
        assert computed_values == [6.0]


def test_manager_workspace_slow_save_reports_status_after_background_write(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "slow-save.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()
        manager._workspace_controller._mark_node_state_dirty(
            manager._tool_graph.root_wrappers[0].uid
        )

        original_write = workspace_storage._write_workspace_generation

        def _slow_write_workspace_generation(*args, **kwargs):
            time.sleep(0.05)
            return original_write(*args, **kwargs)

        focus_restored: list[QtWidgets.QWidget | None] = []
        monkeypatch.setattr(
            erlab.interactive.imagetool.manager._workspace._controller,
            "_WORKSPACE_SAVE_WAIT_DIALOG_THRESHOLD_SECONDS",
            0.01,
        )
        monkeypatch.setattr(
            workspace_storage,
            "_write_workspace_generation",
            _slow_write_workspace_generation,
        )
        monkeypatch.setattr(
            manager._workspace_controller, "_active_managed_window", lambda: root
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_restore_focus_after_workspace_save",
            lambda origin: focus_restored.append(origin),
        )

        assert _request_workspace_save_and_wait(qtbot, manager)
        assert manager._status_bar.currentMessage().startswith("Workspace saved")
        assert focus_restored == [root]


def test_manager_workspace_save_keeps_post_command_changes_dirty(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    pool = _install_deferred_workspace_save_worker(monkeypatch)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        fname = tmp_path / "post-command-dirty.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()
        manager._workspace_controller._mark_node_data_dirty(uid)

        assert manager._workspace_controller.save()
        manager._workspace_controller._mark_node_state_dirty(uid)
        pool.workers[0].finish()
        qtbot.wait_until(lambda: not manager._workspace_state.save_in_progress)
        assert manager.is_workspace_modified
        assert root.isWindowModified()
        details = manager._workspace_controller._dirty_details_text()
        assert "State modified:" in details
        assert "Data modified:" not in details


def test_manager_workspace_compact_drops_history_and_keeps_store(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        fname = tmp_path / "compact.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()
        initial_entry = next(
            entry
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                _current_workspace_manifest(fname)
            )
            if entry.get("uid") == uid
        )
        root.slicer_area.replace_source_data(
            data + 10,
            auto_compute=False,
            emit_edited=True,
        )
        assert _request_workspace_save_and_wait(qtbot, manager)
        current_manifest = _current_workspace_manifest(fname)
        current_entry = next(
            entry
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                current_manifest
            )
            if entry.get("uid") == uid
        )
        assert current_entry["payload_object_id"] != initial_entry["payload_object_id"]
        store = manager._workspace_controller._workspace_store
        assert store is not None
        with store.read_session() as h5_file:
            assert len(h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) >= 2

        monkeypatch.setattr(
            erlab.interactive.utils,
            "wait_dialog",
            lambda *args, **kwargs: contextlib.nullcontext(),
        )

        assert manager.compact_workspace()
        assert manager._workspace_controller._workspace_store is store
        assert workspace_store.WorkspaceStore.active(fname) is store
        with store.read_session() as h5_file:
            assert h5_file.id.valid
        _assert_no_workspace_internal_groups(fname)
        with store.read_session() as h5_file:
            assert set(h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == {
                current_entry["payload_object_id"]
            }
        generations = store.generations()
        assert len(generations) == 2
        assert generations[0].manifest == generations[1].manifest == current_manifest


@pytest.mark.parametrize("schema_version", [3, 4])
def test_manager_workspace_save_deduplicates_legacy_payload_in_place(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    schema_version: int,
) -> None:
    path = tmp_path / f"schema-{schema_version}.itws"
    data = xr.DataArray(
        np.arange(400, dtype=np.float64).reshape((20, 20)),
        dims=("x", "y"),
    )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = itool(data, manager=False, execute=False)
        if not isinstance(tool, erlab.interactive.imagetool.ImageTool):
            raise TypeError("Expected an ImageTool")
        manager.add_imagetool(tool, show=False)
        root_uid = manager._tool_graph.root_wrappers[0].uid
        child = _AddedTimeChildTool((data + 1000).rename("child"))
        child_uid = add_source_childtool(manager, child, 0, show=False)
        child.hide()
        dirty_tool = itool(data + 2000, manager=False, execute=False)
        if not isinstance(dirty_tool, erlab.interactive.imagetool.ImageTool):
            raise TypeError("Expected an ImageTool")
        manager.add_imagetool(dirty_tool, show=False)
        dirty_uid = manager._tool_graph.root_wrappers[1].uid

        tree = manager._workspace_controller.saving._to_datatree()
        manifest = _legacy_tree_manifest(manager, schema_version)
        tree.attrs["imagetool_workspace_schema_version"] = schema_version
        tree.attrs[_persistence_constants.WORKSPACE_MANIFEST_ATTR] = json.dumps(
            manifest
        )
        tree.to_netcdf(path, engine="h5netcdf", invalid_netcdf=True)
        tree.close()

        manager.remove_all_tools()
        assert manager._workspace_controller.loading._load_workspace_file(
            path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        store = manager._workspace_controller._workspace_store
        if store is None:
            raise RuntimeError("Expected an associated workspace store")
        child_node = manager._child_node(child_uid)
        if schema_version == 4:
            assert child_node.pending_workspace_tool_payload is not None
        else:
            assert child_node.tool_window is not None
        child_legacy_path = f"/0/childtools/{child_uid}/tool"
        child_readers = [
            reader
            for reader in tuple(store._readers)
            if reader.legacy_group_path == child_legacy_path
        ]
        assert bool(child_readers) == (schema_version == 4)
        for reader in child_readers:
            reader.close()
            store.unregister_reader(reader)
        assert store.leased_legacy_group_paths == frozenset(
            {"/0/imagetool", "/1/imagetool"}
        )
        assert child_legacy_path not in store.leased_legacy_group_paths
        replacement = data + 3000
        manager.get_imagetool(1).slicer_area.replace_source_data(
            replacement,
            auto_compute=False,
            emit_edited=True,
        )
        assert _request_workspace_save_and_wait(qtbot, manager)

        entries = {
            str(entry["uid"]): entry
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                store.current_generation().manifest
            )
        }
        assert set(entries) == {root_uid, child_uid, dirty_uid}
        assert not store.leased_legacy_group_paths
        for uid, legacy_path in (
            (root_uid, "/0/imagetool"),
            (child_uid, child_legacy_path),
        ):
            object_path = str(entries[uid]["payload_path"])
            with store.read_session() as h5_file:
                assert legacy_path in h5_file
                assert (
                    h5py.h5o.get_info(h5_file[legacy_path].id).addr
                    == h5py.h5o.get_info(h5_file[object_path].id).addr
                )
        dirty_object_path = str(entries[dirty_uid]["payload_path"])
        with store.read_session() as h5_file:
            assert (
                h5py.h5o.get_info(h5_file["/1/imagetool"].id).addr
                != h5py.h5o.get_info(h5_file[dirty_object_path].id).addr
            )
        np.testing.assert_array_equal(manager._get_imagetool_data(0), data)
        np.testing.assert_array_equal(manager._get_imagetool_data(1), replacement)


def test_manager_workspace_same_path_conversion_deduplicates_legacy_payload(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    schema_version = 2
    path = tmp_path / "schema-2.itws"
    data = xr.DataArray(np.arange(400).reshape((20, 20)), dims=("x", "y"))

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = itool(data, manager=False, execute=False)
        if not isinstance(tool, erlab.interactive.imagetool.ImageTool):
            raise TypeError("Expected an ImageTool")
        manager.add_imagetool(tool, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid
        child = _AddedTimeChildTool((data + 1000).rename("child"))
        child_uid = add_source_childtool(manager, child, 0, show=False)

        current_tree = manager._workspace_controller.saving._to_datatree()
        try:
            tree = xr.DataTree.from_dict(
                {
                    "0/imagetool": typing.cast(
                        "xr.DataTree", current_tree["0/imagetool"]
                    ).to_dataset(inherit=False),
                    f"0/childtools/{child_uid}": typing.cast(
                        "xr.DataTree",
                        current_tree[f"0/childtools/{child_uid}/tool"],
                    ).to_dataset(inherit=False),
                }
            )
            tree.attrs["imagetool_workspace_schema_version"] = schema_version
            tree.to_netcdf(path, engine="h5netcdf", invalid_netcdf=True)
            tree.close()
        finally:
            current_tree.close()
        manager.remove_all_tools()

        monkeypatch.setattr(
            manager._workspace_controller,
            "_show_legacy_workspace_upgrade_message",
            lambda _fname: None,
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: str(path),
        )
        assert manager._workspace_controller.loading._load_workspace_file(
            path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )

        store = manager._workspace_controller._workspace_store
        if store is None:
            raise RuntimeError("Expected an associated workspace store")
        entries = {
            str(entry["uid"]): entry
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                store.current_generation().manifest
            )
        }
        assert set(entries) == {uid, child_uid}
        assert not store.leased_legacy_group_paths
        for node_uid, legacy_path in (
            (uid, "/0/imagetool"),
            (child_uid, f"/0/childtools/{child_uid}"),
        ):
            object_path = str(entries[node_uid]["payload_path"])
            with store.read_session() as h5_file:
                assert legacy_path in h5_file
                assert (
                    h5py.h5o.get_info(h5_file[legacy_path].id).addr
                    == h5py.h5o.get_info(h5_file[object_path].id).addr
                )
        np.testing.assert_array_equal(manager._get_imagetool_data(0), data)


def test_manager_workspace_save_as_and_compact_deduplicates_legacy_payload(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    old_path = tmp_path / "schema-4.itws"
    new_path = tmp_path / "converted.itws"
    data = xr.DataArray(
        np.arange(400, dtype=np.float64).reshape((20, 20)),
        dims=("x", "y"),
    )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = itool(data, manager=False, execute=False)
        if not isinstance(tool, erlab.interactive.imagetool.ImageTool):
            raise TypeError("Expected an ImageTool")
        manager.add_imagetool(tool, show=False)

        tree = manager._workspace_controller.saving._to_datatree()
        manifest = _legacy_tree_manifest(manager)
        tree.attrs["imagetool_workspace_schema_version"] = 4
        tree.attrs[_persistence_constants.WORKSPACE_MANIFEST_ATTR] = json.dumps(
            manifest
        )
        tree.to_netcdf(old_path, engine="h5netcdf", invalid_netcdf=True)
        tree.close()

        manager.remove_all_tools()
        assert manager._workspace_controller.loading._load_workspace_file(
            old_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: str(new_path),
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)

        store = manager._workspace_controller._workspace_store
        if store is None:
            raise RuntimeError("Expected an associated workspace store")
        manifest = store.current_generation().manifest
        entry = next(workspace_format._iter_workspace_manifest_node_entries(manifest))
        object_path = str(entry["payload_path"])
        legacy_path = "/0/imagetool"
        assert not store.leased_legacy_group_paths
        with store.read_session() as h5_file:
            assert legacy_path in h5_file
            assert (
                h5py.h5o.get_info(h5_file[legacy_path].id).addr
                == h5py.h5o.get_info(h5_file[object_path].id).addr
            )
        np.testing.assert_array_equal(manager._get_imagetool_data(0), data)

        with store.write_session() as h5_file:
            del h5_file[legacy_path]
            h5_file.copy(object_path, legacy_path)
        with store.read_session() as h5_file:
            assert (
                h5py.h5o.get_info(h5_file[legacy_path].id).addr
                != h5py.h5o.get_info(h5_file[object_path].id).addr
            )
        stale_legacy = workspace_arrays.open_workspace_dataset(
            new_path, legacy_path, chunks=None
        )
        assert store.leased_legacy_group_paths == {legacy_path}
        assert manager._workspace_controller.loading._load_workspace_file(
            new_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        assert store.leased_legacy_group_paths == {legacy_path}

        monkeypatch.setattr(
            erlab.interactive.utils,
            "wait_dialog",
            lambda *args, **kwargs: contextlib.nullcontext(),
        )
        assert manager.compact_workspace()
        with store.read_session() as h5_file:
            assert legacy_path not in h5_file
        np.testing.assert_array_equal(manager._get_imagetool_data(0), data)
        np.testing.assert_array_equal(
            stale_legacy[_persistence_constants.ITOOL_DATA_NAME], data
        )
        stale_legacy.close()


def test_manager_workspace_save_as_preserves_legacy_dependency_for_dirty_data(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    old_path = tmp_path / "schema-4.itws"
    new_path = tmp_path / "converted.itws"
    data = xr.DataArray(
        np.arange(400, dtype=np.float64).reshape((20, 20)),
        dims=("x", "y"),
    )

    with manager_context() as manager:
        tool = itool(data, manager=False, execute=False)
        if not isinstance(tool, erlab.interactive.imagetool.ImageTool):
            raise TypeError("Expected an ImageTool")
        manager.add_imagetool(tool, show=False)
        tree = manager._workspace_controller.saving._to_datatree()
        manifest = _legacy_tree_manifest(manager)
        manifest["nodes"][0]["data_backing"] = "dask"
        tree.attrs["imagetool_workspace_schema_version"] = 4
        tree.attrs[_persistence_constants.WORKSPACE_MANIFEST_ATTR] = json.dumps(
            manifest
        )
        tree.to_netcdf(old_path, engine="h5netcdf", invalid_netcdf=True)
        tree.close()

        manager.remove_all_tools()
        assert manager._workspace_controller.loading._load_workspace_file(
            old_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        dirty_data = manager._get_imagetool_data(0)
        if dirty_data is None:
            raise RuntimeError("Expected loaded ImageTool data")
        dirty_data = dirty_data + 1.0
        expected = data + 1.0
        manager.get_imagetool(0).slicer_area.replace_source_data(
            dirty_data,
            auto_compute=False,
            emit_edited=True,
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: str(new_path),
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)

        store = manager._workspace_controller._workspace_store
        if store is None:
            raise RuntimeError("Expected an associated workspace store")
        entry = next(
            workspace_format._iter_workspace_manifest_node_entries(
                store.current_generation().manifest
            )
        )
        object_path = str(entry["payload_path"])
        legacy_path = "/0/imagetool"
        assert store.leased_legacy_group_paths == {legacy_path}
        with store.read_session() as h5_file:
            assert (
                h5py.h5o.get_info(h5_file[legacy_path].id).addr
                != h5py.h5o.get_info(h5_file[object_path].id).addr
            )
        np.testing.assert_array_equal(manager._get_imagetool_data(0), expected)

        monkeypatch.setattr(
            erlab.interactive.utils,
            "wait_dialog",
            lambda *args, **kwargs: contextlib.nullcontext(),
        )
        assert manager.compact_workspace()
        with store.read_session() as h5_file:
            assert legacy_path in h5_file
        np.testing.assert_array_equal(manager._get_imagetool_data(0), expected)
        np.testing.assert_array_equal(dirty_data, expected)


def test_manager_workspace_upgrade_repoints_pending_payload_before_compaction(
    qtbot,
    tmp_path,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(30).reshape((5, 6)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(6)},
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "schema-4-pending.itws"
        tree = manager._workspace_controller.saving._to_datatree()
        manifest = _legacy_tree_manifest(manager)
        manifest["nodes"][0]["data_backing"] = "memory"
        tree.attrs["imagetool_workspace_schema_version"] = 4
        tree.attrs[_persistence_constants.WORKSPACE_MANIFEST_ATTR] = json.dumps(
            manifest
        )
        payload_attrs = tree["0/imagetool"].attrs
        payload_attrs.pop("itool_window_state", None)
        payload_attrs["itool_visible"] = False
        tree.to_netcdf(fname, engine="h5netcdf", invalid_netcdf=True)
        tree.close()

        manager.remove_all_tools()
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        wrapper = manager._tool_graph.root_wrappers[0]
        assert wrapper.pending_workspace_memory_payload == (
            fname.resolve(),
            "0/imagetool",
        )

        manager._workspace_controller._mark_node_state_dirty(wrapper.uid)
        assert _request_workspace_save_and_wait(qtbot, manager)
        payload_path = _current_workspace_payload_path(fname)
        assert wrapper.pending_workspace_memory_payload == (
            fname.resolve(),
            payload_path.lstrip("/"),
        )

        monkeypatch.setattr(
            erlab.interactive.utils,
            "wait_dialog",
            lambda *args, **kwargs: contextlib.nullcontext(),
        )
        assert manager.compact_workspace()
        operation_errors: list[tuple[object, ...]] = []
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda *args: operation_errors.append(args),
        )
        pending = manager._workspace_controller.loading.pending
        assert pending._materialize_pending_workspace_payload(wrapper)
        assert not operation_errors
        np.testing.assert_array_equal(wrapper.slicer_area._data.values, data.values)


def test_manager_releases_eager_legacy_source_when_conversion_is_canceled(
    qtbot,
    tmp_path,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    fname = tmp_path / "schema-2-canceled.itws"
    data = xr.DataArray(
        np.arange(30).reshape((5, 6)),
        dims=["x", "y"],
    )
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        tree = manager._workspace_controller.saving._to_datatree()
        tree.attrs["imagetool_workspace_schema_version"] = 2
        tree.attrs.pop(_persistence_constants.WORKSPACE_MANIFEST_ATTR, None)
        tree.to_netcdf(fname, engine="h5netcdf", invalid_netcdf=True)
        tree.close()
        manager.remove_all_tools()

        monkeypatch.setattr(
            manager._workspace_controller,
            "_save_legacy_workspace_as_current",
            lambda *args, **kwargs: None,
        )
        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )

        loaded = manager.get_imagetool(0).slicer_area._data
        assert manager._workspace_state.path is None
        assert loaded.chunks is None
        assert _compute_first_value(loaded) == 0.0
        assert fname.resolve() not in (manager._workspace_controller._workspace_sources)
        assert workspace_store.WorkspaceStore.active(fname) is None
        lock = workspace_storage._acquire_workspace_document_lock(fname)
        lock.unlock()


@pytest.mark.parametrize("has_data", [False, True])
def test_manager_unchanged_workspace_saves_keep_generation_and_size(
    qtbot, monkeypatch, tmp_path, manager_context, has_data
) -> None:
    path = tmp_path / "unchanged.itws"
    with manager_context() as manager:
        controller = manager._workspace_controller
        if has_data:
            data = xr.DataArray(np.arange(30.0).reshape(5, 6), dims=("x", "y"))
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: str(path)
        )

        def object_ids() -> frozenset[str]:
            with store.read_session() as h5_file:
                return frozenset(
                    h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
                )

        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        _wait_for_workspace_cleanup(qtbot, controller)
        store = controller._workspace_store
        assert store is not None
        initial = store.current_generation()
        assert initial.sequence == 1
        assert bool(initial.manifest["nodes"]) is has_data
        assert (
            initial.manifest["loader_state"]["recent_directory"]
            == (manager._recent_directory)
            == str(path.parent)
        )
        initial_objects = object_ids()

        def unexpected(*_args, **_kwargs):
            raise AssertionError("An unchanged save requested write access or cleanup")

        def check_unchanged(generation):
            before = path.read_bytes()
            with monkeypatch.context() as patch:
                patch.setattr(store, "write_session", unexpected)
                patch.setattr(controller, "_schedule_workspace_gc", unexpected)
                for _ in range(3):
                    assert _request_workspace_save_and_wait(
                        qtbot, manager, native=False
                    )
                    assert store.current_generation() == generation
                    assert object_ids() == initial_objects
                    assert path.read_bytes() == before
                    assert not manager.is_workspace_modified

        check_unchanged(initial)

        if has_data:
            select_tools(manager, [0])
            manager._update_info()
            manager.notes_editor.setPlainText("Reviewed")
            manager._commit_note_editor()
        else:
            manager._set_workspace_option_overrides(
                {"io/workspace/compression": "none"}
            )
        assert _request_workspace_save_and_wait(qtbot, manager, native=False)
        _wait_for_workspace_cleanup(qtbot, controller)
        changed = store.current_generation()
        assert changed.sequence == initial.sequence + 1
        assert changed.manifest != initial.manifest
        assert object_ids() == initial_objects
        if has_data:
            assert _current_workspace_payload_attrs(path)["manager_node_note"] == (
                "Reviewed"
            )
        check_unchanged(changed)


@pytest.mark.parametrize("note_first", [False, True])
def test_visibility_and_note_share_a_dirty_window(
    qtbot, tmp_path, monkeypatch, manager_context, note_first
):
    path = tmp_path / "mixed.itws"
    with manager_context() as manager:
        controller = manager._workspace_controller
        index = manager.add_imagetool(
            itool(
                xr.DataArray(np.arange(12).reshape(3, 4)), manager=False, execute=False
            ),
            show=True,
        )
        node = manager._node_for_target(index)
        monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **_: str(path))
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)

        def set_note(value):
            node.note = value
            manager._mark_node_state_dirty(node.uid)

        if note_first:
            set_note("Changed")
        node.hide()
        qtbot.wait_until(lambda: manager.is_workspace_modified)
        if not note_first:
            set_note("Changed")
        assert _request_workspace_save_and_wait(qtbot, manager)
        attrs = _current_workspace_payload_attrs(path)
        assert attrs["manager_node_note"] == "Changed"
        assert not json.loads(attrs["itool_window_state"])["visible"]

        # The full writer must also recognize a reverted edit after a display save.
        node.show()
        qtbot.wait_until(lambda: manager.is_workspace_modified)
        assert _request_workspace_save_and_wait(qtbot, manager)
        store = controller._workspace_store
        saved = store.current_generation()
        set_note("Temporary")
        set_note("Changed")
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert store.current_generation() == saved

    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager._node_for_target(0)
        assert restored.note == "Changed"
        assert restored.window.isVisible()


@pytest.fixture
def visible_workspace(qtbot, manager_context, tmp_path, monkeypatch):
    path = tmp_path / "display.itws"
    with manager_context() as manager:
        controller = manager._workspace_controller
        manager.add_imagetool(
            itool(
                xr.DataArray(np.arange(12).reshape(3, 4)), manager=False, execute=False
            ),
            show=True,
        )
        monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **_: str(path))
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        _wait_for_workspace_cleanup(qtbot, controller)
        yield manager, manager._node_for_target(0), path


def test_visibility_save_keeps_a_moved_cursor(qtbot, visible_workspace):
    manager, node, path = visible_workspace
    node.slicer_area.set_value(0, 0.25)
    node.hide()
    qtbot.wait_until(lambda: manager.is_workspace_modified)
    assert _request_workspace_save_and_wait(qtbot, manager)
    controller = manager._workspace_controller
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    assert manager.get_imagetool(0).slicer_area.get_current_value(0) == 0.25


def _thin_in_place(manager, node):
    manager._operations.submit(
        ThinOperation(mode="per_dim", factors={"x": 2}),
        {"data": Follow(node.uid)},
        placement="replace",
        destination=node.uid,
        output_name="thinned",
    )
    return manager._operations.graph.current_revision(node.uid)


@pytest.mark.usefixtures("_collect_qt_cycles_before_refit")
@pytest.mark.parametrize(
    ("promote", "auto", "reopen"),
    [
        (False, True, True),
        (False, False, True),
        (True, False, True),
        (True, False, False),
    ],
)
def test_gold_output_keeps_pasted_steps_across_restore(
    qtbot, manager_context, gold, tmp_path, monkeypatch, promote, auto, reopen
):
    from erlab.interactive.fermiedge import GoldTool

    path = tmp_path / "gold.itws"
    with manager_context() as manager:
        source = manager.add_imagetool(
            itool(gold, manager=False, execute=False), show=False
        )
        tool = GoldTool(gold.copy(deep=True), data_name="scan")
        editor = add_source_childtool(manager, tool, source, show=False)
        tool.params_poly.widgets["Degree"].setValue(2)
        tool.params_edge.widgets["# CPU"].setValue(1)
        tool.params_poly.widgets["Shift coords"].setChecked(False)
        tool.params_roi.modify_roi(x0=-13.5, x1=13.5, y0=-0.204, y1=0.276)
        tool.perform_edge_fit()
        qtbot.wait_until(lambda: tool.result is not None, timeout=20000)
        tool.open_itool()
        tool.open_edge_itool()
        corrected, edge = manager._child_node(editor)._childtool_indices
        select_child_tool(manager, corrected)
        manager._provenance_edit_controller.paste_steps(
            SelectedSteps.from_program(
                script(
                    IselOperation(kwargs={"alpha": slice(0, 4)}),
                    GaussianFilterOperation(sigma={"eV": 0.03}),
                    start_label="Select and smooth the corrected spectrum",
                    active_name="smoothed",
                )
            )
        )
        node = manager._child_node(corrected)
        node._set_source_auto_update(auto)

        def selected(data):
            return erlab.analysis.image.gaussian_filter(
                data.isel(alpha=slice(0, 4)), sigma={"eV": 0.03}
            )

        expected = selected(tool.corrected)
        xr.testing.assert_identical(node.slicer_area.displayed_data, expected)
        graph = manager._operations.graph
        revision = graph.current_revision(corrected)
        fit = graph.current_revision(editor)
        if promote:
            manager.promote_child_imagetool(corrected)

        def reopen_result():
            controller = manager._workspace_controller
            controller.saving._save_workspace_document(path)
            assert controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            result = manager._node_for_target(corrected)
            result.show()
            manager._child_node(editor).show()
            restored = manager.get_childtool(editor)
            qtbot.wait_until(lambda: restored.result is not None)
            controller._drain_workspace_deferred_events()
            return manager._operations.graph, result, restored

        monkeypatch.setattr(
            QtWidgets.QInputDialog, "getText", lambda *a, **kw: ("reference", True)
        )

        def check_export(data):
            code = copy_full_code_for_uid(monkeypatch, manager, corrected)
            actual = _exec_generated_code(code, {"reference": gold.copy(deep=True)})
            xr.testing.assert_identical(actual["smoothed"], data)

        if reopen:
            graph, node, tool = reopen_result()
        else:
            node = manager._node_for_target(corrected)
            node.show()
        assert graph.current_revision(corrected) == revision
        assert not graph.is_stale(corrected)
        assert graph.entry(corrected).auto == auto
        xr.testing.assert_identical(node.slicer_area.displayed_data, expected)
        assert tool._output_imagetool_target("goldtool.corrected") == corrected

        tool.params_poly.widgets["Shift coords"].click()
        updated = selected(tool.corrected)
        assert updated.sizes["eV"] > expected.sizes["eV"]
        if auto:
            qtbot.wait_until(lambda: graph.current_revision(corrected) != revision)
        else:
            if reopen:
                graph, node, _ = reopen_result()
            assert graph.is_stale(corrected)
            assert graph.current_revision(corrected) == revision
            xr.testing.assert_identical(node.slicer_area.displayed_data, expected)
            check_export(expected)
            graph.refresh(corrected)
        xr.testing.assert_identical(node.slicer_area.displayed_data, updated)
        check_export(updated)
        assert graph.current_revision(editor) == fit
        assert not graph.is_stale(edge)
        assert not graph.is_stale(corrected)


@pytest.mark.parametrize("accept", [False, True])
def test_salvage_requires_consent_and_a_new_file(
    qtbot, manager_context, tmp_path, monkeypatch, accept
):
    original = tmp_path / "damaged.itws"
    recovered = tmp_path / "recovered.itws"
    scan = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        dims=("x", "y"),
        coords={"hv": 21.2, "sample temperature": ("y", np.arange(5.0))},
        name="scan",
    )
    with manager_context() as manager:
        for data in (scan, scan + 1):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        manager._workspace_controller.saving._save_workspace_document(original)
    missing = _current_workspace_payload_path(original, "1")
    with h5py.File(original, "r+") as file:
        del file[missing][_persistence_constants.ITOOL_DATA_NAME]
    before = original.read_bytes()
    with pytest.raises(ValueError, match="no valid committed generation"):
        workspace_arrays._read_workspace_header(original)
    with manager_context() as manager:
        controller = manager._workspace_controller
        loader = controller.loading
        manager.add_imagetool(itool(scan + 2, manager=False, execute=False), show=False)
        prompts = []

        def confirm(*args):
            prompts.append(args)
            return (
                QtWidgets.QMessageBox.StandardButton.Yes
                if accept
                else QtWidgets.QMessageBox.StandardButton.Cancel
            )

        monkeypatch.setattr(QtWidgets.QMessageBox, "question", confirm)
        assert (
            loader._load_workspace_file(
                original, replace=True, associate=True, mark_dirty=False, select=False
            )
            == accept
        )
        assert len(prompts) == 1
        assert manager.ntools == 1
        (root,) = manager._tool_graph.root_wrappers.values()
        xr.testing.assert_identical(
            root.current_source_data(), scan if accept else scan + 2
        )
        if accept:
            assert manager._workspace_state.save_as_only
            with pytest.raises(ValueError, match="different file"):
                controller.saving._save_workspace_document(original)
            monkeypatch.setattr(
                controller, "_workspace_save_dialog", lambda **kwargs: str(recovered)
            )
            assert _request_workspace_save_and_wait(qtbot, manager)
            assert loader._load_workspace_file(
                recovered, replace=True, associate=True, mark_dirty=False, select=False
            )
            assert not manager._workspace_state.save_as_only
            (root,) = manager._tool_graph.root_wrappers.values()
            xr.testing.assert_identical(root.current_source_data(), scan)
        else:
            assert manager.workspace_path is None
    assert original.read_bytes() == before


def test_partial_load_preserves_original_for_recovery(
    qtbot, manager_context, tmp_path, monkeypatch
):
    original = tmp_path / "complete.itws"
    copy = tmp_path / "partial.itws"
    data = xr.DataArray(np.arange(20.0).reshape(5, 4))
    with manager_context() as manager:
        for offset in (0, 1):
            manager.add_imagetool(
                itool(data + offset, manager=False, execute=False), show=False
            )
        manager._workspace_controller.saving._save_workspace_document(original)
    before = original.read_bytes()
    with manager_context() as manager:
        controller = manager._workspace_controller
        loader = controller.loading
        load = loader._load_workspace_imagetool_dataset

        def unavailable(ds, **kwargs):
            if kwargs["node_path"] == "1":
                raise ValueError("Unable to restore this window")
            return load(ds, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(loader, "_load_workspace_imagetool_dataset", unavailable)
            patch.setattr(loader, "_show_skipped_workspace_node_warning", lambda: None)
            assert loader._load_workspace_file(
                original, replace=True, associate=True, mark_dirty=False, select=False
            )
        assert manager.ntools == 1
        assert manager._workspace_state.save_as_only
        with pytest.raises(ValueError, match="different file"):
            controller.saving._save_workspace_document(original)
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **kwargs: str(copy)
        )
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert not manager._workspace_state.save_as_only
        assert len(_current_workspace_manifest(copy)["nodes"]) == 1
    assert original.read_bytes() == before


@pytest.mark.parametrize(
    "damage",
    [
        "coordinate-link",
        "window-array",
        "window-coordinate-link",
        "window-axis",
        "window-private-axis",
    ],
)
def test_recovery_keeps_complete_windows_after_cleanup(
    qtbot, manager_context, tmp_path, monkeypatch, damage
):
    path = tmp_path / "recover.itws"
    scan = xr.DataArray(
        np.arange(48.0).reshape(12, 4),
        dims=("x", "y"),
        coords={"hv": 21.2, "temperature": ("y", [25.0, 30.0, 35.0, 40.0])},
    )
    if damage == "window-private-axis":
        # Both axes have the same length, so a misplaced coordinate can look valid.
        scan = scan.isel(x=slice(4)).rename(temperature="sample temperature")
    with manager_context() as manager:
        controller = manager._workspace_controller
        for data in (scan + 1, scan):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        controller.saving._save_workspace_document(path)
        node = manager._node_for_target(1)
        node.slicer_area.replace_source_data(scan + 2)
        if damage == "coordinate-link":
            result = _thin_in_place(manager, node)
            original, _ = manager._operations.graph.recorded_lineage(result)
        controller.saving._save_workspace_document(path)

    payload = _current_workspace_payload_path(path, "1")
    with h5py.File(path, "r+") as file:
        key = _persistence_constants.ITOOL_DATA_NAME
        if damage == "coordinate-link":
            checkpoint = workspace_store.WorkspaceStore.object_path(
                f"revision-{original.revision_id}"
            )
            del file[checkpoint][key].attrs["coordinates"]
        elif damage == "window-coordinate-link":
            del file[payload][key].attrs["coordinates"]
        elif damage == "window-axis":
            del file[payload]["x"]
        elif damage == "window-private-axis":
            from erlab.utils import _netcdf

            attrs = file[payload][key].attrs
            coords = json.loads(attrs[_netcdf.PRIVATE_COORDS_ATTR])
            coords[0]["dims"] = ["x"]
            attrs[_netcdf.PRIVATE_COORDS_ATTR] = json.dumps(coords)
        else:
            del file[payload][key]

    before = path.read_bytes()
    recovered = tmp_path / "copy.itws"
    with manager_context() as manager:
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager._workspace_state.save_as_only
        assert manager._workspace_state.degraded_reasons
        assert manager.ntools == 2
        xr.testing.assert_equal(manager._node_for_target(1).current_public_data(), scan)
        manager._mark_workspace_layout_dirty()
        with pytest.raises(ValueError, match="different file"):
            controller.saving._save_workspace_document(path)
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **kwargs: str(recovered)
        )
        assert _request_workspace_save_and_wait(qtbot, manager)
        _wait_for_workspace_cleanup(qtbot, controller)
        assert controller.loading._load_workspace_file(
            recovered, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert not manager._workspace_state.save_as_only
        assert manager.ntools == 2
        xr.testing.assert_equal(manager._node_for_target(1).current_public_data(), scan)
    assert path.read_bytes() == before


def test_recovery_keeps_embedded_tool_coordinates(qtbot, manager_context, tmp_path):
    path = tmp_path / "tool.itws"
    scan = xr.DataArray(
        np.arange(24.0).reshape(6, 4),
        dims=("x", "y"),
        coords={"hv": 21.2, "temperature": ("y", [25.0, 30.0, 35.0, 40.0])},
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tool = _AddedTimeChildTool(scan)
        editor = add_source_childtool(manager, tool, 0, show=False)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        # A stale tool needs its own copy of the scan it received.
        manager._node_for_target(0).slicer_area.replace_source_data(scan + 2)
        qtbot.wait_until(lambda: tool.source_state == "stale")
        controller.saving._save_workspace_document(path)

    payload = _current_workspace_payload_path(path, f"0/childtools/{editor}")
    with h5py.File(path, "r+") as file:
        del file[payload][_persistence_constants.SAVED_TOOL_DATA_NAME].attrs[
            "coordinates"
        ]
        assert workspace_store.WorkspaceStore.read_generation(file).sequence == 1

    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager.get_childtool(editor)
        xr.testing.assert_identical(restored.tool_data, scan)


@pytest.mark.parametrize("damage", ["missing", "dataset", "link", "array", "metadata"])
def test_recovery_skips_generation_missing_a_graph_input(
    manager_context, tmp_path, damage
):
    path = tmp_path / "checkpoint.itws"
    data = xr.DataArray(np.arange(48.0).reshape(12, 4), dims=("x", "y"))
    with manager_context() as manager:
        controller = manager._workspace_controller
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        controller.saving._save_workspace_document(path)
        index = manager.add_imagetool(
            itool(data + 1, manager=False, execute=False), show=False
        )
        current = _thin_in_place(manager, manager._node_for_target(index))
        original, _ = manager._operations.graph.recorded_lineage(current)
        controller.saving._save_workspace_document(path)

    payload = _current_workspace_payload_path(path, "1")
    with h5py.File(path, "r+") as file:
        array = file[payload][_persistence_constants.ITOOL_DATA_NAME][()]
        key = workspace_store.WorkspaceStore.object_path(
            f"revision-{original.revision_id}"
        )
        if damage == "array":
            del file[key][_persistence_constants.ITOOL_DATA_NAME]
        elif damage == "metadata":
            del file[key].attrs["revision_data_name"]
        else:
            del file[key]
        if damage == "dataset":
            file[key] = 0
        elif damage == "link":
            file[key] = h5py.SoftLink(
                f"/{_persistence_constants.WORKSPACE_OBJECTS_GROUP}"
            )
    with manager_context() as manager:
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager.ntools == 1
        xr.testing.assert_equal(manager._node_for_target(0).current_public_data(), data)
    # The newer generation still has a usable image even without its graph input.
    with workspace_store.WorkspaceStore(path) as store:
        store.collect_garbage(max_objects=1000)
        with store.read_session() as file:
            np.testing.assert_array_equal(
                file[payload][_persistence_constants.ITOOL_DATA_NAME][()], array
            )
            assert len(file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]) == 2


@pytest.mark.parametrize("during_save", [False, True])
def test_display_save_tracks_graph_reader_changes(
    qtbot, manager_context, tmp_path, monkeypatch, during_save
):
    path = tmp_path / "readers.itws"
    with manager_context() as manager:
        controller = manager._workspace_controller
        data = xr.DataArray(np.arange(48.0).reshape(12, 4), dims=("x", "y"))
        index = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=True
        )
        node = manager._node_for_target(index)
        middle = _thin_in_place(manager, node)
        _thin_in_place(manager, node)
        graph = manager._operations.graph
        monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **_: str(path))
        with monkeypatch.context() as patch:
            if during_save:
                start = controller._start_workspace_save_worker

                def after_snapshot(*args, **kwargs):
                    graph.retain_inputs(manager, [middle])
                    return start(*args, **kwargs)

                patch.setattr(
                    controller, "_start_workspace_save_worker", after_snapshot
                )
            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)

        def save_and_check():
            manager.resize(manager.width() + 25, manager.height() + 25)
            manager._mark_workspace_layout_dirty()
            assert _request_workspace_save_and_wait(qtbot, manager)
            _wait_for_workspace_cleanup(qtbot, controller)
            manifest = controller._workspace_store.current_generation().manifest
            assert {
                row["revision_id"]
                for row in manifest["provenance_revisions"]
                if row.get("checkpoint_object_id")
            } == graph.checkpoint_ids

        if not during_save:
            assert middle not in graph.checkpoint_ids
            graph.retain_inputs(manager, [middle])
        assert middle in graph.checkpoint_ids
        save_and_check()
        graph.retain_inputs(manager, ())
        assert middle not in graph.checkpoint_ids
        save_and_check()


@pytest.mark.parametrize("when", ["snapshot", "dialog"])
def test_save_aborts_if_document_changes_during_capture(
    visible_workspace, monkeypatch, when
):
    manager, node, path = visible_workspace
    controller = manager._workspace_controller
    previous = path.read_bytes()
    node.hide()
    if when == "dialog":
        owner, method = controller, "_workspace_save_dialog"
        save = controller.save_as
    else:
        owner, method = controller.saving, "_workspace_save_snapshot"
        save = controller.save
    capture = getattr(owner, method)

    def change_document(*args, **kwargs):
        result = capture(*args, **kwargs)
        manager._workspace_state.advance_document_identity()
        return result

    errors = []
    monkeypatch.setattr(owner, method, change_document)
    monkeypatch.setattr(
        manager, "_show_operation_error", lambda *args: errors.append(args)
    )
    finished = []
    assert not save(on_finished=finished.append)
    assert finished == [False]
    assert len(errors) == 1
    assert not manager._workspace_state.save_in_progress
    assert controller._background_save_worker is None
    assert path.read_bytes() == previous


@pytest.mark.parametrize("action", ["save", "save_as", "compact", "status"])
def test_save_blocks_document_switch(
    qtbot, tmp_path, manager_context, monkeypatch, action
):
    first, second = tmp_path / "first.itws", tmp_path / "second.itws"
    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    for path, values in ((first, data), (second, data + 50)):
        with manager_context() as manager:
            manager.add_imagetool(
                itool(values, manager=False, execute=False), show=False
            )
            manager._workspace_controller.saving._save_workspace_document(path)

    other = second.read_bytes()
    with manager_context() as manager:
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            first, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(0)
        node.note = "Selected"
        manager._mark_node_state_dirty(node.uid)
        opened = []

        def switch_document():
            opened.append(manager.open_recent_workspace(second))

        if action == "status":

            def on_status(_message):
                manager._status_bar.messageChanged.disconnect(on_status)
                switch_document()

            manager._status_bar.messageChanged.connect(on_status)
            monkeypatch.setattr(
                controller, "_dirty_workspace_save_choice", lambda *_: "discard"
            )
        else:
            QtCore.QTimer.singleShot(0, switch_document)
        destination = first
        if action == "save_as":
            destination = tmp_path / "copy.itws"

            def save_dialog(**kwargs):
                QtWidgets.QApplication.processEvents()
                return str(destination)

            monkeypatch.setattr(controller, "_workspace_save_dialog", save_dialog)
            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        elif action == "compact":
            store = controller._workspace_store
            workspace_store.WorkspaceStore.pin_serialized_reader(
                workspace_id=store.workspace_id,
                path=first,
                object_id=store.current_generation().manifest["nodes"][0][
                    "payload_object_id"
                ],
                legacy_group_path=None,
            )

            def confirm(parent):
                QtWidgets.QApplication.processEvents()
                return True

            monkeypatch.setattr(
                controller, "_confirm_compaction_with_exported_readers", confirm
            )
            assert controller.compact_workspace()
        else:
            assert _request_workspace_save_and_wait(qtbot, manager)
        assert opened == [False]
        assert controller._workspace_store.path == destination.resolve()
        assert not manager._workspace_state.save_in_progress
    assert second.read_bytes() == other
    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            destination, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager._node_for_target(0).note == "Selected"
        xr.testing.assert_equal(manager._node_for_target(0).current_public_data(), data)


@pytest.mark.parametrize("field", ["itool_state", "erlab_version"])
def test_show_saves_normalized_window_attributes(
    qtbot, tmp_path, manager_context, monkeypatch, field
):
    path = tmp_path / "normalized.itws"
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        coords={"x": np.arange(3.0), "y": np.arange(4.0)},
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True), show=False
        )
        manager._workspace_controller.saving._save_workspace_document(path)
    with _edit_current_workspace_payload_attrs(path) as attrs:
        assert not json.loads(attrs["itool_window_state"])["visible"]
        if field == "erlab_version":
            attrs[field] = "3.29.1"
        else:
            # First show snaps the cursor back to a sample.
            state = json.loads(attrs[field])
            state["slice"]["snap_to_data"] = True
            state["slice"]["values"][0][0] = 1.25
            attrs[field] = json.dumps(state)
        original = attrs[field]

    with manager_context() as manager:
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(0)
        assert node.pending_workspace_memory_payload is not None
        node.show()
        qtbot.wait_until(lambda: manager.is_workspace_modified)
        assert _request_workspace_save_and_wait(qtbot, manager)
        updated = _current_workspace_payload_attrs(path)
        assert updated[field] != original
        assert updated["itool_state"] == json.dumps(node.slicer_area.state)
        assert updated["erlab_version"] == str(erlab.__version__)
        assert json.loads(updated["itool_window_state"])["visible"]

        def unexpected(*args, **kwargs):
            raise AssertionError("A later hide serialized the normalized workspace")

        monkeypatch.setattr(
            controller.saving, "_workspace_generation_save_snapshot", unexpected
        )
        node.hide()
        qtbot.wait_until(lambda: manager.is_workspace_modified)
        assert _request_workspace_save_and_wait(qtbot, manager)


def test_hiding_window_keeps_metadata_editor_layout(qtbot, visible_workspace):
    manager, node, path = visible_workspace
    node.hide()
    qtbot.wait_until(lambda: manager.is_workspace_modified)
    manager._metadata_editor.set_column_width(None, 237)
    assert _request_workspace_save_and_wait(qtbot, manager)

    # Only the Manager window and splitters belong in the display table.
    layout = _current_workspace_manifest(path)["manager_layout"]
    assert layout["metadata_editor"]["data_column_width"] == 237
    attrs = _current_workspace_payload_attrs(path)
    assert not json.loads(attrs["itool_window_state"])["visible"]


def test_failed_reader_rebind_keeps_full_save_dirty(
    qtbot, visible_workspace, monkeypatch
):
    manager, node, path = visible_workspace
    controller = manager._workspace_controller
    store = controller._workspace_store
    node.note = "Saved"
    manager._mark_node_state_dirty(node.uid)
    errors = []

    def fail_rebind(*args, **kwargs):
        raise workspace_controller._WorkspacePostSaveBindingError("reader unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(
            controller, "_rebind_imported_workspace_imagetools_after_save", fail_rebind
        )
        patch.setattr(
            controller, "_show_workspace_post_save_binding_error", errors.append
        )
        assert not _request_workspace_save_and_wait(qtbot, manager)
    assert errors == [path.resolve()]
    assert manager.is_workspace_modified
    assert _current_workspace_payload_attrs(path)["manager_node_note"] == "Saved"
    saved = store.current_generation()
    assert _request_workspace_save_and_wait(qtbot, manager)
    assert not manager.is_workspace_modified
    assert store.current_generation() == saved


def test_hide_keeps_link_and_skips_unrelated_file_reader(
    qtbot, manager_context, tmp_path, monkeypatch
):
    path = tmp_path / "linked.itws"
    external = tmp_path / "external.h5"
    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    data.to_dataset(name="data").to_netcdf(
        external, group="0/imagetool", engine="h5netcdf"
    )
    with manager_context() as manager:
        controller = manager._workspace_controller
        source = _open_external_file_backed_hdf5_imagetool_data(external)
        for array in (data + 1, source):
            manager.add_imagetool(itool(array, manager=False, execute=False), show=True)
        manager.link_imagetools(0, 1, link_colors=False)
        monkeypatch.setattr(controller, "_workspace_save_dialog", lambda **_: str(path))
        assert _request_workspace_save_as_and_wait(qtbot, manager)
        _wait_for_workspace_cleanup(qtbot, controller)

        partner = manager.get_imagetool(1).slicer_area
        assert partner._data_resource_close_callback() is not None
        assert str(external.resolve()) in workspace_arrays.dataarray_source_paths(
            partner._data
        )
        manager._node_for_target(0).hide()
        qtbot.wait_until(lambda: manager.is_workspace_modified)
        with monkeypatch.context() as patch:

            def unexpected(*args, **kwargs):
                raise AssertionError("A display save inspected unrelated data")

            patch.setattr(workspace_arrays, "dataarray_source_paths", unexpected)
            patch.setattr(
                controller.saving, "_workspace_generation_save_snapshot", unexpected
            )
            assert _request_workspace_save_and_wait(qtbot, manager)
        assert _compute_first_value(partner._data) == 0.0

    with manager_context() as restored:
        assert restored._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        hidden, visible = (restored._node_for_target(i) for i in (0, 1))
        assert hidden.imagetool is None
        assert visible.imagetool.isVisible()
        assert hidden.workspace_linked
        assert hidden.workspace_link_key == visible.workspace_link_key
        hidden.show()
        np.testing.assert_array_equal(hidden.slicer_area._data, data + 1)
        np.testing.assert_array_equal(visible.slicer_area._data, data)


def test_display_save_keeps_later_visibility_on_same_window(
    qtbot, monkeypatch, visible_workspace
):
    manager, node, path = visible_workspace
    controller = manager._workspace_controller
    node.hide()
    qtbot.wait_until(lambda: manager.is_workspace_modified)
    drain = controller._drain_workspace_deferred_events
    results = []
    assert controller.save(on_finished=results.append)
    assert isinstance(
        controller._background_save_worker._snapshot, workspace_saving._DisplaySave
    )

    def show_during_completion():
        node.show()
        drain()

    with monkeypatch.context() as patch:
        patch.setattr(
            controller, "_drain_workspace_deferred_events", show_during_completion
        )
        qtbot.wait_until(lambda: bool(results))
    assert results == [True]
    assert not json.loads(_current_workspace_payload_attrs(path)["itool_window_state"])[
        "visible"
    ]
    assert manager.is_workspace_modified
    assert node.imagetool.isWindowModified()
    assert _request_workspace_save_and_wait(qtbot, manager)
    assert json.loads(_current_workspace_payload_attrs(path)["itool_window_state"])[
        "visible"
    ]
    assert not manager.is_workspace_modified


def test_queued_save_includes_note_added_during_display_save(qtbot, visible_workspace):
    manager, node, path = visible_workspace
    controller = manager._workspace_controller
    store = controller._workspace_store
    initial = store.current_generation()
    node.hide()
    qtbot.wait_until(lambda: manager.is_workspace_modified)
    results = []
    assert controller.save(on_finished=results.append)
    assert isinstance(
        controller._background_save_worker._snapshot, workspace_saving._DisplaySave
    )
    node.note = "Updated during save"
    manager._mark_node_state_dirty(node.uid)
    assert not controller.save()

    qtbot.wait_until(lambda: results == [True] and not manager.is_workspace_modified)
    _wait_for_workspace_cleanup(qtbot, controller)
    hidden, edited = store.generations()
    assert hidden.sequence == initial.sequence + 1
    assert edited.sequence == hidden.sequence + 1
    hidden_attrs = workspace_format._restore_workspace_manifest_attrs(
        hidden.manifest["nodes"][0]["payload_attrs"]
    )
    assert not hidden_attrs.get("manager_node_note")
    assert not json.loads(hidden_attrs["itool_window_state"])["visible"]
    attrs = _current_workspace_payload_attrs(path)
    assert attrs["manager_node_note"] == node.note
    assert not json.loads(attrs["itool_window_state"])["visible"]
    assert not node.imagetool.isWindowModified()


def test_queued_reverted_edit_keeps_cleanup_from_previous_save(
    qtbot, visible_workspace
):
    manager, node, _ = visible_workspace
    controller = manager._workspace_controller
    store = controller._workspace_store
    node.note = "Retained"
    manager._mark_node_state_dirty(node.uid)
    assert _request_workspace_save_and_wait(qtbot, manager)
    _wait_for_workspace_cleanup(qtbot, controller)
    saved = store.current_generation()

    # The first display save retires a different body. The queued save has
    # nothing to publish, but the first save still needs cleanup.
    node.hide()
    qtbot.wait_until(lambda: manager.is_workspace_modified)
    assert controller.save()
    node.note = "Temporary"
    manager._mark_node_state_dirty(node.uid)
    node.note = "Retained"
    manager._mark_node_state_dirty(node.uid)
    assert not controller.save()
    qtbot.wait_until(lambda: not manager.is_workspace_modified)
    _wait_for_workspace_cleanup(qtbot, controller)
    assert [commit.sequence for commit in store.generations()] == [
        saved.sequence,
        saved.sequence + 1,
    ]


@pytest.mark.parametrize("failure", ["stage", "flush", "fsync"])
def test_display_failure_preserves_edits_and_retries_once(
    qtbot, monkeypatch, visible_workspace, failure
):
    manager, node, path = visible_workspace
    controller = manager._workspace_controller
    store = controller._workspace_store
    # The third commit must retire a different body, even on a matching retry.
    node.note = "Retained"
    manager._mark_node_state_dirty(node.uid)
    assert _request_workspace_save_and_wait(qtbot, manager)
    _wait_for_workspace_cleanup(qtbot, controller)
    initial = store.current_generation()
    trust = manager._workspace_state.code_trust
    errors = []
    monkeypatch.setattr(manager, "_show_workspace_save_worker_error", errors.append)
    node.hide()
    qtbot.wait_until(lambda: manager.is_workspace_modified)
    flush = store.flush

    def fail_flush(*, durable=False):
        if failure == ("flush" if durable else "stage"):
            raise OSError(errno.EIO, "injected flush failure")
        flush(durable=durable)

    sync = os.fsync
    synced = []

    def sync_workspace(fd):
        if os.path.samestat(os.fstat(fd), path.stat()):
            if not errors and failure == "fsync":
                raise OSError(errno.EIO, "injected flush failure")
            synced.append(fd)
        sync(fd)

    monkeypatch.setattr(os, "fsync", sync_workspace)
    with monkeypatch.context() as patch:
        patch.setattr(store, "flush", fail_flush)
        assert not _request_workspace_save_and_wait(qtbot, manager)
    assert len(errors) == 1
    assert "injected flush failure" in errors[0].traceback_text
    assert manager.is_workspace_modified
    assert manager._workspace_state.saved_manifest == initial.manifest
    assert manager._workspace_state.code_trust is trust
    with store.read_session() as file:
        assert not len(file[_persistence_constants.WORKSPACE_STAGING_GROUP])
    assert store.current_generation().sequence == initial.sequence + int(
        failure != "stage"
    )
    synced.clear()
    assert _request_workspace_save_and_wait(qtbot, manager)
    _wait_for_workspace_cleanup(qtbot, controller)
    assert synced
    assert not manager.is_workspace_modified
    assert [item.sequence for item in store.generations()] == [
        initial.sequence,
        initial.sequence + 1,
    ]
    assert not json.loads(_current_workspace_payload_attrs(path)["itool_window_state"])[
        "visible"
    ]
    node.show()
    qtbot.wait_until(lambda: manager.is_workspace_modified)
    assert _request_workspace_save_and_wait(qtbot, manager)
    assert len(errors) == 1


def test_display_save_reuses_independent_recovery_copies(
    qtbot, visible_workspace, monkeypatch
):
    manager, node, path = visible_workspace
    controller = manager._workspace_controller
    store = controller._workspace_store
    original = store.current_generation()
    with store.read_session() as file:
        payload = file[original.manifest["nodes"][0]["payload_path"]]
        assert "itool_window_state" not in payload.attrs

    def unexpected(*args, **kwargs):
        raise AssertionError("A display save touched unchanged workspace content")

    monkeypatch.setattr(controller, "_schedule_workspace_gc", unexpected)
    monkeypatch.setattr(
        controller.saving, "_workspace_generation_save_snapshot", unexpected
    )
    monkeypatch.setattr(controller, "_imported_workspace_backing_snapshot", unexpected)
    addresses = []
    for change in (node.hide, node.show, node.hide, node.show):
        change()
        qtbot.wait_until(lambda: manager.is_workspace_modified)
        with monkeypatch.context() as patch:
            if addresses:
                patch.setattr(store, "_body_bytes", unexpected)
            assert _request_workspace_save_and_wait(qtbot, manager)
        previous, current = store.generations()
        assert current.sequence == previous.sequence + 1
        assert current.manifest == manager._workspace_state.saved_manifest
        assert (
            current.manifest["operation_graph"] == original.manifest["operation_graph"]
        )
        with store.read_session() as file:
            groups = file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
            assert len(groups) == 2
            first, last = (groups[name]["body"] for name in sorted(groups))
            assert first.id != last.id
            addresses.append(h5py.h5o.get_info(last.id).addr)
    assert addresses[:2] == addresses[2:]

    node.hide()
    node.show()
    qtbot.wait_until(lambda: manager.is_workspace_modified)
    before = path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(store, "write_session", unexpected)
        assert _request_workspace_save_and_wait(qtbot, manager)
    assert store.current_generation() == current
    assert path.read_bytes() == before


def test_manager_workspace_save_collects_old_generations_in_background(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "generation-gc.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()
        first_object_id = next(
            iter(
                workspace_store.WorkspaceStore.manifest_object_ids(
                    _current_workspace_manifest(fname)
                )
            )
        )

        for offset in (10, 20):
            root.slicer_area.replace_source_data(
                data + offset,
                auto_compute=False,
                emit_edited=True,
            )
            assert _request_workspace_save_and_wait(qtbot, manager)
            qtbot.wait_until(
                lambda: (
                    manager._workspace_controller._workspace_gc_worker is None
                    and not manager._workspace_controller._workspace_gc_requested
                ),
                timeout=5000,
            )

        store = manager._workspace_controller._workspace_store
        assert store is not None
        assert len(store.generations()) == 2
        with store.read_session() as h5_file:
            object_group = h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]
            assert first_object_id not in object_group
            assert len(object_group) == 2


def test_manager_workspace_save_snapshot_uses_compression_override(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        manager._set_workspace_option_overrides(
            {"io/workspace/compression": "blosclz3"}
        )
        assert (
            manager._workspace_controller.saving._workspace_compression_mode()
            == "blosclz3"
        )
        manifest, _, _ = manager._workspace_controller.saving._workspace_manifest()
        assert "delta_save_count" not in manifest
        assert "estimated_obsolete_bytes" not in manifest

        snapshot = manager._workspace_controller.saving._workspace_save_snapshot(
            tmp_path / "snapshot.itws"
        )
        try:
            assert snapshot.compression_mode == "blosclz3"
        finally:
            snapshot.close()


def test_workspace_save_worker_start_and_finish_error_branches(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class Snapshot:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    with manager_context() as manager, monkeypatch.context() as worker_patch:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        controller = manager._workspace_controller

        start_errors: list[str] = []
        snapshot = Snapshot()
        worker_patch.setattr(
            workspace_controller.QtCore.QThreadPool,
            "globalInstance",
            staticmethod(lambda: None),
        )
        assert not controller._start_workspace_save_worker(
            tmp_path / "none.itws",
            typing.cast("workspace_saving._WorkspaceSaveSnapshot", snapshot),
            on_finished=lambda *_args: None,
            on_start_error=lambda: start_errors.append("none"),
        )
        assert snapshot.closed
        assert start_errors == ["none"]

        class RaisingPool:
            def start(self, _worker) -> None:
                raise RuntimeError("cannot start")

        snapshot = Snapshot()
        worker_patch.setattr(
            workspace_controller.QtCore.QThreadPool,
            "globalInstance",
            staticmethod(lambda: RaisingPool()),
        )
        assert not controller._start_workspace_save_worker(
            tmp_path / "raise.itws",
            typing.cast("workspace_saving._WorkspaceSaveSnapshot", snapshot),
            on_finished=lambda *_args: None,
            on_start_error=lambda: start_errors.append("raise"),
        )
        assert snapshot.closed
        assert start_errors == ["none", "raise"]
        assert not manager._workspace_state.save_in_progress
        assert controller._background_save_worker is None
        assert controller._background_save_receiver is None

        class RecordingPool:
            def __init__(self) -> None:
                self.worker = None

            def start(self, worker) -> None:
                self.worker = worker

        errors: list[tuple[str, str]] = []
        status_messages: list[tuple[typing.Any, ...]] = []
        pool = RecordingPool()
        worker_patch.setattr(
            workspace_controller.QtCore.QThreadPool,
            "globalInstance",
            staticmethod(lambda: pool),
        )
        worker_patch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: errors.append((title, text)),
        )
        worker_patch.setattr(
            manager._status_bar,
            "showMessage",
            lambda *args: status_messages.append(args),
        )
        assert controller._start_workspace_save_worker(
            tmp_path / "finish.itws",
            typing.cast("workspace_saving._WorkspaceSaveSnapshot", Snapshot()),
            on_finished=lambda *_args: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        assert pool.worker is not None
        pool.worker.signals.waiting.emit()
        assert len(status_messages) == 1
        pool.worker.signals.finished.emit(0.1, None)
        assert errors == [
            (
                "Error while saving workspace",
                "An error occurred while saving the workspace file.",
            )
        ]
        assert not manager._workspace_state.save_in_progress
        pool.worker.signals.waiting.emit()
        pool.worker.signals.finished.emit(0.2, None)
        assert len(status_messages) == 1
        assert len(errors) == 1


def test_background_workspace_save_finish_branches(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        controller = manager._workspace_controller
        workspace_path = tmp_path / "queued.itws"
        manager._workspace_state.path = workspace_path
        manager._workspace_state.dirty_state.add("uid")
        controller._background_save_requested = True

        queued_callbacks: list[Callable[[], None]] = []
        finished: list[bool] = []
        monkeypatch.setattr(
            controller,
            "_finish_workspace_save_result",
            lambda **_kwargs: True,
        )
        monkeypatch.setattr(
            controller,
            "_current_workspace_document_path",
            lambda: workspace_path,
        )
        monkeypatch.setattr(
            workspace_controller.QtCore.QTimer,
            "singleShot",
            staticmethod(lambda _delay, callback: queued_callbacks.append(callback)),
        )
        controller._finish_background_workspace_save(
            document_id=manager._workspace_state.document_id,
            workspace_path=workspace_path,
            snapshot=_workspace_save_test_snapshot(manager),
            worker_elapsed=0.1,
            error=None,
            origin=None,
            snapshot_elapsed=0.0,
            started_at=time.perf_counter(),
            restore_focus=False,
            on_finished=finished.append,
        )
        assert len(queued_callbacks) == 1
        assert finished == [True]
        assert not controller._background_save_requested

        errors: list[tuple[str, str]] = []
        finished.clear()
        monkeypatch.setattr(
            controller,
            "_finish_workspace_save_result",
            lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: errors.append((title, text)),
        )
        controller._finish_background_workspace_save(
            document_id=manager._workspace_state.document_id,
            workspace_path=workspace_path,
            snapshot=_workspace_save_test_snapshot(manager),
            worker_elapsed=0.1,
            error=None,
            origin=None,
            snapshot_elapsed=0.0,
            started_at=time.perf_counter(),
            restore_focus=False,
            on_finished=finished.append,
        )
        assert finished == [False]
        assert errors == [
            (
                "Error while saving workspace",
                "An error occurred while saving the workspace file.",
            )
        ]


def test_workspace_save_and_save_as_error_continuation_branches(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    def snapshot(generation: int = 0) -> workspace_saving._WorkspaceSaveSnapshot:
        return workspace_saving._WorkspaceSaveSnapshot(
            generation=generation,
            generation_plan=workspace_storage._WorkspaceGenerationPlan(
                manifest={"schema_version": 5, "nodes": [], "loader_state": {}},
                objects=(),
            ),
            compression_mode="none",
            trusted_lineage=True,
        )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(9, dtype=float).reshape(3, 3), dims=("x", "y"))
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid
        controller = manager._workspace_controller

        finished: list[bool] = []
        manager._workspace_state.save_in_progress = True
        assert not controller.save_as(native=False, on_finished=finished.append)
        assert finished == [False]
        manager._workspace_state.save_in_progress = False

        warnings: list[bool] = []
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: tmp_path / "bad.txt",
        )
        monkeypatch.setattr(
            workspace_controller,
            "_show_itws_workspace_warning",
            lambda _parent: warnings.append(True),
        )
        finished.clear()
        assert not controller.save_as(native=False, on_finished=finished.append)
        assert warnings == [True]
        assert finished == [False]

        errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            manager,
            "_show_operation_error",
            lambda title, text: errors.append((title, text)),
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: tmp_path / "save.itws",
        )
        monkeypatch.setattr(
            controller.saving,
            "_workspace_generation_save_snapshot",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        finished.clear()
        assert not controller.save_as(native=False, on_finished=finished.append)
        assert finished == [False]
        assert errors[-1] == (
            "Error while saving workspace",
            "An error occurred while saving the workspace file.",
        )

        monkeypatch.setattr(
            controller.saving,
            "_workspace_generation_save_snapshot",
            lambda generation, **_kwargs: snapshot(generation),
        )
        worker_errors: list[workspace_saving._WorkspaceSaveError] = []
        monkeypatch.setattr(
            manager, "_show_workspace_save_worker_error", worker_errors.append
        )

        def _fail_worker(_fname, _snapshot, *, on_finished, on_start_error=None):
            del on_start_error
            on_finished(
                0.1,
                workspace_saving._WorkspaceSaveError("write failed"),
            )
            return True

        monkeypatch.setattr(controller, "_start_workspace_save_worker", _fail_worker)
        original_directory = str(tmp_path / "original")
        manager._recent_directory = original_directory
        finished.clear()
        assert controller.save_as(native=False, on_finished=finished.append)
        assert [error.traceback_text for error in worker_errors] == ["write failed"]
        assert finished == [False]
        assert manager._recent_directory == original_directory

        manager._workspace_controller._mark_workspace_clean()

        def _dirty_during_worker(
            _fname, _snapshot, *, on_finished, on_start_error=None
        ):
            del on_start_error
            manager._workspace_controller._mark_node_state_dirty(uid)
            on_finished(0.1, None)
            return True

        monkeypatch.setattr(
            controller, "_start_workspace_save_worker", _dirty_during_worker
        )
        finished.clear()
        assert controller.save_as(native=False, on_finished=finished.append)
        assert finished == [False]

        def _start_error_worker(_fname, _snapshot, *, on_finished, on_start_error=None):
            del on_finished
            if on_start_error is not None:
                on_start_error()
            return False

        monkeypatch.setattr(
            controller, "_start_workspace_save_worker", _start_error_worker
        )
        finished.clear()
        assert not controller.save_as(native=False, on_finished=finished.append)
        assert finished == [False]

        manager._workspace_state.path = tmp_path / "current.itws"
        monkeypatch.setattr(
            controller.saving, "_workspace_save_snapshot", lambda _path: snapshot()
        )
        finished.clear()
        assert not controller.save(on_finished=finished.append, restore_focus=False)
        assert finished == [False]


def test_workspace_save_completion_ignores_inactive_document(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        controller = manager._workspace_controller
        workspace_path = tmp_path / "stale-save.itws"
        manager._workspace_state.path = workspace_path.resolve()
        manager._workspace_state.mark_layout_dirty()

        snapshot = workspace_saving._WorkspaceSaveSnapshot(
            generation=manager._workspace_state.dirty_generation,
            generation_plan=workspace_storage._WorkspaceGenerationPlan(
                manifest={"schema_version": 5, "nodes": []},
                objects=(),
            ),
            compression_mode="none",
            trusted_lineage=True,
        )
        monkeypatch.setattr(
            controller.saving, "_workspace_save_snapshot", lambda _path: snapshot
        )
        recorded_recent: list[pathlib.Path] = []
        monkeypatch.setattr(
            controller, "_record_recent_workspace", recorded_recent.append
        )

        def _finish_after_document_change(
            _fname, _snapshot, *, on_finished, on_start_error=None
        ) -> bool:
            del on_start_error
            manager._workspace_state.advance_document_identity()
            manager._workspace_state.path = tmp_path / "replacement.itws"
            on_finished(0.1, None)
            return True

        monkeypatch.setattr(
            controller, "_start_workspace_save_worker", _finish_after_document_change
        )

        finished: list[bool] = []
        assert controller.save(on_finished=finished.append, restore_focus=False)

        assert finished == [False]
        assert manager.is_workspace_modified
        assert recorded_recent == []


def test_workspace_save_as_completion_ignores_inactive_document(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        controller = manager._workspace_controller
        target = tmp_path / "stale-save-as.itws"
        data = xr.DataArray(np.arange(9, dtype=float).reshape(3, 3), dims=("x", "y"))
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        manager._workspace_state.mark_layout_dirty()

        monkeypatch.setattr(
            manager._workspace_controller,
            "_workspace_save_dialog",
            lambda **_kwargs: target,
        )
        monkeypatch.setattr(
            controller.saving,
            "_workspace_generation_save_snapshot",
            lambda generation, **_kwargs: workspace_saving._WorkspaceSaveSnapshot(
                generation=generation,
                generation_plan=workspace_storage._WorkspaceGenerationPlan(
                    manifest={"schema_version": 5, "nodes": [], "loader_state": {}},
                    objects=(),
                ),
                compression_mode="none",
                trusted_lineage=True,
            ),
        )

        def _finish_after_document_change(
            _fname, _snapshot, *, on_finished, on_start_error=None
        ) -> bool:
            del on_start_error
            manager._workspace_state.advance_document_identity()
            on_finished(0.1, None)
            return True

        monkeypatch.setattr(
            controller, "_start_workspace_save_worker", _finish_after_document_change
        )

        finished: list[bool] = []
        assert controller.save_as(native=False, on_finished=finished.append)

        assert finished == [False]
        assert manager.workspace_path is None
        assert manager.is_workspace_modified


def test_manager_associate_loaded_legacy_workspace_uses_converted_store(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        converted = tmp_path / "converted.itws"
        converted_store = workspace_store.WorkspaceStore(converted, create=True)
        converted_store.close()
        manager._workspace_state.path = converted.resolve()

        monkeypatch.setattr(
            workspace_format,
            "_workspace_schema_requires_conversion",
            lambda _schema_version: True,
        )
        monkeypatch.setattr(
            manager._workspace_controller,
            "_save_legacy_workspace_as_current",
            lambda *_, **__: (str(converted), None),
        )

        manager._workspace_controller._associate_loaded_workspace_file(
            tmp_path / "legacy.itws",
            1,
            rebind_data=False,
        )

        assert manager._workspace_state.path == converted
        assert (
            manager._workspace_state.schema_version
            == workspace_format._current_workspace_schema_version()
        )


def test_manager_workspace_dirty_marker_not_saved_in_titles(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25).reshape((5, 5)), dims=["x", "y"], name="source"
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        root_uid = manager._tool_graph.root_wrappers[0].uid
        tool = DerivativeTool(root.slicer_area.displayed_data)
        tool_uid = add_source_childtool(manager, tool, 0, show=False)

        root.setWindowTitle("stale root title[*]")
        manager._tool_graph.root_wrappers[0].update_title()
        assert "stale root title" not in manager._tool_graph.root_wrappers[0].label_text
        assert "[*]" not in manager._tool_graph.root_wrappers[0].label_text

        root.setWindowTitle("stale root title[*]")
        tool.setWindowTitle("stale tool title[*]")
        manager._workspace_controller._set_node_window_modified(root_uid, True)
        manager._workspace_controller._set_node_window_modified(tool_uid, True)

        expect_title_placeholder = sys.platform != "darwin"
        assert ("[*]" in root.windowTitle()) is expect_title_placeholder
        assert ("[*]" in tool.windowTitle()) is expect_title_placeholder
        assert (
            root.windowTitle()
            == manager_widgets._window_title_with_modified_placeholder(
                manager._tool_graph.root_wrappers[0].label_text
            )
        )
        assert (
            tool.windowTitle()
            == manager_widgets._window_title_with_modified_placeholder(
                f"{tool.tool_name}: {tool._tool_display_name}"
            )
        )

        fname = tmp_path / "titles.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        root_title = _current_workspace_payload_attrs(fname)["itool_title"]
        tool_title = _current_workspace_payload_attrs(
            fname, f"0/childtools/{tool_uid}"
        )["tool_title"]

        assert "[*]" not in root_title
        assert "[*]" not in tool_title
        assert root_title == "source"


def test_manager_workspace_full_save_drops_empty_attr_name(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25).reshape((5, 5)),
            dims=["x", "y"],
            attrs={"": "dropped", "note": ""},
            name="data",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "empty-attr-name.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        assert "" in root.slicer_area._data.attrs
        with h5py.File(fname, "r") as h5_file:
            saved_attrs = h5_file[_current_workspace_payload_path(fname)][
                _persistence_constants.ITOOL_DATA_NAME
            ].attrs
            assert "" not in list(saved_attrs)
            assert saved_attrs["note"] == ""


def test_manager_workspace_stale_figure_preserves_nested_attrs(
    qtbot, tmp_path, manager_context
) -> None:
    from erlab.interactive._figurecomposer import (
        FigureComposerTool,
        FigureRecipeState,
        FigureSourceState,
    )
    from erlab.interactive.imagetool import ImageTool

    original = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        dims=("x", "y"),
        coords={"x": np.arange(4.0), "y": np.arange(5.0)},
        attrs={"nested": {"values": [1, 2, 3]}},
        name="source",
    )
    changed = original.copy(deep=True)
    changed.data = changed.values + 500
    path = tmp_path / "original.itws"
    copy_path = tmp_path / "copy.itws"

    with manager_context() as manager:
        controller = manager._workspace_controller
        root = ImageTool(original.copy(deep=True), _in_manager=True)
        manager.add_imagetool(root, show=False, uid="source")
        source = root.slicer_area._data
        script_input = manager._lineage_controller._script_input_for_node(
            manager._node_for_target("source")
        )
        assert script_input.node_snapshot_token is not None
        state = FigureSourceState.from_script_input(script_input).model_copy(
            update={"name": "primary"}
        )
        figure = FigureComposerTool(
            source,
            recipe=FigureRecipeState(sources=(state,), primary_source="primary"),
            source_data={"primary": source},
        )
        (duplicate,) = figure._document.duplicate_sources(("primary",))
        manager.add_figuretool(figure, show=False, uid="figure")

        def check(expected_root: xr.DataArray) -> None:
            root_node = manager._node_for_target("source")
            figure_node = manager._node_for_target("figure")
            root_node.show()
            figure_node.show()
            xr.testing.assert_identical(
                root_node.imagetool.slicer_area._data.compute(), expected_root
            )
            restored = figure_node.tool_window
            assert isinstance(restored, FigureComposerTool)
            assert set(restored.source_data()) == {"primary", duplicate}
            for payload in restored.source_data().values():
                xr.testing.assert_identical(payload.compute(), original)

        def reopen(filename) -> None:
            assert controller.loading._load_workspace_file(
                filename,
                replace=True,
                associate=True,
                mark_dirty=False,
                select=False,
            )
            assert not controller.loading._skipped_workspace_nodes

        controller.saving._save_workspace_document(path)
        reopen(path)
        check(original)
        manager._node_for_target("source").imagetool.slicer_area.replace_source_data(
            changed, auto_compute=False
        )
        qtbot.wait_until(
            lambda: (
                manager._node_for_target("source").snapshot_token_for_role(
                    script_input.data_role
                )
                != script_input.node_snapshot_token
            )
        )
        check(changed)

        controller.saving._save_workspace_document(path)
        reopen(path)
        check(changed)
        assert controller.compact_workspace()
        check(changed)
        controller.saving._save_workspace_document(copy_path)
        reopen(copy_path)
        check(changed)


def test_manager_workspace_full_save_roundtrips_non_native_data_attrs(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    rich_attr = _rich_workspace_attr_value()
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25).reshape((5, 5)),
            dims=["x", "y"],
            coords={
                "x": xr.DataArray(
                    np.arange(5),
                    dims=("x",),
                    attrs={"axis_config": rich_attr},
                ),
                "y": np.arange(5),
            },
            attrs={"Single Motor Scan": rich_attr},
            name="data",
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        live_rich_attr = root.slicer_area._data.attrs["Single Motor Scan"]
        live_axis_attr = root.slicer_area._data.coords["x"].attrs["axis_config"]

        fname = tmp_path / "rich-data-attrs.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        assert root.slicer_area._data.attrs["Single Motor Scan"] is live_rich_attr
        assert root.slicer_area._data.coords["x"].attrs["axis_config"] is live_axis_attr
        assert (
            _persistence_constants.WORKSPACE_ENCODED_ATTRS_ATTR
            not in root.slicer_area._data.attrs
        )
        with h5py.File(fname, "r") as h5_file:
            saved_data = h5_file[_current_workspace_payload_path(fname)][
                _persistence_constants.ITOOL_DATA_NAME
            ]
            assert "Single Motor Scan" not in saved_data.attrs
            assert (
                _persistence_constants.WORKSPACE_ENCODED_ATTRS_ATTR in saved_data.attrs
            )

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=False,
            mark_dirty=False,
            select=False,
        )
        loaded = manager.get_imagetool(0).slicer_area._data
        _assert_rich_workspace_attr(loaded.attrs["Single Motor Scan"])
        _assert_rich_workspace_attr(loaded.coords["x"].attrs["axis_config"])

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)
        opened = workspace_arrays.open_workspace_dataset(
            fname,
            _current_workspace_payload_path(fname),
            chunks=None,
        )
        try:
            restored = workspace_format._restore_workspace_dataset_attrs(opened)
            loaded = restored[_persistence_constants.ITOOL_DATA_NAME]
        finally:
            opened.close()
        _assert_rich_workspace_attr(loaded.attrs["Single Motor Scan"])
        _assert_rich_workspace_attr(loaded.coords["x"].attrs["axis_config"])


def test_manager_workspace_save_preserves_reordered_roots(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for value in range(3):
            data = xr.DataArray(
                np.full((5, 5), value), dims=["x", "y"], name=f"data_{value}"
            )
            root = itool(data, manager=False, execute=False)
            assert isinstance(root, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(root, show=False)

        fname = tmp_path / "ordered.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        model = manager.tree_view._model
        assert model.dropMimeData(
            model.mimeData([model.index(0, 0)]),
            QtCore.Qt.DropAction.MoveAction,
            model.rowCount(),
            0,
            QtCore.QModelIndex(),
        )
        assert manager._tool_graph.displayed_indices == [1, 2, 0]
        assert manager.is_workspace_modified
        assert _request_workspace_save_and_wait(qtbot, manager)

        manifest = _current_workspace_manifest(fname)
        assert manifest["root_order"] == [1, 2, 0]

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        loaded_order = [
            int(manager.get_imagetool(index).slicer_area._data.values[0, 0])
            for index in manager._tool_graph.displayed_indices
        ]
        assert loaded_order == [1, 2, 0]


def test_manager_workspace_child_save_shortcuts_use_background_save(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()
        calls: list[bool] = []

        def _fake_save(*, native: bool = True) -> bool:
            calls.append(native)
            return True

        monkeypatch.setattr(manager._workspace_controller, "save", _fake_save)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=True)
        root_shortcuts = root.findChildren(QtWidgets.QShortcut)
        root_save = [
            shortcut
            for shortcut in root_shortcuts
            if shortcut.objectName() == "managerWorkspaceSaveShortcut"
        ]
        assert len(root_save) == 1
        root_save[0].activated.emit()

        child = itool(data + 1, manager=False, execute=False)
        assert isinstance(child, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool_child(child, 0, show=False)
        child_save = [
            shortcut
            for shortcut in child.findChildren(QtWidgets.QShortcut)
            if shortcut.objectName() == "managerWorkspaceSaveShortcut"
        ]
        assert len(child_save) == 1
        child_save[0].activated.emit()

        tool = DerivativeTool(root.slicer_area.displayed_data)
        add_source_childtool(manager, tool, 0, show=False)
        tool_save = [
            shortcut
            for shortcut in tool.findChildren(QtWidgets.QShortcut)
            if shortcut.objectName() == "managerWorkspaceSaveShortcut"
        ]
        assert len(tool_save) == 1
        tool_save[0].activated.emit()

        assert calls == [True, True, True]


def test_manager_workspace_delta_save_splits_state_and_data_writes(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        fname = tmp_path / "delta.itws"
        encoded_attrs = []
        original_encode = workspace_format._workspace_manifest_attrs

        def _record_encode(attrs):
            encoded = original_encode(attrs)
            encoded_attrs.append(encoded)
            return encoded

        monkeypatch.setattr(
            workspace_format, "_workspace_manifest_attrs", _record_encode
        )
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert len(encoded_attrs) == 1
        assert (
            _current_workspace_manifest(fname)["nodes"][0]["payload_attrs"]
            == (encoded_attrs[0])
        )
        encoded_attrs.clear()
        adopt_workspace_path(manager, fname)

        dataset_writes: list[str | None] = []
        original_to_netcdf = xr.Dataset.to_netcdf

        def _to_netcdf_spy(self, *args, **kwargs):
            dataset_writes.append(kwargs.get("group"))
            return original_to_netcdf(self, *args, **kwargs)

        monkeypatch.setattr(xr.Dataset, "to_netcdf", _to_netcdf_spy)

        manager.rename_imagetool(0, "state only")
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert dataset_writes == []
        assert len(encoded_attrs) == 1
        assert (
            _current_workspace_manifest(fname)["nodes"][0]["payload_attrs"]
            == (encoded_attrs[0])
        )
        encoded_attrs.clear()

        replacement = data.copy(deep=True)
        replacement.data = np.asarray(replacement.data) + 10
        root.slicer_area.replace_source_data(replacement)
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert len(encoded_attrs) == 1
        assert (
            _current_workspace_manifest(fname)["nodes"][0]["payload_attrs"]
            == (encoded_attrs[0])
        )
        encoded_attrs.clear()

        import h5py

        with h5py.File(fname, "r") as h5_file:
            saved = h5_file[_current_workspace_payload_path(fname)][
                _persistence_constants.ITOOL_DATA_NAME
            ]
            np.testing.assert_array_equal(saved[...], replacement.values)

        snapshot = manager._workspace_controller.saving._workspace_save_snapshot(fname)
        try:
            assert encoded_attrs == []
            assert all(obj.dataset is None for obj in snapshot.generation_plan.objects)
        finally:
            snapshot.close()


def test_workspace_save_replaces_filtered_data_with_new_source(
    tmp_path, manager_context
):
    data = xr.DataArray(
        np.arange(1.0, 26.0).reshape(5, 5),
        dims=("x", "y"),
        coords={"x": np.arange(5), "y": np.arange(5)},
        name="scan",
    )
    with manager_context() as manager:
        root = itool(data, manager=False, execute=False)
        manager.add_imagetool(root, show=False)
        root.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("y",), mode="min")
        )
        workspace = manager._workspace_controller
        path = tmp_path / "replaced.itws"
        workspace.saving._save_workspace_document(path)
        replacement = data + 1
        root.slicer_area.replace_source_data(replacement)
        xr.testing.assert_identical(root.slicer_area.displayed_data, replacement)
        workspace.saving._save_workspace_document(path)

        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(0)
        xr.testing.assert_identical(node.data_for_role("source"), replacement)
        xr.testing.assert_identical(node.data_for_role("displayed"), replacement)


def test_manager_workspace_full_save_preserves_in_memory_backing_after_rebind(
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
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "memory.itws"
        backing_snapshot = (
            manager._workspace_controller.loading._workspace_data_backing_snapshot()
        )
        manager._workspace_controller.saving._save_workspace_document(fname)
        manager._workspace_controller.loading._rebind_workspace_backed_imagetools(
            fname,
            backing_snapshot=backing_snapshot,
            old_workspace_path=None,
        )

        saved_data = manager.get_imagetool(0).slicer_area._data
        assert_numpy_backed(saved_data)


def test_manager_workspace_load_keeps_visible_saved_data_in_memory(
    qtbot,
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
        manager.add_imagetool(root, show=True)

        fname = tmp_path / "load-visible-memory.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        loaded = manager.get_imagetool(0).slicer_area
        assert not loaded.data_chunked
        assert not loaded.data_file_backed
        assert loaded.data_loadable is False
        assert_numpy_backed(loaded._data)
        restored = loaded.data
        assert not restored.values.flags.writeable
        np.testing.assert_array_equal(restored.values, data.values)
        manager._data_replace([data + 1.0], [0])
        xr.testing.assert_identical(loaded.displayed_data, data + 1.0)
        np.testing.assert_array_equal(restored.values, data.values)


def test_manager_workspace_lazy_data_delta_save_uses_pending_group_before_replacing(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "lazy-data.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )

        replacement = data.copy(deep=True)
        replacement.data = np.asarray(replacement.data) + 10
        manager.get_imagetool(0).slicer_area.replace_source_data(
            replacement, auto_compute=False
        )
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert list(tmp_path.glob("lazy-data.itws.delta-*")) == []

        import h5py

        with h5py.File(fname, "r") as h5_file:
            saved = h5_file[_current_workspace_payload_path(fname)][
                _persistence_constants.ITOOL_DATA_NAME
            ]
            assert saved[0, 0] == 10


def test_manager_workspace_same_file_lazy_data_delta_save_does_not_deadlock(
    qtbot,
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
            coords={"x": np.arange(512), "y": np.arange(512)},
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "same-file-lazy.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        manager._workspace_controller.loading._rebind_workspace_backed_imagetools(
            fname, targets=[0], chunks={}
        )
        assert manager.get_imagetool(0).slicer_area.data_chunked
        manager.get_imagetool(0).slicer_area._set_chunks({"x": 128, "y": 64})

        uid = manager._tool_graph.root_wrappers[0].uid
        manager._workspace_controller._mark_node_data_dirty(uid)
        assert _request_workspace_save_and_wait(qtbot, manager)

        import h5py

        with h5py.File(fname, "r") as h5_file:
            saved = h5_file[_current_workspace_payload_path(fname)][
                _persistence_constants.ITOOL_DATA_NAME
            ]
            assert saved[0, 0] == 0
            assert saved.chunks == (128, 64)


def test_manager_workspace_lazy_data_delta_pending_failure_preserves_old_group(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "lazy-failure.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()
        manifest_before = _current_workspace_manifest(fname)

        replacement = data.copy(deep=True)
        replacement.data = np.asarray(replacement.data) + 10
        root.slicer_area.replace_source_data(replacement, auto_compute=False)

        def _write_partial_object_then_raise(
            h5_file,
            group_path: str,
            _dataset: xr.Dataset,
            **_kwargs,
        ) -> None:
            h5_file.require_group(group_path)
            raise RuntimeError("object write failed")

        monkeypatch.setattr(
            workspace_arrays,
            "_write_workspace_dataset_group_to_file",
            _write_partial_object_then_raise,
        )
        monkeypatch.setattr(
            manager, "_show_workspace_save_worker_error", lambda *args: None
        )

        assert not _request_workspace_save_and_wait(qtbot, manager)
        assert _current_workspace_manifest(fname) == manifest_before
        with h5py.File(fname, "r") as h5_file:
            saved = h5_file[_current_workspace_payload_path(fname)][
                _persistence_constants.ITOOL_DATA_NAME
            ]
            assert saved[0, 0] == 0
            assert set(h5_file[_persistence_constants.WORKSPACE_OBJECTS_GROUP]) == set(
                workspace_store.WorkspaceStore.manifest_object_ids(manifest_before)
            )


def test_manager_workspace_stale_pending_groups_do_not_poison_open_or_save(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "stale-pending.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        with h5py.File(fname, "a") as h5_file:
            h5_file.create_group("__itws_pending_stale")
            h5_file.create_group("__itws_backup_stale")

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        manager.rename_imagetool(0, "cleaned")
        assert _request_workspace_save_and_wait(qtbot, manager)
        _assert_no_workspace_internal_groups(fname)


def test_manager_workspace_delta_save_persists_geometry_changes(
    qtbot, visible_workspace, monkeypatch
) -> None:
    manager, node, path = visible_workspace
    window = node.imagetool
    window.setGeometry(12, 34, 321, 234)
    qtbot.wait_until(lambda: manager.is_workspace_modified)
    expected_rect = window.geometry().getRect()

    def unexpected(*args, **kwargs):
        raise AssertionError("Moving a window requested a full save")

    monkeypatch.setattr(
        manager._workspace_controller.saving,
        "_workspace_generation_save_snapshot",
        unexpected,
    )
    assert _request_workspace_save_and_wait(qtbot, manager)
    attrs = _current_workspace_payload_attrs(path)
    assert tuple(json.loads(attrs["itool_window_state"])["rect"]) == expected_rect


@pytest.mark.parametrize("save_as", [False, True])
@pytest.mark.parametrize("fail_write", [False, True])
def test_background_save_owns_removed_revision_sources(
    qtbot, monkeypatch, tmp_path, manager_context, save_as, fail_write
) -> None:
    import threading

    source_path = tmp_path / "source.itws"
    destination = tmp_path / "destination.itws"
    expected = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(expected, _in_manager=True),
            show=False,
        )
        revision_id = manager._node_for_target(index).revision_id_for_role("source")
        manager._node_for_target(index).set_displayed_provenance(
            script(
                start_label="Saved",
                active_name="data",
                primary_input="data",
                script_inputs=(ScriptInput(name="data", revision_id=revision_id),),
            )
        )
        manager._workspace_controller.saving._save_workspace_document(source_path)

    with manager_context() as manager:
        controller = manager._workspace_controller
        if not save_as:
            controller.saving._save_workspace_document(destination)
            adopt_workspace_path(manager, destination)
        assert controller.loading._load_workspace_file(
            source_path, replace=False, associate=False, mark_dirty=True, select=False
        )
        assert revision_id not in manager._provenance_revisions._data
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: destination
        )
        errors = []
        monkeypatch.setattr(manager, "_show_workspace_save_worker_error", errors.append)
        started = threading.Event()
        proceed = threading.Event()
        write_generation = workspace_storage._write_workspace_generation

        def _delayed_write(*args, **kwargs):
            started.set()
            if not proceed.wait(10):
                raise TimeoutError("Test did not release workspace save")
            if fail_write:
                raise OSError("Test workspace write failure")
            return write_generation(*args, **kwargs)

        monkeypatch.setattr(
            workspace_storage, "_write_workspace_generation", _delayed_write
        )
        results = []
        save = controller.save_as if save_as else controller.save
        assert save(native=False, on_finished=results.append)
        try:
            qtbot.wait_until(started.is_set)
            select_tools(manager, [next(iter(manager._tool_graph.root_wrappers))])
            manager._update_info()
            assert manager.remove_action.isEnabled()
            manager.remove_action.trigger()
            dialog = manager._lineage_controller._remove_confirmation_dialog
            dialog.done(QtWidgets.QMessageBox.StandardButton.Yes.value)
            qtbot.wait_until(lambda: not manager._tool_graph.nodes)
            assert not manager._provenance_revisions.revision_ids
            with pytest.raises(BlockingIOError):
                workspace_storage._acquire_workspace_document_lock(source_path)
            assert not manager.close()
            assert manager._workspace_state.save_in_progress
        finally:
            proceed.set()
            qtbot.wait_until(lambda: bool(results), timeout=10000)
        assert results == [not fail_write]
        assert bool(errors) == fail_write
        lock = workspace_storage._acquire_workspace_document_lock(source_path)
        lock.unlock()
        if not fail_write:
            registry = _ProvenanceRevisionStore()
            workspace_controller.workspace_revisions.restore_revision_store(
                registry, _current_workspace_manifest(destination), destination
            )
            xr.testing.assert_identical(
                registry.resolve_data(revision_id).compute(), expected
            )


def test_workspace_snapshot_sources_release_after_failed_start(
    qtbot, monkeypatch, tmp_path, manager_context
) -> None:
    path = tmp_path / "source.itws"
    with manager_context() as manager:
        controller = manager._workspace_controller
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(
                xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y")),
                _in_manager=True,
            ),
            show=False,
        )
        revision_id = manager._node_for_target(index).revision_id_for_role("source")
        controller.saving._save_workspace_document(path)
        adopt_workspace_path(manager, path)
        store = controller._workspace_store
        snapshot = controller.saving._workspace_save_snapshot(path)
        second_snapshot = controller.saving._workspace_save_snapshot(path)
        assert f"revision-{revision_id}" in store.leased_object_ids
        manager.remove_imagetool(index)
        assert not manager._provenance_revisions.revision_ids
        empty_manifest = dict(snapshot.generation_plan.manifest)
        empty_manifest["nodes"] = []
        empty_manifest["root_order"] = []
        empty_manifest["provenance_revisions"] = []
        for _ in range(2):
            store.publish(empty_manifest)
        store.collect_garbage(max_objects=1000)
        assert store.object_path(f"revision-{revision_id}") in store.h5_file
        snapshot.close()
        assert f"revision-{revision_id}" in store.leased_object_ids
        monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", lambda: None)
        assert not controller._start_workspace_save_worker(
            path, second_snapshot, on_finished=lambda *_args: None
        )
        assert f"revision-{revision_id}" not in store.leased_object_ids
        second_snapshot.close()


def test_workspace_snapshot_cleanup_closes_each_resource_once() -> None:
    closed = []
    first = xr.Dataset()
    second = xr.Dataset()

    def _fail_close() -> None:
        closed.append("first")
        raise OSError("Test dataset close failure")

    first.set_close(_fail_close)
    second.set_close(lambda: closed.append("second"))
    snapshot = workspace_saving._WorkspaceSaveSnapshot(
        generation=0,
        generation_plan=workspace_storage._WorkspaceGenerationPlan(
            manifest={},
            objects=(
                workspace_storage._WorkspaceObjectWrite("first", dataset=first),
                workspace_storage._WorkspaceObjectWrite("duplicate", dataset=first),
                workspace_storage._WorkspaceObjectWrite("second", dataset=second),
            ),
        ),
        compression_mode="none",
        trusted_lineage=True,
    )
    snapshot._source_ownership.callback(lambda: closed.append("ownership"))
    with pytest.raises(OSError, match="Test dataset close failure"):
        snapshot.close()
    assert closed == ["second", "first", "ownership"]
    snapshot.close()
    assert closed == ["second", "first", "ownership"]


@pytest.mark.parametrize("save_as", [False, True])
def test_background_save_owns_removed_transformed_dask_source(
    qtbot, monkeypatch, tmp_path, manager_context, save_as
) -> None:
    import subprocess
    import threading

    source = tmp_path / "source.itws"
    destination = tmp_path / "destination.itws"
    data = xr.DataArray(np.arange(400.0).reshape(20, 20), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True), show=False
        )
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(source)
        adopt_workspace_path(manager, source)
        assert manager.offload_to_workspace([0], native=False)

    with manager_context() as manager:
        controller = manager._workspace_controller
        if not save_as:
            controller.saving._save_workspace_document(destination)
            adopt_workspace_path(manager, destination)
        assert controller.loading._load_workspace_file(
            source, replace=False, associate=False, mark_dirty=True, select=False
        )
        index = next(iter(manager._tool_graph.root_wrappers))
        node = manager._node_for_target(index)
        original = manager.get_imagetool(index).slicer_area._data
        transformed = xr.DataArray(original.data + 1, dims=original.dims)
        assert transformed.chunks is not None
        assert not workspace_arrays.dataarray_source_paths(transformed)
        node.slicer_area.replace_source_data(transformed, auto_compute=False)
        assert source.resolve() in controller._workspace_sources
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: destination
        )
        started = threading.Event()
        proceed = threading.Event()
        write_generation = workspace_storage._write_workspace_generation

        def _delayed_write(*args, **kwargs):
            started.set()
            if not proceed.wait(10):
                raise TimeoutError("Test did not release workspace save")
            return write_generation(*args, **kwargs)

        monkeypatch.setattr(
            workspace_storage, "_write_workspace_generation", _delayed_write
        )
        errors = []
        monkeypatch.setattr(manager, "_show_workspace_save_worker_error", errors.append)
        results = []
        save = controller.save_as if save_as else controller.save
        assert save(native=False, on_finished=results.append)
        try:
            qtbot.wait_until(started.is_set)
            snapshot = controller._background_save_worker._snapshot
            assert snapshot.dataset_source_paths == frozenset({source.resolve()})
            select_tools(manager, [index])
            manager._update_info()
            manager.remove_action.trigger()
            manager._lineage_controller._remove_confirmation_dialog.done(
                QtWidgets.QMessageBox.StandardButton.Yes.value
            )
            qtbot.wait_until(lambda: not manager._tool_graph.nodes)
            # Evict the incidental HDF5 read handle through normal xarray cache use.
            other = tmp_path / "cache-eviction.nc"
            xr.Dataset({"value": ("i", [1])}).to_netcdf(other, engine="h5netcdf")
            with (
                xr.set_options(file_cache_maxsize=1),
                xr.open_dataset(other, engine="h5netcdf") as opened,
            ):
                opened.load()
            with pytest.raises(BlockingIOError):
                workspace_storage._acquire_workspace_document_lock(source)
        finally:
            proceed.set()
            qtbot.wait_until(lambda: bool(results), timeout=10000)
        assert results == [True]
        assert not errors
        assert source.resolve() not in controller._workspace_sources
        # An independent writer can now collect the original payload objects.
        code = """
import copy
import sys
from erlab.interactive.imagetool.manager._workspace import _storage, _store
lock = _storage._acquire_workspace_document_lock(sys.argv[1])
with _store.WorkspaceStore(sys.argv[1]) as store:
    manifest = copy.deepcopy(store.current_generation().manifest)
    manifest['nodes'] = []
    manifest['root_order'] = []
    manifest['provenance_revisions'] = []
    for _ in range(2):
        store.publish(manifest)
    store.collect_garbage(max_objects=1000)
lock.unlock()
"""
        with (
            xr.set_options(file_cache_maxsize=1),
            xr.open_dataset(other, engine="h5netcdf") as opened,
        ):
            opened.load()
        subprocess.run(
            [sys.executable, "-c", code, str(source)],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        saved = workspace_arrays.open_workspace_dataset(
            destination, _current_workspace_payload_path(destination), chunks=None
        )
        try:
            np.testing.assert_array_equal(
                saved[_persistence_constants.ITOOL_DATA_NAME].values, data.values + 1
            )
        finally:
            saved.close()


@pytest.mark.parametrize("duplicate", [False, True])
def test_workspace_source_ownership_follows_promoted_lazy_window(
    qtbot, tmp_path, manager_context, duplicate
) -> None:
    source = tmp_path / "source.itws"
    data = xr.DataArray(np.arange(400.0).reshape(20, 20), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True), show=False
        )
        child_uid = manager.add_imagetool_child(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True), 0, show=False
        )
        manager._workspace_controller.saving._save_workspace_document(source)
        adopt_workspace_path(manager, source)
        assert manager.offload_to_workspace([child_uid], native=False)

    with manager_context() as manager:
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            source, replace=False, associate=False, mark_dirty=True, select=False
        )
        child_uid = manager._node_for_target(0)._childtool_indices[0]
        child = manager._node_for_target(child_uid)
        original = manager.get_imagetool(child_uid).slicer_area._data
        transformed = xr.DataArray(original.data + 1, dims=original.dims)
        assert not workspace_arrays.dataarray_source_paths(transformed)
        child.slicer_area.replace_source_data(transformed, auto_compute=False)
        assert not manager._provenance_revisions.revision_ids

        promoted = manager.promote_child_imagetool(child_uid)
        manager.remove_imagetool(0)
        if duplicate:
            target = manager.duplicate_imagetool(promoted)
            manager.remove_imagetool(promoted)
            assert not manager._node_for_target(target)._workspace_sources
            lock = workspace_storage._acquire_workspace_document_lock(source)
            lock.unlock()
        else:
            target = promoted
            with pytest.raises(BlockingIOError):
                workspace_storage._acquire_workspace_document_lock(source)
        xr.testing.assert_equal(
            manager.get_imagetool(target).slicer_area._data, data + 1
        )
        manager.remove_imagetool(target)
        lock = workspace_storage._acquire_workspace_document_lock(source)
        lock.unlock()


def test_memory_checkpoint_replays_float32_mean_after_reopen(
    manager_context, monkeypatch, tmp_path
):
    from erlab._provenance._operations import QSelAggregationOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace import _revisions

    line = np.ones(17, dtype=np.float32)
    line[:2] = [1e8, -1e8]
    scan = xr.DataArray(np.tile(line, (3, 3, 1)), dims=("x", "y", "z"), name="scan")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0).uid
        with xr.set_options(use_numbagg=True):
            uid = manager._operations.submit(
                QSelAggregationOperation(dims=("z",)),
                {"data": Follow(source, "displayed")},
                placement="detach",
                output_name="averaged",
            )
            saved = manager._node_for_target(uid).data_for_role("source")
            xr.testing.assert_identical(saved, scan.qsel.mean("z"))
            path = tmp_path / "mean.itws"
            controller = manager._workspace_controller
            controller.saving._save_workspace_document(path)
        checkpoint_reader = _revisions._read_revision_checkpoint
        reads = []

        def read(path, group, load_data):
            reads.append(group)
            return checkpoint_reader(path, group, load_data)

        monkeypatch.setattr(_revisions, "_read_revision_checkpoint", read)
        with xr.set_options(use_numbagg=False):
            assert controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            assert not reads
            graph = manager._operations.graph
            restored_input = ToolsNamespace(manager).checkpoint(
                graph.source_revision(source)
            )
            assert restored_input.chunks is None
            assert len(reads) == 1
            xr.testing.assert_identical(
                manager._node_for_target(uid).data_for_role("source"), saved
            )
            expected = restored_input.qsel.mean("z")
            manager._set_metadata_node(manager._node_for_target(uid))
            copied = []
            monkeypatch.setattr(
                manager._details_panel, "_checkpoint_name", lambda *_: "scan"
            )
            monkeypatch.setattr(
                erlab.interactive.utils, "copy_to_clipboard", copied.append
            )
            manager._copy_full_derivation_code()
            actual = _exec_generated_code(copied[0], {"scan": restored_input})[
                "averaged"
            ]
            xr.testing.assert_identical(actual, expected)
            graph.refresh(uid)
            xr.testing.assert_identical(
                manager._node_for_target(uid).data_for_role("source"), expected
            )
