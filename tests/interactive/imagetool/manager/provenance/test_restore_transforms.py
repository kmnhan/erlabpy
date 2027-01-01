import ast
import contextlib
import json
import pathlib
import typing
from collections.abc import Callable

import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtWidgets

import erlab
import erlab.interactive.imagetool.manager._details_panel as manager_details_panel
from erlab._provenance._document import SelectedSteps
from erlab._provenance._model import (
    FileDataSelection,
    ReplayStep,
    ScriptInput,
    compose_full_provenance,
    full_data,
    public_data,
    recipe,
    script,
    selection,
)
from erlab._provenance._operations import (
    AssignAttrsOperation,
    IselOperation,
    NormalizeOperation,
    QSelAggregationOperation,
    RenameOperation,
    ScriptCodeOperation,
    ShiftFromInputOperation,
    ShiftOperation,
    TransposeOperation,
)
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager import fetch, replace_data
from erlab.interactive.imagetool.manager._console import ToolNamespace, ToolsNamespace
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    copy_full_code_for_uid,
    metadata_derivation_texts,
    metadata_detail_map,
    metadata_items,
    open_netcdf_scans,
    publish_legacy_result,
    select_child_tool,
    select_metadata_rows,
    select_tools,
    set_transform_launch_mode,
    trigger_menu_action,
)
from tests.interactive.imagetool.manager.provenance._common import (
    _authorize_execution,
    _authorize_local_edit,
    _legacy_two_input_spec,
    _manager_replay_file_spec,
)


@pytest.mark.parametrize("action", ["delete", "revert"])
def test_recorded_file_history_after_replacing_file(
    qtbot, manager_context, monkeypatch, tmp_path, action
) -> None:
    from erlab.interactive.imagetool.manager._io import _MultiFileHandler

    scan = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        dims=("x", "y"),
        coords={"x": np.arange(4), "y": np.arange(6)},
        name="scan",
    )
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        loader = _MultiFileHandler(
            manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
        )
        with qtbot.waitSignal(loader.sigFinished, timeout=10000):
            loader.start()
        node = manager._node_for_target(0)
        graph = manager._operations.graph
        initial = graph.source_revision(node.uid)
        backing = graph.revision(initial).backing
        assert backing is not None
        node.slicer_area.transpose_act.trigger()
        transposed = graph.source_revision(node.uid)
        assert transposed != initial
        xr.testing.assert_identical(node.slicer_area.displayed_data, scan.transpose())

        select_tools(manager, [0])
        manager._update_info()
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        manager._metadata_copy_full_action.trigger()
        (code,) = copied

        replacement = tmp_path / "replacement.nc"
        (scan + 100).to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        with pytest.raises(OSError, match=r"scan\.nc"):
            _exec_generated_code(code, {})

        controller = manager._provenance_edit_controller
        monkeypatch.setattr(controller, "_confirm_revert", lambda: True)
        monkeypatch.setattr(controller, "_show_unavailable", pytest.fail)
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda title, exc: pytest.fail(f"{title}: {exc}"),
        )
        selected = transposed if action == "delete" else initial
        row = next(
            row
            for row in node.derivation_display_rows
            if row.application_id == selected
        )
        if action == "delete":
            controller.delete_row(row)
        else:
            controller.revert_row(row)

        assert graph.source_revision(node.uid) == initial
        xr.testing.assert_identical(node.slicer_area.displayed_data, scan)
        origin = node.slicer_area._file_input
        assert origin is not None
        assert origin.backing == backing
        restored_row = next(
            row for row in node.derivation_display_rows if row.application_id == initial
        )
        assert not controller.can_revert_row(restored_row)[0]
        assert controller.can_edit_row(restored_row)[0]
        assert manager._operations.update(node.uid, reload=True)
        assert graph.source_revision(node.uid) != initial
        xr.testing.assert_identical(node.slicer_area.displayed_data, scan + 100)


@pytest.mark.parametrize("reopen", [False, True], ids=["live", "reopened"])
def test_reloaded_file_remains_in_history(
    qtbot, manager_context, monkeypatch, tmp_path, reopen
) -> None:
    from erlab._provenance import Application, FileLoad
    from erlab.interactive.imagetool.manager._io import _MultiFileHandler

    scan = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        dims=("x", "y"),
        coords={"x": np.arange(4), "y": np.arange(6)},
        name="scan",
    )
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    replacement = tmp_path / "replacement.nc"
    updated_scan = scan + 100
    with manager_context() as manager:
        loader = _MultiFileHandler(
            manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
        )
        with qtbot.waitSignal(loader.sigFinished, timeout=10000):
            loader.start()
        node = manager._node_for_target(0)
        original = manager._operations.graph.source_revision(node.uid)
        node.slicer_area.transpose_act.trigger()

        updated_scan.to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        select_tools(manager, [0])
        manager.reload_selected()
        xr.testing.assert_identical(node.slicer_area.displayed_data, updated_scan.T)
        graph = manager._operations.graph
        transposed = graph.revision(graph.source_revision(node.uid)).producer
        assert isinstance(transposed, Application)
        ((_, reloaded),) = transposed.operands
        assert reloaded != original
        record = graph.revision(reloaded)
        assert isinstance(record.producer, FileLoad)
        assert record.backing is not None

        if reopen:
            workspace = tmp_path / "reloaded.itws"
            workspace_controller = manager._workspace_controller
            workspace_controller.saving._save_workspace_document(workspace)
            assert workspace_controller.loading._load_workspace_file(
                workspace, replace=True, associate=True, mark_dirty=False, select=False
            )
            node = manager._node_for_target(0)
            graph = manager._operations.graph

        select_tools(manager, [0])
        manager._update_info()
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        manager._metadata_copy_full_action.trigger()
        (code,) = copied
        xr.testing.assert_identical(
            _exec_generated_code(code, {})[manager._operations.output_name(node.uid)],
            updated_scan.T,
        )

        scan.to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        row = next(
            row
            for row in node.derivation_display_rows
            if row.application_id == reloaded
        )
        controller = manager._provenance_edit_controller
        assert controller.can_edit_row(row)[0]
        assert controller.can_revert_row(row)[0]
        monkeypatch.setattr(controller, "_confirm_revert", lambda: True)
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda title, exc: pytest.fail(f"{title}: {exc}"),
        )
        controller.revert_row(row)
        assert graph.source_revision(node.uid) == reloaded
        assert graph.revision(reloaded).backing == record.backing
        xr.testing.assert_identical(node.slicer_area.displayed_data, updated_scan)


def test_adopting_transposed_file_keeps_load_history(
    manager_context, tmp_path, test_data
) -> None:
    from erlab._provenance import Application, FileLoad, FileVersion

    scan = test_data.astype(float).rename("scan")
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        tool = itool(
            xr.load_dataarray(path, engine="h5netcdf"),
            manager=False,
            execute=False,
            file_path=path,
            load_func=(
                xr.load_dataarray,
                {"engine": "h5netcdf"},
                FileDataSelection(kind="dataarray"),
            ),
            _file_backing=FileVersion.capture(path),
        )
        tool.slicer_area.transpose_act.trigger()
        node = manager._node_for_target(manager.add_imagetool(tool, show=False))
        xr.testing.assert_identical(node.slicer_area.displayed_data, scan.T)
        graph = manager._operations.graph
        application = graph.revision(graph.source_revision(node.uid)).producer
        assert isinstance(application, Application)
        ((_, original),) = application.operands
        load = graph.revision(original).producer
        assert isinstance(load, FileLoad)
        assert load.source.path == str(path)
        # The public history resolves the virtual load directly from the graph.
        spec = manager._provenance_revisions.copy_provenance(original)
        assert spec.file_load_source.replay_call == load.call
        manager._set_metadata_node(node)
        row = next(
            row
            for row in node.derivation_display_rows
            if row.application_id == original
        )
        editor = manager._provenance_edit_controller
        assert editor.can_edit_row(row)[0]
        assert editor.can_revert_row(row)[0]


def test_reopened_interpolation_fork_shows_reloaded_grid_file(
    qtbot, manager_context, monkeypatch, tmp_path
) -> None:
    from erlab._provenance import Application, FileLoad
    from erlab.interactive.imagetool.dialogs import InterpolationDialog

    scan = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        coords={"x": np.arange(3.0), "y": np.arange(4.0)},
        name="scan",
    )
    initial_grid = scan.isel(x=[0, 2]).rename("grid")
    updated_grid = initial_grid.assign_coords(x=[0.5, 1.5])
    path = tmp_path / "grid.h5"
    initial_grid.to_netcdf(path, engine="h5netcdf")

    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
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

        replacement = tmp_path / "replacement.h5"
        updated_grid.to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _: "new",
        )
        select_tools(manager, [2])
        manager.reload_selected()

        fork = manager._node_for_target(3)
        graph = manager._operations.graph
        application = graph.revision(graph.source_revision(fork.uid)).producer
        assert isinstance(application, Application)
        grid_revision = application.revisions_by_slot()["target"]
        assert isinstance(graph.revision(grid_revision).producer, FileLoad)
        workspace = tmp_path / "fork.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )

        fork = manager._node_for_target(3)
        xr.testing.assert_identical(
            fork.slicer_area.displayed_data, scan.interp_like(updated_grid)
        )
        rows = manager._details_panel._flatten_derivation_rows(
            fork.derivation_display_rows
        )
        row = next(row for row in rows if row.application_id == grid_revision)
        assert row.replay_ref is not None
        assert row.replay_ref.kind == "file_load"
        assert not row.on_primary_chain
        spec = manager._provenance_edit_controller._display_spec_for_row(fork, row)
        assert spec is not None
        assert spec.file_load_source is not None
        assert pathlib.Path(spec.file_load_source.path) == path


@pytest.mark.parametrize("chunks", [None, {}], ids=["backend", "dask"])
def test_installing_recorded_lazy_file_checks_current_version(qtbot, tmp_path, chunks):
    from erlab._provenance import FileVersion

    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    version = FileVersion.capture(path)
    tool = itool(scan, manager=False, execute=False)
    qtbot.addWidget(tool)
    with xr.open_dataarray(path, engine="h5netcdf", chunks=chunks, cache=False) as lazy:
        assert not lazy.variable._in_memory
    replacement = tmp_path / "replacement.nc"
    (scan + 100).to_netcdf(replacement, engine="h5netcdf")
    replacement.replace(path)
    with pytest.raises(OSError, match=r"scan\.nc"):
        tool.slicer_area._install_data(
            lazy,
            auto_compute=False,
            _file_backing=version,
            _restore_file_checkpoint=True,
        )
    xr.testing.assert_identical(tool.slicer_area.displayed_data, scan)


@pytest.mark.parametrize(
    ("nested", "multiple", "missing"),
    [
        (False, False, False),
        (True, False, True),
        (True, True, False),
        (False, True, True),
    ],
)
@pytest.mark.parametrize("fallback_role", ["raw", "resolved"])
def test_revert_selected_input_uses_saved_raw_prefix_and_reloads_current_file(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context,
    nested,
    multiple,
    missing,
    fallback_role,
) -> None:
    data = xr.DataArray(
        np.arange(1.0, 25.0).reshape(4, 6),
        dims=("x", "y"),
        coords={"x": np.arange(4), "y": np.arange(6)},
        name="raw",
    )
    path = tmp_path / "raw.nc"
    data.to_netcdf(path, engine="h5netcdf")
    raw_operations = (
        NormalizeOperation(dims=("x",)),
        RenameOperation(name="prepared"),
    )

    def prepare(value):
        for operation in raw_operations:
            value = operation.apply(value)
        return value

    source_spec = selection(
        IselOperation(kwargs={"x": slice(1, 3)}),
        TransposeOperation(dims=("y", "x")),
    )
    prepared = prepare(data)
    selected = source_spec.apply(prepared)
    expected = prepared.isel(x=slice(1, 3))
    workspace = tmp_path / "selected-input.itws"
    with manager_context() as manager:
        raw_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(prepared, _in_manager=True),
            provenance_spec=_manager_replay_file_spec(path, *raw_operations),
            show=False,
        )
        raw = manager._node_for_target(raw_index)
        captured = manager._lineage_controller._script_input_for_node(
            raw, name="data", source_spec=source_spec, data_role="source"
        )
        if fallback_role == "resolved":
            complete = captured.resolved_provenance_spec()
            assert complete is not None
            captured = captured.model_copy(
                update={
                    "fallback_role": "resolved",
                    "provenance_spec": complete.model_dump(mode="json"),
                }
            )
        spec = recipe(
            ReplayStep(operation=AssignAttrsOperation(attrs={"later": True})),
            start_label="Use selected input",
            active_name="derived",
            primary_input="data",
            script_inputs=(captured,),
        )
        output = selected.assign_attrs(later=True)
        intermediates = []
        if nested:
            intermediate = manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(output, _in_manager=True),
                provenance_spec=spec,
                show=False,
            )
            intermediates.append(intermediate)
            captured = manager._lineage_controller._script_input_for_node(
                manager._node_for_target(intermediate), name="data", data_role="source"
            )
            spec = recipe(
                ReplayStep(operation=AssignAttrsOperation(attrs={"outer": True})),
                start_label="Use nested input",
                active_name="derived",
                primary_input="data",
                script_inputs=(captured,),
            )
            output = output.assign_attrs(outer=True)
        for _ in range(2 if multiple else 1):
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(output, _in_manager=True),
                provenance_spec=spec,
                show=False,
            )
        for index in intermediates:
            manager.remove_imagetool(index)
        manager.remove_imagetool(raw_index)
        if missing:
            path.unlink()
        else:
            (data + 100).to_netcdf(path, engine="h5netcdf", mode="w")
        manager._workspace_controller.saving._save_workspace_document(workspace)

    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        manager._workspace_controller.local_code_edit = _authorize_local_edit
        controller = manager._provenance_edit_controller
        monkeypatch.setattr(controller, "_confirm_revert", lambda: True)
        monkeypatch.setattr(controller, "_show_unavailable", pytest.fail)
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda title, error: pytest.fail(f"{title}: {error}"),
        )
        nodes = list(manager._tool_graph.root_wrappers.values())
        targets = []
        for node in nodes:
            row = next(
                row
                for row in node.derivation_display_rows
                if row.replay_ref is not None
                and isinstance(
                    controller._display_spec_for_row(node, row)._operation_for_ref(
                        row.replay_ref
                    ),
                    IselOperation,
                )
            )
            assert len(row.script_input_path) == (2 if nested else 1)
            targets.append((node.uid, row))
        select_tools(manager, [node.index for node in nodes])
        manager._update_info()
        assert all(
            controller._can_revert_row(node, row)[0]
            for node, (_, row) in zip(nodes, targets, strict=True)
        )
        if multiple:
            controller.revert_rows(targets)
        else:
            controller.revert_row(targets[0][1])
        for node in nodes:
            # Reverting to the slice also removed the explicit transpose.
            graph = manager._operations.graph
            xr.testing.assert_identical(node.slicer_area.displayed_data, expected)
            xr.testing.assert_identical(
                graph.data(graph.current_revision(node.uid)), expected
            )
            assert node.slicer_area.data.dims == expected.dims
            restored = node.provenance_spec
            assert restored is not None
            assert restored.root_input is not None
            assert restored.root_input.name == "data"
            assert restored.root_input.source_spec is None
            assert restored.root_input.follow_source
        restored_workspace = tmp_path / "restored-input.itws"
        manager._workspace_controller.saving._save_workspace_document(
            restored_workspace
        )

    (data + 200).to_netcdf(path, engine="h5netcdf", mode="w")
    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            restored_workspace,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        for node in list(manager._tool_graph.root_wrappers.values()):
            assert node.materialize_pending_workspace_payload()
            xr.testing.assert_identical(node.slicer_area.displayed_data, expected)
            assert manager._lineage_controller._reload_target(node.index)
            xr.testing.assert_identical(
                node.slicer_area.displayed_data, prepare(data + 200).isel(x=slice(1, 3))
            )


@pytest.mark.parametrize(
    ("missing", "pin_at", "reopen"),
    [
        (False, None, True),
        (True, None, True),
        (False, "outer", True),
        (True, "inner", True),
        (False, None, False),
    ],
)
def test_revert_selection_after_closed_source_reloads_uses_latest_raw_checkpoint(
    qtbot, monkeypatch, tmp_path, manager_context, missing, pin_at, reopen
) -> None:
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda _parent, _title, text, **kwargs: pytest.fail(f"{text}: {kwargs}"),
    )
    data = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"))
    path = tmp_path / "source.nc"
    data.to_netcdf(path, engine="h5netcdf")
    source_spec = selection(
        IselOperation(kwargs={"x": slice(1, 3)}),
        IselOperation(kwargs={"y": slice(1, 5)}),
    )
    workspace = tmp_path / "reloaded-input.itws"
    with contextlib.ExitStack() as stack:
        manager = stack.enter_context(manager_context())
        raw_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
            provenance_spec=_manager_replay_file_spec(path),
            show=False,
        )
        captured = manager._lineage_controller._script_input_for_node(
            manager._node_for_target(raw_index),
            name="data",
            source_spec=source_spec,
            data_role="source",
        )
        provenance = recipe(
            ReplayStep(operation=AssignAttrsOperation(attrs={"later": True})),
            start_label="Use selected source",
            active_name="derived",
            primary_input="data",
            script_inputs=(captured,),
        )
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(
                source_spec.apply(data).assign_attrs(later=True), _in_manager=True
            ),
            provenance_spec=provenance,
            show=False,
        )
        manager.remove_imagetool(raw_index)
        node = manager._node_for_target(target)
        for offset in (100, 200):
            (data + offset).to_netcdf(path, engine="h5netcdf", mode="w")
            assert manager._lineage_controller._reload_target(target)
            xr.testing.assert_identical(
                node.slicer_area._data,
                source_spec.apply(data + offset).assign_attrs(later=True),
            )
        if pin_at is not None:
            current = node.provenance_spec
            source = current.script_inputs[0]
            if pin_at == "outer":
                source = source.model_copy(update={"follow_source": False})
            else:
                pinned = source.model_copy(
                    update={
                        "follow_source": False,
                        "source_spec": None,
                        "resolved_revision_id": None,
                    }
                )
                fallback = script(
                    start_label="Use saved raw input",
                    active_name="data",
                    root_input=pinned,
                )
                store = manager._provenance_revisions
                source = source.model_copy(
                    update={
                        "revision_id": store.add(
                            store.resolve_data(source.revision_id), fallback
                        ),
                        "provenance_spec": fallback.model_dump(mode="json"),
                    }
                )
            manager._provenance_edit_controller._validate_and_replace(
                node,
                "display",
                current.model_copy(update={"script_inputs": (source,)}),
            )
            (data + 250).to_netcdf(path, engine="h5netcdf", mode="w")
            assert not node.reloadable
            assert manager._operations.update(node.uid)
            xr.testing.assert_identical(
                node.slicer_area._data,
                source_spec.apply(data + 200).assign_attrs(later=True),
            )
        if reopen:
            manager._workspace_controller.saving._save_workspace_document(workspace)
            stack.close()
        if missing:
            path.unlink()
        else:
            (data + 300).to_netcdf(path, engine="h5netcdf", mode="w")
        if reopen:
            manager = stack.enter_context(manager_context())
            assert manager._workspace_controller.loading._load_workspace_file(
                workspace, replace=True, associate=True, mark_dirty=False, select=False
            )
            node = next(iter(manager._tool_graph.root_wrappers.values()))
        controller = manager._provenance_edit_controller
        monkeypatch.setattr(controller, "_confirm_revert", lambda: True)
        monkeypatch.setattr(controller, "_show_unavailable", pytest.fail)
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda title, error: pytest.fail(f"{title}: {error}"),
        )
        manager._workspace_controller.local_code_edit = _authorize_local_edit
        select_tools(manager, [node.index])
        manager._update_info()
        row = next(
            row
            for row in node.derivation_display_rows
            if row.replay_ref is not None
            and isinstance(
                controller._display_spec_for_row(node, row)._operation_for_ref(
                    row.replay_ref
                ),
                IselOperation,
            )
        )
        assert controller.can_revert_row(row)[0]
        controller.revert_row(row)
        xr.testing.assert_identical(
            node.slicer_area._data, (data + 200).isel(x=slice(1, 3))
        )
        # Both direct and nested pins keep the last accepted scan.
        (data + 400).to_netcdf(path, engine="h5netcdf", mode="w")
        assert node.reloadable is (pin_at is None)
        assert manager._operations.update(node.uid, reload=pin_at is None)
        xr.testing.assert_identical(
            node.slicer_area._data,
            (data + (400 if pin_at is None else 200)).isel(x=slice(1, 3)),
        )


@pytest.mark.parametrize(
    "source_spec",
    [
        full_data(),
        full_data(RenameOperation(name="raw")),
        public_data(),
        selection(),
        selection(IselOperation(kwargs={"x": slice(1, 3)})),
        selection(RenameOperation(name="raw")),
    ],
)
def test_closed_source_reloads_keep_source_recipe_depth_and_transform_once(
    qtbot, tmp_path, manager_context, source_spec
) -> None:
    data = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="raw")
    path = tmp_path / "source.nc"
    data.to_netcdf(path, engine="h5netcdf")

    def input_depth(spec):
        nested = [
            item.parsed_provenance_spec()
            for item in (() if spec is None else spec.replay_inputs)
        ]
        return 1 + max((input_depth(value) for value in nested), default=0)

    with manager_context() as manager:
        raw = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
            provenance_spec=_manager_replay_file_spec(path),
            show=False,
        )
        source = manager._lineage_controller._script_input_for_node(
            manager._node_for_target(raw), name="data", source_spec=source_spec
        )
        provenance = recipe(
            ReplayStep(operation=AssignAttrsOperation(attrs={"result": True})),
            start_label="Use source",
            active_name="derived",
            primary_input="data",
            script_inputs=(source,),
        )
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(
                source_spec.apply(data).assign_attrs(result=True), _in_manager=True
            ),
            provenance_spec=provenance,
            show=False,
        )
        manager.remove_imagetool(raw)
        node = manager._node_for_target(target)
        depth = None
        for offset in (100, 200, 300):
            (data + offset).to_netcdf(path, engine="h5netcdf", mode="w")
            assert manager._lineage_controller._reload_target(target)
            xr.testing.assert_identical(
                node.slicer_area._data,
                source_spec.apply(data + offset).assign_attrs(result=True),
            )
            if depth is None:
                depth = input_depth(node.provenance_spec)
            assert input_depth(node.provenance_spec) == depth


@pytest.mark.parametrize("approved", [False, True])
@pytest.mark.parametrize("file_input", ["inline", "revision"])
def test_selected_input_revert_preserves_exact_raw_revision_code_approval(
    qtbot, monkeypatch, tmp_path, manager_context, approved, file_input
) -> None:
    from erlab._provenance._trust import provenance_code_trust_entries
    from erlab.interactive._code_trust import untrusted_document_trust
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    data = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"))
    path = tmp_path / "source.nc"
    data.to_netcdf(path, engine="h5netcdf")
    source_spec = selection(
        IselOperation(kwargs={"x": slice(1, 3)}),
        IselOperation(kwargs={"y": slice(1, 5)}),
    )
    expected = (data + 7).isel(x=slice(1, 3))
    with manager_context() as manager:
        source = _manager_replay_file_spec(path)
        if file_input == "revision":
            key = manager._provenance_revisions.add(data, source)
            scan = ScriptInput(name="data", revision_id=key)
        else:
            scan = ScriptInput(name="data", provenance_spec=source)
        raw_provenance = script(
            ScriptCodeOperation(label="Add offset", code="derived = data + 7"),
            start_label="Prepare raw input",
            active_name="derived",
            primary_input="data",
            script_inputs=(scan,),
        )
        raw = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data + 7, _in_manager=True),
            provenance_spec=raw_provenance,
            show=False,
        )
        captured = manager._lineage_controller._script_input_for_node(
            manager._node_for_target(raw), name="data", source_spec=source_spec
        )
        provenance = recipe(
            ReplayStep(operation=AssignAttrsOperation(attrs={"later": True})),
            start_label="Use selected input",
            active_name="derived",
            primary_input="data",
            script_inputs=(captured,),
        )
        original = source_spec.apply(data + 7).assign_attrs(later=True)
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(original, _in_manager=True),
            provenance_spec=provenance,
            show=False,
        )
        external = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data + 7, _in_manager=True),
            provenance_spec=raw_provenance,
            show=False,
        )
        manager.remove_imagetool(raw)
        workspace = manager._workspace_controller
        workspace._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        if approved:
            entries = provenance_code_trust_entries(
                raw_provenance,
                location_prefix=f"revisions/{captured.revision_id}/provenance",
            )
            with workspace.local_code_edit(
                entries, edited_entries=entries
            ) as capability:
                assert capability is not None
        path.unlink()
        node = manager._node_for_target(target)
        controller = manager._provenance_edit_controller
        select_tools(manager, [target])
        manager._update_info()
        row = next(
            row
            for row in node.derivation_display_rows
            if row.replay_ref is not None
            and isinstance(
                controller._display_spec_for_row(node, row)._operation_for_ref(
                    row.replay_ref
                ),
                IselOperation,
            )
        )
        monkeypatch.setattr(controller, "_confirm_revert", lambda: True)
        monkeypatch.setattr(controller, "_show_unavailable", pytest.fail)
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda title, error: pytest.fail(f"{title}: {error}"),
        )
        controller.revert_row(row)
        xr.testing.assert_identical(node.slicer_area._data, expected)
        raw_input = node.provenance_spec.root_input
        assert raw_input is not None
        assert raw_input.producer_revision_id == captured.revision_id
        stored_entries = provenance_code_trust_entries(
            node.provenance_spec,
            location_prefix="runtime",
            input_store=manager._provenance_revisions,
        )
        assert stored_entries
        assert (
            node.slicer_area._stored_code_authorizer(stored_entries) is not None
        ) is approved
        external_node = manager._node_for_target(external)
        external_entries = provenance_code_trust_entries(
            external_node.provenance_spec, location_prefix="runtime"
        )
        assert (
            external_node.slicer_area._stored_code_authorizer(external_entries) is None
        )
        (data + 100).to_netcdf(path, engine="h5netcdf", mode="w")
        assert manager._lineage_controller._reload_target(target) is approved
        xr.testing.assert_identical(
            node.slicer_area._data,
            (data + 107).isel(x=slice(1, 3)) if approved else expected,
        )


@pytest.mark.parametrize("approved", [False, True])
@pytest.mark.parametrize("file_backed", [False, True])
def test_relative_restore_keeps_only_its_own_parameter_expression_approval(
    qtbot, tmp_path, manager_context, approved, file_backed
) -> None:
    from erlab._provenance._operations import ModelFitOperation, _ModelFitParameterSpec
    from erlab._provenance._trust import provenance_code_trust_entries
    from erlab.interactive._code_trust import (
        execution_capability_allows,
        untrusted_document_trust,
    )
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    data = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        dims=("y", "x"),
        coords={"x": np.arange(6), "y": np.arange(4)},
    )
    path = tmp_path / "source.nc"
    data.to_netcdf(path, engine="h5netcdf")
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={
            "c0": _ModelFitParameterSpec(value=0.0),
            "c1": _ModelFitParameterSpec(expr="2 * c0"),
        },
        method="leastsq",
        parameter="c0",
    )
    with manager_context() as manager:
        raw = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
            provenance_spec=_manager_replay_file_spec(path) if file_backed else None,
            show=False,
        )
        source = manager._lineage_controller._script_input_for_node(
            manager._node_for_target(raw),
            name="data",
            source_spec=selection(operation),
        )
        provenance = recipe(
            ReplayStep(operation=AssignAttrsOperation(attrs={"later": True})),
            start_label="Use fit parameter",
            active_name="derived",
            primary_input="data",
            script_inputs=(source,),
        )
        targets = [
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
                provenance_spec=provenance,
                show=False,
            )
            for _ in range(2)
        ]
        manager.remove_imagetool(raw)
        controller = manager._provenance_edit_controller
        workspace = manager._workspace_controller
        workspace._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        node = manager._node_for_target(targets[0])
        if approved:
            prior = controller._provenance_code_entries(
                node.provenance_spec, node=node, scope="display"
            )
            with workspace.local_code_edit(prior, edited_entries=prior) as capability:
                assert capability is not None
        row = next(
            row
            for row in node.derivation_display_rows
            if row.replay_ref is not None
            and isinstance(
                controller._display_spec_for_row(node, row)._operation_for_ref(
                    row.replay_ref
                ),
                ModelFitOperation,
            )
        )
        prefix = controller._display_spec_for_row(node, row)._prefix_through_ref(
            row.replay_ref
        )
        candidate = controller._revert_candidate(node, row, prefix)
        assert candidate.restored_input_revision is not None
        runtime = controller._provenance_code_entries(
            candidate.spec,
            node=node,
            scope="display",
            resolve_inputs=True,
        )
        assert runtime
        relocated = controller._approved_recorded_revision_entries((candidate,))
        with workspace.local_code_edit(
            (*runtime, *relocated), edited_entries=relocated
        ) as capability:
            assert execution_capability_allows(capability, runtime) is approved
        other = manager._node_for_target(targets[1])
        other_entries = provenance_code_trust_entries(
            other.provenance_spec, location_prefix="runtime"
        )
        assert other.slicer_area._stored_code_authorizer(other_entries) is None


@pytest.mark.parametrize("approved", [False, True])
@pytest.mark.parametrize("multiple", [False, True])
def test_exact_selected_checkpoint_revert_keeps_pin_without_replaying_fit(
    qtbot, monkeypatch, tmp_path, manager_context, approved, multiple
) -> None:
    from erlab._provenance._operations import ModelFitOperation, _ModelFitParameterSpec
    from erlab._provenance._trust import provenance_code_trust_entries
    from erlab.interactive._code_trust import untrusted_document_trust
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )
    from tests.interactive.imagetool.manager.workspace._support import (
        _current_workspace_manifest,
    )

    data = xr.DataArray(np.arange(48.0).reshape(2, 4, 6), dims=("z", "y", "x"))
    selected = xr.DataArray(np.arange(8.0).reshape(2, 4), dims=("z", "y"))
    path = tmp_path / "source.nc"
    data.to_netcdf(path, engine="h5netcdf")
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={
            "c0": _ModelFitParameterSpec(value=0.0),
            "c1": _ModelFitParameterSpec(expr="2 * c0"),
        },
        method="leastsq",
        parameter="c0",
    )
    source = selection(operation)
    with manager_context() as manager:
        store = manager._provenance_revisions
        raw_spec = _manager_replay_file_spec(path)
        raw = ScriptInput(
            name="data", revision_id=store.add(data, raw_spec), provenance_spec=raw_spec
        )
        complete = compose_full_provenance(raw_spec, source)
        assert complete is not None
        checkpoint = store.add(selected, complete)
        pinned = ScriptInput(
            name="data",
            revision_id=raw.revision_id,
            resolved_revision_id=checkpoint,
            follow_source=False,
            source_spec=source,
            provenance_spec=raw_spec,
        )
        provenance = recipe(
            ReplayStep(operation=AssignAttrsOperation(attrs={"later": True})),
            start_label="Use saved fit",
            active_name="derived",
            primary_input="data",
            script_inputs=(pinned,),
        )
        targets = [
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(
                    selected.assign_attrs(later=True), _in_manager=True
                ),
                provenance_spec=provenance,
                show=False,
            )
            for _ in range(2 if multiple else 1)
        ]
        workspace = manager._workspace_controller
        workspace._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        if approved:
            entries = provenance_code_trust_entries(
                complete, location_prefix=f"revisions/{checkpoint}/provenance"
            )
            with workspace.local_code_edit(
                entries, edited_entries=entries
            ) as capability:
                assert capability is not None
        controller = manager._provenance_edit_controller
        monkeypatch.setattr(controller, "_confirm_revert", lambda: True)
        monkeypatch.setattr(controller, "_show_unavailable", pytest.fail)
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda title, error: pytest.fail(f"{title}: {error}"),
        )
        monkeypatch.setattr(
            ModelFitOperation,
            "apply",
            lambda *_args, **_kwargs: pytest.fail(
                "A checkpoint restore replayed the fit"
            ),
        )
        select_tools(manager, targets)
        manager._update_info()
        nodes = [manager._node_for_target(target) for target in targets]
        rows = []
        for node in nodes:
            row = next(
                row
                for row in node.derivation_display_rows
                if row.replay_ref is not None
                and isinstance(
                    controller._display_spec_for_row(node, row)._operation_for_ref(
                        row.replay_ref
                    ),
                    ModelFitOperation,
                )
            )
            assert (
                controller._recorded_revision_for_row(node, row).revision_id
                == checkpoint
            )
            rows.append((node.uid, row))
        if multiple:
            controller.revert_rows(rows)
        else:
            controller.revert_row(rows[0][1])
        for node in nodes:
            xr.testing.assert_identical(node.slicer_area._data, selected)
            assert node.provenance_spec.root_input is not None
            assert not node.provenance_spec.root_input.follow_source
            assert node.provenance_spec.root_input.source_spec is None
            assert node.current_revision_id != checkpoint
            store.bind(node.current_revision_id, node.provenance_spec)
            current_row = next(
                row
                for row in node.derivation_display_rows
                if row.replay_ref is not None
                and isinstance(
                    controller._display_spec_for_row(node, row)._operation_for_ref(
                        row.replay_ref
                    ),
                    ModelFitOperation,
                )
            )
            assert not controller._can_revert_row(node, current_row)[0]
            assert node.provenance_spec.root_input.producer_revision_id == checkpoint
            entries = provenance_code_trust_entries(
                node.provenance_spec, location_prefix="runtime", input_store=store
            )
            assert entries
            assert (
                node.slicer_area._stored_code_authorizer(entries) is not None
            ) is approved
        later_rows = []
        for node in nodes:
            publish_legacy_result(
                node,
                selected.assign_attrs(later=True),
                node.provenance_spec.append_operations(
                    AssignAttrsOperation(attrs={"later": True})
                ),
                replay_source_data=None,
            )
            row = next(
                row
                for row in node.derivation_display_rows
                if row.replay_ref is not None
                and isinstance(
                    controller._display_spec_for_row(node, row)._operation_for_ref(
                        row.replay_ref
                    ),
                    ModelFitOperation,
                )
            )
            assert controller._can_revert_row(node, row) == (True, "")
            later_rows.append((node.uid, row))
        if multiple:
            controller.revert_rows(later_rows)
        else:
            controller.revert_row(later_rows[0][1])
        for node in nodes:
            xr.testing.assert_identical(node.slicer_area._data, selected)
            saved_input = node.provenance_spec.root_input
            assert saved_input is not None
            assert not saved_input.follow_source
            assert saved_input.revision_id == checkpoint
            assert saved_input.source_spec is None
            store.bind(node.current_revision_id, node.provenance_spec)
            assert node.provenance_spec.root_input.producer_revision_id == checkpoint
            entries = provenance_code_trust_entries(
                node.provenance_spec, location_prefix="runtime", input_store=store
            )
            assert entries
            assert (
                node.slicer_area._stored_code_authorizer(entries) is not None
            ) is approved
        saved = tmp_path / "pinned-fit.itws"
        workspace.saving._save_workspace_document(saved)
        assert checkpoint in {
            entry["revision_id"]
            for entry in _current_workspace_manifest(saved)["provenance_revisions"]
        }
        (data + 100).to_netcdf(path, engine="h5netcdf", mode="w")
        for node in nodes:
            assert not node.reloadable
            assert manager._operations.update(node.uid)
            xr.testing.assert_identical(node.slicer_area._data, selected)


def test_recorded_resolved_input_with_nan_parameters_applies_transform_once(
    manager_context,
) -> None:
    data = xr.DataArray(np.arange(5.0), dims="x", coords={"x": np.arange(5.0)})
    source_spec = full_data(ShiftOperation(shift=1.0, along="x"))
    resolved = source_spec.apply(data)
    with manager_context() as manager:
        store = manager._provenance_revisions
        raw_id = store.add(data)
        recipe = store.normalize_provenance(
            source_spec, replay_source_revision_id=raw_id
        )
        revision_id = store.add(resolved, recipe)
        source = ScriptInput(
            name="data",
            revision_id=raw_id,
            resolved_revision_id=revision_id,
            source_spec=source_spec,
        )
        recorded = manager._operations.graph.resolve_recorded_input(source)
        xr.testing.assert_identical(recorded, resolved)


def test_manager_mixed_revert_restores_checkpoint_and_rebuilds_legacy_recipe(
    qtbot, monkeypatch, tmp_path, manager_context
) -> None:
    data = xr.DataArray(
        np.arange(1.0, 16.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    operation = NormalizeOperation(dims=("x",))
    paths = [tmp_path / "recorded.nc", tmp_path / "legacy.nc"]
    for path in paths:
        data.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager._workspace_controller.local_code_edit = _authorize_local_edit
        recorded = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
            provenance_spec=_manager_replay_file_spec(paths[0]),
            show=False,
        )
        node = manager._node_for_target(recorded)
        publish_legacy_result(
            node,
            operation.apply(data),
            _manager_replay_file_spec(paths[0], operation),
            replay_source_data=None,
        )
        legacy = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(
                operation.apply(data), _in_manager=True
            ),
            provenance_spec=_manager_replay_file_spec(paths[1], operation),
            show=False,
        )
        for path in paths:
            (data + 100).to_netcdf(path, engine="h5netcdf", mode="w")
        legacy_node = manager._node_for_target(legacy)
        controller = manager._provenance_edit_controller
        monkeypatch.setattr(controller, "_confirm_revert", lambda: True)
        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda _title, error: (_ for _ in ()).throw(error),
        )
        select_tools(manager, [recorded, legacy])
        controller._apply_multiple_rows(
            [
                (node.uid, node.derivation_display_rows[0]),
                (legacy_node.uid, legacy_node.derivation_display_rows[0]),
            ],
            action="revert",
        )
        xr.testing.assert_identical(node.data_for_role("source"), data)
        xr.testing.assert_identical(legacy_node.data_for_role("source"), data + 100)


def test_manager_checkpoint_batch_materializes_all_targets_before_restoring(
    qtbot, monkeypatch, tmp_path, manager_context
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    path = tmp_path / "source.nc"
    data.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        nodes = []
        target_rows = []
        for _ in range(2):
            index = manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
                provenance_spec=_manager_replay_file_spec(path),
                show=False,
            )
            node = manager._node_for_target(index)
            normalize = NormalizeOperation(dims=("x",))
            publish_legacy_result(
                node,
                normalize.apply(data),
                _manager_replay_file_spec(path, normalize),
                replay_source_data=None,
            )
            node.revision_id_for_role("source")
            publish_legacy_result(
                node,
                data + 10,
                _manager_replay_file_spec(
                    path, normalize, AssignAttrsOperation(attrs={"current": True})
                ),
                replay_source_data=None,
            )
            nodes.append(node)
            row = next(
                row
                for row in node.derivation_display_rows
                if row.replay_ref is not None
                and row.replay_ref.kind == "operation"
                and row.replay_ref.operation_index == 0
            )
            target_rows.append((node.uid, row))
        editor = manager._provenance_edit_controller
        monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
        failures = []
        monkeypatch.setattr(editor, "_show_failed", lambda *args: failures.append(args))
        monkeypatch.setattr(editor, "_show_unavailable", pytest.fail)
        monkeypatch.setattr(
            nodes[1], "materialize_pending_workspace_payload", lambda: False
        )
        select_tools(manager, [node.index for node in nodes])
        manager._update_info()

        editor.revert_rows(target_rows)

        assert len(failures) == 1
        for node in nodes:
            xr.testing.assert_identical(node.current_source_data(), data + 10)


@pytest.mark.parametrize("lifecycle", ["original", "duplicate", "shared", "promote"])
def test_manager_repeated_shift_restores_primary_checkpoints_after_sources_close(
    qtbot, monkeypatch, manager_context, lifecycle
) -> None:
    data = xr.DataArray(
        np.arange(1.0, 16.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
        name="sample",
    )
    correction = xr.DataArray([0.0, 0.05, -0.05], dims="x", coords={"x": np.arange(3)})
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True), show=False
        )
        if lifecycle == "promote":
            target = manager.add_imagetool_child(
                erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
                target,
                show=False,
            )
        auxiliary = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(correction, _in_manager=True),
            show=False,
        )
        node = manager._node_for_target(target)
        operation = NormalizeOperation(dims=("x",))
        normalized = operation.apply(data)
        publish_legacy_result(
            node, normalized, full_data(operation), replay_source_data=data
        )
        normalized_revision = node.current_revision_id
        normalized_spec = node.provenance_spec
        for _ in range(2):
            current = node.data_for_role("source")
            spec = _legacy_two_input_spec(
                manager,
                (target, auxiliary),
                ShiftFromInputOperation(along="eV", negate=False),
                active_name="shifted",
                detached_input_uid=node.uid,
                data_role="source",
                input_names=("data", "shift"),
            )
            shifted = erlab.analysis.transform.shift(current, correction, along="eV")
            publish_legacy_result(node, shifted, spec, replay_source_data=current)
        manager._remove_imagetool(auxiliary)
        if lifecycle in {"duplicate", "shared"}:
            original = target
            target = manager.duplicate_imagetool(target)
            if lifecycle == "duplicate":
                manager._remove_imagetool(original)
            node = manager._node_for_target(target)
        elif lifecycle == "promote":
            target = manager.promote_child_imagetool(node.uid)
            node = manager._node_for_target(target)
        controller = manager._provenance_edit_controller
        monkeypatch.setattr(controller, "_confirm_revert", lambda: True)
        monkeypatch.setattr(
            manager._operations.graph,
            "replay_edit",
            lambda *args, **kwargs: pytest.fail(
                "Restoring a checkpoint ran provenance"
            ),
        )

        def revert_to_normalized(window):
            manager._metadata_node_uid = window.uid
            row = next(
                row
                for row in window.derivation_display_rows
                if row.revision_id == normalized_revision
            )
            assert controller.can_revert_row(row) == (True, "")
            controller.revert_row(row)
            xr.testing.assert_identical(window.current_source_data(), normalized)
            assert window.current_revision_id == normalized_revision
            assert window.provenance_spec == normalized_spec

        revert_to_normalized(node)
        store = manager._provenance_revisions
        store.bind(node.current_revision_id, node.provenance_spec)
        saved_input = node.provenance_spec.root_input
        assert saved_input is not None
        assert not saved_input.follow_source
        assert saved_input.source_spec is None
        xr.testing.assert_identical(store.resolve_data(normalized_revision), normalized)
        saved_spec = saved_input.parsed_provenance_spec()
        store.bind(saved_input.revision_id, saved_spec)
        assert any(
            isinstance(step.operation, NormalizeOperation)
            for step in node.provenance_spec.steps
        )
        assert all(
            not isinstance(step.operation, ShiftFromInputOperation)
            for step in node.provenance_spec.steps
        )
        if lifecycle == "shared":
            # The copy releases its restored revision. The original still needs
            # that checkpoint to undo both shifts without running either one.
            node.slicer_area.replace_source_data(data * 5)
            assert node.current_revision_id != normalized_revision
            revert_to_normalized(manager._node_for_target(original))
        for index in tuple(manager._tool_graph.root_wrappers):
            manager._remove_imagetool(index)
        assert manager._provenance_revisions.revision_ids == frozenset()


def test_manager_recorded_input_edit_uses_captured_data_and_open_input_is_independent(
    qtbot, manager_context
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    correction = xr.DataArray([0.0, 0.05, -0.05], dims="x", coords={"x": np.arange(3)})
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True), show=False
        )
        auxiliary = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(correction, _in_manager=True),
            show=False,
        )
        node = manager._node_for_target(target)
        spec = _legacy_two_input_spec(
            manager,
            (target, auxiliary),
            ShiftFromInputOperation(along="eV", negate=False),
            active_name="shifted",
            detached_input_uid=node.uid,
            data_role="source",
            input_names=("data", "shift"),
        )
        expected = erlab.analysis.transform.shift(data, correction, along="eV")
        publish_legacy_result(node, expected, spec, replay_source_data=data)
        parent = manager._node_for_target(auxiliary)
        parent.slicer_area.replace_source_data(correction + 0.1)
        parent._set_source_state("stale")
        pinned_input = spec.script_inputs[1].model_copy(update={"follow_source": False})
        plan = manager._operations.graph.plan_inputs(
            (pinned_input,), target_node_uid=node.uid, mode="reload"
        )
        assert plan.unavailable_reason is None
        assert plan.editors == ()
        controller = manager._provenance_edit_controller
        replayed = controller._replay_candidate_result(node, "display", spec).data
        xr.testing.assert_identical(replayed, expected)
        manager._metadata_node_uid = node.uid
        row = node.derivation_display_rows[-1].materialized_children()[0]
        assert not row.on_primary_chain
        assert not controller.can_revert_row(row)[0]
        assert controller.can_open_input_row(row) == (True, "")
        previous_count = manager.ntools
        controller.open_input_row(row)
        assert manager.ntools == previous_count + 1
        opened = manager._node_for_target(manager._tool_graph.next_index - 1)
        xr.testing.assert_identical(opened.current_public_data(), correction)
        ToolNamespace(opened)[:] = 100.0
        xr.testing.assert_identical(
            opened.current_public_data(), xr.full_like(correction, 100.0)
        )
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(
                spec.script_inputs[1].revision_id
            ),
            correction,
        )


@pytest.mark.parametrize("nonuniform", [False, True])
def test_manager_detached_file_provenance_metadata_and_reload_roundtrip(
    qtbot,
    accept_dialog,
    tmp_path: pathlib.Path,
    test_data,
    nonuniform: bool,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    from erlab._provenance import Application, FileLoad

    if nonuniform:
        test_data = test_data.assign_coords(alpha=[0.0, 0.25, 1.1, 3.0, 10.0])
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

        root_tool = manager.get_imagetool(0)

        def _detach_average(dialog) -> None:
            dialog.dim_checks["alpha"].setChecked(True)
            set_transform_launch_mode(dialog, "detach")

        accept_dialog(root_tool.mnb._aggregate, pre_call=_detach_average)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        workspace = tmp_path / "aggregated.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager.ntools == 2
        detached = manager._tool_graph.root_wrappers[1]
        detached_tool = manager.get_imagetool(1)
        assert detached.parent_uid is None
        assert detached.output_id is None
        assert detached.source_spec is None
        assert detached.provenance_spec is not None
        graph = manager._operations.graph
        origin, result = graph.recorded_lineage(graph.current_revision(detached.uid))
        assert isinstance(origin.producer, FileLoad)
        assert origin.producer.source.path == str(file_path)
        assert origin.producer.call.target == "xarray.load_dataarray"
        assert isinstance(result.producer, Application)
        assert result.producer.revisions_by_slot() == {"data": origin.revision_id}
        assert result.producer.operation == QSelAggregationOperation(dims=("alpha",))
        assert graph.followed_entries(detached.uid) == {manager._node_for_target(0).uid}
        assert detached.reloadable
        assert detached_tool.slicer_area._file_path is None

        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info()
        assert metadata_detail_map(manager)["File"] == str(file_path)
        manager.tree_view.clearSelection()
        select_tools(manager, [1])
        manager._update_actions()
        manager._update_info()
        assert metadata_detail_map(manager)["Inputs"] == "data: ImageTool 0"
        assert "Load data from file 'scan.h5'" in metadata_derivation_texts(manager)
        assert manager.reload_action.isVisible()

        updated = test_data + 100
        updated.to_netcdf(file_path, engine="h5netcdf")

        with qtbot.wait_signal(detached_tool.slicer_area.sigDataChanged):
            manager.reload_selected()

        assert detached.parent_uid is None
        assert detached.output_id is None
        assert detached.source_spec is None
        assert detached.provenance_spec is not None
        assert detached_tool.slicer_area._file_path is None
        xr.testing.assert_identical(
            fetch(1).rename(None),
            updated.astype(np.float64).qsel.mean("alpha").rename(None),
        )

        file_path.unlink()
        manager._update_actions()
        assert not detached.reloadable
        assert manager.reload_action.isVisible()
        assert manager.reload_action.isEnabled()
        assert str(file_path) in manager.reload_action.toolTip()


def test_manager_workspace_loads_legacy_321_provenance_payload(
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")
    legacy_payload = {
        "schema_version": 1,
        "kind": "script",
        "start_label": "Load data from file 'scan.h5'",
        "seed_code": (
            "import xarray\n\n"
            f"derived = xarray.load_dataarray({str(file_path)!r}, "
            'engine="h5netcdf").astype("float64")'
        ),
        "active_name": "derived",
        "file_load_source": {
            "path": str(file_path),
            "loader_label": "Load Function",
            "loader_text": "xarray.load_dataarray",
            "kwargs_text": 'engine="h5netcdf"',
            "load_code": (
                "import xarray\n\n"
                f"data = xarray.load_dataarray({str(file_path)!r}, "
                'engine="h5netcdf").astype("float64")'
            ),
        },
        "operations": [
            {
                "op": "script_code",
                "label": 'Average(dims=("alpha",))',
                "code": 'derived = derived.qsel.average("alpha")',
                "copyable": True,
            }
        ],
    }

    with manager_context() as manager:
        manager.add_imagetool(
            itool(test_data, manager=False, execute=False), show=False
        )
        controller = manager._workspace_controller
        tree = controller.saving._to_datatree()
        tree["0/imagetool"].attrs["manager_node_provenance_spec"] = json.dumps(
            legacy_payload
        )
        manager.remove_all_tools()
        controller.loading._load_workspace_node(tree["0"])
        assert manager.ntools == 1
        loaded = manager._tool_graph.root_wrappers[0]
        assert loaded.provenance_spec is not None
        assert loaded.provenance_spec.schema_version == 3
        assert loaded.provenance_spec.kind == "script"
        assert loaded.provenance_spec.file_load_source is not None
        assert loaded.provenance_spec.file_load_source.replay_call is None
        assert not loaded.reloadable

        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        manager._update_info()
        assert metadata_detail_map(manager)["File"] == str(file_path)
        assert metadata_derivation_texts(manager) == [
            "Load data from file 'scan.h5'",
            "Aggregate",
        ]


def test_manager_prompt_replay_input_name_accept_cancel_and_invalid(
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class _Node:
        def __init__(self, name: str | None) -> None:
            self.data = xr.DataArray(np.arange(2), dims=("x",), name=name)

        def _metadata_data(self) -> xr.DataArray:
            return self.data

    class _FakeLineEdit:
        def __init__(self) -> None:
            self.validator_set = False
            self.selected = False

        def setValidator(self, _validator) -> None:
            self.validator_set = True

        def selectAll(self) -> None:
            self.selected = True

    class _FakeInputDialog:
        InputMode = QtWidgets.QInputDialog.InputMode
        responses: typing.ClassVar[list[tuple[int, str]]] = []
        instances: typing.ClassVar[list[typing.Any]] = []

        def __init__(self, _parent) -> None:
            self.line_edit = _FakeLineEdit()
            self.initial_text = ""
            self._result, self._text = self.responses.pop(0)
            self.instances.append(self)

        def setWindowTitle(self, _title: str) -> None:
            pass

        def setLabelText(self, _text: str) -> None:
            pass

        def setTextValue(self, text: str) -> None:
            self.initial_text = text

        def setInputMode(self, _mode) -> None:
            pass

        def findChild(self, _cls):
            return self.line_edit

        def exec(self) -> int:
            return self._result

        def textValue(self) -> str:
            return self._text

    accepted = int(QtWidgets.QDialog.DialogCode.Accepted)
    rejected = int(QtWidgets.QDialog.DialogCode.Rejected)
    _FakeInputDialog.responses = [
        (rejected, ""),
        (accepted, "bad-name"),
        (accepted, " custom_source "),
    ]
    monkeypatch.setattr(QtWidgets, "QInputDialog", _FakeInputDialog)

    with manager_context() as manager:
        assert manager._prompt_replay_input_name(_Node("data")) is None
        assert _FakeInputDialog.instances[0].initial_text == "source_data"
        assert _FakeInputDialog.instances[0].line_edit.validator_set
        assert _FakeInputDialog.instances[0].line_edit.selected

        assert manager._prompt_replay_input_name(_Node("valid_name")) is None
        assert _FakeInputDialog.instances[1].initial_text == "valid_name"

        assert manager._prompt_replay_input_name(_Node(None)) == "custom_source"
        assert _FakeInputDialog.instances[2].initial_text == "source_data"


def test_manager_nonuniform_transform_children_refresh_from_public_data(
    qtbot,
    accept_dialog,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(20).reshape((5, 4)).astype(float),
        dims=["x", "y"],
        coords={"x": [0.0, 0.2, 0.8, 1.4, 2.0], "y": np.arange(4)},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        assert parent_tool.slicer_area.data.dims == ("x_idx", "y")

        def _nest_coarsen(dialog) -> None:
            assert "x_idx" not in dialog.dim_checks
            dialog.dim_checks["x"].setChecked(True)
            dialog.window_spins["x"].setValue(2)
            dialog.boundary_combo.setCurrentText("trim")
            dialog.side_combo.setCurrentText("left")
            dialog.coord_func_combo.setCurrentText("mean")
            dialog.reducer_combo.setCurrentText("mean")
            set_transform_launch_mode(dialog, "nest")

        accept_dialog(parent_tool.mnb._coarsen, pre_call=_nest_coarsen)

        parent = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)

        child_uid = parent._childtool_indices[0]
        child_tool = manager.get_imagetool(child_uid)

        graph = manager._operations.graph
        assert graph.followed_entries(child_uid) == {parent.uid}
        expected = data.coarsen(
            x=2, boundary="trim", side="left", coord_func="mean"
        ).mean()
        xr.testing.assert_identical(child_tool.slicer_area.displayed_data, expected)

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)
        derivation = metadata_derivation_texts(manager)
        assert (
            manager._node_for_target(0).uid
            in manager.metadata_provenance_page.sources.text()
        )
        assert derivation == ["Coarsen"]

        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(
            manager._details_panel, "_checkpoint_name", lambda *_args: "data"
        )
        manager._copy_full_derivation_code()
        code = copied.pop()
        assert "x_idx" not in code
        namespace = _exec_generated_code(code, {"data": data})
        xr.testing.assert_identical(namespace["coarsened"], expected)

        updated = data.copy(deep=True)
        updated.data = np.asarray(updated.data) * 2

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        assert graph.is_stale(child_uid)
        xr.testing.assert_identical(child_tool.slicer_area.displayed_data, expected)
        manager.metadata_provenance_page.update_button.click()
        assert not graph.is_stale(child_uid)
        xr.testing.assert_identical(
            child_tool.slicer_area.displayed_data,
            updated.coarsen(
                x=2, boundary="trim", side="left", coord_func="mean"
            ).mean(),
        )


@pytest.mark.parametrize("legacy_capture", [False, True], ids=["graph", "legacy"])
def test_filtered_replacement_releases_only_unclaimed_display(
    manager_context, legacy_capture
) -> None:
    from dask.callbacks import Callback

    from erlab._provenance import Follow

    scan = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        dims=("x", "y"),
        coords={"x": np.arange(4.0), "y": np.arange(6.0)},
        name="scan",
    ).chunk({"x": 2})
    with manager_context() as manager:
        manager.add_imagetool(
            itool(scan, manager=False, execute=False, auto_compute=False), show=False
        )
        node = manager._node_for_target(0)
        graph = manager._operations.graph
        store = manager._provenance_revisions
        normalize = NormalizeOperation(dims=("x",), mode="min")
        node.slicer_area._accept_display_filter(normalize)
        filtered = graph.current_revision(node.uid)
        assert store._captured_data(filtered).chunks is not None
        if legacy_capture:
            manager.add_imagetool(
                itool(
                    graph.data(filtered),
                    manager=False,
                    execute=False,
                    auto_compute=False,
                ),
                provenance_spec=script(
                    start_label="Saved filter",
                    root_input=ScriptInput(name="data", revision_id=filtered),
                ),
                show=False,
            )

        graph.adopt_checkpoint("second", filtered, graph.data(filtered))
        manager._operations.submit(
            IselOperation(kwargs={"x": slice(0, 2)}),
            {"data": Follow(node.uid, role="displayed")},
            placement="replace",
            destination=node.uid,
            output_name="cropped",
        )
        assert graph.current_revision(node.uid) != filtered
        assert not graph.is_virtual(filtered)
        assert store.has_data(filtered)

        computations = []
        with Callback(start=lambda _graph: computations.append(None)):
            with store.retain((filtered,)):
                graph.remove_entry("second")
                assert (filtered in graph.checkpoint_ids) is legacy_capture
                assert store.has_data(filtered)
            assert store.has_data(filtered) is legacy_capture
            assert filtered in store
        assert not computations
        expected = normalize.apply(scan)
        xr.testing.assert_identical(graph.data(filtered), expected)
        if legacy_capture:
            xr.testing.assert_identical(store.resolve_data(filtered), expected)


def test_manager_transform_launch_modes_refresh_nested_and_detached(
    qtbot,
    monkeypatch,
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

        parent_tool = manager.get_imagetool(0)

        def _nest_average(dialog) -> None:
            set_transform_launch_mode(dialog, "nest")
            assert dialog.launch_mode_combo.toolTip()
            dialog.dim_checks["x"].setChecked(True)

        accept_dialog(parent_tool.mnb._aggregate, pre_call=_nest_average)

        parent = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)

        child_uid = parent._childtool_indices[0]
        child_node = manager._child_node(child_uid)
        assert child_node.parent_uid == parent.uid
        child_tool = manager.get_imagetool(child_uid)
        xr.testing.assert_identical(
            child_tool.slicer_area._data.rename(None),
            data.qsel.mean("x").rename(None),
        )

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)
        details = metadata_detail_map(manager)
        assert details["Kind"] == "ImageTool"
        assert "Added" in details
        derivation = metadata_derivation_texts(manager)
        assert any("Aggregate" in line for line in derivation)
        assert not any("rename(" in line for line in derivation)

        copied: list[str] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "copy_to_clipboard",
            lambda text: copied.append(text) or text,
        )

        def _replace_average(dialog) -> None:
            dialog.dim_checks["y"].setChecked(True)
            set_transform_launch_mode(dialog, "replace")

        accept_dialog(child_tool.mnb._aggregate, pre_call=_replace_average)

        graph = manager._operations.graph
        expected = data.qsel.mean("x").qsel.mean("y")
        expected_steps = [
            QSelAggregationOperation(dims=("x",)),
            QSelAggregationOperation(dims=("y",)),
        ]
        assert graph.followed_entries(child_uid) == {parent.uid}
        lineage = graph.recorded_lineage(graph.current_revision(child_uid))
        assert [r.producer.operation for r in lineage[1:]] == expected_steps
        xr.testing.assert_identical(child_tool.slicer_area.displayed_data, expected)

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)
        derivation = metadata_derivation_texts(manager)
        assert (
            manager._node_for_target(0).uid
            in manager.metadata_provenance_page.sources.text()
        )
        assert derivation == ["Aggregate", "Aggregate"]
        rows = [0, 1]
        manager.metadata_derivation_list.setFocus()
        clipboard = QtWidgets.QApplication.clipboard()
        select_metadata_rows(manager, rows)
        qtbot.keyClick(
            manager.metadata_derivation_list,
            QtCore.Qt.Key.Key_C,
            QtCore.Qt.KeyboardModifier.ControlModifier,
        )
        selected_namespace = _exec_generated_code(
            clipboard.text(),
            {"data": data.copy(deep=True)},
        )
        assert clipboard.mimeData().hasFormat(
            manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME
        )
        xr.testing.assert_identical(selected_namespace["aggregated"], expected)

        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        clipboard.clear()
        trigger_menu_action(menu, manager._metadata_copy_selected_action)
        selected_namespace = _exec_generated_code(clipboard.text(), {"data": data})
        xr.testing.assert_identical(selected_namespace["aggregated"], expected)

        inputs = {}

        def checkpoint(key, _reserved):
            inputs["source_data"] = ToolsNamespace(manager).checkpoint(key)
            return "source_data"

        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
        trigger_menu_action(menu, manager._metadata_copy_full_action)
        full_namespace = _exec_generated_code(copied.pop(), inputs)
        xr.testing.assert_identical(full_namespace["aggregated"], expected)

        updated = data.copy(deep=True)
        updated.data = np.asarray(updated.data) * 2

        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        assert graph.is_stale(child_uid)
        manager.metadata_provenance_page.update_button.click()
        assert not graph.is_stale(child_uid)
        xr.testing.assert_identical(
            child_tool.slicer_area._data.rename(None),
            updated.qsel.mean("x").qsel.mean("y").rename(None),
        )

        def _detach_average(dialog) -> None:
            dialog.dim_checks["x"].setChecked(True)
            set_transform_launch_mode(dialog, "detach")

        accept_dialog(parent_tool.mnb._aggregate, pre_call=_detach_average)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        detached = manager._tool_graph.root_wrappers[1]
        assert detached.source_spec is None
        assert detached.provenance_spec is not None
        assert detached.replay_source_data is None
        assert graph.followed_entries(detached.uid) == {parent.uid}
        seed_revision = graph.current_revision(parent.uid)
        assert manager._provenance_revisions.has_data(seed_revision)
        detached_tool = manager.get_imagetool(1)
        first = graph.current_revision(detached.uid)

        accept_dialog(detached_tool.mnb._aggregate, pre_call=_replace_average)
        assert detached.source_spec is None
        assert detached.provenance_spec is not None
        assert graph.followed_entries(detached.uid) == {parent.uid}
        lineage = graph.recorded_lineage(graph.current_revision(detached.uid))
        assert [r.revision_id for r in lineage[:-1]] == [seed_revision, first]
        assert [r.producer.operation for r in lineage[1:]] == expected_steps
        xr.testing.assert_identical(
            detached_tool.slicer_area._data.rename(None),
            updated.qsel.mean("x").qsel.mean("y").rename(None),
        )
        detached_before = detached_tool.slicer_area._data.copy(deep=True)

        manager.tree_view.clearSelection()
        select_tools(manager, [1])
        manager._update_info()
        detached_derivation = metadata_derivation_texts(manager)
        assert (
            manager._node_for_target(0).uid
            in manager.metadata_provenance_page.sources.text()
        )
        assert [label for label in detached_derivation if "Aggregate" in label] == [
            derivation[i] for i in rows
        ]
        duplicated_detached_index = typing.cast("int", manager.duplicate_imagetool(1))
        duplicated_detached = manager._tool_graph.root_wrappers[
            duplicated_detached_index
        ]
        assert duplicated_detached.source_spec is None
        assert duplicated_detached.provenance_spec == detached.provenance_spec
        assert duplicated_detached.replay_source_data is None
        assert duplicated_detached.current_revision_id == detached.current_revision_id
        xr.testing.assert_identical(
            manager.get_imagetool(duplicated_detached_index).slicer_area._data.rename(
                None
            ),
            detached_tool.slicer_area._data.rename(None),
        )

        manual = xr.DataArray(
            np.arange(5, dtype=float) + 100.0,
            dims=["z"],
            coords={"z": data["z"].values},
            name=child_tool.slicer_area._data.name,
        )
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(child_uid, manual)
        xr.testing.assert_identical(fetch(child_uid), manual)

        # Supplying a frame overrides the values, not the live calculation.
        assert graph.has_recipe(child_uid)
        assert graph.followed_entries(child_uid) == {parent.uid}
        assert child_node.parent_uid == parent.uid
        updated2 = data.copy(deep=True)
        updated2.data = np.asarray(updated2.data) * 3
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated2)

        assert graph.is_stale(child_uid)
        xr.testing.assert_identical(fetch(child_uid), manual)
        assert manager._operations.update(child_uid)
        xr.testing.assert_identical(
            fetch(child_uid), updated2.qsel.mean("x").qsel.mean("y")
        )
        assert graph.is_stale(detached.uid)
        assert graph.is_stale(duplicated_detached.uid)
        xr.testing.assert_identical(detached_tool.slicer_area._data, detached_before)

        manager.tree_view.clearSelection()
        select_tools(manager, [1])
        manager._update_info()
        inputs.clear()
        manager._metadata_copy_full_action.trigger()
        detached_namespace = _exec_generated_code(copied.pop(), inputs)
        xr.testing.assert_identical(detached_namespace["aggregated"], detached_before)
        manager.metadata_provenance_page.update_button.click()
        assert not graph.is_stale(detached.uid)
        xr.testing.assert_identical(
            detached_tool.slicer_area.displayed_data,
            updated2.qsel.mean("x").qsel.mean("y"),
        )
        assert graph.is_stale(duplicated_detached.uid)
        xr.testing.assert_identical(
            duplicated_detached.slicer_area.displayed_data, detached_before
        )

        manager.tree_view.clearSelection()
        manager._update_info()
        assert metadata_detail_map(manager) == {}
        assert metadata_derivation_texts(manager) == []
        assert manager._build_metadata_derivation_menu() is None

        select_tools(manager, [0])
        select_child_tool(manager, child_uid)
        manager._update_info()
        assert metadata_detail_map(manager) == {}
        # The source and the updated child have no common edit target.
        assert manager.metadata_derivation_list.topLevelItemCount() == 1
        assert manager.metadata_derivation_list.topLevelItem(0).isDisabled()
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert not manager._metadata_edit_step_action.isEnabled()
        assert not manager._metadata_revert_step_action.isEnabled()
        assert not manager._metadata_delete_step_action.isEnabled()


@pytest.mark.parametrize("unavailable", [True, False])
def test_reload_reads_a_deferred_result_once_before_publication(
    monkeypatch, manager_context, tmp_path, unavailable
) -> None:
    import dask.array as da
    from dask import delayed

    from erlab._provenance import _execution

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))

    values = data.values + 2
    reads = 0

    @delayed
    def read():
        nonlocal reads
        reads += 1
        if unavailable:
            raise OSError("output source unavailable")
        return values

    output = data.copy(data=da.from_delayed(read(), shape=data.shape, dtype=float))
    output = output.chunk({"y": 2})
    path = tmp_path / "scan.nc"
    data.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        store = manager._provenance_revisions
        raw = store.add(data, _manager_replay_file_spec(path))
        spec = script(
            start_label="Recorded input",
            primary_input="raw",
            active_name="raw",
            script_inputs=(ScriptInput(name="raw", revision_id=raw),),
        )
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data),
            provenance_spec=spec,
            show=False,
        )
        node = manager._node_for_target(index)
        original_spec = node.provenance_spec
        original_snapshot = node.snapshot_token
        staged = store.stage()
        staged.add(data)
        result = _execution.ReplayResult(output, spec, staged)
        monkeypatch.setattr(
            _execution, "replay_program", lambda *args, **kwargs: result
        )
        initial = store.revision_ids
        failures = []
        monkeypatch.setattr(
            manager._operations.graph, "_update_failed", failures.append
        )
        updated = manager._lineage_controller._reload_target(index)
        if unavailable:
            assert not updated
            (failure,) = failures
            assert isinstance(failure, OSError)
            assert store.revision_ids == initial
            assert node.provenance_spec == original_spec
            assert node.snapshot_token == original_snapshot
            xr.testing.assert_identical(node.current_source_data(), data)
        else:
            assert updated
            values[:] = -1
            current = node.current_source_data()
            assert current.chunks == output.chunks
            xr.testing.assert_identical(current.compute(), data + 2)
        assert reads == 1


@pytest.mark.parametrize("choice", ["cancel", "new", "replace", "failed_new"])
def test_reloaded_fallback_captures_exist_before_publication(
    monkeypatch, manager_context, tmp_path, choice: str
) -> None:
    current = xr.DataArray(
        np.zeros((2, 2)), dims=("x", "y"), coords={"x": [0.0, 1.0], "y": [0.0, 1.0]}
    )
    expected = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [10.0, 11.0], "y": [10.0, 11.0, 12.0]},
    )
    path = tmp_path / "scan.nc"
    current.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        store = manager._provenance_revisions
        raw = store.add(current, _manager_replay_file_spec(path))
        fallback = script(
            start_label="Recorded input",
            primary_input="raw",
            active_name="raw",
            script_inputs=(ScriptInput(name="raw", revision_id=raw),),
        )
        spec = script(
            start_label="Recorded result",
            primary_input="data",
            active_name="data",
            script_inputs=(ScriptInput(name="data", provenance_spec=fallback),),
        )
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(current),
            provenance_spec=spec,
            show=False,
        )
        node = manager._node_for_target(index)
        failures = []
        if choice == "failed_new":
            register = manager._register_root_wrapper

            def reject(wrapper):
                register(wrapper)
                raise OSError("Could not open result")

            monkeypatch.setattr(manager, "_register_root_wrapper", reject)
            monkeypatch.setattr(
                manager._operations.graph, "_update_failed", failures.append
            )
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _details: "new" if choice == "failed_new" else choice,
        )
        observed: list[str] = []

        def check_published_inputs():
            for published in manager._tool_graph.nodes.values():
                published_spec = published.provenance_spec
                if published_spec is None:
                    continue
                for item in published_spec.replay_inputs:
                    for revision_id in (item.revision_id, item.resolved_revision_id):
                        if revision_id is not None:
                            assert store.has_data(revision_id)
                            observed.append(revision_id)

        manager._sigReloadLinkers.connect(check_published_inputs)
        expected.to_netcdf(path, engine="h5netcdf")
        initial = store.revision_ids
        accepted = manager._lineage_controller._reload_target(index)
        if choice in {"cancel", "failed_new"}:
            assert not accepted
            if choice == "failed_new":
                (failure,) = failures
                assert isinstance(failure, OSError)
            assert manager.ntools == 1
            assert store.revision_ids == initial
            xr.testing.assert_identical(node.current_source_data(), current)
        else:
            assert accepted
            target = manager._node_for_target(1) if choice == "new" else node
            captured = target.provenance_spec.script_inputs[0].revision_id
            assert captured is not None
            assert store.has_data(captured)
            xr.testing.assert_identical(store.resolve_data(captured), expected)
            xr.testing.assert_identical(target.current_source_data(), expected)
            if choice == "new":
                assert captured in observed
                xr.testing.assert_identical(node.current_source_data(), current)


@pytest.mark.parametrize("valid", [True, False])
def test_provenance_edit_captures_follow_validation_and_adoption(
    qtbot, manager_context, valid: bool
) -> None:
    from erlab.interactive.imagetool.manager._provenance_edit._controller import (
        _ProvenanceReplayFailure,
    )

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data), show=False
        )
        node = manager._node_for_target(index)
        store = manager._provenance_revisions
        raw = store.add(data + 1 if valid else xr.DataArray(1.0))
        fallback = script(
            start_label="Recorded input",
            primary_input="raw",
            active_name="raw",
            script_inputs=(
                ScriptInput(name="raw", revision_id=raw, follow_source=False),
            ),
        )
        candidate = script(
            start_label="Recorded result",
            primary_input="data",
            active_name="data",
            script_inputs=(ScriptInput(name="data", provenance_spec=fallback),),
        )
        controller = manager._provenance_edit_controller
        initial = store.revision_ids
        preview = controller._replay_candidate_result(node, "display", candidate)
        assert preview.revisions is not None
        assert store.revision_ids == initial
        if not valid:
            with pytest.raises(_ProvenanceReplayFailure):
                controller._validated_edit(
                    node, "display", candidate, where="validating the edit"
                )
            assert store.revision_ids == initial
            xr.testing.assert_identical(node.current_source_data(), data)
            return
        controller._validate_and_replace(node, "display", candidate)
        captured = node.provenance_spec.script_inputs[0].revision_id
        assert captured is not None
        assert store.has_data(captured)
        xr.testing.assert_identical(store.resolve_data(captured), data + 1)
        xr.testing.assert_identical(node.current_source_data(), data + 1)


def _add_script_with_shared_file(qtbot, manager, path, scan):
    scan.to_netcdf(path, engine="h5netcdf")
    open_netcdf_scans(qtbot, manager, [path])
    source = manager._node_for_target(0)
    inputs = tuple(
        manager._lineage_controller._script_input_for_node(
            source, name=name, detached_input_uid=source.uid
        )
        for name in ("left", "right", "again")
    )
    spec = script(
        ScriptCodeOperation(label="Add", code="result = left + right + again"),
        start_label="Add scans",
        active_name="result",
        primary_input="left",
        script_inputs=inputs,
    )
    index = manager.add_imagetool(
        itool(scan * 3, manager=False, execute=False),
        provenance_spec=spec,
        show=False,
    )
    node = manager._node_for_target(index)
    return node, spec


def _assert_direct_sum(code):
    assert ".copy(" not in code
    for statement in ast.parse(code).body:
        assert not isinstance(statement, ast.FunctionDef)
        if isinstance(statement, ast.Assign):
            assert not isinstance(statement.value, ast.Name)


@pytest.mark.parametrize("export", ["manager", "standalone", "clipboard"])
def test_script_reads_shared_recorded_file_once(
    qtbot, manager_context, tmp_path, monkeypatch, export
):
    from erlab._provenance._model import parse_tool_provenance_spec

    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.nc"
    with manager_context() as manager:
        node, spec = _add_script_with_shared_file(qtbot, manager, path, scan)
        assert all(item.provenance_spec is None for item in spec.script_inputs)
        if export == "manager":
            code = copy_full_code_for_uid(monkeypatch, manager, node.uid)
            output = spec.active_name
        else:
            if export == "clipboard":
                select_tools(manager, [node.index])
                manager._update_info()
                (row,) = [
                    n
                    for n, entry in enumerate(
                        metadata_items(manager.metadata_derivation_list)
                    )
                    if (
                        item := entry.data(
                            0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE
                        )
                    )
                    and item.replay_ref is not None
                    and item.replay_ref.kind == "operation"
                    and not item.script_input_path
                ]
                select_metadata_rows(manager, [row])
                manager._copy_selected_derivation_code()
                copied = manager_details_panel._provenance_step_clipboard_payload(
                    QtWidgets.QApplication.clipboard().mimeData()
                ).spec
                from erlab._provenance._recorded_code import _emit_recorded_lineage

                output = copied.output_name
                code = _emit_recorded_lineage(
                    copied.history.lineage(),
                    output_name=output,
                    source_names={copied.primary: "left"},
                    scripts=copied.history.scripts,
                )
            else:
                portable = node.imagetool._portable_provenance(spec)
                copied = parse_tool_provenance_spec(portable.model_dump(mode="json"))
                code, output = copied.display_code(), copied.active_name
        # Paste substitutes the destination for the selected primary input.
        values = {"left": scan} if export == "clipboard" else {}
        xr.testing.assert_equal(_exec_generated_code(code, values)[output], scan * 3)
        _assert_direct_sum(code)
        replacement = tmp_path / "new.nc"
        (scan + 1).to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        with pytest.raises(OSError, match="changed"):
            _exec_generated_code(code, values)
        assert code.count("read_file_version(") == 1


@pytest.mark.parametrize("portable", [False, True])
def test_copy_script_after_file_changes(
    qtbot, manager_context, tmp_path, monkeypatch, portable
):
    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.nc"
    with manager_context() as manager:
        node, spec = _add_script_with_shared_file(qtbot, manager, path, scan)
        exported = node.imagetool._portable_provenance(spec)
        key = spec.script_inputs[0].revision_id
        if portable:
            # The exported history contains the calculation but no array.
            manager._remove_imagetools([node.index, 0])
            assert not manager._operations.graph.has_revision(key)
            index = manager.add_imagetool(
                itool(scan * 3, manager=False, execute=False),
                provenance_spec=exported,
                show=False,
            )
            node = manager._node_for_target(index)
        select_tools(manager, [node.index])
        manager._update_info()
        replacement = tmp_path / "new.nc"
        (scan + 1).to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        assert exported.display_code() is None

        copied = []
        warnings = []
        keys = []

        def name_checkpoint(revision, reserved):
            keys.append(revision)
            return "original_scan"

        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", name_checkpoint)
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(
            manager._details_panel,
            "_show_unavailable_replay_code_dialog",
            lambda *_: pytest.fail("Expected a specific file recovery action"),
        )
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "warning",
            lambda _, title, message: warnings.append(message),
        )
        manager._copy_full_derivation_code()
        if portable:
            assert keys == copied == []
            (warning,) = warnings
            assert path.name in warning
            assert "reload" in warning.lower()
        else:
            assert not warnings
            assert keys == [key]
            (code,) = copied
            assert str(path) not in code
            checkpoint = ToolsNamespace(manager).checkpoint(key)
            result = _exec_generated_code(code, {"original_scan": checkpoint})
            xr.testing.assert_identical(result[spec.active_name], scan * 3)


def test_pasted_script_keeps_both_managers_recorded_files(
    qtbot, manager_context, tmp_path, monkeypatch
):
    from erlab._provenance._model import parse_tool_provenance_spec

    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    with manager_context() as sender:
        result, spec = _add_script_with_shared_file(
            qtbot, sender, tmp_path / "first.nc", scan
        )
        copied = result.imagetool._portable_provenance(spec).model_dump(mode="json")
        sender_id = sender._operations.graph.link_id

    target = scan + 100
    path = tmp_path / "second.nc"
    target.to_netcdf(path, engine="h5netcdf")
    with manager_context() as receiver:
        receiver._workspace_controller.local_code_edit = _authorize_local_edit
        open_netcdf_scans(qtbot, receiver, [path])
        node = receiver._node_for_target(0)
        receiver._operations.paste(
            (node.uid,),
            SelectedSteps.from_program(parse_tool_provenance_spec(copied)),
            review=lambda _entries: None,
            source_graph_id=sender_id,
        )
        expected = target + scan * 2
        xr.testing.assert_equal(node.current_public_data(), expected)
        code = copy_full_code_for_uid(monkeypatch, receiver, node.uid)
        output = receiver._operations.output_name(node.uid)
        assert code.count("read_file_version(") == 2
        xr.testing.assert_equal(_exec_generated_code(code, {})[output], expected)
        _assert_direct_sum(code)
        exported = node.imagetool._portable_provenance(node.provenance_spec)
        saved = exported.model_dump(mode="json")

        # A later native step must keep the imported file in the same table.
        tools = ToolsNamespace(receiver)
        tools.itool(tools[0] + 1, manager=True, execute=False)
        continued = receiver._operations.portable_history(receiver._node_for_target(1))
        assert not continued.scripts
        assert len(continued.revisions) == 4
        output = continued.as_spec()
        code = output.display_code()
        xr.testing.assert_equal(
            _exec_generated_code(code, {})[output.active_name], expected + 1
        )

    restored = parse_tool_provenance_spec(saved)
    assert len(restored._recording.revisions) == 3
    code = restored.display_code()
    assert code.count("read_file_version(") == 2
    xr.testing.assert_equal(
        _exec_generated_code(code, {})[restored.active_name], expected
    )


@pytest.fixture
def selected_script_result(qtbot, manager_context, tmp_path):
    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        source = manager._lineage_controller._script_input_for_node(
            manager._node_for_target(0),
            name="values",
            source_spec=selection(IselOperation(kwargs={"x": slice(1, None)})),
        )
        program = script(
            ScriptCodeOperation(label="Double", code="result = values * 2"),
            start_label="Select rows",
            primary_input="values",
            active_name="result",
            script_inputs=(source,),
        )
        index = manager.add_imagetool(
            itool(scan[1:] * 2, manager=False, execute=False),
            provenance_spec=program,
            show=False,
        )
        tools = ToolsNamespace(manager)
        tools.itool(tools[index] + 1, manager=True, execute=False)
        saved = manager.get_imagetool(index + 1).to_dataset()
    tool = erlab.interactive.imagetool.ImageTool.from_dataset(saved)
    qtbot.addWidget(tool)
    return tool, path, scan


def test_appending_a_step_keeps_the_original_selection(selected_script_result):
    tool, _, scan = selected_script_result
    original = tool.provenance_spec
    extended = original.append_operations(RenameOperation(name="new"))
    (program,) = extended._recording.scripts.values()
    (item,) = program.script_inputs
    item.source_spec.update(
        selection(IselOperation(kwargs={"x": slice(2, None)})).model_dump(mode="json")
    )
    code = original.display_code()
    xr.testing.assert_identical(
        _exec_generated_code(code, {})[original.active_name], scan[1:] * 2 + 1
    )


def test_reload_rebinds_the_selected_file_in_saved_python(
    selected_script_result, monkeypatch
):
    tool, path, scan = selected_script_result
    original = tool.provenance_spec
    area = tool.slicer_area
    assert not area.reloadable
    changed = scan + 100
    changed.to_netcdf(path, engine="h5netcdf")
    approved = []

    def authorize(entries):
        approved.extend(entry.code for entry in entries)
        return _authorize_execution(entries)

    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *_args, **_kwargs: pytest.fail("Cannot reload the new scan"),
    )
    area._set_stored_code_authorizer(authorize)
    assert area.reloadable
    assert area._reload()
    assert approved == ["result = values * 2"]
    refreshed = tool.provenance_spec
    assert original._recording.revisions.keys().isdisjoint(
        refreshed._recording.revisions
    )
    (program,) = refreshed._recording.scripts.values()
    (item,) = program.script_inputs
    assert item.node_uid is None
    assert item.resolved_revision_id is None
    assert item.revision_id in refreshed._recording.revisions
    expected = changed[1:] * 2 + 1
    xr.testing.assert_identical(area.displayed_data, expected)
    code = refreshed.display_code()
    xr.testing.assert_identical(
        _exec_generated_code(code, {})[refreshed.active_name], expected
    )
    assert original.display_code() is None


def test_extend_an_imported_mixed_result_after_workspace_reopen(
    qtbot, manager_context, tmp_path
):
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    with manager_context() as sender:
        _add_script_with_shared_file(qtbot, sender, tmp_path / "scan.nc", scan)
        tools = ToolsNamespace(sender)
        tools.itool(tools[1] * 2, manager=True, execute=False)
        saved = sender.get_imagetool(2).to_dataset()

    from_dataset = erlab.interactive.imagetool.ImageTool.from_dataset
    with manager_context() as manager:
        restored = from_dataset(saved)
        assert restored.provenance_spec.display_code().count("read_file_version(") == 1
        index = manager.add_imagetool(restored, show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[index] + 1, manager=True, execute=False)
        manager.remove_imagetool(index)
        workspace = manager._workspace_controller
        manifest = current_workspace_code_trust_manifest(manager)
        (entry,) = manifest.entries
        assert entry.code == "result = left + right + again"
        assert entry.location.startswith("revisions/")
        path = tmp_path / "mixed.itws"
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert current_workspace_code_trust_manifest(manager) == manifest
        (output,) = manager._tool_graph.root_wrappers
        result = manager.get_imagetool(output)
        exported = from_dataset(result.to_dataset())
        qtbot.addWidget(exported)
        spec = exported.provenance_spec
        code = spec.display_code()
        assert code.count("read_file_version(") == 1
        (program,) = spec._recording.scripts.values()
        assert all(edge.node_uid is None for edge in program.script_inputs)
        (file_id,) = {edge.revision_id for edge in program.script_inputs}
        assert file_id in spec._recording.revisions
        assert file_id not in manager._operations.graph.checkpoint_ids
        xr.testing.assert_equal(
            _exec_generated_code(code, {})[spec.active_name], scan * 6 + 1
        )


def test_shared_native_and_script_inputs_have_one_history(
    qtbot, manager_context, tmp_path, monkeypatch
):
    from erlab._provenance._model import parse_tool_provenance_spec

    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        tools = ToolsNamespace(manager)
        store = manager._provenance_revisions
        graph = manager._operations.graph
        # Each result reads the previous one directly and through a Python step.
        index = 0
        for _ in range(4):
            node = manager._node_for_target(index)
            source = manager._lineage_controller._script_input_for_node(
                node, name="values", detached_input_uid=node.uid
            )
            spec = script(
                ScriptCodeOperation(label="Double", code="result = values * 2"),
                start_label="Use input",
                active_name="result",
                primary_input="values",
                script_inputs=(source,),
            )
            double = manager.add_imagetool(
                itool(node.current_public_data() * 2, manager=False, execute=False),
                provenance_spec=spec,
                show=False,
            )
            tools.itool(tools[index] + tools[double], manager=True, execute=False)
            index = double + 1
        result = manager._node_for_target(index)
        key = graph.current_revision(result.uid)
        history = store.recorded_history({key: "out"})
        assert len(history.revisions) == 9
        assert len(history.scripts) == 4
        assert all(s.recorded_inputs is None for s in history.scripts.values())
        assert (
            sum(isinstance(step, ScriptCodeOperation) for step in store.history(key))
            == 4
        )
        restored = parse_tool_provenance_spec(history.model_dump(mode="json"))
        code = restored.display_code()
        assert code.count("read_file_version(") == 1
        expected = scan * 3**4
        xr.testing.assert_identical(_exec_generated_code(code, {})["out"], expected)
        select_tools(manager, [index])
        manager._update_info()
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("The complete calculation has a file origin"),
        )
        manager._copy_full_derivation_code()
        (code,) = copied
        assert code.count("read_file_version(") == 1
        output = manager._operations.output_name(result.uid)
        xr.testing.assert_identical(_exec_generated_code(code, {})[output], expected)


def test_file_label_after_shared_history_and_python_step(
    qtbot, manager_context, tmp_path
):
    from erlab._provenance._model import parse_tool_provenance_spec

    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        tools = ToolsNamespace(manager)
        data = tools[0]
        for _ in range(9):
            data = data + data
        tools.itool(data, manager=True, execute=False)
        result = manager._node_for_target(1)
        key = manager._operations.graph.current_revision(result.uid)
        history = manager._provenance_revisions.recorded_history({key: "out"})
        assert len(history.revisions) == 10
        spec = history.as_spec().append_operations(
            ScriptCodeOperation(label="Scale", code="out = out / 2")
        )
        saved = spec.model_dump(mode="json")

    with manager_context() as manager:
        reopened = parse_tool_provenance_spec(saved)
        index = manager.add_imagetool(
            itool(scan * 256, manager=False, execute=False),
            provenance_spec=reopened,
            show=False,
        )
        assert manager._node_for_target(index)._file_label_paths() == (path,)


def test_rebuild_script_preserves_recorded_file_input_twice(
    qtbot, manager_context, tmp_path
):
    import functools

    from erlab._provenance._execution import replay_with_inputs

    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        store = manager._provenance_revisions
        key = manager._operations.graph.current_revision(
            manager._node_for_target(0).uid
        )
        spec = script(
            IselOperation(kwargs={"x": slice(1, 3)}),
            start_label="Select",
            active_name="selected",
            root_input=ScriptInput(
                name="scan",
                follow_source=False,
                provenance_spec=store.recorded_history({key: "raw"}).model_dump(
                    mode="json"
                ),
            ),
        )
        for attempt in range(2):
            staged = store.stage()
            data, rebuilt = replay_with_inputs(
                spec,
                input_store=store,
                _capture_input_revision=functools.partial(
                    store.capture_rebuilt_input,
                    staged,
                    source_owner_uid="result",
                ),
            )
            if attempt:
                assert not staged.revision_ids
                assert rebuilt.root_input.revision_id == spec.root_input.revision_id
            store.merge(staged)
            spec = store.normalize_provenance(rebuilt)
            xr.testing.assert_equal(data, scan[1:3])
            assert store.has_data(spec.root_input.revision_id)


def _double_input(manager, node):
    return script(
        ScriptCodeOperation(label="Double", code="result = data * 2"),
        start_label="Double",
        active_name="result",
        primary_input="data",
        script_inputs=(
            manager._lineage_controller._script_input_for_node(node, name="data"),
        ),
    )


def _reopen_hidden(manager, path, *nodes):
    uids = [node.uid for node in nodes]
    for node in nodes:
        node.imagetool.hide()
    workspace = manager._workspace_controller
    workspace.saving._save_workspace_document(path)
    assert workspace.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    restored = [manager._node_for_target(uid) for uid in uids]
    assert all(node.imagetool is None for node in restored)
    return restored


@pytest.mark.parametrize("reopen", [False, True])
def test_script_rebinding_releases_only_the_last_reader(
    manager_context, tmp_path, reopen, monkeypatch
):
    import gc
    import weakref

    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] + 1, manager=True, execute=False)
        graph = manager._operations.graph
        source = manager._node_for_target(1)
        store = manager._provenance_revisions
        readers = [
            manager._node_for_target(
                manager.add_imagetool(
                    itool((scan + 1) * 2, manager=False, execute=False), show=False
                )
            )
            for _ in range(2)
        ]

        first = graph.current_revision(source.uid)
        for reader in readers:
            reader.set_displayed_provenance(
                _double_input(manager, source), advance_snapshot=False
            )
        if reopen:
            source, *readers = _reopen_hidden(
                manager, tmp_path / "readers.itws", source, *readers
            )
            graph = manager._operations.graph
            store = manager._provenance_revisions
            assert first not in store._data
        old = []
        for n in range(6):
            tools[0].replace(scan + n + 1)
            assert manager._operations.update(source.uid)
            readers[0].set_displayed_provenance(
                _double_input(manager, source), advance_snapshot=False
            )
            key = graph.current_revision(source.uid)
            old.append(weakref.ref(store._data[key]))
        gc.collect()
        xr.testing.assert_equal(store.resolve_data(first), scan + 1)
        assert all(ref() is None for ref in old[:-1])
        # A rejected edit must not drop the last reference to the old input.
        second = readers[1]
        replace = second._install_graph_source

        def reject(*args, **kwargs):
            replace(*args, **kwargs)
            raise RuntimeError("rejected edit")

        with monkeypatch.context() as patch:
            patch.setattr(second, "_install_graph_source", reject)
            with pytest.raises(RuntimeError, match="rejected edit"):
                manager._provenance_edit_controller._validate_and_replace(
                    second, "display", _double_input(manager, source)
                )
        assert second.provenance_spec.replay_inputs[0].revision_id == first
        xr.testing.assert_equal(store.resolve_data(first), scan + 1)
        second.set_displayed_provenance(None, advance_snapshot=False)
        gc.collect()
        assert not store.has_data(first)
        assert old[-1]() is not None


@pytest.mark.parametrize("reopen", [False, True])
def test_closed_script_keeps_native_inputs_until_its_last_result_closes(
    manager_context, tmp_path, reopen
):
    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] + 1, manager=True, execute=False)
        source = manager._node_for_target(1)
        spec = _double_input(manager, source)
        manager.add_imagetool(
            itool((scan + 1) * 2, manager=False, execute=False),
            show=False,
            provenance_spec=spec,
        )
        tools.itool(tools[2] + 3, manager=True, execute=False)
        result = manager._node_for_target(3)
        scan = scan + 10
        tools[0].replace(scan)
        assert manager._operations.update(result.uid)
        xr.testing.assert_equal(result.current_public_data(), (scan + 1) * 2 + 3)
        first = manager._operations.graph.current_revision(source.uid)
        for index in (2, 1, 0):
            manager.remove_imagetool(index)
        if reopen:
            (result,) = _reopen_hidden(manager, tmp_path / "closed.itws", result)
        graph = manager._operations.graph
        store = manager._provenance_revisions
        assert graph.has_revision(first)
        assert first in graph.checkpoint_ids
        xr.testing.assert_equal(store.resolve_data(first), scan + 1)
        manager.remove_imagetool(result.index)
        assert not graph.has_revision(first)
        assert not store.has_data(first)
