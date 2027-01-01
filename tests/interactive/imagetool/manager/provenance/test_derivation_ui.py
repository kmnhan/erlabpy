import dataclasses
import json
import pathlib
import types
import typing
from collections.abc import Callable
from concurrent.futures import CancelledError
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive.imagetool.manager._details_panel as manager_details_panel
import erlab.interactive.imagetool.manager._mainwindow as manager_mainwindow
import erlab.interactive.imagetool.manager._source_labels as manager_source_labels
import erlab.interactive.imagetool.manager._widgets as manager_widgets
from erlab._provenance import Follow
from erlab._provenance._execution import (
    replay_file_provenance,
    replay_script_provenance,
)
from erlab._provenance._model import (
    DerivationEntry,
    FileDataSelection,
    ReplayStep,
    ScriptInput,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _ProvenanceDisplayRow,
    _ProvenanceOperationBlockRef,
    _ProvenanceReorderBlock,
    _ProvenanceReorderSection,
    _ProvenanceReorderSectionRef,
    _ProvenanceStepRef,
    compose_full_provenance,
    full_data,
    public_data,
    reorder_sections,
    script,
    stamp_operation_group,
)
from erlab._provenance._operations import (
    AffineCoordOperation,
    AssignAttrsOperation,
    AssignCoord1DOperation,
    AssignCoordsOperation,
    AssignScalarCoordOperation,
    BoxcarFilterOperation,
    CoarsenOperation,
    CorrectWithEdgeOperation,
    DenoiseOperation,
    DivideByCoordOperation,
    DropScalarCoordsOperation,
    GaussianFilterOperation,
    ImageDerivativeOperation,
    InterpolationOperation,
    IselOperation,
    LeadingEdgeOperation,
    NormalizeOperation,
    QSelAggregationOperation,
    QSelOperation,
    RemoveMeshOperation,
    RenameDimsCoordsOperation,
    RenameOperation,
    RotateOperation,
    ScriptCodeOperation,
    SelOperation,
    ShiftOperation,
    SortByOperation,
    SqueezeOperation,
    SwapDimsOperation,
    SymmetrizeNfoldOperation,
    SymmetrizeOperation,
    ThinOperation,
    TransposeOperation,
    UniformInterpolationOperation,
)
from erlab._provenance._records import DisplayFilter
from erlab._provenance._revisions import _ProvenanceRevisionStore
from erlab._provenance._trust import script_replay_source_input_names
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.dialogs import (
    AggregateDialog,
    AssignAttrsDialog,
    AssignCoordsDialog,
    CoarsenDialog,
    CropDialog,
    CropToViewDialog,
    DivideByCoordDialog,
    EdgeCorrectionDialog,
    GaussianFilterDialog,
    InterpolationDialog,
    LeadingEdgeDialog,
    NormalizeDialog,
    RenameDimsCoordsDialog,
    RotationDialog,
    SelectionDialog,
    ShiftDialog,
    SortByDialog,
    SqueezeDialog,
    SwapDimsDialog,
    SymmetrizeDialog,
    SymmetrizeNfoldDialog,
    ThinDialog,
    _BoxcarFilterDialog,
    _DenoiseDialog,
    _ImageDerivativeDialog,
    _RemoveMeshDialog,
    _UniformInterpolationDialog,
)
from erlab.interactive.imagetool.manager._provenance_edit._controller import (
    _ProvenanceReorderSession,
)
from erlab.interactive.imagetool.manager._provenance_edit._reorder import (
    _REORDER_BLOCK_ROLE,
    _ProvenanceReorderDialog,
    _ProvenanceReorderListModel,
    _ProvenanceReorderListView,
)
from erlab.interactive.imagetool.manager._widgets import (
    _TrustedProvenanceReplayCancelled,
)
from tests.interactive.imagetool.manager.helpers import (
    metadata_items,
    open_netcdf_scans,
    publish_legacy_result,
    select_calculations,
    select_child_tool,
    select_metadata_items,
    select_metadata_rows,
    select_tools,
)
from tests.interactive.imagetool.manager.provenance._common import (
    _add_file_replay_tool,
    _authorize_execution,
    _fake_edit_controller,
    _fake_edit_node,
    _manager_replay_file_spec,
    _provenance_paste_test_data,
    _reopen_history,
    _set_aggregate,
    _set_provenance_steps_clipboard,
)


@pytest.mark.parametrize("inline", [False, True])
def test_rebuilding_closed_scan_reuses_only_an_unchanged_input(
    manager_context, tmp_path, inline
):
    path = tmp_path / "scan.nc"
    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    data.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        store = manager._provenance_revisions
        source = _manager_replay_file_spec(path)
        original = store.add(data, source, source_owner_uid="closed")
        spec = script(
            ScriptCodeOperation(label="Double", code="result = scan * 2"),
            start_label="Double scan",
            active_name="result",
            script_inputs=(
                ScriptInput(
                    name="scan",
                    node_uid="closed",
                    revision_id=original,
                    resolved_revision_id=original,
                    provenance_spec=source if inline else None,
                ),
            ),
        )
        if inline:
            # Save the captured scan so replay has to compare the on-disk value.
            _add_file_replay_tool(manager, data * 2, spec)
            manager._workspace_controller.saving._save_workspace_document(
                tmp_path / "map.itws"
            )
            assert store.get(original).checkpoint.source is not None
        initial = store.revision_ids
        rebuild = manager._operations.graph.replay_program
        unchanged = rebuild(spec)
        unchanged.commit_revisions(store)
        (item,) = unchanged.provenance_spec.script_inputs
        assert item.node_uid is None
        assert item.revision_id == item.resolved_revision_id == original
        assert store.revision_ids == initial

        changed = data.copy()
        changed.values[1, 2] += 1
        changed.to_netcdf(path, engine="h5netcdf")
        updated = rebuild(unchanged.provenance_spec)
        updated.commit_revisions(store)
        (current,) = updated.provenance_spec.script_inputs
        assert current.revision_id != original
        xr.testing.assert_identical(store.resolve_data(original), data)
        xr.testing.assert_identical(store.resolve_data(current.revision_id), changed)
        xr.testing.assert_identical(updated.data, changed * 2)

        repeated = rebuild(updated.provenance_spec)
        repeated.commit_revisions(store)
        assert store.revision_ids == initial | {current.revision_id}


@pytest.mark.parametrize("chunk_at_open", [False, True])
def test_reopened_results_share_unchanged_chunked_scan(
    manager_context, tmp_path, chunk_at_open
):
    from erlab._provenance._operations import ChunkOperation
    from tests.interactive.imagetool.manager.workspace._support import (
        _assert_arrays_stored_once,
    )

    path = tmp_path / "scan.nc"
    workspace = tmp_path / "shared.itws"
    scan = xr.DataArray(
        np.arange(24.0).reshape(6, 4),
        coords={"x": np.arange(6), "y": np.arange(4)},
        name="scan",
        attrs={"temperature": 30.0},
    ).chunk({"x": 2})
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        # The workspace sorts the loader keys, including engine and chunks.
        source = (
            _manager_replay_file_spec(path, chunks={"x": 2})
            if chunk_at_open
            else _manager_replay_file_spec(path, ChunkOperation(chunks={"x": 2}))
        )
        original = manager._provenance_revisions.add(
            scan, source, source_owner_uid="closed"
        )
        spec = script(
            ScriptCodeOperation(label="Double", code="result = scan * 2"),
            start_label="Double scan",
            active_name="result",
            script_inputs=(
                ScriptInput(
                    name="scan",
                    node_uid="closed",
                    revision_id=original,
                    resolved_revision_id=original,
                    provenance_spec=source,
                ),
            ),
        )
        for _ in range(2):
            _add_file_replay_tool(manager, 2 * scan, spec)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)

        _assert_arrays_stored_once(workspace, scan)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager._lineage_controller._reload_target(0)
        controller.saving._save_workspace_document(workspace)
        for index in (0, 1):
            (item,) = manager._node_for_target(index).provenance_spec.replay_inputs
            assert item.revision_id == original
        _assert_arrays_stored_once(workspace, scan)


@pytest.mark.parametrize("menu", ["imagetool", "manager"])
@pytest.mark.parametrize("pair", [False, True], ids=["scalar", "two-files"])
def test_detached_arithmetic_reload_confirms_before_reading(
    manager_context, qtbot, tmp_path, monkeypatch, menu, pair
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.h5"
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    scan.to_netcdf(path, engine="h5netcdf")
    paths = [path]
    factor = scan + 3 if pair else 3
    if pair:
        paths.append(tmp_path / "factor.h5")
        factor.to_netcdf(paths[1], engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, paths)
        tools = ToolsNamespace(manager)
        result = len(paths)
        tools.itool(
            tools[0] * (tools[1] if pair else factor), manager=True, execute=False
        )
        changed = (scan + 10).assign_coords(x=[1.0, 2.0, 3.0])
        changed.to_netcdf(path, engine="h5netcdf")
        lineage = manager._lineage_controller
        monkeypatch.setattr(
            lineage, "_prompt_incompatible_reload_commit", lambda _: "new"
        )
        tools[result].tool.slicer_area.reload()
        graph = manager._operations.graph
        fork = tools[result + 1]
        assert not graph.followed_entries(fork.uid)
        xr.testing.assert_identical(fork.data, changed * factor)
        latest = changed - 7
        latest.to_netcdf(path, engine="h5netcdf")
        new_factor = factor + 2 if pair else factor
        if pair:
            new_factor.to_netcdf(paths[1], engine="h5netcdf")
        if menu == "manager":
            manager.tree_view.clearSelection()
            select_tools(manager, [result + 1])
            manager._update_actions()
            action = manager.reload_action
        else:
            fork.tool.menuBar().menu_dict["fileMenu"].aboutToShow.emit()
            action = fork.tool.slicer_area.reload_act
        assert action.isVisible()
        assert action.isEnabled()

        read = Mock(wraps=graph._read_file)
        confirm = Mock(return_value=False)
        monkeypatch.setattr(graph, "_read_file", read)
        monkeypatch.setattr(lineage, "confirm_disk_reload", confirm)
        action.trigger()
        confirm.assert_called_once()
        windows, files = confirm.call_args.args
        assert windows == (fork.uid,)
        assert sorted(files) == sorted(map(str, paths))
        read.assert_not_called()
        xr.testing.assert_identical(fork.data, changed * factor)
        confirm.return_value = True
        action.trigger()
        assert confirm.call_count == 2
        assert sorted(call.args[0].path for call in read.call_args_list) == sorted(
            files
        )
        xr.testing.assert_identical(fork.data, latest * new_factor)
        xr.testing.assert_identical(tools[0].data, scan)
        xr.testing.assert_identical(tools[result].data, scan * factor)
        if pair:
            xr.testing.assert_identical(tools[1].data, factor)
        assert not graph.followed_entries(fork.uid)


@pytest.mark.parametrize("workflow", ["native", "callback-native", "callback-callback"])
@pytest.mark.parametrize("rebind", [False, True], ids=["unchanged", "rebound"])
def test_reload_selection_uses_only_confirmed_inputs(
    manager_context, qtbot, tmp_path, monkeypatch, workflow, rebind
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from tests.interactive.imagetool.manager.provenance.test_dependencies import (
        _ManagedUnaryTool,
        _track_scan_reads,
    )

    paths = [tmp_path / name for name in ("A.nc", "B.nc", "C.nc")]
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    for path in paths:
        scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, paths)
        tools = ToolsNamespace(manager)

        class FirstTool(_ManagedUnaryTool):
            def update_inputs(self, inputs):
                super().update_inputs(inputs)
                if rebind:
                    tools[1].replace(tools[2] + 1)

        if workflow == "native":
            tools.itool(tools[0] * 2, manager=True, execute=False)
            first = tools[3].uid
        else:
            first = manager.add_childtool(
                FirstTool(scan), script_inputs={"data": 0}, show=False
            )
        if workflow == "callback-callback":
            second = manager.add_childtool(
                _ManagedUnaryTool(scan), script_inputs={"data": 1}, show=False
            )
        else:
            index = manager.next_idx
            tools.itool(tools[1] * 3, manager=True, execute=False)
            second = tools[index].uid

        manager.tree_view.clearSelection()
        # Visit the tool on A before the independent tool on B.
        for uid in (second, first):
            node = manager._node_for_target(uid)
            if node.is_imagetool:
                select_tools(manager, [node.index])
            else:
                select_child_tool(manager, uid)
        manager._update_actions()
        assert manager.reload_action.isEnabled()
        for path, offset in zip(paths, (10, 20, 30), strict=True):
            (scan + offset).to_netcdf(path, engine="h5netcdf")
        reads = _track_scan_reads(manager, monkeypatch)
        reviews = []

        def confirm(windows, files):
            reviews.append((set(windows), set(files), reads.copy()))
            if rebind and workflow == "native":
                tools[1].replace(tools[2] + 1)
            return True

        monkeypatch.setattr(manager._lineage_controller, "confirm_disk_reload", confirm)
        manager.reload_action.trigger()
        approved = {tools[0].uid, tools[1].uid, first, second}
        files = {str(paths[0]), str(paths[1])}
        assert reviews == [(approved, files, [])]
        if rebind:
            assert reads == ([] if workflow == "native" else [str(paths[0])])
            xr.testing.assert_identical(tools[1].data, scan + 1)
        else:
            assert sorted(reads) == sorted(files)
            xr.testing.assert_identical(tools[1].data, scan + 20)
        xr.testing.assert_identical(tools[2].data, scan)
        left = scan if rebind and workflow == "native" else scan + 10
        right = scan if rebind else scan + 20
        xr.testing.assert_identical(
            manager._node_for_target(first).current_public_data(),
            left * 2 if workflow == "native" else left,
        )
        xr.testing.assert_identical(
            manager._node_for_target(second).current_public_data(),
            right if workflow == "callback-callback" else right * 3,
        )


def test_selection_reload_preflight_only_visits_requested_calculations(
    manager_context, qtbot, tmp_path, monkeypatch
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.h5"
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        tools = ToolsNamespace(manager)
        for index in range(4):
            tools.itool(tools[index] + 1, manager=True, execute=False)
        manager.tree_view.clearSelection()
        select_tools(manager, [1, 2, 3])
        graph = manager._operations.graph
        plan = Mock(wraps=graph._plan)
        scans = Mock(wraps=manager._extensions.collect_workspace_requirements)
        confirm = Mock(return_value=False)
        monkeypatch.setattr(graph, "_plan", plan)
        monkeypatch.setattr(
            manager._extensions, "collect_workspace_requirements", scans
        )
        monkeypatch.setattr(manager._lineage_controller, "confirm_disk_reload", confirm)
        manager._update_actions()
        assert manager.reload_action.isEnabled()
        manager.reload_action.trigger()
        confirm.assert_called_once()
        windows, files = confirm.call_args.args
        assert set(windows) == {tools[index].uid for index in range(4)}
        assert files == (str(path),)
        # At most one plan for the preview and one for the actual command.
        reloads = [
            call for call in plan.call_args_list if call.kwargs.get("mode") == "reload"
        ]
        assert len(reloads) <= 2
        scans.assert_not_called()


@pytest.mark.parametrize("inline", [False, True])
def test_shared_revision_reload_and_standalone_export(
    qtbot, manager_context, tmp_path, inline
):
    from erlab._provenance._replay import emit_replay_code

    path = tmp_path / "sample.nc"
    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="sample")
    data.to_netcdf(path, engine="h5netcdf")
    latest = (data + 100).rename("sample")
    with manager_context() as manager:
        store = manager._provenance_revisions
        source = _manager_replay_file_spec(path)
        revision = store.add(data, source)
        edges = tuple(
            ScriptInput(
                name=name,
                node_uid="closed",
                revision_id=revision,
                provenance_spec=source if inline else None,
                source_spec=full_data(IselOperation(kwargs={"y": slice(lo, lo + 2)})),
            )
            for name, lo in (("low", 0), ("high", 2))
        )
        spec = script(
            ScriptCodeOperation(label="Combine halves", code="result = low + high"),
            start_label="Add detector halves",
            active_name="result",
            script_inputs=edges,
        )
        expected = (data[:, :2] + data[:, 2:]).rename(data.name)
        tool = _add_file_replay_tool(manager, expected, spec)
        assert (
            manager_source_labels.script_input_source_label(manager, edges[0])
            == path.name
        )
        graph, output = spec._generated_replay_graph(input_store=store)
        code = emit_replay_code(
            graph,
            output_name=output,
            include_framework_imports=True,
            publish_output=True,
        )
        assert code.count("load_dataarray(") == 1
        namespace = {}
        exec(code, namespace)  # noqa: S102
        xr.testing.assert_identical(namespace[output], expected)

        latest.to_netcdf(path, engine="h5netcdf")
        native = manager._operations.graph
        assert manager._operations.graph.plan_inputs(edges).unavailable_reason is None
        recorded = native.replay_program(spec, prefer_recorded_revisions=True)
        xr.testing.assert_identical(recorded.data, expected)
        updated = native.replay_program(spec)
        refreshed = latest[:, :2] + latest[:, 2:]
        xr.testing.assert_identical(updated.data, refreshed)
        low, high = updated.provenance_spec.script_inputs
        assert low.revision_id == high.revision_id != revision
        assert low.resolved_revision_id != high.resolved_revision_id
        for edge in updated.provenance_spec.script_inputs:
            assert (edge.producer_revision_id is None) == inline
            assert (edge.provenance_spec is not None) == inline
            xr.testing.assert_identical(
                updated.revisions.resolve_data(edge.revision_id), latest
            )
            assert edge.resolved_revision_id != edge.revision_id
            selected = updated.revisions.get(edge.resolved_revision_id).provenance_spec
            xr.testing.assert_identical(
                replay_file_provenance(selected),
                latest.isel(y=slice(0, 2) if edge.name == "low" else slice(2, 4)),
            )
        updated.commit_revisions(store)
        repeated = native.replay_program(updated.provenance_spec)
        assert not repeated.revisions.revision_ids
        assert repeated.provenance_spec.script_inputs == (low, high)
        export = tmp_path / "standalone.h5"
        tool.to_file(export)

    reopened = erlab.interactive.imagetool.ImageTool.from_file(export)
    qtbot.addWidget(reopened)
    assert all(
        edge.provenance_spec and edge.producer_revision_id is None
        for edge in reopened.provenance_spec.script_inputs
    )
    xr.testing.assert_identical(
        replay_script_provenance(
            reopened.provenance_spec, {}, authorize=_authorize_execution
        ),
        refreshed,
    )


def test_compact_reload_uses_its_own_revision_code_approval(
    manager_context, tmp_path, monkeypatch
):
    from erlab._provenance._trust import provenance_code_trust_entries
    from erlab.interactive._code_trust import (
        execution_capability_allows,
        untrusted_document_trust,
    )
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    path = tmp_path / "raw.nc"
    data.to_netcdf(path, engine="h5netcdf")
    producer = script(
        ScriptCodeOperation(
            label="Double", code="import math\nresult = raw * math.sqrt(4)"
        ),
        primary_input="raw",
        active_name="result",
        start_label="Double",
        script_inputs=(
            ScriptInput(name="raw", provenance_spec=_manager_replay_file_spec(path)),
        ),
    )
    with manager_context() as manager:
        store = manager._provenance_revisions
        nodes = []
        for _ in range(2):
            revision = store.add(2 * data, producer)
            spec = script(
                RenameOperation(name="doubled"),
                start_label="Rename channel",
                primary_input="data",
                active_name="result",
                script_inputs=(ScriptInput(name="data", revision_id=revision),),
            )
            _add_file_replay_tool(manager, (2 * data).rename("doubled"), spec)
            nodes.append(manager._node_for_target(len(nodes)))
        controller = manager._workspace_controller
        controller._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        approved = nodes[0].provenance_spec.replay_inputs[0].revision_id
        entries = provenance_code_trust_entries(
            producer, location_prefix=f"revisions/{approved}/provenance"
        )
        with controller.local_code_edit(entries, edited_entries=entries):
            pass
        monkeypatch.setattr(
            store,
            "portable_spec",
            lambda *_: pytest.fail("Authorization expanded the revision tree"),
        )
        for index, node in enumerate(nodes):
            manifest, capability = node.imagetool._provenance_code_authorization()
            assert execution_capability_allows(capability, manifest.entries) is (
                index == 0
            )
        native = manager._operations.graph
        result = native.replay_program(
            nodes[0].provenance_spec, target_node_uid=nodes[0].uid
        )
        xr.testing.assert_identical(result.data, (2 * data).rename("doubled"))
        with pytest.raises(CancelledError):
            native.replay_program(
                nodes[1].provenance_spec, target_node_uid=nodes[1].uid
            )


def _composed_reorder_file_spec(file_path: pathlib.Path) -> ToolProvenanceSpec:
    spec = _manager_replay_file_spec(file_path)
    for source in (
        full_data(
            IselOperation(kwargs={"x": slice(0, 2)}),
            NormalizeOperation(dims=("x",), mode="area"),
        ),
        full_data(AssignAttrsOperation(attrs={"recorded_stage": "second"})),
    ):
        composed = compose_full_provenance(spec, source)
        assert composed is not None
        spec = composed
    return spec


@pytest.mark.parametrize(
    "overwrite",
    [
        None,
        "raw globals",
        "globals()['derived'] = offsets",
        "locals()['derived'] = offsets",
        "exec('derived = offsets')",
        "def overwrite():\n    global derived\n    derived = offsets\noverwrite()",
    ],
)
def test_manager_copy_selected_scopes_preserves_notebook_namespace(
    overwrite: str | None,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    raw_globals = overwrite == "raw globals"
    opaque = overwrite is not None and not raw_globals
    data = xr.DataArray(np.full((3, 2), 10.0), dims=("x", "eV"))
    offsets = xr.DataArray([3.0, 4.0, 5.0], dims="x")
    auxiliary = script(
        ScriptCodeOperation(
            label="Prepare correction",
            code=(
                "data = offsets * 10\nnormalize = data * 0\n"
                "correction = normalize - normalize"
                if raw_globals
                else (
                    "derived = offsets * 10\ncorrection = derived - derived"
                    if overwrite is None
                    else f"{overwrite}\ncorrection = offsets * 2"
                )
            ),
        ),
        start_label="Use offsets",
        active_name="correction",
        primary_input="offsets",
        script_inputs=(ScriptInput(name="offsets"),),
    )
    spec = script(
        start_label="Prepare sample",
        active_name="derived",
        primary_input="data",
        script_inputs=(
            ScriptInput(name="data"),
            ScriptInput(
                name="correction", provenance_spec=auxiliary.model_dump(mode="json")
            ),
        ),
        steps=(
            ReplayStep(
                operation=ScriptCodeOperation(
                    label="Prepare sample",
                    code=(
                        "def normalize():\n    return data + 1\nderived = data + 1"
                        if raw_globals
                        else (
                            "def normalize():\n"
                            "    return derived + 1\n"
                            "derived = normalize()"
                            if overwrite is None
                            else "derived = data + 1"
                        )
                    ),
                ),
                context_names=() if raw_globals else ("derived",),
            ),
            ReplayStep(
                operation=ScriptCodeOperation(
                    label="Apply correction",
                    code=(
                        "derived = normalize() + correction"
                        if raw_globals
                        else (
                            "derived = normalize() * 2 + correction"
                            if overwrite is None
                            else "derived = derived + correction"
                        )
                    ),
                )
            ),
            *(
                (
                    ReplayStep(
                        operation=ScriptCodeOperation(
                            label="Update main globals",
                            code="data = data + 5\nderived = normalize()",
                        )
                    ),
                )
                if raw_globals
                else ()
            ),
        ),
    )
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
            show=False,
            provenance_spec=spec,
        )
        select_tools(manager, [index])
        manager._update_info()
        selected = []
        for row_index, item in enumerate(
            metadata_items(manager.metadata_derivation_list)
        ):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if (
                isinstance(row, _ProvenanceDisplayRow)
                and row.replay_ref is not None
                and row.replay_ref.kind == "operation"
            ):
                selected.append(row_index)
        assert len(selected) == (4 if raw_globals else 3)
        select_metadata_rows(manager, selected)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        action = manager._metadata_copy_selected_action
        assert action.isEnabled() is not opaque
        if opaque:
            select_metadata_rows(manager, [selected[-1]])
            manager._build_metadata_derivation_menu()
            assert action.isEnabled()
        clipboard = QtWidgets.QApplication.clipboard()
        clipboard.clear()
        action.trigger()
        code = clipboard.text()
        if opaque:
            namespace = {"offsets": offsets}
            exec(code, namespace)  # noqa: S102
            xr.testing.assert_identical(namespace["correction"], offsets * 2)
            return
        namespace = {"data": data, "offsets": offsets}
        exec(code, namespace)  # noqa: S102
        xr.testing.assert_identical(
            namespace["derived"], data + 6 if raw_globals else (data + 2) * 2
        )
        assert ".copy(" not in code
        assert "_itool_replay_" not in code


@pytest.mark.parametrize(
    "operation",
    [
        AssignCoordsOperation(coord_name="x", values=np.linspace(-1.0, 1.0, 500)),
        InterpolationOperation(dim="x", values=np.linspace(-1.0, 1.0, 500)),
    ],
    ids=["assign-coordinates", "interpolate"],
)
def test_manager_provenance_tooltip_elides_long_labels(
    qtbot,
    operation: AssignCoordsOperation | InterpolationOperation,
) -> None:
    derivation_list = manager_widgets._MetadataDerivationListWidget()
    qtbot.addWidget(derivation_list)
    activation_reason = "This step cannot be edited."
    manager = types.SimpleNamespace(
        metadata_derivation_list=derivation_list,
        _provenance_edit_controller=types.SimpleNamespace(
            can_edit_row=lambda _row: (False, activation_reason)
        ),
    )
    controller = manager_details_panel._DetailsPanelController(
        typing.cast("typing.Any", manager)
    )
    row = _ProvenanceDisplayRow(
        operation.derivation_entry(),
        edit_ref=_ProvenanceStepRef("operation", operation_index=0),
    )

    item = controller._metadata_derivation_item(row)

    tooltip_label, tooltip_reason = item.toolTip(0).split("\n\n", maxsplit=1)
    assert item.text(0) == row.entry.label
    assert tooltip_label != row.entry.label
    assert "…" in tooltip_label
    assert (
        derivation_list.fontMetrics().horizontalAdvance(tooltip_label)
        <= manager_details_panel._MAXIMUM_DERIVATION_TOOLTIP_WIDTH
    )
    assert tooltip_reason == activation_reason
    assert item.data(0, manager_widgets._METADATA_DERIVATION_ROW_ROLE) == row


def test_manager_provenance_tooltip_keeps_short_label(qtbot) -> None:
    derivation_list = manager_widgets._MetadataDerivationListWidget()
    qtbot.addWidget(derivation_list)
    manager = types.SimpleNamespace(
        metadata_derivation_list=derivation_list,
        _provenance_edit_controller=types.SimpleNamespace(
            can_edit_row=lambda _row: (True, ""),
            uses_code_editor=lambda _row: False,
        ),
    )
    controller = manager_details_panel._DetailsPanelController(
        typing.cast("typing.Any", manager)
    )
    row = _ProvenanceDisplayRow(
        AssignAttrsOperation(attrs={"temperature": 20.0}).derivation_entry()
    )

    item = controller._metadata_derivation_item(row)

    assert item.toolTip(0) == row.entry.label


def test_manager_provenance_file_load_edit_accept_and_cancel(
    qtbot,
    accept_dialog,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    first_path = tmp_path / "first.h5"
    second_path = tmp_path / "second.h5"
    first = test_data.copy(deep=True)
    second = (test_data * 3).rename(test_data.name)
    first.to_netcdf(first_path, engine="h5netcdf")
    second.to_netcdf(second_path, engine="h5netcdf")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(
            first,
            manager=True,
            file_path=first_path,
            load_func=(
                xr.load_dataarray,
                {"engine": "h5netcdf"},
                FileDataSelection(kind="dataarray"),
            ),
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        root = manager._tool_graph.root_wrappers[0]
        select_tools(manager, [0])
        manager._update_info()
        select_metadata_rows(manager, [0])
        row = manager._selected_derivation_row()
        assert row is not None
        editable, _reason = manager._provenance_edit_controller.can_edit_row(row)
        assert editable

        before_spec = root.provenance_spec
        before_data = root.slicer_area._data.copy(deep=True)

        accept_dialog(
            manager._edit_selected_derivation_step,
            accept_call=lambda dialog: dialog.reject(),
        )
        xr.testing.assert_identical(root.slicer_area._data, before_data)
        assert root.provenance_spec == before_spec

        def _edit_file(dialog: QtWidgets.QDialog) -> None:
            dialog.path_edit.setText(str(second_path))  # type: ignore[attr-defined]

        accept_dialog(manager._edit_selected_derivation_step, pre_call=_edit_file)

        assert root.provenance_spec is not None
        assert root.provenance_spec.file_load_source is not None
        assert pathlib.Path(root.provenance_spec.file_load_source.path) == second_path
        xr.testing.assert_identical(
            root.slicer_area._data.rename(None),
            second.astype(np.float64).rename(None),
        )


def test_manager_provenance_file_load_batch_edit_updates_matching_peer(
    qtbot,
    accept_dialog,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    paths = {
        "old_a": old_dir / "a.h5",
        "old_b": old_dir / "b.h5",
        "new_a": new_dir / "a.h5",
        "new_b": new_dir / "b.h5",
    }
    old_a = test_data.copy(deep=True)
    old_b = (test_data + 10).rename(test_data.name)
    new_a = (test_data + 100).rename(test_data.name)
    new_b = (test_data + 200).rename(test_data.name)
    for data, path in (
        (old_a, paths["old_a"]),
        (old_b, paths["old_b"]),
        (new_a, paths["new_a"]),
        (new_b, paths["new_b"]),
    ):
        data.to_netcdf(path, engine="h5netcdf")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        first_tool = _add_file_replay_tool(
            manager,
            old_a,
            _manager_replay_file_spec(paths["old_a"]),
        )
        second_tool = _add_file_replay_tool(
            manager,
            old_b,
            _manager_replay_file_spec(paths["old_b"]),
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        select_tools(manager, [0])
        manager._update_info()
        select_metadata_rows(manager, [0])

        def _edit_batch(dialog: QtWidgets.QDialog) -> None:
            dialog.path_edit.setText(str(paths["new_a"]))  # type: ignore[attr-defined]
            dialog.batch_apply_check.setChecked(True)  # type: ignore[attr-defined]

        accept_dialog(manager._edit_selected_derivation_step, pre_call=_edit_batch)

        xr.testing.assert_identical(
            first_tool.slicer_area._data.rename(None),
            new_a.astype(np.float64).rename(None),
        )
        xr.testing.assert_identical(
            second_tool.slicer_area._data.rename(None),
            new_b.astype(np.float64).rename(None),
        )
        first_spec = manager._tool_graph.root_wrappers[0].provenance_spec
        second_spec = manager._tool_graph.root_wrappers[1].provenance_spec
        assert first_spec is not None
        assert first_spec.file_load_source is not None
        assert second_spec is not None
        assert second_spec.file_load_source is not None
        assert pathlib.Path(first_spec.file_load_source.path) == paths["new_a"]
        assert pathlib.Path(second_spec.file_load_source.path) == paths["new_b"]


def test_manager_provenance_nested_file_load_batch_relinks_deleted_parents(
    qtbot,
    accept_dialog,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    old_a_path = old_dir / "a.h5"
    old_b_path = old_dir / "b.h5"
    new_a_path = new_dir / "a.h5"
    new_b_path = new_dir / "b.h5"
    old_a = test_data.copy(deep=True)
    old_b = (test_data + 10).rename(test_data.name)
    new_a = (test_data + 100).rename(test_data.name)
    new_b = (test_data + 200).rename(test_data.name)
    new_a.to_netcdf(new_a_path, engine="h5netcdf")
    new_b.to_netcdf(new_b_path, engine="h5netcdf")

    first_spec = _manager_replay_file_spec(old_a_path)
    second_spec = _manager_replay_file_spec(old_b_path)
    root_spec = script(
        ScriptCodeOperation(
            label="Combine deleted parent tools",
            code="derived = data_0 + data_1",
        ),
        start_label="Run ImageTool manager console code",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="data_0",
                label="ImageTool 0: a",
                node_uid="deleted-a",
                node_snapshot_token=str(object()),
                provenance_spec=first_spec,
            ),
            ScriptInput(
                name="data_1",
                label="ImageTool 1: b",
                node_uid="deleted-b",
                node_snapshot_token=str(object()),
                provenance_spec=second_spec,
            ),
        ),
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = _add_file_replay_tool(
            manager,
            old_a + old_b,
            root_spec,
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        root = manager._tool_graph.root_wrappers[0]

        select_tools(manager, [0])
        manager._update_info()
        first = next(
            item
            for item in metadata_items(manager.metadata_derivation_list)
            if (
                ref := item.data(
                    0, manager_widgets._METADATA_DERIVATION_ROW_ROLE
                ).replay_ref
            )
            and ref.kind == "file_load"
        )
        select_metadata_items(manager, [first])
        row = manager._selected_derivation_row()
        assert row is not None
        assert row.script_input_path == (0,)
        assert manager._provenance_edit_controller.can_edit_row(row)[0]

        def _edit_batch(dialog: QtWidgets.QDialog) -> None:
            dialog.path_edit.setText(str(new_a_path))  # type: ignore[attr-defined]
            dialog.batch_apply_check.setChecked(True)  # type: ignore[attr-defined]

        accept_dialog(manager._edit_selected_derivation_step, pre_call=_edit_batch)

        xr.testing.assert_identical(
            tool.slicer_area._data.rename(None),
            (new_a + new_b).astype(np.float64).rename(None),
        )
        assert root.provenance_spec is not None
        first_input, second_input = root.provenance_spec.replay_inputs
        assert first_input.node_uid is None
        assert second_input.node_uid is None
        first_relinked = first_input.parsed_provenance_spec()
        second_relinked = second_input.parsed_provenance_spec()
        assert first_relinked is not None
        assert second_relinked is not None
        assert first_relinked.file_load_source is not None
        assert second_relinked.file_load_source is not None
        assert pathlib.Path(first_relinked.file_load_source.path) == new_a_path
        assert pathlib.Path(second_relinked.file_load_source.path) == new_b_path


def test_manager_provenance_read_only_rows_keep_normal_contrast(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")

    script_data = xr.DataArray(
        np.arange(6, dtype=float).reshape((2, 3)),
        dims=("x", "y"),
        name="scripted",
    )
    script_spec = script(
        ScriptCodeOperation(label="Copy source", code="derived = data"),
        QSelAggregationOperation(dims=("x",), func="mean"),
        start_label="Run script",
        active_name="derived",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        _add_file_replay_tool(manager, test_data, _manager_replay_file_spec(file_path))
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        select_tools(manager, [0])
        manager._update_info()

        load_item = manager.metadata_derivation_list.topLevelItem(0)
        assert load_item is not None
        assert (
            load_item.data(0, manager_widgets._METADATA_DERIVATION_ACTIVATABLE_ROLE)
            is True
        )
        assert (
            load_item.data(
                0, manager_widgets._METADATA_DERIVATION_ROW_ROLE
            ).entry.copyable
            is False
        )
        assert load_item.foreground(0).style() == QtCore.Qt.BrushStyle.NoBrush
        select_metadata_rows(manager, [0])
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert menu.defaultAction() is manager._metadata_edit_step_action

        tool = itool(script_data.qsel.mean("x"), manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(tool, show=False, provenance_spec=script_spec)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        manager.tree_view.clearSelection()
        select_tools(manager, [1])
        manager._update_info()

        script_operation_item = None
        for item in metadata_items(manager.metadata_derivation_list, expand=False):
            if item.data(
                0, manager_widgets._METADATA_DERIVATION_ROW_ROLE
            ).entry.copyable and not item.data(
                0, manager_widgets._METADATA_DERIVATION_ACTIVATABLE_ROLE
            ):
                script_operation_item = item
                break
        assert script_operation_item is not None
        assert script_operation_item.toolTip(0)
        assert script_operation_item.flags() & QtCore.Qt.ItemFlag.ItemIsEnabled
        assert (
            script_operation_item.foreground(0).style() == QtCore.Qt.BrushStyle.NoBrush
        )
        assert (
            script_operation_item.data(1, QtCore.Qt.ItemDataRole.AccessibleTextRole)
            is None
        )
        select_metadata_items(manager, [script_operation_item])
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert menu.defaultAction() is None


def test_manager_provenance_row_activation_uses_edit_default_action(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")
    spec = _manager_replay_file_spec(
        file_path,
        QSelAggregationOperation(dims=("alpha",), func="mean"),
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        _add_file_replay_tool(manager, test_data.qsel.mean("alpha"), spec)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        select_tools(manager, [0])
        manager._update_info()
        activated_rows: list[_ProvenanceDisplayRow | None] = []
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "edit_row",
            activated_rows.append,
        )

        select_metadata_rows(manager, [0])
        manager.metadata_derivation_list.setFocus()
        qtbot.keyClick(
            manager.metadata_derivation_list,
            QtCore.Qt.Key.Key_Return,
        )
        assert activated_rows == [manager._selected_derivation_row()]

        activated_rows.clear()
        item = manager.metadata_derivation_list.topLevelItem(0)
        assert item is not None
        manager.metadata_derivation_list.itemActivated.emit(item, 0)
        assert activated_rows == [manager._selected_derivation_row()]

        activated_rows.clear()
        manager.metadata_derivation_list.clearSelection()
        selection_model = manager.metadata_derivation_list.selectionModel()
        assert selection_model is not None
        for row in (0, 1):
            selection_model.select(
                manager.metadata_derivation_list.model().index(row, 0),
                QtCore.QItemSelectionModel.SelectionFlag.Select,
            )
        selection_model.setCurrentIndex(
            manager.metadata_derivation_list.model().index(0, 0),
            QtCore.QItemSelectionModel.SelectionFlag.NoUpdate,
        )
        manager.metadata_derivation_list.itemActivated.emit(item, 0)
        assert activated_rows == []


def test_manager_provenance_row_activation_ignores_noneditable_row(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape((2, 3)),
        dims=("x", "y"),
        name="scan",
    )
    spec = script(
        ScriptCodeOperation(label="Copy source", code="derived = data"),
        QSelAggregationOperation(dims=("x",), func="mean"),
        start_label="Run script",
        active_name="derived",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        tool = itool(data.qsel.mean("x"), manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(tool, show=False, provenance_spec=spec)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        select_tools(manager, [0])
        manager._update_info()

        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "edit_row",
            lambda _row: pytest.fail("non-editable activation should be ignored"),
        )
        item = None
        for candidate in metadata_items(manager.metadata_derivation_list, expand=False):
            if candidate.data(
                0, manager_widgets._METADATA_DERIVATION_ROW_ROLE
            ).entry.copyable and not candidate.data(
                0, manager_widgets._METADATA_DERIVATION_ACTIVATABLE_ROLE
            ):
                item = candidate
                break
        assert item is not None
        select_metadata_items(manager, [item])
        manager.metadata_derivation_list.itemActivated.emit(item, 0)


def test_manager_provenance_context_menu_preserves_extended_selection(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")
    operation = AssignAttrsOperation(attrs={"note": "selected"})
    spec = _manager_replay_file_spec(
        file_path,
        QSelAggregationOperation(dims=("alpha",), func="mean"),
        operation,
    )
    displayed = operation.apply(test_data.qsel.mean("alpha"))

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        _add_file_replay_tool(manager, displayed, spec)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        select_tools(manager, [0])
        manager._update_info()
        items = metadata_items(manager.metadata_derivation_list)
        select_metadata_items(manager, items[:2])
        target_item = items[2]
        assert not target_item.isSelected()

        build_metadata_derivation_menu = manager._build_metadata_derivation_menu
        menu = build_metadata_derivation_menu()
        assert menu is not None
        assert not manager._metadata_edit_step_action.isEnabled()
        assert not manager._metadata_revert_step_action.isEnabled()
        assert not manager._metadata_delete_step_action.isEnabled()

        captured_selection: list[list[int]] = []

        def _capture_menu(*, include_row_actions: bool = True) -> None:
            assert include_row_actions
            captured_selection.append(
                [
                    items.index(item)
                    for item in manager.metadata_derivation_list.selectedItems()
                ]
            )
            return

        monkeypatch.setattr(manager, "_build_metadata_derivation_menu", _capture_menu)
        pos = manager.metadata_derivation_list.visualItemRect(target_item).center()
        manager._show_metadata_derivation_menu(pos)

        assert captured_selection == [[0, 1]]
        assert [
            items.index(item)
            for item in manager.metadata_derivation_list.selectedItems()
        ] == [0, 1]
        assert not target_item.isSelected()

        manager.metadata_derivation_list.setCurrentItem(target_item)
        manager.metadata_derivation_list.clearSelection()
        assert manager.metadata_derivation_list.currentItem() is target_item
        assert manager.metadata_derivation_list.selectedItems() == []
        menu = build_metadata_derivation_menu()
        assert menu is not None
        assert not manager._metadata_edit_step_action.isEnabled()
        assert not manager._metadata_revert_step_action.isEnabled()
        assert not manager._metadata_copy_selected_action.isEnabled()
        assert not manager._metadata_delete_step_action.isEnabled()


def test_manager_multi_selection_projects_shared_provenance_without_loading(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")
    common_prefix = AssignAttrsOperation(attrs={"common": True})
    first_group = stamp_operation_group(
        (
            AssignAttrsOperation(attrs={"batch": 1}),
            AssignAttrsOperation(attrs={"batch": 2}),
        ),
        kind="test-shared-suffix",
    )
    second_group = stamp_operation_group(
        (
            AssignAttrsOperation(attrs={"batch": 1}),
            AssignAttrsOperation(attrs={"batch": 2}),
        ),
        kind="test-shared-suffix",
    )
    common_suffix = NormalizeOperation(dims=("eV",), mode="area")
    first_spec = _manager_replay_file_spec(
        file_path,
        common_prefix,
        IselOperation(kwargs={"alpha": 0}),
        *first_group,
        common_suffix,
    )
    second_spec = _manager_replay_file_spec(
        file_path,
        common_prefix,
        IselOperation(kwargs={"alpha": 1}),
        *second_group,
        common_suffix,
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        _add_file_replay_tool(
            manager,
            replay_file_provenance(first_spec),
            first_spec,
        )
        _add_file_replay_tool(
            manager,
            replay_file_provenance(second_spec),
            second_spec,
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        roots = tuple(manager._tool_graph.root_wrappers.values())
        for root in roots:
            monkeypatch.setattr(
                root,
                "materialize_pending_workspace_payload",
                lambda: pytest.fail("multi-selection must not materialize ImageTools"),
            )
        monkeypatch.setattr(
            manager_details_panel,
            "_preview_curve_from_imagetool",
            lambda _node: pytest.fail("multi-selection must not render previews"),
        )
        monkeypatch.setattr(
            type(roots[0]),
            "_preview_image",
            property(
                lambda _node: pytest.fail("multi-selection must not render previews")
            ),
        )

        selection_model = manager.tree_view.selectionModel()
        with QtCore.QSignalBlocker(selection_model):
            select_tools(manager, [0, 1])
        manager._update_info()

        tree = manager.metadata_derivation_list
        items = [tree.topLevelItem(index) for index in range(tree.topLevelItemCount())]
        assert all(item is not None for item in items)
        items = typing.cast("list[QtWidgets.QTreeWidgetItem]", items)
        target_rows = [
            item.data(0, manager_widgets._METADATA_DERIVATION_TARGET_ROWS_ROLE)
            for item in items
        ]
        mixed_indices = [
            index for index, targets in enumerate(target_rows) if targets == ()
        ]
        assert len(mixed_indices) == 1
        mixed_index = mixed_indices[0]
        assert items[mixed_index].isDisabled()
        assert all(len(targets) == 2 for targets in target_rows[:mixed_index])
        assert all(len(targets) == 2 for targets in target_rows[mixed_index + 1 :])

        grouped_target_rows = []
        for targets in target_rows[mixed_index + 1 :]:
            first_uid, first_row = targets[0]
            second_uid, second_row = targets[1]
            first_operation = manager._provenance_edit_controller._display_spec_for_row(
                manager._tool_graph.nodes[first_uid],
                first_row,
                passive=True,
            )._operation_for_ref(first_row.replay_ref)
            second_operation = (
                manager._provenance_edit_controller._display_spec_for_row(
                    manager._tool_graph.nodes[second_uid],
                    second_row,
                    passive=True,
                )._operation_for_ref(second_row.replay_ref)
            )
            if first_operation is not None and first_operation.group is not None:
                grouped_target_rows.append(targets)
                assert second_operation is not None
                assert second_operation.group is not None
                assert first_operation.group.id != second_operation.group.id
        assert len(grouped_target_rows) == 2

        suffix_targets = target_rows[-1]
        editable, _reason = manager._provenance_edit_controller.can_edit_rows(
            suffix_targets
        )
        assert editable
        select_metadata_items(manager, [items[-1]])
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert manager._metadata_edit_step_action.isEnabled()
        assert manager._metadata_delete_step_action.isEnabled()
        assert not manager._metadata_reorder_steps_action.isEnabled()
        assert not manager.metadata_details_widget.isVisible()
        assert not manager.preview_widget.isVisible()


def test_manager_multi_selection_treats_operation_groups_as_blocks() -> None:
    def grouped(first_value: int) -> tuple[ToolProvenanceOperation, ...]:
        return stamp_operation_group(
            (
                AssignAttrsOperation(attrs={"batch": first_value}),
                AssignAttrsOperation(attrs={"batch": 2}),
            ),
            kind="test-shared-group",
        )

    common_prefix = AssignAttrsOperation(attrs={"common": True})
    common_suffix = NormalizeOperation(dims=("eV",), mode="area")
    first_spec = full_data(common_prefix, *grouped(1), common_suffix)
    second_spec = full_data(common_prefix, *grouped(9), common_suffix)
    first = _fake_edit_node(first_spec, uid="first")
    second = _fake_edit_node(second_spec, uid="second")
    edit_controller = _fake_edit_controller(
        nodes={"first": first, "second": second},
        metadata_uid=None,
        selected_targets=("first", "second"),
    )
    controller = manager_details_panel._DetailsPanelController(
        typing.cast(
            "typing.Any",
            types.SimpleNamespace(_provenance_edit_controller=edit_controller),
        )
    )

    projected = controller._multi_provenance_rows(
        (
            (first, first_spec.display_rows()),
            (second, second_spec.display_rows()),
        )
    )
    mixed = [target_rows for _row, target_rows in projected if not target_rows]
    assert len(mixed) == 1

    stale_ref = _ProvenanceStepRef("operation", operation_index=99)
    stale_row = _ProvenanceDisplayRow(
        common_prefix.derivation_entry(),
        edit_ref=stale_ref,
        replay_ref=stale_ref,
    )
    assert controller._provenance_row_comparison_key(first, stale_row) == (
        stale_row.scope,
        stale_row.script_input_path,
        stale_row.edit_ref,
        stale_row.replay_ref,
        stale_row.entry,
    )

    shared_operations = []
    for _row, target_rows in projected:
        if not target_rows:
            continue
        uid, row = target_rows[0]
        spec = first_spec if uid == "first" else second_spec
        if row.replay_ref is not None:
            operation = spec._operation_for_ref(row.replay_ref)
            if operation is not None:
                shared_operations.append(operation)
    assert shared_operations == [common_prefix, common_suffix]


def test_manager_pending_materialization_preserves_provenance_revision(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")
    spec = _manager_replay_file_spec(
        file_path,
        NormalizeOperation(dims=("eV",), mode="area"),
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = _add_file_replay_tool(manager, replay_file_provenance(spec), spec)
        tool.hide()
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        workspace_path = tmp_path / "pending-revision.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        node = manager._tool_graph.root_wrappers[0]
        assert node.pending_workspace_memory_payload is not None
        assert node.imagetool is None
        revision = node.provenance_revision
        snapshot_token = node.snapshot_token
        cache_key = node.derivation_display_rows_cache_key
        passive_spec = node.passive_displayed_provenance_spec
        assert passive_spec is not None

        manager.get_imagetool(0)

        assert node.pending_workspace_memory_payload is None
        assert node.imagetool is not None
        assert node.provenance_revision == revision
        assert node.snapshot_token == snapshot_token
        assert node.derivation_display_rows_cache_key != cache_key
        assert node.displayed_provenance_spec == passive_spec

        node.set_displayed_provenance(
            passive_spec.append_operations(AssignAttrsOperation(attrs={"edited": True}))
        )
        assert node.provenance_revision > revision


def test_manager_multi_edit_applies_after_deferred_materialization(
    qtbot,
    accept_dialog,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")
    spec = _manager_replay_file_spec(
        file_path,
        NormalizeOperation(dims=("eV",), mode="area"),
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for _index in range(2):
            tool = _add_file_replay_tool(manager, replay_file_provenance(spec), spec)
            tool.hide()
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        workspace_path = tmp_path / "pending-multi-edit.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        nodes = tuple(manager._tool_graph.root_wrappers.values())
        assert all(node.pending_workspace_memory_payload is not None for node in nodes)
        assert all(node.imagetool is None for node in nodes)

        qtbot.wait_until(lambda: manager.tree_view._model.rowCount() == 2)
        manager.tree_view.clearSelection()
        select_tools(manager, [0, 1])
        qtbot.wait_until(
            lambda: len(manager._selected_imagetool_targets()) == 2,
            timeout=5000,
        )
        manager._update_info()
        qtbot.wait_until(
            lambda: manager.metadata_derivation_list.topLevelItemCount() > 0,
            timeout=5000,
        )
        suffix_item = manager.metadata_derivation_list.topLevelItem(
            manager.metadata_derivation_list.topLevelItemCount() - 1
        )
        assert suffix_item is not None
        select_metadata_items(manager, [suffix_item])
        before_specs = tuple(node.provenance_spec for node in nodes)

        accept_dialog(
            manager._edit_selected_derivation_step,
            accept_call=lambda dialog: dialog.reject(),
        )

        # Opening the editor only needs the coordinates. Cancel keeps
        # both hidden windows deferred.
        assert all(node.pending_workspace_memory_payload is not None for node in nodes)
        assert all(node.imagetool is None for node in nodes)
        assert tuple(node.provenance_spec for node in nodes) == before_specs
        manager._update_info()
        suffix_item = manager.metadata_derivation_list.topLevelItem(
            manager.metadata_derivation_list.topLevelItemCount() - 1
        )
        assert suffix_item is not None
        select_metadata_items(manager, [suffix_item])

        def edit_normalization(dialog: QtWidgets.QDialog) -> None:
            typing.cast("typing.Any", dialog).opts[1].setChecked(True)

        accept_dialog(
            manager._edit_selected_derivation_step,
            pre_call=edit_normalization,
        )

        for node in nodes:
            assert node.pending_workspace_memory_payload is None
            assert node.imagetool is not None
            assert node.provenance_spec is not None
            operation = node.provenance_spec.operations[-1]
            assert isinstance(operation, NormalizeOperation)
            assert operation.mode == "minmax"
            low = test_data.min("eV")
            expected = (test_data - low) / (test_data.max("eV") - low)
            xr.testing.assert_allclose(node.current_public_data(), expected)


def test_manager_multi_selection_edits_shared_suffix_once(
    qtbot,
    accept_dialog,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    data = test_data.expand_dims(z=[0, 1])
    data.to_netcdf(file_path, engine="h5netcdf")
    suffix = QSelAggregationOperation(dims=("eV",), func="mean")
    specs = tuple(
        _manager_replay_file_spec(
            file_path,
            IselOperation(kwargs={"z": index}),
            suffix,
        )
        for index in (0, 1)
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tools = tuple(
            _add_file_replay_tool(manager, replay_file_provenance(spec), spec)
            for spec in specs
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        selection_model = manager.tree_view.selectionModel()
        with QtCore.QSignalBlocker(selection_model):
            select_tools(manager, [0, 1])
        manager._update_info()

        suffix_item = manager.metadata_derivation_list.topLevelItem(
            manager.metadata_derivation_list.topLevelItemCount() - 1
        )
        assert suffix_item is not None
        select_metadata_items(manager, [suffix_item])
        emissions = 0

        def record_replacement() -> None:
            nonlocal emissions
            emissions += 1

        manager._sigDataReplaced.connect(record_replacement)

        def edit_suffix(dialog: QtWidgets.QDialog) -> None:
            _set_aggregate(dialog, dims=("eV",), func="sum")

        accept_dialog(manager._edit_selected_derivation_step, pre_call=edit_suffix)

        assert emissions == 1
        for index, (tool, root) in enumerate(
            zip(tools, manager._tool_graph.root_wrappers.values(), strict=True)
        ):
            assert root.provenance_spec is not None
            assert root.provenance_spec.operations[-1] == QSelAggregationOperation(
                dims=("eV",),
                func="sum",
            )
            xr.testing.assert_identical(
                tool.slicer_area._data.rename(None),
                data.isel(z=index).qsel.sum("eV").rename(None),
            )
        assert manager.metadata_derivation_list.topLevelItemCount() > 0


def test_manager_multi_selection_edits_active_filters(
    qtbot,
    accept_dialog,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    data = test_data + 1.0
    data.to_netcdf(file_path, engine="h5netcdf")
    spec = _manager_replay_file_spec(file_path)
    operation = NormalizeOperation(dims=("alpha",), mode="area")

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tools = tuple(
            _add_file_replay_tool(manager, data.copy(deep=True), spec)
            for _index in range(2)
        )
        for tool in tools:
            tool.slicer_area.apply_filter_operation(operation, emit_edited=True)
        selection_model = manager.tree_view.selectionModel()
        with QtCore.QSignalBlocker(selection_model):
            select_tools(manager, [0, 1])
        manager._update_info()

        filter_item = manager.metadata_derivation_list.topLevelItem(
            manager.metadata_derivation_list.topLevelItemCount() - 1
        )
        assert filter_item is not None
        select_metadata_items(manager, [filter_item])
        emissions = 0

        def record_replacement() -> None:
            nonlocal emissions
            emissions += 1

        manager._sigDataReplaced.connect(record_replacement)

        def edit_filter(dialog: QtWidgets.QDialog) -> None:
            for check in dialog.dim_checks.values():  # type: ignore[attr-defined]
                check.setChecked(False)
            dialog.dim_checks["eV"].setChecked(True)  # type: ignore[attr-defined]
            dialog.opts[2].setChecked(True)  # type: ignore[attr-defined]

        accept_dialog(manager._edit_selected_derivation_step, pre_call=edit_filter)

        assert emissions == 1
        for tool in tools:
            xr.testing.assert_identical(tool.slicer_area._data, data)
            assert tool.slicer_area._accepted_filter_provenance_operation == (
                NormalizeOperation(dims=("eV",), mode="min")
            )


def test_selection_only_offers_its_own_steps_for_editing(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    data = test_data.expand_dims(z=[0, 1]) + 1.0
    data.to_netcdf(file_path, engine="h5netcdf")
    parent_spec = _manager_replay_file_spec(
        file_path,
        NormalizeOperation(dims=("eV",), mode="area"),
    )
    source_spec = full_data(IselOperation(kwargs={"z": 0}))

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        parent_tool = _add_file_replay_tool(
            manager,
            replay_file_provenance(parent_spec),
            parent_spec,
        )
        child_tool = typing.cast(
            "erlab.interactive.imagetool.ImageTool",
            itool(
                source_spec.apply(parent_tool.slicer_area._data),
                manager=False,
                execute=False,
            ),
        )
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=False,
            source_spec=source_spec,
        )
        select_tools(manager, [0])
        select_child_tool(manager, child_uid)
        assert manager._selected_imagetool_targets() == [0, child_uid]
        manager._update_info()

        projection_items = [
            item
            for index in range(manager.metadata_derivation_list.topLevelItemCount())
            if (item := manager.metadata_derivation_list.topLevelItem(index))
            is not None
        ]
        assert projection_items
        assert all(
            not item.data(0, manager_widgets._METADATA_DERIVATION_TARGET_ROWS_ROLE)
            for item in projection_items
        )
        child = manager._node_for_target(child_uid)
        assert any(
            isinstance(row.operation, IselOperation)
            for row in child.derivation_display_rows
        )
        # A pending selection has only the steps it accepted. Editing the
        # parent's history must not insert a new operation in the child.
        key = child.derivation_display_rows_cache_key
        manager._node_for_target(0).set_displayed_provenance(
            parent_spec.append_operations(AssignAttrsOperation(attrs={"edited": True}))
        )
        assert child.derivation_display_rows_cache_key == key
        assert not any(
            isinstance(row.operation, (NormalizeOperation, AssignAttrsOperation))
            for row in child.derivation_display_rows
        )


def test_manager_multi_provenance_expansion_keeps_deferred_nodes_passive(
    qtbot,
) -> None:
    operation = NormalizeOperation(dims=("x",), mode="area")
    spec = full_data(operation)
    ref = _ProvenanceStepRef("operation", operation_index=0)
    child_row = _ProvenanceDisplayRow(
        operation.derivation_entry(),
        edit_ref=ref,
        replay_ref=ref,
    )
    factory_calls = 0

    def children_factory() -> tuple[_ProvenanceDisplayRow, ...]:
        nonlocal factory_calls
        factory_calls += 1
        return (child_row,)

    parent_rows = tuple(
        _ProvenanceDisplayRow(
            DerivationEntry("Recorded input", None),
            _children_factory=children_factory,
        )
        for _index in range(2)
    )

    class DeferredNode:
        recorded_display_filter = None

        def __init__(self, uid: str) -> None:
            self.uid = uid
            self.display_text = uid
            self.is_imagetool = True
            self.imagetool = None
            self.pending_workspace_memory_payload = object()
            self.image_source_uid = None
            self.source_spec = None
            self.displayed_source_spec = None
            self.replay_source_data = xr.DataArray([1.0])

        @property
        def passive_displayed_provenance_spec(self) -> ToolProvenanceSpec:
            return spec

        @property
        def displayed_provenance_spec(self) -> ToolProvenanceSpec:
            pytest.fail("deferred provenance must stay passive")

        def materialize_pending_workspace_payload(self) -> bool:
            pytest.fail("tree expansion must not materialize deferred ImageTools")

    nodes = {uid: DeferredNode(uid) for uid in ("first", "second")}
    edit_controller = _fake_edit_controller(
        nodes=typing.cast("dict[str, typing.Any]", nodes),
        metadata_uid=None,
        selected_targets=("first", "second"),
    )
    tree = manager_widgets._MetadataDerivationListWidget()
    qtbot.addWidget(tree)
    manager = types.SimpleNamespace(
        metadata_derivation_list=tree,
        _operations=edit_controller._manager._operations,
        _tool_graph=types.SimpleNamespace(nodes=nodes),
        _provenance_edit_controller=edit_controller,
    )
    controller = manager_details_panel._DetailsPanelController(
        typing.cast("typing.Any", manager)
    )
    targets = tuple((uid, row) for uid, row in zip(nodes, parent_rows, strict=True))
    item = controller._metadata_derivation_item(parent_rows[0], target_rows=targets)
    tree.addTopLevelItem(item)

    assert factory_calls == 0
    controller._populate_metadata_derivation_item_children(item)

    assert factory_calls == 2
    assert item.childCount() == 1
    projected_child = item.child(0)
    assert projected_child is not None
    assert (
        len(
            projected_child.data(
                0,
                manager_widgets._METADATA_DERIVATION_TARGET_ROWS_ROLE,
            )
        )
        == 2
    )

    stale_item = controller._metadata_derivation_item(
        parent_rows[0],
        target_rows=targets,
    )
    nodes.pop("second")
    controller._populate_metadata_derivation_item_children(stale_item)
    assert stale_item.childCount() == 0

    selected_item = controller._metadata_derivation_item(parent_rows[0])
    manager._selected_derivation_items = lambda: [selected_item]
    manager._metadata_node_uid = None
    assert controller._selected_derivation_target_rows() == ()


def test_manager_provenance_context_menu_on_empty_space_keeps_paste(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")
    spec = _manager_replay_file_spec(
        file_path,
        QSelAggregationOperation(dims=("alpha",), func="mean"),
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        _add_file_replay_tool(manager, test_data.qsel.mean("alpha"), spec)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        select_tools(manager, [0])
        manager._update_info()
        select_metadata_rows(manager, [1])
        _set_provenance_steps_clipboard(
            (AssignAttrsOperation(attrs={"copied": "yes"}),)
        )
        menu = manager._build_metadata_derivation_menu(include_row_actions=False)
        assert menu is not None
        assert manager._metadata_paste_steps_action in menu.actions()
        assert manager._metadata_paste_steps_action.isEnabled()
        assert not manager._metadata_edit_step_action.isEnabled()
        assert not manager._metadata_revert_step_action.isEnabled()
        assert not manager._metadata_copy_selected_action.isEnabled()
        assert not manager._metadata_delete_step_action.isEnabled()


def test_manager_provenance_paste_filter_respects_focus_guards(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data()

    with manager_context() as manager:
        tool = itool(data, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(tool, show=False, provenance_spec=full_data())
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        assert manager._provenance_paste_filter is not None
        paste_event = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_V,
            QtCore.Qt.KeyboardModifier.ControlModifier,
        )
        paste_calls = 0

        def _record_paste() -> None:
            nonlocal paste_calls
            paste_calls += 1

        monkeypatch.setattr(
            manager,
            "_paste_provenance_steps_from_clipboard",
            _record_paste,
        )
        monkeypatch.setattr(
            manager._provenance_paste_filter,
            "_should_handle_paste",
            lambda: True,
        )

        assert manager._provenance_paste_filter.eventFilter(
            manager.tree_view, paste_event
        )
        assert paste_calls == 1

        paste_event = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_V,
            QtCore.Qt.KeyboardModifier.ControlModifier,
        )
        monkeypatch.setattr(
            manager._provenance_paste_filter,
            "_should_handle_paste",
            lambda: False,
        )
        assert not manager._provenance_paste_filter.eventFilter(
            manager.tree_view, paste_event
        )
        assert paste_calls == 1

        assert manager_mainwindow._widget_accepts_text_paste(
            manager.text_box, stop_at=manager
        )
        assert not manager_mainwindow._widget_accepts_text_paste(
            manager.tree_view, stop_at=manager
        )


def test_manager_provenance_context_menu_groups_row_commands(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    test_data.to_netcdf(file_path, engine="h5netcdf")
    spec = _manager_replay_file_spec(
        file_path,
        QSelAggregationOperation(dims=("alpha",), func="mean"),
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        _add_file_replay_tool(manager, test_data.qsel.mean("alpha"), spec)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        select_tools(manager, [0])
        manager._update_info()
        select_metadata_rows(manager, [1])
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None

        assert manager._metadata_delete_step_action.isEnabled()

        actions = menu.actions()
        assert actions[0] is manager._metadata_edit_step_action
        assert actions[1] is manager._metadata_reorder_steps_action
        assert actions[2] is manager._metadata_revert_step_action
        assert actions[3].isSeparator()
        assert actions[4] is manager._metadata_copy_selected_action
        assert actions[5] is manager._metadata_paste_steps_action
        if manager._metadata_copy_full_action in actions:
            assert actions[6] is manager._metadata_copy_full_action
            separator_index = 7
        else:
            separator_index = 6
        assert actions[separator_index].isSeparator()
        assert actions[separator_index + 1] is manager._metadata_delete_step_action


def test_manager_provenance_reorder_requires_available_replay(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        name="scan",
    )
    file_path = tmp_path / "scan.h5"
    data.to_netcdf(file_path, engine="h5netcdf")
    recorded_input = _manager_replay_file_spec(file_path)
    steps = (
        AssignAttrsOperation(attrs={"first": True}),
        AssignAttrsOperation(attrs={"second": True}),
    )
    opaque_script = script(
        ScriptCodeOperation(
            label="Opaque operation",
            code=None,
            copyable=False,
        ),
        *steps,
        start_label="Run opaque code",
        active_name="derived",
    )
    missing_input_script = script(
        *steps,
        start_label="Run script",
        seed_code="derived = missing_input",
        active_name="derived",
        script_inputs=(ScriptInput(name="missing_input", label="Unavailable input"),),
    )
    missing_file = _composed_reorder_file_spec(tmp_path / "missing.h5")
    detached_live = full_data(*steps)
    opaque_live = full_data(
        ScriptCodeOperation(
            label="Opaque live operation",
            code=None,
            copyable=False,
        ),
        *steps,
    )
    trusted_script = script(
        ScriptCodeOperation(
            label="Run trusted code",
            code="import math\nderived = recorded_input + math.pi",
        ),
        AssignAttrsOperation(attrs={"trusted": True}),
        start_label="Run script",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="recorded_input",
                label="Recorded input",
                provenance_spec=recorded_input.model_dump(mode="json"),
            ),
        ),
    )
    detached_script = script(
        *steps,
        start_label="Start from detached data",
        seed_code="derived = data",
        active_name="derived",
    )
    unavailable_specs = (
        opaque_script,
        missing_input_script,
        missing_file,
        detached_live,
        full_data(
            ScriptCodeOperation(label="Offset", code="derived = derived + 1"),
            *steps,
        ),
    )
    assert all(reorder_sections(spec.operations) for spec in unavailable_specs)
    assert reorder_sections(trusted_script.operations)

    with manager_context() as manager:
        tool = typing.cast(
            "erlab.interactive.imagetool.ImageTool",
            itool(data, manager=False, execute=False),
        )
        manager.add_imagetool(tool, show=False, provenance_spec=opaque_script)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        root = manager._tool_graph.root_wrappers[0]
        select_tools(manager, [0])

        for unavailable_spec in unavailable_specs:
            root.set_detached_provenance(
                unavailable_spec,
                replay_source_data=None,
            )
            manager._update_info()
            assert not manager._provenance_edit_controller.can_reorder_steps()[0]

        root.set_detached_provenance(opaque_live, replay_source_data=data)
        manager._update_info()
        assert not manager._provenance_edit_controller.can_reorder_steps()[0]

        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert not manager._metadata_reorder_steps_action.isEnabled()

        root.set_detached_provenance(detached_live, replay_source_data=data)
        manager._update_info()
        assert manager._provenance_edit_controller.can_reorder_steps()[0]

        root.set_detached_provenance(detached_script, replay_source_data=data)
        manager._update_info()
        assert script_replay_source_input_names(detached_script) == ("data",)
        assert manager._provenance_edit_controller.can_reorder_steps()[0]

        root.set_detached_provenance(trusted_script, replay_source_data=None)
        manager._update_info()
        available, reason = manager._provenance_edit_controller.can_reorder_steps()
        assert available, reason
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert manager._metadata_reorder_steps_action.isEnabled()


@pytest.mark.parametrize("action", ["revert", "delete", "edit", "reorder"])
@pytest.mark.parametrize("source_change", ["close", "replace"])
def test_history_actions_use_captured_inputs_after_source_changes(
    qtbot, accept_dialog, monkeypatch, tmp_path, manager_context, action, source_change
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    source_file = tmp_path / "source.h5"
    data.to_netcdf(source_file, engine="h5netcdf")
    with manager_context() as manager:
        source_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
            provenance_spec=_manager_replay_file_spec(source_file),
            show=False,
        )
        source = manager._node_for_target(source_index)
        binding = manager._lineage_controller._script_input_for_node(
            source, name="data", data_role="source"
        )
        spec = script(
            AssignAttrsOperation(attrs={"order": "first"}),
            AssignAttrsOperation(attrs={"order": "second"}),
            start_label="Use recorded data",
            active_name="derived",
            primary_input="data",
            script_inputs=(binding,),
        )
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(
                data.assign_attrs(order="second"), _in_manager=True
            ),
            provenance_spec=spec,
            show=False,
        )
        node = manager._node_for_target(target)
        select_tools(manager, [target])
        manager._update_info()
        controller = manager._provenance_edit_controller

        def change_source():
            if source_change == "close":
                manager.remove_imagetool(source_index)
                source_file.unlink()
            else:
                source.slicer_area.replace_source_data(data + 100, emit_edited=True)
            select_tools(manager, [target])
            manager._update_info()
            assert (
                len(manager._operations.graph.edit_versions(node.uid, spec, "display"))
                == 1
            )

        monkeypatch.setattr(
            controller,
            "_show_failed",
            lambda title, exc: pytest.fail(f"{title}: {exc}"),
        )
        monkeypatch.setattr(controller, "_show_unavailable", pytest.fail)
        if action == "reorder":

            def apply_reorder(dialog):
                change_source()
                assert dialog.current_view.move_current(1)
                dialog.apply_button.click()

            accept_dialog(controller.open_reorder_dialog, accept_call=apply_reorder)
        else:
            change_source()
            rows = [
                row
                for row in node.derivation_display_rows
                if row.script_input_path == ()
                and row.replay_ref is not None
                and row.replay_ref.kind == "operation"
            ]
            if action == "revert":
                assert controller.can_revert_row(rows[0])[0]
                monkeypatch.setattr(controller, "_confirm_revert", lambda: True)
                controller.revert_rows(((node.uid, rows[0]),))
            elif action == "delete":
                assert controller.can_delete_row(rows[1])[0]
                controller.delete_rows(((node.uid, rows[1]),))
            else:
                assert controller.can_edit_row(rows[1])[0]
                monkeypatch.setattr(
                    controller,
                    "_edited_native_operations",
                    lambda *_args, **_kwargs: (
                        AssignAttrsOperation(attrs={"order": "edited"}),
                    ),
                )
                controller.edit_rows(((node.uid, rows[1]),))
        expected = data.assign_attrs(order="edited" if action == "edit" else "first")
        xr.testing.assert_identical(node.current_source_data(), expected)
        assert node.provenance_spec.replay_inputs[0].revision_id == binding.revision_id
        if source_change == "close":
            assert manager._operations.graph.reload_problem(node.uid)
            (data + 50).to_netcdf(source_file, engine="h5netcdf")
            assert manager._operations.graph.reload_problem(node.uid) is None
            manager._operations.graph.reload(node.uid)
            xr.testing.assert_identical(
                node.current_source_data(), (data + 50).assign_attrs(expected.attrs)
            )


def test_history_replay_plan_resolves_nested_captured_inputs(
    qtbot, tmp_path, manager_context
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    source_file = tmp_path / "source.h5"
    data.to_netcdf(source_file, engine="h5netcdf")
    with manager_context() as manager:
        source_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
            provenance_spec=_manager_replay_file_spec(source_file),
            show=False,
        )
        lineage = manager._lineage_controller
        binding = lineage._script_input_for_node(
            manager._node_for_target(source_index), name="raw", data_role="source"
        )
        nested = script(
            start_label="Use saved input",
            active_name="raw",
            primary_input="raw",
            script_inputs=(binding,),
        )
        outer = ScriptInput(name="data", provenance_spec=nested)
        spec = script(
            AssignAttrsOperation(attrs={"first": True}),
            AssignAttrsOperation(attrs={"second": True}),
            start_label="Use nested input",
            active_name="derived",
            primary_input="data",
            script_inputs=(outer,),
        )
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
            provenance_spec=spec,
            show=False,
        )
        manager.remove_imagetool(source_index)
        source_file.unlink()
        select_tools(manager, [target])
        manager._update_info()
        node = manager._node_for_target(target)
        controller = manager._provenance_edit_controller
        assert controller.can_reorder_steps() == (True, "")
        assert (
            len(manager._operations.graph.edit_versions(node.uid, spec, "display")) == 1
        )
        assert (
            manager._operations.graph.plan_inputs(
                (outer,), target_node_uid=node.uid, mode="recorded"
            ).unavailable_reason
            is None
        )
        assert (
            manager._operations.graph.plan_inputs(
                (outer,), target_node_uid=node.uid
            ).unavailable_reason
            is not None
        )
        result = controller._replay_candidate_result(node, "display", spec)
        xr.testing.assert_identical(
            result.data, data.assign_attrs(first=True, second=True)
        )


@pytest.fixture
def reorder_tools(manager_context):
    data = _provenance_paste_test_data().isel(z=0, drop=True)
    spec = full_data(
        AssignAttrsOperation(attrs={"step": "first"}),
        AssignAttrsOperation(attrs={"step": "second"}),
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        uid = manager.add_imagetool_child(
            itool(data.assign_attrs(step="second"), manager=False, execute=False),
            0,
            show=False,
            source_spec=spec,
        )
        yield manager, manager._node_for_target(0), manager._child_node(uid)


def test_manager_provenance_reorder_controller_tracks_dependencies_and_targets(
    reorder_tools, monkeypatch
) -> None:
    manager, parent, child = reorder_tools
    controller = manager._provenance_edit_controller
    spec = script(
        *child.source_spec.operations,
        start_label="Run script",
        active_name="derived",
        script_inputs=(
            ScriptInput(name="first_input", node_uid=parent.uid, data_role="source"),
            ScriptInput(
                name="duplicate_input", node_uid=parent.uid, data_role="source"
            ),
            ScriptInput(name="missing_input", node_uid="missing"),
        ),
    )
    versions = manager._operations.graph.edit_versions(child.uid, spec, "display")
    assert [item.source for item in versions] == [
        Follow(child.uid),
        Follow(parent.uid, "source"),
        Follow("missing"),
    ]

    manager.tree_view.clearSelection()
    manager._update_info()
    unavailable = Mock()
    monkeypatch.setattr(controller, "_show_unavailable", unavailable)
    assert not controller.can_reorder_steps()[0]
    controller.open_reorder_dialog()
    unavailable.assert_called_once()

    select_tools(manager, [0])
    manager._update_info()
    assert controller._reorder_target(parent) == ("display", None)
    assert not controller.can_reorder_steps()[0]
    assert controller._reorder_target(child) == ("source", child.source_spec)
    assert controller._program_problem(parent, child.source_spec, "source") is not None
    assert controller._program_problem(child, child.source_spec, "source") is None

    no_source_file = _manager_replay_file_spec(pathlib.Path("missing.h5")).model_copy(
        update={"file_load_source": None}
    )
    assert controller._program_problem(parent, no_source_file, "display") is not None


def test_reorder_detached_script_uses_original_input(
    manager_context, accept_dialog
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    spec = full_data(
        ScriptCodeOperation(label="Offset data", code="derived = derived + 1.0"),
        ScriptCodeOperation(label="Scale data", code="derived = derived * 2.0"),
    )
    with manager_context() as manager:
        result = itool((data + 1) * 2, manager=False, execute=False)
        manager.add_imagetool(result, show=False)
        node = manager._node_for_target(0)
        node.set_detached_provenance(spec, replay_source_data=data)
        select_tools(manager, [0])
        manager._update_info()
        controller = manager._provenance_edit_controller
        assert controller._reorder_target(node)[0] == "display"
        assert controller.can_reorder_steps() == (True, "")

        def apply_reordered(dialog):
            assert isinstance(dialog, _ProvenanceReorderDialog)
            assert dialog.current_view.move_current(1)
            dialog.apply_button.click()

        accept_dialog(controller.open_reorder_dialog, accept_call=apply_reordered)
        xr.testing.assert_identical(node.current_source_data(), data * 2 + 1)


@pytest.mark.parametrize(
    "seed_code",
    ["derived = my_data", "derived = my_data.astype(np.float64)"],
)
def test_manager_detached_watched_provenance_reorder_uses_retained_source(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    seed_code: str,
) -> None:
    source = xr.DataArray([1.0, 2.0], dims=("x",), name="scan")
    spec = script(
        AssignAttrsOperation(attrs={"order": "first"}),
        AssignAttrsOperation(attrs={"order": "second"}),
        start_label="Start from watched variable 'my_data'",
        seed_code=seed_code,
        active_name="derived",
    )
    displayed = replay_script_provenance(
        spec, {"my_data": source}, authorize=_authorize_execution
    )

    with manager_context() as manager:
        tool = typing.cast(
            "erlab.interactive.imagetool.ImageTool",
            itool(displayed, manager=False, execute=False),
        )
        manager.add_imagetool(
            tool,
            show=False,
            provenance_spec=spec,
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        root = manager._tool_graph.root_wrappers[0]
        root.set_detached_provenance(spec, replay_source_data=source)
        assert not root.watched
        select_tools(manager, [0])
        manager._update_info()

        assert manager._provenance_edit_controller.can_reorder_steps()[0]

        def _apply_reordered(dialog: QtWidgets.QDialog) -> None:
            assert isinstance(dialog, _ProvenanceReorderDialog)
            assert dialog.current_view.move_current(1)
            dialog.apply_button.click()

        accept_dialog(
            manager._provenance_edit_controller.open_reorder_dialog,
            accept_call=_apply_reordered,
        )

        assert root.provenance_spec is not None
        assert [
            typing.cast("AssignAttrsOperation", operation).attrs["order"]
            for operation in root.provenance_spec.operations
        ] == ["second", "first"]
        assert root.slicer_area._data.attrs["order"] == "first"
        assert root.replay_source_data is None
        assert root.provenance_spec is not None
        seed_id = root.provenance_spec.replay_inputs[0].revision_id
        assert seed_id is not None
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(seed_id), source
        )


def test_manager_filtered_root_retains_source_when_provenance_becomes_durable(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    from erlab._provenance import HistoryChange

    source = xr.DataArray(
        np.arange(12.0).reshape(3, 4) + 1.0,
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(4)},
        name="scan",
    )

    with manager_context() as manager:
        tool = typing.cast(
            "erlab.interactive.imagetool.ImageTool",
            itool(source, manager=False, execute=False),
        )
        manager.add_imagetool(tool, show=False)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        root = manager._tool_graph.root_wrappers[0]

        normalize = NormalizeOperation(dims=("x",), mode="area")
        tool.slicer_area.apply_filter_operation(normalize)
        assert root.provenance_spec is None
        assert root.displayed_provenance_spec is not None

        select_tools(manager, [0])
        manager._update_info(uid=root.uid)
        original_item = manager.metadata_derivation_list.topLevelItem(0)
        assert original_item is not None
        first_displayed_spec = root.passive_displayed_provenance_spec
        second_displayed_spec = root.passive_displayed_provenance_spec
        assert first_displayed_spec == second_displayed_spec
        assert first_displayed_spec is not second_displayed_spec

        manager._update_info(uid=root.uid)

        assert manager.metadata_derivation_list.topLevelItem(0) is original_item

        replay_source = root.data_for_role("source")
        assert replay_source is not None
        xr.testing.assert_identical(replay_source, source)

        manager._operations.submit(
            AssignAttrsOperation(attrs={"pasted": True}),
            {"data": Follow(root.uid, "displayed")},
            placement="replace",
            destination=root.uid,
            output_name="derived",
        )

        assert root.replay_source_data is None
        graph = manager._operations.graph
        raw, filtered, edited = graph.recorded_lineage(graph.current_revision(root.uid))
        xr.testing.assert_identical(graph.data(raw.revision_id), source)
        assert filtered.producer.operation.operation == normalize
        assert edited.producer.revisions_by_slot() == {"data": filtered.revision_id}
        expected = normalize.apply(source).assign_attrs(pasted=True)
        xr.testing.assert_identical(tool.slicer_area._data, expected)
        xr.testing.assert_identical(graph.data(graph.refresh(root.uid)), expected)

        manager._update_info(uid=root.uid)
        assert manager._provenance_edit_controller.can_reorder_steps() == (True, "")
        (section,) = graph.reorder_sections(root.uid)
        order = {section.ref: tuple(block.ref for block in reversed(section.blocks))}
        graph.change_history(
            (
                HistoryChange(
                    root.uid, graph.source_revision(root.uid), "reorder", order=order
                ),
            )
        )
        raw, edited, filtered = graph.recorded_lineage(graph.current_revision(root.uid))
        assert not graph.has_display_filter(edited.revision_id)
        assert graph.has_display_filter(filtered.revision_id)
        expected = normalize.apply(source.assign_attrs(pasted=True))
        xr.testing.assert_identical(tool.slicer_area._data, expected)
        xr.testing.assert_identical(graph.data(graph.refresh(root.uid)), expected)


@pytest.mark.parametrize("new_revision", [False, True])
def test_reorder_follows_graph_versions(manager_context, monkeypatch, new_revision):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        operations = manager._operations
        operations.submit(
            AssignAttrsOperation(attrs={"order": 1}),
            {"data": Follow(node.uid)},
            then=(AssignAttrsOperation(attrs={"order": 2}),),
            placement="replace",
            destination=node.uid,
            output_name="scan",
        )
        select_tools(manager, [0])
        manager._update_info(uid=node.uid)
        graph = operations.graph
        initial = graph.current_revision(node.uid)
        token = node.snapshot_token
        rejected = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox, "information", lambda *args: rejected.append(True)
        )

        def reorder(dialog):
            assert dialog.current_view.move_current(1)
            if new_revision:
                assert graph.refresh(node.uid) != initial
            # Contradict the graph in both directions.
            monkeypatch.setattr(
                node, "_snapshot_token", token if new_revision else "changed"
            )
            dialog.apply_button.click()
            return dialog.result()

        monkeypatch.setattr(_ProvenanceReorderDialog, "exec", reorder)
        manager._provenance_edit_controller.open_reorder_dialog()
        assert bool(rejected) == new_revision
        expected = scan.assign_attrs(order=2 if new_revision else 1)
        xr.testing.assert_identical(
            graph.data(graph.current_revision(node.uid)), expected
        )


def test_manager_provenance_reorder_session_rejects_each_stale_input(
    reorder_tools,
) -> None:
    manager, parent, child = reorder_tools
    controller = manager._provenance_edit_controller
    scope, spec = controller._reorder_target(child)
    assert scope == "source"
    assert spec is not None
    session = _ProvenanceReorderSession(
        node_uid=child.uid,
        scope=scope,
        spec=spec,
        sections=manager._operations.graph.reorder_sections(child.uid, spec),
        versions=manager._operations.graph.edit_versions(child.uid, spec, scope),
    )
    assert session.sections
    assert controller._reorder_session_current(session) == (child, "")
    for change in (
        {"node_uid": "removed"},
        {"spec": full_data(*spec.operations, RenameOperation(name="other"))},
        {"versions": ()},
        {"sections": ()},
    ):
        stale = dataclasses.replace(session, **change)
        node, reason = controller._reorder_session_current(stale)
        assert node is None, change
        assert reason, change

    manager._set_metadata_node(child)
    row = dataclasses.replace(spec.display_rows()[-1], scope="source")
    sessions = controller._row_sessions(((child.uid, row),))
    assert controller._row_sessions_current(sessions) == ""
    parent.slicer_area.replace_source_data(parent.current_public_data() + 1)
    assert controller._row_sessions_current(sessions)
    assert controller._reorder_session_current(session)[0] is None


def test_manager_provenance_reorder_cancelled_replay_restores_dialog(
    reorder_tools, accept_dialog, monkeypatch
) -> None:
    manager, _parent, child = reorder_tools
    manager.tree_view.clearSelection()
    select_child_tool(manager, child.uid)
    manager._update_info()
    controller = manager._provenance_edit_controller
    assert controller.can_reorder_steps() == (True, "")

    def cancel_then_retry(dialog):
        assert isinstance(dialog, _ProvenanceReorderDialog)
        assert dialog.current_view.move_current(1)
        controls = []

        def cancel(*_args, **_kwargs):
            controls.append(
                (dialog.apply_button.isEnabled(), dialog.cancel_button.isEnabled())
            )
            raise _TrustedProvenanceReplayCancelled

        with monkeypatch.context() as patch:
            patch.setattr(controller, "_validate_and_replace", cancel)
            dialog.apply_button.click()
        assert controls == [(False, False)]
        assert dialog.isVisible()
        assert dialog.apply_button.isEnabled()
        assert dialog.cancel_button.isEnabled()
        assert child.current_source_data().attrs["step"] == "second"
        dialog.apply_button.click()

    accept_dialog(controller.open_reorder_dialog, accept_call=cancel_then_retry)
    assert child.current_source_data().attrs["step"] == "first"


def test_manager_provenance_reorder_dialog_controls_and_drop_boundaries(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    staged = _manager_replay_file_spec(
        tmp_path / "scan.h5",
        IselOperation(kwargs={"x": slice(0, 2)}),
        NormalizeOperation(dims=("x",), mode="area"),
    ).append_replay_stage(
        full_data(
            AssignAttrsOperation(attrs={"first": True}),
            AssignAttrsOperation(attrs={"second": True}),
        )
    )
    hidden_boundary = ScriptCodeOperation(
        label="Internal boundary",
        code="derived = derived.copy(deep=False)",
        visible=False,
    )
    spec = script(
        start_label="Run script",
        seed_code="derived = data",
        active_name="derived",
        steps=(
            *staged.steps[:2],
            ReplayStep(operation=hidden_boundary),
            *staged.steps[2:],
            ReplayStep(
                operation=hidden_boundary.model_copy(
                    update={"label": "Second internal boundary"}
                )
            ),
            ReplayStep(operation=AssignAttrsOperation(attrs={"third": True})),
            ReplayStep(operation=AssignAttrsOperation(attrs={"fourth": True})),
        ),
    )
    sections = reorder_sections(spec.operations)
    assert len(sections) == 3

    dialog = _ProvenanceReorderDialog(
        sections=sections,
    )
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.list_stack.count() == len(sections)
    assert dialog.scope_combo.isVisible()
    first_view = dialog.current_view
    dialog.scope_combo.setCurrentIndex(1)
    second_view = dialog.current_view
    dialog.scope_combo.setCurrentIndex(0)
    assert isinstance(first_view, _ProvenanceReorderListView)
    assert first_view.reorder_model.rowCount() == len(sections[0].blocks)
    assert second_view.reorder_model.rowCount() == len(sections[1].blocks)

    original_first_order = first_view.reorder_model.order()
    original_second_order = second_view.reorder_model.order()
    assert not first_view.move_current(0)
    assert not first_view.move_current(-1)
    first_view.clearSelection()
    first_view.setCurrentIndex(QtCore.QModelIndex())
    assert not first_view.move_current(1)
    first_view.setCurrentIndex(first_view.reorder_model.index(0, 0))

    class _InternalDropEvent(QtGui.QDropEvent):
        def __init__(self, source: QtCore.QObject) -> None:
            super().__init__(
                QtCore.QPointF(),
                QtCore.Qt.DropAction.MoveAction,
                QtCore.QMimeData(),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
            self._source = source

        def source(self) -> QtCore.QObject:
            return self._source

    def drop_event(source: QtCore.QObject = first_view) -> _InternalDropEvent:
        return _InternalDropEvent(source)

    first_view.dropEvent(None)
    external_drop = drop_event(dialog)
    first_view.dropEvent(external_drop)
    assert not external_drop.isAccepted()

    first_view.setCurrentIndex(QtCore.QModelIndex())
    no_source_drop = drop_event()
    first_view.dropEvent(no_source_drop)
    assert not no_source_drop.isAccepted()
    first_view.setCurrentIndex(first_view.reorder_model.index(0, 0))

    monkeypatch.setattr(first_view, "indexAt", lambda _position: QtCore.QModelIndex())
    monkeypatch.setattr(
        first_view,
        "dropIndicatorPosition",
        lambda: QtWidgets.QAbstractItemView.DropIndicatorPosition.AboveItem,
    )
    invalid_target_drop = drop_event()
    first_view.dropEvent(invalid_target_drop)
    assert not invalid_target_drop.isAccepted()

    target_index = first_view.reorder_model.index(1, 0)
    monkeypatch.setattr(first_view, "indexAt", lambda _position: target_index)
    monkeypatch.setattr(
        first_view,
        "dropIndicatorPosition",
        lambda: QtWidgets.QAbstractItemView.DropIndicatorPosition.BelowItem,
    )
    moved_drop = drop_event()
    first_view.dropEvent(moved_drop)
    assert moved_drop.isAccepted()
    assert first_view.reorder_model.rowCount() == len(original_first_order)
    assert set(first_view.reorder_model.order()) == set(original_first_order)
    assert first_view.reorder_model.order() == tuple(reversed(original_first_order))
    assert dialog.order_changed()

    monkeypatch.setattr(first_view, "indexAt", lambda _position: QtCore.QModelIndex())
    monkeypatch.setattr(
        first_view,
        "dropIndicatorPosition",
        lambda: QtWidgets.QAbstractItemView.DropIndicatorPosition.OnViewport,
    )
    viewport_drop = drop_event()
    first_view.dropEvent(viewport_drop)
    assert viewport_drop.isAccepted()
    assert first_view.reorder_model.order() == tuple(reversed(original_first_order))

    monkeypatch.setattr(
        first_view,
        "indexAt",
        lambda _position: first_view.reorder_model.index(0, 0),
    )
    monkeypatch.setattr(
        first_view,
        "dropIndicatorPosition",
        lambda: QtWidgets.QAbstractItemView.DropIndicatorPosition.AboveItem,
    )
    above_drop = drop_event()
    first_view.dropEvent(above_drop)
    assert above_drop.isAccepted()
    assert first_view.reorder_model.order() == original_first_order

    monkeypatch.setattr(
        first_view,
        "dropIndicatorPosition",
        lambda: QtWidgets.QAbstractItemView.DropIndicatorPosition.OnItem,
    )
    on_item_drop = drop_event()
    first_view.dropEvent(on_item_drop)
    assert not on_item_drop.isAccepted()
    assert first_view.move_current(1)
    assert first_view.reorder_model.order() == tuple(reversed(original_first_order))

    second_view.setCurrentIndex(second_view.reorder_model.index(0, 0))
    monkeypatch.setattr(
        second_view,
        "indexAt",
        lambda _position: second_view.reorder_model.index(1, 0),
    )
    monkeypatch.setattr(
        second_view,
        "dropIndicatorPosition",
        lambda: QtWidgets.QAbstractItemView.DropIndicatorPosition.BelowItem,
    )
    cross_scope_drop = drop_event(first_view)
    second_view.dropEvent(cross_scope_drop)
    assert not cross_scope_drop.isAccepted()
    assert second_view.reorder_model.order() == original_second_order

    first_view.setCurrentIndex(first_view.reorder_model.index(0, 0))
    dialog.set_busy(False)
    dialog.set_busy(True)
    assert not dialog.list_stack.isEnabled()
    assert not dialog.scope_combo.isEnabled()
    assert not dialog.apply_button.isEnabled()
    assert not dialog.cancel_button.isEnabled()
    dialog.reject()
    assert dialog.isVisible()
    close_event = QtGui.QCloseEvent()
    dialog.closeEvent(close_event)
    assert not close_event.isAccepted()
    dialog.set_busy(False)
    assert dialog.apply_button.isEnabled()
    assert dialog.cancel_button.isEnabled()

    dialog.scope_combo.setCurrentIndex(1)
    assert dialog.current_view is second_view
    assert second_view.move_current(1)
    assert dialog.order_changed()
    dialog.reset_order()
    assert first_view.reorder_model.order() == original_first_order
    assert second_view.reorder_model.order() == original_second_order
    assert not dialog.order_changed()
    assert not dialog.apply_button.isEnabled()


def test_manager_provenance_reorder_list_models_keep_atomic_rows(
    qtbot,
) -> None:
    grouped = stamp_operation_group(
        (
            AssignAttrsOperation(attrs={"first": True}),
            AssignAttrsOperation(attrs={"second": True}),
        ),
        kind="test",
        group_id="atomic-reorder-test",
    )
    operation_spec = full_data(
        *grouped,
        AssignAttrsOperation(attrs={"third": True}),
    )
    section = reorder_sections(operation_spec.operations)[0]
    model = _ProvenanceReorderListModel(section)
    assert model.rowCount() == 2
    assert model.rowCount(model.index(0, 0)) == 0
    assert model.data(QtCore.QModelIndex()) is None
    assert model.data(model.index(0, 0), _REORDER_BLOCK_ROLE) == section.blocks[0].ref
    assert model.flags(QtCore.QModelIndex()) & QtCore.Qt.ItemFlag.ItemIsDropEnabled
    assert model.supportedDropActions() == QtCore.Qt.DropAction.MoveAction
    mime_data = model.mimeData([model.index(0, 0)])
    assert mime_data.hasFormat(model.mimeTypes()[0])
    assert model.canDropMimeData(
        mime_data,
        QtCore.Qt.DropAction.MoveAction,
        1,
        -1,
        QtCore.QModelIndex(),
    )
    assert not model.canDropMimeData(
        QtCore.QMimeData(),
        QtCore.Qt.DropAction.MoveAction,
        1,
        -1,
        QtCore.QModelIndex(),
    )

    original = model.order()
    assert model.move_row(0, 1)
    assert model.order() == tuple(reversed(original))
    assert not model.move_row(1, 1)
    assert not model.move_row(-1, 0)
    assert model.reset_order(original)
    assert not model.reset_order(original)
    with pytest.raises(ValueError, match="every provenance block once"):
        model.reset_order(original[:1])

    dialog = _ProvenanceReorderDialog(
        sections=(section,),
    )
    qtbot.addWidget(dialog)
    dialog.show()
    assert not dialog.scope_combo.isVisible()
    assert dialog.list_stack.count() == 1
    assert dialog.current_view.reorder_model.rowCount() == len(section.blocks)
    assert dialog.current_view.move_current(1)
    dialog.reset_order()
    assert dialog.reorder_plan()[section.ref] == original


def test_manager_provenance_reorder_flat_presentation_edge_cases(qtbot) -> None:
    entries = tuple(
        AssignAttrsOperation(attrs={f"value_{index}": index}).derivation_entry()
        for index in range(4)
    )
    blocks = (
        _ProvenanceReorderBlock(
            _ProvenanceOperationBlockRef(0, 1),
            entries,
            tooltip="Stage source details",
        ),
        _ProvenanceReorderBlock(
            _ProvenanceOperationBlockRef(1, 2),
            (),
        ),
        _ProvenanceReorderBlock(
            _ProvenanceOperationBlockRef(2, 5),
            entries[:1],
        ),
    )
    section = _ProvenanceReorderSection(
        _ProvenanceReorderSectionRef(0, 3),
        "Presentation test",
        blocks,
    )
    model = _ProvenanceReorderListModel(section)
    for row in range(model.rowCount()):
        index = model.index(row, 0)
        assert isinstance(
            model.data(index, int(QtCore.Qt.ItemDataRole.DisplayRole)),
            str,
        )
        assert isinstance(
            model.data(index, int(QtCore.Qt.ItemDataRole.ToolTipRole)),
            str,
        )
    assert model.data(model.index(0, 0), 9999) is None
    assert not model.mimeData([QtCore.QModelIndex()]).formats()

    empty_section = _ProvenanceReorderSection(
        _ProvenanceReorderSectionRef(0, 0),
        "Empty",
        (),
    )
    empty_view = _ProvenanceReorderListView(empty_section)
    qtbot.addWidget(empty_view)
    assert not empty_view.currentIndex().isValid()
    empty_view.select_block(None)
    empty_view.select_block(blocks[0].ref)

    single_operation_section = _ProvenanceReorderSection(
        _ProvenanceReorderSectionRef(0, 1),
        "Single operation",
        blocks[:1],
    )
    dialog = _ProvenanceReorderDialog(
        sections=(single_operation_section,),
    )
    qtbot.addWidget(dialog)
    dialog._set_current_scope(-1)

    empty_dialog = _ProvenanceReorderDialog(
        sections=(),
    )
    qtbot.addWidget(empty_dialog)
    assert not empty_dialog.move_up_button.isEnabled()
    assert not empty_dialog.move_down_button.isEnabled()
    with pytest.raises(TypeError, match="current step list"):
        _ = empty_dialog.current_view


def test_manager_provenance_reorder_dialog_is_transactional(
    qtbot,
    accept_dialog,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    source = xr.DataArray(
        [[1.0, 2.0], [3.0, 6.0], [10.0, 20.0]],
        dims=("x", "y"),
        name="scan",
    )
    source.to_netcdf(file_path, engine="h5netcdf")
    spec = _composed_reorder_file_spec(file_path)
    displayed = replay_file_provenance(spec)

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        _add_file_replay_tool(manager, displayed, spec)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        root = manager._tool_graph.root_wrappers[0]
        select_tools(manager, [0])
        manager._update_info()

        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert manager._metadata_reorder_steps_action.isEnabled()

        controller = manager._provenance_edit_controller
        replay_calls = 0
        graph = manager._operations.graph
        original_replay = graph.replay_edit

        def _count_replay(*args, **kwargs):
            nonlocal replay_calls
            replay_calls += 1
            return original_replay(*args, **kwargs)

        monkeypatch.setattr(graph, "replay_edit", _count_replay)
        before_spec = root.provenance_spec
        before_data = root.slicer_area._data.copy(deep=True)

        def _cancel_reordered(dialog: QtWidgets.QDialog) -> None:
            assert isinstance(dialog, _ProvenanceReorderDialog)
            assert dialog.current_view.move_current(1)
            assert dialog.current_view.move_current(1)
            assert replay_calls == 0
            assert root.provenance_spec == before_spec
            xr.testing.assert_identical(root.slicer_area._data, before_data)
            dialog.reject()

        accept_dialog(
            controller.open_reorder_dialog,
            accept_call=_cancel_reordered,
        )
        assert replay_calls == 0
        assert root.provenance_spec == before_spec
        xr.testing.assert_identical(root.slicer_area._data, before_data)

        def _apply_reordered(dialog: QtWidgets.QDialog) -> None:
            assert isinstance(dialog, _ProvenanceReorderDialog)
            assert dialog.current_view.move_current(1)
            assert dialog.current_view.move_current(1)
            assert replay_calls == 0
            dialog.apply_button.click()

        accept_dialog(
            controller.open_reorder_dialog,
            accept_call=_apply_reordered,
        )
        assert replay_calls == 1
        assert root.provenance_spec is not None
        assert [operation.op for operation in root.provenance_spec.operations] == [
            "normalize",
            "assign_attrs",
            "isel",
        ]
        xr.testing.assert_identical(
            root.slicer_area._data,
            replay_file_provenance(root.provenance_spec),
        )

        tree = manager._workspace_controller.saving._to_datatree()
        attrs = tree["0/imagetool"].attrs
        assert "manager_node_provenance_spec" not in attrs
        saved_spec = json.loads(attrs["itool_provenance_spec"])
        assert [step["operation"]["op"] for step in saved_spec["steps"]] == [
            "normalize",
            "assign_attrs",
            "isel",
        ]

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)
        for saved_node in tree.values():
            manager._workspace_controller.loading._load_workspace_node(
                typing.cast("xr.DataTree", saved_node)
            )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        restored = manager._tool_graph.root_wrappers[0]
        assert restored.provenance_spec is not None
        assert [operation.op for operation in restored.provenance_spec.operations] == [
            "normalize",
            "assign_attrs",
            "isel",
        ]
        xr.testing.assert_identical(
            restored.slicer_area._data,
            replay_file_provenance(restored.provenance_spec),
        )


def test_manager_provenance_reorder_failure_keeps_dialog_and_data(
    qtbot,
    accept_dialog,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    source = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        name="scan",
    )
    source.to_netcdf(file_path, engine="h5netcdf")
    spec = _composed_reorder_file_spec(file_path)
    displayed = replay_file_provenance(spec)

    with manager_context() as manager:
        _add_file_replay_tool(manager, displayed, spec)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        root = manager._tool_graph.root_wrappers[0]
        select_tools(manager, [0])
        manager._update_info()
        before_spec = root.provenance_spec
        before_data = root.slicer_area._data.copy(deep=True)
        failures: list[Exception] = []

        def _fail_validation(*_args, **_kwargs) -> None:
            raise ValueError("invalid reordered recipe")

        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_validate_and_replace",
            _fail_validation,
        )
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_failed",
            lambda _title, exc, **_kwargs: failures.append(exc),
        )

        def _apply_invalid(dialog: QtWidgets.QDialog) -> None:
            assert isinstance(dialog, _ProvenanceReorderDialog)
            assert dialog.current_view.move_current(1)
            dialog.apply_button.click()
            assert dialog.isVisible()
            assert dialog.apply_button.isEnabled()
            dialog.reject()

        accept_dialog(
            manager._provenance_edit_controller.open_reorder_dialog,
            accept_call=_apply_invalid,
        )

        assert len(failures) == 1
        assert root.provenance_spec == before_spec
        xr.testing.assert_identical(root.slicer_area._data, before_data)


def test_manager_provenance_reorder_rejects_stale_dialog(
    qtbot,
    accept_dialog,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    file_path = tmp_path / "scan.h5"
    source = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        name="scan",
    )
    source.to_netcdf(file_path, engine="h5netcdf")
    spec = _composed_reorder_file_spec(file_path)
    displayed = replay_file_provenance(spec)

    with manager_context() as manager:
        _add_file_replay_tool(manager, displayed, spec)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        root = manager._tool_graph.root_wrappers[0]
        select_tools(manager, [0])
        manager._update_info()
        apply_calls = 0
        messages: list[str] = []

        def _record_apply(*_args, **_kwargs) -> None:
            nonlocal apply_calls
            apply_calls += 1

        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_validate_and_replace",
            _record_apply,
        )
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "information",
            lambda _parent, _title, text: messages.append(text),
        )

        replacement = displayed + 10.0

        def _apply_after_data_change(dialog: QtWidgets.QDialog) -> None:
            assert isinstance(dialog, _ProvenanceReorderDialog)
            assert dialog.current_view.move_current(1)
            publish_legacy_result(
                root,
                replacement,
                spec,
                replay_source_data=None,
            )
            dialog.apply_button.click()
            assert dialog.isVisible()
            dialog.reject()

        accept_dialog(
            manager._provenance_edit_controller.open_reorder_dialog,
            accept_call=_apply_after_data_change,
        )

        assert apply_calls == 0
        assert len(messages) == 1
        assert root.provenance_spec == spec
        xr.testing.assert_identical(root.slicer_area._data, replacement)


def test_manager_provenance_unresolved_script_prefix_blocks_structured_edit(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape((2, 3)),
        dims=("x", "y"),
        name="scan",
    )
    spec = script(
        ScriptCodeOperation(label="Copy source", code="derived = data"),
        QSelAggregationOperation(dims=("x",), func="mean"),
        start_label="Run script",
        active_name="derived",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        tool = itool(data.qsel.mean("x"), manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(tool, show=False, provenance_spec=spec)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        select_tools(manager, [0])
        manager._update_info()
        select_calculations(manager, -1)
        row = manager._selected_derivation_row()
        assert row is not None
        assert row.edit_ref is not None

        editable, _reason = manager._provenance_edit_controller.can_edit_row(row)
        assert not editable


def test_manager_provenance_script_structured_row_can_revert(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(3 * 4 * 2 * 2, dtype=float).reshape((3, 4, 2, 2)),
        dims=("x", "y", "z", "w"),
        coords={
            "x": [0.0, 1.0, 2.0],
            "y": np.arange(4),
            "z": [0.0, 1.0],
            "w": [0.0, 1.0],
        },
        name="scan",
    )
    file_path = tmp_path / "scan.h5"
    data.to_netcdf(file_path, engine="h5netcdf")
    file_spec = _manager_replay_file_spec(file_path)
    spec = script(
        ScriptCodeOperation(
            label="Use source",
            code="derived = source.copy()",
        ),
        QSelAggregationOperation(dims=("x",), func="mean"),
        IselOperation(kwargs={"y": 0}),
        start_label="Run script",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="source",
                label="Recorded source",
                provenance_spec=file_spec,
            ),
        ),
    )
    initial = replay_script_provenance(spec, {}, authorize=_authorize_execution)

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        tool = itool(initial, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(tool, show=False, provenance_spec=spec)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        root = manager._tool_graph.root_wrappers[0]
        select_tools(manager, [0])
        manager._update_info()
        rows = root.derivation_display_rows
        aggregate_row = next(
            row
            for row in rows
            if row.replay_ref == _ProvenanceStepRef("operation", operation_index=1)
        )
        aggregate_item = None
        for item in metadata_items(manager.metadata_derivation_list, expand=False):
            if (
                item is not None
                and item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
                == aggregate_row
            ):
                aggregate_item = item
                break
        assert aggregate_item is not None
        select_metadata_items(manager, [aggregate_item])
        row = manager._selected_derivation_row()
        assert row is not None

        revertible, _reason = manager._provenance_edit_controller.can_revert_row(row)
        assert revertible

        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_confirm_revert",
            lambda: True,
        )
        manager._revert_selected_derivation_step()

        assert root.provenance_spec is not None
        assert [operation.op for operation in root.provenance_spec.operations] == [
            "script_code",
            "qsel_aggregate",
        ]
        xr.testing.assert_identical(
            tool.slicer_area._data.rename(None),
            data.qsel.mean("x").rename(None),
        )


def test_manager_provenance_structured_operation_edit_accept_and_cancel(
    qtbot,
    accept_dialog,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(24, dtype=float).reshape((3, 4, 2)),
        dims=("x", "y", "z"),
        coords={"x": [0.0, 1.0, 2.0], "y": np.arange(4), "z": [0.0, 1.0]},
        name="scan",
    )
    file_path = tmp_path / "scan.h5"
    data.to_netcdf(file_path, engine="h5netcdf")
    spec = _manager_replay_file_spec(
        file_path,
        QSelAggregationOperation(dims=("y",), func="mean"),
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        tool = _add_file_replay_tool(
            manager,
            replay_file_provenance(spec),
            spec,
        )
        root = manager._tool_graph.root_wrappers[0]

        select_tools(manager, [0])
        manager._update_info()
        select_metadata_rows(manager, [1])
        row = manager._selected_derivation_row()
        assert row is not None
        assert manager._provenance_edit_controller.can_edit_row(row)[0]

        before_spec = root.provenance_spec
        before_data = tool.slicer_area._data.copy(deep=True)
        accept_dialog(
            manager._edit_selected_derivation_step,
            accept_call=lambda dialog: dialog.reject(),
        )
        assert root.provenance_spec == before_spec
        xr.testing.assert_identical(tool.slicer_area._data, before_data)

        def _edit_aggregate(dialog: QtWidgets.QDialog) -> None:
            _set_aggregate(dialog, dims=("x",), func="sum")

        accept_dialog(manager._edit_selected_derivation_step, pre_call=_edit_aggregate)

        assert root.provenance_spec is not None
        assert root.provenance_spec.operations == (
            QSelAggregationOperation(dims=("x",), func="sum"),
        )
        xr.testing.assert_identical(
            tool.slicer_area._data.rename(None),
            data.qsel.sum("x").rename(None),
        )


def test_manager_provenance_script_derived_structured_step_is_editable(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(24, dtype=float).reshape((3, 4, 2)),
        dims=("x", "y", "z"),
        coords={"x": [0.0, 1.0, 2.0], "y": np.arange(4), "z": [0.0, 1.0]},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        input_tool = typing.cast(
            "erlab.interactive.imagetool.ImageTool",
            itool(data, manager=False, execute=False),
        )
        manager.add_imagetool(input_tool, show=False)
        input_node = manager._tool_graph.root_wrappers[0]
        derived_data = (data + 1.0).qsel.mean("y")
        spec = script(
            ScriptCodeOperation(
                label="Evaluate console expression",
                code="derived = data_0 + 1.0",
            ),
            QSelAggregationOperation(dims=("y",), func="mean"),
            start_label="Run ImageTool manager console code",
            active_name="derived",
            script_inputs=(
                ScriptInput(
                    name="data_0",
                    label="ImageTool 0: scan",
                    node_uid=input_node.uid,
                    node_snapshot_token=input_node.snapshot_token,
                ),
            ),
        )
        derived_tool = typing.cast(
            "erlab.interactive.imagetool.ImageTool",
            itool(derived_data, manager=False, execute=False),
        )
        manager.add_imagetool(derived_tool, show=False, provenance_spec=spec)
        derived_node = manager._tool_graph.root_wrappers[1]

        select_tools(manager, [1])
        manager._update_info()
        script_code_row, structured_row = spec.display_rows()[2:]
        assert manager._provenance_edit_controller.can_edit_row(script_code_row) == (
            True,
            "",
        )
        assert manager._provenance_edit_controller.can_edit_row(structured_row) == (
            True,
            "",
        )
        select_calculations(manager, -1)

        def _edit_aggregate(dialog: QtWidgets.QDialog) -> None:
            _set_aggregate(dialog, dims=("x",), func="sum")

        accept_dialog(manager._edit_selected_derivation_step, pre_call=_edit_aggregate)

        assert derived_node.provenance_spec is not None
        assert derived_node.provenance_spec.operations == (
            ScriptCodeOperation(
                label="Evaluate console expression",
                code="derived = data_0 + 1.0",
            ),
            QSelAggregationOperation(dims=("x",), func="sum"),
        )
        xr.testing.assert_identical(
            derived_tool.slicer_area._data.rename(None),
            (data + 1.0).qsel.sum("x").rename(None),
        )


@pytest.mark.parametrize("missing_script_input", [False, True])
def test_manager_provenance_active_filter_edit_accept_and_cancel(
    qtbot,
    accept_dialog,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    missing_script_input: bool,
) -> None:
    data = xr.DataArray(
        np.arange(24, dtype=float).reshape((3, 4, 2)) + 1.0,
        dims=("x", "y", "z"),
        coords={"x": [0.0, 1.0, 2.0], "y": np.arange(4), "z": [0.0, 1.0]},
        name="scan",
    )
    file_path = tmp_path / "scan.h5"
    data.to_netcdf(file_path, engine="h5netcdf")
    spec = (
        script(
            start_label="Use input",
            active_name="data",
            primary_input="data",
            script_inputs=(ScriptInput(name="data", node_uid="missing"),),
        )
        if missing_script_input
        else _manager_replay_file_spec(file_path)
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        tool = _add_file_replay_tool(manager, data, spec)
        if missing_script_input:
            assert manager._provenance_edit_controller._program_problem(
                manager._node_for_target(0), spec
            )
        operation = NormalizeOperation(dims=("x",), mode="area")
        tool.slicer_area.apply_filter_operation(operation, emit_edited=True)

        select_tools(manager, [0])
        manager._update_info()
        select_calculations(manager, -1)
        row = manager._selected_derivation_row()
        assert row is not None
        assert manager._provenance_edit_controller.can_edit_row(row)[0]

        before_source = tool.slicer_area._data.copy(deep=True)
        before_filter = tool.slicer_area._accepted_filter_provenance_operation
        accept_dialog(
            manager._edit_selected_derivation_step,
            accept_call=lambda dialog: dialog.reject(),
        )
        xr.testing.assert_identical(tool.slicer_area._data, before_source)
        assert tool.slicer_area._accepted_filter_provenance_operation == before_filter

        def _edit_filter(dialog: QtWidgets.QDialog) -> None:
            for check in dialog.dim_checks.values():  # type: ignore[attr-defined]
                check.setChecked(False)
            dialog.dim_checks["y"].setChecked(True)  # type: ignore[attr-defined]
            dialog.opts[2].setChecked(True)  # type: ignore[attr-defined]

        accept_dialog(manager._edit_selected_derivation_step, pre_call=_edit_filter)

        assert tool.slicer_area._accepted_filter_provenance_operation == (
            NormalizeOperation(dims=("y",), mode="min")
        )
        xr.testing.assert_identical(tool.slicer_area._data, before_source)


def test_manager_provenance_edit_rejects_incompatible_downstream_and_reverts(
    qtbot,
    accept_dialog,
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(48, dtype=float).reshape((3, 4, 2, 2)) + 1.0,
        dims=("x", "y", "z", "w"),
        coords={
            "x": [1.0, 2.0, 4.0],
            "y": np.arange(4),
            "z": [0.0, 1.0],
            "w": [0.0, 1.0],
        },
        name="scan",
    )
    file_path = tmp_path / "scan.h5"
    data.to_netcdf(file_path, engine="h5netcdf")
    spec = _manager_replay_file_spec(
        file_path,
        QSelAggregationOperation(dims=("x",), func="mean"),
        IselOperation(kwargs={"y": 0}),
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        initial = replay_file_provenance(spec)
        tool = _add_file_replay_tool(manager, initial, spec)
        root = manager._tool_graph.root_wrappers[0]

        select_tools(manager, [0])
        manager._update_info()
        select_metadata_rows(manager, [1])

        before_spec = root.provenance_spec
        before_data = tool.slicer_area._data.copy(deep=True)
        failures: list[tuple[str, Exception]] = []
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_failed",
            lambda title, exc: failures.append((title, exc)),
        )
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_edited_native_operations",
            lambda *_args, **_kwargs: [
                QSelAggregationOperation(dims=("y",), func="mean")
            ],
        )

        manager._edit_selected_derivation_step()
        assert failures
        assert root.provenance_spec == before_spec
        xr.testing.assert_identical(tool.slicer_area._data, before_data)

        accept_dialog(manager._revert_selected_derivation_step)
        assert root.provenance_spec == before_spec
        xr.testing.assert_identical(tool.slicer_area._data, before_data)

        def _confirm_revert(dialog: QtWidgets.QDialog) -> None:
            button = typing.cast(
                "QtWidgets.QMessageBox",
                dialog,
            ).button(QtWidgets.QMessageBox.StandardButton.Yes)
            assert button is not None
            button.click()

        accept_dialog(
            manager._revert_selected_derivation_step,
            accept_call=_confirm_revert,
        )

        assert root.provenance_spec is not None
        assert root.provenance_spec.operations == (
            QSelAggregationOperation(dims=("x",), func="mean"),
        )
        xr.testing.assert_identical(
            tool.slicer_area._data.rename(None),
            data.qsel.mean("x").rename(None),
        )


def test_source_label_tracks_live_uid_after_reindex(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = itool(test_data, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(tool, show=False, index=7)
        node = manager._tool_graph.root_wrappers[7]
        source = ScriptInput(name="data", label="ImageTool 99", node_uid=node.uid)
        panel = manager._details_panel
        assert manager_source_labels.script_input_source_label(manager, source) == (
            "ImageTool 7"
        )
        assert panel._script_input_row_label(source) == ("Use data from ImageTool 7")
        manager.reindex()
        assert manager_source_labels.script_input_source_label(manager, source) == (
            "ImageTool 0"
        )
        assert panel._script_input_row_label(source) == ("Use data from ImageTool 0")
        manager.remove_imagetool(0)
        assert manager_source_labels.script_input_source_label(manager, source) == (
            "Missing"
        )
        assert panel._script_input_row_label(source) == ("Missing")


@pytest.mark.parametrize("retained", [False, True])
def test_source_label_closed_input_retention(retained: bool) -> None:
    manager = types.SimpleNamespace(_tool_graph=types.SimpleNamespace(nodes={}))
    source = ScriptInput(name="shift", label="ImageTool 42", node_uid="closed")
    resolved = []

    def retained_input(item: ScriptInput) -> bool:
        resolved.append(item)
        return retained

    assert manager_source_labels.script_input_source_label(
        manager, source, retained_input_resolver=retained_input
    ) == ("Saved" if retained else "Missing")
    assert resolved == [source]


@pytest.mark.parametrize("node_uid", [None, "closed"])
def test_source_label_nested_recorded_file_without_disk_access(
    node_uid: str | None, monkeypatch
) -> None:
    manager = types.SimpleNamespace(
        _tool_graph=types.SimpleNamespace(nodes={}),
        _provenance_revisions=_ProvenanceRevisionStore(),
    )
    file_spec = _manager_replay_file_spec(pathlib.Path("/absent/source/scan.h5"))
    nested = script(
        start_label="Run script",
        active_name="result",
        script_inputs=(
            ScriptInput(name="raw", provenance_spec=file_spec.model_dump(mode="json")),
        ),
    )
    source = ScriptInput(
        name="data",
        label="ImageTool 42",
        node_uid=node_uid,
        provenance_spec=nested.model_dump(mode="json"),
    )

    def unexpected_disk_access(*args, **kwargs):
        pytest.fail("Source label resolution must not inspect the filesystem")

    monkeypatch.setattr(pathlib.Path, "exists", unexpected_disk_access)
    assert (
        manager_source_labels.script_input_source_label(
            manager, source, retained_input_resolver=lambda item: True
        )
        == "scan.h5"
    )


def test_source_label_revision_cycle() -> None:
    store = _ProvenanceRevisionStore()
    manager = types.SimpleNamespace(
        _tool_graph=types.SimpleNamespace(nodes={}), _provenance_revisions=store
    )
    source = ScriptInput(name="data", revision_id="loop")
    store.add(
        spec=script(start_label="Cycle", script_inputs=(source,)), revision_id="loop"
    )
    assert manager_source_labels.script_input_source_label(manager, source) == "Missing"


def test_source_label_live_managed_tool() -> None:
    node = types.SimpleNamespace(
        is_imagetool=False, type_badge_text="FitTool", name="fit"
    )
    manager = types.SimpleNamespace(
        _tool_graph=types.SimpleNamespace(
            nodes={"live": node}, node_path=lambda _node: (5, 1)
        )
    )
    source = ScriptInput(name="data", label="Old FitTool title", node_uid="live")
    assert manager_source_labels.script_input_source_label(manager, source) == "FitTool"
    node.is_imagetool = True
    assert manager_source_labels.script_input_source_label(manager, source) == (
        "ImageTool 5.1"
    )


@pytest.mark.parametrize("retained", [False, True])
def test_details_closed_source_label_has_no_historical_number(retained: bool) -> None:
    manager = types.SimpleNamespace(
        _provenance_revisions=_ProvenanceRevisionStore(),
        _tool_graph=types.SimpleNamespace(nodes={}),
        _lineage_controller=types.SimpleNamespace(
            _has_recorded_script_input=lambda item: retained
        ),
    )
    panel = manager_details_panel._DetailsPanelController(manager)
    source = ScriptInput(name="shift", label="ImageTool 42", node_uid="closed")
    assert panel._script_input_row_label(source) == (
        "Use shift from Saved" if retained else "Missing"
    )
    source = source.model_copy(
        update={
            "node_uid": None,
            "provenance_spec": _manager_replay_file_spec(
                pathlib.Path("/recorded/shift.h5")
            ).model_dump(mode="json"),
        }
    )
    assert panel._script_input_row_label(source) == ("Use shift from shift.h5")


@pytest.mark.parametrize("available", [False, True])
def test_details_source_menu_opens_exact_selected_input(qtbot, available: bool) -> None:
    tree = QtWidgets.QTreeWidget()
    qtbot.addWidget(tree)
    tree.addTopLevelItem(QtWidgets.QTreeWidgetItem(["Source"]))
    row = _ProvenanceDisplayRow(
        DerivationEntry("Use data from Saved", None, False),
        replay_ref=_ProvenanceStepRef("script_input", script_input_index=0),
    )
    checked = []
    opened = []

    def can_open_input(selected):
        checked.append(selected)
        return available, "" if available else "The exact input is unavailable."

    controller = types.SimpleNamespace(
        can_open_input_row=can_open_input,
        open_input_row=opened.append,
        can_edit_rows=lambda rows: (False, ""),
        can_revert_rows=lambda rows: (False, ""),
        can_delete_rows=lambda rows: (False, ""),
        can_reorder_steps=lambda: (False, ""),
        can_paste_steps=lambda steps: (False, ""),
    )
    manager = types.SimpleNamespace(
        metadata_derivation_list=tree,
        _provenance_edit_controller=controller,
        _selected_derivation_target_rows=lambda: (("owner", row),),
        _selected_derivation_items=list,
    )
    for name in (
        "edit_step",
        "reorder_steps",
        "revert_step",
        "delete_step",
        "copy_selected",
        "paste_steps",
        "copy_full",
    ):
        setattr(manager, f"_metadata_{name}_action", QtGui.QAction(name, tree))
    panel = manager_details_panel._DetailsPanelController(manager)
    menu = panel._build_metadata_derivation_menu()
    assert menu is not None
    action = next(action for action in menu.actions() if action.data() == "open_input")
    assert action.isEnabled() is available
    assert checked == [row]
    if available:
        assert menu.defaultAction() is action
        action.trigger()
        assert opened == [row]
    else:
        assert action.toolTip() == "The exact input is unavailable."
        assert not opened


@pytest.mark.parametrize("primary", [None, "shift"])
@pytest.mark.parametrize("retained", [False, True])
def test_source_label_generic_merge_uses_only_primary_file(primary, retained) -> None:
    manager = types.SimpleNamespace(
        _tool_graph=types.SimpleNamespace(nodes={}),
        _provenance_revisions=_ProvenanceRevisionStore(),
    )
    inputs = tuple(
        ScriptInput(
            name=name,
            provenance_spec=_manager_replay_file_spec(
                pathlib.Path(f"/recorded/{name}.h5")
            ).model_dump(mode="json"),
        )
        for name in ("data", "shift")
    )
    spec = script(
        start_label="Merge",
        active_name="result",
        script_inputs=inputs,
        primary_input=primary,
    )
    source = ScriptInput(name="result", provenance_spec=spec.model_dump(mode="json"))
    label = manager_source_labels.script_input_source_label(
        manager, source, retained_input_resolver=lambda item: retained
    )
    assert label == ("shift.h5" if primary else "Saved" if retained else "Missing")


@pytest.fixture
def interpolation_tools(manager_context):
    raw = _provenance_paste_test_data("sample scan").isel(z=0, drop=True)
    grid = raw.isel(x=[0, 2], y=[0, 2]).rename("target grid")
    with manager_context() as manager:
        for array in (raw, grid):
            manager.add_imagetool(
                itool(array, manager=False, execute=False), show=False
            )
        yield manager, manager._node_for_target(0), manager._node_for_target(1)


def _managed_interpolation_dialog(qtbot, source, target, placement="nest"):
    dialog = InterpolationDialog(source.slicer_area)
    qtbot.addWidget(dialog)
    dialog.target_tabs.setCurrentIndex(1)
    dialog.target_tool_selector.set_current_uid(target.uid)
    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData(placement)
    )
    return dialog


@pytest.mark.parametrize("reopen", [False, True])
def test_refresh_interpolation_from_a_stale_source_linked_child(
    qtbot, interpolation_tools, monkeypatch, tmp_path, reopen
):
    manager, source, grid = interpolation_tools
    original = source.slicer_area.displayed_data
    raw_grid = grid.slicer_area.displayed_data
    child_uid = manager.add_imagetool_child(
        itool(original.copy(), manager=False, execute=False),
        source.index,
        show=False,
        source_spec=full_data(),
        source_auto_update=False,
    )
    child = manager._child_node(child_uid)
    _managed_interpolation_dialog(qtbot, child, grid).accept()
    result = manager._child_node(child._childtool_indices[-1])
    if reopen:
        child.hide()
        path = tmp_path / "linked.itws"
        manager._workspace_controller.saving._save_workspace_document(path)
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        manager.get_imagetool(0)
        source = manager._node_for_target(0)
        child = manager._child_node(child_uid)
        result = manager._child_node(child._childtool_indices[-1])
        assert child.imagetool is None
    graph = manager._operations.graph
    before = graph.current_revision(result.uid)
    result._set_source_auto_update(True)

    changed = (original + 100).rename(original.name)
    # The child can accept these axes, but the downstream grid needs x and y.
    source.slicer_area.replace_source_data(changed.rename({"x": "u", "y": "v"}))
    qtbot.wait_until(lambda: child.source_state == "stale")
    assert result.source_state == "stale"
    assert graph.auto_blockers(result.uid) == {child_uid}
    assert graph.current_revision(result.uid) == before
    child_before = graph.current_revision(child_uid)
    with monkeypatch.context() as failed:
        error = Mock()
        failed.setattr(erlab.interactive.utils.MessageDialog, "critical", error)
        assert not manager._operations.update(result.uid)
        error.assert_called_once()
    assert graph.current_revision(child_uid) == child_before
    assert graph.current_revision(result.uid) == before
    assert child.source_state == result.source_state == "stale"
    assert graph.auto_blockers(result.uid) == {child_uid}
    source.slicer_area.replace_source_data(changed)
    manager._set_metadata_node(result)
    manager.metadata_provenance_page.update_button.click()
    assert child.source_state == result.source_state == "fresh"
    xr.testing.assert_identical(
        result.slicer_area.displayed_data, changed.interp_like(raw_grid)
    )

    before_auto = graph.current_revision(result.uid)
    child._set_source_auto_update(True)
    newest = (changed + 1).rename(changed.name)
    source.slicer_area.replace_source_data(newest)
    qtbot.wait_until(lambda: graph.current_revision(result.uid) != before_auto)
    assert child.source_state == result.source_state == "fresh"
    xr.testing.assert_identical(
        result.slicer_area.displayed_data, newest.interp_like(raw_grid)
    )


@pytest.mark.parametrize(
    ("mode", "interpolate"),
    [
        ("replace", True),
        ("replace", False),
        ("paste", True),
        ("paste", False),
        ("native_paste", False),
    ],
)
def test_bound_replacement_keeps_slice(
    qtbot, manager_context, monkeypatch, tmp_path, mode, interpolate
):
    scan = xr.DataArray(
        10.0 + np.arange(30.0).reshape(2, 3, 5),
        dims=("z", "x", "eV"),
        coords={"z": np.arange(2), "x": np.arange(3), "eV": np.arange(5.0)},
        name="scan",
    )
    selected = scan.isel(z=1)
    grid = selected.isel(eV=[0, 2, 4]).rename("grid")
    offsets = xr.DataArray([0.0, 1.0, -1.0], dims="x", coords={"x": scan.x})
    reference = grid if interpolate else offsets

    def expected(data):
        cut = data.isel(z=1)
        if interpolate:
            return (cut - cut.min("x")).interp_like(grid)
        return erlab.analysis.transform.shift(cut, -offsets, along="eV")

    with manager_context() as manager:
        for array in (scan, reference):
            manager.add_imagetool(
                itool(array, manager=False, execute=False), show=False
            )
        source = manager._node_for_target(0)
        target = manager._node_for_target(1)
        # Parent selection uses its displayed data even though Shift reads
        # the child's source before the child's own display filter.
        source.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("eV",), mode="min")
        )
        displayed = scan - scan.min("eV")
        selection = IselOperation(kwargs={"z": 1})
        if mode == "native_paste":
            dialog = SelectionDialog(source.slicer_area)
            qtbot.addWidget(dialog)
            dialog.restore_transform_operation(selection)
            dialog.launch_mode_combo.setCurrentIndex(
                dialog.launch_mode_combo.findData("nest")
            )
            dialog.accept()
            (uid,) = source._childtool_indices
        else:
            uid = manager.add_imagetool_child(
                itool(displayed.isel(z=1), manager=False, execute=False),
                source.index,
                show=False,
                source_spec=public_data(selection),
                source_auto_update=mode == "replace",
            )
        child = manager._child_node(uid)
        auto = child.source_auto_update
        child.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min")
        )
        placement = "replace" if mode == "replace" else "nest"
        if interpolate:
            dialog = _managed_interpolation_dialog(qtbot, child, target, placement)
        else:
            dialog = ShiftDialog(child.slicer_area)
            qtbot.addWidget(dialog)
            dialog.shift_source_combo.setCurrentIndex(
                dialog.shift_source_combo.findData(dialog._SOURCE_MANAGER)
            )
            dialog.shift_tool_selector.set_current_uid(target.uid)
            dialog.launch_mode_combo.setCurrentIndex(
                dialog.launch_mode_combo.findData(placement)
            )
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        if placement == "nest":
            (result_uid,) = child._childtool_indices
            select_child_tool(manager, result_uid)
            manager._update_info(uid=result_uid)
            tree = manager.metadata_derivation_list
            (index,) = [
                index
                for index, item in enumerate(metadata_items(tree))
                if (
                    row := item.data(
                        0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE
                    )
                )
                and row.edit_ref is not None
                and not row.script_input_path
            ]
            select_metadata_rows(manager, [index])
            manager._copy_selected_derivation_code()
            if mode == "paste":
                child.hide()
                saved = tmp_path / "pending-slice.itws"
                controller = manager._workspace_controller
                controller.saving._save_workspace_document(saved)
                assert controller.loading._load_workspace_file(
                    saved, replace=True, associate=True, mark_dirty=False, select=False
                )
                child = manager._child_node(uid)
                assert child.imagetool is None
            manager.tree_view.clearSelection()
            select_child_tool(manager, uid)
            manager._update_info(uid=uid)
            if mode == "paste":
                assert child.imagetool is None

            def fail_paste(_title, error, **kwargs):
                raise error

            monkeypatch.setattr(
                manager._provenance_edit_controller, "_show_failed", fail_paste
            )
            manager._paste_provenance_steps_from_clipboard()
        name = "interpolated" if interpolate else "shifted"
        xr.testing.assert_identical(
            child.slicer_area.displayed_data, expected(displayed)
        )
        with monkeypatch.context() as initial:
            _assert_transform_copy(manager, child, name, expected(displayed), initial)
        graph = manager._operations.graph
        assert graph.has_recipe(uid)
        assert graph.followed_entries(uid) == {source.uid, target.uid}
        assert child.source_auto_update == auto
        assert not child.has_source_binding

        path = tmp_path / "legacy-slice.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        manager.get_imagetool(uid)
        child = manager._child_node(uid)
        assert child.source_auto_update == auto
        changed = (scan**2).rename("scan")
        manager.get_imagetool(0).slicer_area.replace_source_data(changed)
        if auto:
            qtbot.wait_until(lambda: child.source_state == "fresh")
        else:
            assert child.source_state == "stale"
            manager._set_metadata_node(child)
            manager.metadata_provenance_page.update_button.click()
            assert child.source_state == "fresh"
        xr.testing.assert_identical(child.slicer_area.displayed_data, expected(changed))
        # A second Paste after reopening must still know which input to read.
        primary = child.provenance_spec.replay_inputs[0]
        assert primary.data_role == ("displayed" if interpolate else "source")
        _assert_transform_copy(manager, child, name, expected(changed), monkeypatch)


@pytest.mark.parametrize(
    "change", ["before", "during", "during_selection", "extension"]
)
def test_bound_replacement_rejects_unconfirmed_history(
    qtbot, interpolation_tools, monkeypatch, change
):
    from erlab._provenance._operations import (
        ExtensionRoutineOperation,
        InterpolationFromInputOperation,
    )

    manager, source, grid = interpolation_tools
    original = source.slicer_area.displayed_data.copy()
    spec = full_data()
    if change == "during_selection":
        spec = public_data(IselOperation(kwargs={"x": slice(None)}))
    if change == "extension":
        spec = full_data(
            ExtensionRoutineOperation(
                script_name="lab.py",
                source_hash="a" * 64,
                routine_id="scale",
                routine_name="Scale",
                parameters={"scale": 1.0},
            )
        )
    uid = manager.add_imagetool_child(
        itool(original.copy(), manager=False, execute=False),
        source.index,
        show=False,
        source_spec=spec,
        source_auto_update=False,
    )
    child = manager._child_node(uid)
    dialog = _managed_interpolation_dialog(qtbot, child, grid, "replace")
    changed = (original + 100).rename(original.name)
    if change == "before":
        source.slicer_area.replace_source_data(changed)
    elif change in {"during", "during_selection"}:
        evaluate = InterpolationFromInputOperation.evaluate

        def change_parent(operation, operands):
            source.slicer_area.replace_source_data(changed)
            return evaluate(operation, operands)

        monkeypatch.setattr(InterpolationFromInputOperation, "evaluate", change_parent)
    warning = Mock()
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", warning)
    dialog.accept()
    warning.assert_called_once()
    assert child.source_spec == spec
    assert not manager._operations.graph.has_recipe(uid)
    xr.testing.assert_identical(child.current_source_data(), original)
    if change == "extension":
        assert child.source_state == "fresh"
        return
    assert child.source_state == "stale"
    assert child.manager._operations.update(child.uid)
    xr.testing.assert_identical(child.current_source_data(), changed)


def _open_legacy_slice(qtbot, manager, path, *, auto):
    from erlab.interactive.imagetool.manager._io import _MultiFileHandler

    scan = xr.DataArray(
        np.arange(24.0).reshape(2, 3, 4),
        dims=("z", "x", "y"),
        coords={"z": np.arange(2), "x": np.arange(3.0), "y": np.arange(4.0)},
        name="scan",
    )
    changed = (scan * 2).assign_coords(x=[0.0, 1.5, 3.0]).rename("scan")
    scan.to_netcdf(path, engine="h5netcdf")
    handler = _MultiFileHandler(
        manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
    )
    with qtbot.waitSignal(handler.sigFinished):
        handler.start()
    source = manager._node_for_target(0)
    uid = manager.add_imagetool_child(
        itool(scan.isel(z=1), manager=False, execute=False),
        source.index,
        show=False,
        source_spec=public_data(IselOperation(kwargs={"z": 1})),
        source_auto_update=auto,
    )
    return source, manager._child_node(uid), scan, changed


@pytest.mark.parametrize("choice", ["replace", "new", "cancel"])
def test_grouped_reload_through_legacy_slice(
    qtbot, manager_context, tmp_path, monkeypatch, choice
):
    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        source, child, scan, changed = _open_legacy_slice(
            qtbot, manager, path, auto=False
        )
        grid = scan.isel(z=1, x=[0, 2]).rename("grid")
        manager.add_imagetool(itool(grid, manager=False, execute=False), show=False)
        _managed_interpolation_dialog(
            qtbot, child, manager._node_for_target(1), "detach"
        ).accept()
        result = manager._node_for_target(2)
        root = QtCore.QModelIndex()
        assert manager.tree_view._model._apply_moves(None, [(2, 0)], root, root)
        select_tools(manager, [source.index, result.index])
        assert manager.tree_view.selected_imagetool_indices == [2, 0]

        prompt = Mock(return_value=choice)
        monkeypatch.setattr(
            manager._lineage_controller, "_prompt_incompatible_reload_commit", prompt
        )
        temporary = tmp_path / "new.h5"
        changed.to_netcdf(temporary, engine="h5netcdf")
        temporary.replace(path)
        monkeypatch.setattr(
            manager._operations.graph,
            "_update_failed",
            lambda exc: pytest.fail(str(exc)),
        )
        manager.reload_selected()

        prompt.assert_called_once()
        assert manager.ntools == (4 if choice == "new" else 3)
        expected = changed if choice == "replace" else scan
        xr.testing.assert_identical(source.current_source_data(), expected)
        xr.testing.assert_identical(child.current_source_data(), expected.isel(z=1))
        xr.testing.assert_identical(
            result.current_source_data(), expected.isel(z=1).interp_like(grid)
        )
        assert child.source_state == result.source_state == "fresh"
        if choice == "new":
            xr.testing.assert_identical(
                manager._node_for_target(3).current_source_data(), changed
            )


def test_selected_slice_failure_keeps_file_revision(
    qtbot, manager_context, tmp_path, monkeypatch
):
    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        source, child, scan, changed = _open_legacy_slice(
            qtbot, manager, path, auto=False
        )
        graph = manager._operations.graph
        previous = graph.current_revision(source.uid)
        select_child_tool(manager, child.uid)
        replacement = tmp_path / "new.h5"
        # The new scan no longer contains the selected z index.
        changed.isel(z=[0]).to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        prompt = Mock(return_value="replace")
        error = Mock()
        monkeypatch.setattr(
            manager._lineage_controller, "_prompt_incompatible_reload_commit", prompt
        )
        monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", error)
        manager.reload_selected()
        error.assert_called_once()
        prompt.assert_not_called()
        assert graph.current_revision(source.uid) == previous
        xr.testing.assert_identical(source.current_source_data(), scan)
        xr.testing.assert_identical(child.current_source_data(), scan.isel(z=1))

        changed.to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        manager.reload_selected()
        prompt.assert_called_once()
        xr.testing.assert_identical(source.current_source_data(), changed)
        xr.testing.assert_identical(child.current_source_data(), changed.isel(z=1))


@pytest.mark.parametrize("auto", [False, True])
def test_reload_result_through_legacy_slice_is_atomic(
    qtbot, manager_context, tmp_path, monkeypatch, auto
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        source, child, scan, changed = _open_legacy_slice(
            qtbot, manager, path, auto=auto
        )
        child.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min")
        )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0].children[0] + 5)
        result = manager._node_for_target(1)
        graph = manager._operations.graph
        rows = (source, child, result)

        def revisions():
            return [
                (graph.current_revision(row.uid), row.snapshot_token) for row in rows
            ]

        def check_values(data):
            cut = data.isel(z=1)
            filtered = cut - cut.min("x")
            xr.testing.assert_identical(source.current_source_data(), data)
            xr.testing.assert_identical(child.slicer_area.displayed_data, filtered)
            xr.testing.assert_identical(result.slicer_area.displayed_data, filtered + 5)
            assert all(row.source_state == "fresh" for row in rows)
            assert child.source_auto_update == auto

        check_values(scan)
        before = revisions()
        temporary = tmp_path / "new.h5"
        changed.to_netcdf(temporary, engine="h5netcdf")
        temporary.replace(path)
        choices = []

        def decide(updates):
            choices.append((set(updates), revisions()))
            return "cancel" if result.uid in updates else "replace"

        lineage = manager._lineage_controller
        with monkeypatch.context() as cancel:
            cancel.setattr(lineage, "_choose_reload_commit", decide)
            assert not manager._operations.update(result.uid, reload=True)
        assert revisions() == before
        assert choices == [({row.uid for row in rows}, before)]
        check_values(scan)

        prompt = Mock(return_value="replace")
        monkeypatch.setattr(lineage, "_prompt_incompatible_reload_commit", prompt)
        assert manager._operations.update(result.uid, reload=True)
        prompt.assert_called_once()
        check_values(changed)


def test_reload_rejects_slice_rebound_while_awaiting_confirmation(
    qtbot, manager_context, tmp_path, monkeypatch
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "scan.h5"
    with manager_context() as manager:
        source, child, scan, changed = _open_legacy_slice(
            qtbot, manager, path, auto=False
        )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0].children[0] + 5)
        result = manager._node_for_target(1)
        child._set_source_state("stale")
        assert child.source_state == result.source_state == "stale"
        graph = manager._operations.graph
        rows = (source, child, result)
        before = [graph.current_revision(row.uid) for row in rows]
        binding_revision = child.provenance_revision
        selection = public_data(IselOperation(kwargs={"z": 0}))
        temporary = tmp_path / "new.h5"
        changed.to_netcdf(temporary, engine="h5netcdf")
        temporary.replace(path)

        def rebind_slice(_resets):
            # Changing only the selection leaves the old data and stale flag intact.
            child.set_source_binding(selection, state="stale")
            return "replace"

        lineage = manager._lineage_controller
        monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", Mock())
        monkeypatch.setattr(lineage, "_prompt_incompatible_reload_commit", rebind_slice)
        committed = manager._operations.update(result.uid, reload=True)
        assert child.source_spec == selection
        assert child.provenance_revision != binding_revision
        assert [graph.current_revision(row.uid) for row in rows] == before
        assert child.source_state == result.source_state == "stale"
        assert not committed
        xr.testing.assert_identical(source.current_source_data(), scan)
        xr.testing.assert_identical(child.current_source_data(), scan.isel(z=1))
        xr.testing.assert_identical(result.current_source_data(), scan.isel(z=1) + 5)

        monkeypatch.setattr(
            lineage, "_prompt_incompatible_reload_commit", Mock(return_value="replace")
        )
        assert manager._operations.update(result.uid, reload=True)
        xr.testing.assert_identical(source.current_source_data(), changed)
        xr.testing.assert_identical(child.current_source_data(), changed.isel(z=0))
        xr.testing.assert_identical(result.current_source_data(), changed.isel(z=0) + 5)
        assert child.source_state == result.source_state == "fresh"


@pytest.mark.parametrize("observed", [False, True])
def test_bound_replacement_keeps_legacy_layout(
    qtbot, interpolation_tools, monkeypatch, observed
):
    manager, source, target = interpolation_tools
    original = source.slicer_area.displayed_data.copy()
    grid = target.slicer_area.displayed_data
    uid = manager.add_imagetool_child(
        itool(original.copy(), manager=False, execute=False),
        source.index,
        show=False,
        source_spec=full_data(),
        source_auto_update=False,
    )
    child = manager._child_node(uid)
    if observed:
        _managed_interpolation_dialog(qtbot, child, target).accept()
    assert (uid in manager._operations.graph) == observed
    child.name = "cut"
    child.slicer_area.transpose_act.trigger()
    _managed_interpolation_dialog(qtbot, child, target, "replace").accept()
    expected = original.rename("cut").interp_like(grid)
    xr.testing.assert_identical(child.current_source_data(), expected)
    assert child.slicer_area.array_slicer.physical_dims == ("y", "x")
    _assert_transform_copy(manager, child, "interpolated", expected, monkeypatch)
    graph = manager._operations.graph
    assert graph.followed_entries(uid) == {source.uid, target.uid}
    changed = (original + 2).rename(original.name)
    source.slicer_area.replace_source_data(changed)
    assert manager._operations.update(uid)
    assert child.slicer_area.array_slicer.physical_dims == ("y", "x")
    xr.testing.assert_identical(
        child.current_source_data(), changed.rename("cut").interp_like(grid)
    )


def test_aggregate_replace_keeps_live_interpolation(qtbot, manager_context):
    scan = _provenance_paste_test_data("scan").assign_coords(z=np.arange(5.0))
    grid = scan.assign_coords(x=[0.0, 0.8, 2.0]).rename("grid")
    with manager_context() as manager:
        for data in (scan, grid):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        source, target = (manager._node_for_target(i) for i in (0, 1))
        _managed_interpolation_dialog(qtbot, source, target).accept()
        (uid,) = source._childtool_indices
        result = manager._node_for_target(uid)
        graph = manager._operations.graph
        graph.set_auto(uid, enabled=True)

        dialog = AggregateDialog(result.slicer_area)
        qtbot.addWidget(dialog)
        _set_aggregate(dialog, dims=("x",), func="mean")
        dialog.launch_mode_combo.setCurrentIndex(
            dialog.launch_mode_combo.findData("replace")
        )
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        xr.testing.assert_identical(
            result.data_for_role("displayed"), scan.interp_like(grid).qsel.mean("x")
        )
        assert graph.followed_entries(uid) == {source.uid, target.uid}
        assert graph.entry(uid).auto

        revision = graph.current_revision(uid)
        updated = (scan + 100).rename(scan.name)
        source.slicer_area.replace_source_data(updated)
        qtbot.wait_until(lambda: graph.current_revision(uid) != revision)
        xr.testing.assert_identical(
            result.data_for_role("displayed"), updated.interp_like(grid).qsel.mean("x")
        )


def _assert_transform_history(manager, revision, output_name=None):
    producer = manager._operations.graph.revision(revision).producer
    history = manager._provenance_revisions.recorded_spec(revision)
    assert history is not None
    assert history.operations == (producer.operation,)
    (item,) = history.replay_inputs
    assert producer.revisions_by_slot() == {item.name: item.revision_id}
    if output_name is not None:
        assert history.active_name == output_name
    return producer


def _assert_transform_copy(manager, result, name, expected, monkeypatch):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    manager._set_metadata_node(result)
    namespace = {}
    copied = []

    def checkpoint(key, _reserved):
        variable = f"input_{len(namespace)}"
        namespace[variable] = ToolsNamespace(manager).checkpoint(key)
        return variable

    monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
    manager._metadata_copy_full_action.trigger()
    (code,) = copied
    exec(code, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace[name], expected)
    return namespace[name]


def _reopen_transform(manager, uid, path):
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    return manager._node_for_target(uid)


@pytest.mark.parametrize("placement", ["nest", "detach", "replace"])
@pytest.mark.parametrize("shift", [True, False])
def test_edge_correction_uses_fitted_polynomial(
    qtbot, manager_context, monkeypatch, tmp_path, gold_fit_res, placement, shift
):
    scan = xr.DataArray(
        np.arange(84.0).reshape(7, 12) ** 2 + 10,
        coords={"alpha": np.linspace(-11, 11, 7), "eV": np.linspace(-0.2, 0.2, 12)},
        dims=("alpha", "eV"),
        name="scan",
        attrs={"sample": "A"},
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        source.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("alpha",), mode="min")
        )
        displayed = source.slicer_area.displayed_data
        expected = erlab.analysis.gold.correct_with_edge(
            displayed, gold_fit_res, shift_coords=shift
        )
        dialog = EdgeCorrectionDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        with pytest.raises(RuntimeError, match="not been loaded"):
            dialog.source_transform_operation()
        monkeypatch.setattr(
            erlab.interactive.utils, "_select_fit_file", lambda **_: None
        )
        assert dialog._validate() == QtWidgets.QDialog.DialogCode.Rejected
        monkeypatch.setattr(
            erlab.interactive.utils,
            "_select_fit_file",
            lambda **_: (gold_fit_res, None),
        )
        assert dialog._validate() == QtWidgets.QDialog.DialogCode.Accepted
        dialog.shift_coord_check.setChecked(shift)
        dialog.launch_mode_combo.setCurrentIndex(
            dialog.launch_mode_combo.findData(placement)
        )
        monkeypatch.setattr(
            dialog, "process_data", lambda *_: pytest.fail("Bypassed the graph")
        )
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        if placement == "nest":
            result = manager._child_node(source._childtool_indices[0])
        elif placement == "detach":
            result = manager._node_for_target(1)
        else:
            result = source
        graph = manager._operations.graph
        uid = result.uid
        recorded = _assert_transform_history(
            manager, graph.source_revision(uid), "corrected"
        )
        assert isinstance(recorded.operation, CorrectWithEdgeOperation)
        assert isinstance(recorded.operation.edge_fit, tuple)
        xr.testing.assert_identical(graph.data(recorded.operands[0][1]), displayed)
        xr.testing.assert_identical(result.slicer_area.displayed_data, expected)
        _assert_transform_copy(manager, result, "corrected", expected, monkeypatch)
        if placement != "nest":
            return

        updated = (
            (scan * 2).assign_coords(alpha=np.linspace(-8, 8, 7)).rename(scan.name)
        )
        source.slicer_area.replace_source_data(updated)
        manager._flush_idle_work(force=True)
        assert graph.is_stale(uid)
        _assert_transform_copy(manager, result, "corrected", expected, monkeypatch)
        result = _reopen_transform(manager, uid, tmp_path / "edge.itws")
        graph = manager._operations.graph
        assert graph.is_stale(uid)
        _assert_transform_copy(manager, result, "corrected", expected, monkeypatch)
        graph.refresh(uid)
        current = manager._node_for_target(0).slicer_area.displayed_data
        refreshed = erlab.analysis.gold.correct_with_edge(
            current, gold_fit_res, shift_coords=shift
        )
        xr.testing.assert_identical(result.slicer_area.displayed_data, refreshed)
        _assert_transform_copy(manager, result, "corrected", refreshed, monkeypatch)


@pytest.fixture
def custom_edge_file(tmp_path, monkeypatch):
    import lmfit
    import xarray_lmfit

    alpha = np.linspace(-1, 1, 9)
    positions = xr.DataArray(0.03 * alpha, coords={"alpha": alpha})
    fit = positions.xlm.modelfit(
        "alpha", model=lmfit.models.ExpressionModel("slope * x"), params={"slope": 0.02}
    )
    path = tmp_path / "edge.h5"
    xarray_lmfit.save_fit(fit, path, engine="h5netcdf")
    monkeypatch.setattr(QtWidgets.QFileDialog, "exec", lambda _: True)
    monkeypatch.setattr(QtWidgets.QFileDialog, "selectedFiles", lambda _: [str(path)])
    review = Mock(return_value=True)
    monkeypatch.setattr(erlab.interactive.utils, "confirm_code_trust", review)
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        Mock(side_effect=AssertionError("Unexpected edge correction error")),
    )
    scan = xr.DataArray(
        np.arange(189.0).reshape(9, 21),
        coords={"alpha": alpha, "eV": np.linspace(-0.1, 0.1, 21)},
        name="scan",
    )
    return scan, fit, review, path.read_bytes()


def _correct_with_reviewed_fit(qtbot, source, placement):
    dialog = EdgeCorrectionDialog(source.slicer_area)
    qtbot.addWidget(dialog)
    assert dialog._validate() == QtWidgets.QDialog.DialogCode.Accepted
    dialog.shift_coord_check.setChecked(False)
    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData(placement)
    )
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted


@pytest.mark.parametrize("placement", ["nest", "detach", "replace"])
def test_custom_edge_correction_keeps_the_recorded_input(
    qtbot, manager_context, custom_edge_file, placement, tmp_path, monkeypatch
):

    from erlab._provenance._trust import _opaque_fit_dataset_payload
    from erlab.interactive._code_trust import untrusted_document_trust

    scan, fit, review, reviewed = custom_edge_file
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        if placement == "nest":
            source = _reopen_transform(manager, source.uid, tmp_path / "scan.itws")
        manager._operations.observe(source)
        graph = manager._operations.graph
        original = graph.current_revision(source.uid)
        _correct_with_reviewed_fit(qtbot, source, placement)
        review.assert_called_once()
        if placement == "nest":
            result = manager._child_node(source._childtool_indices[0])
        elif placement == "detach":
            result = manager._node_for_target(1)
        else:
            result = source
        uid = result.uid
        assert graph.has_recipe(uid)
        applied = graph.revision(graph.source_revision(uid)).producer
        assert isinstance(applied.operation, CorrectWithEdgeOperation)
        assert _opaque_fit_dataset_payload(applied.operation) == reviewed
        assert applied.revisions_by_slot() == {"data": original}
        expected = erlab.analysis.gold.correct_with_edge(scan, fit, shift_coords=False)
        xr.testing.assert_allclose(result.current_public_data(), expected)
        result = _reopen_transform(manager, uid, tmp_path / "corrected.itws")
        graph = manager._operations.graph
        assert graph.has_recipe(uid)
        xr.testing.assert_allclose(result.current_public_data(), expected)
        if placement == "nest":
            updated = (scan * 2).assign_coords(alpha=scan.alpha / 2)
            manager._node_for_target(0).slicer_area.replace_source_data(updated)
            manager._flush_idle_work(force=True)
            assert graph.is_stale(uid)
            # Approval of the original import cannot override a later decision.
            previous = graph.current_revision(uid)
            with monkeypatch.context() as patch:
                patch.setattr(
                    manager._workspace_state, "code_trust", untrusted_document_trust()
                )
                with pytest.raises(CancelledError):
                    graph.refresh(uid)
            assert graph.current_revision(uid) == previous
            xr.testing.assert_allclose(result.current_public_data(), expected)
            graph.refresh(uid)
            xr.testing.assert_allclose(
                result.current_public_data(),
                erlab.analysis.gold.correct_with_edge(updated, fit, shift_coords=False),
            )


@pytest.fixture
def reverse_revision_order(monkeypatch):
    """Move new calculations ahead of earlier ones in the saved table."""
    import itertools
    import uuid

    from erlab._provenance import _graph

    ids = itertools.count(1_000)
    monkeypatch.setattr(
        _graph, "uuid", types.SimpleNamespace(uuid4=lambda: uuid.UUID(int=next(ids)))
    )

    def reverse():
        nonlocal ids
        ids = itertools.count(999, -1)

    return reverse


def test_signed_fit_survives_reordered_calculations(
    qtbot, manager_context, custom_edge_file, tmp_path, reverse_revision_order
):
    from erlab._code_trust import CodeTrustReason
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    scan, fit, review, _ = custom_edge_file
    path = tmp_path / "signed.itws"
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False))
        tools = ToolsNamespace(manager)
        tools.itool(tools[0].thin(alpha=2), manager=True, execute=False)
        result = manager._node_for_target(1)
        _correct_with_reviewed_fit(qtbot, result, "replace")
        uid = result.uid
        _reopen_transform(manager, uid, path)
        assert manager._workspace_state.code_trust.reason == CodeTrustReason.SIGNATURE
        signed = current_workspace_code_trust_manifest(manager)
        assert len(signed.entries) == 1
        reverse_revision_order()
        for scale in (2, 3):
            updated = scan * scale
            manager._node_for_target(0).slicer_area.replace_source_data(updated)
            manager._flush_idle_work(force=True)
            manager._operations.graph.refresh(uid)
            expected = erlab.analysis.gold.correct_with_edge(
                updated.thin(alpha=2), fit, shift_coords=False
            )
            result = _reopen_transform(manager, uid, path)
            xr.testing.assert_allclose(result.current_public_data(), expected)
            assert current_workspace_code_trust_manifest(manager) == signed
            assert (
                manager._workspace_state.code_trust.reason == CodeTrustReason.SIGNATURE
            )
        review.assert_called_once()


def test_reviewed_edge_refresh_keeps_unrelated_script_paused(
    qtbot, manager_context, custom_edge_file, reverse_revision_order
):
    from erlab.interactive._code_trust import untrusted_document_trust
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    scan, fit, review, _ = custom_edge_file
    program = script(
        ScriptCodeOperation(label="Square", code="result = raw**2"),
        start_label="Other scan",
        active_name="result",
        primary_input="raw",
        script_inputs=(ScriptInput(name="raw"),),
    )
    with manager_context() as manager:
        for data in (scan, scan * 3):
            manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        _add_file_replay_tool(manager, scan**2, program)
        workspace = manager._workspace_controller
        external = current_workspace_code_trust_manifest(manager)
        assert external.entries
        workspace._set_workspace_code_trust(untrusted_document_trust(external))
        sources = [manager._node_for_target(i) for i in range(2)]
        for source in sources:
            _correct_with_reviewed_fit(qtbot, source, "nest")
        reverse_revision_order()
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] + 1, manager=True, execute=False)
        for source in sources:
            (uid,) = source._childtool_indices
            updated = source.current_public_data() * 2
            source.slicer_area.replace_source_data(updated)
            manager._flush_idle_work(force=True)
            manager._operations.graph.refresh(uid)
            xr.testing.assert_allclose(
                manager._child_node(uid).current_public_data(),
                erlab.analysis.gold.correct_with_edge(updated, fit, shift_coords=False),
            )
        assert review.call_count == len(sources)
        assert workspace.issue_code_execution_capability(external.entries) is None


@pytest.mark.parametrize("save_first", [False, True], ids=["unsaved", "signed"])
def test_import_keeps_reviewed_edge_and_pauses_incoming_script(
    qtbot,
    manager_context,
    custom_edge_file,
    unsigned_console_workspace,
    tmp_path,
    save_first,
):
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    scan, fit, review, _ = custom_edge_file
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        _correct_with_reviewed_fit(qtbot, source, "nest")
        (uid,) = source._childtool_indices
        if save_first:
            _reopen_transform(manager, uid, tmp_path / "local.itws")
            source = manager._node_for_target(0)

        workspace = manager._workspace_controller
        assert workspace.loading._load_workspace_file(
            unsigned_console_workspace,
            replace=False,
            associate=False,
            mark_dirty=True,
            select=False,
        )
        scripts = tuple(
            entry
            for entry in current_workspace_code_trust_manifest(manager).entries
            if entry.feature == "erlab.provenance.script-code"
        )
        assert scripts
        assert workspace.issue_code_execution_capability(scripts) is None
        source.slicer_area.replace_source_data(scan * 2)
        manager._flush_idle_work(force=True)
        manager._operations.graph.refresh(uid)
        xr.testing.assert_allclose(
            manager._child_node(uid).current_public_data(),
            erlab.analysis.gold.correct_with_edge(scan * 2, fit, shift_coords=False),
        )
        review.assert_called_once()


def test_reviewing_edge_file_does_not_approve_a_paused_copy(
    qtbot, manager_context, custom_edge_file, tmp_path
):

    from erlab.interactive._code_trust import untrusted_document_trust
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    scan, fit, review, _ = custom_edge_file
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        _correct_with_reviewed_fit(qtbot, source, "nest")
        (original,) = source._childtool_indices
        workspace = manager._workspace_controller
        workspace._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        _correct_with_reviewed_fit(qtbot, source, "nest")
        reviewed = source._childtool_indices[-1]
        graph = manager._operations.graph
        inventory = current_workspace_code_trust_manifest(manager)
        key = graph.source_revision(reviewed)
        operation = graph.revision(key).producer.operation
        graph.edit_application(
            reviewed, key, operation.model_copy(update={"shift_coords": True})
        )
        assert current_workspace_code_trust_manifest(manager) == inventory
        source.slicer_area.replace_source_data(scan * 2)
        manager._flush_idle_work(force=True)
        with pytest.raises(CancelledError):
            graph.refresh(original)
        graph.refresh(reviewed)
        xr.testing.assert_allclose(
            manager._child_node(reviewed).current_public_data(),
            erlab.analysis.gold.correct_with_edge(scan * 2, fit, shift_coords=True),
        )

        # Importing the unsigned document gives the copy a new owner. A local
        # review still belongs only to the original calculation in this session.
        path = tmp_path / "mixed.itws"
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=False, associate=False, mark_dirty=True, select=False
        )
        imported = manager._node_for_target(1)
        assert len(imported._childtool_indices) == 2
        imported.slicer_area.replace_source_data(scan * 3)
        manager._flush_idle_work(force=True)
        for uid in imported._childtool_indices:
            with pytest.raises(CancelledError):
                graph.refresh(uid)
        graph.refresh(reviewed)
        assert review.call_count == 2

    # The first import into an empty Manager has no conflicting windows.
    # Importing the same file again must still give each copy independent IDs.
    with manager_context() as manager:
        for _ in range(2):
            assert manager._workspace_controller.loading._load_workspace_file(
                path, replace=False, associate=False, mark_dirty=True, select=False
            )
        assert len(current_workspace_code_trust_manifest(manager).entries) == 4


@pytest.mark.parametrize("failure", ["approval", "install", "review"])
def test_rejected_edge_correction_preserves_derived_window(
    qtbot, manager_context, custom_edge_file, failure, tmp_path, monkeypatch
):
    from erlab._provenance._operations import ArithmeticOperation

    scan, _, review, _ = custom_edge_file
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        uid = manager._operations.submit(
            ArithmeticOperation(symbol="+", scalar=1.0),
            {"data": Follow(source.uid)},
            placement="nest",
            destination=source.uid,
            output_name="derived",
        )
        child = _reopen_transform(manager, uid, tmp_path / "derived.itws")
        trust = manager._workspace_state.code_trust
        graph = manager._operations.graph
        original = graph.entry(uid)
        history = child.displayed_provenance_spec
        dialog = EdgeCorrectionDialog(child.slicer_area)
        qtbot.addWidget(dialog)
        if failure == "approval":
            review.return_value = False
            assert dialog._validate() == QtWidgets.QDialog.DialogCode.Rejected
        else:
            assert dialog._validate() == QtWidgets.QDialog.DialogCode.Accepted
            dialog.launch_mode_combo.setCurrentIndex(
                dialog.launch_mode_combo.findData("replace")
            )
            owner, method = (
                (child, "_install_graph_source")
                if failure == "install"
                else (manager._workspace_controller, "_commit_provenance_change")
            )
            apply = getattr(owner, method)
            attempts = []

            def reject_once(*args, **kwargs):
                apply(*args, **kwargs)
                attempts.append(child.current_public_data())
                if len(attempts) == 1:
                    raise RuntimeError("Rejected correction")

            error = Mock()
            with monkeypatch.context() as patch:
                patch.setattr(owner, method, reject_once)
                patch.setattr(erlab.interactive.utils.MessageDialog, "critical", error)
                dialog.accept()
            error.assert_called_once()
            assert attempts
            assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
        review.assert_called_once()
        assert manager._workspace_state.code_trust == trust
        assert graph.entry(uid) == original
        assert child.displayed_provenance_spec == history
        xr.testing.assert_identical(child.current_public_data(), scan + 1)
        child = _reopen_transform(manager, uid, tmp_path / "rejected.itws")
        graph = manager._operations.graph
        assert graph.current_revision(uid) == original.revision_id
        updated = scan * 2
        manager._node_for_target(0).slicer_area.replace_source_data(updated)
        manager._flush_idle_work(force=True)
        assert graph.is_stale(uid)
        graph.refresh(uid)
        xr.testing.assert_identical(child.current_public_data(), updated + 1)


def test_derivative_preview_uses_recorded_input(manager_context, monkeypatch, tmp_path):
    from erlab.interactive.derivative import DerivativeTool

    scan = xr.DataArray(
        np.arange(48.0).reshape(6, 8) ** 2 + 1,
        dims=("x", "y"),
        attrs={"sample": "A"},
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        parent.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min")
        )
        parent.slicer_area.main_image.open_in_dtool()
        (editor_id,) = parent._childtool_indices
        editor = manager.get_childtool(editor_id)
        assert isinstance(editor, DerivativeTool)
        editor.tab_widget.setCurrentIndex(4)
        expected = editor.result.T.copy(deep=True)
        # Changing the parent before the first output must not rebind the preview.
        parent.slicer_area.replace_source_data(scan * 2)
        manager._flush_idle_work(force=True)
        assert editor.source_state == "stale"
        monkeypatch.setattr(
            editor,
            "output_imagetool_provenance",
            lambda *_: pytest.fail("Used the legacy output description"),
        )
        editor.open_itool()
        (uid,) = manager._child_node(editor_id)._childtool_indices
        output = manager._child_node(uid)
        graph = manager._operations.graph
        assert graph.is_stale(uid)
        xr.testing.assert_identical(output.slicer_area.displayed_data, expected)
        _assert_transform_copy(manager, output, "result", expected, monkeypatch)
        graph.refresh(uid)
        preview = graph.current_revision(editor_id)
        assert manager._provenance_revisions.get(preview).provenance_spec is None
        assert output.source_state == "fresh"
        expected = editor.result.T.copy(deep=True)
        _assert_transform_copy(manager, output, "result", expected, monkeypatch)
        key = graph.current_revision(uid)
        editor.lo_spin.setValue(0.5)
        assert not graph.is_stale(uid)
        assert graph.current_revision(uid) == key
        editor.hide()
        controller = manager._workspace_controller
        workspace = tmp_path / "fresh.itws"
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        restored = manager.get_childtool(editor_id)
        xr.testing.assert_identical(restored.result.T, expected)
        assert manager._child_node(uid).source_state == "fresh"


@pytest.mark.parametrize("auto", [False, True])
def test_derivative_editor_refresh_uses_recorded_calculation(
    manager_context, auto, qtbot, monkeypatch
):
    scan = xr.DataArray(
        np.arange(80.0).reshape(8, 10) ** 3,
        dims=("x", "y"),
        attrs={"sample": "A"},
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        parent.slicer_area.main_image.open_in_dtool()
        (editor_id,) = parent._childtool_indices
        editor = manager.get_childtool(editor_id)
        with xr.set_options(keep_attrs=False):
            editor.tab_widget.setCurrentIndex(4)
        editor._set_source_auto_update(auto)
        graph = manager._operations.graph
        previous = graph.current_revision(editor_id)
        accepted = graph.revision(previous).producer
        expected = editor.processed_data.copy(deep=True) * 2

        def unexpected(*args, **kwargs):
            pytest.fail("Refresh read the derivative calculation from the controls")

        monkeypatch.setattr(editor, "_derivative_operation", unexpected)
        monkeypatch.setattr(editor, "_preprocess_operations", unexpected)
        monkeypatch.setattr(editor, "_initial_calculation", unexpected)
        with xr.set_options(keep_attrs=True):
            parent.slicer_area.replace_source_data(scan * 2)
            if not auto:
                qtbot.waitUntil(lambda: editor.source_state == "stale")
                assert manager._lineage_controller._refresh_source_chain_to_uid(
                    editor_id
                )
            qtbot.waitUntil(lambda: graph.current_revision(editor_id) != previous)
        refreshed = graph.revision(graph.current_revision(editor_id)).producer
        assert refreshed.operation == accepted.operation
        assert refreshed.revisions_by_slot() != accepted.revisions_by_slot()
        assert editor.source_state == "fresh"
        with xr.set_options(keep_attrs=True):
            expected = accepted.operation.apply(expected)
        xr.testing.assert_identical(editor.result, expected)


def test_derivative_editor_reload_from_recorded_file(manager_context, tmp_path):
    from erlab.interactive.derivative import DerivativeTool

    scan = xr.DataArray(
        np.arange(80.0).reshape(8, 10) ** 3, dims=("x", "y"), name="scan"
    )
    path = tmp_path / "scan.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = _manager_replay_file_spec(path)
        key = manager._provenance_revisions.add(scan, source, source_owner_uid="closed")
        editor = DerivativeTool(scan)
        editor.set_script_inputs(
            [
                ScriptInput(
                    name="data",
                    node_uid="closed",
                    revision_id=key,
                    provenance_spec=source,
                )
            ],
            primary_input="data",
        )
        # Released files can refer to a scan whose window was already closed.
        uid = manager._actions_controller._register_childtool(
            editor, 0, input_nodes=None, show=False
        )
        manager._operations.attach_tool(manager._child_node(uid))
        editor.tab_widget.setCurrentIndex(4)
        graph = manager._operations.graph
        accepted = graph.revision(graph.current_revision(uid)).producer
        (scan * 2).to_netcdf(path, engine="h5netcdf")
        graph.set_checkpoint_stale(uid, stale=True)
        graph.refresh(uid)
        xr.testing.assert_identical(editor.data, scan)
        assert manager._child_node(uid).reload_source_data()
        refreshed = graph.revision(graph.current_revision(uid)).producer
        assert refreshed.revisions_by_slot() != accepted.revisions_by_slot()
        xr.testing.assert_identical(editor.data, scan * 2)
        workspace = tmp_path / "reloaded.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        (scan * 3).to_netcdf(path, engine="h5netcdf")
        node = manager._child_node(uid)
        assert node.reload_source_data()
        assert node.tool_window is None
        graph = manager._operations.graph
        (operand,) = graph.tracked_inputs(uid)
        xr.testing.assert_identical(graph.read_operand(operand), scan * 3)
        xr.testing.assert_identical(manager.get_childtool(uid).data, scan * 3)


@pytest.mark.parametrize("failure", ["evaluate", "install"])
def test_derivative_preview_survives_downstream_refresh_failure(
    manager_context, monkeypatch, failure
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    scan = xr.DataArray(
        np.arange(80.0).reshape(8, 10) ** 3,
        coords={"x": np.arange(8.0), "y": np.arange(10.0)},
        dims=("x", "y"),
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        parent.slicer_area.main_image.open_in_dtool()
        (editor_id,) = parent._childtool_indices
        editor = manager.get_childtool(editor_id)
        editor.lo_spin.setValue(0.5)
        editor._flush_pending_history_write()
        assert editor.undoable
        history = tuple(editor._prev_states)
        inputs = editor.script_inputs
        preview = editor.result.copy(deep=True)
        editor.open_itool()
        (output_id,) = manager._child_node(editor_id)._childtool_indices
        output = manager._child_node(output_id)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0].children[0].children[0].isel(x=[0, 7]))
        selected = manager._node_for_target(1)
        graph = manager._operations.graph
        rows = (manager._child_node(editor_id), output, selected)
        revisions = manager._provenance_revisions

        def state():
            return (
                graph.revision_ids,
                {key: revisions.is_graph_owned(key) for key in revisions.revision_ids},
                [
                    (
                        graph.current_revision(row.uid),
                        row.snapshot_token,
                        row.snapshot_revision_bindings(),
                    )
                    for row in rows
                ],
            )

        # The shorter scan supports the derivative, but has no eighth row.
        corrected = scan * 2
        parent.slicer_area.replace_source_data(
            corrected.isel(x=slice(7)) if failure == "evaluate" else corrected
        )
        QtWidgets.QApplication.processEvents()
        manager._flush_idle_work(force=True)
        assert all(graph.is_stale(row.uid) for row in rows)
        before = state()

        def unexpected(*args, **kwargs):
            pytest.fail("Refresh read the derivative calculation from the controls")

        monkeypatch.setattr(editor, "_derivative_operation", unexpected)
        monkeypatch.setattr(editor, "_preprocess_operations", unexpected)
        if failure == "install":
            install = selected._install_graph_source

            def fail_after_install(*args, **kwargs):
                install(*args, **kwargs)
                # The image is still reversible. The editor is painted only
                # after the graph accepts every dependent image.
                xr.testing.assert_identical(editor.result, preview)
                xr.testing.assert_identical(output.current_source_data(), preview.T * 2)
                raise RuntimeError("Failed to install the selection")

            with monkeypatch.context() as patch:
                patch.setattr(selected, "_install_graph_source", fail_after_install)
                with pytest.raises(
                    RuntimeError, match="Failed to install the selection"
                ):
                    graph.refresh(selected.uid)
        else:
            with pytest.raises(IndexError):
                graph.refresh(selected.uid)
        QtWidgets.QApplication.processEvents()
        manager._flush_idle_work(force=True)
        assert state() == before
        assert all(graph.is_stale(row.uid) for row in rows)
        assert editor.source_state == "stale"
        assert editor.script_inputs == inputs
        assert tuple(editor._prev_states) == history
        xr.testing.assert_identical(editor.tool_data, scan.T)
        xr.testing.assert_identical(editor.result, preview)
        xr.testing.assert_identical(output.current_source_data(), preview.T)
        xr.testing.assert_identical(
            selected.current_source_data(), preview.T.isel(x=[0, 7])
        )

        if failure == "evaluate":
            parent.slicer_area.replace_source_data(corrected)
            manager._flush_idle_work(force=True)
        graph.refresh(selected.uid)
        QtWidgets.QApplication.processEvents()
        manager._flush_idle_work(force=True)
        assert not any(graph.is_stale(row.uid) for row in rows)
        assert editor.source_state == "fresh"
        assert manager.dependency_status_for_uid(editor_id) == "current"
        xr.testing.assert_identical(editor.tool_data, corrected.T)
        xr.testing.assert_identical(editor.result, preview * 2)
        xr.testing.assert_identical(output.current_source_data(), editor.result.T)
        xr.testing.assert_identical(
            selected.current_source_data(), editor.result.T.isel(x=[0, 7])
        )


def test_derivative_output_install_failure(manager_context, monkeypatch):
    from erlab.interactive.derivative import DerivativeTool

    scan = xr.DataArray(np.arange(48.0).reshape(6, 8), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        editor = DerivativeTool(scan)
        editor.set_script_inputs((ScriptInput(name="data"),), primary_input="data")
        editor_id = manager.add_childtool(editor, script_inputs={"data": 0}, show=False)
        errors = Mock()
        monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", errors)
        with monkeypatch.context() as patch:
            patch.setattr(
                manager,
                "add_imagetool_child",
                Mock(side_effect=RuntimeError("No window")),
            )
            editor.open_itool()
        errors.assert_called_once()
        assert "No window" in errors.call_args.args[2]
        assert not manager._child_node(editor_id)._childtool_indices
        assert editor._output_imagetool_target(editor.Output.RESULT) is None
        editor.open_itool()
        (uid,) = manager._child_node(editor_id)._childtool_indices
        output = manager._child_node(uid)
        _assert_transform_copy(manager, output, "result", editor.result.T, monkeypatch)


def test_derivative_output_refresh_and_reopen(manager_context, monkeypatch, tmp_path):
    scan = xr.DataArray(
        np.arange(48.0).reshape(6, 8) ** 3,
        coords={"x": np.arange(6.0), "y": np.arange(8.0)},
        dims=("x", "y"),
        name="scan",
        attrs={"units": "counts"},
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        parent.slicer_area.main_image.open_in_dtool()
        (editor_id,) = parent._childtool_indices
        editor = manager.get_childtool(editor_id)
        editor.interp_group.setChecked(True)
        editor.nx_spin.setValue(9)
        editor.smooth_group.setChecked(True)
        editor.sn_spin.setValue(2)
        original = editor.result.copy(deep=True)
        editor.open_itool()
        (uid,) = manager._child_node(editor_id)._childtool_indices

        def check(expected, *, stale):
            graph = manager._operations.graph
            node = manager._child_node(uid)
            assert node.output_id == "dtool.result"
            assert graph.followed_entries(uid) == {editor_id}
            assert graph.is_stale(uid) == stale
            assert (node.source_state == "stale") == stale
            xr.testing.assert_identical(node.slicer_area.displayed_data, expected.T)
            _assert_transform_copy(manager, node, "result", expected.T, monkeypatch)
            history = graph.recorded_lineage(graph.current_revision(uid))
            return [revision.producer.operation.op for revision in history[1:]]

        steps = check(original, stale=False)
        assert steps[-5:] == [
            "uniform_interpolation",
            "gaussian_filter",
            "gaussian_filter",
            "image_derivative",
            "transpose",
        ]
        _assert_transform_copy(
            manager, manager._child_node(editor_id), "result", original, monkeypatch
        )
        editor.sn_spin.setValue(1)
        assert check(original, stale=True) == steps
        updated = editor.result.copy(deep=True)
        workspace = tmp_path / "derivative.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert check(original, stale=True) == steps
        graph = manager._operations.graph
        graph.refresh(uid)
        assert check(updated, stale=False).count("gaussian_filter") == 1

        # New missing values change the preview recipe during this Refresh.
        revised = scan.copy(deep=True)
        revised.values[2, 3] = np.nan
        manager._node_for_target(0).slicer_area.replace_source_data(revised)
        manager._flush_idle_work(force=True)
        check(updated, stale=True)
        graph.refresh(uid)
        editor = manager.get_childtool(editor_id)
        assert editor.data_has_nan
        assert bool(editor.tool_data.isnull().any())
        assert check(editor.result, stale=False).count("fillna") == 1
        assert not bool(graph.data(graph.current_revision(uid)).isnull().any())

        editor.smooth_group.setChecked(False)
        before = graph.current_revision(uid)
        monkeypatch.setattr(
            editor, "_prompt_existing_output_imagetool", lambda: "cancel"
        )
        editor.open_itool()
        assert graph.current_revision(uid) == before
        monkeypatch.setattr(
            editor, "_prompt_existing_output_imagetool", lambda: "update"
        )
        editor.open_itool()
        assert manager._child_node(editor_id)._childtool_indices == [uid]
        assert "gaussian_filter" not in check(editor.result, stale=False)
        monkeypatch.setattr(editor, "_prompt_existing_output_imagetool", lambda: "new")
        editor.open_itool()
        first, second = manager._child_node(editor_id)._childtool_indices
        assert first == uid
        assert graph.followed_entries(second) == {editor_id}
        assert graph.current_revision(second) != graph.current_revision(uid)
        first_output = manager._child_node(first)
        token = first_output.snapshot_token
        first_output.slicer_area._set_chunks({"x": 2})
        assert first_output.snapshot_token == token
        assert check(editor.result, stale=False)[-1] == "chunk"
        assert manager._child_node(second).slicer_area.displayed_data.chunks is None


@pytest.mark.parametrize("derived", [False, True], ids=["source", "child"])
@pytest.mark.parametrize("action", ["chunk", "auto", "compute"])
def test_dask_menu_applies_to_raw_input_before_filter(
    manager_context, monkeypatch, accept_dialog, derived, action
):
    import dask

    scan = xr.DataArray(
        np.arange(48.0).reshape(6, 8) ** 2 + 1,
        dims=("x", "y"),
        coords={"x": np.arange(6.0), "y": np.arange(8.0)},
        name="scan",
    ).chunk({"x": 3, "y": 4})
    with manager_context() as manager, dask.config.set({"array.chunk-size": "1 MiB"}):
        manager.add_imagetool(
            itool(scan, manager=False, execute=False, auto_compute=False), show=False
        )
        parent = node = manager._node_for_target(0)
        if derived:
            parent.slicer_area.main_image.open_in_new_window()
            (uid,) = parent._childtool_indices
            node = manager._child_node(uid)
        area = node.slicer_area
        area.swap_axes(0, 1)
        area.set_index(axis=0, value=1)
        area.set_manual_limits({"y": [1.0, 5.0]})
        area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
        graph = manager._operations.graph
        updated = (scan * 3).rename("scan")
        if derived:
            # Changing the layout of a stale result must not refresh it.
            parent.slicer_area.replace_source_data(updated, auto_compute=False)
            assert graph.is_stale(node.uid)
        else:
            assert not graph.followed_entries(node.uid)
            assert not graph.is_stale(node.uid)

        if action == "chunk":

            def configure(dialog):
                for row, dim in enumerate(dialog._darr.dims):
                    dialog.table.item(row, 2).setText("2, 4" if dim == "x" else "3")

            before = graph.revision_ids
            accept_dialog(
                area.chunk_act.trigger,
                pre_call=configure,
                accept_call=lambda dialog: dialog.reject(),
            )
            assert graph.revision_ids == before
            accept_dialog(area.chunk_act.trigger, pre_call=configure)
            expected = scan.chunk({"x": (2, 4), "y": 3})
        elif action == "auto":
            with dask.config.set({"array.chunk-size": "32 B"}):
                expected = scan.chunk("auto")
                area.chunk_auto_act.trigger()
            assert expected.chunks != scan.chunk("auto").chunks
        else:
            area.compute_act.trigger()
            expected = scan.compute()

        assert area.get_current_index(0) == 1
        assert area.manual_limits == {"y": [1.0, 5.0]}

        def check(raw):
            source = graph.source_revision(node.uid)
            producer = graph.revision(source).producer
            assert producer.operation.op == (
                "compute" if action == "compute" else "chunk"
            )
            assert source != graph.current_revision(node.uid)
            assert area.has_active_filter
            assert area.array_slicer.physical_dims == ("y", "x")
            for actual in (node.data_for_role("source"), graph.data(source)):
                assert actual.chunks == raw.chunks
                xr.testing.assert_identical(actual, raw)
            displayed = raw - raw.min("x")
            assert area.displayed_data.chunks == displayed.chunks
            xr.testing.assert_identical(area.displayed_data, displayed)
            name = manager._operations.output_name(node.uid)
            copied = _assert_transform_copy(manager, node, name, displayed, monkeypatch)
            assert copied.chunks == displayed.chunks

        check(expected)
        if derived:
            assert graph.followed_entries(node.uid) == {parent.uid}
            assert graph.is_stale(node.uid)
            graph.refresh(node.uid)
            assert not graph.is_stale(node.uid)
            check((expected * 3).rename("scan"))


@pytest.mark.parametrize("load", [False, True])
def test_failed_layout_change_keeps_prior_backing(manager_context, monkeypatch, load):
    scan = xr.DataArray(np.arange(24.0).reshape(4, 6), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        area = node.slicer_area
        graph = manager._operations.graph
        if load:
            area._set_chunks({"x": 2})
            area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
        area.set_index(axis=0, value=2)
        before = graph.entry_ids, graph.revision_ids, node.snapshot_revision_bindings()
        source = node.data_for_role("source")
        shown = area.displayed_data
        errors = Mock()
        changed = Mock()
        monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", errors)
        area.sigDataBackingChanged.connect(changed)
        if load:
            install = area._install_calculation_layout

            def fail_after_install(*args, **kwargs):
                install(*args, **kwargs)
                assert not area.data_chunked
                raise RuntimeError("Cannot install the computed data")

            monkeypatch.setattr(area, "_install_calculation_layout", fail_after_install)
            area.compute_act.trigger()
        else:
            # The selected chunks cover only three of the four points.
            area._set_chunks({"x": (1, 2)})
        errors.assert_called_once()
        if load:
            assert "Cannot install the computed data" in errors.call_args.args[2]
        changed.assert_not_called()
        assert (
            graph.entry_ids,
            graph.revision_ids,
            node.snapshot_revision_bindings(),
        ) == before
        assert area.get_current_index(0) == 2
        assert area._data.chunks == source.chunks
        assert area.displayed_data.chunks == shown.chunks
        xr.testing.assert_identical(area.displayed_data, shown)


def test_failed_load_restores_chunks_for_a_stale_child(
    interpolation_tools, monkeypatch
):
    manager, parent, _ = interpolation_tools
    scan = parent.slicer_area.displayed_data
    uid = manager.add_imagetool_child(
        itool(scan, manager=False, execute=False),
        parent.index,
        show=False,
        source_spec=full_data(),
    )
    child = manager._child_node(uid)
    area = child.slicer_area
    parent.slicer_area.replace_source_data(scan + 2)
    assert child.source_state == "stale"
    area._set_chunks({"x": 2})
    chunks, binding = area._data.chunks, child.source_spec
    assert chunks is not None
    graph = manager._operations.graph
    before = graph.current_revision(uid)
    monkeypatch.setattr(
        graph, "change_history", Mock(side_effect=RuntimeError("Layout change failed"))
    )
    errors = Mock()
    monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", errors)
    area.compute_act.trigger()
    errors.assert_called_once()
    assert "Layout change failed" in errors.call_args.args[2]
    assert graph.current_revision(uid) == before
    assert area._data.chunks == chunks
    assert child.source_spec == binding
    xr.testing.assert_identical(area.displayed_data, scan)


@pytest.mark.parametrize("auto", [False, True])
def test_chunk_keeps_parent_selection_and_filter(qtbot, interpolation_tools, auto):
    manager, parent, _ = interpolation_tools
    scan = parent.slicer_area.displayed_data
    uid = manager.add_imagetool_child(
        itool(scan, manager=False, execute=False),
        parent.index,
        show=False,
        source_spec=full_data(),
        source_auto_update=auto,
    )
    child = manager._child_node(uid)
    normalize = NormalizeOperation(dims=("x",), mode="min")
    child.slicer_area.apply_filter_operation(normalize)
    child.slicer_area._set_chunks({"x": 2})
    graph = manager._operations.graph
    assert graph.followed_entries(uid) == {parent.uid}
    assert child.has_source_binding
    assert child.source_auto_update == auto
    *_, chunk, filtered = graph.recorded_lineage(graph.current_revision(uid))
    assert chunk.producer.operation.op == "chunk"
    assert filtered.producer.operation == graph.display_filter(uid)
    assert graph.display_filter(uid).operation == normalize
    updated = scan**2
    parent.slicer_area.replace_source_data(updated)
    if not auto:
        assert child.source_state == "stale"
        assert manager._operations.update(uid)
    qtbot.wait_until(lambda: child.source_state == "fresh")
    assert child.slicer_area._data.chunks == updated.chunk({"x": 2}).chunks
    xr.testing.assert_identical(
        child.slicer_area.displayed_data, updated - updated.min("x")
    )


@pytest.mark.parametrize("ndim", [1, 2])
def test_whole_plot_follows_displayed_revision(manager_context, monkeypatch, ndim):
    scan = xr.DataArray(
        np.arange(4**ndim, dtype=float).reshape((4,) * ndim),
        dims=("x", "y")[:ndim],
        name="scan",
        attrs={"sample": "A"},
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        area = parent.slicer_area
        area.set_colormap(gamma=1.75)
        area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
        expected = scan - scan.min("x")
        expected.attrs = scan.attrs
        plot = area.profiles[0] if ndim == 1 else area.main_image
        with monkeypatch.context() as patch:
            patch.setattr(
                type(plot),
                "current_data",
                property(lambda _: pytest.fail("Read the plot renderer")),
            )
            plot.open_in_new_window()
        (uid,) = parent._childtool_indices
        child = manager._child_node(uid)
        graph = manager._operations.graph
        producer = graph.revision(graph.source_revision(uid)).producer
        assert producer.operation.op == "source_view"
        assert producer.revisions_by_slot() == {
            "data": graph.current_revision(parent.uid)
        }
        assert child.slicer_area.colormap_properties["gamma"] == 1.75
        xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
        _assert_transform_copy(manager, child, "selected", expected, monkeypatch)
        area.apply_filter_operation(None)
        assert graph.is_stale(uid)
        xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
        graph.refresh(uid)
        xr.testing.assert_identical(child.slicer_area.displayed_data, scan)
        _assert_transform_copy(manager, child, "selected", scan, monkeypatch)


def test_plot_opens_integer_coordinate_as_a_profile(manager_context, monkeypatch):
    scan = xr.DataArray(
        np.ones((4, 3)),
        dims=("x", "y"),
        coords={"counts": ("x", np.arange(4, dtype=np.int16))},
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        area = parent.slicer_area
        area.array_slicer.twin_coord_names = {"counts"}
        plot = area.profiles[0]
        plot._refresh_associated_coord_menu()
        (action,) = plot._associated_coord_menu.actions()
        action.trigger()
        (uid,) = parent._childtool_indices
        graph = manager._operations.graph
        child = manager._child_node(uid)

        def check(expected):
            displayed = child.slicer_area.displayed_data
            recorded = graph.data(graph.current_revision(uid))
            copied = _assert_transform_copy(
                manager, child, "coordinate", expected, monkeypatch
            )
            for result in (displayed, recorded, copied):
                assert result.dtype == expected.dtype
                xr.testing.assert_identical(result, expected)

        check(scan.counts.astype(np.float64))
        updated = scan.assign_coords(counts=scan.counts.astype(np.float32))
        area.replace_source_data(updated)
        graph.refresh(uid)
        check(updated.counts)


def test_plot_profile_keeps_physical_bin_and_index_crop(manager_context, monkeypatch):
    scan = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("x", "y"),
        coords={
            "x": [0.0, 0.5, 2.0, 3.0, 5.0],
            "y": np.arange(5.0),
            "gain": (("x", "y"), np.arange(25.0).reshape(5, 5) ** 2),
        },
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        area = parent.slicer_area
        area.set_index(axis=1, value=2)
        area.set_bin(axis=1, value=3)
        area.set_manual_limits({"x_idx": [0.75, 3.1]})
        plot = area.profiles[0]
        with monkeypatch.context() as patch:
            patch.setattr(
                QtWidgets.QApplication,
                "queryKeyboardModifiers",
                lambda: QtCore.Qt.KeyboardModifier.AltModifier,
            )
            plot.open_in_new_window()
            plot.open_associated_coord("gain", displayed_profile=True)
            plot.open_associated_coord("gain", displayed_profile=False)
        selected, profile, full = parent._childtool_indices
        area.set_manual_limits({})
        shifted = scan.assign_coords(x=scan.x + 10, y=scan.y + 1)
        for data in (scan, shifted):
            if data is shifted:
                area.replace_source_data(data)
            cut = data.qsel(y=2.0, y_width=3.0).isel(x=slice(1, 4))
            for uid, expected in (
                (selected, cut),
                (profile, cut.gain),
                (full, data.gain),
            ):
                if data is shifted:
                    manager._operations.graph.refresh(uid)
                child = manager._child_node(uid)
                xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
                _assert_transform_copy(
                    manager,
                    child,
                    "selected" if uid == selected else "coordinate",
                    expected,
                    monkeypatch,
                )


def test_plot_children_reopen_with_recorded_bins_and_coordinate(
    manager_context, monkeypatch, tmp_path
):
    x, y = np.arange(4.0), np.arange(5.0)
    scan = xr.DataArray(
        np.arange(60.0).reshape(4, 5, 3) ** 2,
        dims=("x", "y", "z"),
        coords={
            "x": x,
            "y": y,
            "z": [0.0, 0.25, 1.0],
            "gain": (("x", "y"), x[:, None] * 10 + y[None, :] ** 2),
        },
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        parent = manager._node_for_target(0)
        area = parent.slicer_area
        area.set_index(axis=1, value=2)
        area.set_bin(axis=1, value=3)
        area.set_index(axis=2, value=1)
        area.array_slicer.twin_coord_names = {"gain"}
        plot = area.profiles[0]
        plot._refresh_associated_coord_menu()
        plot._new_window_action.trigger()
        (gain_menu,) = plot._associated_coord_menu.actions()
        menu = gain_menu.menu()
        actions = {action.data(): action for action in menu.actions()}
        actions["associated_coord_full", "gain"].trigger()
        actions["associated_coord_profile", "gain"].trigger()
        selected, full, profile = parent._childtool_indices

        # Moving the cursor and changing its bin must not change these selections.
        area.set_bin(axis=1, value=1)
        area.set_index(axis=1, value=0)
        area.set_index(axis=2, value=2)
        updated = (scan + 50.0).assign_coords(gain=scan.gain * 2.0, z=[0.0, 0.8, 1.0])
        area.replace_source_data(updated.drop_vars("gain"))
        workspace = tmp_path / "plot-children.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        graph = manager._operations.graph

        def check(uid, data):
            # A nonuniform hidden axis records indices. Only the two profile
            # actions reduce the three samples around the original cursor.
            expected = (
                data if uid == full else data.isel(y=slice(1, 4), z=1).qsel.mean("y")
            )
            if uid != selected:
                expected = expected.coords["gain"]
            child = manager._child_node(uid)
            xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
            _assert_transform_copy(
                manager,
                child,
                "selected" if uid == selected else "coordinate",
                expected,
                monkeypatch,
            )

        for uid in (selected, full, profile):
            assert graph.followed_entries(uid) == {manager._node_for_target(0).uid}
            assert graph.is_stale(uid)
            check(uid, scan)
        graph.refresh(selected)
        assert not graph.is_stale(selected)
        check(selected, updated.drop_vars("gain"))
        for uid in (full, profile):
            before = graph.current_revision(uid), graph.revision_ids
            with pytest.raises(ValueError, match="gain"):
                graph.refresh(uid)
            assert (graph.current_revision(uid), graph.revision_ids) == before
            assert graph.is_stale(uid)
            check(uid, scan)

        manager.get_imagetool(0).slicer_area.replace_source_data(updated)
        graph.refresh(full)
        assert not graph.is_stale(full)
        check(full, updated)
        assert graph.is_stale(profile)
        check(profile, scan)
        graph.refresh(profile)
        assert not graph.is_stale(profile)
        check(profile, updated)


@pytest.mark.parametrize("placement", ["nest", "detach", "replace"])
@pytest.mark.parametrize("action", ["path", "mask"])
def test_roi_submits_filtered_scan_and_edits_saved_vertices(
    interpolation_tools, monkeypatch, accept_dialog, placement, action
):
    manager, source, _ = interpolation_tools
    area = source.slicer_area
    raw = (area.displayed_data**2).assign_coords(x=[0.0, 0.5, 2.0])
    area.replace_source_data(raw)
    area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
    displayed = raw - raw.min("x")
    graph = manager._operations.graph
    before = graph.entry_ids, graph.revision_ids
    plot = area.main_image
    plot.add_roi()
    (roi,) = plot._roi_list
    # The first handle maps from display index 1 to x = 0.5.
    roi.setPoints([(1, 0), (2, 0), (2, 3)], closed=True)
    menu = roi.getMenu()
    trigger = (
        menu.slice_path_act.trigger if action == "path" else menu.mask_roi_act.trigger
    )
    name = "path_slice" if action == "path" else "masked"

    def configure(dialog):
        dialog.launch_mode_combo.setCurrentIndex(
            dialog.launch_mode_combo.findData(placement)
        )
        if action == "path":
            dialog._step_spin.setValue(0.125)
            dialog._dim_name_line.setText("distance")
        else:
            dialog._drop_check.setChecked(True)

    accept_dialog(
        trigger, pre_call=configure, accept_call=lambda dialog: dialog.reject()
    )
    assert (graph.entry_ids, graph.revision_ids) == before
    assert not source._childtool_indices
    xr.testing.assert_identical(area.displayed_data, displayed)
    with monkeypatch.context() as patch:
        patch.setattr(
            "erlab.interactive.imagetool.dialogs.DataTransformDialog.process_data",
            lambda *_: pytest.fail("Applied ROI outside the graph"),
        )
        accept_dialog(trigger, pre_call=configure)
    if placement == "replace":
        result = source
        assert area._accepted_filter_provenance_operation is None
    else:
        result = (
            manager._child_node(source._childtool_indices[0])
            if placement == "nest"
            else manager._node_for_target(2)
        )
        assert graph.followed_entries(result.uid) == {source.uid}
        plot.clear_rois()

    ((origin, recorded),) = graph.revision(
        graph.source_revision(result.uid)
    ).producer.operands
    assert origin.slot == "data"
    xr.testing.assert_identical(graph.data(recorded), displayed)
    if placement != "replace":
        assert graph.current_revision(source.uid) == recorded

    def check(first, input_id, scan, *, edited=False):
        producer = _assert_transform_history(
            manager, graph.source_revision(result.uid), name
        )
        assert producer.revisions_by_slot() == {"data": input_id}
        assert producer.operation.required_coords == ("x", "y")
        if action == "path":
            expected = erlab.analysis.interpolate.slice_along_path(
                scan,
                {"x": [first, 2, 2, first], "y": [0, 0, 3, 0]},
                step_size=0.125,
                dim_name="distance",
            )
        else:
            expected = erlab.analysis.mask.mask_with_polygon(
                scan,
                np.array([[first, 0], [2, 0], [2, 3]]),
                dims=("x", "y"),
                drop=True,
                invert=edited,
            )
        xr.testing.assert_identical(result.slicer_area.displayed_data, expected)
        _assert_transform_copy(manager, result, name, expected, monkeypatch)

    check(0.5, recorded, displayed)
    if placement != "nest":
        return

    # Change the live grid after removing the drawn ROI. Editing must use the
    # original input and leave this newer grid pending for Refresh.
    area.replace_source_data(raw.assign_coords(x=[0.0, 1.0, 2.0]))
    assert graph.is_stale(result.uid)
    manager._set_metadata_node(result)
    row = next(
        row
        for row in result.derivation_display_rows
        if row.application_id == graph.source_revision(result.uid)
    )

    def edit(dialog):
        assert dialog._vertex_table.rowCount() == 3
        assert float(dialog._vertex_table.item(0, 0).text()) == 0.5
        dialog._vertex_table.item(0, 0).setText("0")
        if action == "mask":
            assert dialog._drop_check.isChecked()
            dialog._invert_check.setChecked(True)
        else:
            assert dialog._closed_check.isChecked()

    editor = manager._provenance_edit_controller
    assert editor.can_edit_row(row) == (True, "")
    accept_dialog(lambda: editor.edit_row(row), pre_call=edit)
    check(0.0, recorded, displayed, edited=True)
    assert graph.is_stale(result.uid)
    assert graph.followed_entries(result.uid) == {source.uid}
    graph.refresh(result.uid)
    assert not graph.is_stale(result.uid)
    check(0.0, graph.current_revision(source.uid), area.displayed_data, edited=True)


def test_scalar_shift_records_the_displayed_input(
    qtbot, interpolation_tools, monkeypatch
):
    manager, source, _ = interpolation_tools
    area = source.slicer_area
    area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
    displayed = area.displayed_data
    dialog = ShiftDialog(area)
    qtbot.addWidget(dialog)
    operation = ShiftOperation(shift=0.5, negate=True, along="x", cval=0.0)
    dialog.restore_transform_operation(operation)
    dialog.launch_mode_combo.setCurrentIndex(dialog.launch_mode_combo.findData("nest"))
    dialog.accept()
    (uid,) = source._childtool_indices
    graph = manager._operations.graph
    producer = _assert_transform_history(manager, graph.source_revision(uid), "shifted")
    assert producer.operation == operation
    assert producer.revisions_by_slot() == {"data": graph.current_revision(source.uid)}
    expected = erlab.analysis.transform.shift(displayed, -0.5, along="x", cval=0.0)
    result = manager._child_node(uid)
    xr.testing.assert_identical(result.slicer_area.displayed_data, expected)
    _assert_transform_copy(manager, result, "shifted", expected, monkeypatch)


def _image_scan():
    return xr.DataArray(
        np.random.default_rng(7).uniform(1.0, 20.0, (11, 11)),
        dims=("alpha", "eV"),
        coords={"alpha": np.arange(-5.0, 6.0), "eV": np.arange(11.0) / 4},
        name="spectrum",
    )


_MESH_OPTIONS = {
    "first_order_peaks": ((5, 5), (5, 7), (3, 5)),
    "order": 1,
    "n_pad": 0,
    "roi_hw": 2,
    "method": "circular",
}


@pytest.mark.parametrize(
    ("dialog_type", "operation", "last"),
    [
        (
            _ImageDerivativeDialog,
            ImageDerivativeOperation(
                method="diffn", kwargs={"coord": "eV", "order": 2}
            ),
            lambda scan: scan.isel(eV=slice(3)),
        ),
        (
            _DenoiseDialog,
            DenoiseOperation(),
            lambda scan: scan.assign_coords(alpha=scan.alpha**3),
        ),
        (
            _RemoveMeshDialog,
            RemoveMeshOperation(**_MESH_OPTIONS),
            lambda scan: scan.isel(eV=slice(7)),
        ),
    ],
)
def test_image_transform_checks_last_scan_before_calculating(
    qtbot, interpolation_tools, monkeypatch, dialog_type, operation, last
):
    manager, source, second = interpolation_tools
    first_scan = _image_scan()
    last_scan = last(first_scan).rename("reference")
    source.slicer_area.replace_source_data(first_scan)
    second.slicer_area.replace_source_data(last_scan)
    select_tools(manager, [0, 1])
    dialog = dialog_type(source.slicer_area, batch_manager=manager)
    qtbot.addWidget(dialog)
    dialog.restore_transform_operation(operation)
    failure = Mock()
    monkeypatch.setattr(manager._actions_controller, "_show_batch_error", failure)
    monkeypatch.setattr(
        type(operation),
        "evaluate",
        lambda *_: pytest.fail("Calculated before validation"),
    )
    graph = manager._operations.graph
    before = graph.entry_ids, graph.revision_ids
    histories = [node.slicer_area.history_states() for node in (source, second)]
    dialog.accept()
    failure.assert_called_once()
    assert failure.call_args.kwargs["target"] == 1
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
    assert (graph.entry_ids, graph.revision_ids) == before
    assert [node.slicer_area.history_states() for node in (source, second)] == histories
    xr.testing.assert_identical(source.slicer_area.displayed_data, first_scan)
    xr.testing.assert_identical(second.slicer_area.displayed_data, last_scan)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("placement", ["nest", "detach", "replace"])
@pytest.mark.parametrize(
    ("dialog_type", "operation", "output_name", "calculate"),
    [
        (
            RotationDialog,
            RotateOperation(
                angle=35, axes=("x", "y"), center=(1, 2), reshape=False, order=3
            ),
            "rotated",
            lambda data: erlab.analysis.transform.rotate(
                data, 35, axes=("x", "y"), center=(1, 2), reshape=False, order=3
            ),
        ),
        (
            SymmetrizeDialog,
            SymmetrizeOperation(dim="y", center=2, average=True, mode="valid"),
            "symmetrized",
            lambda data: erlab.analysis.transform.symmetrize(
                data, "y", center=2, average=True, mode="valid"
            ),
        ),
        (
            SymmetrizeNfoldDialog,
            SymmetrizeNfoldOperation(
                fold=3, axes=("x", "y"), center={"y": 2, "x": 1}, reshape=False
            ),
            "symmetrized",
            lambda data: erlab.analysis.transform.symmetrize_nfold(
                data, 3, axes=("x", "y"), center={"y": 2, "x": 1}, reshape=False
            ),
        ),
        (
            SortByDialog,
            SortByOperation(variables=("priority", "x"), ascending=False),
            "sorted_data",
            lambda data: data.sortby(["priority", "x"], ascending=False),
        ),
        (
            ThinDialog,
            ThinOperation(mode="global", factor=2),
            "thinned",
            lambda data: data.thin(2),
        ),
        (
            ThinDialog,
            ThinOperation(mode="per_dim", factors={"y": 3}),
            "thinned",
            lambda data: data.thin(y=3),
        ),
        (
            AggregateDialog,
            QSelAggregationOperation(dims=("x",), func="mean"),
            "aggregated",
            lambda data: data.qsel.mean("x"),
        ),
        (
            AggregateDialog,
            QSelAggregationOperation(dims=("x",), func="sum"),
            "aggregated",
            lambda data: data.qsel.sum("x"),
        ),
        (
            LeadingEdgeDialog,
            LeadingEdgeOperation(dim="y", fraction=0.65, direction="negative"),
            "leading_edge",
            lambda data: erlab.analysis.interpolate.leading_edge(
                data, dim="y", fraction=0.65, direction="negative", on_failure="raise"
            ),
        ),
        (
            CoarsenDialog,
            CoarsenOperation(
                dim={"x": 2},
                boundary="pad",
                side="right",
                coord_func="max",
                reducer="sum",
            ),
            "coarsened",
            lambda data: data.coarsen(
                x=2, boundary="pad", side="right", coord_func="max"
            ).sum(),
        ),
        (
            DivideByCoordDialog,
            DivideByCoordOperation(coord_name="monitor"),
            "divided",
            lambda data: (data / data.coords["monitor"]).rename(data.name),
        ),
        (
            SqueezeDialog,
            SqueezeOperation(dims=("delay",), drop=True),
            "squeezed",
            lambda data: data.squeeze("delay", drop=True),
        ),
        (
            SwapDimsDialog,
            SwapDimsOperation(mapping={"x": "monitor"}, require_coords=True),
            "swapped",
            lambda data: data.swap_dims(x="monitor"),
        ),
        (
            RenameDimsCoordsDialog,
            RenameDimsCoordsOperation(mapping={"x": "angle", "monitor": "current"}),
            "renamed",
            lambda data: data.rename(x="angle", monitor="current"),
        ),
        (
            AssignAttrsDialog,
            AssignAttrsOperation(attrs={"temperature": 21.5, "calibrated": True}),
            "updated",
            lambda data: data.assign_attrs(temperature=21.5, calibrated=True),
        ),
        (
            AssignCoordsDialog,
            AffineCoordOperation(
                coord_name="x",
                scale=2.0,
                offset=4.5,
                offset_coord="hv",
                offset_coord_sign=-1,
            ),
            "edited",
            lambda data: data.assign_coords(
                x=data.x.copy(data=2.0 * data.x.values + (4.5 - data.hv.item()))
            ),
        ),
        (
            AssignCoordsDialog,
            AssignCoordsOperation(coord_name="x", values=[-1.0, 0.0, 1.0]),
            "edited",
            lambda data: data.assign_coords(x=data.x.copy(data=[-1.0, 0.0, 1.0])),
        ),
        (
            AssignCoordsDialog,
            AssignScalarCoordOperation(
                coord_name="temperature", value=21.5, add_only=True
            ),
            "edited",
            lambda data: data.assign_coords(temperature=21.5),
        ),
        (
            AssignCoordsDialog,
            AssignCoord1DOperation(
                coord_name="polarization",
                dim="x",
                values=["LH", "LV", "LH"],
                add_only=True,
            ),
            "edited",
            lambda data: data.assign_coords(polarization=("x", ["LH", "LV", "LH"])),
        ),
        (
            AssignCoordsDialog,
            DropScalarCoordsOperation(names=("hv", "delay")),
            "edited",
            lambda data: data.reset_coords(["hv", "delay"], drop=True),
        ),
        (
            SelectionDialog,
            (
                IselOperation(kwargs={"x": slice(1, 3)}),
                SelOperation(kwargs={"y": slice(3.0, 1.0)}),
                QSelOperation(kwargs={"z": 2.0, "z_width": 3.0}),
            ),
            "selected",
            lambda data: (
                data.isel(x=slice(1, 3)).sel(y=slice(3.0, 1.0)).qsel(z=2.0, z_width=3.0)
            ),
        ),
        *[
            (
                crop,
                (
                    SelOperation(kwargs={"y": slice(3.0, 1.0)}),
                    IselOperation(kwargs={"x": slice(1, 3)}),
                ),
                "cropped",
                lambda data: data.sel(y=slice(3.0, 1.0)).isel(x=slice(1, 3)),
            )
            for crop in (CropDialog, CropToViewDialog)
        ],
        (
            InterpolationDialog,
            InterpolationOperation(coords={"x": [1.75, 0.375], "y": [0.25, 0.5, 2.5]}),
            "interpolated",
            lambda data: data.interp(x=[1.75, 0.375], y=[0.25, 0.5, 2.5]),
        ),
        (
            _UniformInterpolationDialog,
            UniformInterpolationOperation(sizes={"x": 5, "y": 6}, method="nearest"),
            "interpolated",
            lambda data: data.interp(
                x=np.linspace(*data.x.values[[0, -1]], 5),
                y=np.linspace(*data.y.values[[0, -1]], 6),
                method="nearest",
            ),
        ),
        (
            _ImageDerivativeDialog,
            ImageDerivativeOperation(
                method="diffn", kwargs={"coord": "eV", "order": 2}
            ),
            "result",
            lambda data: erlab.analysis.image.diffn(data, coord="eV", order=2),
        ),
        (
            _DenoiseDialog,
            DenoiseOperation(
                resize=(6, 8),
                tta=False,
                restore_size=False,
                num_threads=1,
                provider="cpu",
            ),
            "denoised",
            lambda data: erlab.analysis.image.ml.denoise(
                data,
                resize=(6, 8),
                tta=False,
                restore_size=False,
                num_threads=1,
                provider="cpu",
            ),
        ),
        *[
            (
                _RemoveMeshDialog,
                RemoveMeshOperation(**_MESH_OPTIONS, output=output),
                output,
                lambda data, index=index: erlab.analysis.mesh.remove_mesh(
                    data, **_MESH_OPTIONS
                )[index],
            )
            for index, output in enumerate(("corrected", "mesh"))
        ],
    ],
)
def test_transform_submits_displayed_input_once(
    qtbot,
    interpolation_tools,
    monkeypatch,
    batch,
    placement,
    dialog_type,
    operation,
    output_name,
    calculate,
):
    from erlab._provenance import Application

    manager, source, second = interpolation_tools
    area = source.slicer_area
    original = area.displayed_data
    raw = original
    operations = operation if isinstance(operation, tuple) else (operation,)
    is_selection = dialog_type in (SelectionDialog, CropDialog, CropToViewDialog)
    is_interpolation = dialog_type in (InterpolationDialog, _UniformInterpolationDialog)
    is_image = dialog_type in (
        _ImageDerivativeDialog,
        _DenoiseDialog,
        _RemoveMeshDialog,
    )
    if isinstance(operation, SortByOperation):
        # The tie requires the second key. Reversing the keys changes the result.
        raw = raw.assign_coords(priority=("x", [1, 1, 0]))
    elif isinstance(operation, LeadingEdgeOperation):
        # Each row has a different rising edge even after subtracting the minimum.
        raw = raw.copy(
            data=np.array([[2, 40, 8, 4], [3, 10, 50, 3], [4, 8, 12, 60]], dtype=float)
        )
    elif isinstance(operation, SqueezeOperation):
        raw = raw.expand_dims(delay=[0.5], axis=-1)
    elif is_interpolation:
        raw = (raw**2).assign_coords(x=[0.0, 0.75, 2.0])
    elif is_image:
        raw = _image_scan()
        if dialog_type is _DenoiseDialog:
            # Exercise the public resampling and normalization without an ONNX runtime.
            from erlab.analysis.image.ml import _denoise

            monkeypatch.setattr(
                _denoise, "_load_session", lambda *a, **kw: (None, None)
            )
            monkeypatch.setattr(
                _denoise, "_predict", lambda _s, image, _tta, **kw: image
            )
    elif dialog_type is AssignCoordsDialog:
        raw = raw.assign_coords(hv=21.25, delay=0.5, temperature_setpoint=20.0)
        raw.coords["x"].attrs = {"units": "eV", "calibration": "sample"}
    elif is_selection:
        # The nonuniform axis needs indices and the descending axis needs labels.
        raw = (_provenance_paste_test_data("scan") ** 3).assign_coords(
            x=[0.0, 0.2, 2.0], y=[3.0, 2.0, 1.0, 0.0], z=np.arange(5.0)
        )
    elif isinstance(
        operation,
        (DivideByCoordOperation, SwapDimsOperation, RenameDimsCoordsOperation),
    ):
        raw = raw.assign_coords(monitor=("x", [2.0, 3.0, 5.0]))
    if raw is not original:
        area.replace_source_data(raw)
    dim = "alpha" if is_image else "x"
    area.apply_filter_operation(NormalizeOperation(dims=(dim,), mode="min"))
    targets = [(source, raw - raw.min(dim))]
    if batch:
        other = (raw**2 + 10).rename("reference")
        if isinstance(operation, LeadingEdgeOperation):
            # Direction follows the physical coordinate, even on a descending grid.
            other = other.assign_coords(y=[-2.0, -1.5, 0.0, 1.5]).isel(
                y=slice(None, None, -1)
            )
        elif "monitor" in other.coords:
            # Each window must use its own coordinate values.
            other = other.assign_coords(monitor=("x", [4.0, 6.0, 8.0]))
        elif isinstance(operation, AssignAttrsOperation):
            other = other.assign_attrs(detector="reference", temperature=15.0)
        elif dialog_type is AssignCoordsDialog:
            other = other.assign_coords(hv=40.5, delay=1.0)
            other.coords["x"].attrs = {"units": "eV", "calibration": "reference"}
        elif is_selection:
            other = other.assign_coords(x=other.x * 2, y=other.y + 0.5)
        elif is_interpolation:
            # Sorting the input must not change the first and last target points.
            other = other.assign_coords(x=[3.0, 1.25, -1.0], y=[2.75, 4.25, -0.75, 0.0])
        elif is_image:
            other = other.assign_coords(eV=other.eV * 2, alpha=other.alpha / 2)
        second.slicer_area.replace_source_data(other)
        targets.append((second, other))
        select_tools(manager, [0, 1])
    if dialog_type is SelectionDialog:
        area.set_index(axis=2, value=2)
        area.set_bin(axis=2, value=3)
    elif dialog_type is CropDialog:
        area.add_cursor()
        for cursor, (x, y) in enumerate(((2, 0), (1, 2))):
            area.set_index(axis=0, value=x, cursor=cursor)
            area.set_index(axis=1, value=y, cursor=cursor)
    elif dialog_type is CropToViewDialog:
        area.set_manual_limits({"x_idx": [0.75, 2.0], "y": [1.0, 3.0]})
    dialog = dialog_type(area, batch_manager=manager if batch else None)
    qtbot.addWidget(dialog)
    if dialog_type is SelectionDialog:
        x, y, z = dialog.rows
        x.restore_indexer(method="isel", indexer=slice(1, 3))
        y.restore_indexer(method="sel", indexer=slice(3.0, 1.0))
        z.use_check.setChecked(True)
    elif dialog_type in (CropDialog, CropToViewDialog):
        dialog.dim_checks["x"].setChecked(True)
        dialog.dim_checks["y"].setChecked(True)
    else:
        dialog.restore_transform_operation(operation)
    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData(placement)
    )

    apply = Application.apply
    calls = []
    inputs = []

    def record_call(application, operands, **kwargs):
        inputs.append(operands[application.revisions_by_slot()["data"]])
        calls.append(application.operation)
        return apply(application, operands, **kwargs)

    edits = []
    replacements = Mock()
    manager._sigDataReplaced.connect(replacements)
    for node, displayed in targets:
        xr.testing.assert_identical(node.slicer_area.displayed_data, displayed)
        node.slicer_area.sigDataEdited.connect(lambda uid=node.uid: edits.append(uid))
    with monkeypatch.context() as patch:
        patch.setattr(Application, "apply", record_call)
        dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert calls == list(operations) * len(targets)
    assert replacements.call_count == (1 if placement == "replace" else 0)
    assert edits == (
        [node.uid for node, _ in targets] if placement == "replace" else []
    )
    graph = manager._operations.graph

    def check_result(result, data):
        expected = calculate(data)
        shown = result.slicer_area.displayed_data
        xr.testing.assert_identical(shown, expected)
        copied = _assert_transform_copy(
            manager, result, output_name, expected, monkeypatch
        )
        if dialog_type is AssignCoordsDialog:
            # xarray's identity check ignores coordinate order.
            retained = [name for name in data.coords if name in expected.coords]
            added = [name for name in expected.coords if name not in data.coords]
            assert tuple(shown.coords) == tuple(copied.coords) == (*retained, *added)

    for index, ((node, displayed), evaluated) in enumerate(
        zip(targets, inputs[:: len(operations)], strict=True), start=2
    ):
        xr.testing.assert_identical(evaluated, displayed)
        if placement == "replace":
            result = node
            assert node.slicer_area._accepted_filter_provenance_operation is None
        elif placement == "nest":
            (child_uid,) = node._childtool_indices
            result = manager._child_node(child_uid)
        else:
            result = manager._node_for_target(index)
        revision = output = graph.source_revision(result.uid)
        for step in reversed(operations):
            producer = _assert_transform_history(
                manager, revision, output_name if revision == output else None
            )
            assert producer.operation == step
            ((origin, revision),) = producer.operands
            assert origin.slot == "data"
        if placement != "replace":
            assert revision == graph.current_revision(node.uid)
            assert graph.followed_entries(result.uid) == {node.uid}
            xr.testing.assert_identical(node.slicer_area.displayed_data, displayed)
        check_result(result, displayed)
        if placement == "detach":
            updated = (displayed + 10).rename(displayed.name)
            if isinstance(operation, SortByOperation):
                updated = updated.assign_coords(priority=("x", [0, 1, 1]))
            elif isinstance(operation, LeadingEdgeOperation):
                updated = updated.assign_coords(y=updated.y + 0.25)
            elif "monitor" in updated.coords:
                updated = updated.assign_coords(monitor=updated.monitor * 2)
            elif dialog_type is AssignCoordsDialog:
                updated = updated.assign_coords(hv=updated.hv.item() + 1.5)
                updated.coords["x"].attrs = {"units": "eV", "calibration": "updated"}
            elif is_selection:
                updated = updated.assign_coords(x=updated.x + 2, y=updated.y - 0.25)
            elif is_interpolation:
                updated = updated.assign_coords(x=updated.x + 0.25, y=updated.y * 1.5)
            elif is_image:
                updated = updated.assign_coords(eV=updated.eV * 1.5)
            node.slicer_area.replace_source_data(updated)
            assert graph.is_stale(result.uid)
            check_result(result, displayed)
            graph.refresh(result.uid)
            qtbot.wait_until(
                lambda uid=result.uid: graph.pending_request(uid) is None, timeout=15000
            )
            check_result(result, updated)


@pytest.mark.parametrize(("index", "output"), [(0, "corrected"), (1, "mesh")])
def test_image_transform_reopens_derivative_of_selected_mesh_output(
    qtbot, interpolation_tools, monkeypatch, tmp_path, index, output
):
    manager, source, _ = interpolation_tools
    original = _image_scan()
    source.slicer_area.replace_source_data(original)
    mesh = _RemoveMeshDialog(source.slicer_area)
    qtbot.addWidget(mesh)
    operation = RemoveMeshOperation(**_MESH_OPTIONS, output=output)
    mesh.restore_transform_operation(operation)
    mesh.launch_mode_combo.setCurrentIndex(mesh.launch_mode_combo.findData("nest"))
    mesh.accept()
    (uid,) = source._childtool_indices
    derivative = _ImageDerivativeDialog(manager.get_imagetool(uid).slicer_area)
    qtbot.addWidget(derivative)
    derivative.restore_transform_operation(
        ImageDerivativeOperation(method="diffn", kwargs={"coord": "eV", "order": 2})
    )
    derivative.launch_mode_combo.setCurrentIndex(
        derivative.launch_mode_combo.findData("replace")
    )
    derivative.accept()
    assert derivative.result() == QtWidgets.QDialog.DialogCode.Accepted

    updated = (original**2).assign_coords(eV=original.eV * 2)
    source.slicer_area.replace_source_data(updated)
    path = tmp_path / "mesh.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    child = manager._child_node(uid)
    graph = manager._operations.graph

    def check_result(data):
        selected = erlab.analysis.mesh.remove_mesh(data, **_MESH_OPTIONS)[index]
        expected = erlab.analysis.image.diffn(selected, coord="eV", order=2)
        xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
        revision = graph.revision(graph.current_revision(uid))
        ((_, mesh_revision),) = revision.producer.operands
        assert graph.revision(mesh_revision).producer.operation == operation
        _assert_transform_copy(manager, child, "result", expected, monkeypatch)

    assert graph.is_stale(uid)
    check_result(original)
    graph.refresh(uid)
    assert not graph.is_stale(uid)
    check_result(updated)


def test_edit_mesh_output_updates_display_and_copied_variable(
    qtbot, interpolation_tools, monkeypatch, accept_dialog
):
    manager, source, _ = interpolation_tools
    scan = _image_scan()
    source.slicer_area.replace_source_data(scan)
    dialog = _RemoveMeshDialog(source.slicer_area)
    qtbot.addWidget(dialog)
    dialog.restore_transform_operation(
        RemoveMeshOperation(**_MESH_OPTIONS, output="corrected")
    )
    dialog.launch_mode_combo.setCurrentIndex(dialog.launch_mode_combo.findData("nest"))
    dialog.accept()
    (uid,) = source._childtool_indices
    result = manager._child_node(uid)
    manager._set_metadata_node(result)
    graph = manager._operations.graph
    row = next(
        row
        for row in result.derivation_display_rows
        if row.application_id == graph.current_revision(uid)
    )
    editor = manager._provenance_edit_controller
    assert editor.can_edit_row(row) == (True, "")

    def select_mesh(widget):
        widget.output_combo.setCurrentIndex(widget.output_combo.findData("mesh"))

    accept_dialog(lambda: editor.edit_row(row), pre_call=select_mesh)
    _, expected = erlab.analysis.mesh.remove_mesh(scan, **_MESH_OPTIONS)
    xr.testing.assert_identical(result.slicer_area.displayed_data, expected)
    _assert_transform_copy(manager, result, "mesh", expected, monkeypatch)


def test_coordinate_editor_reopen_keeps_original_result_on_name_conflict(
    qtbot, interpolation_tools, monkeypatch, tmp_path
):
    manager, source, _ = interpolation_tools
    original = source.slicer_area.displayed_data.assign_coords(hv=21.25)
    source.slicer_area.replace_source_data(original)
    dialog = AssignCoordsDialog(source.slicer_area)
    qtbot.addWidget(dialog)
    dialog.restore_transform_operation(
        AffineCoordOperation(
            coord_name="x",
            scale=1.0,
            offset=0.5,
            offset_coord="hv",
            offset_coord_sign=-1,
        )
    )
    dialog.launch_mode_combo.setCurrentIndex(dialog.launch_mode_combo.findData("nest"))
    dialog.accept()
    (uid,) = source._childtool_indices
    add = AssignCoordsDialog(manager.get_imagetool(uid).slicer_area)
    qtbot.addWidget(add)
    add.restore_transform_operation(
        AssignScalarCoordOperation(coord_name="temperature", value=15.0, add_only=True)
    )
    add.launch_mode_combo.setCurrentIndex(add.launch_mode_combo.findData("replace"))
    add.accept()
    assert add.result() == QtWidgets.QDialog.DialogCode.Accepted

    updated = original.assign_coords(hv=40.0)
    source.slicer_area.replace_source_data(updated.assign_coords(temperature=30.0))
    path = tmp_path / "calibration.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    child = manager._child_node(uid)
    graph = manager._operations.graph
    before = graph.current_revision(uid)
    with pytest.raises(ValueError, match="temperature"):
        graph.refresh(uid)
    assert graph.current_revision(uid) == before
    assert graph.is_stale(uid)

    def check(data):
        expected = data.assign_coords(
            x=data.x + (0.5 - data.hv.item()), temperature=15.0
        )
        xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
        _assert_transform_copy(manager, child, "edited", expected, monkeypatch)

    check(original)
    manager.get_imagetool(0).slicer_area.replace_source_data(updated)
    graph.refresh(uid)
    assert not graph.is_stale(uid)
    check(updated)


def test_scan_preparation_preserves_stale_result_until_valid_refresh(
    qtbot, interpolation_tools, monkeypatch, tmp_path
):
    manager, source, _ = interpolation_tools
    scan = source.slicer_area.displayed_data.expand_dims(
        delay=[0.5], axis=-1
    ).assign_coords(monitor=("x", [2.0, 3.0, 5.0]), angle=("x", [-1.0, 0.0, 1.0]))
    source.slicer_area.replace_source_data(scan)
    steps = (
        (SqueezeDialog, SqueezeOperation(dims=("delay",))),
        (DivideByCoordDialog, DivideByCoordOperation(coord_name="monitor")),
        (
            SwapDimsDialog,
            SwapDimsOperation(mapping={"x": "angle"}, require_coords=True),
        ),
        (RenameDimsCoordsDialog, RenameDimsCoordsOperation(mapping={"y": "energy"})),
        (
            CoarsenDialog,
            CoarsenOperation(
                dim={"energy": 2},
                boundary="exact",
                side="left",
                coord_func="mean",
                reducer="sum",
            ),
        ),
        (AssignAttrsDialog, AssignAttrsOperation(attrs={"units": "counts/mA"})),
    )
    node = source
    for dialog_type, operation in steps:
        dialog = dialog_type(node.slicer_area)
        qtbot.addWidget(dialog)
        dialog.restore_transform_operation(operation)
        placement = "nest" if node is source else "replace"
        dialog.launch_mode_combo.setCurrentIndex(
            dialog.launch_mode_combo.findData(placement)
        )
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        (uid,) = source._childtool_indices
        node = manager._child_node(uid)

    invalid = scan.assign_coords(monitor=("x", [4.0, 0.0, 6.0]))
    source.slicer_area.replace_source_data(invalid)
    path = tmp_path / "prepared.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(path)
    assert controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    child = manager._child_node(uid)
    source = manager._node_for_target(0)
    assert graph.followed_entries(uid) == {source.uid}

    def check_result(data):
        squeezed = data.squeeze("delay")
        expected = (
            (squeezed / squeezed.monitor)
            .rename(data.name)
            .swap_dims(x="angle")
            .rename(y="energy")
            .coarsen(energy=2)
            .sum()
            .assign_attrs(units="counts/mA")
        )
        xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
        _assert_transform_copy(manager, child, "updated", expected, monkeypatch)

    before = graph.current_revision(uid)
    assert graph.is_stale(uid)
    with pytest.raises(ValueError, match="zero"):
        graph.refresh(uid)
    assert graph.current_revision(uid) == before
    assert graph.is_stale(uid)
    check_result(scan)

    source.slicer_area.replace_source_data(scan.drop_vars("angle"))
    with pytest.raises(ValueError, match="angle"):
        graph.refresh(uid)
    assert graph.current_revision(uid) == before
    assert graph.is_stale(uid)

    updated = scan.assign_coords(monitor=("x", [4.0, 2.0, 6.0]))
    source.slicer_area.replace_source_data(updated)
    graph.refresh(uid)
    assert not graph.is_stale(uid)
    check_result(updated)


def test_sort_then_thin_preserves_stale_inputs_on_reopen(
    qtbot, interpolation_tools, monkeypatch, tmp_path
):
    manager, source, _ = interpolation_tools
    original = source.slicer_area.displayed_data.assign_coords(rank=("x", [2, 1, 2]))
    source.slicer_area.replace_source_data(original)
    sort = SortByDialog(source.slicer_area)
    qtbot.addWidget(sort)
    sort.restore_transform_operation(SortByOperation(variables=("rank", "x")))
    sort.launch_mode_combo.setCurrentIndex(sort.launch_mode_combo.findData("nest"))
    sort.accept()
    (uid,) = source._childtool_indices
    thin = ThinDialog(manager.get_imagetool(uid).slicer_area)
    qtbot.addWidget(thin)
    thin.restore_transform_operation(ThinOperation(mode="per_dim", factors={"x": 2}))
    thin.launch_mode_combo.setCurrentIndex(thin.launch_mode_combo.findData("replace"))
    thin.accept()
    assert thin.result() == QtWidgets.QDialog.DialogCode.Accepted

    updated = original.assign_coords(rank=("x", [2, 2, 1]))
    source.slicer_area.replace_source_data(updated)
    workspace = tmp_path / "sorted.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(workspace)
    assert controller.loading._load_workspace_file(
        workspace, replace=True, associate=True, mark_dirty=False, select=False
    )
    area = manager.get_imagetool(uid).slicer_area
    child = manager._child_node(uid)
    graph = manager._operations.graph
    assert graph.followed_entries(uid) == {manager._node_for_target(0).uid}

    def check_result(data):
        expected = data.sortby(["rank", "x"]).thin(x=2)
        xr.testing.assert_identical(area.displayed_data, expected)
        _assert_transform_copy(manager, child, "thinned", expected, monkeypatch)

    assert graph.is_stale(uid)
    check_result(original)
    graph.refresh(uid)
    assert not graph.is_stale(uid)
    check_result(updated)


@pytest.mark.parametrize(
    ("placement", "failure"),
    [
        ("replace", "axes"),
        ("replace", "install"),
        ("nest", "install"),
        ("nest", "registration"),
        ("detach", "install"),
    ],
)
def test_batch_rotate_failure_keeps_every_window(
    qtbot, interpolation_tools, monkeypatch, placement, failure
):
    manager, first, last = interpolation_tools
    _managed_interpolation_dialog(qtbot, first, last).accept()
    (child_uid,) = first._childtool_indices
    graph = manager._operations.graph
    if failure == "axes":
        other = last.slicer_area.displayed_data.rename(y="other")
        last.slicer_area.replace_source_data(other)
    first.slicer_area.apply_filter_operation(
        NormalizeOperation(dims=("x",), mode="min")
    )
    manager.tree_view.clearSelection()
    select_tools(manager, [0, 1])
    dialog = RotationDialog(first.slicer_area, batch_manager=manager)
    qtbot.addWidget(dialog)
    dialog.angle_spin.setValue(30)
    dialog.reshape_check.setChecked(False)
    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData(placement)
    )
    original = {
        uid: (node.snapshot_token, node.slicer_area.displayed_data.copy())
        for uid, node in manager._tool_graph.nodes.items()
    }
    revisions = graph.revision_ids
    current = {uid: graph.current_revision(uid) for uid in graph.entry_ids}
    store = manager._provenance_revisions
    saved = store.revision_ids
    adopt = store.adopt_result
    installed = []
    unregistered = []
    add_child = manager.add_imagetool_child

    def fail_registration(tool, parent, **kwargs):
        if parent == last.uid:
            unregistered.append(tool)
            raise OSError("Could not register the second window")
        return add_child(tool, parent, **kwargs)

    def fail_second(revision_id, data, spec, owner, **kwargs):
        installed.append(owner)
        if len(installed) == 2:
            raise OSError("Could not save the second result")
        adopt(revision_id, data, spec, owner, **kwargs)

    errors = Mock()
    changed = Mock()
    manager.tree_view.model().rowsInserted.connect(changed)
    manager.tree_view.model().rowsRemoved.connect(changed)
    shown = []
    show = erlab.interactive.imagetool.ImageTool.showEvent

    def record_show(tool, event):
        shown.append(tool)
        show(tool, event)

    monkeypatch.setattr(erlab.interactive.imagetool.ImageTool, "showEvent", record_show)
    manager._sigDataReplaced.connect(changed)
    for node in (first, last):
        node.slicer_area.sigDataEdited.connect(changed)
    if failure == "registration":
        monkeypatch.setattr(manager, "add_imagetool_child", fail_registration)
    else:
        monkeypatch.setattr(store, "adopt_result", fail_second)
    monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", errors)
    manager._workspace_controller._mark_workspace_clean()
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
    assert not manager.is_workspace_modified
    errors.assert_called_once()
    assert last.display_text in errors.call_args.kwargs["informative_text"]
    if failure == "registration":
        (window,) = unregistered
        assert not window.isVisible()
    assert not shown
    changed.assert_not_called()
    assert len(installed) == (2 if failure == "install" else 0)
    assert manager._tool_graph.nodes.keys() == original.keys()
    assert list(first._childtool_indices) == [child_uid]
    assert not last._childtool_indices
    assert store.revision_ids == saved
    assert graph.revision_ids == revisions
    assert {uid: graph.current_revision(uid) for uid in graph.entry_ids} == current
    for uid, (token, expected) in original.items():
        node = manager._node_for_target(uid)
        assert node.snapshot_token == token
        xr.testing.assert_identical(node.slicer_area.displayed_data, expected)


@pytest.mark.parametrize("replaced", ["parent", "child"])
def test_replace_stale_child_explains_how_to_recover(
    qtbot, interpolation_tools, monkeypatch, replaced
):
    manager, parent, _ = interpolation_tools
    original = parent.slicer_area.displayed_data
    uid = manager.add_imagetool_child(
        itool(original, manager=False, execute=False),
        parent.index,
        show=False,
        source_spec=full_data(),
    )
    child = manager._child_node(uid)
    if replaced == "parent":
        parent.slicer_area.replace_source_data(original * 2)
        displayed = original
    else:
        displayed = original * 2
        manager._data_replace([displayed], [uid])
        graph = manager._operations.graph
        assert not list(graph.recorded_inputs(uid))
        assert graph.followed_entries(uid) == {parent.uid}
    assert child.source_state == "stale"
    dialog = RotationDialog(child.slicer_area)
    qtbot.addWidget(dialog)
    dialog.restore_transform_operation(
        RotateOperation(angle=35, axes=("x", "y"), center=(1, 2), reshape=False)
    )
    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData("replace")
    )
    error = Mock()
    monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", error)
    dialog.accept()
    error.assert_called_once()
    manager._set_metadata_node(child)
    update = manager.metadata_provenance_page.update_button
    assert not update.isHidden()
    assert update.isEnabled()
    assert update.text() in error.call_args.kwargs["informative_text"]
    assert child.has_source_binding
    xr.testing.assert_identical(child.current_source_data(), displayed)
    update.click()
    assert child.source_state == "fresh"
    xr.testing.assert_identical(
        child.current_source_data(), parent.slicer_area.displayed_data
    )
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert manager._operations.graph.followed_entries(uid) == {parent.uid}


@pytest.mark.parametrize("mode", ["single", "batch", "rollback"])
def test_rotate_replace_preserves_a_legacy_live_child(
    qtbot, interpolation_tools, monkeypatch, mode
):
    manager, source, second = interpolation_tools
    original = source.slicer_area.displayed_data
    uid = manager.add_imagetool_child(
        itool(original.copy(), manager=False, execute=False),
        source.index,
        show=False,
        source_spec=full_data(),
        source_auto_update=True,
    )
    child = manager._child_node(uid)
    child.slicer_area.apply_filter_operation(
        NormalizeOperation(dims=("y",), mode="min")
    )
    other = second.slicer_area.displayed_data.copy()
    if mode != "single":
        manager.tree_view.clearSelection()
        select_tools(manager, [1])
        select_child_tool(manager, uid)
    dialog = RotationDialog(
        child.slicer_area, batch_manager=manager if mode != "single" else None
    )
    qtbot.addWidget(dialog)
    operation = RotateOperation(angle=35, axes=("x", "y"), center=(1, 2), reshape=False)
    dialog.restore_transform_operation(operation)
    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData("replace")
    )
    rotated = erlab.analysis.transform.rotate(other, **operation.kwargs)
    errors = Mock()
    monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", errors)
    graph = manager._operations.graph
    if mode == "rollback":
        store = manager._provenance_revisions
        entries, revisions = graph.entry_ids, graph.revision_ids
        saved = store.revision_ids
        previous = child.snapshot_token
        changed = Mock()
        manager._sigDataReplaced.connect(changed)
        adopt = store.adopt_result
        installed = []

        def fail_checkpoint(revision, data, spec, owner, **kwargs):
            if owner == uid:
                installed.append(second.slicer_area.displayed_data.copy())
                raise OSError("Could not save the child checkpoint")
            return adopt(revision, data, spec, owner, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(store, "adopt_result", fail_checkpoint)
            dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
        errors.assert_called_once()
        changed.assert_not_called()
        xr.testing.assert_identical(installed[0], rotated)
        assert (graph.entry_ids, graph.revision_ids) == (entries, revisions)
        assert store.revision_ids == saved
        assert child.snapshot_token == previous
        xr.testing.assert_identical(second.slicer_area.displayed_data, other)
        xr.testing.assert_identical(
            child.slicer_area.displayed_data, original - original.min("y")
        )
    else:
        dialog.accept()
        errors.assert_not_called()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        if mode == "batch":
            xr.testing.assert_identical(second.slicer_area.displayed_data, rotated)
        assert graph.followed_entries(uid) == {source.uid}
        assert child.source_spec is None
        root, filtered, rotated_scan = graph.recorded_lineage(
            graph.current_revision(uid)
        )
        assert root.revision_id == graph.current_revision(source.uid)
        assert filtered.producer.operation.operation.op == "normalize"
        assert rotated_scan.producer.operation == operation
    assert child.source_auto_update
    updated = (original**2).rename(original.name)
    expected = updated - updated.min("y")
    if mode != "rollback":
        expected = erlab.analysis.transform.rotate(expected, **operation.kwargs)
    source.slicer_area.replace_source_data(updated)
    qtbot.wait_until(lambda: child.slicer_area.displayed_data.identical(expected))


def test_edit_profile_crop_keeps_the_physical_axis(
    qtbot, manager_context, accept_dialog, monkeypatch
):
    data = xr.DataArray(
        np.arange(5.0), dims="x", coords={"x": [0.0, 0.1, 0.4, 0.9, 1.6]}, name="scan"
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        source.slicer_area.set_manual_limits({"x_idx": [1.0, 3.0]})
        dialog = CropToViewDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.launch_mode_combo.setCurrentIndex(
            dialog.launch_mode_combo.findData("nest")
        )
        dialog.accept()
        (uid,) = source._childtool_indices
        child = manager._child_node(uid)
        xr.testing.assert_identical(
            child.slicer_area.displayed_data, data.isel(x=slice(1, 4))
        )
        manager._set_metadata_node(child)
        editor = manager._provenance_edit_controller
        revision = manager._operations.graph.current_revision(uid)
        row = next(
            row
            for row in child.derivation_display_rows
            if row.application_id == revision
        )
        assert editor.can_edit_row(row) == (True, "")

        def change_range(selection):
            (axis,) = selection.rows
            ok = selection.buttonBox.button(
                QtWidgets.QDialogButtonBox.StandardButton.Ok
            )
            assert ok.isEnabled()
            axis.restore_indexer(method="isel", indexer=1)
            assert not ok.isEnabled()
            axis.restore_indexer(method="isel", indexer=slice(2, 5))
            assert ok.isEnabled()

        accept_dialog(lambda: editor.edit_row(row), pre_call=change_range)
        expected = data.isel(x=slice(2, 5))
        xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
        _assert_transform_copy(manager, child, "cropped", expected, monkeypatch)


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("dialog_type", [RotationDialog, SelectionDialog])
def test_batch_replace_parent_and_live_child(
    qtbot, interpolation_tools, auto, dialog_type
):
    manager, parent, _ = interpolation_tools
    original = parent.slicer_area.displayed_data
    uid = manager.add_imagetool_child(
        itool(original.copy(), manager=False, execute=False),
        parent.index,
        show=False,
        source_spec=full_data(),
        source_auto_update=auto,
    )
    child = manager._child_node(uid)
    manager.tree_view.clearSelection()
    select_tools(manager, [parent.index])
    select_child_tool(manager, uid)
    dialog = dialog_type(parent.slicer_area, batch_manager=manager)
    qtbot.addWidget(dialog)
    if dialog_type is SelectionDialog:
        x, y = dialog.rows
        x.restore_indexer(method="isel", indexer=slice(1, None))
        y.restore_indexer(method="sel", indexer=slice(0.0, 2.0))

        def transform(data):
            return data.isel(x=slice(1, None)).sel(y=slice(0.0, 2.0))
    else:
        operation = RotateOperation(
            angle=35, axes=("x", "y"), center=(1, 2), reshape=False
        )
        dialog.restore_transform_operation(operation)

        def transform(data):
            return erlab.analysis.transform.rotate(data, **operation.kwargs)

    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData("replace")
    )
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    transformed = transform(original)
    xr.testing.assert_identical(parent.slicer_area.displayed_data, transformed)
    graph = manager._operations.graph
    assert graph.followed_entries(uid) == {parent.uid}
    if auto:
        qtbot.wait_until(lambda: child.source_state == "fresh")
    expected = transform(transformed) if auto else transformed
    xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
    assert child.source_state == ("fresh" if auto else "stale")
    assert child.source_auto_update == auto


@pytest.mark.parametrize("batch", [False, True])
def test_rotational_symmetrize_replace_keeps_filtered_recipe_and_auto(
    qtbot, accept_dialog, interpolation_tools, monkeypatch, tmp_path, batch
):
    manager, source, target = interpolation_tools
    raw = source.slicer_area.displayed_data
    grid = raw.assign_coords(x=[0.0, 0.75, 1.5]).rename("grid")
    target.slicer_area.replace_source_data(grid)
    _managed_interpolation_dialog(qtbot, source, target).accept()
    (uid,) = source._childtool_indices
    child = manager._child_node(uid)
    graph = manager._operations.graph
    graph.set_auto(uid, enabled=True)
    child.slicer_area.apply_filter_operation(
        NormalizeOperation(dims=("y",), mode="min")
    )
    filtered = graph.current_revision(uid)
    operation = SymmetrizeNfoldOperation(
        fold=3, axes=("x", "y"), center={"y": 2, "x": 1}, reshape=False
    )
    if batch:
        _managed_interpolation_dialog(qtbot, source, target, "detach").accept()
        manager.tree_view.clearSelection()
        select_tools(manager, [2])
        select_child_tool(manager, uid)
    dialog = SymmetrizeNfoldDialog(
        child.slicer_area, batch_manager=manager if batch else None
    )
    qtbot.addWidget(dialog)
    dialog.restore_transform_operation(operation)
    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData("replace")
    )
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert graph.followed_entries(uid) == {source.uid, target.uid}
    assert graph.entry(uid).auto
    revision = graph.source_revision(uid)
    assert graph.revision(revision).producer.revisions_by_slot() == {"data": filtered}
    manager.tree_view.clearSelection()

    def expected(data, fold):
        scan = data.interp_like(grid)
        return erlab.analysis.transform.symmetrize_nfold(
            scan - scan.min("y"),
            fold,
            axes=("x", "y"),
            center={"y": 2, "x": 1},
            reshape=False,
        )

    xr.testing.assert_identical(child.slicer_area.displayed_data, expected(raw, 3))
    manager._set_metadata_node(child)
    editor = manager._provenance_edit_controller
    row = next(
        row for row in child.derivation_display_rows if row.application_id == revision
    )
    assert editor.can_edit_row(row) == (True, "")
    accept_dialog(
        lambda: editor.edit_row(row),
        pre_call=lambda dialog: dialog.fold_spin.setValue(4),
    )
    xr.testing.assert_identical(child.slicer_area.displayed_data, expected(raw, 4))

    workspace = tmp_path / "symmetrized.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(workspace)
    assert controller.loading._load_workspace_file(
        workspace, replace=True, associate=True, mark_dirty=False, select=False
    )
    source, target = (manager._node_for_target(index) for index in (0, 1))
    child = manager._child_node(uid)
    manager.get_imagetool(uid)
    graph = manager._operations.graph
    assert graph.followed_entries(uid) == {source.uid, target.uid}
    assert graph.entry(uid).auto
    revision = graph.current_revision(uid)
    updated = (raw**2).rename(raw.name)
    manager.get_imagetool(source.uid).slicer_area.replace_source_data(updated)
    qtbot.wait_until(lambda: graph.current_revision(uid) != revision)
    xr.testing.assert_identical(child.slicer_area.displayed_data, expected(updated, 4))
    _assert_transform_copy(
        manager, child, "symmetrized", expected(updated, 4), monkeypatch
    )
    if batch:
        # The unfiltered top-level result kept its own fold and manual updates.
        other = manager._node_for_target(2)
        area = manager.get_imagetool(2).slicer_area
        assert not graph.entry(other.uid).auto
        assert graph.is_stale(other.uid)
        xr.testing.assert_identical(
            area.displayed_data,
            erlab.analysis.transform.symmetrize_nfold(
                raw.interp_like(grid), **operation.kwargs
            ),
        )
        graph.refresh(other.uid)
        refreshed = erlab.analysis.transform.symmetrize_nfold(
            updated.interp_like(grid), **operation.kwargs
        )
        xr.testing.assert_identical(area.displayed_data, refreshed)
        _assert_transform_copy(manager, other, "symmetrized", refreshed, monkeypatch)


def test_inspector_identifies_stale_prerequisites_and_replaced_steps(
    qtbot, interpolation_tools
):
    manager, source, target = interpolation_tools
    graph = manager._operations.graph
    _managed_interpolation_dialog(qtbot, source, target).accept()
    parent = manager._child_node(source._childtool_indices[-1])
    _managed_interpolation_dialog(qtbot, parent, target).accept()
    child = manager._child_node(parent._childtool_indices[-1])
    manager._set_metadata_node(source)
    page = manager.metadata_provenance_page
    assert page.auto_check.isHidden()
    changed = target.slicer_area.displayed_data.assign_coords(x=[0.25, 1.75])
    target.slicer_area.replace_source_data(changed)
    manager._set_metadata_node(child)
    assert graph.is_stale(parent.uid)
    assert graph.is_stale(child.uid)
    assert parent.uid in page.sources.text()
    assert not page.update_button.isHidden()
    manager.metadata_provenance_page.auto_check.click()
    assert graph.entry(child.uid).auto
    # A stale manual prerequisite has to publish before Auto can refresh this child.
    manager._set_metadata_node(parent)
    manager.metadata_provenance_page.auto_check.click()
    qtbot.wait_until(lambda: not graph.is_stale(child.uid))
    expected = source.slicer_area.displayed_data.interp_like(changed)
    xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
    before = graph.current_revision(parent.uid)
    dialog = _managed_interpolation_dialog(qtbot, parent, target, "replace")
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    manager._set_metadata_node(parent)
    assert before[:8] not in page.sources.text()
    assert source.uid in page.sources.text()
    assert target.uid in page.sources.text()
    assert graph.current_revision(parent.uid) != before


def test_copy_full_code_validates_checkpoint_names_before_copy(
    qtbot, interpolation_tools, monkeypatch
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    manager, source, target = interpolation_tools
    _managed_interpolation_dialog(qtbot, source, target).accept()
    child = manager._child_node(source._childtool_indices[-1])
    graph = manager._operations.graph
    manager._set_metadata_node(child)
    copied = []
    warnings = []
    suggestions = []
    inputs = graph.revision(
        graph.current_revision(child.uid)
    ).producer.revisions_by_slot()
    reserved = iter([("np", True), ("sum", True), ("\uff45rlab", True), ("", False)])

    def cancel_name(parent, title, message, *, text):
        suggestions.append(text)
        return next(reserved)

    def warn(parent, title, message):
        warnings.append(message)

    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", cancel_name)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", warn)
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
    manager._metadata_copy_full_action.trigger()
    assert len(warnings) == 3
    assert not copied
    assert suggestions == ["source"] * 4

    namespace = {}

    def accept_name(parent, title, message, *, text):
        slot = "data" if source.display_text in message else "target"
        assert (source if slot == "data" else target).display_text in message
        key = inputs[slot]
        assert key[:8] not in text + message
        name = f"recorded_{slot}"
        namespace[name] = ToolsNamespace(manager).checkpoint(key)
        return name, True

    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", accept_name)
    manager._metadata_copy_full_action.trigger()
    assert set(namespace) == {f"recorded_{slot}" for slot in inputs}
    (code,) = copied
    exec(code, namespace)  # noqa: S102
    xr.testing.assert_identical(
        namespace["interpolated"], child.slicer_area.displayed_data
    )


def test_copy_full_code_rechecks_file_after_checkpoint_prompt(
    qtbot, interpolation_tools, tmp_path, monkeypatch
):
    from erlab.interactive.imagetool.manager._io import _MultiFileHandler

    manager, source, target = interpolation_tools
    path = tmp_path / "signal.h5"
    data = source.slicer_area.displayed_data
    data.to_netcdf(path, engine="h5netcdf")
    replacement = tmp_path / "replacement.h5"
    (data + 1).to_netcdf(replacement, engine="h5netcdf")
    handler = _MultiFileHandler(
        manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
    )
    with qtbot.waitSignal(handler.sigFinished):
        handler.start()
    loaded = manager._node_for_target(2)
    _managed_interpolation_dialog(qtbot, loaded, target).accept()
    manager._set_metadata_node(manager._child_node(loaded._childtool_indices[-1]))

    def name_checkpoint(key, reserved):
        replacement.replace(path)
        return "grid"

    warning = Mock()
    clipboard = Mock()
    monkeypatch.setattr(manager._details_panel, "_checkpoint_name", name_checkpoint)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", warning)
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", clipboard)
    manager._metadata_copy_full_action.trigger()
    assert not replacement.exists()
    warning.assert_called_once()
    clipboard.assert_not_called()


@pytest.mark.parametrize(
    "workflow", ["interpolate", "reopen_inputs", "duplicate", "promote"]
)
def test_workspace_replays_recorded_operations_and_file_versions(
    qtbot, manager_context, monkeypatch, tmp_path, workflow
):
    from erlab.interactive.imagetool.manager._io import _MultiFileHandler
    from tests.interactive.imagetool.manager.helpers import _exec_generated_code

    scan = xr.DataArray(
        np.arange(12.0).reshape(4, 3),
        dims=("x", "y"),
        coords={"x": np.arange(4.0), "y": np.arange(3.0)},
        name="scan",
        attrs={"units": "counts"},
    )
    grid = xr.zeros_like(scan).assign_coords(x=[0.0, 0.5, 2.5, 3.0]).rename("grid")
    with manager_context() as manager:
        for array in (scan, grid):
            path = tmp_path / f"{array.name}.h5"
            array.to_netcdf(path, engine="h5netcdf")
            handler = _MultiFileHandler(
                manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
            )
            with qtbot.waitSignal(handler.sigFinished):
                handler.start()
        workspace = tmp_path / "interpolation.itws"
        if workflow == "reopen_inputs":
            manager._node_for_target(1).hide()
            manager._workspace_controller.saving._save_workspace_document(workspace)
            assert manager._workspace_controller.loading._load_workspace_file(
                workspace, replace=True, associate=True, mark_dirty=False, select=False
            )
            manager.get_imagetool(0)
        source, target = (manager._node_for_target(index) for index in (0, 1))
        with xr.set_options(keep_attrs=True):
            source.slicer_area.apply_filter_operation(
                NormalizeOperation(dims=("x",), mode="min")
            )
            _managed_interpolation_dialog(qtbot, source, target).accept()
            (uid,) = source._childtool_indices
            expected = (scan - scan.min("x")).interp_like(grid)
        if workflow in {"duplicate", "promote"}:
            uid = manager._node_for_target(manager.duplicate_imagetool(uid)).uid
            graph = manager._operations.graph
            assert graph.has_recorded_derivation(uid)
            if workflow == "promote":
                revision = graph.current_revision(uid)
                graph.set_auto(uid, enabled=True)
                select_child_tool(manager, uid)
                monkeypatch.setattr(
                    QtWidgets.QMessageBox,
                    "exec",
                    lambda _: QtWidgets.QMessageBox.StandardButton.Yes,
                )
                manager.promote_action.trigger()
                assert manager._node_for_target(uid).parent_uid is None
                assert graph.current_revision(uid) == revision
                assert graph.entry(uid).auto
                assert graph.followed_entries(uid) == {source.uid, target.uid}
        assert expected.attrs == {"units": "counts"}
        if workflow == "reopen_inputs":
            assert target.imagetool is None
        manager._workspace_controller.saving._save_workspace_document(workspace)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        result = manager._node_for_target(uid)
        xr.testing.assert_identical(result.data_for_role("source"), expected)
        if workflow == "promote":
            graph = manager._operations.graph
            assert result.parent_uid is None
            assert graph.entry(uid).auto
            assert graph.followed_entries(uid) == {source.uid, target.uid}
        manager._set_metadata_node(result)
        clipboard = Mock()
        monkeypatch.setattr(
            manager._details_panel,
            "_checkpoint_name",
            lambda *_: pytest.fail("Both inputs have verified file origins"),
        )
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", clipboard)
        with xr.set_options(keep_attrs=True):
            manager._metadata_copy_full_action.trigger()
            clipboard.assert_called_once()
            (code,) = clipboard.call_args.args
            xr.testing.assert_identical(
                _exec_generated_code(code, {})["interpolated"], expected
            )

        replacement = tmp_path / "replacement.h5"
        (2 * scan + 100).to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(tmp_path / "scan.h5")
        with pytest.raises(OSError, match=r"scan\.h5.*changed"):
            _exec_generated_code(code, {})
        # The saved scan is still available as a checkpoint. Copying again
        # can use the original data without opening the replacement file.
        inputs = {}

        def checkpoint(key, _reserved):
            inputs["original"] = manager._operations.graph.data(key)
            return "original"

        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
        manager._metadata_copy_full_action.trigger()
        assert clipboard.call_count == 2
        (recovered,) = clipboard.call_args.args
        assert str(tmp_path / "scan.h5") not in recovered
        xr.testing.assert_identical(inputs["original"], scan)
        with xr.set_options(keep_attrs=True):
            xr.testing.assert_identical(
                _exec_generated_code(recovered, inputs)["interpolated"], expected
            )
        xr.testing.assert_identical(result.data_for_role("source"), expected)


def _transpose_result(manager, uid):
    manager._operations.submit(
        TransposeOperation(),
        {"data": Follow(uid)},
        placement="replace",
        destination=uid,
        output_name="transposed",
    )


def test_remove_transpose_restores_the_file_revision(
    qtbot, manager_context, monkeypatch, tmp_path
):
    from erlab.interactive.imagetool.manager._io import _MultiFileHandler

    scan = xr.DataArray(
        np.arange(12.0).reshape(4, 3),
        dims=("x", "y"),
        coords={"x": np.arange(4.0), "y": np.arange(3.0)},
        name="scan",
    )
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        loader = _MultiFileHandler(
            manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
        )
        with qtbot.waitSignal(loader.sigFinished):
            loader.start()
        node = manager._node_for_target(0)
        graph = manager._operations.graph
        original = graph.source_revision(node.uid)
        _transpose_result(manager, node.uid)
        xr.testing.assert_identical(node.slicer_area.displayed_data, scan.transpose())

        manager._set_metadata_node(node)
        selected = graph.source_revision(node.uid)
        row = next(
            row
            for row in node.derivation_display_rows
            if row.application_id == selected
        )
        editor = manager._provenance_edit_controller
        monkeypatch.setattr(
            editor, "_show_failed", lambda title, exc: pytest.fail(f"{title}: {exc}")
        )
        assert editor.can_delete_row(row)[0]
        editor.delete_row(row)

        assert graph.source_revision(node.uid) == original
        xr.testing.assert_identical(graph.data(original), scan)
        xr.testing.assert_identical(node.slicer_area.displayed_data, scan)


@pytest.mark.parametrize("reopen", [False, True], ids=["live", "reopened"])
def test_duplicate_interpolation_branch_keeps_its_inputs(
    qtbot, interpolation_tools, tmp_path, reopen
):
    from erlab._provenance import Recipe
    from erlab._provenance._operations import InterpolationFromInputOperation

    manager, source, target = interpolation_tools
    raw = source.slicer_area.displayed_data.copy(deep=True)
    grid = target.slicer_area.displayed_data.assign_coords(x=[0.25, 1.75])
    target.slicer_area.replace_source_data(grid)
    _managed_interpolation_dialog(qtbot, source, target).accept()
    (uid,) = source._childtool_indices
    graph = manager._operations.graph
    graph.set_recipe(
        uid,
        Recipe.bind(
            InterpolationFromInputOperation(method="nearest"),
            Follow(source.uid),
            target=Follow(target.uid),
        ),
    )
    manager._node_for_target(uid).slicer_area.transpose_act.trigger()
    if reopen:
        workspace = tmp_path / "branch.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        source, target = (manager._node_for_target(i) for i in (0, 1))
        graph = manager._operations.graph
    duplicate = manager._node_for_target(manager.duplicate_imagetool(source.index))
    (copied_uid,) = duplicate._childtool_indices
    result = manager._node_for_target(copied_uid)
    assert graph.followed_entries(copied_uid) == {duplicate.uid, target.uid}
    assert graph.is_stale(copied_uid)
    xr.testing.assert_identical(
        result.data_for_role("displayed"), raw.interp_like(grid)
    )

    if reopen:
        from erlab.interactive.imagetool.manager._console import ToolsNamespace

        manager.remove_imagetool(source.index)
        # Removing another window collects the original branch's unused checkpoints.
        spare = manager.add_imagetool(
            itool(raw, manager=False, execute=False), show=False
        )
        manager.remove_imagetool(spare)
        xr.testing.assert_identical(
            ToolsNamespace(manager).checkpoint(graph.current_revision(copied_uid)),
            raw.interp_like(grid),
        )

    updated = (raw + 10).rename(raw.name)
    duplicate.slicer_area.replace_source_data(updated)
    graph.set_auto(copied_uid, enabled=True)
    qtbot.waitUntil(lambda: not graph.is_stale(copied_uid))
    xr.testing.assert_identical(
        result.data_for_role("displayed"),
        updated.interp_like(grid, method="nearest"),
    )
    area = manager.get_imagetool(copied_uid).slicer_area
    assert area.array_slicer.physical_dims == ("y", "x")
    if not reopen:
        assert graph.is_stale(uid)
        xr.testing.assert_identical(
            manager._node_for_target(uid).data_for_role("displayed"),
            raw.interp_like(grid),
        )


def test_reopened_interpolation_keeps_closed_grid_after_rebind(
    qtbot, interpolation_tools, tmp_path
):
    from erlab._provenance import Recipe
    from erlab._provenance._operations import InterpolationFromInputOperation

    manager, source, target = interpolation_tools
    _managed_interpolation_dialog(qtbot, source, target, placement="detach").accept()
    uid = manager._node_for_target(2).uid
    original = (target.uid, target.display_text, target.snapshot_token)
    raw = source.slicer_area.displayed_data.copy(deep=True)
    grid = target.slicer_area.displayed_data.assign_coords(x=[0.25, 1.75])
    alternate = manager._node_for_target(
        manager.add_imagetool(itool(grid, manager=False, execute=False), show=False)
    )
    manager._operations.observe(alternate)
    source_uid, alternate_uid = source.uid, alternate.uid
    manager._operations.graph.set_recipe(
        uid,
        Recipe.bind(
            InterpolationFromInputOperation(),
            Follow(source_uid),
            target=Follow(alternate_uid),
        ),
    )
    # The accepted calculation is now the only reference to the original grid.
    manager.remove_imagetool(target.index)
    result = _reopen_history(manager, uid, tmp_path / "rebound.itws")
    graph = manager._operations.graph
    old = manager._operations.history_spec(result).replay_inputs[1]
    assert (old.node_uid, old.label, old.node_snapshot_token) == original
    assert graph.followed_entries(uid) == {source_uid, alternate_uid}
    graph.refresh(uid)
    assert (
        manager._operations.history_spec(result).replay_inputs[1].node_uid
        == alternate_uid
    )
    xr.testing.assert_identical(result.data_for_role("source"), raw.interp_like(grid))


def test_imported_interpolation_refreshes_only_its_own_inputs(
    qtbot, interpolation_tools, tmp_path
):
    from erlab._provenance import Recipe
    from erlab._provenance._operations import InterpolationFromInputOperation

    manager, source, target = interpolation_tools
    grid = target.slicer_area.displayed_data.assign_coords(x=[0.25, 1.75])
    target.slicer_area.replace_source_data(grid)
    _managed_interpolation_dialog(qtbot, source, target).accept()
    (original_uid,) = source._childtool_indices
    raw = source.slicer_area.displayed_data.copy(deep=True)
    expected = raw.interp_like(grid)
    graph = manager._operations.graph
    graph.set_recipe(
        original_uid,
        Recipe.bind(
            InterpolationFromInputOperation(method="nearest"),
            Follow(source.uid),
            target=Follow(target.uid),
        ),
    )
    workspace = tmp_path / "workflow.itws"
    controller = manager._workspace_controller
    controller.saving._save_workspace_document(workspace)
    for _ in range(2):
        assert controller.loading._load_workspace_file(
            workspace, replace=False, associate=False, mark_dirty=True, select=False
        )

    for source_index, change in ((2, 10), (4, 20)):
        imported = manager._node_for_target(source_index)
        imported_grid = manager._node_for_target(source_index + 1)
        (uid,) = imported._childtool_indices
        assert graph.followed_entries(uid) == {imported.uid, imported_grid.uid}
        assert graph.is_stale(uid)
        xr.testing.assert_identical(
            manager._child_node(uid).data_for_role("source"), expected
        )
        changed = (raw + change).rename(raw.name)
        manager.get_imagetool(source_index).slicer_area.replace_source_data(changed)
        assert graph.is_stale(uid)
        graph.refresh(uid)
        xr.testing.assert_identical(
            manager._child_node(uid).data_for_role("source"),
            changed.interp_like(grid, method="nearest"),
        )
    assert graph.is_stale(original_uid)
    xr.testing.assert_identical(
        manager._child_node(original_uid).data_for_role("source"), expected
    )


@pytest.mark.parametrize("placement", ["nest", "detach"])
def test_failed_interpolation_publication_removes_only_uncommitted_window(
    qtbot, interpolation_tools, monkeypatch, accept_dialog, placement
):
    manager, source, target = interpolation_tools
    original = set(manager._tool_graph.nodes)
    graph = manager._operations.graph
    registered = []

    def reject_checkpoint(revision_id, protected, spec, owner, **kwargs):
        registered.append(owner)
        assert owner in manager._tool_graph.nodes
        raise OSError("Result storage unavailable")

    dialog = _managed_interpolation_dialog(qtbot, source, target, placement)
    with monkeypatch.context() as patch:
        patch.setattr(manager._provenance_revisions, "adopt_result", reject_checkpoint)
        accept_dialog(dialog.accept)
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
    assert len(registered) == 1
    assert set(manager._tool_graph.nodes) == original
    assert not graph.entry_ids
    assert not source._childtool_indices
    # The same dialog can be retried when storage is available again.
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    (output,) = set(manager._tool_graph.nodes) - original
    xr.testing.assert_identical(
        manager._node_for_target(output).slicer_area.displayed_data,
        source.slicer_area.displayed_data.interp_like(
            target.slicer_area.displayed_data
        ),
    )


def test_failed_refresh_preserves_the_display_until_target_is_usable(
    qtbot, interpolation_tools, accept_dialog
):
    manager, source, target = interpolation_tools
    _managed_interpolation_dialog(qtbot, source, target).accept()
    node = manager._child_node(source._childtool_indices[-1])
    graph = manager._operations.graph
    manager._set_metadata_node(node)
    original = graph.current_revision(node.uid)
    displayed = node.slicer_area.displayed_data
    grid = target.slicer_area.displayed_data
    target.slicer_area.replace_source_data(grid.rename({"x": "a", "y": "b"}))

    def confirm(message):
        assert "target" in message.text().lower()
        message.accept()

    accept_dialog(
        manager.metadata_provenance_page.update_button.click, accept_call=confirm
    )
    assert graph.is_stale(node.uid)
    assert graph.current_revision(node.uid) == original
    xr.testing.assert_identical(node.slicer_area.displayed_data, displayed)
    manager.metadata_provenance_page.auto_check.click()
    qtbot.wait_until(lambda: node.source_state == "unavailable")
    assert graph.current_revision(node.uid) == original
    xr.testing.assert_identical(node.slicer_area.displayed_data, displayed)
    changed = grid.assign_coords(x=[0.5, 1.5])
    target.slicer_area.replace_source_data(changed)
    qtbot.wait_until(lambda: node.source_state == "fresh")
    assert not graph.is_stale(node.uid)
    xr.testing.assert_identical(
        node.slicer_area.displayed_data,
        source.slicer_area.displayed_data.interp_like(changed),
    )


def test_failed_history_edit_restores_the_display_and_releases_new_steps(
    qtbot, interpolation_tools, monkeypatch
):
    from erlab._provenance._operations import InterpolationFromInputOperation

    manager, source, target = interpolation_tools
    _managed_interpolation_dialog(qtbot, source, target).accept()
    (uid,) = source._childtool_indices
    result = manager._child_node(uid)
    graph = manager._operations.graph
    selected = graph.source_revision(uid)
    _transpose_result(manager, uid)
    shown = graph.current_revision(uid)
    expected = result.slicer_area.displayed_data.copy(deep=True)
    store = manager._provenance_revisions
    previous = store.revision_ids

    def reject_result(*args, **kwargs):
        # The edited interpolation precedes the visible transposed result.
        assert store.revision_ids - previous
        raise OSError("Cannot store the result")

    monkeypatch.setattr(store, "adopt_result", reject_result)
    with pytest.raises(OSError, match="Cannot store the result"):
        graph.edit_application(
            uid, selected, InterpolationFromInputOperation(method="nearest")
        )
    assert store.revision_ids == previous
    assert graph.current_revision(uid) == shown
    assert graph.followed_entries(uid) == {source.uid, target.uid}
    xr.testing.assert_identical(result.slicer_area.displayed_data, expected)


@pytest.mark.parametrize(
    ("dialog_type", "operation", "filter_data"),
    [
        (
            NormalizeDialog,
            NormalizeOperation(dims=("eV",), mode="minmax"),
            lambda data: erlab.analysis.transform.normalize(
                data, ("eV",), mode="minmax"
            ),
        ),
        (
            GaussianFilterDialog,
            GaussianFilterOperation(sigma={"eV": 0.25}),
            lambda data: erlab.analysis.image.gaussian_filter(data, sigma={"eV": 0.25}),
        ),
        (
            _BoxcarFilterDialog,
            BoxcarFilterOperation(size={"eV": 3}, mode="constant", cval=-1.25),
            lambda data: erlab.analysis.image.boxcar_filter(
                data, size={"eV": 3}, mode="constant", cval=-1.25
            ),
        ),
    ],
)
def test_filter_dialog_only_updates_display_followers(
    qtbot, manager_context, monkeypatch, tmp_path, dialog_type, operation, filter_data
):
    from erlab._provenance._calls import Call

    scan = xr.DataArray(
        np.arange(65.0).reshape(5, 13) ** 2 + 10,
        dims=("x", "eV"),
        coords={"x": np.arange(5.0), "eV": np.arange(13.0) / 16},
        name="scan",
    )
    edge = xr.DataArray([0, 0.125, 0, -0.125, 0], dims="x", coords={"x": scan.x})
    with manager_context() as manager:
        for array in (scan, edge):
            manager.add_imagetool(
                itool(array, manager=False, execute=False), show=False
            )
        thin = ThinDialog(manager.get_imagetool(0).slicer_area)
        qtbot.addWidget(thin)
        thin.restore_transform_operation(
            ThinOperation(mode="per_dim", factors={"eV": 2})
        )
        thin.launch_mode_combo.setCurrentIndex(
            thin.launch_mode_combo.findData("detach")
        )
        thin.accept()
        source = manager._node_for_target(2)
        area = source.slicer_area
        raw = scan.thin(eV=2)
        previous = NormalizeOperation(dims=("x",), mode="min")
        area.apply_filter_operation(previous)
        accepted = raw - raw.min("x")
        selection = SelectionDialog(area)
        qtbot.addWidget(selection)
        selection.restore_transform_operation(IselOperation(kwargs={"x": slice(1, 4)}))
        selection.launch_mode_combo.setCurrentIndex(
            selection.launch_mode_combo.findData("nest")
        )
        selection.accept()
        shift = ShiftDialog(area)
        qtbot.addWidget(shift)
        shift.shift_source_combo.setCurrentIndex(
            shift.shift_source_combo.findData(shift._SOURCE_MANAGER)
        )
        shift.shift_tool_selector.set_current_uid(manager._node_for_target(1).uid)
        shift.negate_check.setChecked(False)
        shift.accept()
        selected_uid, shifted_uid = source._childtool_indices
        graph = manager._operations.graph
        raw_id = graph.source_revision(source.uid)
        old_display = graph.current_revision(source.uid)
        shifted_id = graph.current_revision(shifted_uid)
        shifted = erlab.analysis.transform.shift(raw, edge, along="eV")

        def check_selection(displayed):
            result = manager._child_node(selected_uid)
            expected = displayed.isel(x=slice(1, 4))
            xr.testing.assert_identical(result.slicer_area.displayed_data, expected)
            _assert_transform_copy(manager, result, "selected", expected, monkeypatch)

        def check_source():
            assert graph.source_revision(source.uid) == raw_id
            assert graph.current_revision(shifted_uid) == shifted_id
            assert not graph.is_stale(shifted_uid)
            xr.testing.assert_identical(source.data_for_role("source"), raw)
            result = manager._child_node(shifted_uid)
            xr.testing.assert_identical(result.slicer_area.displayed_data, shifted)
            _assert_transform_copy(manager, result, "shifted", shifted, monkeypatch)

        evaluate = Call.evaluate
        inputs = []

        def record_call(call, operands):
            if call == operation.invocation():
                inputs.append(operands["data"])
            return evaluate(call, operands)

        replacement = filter_data(raw)
        for cancel in (True, False):
            dialog = dialog_type(area)
            qtbot.addWidget(dialog)
            dialog.restore_filter_operation(operation)
            with monkeypatch.context() as patch:
                patch.setattr(Call, "evaluate", record_call)
                dialog.preview_button.click()
                xr.testing.assert_identical(area.main_image.current_data, replacement)
                xr.testing.assert_identical(area.displayed_data, accepted)
                assert graph.current_revision(source.uid) == old_display
                assert not graph.is_stale(selected_uid)
                check_selection(accepted)
                if cancel:
                    dialog.reject()
                    xr.testing.assert_identical(area.main_image.current_data, accepted)
                else:
                    dialog.accept()
            (evaluated,) = inputs
            xr.testing.assert_identical(evaluated, raw)
            inputs.clear()

        shown = graph.current_revision(source.uid)
        producer = graph.revision(shown).producer
        assert producer.operation == DisplayFilter(
            operation=operation, input_dims=raw.dims
        )
        assert producer.revisions_by_slot() == {"data": raw_id}
        assert graph.is_stale(selected_uid)
        check_source()
        check_selection(accepted)
        _assert_transform_copy(manager, source, "thinned", replacement, monkeypatch)

        workspace = tmp_path / "filter.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        source = manager._node_for_target(2)
        graph = manager._operations.graph
        assert graph.current_revision(source.uid) == shown
        assert graph.is_stale(selected_uid)
        check_source()
        check_selection(accepted)
        xr.testing.assert_identical(source.slicer_area.displayed_data, replacement)
        graph.refresh(selected_uid)
        check_selection(replacement)
        manager.get_imagetool(2).mnb.action_dict["resetAct"].trigger()
        assert graph.current_revision(source.uid) == raw_id
        assert graph.is_stale(selected_uid)
        check_source()
        check_selection(replacement)
        graph.refresh(selected_uid)
        check_selection(raw)

        dialog = dialog_type(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.restore_filter_operation(operation)
        dialog.preview_button.click()
        updated = (scan**2).rename(scan.name)
        manager.get_imagetool(0).slicer_area.replace_source_data(updated)
        graph.refresh(source.uid)
        dialog.accept()
        assert graph.is_stale(shifted_uid)
        changed = filter_data(updated.thin(eV=2))
        xr.testing.assert_identical(source.slicer_area.displayed_data, changed)
        _assert_transform_copy(manager, source, "thinned", changed, monkeypatch)
        graph.refresh(selected_uid)
        check_selection(changed)


@pytest.mark.parametrize(
    ("accepted", "replacement"),
    [
        (
            NormalizeOperation(dims=("y",), mode="minmax"),
            NormalizeOperation(dims=("x",), mode="min"),
        ),
        (
            GaussianFilterOperation(sigma={"x": 1.0, "y": 1.5}),
            GaussianFilterOperation(sigma={"x": 2.0, "y": 2.5}),
        ),
        (
            BoxcarFilterOperation(size={"y": 3}, mode="constant", cval=-1.25),
            BoxcarFilterOperation(size={"x": 5}, mode="reflect"),
        ),
    ],
    ids=["normalize", "gaussian", "boxcar"],
)
@pytest.mark.parametrize(
    ("transpose", "materialize"),
    [(False, False), (True, False), (True, True)],
    ids=["hidden", "transposed-hidden", "transposed-open"],
)
def test_edit_reopened_display_filter_from_recorded_history(
    qtbot,
    manager_context,
    accept_dialog,
    tmp_path,
    accepted,
    replacement,
    transpose,
    materialize,
):

    scan = xr.DataArray(
        np.random.default_rng(77).normal(size=(11, 25)).astype(np.float32),
        dims=("x", "y"),
        coords={"x": np.arange(11.0), "y": np.arange(25.0)},
        name="scan",
    )
    raw = scan.thin(y=2)
    view_dims = raw.dims[::-1] if transpose else raw.dims
    displayed = accepted.apply(raw)
    edited = replacement.apply(raw)
    if transpose and isinstance(accepted, GaussianFilterOperation):
        # Changing the axis order changes the rounding of both float32 filters.
        assert not accepted.apply(raw.T).T.identical(displayed)
        assert not replacement.apply(raw.T).T.identical(edited)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        thin = ThinDialog(manager.get_imagetool(0).slicer_area)
        qtbot.addWidget(thin)
        thin.restore_transform_operation(
            ThinOperation(mode="per_dim", factors={"y": 2})
        )
        thin.launch_mode_combo.setCurrentIndex(
            thin.launch_mode_combo.findData("detach")
        )
        thin.accept()
        tool = manager.get_imagetool(1)
        tool.slicer_area.apply_filter_operation(accepted)
        if transpose:
            tool.slicer_area.transpose_act.trigger()
        tool.hide()
        uid = manager._node_for_target(1).uid
        shown = manager._operations.graph.current_revision(uid)

        workspace = tmp_path / "filtered.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )

        node = manager._node_for_target(uid)
        if materialize:
            manager.get_imagetool(uid)
        graph = manager._operations.graph
        source_id = graph.source_revision(node.uid)
        filter_id = graph.filtered_checkpoint_id(node.uid)
        manager._set_metadata_node(node)
        editor = manager._provenance_edit_controller
        rows = [row for row in node.derivation_display_rows if row.application_id]
        assert [row.application_id for row in rows[-2:]] == [source_id, filter_id]
        row = rows[-1]
        assert editor.can_edit_row(row) == (True, "")
        assert (node.imagetool is not None) is materialize

        def edit(dialog):
            assert dialog.filter_operation() == accepted
            xr.testing.assert_identical(dialog.slicer_area.displayed_data, displayed)
            dialog.restore_filter_operation(replacement)
            if not materialize:
                dialog.preview_button.click()
                xr.testing.assert_identical(
                    dialog.slicer_area.main_image.current_data,
                    edited.transpose(*view_dims),
                )
            assert graph.current_revision(node.uid) == shown

        accept_dialog(lambda: editor.edit_row(row), pre_call=edit)
        assert graph.source_revision(node.uid) == source_id
        assert graph.display_filter(node.uid).operation == replacement
        area = node.slicer_area
        assert area.array_slicer.physical_dims == view_dims
        xr.testing.assert_identical(area.displayed_data, edited)
        area.undo_act.trigger()
        xr.testing.assert_identical(area.displayed_data, displayed)
        area.redo_act.trigger()
        xr.testing.assert_identical(area.displayed_data, edited)
        area.apply_filter_operation(None)
        assert graph.current_revision(node.uid) == source_id
        xr.testing.assert_identical(area.displayed_data, raw)


def test_filtered_interpolation_refresh_clear_and_copy(
    qtbot, interpolation_tools, monkeypatch
):
    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    manager, source, target = interpolation_tools
    raw = source.slicer_area.displayed_data
    grid = target.slicer_area.displayed_data
    _managed_interpolation_dialog(qtbot, source, target).accept()
    child = manager._child_node(source._childtool_indices[-1])
    graph = manager._operations.graph
    area = child.slicer_area
    manager._set_metadata_node(child)
    area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
    initial = graph.current_revision(child.uid)
    assert graph.has_recipe(child.uid)
    assert not manager.metadata_provenance_page.sources.isHidden()
    assert graph.source_revision(child.uid) != initial
    namespace = {}

    def checkpoint_name(key, reserved):
        name = f"input_{len(namespace)}"
        namespace[name] = ToolsNamespace(manager).checkpoint(key)
        return name

    monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint_name)
    copied = []
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
    manager._metadata_copy_full_action.trigger()
    exec(copied.pop(), namespace)  # noqa: S102
    original = raw.interp_like(grid)
    xr.testing.assert_identical(namespace["interpolated"], area.displayed_data)
    np.testing.assert_allclose(area.displayed_data, original - original.min("x"))

    with graph.retain(initial):
        source.slicer_area.replace_source_data((raw * 2).rename(raw.name))
        assert graph.is_stale(child.uid)
        manager.metadata_provenance_page.update_button.click()
        current = (raw * 2).rename(raw.name).interp_like(grid)
        np.testing.assert_allclose(area.displayed_data, current - current.min("x"))
        xr.testing.assert_identical(graph.data(initial), namespace["interpolated"])
        assert area._accepted_filter_provenance_operation is not None
        graph.set_auto(child.uid, enabled=True)
        area.apply_filter_operation(None)
        assert graph.has_recipe(child.uid)
        assert graph.entry(child.uid).auto
        assert not manager.metadata_provenance_page.sources.isHidden()
        xr.testing.assert_identical(area.displayed_data, current)
        assert graph.current_revision(child.uid) == graph.source_revision(child.uid)


@pytest.mark.parametrize("redo", [False, True], ids=["undo", "redo"])
def test_transpose_preserves_the_calculation_order_of_an_accepted_filter(
    qtbot, interpolation_tools, monkeypatch, redo
):
    from erlab._provenance._operations import GaussianFilterOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from erlab.interactive.imagetool.manager._workspace._pending import (
        _PendingWorkspacePayloads,
    )
    from tests.interactive.imagetool.manager.helpers import _exec_generated_code

    manager, source, target = interpolation_tools
    raw = xr.DataArray(
        np.random.default_rng(77).normal(size=(11, 13)).astype(np.float32),
        dims=("x", "y"),
        coords={"x": np.arange(11.0), "y": np.arange(13.0)},
        name="sample",
    )
    source.slicer_area.replace_source_data(raw)
    grid = raw.rename("grid")
    target.slicer_area.replace_source_data(grid)
    _managed_interpolation_dialog(qtbot, source, target, placement="detach").accept()
    result = manager._node_for_target(2)
    area = result.slicer_area
    filtered = GaussianFilterOperation(sigma={"x": 1.0, "y": 1.5})
    area.apply_filter_operation(filtered)
    original = result.data_for_role("source")
    expected = filtered.apply(original)
    assert not expected.identical(filtered.apply(original.T).T)
    graph = manager._operations.graph
    revision = graph.current_revision(result.uid)
    area.transpose_act.trigger()
    assert area.array_slicer.physical_dims == ("y", "x")
    assert graph.current_revision(result.uid) == revision
    xr.testing.assert_identical(area.displayed_data, expected)
    area.undo_act.trigger()
    if redo:
        area.redo_act.trigger()
    view_dims = ("y", "x") if redo else ("x", "y")
    assert area.array_slicer.physical_dims == view_dims
    assert graph.current_revision(result.uid) == revision
    xr.testing.assert_identical(area.displayed_data, expected)
    xr.testing.assert_identical(graph.data(revision), expected)
    assert graph.has_recipe(result.uid)

    zoomed = area.state
    zoomed["manual_limits"] = {"x": [2.0, 5.0]}
    area.state = zoomed
    assert graph.current_revision(result.uid) == revision

    manager._set_metadata_node(result)
    assert not manager.metadata_provenance_page.sources.isHidden()
    console = ToolsNamespace(manager)
    namespace = {}
    copied = []

    def name_checkpoint(key, _reserved):
        name = f"input_{len(namespace)}"
        namespace[name] = console.checkpoint(key)
        return name

    monkeypatch.setattr(manager._details_panel, "_checkpoint_name", name_checkpoint)
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
    manager._metadata_copy_full_action.trigger()
    exported = _exec_generated_code(copied.pop(), namespace)
    xr.testing.assert_identical(exported["interpolated"], expected)

    filter_id = graph.filtered_checkpoint_id(result.uid)
    assert graph.display_filter_for_edit(result.uid, filter_id).operation == filtered

    saved_data, state = area.persistence_data_and_state()
    reopened = itool(saved_data, manager=False, execute=False)
    qtbot.addWidget(reopened)
    reopened.slicer_area.state = state
    assert reopened.slicer_area.array_slicer.physical_dims == view_dims
    xr.testing.assert_identical(reopened.slicer_area.displayed_data, expected)
    xr.testing.assert_identical(
        _PendingWorkspacePayloads._restored_imagetool_source_data(
            result.imagetool.to_dataset(),
            attrs=None,
            data_role="displayed",
            name=saved_data.name,
        ),
        expected,
    )

    if redo:
        manager.metadata_provenance_page.auto_check.click()
    changed = (3 * raw).rename(raw.name)
    source.slicer_area.replace_source_data(changed)
    if not redo:
        assert graph.is_stale(result.uid)
        manager.metadata_provenance_page.update_button.click()
    qtbot.waitUntil(lambda: not graph.is_stale(result.uid))
    refreshed = changed.interp_like(grid)
    assert area.array_slicer.physical_dims == view_dims
    xr.testing.assert_identical(area.displayed_data, filtered.apply(refreshed))
    edited = GaussianFilterOperation(sigma={"x": 2.0, "y": 1.5})
    saved_source = graph.source_revision(result.uid)
    graph.edit_application(result.uid, graph.filtered_checkpoint_id(result.uid), edited)
    assert graph.source_revision(result.uid) == saved_source
    xr.testing.assert_identical(area.displayed_data, edited.apply(refreshed))
    area.apply_filter_operation(None)
    xr.testing.assert_identical(area.displayed_data, refreshed)


@pytest.mark.parametrize("edit", ["rename", "assign", "transpose"])
def test_authored_edit_of_filtered_stale_interpolation(
    qtbot, interpolation_tools, monkeypatch, edit
):
    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    manager, source, target = interpolation_tools
    raw = source.slicer_area.displayed_data
    grid = target.slicer_area.displayed_data
    _managed_interpolation_dialog(qtbot, source, target).accept()
    child = manager._child_node(source._childtool_indices[-1])
    area = child.slicer_area
    graph = manager._operations.graph
    area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
    graph.set_auto(child.uid, enabled=True)
    manager._set_metadata_node(child)
    console = ToolsNamespace(manager)
    namespace = {}
    copied = []

    def checkpoint(key, _reserved):
        name = f"input_{len(namespace)}"
        namespace[name] = console.checkpoint(key)
        return name

    monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)

    def check_display(expected):
        if edit == "transpose":
            assert area.array_slicer.physical_dims == ("y", "x")
        xr.testing.assert_identical(area.displayed_data, expected)
        manager._set_metadata_node(child)
        manager._copy_full_derivation_code()
        exec(copied.pop(), namespace)  # noqa: S102
        xr.testing.assert_identical(
            namespace[manager._operations.output_name(child.uid)], expected
        )

    def expected_source(data):
        original = data.interp_like(grid)
        if edit == "rename":
            return original.rename("calibrated")
        if edit == "transpose":
            return original
        edited = original - original.min("x")
        edited[0, 0] = 1234.0
        return edited

    previous_source = graph.source_revision(child.uid)
    previous_display = graph.current_revision(child.uid)
    changed = (3 * raw).rename(raw.name)
    with graph.retain(previous_display):
        source.slicer_area.replace_source_data(changed)
        assert graph.is_stale(child.uid)
        if edit == "rename":
            model = manager.tree_view.model()
            assert model.setData(model._row_index(child.uid), "calibrated")
        elif edit == "transpose":
            area.transpose_act.trigger()
        else:
            console[0].children[0][0, 0] = 1234.0
        assert graph.is_stale(child.uid)
        assert graph.entry(child.uid).auto
        current = graph.source_revision(child.uid)
        if edit == "transpose":
            assert current == previous_source
            assert graph.current_revision(child.uid) == previous_display
        else:
            assert graph.revision(current).producer.revisions_by_slot() == {
                "data": previous_display if edit == "assign" else previous_source
            }
        expected = expected_source(raw)
        if edit != "assign":
            assert area.has_active_filter
            lineage = graph.recorded_lineage(graph.current_revision(child.uid))
            source_index = next(
                i
                for i, revision in enumerate(lineage)
                if revision.revision_id == current
            )
            (filtered,) = lineage[source_index + 1 :]
            assert filtered.producer.operation == DisplayFilter(
                operation=NormalizeOperation(dims=("x",), mode="min"),
                input_dims=grid.dims,
            )
            expected = expected - expected.min("x")
        else:
            assert not area.has_active_filter
            assert graph.current_revision(child.uid) == current
        check_display(expected)
        manager.metadata_provenance_page.update_button.click()
        assert not graph.is_stale(child.uid)
        refreshed = expected_source(changed)
        if edit != "assign":
            check_display(refreshed - refreshed.min("x"))
            area.apply_filter_operation(None)
            assert graph.current_revision(child.uid) == graph.source_revision(child.uid)
        check_display(refreshed)
        # Auto stays enabled after both edits and after clearing a display filter.
        latest = (5 * raw).rename(raw.name)
        source.slicer_area.replace_source_data(latest)
        qtbot.waitUntil(lambda: not graph.is_stale(child.uid))
        check_display(expected_source(latest))
        historical = raw.interp_like(grid)
        xr.testing.assert_identical(
            graph.data(previous_display), historical - historical.min("x")
        )


@pytest.mark.parametrize("reopen", [False, True], ids=["live", "reopened"])
def test_edit_recorded_interpolation_after_transpose(
    qtbot, interpolation_tools, monkeypatch, tmp_path, reopen
):
    manager, source, target = interpolation_tools
    raw = source.slicer_area.displayed_data.copy(deep=True)
    grid = target.slicer_area.displayed_data.assign_coords(x=[0.25, 1.75])
    target.slicer_area.replace_source_data(grid)
    _managed_interpolation_dialog(qtbot, source, target).accept()
    (uid,) = source._childtool_indices
    child = manager._child_node(uid)
    graph = manager._operations.graph
    graph.set_auto(uid, enabled=True)
    child.slicer_area.transpose_act.trigger()
    if reopen:
        workspace = tmp_path / "edited.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        source, target = (manager._node_for_target(index) for index in (0, 1))
        child = manager._child_node(uid)
        manager.get_imagetool(uid)
        graph = manager._operations.graph
    manager._set_metadata_node(child)
    editor = manager._provenance_edit_controller
    for method in ("nearest", "linear"):
        previous = graph.source_revision(uid)
        row = next(
            row
            for row in child.derivation_display_rows
            if row.application_id == previous
        )
        assert editor.can_edit_row(row) == (True, "")

        def accept_edit(dialog, method=method):
            dialog.method_combo.setCurrentText(method)
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        monkeypatch.setattr(InterpolationDialog, "exec", accept_edit)
        editor.edit_row(row)
        assert graph.source_revision(uid) != previous
        assert graph.entry(uid).auto
        assert graph.followed_entries(uid) == {source.uid, target.uid}
        assert child.slicer_area.array_slicer.physical_dims == ("y", "x")
        xr.testing.assert_identical(
            child.slicer_area.displayed_data,
            raw.interp_like(grid, method=method),
        )
        raw = (3 * raw).rename(raw.name)
        manager.get_imagetool(source.uid).slicer_area.replace_source_data(raw)
        qtbot.wait_until(lambda: not graph.is_stale(uid))
        assert child.slicer_area.array_slicer.physical_dims == ("y", "x")
        xr.testing.assert_identical(
            child.slicer_area.displayed_data,
            raw.interp_like(grid, method=method),
        )


def test_edit_submitted_operation_with_its_regular_dialog(
    qtbot, accept_dialog, interpolation_tools
):

    manager, source, _ = interpolation_tools
    raw = source.slicer_area.displayed_data
    uid = manager._operations.submit(
        QSelAggregationOperation(dims=("x",), func="mean"),
        {"data": Follow(source.uid, role="displayed")},
        placement="detach",
        output_name="averaged",
    )
    result = manager._node_for_target(uid)
    assert manager._operations.output_name(uid) == "averaged"
    manager._set_metadata_node(result)
    graph = manager._operations.graph
    revision = graph.source_revision(uid)
    row = next(
        row for row in result.derivation_display_rows if row.application_id == revision
    )
    editor = manager._provenance_edit_controller
    assert editor.can_edit_row(row) == (True, "")
    consumer_uid = manager._operations.submit(
        RenameOperation(name="copy"),
        {"data": Follow(result.uid, role="displayed")},
        placement="detach",
        output_name="minimum",
    )
    consumer = manager._node_for_target(consumer_uid)
    (branch, *_) = consumer.derivation_display_rows
    inherited = next(
        row
        for row in branch.materialized_children()
        if row.edit_owner_uid == result.uid
    )
    assert not editor._can_edit_row(consumer, inherited)[0]
    manager._set_metadata_node(result)
    accept_dialog(
        lambda: editor.edit_row(row),
        pre_call=lambda dialog: _set_aggregate(dialog, dims=("y",), func="sum"),
    )
    assert graph.source_revision(uid) != revision
    assert graph.followed_entries(uid) == {source.uid}
    assert manager._operations.output_name(uid) == "averaged"
    xr.testing.assert_identical(result.slicer_area.displayed_data, raw.qsel.sum("y"))


@pytest.mark.parametrize("action", ["delete", "revert"])
def test_remove_transpose_preserves_the_interpolation(
    qtbot, interpolation_tools, monkeypatch, action
):
    manager, source, grid = interpolation_tools
    _managed_interpolation_dialog(qtbot, source, grid).accept()
    child = manager._child_node(source._childtool_indices[-1])
    uid = child.uid
    graph = manager._operations.graph
    interpolated = graph.source_revision(uid)
    graph.set_auto(uid, enabled=True)
    _transpose_result(manager, uid)
    transposed = graph.source_revision(uid)
    assert graph.revision(transposed).producer.operation == TransposeOperation()
    manager._set_metadata_node(child)
    selected = transposed if action == "delete" else interpolated
    row = next(
        row for row in child.derivation_display_rows if row.application_id == selected
    )
    editor = manager._provenance_edit_controller
    if action == "delete":
        assert editor.can_delete_row(row)[0]
        editor.delete_row(row)
    else:
        monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
        assert editor.can_revert_row(row)[0]
        editor.revert_row(row)

    raw, target = source.slicer_area.displayed_data, grid.slicer_area.displayed_data
    assert graph.source_revision(uid) == interpolated
    assert graph.entry(uid).auto
    assert graph.followed_entries(uid) == {source.uid, grid.uid}
    xr.testing.assert_identical(
        child.slicer_area.displayed_data, raw.interp_like(target)
    )
    updated = (3 * raw).rename(raw.name)
    source.slicer_area.replace_source_data(updated)
    qtbot.wait_until(lambda: not graph.is_stale(uid))
    xr.testing.assert_identical(
        child.slicer_area.displayed_data, updated.interp_like(target)
    )


@pytest.mark.parametrize("mode", ["native", "mixed", "rollback"])
def test_shared_history_edit_keeps_each_live_interpolation(
    qtbot, interpolation_tools, monkeypatch, mode
):
    manager, source, grid = interpolation_tools
    editor = manager._provenance_edit_controller
    graph = manager._operations.graph
    coords = {"x": [0.25, 1.5]}

    def choose_grid(dialog):
        dialog.restore_transform_operation(InterpolationOperation(coords=coords))
        return int(QtWidgets.QDialog.DialogCode.Accepted)

    monkeypatch.setattr(InterpolationDialog, "exec", choose_grid)

    def current_row(result):
        return next(
            row
            for row in result.derivation_display_rows
            if row.application_id == graph.source_revision(result.uid)
        )

    targets = []
    for index in (2, 3):
        if index == 3 and mode == "mixed":
            native = manager._node_for_target(2)
            manager.add_imagetool(
                itool(native.slicer_area.displayed_data, manager=False, execute=False),
                provenance_spec=native.provenance_spec,
            )
            legacy = manager._node_for_target(3)
            row = next(
                row
                for row in legacy.derivation_display_rows
                if row.edit_ref is not None and row.edit_ref.kind == "operation"
            )
            assert row.application_id is None
            targets.append((legacy.uid, row))
            continue
        _managed_interpolation_dialog(qtbot, source, grid, placement="detach").accept()
        result = manager._node_for_target(index)
        manager._set_metadata_node(result)
        graph.set_auto(result.uid, enabled=True)
        editor.edit_row(current_row(result))
        targets.append((result.uid, current_row(result)))

    select_tools(manager, [2, 3])
    manager._update_info()
    assert editor.can_edit_rows(targets)[0]

    def choose_nearest(dialog):
        dialog.method_combo.setCurrentText("nearest")
        return int(QtWidgets.QDialog.DialogCode.Accepted)

    monkeypatch.setattr(InterpolationDialog, "exec", choose_nearest)
    if mode == "rollback":
        store = manager._provenance_revisions
        old_graph = graph.revision_ids
        saved = [
            (
                graph.source_revision(uid),
                manager._node_for_target(uid).slicer_area.displayed_data.copy(),
            )
            for uid, _ in targets
        ]
        adopt = store.adopt_result

        def fail_second(revision_id, data, spec, owner, **kwargs):
            if owner == targets[1][0]:
                raise OSError("Could not install the second result")
            adopt(revision_id, data, spec, owner, **kwargs)

        errors = []
        monkeypatch.setattr(store, "adopt_result", fail_second)
        monkeypatch.setattr(
            editor, "_show_failed", lambda title, exc: errors.append(exc)
        )
        editor.edit_rows(targets)
        assert len(errors) == 1
        assert isinstance(errors[0], OSError)
        assert graph.revision_ids == old_graph
        for (uid, _), (revision, data) in zip(targets, saved, strict=True):
            assert graph.source_revision(uid) == revision
            assert graph.followed_entries(uid) == {source.uid}
            assert graph.entry(uid).auto
            xr.testing.assert_identical(
                manager._node_for_target(uid).slicer_area.displayed_data, data
            )
        return

    editor.edit_rows(targets)
    if mode == "mixed":
        legacy_uid, _ = targets.pop()
        xr.testing.assert_identical(
            manager._node_for_target(legacy_uid).slicer_area.displayed_data,
            source.slicer_area.displayed_data.interp(coords, method="nearest"),
        )
    updated = (3 * source.slicer_area.displayed_data).rename("updated")
    source.slicer_area.replace_source_data(updated)
    for uid, _ in targets:
        assert graph.followed_entries(uid) == {source.uid}
        assert graph.entry(uid).auto
        qtbot.wait_until(lambda uid=uid: not graph.is_stale(uid))
        xr.testing.assert_identical(
            manager._node_for_target(uid).slicer_area.displayed_data,
            updated.interp(coords, method="nearest"),
        )


@pytest.mark.parametrize("action", ["delete", "revert", "delete_selection"])
def test_filter_history_removes_only_the_display_calculation(
    qtbot, interpolation_tools, monkeypatch, action
):
    manager, source, grid = interpolation_tools
    graph = manager._operations.graph
    editor = manager._provenance_edit_controller
    old_source = source.slicer_area.displayed_data.copy()
    target = grid.slicer_area.displayed_data.copy()
    operation = NormalizeOperation(dims=("x",), mode="min")
    rows = []
    saved = {}
    for index in range(2, 4 if action == "delete_selection" else 3):
        _managed_interpolation_dialog(qtbot, source, grid, placement="detach").accept()
        node = manager._node_for_target(index)
        uid = node.uid
        graph.set_auto(uid, enabled=True)
        raw = graph.source_revision(uid)
        token = node.source_snapshot_token
        node.slicer_area.apply_filter_operation(operation)
        shown = graph.current_revision(uid)
        assert shown != raw
        saved[uid] = (raw, token)
        selected = raw if action == "revert" else shown
        row = next(
            row
            for row in node.derivation_display_rows
            if row.application_id == selected
        )
        rows.append((uid, row))

    monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
    monkeypatch.setattr(editor, "_confirm_delete_multiple", lambda: True)
    select_tools(manager, list(range(2, 2 + len(rows))))
    manager._update_info()
    if action == "revert":
        assert editor.can_revert_rows(rows)[0]
        editor.revert_rows(rows)
    else:
        assert editor.can_delete_rows(rows)[0]
        editor.delete_rows(rows)

    for uid, _ in rows:
        node = manager._node_for_target(uid)
        raw, token = saved[uid]
        assert graph.current_revision(uid) == graph.source_revision(uid) == raw
        assert node.source_snapshot_token == token
        assert graph.entry(uid).auto
        assert graph.followed_entries(uid) == {source.uid, grid.uid}
        assert not node.slicer_area.has_active_filter
        xr.testing.assert_identical(
            node.slicer_area.displayed_data, old_source.interp_like(target)
        )
    new_source = (old_source + 10).rename(old_source.name)
    source.slicer_area.replace_source_data(new_source)
    for uid, _ in rows:
        qtbot.wait_until(lambda uid=uid: not graph.is_stale(uid))
        xr.testing.assert_identical(
            manager._node_for_target(uid).slicer_area.displayed_data,
            new_source.interp_like(target),
        )


@pytest.mark.parametrize(("placement", "filtered"), [("nest", True), ("detach", False)])
def test_paste_preserves_live_interpolation(
    qtbot, interpolation_tools, monkeypatch, placement, filtered
):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from tests.interactive.imagetool.manager.helpers import _exec_generated_code

    manager, source, grid = interpolation_tools
    original = source.slicer_area.displayed_data.copy()
    target = grid.slicer_area.displayed_data.copy()
    _managed_interpolation_dialog(qtbot, source, grid, placement=placement).accept()
    if placement == "nest":
        (uid,) = source._childtool_indices
        select_child_tool(manager, uid)
    else:
        uid = manager._node_for_target(2).uid
        select_tools(manager, [2])
    node = manager._node_for_target(uid)
    graph = manager._operations.graph
    operation = NormalizeOperation(dims=("x",), mode="min")
    if filtered:
        node.slicer_area.apply_filter_operation(operation)
    manager._update_info()

    new_source = (original * 3 + 5).rename(original.name)
    source.slicer_area.replace_source_data(new_source)
    assert graph.is_stale(uid)
    shown = node.slicer_area.displayed_data.copy()
    steps = (
        AssignAttrsOperation(attrs={"units": "counts"}),
        AssignAttrsOperation(attrs={"sample": "A"}),
    )
    _set_provenance_steps_clipboard(steps, active_name="annotated")
    manager._metadata_paste_steps_action.trigger()
    expected = shown.assign_attrs(units="counts", sample="A")
    xr.testing.assert_identical(node.slicer_area.displayed_data, expected)
    assert graph.is_stale(uid)
    assert graph.followed_entries(uid) == {source.uid, grid.uid}

    console = ToolsNamespace(manager)
    namespace = {}
    copied = []

    def name_checkpoint(key, _reserved):
        name = f"input_{len(namespace)}"
        namespace[name] = console.checkpoint(key)
        return name

    monkeypatch.setattr(manager._details_panel, "_checkpoint_name", name_checkpoint)
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
    manager._metadata_copy_full_action.trigger()
    xr.testing.assert_identical(
        _exec_generated_code(copied.pop(), namespace)["annotated"], expected
    )

    manager.metadata_provenance_page.update_button.click()
    updated = new_source.interp_like(target)
    if filtered:
        updated = operation.apply(updated)
    xr.testing.assert_identical(
        node.slicer_area.displayed_data,
        updated.assign_attrs(units="counts", sample="A"),
    )
    assert not graph.is_stale(uid)
    assert manager._operations.output_name(uid) == "annotated"


@pytest.mark.parametrize("reload_file", [False, True], ids=["refresh", "reload"])
@pytest.mark.parametrize("reopen", [False, True], ids=["live", "reopened"])
@pytest.mark.parametrize("legacy", [False, True], ids=["graph", "parent_link"])
def test_graph_updates_through_aggregate(
    accept_dialog, qtbot, manager_context, tmp_path, reload_file, reopen, legacy
):
    from erlab._provenance._operations import InterpolationFromInputOperation
    from erlab.interactive.imagetool.manager._io import _MultiFileHandler

    dims = ("x", "y", "z")
    raw = xr.DataArray(
        np.arange(60.0).reshape(3, 4, 5),
        dims=dims,
        coords={
            dim: np.arange(n, dtype=float)
            for dim, n in zip(dims, (3, 4, 5), strict=True)
        },
        name="scan",
    )
    grid_data = raw.rename("grid")
    if not reload_file:
        grid_data = grid_data.assign_coords(y=[0.25, 1.25, 2.25, 3.0])
    with manager_context() as manager:
        if reload_file:
            path = tmp_path / "scan.h5"
            raw.to_netcdf(path, engine="h5netcdf")
            handler = _MultiFileHandler(
                manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
            )
            with qtbot.waitSignal(handler.sigFinished):
                handler.start()
        else:
            manager.add_imagetool(itool(raw, manager=False, execute=False), show=False)
        manager.add_imagetool(
            itool(grid_data, manager=False, execute=False), show=False
        )
        source = manager._node_for_target(0)
        grid = manager._node_for_target(1)
        if reload_file:
            upstream = source
        else:
            _managed_interpolation_dialog(
                qtbot, source, grid, placement="detach"
            ).accept()
            upstream = manager._node_for_target(2)
        if legacy:
            # Older workspaces keep the live link on the child.
            result = upstream.slicer_area.displayed_data.qsel.mean("x")
            manager.add_imagetool_child(
                itool(result, manager=False, execute=False),
                upstream.uid,
                source_spec=public_data(QSelAggregationOperation(dims=("x",))),
            )
        else:
            dialog = AggregateDialog(upstream.slicer_area)
            qtbot.addWidget(dialog)
            _set_aggregate(dialog, dims=("x",), func="mean")
            dialog.launch_mode_combo.setCurrentIndex(
                dialog.launch_mode_combo.findData("nest")
            )
            dialog.accept()
        (aggregate_uid,) = upstream._childtool_indices
        aggregate = manager._child_node(aggregate_uid)
        assert aggregate.has_source_binding == legacy
        if not legacy:
            assert manager._operations.graph.followed_entries(aggregate_uid) == {
                upstream.uid
            }
        aggregate._set_source_auto_update(False)
        _managed_interpolation_dialog(
            qtbot, aggregate, grid, placement="detach"
        ).accept()
        downstream = manager._node_for_target(manager.ntools - 1)
        upstream_uid, downstream_uid = upstream.uid, downstream.uid

        if reopen:
            aggregate.hide()
            workspace = tmp_path / "aggregate.itws"
            controller = manager._workspace_controller
            controller.saving._save_workspace_document(workspace)
            assert controller.loading._load_workspace_file(
                workspace, replace=True, associate=True, mark_dirty=False, select=False
            )
            source, upstream, aggregate, downstream = (
                manager._node_for_target(uid)
                for uid in (source.uid, upstream_uid, aggregate_uid, downstream_uid)
            )
            assert aggregate.imagetool is None
            manager.get_imagetool(source.uid)
            manager.get_imagetool(downstream_uid)

        changed = (raw + 100).rename(raw.name)
        graph = manager._operations.graph
        if reload_file:
            replacement = tmp_path / "replacement.h5"
            changed.to_netcdf(replacement, engine="h5netcdf")
            path.unlink()
            assert manager._operations.graph.reload_problem(downstream_uid) is not None
            replacement.replace(path)
            accept_dialog(downstream.slicer_area.reload_act.trigger)
        else:
            aggregate._set_source_auto_update(True)
            downstream._set_source_auto_update(True)
            previous_aggregate = graph.current_revision(aggregate_uid)
            previous_downstream = graph.current_revision(downstream_uid)
            source.slicer_area.replace_source_data(changed)
            qtbot.wait_until(lambda: downstream.source_state == "stale")
            assert upstream.source_state == aggregate.source_state == "stale"

            graph.edit_application(
                upstream_uid,
                graph.source_revision(upstream_uid),
                InterpolationFromInputOperation(method="nearest"),
            )
            assert upstream.source_state == aggregate.source_state == "stale"
            assert graph.current_revision(aggregate_uid) == previous_aggregate
            assert graph.current_revision(downstream_uid) == previous_downstream
            assert graph.auto_blockers(downstream_uid) == {aggregate_uid}

            manager._set_metadata_node(downstream)
            manager.metadata_provenance_page.update_button.click()

        assert (
            upstream.source_state
            == aggregate.source_state
            == downstream.source_state
            == "fresh"
        )
        xr.testing.assert_identical(
            downstream.slicer_area.displayed_data,
            changed.interp_like(grid_data, method="nearest").qsel.mean("x"),
        )
        downstream._set_source_auto_update(True)
        aggregate._set_source_auto_update(True)
        upstream._set_source_auto_update(True)
        latest = (changed + 1).rename(raw.name)
        previous = graph.current_revision(downstream_uid)
        source.slicer_area.replace_source_data(latest)
        qtbot.wait_until(lambda: graph.current_revision(downstream_uid) != previous)
        assert downstream.source_state == "fresh"
        xr.testing.assert_identical(
            downstream.slicer_area.displayed_data,
            latest.interp_like(grid_data, method="nearest").qsel.mean("x"),
        )
