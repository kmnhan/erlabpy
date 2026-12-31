from __future__ import annotations

import dataclasses
import importlib.metadata
import io
import json
import sys
import threading
import typing
from concurrent.futures import CancelledError
from contextlib import nullcontext
from types import SimpleNamespace

import lmfit
import numpy as np
import pydantic
import pytest
import xarray as xr
from qtpy import QtWidgets

import erlab.interactive.imagetool._serialization as imagetool_serialization
import erlab.interactive.imagetool.manager._workspace._format as workspace_format
import erlab.interactive.imagetool.manager._workspace._trust as workspace_trust
import erlab.interactive.utils as interactive_utils
from erlab._code_trust import CodeTrustReason
from erlab._provenance._model import (
    FileDataSelection,
    ReplayStep,
    ScriptInput,
    full_data,
    script,
    selection,
)
from erlab._provenance._operations import (
    IselOperation,
    ModelFitOperation,
    QSelAggregationOperation,
    ScriptCodeOperation,
    _ModelFitParameterSpec,
)
from erlab._provenance._trust import provenance_code_trust_entries
from erlab.analysis.fit import _serialization as fit_serialization
from erlab.interactive import _persistence_constants, _saved_tools
from erlab.interactive._code_trust import (
    create_entry,
    create_manifest,
    create_payload_entry,
    document_trust_has_trusted_lineage,
    document_trust_is_trusted,
    execution_capability_allows,
    issue_complete_execution_capability,
    new_document_trust,
    trusted_location_document_trust,
    untrusted_document_trust,
)
from erlab.interactive._code_trust._api import _document_trust_after_save
from erlab.interactive._code_trust._application import (
    load_document_trust,
    load_imported_document_trust,
    reset_saved_code_trust,
    save_document_trust,
)
from erlab.interactive._code_trust._payloads import store_code_payload_entries
from erlab.interactive._figurecomposer import FigureComposerTool, FigureSourceState
from erlab.interactive._figurecomposer import _rendering as figure_rendering
from erlab.interactive._figurecomposer._model._state import (
    FigureOperationState,
    FigureRecipeState,
)
from erlab.interactive.imagetool._mainwindow import ImageTool
from erlab.interactive.imagetool.manager._workspace._trust import (
    current_workspace_code_trust_manifest,
    workspace_code_trust_manifest,
)
from erlab.interactive.utils import ToolWindow
from tests.interactive.imagetool.manager.helpers import (
    click_tree_view_pos,
    dependency_status_badge,
    make_fit2d_child,
    open_netcdf_scans,
    publish_legacy_result,
    select_tools,
    show_legacy_script_result,
)
from tests.interactive.imagetool.manager.workspace._support import (
    _current_workspace_manifest,
    _current_workspace_payload_attrs,
    _current_workspace_payload_path,
    _edit_current_workspace_payload_attrs,
    _legacy_tree_manifest,
    _linear_edge,
    _released_workspace,
    _request_workspace_save_and_wait,
    _request_workspace_save_as_and_wait,
    _save_legacy_generation,
    _wait_for_workspace_cleanup,
    add_source_childtool,
)

if typing.TYPE_CHECKING:
    import pathlib


def _trust_uses_saved_signature(trust) -> bool:
    return trust.reason == CodeTrustReason.SIGNATURE


class _TrustProbeState(pydantic.BaseModel):
    value: int = 0


class _TrustProbeTool(ToolWindow):
    StateModel = _TrustProbeState

    def __init__(self, data: xr.DataArray) -> None:
        super().__init__()
        self._data = data
        self._status = _TrustProbeState()

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    @property
    def tool_status(self) -> _TrustProbeState:
        return self._status

    @tool_status.setter
    def tool_status(self, status: _TrustProbeState) -> None:
        self._status = status


def _workspace_manifest(
    code: str,
    *,
    workspace_id: str = "workspace",
    tool_identifier: str = _saved_tools.FIGURE_COMPOSER_TOOL_ID,
) -> dict:
    recipe = FigureRecipeState(
        operations=(FigureOperationState.custom(label="custom", code=code),)
    )
    attrs = workspace_format._workspace_manifest_attrs(
        {
            "tool_cls_qualname": tool_identifier,
            "tool_state": recipe.model_dump_json(),
        }
    )
    return {
        "workspace_id": workspace_id,
        "root_order": [],
        "nodes": [
            {
                "kind": "tool",
                "path": "figures/0",
                "payload_attrs": attrs,
            }
        ],
    }


def _workspace_manifest_from_attrs(
    attrs: dict[str, typing.Any], *, kind: str = "imagetool", path: str = "0"
) -> dict:
    return {
        "nodes": [
            {
                "kind": kind,
                "path": path,
                "payload_attrs": workspace_format._workspace_manifest_attrs(attrs),
            }
        ]
    }


def _loaded_workspace_trust(
    manager,
    workspace_path: pathlib.Path,
    manifest: dict,
    *,
    selected_paths: set[str] | None = None,
):
    return manager._workspace_controller._loaded_workspace_code_trust(
        workspace_path, manifest, selected_paths=selected_paths
    )


def _load_workspace(manager, workspace_path: pathlib.Path, *, replace: bool = True):
    return manager._workspace_controller.loading._load_workspace_file(
        workspace_path,
        replace=replace,
        associate=False,
        mark_dirty=not replace,
        select=False,
    )


@pytest.fixture
def external_workspace(tmp_path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    workspace_path = tmp_path / "external.itws"
    workspace_path.touch()
    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    return workspace_path


def _serialized_imagetool_state(
    *,
    path: str = "scan.h5",
    target: str = "os:remove",
) -> dict:
    return {
        "file_path": path,
        "load_func": [
            target,
            {},
            FileDataSelection(kind="dataarray").model_dump(mode="json"),
        ],
    }


def _restore_imagetool(
    qtbot,
    *,
    state: dict[str, typing.Any] | None = None,
    attrs: dict[str, typing.Any] | None = None,
    trust=None,
) -> ImageTool:
    source = ImageTool(xr.DataArray(np.ones((2, 2)), dims=("x", "y")))
    qtbot.addWidget(source)
    dataset = source.to_dataset()
    if state:
        saved_state = json.loads(dataset.attrs["itool_state"])
        saved_state.update(state)
        dataset.attrs["itool_state"] = json.dumps(saved_state)
    if attrs:
        dataset.attrs.update(attrs)
    kwargs = {} if trust is None else {"_code_trust": trust}
    restored = ImageTool.from_dataset(dataset, **kwargs)
    qtbot.addWidget(restored)
    return restored


def _model_fit_operation() -> ModelFitOperation:
    return ModelFitOperation(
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


def _model_fit_source_spec():
    return full_data(_model_fit_operation())


def _script_source(code: str = "derived = data + 1"):
    return full_data(ScriptCodeOperation(label="Stored code", code=code))


@pytest.fixture
def inspected_programs(monkeypatch):
    locations = []

    def inspect(spec, *, location_prefix):
        locations.append(location_prefix)
        return provenance_code_trust_entries(spec, location_prefix=location_prefix)

    monkeypatch.setattr(workspace_trust, "provenance_code_trust_entries", inspect)
    return locations


def test_workspace_code_trust_manifest_uses_metadata_and_not_workspace_id() -> None:
    first = workspace_code_trust_manifest(
        _workspace_manifest("ax.plot([1])", workspace_id="first")
    )
    same_code = workspace_code_trust_manifest(
        _workspace_manifest("ax.plot([1])", workspace_id="attacker-copy")
    )
    changed_code = workspace_code_trust_manifest(
        _workspace_manifest("ax.plot([2])", workspace_id="first")
    )

    assert first.canonical_bytes() == same_code.canonical_bytes()
    assert first.canonical_bytes() != changed_code.canonical_bytes()


@pytest.fixture
def fitted_tool_input():
    scan = xr.DataArray(
        np.arange(80.0).reshape(4, 4, 5),
        coords={"x": np.arange(4), "alpha": np.arange(4.0), "eV": np.arange(5.0)},
        name="scan",
    )
    spec = _model_fit_source_spec()
    entries = provenance_code_trust_entries(spec, location_prefix="fit")
    _, capability = issue_complete_execution_capability(new_document_trust(), entries)
    selected = spec.apply(scan, authorization=capability)
    item = ScriptInput(name="data", source_spec=spec.model_dump(mode="json"))
    return scan, selected, item, entries[0]


def test_cancelled_workspace_review_keeps_displayed_result(
    manager_context, fitted_tool_input, tmp_path, monkeypatch, qtbot
):

    from erlab.interactive.derivative import DerivativeTool

    with manager_context() as manager:
        scan, selected, item, _ = fitted_tool_input
        manager.add_imagetool(ImageTool(scan, _in_manager=True), show=False)
        tool = DerivativeTool(selected)
        tool.set_script_inputs((item,), primary_input="data")
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        manager._node_for_target(uid)._set_source_auto_update(False)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(tmp_path / "fit.itws")
        trust = manager._workspace_state.code_trust
        assert _trust_uses_saved_signature(trust)
        source = manager._node_for_target(0)
        graph = manager._operations.graph
        before = graph.current_revision(uid)
        expected = tool.result.copy(deep=True)
        source.slicer_area.replace_source_data(2 * scan, emit_edited=True)
        review = controller._commit_provenance_change
        cancelled = threading.Event()

        def cancel_after_review(*args, **kwargs):
            decision = review(*args, **kwargs)
            cancelled.set()
            return decision

        with monkeypatch.context() as patch:
            patch.setattr(controller, "_commit_provenance_change", cancel_after_review)
            with (
                qtbot.assertNotEmitted(tool.sigDataChanged),
                pytest.raises(CancelledError),
            ):
                graph.refresh(uid, is_cancelled=cancelled.is_set)

        assert cancelled.is_set()
        assert graph.is_stale(uid)
        assert graph.current_revision(uid) == before
        assert manager._workspace_state.code_trust == trust
        xr.testing.assert_identical(tool.result, expected)
        graph.refresh(uid)
        xr.testing.assert_allclose(tool.tool_data, 2 * selected)
        assert not graph.is_stale(uid)


def test_paused_tool_cannot_run_its_selection_during_attachment(
    manager_context, qtbot, fitted_tool_input, monkeypatch
):

    from erlab.interactive._dntool import DenoiseTool

    scan, selected, item, _ = fitted_tool_input
    original = DenoiseTool(selected)
    qtbot.addWidget(original)
    original.set_script_inputs((item,), primary_input="data")
    restored = DenoiseTool.from_dataset(original.to_dataset())
    qtbot.addWidget(restored)
    assert not document_trust_is_trusted(restored._document_trust)

    def unexpected_fit(*args, **kwargs):
        pytest.fail("The standalone tool has not been approved")

    with manager_context() as manager:
        manager.add_imagetool(ImageTool(scan, _in_manager=True), show=False)
        monkeypatch.setattr(ModelFitOperation, "apply", unexpected_fit)
        with pytest.raises(CancelledError):
            manager.add_childtool(restored, script_inputs={"data": 0}, show=False)
        assert not manager._node_for_target(0)._childtool_indices
        assert not current_workspace_code_trust_manifest(manager).entries
        assert document_trust_is_trusted(manager._workspace_state.code_trust)


def test_attaching_a_local_selection_keeps_imported_code_paused(
    manager_context, unsigned_console_workspace, fitted_tool_input
):
    from erlab.interactive._dntool import DenoiseTool

    scan, selected, item, _ = fitted_tool_input
    with manager_context() as manager:
        manager.add_imagetool(ImageTool(scan, _in_manager=True), show=False)
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            unsigned_console_workspace,
            replace=False,
            associate=False,
            mark_dirty=True,
            select=False,
        )
        external = current_workspace_code_trust_manifest(manager)
        assert external.entries
        tool = DenoiseTool(selected)
        tool.set_script_inputs((item,), primary_input="data")
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        graph = manager._operations.graph
        (operand,) = graph.tracked_inputs(uid)
        xr.testing.assert_allclose(graph.read_operand(operand), selected)
        assert controller.issue_code_execution_capability(external.entries) is None


@pytest.mark.parametrize("computed", [False, True], ids=["denoise", "derivative"])
def test_native_tool_selection_keeps_one_approval_when_hidden(
    manager_context, tmp_path, unsigned_console_workspace, fitted_tool_input, computed
):

    from erlab.interactive._dntool import DenoiseTool
    from erlab.interactive.derivative import DerivativeTool

    scan, selected, item, expected = fitted_tool_input
    path = tmp_path / "fit-input.itws"
    with manager_context() as manager:
        manager.add_imagetool(ImageTool(scan, _in_manager=True), show=False)
        # The derivative already has a result. Denoise has only an input.
        tool = DerivativeTool(selected) if computed else DenoiseTool(selected)
        tool.set_script_inputs((item,), primary_input="data")
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        before = current_workspace_code_trust_manifest(manager)
        (expression,) = before.entries
        assert expression.execution_identity() == expected.execution_identity()
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        manager.remove_all_tools()
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager._node_for_target(uid).tool_window is None
        assert current_workspace_code_trust_manifest(manager) == before
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
        xr.testing.assert_allclose(manager.get_childtool(uid).tool_data, selected)
        assert current_workspace_code_trust_manifest(manager) == before

        assert controller.loading._load_workspace_file(
            unsigned_console_workspace,
            replace=False,
            associate=False,
            mark_dirty=True,
            select=False,
        )
        graph = manager._operations.graph
        (operand,) = graph.tracked_inputs(uid)
        xr.testing.assert_allclose(graph.read_operand(operand), selected)
        if computed:
            manager.get_imagetool(0).slicer_area.replace_source_data(scan * 2)
            manager._flush_idle_work(force=True)
            graph.refresh(uid)
            xr.testing.assert_allclose(
                manager.get_childtool(uid).tool_data, selected * 2
            )
        assert expression in current_workspace_code_trust_manifest(manager).entries
        controller._set_workspace_code_trust(untrusted_document_trust())
        (operand,) = graph.tracked_inputs(uid)
        with pytest.raises(CancelledError):
            graph.read_operand(operand)


def _graph_manifest(saved, *, inspections=None):
    return workspace_code_trust_manifest(
        {
            "schema_version": _persistence_constants.WORKSPACE_SCHEMA_VERSION,
            "operation_graph": saved,
        },
        inspections=inspections,
    )


def test_native_recipe_restores_without_granting_fit_expression_approval():
    from erlab._provenance import Follow, ProvenanceGraph, Recipe
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import RenameOperation

    source = xr.DataArray([1.0, 3.0, 5.0], dims="x", coords={"x": [0, 1, 2]})
    queued = []
    graph = ProvenanceGraph(schedule_update=queued.append)
    graph.add_source("scan", source)
    key = graph.derive(
        "result", Recipe.bind(RenameOperation(name="result"), Follow("scan")), auto=True
    )
    graph.set_recipe("result", Recipe.bind(_model_fit_operation(), Follow("scan")))
    saved = GraphDocument.capture(graph).model_dump(mode="json")
    manifest = _graph_manifest(saved)
    assert any(
        entry.feature == "erlab.provenance.model-fit-parameter-expression"
        for entry in manifest.entries
    )

    restored_queue = []
    restored = ProvenanceGraph(schedule_update=restored_queue.append)
    GraphDocument.model_validate(saved).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    assert not restored_queue
    assert restored.is_stale("result")
    assert restored.entry("result").auto
    with pytest.raises(PermissionError):
        restored.refresh("result")
    assert restored.current_revision("result") == key
    xr.testing.assert_identical(restored.data(key), source.rename("result"))


@pytest.mark.parametrize("approved_elsewhere", [False, True])
def test_signed_calculation_rejects_a_different_parameter_expression(
    manager_context, approved_elsewhere
):

    from erlab._provenance import Follow, ProvenanceGraph, Recipe
    from erlab._provenance._document import GraphDocument

    with manager_context() as manager:
        graph = ProvenanceGraph(authorize=manager._operations._authorize)
        scan = xr.DataArray([1.0, 3.0, 5.0], coords={"x": [0, 1, 2]})
        graph.add_source("scan", scan)
        key = graph.derive("fit", Recipe.bind(_model_fit_operation(), Follow("scan")))
        expected = graph.data(key)
        changed = _model_fit_operation()
        changed.parameters["c1"] = _ModelFitParameterSpec(expr="3 * c0")
        if approved_elsewhere:
            graph.derive("other", Recipe.bind(changed, Follow("scan")))
        manifest = _graph_manifest(GraphDocument.capture(graph).model_dump(mode="json"))
        save_document_trust(new_document_trust(), manifest)
        trust = load_document_trust(manifest)
        assert trust.reason == CodeTrustReason.SIGNATURE
        manager._workspace_controller._set_workspace_code_trust(trust)

        with pytest.raises(CancelledError):
            graph.edit_application("fit", key, changed)
        assert graph.current_revision("fit") == key
        xr.testing.assert_identical(graph.data(graph.refresh("fit")), expected)


def test_saved_native_fit_inspection_tracks_the_recipe(monkeypatch):
    from erlab._provenance import Follow, ProvenanceGraph, Recipe
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import RenameOperation

    graph = ProvenanceGraph()
    graph.add_source("scan", xr.DataArray([1.0, 2.0], dims="x"))
    for name in ("a", "b"):
        graph.derive(name, Recipe.bind(RenameOperation(name=name), Follow("scan")))
        graph.set_recipe(name, Recipe.bind(_model_fit_operation(), Follow("scan")))
    inspections = {}

    def inspect():
        return _graph_manifest(
            GraphDocument.capture(graph).model_dump(mode="json"),
            inspections=inspections,
        )

    models = []
    load_model = ModelFitOperation._model

    def model(self):
        models.append(self)
        return load_model(self)

    monkeypatch.setattr(ModelFitOperation, "_model", model)
    first = inspect()
    assert len(first.entries) == len(models) == 2
    models.clear()
    assert inspect() == first
    assert not models

    changed = _model_fit_operation()
    changed.parameters["c1"] = _ModelFitParameterSpec(expr="3 * c0")
    graph.set_recipe("b", Recipe.bind(changed, Follow("scan")))
    updated = inspect()
    assert {entry.code for entry in updated.entries} == {"2 * c0", "3 * c0"}
    assert len(models) == 1


def _add_script_windows(manager, monkeypatch, path):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    reset_saved_code_trust(domain="erlab.workspace")
    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    monkeypatch.setattr(
        manager._workspace_controller, "_workspace_save_dialog", lambda **_: str(path)
    )
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    # Two standalone windows can change order independently of the graph program.
    for i in (1, 2, 3):
        manager.add_imagetool(
            ImageTool(data + i, _in_manager=True),
            provenance_spec=_script_source(f"derived = data + {i}"),
            replay_source_data=data,
            show=True,
        )
    tools = ToolsNamespace(manager)
    tools.itool(tools[0] * 2)


def _check_untrusted_reopen(manager_context, path, saved):
    assert not document_trust_is_trusted(load_document_trust(saved))
    with manager_context() as restored:
        assert _load_workspace(restored, path)
        assert current_workspace_code_trust_manifest(restored) == saved
        trust = restored._workspace_state.code_trust
        assert not document_trust_is_trusted(trust)
        assert not trust.local_document_identities


@pytest.mark.parametrize("partial", [False, True])
def test_display_save_does_not_grant_approval(
    qtbot, tmp_path, manager_context, monkeypatch, partial
):
    path = tmp_path / "untrusted.itws"
    with manager_context() as manager:
        _add_script_windows(manager, monkeypatch, path)
        controller = manager._workspace_controller
        controller._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        first = manager._node_for_target(0)
        if partial:
            entries = provenance_code_trust_entries(
                first.provenance_spec,
                location_prefix=workspace_trust.provenance_location(manager, first.uid),
            )
            with controller.local_code_edit(entries, edited_entries=entries):
                pass
        assert _request_workspace_save_as_and_wait(qtbot, manager)
        state = manager._workspace_state
        before = state.code_trust
        assert not document_trust_is_trusted(before)
        assert bool(before.local_document_identities) is partial
        earlier = workspace_code_trust_manifest(state.saved_manifest)
        assert earlier.entries

        first.hide()
        qtbot.wait_until(lambda: manager.is_workspace_modified)
        assert _request_workspace_save_and_wait(qtbot, manager)
        assert state.code_trust is before
        assert workspace_code_trust_manifest(state.saved_manifest) == earlier

    _check_untrusted_reopen(manager_context, path, earlier)


@pytest.mark.parametrize("change", ["order", "recipe", "during-full", "during-display"])
def test_display_save_checks_actual_code_owners(
    qtbot, tmp_path, manager_context, monkeypatch, change
):
    from erlab._provenance import Follow, Recipe

    path = tmp_path / "code.itws"
    with manager_context() as manager:
        _add_script_windows(manager, monkeypatch, path)
        controller = manager._workspace_controller
        assert _request_workspace_save_as_and_wait(qtbot, manager)
        _wait_for_workspace_cleanup(qtbot, controller)
        state = manager._workspace_state
        assert _trust_uses_saved_signature(state.code_trust)
        earlier = workspace_code_trust_manifest(state.saved_manifest)
        assert earlier.entries
        first = manager._node_for_target(0)
        if change != "during-full":
            first.hide()
            qtbot.wait_until(lambda: manager.is_workspace_modified)
        in_flight = change in {"during-full", "during-display"}
        if in_flight:
            results = []
            assert controller.save(on_finished=results.append)
            assert controller._background_save_worker is not None
        if change == "order":
            manager._tool_graph.move_root_rows([(2, 1)])
        else:
            target = manager._node_for_target(3)
            manager._operations.graph.set_recipe(
                target.uid, Recipe.bind(_model_fit_operation(), Follow(first.uid))
            )
        if in_flight:
            qtbot.wait_until(lambda: results == [True])
            assert workspace_code_trust_manifest(state.saved_manifest) == earlier
            assert manager.is_workspace_modified
            if change == "during-full":
                first.hide()
            else:
                first.show()
        assert _request_workspace_save_and_wait(qtbot, manager)
        saved = workspace_code_trust_manifest(state.saved_manifest)
        assert saved != earlier
        assert not document_trust_is_trusted(state.code_trust)

    _check_untrusted_reopen(manager_context, path, saved)


@pytest.mark.parametrize("filtered", [False, True])
def test_signed_visibility_save_reuses_unchanged_scripts(
    qtbot, tmp_path, manager_context, inspected_programs, monkeypatch, filtered
):
    from erlab._provenance._operations import BoxcarFilterOperation
    from erlab.interactive.derivative import DerivativeTool
    from erlab.interactive.imagetool.manager._console import ToolsNamespace
    from tests.interactive.imagetool.manager.provenance._common import (
        _manager_replay_file_spec,
    )

    path = tmp_path / "signed.itws"
    # Both integer and floating point coordinates must survive the first show.
    data = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        coords={"x": np.arange(4), "y": np.arange(6.0)},
    )
    with manager_context() as manager:
        file = _manager_replay_file_spec(tmp_path / "scan.nc")
        previous = manager._provenance_revisions.add(data, file)
        spec = script(
            ScriptCodeOperation(label="Offset", code="result = scan + 1"),
            start_label="Offset scan",
            active_name="result",
            script_inputs=(
                ScriptInput(name="scan", revision_id=previous, provenance_spec=file),
            ),
        )
        manager.add_imagetool(
            ImageTool(data + 1, _in_manager=True),
            provenance_spec=spec,
            show=False,
        )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2)
        manager.remove_imagetool(0)
        index = manager.add_imagetool(
            ImageTool(data + 2, _in_manager=True),
            provenance_spec=_script_source("derived = data + 2"),
            replay_source_data=data,
            show=False,
        )
        expected = data + 2
        tool = DerivativeTool(expected)
        tool.set_script_inputs((ScriptInput(name="data"),), primary_input="data")
        editor = manager.add_childtool(tool, script_inputs={"data": index}, show=False)
        if filtered:
            node = manager._node_for_target(index)
            operation = BoxcarFilterOperation(size={"x": 3})
            node.slicer_area.apply_filter_operation(operation)
            expected = operation.apply(expected)
            node.hide()
        manager._workspace_controller.saving._save_workspace_document(path)

    with manager_context() as manager:
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        trust = manager._workspace_state.code_trust
        assert _trust_uses_saved_signature(trust)
        assert any(e.location.startswith("revisions/") for e in trust.manifest.entries)
        node = manager._node_for_target(manager._tool_graph.displayed_indices[-1])
        # Reading an unchanged editor must not invalidate the next display save.
        assert manager._child_node(editor).tool_window is None
        manager.get_childtool(editor)
        inspected_programs.clear()
        inspections = []
        inspect = workspace_trust.workspace_code_trust_manifest

        def count_inspection(*args, **kwargs):
            inspections.append(True)
            return inspect(*args, **kwargs)

        monkeypatch.setattr(
            workspace_trust, "workspace_code_trust_manifest", count_inspection
        )

        from erlab._provenance._document import GraphDocument

        def unexpected_capture(graph):
            pytest.fail("A visibility change must not capture the calculation graph")

        store = controller._workspace_store
        publish = store.publish_display
        changes = []

        def publish_display(base, *, windows, **kwargs):
            changes.append(tuple(windows))
            return publish(base, windows=windows, **kwargs)

        monkeypatch.setattr(store, "publish_display", publish_display)
        with monkeypatch.context() as patch:
            patch.setattr(GraphDocument, "capture", unexpected_capture)
            for change in (node.show, node.hide, node.show, node.hide):
                change()
                qtbot.wait_until(lambda: manager.is_workspace_modified)
                assert _request_workspace_save_and_wait(qtbot, manager)
                assert manager._workspace_state.code_trust == trust
                assert changes == [(node.uid,)]
                changes.clear()
        assert not inspected_programs
        assert not inspections
        xr.testing.assert_equal(node.data_for_role("displayed"), expected)
        saved = store.current_generation().manifest
        assert workspace_code_trust_manifest(saved) == trust.manifest


@pytest.mark.parametrize(
    ("change", "rechecked"),
    [
        ("edit", ["revisions/first/provenance"]),
        ("move", ["revisions/third/provenance"]),
        ("reorder", []),
        ("remove", []),
    ],
)
def test_signed_save_checks_current_code_owners_and_order(
    manager_context, inspected_programs, change, rechecked
):
    def revision(name, code):
        return {
            "revision_id": name,
            "provenance_spec": _script_source(code).model_dump(mode="json"),
        }

    first = revision("first", "derived = data + 1")
    second = revision("second", "derived = data + 2")
    snapshot = {"nodes": [], "provenance_revisions": [first, second]}
    with manager_context() as manager:
        controller = manager._workspace_controller
        controller._record_saved_workspace_code_trust(snapshot, trusted_lineage=True)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
        if change == "edit":
            first["provenance_spec"]["operations"][0]["code"] = "derived = data + 3"
        elif change == "move":
            first["revision_id"] = "third"
        elif change == "reorder":
            snapshot["provenance_revisions"].reverse()
        else:
            snapshot["provenance_revisions"].pop()
        inspected_programs.clear()
        controller._record_saved_workspace_code_trust(snapshot, trusted_lineage=True)
        trust = manager._workspace_state.code_trust
        assert not document_trust_is_trusted(trust)
        assert inspected_programs == rechecked
        assert trust.manifest == workspace_code_trust_manifest(snapshot)


def test_saved_inspections_preserve_parameter_order_and_private_contexts():
    fit = _model_fit_operation()
    fit.parameters["c0"] = _ModelFitParameterSpec(expr="1 + 1")
    program = full_data(fit).model_dump(mode="json")
    saved = {
        "provenance_revisions": [{"revision_id": "fit", "provenance_spec": program}]
    }
    inspections = {}
    clean = workspace_code_trust_manifest(saved)
    assert len(clean.entries) == 2
    # Neither the first review nor a later one can modify the stored context.
    for _ in range(2):
        review = workspace_code_trust_manifest(saved, inspections=inspections)
        assert review == clean
        review.entries[0].context["parameter"] = "modified"
    assert workspace_code_trust_manifest(saved, inspections=inspections) == clean

    parameters = program["operations"][0]["parameters"]
    parameters["c0"] = parameters.pop("c0")
    updated = workspace_code_trust_manifest(saved, inspections=inspections)
    assert updated.entries == clean.entries[::-1]
    assert updated == workspace_code_trust_manifest(saved)


def test_workspace_review_follows_saved_node_order(tmp_path, manager_context):
    path = tmp_path / "reordered.itws"
    data = xr.DataArray(np.arange(3.0), dims="x")
    with manager_context() as manager:
        for offset in (1, 2):
            manager.add_imagetool(
                ImageTool(data + offset, _in_manager=True),
                provenance_spec=_script_source(f"derived = data + {offset}"),
                replay_source_data=data,
                show=False,
            )
        manager._tool_graph.move_root_rows([(1, 0)])
        live = current_workspace_code_trust_manifest(manager)
        assert live.entries[0].code == "derived = data + 2"
        manager._workspace_controller.saving._save_workspace_document(path)
        assert workspace_code_trust_manifest(_current_workspace_manifest(path)) == live


@pytest.mark.parametrize("script_first", [False, True])
def test_mixed_workspace_approval_follows_saved_script_locations(
    tmp_path, manager_context, monkeypatch, script_first
) -> None:
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    script_path = tmp_path / "script.itws"
    released = _released_workspace(tmp_path, "v3.30.1-duplicate")
    combined = tmp_path / "combined.itws"
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(
            ImageTool(data + 1, _in_manager=True),
            provenance_spec=_script_source(),
            replay_source_data=data,
            show=False,
        )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2)
        manager.remove_imagetool(0)
        manager._workspace_controller.saving._save_workspace_document(script_path)
        signed = current_workspace_code_trust_manifest(manager)
        assert signed.entries
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)

    first, second = (script_path, released) if script_first else (released, script_path)
    with manager_context() as manager:
        assert _load_workspace(manager, first)
        assert _load_workspace(manager, second, replace=False)
        live = current_workspace_code_trust_manifest(manager)
        # Importing the script moves its closed input to a new revision. Importing
        # the data-only file leaves the script at its original signed location.
        assert [e.execution_identity() for e in live.entries] == [
            e.execution_identity() for e in signed.entries
        ]
        assert (live == signed) is script_first
        controller = manager._workspace_controller
        capability = controller.issue_code_execution_capability(live.entries)
        assert (capability is not None) is script_first
        controller.saving._save_workspace_document(combined)

    with manager_context() as manager:
        assert _load_workspace(manager, combined)
        assert current_workspace_code_trust_manifest(manager) == live
        assert (
            _trust_uses_saved_signature(manager._workspace_state.code_trust)
            is script_first
        )
        capability = manager._workspace_controller.issue_code_execution_capability(
            live.entries
        )
        assert (capability is not None) is script_first


@pytest.mark.parametrize("selected_paths", [None, {"1"}])
def test_released_signature_follows_the_saved_window(
    manager_context, unsigned_console_workspace, selected_paths
):
    path = unsigned_console_workspace
    manifest = _current_workspace_manifest(path)
    with manager_context() as manager:
        assert _load_workspace(manager, path)
        node = manager._node_for_target(1)
        # Released versions signed the row number, even for an embedded script.
        old = create_manifest(
            workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN,
            workspace_trust.WORKSPACE_CODE_TRUST_POLICY_VERSION,
            provenance_code_trust_entries(
                node.provenance_spec, location_prefix="1/provenance"
            ),
        )
        assert save_document_trust(new_document_trust(), old)[1]
        trust = _loaded_workspace_trust(
            manager, path, manifest, selected_paths=selected_paths
        )
        assert _trust_uses_saved_signature(trust)
        assert trust.manifest == current_workspace_code_trust_manifest(manager)
        assert trust.manifest.entries[0].location.startswith(f"nodes/{node.uid}/")
        changed = next(entry for entry in manifest["nodes"] if entry["uid"] == node.uid)
        changed["payload_attrs"] = workspace_format._workspace_manifest_attrs(
            {"itool_provenance_spec": _script_source().model_dump_json()}
        )
        assert not document_trust_is_trusted(
            _loaded_workspace_trust(
                manager, path, manifest, selected_paths=selected_paths
            )
        )


def test_released_signature_covers_nested_images(
    manager_context, tmp_path, isolated_workspace_notary
):
    path = _released_workspace(tmp_path, "v3.30.1-console-images")
    saved = workspace_trust.workspace_code_trust_manifest(
        _current_workspace_manifest(path)
    )
    assert any("data_3 + data_3" in entry.code for entry in saved.entries)
    assert save_document_trust(new_document_trust(), saved)[1]
    with manager_context() as manager:
        assert _load_workspace(manager, path)
        trust = manager._workspace_state.code_trust
        assert _trust_uses_saved_signature(trust)
        assert trust.manifest == current_workspace_code_trust_manifest(manager)


def test_reindex_does_not_grant_approval_to_an_imported_copy(
    manager_context, unsigned_console_workspace, tmp_path, monkeypatch
):
    from qtpy import QtCore

    from erlab.interactive.imagetool.manager._workspace import _controller

    combined = tmp_path / "combined.itws"
    with manager_context() as manager:
        controller = manager._workspace_controller
        assert _load_workspace(manager, unsigned_console_workspace)
        monkeypatch.setattr(
            _controller, "confirm_code_trust", lambda *args, **kwargs: True
        )
        controller.review_and_approve_workspace_code_trust()
        monkeypatch.setattr(
            _controller, "confirm_code_trust", lambda *args, **kwargs: False
        )
        assert _load_workspace(manager, unsigned_console_workspace, replace=False)
        original = manager._node_for_target(1)
        imported = manager._node_for_target(3)

        def approved():
            entries = current_workspace_code_trust_manifest(manager).entries
            assert len(entries) == 2
            return [
                e
                for e in entries
                if controller.issue_code_execution_capability((e,)) is not None
            ]

        (reviewed,) = approved()
        model = manager.tree_view.model()
        assert model.dropMimeData(
            model.mimeData([model.index(3, 0)]),
            QtCore.Qt.DropAction.MoveAction,
            1,
            0,
            QtCore.QModelIndex(),
        )
        manager.reindex_action.trigger()
        assert (original.index, imported.index) == (2, 1)
        assert approved() == [reviewed]
        for index, result, allowed in ((0, original, True), (3, imported, False)):
            source = manager.get_imagetool(index).slicer_area
            changed = source.displayed_data * 3
            source.replace_source_data(changed)
            manager._flush_idle_work(force=True)
            assert (
                manager._lineage_controller._refresh_source_chain_to_uid(result.uid)
                == allowed
            )
            if allowed:
                xr.testing.assert_identical(result.current_public_data(), changed * 2)
        controller.saving._save_workspace_document(combined)
        assert _load_workspace(manager, combined)
        assert not approved()


@pytest.mark.parametrize("watched", [False, True])
def test_data_updates_skip_unrelated_workspace_code(
    manager_context, tmp_path, monkeypatch, watched
):
    from erlab.interactive.derivative import DerivativeTool

    path = tmp_path / "signed.itws"
    scan = xr.DataArray(
        np.arange(24.0).reshape(4, 6) ** 2,
        coords={"x": np.arange(4.0), "y": np.arange(6.0)},
        name="scan",
    )
    with manager_context() as manager:
        manager.add_imagetool(ImageTool(scan, _in_manager=True), show=False)
        tool = DerivativeTool(scan)
        tool.set_script_inputs((ScriptInput(name="data"),), primary_input="data")
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        manager.add_imagetool(
            ImageTool(scan + 1, _in_manager=True),
            provenance_spec=_script_source(),
            replay_source_data=scan,
            show=False,
        )
        manager._workspace_controller.saving._save_workspace_document(path)
        assert _load_workspace(manager, path)
        manager.get_childtool(uid)
        area = manager.get_imagetool(0).slicer_area
        if watched:
            manager._node_for_target(0).set_watched_binding("scan", "watch:scan")
        manager._flush_idle_work(force=True)
        trust = manager._workspace_state.code_trust
        assert _trust_uses_saved_signature(trust)
        before = current_workspace_code_trust_manifest(manager)
        scans = []

        def inspect(document):
            scans.append(True)
            return current_workspace_code_trust_manifest(document)

        with monkeypatch.context() as patch:
            patch.setattr(
                workspace_trust, "current_workspace_code_trust_manifest", inspect
            )
            for factor in (2, 3):
                changed = scan * factor
                if watched:
                    manager._data_watched_update("scan", "watch:scan", changed)
                else:
                    area.replace_source_data(changed)
                manager._flush_idle_work(force=True)
                assert manager._operations.update(uid)
                xr.testing.assert_identical(
                    manager.get_childtool(uid).tool_data, changed
                )
        assert not scans
        assert manager._workspace_state.code_trust == trust
        assert current_workspace_code_trust_manifest(manager) == before


def test_replay_review_follows_a_closed_script_through_native_steps(manager_context):
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    data = xr.DataArray(np.arange(5.0), dims="x")
    first = "derived = data + 1"
    last = "out = values + 3"
    with manager_context() as manager:
        manager.add_imagetool(
            ImageTool(data + 1, _in_manager=True),
            provenance_spec=_script_source(first),
            replay_source_data=data,
            show=False,
        )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        graph = manager._operations.graph
        source = graph.current_revision(manager._node_for_target(0).uid)
        node = manager._node_for_target(1)
        item = manager._lineage_controller._script_input_for_node(node, name="values")
        manager.remove_imagetool(0)
        spec = script(
            ScriptCodeOperation(label="Offset", code=last),
            start_label="Use input",
            active_name="out",
            primary_input="values",
            script_inputs=(item,),
        )
        store = manager._provenance_revisions
        runtime = provenance_code_trust_entries(
            spec,
            location_prefix="runtime",
            input_store=store,
            external_input_names=set(),
        )
        assert {entry.code for entry in runtime} == {first, last}
        located = workspace_trust.locate_replay_code_entries(
            store, spec, runtime, location_prefix="target/provenance"
        )
        (owner,) = [entry for entry in located if entry.code == first]
        assert owner.location.startswith(f"revisions/{source}/provenance/")
        assert owner in current_workspace_code_trust_manifest(manager).entries
        assert {entry.execution_identity() for entry in located} == {
            entry.execution_identity() for entry in runtime
        }

        # A live input supplies the values directly. It runs no source code.
        live = workspace_trust.locate_replay_code_entries(
            store,
            spec,
            runtime,
            location_prefix="target/provenance",
            skip_producer=lambda edge: edge.name == "values",
        )
        assert [entry.code for entry in live] == [last]


def test_replay_review_uses_the_recorded_fit_only():
    from erlab._provenance import ProvenanceGraph
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._records import Application, DataRevision
    from erlab._provenance._revisions import _ProvenanceRevisionStore

    graph = ProvenanceGraph()
    store = _ProvenanceRevisionStore()
    store.bind_graph(graph)
    for name in ("first", "other"):
        result = f"{name}-fit"
        fit = Application.from_inputs(_model_fit_operation(), (("data", name),))
        graph.adopt_recorded(
            name,
            xr.DataArray(1.0),
            (DataRevision(name, None, False), DataRevision(result, fit, True)),
            revision_ids={name: name, result: result},
        )
    spec = script(
        ScriptCodeOperation(label="Offset", code="out = values + 3"),
        start_label="Use fit",
        active_name="out",
        primary_input="values",
        script_inputs=(ScriptInput(name="values", revision_id="first-fit"),),
    )
    runtime = provenance_code_trust_entries(
        spec, location_prefix="runtime", input_store=store, external_input_names=set()
    )
    assert len(runtime) == 2
    located = workspace_trust.locate_replay_code_entries(
        store, spec, runtime, location_prefix="target/provenance"
    )
    document = GraphDocument.capture(graph)
    calculation = graph.revision("first-fit").producer.code_owner
    assert calculation != graph.revision("other-fit").producer.code_owner
    (owner,) = [e for e in located if e.location.startswith("operation-graph/")]
    assert owner.location.startswith(f"operation-graph/calculations/{calculation}/")
    assert (
        owner
        in workspace_code_trust_manifest(
            {
                "schema_version": _persistence_constants.WORKSPACE_SCHEMA_VERSION,
                "operation_graph": document.model_dump(mode="json"),
            }
        ).entries
    )


def test_workspace_review_keeps_script_signed_on_source_revision(
    tmp_path, manager_context
):
    from erlab._provenance._operations import GaussianFilterOperation
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    path = tmp_path / "filtered-script.itws"
    data = xr.DataArray(np.arange(5.0), dims="x", coords={"x": np.arange(5.0)})
    code = "derived = data + 1"
    with manager_context() as manager:
        manager.add_imagetool(
            ImageTool(data + 1, _in_manager=True),
            provenance_spec=_script_source(code),
            replay_source_data=data,
            show=False,
        )
        node = manager._node_for_target(0)
        node.slicer_area.apply_filter_operation(
            GaussianFilterOperation(sigma={"x": 0.5})
        )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2)
        graph = manager._operations.graph
        display_id = graph.current_revision(node.uid)
        assert graph.has_display_filter(display_id)
        # The filter reads the signed source. It cannot add a second
        # copy of its code under the displayed revision.
        source_id = graph.source_revision(node.uid)
        live = current_workspace_code_trust_manifest(manager)
        locations = [entry.location for entry in live.entries if entry.code == code]
        assert any(
            loc.startswith(f"revisions/{source_id}/provenance/") for loc in locations
        )
        assert not any(loc.startswith(f"revisions/{display_id}/") for loc in locations)
        manager._workspace_controller.saving._save_workspace_document(path)
        saved = _current_workspace_manifest(path)
        assert workspace_code_trust_manifest(saved) == live

    with manager_context() as manager:
        assert _load_workspace(manager, path)
        assert current_workspace_code_trust_manifest(manager) == live

    # A change to the original producer still invalidates the review.
    source = next(
        record
        for record in saved["provenance_revisions"]
        if record["revision_id"] == source_id
    )
    operation = source["provenance_spec"]["steps"][-1]["operation"]
    assert operation["code"] == code
    operation["code"] = "derived = data + 2"
    assert workspace_code_trust_manifest(saved) != live


@pytest.mark.parametrize("omit_node_history", [False, True])
def test_workspace_review_keeps_closed_script_and_pending_fit(
    tmp_path, manager_context, monkeypatch, omit_node_history
):
    from erlab._provenance import Follow, Recipe
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    path = tmp_path / "closed-script.itws"
    data = xr.DataArray(np.arange(5.0), dims="x", coords={"x": np.arange(5.0)})
    code = "derived = data + 13"
    with manager_context() as manager:
        manager.add_imagetool(
            ImageTool(data + 13, _in_manager=True),
            provenance_spec=_script_source(code),
            replay_source_data=data,
            show=False,
        )
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] + 1)
        graph = manager._operations.graph
        source = manager._node_for_target(0)
        result = manager._node_for_target(1)
        script_id = graph.current_revision(source.uid)
        result_id = graph.current_revision(result.uid)
        graph.set_recipe(
            result.uid, Recipe.bind(_model_fit_operation(), Follow(source.uid))
        )
        manager.remove_imagetool(0)
        manager.get_imagetool(1).hide()
        live = current_workspace_code_trust_manifest(manager)
        assert any(
            entry.location.startswith(f"revisions/{script_id}/provenance/")
            and entry.code == code
            for entry in live.entries
        )
        assert any(
            entry.location.startswith("operation-graph/")
            and entry.feature == "erlab.provenance.model-fit-parameter-expression"
            for entry in live.entries
        )
        manager._workspace_controller.saving._save_workspace_document(path)

    saved = _current_workspace_manifest(path)
    revisions = {
        record["revision_id"]: record for record in saved["provenance_revisions"]
    }
    # The recorded addition has no executable content. Its closed source
    # still owns the signed script, even with a different fit pending.
    assert "provenance_spec" not in revisions[result_id]
    assert revisions[script_id]["provenance_spec"] is not None
    assert workspace_code_trust_manifest(saved) == live
    if omit_node_history:
        # Review also works when only the graph refers to the closed source.
        with _edit_current_workspace_payload_attrs(path, "1") as attrs:
            attrs.pop(_persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR, None)
            attrs.pop(_persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR, None)
        assert workspace_code_trust_manifest(_current_workspace_manifest(path)) == live

    def unexpected_read(*_args):
        pytest.fail("Code review read a workspace checkpoint")

    monkeypatch.setattr(
        "erlab.interactive.imagetool.manager._workspace._revisions._read_revision_checkpoint",
        unexpected_read,
    )
    with manager_context() as manager:
        assert _load_workspace(manager, path)
        assert current_workspace_code_trust_manifest(manager) == live
        assert manager._node_for_target(1).imagetool is None
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)

        # Import remaps the closed revision. Its new location needs approval.
        controller = manager._workspace_controller
        controller._set_workspace_code_trust(untrusted_document_trust(live))
        assert _load_workspace(manager, path, replace=False)
        combined = current_workspace_code_trust_manifest(manager)
        scripts = tuple(entry for entry in combined.entries if entry.code == code)
        assert len({entry.location for entry in scripts}) == 2
        assert all(
            controller.issue_code_execution_capability((entry,)) is None
            for entry in scripts
        )
        reviewed = []

        def confirm(_parent, manifest, **_kwargs):
            reviewed.append(manifest)
            return True

        monkeypatch.setattr(
            "erlab.interactive.imagetool.manager._workspace._controller.confirm_code_trust",
            confirm,
        )
        controller.review_and_approve_workspace_code_trust()
        assert reviewed == [combined]
        assert current_workspace_code_trust_manifest(manager) == combined
        assert controller.issue_code_execution_capability(scripts) is not None
        assert all(
            node.imagetool is None for node in manager._tool_graph.nodes.values()
        )


def test_workspace_trust_adapter_rejects_invalid_metadata() -> None:
    assert not workspace_trust.workspace_path_is_trusted("workspace.txt")
    assert workspace_trust._decoded_json_mapping("{") is None
    assert workspace_trust._decoded_json_mapping("[]") is None

    with pytest.raises(ValueError, match="revision has no ID"):
        workspace_code_trust_manifest({"provenance_revisions": [{}]})
    with pytest.raises(TypeError, match="attribute entry is invalid"):
        workspace_trust._entry_attrs({"payload_attrs": [["only-one-item"]]})
    with pytest.raises(TypeError, match="identifier must be a string"):
        workspace_trust._tool_code_trust_from_attrs({"tool_cls_qualname": 1})
    with pytest.raises(TypeError, match="state must be JSON text"):
        workspace_trust._tool_code_trust_from_attrs(
            {"tool_cls_qualname": "test:Tool", "tool_state": 1}
        )


def test_workspace_trust_adapter_filters_saved_attributes() -> None:
    assert workspace_trust._entry_attrs(
        {
            "payload_attrs": {
                "tool_state": "{}",
                "ignored": "not security metadata",
            }
        }
    ) == {"tool_state": "{}"}
    assert (
        workspace_trust._entry_attrs(
            {
                "payload_attrs": [
                    [
                        {"kind": "int", "value": 1},
                        {"kind": "str", "value": "ignored"},
                    ]
                ]
            }
        )
        == {}
    )


@pytest.mark.parametrize(
    "identifier",
    [
        "erlab.interactive._figurecomposer:FigureComposerTool",
        "attacker.module:ToolWindow",
    ],
)
def test_saved_tool_class_registry_rejects_file_selected_imports(
    identifier: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = xr.Dataset(attrs={"tool_cls_qualname": identifier})

    def fail_if_imported(_module_name: str):
        raise AssertionError("document text selected a module import")

    monkeypatch.setattr(_saved_tools.importlib, "import_module", fail_if_imported)

    with pytest.raises(TypeError, match="not registered"):
        ToolWindow._saved_tool_class_from_dataset(dataset)
    with pytest.raises(TypeError, match="could not be inspected"):
        workspace_code_trust_manifest(
            _workspace_manifest(
                "run_user_code()",
                workspace_id="untrusted",
                tool_identifier=identifier,
            )
        )


def test_saved_tool_class_registry_accepts_canonical_figure_id() -> None:
    dataset = xr.Dataset(
        attrs={"tool_cls_qualname": _saved_tools.FIGURE_COMPOSER_TOOL_ID}
    )

    assert ToolWindow._saved_tool_class_from_dataset(dataset) is FigureComposerTool


def test_saved_tool_builtin_loader_resolves_nested_attributes() -> None:
    assert _saved_tools._load_builtin_tool("json", "JSONDecoder") is json.JSONDecoder


def test_saved_tool_class_registry_discovers_installed_extensions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    module_name = "installed_erlab_tool_extension"
    identifier = f"{module_name}:InstalledTool"
    (tmp_path / f"{module_name}.py").write_text(
        "from erlab.interactive.utils import ToolWindow\n"
        "class InstalledTool(ToolWindow):\n    pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    entry_point = importlib.metadata.EntryPoint(
        name="installed-tool",
        value=identifier,
        group="erlab.interactive.tool_windows",
    )
    monkeypatch.setattr(
        _saved_tools.importlib.metadata,
        "entry_points",
        lambda *, group: [entry_point],
    )
    monkeypatch.setattr(_saved_tools, "_ENTRY_POINTS_DISCOVERED", False)

    dataset = xr.Dataset(attrs={"tool_cls_qualname": identifier})
    restored_class = ToolWindow._saved_tool_class_from_dataset(dataset)

    assert restored_class.__module__ == module_name
    assert restored_class.__qualname__ == "InstalledTool"


def test_saved_tool_entry_point_does_not_replace_builtin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[None] = []
    entry_point = SimpleNamespace(
        module="erlab.interactive._figurecomposer._tool",
        attr="FigureComposerTool",
        load=lambda: loaded.append(None),
    )
    monkeypatch.setattr(
        _saved_tools.importlib.metadata,
        "entry_points",
        lambda *, group: [entry_point],
    )
    monkeypatch.setattr(_saved_tools, "_ENTRY_POINTS_DISCOVERED", False)

    assert (
        _saved_tools.resolve_saved_tool_class(_saved_tools.FIGURE_COMPOSER_TOOL_ID)
        is FigureComposerTool
    )
    assert loaded == []


def test_saved_tool_registry_ignores_module_only_entry_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _saved_tools.importlib.metadata,
        "entry_points",
        lambda *, group: [SimpleNamespace(attr=None)],
    )
    monkeypatch.setattr(_saved_tools, "_ENTRY_POINTS_DISCOVERED", False)

    _saved_tools._discover_saved_tool_entry_points()


def test_saved_tool_loader_must_return_a_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identifier = "test.saved_tools:NotAClass"
    monkeypatch.setattr(
        _saved_tools,
        "_SAVED_TOOL_CLASSES",
        dict(_saved_tools._SAVED_TOOL_CLASSES),
    )
    monkeypatch.setattr(
        _saved_tools,
        "_SAVED_TOOL_LOADERS",
        dict(_saved_tools._SAVED_TOOL_LOADERS),
    )
    monkeypatch.setattr(_saved_tools, "_ENTRY_POINTS_DISCOVERED", True)
    _saved_tools._register_saved_tool_loader(identifier, object)

    with pytest.raises(TypeError, match="is not a class"):
        _saved_tools.resolve_saved_tool_class(identifier)


def test_saved_tool_entry_point_must_load_its_declared_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identifier = "installed_erlab_tool_extension:DeclaredTool"
    entry_point = SimpleNamespace(
        module="installed_erlab_tool_extension",
        attr="DeclaredTool",
        load=lambda: FigureComposerTool,
    )
    monkeypatch.setattr(_saved_tools, "_SAVED_TOOL_CLASSES", {})
    monkeypatch.setattr(
        _saved_tools,
        "_SAVED_TOOL_LOADERS",
        dict(_saved_tools._SAVED_TOOL_LOADERS),
    )
    monkeypatch.setattr(
        _saved_tools.importlib.metadata,
        "entry_points",
        lambda *, group: [entry_point],
    )
    monkeypatch.setattr(_saved_tools, "_ENTRY_POINTS_DISCOVERED", False)

    with pytest.raises(TypeError, match=r"loaded .*FigureComposerTool"):
        _saved_tools.resolve_saved_tool_class(identifier)


def test_workspace_uses_the_registered_tool_trust_hook() -> None:
    class FutureState(pydantic.BaseModel):
        code: str

    class FutureTool(ToolWindow):
        StateModel = FutureState
        _CODE_TRUST_DOMAIN = "test.future-tool"
        _CODE_TRUST_POLICY_VERSION = 7

        @classmethod
        def _code_trust_entries_from_status(cls, status: FutureState):
            return (
                create_entry(
                    "test.future-code",
                    "tool/code",
                    status.code,
                ),
            )

    manifest = workspace_code_trust_manifest(
        _workspace_manifest_from_attrs(
            {
                "tool_cls_qualname": FutureTool._qual_name(),
                "tool_state": FutureState(code="run_user_code()").model_dump_json(),
            },
            kind="tool",
            path="tools/0",
        )
    )

    assert [entry.feature for entry in manifest.entries] == ["test.future-code"]
    assert manifest.entries[0].location == "tools/0/tool/code"
    assert manifest.entries[0].context == {}


def test_workspace_manifest_includes_serialized_fit_callables(qtbot) -> None:
    from erlab.interactive._fit1d import Fit1DTool

    data = xr.DataArray(np.arange(3.0), dims="x", name="data")
    from tests.interactive.imagetool.manager.provenance._headless import custom_line

    model = lmfit.Model(custom_line)
    params = model.make_params()
    params["intercept"].expr = "2 * slope"
    tool = Fit1DTool(data, model=model, params=params)
    qtbot.addWidget(tool)
    assert tool._run_fit()
    qtbot.wait_until(lambda: not tool._fit_running())
    saved = tool.to_dataset()
    manifest = workspace_code_trust_manifest(
        _workspace_manifest_from_attrs(saved.attrs, kind="tool", path="tools/0")
    )

    features = [entry.feature for entry in manifest.entries]
    assert features[0] == "erlab.fit.serialized-model"
    assert "erlab.fit.parameter-expression" in features
    assert features[-1] == "erlab.fit.serialized-result"


@pytest.mark.parametrize("dimensions", [1, 2])
@pytest.mark.parametrize("saved_kind", ["current", "released", "released-expression"])
@pytest.mark.parametrize("visible", [False, True])
def test_saved_builtin_fit_state_normalizes_authorized_model(
    qtbot, tmp_path, monkeypatch, manager_context, dimensions, saved_kind, visible
) -> None:
    import xarray_lmfit

    from erlab.analysis.fit.models import PolynomialModel
    from erlab.interactive._fit1d import Fit1DTool
    from erlab.interactive._fit2d import Fit2DTool

    model = PolynomialModel(degree=1)
    model.set_param_hint("c1", value=1.25, min=0.2, max=3.0)
    released = saved_kind != "current"
    expression = saved_kind == "released-expression"
    if expression:
        model.set_param_hint("c0", expr="2 * c1")
    angles = np.linspace(-1.0, 1.0, 11)
    data = xr.DataArray(
        1.25 * angles + (2.5 if expression else 0.2),
        dims="alpha",
        coords={"alpha": angles},
    )
    tool_type = Fit1DTool
    if dimensions == 2:
        data = xr.concat([data, data + 1], dim="slice").assign_coords(slice=[0, 1])
        tool_type = Fit2DTool
    workspace = tmp_path / "builtin-fit.itws"
    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    with manager_context() as manager:
        manager.add_imagetool(ImageTool(data, _in_manager=True), show=False)
        tool = tool_type(data, model=model)
        qtbot.addWidget(tool)
        job = tool._fit_job()
        fitted = tool._fit_data().xlm.modelfit(
            "alpha", model=tool._model, params=tool._params, guess=False
        )
        tool._set_fit_ds(tool._fit_result_for_job(fitted, job), 0.0)
        expected_curve = tool._last_result_ds.modelfit_best_fit.copy(deep=True)
        if released:
            reference = tool.tool_status.model_state[0]
            legacy = (reference, model.dumps())
            tool._serialized_model_state = legacy
            buffer = io.BytesIO()
            xarray_lmfit.save_fit(
                tool._fit_result_dataset_for_persistence(),
                buffer,
                engine="h5netcdf",
                invalid_netcdf=True,
            )
            tool._serialized_fit_result_blob = np.frombuffer(
                buffer.getvalue(), dtype=np.uint8
            ).copy()
        uid = add_source_childtool(manager, tool, 0, show=visible)
        assert bool(current_workspace_code_trust_manifest(manager).entries) is released
        manager._workspace_controller.saving._save_workspace_document(workspace)

    with manager_context() as manager:
        assert _load_workspace(manager, workspace)
        assert document_trust_is_trusted(manager._workspace_state.code_trust)
        assert manager.code_trust_banner.isHidden()
        node = manager._child_node(uid)
        assert node.materialize_pending_workspace_payload()
        restored = node.tool_window
        assert isinstance(restored, tool_type)
        restored._flush_restore_work()
        assert restored._code_trust_banner.isHidden()
        assert restored._pending_fit_status is None
        assert restored._pending_persisted_fit_is_current is None
        assert restored._current_fit_execution_allowed()
        xr.testing.assert_identical(
            restored._last_result_ds.modelfit_best_fit, expected_curve
        )
        assert restored._model.param_hints["c1"] == model.param_hints["c1"]
        assert restored._params["c1"].min == 0.2
        assert restored._params["c1"].max == 3.0
        if released:
            assert restored.tool_status.model_state != legacy
        manager._workspace_controller.saving._save_workspace_document(workspace)
        assert document_trust_is_trusted(manager._workspace_state.code_trust)
        entries = current_workspace_code_trust_manifest(manager).entries
        assert bool(entries) is expression
    if not expression:
        reset_saved_code_trust(domain="erlab.workspace")

    with manager_context() as manager:
        assert _load_workspace(manager, workspace)
        assert document_trust_is_trusted(manager._workspace_state.code_trust)
        assert manager.code_trust_banner.isHidden()
        entries = current_workspace_code_trust_manifest(manager).entries
        assert bool(entries) is expression
        node = manager._child_node(uid)
        assert node.materialize_pending_workspace_payload()
        restored = node.tool_window
        restored._flush_restore_work()
        assert restored._code_trust_banner.isHidden()
        assert restored._current_fit_execution_allowed()
        xr.testing.assert_identical(
            restored._last_result_ds.modelfit_best_fit, expected_curve
        )
    if expression:
        reset_saved_code_trust(domain="erlab.workspace")
        with manager_context() as manager:
            assert _load_workspace(manager, workspace)
            assert not document_trust_is_trusted(manager._workspace_state.code_trust)
            assert manager.code_trust_banner.isVisible()


def _released_fit_provenance_data(saved_kind):
    import base64

    import xarray_lmfit

    from erlab._provenance._operations import CorrectWithEdgeOperation
    from erlab.analysis import gold
    from erlab.analysis.fit.models import PolynomialModel

    alpha = np.linspace(-1.0, 1.0, 9)
    energy = np.linspace(-0.5, 0.5, 21)
    model = (
        lmfit.Model(_linear_edge) if saved_kind == "callable" else PolynomialModel(1)
    )
    if saved_kind == "expression":
        model.set_param_hint("c0", expr="2 * c1")
    edge = xr.DataArray(
        0.03 * alpha + (0.06 if saved_kind == "expression" else 0.01),
        dims="alpha",
        coords={"alpha": alpha},
    )
    fitted = edge.xlm.modelfit("alpha", model=model)
    buffer = io.BytesIO()
    xarray_lmfit.save_fit(fitted, buffer, engine="h5netcdf", invalid_netcdf=True)
    released_blob = base64.b64encode(buffer.getvalue()).decode("ascii")
    operation = CorrectWithEdgeOperation(edge_fit=fitted, shift_coords=False)
    data = xr.DataArray(
        np.exp(-((energy[None, :] - 0.03 * alpha[:, None]) ** 2) / 0.03),
        dims=("alpha", "eV"),
        coords={"alpha": alpha, "eV": energy},
    )
    expected = gold.correct_with_edge(data, fitted, shift_coords=False)
    return operation, released_blob, data, expected


def _restore_released_fit_provenance(workspace, current_blob, released_blob):
    import h5py

    from erlab.interactive.imagetool.manager._workspace._store import WorkspaceStore

    # v3.27.3 stored the unchanged xarray-lmfit result bytes in provenance.
    replacements = 0
    with h5py.File(workspace, "r+") as stored:

        def restore_released_blob(_name, item) -> None:
            nonlocal replacements
            for key, value in tuple(item.attrs.items()):
                if isinstance(value, str) and current_blob in value:
                    replacements += value.count(current_blob)
                    item.attrs[key] = value.replace(current_blob, released_blob)

        restore_released_blob("", stored)
        stored.visititems(restore_released_blob)
    assert replacements > 0
    with WorkspaceStore(workspace) as store:
        manifest = json.dumps(store.current_generation().manifest)
        assert current_blob in manifest
        released_manifest = json.loads(manifest.replace(current_blob, released_blob))
        assert released_blob not in json.dumps(
            released_manifest.get("provenance_revisions", [])
        )
        store.publish(released_manifest)
    return released_manifest


def _save_released_fit_provenance_workspace(manager_context, workspace, saved_kind):
    from erlab._provenance._code import _FIT_DATASET_MARKER

    operation, released_blob, data, expected = _released_fit_provenance_data(saved_kind)
    with manager_context() as manager:
        manager.add_imagetool(
            ImageTool(expected, _in_manager=True),
            provenance_spec=full_data(operation),
            replay_source_data=data,
            show=False,
        )
        manager._workspace_controller.saving._save_workspace_document(workspace)
    released_manifest = _restore_released_fit_provenance(
        workspace, operation.edge_fit[_FIT_DATASET_MARKER], released_blob
    )
    return released_manifest, data, expected


@pytest.mark.parametrize("imported", [False, True])
@pytest.mark.parametrize("saved_kind", ["builtin", "expression", "callable"])
@pytest.mark.parametrize("initially_signed", [False, True])
def test_released_fit_provenance_normalizes_only_after_approval(
    tmp_path, monkeypatch, manager_context, saved_kind, imported, initially_signed
) -> None:
    from erlab._provenance._trust import provenance_operation_code_trust_entries
    from erlab.interactive.imagetool.manager._workspace._store import WorkspaceStore

    workspace = tmp_path / "released-fit-provenance.itws"
    normalized_workspace = tmp_path / "normalized-fit-provenance.itws"
    saveas_workspace = tmp_path / "saved-as-fit-provenance.itws"
    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    released_manifest, data, expected = _save_released_fit_provenance_workspace(
        manager_context, workspace, saved_kind
    )
    reset_saved_code_trust(domain="erlab.workspace")
    if initially_signed:
        saved_trust, stored = save_document_trust(
            new_document_trust(),
            workspace_code_trust_manifest(released_manifest),
        )
        assert stored
        assert _trust_uses_saved_signature(saved_trust)

    approved = initially_signed
    loads: list[str] = []
    original_loads = fit_serialization.loads_result

    def tracked_loads(serialized):
        assert approved, "Saved fit results must not decode before approval"
        loads.append(serialized)
        return original_loads(serialized)

    monkeypatch.setattr(fit_serialization, "loads_result", tracked_loads)
    monkeypatch.setattr(
        "erlab.interactive.imagetool.manager._workspace._controller.confirm_code_trust",
        lambda *_args, **_kwargs: True,
    )
    target = int(imported)
    with manager_context() as manager:
        if imported:
            manager.add_imagetool(ImageTool(data, _in_manager=True), show=False)
        assert _load_workspace(manager, workspace, replace=not imported)
        assert document_trust_is_trusted(manager._workspace_state.code_trust) is (
            initially_signed
        )
        manager.get_imagetool(target)
        node = manager._node_for_target(target)
        node.revision_id_for_role("source")
        saved_operation = next(
            op for op in node.provenance_spec.operations if op.op == "correct_with_edge"
        )
        if not initially_signed:
            with pytest.raises(PermissionError, match="not authorized"):
                saved_operation.apply(data)
            assert loads == []
        entries = current_workspace_code_trust_manifest(manager).entries
        if not initially_signed:
            assert any(entry.location.startswith("revisions/") for entry in entries)

        approved = True
        if not initially_signed:
            manager._workspace_controller.review_and_approve_workspace_code_trust()
        assert document_trust_is_trusted(manager._workspace_state.code_trust)
        for destination in (
            normalized_workspace,
            normalized_workspace,
            saveas_workspace,
        ):
            manager._workspace_controller.saving._save_workspace_document(destination)
            assert document_trust_is_trusted(manager._workspace_state.code_trust)
            with WorkspaceStore(destination) as store:
                saved_manifest = workspace_code_trust_manifest(
                    store.current_generation().manifest
                )
            assert bool(saved_manifest.entries) is (saved_kind != "builtin")
            saved_trust = load_document_trust(saved_manifest)
            assert document_trust_is_trusted(saved_trust)
            if saved_kind != "builtin":
                assert _trust_uses_saved_signature(saved_trust)
            if saved_kind == "expression":
                assert all(
                    "serialized-callable" not in entry.code
                    for entry in saved_manifest.entries
                )
                assert any("2 * c1" in entry.code for entry in saved_manifest.entries)
        saved_operation = next(
            op for op in node.provenance_spec.operations if op.op == "correct_with_edge"
        )
        entries = provenance_operation_code_trust_entries(
            saved_operation, location_prefix="operation"
        )
        capability = manager._workspace_controller.issue_code_execution_capability(
            entries
        )
        xr.testing.assert_identical(
            saved_operation.apply(data, authorization=capability), expected
        )
        assert bool(loads) is (saved_kind == "builtin")
        assert _load_workspace(manager, saveas_workspace, replace=False)
        assert document_trust_is_trusted(manager._workspace_state.code_trust)

    reset_saved_code_trust(domain="erlab.workspace")
    approved = False
    loads.clear()
    with manager_context() as manager:
        assert _load_workspace(manager, saveas_workspace)
        assert document_trust_is_trusted(manager._workspace_state.code_trust) is (
            saved_kind == "builtin"
        )
        entries = current_workspace_code_trust_manifest(manager).entries
        assert bool(entries) is (saved_kind != "builtin")
        manager.get_imagetool(target)
        xr.testing.assert_identical(
            manager._node_for_target(target).current_source_data(), expected
        )
        assert document_trust_is_trusted(manager._workspace_state.code_trust) is (
            saved_kind == "builtin"
        )
        assert bool(current_workspace_code_trust_manifest(manager).entries) is (
            saved_kind != "builtin"
        )
        assert loads == []


@pytest.mark.parametrize("normalized_first", [False, True])
def test_fit_provenance_approval_preserves_saved_revision_history(
    tmp_path, monkeypatch, manager_context, normalized_first
) -> None:
    from erlab._provenance._trust import provenance_operation_code_trust_entries
    from erlab.interactive.imagetool.manager._workspace._revisions import (
        revision_manifest_entry,
    )
    from erlab.interactive.imagetool.manager._workspace._store import WorkspaceStore

    released_workspace = tmp_path / "released-fit.itws"
    before_approval = tmp_path / "before-approval.itws"
    after_approval = tmp_path / "after-approval.itws"
    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    _manifest, data, expected = _save_released_fit_provenance_workspace(
        manager_context, released_workspace, "builtin"
    )
    reset_saved_code_trust(domain="erlab.workspace")
    monkeypatch.setattr(
        "erlab.interactive.imagetool.manager._workspace._controller.confirm_code_trust",
        lambda *_args, **_kwargs: True,
    )

    with manager_context() as manager:
        assert _load_workspace(manager, released_workspace)
        manager.get_imagetool(0)
        node = manager._node_for_target(0)
        original_revision_id = node.revision_id_for_role("source")
        revisions = manager._provenance_revisions
        original_data = revisions.resolve_data(original_revision_id)
        manager._workspace_controller.saving._save_workspace_document(before_approval)
        with WorkspaceStore(before_approval) as store:
            original_manifest = store.current_generation().manifest
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        assert workspace_code_trust_manifest(original_manifest).entries

        manager._workspace_controller.review_and_approve_workspace_code_trust()
        normalized_revision_id = node.current_revision_id
        assert normalized_revision_id is not None
        assert normalized_revision_id != original_revision_id
        assert (
            revisions.bind(
                normalized_revision_id, node.provenance_for_role("source")
            ).revision_id
            == normalized_revision_id
        )
        assert original_revision_id not in revisions
        xr.testing.assert_identical(
            revisions.resolve_data(normalized_revision_id), original_data
        )
        manager._workspace_controller.saving._save_workspace_document(after_approval)
        with WorkspaceStore(after_approval) as store:
            normalized_manifest = store.current_generation().manifest
        assert not workspace_code_trust_manifest(normalized_manifest).entries
        normalized_records = {
            entry["revision_id"]: entry
            for entry in normalized_manifest["provenance_revisions"]
        }
        assert original_revision_id not in normalized_records
        assert normalized_revision_id in normalized_records
        with WorkspaceStore(before_approval) as store:
            assert store.current_generation().manifest == original_manifest

    first, second = (
        (after_approval, before_approval)
        if normalized_first
        else (before_approval, after_approval)
    )
    with manager_context() as manager:
        assert _load_workspace(manager, first)
        assert _load_workspace(manager, second, replace=False)
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        entries = current_workspace_code_trust_manifest(manager).entries
        assert any("serialized-callable" in entry.code for entry in entries)
        # The signed input keeps its exact owner and payload. An approved
        # fit can become a graph operation, with a different display label.
        revisions = manager._provenance_revisions
        for entry in original_manifest["provenance_revisions"]:
            retained = revisions.get(entry["revision_id"])
            assert retained is not None
            assert revision_manifest_entry(retained) == entry
        approved = revisions.get(normalized_revision_id)
        saved = normalized_records[normalized_revision_id]
        assert approved.checkpoint_object_id == saved["checkpoint_object_id"]
        assert (
            approved.provenance_spec.operations[-1].model_dump(mode="json")
            == saved["provenance_spec"]["steps"][-1]["operation"]
        )
        assert not provenance_operation_code_trust_entries(
            approved.provenance_spec.operations[-1], location_prefix="operation"
        )
        for target in (0, 1):
            manager.get_imagetool(target)
            node = manager._node_for_target(target)
            xr.testing.assert_identical(node.current_source_data(), expected)
        raw_node = manager._node_for_target(int(normalized_first))
        raw_operation = next(
            operation
            for operation in raw_node.provenance_spec.operations
            if operation.op == "correct_with_edge"
        )
        raw_entries = provenance_operation_code_trust_entries(
            raw_operation, location_prefix="operation"
        )
        assert raw_entries
        assert (
            manager._workspace_controller.issue_code_execution_capability(raw_entries)
            is None
        )
        with pytest.raises(PermissionError, match="not authorized"):
            raw_operation.apply(data)
        for revision_id in (original_revision_id, normalized_revision_id):
            xr.testing.assert_identical(
                manager._provenance_revisions.resolve_data(revision_id), original_data
            )


def test_legacy_selection_does_not_relocate_stored_python(tmp_path, manager_context):
    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    original = tmp_path / "script.itws"
    saved = tmp_path / "saved.itws"
    with manager_context() as manager:
        manager.add_imagetool(
            ImageTool(data * 2, _in_manager=True),
            provenance_spec=script(
                start_label="Double",
                seed_code="derived = data * 2",
                active_name="derived",
            ),
            show=False,
        )
        cut = {"x": slice(1, None)}
        child = manager.add_imagetool_child(
            ImageTool((data * 2).isel(cut), _in_manager=True),
            0,
            source_spec=selection(IselOperation(kwargs=cut)),
            show=False,
        )
        controller = manager._workspace_controller
        manifest = current_workspace_code_trust_manifest(manager)
        assert manifest.has_executable_code
        controller.saving._save_workspace_document(original)
        for path in (original, saved):
            assert controller.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            restored = current_workspace_code_trust_manifest(manager)
            assert restored.canonical_bytes() == manifest.canonical_bytes()
            assert not manager._operations.graph.has_recipe(child)
            if path == original:
                controller.saving._save_workspace_document(saved)


@pytest.mark.parametrize("retain_snapshot", [False, True])
def test_untrusted_checkpoint_revert_releases_old_workspace_after_save_as(
    qtbot, tmp_path, monkeypatch, manager_context, retain_snapshot
) -> None:
    from erlab._provenance._revisions import _ProvenanceRevisionStore
    from erlab.interactive.imagetool.manager._workspace import (
        _revisions as workspace_revisions,
    )
    from erlab.interactive.imagetool.manager._workspace import (
        _storage as workspace_storage,
    )
    from erlab.interactive.imagetool.manager._workspace._store import WorkspaceStore

    original_workspace = tmp_path / "before-revert.itws"
    destination = tmp_path / "after-revert.itws"
    snapshot_destination = tmp_path / "before-revert-snapshot.itws"
    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    cropped = data.isel(x=slice(1, None))
    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    with manager_context() as manager:
        index = manager.add_imagetool(ImageTool(data, _in_manager=True), show=False)
        node = manager._node_for_target(index)
        captured = manager._lineage_controller._script_input_for_node(
            node, name="data", data_role="source", detached_input_uid=node.uid
        )
        original_revision_id = captured.revision_id
        external_index = manager.add_imagetool(
            ImageTool(data + 1, _in_manager=True),
            provenance_spec=script(
                ScriptCodeOperation(label="Offset", code="derived = data + 1"),
                start_label="Calculation",
                active_name="derived",
                primary_input="data",
                script_inputs=(captured,),
            ),
            show=False,
        )
        external_revision_id = manager._node_for_target(
            external_index
        ).revision_id_for_role("source")
        # Construct the pre-graph workspace with the original script below.
        node.slicer_area._install_data(cropped, source_replaced=True)
        node.set_detached_provenance(
            script(
                IselOperation(kwargs={"x": slice(1, None)}),
                start_label="Crop",
                active_name="data",
                primary_input="data",
                script_inputs=(captured,),
            ),
            replay_source_data=None,
        )
        later_revision_id = node.revision_id_for_role("source")
        _save_legacy_generation(manager, original_workspace)

    reset_saved_code_trust(domain="erlab.workspace")
    with manager_context() as manager:
        controller = manager._workspace_controller
        assert controller.loading._load_workspace_file(
            original_workspace,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        node = manager._node_for_target(0)
        manager.get_imagetool(0)
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        snapshot = (
            controller.saving._workspace_generation_save_snapshot(
                manager._workspace_state.dirty_generation,
                fname=snapshot_destination,
            )
            if retain_snapshot
            else None
        )
        try:
            editor = manager._provenance_edit_controller
            monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
            monkeypatch.setattr(editor, "_show_unavailable", pytest.fail)
            monkeypatch.setattr(
                editor,
                "_show_failed",
                lambda title, exc: pytest.fail(f"{title}: {exc}"),
            )
            select_tools(manager, [0])
            manager._update_info()
            row = next(
                row
                for row in node.derivation_display_rows
                if row.on_primary_chain and row.revision_id == original_revision_id
            )
            assert editor.can_revert_row(row)[0]
            editor.revert_row(row)
            graph = manager._operations.graph
            assert graph.source_revision(node.uid) == original_revision_id
            assert graph.current_revision(node.uid) == original_revision_id
            assert node.current_revision_id == original_revision_id
            xr.testing.assert_identical(node.current_source_data(), data)
            assert not document_trust_is_trusted(manager._workspace_state.code_trust)
            monkeypatch.setattr(
                controller, "_workspace_save_dialog", lambda **_kwargs: destination
            )
            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
            assert manager.workspace_path == str(destination.resolve())
            assert not document_trust_is_trusted(manager._workspace_state.code_trust)
            assert manager._provenance_revisions.revision_ids == {
                original_revision_id,
                external_revision_id,
            }
            xr.testing.assert_identical(node.current_source_data(), data)
            with pytest.raises(BlockingIOError):
                workspace_storage._acquire_workspace_document_lock(destination)

            if snapshot is not None:
                with pytest.raises(BlockingIOError):
                    workspace_storage._acquire_workspace_document_lock(
                        original_workspace
                    )
                manifest = snapshot.generation_plan.manifest
                assert later_revision_id in {
                    entry["revision_id"] for entry in manifest["provenance_revisions"]
                }
                with WorkspaceStore(snapshot_destination, create=True) as store:
                    workspace_storage._write_workspace_generation(
                        store,
                        snapshot.generation_plan,
                        compression_mode=snapshot.compression_mode,
                    )
                restored = _ProvenanceRevisionStore()
                workspace_revisions.restore_revision_store(
                    restored, manifest, snapshot_destination
                )
                xr.testing.assert_identical(
                    restored.resolve_data(later_revision_id).compute(), cropped
                )
        finally:
            if snapshot is not None:
                snapshot.close()

        original_lock = workspace_storage._acquire_workspace_document_lock(
            original_workspace
        )
        original_lock.unlock()


@pytest.mark.parametrize("retain_snapshot", [False, True])
def test_fit_provenance_approval_releases_old_workspace_after_save_as(
    qtbot, tmp_path, monkeypatch, manager_context, retain_snapshot
) -> None:
    from erlab._provenance._revisions import _ProvenanceRevisionStore
    from erlab.interactive.imagetool.manager._workspace import (
        _revisions as workspace_revisions,
    )
    from erlab.interactive.imagetool.manager._workspace import (
        _storage as workspace_storage,
    )
    from erlab.interactive.imagetool.manager._workspace._store import WorkspaceStore

    released_workspace = tmp_path / "released-fit.itws"
    original_workspace = tmp_path / "before-approval.itws"
    destination = tmp_path / "after-approval.itws"
    snapshot_destination = tmp_path / "snapshot.itws"
    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    _manifest, _data, expected = _save_released_fit_provenance_workspace(
        manager_context, released_workspace, "builtin"
    )
    reset_saved_code_trust(domain="erlab.workspace")
    monkeypatch.setattr(
        "erlab.interactive.imagetool.manager._workspace._controller.confirm_code_trust",
        lambda *_args, **_kwargs: True,
    )

    with manager_context() as manager:
        assert _load_workspace(manager, released_workspace)
        manager.get_imagetool(0)
        node = manager._node_for_target(0)
        original_revision_id = node.revision_id_for_role("source")
        controller = manager._workspace_controller
        destinations = iter((original_workspace, destination))
        monkeypatch.setattr(
            controller,
            "_workspace_save_dialog",
            lambda *_args, **_kwargs: str(next(destinations)),
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        assert manager.workspace_path == str(original_workspace.resolve())
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        snapshot = (
            controller.saving._workspace_generation_save_snapshot(
                manager._workspace_state.dirty_generation,
                fname=snapshot_destination,
            )
            if retain_snapshot
            else None
        )
        try:
            controller.review_and_approve_workspace_code_trust()
            revisions = manager._provenance_revisions
            assert original_revision_id not in revisions
            assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
            assert manager.workspace_path == str(destination.resolve())
            xr.testing.assert_identical(node.current_source_data(), expected)
            xr.testing.assert_identical(
                revisions.resolve_data(node.current_revision_id), expected
            )
            with pytest.raises(BlockingIOError):
                workspace_storage._acquire_workspace_document_lock(destination)

            if snapshot is not None:
                with pytest.raises(BlockingIOError):
                    workspace_storage._acquire_workspace_document_lock(
                        original_workspace
                    )
                manifest = snapshot.generation_plan.manifest
                assert original_revision_id in {
                    entry["revision_id"] for entry in manifest["provenance_revisions"]
                }
                with WorkspaceStore(snapshot_destination, create=True) as store:
                    workspace_storage._write_workspace_generation(
                        store,
                        snapshot.generation_plan,
                        compression_mode=snapshot.compression_mode,
                    )
                restored = _ProvenanceRevisionStore()
                workspace_revisions.restore_revision_store(
                    restored, manifest, snapshot_destination
                )
                xr.testing.assert_identical(
                    restored.resolve_data(original_revision_id), expected
                )
        finally:
            if snapshot is not None:
                snapshot.close()

        original_lock = workspace_storage._acquire_workspace_document_lock(
            original_workspace
        )
        original_lock.unlock()


@pytest.mark.parametrize("materialize", [False, True])
def test_associated_signed_tool_fit_provenance_survives_same_file_save(
    qtbot, tmp_path, monkeypatch, manager_context, materialize
) -> None:
    from erlab._provenance._code import _FIT_DATASET_MARKER

    operation, released_blob, data, expected = _released_fit_provenance_data("builtin")
    workspace = tmp_path / "associated-fit-input.itws"
    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    with manager_context() as manager:
        manager.add_imagetool(ImageTool(data, _in_manager=True), show=False)
        tool = _TrustProbeTool(expected)
        qtbot.addWidget(tool)
        tool.set_script_inputs(
            (
                ScriptInput(
                    name="data",
                    data_role="source",
                    source_spec=full_data(operation).model_dump(mode="json"),
                ),
            ),
            primary_input="data",
        )
        uid = manager.add_childtool(tool, script_inputs={"data": 0}, show=False)
        manager._workspace_controller.saving._save_workspace_document(workspace)
    released_manifest = _restore_released_fit_provenance(
        workspace, operation.edge_fit[_FIT_DATASET_MARKER], released_blob
    )
    reset_saved_code_trust(domain="erlab.workspace")
    _saved_trust, stored = save_document_trust(
        new_document_trust(), workspace_code_trust_manifest(released_manifest)
    )
    assert stored

    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert document_trust_is_trusted(manager._workspace_state.code_trust)
        node = manager._child_node(uid)
        if materialize:
            assert node.materialize_pending_workspace_payload()
            xr.testing.assert_identical(node.tool_window.tool_data, expected)
        else:
            assert node.tool_window is None
        assert current_workspace_code_trust_manifest(manager).entries == ()
        manager._workspace_controller.saving._save_workspace_document(workspace)
        saved_manifest = workspace_code_trust_manifest(
            manager._workspace_controller._workspace_store.current_generation().manifest
        )
        assert saved_manifest.entries == ()

    reset_saved_code_trust(domain="erlab.workspace")
    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert document_trust_is_trusted(manager._workspace_state.code_trust)
        assert current_workspace_code_trust_manifest(manager).entries == ()
        node = manager._child_node(uid)
        assert node.materialize_pending_workspace_payload()
        xr.testing.assert_identical(node.tool_window.tool_data, expected)
        assert current_workspace_code_trust_manifest(manager).entries == ()


@pytest.mark.parametrize("failure", ["owner", "publication"])
def test_provenance_normalization_rolls_back_all_owners_and_revisions(
    monkeypatch, manager_context, failure
) -> None:
    from erlab._provenance._code import _FIT_DATASET_MARKER

    operation, released_blob, data, expected = _released_fit_provenance_data("builtin")
    released_operation = operation.model_copy(
        update={"edge_fit": {_FIT_DATASET_MARKER: released_blob}}
    )
    provenance = full_data(released_operation)
    with manager_context() as manager:
        nodes = []
        for index in range(2):
            manager.add_imagetool(
                ImageTool(expected, _in_manager=True),
                provenance_spec=provenance,
                replay_source_data=data,
                show=False,
            )
            node = manager._node_for_target(index)
            node.revision_id_for_role("source")
            nodes.append(node)
        revisions = manager._provenance_revisions
        previous_records = {
            revision_id: revisions.get(revision_id)
            for revision_id in revisions.revision_ids
        }
        previous_data = {
            revision_id: revisions.resolve_data(revision_id).copy(deep=True)
            for revision_id, record in previous_records.items()
            if record.checkpoint is not None
        }
        previous_specs = [node.provenance_spec for node in nodes]
        previous_bindings = [
            (node.current_revision_id, node._revision_ids_by_role.copy())
            for node in nodes
        ]
        controller = manager._workspace_controller
        signed_trust, stored = save_document_trust(
            new_document_trust(), current_workspace_code_trust_manifest(manager)
        )
        assert stored
        assert _trust_uses_saved_signature(signed_trust)
        controller._set_workspace_code_trust(signed_trust)
        previous_trust = manager._workspace_state.code_trust

        def fail_after_remap(*_args, **_kwargs):
            assert nodes[0].provenance_spec != previous_specs[0]
            assert nodes[0].current_revision_id != previous_bindings[0][0]
            assert revisions.revision_ids - previous_records.keys()
            assert all(
                revisions.get(revision_id) == record
                for revision_id, record in previous_records.items()
            )
            raise RuntimeError("Normalization commit failed")

        with monkeypatch.context() as patch:
            if failure == "owner":
                patch.setattr(nodes[1], "remap_provenance_owners", fail_after_remap)
            else:
                patch.setattr(controller, "_commit_provenance_change", fail_after_remap)
            with pytest.raises(RuntimeError, match="Normalization commit failed"):
                controller._prepare_workspace_provenance()

        assert [node.provenance_spec for node in nodes] == previous_specs
        assert [
            (node.current_revision_id, node._revision_ids_by_role) for node in nodes
        ] == previous_bindings
        assert manager._workspace_state.code_trust == previous_trust
        assert revisions.revision_ids == previous_records.keys()
        for revision_id, record in previous_records.items():
            restored = revisions.get(revision_id)
            assert restored == record
            assert restored.checkpoint is record.checkpoint
        for revision_id, checkpoint_data in previous_data.items():
            xr.testing.assert_identical(
                revisions.resolve_data(revision_id), checkpoint_data
            )


def test_trusting_legacy_pending_fit_payload_completes_manifest_before_save(
    qtbot,
    monkeypatch,
    tmp_path,
    exp_decay_model,
    manager_context,
) -> None:
    workspace_path = tmp_path / "legacy-fit-payload.itws"
    t = np.linspace(0.0, 4.0, 25)
    y = np.arange(3)
    data = xr.DataArray(
        np.stack([(1.0 + 0.5 * index) * np.exp(-t / 2.0) for index in y]),
        dims=("y", "t"),
        coords={"y": y, "t": t},
        name="decay2d",
    )

    with manager_context() as manager:
        manager.add_imagetool(ImageTool(data), show=False)
        fit_uid, fit_tool = make_fit2d_child(manager, 0, exp_decay_model)
        fit_tool.timeout_spin.setValue(30.0)
        fit_tool.nfev_spin.setValue(0)
        fit_tool.y_index_spin.setValue(fit_tool.y_min_spin.value())
        fit_tool._run_fit_2d("up")
        qtbot.wait_until(
            lambda: all(result is not None for result in fit_tool._result_ds_full),
            timeout=10000,
        )
        qtbot.wait_until(
            lambda: (
                not fit_tool._fit_running()
                and fit_tool._fit_2d_total == 0
                and not fit_tool._fit_2d_indices
            ),
            timeout=10000,
        )
        fit_tool.hide()
        tree = manager._workspace_controller.saving._to_datatree()
        child = typing.cast("xr.DataTree", tree[f"0/childtools/{fit_uid}/tool"])
        child.attrs.pop(_persistence_constants.CODE_PAYLOAD_ENTRIES_ATTR)
        child.attrs[_persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR] = (
            json.dumps(full_data().model_dump(mode="json"))
        )
        manifest = _legacy_tree_manifest(manager)

        def _remove_new_revision_refs(payload) -> None:
            if isinstance(payload, dict):
                payload.pop("revision_id", None)
                for value in payload.values():
                    _remove_new_revision_refs(value)
            elif isinstance(payload, list):
                for value in payload:
                    _remove_new_revision_refs(value)

        for payload_node in tree.subtree:
            for attr in (
                _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR,
                _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR,
                _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR,
                _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR,
            ):
                if attr in payload_node.attrs:
                    payload = json.loads(payload_node.attrs[attr])
                    _remove_new_revision_refs(payload)
                    payload_node.attrs[attr] = json.dumps(payload)
        tree.attrs["imagetool_workspace_schema_version"] = 4
        tree.attrs[_persistence_constants.WORKSPACE_MANIFEST_ATTR] = json.dumps(
            manifest
        )
        tree.to_netcdf(workspace_path, engine="h5netcdf", invalid_netcdf=True)
        tree.close()

    reset_saved_code_trust(domain="erlab.workspace")
    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    reviewed_manifests = []
    monkeypatch.setattr(
        "erlab.interactive.imagetool.manager._workspace._controller.confirm_code_trust",
        lambda _parent, manifest, **_kwargs: (
            reviewed_manifests.append(manifest) or True
        ),
    )

    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        node = manager._child_node(fit_uid)
        assert node.pending_workspace_tool_payload is not None
        assert node.tool_window is None
        assert "erlab.fit.serialized-result" not in {
            entry.feature
            for entry in current_workspace_code_trust_manifest(manager).entries
        }

        manager._workspace_controller.review_and_approve_workspace_code_trust()

        assert len(reviewed_manifests) == 1
        assert "erlab.fit.serialized-result" in {
            entry.feature for entry in reviewed_manifests[0].entries
        }
        assert node.pending_workspace_tool_payload is not None
        assert node.tool_window is None
        assert document_trust_has_trusted_lineage(manager._workspace_state.code_trust)

        manager._workspace_controller.saving._save_workspace_document(workspace_path)

        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)

    with manager_context() as manager:
        assert _load_workspace(manager, workspace_path)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
        node = manager._child_node(fit_uid)
        assert node.pending_workspace_tool_payload is not None
        assert node.tool_window is None


@pytest.mark.parametrize("reloads", [0, 1, 2])
@pytest.mark.parametrize("hook", ["none", "live", "dataset", "saved", "invalid_saved"])
def test_pending_payload_inspection_preserves_hooks_across_utils_reload(
    monkeypatch, reloadable_interactive_utils, reloads: int, hook: str
) -> None:
    entry = create_payload_entry(
        "test.reload-payload", "payload", "payload_code()", b"saved payload"
    )
    inspected = []
    opened = []
    closed = []

    class ReloadProbe(reloadable_interactive_utils.ToolWindow):
        def __init__(self, *args, **kwargs):
            pytest.fail("pending payload inspection must not construct the tool")

        if hook in {"live", "saved", "invalid_saved"}:

            def _code_trust_payload_entries(self):
                pytest.fail("pending payload inspection must not use a live tool hook")

        if hook == "dataset":

            def _code_trust_payload_entries_from_dataset(self, ds):
                pytest.fail("pending payload inspection must use the saved inspector")

        if hook in {"saved", "invalid_saved"}:

            @classmethod
            def _code_trust_payload_entries_from_saved_dataset(cls, ds):
                inspected.append((cls, ds))
                return None if hook == "invalid_saved" else (entry,)

    for _ in range(reloads):
        importlib.reload(reloadable_interactive_utils)

    class InheritedProbe(ReloadProbe):
        pass

    def open_payload(path, group, *, chunks):
        assert (path, group, chunks) == ("legacy.itws", "tools/0", {})
        dataset = xr.Dataset()
        dataset.set_close(lambda: closed.append(dataset))
        opened.append(dataset)
        return dataset

    monkeypatch.setattr(
        workspace_trust.workspace_arrays, "open_workspace_dataset", open_payload
    )
    for tool_cls in (ReloadProbe, InheritedProbe):
        inspected.clear()
        opened.clear()
        closed.clear()
        updated_attrs = []
        attrs = {"tool_cls_qualname": "test:ReloadProbe"}
        node = SimpleNamespace(
            pending_workspace_tool_payload=("legacy.itws", "tools/0"),
            pending_workspace_payload_attrs=attrs,
            update_pending_workspace_payload_attrs=updated_attrs.append,
        )
        manager = SimpleNamespace(_tool_graph=SimpleNamespace(nodes={"0": node}))
        monkeypatch.setattr(
            workspace_trust,
            "resolve_saved_tool_class",
            lambda _identifier, cls=tool_cls: cls,
        )

        if hook in {"live", "dataset", "invalid_saved"}:
            error = (
                "did not return entries"
                if hook == "invalid_saved"
                else "opaque payload cannot be inspected"
            )
            with pytest.raises(TypeError, match=error):
                workspace_trust.inspect_pending_workspace_code_payloads(manager)
        else:
            workspace_trust.inspect_pending_workspace_code_payloads(manager)

        if hook in {"saved", "invalid_saved"}:
            assert len(opened) == len(closed) == len(inspected) == 1
            assert closed[0] is opened[0]
            assert inspected[0][0] is tool_cls
            assert inspected[0][1] is opened[0]
        else:
            assert opened == closed == inspected == []
        if hook == "saved":
            expected_attrs = dict(attrs)
            store_code_payload_entries(expected_attrs, (entry,))
            assert updated_attrs == [expected_attrs]
        else:
            assert updated_attrs == []
        assert _persistence_constants.CODE_PAYLOAD_ENTRIES_ATTR not in attrs


def test_legacy_pending_opaque_payload_without_saved_inspector_fails_closed(
    monkeypatch,
) -> None:
    class OpaquePayloadTool(_TrustProbeTool):
        def _code_trust_payload_entries(self):
            return ()

    updated_attrs = []
    node = SimpleNamespace(
        pending_workspace_tool_payload=("legacy.itws", "tools/0"),
        pending_workspace_payload_attrs={"tool_cls_qualname": "test:OpaquePayloadTool"},
        update_pending_workspace_payload_attrs=updated_attrs.append,
    )
    manager = SimpleNamespace(_tool_graph=SimpleNamespace(nodes={"0": node}))
    monkeypatch.setattr(
        workspace_trust,
        "resolve_saved_tool_class",
        lambda _identifier: OpaquePayloadTool,
    )
    monkeypatch.setattr(
        workspace_trust.workspace_arrays,
        "open_workspace_dataset",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("payload must not be opened")
        ),
    )

    with pytest.raises(TypeError, match="opaque payload cannot be inspected"):
        workspace_trust.inspect_pending_workspace_code_payloads(manager)

    assert updated_attrs == []


def test_pending_payload_with_saved_code_entries_is_not_reinspected(
    monkeypatch,
) -> None:
    attrs = {"tool_cls_qualname": "test:SavedPayloadTool"}
    store_code_payload_entries(
        attrs,
        (
            create_payload_entry(
                "test.saved-payload", "payload", "saved_code()", b"payload"
            ),
        ),
    )
    node = SimpleNamespace(
        pending_workspace_tool_payload=("workspace.itws", "tools/0"),
        pending_workspace_payload_attrs=attrs,
    )
    manager = SimpleNamespace(_tool_graph=SimpleNamespace(nodes={"0": node}))
    monkeypatch.setattr(
        workspace_trust,
        "resolve_saved_tool_class",
        lambda _identifier: (_ for _ in ()).throw(
            AssertionError("saved payload must not be reinspected")
        ),
    )

    workspace_trust.inspect_pending_workspace_code_payloads(manager)


def test_legacy_pending_tool_without_opaque_payload_needs_no_dataset(
    monkeypatch,
) -> None:
    updated_attrs = []
    node = SimpleNamespace(
        pending_workspace_tool_payload=("legacy.itws", "tools/0"),
        pending_workspace_payload_attrs={"tool_cls_qualname": "test:TrustProbeTool"},
        update_pending_workspace_payload_attrs=updated_attrs.append,
    )
    manager = SimpleNamespace(_tool_graph=SimpleNamespace(nodes={"0": node}))
    monkeypatch.setattr(
        workspace_trust,
        "resolve_saved_tool_class",
        lambda _identifier: _TrustProbeTool,
    )
    monkeypatch.setattr(
        workspace_trust.workspace_arrays,
        "open_workspace_dataset",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("payload must not be opened")
        ),
    )

    workspace_trust.inspect_pending_workspace_code_payloads(manager)

    assert updated_attrs == []


def test_legacy_pending_saved_payload_inspector_must_return_entries(
    monkeypatch,
) -> None:
    class InvalidSavedInspectorTool(_TrustProbeTool):
        @classmethod
        def _code_trust_payload_entries_from_saved_dataset(cls, ds):
            del cls, ds

    closed = []
    opened = SimpleNamespace(close=lambda: closed.append(None))
    node = SimpleNamespace(
        pending_workspace_tool_payload=("legacy.itws", "tools/0"),
        pending_workspace_payload_attrs={
            "tool_cls_qualname": "test:InvalidSavedInspectorTool"
        },
    )
    manager = SimpleNamespace(_tool_graph=SimpleNamespace(nodes={"0": node}))
    monkeypatch.setattr(
        workspace_trust,
        "resolve_saved_tool_class",
        lambda _identifier: InvalidSavedInspectorTool,
    )
    monkeypatch.setattr(
        workspace_trust.workspace_arrays,
        "open_workspace_dataset",
        lambda *_args, **_kwargs: opened,
    )

    with pytest.raises(TypeError, match="did not return entries"):
        workspace_trust.inspect_pending_workspace_code_payloads(manager)

    assert closed == [None]


def test_legacy_pending_payload_requires_tool_window_class(monkeypatch) -> None:
    node = SimpleNamespace(
        pending_workspace_tool_payload=("legacy.itws", "tools/0"),
        pending_workspace_payload_attrs={"tool_cls_qualname": "test:InvalidTool"},
    )
    manager = SimpleNamespace(_tool_graph=SimpleNamespace(nodes={"0": node}))
    monkeypatch.setattr(
        workspace_trust,
        "resolve_saved_tool_class",
        lambda _identifier: object,
    )
    monkeypatch.setattr(
        workspace_trust.workspace_arrays,
        "open_workspace_dataset",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("payload must not be opened")
        ),
    )

    with pytest.raises(TypeError, match="not a ToolWindow subclass"):
        workspace_trust.inspect_pending_workspace_code_payloads(manager)


@pytest.mark.parametrize("attrs", [None, {}])
def test_legacy_pending_payload_requires_tool_metadata(attrs) -> None:
    node = SimpleNamespace(
        pending_workspace_tool_payload=("legacy.itws", "tools/0"),
        pending_workspace_payload_attrs=attrs,
    )
    manager = SimpleNamespace(_tool_graph=SimpleNamespace(nodes={"0": node}))

    with pytest.raises(TypeError, match=r"metadata|class identifier"):
        workspace_trust.inspect_pending_workspace_code_payloads(manager)


@pytest.mark.parametrize("error_type", [TypeError, ImportError, AttributeError])
def test_workspace_review_does_not_confirm_uninspectable_pending_payload(
    error_type, monkeypatch, manager_context
) -> None:
    confirm_calls = []
    warnings = []
    monkeypatch.setattr(
        interactive_utils,
        "wait_dialog",
        lambda *_args, **_kwargs: nullcontext(),
    )
    monkeypatch.setattr(
        workspace_trust,
        "inspect_pending_workspace_code_payloads",
        lambda _manager: (_ for _ in ()).throw(error_type("uninspectable payload")),
    )
    monkeypatch.setattr(
        "erlab.interactive.imagetool.manager._workspace._controller.confirm_code_trust",
        lambda *_args, **_kwargs: confirm_calls.append(None),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *_args, **_kwargs: warnings.append(None),
    )

    with manager_context() as manager:
        initial_trust = manager._workspace_state.code_trust
        manager._workspace_controller.review_and_approve_workspace_code_trust()

        assert manager._workspace_state.code_trust is initial_trust

    assert confirm_calls == []
    assert warnings == [None]


def test_signed_workspace_rejects_payload_metadata_added_outside_manifest(
    qtbot, monkeypatch, tmp_path, manager_context
) -> None:
    from erlab.interactive._fit1d import Fit1DTool

    reset_saved_code_trust(domain="erlab.workspace")
    workspace_path = tmp_path / "injected-pending-payload.itws"
    data = xr.DataArray(np.arange(5.0), dims="x", name="data")
    monkeypatch.setattr(
        QtWidgets.QDialog,
        "exec",
        lambda dialog: pytest.fail(
            f"Unexpected dialog: {type(dialog).__name__} {dialog.windowTitle()!r}"
        ),
    )

    with manager_context() as manager:
        manager.add_imagetool(ImageTool(data), show=False)
        fit_tool = Fit1DTool(data, model=lmfit.Model(lambda x: x))
        qtbot.addWidget(fit_tool)
        fit_uid = add_source_childtool(manager, fit_tool, 0, show=False)
        fit_tool.hide()

        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)

    injected_blob = np.arange(8, dtype=np.uint8)
    injected_attrs: dict[str, typing.Any] = {}
    store_code_payload_entries(
        injected_attrs,
        (Fit1DTool._fit_result_code_trust_entry(injected_blob),),
    )
    xr.Dataset(
        {
            Fit1DTool._PERSISTED_FIT_RESULT_VAR: xr.DataArray(
                injected_blob,
                dims=(Fit1DTool._PERSISTED_FIT_RESULT_DIM,),
            )
        },
        attrs=injected_attrs,
    ).to_netcdf(
        workspace_path,
        mode="a",
        group=_current_workspace_payload_path(
            workspace_path, f"0/childtools/{fit_uid}"
        ).lstrip("/"),
        engine="h5netcdf",
    )

    decode_calls: list[None] = []

    def fail_if_decoded(_payload):
        decode_calls.append(None)
        raise AssertionError("unsigned pending payload was decoded")

    monkeypatch.setattr(
        fit_serialization,
        "deserialize_dataset",
        fail_if_decoded,
    )

    with manager_context() as manager:
        assert _load_workspace(manager, workspace_path)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
        node = manager._child_node(fit_uid)
        assert node.pending_workspace_tool_payload is not None
        assert node.materialize_pending_workspace_payload()

        assert decode_calls == []
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        assert node.tool_window is not None
        assert not document_trust_has_trusted_lineage(node.tool_window._document_trust)


def test_signed_workspace_materializes_unchanged_fit_payload(
    qtbot, tmp_path, manager_context
) -> None:
    from erlab.interactive._fit1d import Fit1DTool

    reset_saved_code_trust(domain="erlab.workspace")
    workspace_path = tmp_path / "signed-fit-payload.itws"
    x = np.arange(5.0)
    data = xr.DataArray(1.0 + 2.0 * x, coords={"x": x}, name="data")

    with manager_context() as manager:
        manager.add_imagetool(ImageTool(data), show=False)
        # A user-defined model makes the saved result subject to code review.
        from tests.interactive.imagetool.manager.provenance._headless import custom_line

        fit_tool = Fit1DTool(data, model=lmfit.Model(custom_line))
        fit_uid = add_source_childtool(manager, fit_tool, 0, show=False)
        assert fit_tool._run_fit()
        qtbot.wait_until(lambda: not fit_tool._fit_running())
        report = manager._operations.graph.tool_report(fit_uid)
        assert report is not None

        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)

    with manager_context() as manager:
        assert _load_workspace(manager, workspace_path)
        signed = manager._workspace_state.code_trust
        assert _trust_uses_saved_signature(signed)
        assert any(
            e.feature == "erlab.fit.serialized-result" for e in signed.manifest.entries
        )
        node = manager._child_node(fit_uid)
        assert node.pending_workspace_tool_payload is not None

        assert node.materialize_pending_workspace_payload()

        assert manager._workspace_state.code_trust == signed
        assert node.tool_window is not None
        assert node.tool_window._document_trust == signed
        xr.testing.assert_identical(
            manager._operations.graph.tool_report(fit_uid), report
        )


@pytest.mark.parametrize("hidden", [False, True], ids=["open", "pending"])
@pytest.mark.parametrize("replace", [True, False], ids=["reopen", "import"])
def test_signed_workspace_materializes_child_parent_source_code(
    qtbot, tmp_path, manager_context, monkeypatch, hidden, replace
) -> None:
    reset_saved_code_trust(domain="erlab.workspace")
    workspace_path = tmp_path / "signed-child-parent-source.itws"
    # The saved model constrains the slope to twice the intercept.
    child_data = xr.DataArray([2.0, 3.0], dims="y", name="child")
    x = np.arange(5.0)
    parent_data = xr.DataArray(
        child_data.values[:, None] * (1 + 2 * x),
        dims=("y", "x"),
        coords={"x": x},
        name="parent",
    )
    source_spec = _model_fit_source_spec()

    with manager_context() as manager:
        manager.add_imagetool(ImageTool(parent_data), show=False)
        child = _TrustProbeTool(child_data)
        qtbot.addWidget(child)
        child.set_script_inputs(
            (
                ScriptInput(
                    name="counts",
                    data_role="displayed",
                    source_spec=source_spec.model_dump(mode="json"),
                ),
            ),
            primary_input="counts",
        )
        parent_uid = manager._node_for_target(0).uid
        child_uid = manager.add_childtool(
            child, script_inputs={"counts": 0}, show=not hidden
        )

        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        references = json.loads(
            _current_workspace_payload_attrs(
                workspace_path, f"0/childtools/{child_uid}"
            )[_persistence_constants.TOOL_DATA_REFERENCES_ATTR]
        )
        key = _persistence_constants.SAVED_TOOL_DATA_NAME
        reference = references[key]
        assert reference["kind"] == "manager_node"
        assert "input_name" not in reference
        assert reference["node_uid"] == parent_uid
        assert reference["data_role"] == "displayed"
        assert reference["source_spec"] == source_spec.model_dump(mode="json")
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)

    original = workspace_code_trust_manifest(
        _current_workspace_manifest(workspace_path)
    )
    locations = [entry.location for entry in original.entries]
    assert any("/tool-inputs/0:counts/source/" in path for path in locations)
    assert any(f"/tool-data-references/{key}/source/" in path for path in locations)

    if hidden:
        copied = tmp_path / "pending-copy.itws"
        with manager_context() as manager:
            assert _load_workspace(manager, workspace_path)
            node = manager._child_node(child_uid)
            assert node.pending_workspace_tool_payload is not None
            manager._workspace_controller.saving._save_workspace_document(copied)
            assert node.pending_workspace_tool_payload is not None
        saved = workspace_code_trust_manifest(_current_workspace_manifest(copied))
        assert saved.canonical_bytes() == original.canonical_bytes()
        workspace_path.unlink()
        workspace_path = copied

    # The approval request must identify the tool that will own the result,
    # including when the calculation runs before its window is registered.
    locations = []
    authorize = interactive_utils.issue_complete_execution_capability

    def record_request(trust, entries):
        locations.extend(entry.location for entry in entries)
        return authorize(trust, entries)

    monkeypatch.setattr(
        interactive_utils, "issue_complete_execution_capability", record_request
    )
    with manager_context() as manager:
        assert _load_workspace(manager, workspace_path, replace=replace)
        signed = manager._workspace_state.code_trust
        if replace:
            assert _trust_uses_saved_signature(signed)
        else:
            assert document_trust_has_trusted_lineage(signed)
        (uid,) = manager._node_for_target(0)._childtool_indices
        assert (uid == child_uid) == replace
        node = manager._child_node(uid)
        if hidden:
            assert node.materialize_pending_workspace_payload()

        assert locations
        assert all(location.startswith(f"nodes/{uid}/") for location in locations)
        assert manager._workspace_state.code_trust == signed
        assert node.tool_window is not None
        assert node.tool_window._document_trust == signed
        assert node.tool_window.primary_input == "counts"
        assert node.tool_window.script_inputs[0].name == "counts"
        assert node.tool_window.script_inputs[0].parsed_source_spec() == source_spec
        xr.testing.assert_allclose(node.tool_window.tool_data, child_data)


def test_workspace_code_trust_manifest_limits_selected_import_paths() -> None:
    manifest = _workspace_manifest("ax.plot([1])")

    selected = workspace_code_trust_manifest(manifest, selected_paths={"figures/0"})
    excluded = workspace_code_trust_manifest(manifest, selected_paths={"other"})

    assert selected.has_executable_code
    assert not excluded.has_executable_code


@pytest.mark.parametrize(
    ("attribute", "location_segment"),
    [
        ("manager_node_live_source_spec", "/source/provenance/"),
        ("tool_source_spec", "/tool-source/provenance/"),
    ],
)
def test_workspace_manifest_includes_saved_live_source_code(
    attribute: str,
    location_segment: str,
) -> None:
    workspace_manifest = _workspace_manifest_from_attrs(
        {attribute: _model_fit_source_spec().model_dump_json()},
        kind="imagetool" if attribute.startswith("manager_") else "tool",
        path="selected",
    )

    selected = workspace_code_trust_manifest(
        workspace_manifest,
        selected_paths={"selected"},
    )
    excluded = workspace_code_trust_manifest(
        workspace_manifest,
        selected_paths={"other"},
    )

    assert [entry.code for entry in selected.entries] == ["2 * c0"]
    assert location_segment in selected.entries[0].location
    assert not excluded.has_executable_code


def test_imported_deferred_source_code_makes_combined_workspace_untrusted(
    external_workspace,
    manager_context,
) -> None:
    workspace_manifest = _workspace_manifest_from_attrs(
        {
            "manager_node_live_source_spec": (
                _model_fit_source_spec().model_dump_json()
            ),
            "manager_node_source_state": "stale",
        },
        path="selected",
    )

    with manager_context() as manager:
        controller = manager._workspace_controller
        incoming = _loaded_workspace_trust(
            manager,
            external_workspace,
            workspace_manifest,
            selected_paths={"selected"},
        )
        assert not document_trust_is_trusted(incoming)
        assert document_trust_is_trusted(manager._workspace_state.code_trust)

        assert controller._load_with_code_trust(
            incoming, replace=False, load=lambda: True
        )

        assert not document_trust_is_trusted(manager._workspace_state.code_trust)


def test_workspace_trust_revocation_notifies_every_tool(
    manager_context, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def failing_callback() -> None:
        calls.append("first")
        raise RuntimeError("failed callback")

    with manager_context() as manager:
        scan = xr.DataArray(np.ones((3, 4)), dims=("x", "eV"))
        index = manager.add_imagetool(ImageTool(scan, _in_manager=True), show=False)
        first, second = _TrustProbeTool(scan), _TrustProbeTool(scan)
        for tool in (first, second):
            add_source_childtool(manager, tool, index, show=False)
        monkeypatch.setattr(first, "_code_trust_changed", failing_callback)
        monkeypatch.setattr(
            second, "_code_trust_changed", lambda: calls.append("second")
        )
        manager._workspace_controller._set_workspace_code_trust(
            untrusted_document_trust()
        )
        assert calls == ["first", "second"]


def test_failed_workspace_load_restores_trust_notification(
    manager_context, monkeypatch: pytest.MonkeyPatch
) -> None:
    with manager_context() as manager:
        controller = manager._workspace_controller
        notifications: list[None] = []
        monkeypatch.setattr(
            controller,
            "_notify_code_trust_changed",
            lambda: notifications.append(None),
        )

        assert not controller._load_with_code_trust(
            untrusted_document_trust(), replace=True, load=lambda: False
        )

        assert document_trust_is_trusted(manager._workspace_state.code_trust)
        assert len(notifications) == 2


def test_workspace_load_binds_trust_manifest_once_after_node_batch(
    manager_context, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = create_manifest(
        workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN,
        workspace_trust.WORKSPACE_CODE_TRUST_POLICY_VERSION,
        (create_entry("test.code", "nodes/source", "run_code()"),),
    )
    manifest_calls: list[None] = []

    with manager_context() as manager:
        controller = manager._workspace_controller
        monkeypatch.setattr(controller, "_mark_workspace_dirty", lambda **_: False)
        monkeypatch.setattr(
            workspace_trust,
            "current_workspace_code_trust_manifest",
            lambda _manager: manifest_calls.append(None) or manifest,
        )

        def load() -> bool:
            for uid in ("first", "second", "third"):
                controller._mark_node_added(uid)
            assert not manifest_calls
            return True

        assert controller._load_with_code_trust(
            untrusted_document_trust(), replace=True, load=load
        )

        assert manifest_calls == [None]
        assert controller._code_trust_manifest_binding_depth == 0
        assert not controller._code_trust_manifest_binding_pending


@pytest.mark.parametrize("raises", [False, True])
def test_failed_workspace_load_discards_pending_manifest_binding(
    manager_context, monkeypatch: pytest.MonkeyPatch, *, raises: bool
) -> None:
    manifest_calls: list[None] = []

    with manager_context() as manager:
        controller = manager._workspace_controller
        previous = manager._workspace_state.code_trust
        monkeypatch.setattr(
            workspace_trust,
            "current_workspace_code_trust_manifest",
            lambda _manager: manifest_calls.append(None),
        )

        def load() -> bool:
            controller._bind_current_workspace_manifest_if_review_needed()
            if raises:
                raise RuntimeError("load failed")
            return False

        if raises:
            with pytest.raises(RuntimeError, match="load failed"):
                controller._load_with_code_trust(
                    untrusted_document_trust(), replace=True, load=load
                )
        else:
            assert not controller._load_with_code_trust(
                untrusted_document_trust(), replace=True, load=load
            )

        assert manager._workspace_state.code_trust == previous
        assert not manifest_calls
        assert controller._code_trust_manifest_binding_depth == 0
        assert not controller._code_trust_manifest_binding_pending


def test_workspace_load_restores_trust_if_deferred_manifest_binding_fails(
    manager_context, monkeypatch: pytest.MonkeyPatch
) -> None:
    with manager_context() as manager:
        controller = manager._workspace_controller
        previous = manager._workspace_state.code_trust

        def fail_manifest(_manager):
            raise RuntimeError("manifest failed")

        monkeypatch.setattr(
            workspace_trust,
            "current_workspace_code_trust_manifest",
            fail_manifest,
        )

        def load() -> bool:
            controller._bind_current_workspace_manifest_if_review_needed()
            return True

        with pytest.raises(RuntimeError, match="manifest failed"):
            controller._load_with_code_trust(
                untrusted_document_trust(), replace=True, load=load
            )

        assert manager._workspace_state.code_trust == previous
        assert controller._code_trust_manifest_binding_depth == 0
        assert not controller._code_trust_manifest_binding_pending


def test_selected_workspace_import_retains_complete_manifest_signature(
    external_workspace, manager_context
) -> None:
    reset_saved_code_trust(domain=workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN)
    manifest = _workspace_manifest(
        "first_selected_import_marker()",
        workspace_id="signed-import",
    )
    second = _workspace_manifest(
        "second_selected_import_marker()",
        workspace_id="signed-import",
    )["nodes"][0]
    second["path"] = "figures/1"
    manifest["nodes"].append(second)
    complete = workspace_code_trust_manifest(manifest)
    selected = workspace_code_trust_manifest(
        manifest,
        selected_paths={"figures/0"},
    )
    assert complete.canonical_bytes() != selected.canonical_bytes()
    _saved, signature_stored = save_document_trust(
        new_document_trust(),
        complete,
    )
    assert signature_stored

    try:
        with manager_context() as manager:
            imported = _loaded_workspace_trust(
                manager,
                external_workspace,
                manifest,
                selected_paths={"figures/0"},
            )
        assert _trust_uses_saved_signature(imported)
        forged = create_manifest(
            workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN,
            workspace_trust.WORKSPACE_CODE_TRUST_POLICY_VERSION,
            (
                create_entry(
                    "test.forged-import",
                    "figures/0/forged",
                    "forged_import_marker()",
                ),
            ),
        )
        assert not _trust_uses_saved_signature(
            load_imported_document_trust(complete, forged)
        )
    finally:
        reset_saved_code_trust(domain=workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN)


def test_signed_nonreplacing_import_into_untrusted_workspace_fails_closed_on_collision(
    manager_context,
) -> None:
    existing_entry = create_entry(
        "test.code",
        "figures/n0/figure/operations/0",
        "same_code()",
    )
    manifest = create_manifest(
        workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN,
        workspace_trust.WORKSPACE_CODE_TRUST_POLICY_VERSION,
        (existing_entry,),
    )
    signed = _document_trust_after_save(
        new_document_trust(),
        manifest,
        saved_trusted_lineage=True,
        signature_stored=True,
    )

    with manager_context() as manager:
        manager._workspace_state.code_trust = untrusted_document_trust(manifest)

        assert manager._workspace_controller._load_with_code_trust(
            signed,
            replace=False,
            load=lambda: True,
        )

        trust = manager._workspace_state.code_trust
        assert not document_trust_is_trusted(trust)
        assert not manager._workspace_controller.issue_code_execution_capability(
            (existing_entry,)
        )


def test_selected_workspace_import_ignores_unavailable_unselected_tool(
    external_workspace, manager_context
) -> None:
    manifest = _workspace_manifest(
        "selected_import_marker()",
        workspace_id="partial-import",
    )
    unavailable = _workspace_manifest(
        "unavailable_import_marker()",
        workspace_id="partial-import",
        tool_identifier="unavailable.extension:Tool",
    )["nodes"][0]
    unavailable["path"] = "figures/1"
    manifest["nodes"].append(unavailable)
    with manager_context() as manager:
        imported = _loaded_workspace_trust(
            manager,
            external_workspace,
            manifest,
            selected_paths={"figures/0"},
        )

    assert not document_trust_is_trusted(imported)


@pytest.mark.parametrize("selected_paths", [None, {"figures/0"}])
def test_workspace_with_unavailable_selected_tool_loads_untrusted(
    selected_paths, external_workspace, manager_context
) -> None:
    manifest = _workspace_manifest(
        "unavailable_import_marker()",
        workspace_id="unavailable-tool",
        tool_identifier="unavailable.extension:Tool",
    )
    with manager_context() as manager:
        loaded_trust = _loaded_workspace_trust(
            manager,
            external_workspace,
            manifest,
            selected_paths=selected_paths,
        )

    assert not document_trust_is_trusted(loaded_trust)


def test_workspace_tool_extension_failure_loads_untrusted(
    external_workspace, monkeypatch, manager_context
) -> None:
    manifest = _workspace_manifest(
        "extension_marker()",
        workspace_id="broken-extension",
    )
    monkeypatch.setattr(
        workspace_trust,
        "resolve_saved_tool_class",
        lambda _identifier: (_ for _ in ()).throw(RuntimeError("extension failed")),
    )

    with manager_context() as manager:
        loaded_trust = _loaded_workspace_trust(manager, external_workspace, manifest)

    assert not document_trust_is_trusted(loaded_trust)


@pytest.mark.parametrize("current_document", [True, False])
def test_uninspectable_saved_workspace_fails_closed_for_current_document(
    current_document: bool, monkeypatch, manager_context
) -> None:
    save_calls: list[None] = []
    monkeypatch.setattr(
        "erlab.interactive.imagetool.manager._workspace._controller.save_document_trust",
        lambda *_args, **_kwargs: save_calls.append(None),
    )

    with manager_context() as manager:
        initial_trust = manager._workspace_state.code_trust
        manager._workspace_controller._record_saved_workspace_code_trust(
            _workspace_manifest("print(1)", tool_identifier="missing.Tool"),
            trusted_lineage=True,
            current_document=current_document,
        )

        assert save_calls == []
        if current_document:
            assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        else:
            assert manager._workspace_state.code_trust is initial_trust


def test_workspace_review_without_remaining_code_clears_warning(
    monkeypatch, manager_context
) -> None:
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "exec",
        lambda *_args: (_ for _ in ()).throw(AssertionError("unexpected dialog")),
    )
    with manager_context() as manager:
        manager._workspace_state.code_trust = untrusted_document_trust()
        manager._workspace_controller._refresh_code_trust_ui()

        manager._workspace_controller.review_and_approve_workspace_code_trust()

        assert document_trust_is_trusted(manager._workspace_state.code_trust)


@pytest.mark.parametrize(
    "code",
    [
        "derived = data + 1",
        "import os\nderived = data + int(os.path.exists('/'))",
        (
            'builtins_dict = vars(erlab)["__builtins__"]\n'
            'os = builtins_dict["__import__"]("os")\n'
            "derived = data + int(os.path.exists(os.devnull))"
        ),
    ],
)
@pytest.mark.parametrize(
    "provenance_attr",
    ["manager_node_provenance_spec", "itool_provenance_spec"],
)
def test_workspace_code_trust_manifest_includes_live_python_provenance(
    code: str,
    provenance_attr: str,
) -> None:
    provenance = _script_source(code)
    manifest = workspace_code_trust_manifest(
        _workspace_manifest_from_attrs(
            {provenance_attr: provenance.model_dump_json()}, kind="imagetool"
        )
    )

    assert manifest.has_executable_code
    assert manifest.entries[0].feature == "erlab.provenance.script-code"


def test_signed_imagetool_history_checks_conflicting_legacy_copy(
    tmp_path, manager_context, monkeypatch
) -> None:
    monkeypatch.setattr(workspace_trust, "workspace_path_is_trusted", lambda _: False)
    workspace = tmp_path / "history.itws"
    data = xr.DataArray(np.arange(3.0), dims="x", name="data")
    code = "derived = data + 1"
    with manager_context() as manager:
        manager.add_imagetool(
            ImageTool(data + 1, _in_manager=True),
            provenance_spec=_script_source(code),
            replay_source_data=data,
            show=False,
        )
        original = current_workspace_code_trust_manifest(manager)
        original_uid = manager._node_for_target(0).uid
        manager._workspace_controller.saving._save_workspace_document(workspace)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
        older = tmp_path / "older.itws"
        _save_legacy_generation(manager, older)

    manager_key = _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR
    itool_key = _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR
    assert manager_key not in _current_workspace_payload_attrs(workspace)
    saved = workspace_code_trust_manifest(_current_workspace_manifest(workspace))
    assert saved.entries == original.entries
    with manager_context() as manager:
        assert _load_workspace(manager, workspace)
        assert manager._node_for_target(0).imagetool is None
        assert current_workspace_code_trust_manifest(manager).entries == saved.entries
        manager.get_imagetool(0)
        assert current_workspace_code_trust_manifest(manager).entries == saved.entries
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)

    # An older file can contain two different scripts at the same location.
    # The Manager copy wins on load, but both must pass the approval check.
    other = "derived = data + 99"
    with _edit_current_workspace_payload_attrs(older) as attrs:
        attrs[manager_key] = attrs[itool_key]
        attrs[itool_key] = attrs[itool_key].replace(code, other)
    changed = workspace_code_trust_manifest(_current_workspace_manifest(older))
    assert {entry.code for entry in changed.entries} == {code, other}
    with manager_context() as manager:
        assert _load_workspace(manager, older, replace=False)
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        manager.get_imagetool(0)
        uid = manager._node_for_target(0).uid
        assert uid != original_uid
        (entry,) = saved.entries
        imported = current_workspace_code_trust_manifest(manager)
        assert imported.entries == (
            dataclasses.replace(
                entry, location=entry.location.replace(original_uid, uid)
            ),
        )
        controller = manager._workspace_controller
        assert controller.issue_code_execution_capability(imported.entries) is None
        assert controller.issue_code_execution_capability(saved.entries) is None


def test_workspace_manifest_deduplicates_saved_imagetool_provenance(
    inspected_programs,
) -> None:
    serialized = _script_source().model_dump_json()
    manifest = workspace_code_trust_manifest(
        _workspace_manifest_from_attrs(
            {
                "itool_provenance_spec": serialized,
                "manager_node_provenance_spec": serialized,
            }
        )
    )

    assert len(manifest.entries) == 1
    assert inspected_programs == ["0/provenance"]


@pytest.mark.parametrize("extra_statement", [False, True])
def test_workspace_manifest_normalizes_legacy_concat_owners(extra_statement) -> None:
    code = (
        "derived = xr.concat([data_21, data_23], dim='x', coords='minimal', "
        "compat='override', join='outer', combine_attrs='override')"
    )
    if extra_statement:
        code += "\nprint('custom statement')"
    provenance = script(
        ScriptCodeOperation(label="Concatenate selected ImageTools", code=code),
        start_label="Run ImageTool manager action",
        active_name="derived",
        script_inputs=(
            ScriptInput(name="data_21", label="ImageTool 21"),
            ScriptInput(name="data_23", label="ImageTool 23"),
        ),
    )
    workspace = _workspace_manifest_from_attrs(
        {
            "manager_node_provenance_spec": provenance.model_dump_json(),
            "itool_provenance_spec": provenance.model_dump_json(),
        }
    )
    workspace["provenance_revisions"] = [
        {
            "revision_id": "captured",
            "provenance_spec": provenance.model_dump(mode="json"),
        }
    ]

    manifest = workspace_code_trust_manifest(workspace)

    assert manifest.has_executable_code is extra_statement
    assert [entry.code for entry in manifest.entries] == (
        [code, code] if extra_statement else []
    )


def test_workspace_manifest_ignores_legacy_tool_manager_provenance() -> None:
    recipe = FigureRecipeState(
        operations=(FigureOperationState.custom(label="custom", code="ax.plot([1])"),)
    )
    manifest = workspace_code_trust_manifest(
        _workspace_manifest_from_attrs(
            {
                "tool_cls_qualname": _saved_tools.FIGURE_COMPOSER_TOOL_ID,
                "tool_state": recipe.model_dump_json(),
                "manager_node_provenance_spec": _script_source().model_dump_json(),
            },
            kind="tool",
            path="figures/0",
        )
    )

    assert [entry.feature for entry in manifest.entries] == [
        "erlab.figure-composer.custom-code"
    ]
    assert [entry.code for entry in manifest.entries] == ["ax.plot([1])"]


def test_current_workspace_manifest_ignores_tool_displayed_provenance(
    qtbot, manager_context
) -> None:
    data = xr.DataArray(np.arange(3.0), dims="x", name="data")
    tool = FigureComposerTool(
        data,
        recipe=FigureRecipeState(
            operations=(
                FigureOperationState.custom(label="custom", code="ax.plot([1])"),
            )
        ),
    )
    qtbot.addWidget(tool)

    with manager_context() as manager:
        uid = manager.add_figuretool(tool, show=False)
        manager._tool_graph.nodes[uid].set_pending_workspace_payload(
            "tool",
            "pending.itws",
            "nodes/figures/0/payload",
            payload_attrs={
                "manager_node_provenance_spec": _script_source().model_dump_json()
            },
        )

        manifest = current_workspace_code_trust_manifest(manager)

    assert [entry.feature for entry in manifest.entries] == [
        "erlab.figure-composer.custom-code"
    ]
    assert [entry.code for entry in manifest.entries] == ["ax.plot([1])"]


def test_current_workspace_manifest_includes_distinct_pending_itool_provenance(
    qtbot,
    tmp_path,
    manager_context,
) -> None:
    data = xr.DataArray(np.arange(3.0), dims="x", name="data")
    tool = ImageTool(data)
    qtbot.addWidget(tool)
    safe = full_data(QSelAggregationOperation(dims=("x",)))
    executable = _script_source()
    attrs = {
        "manager_node_provenance_spec": safe.model_dump_json(),
        "itool_provenance_spec": executable.model_dump_json(),
    }

    with manager_context() as manager:
        manager.add_imagetool(tool, show=False)
        node = manager._node_for_target(0)
        node.set_pending_workspace_payload(
            "imagetool",
            tmp_path / "pending.itws",
            "nodes/0/payload",
            payload_attrs=attrs,
        )

        current = current_workspace_code_trust_manifest(manager)

        manifest = _workspace_manifest_from_attrs(attrs)
        manifest["nodes"][0]["uid"] = node.uid
        loaded = _loaded_workspace_trust(
            manager, tmp_path / "pending.itws", manifest
        ).manifest
    assert loaded is not None
    assert current.entries == loaded.entries
    assert [entry.code for entry in current.entries] == ["derived = data + 1"]


def test_workspace_code_trust_manifest_includes_model_fit_expressions() -> None:
    provenance = _model_fit_source_spec()
    manifest = workspace_code_trust_manifest(
        _workspace_manifest_from_attrs(
            {"manager_node_provenance_spec": provenance.model_dump_json()}
        )
    )

    assert [entry.feature for entry in manifest.entries] == [
        "erlab.provenance.model-fit-parameter-expression"
    ]
    assert manifest.entries[0].code == "2 * c0"


def test_manager_provenance_apply_authorizes_model_fit_expression_before_execution(
    manager_context,
) -> None:
    from unittest.mock import patch

    from erlab.extensions import _routine

    # The stored constraint is c1 = 2 * c0.
    x = np.arange(4.0)
    data = xr.DataArray(x, coords={"x": x})
    basis = 1 + 2 * x
    provenance = _model_fit_source_spec()

    with (
        manager_context() as manager,
        patch.object(
            _routine, "run_stored_python", wraps=_routine.run_stored_python
        ) as dispatch,
    ):
        manager._workspace_state.code_trust = untrusted_document_trust()
        with pytest.raises(CancelledError):
            manager._operations.graph.apply_selection(provenance, data)
        dispatch.assert_not_called()

        manager._workspace_state.code_trust = new_document_trust()
        result = manager._operations.graph.apply_selection(provenance, data)
        dispatch.assert_called_once()

    assert result.item() == pytest.approx((basis @ x) / (basis @ basis))


def test_provenance_manifest_ignores_safe_pipeline_and_review_state() -> None:
    def manifest(
        *,
        average_dim: str = "x",
        start_label: str = "Calculate result",
        code_label: str = "Run code",
        input_label: str = "Displayed input",
        node_uid: str = "node-a",
        snapshot_id: str = "snapshot-a",
    ) -> bytes:
        provenance = script(
            ScriptCodeOperation(
                label=code_label,
                code=("import os\nderived = data + int(os.path.exists(os.devnull))"),
            ),
            start_label=start_label,
            active_name="derived",
            steps=(
                ReplayStep(
                    operation=QSelAggregationOperation(dims=(average_dim,)),
                    input_policy="current",
                ),
            ),
            script_inputs=(
                ScriptInput(
                    name="data",
                    label=input_label,
                    node_uid=node_uid,
                    node_snapshot_token=snapshot_id,
                    provenance_spec=full_data().model_dump(mode="json"),
                ),
            ),
        )
        return create_manifest(
            "test.provenance",
            1,
            provenance_code_trust_entries(
                provenance,
                location_prefix="provenance",
            ),
        ).canonical_bytes()

    baseline = manifest()

    assert baseline == manifest(average_dim="y")
    assert baseline == manifest(node_uid="node-b")
    assert baseline == manifest(snapshot_id="snapshot-b")
    assert baseline == manifest(start_label="Renamed result")
    assert baseline == manifest(code_label="Renamed code step")
    assert baseline == manifest(input_label="Renamed input")


def test_workspace_manifest_ignores_file_loader_metadata() -> None:
    def manifest_for(serialized_state: dict):
        return workspace_code_trust_manifest(
            _workspace_manifest_from_attrs(
                {"itool_state": json.dumps(serialized_state)}
            )
        )

    first = manifest_for(_serialized_imagetool_state())
    changed = manifest_for(_serialized_imagetool_state(target="pathlib:Path.unlink"))

    assert not first.has_executable_code
    assert first.canonical_bytes() == changed.canonical_bytes()


def test_workspace_code_trust_manifest_does_not_decode_unrelated_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _workspace_manifest("ax.plot([1])")
    attrs = manifest["nodes"][0]["payload_attrs"]
    attrs.extend(workspace_format._workspace_manifest_attrs({"preview": np.arange(4)}))

    def fail_if_decoded(*_args, **_kwargs):
        raise AssertionError("unrelated array metadata was decoded")

    monkeypatch.setattr(imagetool_serialization, "_decode_array", fail_if_decoded)

    assert workspace_code_trust_manifest(manifest).has_executable_code


def test_workspace_code_trust_manifest_rejects_array_in_code_attribute_without_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _workspace_manifest("ax.plot([1])")
    manifest["nodes"][0]["payload_attrs"] = workspace_format._workspace_manifest_attrs(
        {
            "tool_cls_qualname": (
                "erlab.interactive._figurecomposer._tool:FigureComposerTool"
            ),
            "tool_state": np.arange(4),
        }
    )

    def fail_if_decoded(*_args, **_kwargs):
        raise AssertionError("array metadata was decoded")

    monkeypatch.setattr(imagetool_serialization, "_decode_array", fail_if_decoded)

    with pytest.raises(TypeError, match="must be a string"):
        workspace_code_trust_manifest(manifest)


def test_workspace_code_trust_manifest_fails_closed_without_payload_attrs() -> None:
    with pytest.raises(TypeError, match="payload attributes"):
        workspace_code_trust_manifest(
            {"nodes": [{"kind": "tool", "path": "figures/0"}]}
        )


def test_trusted_workspace_location_is_checked_before_manifest_building(
    monkeypatch, manager_context
) -> None:
    monkeypatch.setattr(
        workspace_trust, "workspace_path_is_trusted", lambda _path: True
    )

    def fail_if_built(*_args, **_kwargs):
        raise AssertionError("trusted-location load built the code manifest")

    monkeypatch.setattr(workspace_trust, "workspace_code_trust_manifest", fail_if_built)
    with manager_context() as manager:
        trust = manager._workspace_controller._loaded_workspace_code_trust(
            "trusted.itws", {"nodes": []}, selected_paths=None
        )

    assert document_trust_is_trusted(trust)


def test_workspace_host_routes_materialized_tool_trust_to_one_state(
    qtbot, manager_context
) -> None:
    data = xr.DataArray(np.arange(3.0), dims="x", name="data")
    with manager_context() as manager:
        manager.add_imagetool(ImageTool(data), show=False)
        manager._workspace_state.code_trust = untrusted_document_trust()

        tool = _TrustProbeTool(data)
        qtbot.addWidget(tool)
        add_source_childtool(manager, tool, 0, show=False)

        assert not document_trust_has_trusted_lineage(tool._current_document_trust())

        manager._workspace_state.code_trust = new_document_trust()
        manager._workspace_controller._refresh_code_trust_ui()

        assert document_trust_has_trusted_lineage(tool._current_document_trust())


def test_workspace_host_preserves_identical_saved_signature(
    qtbot, manager_context
) -> None:
    manifest = create_manifest(
        workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN,
        workspace_trust.WORKSPACE_CODE_TRUST_POLICY_VERSION,
        (create_entry("test.code", "nodes/n0/code", "run_code()"),),
    )
    reset_saved_code_trust(domain=workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN)
    try:
        save_document_trust(new_document_trust(), manifest)
        signed = load_document_trust(manifest)
        assert _trust_uses_saved_signature(signed)

        data = xr.DataArray(np.arange(3.0), dims="x", name="data")
        with manager_context() as manager:
            manager._workspace_state.code_trust = signed
            tool = _TrustProbeTool(data)
            qtbot.addWidget(tool)
            tool.set_document_trust(signed, notify=False)

            attach = manager._workspace_controller._prepare_tool_code_trust(
                tool, uid="n0"
            )
            attach()

            assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
    finally:
        reset_saved_code_trust(domain=workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN)


def test_workspace_local_code_edit_commits_only_after_success(
    manager_context,
) -> None:
    saved_entry = create_entry("test.code", "tools/0/code", "saved()")
    edited_entry = create_entry("test.code", "tools/0/code", "edited()")
    signed = _document_trust_after_save(
        new_document_trust(),
        create_manifest(
            workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN,
            workspace_trust.WORKSPACE_CODE_TRUST_POLICY_VERSION,
            (saved_entry,),
        ),
        saved_trusted_lineage=True,
        signature_stored=True,
    )

    with manager_context() as manager:
        manager._workspace_state.code_trust = signed
        controller = manager._workspace_controller
        controller._mark_workspace_dirty(structure="test presentation edit")
        assert manager._workspace_state.code_trust == signed

        def fail_edit() -> None:
            with controller.local_code_edit(
                (edited_entry,),
                edited_entries=(edited_entry,),
            ) as capability:
                assert manager._workspace_state.code_trust == signed
                assert (
                    controller.issue_code_execution_capability((edited_entry,))
                    is capability
                )
                raise RuntimeError("validation failed")

        with pytest.raises(RuntimeError, match="validation failed"):
            fail_edit()

        assert manager._workspace_state.code_trust == signed

        with controller.local_code_edit(
            (edited_entry,),
            edited_entries=(edited_entry,),
        ):
            assert manager._workspace_state.code_trust == signed

        assert manager._workspace_state.code_trust != signed
        assert document_trust_has_trusted_lineage(
            manager._workspace_state.code_trust
        ), (
            manager._workspace_state.code_trust.local_document_identities,
            tuple(
                entry.document_identity()
                for entry in current_workspace_code_trust_manifest(manager).entries
            ),
        )


@pytest.mark.parametrize(
    "trust",
    [
        pytest.param(new_document_trust(), id="local-lineage"),
        pytest.param(trusted_location_document_trust(), id="trusted-location"),
    ],
)
def test_trusted_workspace_local_code_edit_does_not_scan_manifest(
    manager_context,
    monkeypatch,
    trust,
) -> None:
    edited_entry = create_entry("test.code", "tools/0/code", "edited()")

    with manager_context() as manager:
        manager._workspace_state.code_trust = trust
        controller = manager._workspace_controller

        def unexpected_manifest_scan(_manager):
            raise AssertionError("trusted local edit scanned the workspace manifest")

        monkeypatch.setattr(
            workspace_trust,
            "current_workspace_code_trust_manifest",
            unexpected_manifest_scan,
        )

        with controller.local_code_edit(
            (edited_entry,),
            edited_entries=(edited_entry,),
        ) as capability:
            assert execution_capability_allows(capability, (edited_entry,))

        assert manager._workspace_state.code_trust == trust


@pytest.mark.parametrize("upstream_code", [False, True])
def test_unsigned_structured_concat_preserves_input_code_trust(
    qtbot, accept_dialog, tmp_path, manager_context, upstream_code
) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("y", "x"),
        coords={"y": np.arange(3), "x": np.arange(4)},
    )
    workspace = tmp_path / "unsigned-concat.itws"
    source_code = "derived = derived + 1"
    with manager_context() as manager:
        for offset in (0, 1):
            value = (data + offset).assign_coords(beta=offset)
            manager.add_imagetool(
                ImageTool(value, _in_manager=True),
                provenance_spec=(
                    full_data(ScriptCodeOperation(label="Offset", code=source_code))
                    if upstream_code and offset == 0
                    else None
                ),
                replay_source_data=value - 1 if upstream_code and offset == 0 else None,
                show=False,
            )
        controller = manager._workspace_controller
        controller._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        select_tools(manager, [0, 1])
        accept_dialog(
            manager.concat_action.trigger,
            pre_call=lambda dialog: dialog._dim_line.setText("beta"),
        )
        qtbot.wait_until(lambda: manager.ntools == 3)
        target = manager._node_for_target(2)
        target.revision_id_for_role("source")
        provenance = target.provenance_spec
        assert provenance is not None
        entries = provenance_code_trust_entries(
            provenance,
            location_prefix="runtime",
            input_store=manager._provenance_revisions,
        )
        assert bool(entries) is upstream_code
        assert all(entry.code == source_code for entry in entries)
        assert [operation.op for operation in provenance.operations] == ["concat"]
        if upstream_code:
            assert target.slicer_area._stored_code_authorizer(entries) is None
            assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        controller.saving._save_workspace_document(workspace)
        assert not _trust_uses_saved_signature(manager._workspace_state.code_trust)

    reset_saved_code_trust(domain=workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN)
    with manager_context() as manager:
        assert _load_workspace(manager, workspace)
        target = manager._node_for_target(2)
        manifest = current_workspace_code_trust_manifest(manager)
        assert manifest.has_executable_code is upstream_code
        assert all(entry.code == source_code for entry in manifest.entries)
        assert manager._workspace_state.code_trust.reason == (
            CodeTrustReason.UNTRUSTED
            if upstream_code
            else CodeTrustReason.NO_EXECUTABLE_CODE
        )
        if upstream_code:
            entries = provenance_code_trust_entries(
                target.provenance_spec,
                location_prefix="runtime",
                input_store=manager._provenance_revisions,
            )
            assert entries
            assert target.slicer_area._stored_code_authorizer(entries) is None
        else:
            assert manager.code_trust_banner.isHidden()
            updated = (data + 10).assign_coords(beta=0)
            manager.get_imagetool(0).slicer_area.replace_source_data(updated)
            assert target.reload_source_data()
            expected = xr.concat(
                [updated, (data + 1).assign_coords(beta=1)],
                dim="beta",
                coords="minimal",
                compat="override",
                join="outer",
                combine_attrs="override",
            )
            xr.testing.assert_identical(target.current_source_data(), expected)


def test_saved_legacy_concat_becomes_structured_without_code_approval(
    tmp_path, manager_context
) -> None:
    first = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("y", "x"),
        coords={"y": [0, 1], "x": [0, 1, 2]},
    )
    second = (first + 10).assign_coords(x=[3, 4, 5])
    kwargs = {
        "dim": "x",
        "coords": "minimal",
        "compat": "override",
        "join": "outer",
        "combine_attrs": "override",
    }
    workspace = tmp_path / "legacy-concat.itws"
    with manager_context() as manager:
        for value in (first, second):
            manager.add_imagetool(ImageTool(value, _in_manager=True), show=False)
        input_names = [
            manager._script_input_name_for_node(manager._node_for_target(target))
            for target in (0, 1)
        ]
        code = (
            f"derived = xr.concat([{', '.join(input_names)}], "
            + ", ".join(f"{key}={value!r}" for key, value in kwargs.items())
            + ")"
        )
        target = show_legacy_script_result(
            manager,
            xr.concat([first, second], **kwargs),
            (0, 1),
            operation_label="Concatenate selected ImageTools",
            operation_code=code,
            data_role="source",
        )
        assert target == 2
        _save_legacy_generation(manager, workspace)
        saved = json.loads(
            _current_workspace_payload_attrs(workspace, "2")[
                _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR
            ]
        )
        assert saved["steps"][0]["operation"]["op"] == "script_code"
        assert saved["steps"][0]["operation"]["code"] == code

    reset_saved_code_trust(domain=workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN)
    with manager_context() as manager:
        assert _load_workspace(manager, workspace)
        node = manager._node_for_target(2)
        provenance = node.provenance_spec
        assert provenance is not None
        assert [operation.op for operation in provenance.operations] == ["concat"]
        assert not current_workspace_code_trust_manifest(manager).has_executable_code
        assert (
            manager._workspace_state.code_trust.reason
            == CodeTrustReason.NO_EXECUTABLE_CODE
        )
        assert manager.code_trust_banner.isHidden()
        updated = first + 5
        manager.get_imagetool(0).slicer_area.replace_source_data(updated)
        assert manager._lineage_controller._reload_target(2)
        expected = xr.concat([updated, second], **kwargs)
        xr.testing.assert_identical(node.current_source_data(), expected)
        manager._workspace_controller.saving._save_workspace_document(workspace)
        saved = _current_workspace_manifest(workspace)
        assert _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR not in (
            _current_workspace_payload_attrs(workspace, "2")
        )
        graph = saved["operation_graph"]
        source = graph["entries"][node.uid]["source"]
        calculation = graph["revisions"][source]["calculation"]
        assert graph["calculations"][calculation]["operation"]["op"] == "concat"
        assert not workspace_code_trust_manifest(saved).has_executable_code

    with manager_context() as manager:
        assert _load_workspace(manager, workspace)
        node = manager._node_for_target(2)
        provenance = node.provenance_spec
        assert provenance is not None
        assert [operation.op for operation in provenance.operations] == ["concat"]
        assert not current_workspace_code_trust_manifest(manager).has_executable_code
        assert manager.code_trust_banner.isHidden()
        xr.testing.assert_identical(node.current_source_data(), expected)


@pytest.mark.parametrize(
    "capture",
    [
        "source",
        "typed-child",
        "typed-child-capture",
        "concat-cached",
        "concat-new",
        "concat-replace",
        "console-arithmetic",
        "console-chain",
        "console-copy",
        "console-replace",
        "console-set-item",
        "duplicate",
        "close",
        "reindex",
    ],
)
def test_saved_concat_keeps_trust_after_owned_change(
    qtbot, accept_dialog, tmp_path, manager_context, capture
) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("y", "x"),
        coords={"y": np.arange(3), "x": np.arange(4)},
    )
    workspace = tmp_path / "concat.itws"
    source_code = "derived = derived + 1"
    with manager_context() as manager:
        for offset in (0, 1):
            manager.add_imagetool(
                ImageTool(
                    (data + offset).assign_coords(beta=offset, gamma=offset),
                    _in_manager=True,
                ),
                provenance_spec=full_data(
                    ScriptCodeOperation(label="Offset", code=source_code)
                ),
                replay_source_data=(data + offset - 1).assign_coords(
                    beta=offset, gamma=offset
                ),
                show=False,
            )
        select_tools(manager, [0, 1])
        accept_dialog(
            manager.concat_action.trigger,
            pre_call=lambda dialog: dialog._dim_line.setText("beta"),
        )
        qtbot.wait_until(lambda: manager.ntools == 3)
        controller = manager._workspace_controller
        if capture.startswith("console-"):
            cached = manager._node_for_target(2)
            cached.revision_id_for_role("source")
            cached.revision_id_for_role("displayed")
        elif capture == "close":
            manager.duplicate_imagetool(2)
        controller.saving._save_workspace_document(workspace)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)

        parent = manager._node_for_target(2)
        target = 2
        expected = parent.current_source_data()
        if capture.startswith("typed-child"):
            expected = expected.isel(x=slice(0, 2))
            target = manager.add_imagetool_child(
                ImageTool(expected, _in_manager=True),
                2,
                source_spec=selection(IselOperation(kwargs={"x": slice(0, 2)})),
                show=False,
            )
        elif capture.startswith("concat-"):
            sources = [0, 1]
            if capture == "concat-new":
                sources = [
                    manager.add_imagetool(
                        ImageTool(
                            (data + offset).assign_coords(gamma=offset),
                            _in_manager=True,
                        ),
                        show=False,
                    )
                    for offset in (2, 3)
                ]
            manager.tree_view.clearSelection()
            select_tools(manager, sources)
            target = 1 if capture == "concat-replace" else manager.ntools

            def configure(dialog):
                dialog._dim_line.setText("gamma")
                if capture == "concat-replace":
                    dialog._result_combo.setCurrentIndex(
                        dialog._result_combo.findData(dialog._RESULT_REPLACE)
                    )
                    dialog._replace_target_combo.setCurrentIndex(
                        dialog._replace_target_combo.findData(target)
                    )

            accept_dialog(manager.concat_action.trigger, pre_call=configure)
            expected = manager._node_for_target(target).current_source_data()
        elif capture.startswith("console-"):
            from erlab.interactive.imagetool.manager._console import ToolsNamespace

            tools = ToolsNamespace(manager)
            target = manager.ntools
            if capture == "console-arithmetic":
                expression = tools[2] + 1
                assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
                tools.itool(expression)
                expected = expected + 1
            elif capture == "console-chain":
                intermediate = tools[2] + 1
                expression = intermediate + 1
                assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
                tools.itool(expression)
                expected = expected + 2
            elif capture == "console-replace":
                target = 2
                expression = tools[2] + 1
                assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
                tools[2].data = expression
                expected = expected + 1
            elif capture == "console-set-item":
                target = 2
                tools[2][0, 0, 0] = -1
                expected = expected.copy(deep=True)
                expected.values[0, 0, 0] = -1
            else:
                tools.itool(tools[2])
        elif capture == "duplicate":
            target = manager.duplicate_imagetool(2)
        elif capture == "close":
            manager.remove_imagetool(2)
            target = 3
        elif capture == "reindex":
            manager.remove_imagetool(0)
            manager.reindex()
            target = parent.index
        parent = manager._node_for_target(target)
        revision_id = (
            parent.revision_id_for_role("source")
            if capture in {"source", "typed-child-capture"}
            else None
        )
        controller.saving._save_workspace_document(workspace)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)

    with manager_context() as manager:
        assert _load_workspace(manager, workspace)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
        node = manager._node_for_target(target)
        xr.testing.assert_identical(node.current_source_data(), expected)
        runtime = provenance_code_trust_entries(
            node.provenance_spec,
            location_prefix="runtime",
            input_store=manager._provenance_revisions,
        )
        assert bool(runtime) is (capture != "concat-new")
        assert all(entry.code == source_code for entry in runtime)
        assert node.slicer_area._stored_code_authorizer(runtime) is not None
        if revision_id is not None:
            assert node.revision_id_for_role("source") == revision_id
            controller = manager._workspace_controller
            entries = controller._locate_imagetool_code_trust_entries(
                runtime, node_getter=lambda: node
            )
            assert entries
            signed = current_workspace_code_trust_manifest(manager)
            assert all(entry in signed.entries for entry in entries)
            if capture == "source":
                # The two original scripts own the approval. Concatenating
                # their values cannot introduce a third copy of either script.
                applied = manager._operations.graph.revision(revision_id).producer
                assert {entry.location.split("/")[1] for entry in entries} == {
                    key for _, key in applied.operands
                }
            assert controller.issue_code_execution_capability(entries) is not None


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_saved_missing_concat_reload_keeps_trust(
    qtbot, accept_dialog, tmp_path, manager_context, nested, legacy
) -> None:
    from tests.interactive.imagetool.manager.provenance._common import (
        _manager_replay_file_spec,
    )

    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("y", "x"),
        coords={"y": np.arange(3), "x": np.arange(4)},
    )
    paths = [tmp_path / f"source-{offset}.nc" for offset in (0, 1)]
    inputs = [(data + offset).assign_coords(beta=offset) for offset in (0, 1)]
    workspace = tmp_path / "missing-concat.itws"
    with manager_context() as manager:
        for path, value in zip(paths, inputs, strict=True):
            value.to_netcdf(path, engine="h5netcdf")
            if legacy:
                manager.add_imagetool(
                    ImageTool(value, _in_manager=True),
                    provenance_spec=_manager_replay_file_spec(path),
                    show=False,
                )
                continue
            open_netcdf_scans(qtbot, manager, [path])
        select_tools(manager, [0, 1])
        accept_dialog(
            manager.concat_action.trigger,
            pre_call=lambda dialog: dialog._dim_line.setText("beta"),
        )
        target = 2
        graph = manager._operations.graph
        for index in (0, 1):
            source = graph.source_revision(manager._node_for_target(index).uid)
            assert (graph.revision(source).backing is None) is legacy
        if nested:
            from erlab.interactive.imagetool.manager._console import ToolsNamespace

            tools = ToolsNamespace(manager)
            tools.itool(tools[2] + 1)
            target = 3
        manager._node_for_target(target).revision_id_for_role("source")
        for source in range(target):
            manager.remove_imagetool(source)
        manager._workspace_controller.saving._save_workspace_document(workspace)
        assert not current_workspace_code_trust_manifest(manager).has_executable_code

    for path, value in zip(paths, inputs, strict=True):
        (value + 10).to_netcdf(path, engine="h5netcdf", mode="w")
    expected = xr.concat([value + 10 for value in inputs], dim="beta")
    if nested:
        expected = expected + 1
    with manager_context() as manager:
        assert _load_workspace(manager, workspace)
        assert (
            manager._workspace_state.code_trust.reason
            == CodeTrustReason.NO_EXECUTABLE_CODE
        )
        node = manager._node_for_target(target)
        manager.get_imagetool(target)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(node.uid) == "missing"
        )
        assert manager.code_trust_banner.isHidden()
        manager.show()
        badge_rect, _index = dependency_status_badge(manager, target)
        accept_dialog(
            lambda: click_tree_view_pos(manager.tree_view, badge_rect.center())
        )
        assert document_trust_is_trusted(manager._workspace_state.code_trust)
        assert manager.code_trust_banner.isHidden()
        xr.testing.assert_identical(node.current_source_data(), expected)
        manager._workspace_controller.saving._save_workspace_document(workspace)
        assert not current_workspace_code_trust_manifest(manager).has_executable_code

    with manager_context() as manager:
        assert _load_workspace(manager, workspace)
        assert (
            manager._workspace_state.code_trust.reason
            == CodeTrustReason.NO_EXECUTABLE_CODE
        )
        xr.testing.assert_identical(
            manager._node_for_target(target).current_source_data(), expected
        )


@pytest.mark.parametrize(
    "copy_kind", ["capture", "duplicate", "console", "child", "external-child"]
)
def test_owned_capture_keeps_partial_approval_at_its_source(
    manager_context, copy_kind
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("y", "x"))
    spec = full_data(ScriptCodeOperation(label="Offset", code="derived = derived + 1"))
    with manager_context() as manager:
        for _ in range(2):
            manager.add_imagetool(
                ImageTool(data + 1, _in_manager=True),
                provenance_spec=spec,
                replay_source_data=data,
                show=False,
            )
        controller = manager._workspace_controller
        controller._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        approved = manager._node_for_target(0)
        entries = provenance_code_trust_entries(
            approved.provenance_spec,
            location_prefix=f"nodes/{approved.uid}/provenance",
        )
        with controller.local_code_edit(entries, edited_entries=entries):
            pass

        for source in (0, 1):
            target = source
            if copy_kind == "duplicate":
                target = manager.duplicate_imagetool(source)
            elif copy_kind == "console":
                from erlab.interactive.imagetool.manager._console import ToolsNamespace

                target = manager.ntools
                tools = ToolsNamespace(manager)
                tools.itool(tools[source])
            elif copy_kind == "child":
                target = manager.add_imagetool_child(
                    ImageTool((data + 1).isel(x=slice(0, 2)), _in_manager=True),
                    source,
                    source_spec=selection(IselOperation(kwargs={"x": slice(0, 2)})),
                    show=False,
                )
            elif copy_kind == "external-child":
                imported = ImageTool(data + 1, _in_manager=True)
                imported.set_provenance_spec(
                    manager._node_for_target(source).provenance_spec
                )
                target = manager.add_imagetool_child(imported, source, show=False)
            node = manager._node_for_target(target)
            owner = manager._node_for_target(source)
            if copy_kind in {"console", "child"}:
                # The selection and the console copy both refer to the recorded
                # source. Only that revision owns the script and its approval.
                graph = manager._operations.graph
                assert graph.followed_entries(node.uid) == {owner.uid}
                assert not provenance_code_trust_entries(
                    node.provenance_spec, location_prefix="runtime"
                )
                revision_id = graph.current_revision(owner.uid)
            else:
                revision_id = node.revision_id_for_role("source")
            record = manager._provenance_revisions.get(revision_id)
            assert record is not None
            captured = provenance_code_trust_entries(
                record.provenance_spec,
                location_prefix=f"revisions/{revision_id}/provenance",
            )
            assert captured
            assert (
                controller.issue_code_execution_capability(captured) is not None
            ) is (source == 0 and copy_kind != "external-child")
            runtime = provenance_code_trust_entries(
                node.provenance_spec,
                location_prefix="runtime",
                input_store=manager._provenance_revisions,
            )
            assert runtime
            assert (node.slicer_area._stored_code_authorizer(runtime) is not None) is (
                source == 0 and copy_kind != "external-child"
            )
            original = provenance_code_trust_entries(
                owner.provenance_spec, location_prefix="runtime"
            )
            original_allowed = (
                owner.slicer_area._stored_code_authorizer(original) is not None
            )
            assert original_allowed is (source == 0)
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)


@pytest.mark.parametrize("outcome", ["synchronous", "deferred", "abort"])
def test_signed_tool_input_refresh_publishes_trust_when_applied(
    qtbot, manager_context, outcome
) -> None:
    class _InputTool(_TrustProbeTool):
        pending_data: xr.DataArray | None = None

        def update_inputs(self, inputs):
            if outcome == "synchronous":
                self._data = inputs["data"]
                return None
            self.pending_data = inputs["data"]
            self._defer_source_refresh()
            return False

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        source = manager.add_imagetool(
            ImageTool(data + 1, _in_manager=True),
            provenance_spec=full_data(
                ScriptCodeOperation(label="Offset", code="derived = derived + 1")
            ),
            replay_source_data=data,
            show=False,
        )
        anchor = manager.add_imagetool(ImageTool(data, _in_manager=True), show=False)
        tool = _InputTool(data + 1)
        qtbot.addWidget(tool)
        tool.set_script_inputs(
            (
                ScriptInput(name="data", data_role="source"),
                ScriptInput(name="anchor", data_role="source"),
            ),
            primary_input="data",
        )
        uid = manager.add_childtool(
            tool,
            script_inputs={"data": source, "anchor": anchor},
            parent=anchor,
            show=False,
        )
        manager._remove_imagetool(source)
        controller = manager._workspace_controller
        signed = _document_trust_after_save(
            new_document_trust(),
            current_workspace_code_trust_manifest(manager),
            saved_trusted_lineage=True,
            signature_stored=True,
        )
        controller._set_workspace_code_trust(signed)
        before = manager._provenance_revisions.revision_ids

        updated = manager._operations.update(uid)
        assert updated is (outcome == "synchronous")
        if outcome != "synchronous":
            assert manager._workspace_state.code_trust == signed
            assert manager._provenance_revisions.revision_ids == before
            if outcome == "abort":
                tool.abort_source_refresh()
            else:
                tool._data = tool.pending_data
                tool.finalize_source_refresh()
        with controller.local_provenance_change():
            pass
        assert document_trust_has_trusted_lineage(manager._workspace_state.code_trust)
        xr.testing.assert_identical(tool.tool_data, data + 1)


def test_owned_capture_does_not_commit_failed_code_edit(
    tmp_path, manager_context
) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("y", "x"),
        coords={"y": np.arange(2), "x": np.arange(3)},
    )
    spec = full_data(ScriptCodeOperation(label="Offset", code="derived = derived + 1"))
    workspace = tmp_path / "capture.itws"
    with manager_context() as manager:
        target = manager.add_imagetool(
            ImageTool(data + 1, _in_manager=True),
            provenance_spec=spec,
            replay_source_data=data,
            show=False,
        )
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        previous = manager._workspace_state.code_trust
        assert _trust_uses_saved_signature(previous)
        node = manager._node_for_target(target)
        entries = provenance_code_trust_entries(
            node.provenance_spec, location_prefix=f"{target}/provenance"
        )
        candidate = tuple(
            create_entry(
                entry.feature,
                entry.location,
                "derived = derived + 2",
                entry.context,
            )
            for entry in entries
        )

        def fail_edit() -> None:
            with controller.local_code_edit(
                (*entries, *candidate), edited_entries=candidate
            ):
                node.revision_id_for_role("source")
                raise RuntimeError("cancel edit")

        with pytest.raises(RuntimeError, match="cancel edit"):
            fail_edit()
        assert manager._workspace_state.code_trust == previous
        controller.saving._save_workspace_document(workspace)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)

    with manager_context() as manager:
        assert _load_workspace(manager, workspace)
        trust = manager._workspace_state.code_trust
        assert _trust_uses_saved_signature(trust)
        _trust, capability = issue_complete_execution_capability(trust, candidate)
        assert capability is None
        node = manager._node_for_target(target)
        xr.testing.assert_identical(node.current_source_data(), data + 1)
        runtime = provenance_code_trust_entries(
            node.provenance_spec, location_prefix="runtime"
        )
        assert node.slicer_area._stored_code_authorizer(runtime) is not None


def test_workspace_partial_capability_requires_explicit_graph_request(
    manager_context,
) -> None:
    local_entry = create_entry("test.code", "tools/local/code", "local()")
    external_entry = create_entry(
        "test.code",
        "tools/external/code",
        "external()",
    )

    with manager_context() as manager:
        controller = manager._workspace_controller
        controller._set_workspace_code_trust(
            untrusted_document_trust(
                create_manifest(
                    workspace_trust.WORKSPACE_CODE_TRUST_DOMAIN,
                    workspace_trust.WORKSPACE_CODE_TRUST_POLICY_VERSION,
                    (external_entry,),
                )
            )
        )

        def check_open_transaction() -> None:
            with controller.local_code_edit(
                (local_entry, external_entry),
                edited_entries=(local_entry,),
            ) as partial_capability:
                assert partial_capability is not None
                assert (
                    controller.issue_code_execution_capability(
                        (local_entry, external_entry)
                    )
                    is None
                )
                assert (
                    controller.issue_code_execution_capability(
                        (local_entry, external_entry),
                        allow_partial=True,
                    )
                    is partial_capability
                )
                assert execution_capability_allows(
                    partial_capability,
                    (local_entry,),
                )
                assert not execution_capability_allows(
                    partial_capability,
                    (external_entry,),
                )
                raise RuntimeError("stop test transaction")

        with pytest.raises(RuntimeError, match="stop test transaction"):
            check_open_transaction()


def test_signed_workspace_runs_locally_edited_provenance_without_review(
    qtbot,
    manager_context,
) -> None:
    source = xr.DataArray(np.arange(3.0), dims="x", name="data")
    original = full_data(
        ScriptCodeOperation(label="Offset", code="derived = derived + 1")
    )
    candidate = full_data(
        ScriptCodeOperation(label="Offset", code="derived = derived + 2")
    )
    tool = ImageTool(source + 1)
    qtbot.addWidget(tool)

    with manager_context() as manager:
        manager.add_imagetool(
            tool,
            show=False,
            provenance_spec=original,
            replay_source_data=source,
        )
        manifest = current_workspace_code_trust_manifest(manager)
        signed = _document_trust_after_save(
            new_document_trust(),
            manifest,
            saved_trusted_lineage=True,
            signature_stored=True,
        )
        manager._workspace_controller._set_workspace_code_trust(signed)

        node = manager._node_for_target(0)
        candidate = manager._provenance_revisions.normalize_provenance(
            candidate,
            replay_source_revision_id=node.provenance_spec.replay_inputs[0].revision_id,
        )
        assert candidate is not None
        manager._provenance_edit_controller._validate_and_replace(
            node,
            "display",
            candidate,
        )

        xr.testing.assert_identical(node.current_public_data(), source + 2)
        assert document_trust_has_trusted_lineage(manager._workspace_state.code_trust)
        assert not _trust_uses_saved_signature(manager._workspace_state.code_trust)


def test_local_provenance_edit_does_not_authorize_equal_code_at_another_node(
    qtbot, manager_context
) -> None:
    source = xr.DataArray(np.arange(3.0), dims="x", name="data")
    shared = full_data(
        ScriptCodeOperation(label="Shared", code="derived = derived + 1")
    )
    different = full_data(
        ScriptCodeOperation(label="Different", code="derived = derived + 2")
    )
    first = ImageTool(source + 1)
    second = ImageTool(source + 2)
    qtbot.addWidget(first)
    qtbot.addWidget(second)

    with manager_context() as manager:
        manager.add_imagetool(
            first,
            show=False,
            provenance_spec=shared,
            replay_source_data=source,
        )
        manager.add_imagetool(
            second,
            show=False,
            provenance_spec=different,
            replay_source_data=source,
        )
        manifest = current_workspace_code_trust_manifest(manager)
        manager._workspace_controller._set_workspace_code_trust(
            untrusted_document_trust(manifest)
        )

        second_node = manager._node_for_target(1)
        shared_candidate = manager._provenance_revisions.normalize_provenance(
            shared,
            replay_source_revision_id=second_node.provenance_spec.replay_inputs[
                0
            ].revision_id,
        )
        assert shared_candidate is not None
        manager._provenance_edit_controller._validate_and_replace(
            second_node,
            "display",
            shared_candidate,
        )

        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        assert manager.code_trust_banner.isVisible()
        xr.testing.assert_identical(second_node.current_public_data(), source + 1)
        runtime_entries = provenance_code_trust_entries(
            shared_candidate,
            location_prefix="runtime",
        )
        assert second.slicer_area._stored_code_authorizer is not None
        assert second.slicer_area._stored_code_authorizer(runtime_entries) is not None
        assert first.slicer_area._stored_code_authorizer is not None
        assert first.slicer_area._stored_code_authorizer(runtime_entries) is None

        first_local = full_data(
            ScriptCodeOperation(label="First local", code="derived = derived + 3")
        )
        first_node = manager._node_for_target(0)
        first_local = manager._provenance_revisions.normalize_provenance(
            first_local,
            replay_source_revision_id=first_node.provenance_spec.replay_inputs[
                0
            ].revision_id,
        )
        assert first_local is not None
        manager._provenance_edit_controller._validate_and_replace(
            first_node,
            "display",
            first_local,
        )

        assert not document_trust_has_trusted_lineage(
            manager._workspace_state.code_trust
        )
        assert manager.code_trust_banner.isVisible()
        xr.testing.assert_identical(first_node.current_public_data(), source + 3)


@pytest.mark.parametrize(
    "restore_kind", ["single", "checkpoints", "mixed", "mixed_unapproved"]
)
def test_checkpoint_revert_retains_partial_approval_at_its_owner(
    qtbot, monkeypatch, manager_context, restore_kind: str
) -> None:
    from unittest.mock import patch

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:

        def add(value, spec=None):
            index = manager.add_imagetool(
                ImageTool(value, _in_manager=True),
                provenance_spec=spec,
                show=False,
            )
            return manager._node_for_target(index)

        def offset(node, amount):
            return script(
                ScriptCodeOperation(label="Offset", code=f"derived = data + {amount}"),
                start_label="Calculation",
                active_name="derived",
                primary_input="data",
                script_inputs=(
                    manager._lineage_controller._script_input_for_node(
                        node, name="data"
                    ),
                ),
            )

        source = add(data)
        edited = add(data + 1, offset(source, 1))
        external = add(data + 3, offset(source, 3))
        controller = manager._workspace_controller
        controller._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        editor = manager._provenance_edit_controller
        editor._validate_and_replace(edited, "display", offset(source, 3))
        captured_spec = offset(edited, 10)
        captured_id = captured_spec.script_inputs[0].revision_id
        record = manager._provenance_revisions.get(captured_id)
        assert record is not None
        assert record.provenance_spec is not None
        assert (
            controller.issue_code_execution_capability(
                provenance_code_trust_entries(
                    record.provenance_spec,
                    location_prefix=f"revisions/{captured_id}/provenance",
                )
            )
            is not None
        )
        restored = add(data + 13, captured_spec)
        targets = [restored]
        if restore_kind != "single":
            second_spec = captured_spec
            if restore_kind.startswith("mixed"):
                second_spec = captured_spec.model_copy(
                    update={
                        "script_inputs": (
                            captured_spec.script_inputs[0].model_copy(
                                update={
                                    "revision_id": None,
                                    "resolved_revision_id": None,
                                }
                            ),
                        )
                    }
                )
            if restore_kind == "mixed":
                second = add(data + 1, offset(source, 1))
                editor._validate_and_replace(second, "display", offset(source, 3))
                publish_legacy_result(
                    second, data + 13, second_spec, replay_source_data=None
                )
            else:
                second = add(data + 13, second_spec)
            targets.append(second)
        row = next(
            row
            for row in restored.derivation_display_rows
            if row.on_primary_chain and row.revision_id == captured_id
        )
        rows = [(restored.uid, row)]
        if len(targets) == 2:
            second_row = next(
                other
                for other in targets[1].derivation_display_rows
                if other.script_input_path == row.script_input_path
                and other.replay_ref == row.replay_ref
            )
            rows.append((targets[1].uid, second_row))
        monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
        monkeypatch.setattr(
            editor, "_show_failed", lambda *args: pytest.fail(str(args))
        )
        monkeypatch.setattr(editor, "_show_unavailable", pytest.fail)
        select_tools(manager, list(range(3, 3 + len(targets))))
        manager._update_info()
        graph = manager._operations.graph
        with patch.object(graph, "replay_edit", wraps=graph.replay_edit) as replay:
            editor.revert_rows(rows)

        # One target can use its checkpoint. Only the other needs approval
        # to run the calculation. A refusal must leave both windows alone.
        if restore_kind == "mixed":
            replay.assert_called_once()
            assert replay.call_args.args[0] == targets[1].uid
        else:
            replay.assert_not_called()
        if restore_kind == "mixed_unapproved":
            for target in targets:
                xr.testing.assert_identical(target.current_source_data(), data + 13)
                entries = provenance_code_trust_entries(
                    target.provenance_spec, location_prefix="runtime"
                )
                assert target.slicer_area._stored_code_authorizer(entries) is None
            external_entries = provenance_code_trust_entries(
                external.provenance_spec, location_prefix="runtime"
            )
            assert (
                external.slicer_area._stored_code_authorizer(external_entries) is None
            )
            return

        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        for target in targets:
            xr.testing.assert_identical(target.current_source_data(), data + 3)
            entries = provenance_code_trust_entries(
                target.provenance_spec, location_prefix="runtime"
            )
            assert target.slicer_area._stored_code_authorizer(entries) is not None
        external_entries = provenance_code_trust_entries(
            external.provenance_spec, location_prefix="runtime"
        )
        assert external.slicer_area._stored_code_authorizer(external_entries) is None
        source.slicer_area.replace_source_data(data + 10)
        for index, target in enumerate(targets, start=3):
            assert manager._lineage_controller._reload_target(index)
            xr.testing.assert_identical(target.current_source_data(), data + 13)
        assert external.slicer_area._stored_code_authorizer(external_entries) is None
        assert not manager._lineage_controller._reload_target(2)
        xr.testing.assert_identical(external.current_source_data(), data + 3)


@pytest.mark.parametrize("trust_mode", ["imported", "signature", "untrusted"])
def test_mixed_checkpoint_revert_preserves_code_ownership(
    qtbot, monkeypatch, tmp_path, manager_context, trust_mode: str
) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [0, 1], "y": [0, 1, 2]},
    )
    with manager_context() as manager:

        def add(value, spec=None):
            index = manager.add_imagetool(
                ImageTool(value, _in_manager=True),
                provenance_spec=spec,
                show=False,
            )
            return manager._node_for_target(index)

        def plus_one(node):
            return script(
                ScriptCodeOperation(label="Add one", code="derived = data + 1"),
                start_label="Calculation",
                active_name="derived",
                primary_input="data",
                script_inputs=(
                    manager._lineage_controller._script_input_for_node(
                        node, name="data"
                    ),
                ),
            )

        source = add(data)
        derived = add(data + 1, plus_one(source))
        captured_spec = plus_one(derived)
        add(data + 2, captured_spec)
        legacy_spec = captured_spec.model_copy(
            update={
                "script_inputs": (
                    captured_spec.script_inputs[0].model_copy(
                        update={"revision_id": None, "resolved_revision_id": None}
                    ),
                )
            }
        )
        add(data + 2, legacy_spec)
        workspace = tmp_path / "mixed-history.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=False, associate=False, mark_dirty=True, select=False
        )
        manager.get_imagetool(4).slicer_area.replace_source_data(data + 10)
        captured = manager._node_for_target(6)
        replayed = manager._node_for_target(7)
        captured_id = manager._node_for_target(5).current_revision_id
        assert captured_id is not None
        captured_row = next(
            row
            for row in captured.derivation_display_rows
            if row.on_primary_chain and row.revision_id == captured_id
        )
        replayed_row = next(
            row
            for row in replayed.derivation_display_rows
            if row.script_input_path == (0,)
            and row.replay_ref == captured_row.replay_ref
        )
        assert replayed_row.revision_id is None
        manifest = current_workspace_code_trust_manifest(manager)
        if trust_mode == "signature":
            trust = _document_trust_after_save(
                new_document_trust(),
                manifest,
                saved_trusted_lineage=True,
                signature_stored=True,
            )
            controller._set_workspace_code_trust(trust)
        elif trust_mode == "untrusted":
            controller._set_workspace_code_trust(untrusted_document_trust(manifest))
        else:
            assert document_trust_is_trusted(manager._workspace_state.code_trust)
        editor = manager._provenance_edit_controller
        monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
        failures = []
        monkeypatch.setattr(editor, "_show_failed", lambda *args: failures.append(args))
        monkeypatch.setattr(editor, "_show_unavailable", pytest.fail)
        select_tools(manager, [6, 7])
        manager._update_info()
        editor.revert_rows(((captured.uid, captured_row), (replayed.uid, replayed_row)))
        if trust_mode != "untrusted":
            assert failures == []
            xr.testing.assert_identical(captured.current_source_data(), data + 1)
            xr.testing.assert_identical(replayed.current_source_data(), data + 1)
            assert document_trust_has_trusted_lineage(
                manager._workspace_state.code_trust
            )
            assert manager._lineage_controller._reload_target(6)
            xr.testing.assert_identical(captured.current_source_data(), data + 11)
            return

        assert failures
        xr.testing.assert_identical(captured.current_source_data(), data + 2)
        xr.testing.assert_identical(replayed.current_source_data(), data + 2)
        manager.tree_view.clearSelection()
        select_tools(manager, [6])
        manager._update_info()
        editor.revert_row(captured_row)
        xr.testing.assert_identical(captured.current_source_data(), data + 1)
        candidate = editor._display_spec_for_row(replayed, replayed_row)
        assert candidate is not None
        candidate = candidate.model_copy(
            update={
                "steps": (
                    ReplayStep(
                        operation=ScriptCodeOperation(
                            label="Add two", code="derived = data + 2"
                        )
                    ),
                )
            }
        )
        editor._validate_and_replace(replayed, "display", candidate)
        xr.testing.assert_identical(replayed.current_source_data(), data + 2)
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        runtime_entries = provenance_code_trust_entries(
            candidate, location_prefix="runtime"
        )
        assert replayed.slicer_area._stored_code_authorizer(runtime_entries) is not None
        captured_entries = provenance_code_trust_entries(
            captured.provenance_spec, location_prefix="runtime"
        )
        assert captured.slicer_area._stored_code_authorizer(captured_entries) is None
        assert not manager._lineage_controller._reload_target(6)
        xr.testing.assert_identical(captured.current_source_data(), data + 1)


def test_local_source_provenance_edit_owns_source_and_display_locations(
    qtbot, manager_context
) -> None:
    source = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("y", "x"),
        name="data",
    )
    shared = _model_fit_source_spec()
    different_operation = _model_fit_operation().model_copy(
        update={
            "parameters": {
                "c0": _ModelFitParameterSpec(value=0.0),
                "c1": _ModelFitParameterSpec(expr="3 * c0"),
            }
        }
    )
    different = full_data(different_operation)
    external = ImageTool(source)
    parent = ImageTool(source)
    child = ImageTool(source)
    for tool in (external, parent, child):
        qtbot.addWidget(tool)

    with manager_context() as manager:
        manager.add_imagetool(
            external,
            show=False,
            provenance_spec=shared,
            replay_source_data=source,
        )
        manager.add_imagetool(parent, show=False)
        child_uid = manager.add_imagetool_child(
            child,
            1,
            show=False,
            source_spec=different,
        )
        manager._workspace_controller._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )

        child_node = manager._child_node(child_uid)
        manager._provenance_edit_controller._validate_and_replace(
            child_node,
            "source",
            shared,
        )

        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        runtime_entries = provenance_code_trust_entries(
            shared,
            location_prefix="runtime",
        )
        assert child.slicer_area._stored_code_authorizer is not None
        assert child.slicer_area._stored_code_authorizer(runtime_entries) is not None
        assert external.slicer_area._stored_code_authorizer is not None
        assert external.slicer_area._stored_code_authorizer(runtime_entries) is None


def test_workspace_host_merges_added_tool_trust(qtbot, manager_context) -> None:
    data = xr.DataArray(np.arange(3.0), dims="x", name="data")
    recipe = FigureRecipeState(
        operations=(
            FigureOperationState.custom(label="custom", code="ax.set_title('code')"),
        )
    )
    tool = FigureComposerTool(data, recipe=recipe)
    qtbot.addWidget(tool)
    tool.set_document_trust(untrusted_document_trust(), notify=False)

    with manager_context() as manager:
        manager.add_figuretool(tool, show=False)

        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        assert not document_trust_has_trusted_lineage(tool._document_trust)
        assert current_workspace_code_trust_manifest(manager).has_executable_code


@pytest.mark.parametrize(
    "local_first", [False, True], ids=["external-first", "local-first"]
)
def test_local_figure_keeps_exact_local_ownership(
    qtbot, manager_context, local_first
) -> None:
    data = xr.DataArray(np.arange(3.0), dims="x", name="data")
    recipe = FigureRecipeState(
        operations=(
            FigureOperationState.custom(label="custom", code="ax.set_title('same')"),
        )
    )
    external = FigureComposerTool(data, recipe=recipe)
    local = FigureComposerTool(data, recipe=recipe)
    qtbot.addWidget(external)
    qtbot.addWidget(local)
    external_manifest = external._current_code_trust_manifest()
    assert external_manifest is not None
    external.set_document_trust(
        untrusted_document_trust(external_manifest), notify=False
    )

    with manager_context() as manager:
        for tool in (local, external) if local_first else (external, local):
            manager.add_figuretool(tool, show=False)

        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        assert manager.code_trust_banner.isVisible()
        figure_rendering._render_into_figure(
            external, external.figure, sync_visible=False
        )
        figure_rendering._render_into_figure(local, local.figure, sync_visible=False)
        assert external.figure.axes[0].get_title() == ""
        assert local.figure.axes[0].get_title() == "same"


def test_local_edit_does_not_authorize_equal_code_at_another_node_location(
    qtbot, manager_context
) -> None:
    data = xr.DataArray(np.arange(3.0), dims="x", name="data")
    first = FigureComposerTool(
        data,
        recipe=FigureRecipeState(
            operations=(
                FigureOperationState.custom(
                    label="first", code="ax.set_title('shared')"
                ),
            )
        ),
    )
    second = FigureComposerTool(
        data,
        recipe=FigureRecipeState(
            operations=(
                FigureOperationState.custom(
                    label="second", code="ax.set_title('external second')"
                ),
            )
        ),
    )
    qtbot.addWidget(first)
    qtbot.addWidget(second)
    for tool in (first, second):
        manifest = tool._current_code_trust_manifest()
        assert manifest is not None
        tool.set_document_trust(untrusted_document_trust(manifest), notify=False)

    with manager_context() as manager:
        manager.add_figuretool(first, show=False)
        manager.add_figuretool(second, show=False)
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)

        second.tool_status = second.tool_status.model_copy(
            update={
                "operations": (
                    FigureOperationState.custom(
                        label="second", code="ax.set_title('shared')"
                    ),
                )
            }
        )

        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        assert manager.code_trust_banner.isVisible()
        qtbot.waitUntil(
            lambda: second.figure.axes[0].get_title() == "shared", timeout=1000
        )
        figure_rendering._render_into_figure(first, first.figure, sync_visible=False)
        assert first.figure.axes[0].get_title() == ""
        first_manifest = first._current_code_trust_manifest()
        assert first_manifest is not None
        assert (
            manager._workspace_controller.issue_code_execution_capability(
                first_manifest.entries
            )
            is None
        )

        first.tool_status = first.tool_status.model_copy(
            update={
                "operations": (
                    FigureOperationState.custom(
                        label="first", code="ax.set_title('local first')"
                    ),
                )
            }
        )

        assert document_trust_has_trusted_lineage(manager._workspace_state.code_trust)
        assert not manager.code_trust_banner.isVisible()
        qtbot.waitUntil(
            lambda: first.figure.axes[0].get_title() == "local first", timeout=1000
        )
        qtbot.waitUntil(
            lambda: second.figure.axes[0].get_title() == "shared", timeout=1000
        )


def test_workspace_host_merges_added_imagetool_trust(qtbot, manager_context) -> None:
    restored = _restore_imagetool(qtbot, state=_serialized_imagetool_state())

    assert restored.slicer_area._load_func is None
    with manager_context() as manager:
        manager.add_imagetool(restored, show=False)

        assert document_trust_is_trusted(manager._workspace_state.code_trust)
        assert restored.slicer_area._load_func is None
        manifest = current_workspace_code_trust_manifest(manager)
        assert not manifest.has_executable_code


@pytest.mark.parametrize("attachment", ["root", "child"])
def test_workspace_host_imports_standalone_executable_provenance_as_external(
    qtbot, manager_context, attachment: str
) -> None:
    provenance = _script_source(
        "import os\nderived = data + int(os.path.exists(os.devnull))"
    )
    restored = _restore_imagetool(
        qtbot, attrs={"itool_provenance_spec": provenance.model_dump_json()}
    )

    with manager_context() as manager:
        if attachment == "root":
            target = manager.add_imagetool(restored, show=False)
        else:
            parent = ImageTool(xr.DataArray(np.arange(3.0), dims="x"))
            qtbot.addWidget(parent)
            manager.add_imagetool(parent, show=False)
            target = manager.add_imagetool_child(restored, 0, show=False)

        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        assert restored.provenance_spec == provenance
        assert manager._node_for_target(target).displayed_provenance_spec == provenance
        manifest = current_workspace_code_trust_manifest(manager)
        workspace = manager._workspace_controller
        assert workspace.issue_code_execution_capability(manifest.entries) is None
    assert [entry.feature for entry in manifest.entries] == [
        "erlab.provenance.script-code"
    ]


def test_current_workspace_manifest_includes_imagetool_live_source_code(
    qtbot,
    manager_context,
) -> None:
    data = xr.DataArray(np.arange(4.0), dims="x", coords={"x": np.arange(4.0)})
    root = ImageTool(data)
    child = ImageTool(data)
    qtbot.addWidget(root)
    qtbot.addWidget(child)

    with manager_context() as manager:
        manager.add_imagetool(root, show=False)
        manager.add_imagetool_child(
            child,
            0,
            show=False,
            source_spec=_model_fit_source_spec(),
            source_state="stale",
        )

        assert document_trust_is_trusted(manager._workspace_state.code_trust)
        manifest = current_workspace_code_trust_manifest(manager)

    source_entries = [
        entry for entry in manifest.entries if "/source/provenance/" in entry.location
    ]
    assert [entry.code for entry in source_entries] == ["2 * c0"]


def test_workspace_host_retains_tool_payload_verification_failure(
    qtbot, manager_context
) -> None:
    data = xr.DataArray(np.arange(3.0), dims="x", name="data")
    with manager_context() as manager:
        manager.add_imagetool(ImageTool(data), show=False)
        tool = _TrustProbeTool(data)
        qtbot.addWidget(tool)
        tool.set_document_trust(untrusted_document_trust(), notify=False)

        manager._workspace_state.code_trust = trusted_location_document_trust()
        add_source_childtool(manager, tool, 0, show=False)

        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        assert not document_trust_is_trusted(tool._current_document_trust())
        assert not document_trust_has_trusted_lineage(tool._document_trust)


def test_workspace_approval_persists_and_restores_figure_execution(
    qtbot, tmp_path, manager_context, monkeypatch
) -> None:
    reset_saved_code_trust(domain="erlab.workspace")
    workspace_path = tmp_path / "code-trust.itws"
    data = xr.DataArray(np.arange(3.0), dims="x", name="data")
    recipe = FigureRecipeState(
        sources=(FigureSourceState(name="data", label="data"),),
        operations=(
            FigureOperationState.custom(label="custom", code="ax.set_title('trusted')"),
        ),
        primary_source="data",
    )

    with manager_context() as manager:
        figure_uid = manager.add_figuretool(
            FigureComposerTool(data, recipe=recipe), show=False
        )
        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
        assert _trust_uses_saved_signature(
            load_document_trust(current_workspace_code_trust_manifest(manager))
        )

    reset_saved_code_trust(domain="erlab.workspace")
    with manager_context() as manager:
        manager.add_figuretool(FigureComposerTool(data), show=False)
        assert _load_workspace(manager, workspace_path, replace=False)
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        untrusted_copy = tmp_path / "untrusted-copy.itws"
        manager._workspace_controller.saving._save_workspace_document(untrusted_copy)
        assert not _trust_uses_saved_signature(
            load_document_trust(current_workspace_code_trust_manifest(manager))
        )

    with manager_context() as manager:
        assert _load_workspace(manager, workspace_path)
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
        assert not manager.code_trust_banner.isHidden()
        node = manager._child_node(figure_uid)
        assert node.materialize_pending_workspace_payload()
        tool = node.tool_window
        assert isinstance(tool, FigureComposerTool)
        figure_rendering._render_into_figure(tool, tool.figure, sync_visible=False)
        assert tool.figure.axes[0].get_title() == ""

        monkeypatch.setattr(
            "erlab.interactive.imagetool.manager._workspace._controller."
            "confirm_code_trust",
            lambda *_args, **_kwargs: True,
        )
        manager._workspace_controller.review_and_approve_workspace_code_trust()
        qtbot.waitUntil(
            lambda: tool.figure.axes[0].get_title() == "trusted", timeout=1000
        )
        manager._workspace_controller.saving._save_workspace_document(workspace_path)

    with manager_context() as manager:
        assert _load_workspace(manager, workspace_path)
        assert _trust_uses_saved_signature(manager._workspace_state.code_trust)
        signed = manager._workspace_state.code_trust
        node = manager._child_node(figure_uid)
        assert node.materialize_pending_workspace_payload()
        assert manager._workspace_state.code_trust == signed


def test_workspace_save_uses_snapshot_trust_without_overwriting_current_state(
    tmp_path, manager_context
) -> None:
    reset_saved_code_trust(domain="erlab.workspace")
    untrusted_snapshot = _workspace_manifest(
        "ax.plot([1])", workspace_id="untrusted-snapshot"
    )
    trusted_snapshot = _workspace_manifest(
        "ax.plot([2])", workspace_id="trusted-snapshot"
    )

    with manager_context() as manager:
        controller = manager._workspace_controller
        manager._workspace_state.code_trust = new_document_trust()

        controller._record_saved_workspace_code_trust(
            untrusted_snapshot,
            trusted_lineage=False,
            current_document=True,
        )

        untrusted_manifest = workspace_code_trust_manifest(untrusted_snapshot)
        assert not _trust_uses_saved_signature(load_document_trust(untrusted_manifest))
        assert document_trust_is_trusted(manager._workspace_state.code_trust)

        manager._workspace_state.code_trust = untrusted_document_trust()
        snapshot = controller.saving._workspace_generation_save_snapshot(
            manager._workspace_state.dirty_generation,
            fname=tmp_path / "snapshot.itws",
        )
        try:
            assert not snapshot.trusted_lineage
        finally:
            snapshot.close()
        controller._record_saved_workspace_code_trust(
            trusted_snapshot,
            trusted_lineage=True,
            current_document=False,
        )

        assert _trust_uses_saved_signature(
            load_document_trust(workspace_code_trust_manifest(trusted_snapshot))
        )
        assert not document_trust_is_trusted(manager._workspace_state.code_trust)
