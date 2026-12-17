import contextlib
import json
import pathlib
import types
import typing
from collections.abc import Callable, Sequence

import lmfit
import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtWidgets

import erlab
import erlab.interactive.imagetool.dialogs as imagetool_dialogs
import erlab.interactive.imagetool.manager._details_panel as manager_details_panel
import erlab.interactive.imagetool.manager._workspace._format as workspace_format
import erlab.interactive.utils
from erlab._provenance._files import _register_local_callable_loader
from erlab._provenance._model import (
    FileLoadSource,
    FileReplayCall,
    ReplayStep,
    ScriptInput,
    ScriptInputDataRole,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    file_load,
    full_data,
    recipe,
)
from erlab.interactive._code_trust import issue_execution_capability, new_document_trust
from erlab.interactive._fit2d import Fit2DTool
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.dialogs import SelectionDialog
from erlab.interactive.imagetool.manager._lineage import _InputResolutionPlan
from erlab.interactive.imagetool.manager._operation_graph import _ManagedOperations
from erlab.interactive.imagetool.manager._provenance_edit import (
    _controller as provenance_edit_controller,
)
from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevisionStore
from erlab.interactive.imagetool.manager._widgets import _ProvenanceReplayResult
from tests.interactive.imagetool.manager.helpers import (
    legacy_script_inputs,
    select_tools,
)
from tests.interactive.imagetool.manager.workspace._support import (
    _current_workspace_manifest,
    _publish_workspace_manifest,
)

_register_local_callable_loader(xr.load_dataarray)


def _authorize_execution(entries: tuple[typing.Any, ...]) -> object:
    _trust, capability = issue_execution_capability(new_document_trust(), entries)
    if capability is None:  # pragma: no cover - local trust always issues one.
        raise RuntimeError("Could not issue test execution capability")
    return capability


@contextlib.contextmanager
def _authorize_local_edit(
    entries: tuple[typing.Any, ...],
    *,
    edited_entries: tuple[typing.Any, ...],
    **_kwargs: typing.Any,
):
    del edited_entries
    yield _authorize_execution(entries)


def _set_saved_window_history(manifest, uid, history):
    """Give a window an explicit history or leave it without one."""
    entry = next(node for node in manifest["nodes"] if node["uid"] == uid)
    entry.pop("history_from_source", None)
    attrs = workspace_format._restore_workspace_manifest_attrs(entry["payload_attrs"])
    workspace_format._set_imagetool_provenance_attrs(attrs, history)
    entry["payload_attrs"] = workspace_format._workspace_manifest_attrs(attrs)


def _reopen_history(sender, result, workspace, *, omit_all=False, omit_revision=None):
    """Remove compatibility descriptions from the saved file before reopening it."""
    sender.get_imagetool(result).hide()
    controller = sender._workspace_controller
    controller.saving._save_workspace_document(workspace)
    if omit_all or omit_revision is not None:
        manifest = _current_workspace_manifest(workspace)
        if omit_all:
            _set_saved_window_history(
                manifest, sender._node_for_target(result).uid, None
            )
            for entry in manifest["nodes"]:
                entry.pop("history_from_source", None)
        for record in manifest["provenance_revisions"]:
            if omit_all or record["revision_id"] == omit_revision:
                record["provenance_spec"] = None
        _publish_workspace_manifest(workspace, manifest)
    assert controller.loading._load_workspace_file(
        workspace, replace=True, associate=True, mark_dirty=False, select=False
    )
    node = sender._node_for_target(result)
    sender.tree_view.clearSelection()
    select_tools(sender, [node.index])
    sender._update_info()
    return node


def _legacy_two_input_spec(
    manager,
    targets: Sequence[int | str],
    operation: ToolProvenanceOperation,
    *,
    active_name: str,
    input_names: tuple[str, str],
    detached_input_uid: str | None = None,
    data_role: ScriptInputDataRole = "displayed",
) -> ToolProvenanceSpec:
    """Construct a saved Shift or interpolation from before graph submission."""
    (slot,) = operation.input_slots()
    return recipe(
        ReplayStep(operation=operation, input_bindings={slot: input_names[1]}),
        start_label=operation.derivation_label(),
        active_name=active_name,
        script_inputs=legacy_script_inputs(
            manager,
            targets,
            detached_input_uid=detached_input_uid,
            data_role=data_role,
            input_names=input_names,
        ),
        primary_input=input_names[0],
    )


def _manager_provenance_file_spec(path: pathlib.Path):
    return file_load(
        start_label="Load source",
        seed_code=f"derived = xr.load_dataarray({str(path)!r})",
        file_load_source=FileLoadSource(
            path=str(path),
            loader_label="xarray.load_dataarray",
            loader_text="xarray.load_dataarray",
            kwargs_text="",
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                selected_index=0,
            ),
        ),
    )


def _manager_replay_file_spec(
    path: pathlib.Path,
    *operations: ToolProvenanceOperation,
) -> ToolProvenanceSpec:
    spec = file_load(
        start_label=f"Load data from file {path.name!r}",
        seed_code=(
            "import xarray\n\n"
            f"derived = xarray.load_dataarray({str(path)!r}, engine='h5netcdf')"
        ),
        file_load_source=FileLoadSource(
            path=str(path),
            loader_label="Load Function",
            loader_text="xarray.load_dataarray",
            kwargs_text="engine='h5netcdf'",
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                kwargs={"engine": "h5netcdf"},
                selected_index=0,
            ),
        ),
    )
    if operations:
        spec = spec.append_replay_stage(full_data(*operations))
    return spec


def _add_file_replay_tool(
    manager: erlab.interactive.imagetool.manager.ImageToolManager,
    data: xr.DataArray,
    spec: ToolProvenanceSpec,
) -> erlab.interactive.imagetool.ImageTool:
    tool = itool(data, manager=False, execute=False)
    assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
    manager.add_imagetool(tool, show=False, provenance_spec=spec)
    return tool


def _set_combo_data(combo: QtWidgets.QComboBox, data: object) -> None:
    index = combo.findData(data, QtCore.Qt.ItemDataRole.UserRole)
    assert index >= 0
    combo.setCurrentIndex(index)


def _selection_dialog_row(dialog: QtWidgets.QDialog, dim: str) -> typing.Any:
    assert isinstance(dialog, SelectionDialog)
    row = next(row for row in dialog.rows if row.dim == dim)
    row.use_check.setChecked(True)
    return row


def _set_selection_point(
    dialog: QtWidgets.QDialog,
    *,
    dim: str,
    method: str,
    value: float,
) -> None:
    row = _selection_dialog_row(dialog, dim)
    _set_combo_data(row.method_combo, method)
    _set_combo_data(row.kind_combo, "point")
    row.value_start_spin.setValue(value)


def _set_selection_range(
    dialog: QtWidgets.QDialog,
    *,
    dim: str,
    method: str,
    start: float,
    stop: float,
) -> None:
    row = _selection_dialog_row(dialog, dim)
    _set_combo_data(row.method_combo, method)
    _set_combo_data(row.kind_combo, "range")
    row.value_start_spin.setValue(start)
    row.value_stop_spin.setValue(stop)


def _set_aggregate(
    dialog: QtWidgets.QDialog,
    *,
    dims: tuple[str, ...],
    func: str,
) -> None:
    assert isinstance(dialog, imagetool_dialogs.AggregateDialog)
    for dim, check in dialog.dim_checks.items():
        check.setChecked(dim in dims)
    _set_combo_data(dialog.reducer_combo, func)


def _provenance_paste_test_data(name: str = "data") -> xr.DataArray:
    return xr.DataArray(
        np.arange(3 * 4 * 5, dtype=float).reshape(3, 4, 5),
        dims=("x", "y", "z"),
        coords={"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0, 3.0]},
        name=name,
    )


def _set_provenance_steps_clipboard(
    operations: tuple[ToolProvenanceOperation, ...],
    *,
    active_name: str = "derived",
) -> None:
    payload_text = json.dumps(
        {
            "type": manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE,
            "version": (
                manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_VERSION
            ),
            "provenance_spec": {
                "kind": "script",
                "start_label": "Apply selected provenance steps",
                "active_name": active_name,
                "steps": [
                    ReplayStep(operation=operation).model_dump(mode="json")
                    for operation in operations
                ],
            },
            "source_manager_id": None,
        },
        separators=(",", ":"),
    )
    mime_data = QtCore.QMimeData()
    mime_data.setData(
        manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME,
        payload_text.encode("utf-8"),
    )
    QtWidgets.QApplication.clipboard().setMimeData(mime_data)


def _fit2d_param_result_dataset(
    model: lmfit.Model, params: lmfit.Parameters
) -> xr.Dataset:
    params = params.copy()
    result = lmfit.model.ModelResult(
        model,
        params,
        data=np.zeros(3),
        fcn_args=(np.arange(3, dtype=float),),
        max_nfev=1,
    )
    result.params = params.copy()
    result.nfev = 1
    return xr.Dataset({"modelfit_results": xr.DataArray(result, dims=())})


def _seed_fit2d_param_results(
    child: Fit2DTool, params_list: list[lmfit.Parameters]
) -> None:
    child._params_full = [params.copy() for params in params_list]
    child._result_ds_full = [
        _fit2d_param_result_dataset(child._model, params) for params in params_list
    ]
    child._fit_is_current = True
    child._update_full_fit_saveable()
    child._update_param_plot_options()


def _fake_edit_controller(
    node: typing.Any | None = None,
    *,
    parent: typing.Any | None = None,
    nodes: dict[str, typing.Any] | None = None,
    metadata_uid: str | None = None,
    selected_targets: tuple[str, ...] = (),
    script_input_unavailable_reason: Callable[..., str | None] | None = None,
) -> provenance_edit_controller._ProvenanceEditController:
    graph_nodes = (
        nodes if nodes is not None else ({} if node is None else {"node": node})
    )
    if metadata_uid is None:
        metadata_uid = "node" if node is not None else None

    def _parent_node(_node: typing.Any) -> typing.Any:
        if parent is None:
            raise RuntimeError("missing parent")
        return parent

    revisions = _ProvenanceRevisionStore()

    def input_resolution_plan(
        inputs: Sequence[ScriptInput],
        *,
        target_node_uid: str | None = None,
        **kwargs: typing.Any,
    ) -> _InputResolutionPlan:
        reason = (
            None
            if script_input_unavailable_reason is None
            else script_input_unavailable_reason(
                inputs, target_node_uid=target_node_uid, **kwargs
            )
        )
        return _InputResolutionPlan(
            target_node_uid, tuple(inputs), (), frozenset(), reason
        )

    lineage_controller = types.SimpleNamespace(
        _has_recorded_script_input=lambda item: (
            item.revision_id is not None and revisions.has_data(item.revision_id)
        ),
        _input_resolution_plan=input_resolution_plan,
        _rebuild_script_provenance=lambda spec, **_kwargs: _ProvenanceReplayResult(
            data=xr.DataArray([1.0], dims=("x",)),
            provenance_spec=spec,
        ),
        _apply_provenance=lambda spec, data, **kwargs: spec.apply(
            data,
            authorization=kwargs.get("authorization"),
        ),
        _authorize_provenance_execution=(
            lambda entries, **_kwargs: _authorize_execution(entries)
        ),
    )
    manager = QtWidgets.QWidget()
    manager.__dict__.update(
        _metadata_node_uid=metadata_uid,
        _operations=_ManagedOperations(typing.cast("typing.Any", manager), revisions),
        _provenance_revisions=revisions,
        _tool_graph=types.SimpleNamespace(nodes=graph_nodes),
        _selected_imagetool_targets=lambda: selected_targets,
        _node_for_target=lambda target: graph_nodes[target],
        _parent_node=_parent_node,
        _available_file_loaders=erlab.interactive.utils.file_loaders,
        _extensions=types.SimpleNamespace(
            replay_loader=lambda *_args, **_kwargs: pytest.fail(
                "built-in provenance must not use extension loader execution"
            ),
            execution=types.SimpleNamespace(
                run_operation=lambda *_args, **_kwargs: pytest.fail(
                    "built-in provenance must not use extension execution"
                ),
                capture_replay_sources=lambda: contextlib.nullcontext(
                    types.SimpleNamespace(
                        require_current_for_publication=lambda: None,
                        publish=lambda: None,
                    )
                ),
            ),
        ),
        _workspace_controller=types.SimpleNamespace(
            local_code_edit=_authorize_local_edit,
            saving=types.SimpleNamespace(
                _workspace_node_path_for_node=lambda current: f"nodes/{current.uid}"
            ),
        ),
        _lineage_controller=lineage_controller,
        _update_info=lambda **_kwargs: None,
        _workspace_ui_refresh_context=contextlib.nullcontext,
        _sigDataReplaced=types.SimpleNamespace(emit=lambda: None),
    )
    return provenance_edit_controller._ProvenanceEditController(
        typing.cast("typing.Any", manager)
    )


def _fake_edit_node(
    spec: ToolProvenanceSpec | None,
    *,
    uid: str = "node",
    display_text: str = "Node",
    source_spec: ToolProvenanceSpec | None = None,
    source_display_spec: ToolProvenanceSpec | None = None,
    parent_uid: str | None = None,
    active_filter: ToolProvenanceOperation | None = None,
) -> types.SimpleNamespace:
    node = types.SimpleNamespace(
        uid=uid,
        display_text=display_text,
        is_imagetool=True,
        imagetool=object(),
        pending_workspace_memory_payload=None,
        parent_uid=parent_uid,
        snapshot_token=f"{uid}-snapshot",
        tool_window=None,
        _derivation_display_rows_cache=None,
        _provenance_revision=0,
        _derivation_display_rows_generation=0,
        _derivation_display_rows_lineage_generation=(0,),
        provenance_revision=0,
        current_revision_id=None,
        revision_id_for_role=lambda _role, *, rollback=None: None,
        _suspend_snapshot_updates=contextlib.nullcontext,
        replay_source_data=None,
        has_replay_source=False,
        source_spec=source_spec,
        displayed_provenance_spec=spec,
        passive_displayed_provenance_spec=spec,
        displayed_source_spec=source_display_spec,
        source_auto_update=True,
        materialize_pending_workspace_payload=lambda: True,
        slicer_area=types.SimpleNamespace(
            _accepted_filter_provenance_operation=active_filter,
            _filter_operation_result_for_replacement=lambda data, operation: (
                operation.apply(data)
            ),
        ),
    )
    node.resolved_replay_source_data = lambda: node.replay_source_data
    node.slicer_area._display_filter_steps = lambda: (
        (node.slicer_area._accepted_filter_provenance_operation,)
        if node.slicer_area._accepted_filter_provenance_operation is not None
        else ()
    )
    return node
