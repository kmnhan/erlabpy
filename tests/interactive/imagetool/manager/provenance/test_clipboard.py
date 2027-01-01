import ast
import json
import pathlib
import types
import typing
import uuid
from collections.abc import Callable, Sequence

import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive.imagetool.manager._details_panel as manager_details_panel
import erlab.interactive.imagetool.manager._widgets as manager_widgets
import erlab.interactive.imagetool.manager._wrapper as manager_wrapper
from erlab._provenance import Follow, ProvenanceGraph, Recipe, _kspace_conversion
from erlab._provenance._document import SelectedSteps
from erlab._provenance._execution import (
    replay_file_provenance,
    replay_script_provenance,
)
from erlab._provenance._model import (
    DerivationEntry,
    ReplayStep,
    ScriptInput,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _ProvenanceDisplayRow,
    _ProvenanceStepRef,
    full_data,
    operation_group_range,
    script,
    stamp_operation_group,
    strip_operation_groups,
)
from erlab._provenance._operations import (
    AffineCoordOperation,
    AssignAttrsOperation,
    BoxcarFilterOperation,
    CoarsenOperation,
    ConcatOperation,
    DivideByCoordOperation,
    ExtensionRoutineOperation,
    GaussianFilterOperation,
    InterpolationFromInputOperation,
    IselOperation,
    KspaceConvertOperation,
    KspaceSetNormalOperation,
    KspaceWorkFunctionOperation,
    NormalizeOperation,
    PythonOperation,
    QSelAggregationOperation,
    RenameOperation,
    ScriptCodeOperation,
    ShiftFromInputOperation,
    SortByOperation,
    SwapDimsOperation,
    ThinOperation,
    TransposeOperation,
)
from erlab._provenance._records import (
    DeclaredInput,
    DisplayFilter,
    script_input_declarations,
)
from erlab._provenance._replay import SelectedProvenanceScope, selected_provenance_code
from erlab._provenance._revisions import _ProvenanceRevisionStore
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager import replace_data
from erlab.interactive.imagetool.manager._console import ToolsNamespace
from erlab.interactive.imagetool.manager._operation_graph import _ManagedOperations
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    metadata_derivation_texts,
    metadata_items,
    open_netcdf_scans,
    publish_legacy_result,
    select_calculations,
    select_child_tool,
    select_metadata_items,
    select_metadata_rows,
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
    _manager_replay_file_spec,
    _provenance_paste_test_data,
    _reopen_history,
    _set_provenance_steps_clipboard,
)


@pytest.fixture
def approve_pasted_code(monkeypatch):
    from erlab.interactive._code_trust import _ui

    monkeypatch.setattr(_ui, "confirm_code_trust", lambda *_args, **_kwargs: True)


@pytest.fixture
def derivation_panel(qtbot, monkeypatch):
    def make_panel(
        *,
        can_edit_row: Callable[[_ProvenanceDisplayRow], tuple[bool, str]] | None = None,
        graph: types.SimpleNamespace | None = None,
        spec: ToolProvenanceSpec | None = None,
    ):
        page = manager_widgets._ProvenancePage(None)
        qtbot.addWidget(page)
        tree = page.steps
        manager = types.SimpleNamespace(
            metadata_derivation_list=tree,
            metadata_provenance_page=page,
            _metadata_copy_full_action=QtGui.QAction(page),
            _metadata_node_uid=None,
            _tool_graph=(
                types.SimpleNamespace(
                    nodes={}, root_wrappers={}, structure_generation=0
                )
                if graph is None
                else graph
            ),
            _provenance_edit_controller=types.SimpleNamespace(
                can_edit_row=can_edit_row or (lambda _row: (False, "")),
                uses_code_editor=lambda _row: False,
                current_input_owner=lambda _row: None,
                can_open_input_row=lambda _row: (False, ""),
            ),
            _set_metadata_fields=lambda _fields: None,
            _update_metadata_pane=lambda: None,
            _lineage_controller=types.SimpleNamespace(
                _has_recorded_script_input=lambda _input: False,
            ),
        )
        manager._operations = _ManagedOperations(typing.cast("typing.Any", manager))
        manager._provenance_revisions = manager._operations.revisions
        if spec is not None:
            manager._operations.graph.declare_inputs(
                "node", script_input_declarations(spec.replay_inputs)
            )
        controller = manager_details_panel._DetailsPanelController(
            typing.cast("typing.Any", manager)
        )
        # These unit tests exercise the tree independently of the summary and notes.
        monkeypatch.setattr(controller, "_show_result", lambda _node: None)
        monkeypatch.setattr(controller, "_set_notes_node", lambda _node: None)
        return controller, tree

    return make_panel


def _released_steps(spec):
    mime = QtCore.QMimeData()
    mime.setData(
        manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME,
        json.dumps(
            {
                "type": manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE,
                "version": 3,
                "provenance_spec": spec.model_dump(mode="json"),
            }
        ).encode(),
    )
    return mime


@pytest.mark.parametrize("expression", ["data_0 - data_1", "data_0 + data_0"])
def test_released_clipboard_binds_the_used_operand(expression):
    # Version 3 used the output variable as a dummy primary. The actual
    # operands kept their own histories even when only the last row was copied.
    source = _manager_replay_file_spec(pathlib.Path("scan.nc"))
    if "data_1" in expression:
        inputs = (source, source)
    else:
        mask = script(
            ScriptCodeOperation(label="Mask", code="derived = scan > 2"),
            start_label="Mask",
            active_name="derived",
            script_inputs=(ScriptInput(name="scan"),),
        )
        inputs = (mask,)
    spec = script(
        ScriptCodeOperation(
            label="Evaluate console expression", code=f"derived = {expression}"
        ),
        start_label="Apply selected provenance steps",
        active_name="derived",
        primary_input="derived",
        script_inputs=(
            ScriptInput(name="derived"),
            *(
                ScriptInput(
                    name=f"data_{i}",
                    node_uid=f"n{i}",
                    revision_id=f"r{i}",
                    resolved_revision_id=f"r{i}",
                    provenance_spec=origin.model_dump(mode="json"),
                )
                for i, origin in enumerate(inputs)
            ),
        ),
    )
    mime = _released_steps(spec)
    payload = manager_details_panel._provenance_step_clipboard_payload(mime)
    assert payload is not None
    selected = payload.spec
    names = selected.history.source_names(selected.lineage(), selected_only=True)
    destination = xr.DataArray([10.0, 20.0])
    other = xr.DataArray([1.0, 2.0])
    namespace = {
        name: destination if key == selected.primary else other
        for key, name in names.items()
    }
    expected = destination - other if "data_1" in expression else destination * 2
    xr.testing.assert_identical(
        _exec_generated_code(selected.code(), namespace)["derived"], expected
    )


@pytest.mark.parametrize(
    "code",
    [
        ("out = a * (b + c)",),  # No unique operand to replace.
        (None, "out = a * 2"),  # Part of the calculation is missing.
    ],
)
def test_released_clipboard_rejects_an_incomplete_calculation(code):
    spec = script(
        *(ScriptCodeOperation(label="Calculate", code=line) for line in code),
        start_label="Apply selected provenance steps",
        active_name="out",
        primary_input="out",
        script_inputs=tuple(ScriptInput(name=n) for n in ("out", "a", "b", "c")),
    )
    mime = _released_steps(spec)
    assert manager_details_panel._provenance_step_clipboard_payload(mime) is None


@pytest.mark.parametrize("include_prefix", [False, True])
def test_released_clipboard_reuses_the_selected_input(
    manager_context, approve_pasted_code, include_prefix
):
    double = script(
        ScriptCodeOperation(label="Double", code="scaled = scan * 2"),
        start_label="Double",
        active_name="scaled",
        primary_input="scan",
        script_inputs=(ScriptInput(name="scan"),),
    )
    # A nested primary without a source window holds the preceding selection.
    item = ScriptInput(
        name="data",
        provenance_spec=double.model_dump(mode="json") if include_prefix else None,
    )
    spec = script(
        start_label="Concatenate",
        active_name="out",
        primary_input=item.name,
        script_inputs=(item,),
        steps=(
            ReplayStep(
                operation=ConcatOperation(input_count=2, dim="repeat"),
                input_bindings={"other_0": item.name},
            ),
        ),
    )
    data = _provenance_paste_test_data().isel(z=0, drop=True)
    value = data * 2 if include_prefix else data
    expected = xr.concat([value, value], dim="repeat")
    with manager_context() as manager:
        itool(data, manager=True, execute=False)
        mime = _released_steps(spec)
        payload = manager_details_panel._provenance_step_clipboard_payload(mime)
        assert payload is not None
        name = "scan" if include_prefix else item.name
        copied = _exec_generated_code(payload.spec.code(), {name: data})
        xr.testing.assert_identical(copied["out"], expected)
        QtWidgets.QApplication.clipboard().setMimeData(mime)
        select_tools(manager, [0])
        manager._paste_provenance_steps_from_clipboard()
        xr.testing.assert_identical(ToolsNamespace(manager)[0].data, expected)


def test_released_clipboard_keeps_resolved_input_fallback() -> None:
    complete = script(
        start_label="Correction",
        active_name="correction",
        seed_code="correction = xr.DataArray([1.0, 2.0, 3.0], dims='x')",
    )
    source = full_data(IselOperation(kwargs={"x": slice(1, 4)}))
    step = ReplayStep(
        operation=ScriptCodeOperation(
            label="Add correction", code="derived = data + correction"
        )
    )
    mime = QtCore.QMimeData()
    mime.setData(
        manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME,
        json.dumps(
            {
                "type": manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE,
                "version": 2,
                "active_name": "derived",
                "primary_input": "data",
                "steps": [step.model_dump(mode="json")],
                "script_inputs": [
                    {
                        "name": "correction",
                        "source_spec": source.model_dump(mode="json"),
                        "provenance_spec": complete.model_dump(mode="json"),
                    }
                ],
            }
        ).encode(),
    )
    payload = manager_details_panel._provenance_step_clipboard_payload(mime)
    assert payload is not None
    data = xr.DataArray([10.0, 20.0, 30.0], dims="x")
    (correction,) = payload.spec.history.scripts.values()
    xr.testing.assert_identical(
        replay_script_provenance(correction, {}, authorize=_authorize_execution),
        xr.DataArray([1.0, 2.0, 3.0], dims="x"),
    )
    result = _exec_generated_code(
        payload.spec.code(),
        {"data": data, "correction": xr.DataArray([1.0, 2.0, 3.0], dims="x")},
    )["derived"]
    xr.testing.assert_identical(result, xr.DataArray([11.0, 22.0, 33.0], dims="x"))


@pytest.mark.parametrize("version", [1, 2])
def test_released_clipboard_normalizes_whole_display_operation_sequence(
    version,
) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(4, 3),
        dims=("energy", "y"),
        coords={"energy": [0.0, 0.2, 0.8, 1.4], "y": np.arange(3.0)},
    )
    operations = [
        {"op": "average", "dims": ["energy_idx"]},
        {
            "op": "restore_nonuniform_dims",
            "dimension_mapping": {"energy_idx": "energy"},
        },
    ]
    serialized = {
        "type": manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE,
        "version": version,
        "active_name": "derived",
    }
    if version == 1:
        serialized["operations"] = operations
    else:
        serialized.update(
            primary_input="data",
            script_inputs=[],
            steps=[
                {"operation": operation, "input_bindings": {}}
                for operation in operations
            ],
        )
    mime = QtCore.QMimeData()
    mime.setData(
        manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME,
        json.dumps(serialized).encode(),
    )
    payload = manager_details_panel._provenance_step_clipboard_payload(mime)
    assert payload is not None
    assert payload.operations == (QSelAggregationOperation(dims=("energy",)),)
    pasted = full_data(*payload.operations)
    code = pasted.display_code(parent_data=data)
    assert code is not None
    assert "energy_idx" not in code
    assert "restore_nonuniform" not in code
    xr.testing.assert_identical(
        _exec_generated_code(code, {"data": data})["derived"], data.qsel.mean("energy")
    )


def test_manager_provenance_step_clipboard_payload_validation() -> None:
    operation_payload = QSelAggregationOperation(dims=("z",)).model_dump(mode="json")
    valid_payload = {
        "type": manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE,
        "version": 2,
        "active_name": "derived",
        "primary_input": None,
        "steps": [{"operation": operation_payload, "input_bindings": {}}],
        "script_inputs": [],
        "source_manager_id": None,
    }

    mime_data = QtCore.QMimeData()
    mime_data.setData(
        manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME,
        json.dumps(valid_payload).encode("utf-8"),
    )
    payload = manager_details_panel._provenance_step_clipboard_payload(mime_data)
    assert payload is not None
    assert payload.operations == (QSelAggregationOperation(dims=("z",)),)
    assert payload.spec.output_name == "derived"
    assert payload.source_graph_id is None

    canonical_payload = {
        "type": manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE,
        "version": manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_VERSION,
        "selection": payload.spec.model_dump(mode="json"),
        "source_graph_id": "source-graph",
    }
    canonical_mime_data = QtCore.QMimeData()
    canonical_mime_data.setData(
        manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME,
        json.dumps(canonical_payload).encode("utf-8"),
    )
    canonical = manager_details_panel._provenance_step_clipboard_payload(
        canonical_mime_data
    )
    assert canonical is not None
    assert canonical.spec == payload.spec
    assert canonical.source_graph_id == "source-graph"

    v1_mime_data = QtCore.QMimeData()
    v1_mime_data.setData(
        manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME,
        json.dumps(
            {
                "type": manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE,
                "version": 1,
                "operations": [operation_payload],
            }
        ).encode("utf-8"),
    )
    v1_payload = manager_details_panel._provenance_step_clipboard_payload(v1_mime_data)
    assert v1_payload is not None
    assert v1_payload.operations == payload.operations
    assert v1_payload.source_graph_id is None

    text_mime_data = QtCore.QMimeData()
    text_mime_data.setText(json.dumps({**valid_payload, "active_name": "result"}))
    payload = manager_details_panel._provenance_step_clipboard_payload(text_mime_data)
    assert payload is not None
    assert payload.spec.output_name == "result"

    plain_text_mime_data = QtCore.QMimeData()
    plain_text_mime_data.setText("derived = data")
    assert (
        manager_details_panel._provenance_step_clipboard_payload(plain_text_mime_data)
        is None
    )
    assert (
        manager_details_panel._provenance_step_clipboard_payload(QtCore.QMimeData())
        is None
    )

    invalid_utf8_mime_data = QtCore.QMimeData()
    invalid_utf8_mime_data.setData(
        manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME,
        b"\xff",
    )
    assert (
        manager_details_panel._provenance_step_clipboard_payload(invalid_utf8_mime_data)
        is None
    )

    bound_step = ReplayStep(
        operation=ShiftFromInputOperation(along="x"),
        input_bindings={"shift": "shift"},
    ).model_dump(mode="json")
    shift_input = ScriptInput(name="shift").model_dump(mode="json")
    for malformed_payload in (
        [],
        {**valid_payload, "type": "other"},
        {**valid_payload, "version": -1},
        {
            "type": manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE,
            "version": 1,
            "operations": {},
        },
        {**valid_payload, "steps": []},
        {**valid_payload, "steps": {}},
        {**valid_payload, "steps": [{}]},
        {**valid_payload, "steps": [None]},
        {**valid_payload, "steps": [{"operation": {"op": "unknown"}}]},
        {**valid_payload, "script_inputs": {}},
        {**valid_payload, "primary_input": 1},
        {**valid_payload, "source_manager_id": 1},
        {**valid_payload, "active_name": "not a name"},
        {**canonical_payload, "selection": None},
        {**canonical_payload, "selection": {}},
        {
            **canonical_payload,
            "selection": {**canonical_payload["selection"], "primary": "absent"},
        },
        {
            **canonical_payload,
            "selection": {**canonical_payload["selection"], "selected": []},
        },
        {
            **canonical_payload,
            "version": 3,
            "provenance_spec": full_data(
                QSelAggregationOperation(dims=("z",))
            ).model_dump(mode="json"),
        },
        {**canonical_payload, "source_graph_id": 1},
        {
            **valid_payload,
            "primary_input": "data",
            "steps": [bound_step],
        },
        {
            **valid_payload,
            "primary_input": "shift",
            "steps": [bound_step],
            "script_inputs": [shift_input],
        },
        {
            **valid_payload,
            "primary_input": "data",
            "steps": [bound_step],
            "script_inputs": [shift_input, shift_input],
        },
    ):
        malformed_mime_data = QtCore.QMimeData()
        malformed_mime_data.setData(
            manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME,
            json.dumps(malformed_payload).encode("utf-8"),
        )
        assert (
            manager_details_panel._provenance_step_clipboard_payload(
                malformed_mime_data
            )
            is None
        )


def test_manager_copy_checks_the_selected_rows(qtbot) -> None:
    tree = QtWidgets.QTreeWidget()
    qtbot.addWidget(tree)

    def item(row: _ProvenanceDisplayRow) -> QtWidgets.QTreeWidgetItem:
        tree_item = QtWidgets.QTreeWidgetItem(tree)
        tree_item.setData(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE, row)
        return tree_item

    operation_ref = _ProvenanceStepRef("operation", operation_index=0)
    script_row_a = _ProvenanceDisplayRow(
        DerivationEntry("script a", None),
        replay_ref=operation_ref,
    )
    script_row_b = _ProvenanceDisplayRow(
        DerivationEntry("script b", None),
        replay_ref=operation_ref,
    )
    missing_operation_row = _ProvenanceDisplayRow(
        DerivationEntry("missing op", None),
        replay_ref=_ProvenanceStepRef(
            "operation",
            operation_index=10,
        ),
    )
    non_copyable_script_row = _ProvenanceDisplayRow(
        DerivationEntry("non-copyable script", None),
        replay_ref=operation_ref,
    )
    bound_row_a = _ProvenanceDisplayRow(
        DerivationEntry("bound a", None),
        replay_ref=operation_ref,
    )
    bound_row_b = _ProvenanceDisplayRow(
        DerivationEntry("bound b", None),
        replay_ref=operation_ref,
    )
    bound_step = ReplayStep(
        operation=ShiftFromInputOperation(along="x"),
        input_bindings={"shift": "shift"},
    )

    def bound_spec(shift_uid: str) -> ToolProvenanceSpec:
        return script(
            start_label="Shift data",
            active_name="shifted",
            steps=(bound_step,),
            script_inputs=(
                ScriptInput(name="data"),
                ScriptInput(name="shift", node_uid=shift_uid),
            ),
            primary_input="data",
        )

    row_to_spec = {
        script_row_a: script(
            ScriptCodeOperation(label="script a", code="a = data"),
            start_label="Start script a",
            active_name="a",
        ),
        script_row_b: script(
            ScriptCodeOperation(label="script b", code="b = data"),
            start_label="Start script b",
            active_name="b",
        ),
        missing_operation_row: full_data(QSelAggregationOperation(dims=("x",))),
        non_copyable_script_row: script(
            ScriptCodeOperation(
                label="hidden script", code="derived = data", copyable=False
            ),
            start_label="Start",
            active_name="derived",
        ),
        bound_row_a: bound_spec("shift-a"),
        bound_row_b: bound_spec("shift-b"),
    }
    edit_controller = types.SimpleNamespace(
        _display_spec_for_row=lambda _node, row: row_to_spec.get(row)
    )
    selected_items: list[QtWidgets.QTreeWidgetItem] = []
    manager = types.SimpleNamespace(
        _metadata_node_uid="node",
        _tool_graph=types.SimpleNamespace(nodes={"node": object()}),
        metadata_derivation_list=tree,
        _selected_derivation_items=lambda: selected_items,
        _provenance_edit_controller=edit_controller,
        _provenance_revisions=_ProvenanceRevisionStore(),
        _operations=types.SimpleNamespace(graph=ProvenanceGraph()),
    )
    controller = manager_details_panel._DetailsPanelController(
        typing.cast("typing.Any", manager)
    )

    manager._metadata_node_uid = None
    assert not controller._can_copy_selection()

    manager._metadata_node_uid = "missing"
    assert not controller._can_copy_selection()

    manager._metadata_node_uid = "node"
    unavailable = _ProvenanceDisplayRow(
        DerivationEntry("Discarded", None),
        replay_ref=operation_ref,
        block_revision="removed",
    )
    for invalid in (missing_operation_row, non_copyable_script_row, unavailable):
        selected_items = [item(invalid)]
        assert not controller._can_copy_selection()
        selected_items.append(item(script_row_a))
        assert not controller._can_copy_selection()

    selected_items = [item(script_row_a), item(script_row_b)]
    assert not controller._can_copy_selection()

    selected_items = [item(bound_row_a), item(bound_row_b)]
    assert not controller._can_copy_selection()

    common_item = item(bound_row_a)
    common_item.setData(
        0,
        manager_details_panel._METADATA_DERIVATION_TARGET_ROWS_ROLE,
        (("node", bound_row_a),),
    )
    selected_items = [common_item]
    manager._metadata_node_uid = None
    selection = controller._selected_derivation_scopes()
    assert isinstance(selection, SelectedSteps)
    selected = selection.lineage()[-1]
    assert selected.producer.operation == bound_step.operation
    assert selected.producer.revisions_by_slot()["data"] == selection.primary
    assert selection.history.input_names[selected.revision_id] == {
        "data": "data",
        **bound_step.input_bindings,
    }


def test_manager_metadata_derivation_rows_render_as_tree(derivation_panel) -> None:
    child_row = _ProvenanceDisplayRow(
        DerivationEntry("Offset parent", "data_0 = data_0 + 1", True),
        edit_ref=_ProvenanceStepRef("operation", operation_index=0),
        replay_ref=_ProvenanceStepRef("operation", operation_index=0),
        script_input_path=(0,),
    )
    parent_row = _ProvenanceDisplayRow(
        DerivationEntry("Use data_0 from Parent", None, False),
        replay_ref=_ProvenanceStepRef(
            "script_input",
            script_input_index=0,
        ),
        children=(child_row,),
    )
    sibling_row = _ProvenanceDisplayRow(
        DerivationEntry("Use derived data", None, False),
        replay_ref=_ProvenanceStepRef("operation", operation_index=0),
    )
    controller, derivation_list = derivation_panel(
        can_edit_row=lambda row: (row is child_row, "")
    )
    node = types.SimpleNamespace(
        uid="node",
        tool_window=None,
        displayed_provenance_spec=full_data(),
        passive_displayed_provenance_spec=full_data(),
        metadata_fields=[],
        derivation_display_rows=[parent_row, sibling_row],
        derivation_display_rows_cache_key=("node", None, None),
    )

    controller._set_metadata_node(node)

    parent_item = derivation_list.topLevelItem(0)
    assert parent_item is not None
    assert type(parent_item) is QtWidgets.QTreeWidgetItem
    assert parent_item.text(0) == "Use data_0 from Parent"

    assert parent_item.childCount() == 0
    assert parent_item.childIndicatorPolicy() == (
        QtWidgets.QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator
    )
    derivation_list.expandItem(parent_item)
    assert parent_item.childCount() == 1
    child_item = parent_item.child(0)
    assert child_item is not None
    assert child_item.text(0) == "Offset parent"
    assert (
        child_item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
        is child_row
    )
    sibling_item = derivation_list.topLevelItem(1)
    assert sibling_item is not None
    assert (
        sibling_item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
        is sibling_row
    )
    derivation_list.setSelectionMode(
        QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
    )
    for item in (sibling_item, child_item, parent_item):
        item.setSelected(True)
    parent_item.setExpanded(False)
    assert controller._selected_derivation_items() == [
        parent_item,
        child_item,
        sibling_item,
    ]


def test_manager_metadata_derivation_tree_populates_only_expanded_branches(
    derivation_panel,
) -> None:
    row = _ProvenanceDisplayRow(DerivationEntry("Leaf", None, False))
    for depth in range(100):
        row = _ProvenanceDisplayRow(
            DerivationEntry(f"Level {depth}", None, False),
            children=(row,),
        )

    editability_checks: list[_ProvenanceDisplayRow] = []

    def _record_editability_check(
        checked_row: _ProvenanceDisplayRow,
    ) -> tuple[bool, str]:
        editability_checks.append(checked_row)
        return False, ""

    controller, derivation_list = derivation_panel(
        can_edit_row=_record_editability_check
    )
    node = types.SimpleNamespace(
        uid="node",
        tool_window=None,
        displayed_provenance_spec=full_data(),
        passive_displayed_provenance_spec=full_data(),
        metadata_fields=[],
        derivation_display_rows=[row],
        derivation_display_rows_cache_key=("node", None, None),
    )

    controller._set_metadata_node(node)

    root_item = derivation_list.topLevelItem(0)
    assert root_item is not None
    assert derivation_list.topLevelItemCount() == 1
    assert root_item.childCount() == 0
    assert editability_checks == [row]

    derivation_list.expandItem(root_item)

    child_item = root_item.child(0)
    assert child_item is not None
    assert child_item.childCount() == 0
    assert editability_checks == [row, row.children[0]]

    child_item.setSelected(True)
    selected_rows, expanded_rows = controller._metadata_derivation_view_state()
    assert selected_rows == frozenset({row.children[0]})
    assert expanded_rows == frozenset({row})

    controller._set_metadata_node(node)

    restored_root = derivation_list.topLevelItem(0)
    assert restored_root is not None
    assert restored_root.isExpanded()
    restored_child = restored_root.child(0)
    assert restored_child is not None
    assert restored_child.isSelected()


def test_manager_metadata_derivation_state_restore_uses_indexed_lookups(
    derivation_panel,
    monkeypatch,
) -> None:
    rows = tuple(
        _ProvenanceDisplayRow(
            DerivationEntry(f"Parent {index}", None, False),
            replay_ref=_ProvenanceStepRef("operation", operation_index=index),
            children=(
                _ProvenanceDisplayRow(
                    DerivationEntry(f"Child {index}", None, False),
                ),
            ),
        )
        for index in range(96)
    )
    controller, derivation_list = derivation_panel()
    spec = full_data()
    node = types.SimpleNamespace(
        uid="node",
        tool_window=None,
        displayed_provenance_spec=spec,
        passive_displayed_provenance_spec=spec,
        metadata_fields=[],
        derivation_display_rows=rows,
        derivation_display_rows_cache_key=("node", None, None),
    )

    controller._set_metadata_node(node)
    for index in range(derivation_list.topLevelItemCount()):
        item = derivation_list.topLevelItem(index)
        assert item is not None
        derivation_list.expandItem(item)

    comparison_count = 0
    original_eq = _ProvenanceDisplayRow.__eq__

    def _count_row_comparisons(
        left: _ProvenanceDisplayRow,
        right: object,
    ) -> bool:
        nonlocal comparison_count
        comparison_count += 1
        return original_eq(left, right)

    monkeypatch.setattr(_ProvenanceDisplayRow, "__eq__", _count_row_comparisons)

    controller._set_metadata_node(node)

    assert comparison_count < len(rows) * 2
    for index in range(derivation_list.topLevelItemCount()):
        item = derivation_list.topLevelItem(index)
        assert item is not None
        assert item.isExpanded()


def test_manager_metadata_derivation_refresh_uses_stable_cache_key(
    derivation_panel,
) -> None:
    row = _ProvenanceDisplayRow(DerivationEntry("Source", None, False))
    controller, derivation_list = derivation_panel()
    spec = full_data()
    node = types.SimpleNamespace(
        uid="node",
        tool_window=None,
        displayed_provenance_spec=spec,
        passive_displayed_provenance_spec=spec,
        metadata_fields=[],
        derivation_display_rows=(row,),
        derivation_display_rows_cache_key=("snapshot", None, None),
    )

    controller._set_metadata_node(node)
    original_item = derivation_list.topLevelItem(0)
    assert original_item is not None

    equivalent_spec = full_data()
    assert equivalent_spec == spec
    assert equivalent_spec is not spec
    node.passive_displayed_provenance_spec = equivalent_spec
    controller._set_metadata_node(node)

    assert derivation_list.topLevelItem(0) is original_item

    node.derivation_display_rows_cache_key = ("next-snapshot", None, None)
    controller._set_metadata_node(node)

    assert derivation_list.topLevelItem(0) is not original_item


def test_manager_metadata_selection_does_not_load_collapsed_rows(
    derivation_panel,
) -> None:
    materialization_calls = 0

    def _load_children() -> tuple[_ProvenanceDisplayRow, ...]:
        nonlocal materialization_calls
        materialization_calls += 1
        return (_ProvenanceDisplayRow(DerivationEntry("Hidden child", None, False)),)

    parent_row = _ProvenanceDisplayRow(
        DerivationEntry("Parent", None, False),
        _children_factory=_load_children,
    )
    sibling_row = _ProvenanceDisplayRow(DerivationEntry("Sibling", None, False))
    controller, derivation_list = derivation_panel()
    spec = full_data()
    node = types.SimpleNamespace(
        uid="node",
        tool_window=None,
        displayed_provenance_spec=spec,
        passive_displayed_provenance_spec=spec,
        metadata_fields=[],
        derivation_display_rows=[parent_row, sibling_row],
        derivation_display_rows_cache_key=("node", None, None),
    )

    controller._set_metadata_node(node)

    sibling_item = derivation_list.topLevelItem(1)
    assert sibling_item is not None
    parent_item = derivation_list.topLevelItem(0)
    assert parent_item is not None
    sibling_item.setSelected(True)
    assert controller._selected_derivation_items() == [sibling_item]
    derivation_list.setSelectionMode(
        QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
    )
    parent_item.setSelected(True)
    assert controller._selected_derivation_items() == [parent_item, sibling_item]
    assert materialization_calls == 0
    assert parent_item.childCount() == 0

    parent_item.setExpanded(True)
    assert parent_item.childCount() == 1
    assert materialization_calls == 1


def test_metadata_derivation_tree_repopulates_with_plain_qt_items(qtbot) -> None:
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
    child_row = _ProvenanceDisplayRow(DerivationEntry("Child", None))
    parent_row = _ProvenanceDisplayRow(
        DerivationEntry("Parent", None), children=(child_row,)
    )
    retained_items: list[QtWidgets.QTreeWidgetItem] = []

    for _generation in range(500):
        derivation_list._clear_contents_safely()
        parent_item = controller._metadata_derivation_item(parent_row)
        child_item = controller._metadata_derivation_item(child_row)
        assert type(parent_item) is QtWidgets.QTreeWidgetItem
        assert type(child_item) is QtWidgets.QTreeWidgetItem
        parent_item.addChild(child_item)
        derivation_list.addTopLevelItem(parent_item)
        derivation_list.setCurrentItem(child_item)
        child_item.setSelected(True)
        parent_item.setExpanded(True)
        retained_items.extend((parent_item, child_item))

    derivation_list._clear_contents_safely()
    assert derivation_list.topLevelItemCount() == 0
    assert derivation_list.currentItem() is None
    assert derivation_list.selectedItems() == []
    assert len(retained_items) == 1000
    assert all(erlab.interactive.utils.qt_is_valid(item) for item in retained_items)
    assert all(item.parent() is None for item in retained_items)
    assert all(item.treeWidget() is None for item in retained_items)


def test_manager_metadata_script_input_labels_use_current_nodes(
    derivation_panel,
) -> None:
    source_spec = script(
        start_label="Build source",
        seed_code="derived = xr.DataArray([1.0], dims=('x',))",
        active_name="derived",
    )
    spec = script(
        ScriptCodeOperation(label="Copy", code="derived = data_10"),
        start_label="Run script",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="data_10",
                label="ImageTool 10: stale",
                node_uid="n16",
                provenance_spec=source_spec,
            ),
        ),
    )
    current_path = [(4,)]

    class LabelSource(manager_wrapper._ImageToolWrapper):
        def __init__(self) -> None:
            QtCore.QObject.__init__(self)
            self.uid = "n16"
            self._snapshot_token = self.uid
            self.parent_uid = None
            self._childtool_indices = []

        def snapshot_token_for_role(self, data_role):
            return self.uid

        @property
        def is_imagetool(self) -> bool:
            return True

        @property
        def name(self) -> str:
            return "3 V"

        @property
        def index(self) -> int:
            return current_path[0][0]

    source_node = LabelSource()
    graph = types.SimpleNamespace(
        nodes={"n16": source_node},
        structure_generation=0,
        node_path=lambda _node: current_path[0],
    )
    controller, derivation_list = derivation_panel(graph=graph, spec=spec)
    node = types.SimpleNamespace(
        uid="node",
        tool_window=None,
        displayed_provenance_spec=spec,
        passive_displayed_provenance_spec=spec,
        metadata_fields=[],
        derivation_display_rows=spec.display_rows(),
        derivation_display_rows_cache_key=("node", None, None),
    )

    controller._set_metadata_node(node)

    input_item = derivation_list.topLevelItem(0)
    assert input_item is not None
    assert "ImageTool 4" in input_item.text(0)
    assert "ImageTool 10" not in input_item.text(0)

    graph.structure_generation += 1
    controller._set_metadata_node(node)
    assert derivation_list.topLevelItem(0) is input_item

    current_path[0] = (7, 1)
    controller._set_metadata_node(node)
    updated_input_item = derivation_list.topLevelItem(0)
    assert updated_input_item is not None
    assert updated_input_item is not input_item
    assert "ImageTool 7" in updated_input_item.text(0)


def test_manager_metadata_missing_script_input_uses_neutral_label(
    derivation_panel,
) -> None:
    spec = script(
        ScriptCodeOperation(label="Copy", code="derived = data_10"),
        start_label="Run script",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="data_10",
                label="ImageTool 10: stale",
                node_uid="missing",
            ),
        ),
    )
    controller, derivation_list = derivation_panel(spec=spec)
    node = types.SimpleNamespace(
        uid="node",
        tool_window=None,
        displayed_provenance_spec=spec,
        passive_displayed_provenance_spec=spec,
        metadata_fields=[],
        derivation_display_rows=spec.display_rows(),
        derivation_display_rows_cache_key=("node", None, None),
    )

    controller._set_metadata_node(node)

    input_item = derivation_list.topLevelItem(0)
    assert input_item is not None
    assert input_item.text(0) == "Missing"
    assert "ImageTool 10" not in input_item.text(0)


def test_copy_steps_rejects_an_unavailable_calculation(manager_context, monkeypatch):
    scan = _provenance_paste_test_data("scan")
    with manager_context() as manager:
        manager.add_imagetool(_history_window(scan), show=False)
        tools = ToolsNamespace(manager)
        tools.itool((tools[0] * 2) + 1, manager=True, execute=False)
        manager._set_metadata_node(manager._node_for_target(1))
        rows = _application_rows(manager)
        assert len(rows) == 2
        select_metadata_rows(manager, rows)
        editor = manager._provenance_edit_controller
        graph = manager._operations.graph
        resolve = graph.history_block
        displayed = graph.current_revision(tools[1].uid)
        monkeypatch.setattr(
            graph,
            "history_block",
            lambda key: resolve(key) if key == displayed else None,
        )
        refused = []
        monkeypatch.setattr(editor, "_show_unavailable", refused.append)
        clipboard = QtWidgets.QApplication.clipboard()
        clipboard.setText("keep")
        manager._copy_selected_derivation_code()
        assert refused
        assert clipboard.text() == "keep"


def test_manager_unavailable_replay_details_skip_replayable_script_inputs() -> None:
    source_spec = script(
        start_label="Build source",
        seed_code="derived = xr.DataArray([1.0], dims=('x',))",
        active_name="derived",
    )
    store = _ProvenanceRevisionStore()
    revision = store.add(spec=source_spec)
    spec = script(
        ScriptCodeOperation(
            label="Run opaque code",
            code=None,
            copyable=False,
        ),
        start_label="Build figure",
        active_name="fig",
        script_inputs=(
            ScriptInput(
                name="data_3",
                label="ImageTool 3: D10cu",
                revision_id=revision,
            ),
        ),
    )
    node = types.SimpleNamespace(
        uid="selected",
        displayed_provenance_spec=spec,
        passive_displayed_provenance_spec=spec,
        derivation_display_rows=spec.display_rows(),
    )
    manager = types.SimpleNamespace(
        _provenance_revisions=store,
        _tool_graph=types.SimpleNamespace(nodes={}),
        _lineage_controller=types.SimpleNamespace(
            _has_recorded_script_input=lambda _input: False
        ),
    )
    manager._operations = _ManagedOperations(typing.cast("typing.Any", manager), store)
    controller = manager_details_panel._DetailsPanelController(
        typing.cast("typing.Any", manager)
    )

    details = controller._unavailable_replay_code_details(
        typing.cast("typing.Any", node)
    )

    assert "Run opaque code" in details
    assert "Missing" not in details


def test_manager_derivation_context_menu_ignores_empty_space(
    qtbot,
) -> None:
    list_widget = QtWidgets.QListWidget()
    qtbot.addWidget(list_widget)
    calls: list[bool] = []
    exec_positions: list[QtCore.QPoint] = []

    class _Menu:
        def exec(self, pos: QtCore.QPoint) -> None:
            exec_positions.append(pos)

    def build_menu(*, include_row_actions: bool) -> QtWidgets.QMenu:
        calls.append(include_row_actions)
        return typing.cast("QtWidgets.QMenu", _Menu())

    manager = types.SimpleNamespace(
        metadata_derivation_list=list_widget,
        _build_metadata_derivation_menu=build_menu,
    )
    controller = manager_details_panel._DetailsPanelController(
        typing.cast("typing.Any", manager)
    )

    controller._show_metadata_derivation_menu(QtCore.QPoint(10, 10))

    assert calls == [False]
    assert len(exec_positions) == 1


def test_manager_paste_steps_without_a_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _fake_edit_controller(None, metadata_uid=None)
    unavailable: list[str] = []
    monkeypatch.setattr(controller, "_show_unavailable", unavailable.append)
    controller.paste_steps(
        SelectedSteps.from_program(
            script(
                QSelAggregationOperation(dims=("x",)),
                start_label="Copied average",
                active_name="derived",
            )
        ),
    )
    assert unavailable


def test_failed_paste_preserves_child_source(manager_context) -> None:
    data = _provenance_paste_test_data()
    with manager_context() as manager:
        parent = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        uid = manager.add_imagetool_child(
            itool(data, manager=False, execute=False),
            parent,
            show=False,
            source_spec=full_data(),
            source_auto_update=True,
        )
        child = manager._child_node(uid)
        original = child.source_spec
        bad_step = ExtensionRoutineOperation(
            script_name="missing.py",
            source_hash="a" * 64,
            routine_id="scale",
            routine_name="Scale",
            parameters={},
        )
        with pytest.raises(erlab.extensions.ExtensionExecutionError):
            manager._operations.paste(
                (child.uid,),
                SelectedSteps.from_program(
                    script(
                        bad_step, start_label="Missing routine", active_name="derived"
                    )
                ),
            )
        assert child.has_source_binding
        assert child.source_spec == original
        xr.testing.assert_identical(child.current_public_data(), data)


def test_manager_paste_steps_targets_editable_imagetools_only() -> None:
    editable = _fake_edit_node(full_data(), uid="editable")
    pending = _fake_edit_node(full_data(), uid="pending")
    pending.imagetool = None
    pending.pending_workspace_memory_payload = (
        pathlib.Path("workspace.itws"),
        "0/imagetool",
    )
    unavailable = _fake_edit_node(full_data(), uid="unavailable")
    unavailable.imagetool = None
    non_imagetool = _fake_edit_node(full_data(), uid="non-imagetool")
    non_imagetool.is_imagetool = False
    graph_nodes = {
        editable.uid: editable,
        pending.uid: pending,
        unavailable.uid: unavailable,
        non_imagetool.uid: non_imagetool,
    }
    controller = _fake_edit_controller(
        editable,
        nodes=graph_nodes,
        metadata_uid=None,
    )
    controller._manager._selected_imagetool_targets = lambda: tuple(graph_nodes)

    assert controller._paste_target_nodes() == [editable, pending]
    assert controller.can_paste_steps(
        SelectedSteps.from_program(
            script(
                AssignAttrsOperation(attrs={"copied": "yes"}),
                start_label="Copied attribute",
            )
        )
    ) == (True, "")


def test_manager_can_delete_row_reports_unavailable_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_ref = _ProvenanceStepRef(
        "operation",
        operation_index=0,
    )
    row = _ProvenanceDisplayRow(
        DerivationEntry("Average", None),
        replay_ref=operation_ref,
    )

    controller = _fake_edit_controller(None, metadata_uid=None)
    deletable, reason = controller.can_delete_row(row)
    assert not deletable
    assert reason

    source_child = _fake_edit_node(
        full_data(QSelAggregationOperation(dims=("x",))),
        image_source_uid="parent",
        source_spec=full_data(),
    )
    controller = _fake_edit_controller(source_child)
    deletable, reason = controller.can_delete_row(row)
    assert not deletable
    assert reason

    controller = _fake_edit_controller(_fake_edit_node(None))
    deletable, reason = controller.can_delete_row(row)
    assert not deletable
    assert reason

    missing_ref_row = _ProvenanceDisplayRow(
        DerivationEntry("Missing", None),
        replay_ref=_ProvenanceStepRef(
            "operation",
            operation_index=99,
        ),
    )
    controller = _fake_edit_controller(
        _fake_edit_node(full_data(QSelAggregationOperation(dims=("x",))))
    )
    deletable, reason = controller.can_delete_row(missing_ref_row)
    assert not deletable
    assert reason

    broken_script_spec = types.SimpleNamespace(
        kind="script",
        operations=(
            ScriptCodeOperation(
                label="Broken",
                code="derived = data",
            ),
        ),
        _operation_for_ref=lambda _ref: ScriptCodeOperation(
            label="Broken",
            code="derived = data",
        ),
        _replace_operation_range_ref=lambda *_args: (_ for _ in ()).throw(
            ValueError("bad ref")
        ),
    )
    controller = _fake_edit_controller(
        _fake_edit_node(typing.cast("typing.Any", broken_script_spec))
    )
    deletable, reason = controller.can_delete_row(row)
    assert not deletable
    assert reason

    valid_script_spec = script(
        ScriptCodeOperation(
            label="Offset",
            code="derived = derived + 1",
        ),
        ScriptCodeOperation(
            label="Scale",
            code="derived = derived * 2",
        ),
        start_label="Start from data",
        seed_code="derived = data_0",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="data_0", label="Input", revision_id="scan", follow_source=False
            ),
        ),
    )
    controller = _fake_edit_controller(_fake_edit_node(valid_script_spec))
    controller._manager._provenance_revisions.add(
        xr.DataArray([1.0]), revision_id="scan"
    )
    deletable, reason = controller.can_delete_row(valid_script_spec.display_rows()[2])
    assert deletable
    assert reason == ""

    source_live_spec = full_data(QSelAggregationOperation(dims=("x",)))
    live_row = source_live_spec.display_rows(scope="source")[1]
    source_bound = _fake_edit_node(
        full_data(),
        image_source_uid="parent",
        source_display_spec=source_live_spec,
    )
    controller = _fake_edit_controller(source_bound)
    # A window link cannot authorize an edit without the recorded source.
    assert not controller.can_delete_row(live_row)[0]
    controller._manager._operations.graph.declare_inputs(
        source_bound.uid,
        (DeclaredInput(Follow("parent")).with_selection(source_live_spec),),
    )
    deletable, reason = controller.can_delete_row(live_row)
    assert deletable, reason

    controller = _fake_edit_controller(_fake_edit_node(source_live_spec))
    deletable, reason = controller.can_delete_row(source_live_spec.display_rows()[1])
    assert not deletable
    assert reason


def test_manager_delete_row_error_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = _ProvenanceDisplayRow(
        DerivationEntry("Average", None),
        replay_ref=_ProvenanceStepRef(
            "operation",
            operation_index=0,
        ),
    )
    node = _fake_edit_node(full_data(QSelAggregationOperation(dims=("x",))))
    controller = _fake_edit_controller(node)
    monkeypatch.setattr(controller, "can_delete_row", lambda _row: (True, ""))

    failures: list[tuple[str, Exception]] = []
    monkeypatch.setattr(
        controller,
        "_show_failed",
        lambda title, exc: failures.append((title, exc)),
    )
    monkeypatch.setattr(controller, "_display_spec_for_row", lambda *_args: None)
    controller.delete_row(row)
    assert failures

    failures.clear()
    monkeypatch.setattr(
        controller,
        "_display_spec_for_row",
        lambda *_args: full_data(QSelAggregationOperation(dims=("x",))),
    )
    monkeypatch.setattr(
        controller,
        "_validate_and_replace",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("bad replay")),
    )
    monkeypatch.setattr(
        controller,
        "_handle_missing_source_file",
        lambda *_args, **_kwargs: False,
    )
    controller.delete_row(row)
    assert failures

    failures.clear()
    monkeypatch.setattr(
        controller,
        "_handle_missing_source_file",
        lambda *_args, **_kwargs: True,
    )
    controller.delete_row(row)
    assert failures == []

    live_row = full_data(QSelAggregationOperation(dims=("x",))).display_rows()[1]
    replaced: list[
        tuple[
            object,
            typing.Literal["display", "source"],
            ToolProvenanceSpec,
        ]
    ] = []
    monkeypatch.setattr(controller, "can_delete_row", lambda _row: (True, ""))
    monkeypatch.setattr(
        controller,
        "_display_spec_for_row",
        lambda *_args: full_data(QSelAggregationOperation(dims=("x",))),
    )
    monkeypatch.setattr(
        controller,
        "_validate_and_replace",
        lambda edit_node, scope, candidate, **_kwargs: replaced.append(
            (edit_node, scope, candidate)
        ),
    )
    controller.delete_row(live_row)
    assert len(replaced) == 1
    assert replaced[0][2].operations == ()


def test_manager_delete_provenance_step_preserves_later_operations(
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data("scan")
    file_path = tmp_path / "scan.h5"
    data.to_netcdf(file_path, engine="h5netcdf")
    operations = (
        QSelAggregationOperation(dims=("z",)),
        IselOperation(kwargs={"y": 1}),
    )
    spec = _manager_replay_file_spec(file_path, *operations)
    displayed = replay_file_provenance(spec)

    with manager_context() as manager:
        tool = _add_file_replay_tool(manager, displayed, spec)
        index = 0

        select_tools(manager, [index])
        manager._update_info()
        select_metadata_rows(manager, [1])
        row = manager._selected_derivation_row()
        deletable, reason = manager._provenance_edit_controller.can_delete_row(row)
        assert deletable, reason
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        trigger_menu_action(menu, manager._metadata_delete_step_action)

        expected_spec = spec._replace_operation_ref(
            _ProvenanceStepRef(
                "operation",
                operation_index=0,
            ),
            (),
        )
        expected = replay_file_provenance(expected_spec)
        xr.testing.assert_identical(tool.slicer_area._data, expected)
        root = manager._tool_graph.root_wrappers[index]
        assert root.provenance_spec == expected_spec
        assert metadata_derivation_texts(manager) == [
            f"Load data from file {file_path.name!r}",
            "isel",
        ]


def test_manager_delete_invalid_script_step_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data("scan")
    operations = (
        ScriptCodeOperation(
            label="Create result",
            code="result = derived + 1.0",
        ),
        ScriptCodeOperation(
            label="Use result",
            code="result = result * 2.0",
        ),
    )
    spec = script(
        *operations,
        start_label="Start from data",
        seed_code="derived = data",
        active_name="result",
    )
    displayed = replay_script_provenance(
        spec, {"data": data}, authorize=_authorize_execution
    )

    with manager_context() as manager:
        tool = itool(displayed, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        index = manager.add_imagetool(tool, show=False, provenance_spec=spec)

        select_tools(manager, [index])
        manager._update_info()
        select_metadata_rows(manager, [1])
        row = manager._selected_derivation_row()
        deletable, reason = manager._provenance_edit_controller.can_delete_row(row)
        assert not deletable
        assert reason

        unavailable: list[str] = []
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_unavailable",
            unavailable.append,
        )
        before = tool.slicer_area._data.copy(deep=True)
        before_spec = manager._tool_graph.root_wrappers[index].provenance_spec
        manager._delete_selected_derivation_step()

        assert unavailable
        xr.testing.assert_identical(tool.slicer_area._data, before)
        assert manager._tool_graph.root_wrappers[index].provenance_spec == before_spec


def _application_rows(sender):
    tree = sender.metadata_derivation_list
    rows = []
    for index, item in enumerate(metadata_items(tree)):
        row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
        if isinstance(row, _ProvenanceDisplayRow) and row.application_id:
            rows.append(index)
    return rows


def _replay_full_copy(sender, target, monkeypatch):
    copied = []
    with monkeypatch.context() as patch:
        patch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        patch.setattr(sender._details_panel, "_checkpoint_name", lambda *_: "data")
        sender._copy_full_derivation_code()
    return _exec_generated_code(copied.pop(), {"data": target})


def _copy_selected_code(manager):
    clipboard = QtWidgets.QApplication.clipboard()
    clipboard.clear()
    manager._copy_selected_derivation_code()
    code = clipboard.text()
    assert code
    return code


def _replay_selected_copy(sender, target, **inputs):
    code = _copy_selected_code(sender)
    clipboard = QtWidgets.QApplication.clipboard()
    mime_type = manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME
    payload = bytes(clipboard.mimeData().data(mime_type))
    assert payload
    return _exec_generated_code(code, {"data": target, **inputs}), payload


def _paste_copied_steps(receiver, index, payload, *others):
    if isinstance(index, str):
        select_child_tool(receiver, index)
    else:
        select_tools(receiver, [index, *others])
    mime = QtCore.QMimeData()
    mime.setData(manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME, payload)
    QtWidgets.QApplication.clipboard().setMimeData(mime)
    receiver._paste_provenance_steps_from_clipboard()
    return receiver._node_for_target(index).current_source_data()


@pytest.mark.parametrize("live_target", [False, True])
def test_paste_reopened_history_into_another_manager(
    manager_context, tmp_path, monkeypatch, live_target
) -> None:
    scan = _provenance_paste_test_data("scan").assign_coords(z=np.arange(5.0))
    target = (scan + 100).rename("target")
    expected = target.thin(z=2).qsel.mean("x")

    def window(data):
        return itool(data, manager=False, execute=False)

    with manager_context() as sender:
        index = sender.add_imagetool(window(scan), show=False)
        source = sender._node_for_target(index).uid
        result = sender._operations.submit(
            ThinOperation(mode="per_dim", factors={"z": 2}),
            {"data": Follow(source)},
            placement="detach",
            output_name="thinned",
        )
        graph = sender._operations.graph
        sender._operations.submit(
            QSelAggregationOperation(dims=("x",), func="mean"),
            {"data": Follow(result)},
            placement="replace",
            destination=result,
            output_name="aggregated",
        )
        # The next Refresh will sum. History and both forms of Copy must
        # reproduce the mean that the user can still see.
        graph.set_auto(result, enabled=False)
        graph.set_recipe(
            result,
            Recipe(
                QSelAggregationOperation(dims=("x",), func="sum"),
                graph.entry(result).recipe.inputs,
            ),
        )
        node = _reopen_history(sender, result, tmp_path / "history.itws")
        graph = sender._operations.graph
        assert graph.is_stale(result)
        assert sender._operations.output_name(result) == "aggregated"
        replay = _replay_full_copy(sender, target, monkeypatch)
        xr.testing.assert_identical(replay["aggregated"], expected)

        sender.metadata_derivation_list.selectAll()
        replay, payload = _replay_selected_copy(sender, target)
        xr.testing.assert_identical(replay["aggregated"], expected)
        assert node.imagetool is None
        graph.refresh(result)
        xr.testing.assert_identical(
            node.current_source_data(), scan.thin(z=2).qsel.sum("x")
        )

    # The receiving Manager has no access to the sender's intermediate revision.
    with manager_context() as receiver:
        index = receiver.add_imagetool(window(target), show=False)
        source = receiver._node_for_target(index).uid
        destination = source
        if live_target:
            destination = receiver._operations.submit(
                RenameOperation(name="target"),
                {"data": Follow(source)},
                placement="detach",
                output_name="renamed",
            )
        index = receiver._node_for_target(destination).index
        xr.testing.assert_identical(
            _paste_copied_steps(receiver, index, payload), expected
        )
        if live_target:
            path = tmp_path / "pasted.itws"
            workspace = receiver._workspace_controller
            workspace.saving._save_workspace_document(path)
            assert workspace.loading._load_workspace_file(
                path, replace=True, associate=True, mark_dirty=False, select=False
            )
            assert receiver._operations.output_name(destination) == "aggregated"
            changed = (target + 50).rename("new scan")
            receiver.get_imagetool(source).slicer_area.replace_source_data(changed)
            receiver._operations.graph.refresh(destination)
            xr.testing.assert_identical(
                receiver._node_for_target(destination).current_source_data(),
                changed.rename("target").thin(z=2).qsel.mean("x"),
            )


def test_copy_reopened_selection_preserves_the_output_name(
    manager_context, tmp_path, monkeypatch
) -> None:
    scan = _provenance_paste_test_data("scan")
    target = (scan + 100).rename("target")
    indices = np.array([0, 2])

    def window(data):
        return itool(data, manager=False, execute=False)

    with manager_context() as sender:
        index = sender.add_imagetool(window(scan), show=False)
        source = sender._node_for_target(index).uid
        result = sender._operations.submit(
            IselOperation(kwargs={"x": indices}),
            {"data": Follow(source)},
            placement="detach",
            output_name="cropped",
        )
        _reopen_history(sender, result, tmp_path / "selection.itws")
        assert sender._operations.output_name(result) == "cropped"
        expected = target.isel(x=indices)
        replay = _replay_full_copy(sender, target, monkeypatch)
        xr.testing.assert_identical(replay["cropped"], expected)
        sender.metadata_derivation_list.selectAll()
        replay, _ = _replay_selected_copy(sender, target)
        xr.testing.assert_identical(replay["cropped"], expected)


def test_copy_reopened_coordinate_steps_without_the_final_reduction(
    manager_context, tmp_path, monkeypatch
) -> None:
    scan = _provenance_paste_test_data("scan").assign_coords(z=np.arange(5.0), hv=21.2)
    target = (scan + 100).rename("target").assign_coords(hv=40.0)
    # The offset comes from the receiving scan. The sort reverses the data
    # after the coordinate changes direction.
    sorted_target = target.assign_coords(z=target.hv - target.z).sortby("z")

    def window(data):
        return itool(data, manager=False, execute=False)

    with manager_context() as sender:
        index = sender.add_imagetool(window(scan), show=False)
        result = sender._operations.submit(
            AffineCoordOperation(
                coord_name="z", scale=-1.0, offset=0.0, offset_coord="hv"
            ),
            {"data": Follow(sender._node_for_target(index).uid, role="source")},
            then=(
                SortByOperation(variables=("z",)),
                CoarsenOperation(
                    dim={"z": 2},
                    boundary="trim",
                    side="left",
                    coord_func="mean",
                    reducer="mean",
                ),
            ),
            placement="detach",
            output_name="coarsened",
        )
        node = _reopen_history(sender, result, tmp_path / "coords.itws")
        full = _replay_full_copy(sender, target, monkeypatch)
        xr.testing.assert_identical(
            full["coarsened"], sorted_target.coarsen(z=2, boundary="trim").mean()
        )
        rows = _application_rows(sender)
        assert len(rows) == 3
        select_metadata_rows(sender, rows[:2])
        selected, payload = _replay_selected_copy(sender, target)
        xr.testing.assert_identical(selected["sorted_data"], sorted_target)
        assert node.imagetool is None

    with manager_context() as receiver:
        index = receiver.add_imagetool(window(target), show=False)
        xr.testing.assert_identical(
            _paste_copied_steps(receiver, index, payload), sorted_target
        )


def _check_transposed_filter_copy(sender, target, operation, full_copy):
    # Only the filter retains its input order.
    display = (DisplayFilter(operation=operation, input_dims=target.dims),)
    assert full_copy.operations[1:-1] == display
    rows = _application_rows(sender)
    assert len(rows) == 3  # Thin, Gaussian Filter, Coarsen
    select_metadata_rows(sender, [rows[1]])
    thinned = target.thin(x=2)
    replay, _ = _replay_selected_copy(sender, thinned.T)
    selected = manager_details_panel._provenance_step_clipboard_payload(
        QtWidgets.QApplication.clipboard().mimeData()
    )
    assert selected is not None
    assert selected.operations == display
    xr.testing.assert_identical(
        replay[selected.spec.output_name], operation.apply(thinned).T
    )


@pytest.mark.parametrize("role", ["displayed", "source"])
@pytest.mark.parametrize(
    "operation",
    [
        NormalizeOperation(dims=("x",), mode="min"),
        BoxcarFilterOperation(size={"y": 3}),
        GaussianFilterOperation(sigma={"x": 2.0, "y": 1.5}),
    ],
    ids=["normalize", "boxcar", "gaussian-transposed"],
)
def test_copy_reopened_transform_after_display_filter(
    manager_context, tmp_path, monkeypatch, operation, role
) -> None:
    rng = np.random.default_rng(77)
    scan = xr.DataArray(
        rng.normal(size=(22, 14)).astype(np.float32),
        dims=("x", "y"),
        coords={"x": np.arange(22.0), "y": np.arange(14.0)},
        name="scan",
    )
    target = scan.copy(data=rng.normal(size=scan.shape).astype(np.float32)).rename(
        "target"
    )
    # Filtering these float32 values after swapping the axes changes rounding.
    transpose = isinstance(operation, GaussianFilterOperation)

    def window(data):
        return itool(data, manager=False, execute=False)

    def expected(data):
        thinned = data.thin(x=2)
        if role == "displayed":
            thinned = operation.apply(thinned)
        return thinned.coarsen(y=2).mean()

    expected_target = expected(target)
    with manager_context() as sender:
        index = sender.add_imagetool(window(scan), show=False)
        result = sender._operations.submit(
            ThinOperation(mode="per_dim", factors={"x": 2}),
            {"data": Follow(sender._node_for_target(index).uid)},
            placement="detach",
            output_name="thinned",
        )
        area = sender.get_imagetool(result).slicer_area
        area.apply_filter_operation(operation)
        if transpose:
            area.transpose_act.trigger()
        sender._operations.submit(
            CoarsenOperation(
                dim={"y": 2},
                boundary="exact",
                side="left",
                coord_func="mean",
                reducer="mean",
            ),
            {"data": Follow(result, role)},
            placement="replace",
            destination=result,
            output_name="coarsened",
        )
        xr.testing.assert_identical(area.displayed_data, expected(scan))
        node = _reopen_history(sender, result, tmp_path / "filtered.itws")
        replay = _replay_full_copy(sender, target, monkeypatch)
        xr.testing.assert_identical(replay["coarsened"], expected_target)
        sender.metadata_derivation_list.selectAll()
        replay, payload = _replay_selected_copy(sender, target)
        xr.testing.assert_identical(replay["coarsened"], expected_target)
        # Subtracting the minimum twice can yield the same array as doing it once.
        copied = manager_details_panel._provenance_step_clipboard_payload(
            QtWidgets.QApplication.clipboard().mimeData()
        )
        assert copied is not None
        filters = [
            step.operation
            for step in copied.operations
            if isinstance(step, DisplayFilter)
        ]
        assert filters == ([operation] if role == "displayed" else [])
        if transpose and role == "displayed":
            _check_transposed_filter_copy(sender, target, operation, copied)
        assert node.imagetool is None

    with manager_context() as receiver:
        index = receiver.add_imagetool(window(target), show=False)
        xr.testing.assert_identical(
            _paste_copied_steps(receiver, index, payload), expected_target
        )


def test_copy_reopened_kspace_group_without_following_thin(
    qtbot, anglemap, manager_context, tmp_path
) -> None:
    from erlab.interactive.imagetool.dialogs import KspaceConversionDialog, ThinDialog

    scan = anglemap.isel(alpha=slice(4), beta=slice(5), eV=slice(3)).rename("scan")
    target = scan.copy(data=scan.data + 100).assign_coords(hv=41.0).rename("target")

    def window(data):
        return itool(data, manager=False, execute=False)

    def calibrate(data):
        prepared = data.copy(deep=True)
        prepared.kspace.analyzer_work_function = 4.7
        prepared.kspace.set_normal(alpha=1.0, beta=-2.0, delta=0.0)
        return prepared

    expected = calibrate(target).kspace.convert(jacobian=True)

    with manager_context() as sender:
        index = sender.add_imagetool(window(scan), show=False)
        dialog = KspaceConversionDialog(sender.get_imagetool(index).slicer_area)
        qtbot.addWidget(dialog)
        dialog._offset_spins["wf"].setValue(4.7)
        dialog._set_normal_emission_spins((1.0, -2.0))
        dialog.jacobian_check.setChecked(True)
        set_transform_launch_mode(dialog, "detach")
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        result = sender._node_for_target(1).uid
        thin = ThinDialog(sender.get_imagetool(result).slicer_area)
        qtbot.addWidget(thin)
        thin.restore_transform_operation(
            ThinOperation(mode="per_dim", factors={"eV": 2})
        )
        set_transform_launch_mode(thin, "replace")
        thin.accept()
        assert thin.result() == QtWidgets.QDialog.DialogCode.Accepted

        node = _reopen_history(sender, result, tmp_path / "kspace.itws")
        rows = _application_rows(sender)
        assert len(rows) == 4
        select_metadata_rows(sender, rows[:2])
        replay, _ = _replay_selected_copy(sender, target.copy(deep=True))
        xr.testing.assert_identical(replay["converted"], calibrate(target))
        partial = manager_details_panel._provenance_step_clipboard_payload(
            QtWidgets.QApplication.clipboard().mimeData()
        )
        assert partial is not None
        assert [op.op for op in partial.operations] == [
            "kspace_work_function",
            "kspace_set_normal",
        ]
        assert all(op.group is None for op in partial.operations)

        select_metadata_rows(sender, rows[:-1])
        replay, payload = _replay_selected_copy(sender, target.copy(deep=True))
        xr.testing.assert_identical(replay["converted"], expected)
        assert node.imagetool is None

    with manager_context() as receiver:
        index = receiver.add_imagetool(window(target), show=False)
        source = receiver._node_for_target(index).uid
        result = receiver._operations.submit(
            RenameOperation(name="target"),
            {"data": Follow(source)},
            placement="detach",
            output_name="renamed",
        )
        pasted = _paste_copied_steps(
            receiver, receiver._node_for_target(result).index, payload
        )
        xr.testing.assert_identical(pasted, expected)
        graph = receiver._operations.graph
        assert len(graph.operation_group(result, graph.source_revision(result))) == 3
        changed = target.copy(data=target.data + 50).assign_coords(hv=52.0)
        receiver.get_imagetool(source).slicer_area.replace_source_data(changed)
        graph.refresh(result)
        xr.testing.assert_identical(
            receiver._node_for_target(result).current_source_data(),
            calibrate(changed).kspace.convert(jacobian=True),
        )


def test_manager_copy_paste_structured_provenance_steps(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source_base = _provenance_paste_test_data("source")
    source_operations = (
        AssignAttrsOperation(attrs={"copied": "yes"}),
        QSelAggregationOperation(dims=("z",)),
    )
    source_spec = full_data(*source_operations)
    source_data = source_spec.apply(source_base)

    dest_base = _provenance_paste_test_data("dest") + 100.0
    dest_seed_op = ScriptCodeOperation(
        label="Keep existing destination provenance",
        code="derived = derived.assign_attrs({'existing': 'yes'})",
    )
    dest_spec = script(
        dest_seed_op,
        start_label="Start from destination data",
        seed_code="derived = data",
        active_name="derived",
    )
    dest_data = replay_script_provenance(
        dest_spec, {"data": dest_base}, authorize=_authorize_execution
    )

    with manager_context() as manager:
        source_tool = itool(source_data, manager=False, execute=False)
        assert isinstance(source_tool, erlab.interactive.imagetool.ImageTool)
        source_index = manager.add_imagetool(
            source_tool,
            show=False,
            provenance_spec=source_spec,
        )
        dest_tool = itool(dest_data, manager=False, execute=False)
        assert isinstance(dest_tool, erlab.interactive.imagetool.ImageTool)
        dest_index = manager.add_imagetool(
            dest_tool,
            show=False,
            provenance_spec=dest_spec,
        )

        clipboard = QtWidgets.QApplication.clipboard()
        clipboard.clear()
        manager.tree_view.clearSelection()
        select_tools(manager, [source_index])
        manager._update_info()
        select_calculations(manager, 0, 1)
        qtbot.keyClick(
            manager.metadata_derivation_list,
            QtCore.Qt.Key.Key_C,
            QtCore.Qt.KeyboardModifier.ControlModifier,
        )
        qtbot.keyRelease(manager.metadata_derivation_list, QtCore.Qt.Key.Key_Control)

        payload = manager_details_panel._provenance_step_clipboard_payload(
            clipboard.mimeData()
        )
        assert payload is not None
        assert payload.operations == source_operations
        assert clipboard.mimeData().hasFormat(
            manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME
        )
        copied_namespace = _exec_generated_code(
            clipboard.text(),
            {"data": dest_data.copy(deep=True)},
        )
        copied_result = copied_namespace["derived"]
        assert isinstance(copied_result, xr.DataArray)
        expected = source_spec.apply(dest_data)
        xr.testing.assert_identical(copied_result, expected)

        manager.tree_view.clearSelection()
        select_tools(manager, [dest_index])
        manager._update_info()
        select_metadata_rows(manager, [0])
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert manager._metadata_paste_steps_action in menu.actions()
        assert manager._metadata_paste_steps_action.isEnabled()

        manager.metadata_derivation_list.setFocus()
        qtbot.keyClick(
            manager.metadata_derivation_list,
            QtCore.Qt.Key.Key_V,
            QtCore.Qt.KeyboardModifier.ControlModifier,
        )
        qtbot.keyRelease(manager.metadata_derivation_list, QtCore.Qt.Key.Key_Control)
        xr.testing.assert_identical(dest_tool.slicer_area._data, expected)

        replayed = _replay_full_copy(manager, dest_base.copy(deep=True), monkeypatch)[
            "derived"
        ]
        xr.testing.assert_identical(replayed, expected)

        bad_mime = QtCore.QMimeData()
        bad_mime.setData(
            manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME,
            b"{not-json",
        )
        clipboard.setMimeData(bad_mime)
        failures: list[str] = []
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_unavailable",
            lambda reason: failures.append(reason),
        )
        before = dest_tool.slicer_area._data.copy(deep=True)
        manager._paste_provenance_steps_from_clipboard()
        assert failures
        xr.testing.assert_identical(dest_tool.slicer_area._data, before)


def test_manager_copied_nonuniform_steps_use_physical_inputs(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data().assign_coords(x=[0.0, 0.2, 1.0])
    operations = (QSelAggregationOperation(dims=("z",)),)
    spec = script(
        *operations,
        start_label="Start from notebook data",
        seed_code="derived = data",
        active_name="derived",
    )
    expected = operations[0].apply(data)

    with manager_context() as manager:
        tool = itool(expected, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        index = manager.add_imagetool(tool, show=False, provenance_spec=spec)
        select_tools(manager, [index])
        manager._update_info()
        select_calculations(manager, 0)
        manager._copy_selected_derivation_code()

        clipboard = QtWidgets.QApplication.clipboard()
        code = clipboard.text()
        copied = _exec_generated_code(code, {"data": data})
        xr.testing.assert_identical(copied["derived"], expected)
        assert "restore_nonuniform" not in code
        assert "_idx" not in code
        assert ".copy(" not in code
        payload = manager_details_panel._provenance_step_clipboard_payload(
            clipboard.mimeData()
        )
        assert payload is not None
        assert payload.operations == operations
        xr.testing.assert_identical(
            _exec_generated_code(payload.spec.code(), {"data": data})[
                payload.spec.output_name
            ],
            expected,
        )


@pytest.mark.parametrize("selected_rows", [(0,), (0, 1)])
def test_manager_copied_partial_script_steps_keep_selected_output(
    selected_rows: tuple[int, ...],
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data() - 12.0
    spec = script(
        ScriptCodeOperation(
            label="Offset magnitude",
            code="print(derived.shape)\nderived = np.abs(derived) + 1",
        ),
        QSelAggregationOperation(dims=("z",)),
        ScriptCodeOperation(label="Scale result", code="result = derived * 2"),
        start_label="Use notebook data",
        seed_code="derived = data",
        active_name="result",
    )
    with manager_context() as manager:
        tool = itool(data, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        index = manager.add_imagetool(tool, show=False, provenance_spec=spec)
        select_tools(manager, [index])
        manager._update_info()
        select_calculations(manager, *selected_rows)
        code = _copy_selected_code(manager)
        inspected = []
        copied = _exec_generated_code(code, {"data": data, "print": inspected.append})
        expected = np.abs(data) + 1
        if len(selected_rows) > 1:
            expected = expected.qsel.mean("z")
        xr.testing.assert_identical(copied["derived"], expected)
        assert inspected == [data.shape]
        assert "result" not in copied
        # The final dtype conversion can need a temporary. Do not emit
        # a separate assignment for the program's seed or compute twice.
        assert code.count("np.abs(") == 1
        assert ".copy(" not in code
        assert not any(
            isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
            for node in ast.walk(ast.parse(code))
        )


@pytest.mark.parametrize("shift_name", ["shift", "offsets", "derived"])
def test_manager_copy_paste_bound_shift_steps_keeps_live_dependency(
    qtbot,
    shift_name: str,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source_data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
        name="source",
    )
    shift_data = xr.DataArray(
        [0.0, 0.1, -0.1],
        dims="x",
        coords={"x": np.arange(3)},
        name="shift",
    )
    target_data = source_data + 100.0
    operation = ShiftFromInputOperation(negate=True, along="eV")

    with manager_context() as manager:
        source_tool = itool(source_data, manager=False, execute=False)
        shift_tool = itool(shift_data, manager=False, execute=False)
        assert isinstance(source_tool, erlab.interactive.imagetool.ImageTool)
        assert isinstance(shift_tool, erlab.interactive.imagetool.ImageTool)
        source_index = manager.add_imagetool(source_tool, show=False)
        shift_index = manager.add_imagetool(shift_tool, show=False)
        shift_node = manager._node_for_target(shift_index)
        bound_spec = _legacy_two_input_spec(
            manager,
            (source_index, shift_index),
            operation,
            active_name="shifted",
            data_role="source",
            input_names=("data", shift_name),
        )
        source_expected = erlab.analysis.transform.shift(
            source_data, -shift_data, along="eV"
        )
        source_child = itool(source_expected, manager=False, execute=False)
        assert isinstance(source_child, erlab.interactive.imagetool.ImageTool)
        source_child_uid = manager.add_imagetool_child(
            source_child,
            source_index,
            show=False,
            provenance_spec=bound_spec,
            source_state="fresh",
        )
        target_tool = itool(target_data, manager=False, execute=False)
        assert isinstance(target_tool, erlab.interactive.imagetool.ImageTool)
        target_index = manager.add_imagetool(target_tool, show=False)
        target_node = manager._node_for_target(target_index)

        manager.tree_view.clearSelection()
        select_child_tool(manager, source_child_uid)
        manager._update_info(uid=source_child_uid)
        operation_rows = [
            index
            for index, item in enumerate(
                metadata_items(manager.metadata_derivation_list)
            )
            if (
                isinstance(
                    row := item.data(
                        0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE
                    ),
                    _ProvenanceDisplayRow,
                )
                and row.replay_ref is not None
                and row.replay_ref.operation_index == 0
            )
        ]
        assert len(operation_rows) == 1
        select_metadata_rows(manager, operation_rows)
        manager._copy_selected_derivation_code()
        payload = manager_details_panel._provenance_step_clipboard_payload(
            QtWidgets.QApplication.clipboard().mimeData()
        )
        assert payload is not None
        (recorded,) = payload.operations
        assert recorded.model_dump_json() == operation.model_dump_json()
        selected = payload.spec.lineage()[-1]
        assert (
            selected.producer.origin("shift").entry_id
            == manager._node_for_target(shift_index).uid
        )
        assert payload.spec.history.input_names[selected.revision_id] == {
            "data": "data",
            "shift": shift_name,
        }
        assert payload.source_graph_id == manager._operations.graph.link_id
        assert not any(
            isinstance(item, ScriptCodeOperation) for item in payload.operations
        )

        copied = _exec_generated_code(
            QtWidgets.QApplication.clipboard().text(),
            {
                "data": target_data.copy(deep=True),
                shift_name: shift_data.copy(deep=True),
            },
        )
        target_expected = erlab.analysis.transform.shift(
            target_data, -shift_data, along="eV"
        )
        xr.testing.assert_identical(copied["shifted"], target_expected)

        manager.tree_view.clearSelection()
        select_tools(manager, [target_index])
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()
        xr.testing.assert_identical(target_tool.slicer_area._data, target_expected)
        target_spec = target_node.displayed_provenance_spec
        assert target_spec is not None
        assert target_spec.primary_input == "data"
        assert len(target_spec.steps) == 1
        assert isinstance(target_spec.steps[0].operation, ShiftFromInputOperation)
        assert target_spec.steps[0].operation.negate is True
        assert target_spec.steps[0].operation.along == "eV"
        assert target_spec.steps[0].input_bindings == {"shift": shift_name}
        assert [item.node_uid for item in target_spec.script_inputs] == [
            None,
            shift_node.uid,
        ]
        assert not any(
            isinstance(item, ScriptCodeOperation) for item in target_spec.operations
        )
        assert manager.dependency_status_for_uid(target_node.uid) == "current"

        updated_shift = shift_data + 0.05
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(shift_index, updated_shift)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(target_node.uid) == "changed",
            timeout=5000,
        )
        xr.testing.assert_identical(target_tool.slicer_area._data, target_expected)
        assert manager._operations.update(target_node.uid)
        xr.testing.assert_identical(
            target_tool.slicer_area._data,
            erlab.analysis.transform.shift(target_data, -updated_shift, along="eV"),
        )
        assert manager.dependency_status_for_uid(target_node.uid) == "current"


def _history_window(data):
    return itool(data, manager=False, execute=False)


def _copy_calculations(manager, index):
    manager.tree_view.clearSelection()
    select_tools(manager, [index])
    manager._update_info()
    rows = [
        item
        for item in metadata_items(manager.metadata_derivation_list)
        if item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE).operation
    ]
    select_metadata_items(manager, rows)
    clipboard = QtWidgets.QApplication.clipboard()
    clipboard.clear()
    menu = manager._build_metadata_derivation_menu()
    action = manager._metadata_copy_selected_action
    assert action.isEnabled()
    trigger_menu_action(menu, action)
    assert clipboard.mimeData().hasFormat(
        manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME
    )
    return clipboard.text()


@pytest.mark.parametrize(
    ("b_index", "c_index"), [(1, 2), (2, 1)], ids=["B-first", "C-first"]
)
@pytest.mark.parametrize("auto", [False, True], ids=["update", "auto"])
def test_paste_uses_the_same_input_for_both_destinations(
    manager_context, qtbot, b_index, c_index, auto
):
    a = xr.DataArray(np.full((3, 4), 11.0), dims=("x", "y"), name="scan")
    b = xr.full_like(a, 5)
    c = xr.full_like(a, -23)
    with manager_context() as manager:
        for scan in (a, b, c) if b_index < c_index else (a, c, b):
            manager.add_imagetool(_history_window(scan), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] - tools[b_index], manager=True, execute=False)
        code = _copy_calculations(manager, 3)
        copied = _exec_generated_code(code, {"data": c, "other": b})
        xr.testing.assert_identical(copied["derived"], c - b)
        graph = manager._operations.graph
        b_image, c_image = tools[b_index], tools[c_index]
        original = graph.current_revision(b_image.uid)
        manager.tree_view.clearSelection()
        select_tools(manager, [1, 2])
        observed = []
        areas = b_image.tool.slicer_area, c_image.tool.slicer_area

        def observe():
            observed.append(tuple(area.displayed_data.copy() for area in areas))

        for area in areas:
            area.sigSourceDataChanged.connect(observe)
        try:
            manager._paste_provenance_steps_from_clipboard()
        finally:
            for area in areas:
                area.sigSourceDataChanged.disconnect(observe)
        assert observed
        for shown_b, shown_c in observed:
            xr.testing.assert_identical(shown_b, b - b)
            xr.testing.assert_identical(shown_c, c - b)
        xr.testing.assert_identical(b_image.data, b - b)
        xr.testing.assert_identical(c_image.data, c - b)
        assert not graph.followed_entries(b_image.uid)
        assert graph.followed_entries(c_image.uid) == {b_image.uid}
        assert not graph.is_stale(b_image.uid)
        assert graph.is_stale(c_image.uid)
        recorded = graph.revision(graph.source_revision(c_image.uid)).producer
        assert recorded.revisions_by_slot()["other"] == original
        assert dict(graph.update_inputs(c_image.uid))["other"] == Follow(b_image.uid)
        revised = graph.current_revision(b_image.uid)
        assert dict(graph.next_inputs(c_image.uid))["other"] == revised
        if auto:
            graph.set_auto(c_image.uid, enabled=True)
            qtbot.wait_until(lambda: not graph.is_stale(c_image.uid))
        else:
            assert manager._operations.update(c_image.uid)
        xr.testing.assert_identical(c_image.data, c - (b - b))
        assert not graph.is_stale(c_image.uid)
        refreshed = graph.revision(graph.source_revision(c_image.uid)).producer
        assert refreshed.revisions_by_slot()["other"] == revised
        xr.testing.assert_identical(tools[3].data, a - b)
        assert graph.is_stale(tools[3].uid)


@pytest.mark.usefixtures("approve_pasted_code")
@pytest.mark.parametrize("operand", ["repeated", "secondary", "primary"])
@pytest.mark.parametrize("route", ["copy", "paste", "transfer"])
def test_copy_selected_released_mask_in_native_calculation(
    manager_context, tmp_path, monkeypatch, operand, route
):
    from erlab._provenance import FileVersion
    from tests.interactive.imagetool.manager.workspace._support import (
        _released_workspace,
    )

    monkeypatch.chdir(tmp_path)
    scan = xr.DataArray(
        np.arange(20, dtype=np.float32).reshape(4, 5),
        coords={"x": np.arange(4.0), "y": np.arange(5.0)},
        name="scan",
    )
    for offset in (1, 5):
        (scan + offset).to_netcdf(f"input-{offset}.nc", engine="h5netcdf")
    path = _released_workspace(tmp_path, "v3.30.1-console-images")
    target = scan - 7
    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        tools = ToolsNamespace(manager)
        mask = tools[3]
        xr.testing.assert_identical(mask.data, (scan + 1 > 2).astype(float))
        if route == "transfer" and operand == "primary":
            # The released workspace recorded a path but no file version.
            tools[1].tool.slicer_area.reload()
            graph = manager._operations.graph
            scan_revision = graph.revision(graph.source_revision(tools[1].uid))
            assert scan_revision.backing == FileVersion.capture("input-5.nc")
        index = manager.ntools
        if operand == "repeated":
            total = mask + mask
            expected = (target > 2).astype(float) * 2
        elif operand == "secondary":
            total = tools[1] + mask
            expected = target + (scan + 1 > 2).astype(float)
        else:
            total = mask + tools[1]
            expected = (target > 2).astype(float) + (scan + 5)
        tools.itool(total, manager=True, execute=False)
        code = _copy_calculations(manager, index)
        if route == "copy":
            payload = manager_details_panel._provenance_step_clipboard_payload(
                QtWidgets.QApplication.clipboard().mimeData()
            )
            selection = payload.spec
            names = selection.history.source_names(
                selection.lineage(), selected_only=True
            )
            other = scan + (5 if operand == "primary" else 1)
            namespace = {
                name: target if key == selection.primary else other
                for key, name in names.items()
            }
            copied = _exec_generated_code(code, namespace)
            xr.testing.assert_identical(copied["derived"], expected)
            assert len(names) == (1 if operand == "repeated" else 2)
            return

        def fail_paste(_title, error, **_kwargs):
            raise error

        mime_type = manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME
        payload = bytes(QtWidgets.QApplication.clipboard().mimeData().data(mime_type))

        def paste(receiver, expected_sources):
            monkeypatch.setattr(
                receiver._provenance_edit_controller, "_show_failed", fail_paste
            )
            destination = receiver.add_imagetool(_history_window(target), show=False)
            receiver.tree_view.clearSelection()
            result = _paste_copied_steps(receiver, destination, payload)
            xr.testing.assert_identical(result, expected)
            uid = receiver._node_for_target(destination).uid
            assert receiver._operations.graph.followed_entries(uid) == expected_sources

        if route == "paste":
            expected_sources = {
                "primary": {tools[1].uid},
                "secondary": {tools[0].uid},
                "repeated": set(),
            }
            paste(manager, expected_sources[operand])
            return

    with manager_context() as receiver:
        paste(receiver, set())


def test_selected_addition_uses_current_alignment(manager_context, monkeypatch):
    left = xr.DataArray(
        np.arange(6.0).reshape(2, 3), coords={"y": [0, 1], "x": [0, 1, 2]}
    )
    right = (left + 10).assign_coords(x=[1, 2, 3])
    with manager_context() as manager:
        for scan in (left, right):
            manager.add_imagetool(_history_window(scan), show=False)
        tools = ToolsNamespace(manager)
        with xr.set_options(arithmetic_join="outer"):
            tools.itool(tools[0] + tools[1], manager=True, execute=False)
            xr.testing.assert_identical(tools[2].data, left + right)
        with xr.set_options(arithmetic_join="inner"):
            expected = left + right
            tools.itool(tools[0] + 100, manager=True, execute=False)
            select_tools(manager, [2])
            manager._update_info()
            (row,) = _application_rows(manager)
            select_metadata_rows(manager, [row])
            manager._copy_selected_derivation_code()
            clipboard = QtWidgets.QApplication.clipboard()
            payload = manager_details_panel._provenance_step_clipboard_payload(
                clipboard.mimeData()
            )
            assert payload is not None
            copied = _exec_generated_code(
                clipboard.text(), {"data": left, "other": right}
            )
            xr.testing.assert_identical(copied[payload.spec.output_name], expected)
            manager.tree_view.clearSelection()
            select_tools(manager, [3])
            manager._update_info()
            monkeypatch.setattr(
                manager._provenance_edit_controller,
                "_show_failed",
                lambda _title, exc, **kwargs: pytest.fail(str(exc)),
            )
            manager._paste_provenance_steps_from_clipboard()
            xr.testing.assert_identical(tools[3].data, expected + 100)
            graph = manager._operations.graph
            xr.testing.assert_identical(
                graph.data(graph.refresh(tools[3].uid)), expected + 100
            )


@pytest.mark.parametrize("destination", ["calculated", "raw", "script", "child"])
def test_paste_preserves_both_operations(manager_context, monkeypatch, destination):
    scan = _provenance_paste_test_data("scan").assign_coords(z=np.arange(5.0))
    with manager_context() as manager:
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_failed",
            lambda _title, exc, **kwargs: pytest.fail(str(exc)),
        )
        manager.add_imagetool(_history_window(scan), show=False)
        tools = ToolsNamespace(manager)
        result = tools[0].thin(z=2)
        tools.itool(result.qsel.mean("x"), manager=True, execute=False)
        select_tools(manager, [1])
        manager._update_info()
        rows = _application_rows(manager)
        assert len(rows) == 2
        select_metadata_rows(manager, rows)
        _, payload = _replay_selected_copy(manager, scan)

        target = 2
        if destination == "calculated":
            tools.itool(tools[0] + 1, manager=True, execute=False)
        elif destination == "script":
            # A named result such as a converted map must not use its
            # output name to look up the input of the pasted operation.
            copied = json.loads(payload)
            roots = copied["selection"]["history"]["roots"]
            roots[next(iter(roots))] = "converted"
            payload = json.dumps(copied).encode()
            manager.add_imagetool(
                _history_window(scan + 1),
                show=False,
                provenance_spec=script(
                    start_label="Input",
                    active_name="scan",
                    seed_code="scan = data + 1",
                ),
                replay_source_data=scan,
            )
        else:
            manager.add_imagetool(_history_window(scan + 1), show=False)
            if destination == "child":
                target = manager.add_imagetool_child(
                    _history_window(scan + 1),
                    target,
                    show=False,
                    source_spec=full_data(),
                )
        node = manager._node_for_target(target)
        graph = manager._operations.graph
        manager.tree_view.clearSelection()
        pasted = _paste_copied_steps(manager, target, payload)
        lineage = graph.recorded_lineage(graph.refresh(node.uid))
        steps = [row.producer for row in lineage[-2:]]
        assert [step.operation.op for step in steps] == ["thin", "qsel_aggregate"]
        xr.testing.assert_identical(pasted, (scan + 1).thin(z=2).qsel.mean("x"))


@pytest.mark.parametrize("provider", ["live", "raw", "resolved", "live_resolved"])
@pytest.mark.parametrize("reverse", [False, True], ids=["plane", "reverse"])
def test_paste_selects_auxiliary_plane_once(
    manager_context, tmp_path, provider, reverse
):
    from erlab._provenance._operations import ArithmeticOperation

    stack = xr.DataArray(np.arange(24.0).reshape(2, 3, 4), dims=("z", "x", "y"))
    index = {"x": slice(None, None, -1)} if reverse else {"z": 0}
    expected = stack.isel(index)
    target = xr.full_like(expected, 50)
    plane = full_data(IselOperation(kwargs=index))
    with manager_context() as manager:
        manager.add_imagetool(_history_window(target), show=False)
        node = manager._node_for_target(0)
        graph = manager._operations.graph
        if provider.startswith("live"):
            manager.add_imagetool(_history_window(stack), show=False)
            correction = manager._lineage_controller._script_input_for_node(
                manager._node_for_target(1), name="correction", source_spec=plane
            )
            if provider == "live_resolved":
                path = tmp_path / "fallback.nc"
                expected.to_netcdf(path, engine="h5netcdf")
                correction = correction.model_copy(
                    update={
                        "fallback_role": "resolved",
                        "provenance_spec": _manager_replay_file_spec(path).model_dump(
                            mode="json"
                        ),
                    }
                )
        else:
            path = tmp_path / "correction.nc"
            value = stack if provider == "raw" else expected
            value.to_netcdf(path, engine="h5netcdf")
            correction = ScriptInput(
                name="correction",
                source_spec=plane,
                provenance_spec=_manager_replay_file_spec(path),
                fallback_role=provider,
            )
        program = script(
            start_label="Subtract correction",
            active_name="corrected",
            primary_input="data",
            script_inputs=(ScriptInput(name="data"), correction),
            steps=(
                ReplayStep(
                    operation=ArithmeticOperation(symbol="-"),
                    input_bindings={"other": "correction"},
                ),
            ),
        )
        selected = SelectedSteps.from_program(program)
        copied = _exec_generated_code(
            selected.code(),
            {
                "data": target,
                "correction": expected if provider == "resolved" else stack,
            },
        )
        xr.testing.assert_identical(copied["corrected"], target - expected)
        manager._operations.paste(
            (node.uid,),
            selected,
            source_graph_id=graph.link_id if provider.startswith("live") else None,
        )
        xr.testing.assert_identical(node.current_public_data(), target - expected)
        if provider == "live_resolved":
            second = manager.add_imagetool(_history_window(target), show=False)
            other = manager._node_for_target(second)
            manager._operations.paste((other.uid,), selected, source_graph_id=None)
            xr.testing.assert_identical(other.current_public_data(), target - expected)
        if provider.startswith("live"):
            manager._data_replace([stack + 7], [1])
            assert manager._operations.update(node.uid)
            xr.testing.assert_identical(
                node.current_public_data(), target - (stack + 7).isel(index)
            )


@pytest.mark.parametrize(
    "index", [{"z": 1}, {"x": slice(None, None, -1)}], ids=["plane", "reverse"]
)
@pytest.mark.parametrize("from_disk", [False, True])
def test_paste_uses_saved_selection_after_source_closes(
    manager_context, monkeypatch, index, from_disk, tmp_path, qtbot
):
    from erlab._provenance._operations import ArithmeticOperation

    stack = xr.DataArray(np.arange(24.0).reshape(2, 3, 4), dims=("z", "x", "y"))
    selected = stack.isel(index)
    scan = xr.full_like(selected, 50)
    target = scan + 7
    with manager_context() as manager:
        manager.add_imagetool(_history_window(scan), show=False)
        path = tmp_path / "correction.nc"
        if from_disk:
            stack.to_netcdf(path, engine="h5netcdf")
            open_netcdf_scans(qtbot, manager, [path])
        else:
            manager.add_imagetool(_history_window(stack), show=False)
        capture = manager._lineage_controller._script_input_for_node
        correction = capture(
            manager._node_for_target(1),
            name="correction",
            source_spec=full_data(IselOperation(kwargs=index)),
        )
        saved = manager._provenance_revisions.add(selected)
        program = script(
            start_label="Subtract correction",
            active_name="corrected",
            primary_input="data",
            script_inputs=(
                capture(manager._node_for_target(0), name="data"),
                correction.model_copy(update={"resolved_revision_id": saved}),
            ),
            steps=(
                ReplayStep(
                    operation=ArithmeticOperation(symbol="-"),
                    input_bindings={"other": "correction"},
                ),
            ),
        )
        result = manager.add_imagetool(
            _history_window(scan - selected), provenance_spec=program, show=False
        )
        manager._set_metadata_node(manager._node_for_target(result))
        select_calculations(manager, 0)
        copied, payload = _replay_selected_copy(manager, target, correction=stack)
        xr.testing.assert_identical(copied["corrected"], target - selected)
        manager._remove_imagetool(1)
        destination = manager.add_imagetool(_history_window(target), show=False)
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_failed",
            lambda _title, exc, **kwargs: pytest.fail(str(exc)),
        )
        manager.tree_view.clearSelection()
        pasted = _paste_copied_steps(manager, destination, payload)
        xr.testing.assert_identical(pasted, target - selected)
        if from_disk:
            (stack + 2).to_netcdf(path, engine="h5netcdf")
            node = manager._node_for_target(destination)
            monkeypatch.setattr(
                manager._lineage_controller,
                "confirm_disk_reload",
                lambda windows, files: True,
            )
            manager._lineage_controller.reload_selected(disk_targets=(node.uid,))
            xr.testing.assert_identical(
                node.current_source_data(), target - (selected + 2)
            )


@pytest.mark.parametrize("rows", [(0, 1), (1,)], ids=["whole", "concat"])
def test_copy_steps_reuses_rebound_input(manager_context, rows):
    scan = _provenance_paste_test_data().isel(z=0)
    target = scan + 7
    concat = ConcatOperation(input_count=2, dim="repeat")
    program = script(
        start_label="Repeat the filtered scan",
        active_name="repeated",
        primary_input="data",
        script_inputs=(ScriptInput(name="data"),),
        steps=(
            ReplayStep(operation=GaussianFilterOperation(sigma={"x": 1.0})),
            ReplayStep(operation=concat, input_bindings={"other_0": "data"}),
        ),
    )
    filtered = erlab.analysis.image.gaussian_filter(scan, sigma={"x": 1.0})
    with manager_context() as manager:
        result = manager.add_imagetool(
            _history_window(xr.concat([filtered, filtered], **concat.kwargs)),
            provenance_spec=program,
            show=False,
        )
        manager._set_metadata_node(manager._node_for_target(result))
        select_calculations(manager, *rows)
        copied, payload = _replay_selected_copy(manager, target)
        value = (
            erlab.analysis.image.gaussian_filter(target, sigma={"x": 1.0})
            if 0 in rows
            else target
        )
        expected = xr.concat([value, value], **concat.kwargs)
        if 0 in rows:
            xr.testing.assert_identical(
                replay_script_provenance(program, {"data": target}), expected
            )
        destination = manager.add_imagetool(_history_window(target), show=False)
        manager.tree_view.clearSelection()
        pasted = _paste_copied_steps(manager, destination, payload)
        xr.testing.assert_identical(pasted, expected)
        xr.testing.assert_identical(copied["repeated"], expected)


def test_paste_keeps_separate_selections_from_one_stack(manager_context):
    from erlab._provenance._operations import ArithmeticOperation

    stack = xr.DataArray(np.arange(24.0).reshape(2, 3, 4), dims=("z", "x", "y"))
    target = xr.full_like(stack.isel(z=0), 50)
    with manager_context() as manager:
        manager.add_imagetool(_history_window(target), show=False)
        manager.add_imagetool(_history_window(stack), show=False)
        node = manager._node_for_target(0)
        graph = manager._operations.graph
        names = ("background", "offset")
        corrections = tuple(
            manager._lineage_controller._script_input_for_node(
                manager._node_for_target(1),
                name=name,
                source_spec=full_data(IselOperation(kwargs={"z": index})),
            )
            for index, name in enumerate(names)
        )
        program = script(
            start_label="Correct signal",
            active_name="corrected",
            primary_input="data",
            script_inputs=(ScriptInput(name="data"), *corrections),
            steps=tuple(
                ReplayStep(
                    operation=ArithmeticOperation(symbol=symbol),
                    input_bindings={"other": name},
                )
                for symbol, name in zip(("-", "+"), names, strict=True)
            ),
        )
        selected = SelectedSteps.model_validate_json(
            SelectedSteps.from_program(program).model_dump_json()
        )
        manager._operations.paste((node.uid,), selected, source_graph_id=graph.link_id)
        expected = target - stack.isel(z=0) + stack.isel(z=1)
        xr.testing.assert_identical(node.current_public_data(), expected)
        copied = _exec_generated_code(
            selected.code(), {"data": target, "background": stack, "offset": stack}
        )
        xr.testing.assert_identical(copied["corrected"], expected)


@pytest.mark.parametrize("shared", [False, True], ids=["distinct", "duplicate"])
@pytest.mark.parametrize("action", ["python", "paste"])
def test_copy_steps_preserves_both_auxiliary_windows(manager_context, shared, action):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    target, b, c = scan + 100, scan + 2, scan + 17
    with manager_context() as manager:
        for data in (scan, scan + 1):
            manager.add_imagetool(_history_window(data), show=False)
        if shared:
            manager._operations.observe(manager._node_for_target(1))
            manager.duplicate_imagetool(1)
        else:
            manager.add_imagetool(_history_window(scan + 1), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] - tools[1] + tools[2], manager=True, execute=False)
        revision = manager._operations.graph.current_revision
        assert (revision(tools[1].uid) == revision(tools[2].uid)) == shared
        code = _copy_calculations(manager, 3)
        if action == "python":
            copied = _exec_generated_code(
                code, {"data": target, "other": b, "other_2": c}
            )
            actual = copied["derived"]
        else:
            manager._data_replace([b, c], [1, 2])
            manager.add_imagetool(_history_window(target), show=False)
            manager.tree_view.clearSelection()
            select_tools(manager, [4])
            manager._update_info()
            manager._paste_provenance_steps_from_clipboard()
            actual = tools[4].data
        xr.testing.assert_identical(actual, target - b + c)


@pytest.mark.parametrize("operand", ["duplicate", "source", "repeated"])
def test_copy_steps_identifies_inputs_that_share_one_revision(
    manager_context, operand, monkeypatch
):
    from erlab._provenance._operations import ArithmeticOperation

    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "eV"))
    target = scan + 100
    with manager_context() as manager:
        manager.add_imagetool(_history_window(scan), show=False)
        source = manager._node_for_target(0)
        graph = manager._operations.graph
        manager._operations.observe(source)
        primary = Follow(source.uid)
        auxiliary = primary
        if operand == "duplicate":
            duplicate = manager.duplicate_imagetool(0)
            auxiliary = Follow(manager._node_for_target(duplicate).uid)
        elif operand == "source":
            auxiliary = Follow(source.uid, "source")
        destination = manager.add_imagetool(_history_window(target), show=False)
        uid = manager._operations.submit(
            ArithmeticOperation(symbol="-"),
            {"data": primary, "other": auxiliary},
            placement="detach",
            output_name="difference",
        )
        result = manager._node_for_target(uid)
        application = graph.revision(graph.source_revision(uid)).producer
        assert application.operands[0][1] == application.operands[1][1]
        manager._set_metadata_node(result)
        select_metadata_rows(manager, _application_rows(manager))
        copied, payload = _replay_selected_copy(manager, target, other=scan)
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_failed",
            lambda _title, exc, **kwargs: pytest.fail(str(exc)),
        )
        manager.tree_view.clearSelection()
        pasted = _paste_copied_steps(manager, destination, payload)
        expected = target - (target if operand == "repeated" else scan)
        xr.testing.assert_identical(pasted, expected)
        xr.testing.assert_identical(copied["difference"], expected)
        node = manager._node_for_target(destination)
        if operand == "repeated":
            assert not graph.followed_entries(node.uid)
        else:
            assert list(graph.update_inputs(node.uid))[-1] == ("other", auxiliary)
            other = manager._node_for_target(auxiliary.entry_id)
            other.slicer_area.replace_source_data(scan + 2)
            graph.refresh(node.uid)
            xr.testing.assert_identical(node.current_source_data(), target - (scan + 2))


@pytest.mark.parametrize("branch", ["duplicate", "dependent"])
def test_copy_steps_keeps_unselected_branch_of_shared_calculation(
    manager_context, monkeypatch, branch
):
    from erlab._provenance._operations import ArithmeticOperation

    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "eV"))
    target = scan + 100
    with manager_context() as manager:

        def derive(symbol, source, scalar=None, **others):
            return manager._operations.submit(
                ArithmeticOperation(symbol=symbol, scalar=scalar),
                {"data": Follow(source), **others},
                placement="detach",
                output_name="derived",
            )

        manager.add_imagetool(_history_window(scan), show=False)
        left = derive("*", manager._node_for_target(0).uid, 2)
        if branch == "duplicate":
            copy = manager.duplicate_imagetool(manager._node_for_target(left).index)
            right = manager._node_for_target(copy).uid
            other = scan * 2
        else:
            right = derive("+", left, 5)
            other = scan * 2 + 5
        result = derive("-", left, other=Follow(right))
        destination = manager.add_imagetool(_history_window(target), show=False)
        manager._set_metadata_node(manager._node_for_target(result))
        # Select (A * 2) - B, leaving the steps that produced B unselected.
        selected = []
        for item in metadata_items(manager.metadata_derivation_list):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if row and row.operation and row.script_input_path in ((), (0,)):
                selected.append(item)
        assert len(selected) == 2
        select_metadata_items(manager, selected)
        monkeypatch.setattr(
            manager._provenance_edit_controller, "_show_unavailable", pytest.fail
        )
        # The graph must order the operands even if the view sends the result first.
        items = manager._selected_derivation_items()
        monkeypatch.setattr(manager, "_selected_derivation_items", lambda: items[::-1])
        copied, payload = _replay_selected_copy(manager, target, other=other)
        expected = target * 2 - other
        xr.testing.assert_identical(copied["derived"], expected)
        manager.tree_view.clearSelection()
        pasted = _paste_copied_steps(manager, destination, payload)
        xr.testing.assert_identical(pasted, expected)
        node = manager._node_for_target(destination)
        graph = manager._operations.graph
        assert graph.followed_entries(node.uid) == {right}


def test_import_does_not_reconnect_an_input_in_an_older_branch(
    manager_context, tmp_path, monkeypatch
):
    from erlab._provenance._operations import ArithmeticOperation

    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "eV"))
    previous = tmp_path / "previous.itws"
    with manager_context() as manager:

        def add(data):
            return manager._node_for_target(
                manager.add_imagetool(_history_window(data), show=False)
            )

        original = add(scan + 1000)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(previous)
        original.slicer_area.replace_source_data(scan + 10)
        first = add(scan)
        difference = ArithmeticOperation(symbol="-")
        operations = manager._operations
        result = operations.submit(
            difference,
            {"data": Follow(first.uid), "other": Follow(original.uid)},
            placement="detach",
            output_name="difference",
        )
        child = operations.submit(
            ArithmeticOperation(symbol="*", scalar=2),
            {"data": Follow(result)},
            placement="detach",
            output_name="doubled",
        )
        alternative = add(scan + 20)
        operations.observe(alternative)
        graph = operations.graph
        graph.edit_application(
            result,
            graph.source_revision(result),
            difference,
            changed_inputs={"other": Follow(alternative.uid)},
        )
        assert graph.is_stale(child)
        previous_uid = original.uid
        manager.remove_imagetool(original.index)
        assert not graph.followers(previous_uid)
        assert controller.loading._load_workspace_file(
            previous, replace=False, associate=False, mark_dirty=True, select=False
        )
        destination = add(scan + 40)
        manager._set_metadata_node(manager._node_for_target(child))
        # Copy the subtraction in the child's accepted history, before Update.
        selected = []
        for item in metadata_items(manager.metadata_derivation_list):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if row and row.operation == difference:
                selected.append(item)
        assert len(selected) == 1
        select_metadata_items(manager, selected)
        editor = manager._provenance_edit_controller
        monkeypatch.setattr(editor, "_show_unavailable", pytest.fail)
        monkeypatch.setattr(
            editor, "_show_failed", lambda title, exc, **kwargs: pytest.fail(str(exc))
        )
        copied, payload = _replay_selected_copy(manager, scan + 40, other=scan + 10)
        expected = (scan + 40) - (scan + 10)
        xr.testing.assert_identical(copied["difference"], expected)
        manager.tree_view.clearSelection()
        pasted = _paste_copied_steps(manager, destination.index, payload)
        xr.testing.assert_identical(pasted, expected)
        assert previous_uid not in manager._tool_graph.nodes
        assert not graph.followed_entries(destination.uid)


@pytest.mark.parametrize("saved_selection", [False, True])
def test_open_program_input_keeps_the_native_selection(
    manager_context, tmp_path, monkeypatch, saved_selection
):
    from erlab._provenance._model import selection

    scan = xr.DataArray(np.arange(48.0).reshape(6, 8), dims=("x", "eV"))
    with manager_context() as manager:
        manager.add_imagetool(_history_window(scan), show=False)
        tools = ToolsNamespace(manager)
        tools.itool((tools[0] + 2) * 3, manager=True, execute=False)
        selected = manager._lineage_controller._script_input_for_node(
            manager._node_for_target(1),
            name="signal",
            source_spec=selection(ThinOperation(mode="global", factor=2)),
        )
        expected = ((scan + 2) * 3)[::2, ::2]
        if saved_selection:
            key = manager._provenance_revisions.add(expected)
            selected = selected.model_copy(update={"resolved_revision_id": key})
        program = script(
            ScriptCodeOperation(label="Offset", code="result = signal + 2"),
            start_label="Check input",
            active_name="result",
            script_inputs=(selected,),
        )
        result = manager.add_imagetool(
            _history_window(expected + 2), show=False, provenance_spec=program
        )
        node = manager._node_for_target(result)
        manager._set_metadata_node(node)
        row = next(row for row in node.derivation_display_rows if row.recorded_input)
        calls = []
        apply = ThinOperation.apply

        def count(self, data):
            calls.append(data.shape)
            return apply(self, data)

        with monkeypatch.context() as patch:
            patch.setattr(ThinOperation, "apply", count)
            manager._provenance_edit_controller.open_input_row(row)
        assert calls == ([] if saved_selection else [scan.shape])
        opened = manager._node_for_target(manager._tool_graph.next_index - 1)
        xr.testing.assert_identical(opened.current_public_data(), expected)
        graph = manager._operations.graph
        assert graph.has_recorded_derivation(opened.uid)
        key = graph.current_revision(opened.uid)
        assert graph.revision(key).producer.revisions_by_slot() == {
            "data": selected.revision_id
        }
        opened = _reopen_history(manager, opened.index, tmp_path / "input.itws")
        output = manager._operations.output_name(opened.uid)
        replay = _replay_full_copy(manager, scan, monkeypatch)
        xr.testing.assert_identical(replay[output], expected)
        manager._data_replace([scan + 10], [0])
        assert manager._operations.graph.is_stale(opened.uid)
        assert manager._operations.update(opened.uid)
        xr.testing.assert_identical(opened.current_public_data(), expected + 30)


def _copy_difference_with_python_input(sender, qtbot, path=None):
    from erlab._provenance._operations import ArithmeticOperation

    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "eV"))
    target = scan + 40
    reference = scan + 5
    sender.add_imagetool(_history_window(scan), show=False)
    if path is not None:
        scan.to_netcdf(path, engine="h5netcdf")
        open_netcdf_scans(qtbot, sender, [path])
        operand = sender._lineage_controller._script_input_for_node(
            sender._node_for_target(1), name="background"
        )
        program = script(
            ScriptCodeOperation(label="Offset", code="reference = background + 5"),
            start_label="Reference scan",
            script_inputs=(operand,),
            active_name="reference",
        )
    else:
        program = script(
            seed_code=(
                "reference = xr.DataArray(np.arange(6.0).reshape(2, 3), "
                "dims=('x', 'eV')) + 5"
            ),
            start_label="Reference scan",
            active_name="reference",
        )
    index = sender.add_imagetool(
        _history_window(reference), show=False, provenance_spec=program
    )
    result = sender._operations.submit(
        ArithmeticOperation(symbol="-"),
        {
            "data": Follow(sender._node_for_target(0).uid),
            "other": Follow(sender._node_for_target(index).uid),
        },
        placement="detach",
        output_name="difference",
    )
    sender._set_metadata_node(sender._node_for_target(result))
    select_metadata_rows(sender, [_application_rows(sender)[-1]])
    copied, payload = _replay_selected_copy(sender, target, other=reference)
    expected = target - reference
    xr.testing.assert_identical(copied["difference"], expected)
    return index, target, expected, payload


def test_paste_uses_a_live_input_without_reviewing_its_portable_code(
    manager_context, qtbot, monkeypatch
):
    from erlab.interactive._code_trust import _ui

    with manager_context() as sender:
        index, target, expected, payload = _copy_difference_with_python_input(
            sender, qtbot
        )
        destination = sender.add_imagetool(_history_window(target), show=False)
        monkeypatch.setattr(
            _ui,
            "confirm_code_trust",
            lambda *args, **kwargs: pytest.fail("Unused code reached review"),
        )
        xr.testing.assert_identical(
            _paste_copied_steps(sender, destination, payload), expected
        )
        assert sender._operations.graph.followed_entries(
            sender._node_for_target(destination).uid
        ) == {sender._node_for_target(index).uid}


@pytest.mark.parametrize(
    "targets", [(0,), (0, 1)], ids=["only-target", "second-target"]
)
def test_paste_keeps_an_incoming_frame_during_portable_input_review(
    manager_context, qtbot, monkeypatch, targets
):
    from erlab._provenance._graph import _SupersededEvaluation
    from erlab.interactive._code_trust import _ui

    with manager_context() as sender:
        _, target, _, payload = _copy_difference_with_python_input(sender, qtbot)

    with manager_context() as receiver:
        target = target.rename("scan")
        first = (target - 20).rename("first")
        if len(targets) == 2:
            receiver.add_imagetool(_history_window(first), show=False)
        receiver._data_watched_update("scan", "kernel", target)
        incoming = target + 10

        def approve(*args, **kwargs):
            receiver._data_watched_update("scan", "kernel", incoming)
            return True

        failures = []

        def fail(_title, exc, **kwargs):
            failures.append(exc)

        monkeypatch.setattr(_ui, "confirm_code_trust", approve)
        monkeypatch.setattr(receiver._provenance_edit_controller, "_show_failed", fail)
        receiver.tree_view.clearSelection()
        _paste_copied_steps(receiver, targets[0], payload, *targets[1:])
        xr.testing.assert_identical(
            receiver._node_for_target(targets[-1]).current_public_data(), incoming
        )
        if len(targets) == 2:
            xr.testing.assert_identical(
                receiver._node_for_target(0).current_public_data(), first
            )
        (failure,) = failures
        assert isinstance(failure, _SupersededEvaluation)


@pytest.mark.parametrize("file_source", [False, True], ids=["seed", "file"])
def test_paste_reviews_only_the_authored_input_it_needs(
    manager_context, tmp_path, qtbot, monkeypatch, file_source
):
    from erlab.interactive._code_trust import _ui

    with manager_context() as sender:
        _, target, expected, payload = _copy_difference_with_python_input(
            sender, qtbot, tmp_path / "reference.nc" if file_source else None
        )

    with manager_context() as receiver:
        receiver.add_imagetool(_history_window(target), show=False)
        approvals = []

        def review(_parent, manifest, **kwargs):
            approvals.append(manifest)
            return len(approvals) > 1

        def fail(_title, exc, **kwargs):
            raise exc

        def reject(*args, **kwargs):
            raise RuntimeError("window rejected the output")

        monkeypatch.setattr(_ui, "confirm_code_trust", review)
        monkeypatch.setattr(receiver._provenance_edit_controller, "_show_failed", fail)
        destination = receiver._node_for_target(0)
        receiver._operations.observe(destination)
        graph = receiver._operations.graph
        store = receiver._provenance_revisions
        revisions, checkpoints = graph.revision_ids, store.revision_ids
        xr.testing.assert_identical(_paste_copied_steps(receiver, 0, payload), target)
        assert len(approvals) == 1
        with monkeypatch.context() as patch:
            patch.setattr(destination, "_install_graph_source", reject)
            with pytest.raises(RuntimeError, match="window rejected"):
                _paste_copied_steps(receiver, 0, payload)
        xr.testing.assert_identical(destination.current_public_data(), target)
        assert graph.revision_ids == revisions
        assert store.revision_ids == checkpoints
        # Approve this program once for both targets, even though each
        # destination must have independent input and approval identities.
        peer = receiver.add_imagetool(_history_window(target + 10), show=False)
        xr.testing.assert_identical(
            _paste_copied_steps(receiver, 0, payload, peer), expected
        )
        other = receiver._node_for_target(peer)
        xr.testing.assert_identical(other.current_public_data(), expected + 10)
        assert graph.current_revision(other.uid) != graph.current_revision(
            destination.uid
        )
        assert len(approvals) == 3
        node = _reopen_history(receiver, 0, tmp_path / "pasted.itws")
        assert not receiver._operations.graph.followed_entries(node.uid)
        xr.testing.assert_identical(node.current_public_data(), expected)
        replay = _replay_full_copy(receiver, target, monkeypatch)
        xr.testing.assert_identical(replay["difference"], expected)


@pytest.mark.parametrize("portable", [True, False], ids=["file", "memory"])
def test_copy_steps_then_open_another_workspace_in_the_same_manager(
    manager_context, tmp_path, qtbot, monkeypatch, portable
):
    from erlab._provenance._operations import ArithmeticOperation

    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "eV"))
    auxiliary = scan + 10
    target = scan + 40
    previous = tmp_path / "previous.itws"
    with manager_context() as manager:
        manager.add_imagetool(_history_window(scan), show=False)
        if portable:
            path = tmp_path / "reference.nc"
            auxiliary.to_netcdf(path, engine="h5netcdf")
            open_netcdf_scans(qtbot, manager, [path])
        else:
            manager.add_imagetool(_history_window(auxiliary), show=False)
        reference_id = manager._node_for_target(1).uid
        current = tmp_path / "current.itws"
        manager._workspace_controller.saving._save_workspace_document(current)

    with manager_context() as manager:
        # A released document can use the same window IDs as another document.
        manager.add_imagetool(_history_window(target), show=False)
        manager.add_imagetool(
            _history_window(scan + 1000), uid=reference_id, show=False
        )
        manager._workspace_controller.saving._save_workspace_document(previous)
        assert manager._workspace_controller.loading._load_workspace_file(
            current, replace=True, associate=True, mark_dirty=False, select=False
        )
        result = manager._operations.submit(
            ArithmeticOperation(symbol="-"),
            {
                "data": Follow(manager._node_for_target(0).uid),
                "other": Follow(reference_id),
            },
            placement="detach",
            output_name="difference",
        )
        manager._set_metadata_node(manager._node_for_target(result))
        select_metadata_rows(manager, _application_rows(manager))
        copied, payload = _replay_selected_copy(manager, target, other=auxiliary)
        expected = target - auxiliary
        xr.testing.assert_identical(copied["difference"], expected)
        assert manager._workspace_controller.loading._load_workspace_file(
            previous, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager._node_for_target(1).uid == reference_id
        errors = []
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_failed",
            lambda _title, exc, **kwargs: errors.append(exc),
        )
        pasted = _paste_copied_steps(manager, 0, payload)
        xr.testing.assert_equal(pasted, expected if portable else target)
        assert not manager._operations.graph.followed_entries(
            manager._node_for_target(0).uid
        )
        if portable:
            assert not errors
        else:
            assert len(errors) == 1
            assert isinstance(errors[0], ValueError)


@pytest.mark.parametrize("saved_input", [True, False], ids=["saved", "new"])
def test_paste_after_reopening_the_original_workspace(
    manager_context, tmp_path, monkeypatch, saved_input
):
    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "eV"))
    path = tmp_path / "analysis.itws"
    with manager_context() as manager:
        manager.add_imagetool(_history_window(scan), show=False)
        if not saved_input:
            manager._workspace_controller.saving._save_workspace_document(path)
        manager.add_imagetool(_history_window(scan + 10), show=False)
        if saved_input:
            manager._workspace_controller.saving._save_workspace_document(path)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] - tools[1], manager=True, execute=False)
        manager._set_metadata_node(manager._node_for_target(2))
        select_metadata_rows(manager, _application_rows(manager))
        _, payload = _replay_selected_copy(manager, scan, other=scan + 10)

    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        if saved_input:
            manager.get_imagetool(1).slicer_area.replace_source_data(scan + 20)
        else:
            # The same position in an earlier save can hold a different scan.
            manager.add_imagetool(_history_window(scan + 1000), show=False)
        errors = []
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_failed",
            lambda _title, exc, **kwargs: errors.append(exc),
        )
        pasted = _paste_copied_steps(manager, 0, payload)
        graph = manager._operations.graph
        target = manager._node_for_target(0).uid
        if saved_input:
            assert not errors
            xr.testing.assert_equal(pasted, scan - (scan + 20))
            assert graph.followed_entries(target) == {manager._node_for_target(1).uid}
        else:
            assert len(errors) == 1
            assert isinstance(errors[0], ValueError)
            xr.testing.assert_equal(pasted, scan)
            assert not graph.followed_entries(target)


def test_clipboard_keeps_one_shared_auxiliary_history(manager_context):
    scan = xr.DataArray(
        np.arange(6.0).reshape(2, 3), coords={"y": [0, 1], "x": [0, 1, 2]}
    )
    with manager_context() as manager:
        for data in (scan, scan + 10):
            manager.add_imagetool(_history_window(data), show=False)
        tools = ToolsNamespace(manager)
        offset = tools[1]
        for _ in range(5):
            offset = offset + offset
        tools.itool(tools[0] + offset, manager=True, execute=False)
        select_tools(manager, [2])
        manager._update_info()
        tree = manager.metadata_derivation_list
        (row,) = [
            index
            for index, item in enumerate(metadata_items(tree))
            if (
                entry := item.data(
                    0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE
                )
            )
            and entry.application_id
            and not entry.script_input_path
        ]
        select_metadata_rows(manager, [row])
        manager._copy_selected_derivation_code()
        clipboard = QtWidgets.QApplication.clipboard()
        raw = bytes(
            clipboard.mimeData().data(
                manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME
            )
        )
        document = json.loads(raw)["selection"]
        assert len(document["selected"]) == 1
        assert len(document["history"]["calculations"]) == 6
        payload = manager_details_panel._provenance_step_clipboard_payload(
            clipboard.mimeData()
        )
        assert len(payload.operations) == 1
        copied = _exec_generated_code(
            clipboard.text(),
            {"data": scan, "other": (scan + 10) * 32},
        )
        xr.testing.assert_identical(
            copied[payload.spec.output_name], scan + (scan + 10) * 32
        )


def test_copy_concat_of_selected_thin_inputs(manager_context):
    scan = xr.DataArray(
        np.arange(12.0).reshape(2, 6),
        dims=("y", "x"),
        coords={"y": [0, 1], "x": np.arange(6)},
        name="spectrum",
    )

    with manager_context() as manager:
        uids = []
        for data in (scan, scan + 20):
            index = manager.add_imagetool(_history_window(data), show=False)
            uid = manager._operations.submit(
                ThinOperation(mode="per_dim", factors={"x": 2}),
                {"data": Follow(manager._node_for_target(index).uid)},
                placement="detach",
                output_name="thinned",
            )
            uids.append(uid)
        operation = ConcatOperation(input_count=3, dim="y")
        result = manager._operations.submit(
            operation,
            {
                "data": Follow(uids[0]),
                "other_0": Follow(uids[1]),
                "other_1": Follow(uids[0]),
            },
            placement="detach",
            output_name="derived",
        )
        select_tools(manager, [manager._node_for_target(result).index])
        manager._update_info()
        tree = manager.metadata_derivation_list
        select_metadata_items(manager, metadata_items(tree))
        code = _copy_selected_code(manager)
        # Each Thin step calls its input "data". The third branch reuses
        # the first scan. Only the second branch needs a new caller input.
        copied = _exec_generated_code(code, {"data": scan, "data_2": scan + 20})
        xr.testing.assert_identical(
            copied["derived"],
            xr.concat(
                [scan.thin(x=2), (scan + 20).thin(x=2), scan.thin(x=2)],
                **operation.kwargs,
            ),
        )


@pytest.mark.parametrize("role", ["source", "displayed"])
@pytest.mark.parametrize("native", [True, False], ids=["graph", "plain"])
def test_copy_reopened_concat_preserves_repeated_inputs(
    manager_context, tmp_path, monkeypatch, role, native
):
    scan = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("y", "x"),
        coords={"y": [0, 1], "x": [0, 1, 2]},
        name="spectrum",
    )
    first, second, target = scan + 10, scan + 20, scan + 100

    with manager_context() as manager:
        for data in (first, second, scan):
            manager.add_imagetool(_history_window(data), show=False)
        operation = ConcatOperation(input_count=4, dim="y")
        slots = ("data", *operation.input_slots())
        # Use a different order from the Manager and include the same scan twice.
        result = manager._operations.submit(
            operation,
            {
                slot: Follow(manager._node_for_target(index).uid, role)
                for slot, index in zip(slots, (2, 1, 0, 1), strict=True)
            },
            placement="detach",
            output_name="derived",
        )
        node = _reopen_history(manager, result, tmp_path / "concat.itws")
        (row,) = _application_rows(manager)
        select_metadata_rows(manager, [row])
        clipboard = QtWidgets.QApplication.clipboard()
        clipboard.clear()
        manager._copy_selected_derivation_code()
        payload = manager_details_panel._provenance_step_clipboard_payload(
            clipboard.mimeData()
        )
        assert payload is not None
        selected = payload.spec.lineage()[-1].producer
        assert tuple(origin.slot for origin, _ in selected.operands) == slots
        assert [item.role for item, _ in selected.operands] == [role] * 4
        assert node.imagetool is None
        filtered = target - target.min("x")
        data = target if role == "source" else filtered
        expected = xr.concat([data, second, first, second], **operation.kwargs)
        copied = _exec_generated_code(
            clipboard.text(),
            {"data": data, "other_0": second, "other_1": first, "other_2": second},
        )
        xr.testing.assert_identical(copied["derived"], expected)

        if native:
            index = manager.next_idx
            tools = ToolsNamespace(manager)
            tools.itool(tools[2] + 100)
        else:
            index = manager.add_imagetool(_history_window(target), show=False)
        manager.get_imagetool(index).slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min")
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [index])
        manager._update_info()
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_failed",
            lambda _title, exc, **kwargs: pytest.fail(str(exc)),
        )
        manager._paste_provenance_steps_from_clipboard()
        destination = manager._node_for_target(index)
        xr.testing.assert_identical(destination.current_source_data(), expected)
        if native:
            graph = manager._operations.graph
            xr.testing.assert_identical(
                graph.data(graph.refresh(destination.uid)), expected
            )


def test_copy_reopened_successive_shifts_keeps_both_corrections(
    manager_context, tmp_path
):
    scan = xr.DataArray(
        np.arange(27.0).reshape(3, 9),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.arange(9.0)},
    )
    first = xr.DataArray([0.0, 1.0, -1.0], dims="x", coords={"x": scan.x})
    second = first + 1

    with manager_context() as manager:
        for data in (scan, first, second):
            manager.add_imagetool(_history_window(data), show=False)
        uid = manager._node_for_target(0).uid
        for index in (1, 2):
            manager._operations.submit(
                ShiftFromInputOperation(along="eV", negate=False),
                {
                    "data": Follow(uid),
                    "shift": Follow(manager._node_for_target(index).uid),
                },
                placement="replace",
                destination=uid,
                output_name="shifted",
            )
        _reopen_history(manager, uid, tmp_path / "shifts.itws")
        rows = _application_rows(manager)
        assert len(rows) == 2
        select_metadata_rows(manager, rows)
        code = _copy_selected_code(manager)
        copied = _exec_generated_code(
            code, {"data": scan, "shift": first, "shift_2": second}
        )
        expected = erlab.analysis.transform.shift(scan, first, along="eV")
        xr.testing.assert_identical(
            copied["shifted"],
            erlab.analysis.transform.shift(expected, second, along="eV"),
        )


@pytest.mark.parametrize("native", [True, False], ids=["graph", "plain"])
@pytest.mark.parametrize("console", [True, False], ids=["console", "dialog"])
def test_paste_shift_keeps_the_selected_input_role(
    qtbot, manager_context, native, console
):
    from erlab.interactive.imagetool.dialogs import ShiftDialog

    scan = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.arange(5.0)},
    )
    offsets = xr.DataArray([0.0, 1.0, -1.0], dims="x", coords={"x": scan.x})
    with manager_context() as manager:
        for array in (scan, offsets):
            manager.add_imagetool(
                itool(array, manager=False, execute=False), show=False
            )
        tools = ToolsNamespace(manager)
        if console:
            tools.itool(
                tools.apply(
                    erlab.analysis.transform.shift, tools[0], tools[1], along="eV"
                )
            )
        else:
            dialog = ShiftDialog(manager.get_imagetool(0).slicer_area)
            qtbot.addWidget(dialog)
            dialog.negate_check.setChecked(False)
            dialog.shift_source_combo.setCurrentIndex(
                dialog.shift_source_combo.findData(dialog._SOURCE_MANAGER)
            )
            dialog.shift_tool_selector.set_current_uid(manager._node_for_target(1).uid)
            set_transform_launch_mode(dialog, "detach")
            dialog.accept()
            assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted

        select_tools(manager, [2])
        manager._update_info()
        graph = manager._operations.graph
        shifted = graph.source_revision(manager._node_for_target(2).uid)
        tree = manager.metadata_derivation_list
        (index,) = [
            index
            for index, item in enumerate(metadata_items(tree))
            if (
                row := item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            )
            and row.application_id == shifted
        ]
        select_metadata_rows(manager, [index])
        manager._copy_selected_derivation_code()
        payload = manager_details_panel._provenance_step_clipboard_payload(
            QtWidgets.QApplication.clipboard().mimeData()
        )
        assert payload is not None
        selected = payload.spec.lineage()[-1]
        role = selected.producer.origin("data").role
        assert role == ("displayed" if console else "source")
        names = payload.spec.history.input_names.get(selected.revision_id, {})

        raw = scan + 100
        if native:
            tools.itool(tools[0] + 100)
        else:
            manager.add_imagetool(itool(raw, manager=False, execute=False), show=False)
        target = manager._node_for_target(3)
        target.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("eV",), mode="min")
        )
        expected_input = raw - raw.min("eV") if console else raw
        expected = erlab.analysis.transform.shift(expected_input, offsets, along="eV")
        copied = _exec_generated_code(
            QtWidgets.QApplication.clipboard().text(),
            {
                names.get("data", "data"): expected_input,
                names.get("shift", "shift"): offsets,
            },
        )
        xr.testing.assert_identical(copied[payload.spec.output_name], expected)
        manager.tree_view.clearSelection()
        select_tools(manager, [3])
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()
        xr.testing.assert_identical(target.slicer_area.displayed_data, expected)
        if native:
            xr.testing.assert_identical(graph.data(graph.refresh(target.uid)), expected)
            assert (
                graph.revision(graph.source_revision(target.uid))
                .producer.origin("data")
                .role
                == role
            )


@pytest.mark.parametrize("dimensions", [None, ("eV",)])
def test_manager_copy_paste_interpolation_keeps_target_dependency(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context,
    dimensions: tuple[str, ...] | None,
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3.0), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    grid = xr.DataArray(
        np.zeros((4, 7)),
        dims=("x", "eV"),
        coords={
            "x": np.linspace(0.0, 2.0, 4),
            "eV": np.linspace(-0.15, 0.15, 7),
            "hv": 21.2,
        },
    )
    destination = data + 100.0
    operation = InterpolationFromInputOperation(dimensions=dimensions)

    with manager_context() as manager:
        indices = [
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(value), show=False
            )
            for value in (data, grid, destination)
        ]
        target_node = manager._node_for_target(indices[1])
        destination_node = manager._node_for_target(indices[2])
        spec = _legacy_two_input_spec(
            manager,
            indices[:2],
            operation,
            active_name="interpolated",
            input_names=("data", "target"),
        )
        child_uid = manager.add_imagetool_child(
            erlab.interactive.imagetool.ImageTool(
                operation.apply_with_inputs(data, {"target": grid})
            ),
            indices[0],
            show=False,
            provenance_spec=spec,
            source_state="fresh",
        )
        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)
        rows = [
            index
            for index, item in enumerate(
                metadata_items(manager.metadata_derivation_list)
            )
            if (
                isinstance(
                    row := item.data(
                        0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE
                    ),
                    _ProvenanceDisplayRow,
                )
                and row.edit_ref is not None
                and isinstance(
                    spec._operation_for_ref(row.edit_ref),
                    InterpolationFromInputOperation,
                )
            )
        ]
        assert len(rows) == 1
        select_metadata_rows(manager, rows)
        manager._copy_selected_derivation_code()
        payload = manager_details_panel._provenance_step_clipboard_payload(
            QtWidgets.QApplication.clipboard().mimeData()
        )
        assert payload is not None
        assert payload.operations == (operation,)
        selected = payload.spec.lineage()[-1]
        assert (
            payload.spec.history.input_names[selected.revision_id]["target"] == "target"
        )
        expected = operation.apply_with_inputs(destination, {"target": grid})
        copied = _exec_generated_code(
            QtWidgets.QApplication.clipboard().text(),
            {"data": destination, "target": grid},
        )
        xr.testing.assert_identical(copied["interpolated"], expected)

        def fail_paste(_title, error, **_kwargs):
            raise error

        monkeypatch.setattr(
            manager._provenance_edit_controller, "_show_failed", fail_paste
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [indices[2]])
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()
        xr.testing.assert_identical(destination_node.current_source_data(), expected)
        pasted = destination_node.provenance_spec
        assert pasted is not None
        assert isinstance(pasted.steps[0].operation, InterpolationFromInputOperation)
        assert pasted.replay_inputs[-1].node_uid == target_node.uid

        changed_grid = grid.assign_coords(eV=np.linspace(-0.1, 0.1, 7))
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(indices[1], changed_grid)
        qtbot.wait_until(
            lambda: (
                manager.dependency_status_for_uid(destination_node.uid) == "changed"
            ),
            timeout=5000,
        )
        assert manager._operations.update(destination_node.uid)
        xr.testing.assert_identical(
            destination_node.current_source_data(),
            operation.apply_with_inputs(destination, {"target": changed_grid}),
        )
        assert manager.dependency_status_for_uid(destination_node.uid) == "current"


@pytest.mark.parametrize("change_grid", [False, True])
def test_copied_interpolation_uses_file_backed_target_history_in_another_manager(
    qtbot, manager_context, tmp_path, monkeypatch, change_grid
):
    from erlab.interactive.imagetool.manager._io import _MultiFileHandler

    scan = xr.DataArray(
        np.arange(12.0).reshape(4, 3),
        dims=("x", "y"),
        coords={"x": [0, 1, 2, 3], "y": [0, 1, 2]},
        name="signal",
    )
    grid = scan.isel(x=[0, 2], y=[0, 2]).rename("grid")
    destination = (scan * 10).rename("other")
    mime_type = manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME
    with manager_context() as manager:
        monkeypatch.setattr(
            manager._provenance_edit_controller, "_show_unavailable", pytest.fail
        )
        for array in (scan, grid):
            path = tmp_path / f"{array.name}.h5"
            array.to_netcdf(path, engine="h5netcdf")
            handler = _MultiFileHandler(
                manager, [path], xr.load_dataset, {"engine": "h5netcdf"}
            )
            with qtbot.waitSignal(handler.sigFinished, timeout=10000):
                handler.start()
        source = manager._node_for_target(0)
        target = manager._node_for_target(1)
        for dimensions in (("x",), None):
            uid = manager._operations.submit(
                InterpolationFromInputOperation(dimensions=dimensions),
                {
                    "data": Follow(source.uid, "displayed"),
                    "target": Follow(target.uid, "displayed"),
                },
                placement="detach",
                output_name="interpolated",
            )
            target = manager._node_for_target(uid)
        select_tools(manager, [3])
        manager._update_info()
        spec = target.provenance_spec
        tree = manager.metadata_derivation_list
        (row_index,) = [
            index
            for index, item in enumerate(metadata_items(tree))
            if (
                row := item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            )
            and row.edit_ref is not None
            and not row.script_input_path
            and isinstance(
                spec._operation_for_ref(row.edit_ref), InterpolationFromInputOperation
            )
        ]
        select_metadata_rows(manager, [row_index])
        manager._copy_selected_derivation_code()
        payload_bytes = bytes(
            QtWidgets.QApplication.clipboard().mimeData().data(mime_type)
        )
        assert payload_bytes

    with manager_context() as receiver:
        receiver._workspace_controller.local_code_edit = _authorize_local_edit
        index = receiver.add_imagetool(
            itool(destination, manager=False, execute=False), show=False
        )
        select_tools(receiver, [index])
        receiver._update_info()
        mime = QtCore.QMimeData()
        mime.setData(mime_type, payload_bytes)
        QtWidgets.QApplication.clipboard().setMimeData(mime)

        def fail_paste(_title, error, **kwargs):
            raise error

        monkeypatch.setattr(
            receiver._provenance_edit_controller, "_show_failed", fail_paste
        )
        if change_grid:
            graph = receiver._operations.graph
            read = graph._read_file

            def remove_grid(source, call):
                result = read(source, call)
                if pathlib.Path(source.path).name == "grid.h5":
                    (tmp_path / "grid.h5").unlink()
                return result

            monkeypatch.setattr(graph, "_read_file", remove_grid)
            with pytest.raises(OSError, match=r"grid\.h5"):
                receiver._paste_provenance_steps_from_clipboard()
            expected = destination
        else:
            receiver._paste_provenance_steps_from_clipboard()
            expected = destination.interp(x=grid.x)
        xr.testing.assert_identical(
            receiver._node_for_target(index).current_source_data(), expected
        )


@pytest.mark.usefixtures("approve_pasted_code")
def test_manager_nested_copied_steps_keep_pinned_shift_after_source_closes(
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = (
        _provenance_paste_test_data("sample")
        .rename(y="eV")
        .assign_coords(x=[0.0, 0.2, 1.0])
    )
    offsets = xr.DataArray(
        [0.0, 0.05, -0.05], dims="x", coords={"x": data.x}, name="offsets"
    )
    primary_spec = script(
        QSelAggregationOperation(dims=("z",)),
        start_label="Use sample data",
        seed_code="prepared = sample",
        active_name="prepared",
    )
    auxiliary_spec = script(
        ScriptCodeOperation(
            label="Scale correction", code="correction = correction * 2"
        ),
        start_label="Use measured offsets",
        seed_code="correction = offsets",
        active_name="correction",
    )
    prepared = data.qsel.mean("z")
    correction = offsets * 2

    def fail_paste(_title, error, **_kwargs):
        raise error

    with manager_context() as manager:
        manager._workspace_controller.local_code_edit = _authorize_local_edit
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_failed",
            fail_paste,
        )
        primary = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(prepared, _in_manager=True),
            show=False,
            provenance_spec=primary_spec,
        )
        auxiliary = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(correction, _in_manager=True),
            show=False,
            provenance_spec=auxiliary_spec,
        )
        auxiliary_node = manager._node_for_target(auxiliary)
        bound_spec = _legacy_two_input_spec(
            manager,
            (primary, auxiliary),
            ShiftFromInputOperation(along="eV", negate=False),
            active_name="shifted",
            data_role="source",
            input_names=("prepared", "correction"),
        )
        captured_revision = auxiliary_node.current_revision_id
        assert captured_revision is not None
        bound_spec = bound_spec.model_copy(
            update={
                "script_inputs": tuple(
                    item.model_copy(update={"follow_source": False})
                    if item.name == "correction"
                    else item
                    for item in bound_spec.script_inputs
                )
            }
        )
        expected = erlab.analysis.transform.shift(prepared, correction, along="eV")
        child_uid = manager.add_imagetool_child(
            erlab.interactive.imagetool.ImageTool(expected, _in_manager=True),
            primary,
            show=False,
            provenance_spec=bound_spec,
            source_state="fresh",
        )
        publish_legacy_result(
            auxiliary_node, correction + 0.5, full_data(), replay_source_data=correction
        )
        assert auxiliary_node.current_revision_id != captured_revision
        manager._remove_imagetool(auxiliary)
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)

        clipboard = QtWidgets.QApplication.clipboard()
        separate_branch_rows = []
        for path, namespace, output_name, result in (
            ((0,), {"sample": data}, "prepared", prepared),
            ((1,), {"offsets": offsets}, "correction", correction),
            ((), {"prepared": prepared, "correction": correction}, "shifted", expected),
        ):
            rows = []
            for index, item in enumerate(
                metadata_items(manager.metadata_derivation_list)
            ):
                row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
                if (
                    isinstance(row, _ProvenanceDisplayRow)
                    and row.script_input_path == path
                    and row.replay_ref is not None
                    and row.replay_ref.kind == "operation"
                ):
                    rows.append(index)
            assert rows
            if path:
                separate_branch_rows.extend(rows)
            select_metadata_rows(manager, rows)
            manager._copy_selected_derivation_code()
            code = clipboard.text()
            copied = _exec_generated_code(code, namespace)
            xr.testing.assert_identical(copied[output_name], result)
            assert "restore_image_tool_dimensions" not in code
            if output_name != "correction":  # Only the correction is authored Python.
                assert ".copy(" not in code
            assert not any(
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and isinstance(statement.value, ast.Name)
                and statement.targets[0].id == statement.value.id
                for statement in ast.walk(ast.parse(code))
            )

        payload = manager_details_panel._provenance_step_clipboard_payload(
            clipboard.mimeData()
        )
        assert payload is not None
        step = payload.spec.lineage()[-1]
        assert payload.spec.history.input_names[step.revision_id] == {
            "data": "prepared",
            "shift": "correction",
        }
        assert step.producer.revisions_by_slot()["shift"] == captured_revision
        assert step.producer.origin("shift").pinned
        copied_shift = bytes(
            clipboard.mimeData().data(
                manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME
            )
        )

        select_metadata_rows(manager, separate_branch_rows)
        separate_code = _copy_selected_code(manager)
        separate_results = _exec_generated_code(
            separate_code, {"sample": data, "offsets": offsets}
        )
        xr.testing.assert_identical(separate_results["prepared"], prepared)
        xr.testing.assert_identical(separate_results["correction"], correction)
        assert (
            not QtWidgets.QApplication.clipboard()
            .mimeData()
            .hasFormat(manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME)
        )

        target_data = prepared + 100.0
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(target_data, _in_manager=True),
            show=False,
        )
        _paste_copied_steps(manager, target, copied_shift)
        target_node = manager._node_for_target(target)
        xr.testing.assert_identical(
            target_node.data_for_role("source"),
            erlab.analysis.transform.shift(target_data, correction, along="eV"),
        )
        target_spec = target_node.provenance_spec
        assert target_spec is not None
        target_correction = next(
            item for item in target_spec.script_inputs if item.name == "correction"
        )
        assert target_correction.revision_id == captured_revision
        assert not target_correction.follow_source


@pytest.mark.parametrize(
    ("depth", "active_name", "shift_name", "script_steps", "alias_seed"),
    [
        (1, "shifted", "correction", False, False),
        (2, "derived", "correction", False, False),
        (2, "shifted", "derived", False, False),
        (2, "derived", "correction", True, False),
        (1, "shifted", "correction", False, True),
    ],
)
@pytest.mark.usefixtures("approve_pasted_code")
def test_manager_copied_primary_chain_connects_nested_outputs(
    depth: int,
    active_name: str,
    shift_name: str,
    script_steps: bool,
    alias_seed: bool,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data("sample").rename(y="eV")
    correction = xr.DataArray(
        [0.0, 0.25, -0.25], dims="x", coords={"x": data.x}, name="offsets"
    )
    average = QSelAggregationOperation(dims=("z",))
    average_step: ToolProvenanceOperation = average
    if script_steps:
        average_step = ScriptCodeOperation(
            label="Average sample", code="derived = data.qsel.mean('z')"
        )
    shift = ShiftFromInputOperation(along="eV", negate=False)

    def fail_paste(_title, error, **_kwargs):
        raise error

    with manager_context() as manager:
        manager._workspace_controller.local_code_edit = _authorize_local_edit
        monkeypatch.setattr(
            manager._provenance_edit_controller, "_show_failed", fail_paste
        )
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_unavailable",
            lambda reason: pytest.fail(reason),
        )
        seed_revision = manager._provenance_revisions.add(data)
        inner = script(
            average_step,
            start_label="Average sample",
            active_name="derived",
            primary_input="data",
            script_inputs=(
                ScriptInput(
                    name="data", revision_id=seed_revision, follow_source=False
                ),
            ),
        )
        prepared = average.apply(data)
        operations: tuple[ToolProvenanceOperation, ...] = (average_step,)
        if depth == 2:
            attributes = AssignAttrsOperation(attrs={"prepared": "yes"})
            attribute_step: ToolProvenanceOperation = attributes
            if script_steps:
                attribute_step = ScriptCodeOperation(
                    label="Mark prepared data",
                    code="derived = data.assign_attrs({'prepared': 'yes'})",
                )
            inner = script(
                attribute_step,
                start_label="Mark prepared data",
                active_name="derived",
                primary_input="data",
                script_inputs=(
                    ScriptInput(
                        name="data",
                        revision_id=manager._provenance_revisions.add(prepared),
                        follow_source=False,
                        provenance_spec=inner.model_dump(mode="json"),
                    ),
                ),
            )
            prepared = attributes.apply(prepared)
            operations += (attribute_step,)
        correction_revision = manager._provenance_revisions.add(correction)
        primary = ScriptInput(
            name="data",
            revision_id=manager._provenance_revisions.add(prepared),
            follow_source=False,
            provenance_spec=inner.model_dump(mode="json"),
        )
        outer_operation: ToolProvenanceOperation = shift
        if alias_seed:
            outer_operation = AssignAttrsOperation(attrs={"shifted": "yes"})
            spec = script(
                outer_operation,
                start_label="Mark prepared data",
                seed_code=f"{active_name} = data",
                active_name=active_name,
                script_inputs=(primary,),
            )
            assert spec.primary_input is None
            expected = outer_operation.apply(prepared)
        else:
            spec = script(
                start_label="Shift prepared data",
                active_name=active_name,
                primary_input="data",
                steps=(
                    ReplayStep(operation=shift, input_bindings={"shift": shift_name}),
                ),
                script_inputs=(
                    primary,
                    ScriptInput(
                        name=shift_name,
                        revision_id=correction_revision,
                        follow_source=False,
                    ),
                ),
            )
            expected = erlab.analysis.transform.shift(prepared, correction, along="eV")
        source = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(expected, _in_manager=True),
            show=False,
            provenance_spec=spec,
        )
        select_tools(manager, [source])
        manager._update_info()
        rows = []
        for index, item in enumerate(metadata_items(manager.metadata_derivation_list)):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if (
                isinstance(row, _ProvenanceDisplayRow)
                and row.replay_ref is not None
                and row.replay_ref.kind == "operation"
                and (row.on_primary_chain or alias_seed)
            ):
                rows.append(index)
        assert len(rows) == depth + 1
        select_metadata_rows(manager, rows)
        code = _copy_selected_code(manager)
        copied = _exec_generated_code(code, {"data": data, shift_name: correction})
        xr.testing.assert_identical(copied[active_name], expected)
        assert copied[active_name].dims == ("x", "eV")
        clipboard = QtWidgets.QApplication.clipboard()
        payload = manager_details_panel._provenance_step_clipboard_payload(
            clipboard.mimeData()
        )
        assert payload is not None
        assert len(payload.operations) == depth + 1
        assert payload.spec.output_name == active_name
        last = payload.spec.lineage()[-1].producer
        if not alias_seed:
            assert last.revisions_by_slot()["shift"] == correction_revision
            assert last.origin("shift").pinned

        target_data = data + 100.0
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(target_data, _in_manager=True),
            show=False,
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [target])
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()
        target_expected = average.apply(target_data)
        if depth == 2:
            target_expected = attributes.apply(target_expected)
        if alias_seed:
            target_expected = outer_operation.apply(target_expected)
        else:
            target_expected = erlab.analysis.transform.shift(
                target_expected, correction, along="eV"
            )
        xr.testing.assert_identical(
            manager._node_for_target(target).data_for_role("source"), target_expected
        )


def _correction_tool(qtbot, code, seed=None):
    class CorrectionTool(erlab.interactive.utils.ToolWindow):
        COPY_PROVENANCE = erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Correct scan",
            active_name="corrected",
            operations_method="_correct",
            seed_code=seed,
        )

        def _correct(self, **kwargs):
            return ScriptCodeOperation(label="Correct scan", code=code)

    tool = CorrectionTool()
    qtbot.addWidget(tool)
    tool.set_script_inputs((ScriptInput(name="data"),), primary_input="data")
    return tool


def test_tool_copy_keeps_masked_output(qtbot):
    tool = _correction_tool(qtbot, "corrected = data\ncorrected[corrected < 0] = 0")
    scan = xr.DataArray([-1.0, 0.0, 2.0], dims="x", coords={"x": [3, 4, 5]})
    copied = _exec_generated_code(tool.copy_code(), {"data": scan.copy()})
    xr.testing.assert_identical(copied["corrected"], scan.clip(min=0))


@pytest.mark.parametrize(
    ("seed", "difference"),
    [(None, 0), ("corrected = data", 0), ("corrected = data.copy()", 1)],
    ids=["generated", "explicit", "independent"],
)
def test_tool_copy_distinguishes_alias_from_explicit_copy(qtbot, seed, difference):
    tool = _correction_tool(qtbot, "corrected += 1\ncorrected = corrected - data", seed)
    source = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    expected = xr.full_like(source, difference)
    program = tool.current_provenance_spec()
    assert program is not None
    caller = source.copy()
    replayed = replay_script_provenance(
        program, {"data": caller}, authorize=_authorize_execution
    )
    xr.testing.assert_identical(replayed, expected)
    xr.testing.assert_identical(caller, source)
    copied = _exec_generated_code(tool.copy_code(), {"data": caller})
    xr.testing.assert_identical(copied["corrected"], expected)


def test_selected_python_alias_keeps_the_reversed_view():
    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    program = script(
        ScriptCodeOperation(label="Use scan", code="corrected = data"),
        IselOperation(kwargs={"x": slice(None, None, -1)}),
        ScriptCodeOperation(
            label="Correct scan", code="corrected += 1\ncorrected = corrected - data"
        ),
        start_label="Subtract reversed scan",
        active_name="corrected",
        primary_input="data",
        script_inputs=(ScriptInput(name="data"),),
    )
    expected = scan.isel(x=slice(None, None, -1)) - scan
    caller = scan.copy()
    replayed = replay_script_provenance(
        program, {"data": caller}, authorize=_authorize_execution
    )
    xr.testing.assert_identical(replayed, expected)
    xr.testing.assert_identical(caller, scan)
    for code in (program.display_code(), SelectedSteps.from_program(program).code()):
        copied = _exec_generated_code(code, {"data": scan.copy()})
        xr.testing.assert_identical(copied["corrected"], expected)


@pytest.mark.parametrize("same_window", [True, False])
@pytest.mark.parametrize(
    "source", [None, "data", "a"], ids=["direct", "linked", "renamed"]
)
def test_selected_python_repeats_only_the_same_auxiliary_input(same_window, source):
    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    background = scan + 2
    other = background if same_window else background + 10
    program = script(
        ScriptCodeOperation(
            label="Correct scan", code="a += 1\ncorrected = data + a - b"
        ),
        start_label="Subtract background",
        active_name="corrected",
        primary_input="data",
        script_inputs=(
            ScriptInput(name="data"),
            ScriptInput(name="a", node_uid="first", revision_id="shared"),
            ScriptInput(
                name="b",
                node_uid="first" if same_window else "second",
                revision_id="shared",
            ),
        ),
    )
    inputs = {"data": scan, "a": background, "b": other}
    expected = scan if same_window else scan - 9
    replayed = replay_script_provenance(program, inputs, authorize=_authorize_execution)
    xr.testing.assert_identical(replayed, expected)
    xr.testing.assert_identical(background, scan + 2)

    if source is None:
        code = SelectedSteps.from_program(program).code()
    else:
        first = script(
            ScriptCodeOperation(label="Offset", code=f"sample = {source} + 1"),
            start_label="Use scan",
            active_name="sample",
            primary_input=source,
            script_inputs=(ScriptInput(name=source, revision_id="earlier"),),
        )
        code = selected_provenance_code(
            (
                SelectedProvenanceScope(first, {}),
                SelectedProvenanceScope(program, {"data": 0}),
            )
        )
        expected = expected + 1
        if source == "a":
            # The earlier revision already uses the name of the background.
            inputs = {"a": scan, "a_2": background, "b": other}

    # The code must restore the recorded alias even for separate notebook arrays.
    copied = _exec_generated_code(code, {k: v.copy() for k, v in inputs.items()})
    xr.testing.assert_identical(copied["corrected"], expected)


@pytest.mark.parametrize(
    ("mask_first", "shared", "mask"),
    [
        pytest.param(True, True, "data[0] = 0", id="mask-first"),
        pytest.param(False, True, "data[0] = 0", id="scale-first"),
        pytest.param(True, False, "data[0] = 0", id="different-revisions"),
        pytest.param(True, True, "np.copyto(data.values[0], 0)", id="copyto"),
        pytest.param(
            True,
            True,
            "row = data.values[0]\nnp.multiply(row, 0, row)",
            id="positional-out",
        ),
        pytest.param(
            True,
            True,
            "row = data.copy(deep=False).values[0]\nrow.fill(0)",
            id="shallow-copy",
        ),
    ],
)
def test_selected_branches_keep_original_scan(mask_first, shared, mask):
    scan = _provenance_paste_test_data("scan").assign_attrs(units="counts")
    source = ScriptInput(
        name="scan", revision_id="source_revis", node_uid="source_node"
    )
    branches = [
        ("masked", f"{mask}\nresult = data", source),
        (
            "scaled",
            "result = data * 2",
            source if shared else source.model_copy(update={"revision_id": "other"}),
        ),
    ]
    if not mask_first:
        branches.reverse()
    rows = []
    for i, (output, code, item) in enumerate(branches):
        program = script(
            PythonOperation(code=code),
            start_label="Use scan",
            active_name=output,
            primary_input="scan",
            script_inputs=(item,),
        )
        row = program.display_rows(_script_input_path=(i,))[-1]
        rows.append(((i,), "result", row, program))
    scopes = _ProvenanceRevisionStore().selected_steps(rows, portable=True)
    assert isinstance(scopes, list)
    inputs = {"scan": scan.copy()}
    if not shared:
        inputs["scan_2"] = scan + 10
    copied = _exec_generated_code(selected_provenance_code(scopes), inputs)
    masked = scan.copy()
    masked[0] = 0
    xr.testing.assert_identical(copied["masked"], masked)
    xr.testing.assert_identical(copied["scaled"], (scan if shared else scan + 10) * 2)


@pytest.mark.parametrize("function_scope", [None, "default", "global"])
def test_manager_copied_branches_keep_display_order(
    function_scope: str | None,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data("sample").rename(y="eV").qsel.mean("z")
    offsets = xr.DataArray(
        [0.0, 0.25, -0.25], dims="x", coords={"x": data.x}, name="offsets"
    )
    first_code = "events.append('A')\nderived = data + 1"
    last_code = "events.append('B')\nderived = derived * 2 + correction"
    input_name = "derived" if function_scope == "global" else "data"
    expected = (data + (2 if function_scope == "global" else 1)) * 2 + offsets * 2
    if function_scope == "default":
        first_code = (
            "events.append('A')\n"
            "def normalize(values=data):\n"
            "    return values + 1\n"
            "derived = normalize()"
        )
        last_code = "events.append('B')\nderived = normalize() * 2 + correction"
    elif function_scope == "global":
        first_code = (
            "events.append('A')\n"
            "def normalize():\n"
            "    return derived + 1\n"
            "derived = normalize()"
        )
        last_code = "events.append('B')\nderived = normalize() * 2 + correction"
    auxiliary_spec = script(
        ScriptCodeOperation(
            label="Prepare correction",
            code="events.append('X')\ncorrection = correction * 2",
        ),
        start_label="Use measured offsets",
        seed_code="correction = offsets",
        active_name="correction",
    )
    spec = script(
        start_label="Prepare and shift sample",
        active_name="derived",
        primary_input=input_name,
        script_inputs=(
            ScriptInput(name=input_name),
            ScriptInput(
                name="correction",
                provenance_spec=auxiliary_spec.model_dump(mode="json"),
            ),
        ),
        steps=(
            ReplayStep(
                operation=ScriptCodeOperation(
                    label="Offset sample",
                    code=first_code,
                )
            ),
            ReplayStep(
                operation=ShiftFromInputOperation(along="eV", negate=False),
                input_bindings={"shift": "correction"},
            ),
            ReplayStep(
                operation=ScriptCodeOperation(
                    label="Scale sample",
                    code=last_code,
                )
            ),
        ),
    )
    displayed = erlab.analysis.transform.shift(data + 1, offsets * 2, along="eV") * 2
    with manager_context() as manager:
        source = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(displayed, _in_manager=True),
            show=False,
            provenance_spec=spec,
        )
        select_tools(manager, [source])
        manager._update_info()
        rows = []
        for index, item in enumerate(metadata_items(manager.metadata_derivation_list)):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if (
                isinstance(row, _ProvenanceDisplayRow)
                and row.replay_ref is not None
                and row.replay_ref.kind == "operation"
                and (
                    row.script_input_path == (1,)
                    or row.replay_ref.operation_index in (0, 2)
                )
            ):
                rows.append(index)
        select_metadata_rows(manager, rows)
        if function_scope is None:
            items = manager._selected_derivation_items()
            monkeypatch.setattr(
                manager, "_selected_derivation_items", lambda: items[::-1]
            )
        code = _copy_selected_code(manager)
        events: list[str] = []
        copied = _exec_generated_code(
            code, {input_name: data, "offsets": offsets, "events": events}
        )
        assert events == ["A", "X", "B"]
        xr.testing.assert_identical(copied["derived"], expected)
        xr.testing.assert_identical(copied["correction"], offsets * 2)
        assert (
            not QtWidgets.QApplication.clipboard()
            .mimeData()
            .hasFormat(manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME)
        )


def test_manager_copied_nested_scopes_preserve_outputs_across_generated_aliases(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = xr.DataArray(np.full((3, 2), 10.0), dims=("x", "eV"))
    offsets = xr.DataArray([3.0, 4.0, 5.0], dims="x")
    inner = script(
        ScriptCodeOperation(label="Prepare offsets", code="derived = offsets * 2"),
        start_label="Use offsets",
        active_name="derived",
        primary_input="offsets",
        script_inputs=(ScriptInput(name="offsets"),),
    )
    auxiliary = script(
        ScriptCodeOperation(
            label="Prepare correction",
            code="def f():\n    return data * 10\ncorrection = f()",
        ),
        start_label="Use prepared offsets",
        active_name="correction",
        primary_input="data",
        script_inputs=(
            ScriptInput(name="data", provenance_spec=inner.model_dump(mode="json")),
        ),
    )
    spec = script(
        start_label="Prepare and shift sample",
        active_name="data",
        primary_input="source",
        script_inputs=(
            ScriptInput(name="source"),
            ScriptInput(
                name="correction", provenance_spec=auxiliary.model_dump(mode="json")
            ),
        ),
        steps=(
            ReplayStep(
                operation=ScriptCodeOperation(
                    label="Offset sample", code="data = source + 1"
                )
            ),
            ReplayStep(
                operation=ShiftFromInputOperation(along="eV"),
                input_bindings={"shift": "correction"},
            ),
            ReplayStep(
                operation=ScriptCodeOperation(
                    label="Add correction", code="data = data + correction"
                )
            ),
        ),
    )
    with manager_context() as manager:
        source_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(source, _in_manager=True),
            show=False,
            provenance_spec=spec,
        )
        select_tools(manager, [source_index])
        manager._update_info()
        rows = []
        for index, item in enumerate(metadata_items(manager.metadata_derivation_list)):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if (
                isinstance(row, _ProvenanceDisplayRow)
                and row.replay_ref is not None
                and row.replay_ref.kind == "operation"
                and not (
                    row.script_input_path == () and row.replay_ref.operation_index == 1
                )
            ):
                rows.append(index)
        select_metadata_rows(manager, rows)
        code = _copy_selected_code(manager)
        namespace = _exec_generated_code(code, {"source": source, "offsets": offsets})

        xr.testing.assert_identical(namespace["data"], source + 1 + offsets * 20)
        xr.testing.assert_identical(namespace["correction"], offsets * 20)
        assert ".copy(" not in code
        assert "_itool_replay_" not in code


def test_manager_copied_nested_scopes_publish_swapped_inputs_together(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = xr.DataArray(np.full((3, 2), 10.0), dims=("x", "eV"))
    offsets = xr.DataArray(np.full((3, 2), 3.0), dims=("x", "eV"))
    sample = script(
        ScriptCodeOperation(label="Prepare sample", code="correction = source + 1"),
        start_label="Use sample",
        active_name="correction",
        primary_input="source",
        script_inputs=(ScriptInput(name="source"),),
    )
    correction = script(
        ScriptCodeOperation(label="Prepare correction", code="data = offsets * 2"),
        start_label="Use offsets",
        active_name="data",
        primary_input="offsets",
        script_inputs=(ScriptInput(name="offsets"),),
    )
    spec = script(
        ScriptCodeOperation(
            label="Subtract correction",
            code="def subtract():\n    return data - correction\nresult = subtract()",
        ),
        start_label="Correct sample",
        active_name="result",
        primary_input="data",
        script_inputs=(
            ScriptInput(name="data", provenance_spec=sample.model_dump(mode="json")),
            ScriptInput(
                name="correction", provenance_spec=correction.model_dump(mode="json")
            ),
        ),
    )
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(source, _in_manager=True),
            show=False,
            provenance_spec=spec,
        )
        select_tools(manager, [index])
        manager._update_info()
        rows = []
        for row_index, item in enumerate(
            metadata_items(manager.metadata_derivation_list)
        ):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if (
                isinstance(row, _ProvenanceDisplayRow)
                and row.replay_ref is not None
                and row.replay_ref.kind == "operation"
            ):
                rows.append(row_index)
        assert len(rows) == 3
        select_metadata_rows(manager, rows)
        code = _copy_selected_code(manager)
        namespace = _exec_generated_code(code, {"source": source, "offsets": offsets})

        xr.testing.assert_identical(namespace["result"], source + 1 - offsets * 2)
        assert ".copy(" not in code
        assert "_itool_replay_" not in code


def test_manager_copied_bound_operation_runs_selected_input_history_first(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    offsets = xr.DataArray([0.0, 0.02, -0.02], dims="x", coords={"x": source.x})
    correction = script(
        ScriptCodeOperation(label="Prepare offsets", code="correction = offsets * 2"),
        start_label="Use offsets",
        active_name="correction",
        primary_input="offsets",
        script_inputs=(ScriptInput(name="offsets"),),
    )
    spec = script(
        start_label="Shift sample",
        active_name="shifted",
        primary_input="data",
        script_inputs=(
            ScriptInput(name="data"),
            ScriptInput(
                name="correction", provenance_spec=correction.model_dump(mode="json")
            ),
        ),
        steps=(
            ReplayStep(
                operation=ShiftFromInputOperation(along="eV"),
                input_bindings={"shift": "correction"},
            ),
        ),
    )
    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(source, _in_manager=True),
            show=False,
            provenance_spec=spec,
        )
        select_tools(manager, [index])
        manager._update_info()
        rows = []
        for row_index, item in enumerate(
            metadata_items(manager.metadata_derivation_list)
        ):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if (
                isinstance(row, _ProvenanceDisplayRow)
                and row.replay_ref is not None
                and row.replay_ref.kind == "operation"
            ):
                rows.append(row_index)
        assert len(rows) == 2
        select_metadata_rows(manager, rows)
        code = _copy_selected_code(manager)
        namespace = _exec_generated_code(code, {"data": source, "offsets": offsets})

        xr.testing.assert_identical(
            namespace["shifted"],
            erlab.analysis.transform.shift(source, offsets * 2, along="eV"),
        )
        assert ".copy(" not in code


def test_manager_copied_auxiliary_precedes_reused_bound_input(
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data("sample").rename(y="eV").qsel.mean("z")
    offsets = xr.DataArray(
        [0.0, 0.25, -0.25], dims="x", coords={"x": data.x}, name="offsets"
    )
    auxiliary = script(
        ScriptCodeOperation(
            label="Prepare correction",
            code="events.append('X')\ncorrection = correction * 2",
        ),
        start_label="Use measured offsets",
        seed_code="correction = offsets",
        active_name="correction",
    )
    shift = ReplayStep(
        operation=ShiftFromInputOperation(along="eV", negate=False),
        input_bindings={"shift": "correction"},
    )
    spec = script(
        start_label="Prepare and shift sample",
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
                    label="Offset sample", code="events.append('A')\nderived = data + 1"
                )
            ),
            shift,
            shift,
        ),
    )
    expected = erlab.analysis.transform.shift(data + 1, offsets * 2, along="eV")
    with manager_context() as manager:
        source = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(expected, _in_manager=True),
            show=False,
            provenance_spec=spec,
        )
        select_tools(manager, [source])
        manager._update_info()
        rows = []
        auxiliary_selected = False
        for index, item in enumerate(metadata_items(manager.metadata_derivation_list)):
            row = item.data(0, manager_details_panel._METADATA_DERIVATION_ROW_ROLE)
            if not isinstance(row, _ProvenanceDisplayRow) or row.replay_ref is None:
                continue
            if row.replay_ref.kind != "operation":
                continue
            if not row.script_input_path and row.replay_ref.operation_index in (0, 2):
                rows.append(index)
            elif row.script_input_path == (1,) and not auxiliary_selected:
                rows.append(index)
                auxiliary_selected = True
        assert len(rows) == 3
        select_metadata_rows(manager, rows)
        code = _copy_selected_code(manager)
        assert (
            not QtWidgets.QApplication.clipboard()
            .mimeData()
            .hasFormat(manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME)
        )
        events: list[str] = []
        original_shift = erlab.analysis.transform.shift

        def observed_shift(*args, **kwargs):
            events.append("B")
            return original_shift(*args, **kwargs)

        monkeypatch.setattr(erlab.analysis.transform, "shift", observed_shift)
        copied = _exec_generated_code(
            code, {"data": data, "offsets": offsets, "events": events}
        )

        xr.testing.assert_identical(copied["derived"], expected)
        assert events == ["A", "X", "B"]
        assert ".copy(" not in code


def test_manager_paste_foreign_bound_shift_uses_recorded_fallback(
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
    )
    shift_data = xr.DataArray([0.0, 0.1, -0.1], dims="x", coords={"x": np.arange(3)})
    shift_path = tmp_path / "shift.nc"
    shift_data.to_netcdf(shift_path, engine="h5netcdf")
    step = ReplayStep(
        operation=ShiftFromInputOperation(negate=True, along="eV"),
        input_bindings={"shift": "shift"},
    )
    portable_shift = ScriptInput(
        name="shift",
        label="Shift ImageTool",
        node_uid="foreign-shift",
        node_snapshot_token=uuid.uuid4().hex,
        provenance_spec=_manager_replay_file_spec(shift_path),
    )

    with manager_context() as manager:
        manager._workspace_controller.local_code_edit = _authorize_local_edit
        unrelated_revision = manager._provenance_revisions.add(shift_data + 100)
        portable_shift = portable_shift.model_copy(
            update={"revision_id": unrelated_revision}
        )
        tool = itool(data, manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        index = manager.add_imagetool(tool, show=False)
        node = manager._node_for_target(index)

        manager._operations.paste(
            (node.uid,),
            SelectedSteps.from_program(
                script(
                    start_label="Copied shift",
                    steps=(step,),
                    active_name="shifted",
                    primary_input="data",
                    script_inputs=(ScriptInput(name="data"), portable_shift),
                )
            ),
            source_graph_id="another-graph",
        )

        expected = erlab.analysis.transform.shift(data, -shift_data, along="eV")
        xr.testing.assert_identical(tool.slicer_area._data, expected)
        spec = node.provenance_spec
        assert spec is not None
        assert isinstance(spec.steps[0].operation, ShiftFromInputOperation)
        assert not any(
            isinstance(operation, ScriptCodeOperation) for operation in spec.operations
        )
        shift_input = next(item for item in spec.script_inputs if item.name == "shift")
        assert shift_input.node_uid is None
        assert shift_input.node_snapshot_token is None
        assert manager._provenance_revisions.input_producer(
            shift_input
        ).file_load_source.path == str(shift_path)

        before_data = tool.slicer_area._data.copy(deep=True)
        before_spec = node.provenance_spec
        key = manager._operations.graph.current_revision(node.uid)
        with pytest.raises(ValueError, match="unavailable"):
            manager._operations.paste(
                (node.uid,),
                SelectedSteps.from_program(
                    script(
                        start_label="Copied shift",
                        steps=(step,),
                        active_name="shifted",
                        primary_input="data",
                        script_inputs=(
                            ScriptInput(name="data"),
                            ScriptInput(
                                name="shift",
                                label="Unavailable shift",
                                node_uid="foreign-shift",
                            ),
                        ),
                    )
                ),
                source_graph_id="another-graph",
            )
        assert manager._operations.graph.current_revision(node.uid) == key
        assert node.provenance_spec == before_spec
        xr.testing.assert_identical(tool.slicer_area._data, before_data)


def test_manager_paste_structured_provenance_steps_into_selected_imagetools(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    operations = (
        AssignAttrsOperation(attrs={"copied": "yes"}),
        QSelAggregationOperation(dims=("z",)),
    )
    source_spec = full_data(*operations)
    dest_data_a = _provenance_paste_test_data("dest_a") + 100.0
    dest_data_b = _provenance_paste_test_data("dest_b") + 200.0
    expected_a = source_spec.apply(dest_data_a)
    expected_b = source_spec.apply(dest_data_b)

    with manager_context() as manager:
        tool_a = itool(dest_data_a.copy(deep=True), manager=False, execute=False)
        tool_b = itool(dest_data_b.copy(deep=True), manager=False, execute=False)
        assert isinstance(tool_a, erlab.interactive.imagetool.ImageTool)
        assert isinstance(tool_b, erlab.interactive.imagetool.ImageTool)
        index_a = manager.add_imagetool(
            tool_a,
            show=False,
            provenance_spec=full_data(),
        )
        index_b = manager.add_imagetool(
            tool_b,
            show=False,
            provenance_spec=full_data(),
        )
        _set_provenance_steps_clipboard(operations)

        manager.tree_view.clearSelection()
        select_tools(manager, [index_a, index_b])
        manager._paste_provenance_steps_from_clipboard()

        xr.testing.assert_identical(tool_a.slicer_area._data, expected_a)
        xr.testing.assert_identical(tool_b.slicer_area._data, expected_b)
        assert manager._tool_graph.root_wrappers[index_a].displayed_provenance_spec
        assert manager._tool_graph.root_wrappers[index_b].displayed_provenance_spec


def test_manager_pasted_scalar_coordinate_offset_uses_each_destination_value(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    operation = AffineCoordOperation(
        coord_name="eV",
        scale=1.0,
        offset=0.0,
        offset_coord="hv",
        offset_coord_sign=-1,
    )
    kinetic_energy = np.linspace(20.0, 23.0, 4)
    data_a = xr.DataArray(
        np.arange(4, dtype=float),
        dims="eV",
        coords={"eV": kinetic_energy, "hv": 21.2},
    )
    data_b = data_a.assign_coords(hv=40.0)

    with manager_context() as manager:
        tool_a = itool(data_a.copy(deep=True), manager=False, execute=False)
        tool_b = itool(data_b.copy(deep=True), manager=False, execute=False)
        assert isinstance(tool_a, erlab.interactive.imagetool.ImageTool)
        assert isinstance(tool_b, erlab.interactive.imagetool.ImageTool)
        index_a = manager.add_imagetool(
            tool_a,
            show=False,
            provenance_spec=full_data(),
        )
        index_b = manager.add_imagetool(
            tool_b,
            show=False,
            provenance_spec=full_data(),
        )
        _set_provenance_steps_clipboard((operation,))

        select_tools(manager, [index_a, index_b])
        manager._paste_provenance_steps_from_clipboard()

        np.testing.assert_allclose(
            tool_a.slicer_area._data.eV.values,
            kinetic_energy - data_a.hv.item(),
        )
        np.testing.assert_allclose(
            tool_b.slicer_area._data.eV.values,
            kinetic_energy - data_b.hv.item(),
        )
        assert (
            manager._tool_graph.root_wrappers[
                index_a
            ].displayed_provenance_spec.operations[-1]
            == operation
        )
        assert (
            manager._tool_graph.root_wrappers[
                index_b
            ].displayed_provenance_spec.operations[-1]
            == operation
        )


@pytest.mark.parametrize("target_kind", ["root", "source_child"])
def test_manager_paste_steps_preserves_nonuniform_public_dimension(
    target_kind: str,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape(3, 4) + 1.0,
        dims=("Track Shift", "eV"),
        coords={
            "Track Shift": [0.0, 1.0, 2.0],
            "eV": [-0.2, -0.1, 0.0, 0.1],
            "sample_temp": ("Track Shift", [20.0, 22.0, 25.0]),
            "mesh_current": ("Track Shift", [1.0, 2.0, 4.0]),
        },
        name="scan",
    )
    operations = (
        SwapDimsOperation(mapping={"Track Shift": "sample_temp"}),
        DivideByCoordOperation(coord_name="mesh_current"),
    )
    expected = full_data(*operations).apply(data)

    with manager_context() as manager:
        if target_kind == "root":
            tool = itool(data.copy(deep=True), manager=False, execute=False)
            assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
            index = manager.add_imagetool(
                tool,
                show=False,
                provenance_spec=full_data(),
            )
            node = manager._tool_graph.root_wrappers[index]
            select_tools(manager, [index])
        else:
            parent_tool = itool(data, manager=False, execute=False)
            assert isinstance(parent_tool, erlab.interactive.imagetool.ImageTool)
            parent_index = manager.add_imagetool(parent_tool, show=False)
            tool = itool(data.copy(deep=True), manager=False, execute=False)
            assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
            child_uid = manager.add_imagetool_child(
                tool,
                parent_index,
                show=False,
                source_spec=full_data(),
                source_auto_update=True,
            )
            node = manager._child_node(child_uid)
            select_child_tool(manager, child_uid)

        _set_provenance_steps_clipboard(operations)
        manager._paste_provenance_steps_from_clipboard()

        xr.testing.assert_identical(tool.slicer_area._data, expected)
        assert tuple(tool.slicer_area.data.dims) == ("sample_temp_idx", "eV")
        xr.testing.assert_identical(tool.slicer_area.displayed_data, expected)
        assert isinstance(node.info_text, str)


@pytest.mark.parametrize(
    "case",
    [
        "nonuniform_attr",
        "nonuniform_transpose",
        "nonuniform_sort",
        "nonuniform_script",
        "promoted_1d",
        "squeezed_5d",
    ],
)
def test_manager_paste_steps_starts_from_public_target_data(
    case: str,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape(3, 4) + 1.0,
        dims=("sample_temp", "eV"),
        coords={
            "sample_temp": [20.0, 22.0, 25.0],
            "eV": [-0.2, -0.1, 0.0, 0.1],
        },
        name="scan",
    )
    operations: tuple[ToolProvenanceOperation, ...]
    if case == "nonuniform_attr":
        operations = (AssignAttrsOperation(attrs={"sample": "reference"}),)
        expected = operations[0].apply(data)
    elif case == "nonuniform_transpose":
        operations = (TransposeOperation(dims=("eV", "sample_temp")),)
        expected = operations[0].apply(data)
    elif case == "nonuniform_sort":
        data = data.assign_coords(sample_temp=[25.0, 20.0, 22.0])
        operations = (SortByOperation(variables=("sample_temp",)),)
        expected = operations[0].apply(data)
    elif case == "nonuniform_script":
        operations = (
            ScriptCodeOperation(label="Offset data", code="derived = derived + 1.0"),
        )
        expected = data + 1.0
    elif case == "promoted_1d":
        data = data.isel(eV=0, drop=True)
        operations = (AssignAttrsOperation(attrs={"sample": "reference"}),)
        expected = operations[0].apply(data)
    else:
        data = data.expand_dims(a=[1.0], b=[2.0], c=[3.0])
        operations = (AssignAttrsOperation(attrs={"sample": "reference"}),)
        expected = operations[0].apply(data)

    with manager_context() as manager:
        tool = itool(data.copy(deep=True), manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        index = manager.add_imagetool(
            tool,
            show=False,
            provenance_spec=full_data(),
        )
        node = manager._tool_graph.root_wrappers[index]

        manager._operations.paste(
            (node.uid,),
            SelectedSteps.from_program(
                script(
                    *operations,
                    start_label="Copied operations",
                    active_name="derived",
                )
            ),
            review=lambda _entries: None,
        )

        xr.testing.assert_identical(tool.slicer_area._data, expected)
        # A pasted transpose sets the calculation layout just as a live transpose does.
        xr.testing.assert_identical(tool.slicer_area.displayed_data, expected)
        xr.testing.assert_identical(node.current_public_data(), expected)
        assert isinstance(node.info_text, str)


def test_manager_paste_structured_provenance_steps_into_pending_memory_imagetool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data("pending_dest").assign_coords(z=np.arange(5))
    operations = (AssignAttrsOperation(attrs={"copied": "yes"}),)
    expected = full_data(*operations).apply(data)

    with manager_context() as manager:
        tool = itool(data.copy(deep=True), manager=False, execute=False)
        assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
        index = manager.add_imagetool(
            tool,
            show=False,
            provenance_spec=full_data(),
        )
        tool.hide()

        workspace_path = tmp_path / "pending-provenance-paste.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace_path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._tool_graph.root_wrappers[index]
        assert node.pending_workspace_memory_payload is not None
        assert node.imagetool is None

        materialize_calls = 0
        materialize = manager._materialize_pending_workspace_payload

        def _record_materialize(
            target: manager_wrapper._ImageToolWrapper
            | manager_wrapper._ManagedWindowNode,
        ) -> bool:
            nonlocal materialize_calls
            materialize_calls += 1
            return materialize(target)

        monkeypatch.setattr(
            manager,
            "_materialize_pending_workspace_payload",
            _record_materialize,
        )

        _set_provenance_steps_clipboard(operations)
        manager.tree_view.clearSelection()
        select_tools(manager, [index])
        manager._update_info()
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        assert manager._metadata_paste_steps_action in menu.actions()
        assert manager._metadata_paste_steps_action.isEnabled()
        assert materialize_calls == 0
        assert node.pending_workspace_memory_payload is not None

        manager._paste_provenance_steps_from_clipboard()

        assert materialize_calls == 1
        assert node.pending_workspace_memory_payload is None
        assert node.imagetool is not None
        xr.testing.assert_identical(node.slicer_area._data, expected)
        assert node.displayed_provenance_spec is not None


def _paste_with_failures(manager, monkeypatch, *, good, bad):
    reports = []

    def report(
        count: int,
        failures: Sequence[tuple[manager_wrapper._ImageToolWrapper, Exception]],
    ) -> None:
        reports.append((count, {node.uid for node, _ in failures}))

    def fail(_title, exc, **_kwargs):
        raise exc

    editor = manager._provenance_edit_controller
    monkeypatch.setattr(editor, "_show_partial_paste_failures", report)
    monkeypatch.setattr(editor, "_show_failed", fail)
    manager.tree_view.clearSelection()
    select_tools(manager, sorted([good, *bad]))
    manager._paste_provenance_steps_from_clipboard()
    assert reports == [(1, {manager._node_for_target(index).uid for index in bad})]


@pytest.mark.parametrize("scalar", [False, True], ids=["missing-axis", "scalar"])
def test_manager_paste_structured_provenance_steps_reports_partial_failures(
    monkeypatch, manager_context, scalar
):
    operations = (
        AssignAttrsOperation(attrs={"copied": "yes"}),
        QSelAggregationOperation(dims=("z",)),
    )
    source_spec = full_data(*operations)
    good_data = _provenance_paste_test_data("good") + 100.0
    # The first case cannot calculate the mean. The second produces a scalar
    # that the viewer cannot display.
    bad_data = _provenance_paste_test_data("bad").isel(
        {"x": 0, "y": 0} if scalar else {"z": 0}, drop=True
    )
    expected_good = source_spec.apply(good_data)

    with manager_context() as manager:
        good_tool = itool(good_data.copy(deep=True), manager=False, execute=False)
        bad_tool = itool(bad_data.copy(deep=True), manager=False, execute=False)
        assert isinstance(good_tool, erlab.interactive.imagetool.ImageTool)
        assert isinstance(bad_tool, erlab.interactive.imagetool.ImageTool)
        good_index = manager.add_imagetool(
            good_tool,
            show=False,
            provenance_spec=full_data(),
        )
        bad_index = manager.add_imagetool(
            bad_tool,
            show=False,
            provenance_spec=full_data(),
        )
        _set_provenance_steps_clipboard(operations)
        _paste_with_failures(manager, monkeypatch, good=good_index, bad=(bad_index,))
        xr.testing.assert_identical(good_tool.slicer_area._data, expected_good)
        xr.testing.assert_identical(ToolsNamespace(manager)[bad_index].data, bad_data)


def test_paste_skips_only_the_destination_that_would_create_a_cycle(
    manager_context, monkeypatch
):
    scan = xr.DataArray(np.full((3, 4), 5.0), dims=("x", "y"))
    target = scan + 7
    with manager_context() as manager:
        for data in (scan, target):
            manager.add_imagetool(_history_window(data), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        tools.itool(tools[0] - tools[2], manager=True, execute=False)
        manager.tree_view.clearSelection()
        select_tools(manager, [3])
        manager._update_info()
        # Copy only the subtraction. The second input still depends on scan.
        select_calculations(manager, 0)
        copied, _ = _replay_selected_copy(manager, target, other=scan * 2)
        expected = target - scan * 2
        xr.testing.assert_identical(copied["derived"], expected)
        _paste_with_failures(manager, monkeypatch, good=1, bad=(0,))
        xr.testing.assert_identical(tools[0].data, scan)
        xr.testing.assert_identical(tools[1].data, expected)
        graph = manager._operations.graph
        assert graph.followed_entries(tools[1].uid) == {tools[2].uid}


@pytest.mark.parametrize(
    ("b_index", "d_index"), [(1, 3), (3, 1)], ids=["B-first", "D-first"]
)
def test_paste_keeps_the_destination_outside_a_cycle(
    manager_context, monkeypatch, b_index, d_index
):
    a = xr.DataArray(np.full((3, 4), 11.0), dims=("x", "y"))
    b, c, d = (xr.full_like(a, value) for value in (5, -23, 40))
    with manager_context() as manager:
        for data in (a, b, c, d) if b_index < d_index else (a, d, c, b):
            manager.add_imagetool(_history_window(data), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] - tools[b_index] + tools[2], manager=True, execute=False)
        _copy_calculations(manager, 4)
        # B and C would follow each other. D can still read both original inputs.
        _paste_with_failures(manager, monkeypatch, good=d_index, bad=(b_index, 2))
        xr.testing.assert_identical(tools[b_index].data, b)
        xr.testing.assert_identical(tools[2].data, c)
        xr.testing.assert_identical(tools[d_index].data, d - b + c)
        graph = manager._operations.graph
        assert graph.followed_entries(tools[d_index].uid) == {
            tools[b_index].uid,
            tools[2].uid,
        }


def test_partial_paste_keeps_the_shared_pinned_input(manager_context):
    from erlab._provenance._operations import ArithmeticOperation

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    correction = scan + 1
    with manager_context() as manager:
        # The first destination admits the saved input but cannot align with it.
        for data in (scan.isel(x=slice(2)), scan):
            manager.add_imagetool(_history_window(data), show=False)
        key = manager._provenance_revisions.add(correction)
        selection = SelectedSteps.from_program(
            script(
                start_label="Correction",
                active_name="derived",
                primary_input="data",
                script_inputs=(
                    ScriptInput(name="data"),
                    ScriptInput(
                        name="correction", revision_id=key, follow_source=False
                    ),
                ),
                steps=(
                    ReplayStep(
                        operation=ArithmeticOperation(symbol="-"),
                        input_bindings={"other": "correction"},
                    ),
                ),
            )
        )
        graph = manager._operations.graph
        bad, good = (manager._node_for_target(i).uid for i in (0, 1))
        assert not graph.has_revision(key)
        assert set(
            manager._operations.paste(
                (bad, good), selection, source_graph_id=graph.link_id
            )
        ) == {bad}
        xr.testing.assert_identical(graph.data(graph.refresh(good)), scan - correction)


@pytest.mark.parametrize("whole", [False, True], ids=["partial", "whole"])
def test_manager_copy_paste_kspace_conversion_steps_remain_group_editable(
    anglemap, manager_context, whole
):
    source_base = anglemap.qsel(eV=-0.1).copy(deep=True)
    source_operations = stamp_operation_group(
        (
            KspaceWorkFunctionOperation(work_function=4.2),
            KspaceSetNormalOperation(alpha=1.0, beta=2.0, delta=3.0),
            KspaceConvertOperation(bounds=None, resolution=None),
        ),
        kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
    )
    source_spec = full_data(*source_operations)
    source_data = source_spec.apply(source_base)
    dest_base = source_base.copy(deep=True)
    dest_base.values = dest_base.values + 100.0
    with manager_context() as manager:
        source_index = manager.add_imagetool(
            _history_window(source_data), show=False, provenance_spec=source_spec
        )
        parent = manager.add_imagetool(_history_window(dest_base), show=False)
        uid = manager.add_imagetool_child(
            _history_window(dest_base), parent, show=False, source_spec=full_data()
        )
        clipboard = QtWidgets.QApplication.clipboard()
        clipboard.clear()
        select_tools(manager, [source_index])
        manager._update_info()
        select_calculations(manager, *(range(3) if whole else range(2)))
        manager._copy_selected_derivation_code()
        payload = manager_details_panel._provenance_step_clipboard_payload(
            clipboard.mimeData()
        )
        assert payload is not None
        expected = (
            source_operations
            if whole
            else strip_operation_groups(source_operations[:2])
        )
        assert payload.operations == expected

        manager.tree_view.clearSelection()
        select_child_tool(manager, uid)
        manager._update_info(uid=uid)
        manager._paste_provenance_steps_from_clipboard()

        node = manager._child_node(uid)
        graph = manager._operations.graph
        assert graph.followed_entries(uid) == {manager._node_for_target(parent).uid}
        _, *history = graph.recorded_lineage(graph.current_revision(uid))
        pasted = tuple(step.producer.operation for step in history)
        if whole:
            xr.testing.assert_allclose(
                node.current_source_data(), source_spec.apply(dest_base)
            )
            assert strip_operation_groups(pasted) == strip_operation_groups(expected)
            assert operation_group_range(
                pasted, 0, kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND
            ) == (0, len(pasted))
            assert pasted[0].group.id != expected[0].group.id
        else:
            assert pasted == expected

        rows = [row for row in node.derivation_display_rows if row.application_id]
        assert len(rows) == len(expected)
        for row in rows:
            editable, reason = manager._provenance_edit_controller.can_edit_row(row)
            assert editable, reason
            assert (
                manager._provenance_edit_controller.uses_code_editor(row) is not whole
            )


def test_manager_paste_structured_steps_preserves_source_binding(
    qtbot, manager_context
):
    parent_data = _provenance_paste_test_data("parent")
    copied_operation = QSelAggregationOperation(dims=("z",))
    source_spec = full_data(copied_operation)
    source_data = source_spec.apply(parent_data)
    child_base_spec = full_data(AssignAttrsOperation(attrs={"child": "bound"}))
    child_data = child_base_spec.apply(parent_data)

    with manager_context() as manager:
        parent_tool = itool(parent_data, manager=False, execute=False)
        assert isinstance(parent_tool, erlab.interactive.imagetool.ImageTool)
        parent_index = manager.add_imagetool(parent_tool, show=False)
        child_tool = itool(child_data, manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            parent_index,
            show=False,
            source_spec=child_base_spec,
            source_auto_update=True,
        )
        child_node = manager._child_node(child_uid)
        filter_operation = GaussianFilterOperation(sigma={"z": 1.0})
        child_tool.slicer_area.apply_filter_operation(filter_operation)
        source_tool = itool(source_data, manager=False, execute=False)
        assert isinstance(source_tool, erlab.interactive.imagetool.ImageTool)
        source_index = manager.add_imagetool(
            source_tool,
            show=False,
            provenance_spec=source_spec,
        )

        manager.tree_view.clearSelection()
        select_tools(manager, [source_index])
        manager._update_info()
        select_calculations(manager, 0)
        manager._copy_selected_derivation_code()

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()

        graph = manager._operations.graph
        assert graph.followed_entries(child_uid) == {
            manager._node_for_target(parent_index).uid
        }
        assert child_node.source_auto_update
        assert not child_node.has_source_binding
        assert child_tool.slicer_area._accepted_filter_provenance_operation is None
        _, *steps = graph.recorded_lineage(graph.current_revision(child_uid))
        assert [step.producer.operation for step in steps] == [
            *child_base_spec.operations,
            DisplayFilter(operation=filter_operation, input_dims=child_data.dims),
            copied_operation,
        ]

        def expected(data):
            return copied_operation.apply(
                filter_operation.apply(child_base_spec.apply(data))
            )

        xr.testing.assert_identical(child_tool.slicer_area._data, expected(parent_data))
        updated = parent_data**2
        parent_tool.slicer_area.replace_source_data(updated)
        qtbot.wait_until(lambda: child_node.source_state == "fresh")
        xr.testing.assert_identical(child_tool.slicer_area._data, expected(updated))


@pytest.mark.usefixtures("approve_pasted_code")
def test_manager_paste_script_keeps_live_selection_and_rolls_back(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data("scan")
    child_source_spec = full_data(
        AssignAttrsOperation(attrs={"before": "script paste"})
    )
    child_data = child_source_spec.apply(data)
    script_operations = (
        ScriptCodeOperation(
            label="Offset data",
            code="result = derived + 2.0",
        ),
        QSelAggregationOperation(dims=("z",)),
    )
    script_spec = script(
        *script_operations,
        start_label="Run copied script",
        seed_code="derived = data",
        active_name="result",
    )
    script_data = replay_script_provenance(
        script_spec, {"data": data}, authorize=_authorize_execution
    )

    with manager_context() as manager:
        parent_tool = itool(data, manager=False, execute=False)
        assert isinstance(parent_tool, erlab.interactive.imagetool.ImageTool)
        parent_index = manager.add_imagetool(parent_tool, show=False)
        child_tool = itool(child_data, manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool,
            parent_index,
            show=False,
            source_spec=child_source_spec,
            source_auto_update=True,
        )
        source_tool = itool(script_data, manager=False, execute=False)
        assert isinstance(source_tool, erlab.interactive.imagetool.ImageTool)
        source_index = manager.add_imagetool(
            source_tool,
            show=False,
            provenance_spec=script_spec,
        )

        manager.tree_view.clearSelection()
        select_tools(manager, [source_index])
        manager._update_info()
        select_calculations(manager, 0, 1)
        manager._copy_selected_derivation_code()
        payload = manager_details_panel._provenance_step_clipboard_payload(
            QtWidgets.QApplication.clipboard().mimeData()
        )
        assert payload is not None
        python, average = payload.operations
        assert script_operations[0].code in python.code
        assert average == script_operations[1]
        copied = _exec_generated_code(
            QtWidgets.QApplication.clipboard().text(), {"data": data}
        )
        xr.testing.assert_identical(copied["result"], script_data)

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()

        child_node = manager._child_node(child_uid)
        expected = replay_script_provenance(
            script_spec,
            {"data": child_data},
            authorize=_authorize_execution,
        )
        xr.testing.assert_identical(child_tool.slicer_area._data, expected)
        assert child_node.source_spec is None
        assert child_node.source_auto_update
        replayed = _replay_full_copy(manager, data, monkeypatch)["result"]
        xr.testing.assert_identical(replayed, expected)
        qtbot.waitUntil(lambda: len(metadata_derivation_texts(manager)) >= 2)
        derivation = metadata_derivation_texts(manager)
        assert derivation[-2:] == ["Python", "Aggregate"]
        assert not any("Paste provenance steps" in label for label in derivation)
        assert not any("derived = data" in label for label in derivation)

        bad_operation = ScriptCodeOperation(
            label="Use unavailable scratch value",
            code="result = scratch + 1.0",
        )
        bad_spec = script(
            bad_operation,
            start_label="Run invalid copied script",
            seed_code="derived = data",
            active_name="result",
        )
        bad_tool = itool(data, manager=False, execute=False)
        assert isinstance(bad_tool, erlab.interactive.imagetool.ImageTool)
        bad_index = manager.add_imagetool(
            bad_tool,
            show=False,
            provenance_spec=bad_spec,
        )

        manager.tree_view.clearSelection()
        select_tools(manager, [bad_index])
        manager._update_info()
        select_calculations(manager, 0)
        manager._copy_selected_derivation_code()

        failures: list[tuple[str, Exception, dict[str, str]]] = []
        monkeypatch.setattr(
            manager._provenance_edit_controller,
            "_show_failed",
            lambda title, exc, **kwargs: failures.append((title, exc, kwargs)),
        )
        before = child_tool.slicer_area._data.copy(deep=True)
        before_spec = child_node.provenance_spec
        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()

        assert failures
        assert failures[0][0] == "Could Not Paste Provenance Steps"
        assert failures[0][2]["text"] == (
            "The copied provenance steps could not be applied."
        )
        assert (
            "dimensions, coordinates, and inputs" in failures[0][2]["unchanged_reason"]
        )
        assert "Revert to This Step" not in failures[0][2]["unchanged_reason"]
        xr.testing.assert_identical(child_tool.slicer_area._data, before)
        assert child_node.provenance_spec == before_spec
        assert child_node.source_spec is None


def test_python_continuation_review_and_edit(monkeypatch):
    from erlab._provenance._trust import provenance_operation_code_trust_entries
    from erlab.interactive.imagetool.manager._provenance_edit._editors import _step_code

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    first, last = "tmp = data + 1\nresult = tmp", "result = result + tmp.mean('x')"
    average = ReplayStep(operation=QSelAggregationOperation(dims=("x",)))
    operation = PythonOperation(code=first, continuation=(("result", average, last),))
    expected = 2 * (data + 1).mean("x")
    editor = _step_code(operation)
    assert operation.derivation_entry().code == editor
    xr.testing.assert_identical(
        _exec_generated_code(editor, {"data": data})["result"], expected
    )

    def fail(*_args, **_kwargs):
        pytest.fail("The recorded transform must execute directly.")

    monkeypatch.setattr(QSelAggregationOperation, "replay_code", fail)
    entries = provenance_operation_code_trust_entries(operation)
    assert [entry.code for entry in entries] == [first, last]
    with pytest.raises(PermissionError):
        operation.apply(data, authorization=_authorize_execution(entries[:1]))
    actual = operation.apply(data, authorization=_authorize_execution(entries))
    xr.testing.assert_identical(actual, expected)


@pytest.mark.parametrize(
    "operation",
    [
        PythonOperation(code="data + 10"),
        ExtensionRoutineOperation(
            script_name="scale.py",
            source_hash="a" * 64,
            routine_id="scale",
            routine_name="Scale",
            parameters={},
        ),
    ],
)
def test_python_continuation_rejects_embedded_code(operation):
    step = ReplayStep(operation=operation).model_dump(mode="json")
    with pytest.raises(ValueError, match="unary transform"):
        PythonOperation.model_validate(
            {"code": "result = data", "continuation": [["result", step, "result += 1"]]}
        )


@pytest.mark.usefixtures("approve_pasted_code")
@pytest.mark.parametrize("action", ["selected", "paste", "full"])
def test_copy_retains_python_names_across_averaging(
    manager_context, monkeypatch, action
):
    scan = xr.DataArray(np.arange(24.0).reshape(2, 3, 4), dims=("z", "x", "y"))
    target = scan + 100
    program = script(
        ScriptCodeOperation(label="Prepare", code="tmp = data + 1\nderived = tmp"),
        QSelAggregationOperation(dims=("z",)),
        ScriptCodeOperation(label="Add back", code="derived = derived + tmp.mean('z')"),
        start_label="Prepare scan",
        primary_input="data",
        active_name="derived",
        script_inputs=(ScriptInput(name="data"),),
    )
    original = replay_script_provenance(
        program, {"data": scan}, authorize=_authorize_execution
    )
    xr.testing.assert_identical(original, 2 * (scan + 1).mean("z"))
    with manager_context() as manager:
        manager.add_imagetool(
            _history_window(original), show=False, provenance_spec=program
        )
        manager.add_imagetool(_history_window(target), show=False)
        manager._set_metadata_node(manager._node_for_target(0))
        if action == "full":
            monkeypatch.setattr(manager, "_prompt_replay_input_name", lambda _: "data")
            result = _replay_full_copy(manager, target, monkeypatch)["derived"]
        else:
            select_calculations(manager, 0, 1, 2)
            code = _copy_selected_code(manager)
            if action == "selected":
                # A stale notebook variable must not replace the script's own value.
                namespace = {"data": target, "tmp": -scan}
                result = _exec_generated_code(code, namespace)["derived"]
            else:

                def fail(_title, exc, **_kwargs):
                    raise exc

                monkeypatch.setattr(
                    manager._provenance_edit_controller, "_show_failed", fail
                )
                manager.tree_view.clearSelection()
                select_tools(manager, [1])
                manager._paste_provenance_steps_from_clipboard()
                result = manager._node_for_target(1).current_source_data()
        xr.testing.assert_identical(result, 2 * (target + 1).mean("z"))


@pytest.mark.parametrize(
    ("action", "source_dtype"),
    [("selected", "int16"), ("selected", "float32"), ("full", "int16")],
)
def test_copy_converts_integer_input_before_arithmetic(
    manager_context, monkeypatch, action, source_dtype
):
    scan = xr.DataArray(
        np.full((3, 4), 20_000, dtype=np.int16), dims=("x", "y"), name="scan"
    )
    expected = scan.astype(float) * 2
    with manager_context() as manager:
        manager.add_imagetool(_history_window(scan.astype(source_dtype)), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        xr.testing.assert_identical(tools[1].data, expected)
        manager._set_metadata_node(manager._node_for_target(1))
        select_calculations(manager, 0)
        for data in (scan.astype(float), scan):
            if action == "selected":
                replayed, _ = _replay_selected_copy(manager, data)
            else:
                replayed = _replay_full_copy(manager, data, monkeypatch)
            xr.testing.assert_identical(replayed["derived"], expected)
            assert replayed["derived"].dtype == expected.dtype


@pytest.fixture(params=["selected", "full"])
def check_python_copy(manager_context, monkeypatch, request):
    def check(scan, code, output, expected):
        manager.add_imagetool(_history_window(scan), show=False)
        uid = manager._operations.submit(
            PythonOperation(code=code),
            {"data": Follow(manager._node_for_target(0).uid)},
            placement="detach",
            output_name=output,
        )
        node = manager._node_for_target(uid)
        xr.testing.assert_identical(node.current_public_data(), expected)
        manager._set_metadata_node(node)
        if request.param == "selected":
            monkeypatch.setattr(
                manager._provenance_edit_controller, "_show_unavailable", pytest.fail
            )
            select_metadata_rows(manager, _application_rows(manager))
            replayed, _ = _replay_selected_copy(manager, scan)
        else:
            monkeypatch.setattr(
                QtWidgets.QMessageBox, "warning", lambda _, __, msg: pytest.fail(msg)
            )
            replayed = _replay_full_copy(manager, scan, monkeypatch)
        xr.testing.assert_identical(replayed[output], expected)
        return replayed

    with manager_context() as manager:
        yield check


def test_copy_keeps_result_modified_through_a_view(check_python_copy):
    scan = _provenance_paste_test_data("scan") + 1
    expected = scan.copy()
    expected[0] = 0
    code = "result = data.copy()\nedge = result[0]\nedge[:] = 0"
    check_python_copy(scan, code, "corrected", expected)


def test_copy_keeps_min_max_local(check_python_copy):
    scan = _provenance_paste_test_data("scan") + 2
    expected = (scan - scan.min()) / (scan.max() - scan.min())
    code = "min = data.min()\nmax = data.max()\nresult = (data - min) / (max - min)"
    replayed = check_python_copy(scan, code, "normalized", expected)
    assert {"min", "max"}.isdisjoint(replayed)


def test_copy_keeps_multiline_detector_names(check_python_copy):
    scan = xr.DataArray(
        np.arange(36.0).reshape(3, 3, 4),
        dims=("det", "x", "y"),
        coords={"channel": ("det", ["good", "bad_a", "bad_b"])},
    )
    code = (
        "result = data.where(~data.channel.isin('''bad_a\nbad_b'''.splitlines()))"
        ".mean('det')"
    )
    check_python_copy(scan, code, "clean", scan.isel(det=0, drop=True))


@pytest.mark.usefixtures("approve_pasted_code")
def test_copy_authored_code_with_a_transposed_display_filter(
    manager_context, monkeypatch
):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "eV"))
    target = scan + 20
    program = script(
        ScriptCodeOperation(label="Square", code="squared = derived ** 2"),
        start_label="Run code",
        seed_code="derived = data",
        active_name="squared",
    )
    with manager_context() as manager:
        manager.add_imagetool(
            _history_window(scan**2), show=False, provenance_spec=program
        )
        manager.add_imagetool(_history_window(target), show=False)
        node = manager._node_for_target(0)
        area = node.slicer_area
        area.transpose_act.trigger()
        area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
        manager._set_metadata_node(node)
        manager.metadata_derivation_list.selectAll()
        copied, payload = _replay_selected_copy(manager, target)
        expected = target**2 - (target**2).min("x")
        step = manager_details_panel._provenance_step_clipboard_payload(
            QtWidgets.QApplication.clipboard().mimeData()
        )
        xr.testing.assert_identical(copied[step.spec.output_name], expected)

        def fail(_title, exc, **_kwargs):
            raise exc

        monkeypatch.setattr(manager._provenance_edit_controller, "_show_failed", fail)
        manager.tree_view.clearSelection()
        xr.testing.assert_identical(_paste_copied_steps(manager, 1, payload), expected)


def test_authored_paste_uses_the_accepted_display(manager_context, monkeypatch):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager._workspace_controller.local_code_edit = _authorize_local_edit
        manager.add_imagetool(_history_window(scan), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        node = manager._node_for_target(1)
        node.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min")
        )
        program = script(
            ScriptCodeOperation(label="Offset", code="result = derived + 3"),
            start_label="Start from data",
            active_name="result",
        )
        with monkeypatch.context() as patch:
            patch.setattr(node, "current_public_data", lambda: scan + 100)
            manager._operations.paste(
                (node.uid,),
                SelectedSteps.from_program(program),
                review=lambda _entries: None,
            )

        expected = (scan - scan.min("x")) * 2 + 3
        xr.testing.assert_identical(node.current_public_data(), expected)
        select_tools(manager, [1])
        manager._update_info()
        monkeypatch.setattr(manager, "_prompt_replay_input_name", lambda _: "data")
        xr.testing.assert_identical(
            _replay_full_copy(manager, scan, monkeypatch)["result"], expected
        )


@pytest.mark.usefixtures("approve_pasted_code")
def test_manager_paste_script_steps_replays_from_current_output_name(
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = _provenance_paste_test_data("scan")
    dest_base_spec = script(
        ScriptCodeOperation(
            label="Compute destination result",
            code="result = derived + 1.0",
        ),
        start_label="Start from destination data",
        seed_code="derived = data",
        active_name="result",
    )
    dest_data = replay_script_provenance(
        dest_base_spec, {"data": data}, authorize=_authorize_execution
    )
    copied_operation = ScriptCodeOperation(
        label="Offset copied result",
        code="result = derived + 2.0",
    )
    source_spec = script(
        copied_operation,
        start_label="Run copied script",
        seed_code="derived = data",
        active_name="result",
    )
    source_data = replay_script_provenance(
        source_spec, {"data": data}, authorize=_authorize_execution
    )

    with manager_context() as manager:

        def fail_paste(_title, error, **_kwargs):
            raise error

        monkeypatch.setattr(
            manager._provenance_edit_controller, "_show_failed", fail_paste
        )
        dest_tool = itool(dest_data, manager=False, execute=False)
        assert isinstance(dest_tool, erlab.interactive.imagetool.ImageTool)
        dest_index = manager.add_imagetool(
            dest_tool,
            show=False,
            provenance_spec=dest_base_spec,
        )
        source_tool = itool(source_data, manager=False, execute=False)
        assert isinstance(source_tool, erlab.interactive.imagetool.ImageTool)
        source_index = manager.add_imagetool(
            source_tool,
            show=False,
            provenance_spec=source_spec,
        )

        manager.tree_view.clearSelection()
        select_tools(manager, [source_index])
        manager._update_info()
        select_calculations(manager, 0)
        manager._copy_selected_derivation_code()

        manager.tree_view.clearSelection()
        select_tools(manager, [dest_index])
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()

        expected = dest_data + 2.0
        renderer_expected = (
            erlab.interactive.imagetool.slicer.ArraySlicer.validate_array(
                expected,
                copy_values=False,
            )
        )
        xr.testing.assert_identical(dest_tool.slicer_area._data, expected)
        xr.testing.assert_identical(dest_tool.slicer_area.data, renderer_expected)
        dest_node = manager._tool_graph.root_wrappers[dest_index]
        assert dest_node.displayed_provenance_spec is not None
        pasted_spec = dest_node.displayed_provenance_spec
        assert copied_operation.code in pasted_spec.operations[-1].code
        applied = dest_node.graph.revision(
            dest_node.graph.source_revision(dest_node.uid)
        )
        assert isinstance(applied.producer.operation, PythonOperation)
        assert dest_node.graph.has_revision(
            applied.producer.revisions_by_slot()["data"]
        )

        replayed = _replay_full_copy(manager, data, monkeypatch)["result"]
        xr.testing.assert_identical(replayed, expected)


def test_manager_divide_by_coord_child_refresh_and_code(
    qtbot,
    accept_dialog,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)) + 1.0,
        dims=["x", "y"],
        coords={
            "x": np.arange(3),
            "y": np.arange(4),
            "mesh_current": ("x", [1.0, 2.0, 4.0]),
        },
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)

        def _nest_divide(dialog) -> None:
            set_transform_launch_mode(dialog, "nest")
            dialog.coord_combo.setCurrentText("mesh_current")

        accept_dialog(parent_tool.mnb._divide_by_coord, pre_call=_nest_divide)

        parent = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)
        child_uid = parent._childtool_indices[0]
        child_tool = manager.get_imagetool(child_uid)

        expected = (data / data.mesh_current).rename("scan")
        xr.testing.assert_identical(child_tool.slicer_area.displayed_data, expected)
        graph = manager._operations.graph
        assert graph.followed_entries(child_uid) == {parent.uid}
        assert graph.entry(child_uid).recipe.operation == DivideByCoordOperation(
            coord_name="mesh_current"
        )

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_info(uid=child_uid)
        derivation = metadata_derivation_texts(manager)
        assert any("Divide by Coordinate" in line for line in derivation)

        copied: list[str] = []
        inputs = {}

        def checkpoint(key, _reserved):
            inputs["source_data"] = ToolsNamespace(manager).checkpoint(key)
            return "source_data"

        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
        menu = manager._build_metadata_derivation_menu()
        assert menu is not None
        trigger_menu_action(menu, manager._metadata_copy_full_action)

        namespace = _exec_generated_code(copied.pop(), inputs)
        xr.testing.assert_identical(namespace["divided"], expected)

        updated = (data * 2).assign_coords(mesh_current=("x", [4.0, 2.0, 1.0]))
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        assert graph.is_stale(child_uid)
        xr.testing.assert_identical(child_tool.slicer_area.displayed_data, expected)
        manager.metadata_provenance_page.update_button.click()
        assert not graph.is_stale(child_uid)
        xr.testing.assert_identical(
            child_tool.slicer_area.displayed_data,
            (updated / updated.mesh_current).rename("scan"),
        )


def test_manager_affine_coord_child_refreshes_from_formula(
    qtbot,
    accept_dialog,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)),
        dims=["x", "y"],
        coords={"x": np.arange(3), "y": ("y", [0.0, 0.2, 1.0, 3.0], {"units": "eV"})},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        assert parent_tool.slicer_area.data.dims == ("x", "y_idx")

        def _nest_affine(dialog) -> None:
            set_transform_launch_mode(dialog, "nest")
            dialog._coord_combo.setCurrentText("y")
            dialog.coord_widget.edit_mode_tabs.setCurrentIndex(1)
            dialog.coord_widget.scale_spin.setValue(2.0)
            dialog.coord_widget.offset_spin.setValue(0.5)

        accept_dialog(parent_tool.mnb._assign_coords, pre_call=_nest_affine)

        parent = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)
        child_uid = parent._childtool_indices[0]
        child_node = manager._child_node(child_uid)
        graph = manager._operations.graph
        assert graph.followed_entries(child_uid) == {parent.uid}
        assert graph.entry(child_uid).recipe.operation == AffineCoordOperation(
            coord_name="y", scale=2.0, offset=0.5
        )

        copied = []
        namespace = {}

        def checkpoint(key, _reserved):
            namespace["source_data"] = ToolsNamespace(manager).checkpoint(key)
            return "source_data"

        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        manager._set_metadata_node(child_node)

        def check_result(scan):
            expected = scan.assign_coords(y=scan.y.copy(data=2.0 * scan.y.values + 0.5))
            xr.testing.assert_identical(child_node.slicer_area.displayed_data, expected)
            manager._copy_full_derivation_code()
            code = copied.pop()
            assert "y_idx" not in code
            replayed = _exec_generated_code(code, namespace)["edited"]
            xr.testing.assert_identical(replayed, expected)

        check_result(data)
        updated = data.assign_coords(y=data.y.copy(data=data.y.values + 10.0))
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        assert graph.is_stale(child_uid)
        check_result(data)
        manager.metadata_provenance_page.update_button.click()
        assert not graph.is_stale(child_uid)
        check_result(updated)


def test_manager_assign_attrs_child_refreshes_from_operation(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)),
        dims=["x", "y"],
        coords={"x": np.arange(3), "y": np.arange(4)},
        attrs={"source": "old"},
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)

        def _nest_attrs(dialog) -> None:
            set_transform_launch_mode(dialog, "nest")
            source_row = next(
                row
                for row in range(dialog.table.rowCount())
                if dialog._row_key(row) == "source"
            )
            dialog.table.item(source_row, 2).setText("new")
            dialog._add_empty_row()
            flag_row = dialog.table.rowCount() - 1
            dialog.table.item(flag_row, 0).setText("flag")
            typing.cast(
                "QtWidgets.QComboBox", dialog.table.cellWidget(flag_row, 1)
            ).setCurrentText("Bool")
            dialog.table.item(flag_row, 2).setText("True")

        accept_dialog(parent_tool.mnb._assign_attrs, pre_call=_nest_attrs)

        parent = manager._tool_graph.root_wrappers[0]
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)
        child_uid = parent._childtool_indices[0]
        child_tool = manager.get_imagetool(child_uid)

        attrs = {"source": "new", "flag": True}
        expected = data.assign_attrs(attrs)
        xr.testing.assert_identical(child_tool.slicer_area.displayed_data, expected)
        graph = manager._operations.graph
        assert graph.followed_entries(child_uid) == {parent.uid}
        assert graph.entry(child_uid).recipe.operation == AssignAttrsOperation(
            attrs=attrs
        )

        updated = data.assign_attrs(source="updated", count=2)
        with qtbot.wait_signal(manager._sigDataReplaced):
            replace_data(0, updated)

        assert graph.is_stale(child_uid)
        xr.testing.assert_identical(child_tool.slicer_area.displayed_data, expected)
        graph.refresh(child_uid)
        assert not graph.is_stale(child_uid)
        xr.testing.assert_identical(
            child_tool.slicer_area.displayed_data, updated.assign_attrs(attrs)
        )


@pytest.mark.parametrize(
    ("code", "signed"),
    [("np.sqrt(data)", False), ("root = np.sqrt(data)\nresult = root", True)],
)
def test_copy_steps_keeps_python_between_native_steps(
    manager_context, monkeypatch, tmp_path, code, signed
):
    from erlab._code_trust import CodeTrustReason
    from erlab._provenance._operations import ArithmeticOperation, PythonOperation
    from erlab.interactive._code_trust import _ui
    from tests.interactive.imagetool.manager.provenance._common import _reopen_history

    scan = xr.DataArray(np.full((3, 4), 5.0), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager.add_imagetool(_history_window(scan), show=False)
        parent = manager._node_for_target(0)
        uid = manager._operations.submit(
            ArithmeticOperation.from_scalar("*", 2),
            {"data": Follow(parent.uid)},
            then=(PythonOperation(code=code), ArithmeticOperation.from_scalar("+", 1)),
            placement="nest",
            destination=parent.uid,
            output_name="derived",
        )
        node = manager._child_node(uid)
        manager._set_metadata_node(node)
        rows = _application_rows(manager)
        assert len(rows) == 3
        select_metadata_rows(manager, rows)
        target = scan + 2
        namespace, payload = _replay_selected_copy(manager, target)
        expected = np.sqrt(target * 2) + 1
        xr.testing.assert_identical(namespace["derived"], expected)
        manager.tree_view.clearSelection()
        index = manager.add_imagetool(_history_window(target), show=False)
        if signed:
            _reopen_history(manager, index, tmp_path / "approved.itws")
            assert (
                manager._workspace_state.code_trust.reason == CodeTrustReason.SIGNATURE
            )
            manager.tree_view.clearSelection()

        def failed(title, exc, **kwargs):
            raise exc

        monkeypatch.setattr(manager._provenance_edit_controller, "_show_failed", failed)
        reviews = []

        def review(_parent, manifest, **_kwargs):
            reviews.append([entry.code for entry in manifest.entries])
            return len(reviews) == 2

        monkeypatch.setattr(_ui, "confirm_code_trust", review)
        before = manager._operations.graph.revision_ids
        xr.testing.assert_identical(
            _paste_copied_steps(manager, index, payload), target
        )
        assert manager._operations.graph.revision_ids == before
        manager.tree_view.clearSelection()
        pasted = _paste_copied_steps(manager, index, payload)
        assert reviews == [[code], [code]]
        xr.testing.assert_identical(pasted, expected)
        graph = manager._operations.graph
        source = graph.source_revision(manager._node_for_target(index).uid)
        lineage = graph.recorded_lineage(source)
        assert [step.producer.operation.op for step in lineage if step.producer] == [
            "arithmetic",
            "python",
            "arithmetic",
        ]


@pytest.mark.parametrize("expression", ["a - b", "a * 2 - b", "a - b * 2"])
def test_paste_arithmetic_on_filtered_result(
    manager_context, monkeypatch, qtbot, tmp_path, expression
):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    other = xr.ones_like(scan)

    def calculate(a, b):
        if expression == "a * 2 - b":
            return a * 2 - b
        if expression == "a - b * 2":
            return a - b * 2
        return a - b

    with manager_context() as manager:

        def fail_paste(_title, exc, **_):
            raise exc

        monkeypatch.setattr(
            manager._provenance_edit_controller, "_show_failed", fail_paste
        )
        for data in (scan, other, scan + 20):
            manager.add_imagetool(_history_window(data), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(calculate(tools[0], tools[1]), manager=True, execute=False)
        tools.itool(tools[2] + 100, manager=True, execute=False)
        target = manager._node_for_target(4)
        target.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min")
        )
        select_tools(manager, [3])
        manager._update_info()
        rows = _application_rows(manager)
        select_metadata_rows(manager, rows)
        clipboard = QtWidgets.QApplication.clipboard()
        clipboard.clear()
        manager._copy_selected_derivation_code()
        assert clipboard.mimeData().hasFormat(
            manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [4])
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()

        def check(parent, second):
            raw = parent + 100
            expected = calculate(raw - raw.min("x"), second)
            xr.testing.assert_identical(target.current_public_data(), expected)
            graph = manager._operations.graph
            for query in (graph.recorded_inputs, graph.update_inputs):
                assert [source.entry_id for _, source, *_ in query(target.uid)] == [
                    manager._node_for_target(i).uid for i in (2, 1)
                ]

        check(scan + 20, other)
        target = _reopen_history(manager, 4, tmp_path / "pasted.itws")
        check(scan + 20, other)
        graph = manager._operations.graph
        manager._data_replace([scan * 3], [2])
        assert graph.is_stale(target.uid)
        assert manager._operations.update(target.uid)
        check(scan * 3, other)
        graph.set_auto(target.uid, enabled=True)
        manager._data_replace([other * 4], [1])
        qtbot.wait_until(lambda: not graph.is_stale(target.uid))
        check(scan * 3, other * 4)


def test_paste_with_watched_auxiliary(manager_context, monkeypatch):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    with manager_context() as manager:

        def fail_paste(_title, exc, **_):
            raise exc

        monkeypatch.setattr(
            manager._provenance_edit_controller, "_show_failed", fail_paste
        )
        manager.add_imagetool(_history_window(scan), show=False)
        manager._data_watched_update("background", "watch:background", scan * 2)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] - tools[1], manager=True, execute=False)
        select_tools(manager, [2])
        manager._update_info()
        select_metadata_rows(manager, _application_rows(manager))
        manager._copy_selected_derivation_code()
        manager.add_imagetool(_history_window(scan + 5), show=False)
        manager.tree_view.clearSelection()
        select_tools(manager, [3])
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()
        xr.testing.assert_identical(
            tools[3].data, scan + 5 - (scan * 2).rename("background")
        )
        manager._data_watched_update("background", "watch:background", scan * 3)
        assert manager._operations.graph.is_stale(tools[3].uid)
        assert manager._operations.update(tools[3].uid)
        xr.testing.assert_identical(
            tools[3].data, scan + 5 - (scan * 3).rename("background")
        )


@pytest.mark.usefixtures("approve_pasted_code")
def test_paste_connected_calculations_keeps_every_branch(
    manager_context, monkeypatch, tmp_path
):
    from erlab._provenance._operations import PythonOperation

    scan = xr.DataArray(
        np.arange(30.0).reshape(5, 6),
        coords={"x": np.arange(5.0), "eV": np.arange(6.0)},
        name="scan",
    )
    shift = xr.DataArray([0.0, 1.0, 0.0, -1.0, 0.0], dims="x", coords={"x": scan.x})
    grid = scan.isel(eV=slice(None, None, 2))
    target = scan * 5

    def expected(data, offsets):
        shifted = erlab.analysis.transform.shift(data + 1, offsets, along="eV")
        return xr.concat([shifted.interp(eV=grid.eV), grid], dim="branch") / 2

    with manager_context() as manager:
        for data in (scan, shift, grid, target):
            manager.add_imagetool(_history_window(data), show=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] + 1, manager=True, execute=False)
        uid = tools[4].uid
        for operation, index in (
            (ShiftFromInputOperation(along="eV"), 1),
            (InterpolationFromInputOperation(dimensions=("eV",)), 2),
            (ConcatOperation(input_count=2, dim="branch"), 2),
        ):
            (slot,) = operation.input_slots()
            manager._operations.submit(
                operation,
                {"data": Follow(uid), slot: Follow(tools[index].uid)},
                placement="replace",
                destination=uid,
                output_name="derived",
            )
        manager._operations.submit(
            PythonOperation(code="result = data / 2"),
            {"data": Follow(uid)},
            placement="replace",
            destination=uid,
            output_name="derived",
        )
        xr.testing.assert_identical(tools[4].data, expected(scan, shift))
        manager._set_metadata_node(manager._node_for_target(4))
        rows = _application_rows(manager)
        assert len(rows) == 5
        select_metadata_rows(manager, rows)
        editor = manager._provenance_edit_controller
        monkeypatch.setattr(editor, "_show_unavailable", pytest.fail)

        def fail(_title, exc, **_):
            raise exc

        monkeypatch.setattr(editor, "_show_failed", fail)
        with monkeypatch.context() as guard:
            guard.setattr(
                editor,
                "_display_spec_for_row",
                lambda *_, **__: pytest.fail(
                    "reconstructed a script from a native selection"
                ),
            )
            manager._copy_selected_derivation_code()
        clipboard = QtWidgets.QApplication.clipboard()
        copied = _exec_generated_code(
            clipboard.text(),
            {"data": target, "shift": shift, "target": grid, "other_0": grid},
        )
        xr.testing.assert_identical(copied["derived"], expected(target, shift))
        manager.tree_view.clearSelection()
        select_tools(manager, [3])
        manager._update_info()
        manager._paste_provenance_steps_from_clipboard()
        xr.testing.assert_identical(tools[3].data, expected(target, shift))
        node = _reopen_history(manager, 3, tmp_path / "connected.itws")
        graph = manager._operations.graph
        assert graph.followed_entries(node.uid) == {
            manager._node_for_target(i).uid for i in (1, 2)
        }
        manager._data_replace([-shift], [1])
        assert graph.is_stale(node.uid)
        assert manager._operations.update(node.uid)
        xr.testing.assert_identical(
            node.current_public_data(), expected(target, -shift)
        )


def test_new_operation_uses_ordered_inputs_in_every_workflow(
    manager_context, monkeypatch, tmp_path, qtbot
):
    """Register one ordinary call without teaching any host about its slots."""
    from erlab._provenance import _model
    from erlab._provenance._calls import Call, CallOperation, InputRef

    _model._ensure_operation_catalog_loaded()
    monkeypatch.setattr(_model, "_OPERATION_TYPES", _model._OPERATION_TYPES.copy())

    class BoundValues(CallOperation):
        op: typing.Literal["bound_values"] = "bound_values"

        def input_slots(self):
            return ("lower", "ceiling")

        def invocation(self):
            return Call.method(
                "clip", kwargs={"min": InputRef("lower"), "max": InputRef("ceiling")}
            )

        def derivation_label(self):
            return "Limit values"

    def fail(_title, exc, **_):
        raise exc

    scan = xr.DataArray(
        np.arange(12, dtype=np.float32).reshape(3, 4),
        coords={"x": [0, 1, 2], "eV": [0.0, 0.25, 0.5, 0.75]},
        name="scan",
    )
    limits = (scan + 3).rename("limits")
    path = tmp_path / "limits.h5"
    limits.to_netcdf(path, engine="h5netcdf")
    target = 2 * scan - 3

    def check(actual, data, bounds, *, scaled=False):
        low = bounds - bounds.min("x")
        if scaled:
            low = low / low.max("x")
        expected = data.copy(data=np.clip(data.values, low.values, bounds.values))
        assert actual.dtype == expected.dtype
        xr.testing.assert_identical(actual, expected)

    with manager_context() as manager:
        monkeypatch.setattr(manager._provenance_edit_controller, "_show_failed", fail)
        manager.add_imagetool(_history_window(scan), show=False)
        open_netcdf_scans(qtbot, manager, [path])
        manager.add_imagetool(_history_window(target), show=False)
        primary, aux = (manager._node_for_target(i) for i in range(2))
        aux.slicer_area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min")
        )
        uid = manager._operations.submit(
            BoundValues(),
            {
                "ceiling": Follow(aux.uid, "source"),
                "lower": Follow(aux.uid),
                "data": Follow(primary.uid),
            },
            placement="detach",
            output_name="bounded",
        )
        result = manager._node_for_target(uid)
        check(result.current_source_data(), scan, limits)
        graph = manager._operations.graph
        for read in (graph.recorded_inputs, graph.update_inputs):
            assert list(read(uid)) == [
                ("data", Follow(primary.uid)),
                ("lower", Follow(aux.uid)),
                ("ceiling", Follow(aux.uid, "source")),
            ]

        manager._set_metadata_node(result)
        select_metadata_rows(manager, _application_rows(manager))
        clipboard = QtWidgets.QApplication.clipboard()
        clipboard.clear()
        manager._copy_selected_derivation_code()
        payload = bytes(
            clipboard.mimeData().data(
                manager_details_panel._PROVENANCE_STEPS_CLIPBOARD_MIME
            )
        )
        assert payload
        copied = _exec_generated_code(
            clipboard.text(),
            {
                "data": target,
                "lower": limits - limits.min("x"),
                "ceiling": limits,
            },
        )
        check(copied["bounded"], target, limits)
        manager.tree_view.clearSelection()
        check(_paste_copied_steps(manager, 2, payload), target, limits)
        duplicate = manager.duplicate_imagetool(2)
        workspace = tmp_path / "bounds.itws"
        dest = _reopen_history(manager, 2, workspace)
        graph = manager._operations.graph
        changed = NormalizeOperation(dims=("x",), mode="minmax")
        manager.get_imagetool(1).slicer_area.apply_filter_operation(changed)
        for node in (dest, manager._node_for_target(duplicate)):
            assert graph.is_stale(node.uid)
            assert manager._operations.update(node.uid)
            check(node.current_source_data(), target, limits, scaled=True)

    with manager_context() as receiver:
        monkeypatch.setattr(receiver._provenance_edit_controller, "_show_failed", fail)
        receiver.add_imagetool(_history_window(target), show=False)
        check(_paste_copied_steps(receiver, 0, payload), target, limits)
        assert receiver._workspace_controller.loading._load_workspace_file(
            workspace,
            replace=False,
            associate=False,
            mark_dirty=False,
            select=False,
        )
        imported = receiver._node_for_target(3)
        check(imported.current_source_data(), target, limits)
        receiver.get_imagetool(2).slicer_area.apply_filter_operation(changed)
        assert receiver._operations.graph.is_stale(imported.uid)
        assert receiver._operations.update(imported.uid)
        check(imported.current_source_data(), target, limits, scaled=True)
