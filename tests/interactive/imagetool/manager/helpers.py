from __future__ import annotations

import contextlib
import logging
import typing

import numpy as np
import pydantic
import pytest
import xarray as xr
import xarray.testing
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive.imagetool.manager._registry as manager_registry
import erlab.interactive.imagetool.manager._workspace._store as workspace_store
from erlab._provenance._model import (
    ScriptInput,
    ScriptInputDataRole,
    ToolProvenanceSpec,
    script,
)
from erlab._provenance._operations import ScriptCodeOperation
from erlab._provenance._trust import provenance_code_trust_entries
from erlab.interactive._fit2d import Fit2DTool
from erlab.interactive.imagetool._mainwindow import ImageTool
from erlab.interactive.imagetool.manager._io import _MultiFileHandler

if typing.TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Mapping, Sequence

    from erlab.interactive.fermiedge import GoldTool
    from erlab.interactive.imagetool.manager import ImageToolManager
    from erlab.interactive.imagetool.manager._modelview import (
        _ImageToolWrapperItemDelegate,
        _ImageToolWrapperItemModel,
    )

logger = logging.getLogger(__name__)


CONSOLE_HELPER_OFFSET = 2.5


def wait_for_idle_work(qtbot, manager: ImageToolManager) -> None:
    qtbot.wait_until(lambda: not manager._interaction_gate._pending_work, timeout=5000)


def activate_widget_shortcut(widget: QtWidgets.QWidget, sequence: str) -> None:
    for shortcut in widget.findChildren(QtWidgets.QShortcut):
        if shortcut.parent() is not widget:
            continue
        shortcut_sequence = shortcut.key().toString(
            QtGui.QKeySequence.SequenceFormat.PortableText
        )
        if shortcut_sequence == sequence:
            shortcut.activated.emit()
            return
    raise AssertionError(f"{sequence!r} shortcut is not registered on {widget!r}")


def open_netcdf_scans(
    qtbot, manager: ImageToolManager, paths: list[pathlib.Path]
) -> None:
    """Load scans through the Manager so the graph can verify each file version."""
    reader = _MultiFileHandler(
        manager, paths, xr.load_dataarray, {"engine": "h5netcdf"}
    )
    with qtbot.wait_signal(reader.sigFinished, timeout=10000):
        reader.start()
    assert reader.loaded == paths


def adopt_workspace_path(manager: ImageToolManager, path: str | pathlib.Path) -> None:
    """Adopt a workspace path while preserving the document-lock contract."""
    controller = manager._workspace_controller
    with controller._workspace_document_access_context(path) as access:
        store = workspace_store.WorkspaceStore.active(access.path)
        if store is None:
            store = workspace_store.WorkspaceStore(
                access.path, create=not access.path.exists()
            )
        controller._set_workspace_path(
            access.path,
            workspace_access=access,
            store=store,
        )


def console_helper_dependency(value):
    return value + CONSOLE_HELPER_OFFSET


def console_helper(value):
    return console_helper_dependency(value)


def legacy_script_inputs(
    manager: ImageToolManager,
    input_targets: Sequence[int | str],
    *,
    detached_input_uid: str | None = None,
    data_role: ScriptInputDataRole = "displayed",
    input_names: Sequence[str] | None = None,
) -> tuple[ScriptInput, ...]:
    """Capture the named operands of an older Manager script."""
    names = (None,) * len(input_targets) if input_names is None else input_names
    return tuple(
        manager._lineage_controller._script_input_for_node(
            manager._node_for_target(target),
            name=name,
            detached_input_uid=detached_input_uid,
            data_role=data_role,
        )
        for target, name in zip(input_targets, names, strict=True)
    )


def legacy_script_provenance(
    manager: ImageToolManager,
    input_targets: Sequence[int | str],
    *,
    operation_label: str,
    operation_code: str,
    active_name: str = "derived",
    detached_input_uid: str | None = None,
    data_role: ScriptInputDataRole = "displayed",
    input_names: Sequence[str] | None = None,
) -> ToolProvenanceSpec:
    """Build a script saved before the Manager recorded native graph operations."""
    return script(
        ScriptCodeOperation(label=operation_label, code=operation_code),
        active_name=active_name,
        start_label="Run ImageTool manager action",
        script_inputs=legacy_script_inputs(
            manager,
            input_targets,
            detached_input_uid=detached_input_uid,
            data_role=data_role,
            input_names=input_names,
        ),
    )


def publish_legacy_result(
    node,
    data: xr.DataArray,
    spec: ToolProvenanceSpec,
    *,
    replay_source_data: xr.DataArray | None,
) -> None:
    """Publish an already evaluated step from a released workspace."""
    manager = node.manager
    store = manager._provenance_revisions
    with (
        manager._extensions.execution.capture_replay_sources() as sources,
        contextlib.ExitStack() as approval,
    ):
        approval.enter_context(manager._workspace_controller.local_provenance_change())
        previous = (
            node.revision_id_for_role("source")
            if node.uid not in manager._operations.graph
            else None
        )
        normalized = store.normalize_provenance(
            spec, replay_source_data=replay_source_data
        )
        key = store.add(
            data, normalized, primary_revision_id=previous, source_owner_uid=node.uid
        )
        edit = manager._operations.graph.prepare_restore(
            node.uid, store.bind(key, normalized)
        )
        manager._provenance_edit_controller._publish_history(
            (), (edit,), sources, approval
        )


def show_legacy_script_result(
    manager: ImageToolManager,
    data: xr.DataArray,
    input_targets: Sequence[int | str],
    *,
    operation_label: str,
    operation_code: str,
    data_role: ScriptInputDataRole = "displayed",
    detached_input_uid: str | None = None,
) -> int:
    """Open a legacy result with its script and source ownership recorded together."""
    tool = erlab.interactive.itool(data, manager=False, execute=False)
    assert isinstance(tool, ImageTool)
    controller = manager._workspace_controller
    source_uids = tuple(
        manager._node_for_target(target).uid for target in input_targets
    )
    with controller.local_provenance_change(
        edited_entries=lambda: controller._locate_imagetool_code_trust_entries(
            provenance_code_trust_entries(
                tool.provenance_spec,
                location_prefix="runtime",
                include_inputs=False,
            ),
            node_getter=lambda: manager._node_for_target(created),
        ),
        source_owners=lambda: {manager._node_for_target(created).uid: source_uids},
    ):
        created = manager.add_imagetool(
            tool,
            show=True,
            activate=True,
            provenance_spec=legacy_script_provenance(
                manager,
                input_targets,
                operation_label=operation_label,
                operation_code=operation_code,
                data_role=data_role,
                detached_input_uid=detached_input_uid,
            ),
        )
    return created


def select_tools(
    manager: ImageToolManager, indices: list[int], deselect: bool = False
) -> None:
    selection_model = manager.tree_view.selectionModel()

    for index in indices:
        qmodelindex = manager.tree_view._model._row_index(index)
        selection_model.select(
            QtCore.QItemSelection(qmodelindex, qmodelindex),
            QtCore.QItemSelectionModel.SelectionFlag.Deselect
            if deselect
            else QtCore.QItemSelectionModel.SelectionFlag.Select,
        )


def select_child_tool(
    manager: ImageToolManager, uid: str, deselect: bool = False
) -> None:
    selection_model = manager.tree_view.selectionModel()

    qmodelindex = manager.tree_view._model._row_index(uid)
    selection_model.select(
        QtCore.QItemSelection(qmodelindex, qmodelindex),
        QtCore.QItemSelectionModel.SelectionFlag.Deselect
        if deselect
        else QtCore.QItemSelectionModel.SelectionFlag.Select,
    )


def click_tree_view_pos(
    view: QtWidgets.QTreeView,
    pos: QtCore.QPoint,
) -> None:
    global_pos = view.viewport().mapToGlobal(pos)
    view.mouseReleaseEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.QPointF(pos),
            QtCore.QPointF(global_pos),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
    )


def assert_nonempty_tooltip(text: str | None) -> None:
    assert isinstance(text, str)
    assert text.strip()


def _use_isolated_manager_registry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    registry_path = tmp_path / "managers.json"
    monkeypatch.setattr(manager_registry, "_REGISTRY_PATH", registry_path)
    monkeypatch.setattr(
        manager_registry,
        "_LOCK_PATH",
        registry_path.with_suffix(registry_path.suffix + ".lock"),
    )
    manager_registry.clear_default_manager()
    return manager_registry


def child_status_badge(
    manager: ImageToolManager, uid: str
) -> tuple[QtCore.QRect, str | None, QtCore.QModelIndex]:
    model = typing.cast("_ImageToolWrapperItemModel", manager.tree_view.model())
    delegate = typing.cast(
        "_ImageToolWrapperItemDelegate", manager.tree_view.itemDelegate()
    )

    ancestors: list[str] = []
    node = manager._child_node(uid)
    while node.parent_uid is not None:
        ancestors.append(node.parent_uid)
        parent = manager._tool_graph.nodes[node.parent_uid]
        if not hasattr(parent, "parent_uid"):
            break
        node = typing.cast("typing.Any", parent)
    for ancestor_uid in reversed(ancestors):
        manager.tree_view.expand(model._row_index(ancestor_uid))

    index = model._row_index(uid)
    manager.tree_view.scrollTo(index)
    option = QtWidgets.QStyleOptionViewItem()
    option.rect = manager.tree_view.visualRect(index)
    option.font = manager.tree_view.font()
    badge_rect, badge_text, _ = delegate._compute_dependency_status_info(
        option, manager._child_node(uid)
    )
    assert badge_rect is not None
    return badge_rect, badge_text, index


def dependency_status_badge(
    manager: ImageToolManager, target: int | str
) -> tuple[QtCore.QRect, QtCore.QModelIndex]:
    model = typing.cast("_ImageToolWrapperItemModel", manager.tree_view.model())
    delegate = typing.cast(
        "_ImageToolWrapperItemDelegate", manager.tree_view.itemDelegate()
    )

    index = model._row_index(target)
    manager.tree_view.scrollTo(index)
    option = delegate._option_for_index(manager.tree_view, index)
    badge_rect, badge_text, _ = delegate._compute_dependency_status_info(
        option, manager._node_for_target(target)
    )
    assert badge_rect is not None
    assert badge_text is not None
    return badge_rect, index


def click_child_status_badge(
    manager: ImageToolManager,
    uid: str,
    accept_dialog,
    *,
    pre_call: Callable[[QtWidgets.QDialog], None] | None = None,
    accept_call: Callable[[QtWidgets.QDialog], None] | None = None,
) -> None:
    badge_rect, _, _ = child_status_badge(manager, uid)
    click_pos = badge_rect.center()
    global_click_pos = manager.tree_view.viewport().mapToGlobal(click_pos)
    accept_dialog(
        lambda: manager.tree_view.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                QtCore.QPointF(click_pos),
                QtCore.QPointF(global_click_pos),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        ),
        pre_call=pre_call,
        accept_call=accept_call,
    )


def configure_goldtool_child(tool: GoldTool, qtbot, *, spline: bool = False) -> None:
    with (
        QtCore.QSignalBlocker(tool.params_edge),
        QtCore.QSignalBlocker(tool.params_poly),
        QtCore.QSignalBlocker(tool.params_spl),
        QtCore.QSignalBlocker(tool.params_tab),
    ):
        tool._restore_parameter_group_values(
            tool.params_edge,
            {
                "T (K)": 45.0,
                "Fix T": False,
                "Bin x": 2,
                "Bin y": 3,
                "Resolution": 0.015,
                "Step edge": False,
                "Linear": False,
                "Method": "cg",
                "Scale cov": False,
                "# CPU": 1,
            },
        )
        tool._restore_parameter_group_values(
            tool.params_poly,
            {
                "Degree": 3,
                "Scale cov": False,
                "Residuals": True,
                "Corrected": not spline,
                "Shift coords": False,
            },
        )
        tool._restore_parameter_group_values(
            tool.params_spl,
            {
                "Auto": False,
                "lambda": 2.5,
                "Residuals": True,
                "Corrected": spline,
                "Shift coords": False,
            },
        )
        tool.params_tab.setCurrentIndex(1 if spline else 0)

    tool.params_roi.modify_roi(x0=-8.0, x1=8.0, y0=-0.2, y1=0.1)
    tool.refit_on_source_update_check.setChecked(True)
    tool._toggle_step_edge()
    tool._sync_spline_lambda_enabled()

    def fit_centers(gold, **kwargs):
        center = gold.mean("eV")
        return center, xr.ones_like(center)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(erlab.analysis.gold, "edge", fit_centers)
        tool.perform_edge_fit()
        qtbot.wait_until(lambda: tool.result is not None)


class _UnserializableChildState(pydantic.BaseModel):
    value: int = 0


class _UnserializableChildTool(
    erlab.interactive.utils.ToolWindow[_UnserializableChildState]
):
    StateModel = _UnserializableChildState
    tool_name = "unserializable-child"

    def __init__(self, data: xr.DataArray) -> None:
        super().__init__()
        self._data = data
        self._status = _UnserializableChildState()
        self.set_script_inputs(
            (ScriptInput(name="data", data_role="displayed"),),
            primary_input="data",
        )

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    @property
    def tool_status(self) -> _UnserializableChildState:
        return self._status

    @tool_status.setter
    def tool_status(self, status: _UnserializableChildState) -> None:
        self._status = status

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._data = inputs["data"]

    def _raise_serialization_error(self) -> typing.NoReturn:
        raise ValueError(
            "goldtool save/load/duplication is unsupported when `data_corr` "
            "is provided separately"
        )

    def to_dataset(self) -> xr.Dataset:
        self._raise_serialization_error()

    def duplicate(self, **kwargs) -> typing.Self:
        self._raise_serialization_error()


def make_fit2d_child(
    manager: ImageToolManager, parent: int | str, exp_decay_model
) -> tuple[str, Fit2DTool]:
    data = manager._node_for_target(parent).current_public_data()
    params = exp_decay_model.make_params(n0=1.0, tau=1.0)
    tool = erlab.interactive.ftool(
        data, model=exp_decay_model, params=params, execute=False
    )
    assert isinstance(tool, Fit2DTool)
    tool.set_script_inputs(
        (ScriptInput(name="data", data_role="displayed"),),
        primary_input="data",
    )
    child_uid = manager.add_childtool(
        tool,
        script_inputs={"data": parent},
        show=False,
    )
    return child_uid, tool


def manager_preview_pixmap(manager: ImageToolManager) -> QtGui.QPixmap:
    return manager.preview_widget._pixmapitem.pixmap()


def metadata_items(
    tree: QtWidgets.QTreeWidget, *, expand: bool = True
) -> list[QtWidgets.QTreeWidgetItem]:
    """Read history in tree order, opening lazy branches through Qt."""
    iterator = QtWidgets.QTreeWidgetItemIterator(tree)
    items = []
    while (item := iterator.value()) is not None:
        items.append(item)
        if expand and item.childIndicatorPolicy() == (
            QtWidgets.QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator
        ):
            item.setExpanded(True)
        iterator += 1
    return items


def metadata_derivation_texts(manager: ImageToolManager) -> list[str]:
    return [item.text(0) for item in metadata_items(manager.metadata_derivation_list)]


def metadata_detail_map(manager: ImageToolManager) -> dict[str, str]:
    details: dict[str, str] = {}
    for key, label in manager._metadata_detail_labels.items():
        details[key] = getattr(label, "full_text", label.text())
    return details


def metadata_detail_labels(manager: ImageToolManager) -> list[str]:
    labels: list[str] = []
    for row in range(manager.metadata_details_layout.rowCount()):
        item = manager.metadata_details_layout.itemAtPosition(row, 0)
        widget = None if item is None else item.widget()
        if isinstance(widget, QtWidgets.QLabel):
            labels.append(widget.text())
    return labels


def select_calculations(manager: ImageToolManager, *indices: int) -> None:
    """Select calculation rows independently of source links and layout."""
    from erlab.interactive.imagetool.manager._widgets import (
        _METADATA_DERIVATION_ROW_ROLE,
    )

    operations = [
        item
        for item in metadata_items(manager.metadata_derivation_list)
        if item.data(0, _METADATA_DERIVATION_ROW_ROLE).operation is not None
    ]
    select_metadata_items(manager, [operations[index] for index in indices])


def select_metadata_rows(
    manager: ImageToolManager, rows: list[int], clear: bool = True
) -> None:
    items = metadata_items(manager.metadata_derivation_list)
    select_metadata_items(manager, [items[row] for row in rows], clear=clear)


def select_metadata_items(
    manager: ImageToolManager,
    items: list[QtWidgets.QTreeWidgetItem],
    clear: bool = True,
) -> None:
    if clear:
        manager.metadata_derivation_list.clearSelection()
    current_item = None
    for item in items:
        item.setSelected(True)
        current_item = item
    if current_item is None:
        return
    if isinstance(manager.metadata_derivation_list, QtWidgets.QTreeWidget):
        manager.metadata_derivation_list.setCurrentItem(
            current_item,
            0,
            QtCore.QItemSelectionModel.SelectionFlag.NoUpdate,
        )
    else:
        manager.metadata_derivation_list.setCurrentItem(current_item)


def set_transform_launch_mode(
    dialog: QtWidgets.QDialog, mode: typing.Literal["replace", "detach", "nest"]
) -> None:
    labels = {
        "replace": "Replace Current",
        "detach": "Open Top-Level Window",
        "nest": "Open Child Window",
    }
    dialog.launch_mode_combo.setCurrentText(labels[mode])  # type: ignore[attr-defined]
    assert dialog.launch_mode == mode  # type: ignore[attr-defined]


def make_drop_event(filename: str) -> QtGui.QDropEvent:
    mime_data = QtCore.QMimeData()
    mime_data.setUrls([QtCore.QUrl.fromLocalFile(filename)])
    return QtGui.QDropEvent(
        QtCore.QPointF(0.0, 0.0),
        QtCore.Qt.DropAction.CopyAction,
        mime_data,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )


def bring_manager_to_top(bot, manager):
    with bot.waitExposed(manager):
        manager.hide_all()  # Prevent windows from obstructing the manager
        manager.activateWindow()
        manager.raise_()


def action_map_by_object_name(menu: QtWidgets.QMenu) -> dict[str, QtWidgets.QAction]:
    return {
        action.objectName(): action
        for action in menu.actions()
        if not action.isSeparator() and action.objectName()
    }


def trigger_menu_action(menu: QtWidgets.QMenu, action: QtGui.QAction) -> None:
    assert action in menu.actions()
    action.trigger()


def menu_map_by_object_name(
    menu_bar: QtWidgets.QMenuBar,
) -> dict[str, QtWidgets.QMenu]:
    menus: dict[str, QtWidgets.QMenu] = {}
    for action in menu_bar.actions():
        menu = action.menu()
        if menu is not None and menu.objectName():
            menus[menu.objectName()] = menu
    return menus


def _exec_generated_code(
    code: str, namespace: dict[str, typing.Any]
) -> dict[str, typing.Any]:
    namespace = {
        "np": np,
        "xr": xr,
        "erlab": erlab,
        "era": erlab.analysis,
        **namespace,
    }
    exec(code, namespace, namespace)  # noqa: S102
    return namespace


def _assert_modelfit_code_replays_source(
    code: str, source_name: str, source: xr.DataArray
) -> None:
    namespace = _exec_generated_code(code, {source_name: source.copy(deep=True)})
    result = namespace["result"]
    assert isinstance(result, xr.Dataset)
    assert "derived" not in namespace

    expected = source
    if expected.dtype not in (np.float32, np.float64):
        expected = expected.astype(np.float64)
    xr.testing.assert_identical(
        result["modelfit_data"].rename(expected.name),
        expected,
    )


def assert_fit_result_dataset_equivalent(
    actual: xr.Dataset, expected: xr.Dataset
) -> None:
    xr.testing.assert_identical(
        actual.drop_vars("modelfit_results"),
        expected.drop_vars("modelfit_results"),
    )
    actual_result = actual.modelfit_results.compute().item()
    expected_result = expected.modelfit_results.compute().item()
    assert type(actual_result.model) is type(expected_result.model)
    assert list(actual_result.params.keys()) == list(expected_result.params.keys())
    for name, expected_param in expected_result.params.items():
        actual_param = actual_result.params[name]
        assert actual_param.value == pytest.approx(expected_param.value)
        if expected_param.stderr is None:
            assert actual_param.stderr is None
        else:
            assert actual_param.stderr == pytest.approx(expected_param.stderr)
        assert actual_param.expr == expected_param.expr
        assert actual_param.vary == expected_param.vary


def assert_fit_result_list_equivalent(
    actual: list[xr.Dataset | None], expected: list[xr.Dataset | None]
) -> None:
    assert len(actual) == len(expected)
    for actual_ds, expected_ds in zip(actual, expected, strict=True):
        if expected_ds is None:
            assert actual_ds is None
            continue
        assert actual_ds is not None
        assert_fit_result_dataset_equivalent(actual_ds, expected_ds)


def copy_full_code_for_uid(
    monkeypatch,
    manager: ImageToolManager,
    uid: str,
) -> str:
    copied: list[str] = []
    unexpected_prompts: list[str] = []
    monkeypatch.setattr(
        erlab.interactive.utils,
        "copy_to_clipboard",
        lambda text: copied.append(text) or text,
    )
    monkeypatch.setattr(
        manager,
        "_prompt_replay_input_name",
        lambda node: unexpected_prompts.append(node.uid) or None,
    )
    manager.tree_view.clearSelection()
    select_child_tool(manager, uid)
    manager._update_info(uid=uid)
    menu = manager._build_metadata_derivation_menu()
    assert menu is not None
    trigger_menu_action(menu, manager._metadata_copy_full_action)
    assert not unexpected_prompts, (
        "Copy Full Code unexpectedly requested a source variable for "
        f"node {unexpected_prompts[0]!r}"
    )
    assert copied, f"Copy Full Code did not produce code for {uid!r}"
    return copied[-1]
