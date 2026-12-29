import json
import pathlib
import sys
import types
import typing
import warnings
from collections.abc import Callable, Mapping

import numpy as np
import pytest
import xarray as xr
from IPython.core.interactiveshell import InteractiveShell
from IPython.external.pickleshare import PickleShareDB
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive.imagetool.manager._console as manager_console
import erlab.interactive.imagetool.manager._details_panel as manager_details_panel
import erlab.interactive.imagetool.manager._lineage as manager_lineage
import erlab.interactive.imagetool.manager._mainwindow as manager_mainwindow
import erlab.interactive.imagetool.manager._widgets as manager_widgets
import erlab.interactive.utils
from erlab._provenance import Application, _kspace_conversion
from erlab._provenance._model import (
    DerivationEntry,
    FileDataSelection,
    FileLoadSource,
    FileReplayCall,
    ScriptInput,
    _ProvenanceDisplayRow,
    compose_display_provenance,
    compose_full_provenance,
    file_load,
    full_data,
    operation_group_range,
    script,
    selection,
    to_replay_provenance_spec,
)
from erlab._provenance._operations import (
    ArithmeticOperation,
    ConcatOperation,
    GaussianFilterOperation,
    NormalizeOperation,
    QSelAggregationOperation,
    ScriptCodeOperation,
    SelOperation,
    SqueezeOperation,
    TransposeOperation,
)
from erlab._provenance._trust import provenance_code_trust_entries
from erlab.interactive import _persistence_constants
from erlab.interactive._code_trust import issue_execution_capability, new_document_trust
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool._provenance import _execution
from erlab.interactive.imagetool.manager import fetch
from erlab.interactive.imagetool.manager._console import ToolNamespace
from erlab.interactive.imagetool.manager._details_panel import _DetailsPanelController
from erlab.interactive.imagetool.manager._dialogs import _ConcatDialog, _StoreDialog
from erlab.interactive.imagetool.manager._operation_graph import _ManagedOperations
from erlab.interactive.imagetool.manager._tool_graph import _ManagerToolGraph
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    click_tree_view_pos,
    console_helper,
    copy_full_code_for_uid,
    dependency_status_badge,
    metadata_detail_labels,
    metadata_detail_map,
    open_netcdf_scans,
    select_child_tool,
    select_tools,
    show_legacy_script_result,
)


def _authorize_execution(entries: tuple[typing.Any, ...]) -> object:
    _trust, capability = issue_execution_capability(new_document_trust(), entries)
    if capability is None:  # pragma: no cover - local trust always issues one.
        raise RuntimeError("Could not issue test execution capability")
    return capability


if typing.TYPE_CHECKING:
    from erlab.interactive.imagetool.manager._modelview import (
        _ImageToolWrapperItemDelegate,
        _ImageToolWrapperItemModel,
    )


def _record_reload_unavailable_dialog(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    reasons: list[str] = []
    monkeypatch.setattr(
        erlab.interactive.utils,
        "_show_reload_unavailable_dialog",
        lambda _parent, reason: reasons.append(reason),
    )
    return reasons


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("extension-disabled", "disabled"),
        ("extension-approval-required", "not approved"),
        ("extension-missing-source", "not registered"),
        ("extension-missing-capability", "does not provide loader"),
        ("extension-hash-mismatch", "does not match the recorded source hash"),
        ("extension-unsupported-api", "unsupported extension API"),
        ("extension-validation-failed", "could not be validated"),
    ],
)
def test_manager_file_source_extension_status_reason(
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    expected: str,
) -> None:
    spec = file_load(
        start_label="Load source",
        seed_code=None,
        file_load_source=FileLoadSource(
            path="source.dat",
            loader_label="Extension Loader",
            loader_text="lab_loader.py: Loader",
            kwargs_text="(none)",
            replay_call=FileReplayCall(
                kind="extension_loader",
                target="lab_loader.py",
                source_hash="a" * 64,
                capability_id="load_data",
                selected_index=0,
            ),
        ),
    )
    controller = manager_lineage._LineageController(
        typing.cast(
            "typing.Any",
            types.SimpleNamespace(
                _extensions=types.SimpleNamespace(
                    capability_status=lambda *_args: "ready"
                )
            ),
        )
    )
    monkeypatch.setattr(
        manager_lineage, "file_load_source_status", lambda *_a, **_k: status
    )

    reason = controller._file_load_source_unavailable_reason(spec, "Input")

    assert reason is not None
    assert expected in reason


class _ScriptInputTreeTool(erlab.interactive.utils.ToolWindow):
    tool_name = "dtool"

    def __init__(self, data: xr.DataArray, *, tool_name: str = "dtool") -> None:
        super().__init__()
        self.tool_name = tool_name
        self._data = data
        self.set_script_inputs(
            (ScriptInput(name="data", data_role="displayed"),),
            primary_input="data",
        )

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._data = inputs["data"]


def test_manager_console(
    qtbot,
    accept_dialog,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        data = xr.DataArray(
            np.arange(25).reshape((5, 5)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(5)},
        )

        manager.show()
        manager.activateWindow()

        manager._data_ingress.receive_data(
            [data, data], kwargs={"link": True, "link_colors": True}
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        # Open console
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)
        console = manager.console._console_widget
        qtbot.wait_until(
            lambda: "tools[0].replace(edited)" in console._control.toPlainText()
        )
        banner = console._control.toPlainText()

        def _get_last_output_contents():
            return manager.console._console_widget.kernel_manager.kernel.shell.user_ns[
                "_"
            ]

        # Test delayed import
        manager.console._console_widget.execute("era")
        assert _get_last_output_contents() == erlab.analysis

        # Loader state should persist across console cells.
        manager.console._console_widget.execute("erlab.io.set_loader('merlin')")
        manager.console._console_widget.execute("erlab.io.loaders.current_loader.name")
        assert _get_last_output_contents() == "merlin"

        # Test repr
        manager.console._console_widget.execute("tools")
        assert str(_get_last_output_contents()) == "0: \n1: "
        manager.console._console_widget.execute("tools[0]")
        manager.console._console_widget.execute(
            "isinstance(tools[0].data, xr.DataArray)"
        )
        assert _get_last_output_contents() is True
        manager.console._console_widget.execute(
            "lst = [1]\nalias = lst\nlst += [2]",
        )
        shell = manager.console._console_widget.kernel_manager.kernel.shell
        shell.db = PickleShareDB(str(tmp_path / "ipython-store"))
        assert shell.user_ns["lst"] == [1, 2]
        assert shell.user_ns["alias"] is shell.user_ns["lst"]

        # Select all
        select_tools(manager, list(manager._tool_graph.root_wrappers.keys()))
        manager.console._console_widget.execute("tools.selected_data")
        selected_data = _get_last_output_contents()
        expected_data = [
            wrapper.imagetool.slicer_area._data
            for wrapper in manager._tool_graph.root_wrappers.values()
        ]
        assert len(selected_data) == len(expected_data)
        for result, expected in zip(selected_data, expected_data, strict=True):
            xr.testing.assert_identical(result, expected)

        # Test storing with ipython
        accept_dialog(manager.store_action.trigger)

        # Test setting data
        manager.console._console_widget.execute(
            "tools[1].data = xr.DataArray("
            "np.arange(25).reshape((5, 5)) * 2, "
            "dims=['x', 'y'], "
            "coords={'x': np.arange(5), 'y': np.arange(5)}"
            ")",
        )
        xr.testing.assert_identical(manager.get_imagetool(1).slicer_area.data, data * 2)

        manager.console._console_widget.execute("tools[1].data = tools[1] + 1")
        xr.testing.assert_identical(
            manager.get_imagetool(1).slicer_area.data, data * 2 + 1
        )

        manager.console._console_widget.execute("tools[1][0, 0] = -5.0")
        assert float(manager.get_imagetool(1).slicer_area._data.values[0, 0]) == -5.0
        assert float(manager.get_imagetool(1).slicer_area.data.values[0, 0]) == -5.0
        xr.testing.assert_identical(manager.get_imagetool(0).slicer_area.data, data)

        # Run the examples from the startup help in the embedded console.
        for command in (
            "result = tools[0] + 1",
            "result.qshow(replace=1)",
            "tools[0].replace(tools[0] + 1)",
            "edited = tools[0].snapshot()",
            "edited[-1] = 0",
        ):
            assert command in banner
            console.execute(command)
        window = manager.get_imagetool(0)
        assert manager.ntools == 2
        xr.testing.assert_identical(manager.get_imagetool(1).slicer_area.data, data + 1)
        xr.testing.assert_identical(window.slicer_area.data, data + 1)
        assert manager._node_for_target(0).provenance_spec is not None
        console.execute("tools[0].replace(edited)")
        expected = data + 1
        expected[-1] = 0
        xr.testing.assert_identical(window.slicer_area.data, expected)
        assert manager._node_for_target(0).provenance_spec is None

        # Remove all tools
        select_tools(manager, list(manager._tool_graph.root_wrappers.keys()))
        accept_dialog(manager.remove_action.trigger)
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        # Test repr
        manager.console._console_widget.execute("tools")
        assert str(_get_last_output_contents()) == "No tools"

        # Test magic command: itool
        manager.console._console_widget.kernel_manager.kernel.shell.user_ns[
            "example_data"
        ] = xr.DataArray(
            np.arange(25).reshape((5, 5)),
            dims=["alpha", "eV"],
            coords={"alpha": np.arange(5), "eV": np.arange(5)},
        )
        manager.console._console_widget.execute(r"%itool example_data --cmap viridis")
        qtbot.wait_until(lambda: manager.ntools == 1)
        assert manager.get_imagetool(0).array_slicer.point_value(0) == 12.0

        # Destroy console
        manager.console._console_widget.shutdown_kernel()
        InteractiveShell.clear_instance()


def test_store_selected_supports_root_and_nested_child_imagetools(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    accept_dialog,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    root_data = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        name="signal",
    )
    child_data = (root_data + 10.0).rename("signal")

    with manager_context() as manager:
        manager.show()
        root_tool = itool(root_data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)
        root_uid = manager._tool_graph.root_wrappers[0].uid

        intermediate_uid = manager.add_childtool(
            _ScriptInputTreeTool(root_data),
            script_inputs={"data": 0},
            show=False,
        )
        child_tool = itool(child_data, manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool, intermediate_uid, show=False
        )

        manager.tree_view.clearSelection()
        manager._update_actions()
        assert not manager.store_action.isEnabled()
        initialize_calls: list[None] = []
        with monkeypatch.context() as context:
            context.setattr(
                manager,
                "ensure_console_initialized",
                lambda: initialize_calls.append(None),
            )
            manager.store_selected()
        assert initialize_calls == []

        manager.ensure_console_initialized()
        console_widget = manager.console._console_widget
        console_widget.initialize_kernel()
        shell = console_widget.kernel_manager.kernel.shell
        shell.db = PickleShareDB(str(tmp_path / "ipython-store"))

        select_child_tool(manager, child_uid)
        manager._update_actions()
        assert manager.store_action.isEnabled()

        def _prepare_child_store(dialog: _StoreDialog) -> None:
            assert dialog._target_uids == [child_uid]
            assert dialog._var_name_lines[0].text() == "signal"
            dialog._var_name_lines[0].setText("stored_nested_child")

        accept_dialog(
            manager.store_action.trigger,
            pre_call=_prepare_child_store,
        )
        assert "stored_nested_child" not in shell.user_ns
        console_widget.execute("%store -r stored_nested_child", hidden=True)
        xr.testing.assert_identical(shell.user_ns["stored_nested_child"], child_data)

        executed: list[str | None] = []
        with monkeypatch.context() as context:
            context.setattr(
                console_widget,
                "execute",
                lambda source=None, **_kwargs: executed.append(source),
            )
            console_widget.store_data_as("missing", "missing_data")
            console_widget.store_data_as(intermediate_uid, "tool_data")
        assert executed == []

        with pytest.raises(TypeError, match="not an ImageTool"):
            _StoreDialog(manager, [intermediate_uid])

        manager.tree_view.clearSelection()
        select_tools(manager, [0])
        select_child_tool(manager, child_uid)
        manager._update_actions()
        assert manager.store_action.isEnabled()

        stored_names = {
            root_uid: "stored_root",
            child_uid: "stored_nested_child_mixed",
        }

        def _prepare_mixed_store(dialog: _StoreDialog) -> None:
            assert dialog._target_uids == [root_uid, child_uid]
            assert [line.text() for line in dialog._var_name_lines] == [
                "signal",
                "data_0_0_0",
            ]
            ok_button = dialog._button_box.button(
                QtWidgets.QDialogButtonBox.StandardButton.Ok
            )
            assert ok_button is not None
            dialog._var_name_lines[0].setText("duplicate_name")
            dialog._var_name_lines[1].setText("duplicate_name")
            assert not ok_button.isEnabled()
            for uid, line in zip(
                dialog._target_uids, dialog._var_name_lines, strict=True
            ):
                line.setText(stored_names[uid])
            assert ok_button.isEnabled()

        accept_dialog(
            manager.store_action.trigger,
            pre_call=_prepare_mixed_store,
        )
        console_widget.execute(
            "%store -r stored_root stored_nested_child_mixed", hidden=True
        )
        xr.testing.assert_identical(shell.user_ns["stored_root"], root_data)
        xr.testing.assert_identical(
            shell.user_ns["stored_nested_child_mixed"], child_data
        )

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager._update_actions()
        store_calls: list[tuple[str, str]] = []
        monkeypatch.setattr(
            console_widget,
            "store_data_as",
            lambda uid, name: store_calls.append((uid, name)),
        )

        invalid_dialog = _StoreDialog(manager, [0, child_uid])
        qtbot.addWidget(invalid_dialog)
        for line in invalid_dialog._var_name_lines:
            line.setText("duplicate_name")
        invalid_dialog.accept()
        assert store_calls == []

        accept_dialog(
            manager.store_action.trigger,
            pre_call=lambda dialog: dialog._var_name_lines[0].setText(
                "cancelled_store"
            ),
            accept_call=lambda dialog: dialog.reject(),
        )
        assert store_calls == []


def test_manager_console_show_event_defers_kernel_initialization(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.ensure_console_initialized()
        scheduled: list[
            tuple[
                QtCore.QObject,
                int,
                Callable[[], None],
                tuple[QtCore.QObject | None, ...],
            ]
        ] = []
        initialized: list[str] = []

        def fake_single_shot(
            receiver: QtCore.QObject,
            msec: int,
            callback: Callable[[], None],
            *guards: QtCore.QObject | None,
        ) -> None:
            scheduled.append((receiver, msec, callback, guards))

        monkeypatch.setattr(erlab.interactive.utils, "single_shot", fake_single_shot)
        monkeypatch.setattr(
            manager.console._console_widget,
            "initialize_kernel",
            lambda: initialized.append("kernel"),
        )
        monkeypatch.setattr(
            manager.console._console_widget,
            "_update_colors",
            lambda: initialized.append("colors"),
        )

        assert not manager.console.eventFilter(
            manager.console._console_widget,
            QtCore.QEvent(QtCore.QEvent.Type.Show),
        )

        assert initialized == []
        assert len(scheduled) == 1
        receiver, msec, callback, guards = scheduled[0]
        assert receiver is manager.console._console_widget
        assert msec == 0
        assert guards == (manager.console,)

        callback()
        assert initialized == ["kernel", "colors"]


def test_manager_console_queued_show_callback_ignores_shutdown_kernel(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.ensure_console_initialized()
        scheduled: list[
            tuple[
                QtCore.QObject,
                int,
                Callable[[], None],
                tuple[QtCore.QObject | None, ...],
            ]
        ] = []
        initialized: list[str] = []

        def fake_single_shot(
            receiver: QtCore.QObject,
            msec: int,
            callback: Callable[[], None],
            *guards: QtCore.QObject | None,
        ) -> None:
            scheduled.append((receiver, msec, callback, guards))

        monkeypatch.setattr(erlab.interactive.utils, "single_shot", fake_single_shot)
        monkeypatch.setattr(
            manager.console._console_widget,
            "initialize_kernel",
            lambda: initialized.append("kernel"),
        )
        monkeypatch.setattr(
            manager.console._console_widget,
            "_update_colors",
            lambda: initialized.append("colors"),
        )

        assert not manager.console.eventFilter(
            manager.console._console_widget,
            QtCore.QEvent(QtCore.QEvent.Type.Show),
        )
        assert len(scheduled) == 1

        manager.console._console_widget.shutdown_kernel()
        scheduled[0][2]()

        assert initialized == []


def test_console_startup_preserves_calculation_options(manager_context):
    with manager_context() as manager, xr.set_options(keep_attrs=False):
        manager.ensure_console_initialized()
        manager.console._console_widget.initialize_kernel()
        assert xr.get_options()["keep_attrs"] is False


def test_manager_console_shutdown_blocks_late_kernel_start(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.ensure_console_initialized()
        console_widget = manager.console._console_widget

        console_widget.shutdown_kernel()
        console_widget.initialize_kernel()
        console_widget.execute("late_value = 1")

        assert console_widget.kernel_manager.kernel is None


@pytest.mark.parametrize("has_history_thread", [True, False])
def test_manager_console_shutdown_stops_ipython_history_thread(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    has_history_thread: bool,
) -> None:
    with manager_context() as manager:
        manager.ensure_console_initialized()
        console_widget = manager.console._console_widget
        console_widget.initialize_kernel()
        shell = console_widget.kernel_manager.kernel.shell
        history_thread = shell.history_manager.save_thread
        assert history_thread.is_alive()
        if not has_history_thread:
            history_thread.stop()
            shell.history_manager.save_thread = None

        console_widget.shutdown_kernel()

        assert not history_thread.is_alive()
        assert console_widget.kernel_manager.kernel is None
        assert not shell.__class__.initialized()


def test_manager_console_event_filter_ignores_invalid_events(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.ensure_console_initialized()
        scheduled: list[object] = []
        monkeypatch.setattr(
            erlab.interactive.utils,
            "single_shot",
            lambda *args: scheduled.append(args),
        )

        assert not manager.console.eventFilter(manager.console._console_widget, None)

        other = QtWidgets.QWidget()
        qtbot.addWidget(other)
        assert not manager.console.eventFilter(
            other,
            QtCore.QEvent(QtCore.QEvent.Type.Show),
        )

        assert not manager.console.eventFilter(
            manager.console._console_widget,
            QtCore.QEvent(QtCore.QEvent.Type.Hide),
        )
        assert scheduled == []

        initialized: list[str] = []
        monkeypatch.setattr(
            manager.console._console_widget,
            "initialize_kernel",
            lambda: initialized.append("kernel"),
        )
        monkeypatch.setattr(
            manager.console._console_widget,
            "_update_colors",
            lambda: initialized.append("colors"),
        )
        monkeypatch.setattr(
            erlab.interactive.utils, "qt_is_valid", lambda *_objs: False
        )
        manager.console._initialize_visible_console()
        assert initialized == []

        invalid_event = QtCore.QEvent(QtCore.QEvent.Type.Show)
        original_qt_is_valid = erlab.interactive.utils.qt_is_valid

        def fake_qt_is_valid(*objects: object) -> bool:
            if any(obj is invalid_event for obj in objects):
                return False
            return original_qt_is_valid(*objects)

        monkeypatch.setattr(erlab.interactive.utils, "qt_is_valid", fake_qt_is_valid)
        assert not manager.console.eventFilter(
            manager.console._console_widget,
            invalid_event,
        )

        class DeletedEvent:
            def type(self) -> QtCore.QEvent.Type:
                raise RuntimeError("wrapped C/C++ object has been deleted")

        monkeypatch.setattr(erlab.interactive.utils, "qt_is_valid", lambda *_objs: True)
        assert not manager.console.eventFilter(
            manager.console._console_widget,
            typing.cast("QtCore.QEvent", DeletedEvent()),
        )
        assert scheduled == []


def test_manager_console_handles_use_filtered_display_data(
    monkeypatch,
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    operation = NormalizeOperation(
        dims=("x",),
        mode="min",
    )
    expected = operation.apply(data)

    with manager_context() as manager:
        manager.show()
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = manager.get_imagetool(0)
        tool.slicer_area.apply_filter_operation(operation, emit_edited=True)

        tools = manager_console.ToolsNamespace(manager)
        handle = tools[0]
        assert handle is not None
        snapshot = handle.snapshot()
        xr.testing.assert_identical(snapshot, expected)
        snapshot[0, 0] = -100.0
        xr.testing.assert_identical(handle.data, expected)
        derived = handle + 1.0
        edited = derived.snapshot()
        edited[0, 0] = -100.0
        xr.testing.assert_identical(derived.data, expected + 1.0)
        tools.itool(derived)
        graph = manager._operations.graph
        assert _console_application(manager, 1).inputs == (
            ("data", graph.current_revision(handle.uid)),
        )
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1), expected + 1.0
        )


def test_manager_console_kspace_set_normal_returns_derived_provenance(
    manager_context, monkeypatch
) -> None:
    data = xr.DataArray(
        np.arange(27.0).reshape(3, 3, 3),
        dims=("alpha", "beta", "eV"),
        coords={
            "alpha": [-1.0, 0.0, 1.0],
            "beta": [-1.0, 0.0, 1.0],
            "eV": [-0.2, 0.0, 0.2],
            "xi": 0.0,
            "hv": 21.2,
        },
        attrs={
            "configuration": int(erlab.constants.AxesConfiguration.Type1),
            "sample_workfunction": 4.5,
        },
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        tools = manager_console.ToolsNamespace(manager)
        original_offsets = dict(data.kspace.offsets.items())
        derived = tools[0].kspace.set_normal(1.5, -0.5, delta=2.0)
        assert derived.data.kspace.offsets["delta"] == pytest.approx(2.0)
        assert dict(tools[0].data.kspace.offsets.items()) == original_offsets
        assert derived._calculation.operation.group is None
        tools.itool(derived)
        replay = _replay_console_result(monkeypatch, manager, 1)
        assert dict(replay.kspace.offsets.items()) == dict(
            derived.data.kspace.offsets.items()
        )

        converted = derived.kspace.convert()
        tools.itool(converted)
        grouped = manager._node_for_target(2).provenance_spec.operations
        assert [step.op for step in grouped] == ["kspace_set_normal", "kspace_convert"]
        assert operation_group_range(
            grouped, 0, kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND
        ) == (0, 2)
        assert derived._calculation.operation.group is None
        assert tools[1].kspace.convert()._calculation.operation.group is None
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 2), converted.data
        )


def test_macos_matplotlib_cursor_patch_applies_once(monkeypatch) -> None:
    class _Canvas:
        def set_cursor(self, cursor):
            raise AssertionError("original cursor setter should be patched")

    original_set_cursor = _Canvas.set_cursor
    backend_qt = types.SimpleNamespace(FigureCanvasQT=_Canvas)

    monkeypatch.setattr(sys, "platform", "darwin")

    def _import_module(name: str):
        if name == "matplotlib.backends.backend_qt":
            return backend_qt
        raise AssertionError(f"Unexpected import: {name}")

    monkeypatch.setattr(
        erlab.interactive.utils.importlib, "import_module", _import_module
    )

    manager_console._patch_macos_matplotlib_qt_cursor()
    patched_set_cursor = _Canvas.set_cursor

    assert (
        getattr(_Canvas, erlab.interactive.utils._MPL_QT_CURSOR_PATCH_ATTR)
        is original_set_cursor
    )
    assert patched_set_cursor is not original_set_cursor
    assert _Canvas().set_cursor(object()) is None

    manager_console._patch_macos_matplotlib_qt_cursor()

    assert _Canvas.set_cursor is patched_set_cursor
    assert (
        getattr(_Canvas, erlab.interactive.utils._MPL_QT_CURSOR_PATCH_ATTR)
        is original_set_cursor
    )


def test_macos_matplotlib_cursor_patch_skips_non_macos(
    monkeypatch,
) -> None:
    class _Canvas:
        def set_cursor(self, cursor):
            return cursor

    original_set_cursor = _Canvas.set_cursor

    monkeypatch.setattr(sys, "platform", "linux")

    def _import_module(name: str):
        raise AssertionError(f"Unexpected import: {name}")

    monkeypatch.setattr(
        erlab.interactive.utils.importlib, "import_module", _import_module
    )

    manager_console._patch_macos_matplotlib_qt_cursor()

    assert not hasattr(_Canvas, erlab.interactive.utils._MPL_QT_CURSOR_PATCH_ATTR)
    assert _Canvas.set_cursor is original_set_cursor


def test_resolve_console_namespace_patches_before_lazy_import(monkeypatch) -> None:
    events: list[str] = []
    literal = object()

    def _patch_cursor() -> None:
        events.append("patch")

    def _import_module(name: str):
        events.append(name)
        return f"module:{name}"

    monkeypatch.setattr(
        manager_console, "_patch_macos_matplotlib_qt_cursor", _patch_cursor
    )
    monkeypatch.setattr(manager_console.importlib, "import_module", _import_module)

    resolved = manager_console._resolve_console_namespace(
        {
            "literal": literal,
            "plt": "matplotlib.pyplot",
            "era": "erlab.analysis",
        }
    )

    assert events == ["patch", "matplotlib.pyplot", "erlab.analysis"]
    assert resolved == {
        "literal": literal,
        "plt": "module:matplotlib.pyplot",
        "era": "module:erlab.analysis",
    }


def test_console_captures_displayed_input_only_once(console_source, monkeypatch):
    manager, tools, scan = console_source
    handle = tools[0]
    captures = []
    graph = manager._operations.graph
    original = graph.capture

    def capture(uid, *, presentation):
        captures.append(uid)
        return original(uid, presentation=presentation)

    monkeypatch.setattr(graph, "capture", capture)
    result = tools.apply(
        erlab.analysis.transform.rotate,
        handle,
        0,
        axes=scan.dims,
        center=(0, 0),
        reshape=False,
    )
    assert captures == [handle.uid]
    tools.itool(result)
    assert captures == [handle.uid]


def test_tool_namespace_get_data_item(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        manager.activateWindow()

        itool([test_data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        namespace = ToolNamespace(manager._tool_graph.root_wrappers[0])
        xr.testing.assert_identical(namespace[:, 0].data, test_data[:, 0])


def test_tool_namespace_set_data_replaces_source(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        manager.activateWindow()

        itool([test_data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 1,
            timeout=5000,
        )

        namespace = ToolNamespace(manager._tool_graph.root_wrappers[0])
        child = next(iter(manager._tool_graph.root_wrappers[0]._childtools.values()))
        updated = (test_data * 2).rename(test_data.name)

        namespace.data = updated

        xr.testing.assert_identical(parent_tool.slicer_area.data, updated)
        qtbot.wait_until(lambda: child.source_state == "stale", timeout=5000)


@pytest.mark.parametrize("use_setter", [False, True])
def test_console_snapshot_starts_new_history_on_replace(
    manager_context, use_setter, monkeypatch
) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [0, 1], "y": [0, 1, 2], "angle": ("x", [2.0, 3.0])},
        attrs={"sample": {"id": 1}},
    )
    data.x.attrs["scale"] = {"factor": 1.0}
    with manager_context() as manager:
        window = itool(data, manager=False, execute=False)
        index = manager.add_imagetool(window, show=False)
        tools = manager_console.ToolsNamespace(manager)
        handle = tools[index]
        assert handle is not None
        node = manager._node_for_target(index)
        token = node.snapshot_token
        edited = handle.snapshot()
        edited.values[0, 0] = -5.0
        edited.angle.values[0] = 7.0
        edited.attrs["sample"]["id"] = 2
        edited.x.attrs["scale"]["factor"] = 2.0
        xr.testing.assert_identical(handle.data, data)
        assert node.snapshot_token == token

        handle.replace(handle + 1.0)
        assert node.provenance_spec is not None
        xr.testing.assert_identical(handle.data, data + 1.0)
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, index), handle.data
        )
        expected = edited.copy(deep=True)
        if use_setter:
            handle.data = edited
        else:
            handle.replace(edited)
        edited.values[:] = 100.0
        edited.angle.values[:] = 0.0
        edited.attrs["sample"]["id"] = 3
        assert manager.get_imagetool(index) is window
        assert node.provenance_spec is None
        xr.testing.assert_identical(handle.data, expected)
        key = node.revision_id_for_role("source")
        graph = manager._operations.graph
        assert graph.current_revision(node.uid) == key
        assert graph.revision(key).producer is None
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(key), expected
        )


def test_console_plain_array_is_published_with_its_history(
    manager_context, monkeypatch
):
    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"), name="scan")
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = manager_console.ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        tools.itool(tools[1] + 1, manager=True, execute=False)
        node = manager._node_for_target(1)
        node.slicer_area.swap_axes(0, 1)
        graph = manager._operations.graph
        manager._operations.update(tools[2].uid)
        old = tools[1].data
        before = graph.workspace_version, graph.revision_ids, node.snapshot_token
        seen = []
        node.slicer_area.sigDataChanged.connect(
            lambda: seen.append(
                (graph.current_revision(node.uid), graph.is_stale(tools[2].uid))
            )
        )
        replacement = (scan + 3).rename("independent")

        def reject(*args, **kwargs):
            raise RuntimeError("Window rejected the replacement")

        with monkeypatch.context() as patch:
            patch.setattr(node, "set_displayed_provenance", reject)
            with pytest.raises(RuntimeError, match="Window rejected"):
                tools[1].data = replacement
        assert not seen
        assert before == (
            graph.workspace_version,
            graph.revision_ids,
            node.snapshot_token,
        )
        assert graph.followed_entries(node.uid) == {tools[0].uid}
        xr.testing.assert_identical(tools[1].data, old)
        assert not graph.is_stale(tools[2].uid)

        tools[1].replace(replacement)
        key = graph.current_revision(node.uid)
        assert seen == [(key, True)]
        assert not graph.followed_entries(node.uid)
        assert graph.revision(key).producer is None
        xr.testing.assert_identical(graph.data(key), replacement)
        xr.testing.assert_identical(tools[1].data, replacement)


def test_console_replacement_keeps_the_child_selection(manager_context):
    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        uid = manager.add_imagetool_child(
            itool(scan.T, manager=False, execute=False),
            0,
            show=False,
            source_spec=full_data(TransposeOperation(dims=("y", "x"))),
            source_auto_update=True,
        )
        tools = manager_console.ToolsNamespace(manager)
        child = tools[0].children[0]
        child.replace(child * 2)
        xr.testing.assert_identical(child.data, scan.T * 2)
        graph = manager._operations.graph
        assert graph.followed_entries(uid) == {tools[0].uid}
        assert graph.auto_enabled(uid)
        tools[0].replace(scan + 10)
        manager._flush_idle_work(force=True)
        xr.testing.assert_identical(child.data, (scan + 10).T * 2)


def test_independent_replacement_discards_stale_inputs(manager_context) -> None:
    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = manager_console.ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        graph = manager._operations.graph
        tools[0].replace(scan + 10)
        assert graph.is_stale(tools[1].uid)

        tools[1].replace(scan + 1)
        assert not graph.followed_entries(tools[1].uid)
        assert not graph.is_stale(tools[1].uid)
        tools.itool(tools[1] + 2, manager=True, execute=False)
        assert not graph.is_stale(tools[2].uid)
        xr.testing.assert_identical(tools[2].data, scan + 3)


def test_console_replace_records_new_input_before_refresh(
    manager_context, monkeypatch, tmp_path
) -> None:
    scan = xr.DataArray(
        np.arange(24, dtype=np.int16).reshape(4, 6), dims=("x", "y"), name="scan"
    )
    with manager_context() as manager:
        assert manager._data_ingress.receive_data([scan.isel(y=0)], {}, show=False) == [
            True
        ]
        tools = manager_console.ToolsNamespace(manager)
        tools[0].replace(scan)
        tools.itool(tools[0] + 1, manager=True, execute=False)
        expected = scan.astype(np.float64) + 1
        assert manager._operations.update(tools[1].uid)
        xr.testing.assert_identical(tools[1].data, expected)
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1), expected
        )
        path = tmp_path / "result.h5"
        tools[1].data.to_netcdf(path, engine="h5netcdf")
        xr.testing.assert_identical(
            xr.load_dataarray(path, engine="h5netcdf"), expected
        )


def test_console_replace_rejects_scalar_without_editing_window(manager_context) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:
        window = itool(data, manager=False, execute=False)
        index = manager.add_imagetool(window, show=False)
        node = manager._node_for_target(index)
        handle = ToolNamespace(node)
        edits = []
        window.slicer_area.sigDataEdited.connect(
            lambda: edits.append(node.snapshot_token)
        )
        handle.replace(handle + 1.0)
        token = node.snapshot_token
        spec = node.provenance_spec
        with pytest.raises(TypeError, match="DataArray"):
            handle.replace(1.0)
        with pytest.raises(ValueError, match="No valid data for ImageTool"):
            handle.replace(handle.mean())
        assert node.snapshot_token == token
        assert node.provenance_spec == spec
        assert edits == [token]
        xr.testing.assert_identical(handle.data, data + 1.0)


def test_console_replace_captures_delayed_input(manager_context) -> None:
    import dask.array as da
    from dask import delayed
    from dask.callbacks import Callback

    values = np.arange(6.0).reshape(2, 3)
    reads = 0

    @delayed
    def read():
        nonlocal reads
        reads += 1
        return values

    source = xr.DataArray(values.copy(), dims=("x", "y"))
    lazy = source.copy(data=da.from_delayed(read(), values.shape, values.dtype))
    with manager_context() as manager:
        window = itool(source, manager=False, execute=False)
        index = manager.add_imagetool(window, show=False)
        handle = ToolNamespace(manager._node_for_target(index))
        handle.replace(lazy)
        values[:] = -1.0
        with Callback(pretask=lambda *_: pytest.fail("Snapshot computed a chunk")):
            snapshot = handle.snapshot()
        assert snapshot.chunks == lazy.chunks
        xr.testing.assert_identical(snapshot.compute(), source)
        snapshot[0, 0] = 100.0
        xr.testing.assert_identical(handle.data.compute(), source)
        assert reads == 1


def test_tool_namespace_set_data_item_marks_child_tools_stale(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        manager.activateWindow()

        itool([test_data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 1,
            timeout=5000,
        )

        namespace = ToolNamespace(manager._tool_graph.root_wrappers[0])
        child = next(iter(manager._tool_graph.root_wrappers[0]._childtools.values()))

        namespace[(0, 0)] = -5.0

        assert float(parent_tool.slicer_area._data.values[0, 0]) == -5.0
        qtbot.wait_until(lambda: child.source_state == "stale", timeout=5000)


def test_tool_namespace_set_filtered_data_item_uses_displayed_data(
    monkeypatch,
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = test_data.astype(float)
    operation = GaussianFilterOperation(sigma={data.dims[0]: 1.0})
    filtered = operation.apply(data)

    with manager_context() as manager:
        manager.show()
        manager.activateWindow()

        itool([data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.apply_filter_operation(operation)
        namespace = ToolNamespace(manager._tool_graph.root_wrappers[0])
        expected = filtered.copy(deep=True)
        expected[(0, 0)] = -5.0

        namespace[(0, 0)] = -5.0

        assert parent_tool.slicer_area._accepted_filter_provenance_operation is None
        xr.testing.assert_identical(parent_tool.slicer_area.data, expected)
        provenance_spec = manager._tool_graph.root_wrappers[0].displayed_provenance_spec
        assert provenance_spec is not None
        assert _console_application(manager, 0).operation.op == "set_item"
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 0), expected
        )


def test_tool_namespace_set_unfiltered_data_item_avoids_display_copy(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = test_data.astype(float)

    with manager_context() as manager:
        manager.show()
        manager.activateWindow()

        itool([data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        source_data = parent_tool.slicer_area._data
        namespace = ToolNamespace(manager._tool_graph.root_wrappers[0])
        copy_calls = []
        original_copy = xr.DataArray.copy

        def _record_copy(self, *args, **kwargs):
            deep = kwargs.get("deep", args[0] if args else True)
            if self is source_data and deep is True:
                copy_calls.append(self)
            return original_copy(self, *args, **kwargs)

        monkeypatch.setattr(xr.DataArray, "copy", _record_copy)
        namespace[(0, 0)] = -5.0

        assert copy_calls == []
        assert float(parent_tool.slicer_area._data.values[0, 0]) == -5.0
        assert parent_tool.slicer_area._accepted_filter_provenance_operation is None


def test_tool_namespace_set_filtered_data_item_updates_child_provenance(
    monkeypatch,
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"x": 1.0})
    filtered = operation.apply(data)
    expected = filtered.copy(deep=True)
    expected[(0, 0)] = -5.0

    with manager_context() as manager:
        manager.show()
        manager.activateWindow()

        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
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
        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.apply_filter_operation(operation, emit_edited=True)
        qtbot.wait_until(lambda: fetch(child_uid).identical(filtered), timeout=5000)

        namespace = ToolNamespace(manager._tool_graph.root_wrappers[0])
        namespace[(0, 0)] = -5.0

        qtbot.wait_until(
            lambda: (
                child_node.source_state == "fresh"
                and fetch(child_uid).identical(expected)
            ),
            timeout=5000,
        )
        child_spec = child_node.displayed_provenance_spec
        assert child_spec is not None
        # The legacy child requests the original source by name. Both
        # exports must include the filter and the assignment exactly once.
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 0), expected
        )
        copied = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        monkeypatch.setattr(manager, "_prompt_replay_input_name", lambda _: "scan")
        manager._set_metadata_node(child_node)
        manager._metadata_copy_full_action.trigger()
        replay = _exec_generated_code(copied.pop(), {"scan": data})
        xr.testing.assert_identical(
            replay[child_spec.active_name or "derived"], expected
        )


def test_tool_namespace_set_data_item_failure_keeps_child_tools_fresh(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        manager.activateWindow()

        itool([test_data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 1,
            timeout=5000,
        )

        namespace = ToolNamespace(manager._tool_graph.root_wrappers[0])
        child = next(iter(manager._tool_graph.root_wrappers[0]._childtools.values()))

        with pytest.raises(IndexError, match="too many indices"):
            namespace[(0, 0, 0)] = -5.0

        assert child.source_state == "fresh"
        assert float(parent_tool.slicer_area._data.values[0, 0]) == 0.0
        assert manager._tool_graph.root_wrappers[0].provenance_spec is None


@pytest.fixture
def console_source(manager_context, test_data):
    scan = test_data.astype(float).isel(alpha=slice(4)) % 7 + 1
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        yield manager, manager_console.ToolsNamespace(manager), scan


def _console_application(manager, index) -> Application:
    graph = manager._operations.graph
    key = graph.current_revision(manager._node_for_target(index).uid)
    producer = graph.revision(key).producer
    assert isinstance(producer, Application)
    return producer


def _replay_console_result(monkeypatch, manager, index, **inputs):
    uid = manager._node_for_target(index).uid

    def checkpoint(key, _reserved):
        name = f"scan_{len(inputs)}"
        inputs[name] = manager._operations.graph.data(key)
        return name

    monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint)
    code = copy_full_code_for_uid(monkeypatch, manager, uid)
    return _exec_generated_code(code, inputs)[manager._operations.output_name(uid)]


def test_standalone_console_preserves_alignment(manager_context, qtbot, monkeypatch):
    left = xr.DataArray(
        np.arange(6.0).reshape(2, 3), coords={"y": [0, 1], "x": [0, 1, 2]}
    )
    right = (left + 10).assign_coords(x=[1, 2, 3])
    with manager_context() as manager:
        tools = manager_console.ToolsNamespace(manager)
        for scan in (left, right):
            manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        with xr.set_options(arithmetic_join="outer"):
            expected = left + right
            result = tools[0] + tools[1]
        with xr.set_options(arithmetic_join="inner"):
            tools.itool(result, manager=True, execute=False)
            xr.testing.assert_identical(tools[2].data, expected)
            expected = left + right
            xr.testing.assert_identical(
                _replay_console_result(monkeypatch, manager, 2), expected
            )
            saved = manager.get_imagetool(2).to_dataset()

    restored = erlab.interactive.imagetool.ImageTool.from_dataset(saved)
    qtbot.addWidget(restored)
    spec = restored.provenance_spec
    with xr.set_options(arithmetic_join="inner"):
        inputs = {"data": left, "other": right}
        namespace = _exec_generated_code(spec.display_code(), inputs)
        xr.testing.assert_identical(
            _execution.replay_script_provenance(spec, inputs), expected
        )
    xr.testing.assert_identical(namespace[spec.active_name], expected)


def test_console_copy_uses_saved_scan_after_file_changes(
    manager_context, qtbot, tmp_path, monkeypatch
):

    scan = xr.DataArray(
        np.arange(6.0).reshape(2, 3), coords={"y": [0, 1], "x": [0, 1, 2]}, name="scan"
    )
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        tools = manager_console.ToolsNamespace(manager)
        tools.itool(tools[0] + 1, manager=True, execute=False)
        path.unlink()
        key = _console_application(manager, 1).inputs[0][1]
        replies = iter([False, True])
        copied = []

        def name_scan(parent, title, prompt, **kwargs):
            assert key[:8] not in prompt
            return "original", next(replies)

        monkeypatch.setattr(QtWidgets.QInputDialog, "getText", name_scan)
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        manager._set_metadata_node(manager._node_for_target(1))
        manager._copy_full_derivation_code()
        assert not copied
        manager._copy_full_derivation_code()
        (code,) = copied
        assert str(path) not in code
        original = tools.checkpoint(key)
        xr.testing.assert_identical(original, scan)
        output = manager._operations.output_name(tools[1].uid)
        xr.testing.assert_identical(
            _exec_generated_code(code, {"original": original})[output], scan + 1
        )


def test_standalone_console_shared_operands(manager_context, qtbot):
    scan = xr.DataArray(
        np.arange(6.0).reshape(2, 3), coords={"y": [0, 1], "x": [0, 1, 2]}
    )
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = manager_console.ToolsNamespace(manager)
        result = tools[0]
        for _ in range(9):
            result = result + result
        tools.itool(result, manager=True, execute=False)
        saved = manager.get_imagetool(1).to_dataset()

    attr = _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR
    history = json.loads(saved.attrs[attr])
    assert len(history["calculations"]) == 9
    assert len(history["revisions"]) == 10
    (key,) = history["roots"]
    for _ in range(9):
        left, right = history["revisions"][key]["operands"]
        assert left[0] != right[0]
        assert left[1] == right[1]
        key = left[1]
    assert history["revisions"][key]["calculation"] is None
    restored = erlab.interactive.imagetool.ImageTool.from_dataset(saved)
    qtbot.addWidget(restored)
    spec = restored.provenance_spec
    code = spec.display_code()
    assert code.count(" + ") == 9
    namespace = _exec_generated_code(code, {"data": scan})
    xr.testing.assert_identical(namespace[spec.active_name], scan * 512)
    xr.testing.assert_identical(
        _execution.replay_script_provenance(spec, {"data": scan}), scan * 512
    )
    assert json.loads(restored.to_dataset().attrs[attr]) == history

    transpose = full_data(TransposeOperation(dims=("x", "y")))
    for compose in (compose_full_provenance, compose_display_provenance):
        continued = compose(spec, transpose)
        assert len(continued.model_dump(mode="json")["revisions"]) == 11
        namespace = _exec_generated_code(continued.display_code(), {"data": scan})
        xr.testing.assert_identical(namespace[continued.active_name], (scan * 512).T)
        xr.testing.assert_identical(
            _execution.replay_script_provenance(continued, {"data": scan}),
            (scan * 512).T,
        )


def test_imported_memory_result_keeps_external_inputs_independent(
    console_source, qtbot, monkeypatch, tmp_path
):
    manager, tools, scan = console_source
    tools.itool(tools[0] + tools[0], manager=True, execute=False)
    saved = manager.get_imagetool(1).to_dataset()
    imported = manager.add_imagetool(
        erlab.interactive.imagetool.ImageTool.from_dataset(saved), show=False
    )
    tools.itool(tools[imported] + 1, manager=True, execute=False)
    workspace = manager._workspace_controller
    path = tmp_path / "continued.itws"
    workspace.saving._save_workspace_document(path)
    assert workspace.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    original = graph.current_revision(tools[0].uid)
    result = manager.get_imagetool(3)
    exported = erlab.interactive.imagetool.ImageTool.from_dataset(result.to_dataset())
    qtbot.addWidget(exported)
    spec = exported.provenance_spec
    namespace = _exec_generated_code(spec.display_code(), {"data": scan})
    xr.testing.assert_identical(namespace[spec.active_name], scan * 2 + 1)
    lineage = graph.recorded_lineage(graph.current_revision(tools[3].uid))
    raw, addition, final = lineage
    assert raw.revision_id != original
    assert raw.revision_id not in graph.checkpoint_ids
    assert addition.revision_id in graph.checkpoint_ids
    assert final.revision_id in graph.checkpoint_ids
    assert not graph.followed_entries(tools[imported].uid)
    assert not manager._provenance_revisions.can_resolve(raw.revision_id)
    copied = []

    def supply_scan(parent, title, prompt, **kwargs):
        assert "tools.checkpoint" not in prompt
        return "original", True

    manager._set_metadata_node(manager._node_for_target(3))
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", supply_scan)
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
    manager._copy_full_derivation_code()
    (code,) = copied
    namespace = _exec_generated_code(code, {"original": scan})
    xr.testing.assert_identical(namespace[spec.active_name], scan * 2 + 1)


def test_native_history_is_read_from_the_recorded_revision(
    console_source, tmp_path, monkeypatch
):
    manager, tools, _ = console_source
    tools.itool((tools[0] + 1) * 2, manager=True, execute=False)
    key = manager._operations.graph.current_revision(tools[1].uid)

    def check():
        graph = manager._operations.graph
        node = manager._node_for_target(1)
        store = manager._provenance_revisions
        result = graph.revision(key).producer
        parent = result.inputs[0][1]
        assert node._provenance_spec is None
        for revision in (key, parent):
            assert store.get(revision).provenance_spec is None
        spec = node.provenance_spec
        assert spec.operations == (result.operation,)
        assert spec.replay_inputs[0].revision_id == parent
        assert store.input_history(spec.replay_inputs[0]).operations == (
            graph.revision(parent).producer.operation,
        )
        window = manager.get_imagetool(1)
        assert window._provenance_spec is None
        assert window.provenance_spec == spec
        with monkeypatch.context() as patch:
            patch.setattr(
                store,
                "recorded_spec",
                lambda *_: pytest.fail(
                    "Native rows cannot depend on a script description"
                ),
            )
            node._derivation_display_rows_cache = None
            assert [
                row.application_id
                for row in node.derivation_display_rows
                if row.application_id
            ] == [parent, key]

    check()
    workspace = manager._workspace_controller
    path = tmp_path / "result.itws"
    workspace.saving._save_workspace_document(path)
    assert workspace.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    check()


def test_console_replacements_keep_only_required_arrays(console_source, tmp_path):
    manager, tools, scan = console_source
    uid = tools[0].uid
    workspace = manager._workspace_controller
    path = tmp_path / "replacements.itws"

    def check(count):
        graph = manager._operations.graph
        store = manager._provenance_revisions
        key = graph.current_revision(uid)
        history = graph.recorded_lineage(key)
        assert len(history) == count + 1
        required = {history[0].revision_id, key}
        assert graph.checkpoint_ids == required
        assert {key for key in graph.revision_ids if store.has_data(key)} == required
        _, records, _ = workspace.saving._workspace_manifest()
        assert {r.revision_id for r in records if r.checkpoint is not None} == required
        middle = history[3].revision_id
        xr.testing.assert_identical(store.resolve_data(middle), scan + 3)
        assert not store.has_data(middle)
        xr.testing.assert_identical(tools[0].data, scan + count)

    for _ in range(8):
        tools[0].replace(tools[0] + 1)
    check(8)
    workspace.saving._save_workspace_document(path)
    assert workspace.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    check(8)
    graph = manager._operations.graph
    store = manager._provenance_revisions
    prior = graph.current_revision(uid)
    with store.retain((prior,)):
        tools[0].replace(tools[0] + 1)
        xr.testing.assert_identical(store.resolve_data(prior), scan + 8)
        _, records, _ = workspace.saving._workspace_manifest()
        assert prior not in {r.revision_id for r in records if r.checkpoint is not None}
    check(9)


@pytest.mark.parametrize(
    "callback",
    ["refresh_source_status", "_schedule_selected_details_refresh"],
)
def test_console_publication_survives_notification_failure(
    console_source, monkeypatch, callback
):
    manager, tools, scan = console_source
    tools.itool(tools[0] + 2, manager=True, execute=False)
    graph = manager._operations.graph
    source, child = tools[0].uid, tools[1].uid
    notifications = []

    def fail(*args, **kwargs):
        notifications.append(args)
        raise RuntimeError("lineage observer failed")

    with monkeypatch.context() as patch:
        observer = (
            manager._node_for_target(child)
            if callback == "refresh_source_status"
            else manager
        )
        patch.setattr(observer, callback, fail)
        tools[0].replace(tools[0] + 1)
    assert notifications
    key = graph.current_revision(source)
    assert manager._node_for_target(0).revision_id_for_role("source") == key
    xr.testing.assert_identical(
        manager._provenance_revisions.resolve_data(key), scan + 1
    )
    xr.testing.assert_identical(tools[0].data, scan + 1)
    assert graph.is_stale(child)
    xr.testing.assert_identical(tools[1].data, scan + 2)
    graph.refresh(child)
    xr.testing.assert_identical(tools[1].data, scan + 3)


def test_manager_console_bare_expression_opens_provenance_root(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(9, dtype=float).reshape(3, 3),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(3)},
        name="left",
    )
    data1 = data0 + 1.0
    data1.name = "right"

    with manager_context() as manager:
        manager.show()
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)

        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        manager.console._console_widget.execute(
            "raw_diff = tools[0].data - tools[1].data"
        )
        assert manager.ntools == 2
        shell = manager.console._console_widget.kernel_manager.kernel.shell
        assert isinstance(shell.user_ns["raw_diff"], xr.DataArray)

        manager.console._console_widget.execute("tools[0] - tools[1]")
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data, data0 - data1
        )
        graph = manager._operations.graph
        left, right, derived_uid = (manager._node_for_target(i).uid for i in range(3))
        application = _console_application(manager, 2)
        assert application.operation == ArithmeticOperation(symbol="-")
        assert application.inputs == (
            ("data", graph.current_revision(left)),
            ("other", graph.current_revision(right)),
        )
        assert graph.followed_entries(derived_uid) == {left, right}
        assert manager.dependency_status_for_uid(derived_uid) == "current"

        original_difference = manager.get_imagetool(2).slicer_area.data.copy()
        manager.get_imagetool(0).slicer_area.replace_source_data(data0 + 10.0)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "changed",
            timeout=5000,
        )
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            original_difference,
        )

        manager.remove_imagetool(1)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "missing",
            timeout=5000,
        )
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            original_difference,
        )

        manager.console._console_widget.shutdown_kernel()
        InteractiveShell.clear_instance()


def test_manager_console_child_window_divide_uses_public_nonuniform_dims(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(60.0).reshape(3, 4, 5),
        dims=("sample_temp", "eV", "alpha"),
        coords={
            "sample_temp": [10.0, 20.5, 22.0],
            "eV": np.arange(4.0),
            "alpha": np.arange(5.0),
        },
        name="scan",
    )

    with manager_context() as manager:
        manager.show()
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        parent = manager._tool_graph.root_wrappers[0]
        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_new_window()
        qtbot.wait_until(lambda: len(parent._childtool_indices) == 1, timeout=5000)

        child_uid = parent._childtool_indices[0]
        child_tool = manager.get_imagetool(child_uid)
        tools = manager_console.ToolsNamespace(manager)

        assert tools[0].data.dims == ("sample_temp", "eV", "alpha")
        assert tools[0].children[0].data.dims == ("sample_temp", "eV")
        assert "sample_temp_idx" not in tools[0].data.dims
        assert "sample_temp_idx" not in tools[0].children[0].data.dims
        xr.testing.assert_identical(parent.current_source_data(), data)
        child = manager._child_node(child_uid)
        xr.testing.assert_identical(
            child.current_source_data(), tools[0].children[0].data
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = tools[0] / tools[0].children[0]

        assert isinstance(result, manager_console._DerivedDataNamespace)
        assert not any(
            "Duplicate dimension names" in str(warning.message) for warning in caught
        )
        assert result.data.dims == ("sample_temp", "eV", "alpha")
        xr.testing.assert_identical(
            result.data,
            data / child_tool.slicer_area.displayed_data,
        )


@pytest.mark.parametrize(
    "calculate",
    [
        lambda scan: (-scan).clip(min=-3),
        lambda scan: abs(5 - scan),
        lambda scan: scan[{"alpha": slice(1, 4)}][..., ::2].T.compute(),
        lambda scan: (-scan).isel(alpha=slice(1, None)).clip(min=-3),
        lambda scan: (-scan) ** 2,
        lambda scan: 2.0 ** (-scan),
        lambda scan: (-2) ** (scan + 4),
        lambda scan: scan.sortby("alpha", False).thin(indexers=2),
        lambda scan: scan.sortby(["alpha", "eV"]).thin(indexers={"alpha": 2}),
        lambda scan: scan / (scan + 5),
        lambda scan: scan - (scan - 1),
        lambda scan: (scan**2) ** 3,
        lambda scan: scan ** (scan**2),
    ],
)
def test_manager_console_provenance_preserves_expression_grouping(
    console_source, monkeypatch, calculate
):
    manager, tools, scan = console_source
    expected = calculate(scan)
    result = calculate(tools[0])
    xr.testing.assert_identical(result.data, expected)
    tools.itool(result, manager=True, execute=False)
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 1), expected
    )


def test_manager_console_file_provenance_preserves_unary_grouping(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(-4.0, 5.0).reshape(3, 3),
        dims=("x", "y"),
        coords={"x": [0, 1, 2], "y": [0, 1, 2]},
        name="source",
    )
    path = tmp_path / "source.nc"
    data.to_netcdf(path, engine="h5netcdf")
    expected = (-data).clip(min=0)

    with manager_context() as manager:
        manager._data_ingress.receive_data(
            [xr.load_dataarray(path, engine="h5netcdf")],
            {
                "file_path": path,
                "load_func": (
                    xr.load_dataarray,
                    {"engine": "h5netcdf"},
                    FileDataSelection(kind="dataarray"),
                ),
            },
            show=False,
        )
        manager.show()
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)

        manager.console._console_widget.execute("(-tools[0]).clip(min=0)")
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        xr.testing.assert_identical(manager.get_imagetool(1).slicer_area.data, expected)

        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1), expected
        )

        manager.get_imagetool(1).slicer_area.reload()
        xr.testing.assert_identical(manager.get_imagetool(1).slicer_area.data, expected)

        manager.console._console_widget.shutdown_kernel()
        InteractiveShell.clear_instance()


@pytest.mark.parametrize("indexer", [np.array(1), range(4, 0, -2)])
@pytest.mark.parametrize("method", ["getitem", "isel"])
def test_console_indexers_survive_workspace_refresh(
    manager_context, tmp_path, monkeypatch, indexer, method
):
    scan = xr.DataArray(
        np.arange(120.0).reshape(5, 4, 6),
        coords={"x": np.arange(5.0), "y": np.arange(4.0), "z": np.arange(6.0)},
        name="scan",
    )
    expected = scan.isel(x=indexer)
    with manager_context() as manager:
        assert manager._data_ingress.receive_data([scan], {}, show=False) == [True]
        tools = manager_console.ToolsNamespace(manager)
        result = tools[0][indexer] if method == "getitem" else tools[0].isel(x=indexer)
        tools.itool(result, manager=True, execute=False)
        uid = tools[1].uid
        xr.testing.assert_identical(tools[1].data, expected)
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1), expected
        )
        workspace = manager._workspace_controller
        path = tmp_path / "selection.itws"
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        manager.get_imagetool(uid)
        assert manager._operations.update(uid)
        xr.testing.assert_identical(tools[1].data, expected)
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1), expected
        )


@pytest.mark.parametrize("dimension", ["some dim", "class", "µ", "|some dim|"])
def test_manager_console_preserves_dimension_names(
    manager_context, test_data, dimension, monkeypatch
):
    scan = test_data.astype(float).rename(alpha=dimension)
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = manager_console.ToolsNamespace(manager)
        result = tools[0].isel(**{dimension: slice(1, 4)})
        tools.itool(result, manager=True, execute=False)
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1),
            scan.isel({dimension: slice(1, 4)}),
        )


def test_console_failed_open_keeps_graph_and_windows(console_source):
    manager, tools, _scan = console_source
    result = tools[0] + 1
    graph = manager._operations.graph
    before = graph.entry_ids, graph.workspace_revision_ids, manager.ntools
    with pytest.raises(TypeError, match="invalid_option"):
        tools.itool(result, invalid_option=True)
    assert (graph.entry_ids, graph.workspace_revision_ids, manager.ntools) == before


@pytest.mark.parametrize(
    "entry", ["open", "replace", "watch", "filter", "direct", "prefiltered", "preview"]
)
def test_console_uses_one_delayed_scan_for_display_and_replay(
    manager_context, monkeypatch, request, entry
):
    import dask.array as da
    from dask import delayed

    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    erlab.interactive.options[option] = 0
    source = xr.DataArray(
        np.arange(24.0).reshape(4, 6) + 1,
        coords={"x": [0.0, 1.0, 3.0, 6.0], "y": np.arange(6.0)},
        name="scan",
    )
    frame = source.values.copy()
    reads = 0

    @delayed
    def read():
        nonlocal reads
        reads += 1
        return frame

    lazy = source.copy(
        data=da.from_delayed(read(), source.shape, source.dtype).rechunk((2, 3))
    )
    with manager_context() as manager:
        normalize = NormalizeOperation(dims=("y",), mode="min")
        watch = ("scan", "source") if entry == "watch" else None
        if entry == "prefiltered":
            window = erlab.interactive.imagetool.ImageTool(lazy, _in_manager=True)
            window.slicer_area.apply_filter_operation(normalize, update=False)
            manager.add_imagetool(window, show=False)
        else:
            initial = source if entry == "replace" else lazy
            assert manager._data_ingress.receive_data(
                [initial], {}, watched_var=watch, show=False
            ) == [True]
        if entry == "replace":
            manager._data_replace([lazy], [0])
        assert reads == 0
        node = manager._node_for_target(0)
        tools = manager_console.ToolsNamespace(manager)
        if entry == "filter":
            node.slicer_area._accept_display_filter(normalize)
        elif entry == "direct":
            node.slicer_area.apply_filter_operation(normalize)
        elif entry == "preview":
            area = node.slicer_area
            area.apply_filter_operation(normalize, update=False, preview=True)
            xr.testing.assert_identical((tools[0] * 2).data, source * 2)
            frame[:] = 100.0
            area._accept_display_filter(normalize, reuse_preview=True)
        expected = (
            normalize.apply(source)
            if entry in {"filter", "direct", "prefiltered", "preview"}
            else source
        )
        calculation = tools[0] * 2
        frame[:] = 100.0
        tools.itool(calculation, manager=True, execute=False)

        graph = manager._operations.graph
        captured = graph.data(graph.source_revision(node.uid))
        assert captured.chunks == lazy.chunks
        xr.testing.assert_identical(captured, source)
        xr.testing.assert_identical(tools[0].data, expected)
        xr.testing.assert_identical(tools[1].data, expected * 2)
        inputs = {"scan": source} if watch else {}
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1, **inputs), expected * 2
        )
        assert manager._operations.update(tools[1].uid)
        xr.testing.assert_identical(tools[1].data, expected * 2)
        assert reads == 1


def test_console_delayed_expression_uses_its_own_inputs(console_source, monkeypatch):
    manager, tools, scan = console_source
    node = manager._node_for_target(0)
    source = ToolNamespace(node)
    original = node.display_text, node.snapshot_token
    recorded = (source + 4) * 2
    source.replace(scan + 10)
    recorded.qshow(manager=True)
    target = tools[1]

    def read_operand():
        history = manager._operations.history_spec(manager._node_for_target(1))
        step = manager._provenance_revisions.input_history(history.replay_inputs[0])
        operand = step.replay_inputs[0]
        return operand.label, operand.node_snapshot_token

    assert original[1] != node.snapshot_token
    assert read_operand() == original
    assert manager.dependency_status_for_uid(target.uid) == "changed"
    expected = (scan + 4) * 2
    xr.testing.assert_identical(target.data, expected)
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 1), expected
    )
    assert manager._operations.update(target.uid)
    assert read_operand() == (node.display_text, node.snapshot_token)
    assert manager.dependency_status_for_uid(target.uid) == "current"
    xr.testing.assert_identical(target.data, (scan + 14) * 2)


def test_console_keeps_the_labels_of_two_reads_of_one_window(
    console_source, monkeypatch
):
    manager, tools, scan = console_source
    node = manager._node_for_target(0)
    source = tools[0]
    original_label = node.display_text
    earlier = source + 1
    current = (scan + 10).rename("later")
    source.replace(current)
    (earlier - source).qshow(manager=True)

    result = manager._operations.history_spec(manager._node_for_target(1))
    first, live = result.replay_inputs
    fixed = manager._provenance_revisions.input_history(first).replay_inputs[0]
    assert fixed.label == original_label
    assert fixed.node_uid is fixed.node_snapshot_token is None
    assert fixed.revision_id != live.revision_id
    assert (live.node_uid, live.node_snapshot_token) == (node.uid, node.snapshot_token)
    assert live.label == node.display_text
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 1), (scan + 1) - current
    )


def test_console_item_assignment_ignores_preview(console_source, monkeypatch):
    manager, tools, scan = console_source
    area = manager.get_imagetool(0).slicer_area
    original = scan.copy(deep=True)
    expected = scan.copy(deep=True)
    expected[0, 0] = -5.0

    area.apply_func(lambda data: data + 10, preview=True)
    tools[0][0, 0] = -5.0

    xr.testing.assert_identical(scan, original)
    xr.testing.assert_identical(area.data, expected)
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 0), expected
    )


def test_console_item_assignment_from_live_input(console_source, monkeypatch):
    manager, tools, scan = console_source
    offset = scan + 20
    manager.add_imagetool(itool(offset, manager=False, execute=False), show=False)
    target, source = tools[0], tools[1]
    target[:, 0] = source[:, 0] + 3
    expected = scan.copy(deep=True)
    expected[:, 0] = offset[:, 0] + 3
    xr.testing.assert_identical(target.data, expected)
    graph = manager._operations.graph
    assert graph.followed_entries(target.uid) == {source.uid}
    assert manager.dependency_status_for_uid(target.uid) == "current"
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 0), expected
    )
    source.replace(offset + 1)
    assert manager.dependency_status_for_uid(target.uid) == "changed"
    assert manager._operations.update(target.uid)
    expected[:, 0] = offset[:, 0] + 4
    xr.testing.assert_identical(target.data, expected)


def test_console_captures_high_dimensional_selection(manager_context, monkeypatch):
    from erlab.interactive.imagetool import _highdim

    scan = xr.DataArray(np.arange(16.0).reshape(2, 2, 2, 2), dims=("a", "b", "c", "d"))
    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        tools = manager_console.ToolsNamespace(manager)
        stack = tools.apply(xr.concat, [tools[0], tools[0] + 1], dim="scan")
        dialog = _highdim._HighDimensionalReductionDialog
        monkeypatch.setattr(dialog, "exec", lambda _: False)
        tools.itool(stack)
        tools[0].replace(stack)
        assert manager.ntools == 1
        xr.testing.assert_identical(tools[0].data, scan)

        def choose(self):
            row = self.rows[0]
            row.action_combo.setCurrentIndex(row.action_combo.findData("select"))
            row.scalar_controls.index_spin.setValue(1)
            self.accept()
            return True

        monkeypatch.setattr(dialog, "exec", choose)
        with monkeypatch.context() as capture:
            from erlab._provenance._operations import IselOperation

            calls = []
            select = IselOperation.evaluate

            def tracked_select(operation, data):
                calls.append(operation)
                return select(operation, data)

            capture.setattr(IselOperation, "evaluate", tracked_select)
            tools.itool(stack)
            assert len(calls) == 1
        expected = stack.data.isel(scan=1)
        xr.testing.assert_identical(tools[1].data, expected)
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1), expected
        )


@pytest.mark.parametrize(
    "sample",
    [
        lambda scan, factor: scan.thin(alpha=factor),
        lambda scan, factor: scan.thin(factor),
        lambda scan, factor: scan.coarsen(alpha=factor).mean(),
    ],
    ids=["thin", "thin-all", "coarsen"],
)
def test_console_sampling_requires_integer_factors(console_source, monkeypatch, sample):
    manager, tools, scan = console_source
    for invalid in (2.9, 2.0, "2", True):
        with pytest.raises(TypeError):
            sample(tools[0], invalid)
    assert manager.ntools == 1
    tools.itool(sample(tools[0], np.int64(2)), manager=True, execute=False)
    expected = sample(scan, 2)
    xr.testing.assert_identical(tools[1].data, expected)
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 1), expected
    )


def test_manager_console_methods_read_current_data_and_coarsen_captures_input(
    console_source, monkeypatch
):
    manager, tools, scan = console_source
    select = tools[0].isel
    average = tools[0].qsel.mean
    bins = tools[0].coarsen(alpha=2)
    assert "mean" in dir(bins)

    updated = scan + 10
    tools[0].replace(updated)
    xr.testing.assert_identical(select(eV=1).data, updated.isel(eV=1))
    xr.testing.assert_identical(average("alpha").data, updated.qsel.mean("alpha"))
    result = bins.mean()
    expected = scan.coarsen(alpha=2).mean()
    xr.testing.assert_identical(result.data, expected)
    tools.itool(result, manager=True, execute=False)
    assert manager._operations.graph.is_stale(manager._node_for_target(1).uid)
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 1), expected
    )


def test_manager_console_namespace_protocols_and_proxies(console_source, monkeypatch):
    manager, tools, scan = console_source
    handle = tools[0]
    for result, expected in (
        (-handle, -scan),
        (+handle, +scan),
        (abs(handle - 2.0), abs(scan - 2.0)),
        (handle["alpha"], scan["alpha"]),
        (~(handle > 2), ~(scan > 2)),
        ((handle > 2) & (handle < 4), (scan > 2) & (scan < 4)),
    ):
        assert isinstance(result, manager_console._DerivedDataNamespace)
        xr.testing.assert_identical(result.data, expected)

    result = np.sqrt(handle + 3)
    tools.itool(result, manager=True, execute=False)
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 1), np.sqrt(scan + 3)
    )
    proxy = manager_console._ConsoleModuleProxy(np, "np")
    assert isinstance(proxy.linalg, manager_console._ConsoleModuleProxy)
    assert proxy.float64 is np.float64
    assert proxy.pi == np.pi
    np.testing.assert_allclose(proxy.sin(np.array([0.0, np.pi / 2])), [0.0, 1.0])
    assert proxy == np
    assert proxy == manager_console._ConsoleModuleProxy(np, "alias")
    assert hash(proxy) == hash(np)


def test_manager_console_array_truth_and_scalar_conditions(console_source):
    _, tools, scan = console_source
    assert len(tools[0]) == len(scan)
    with pytest.raises(ValueError, match="ambiguous"):
        bool(tools[0] > 2)
    assert tools[0][0, 0] > 0
    assert not (tools[0][0, 0] < 0)


def test_manager_console_binary_ufunc_preserves_order_and_attrs(
    console_source, monkeypatch
):
    manager, tools, scan = console_source
    left = scan.assign_attrs(sample="left")
    right = (scan + 5).assign_attrs(sample="right")
    tools[0].replace(left)
    manager.add_imagetool(itool(right, manager=False, execute=False), show=False)
    with xr.set_options(keep_attrs=True):
        expected = np.subtract(np.float32(10), np.subtract(right, left))
        result = np.subtract(np.float32(10), np.subtract(tools[1], tools[0]))
    xr.testing.assert_identical(result.data, expected)
    with xr.set_options(keep_attrs=False):
        tools.itool(result, manager=True, execute=False)
        expected = np.subtract(np.float32(10), np.subtract(right, left))
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 2), expected
        )


def test_manager_console_mask_keeps_display_dtype_on_refresh(
    console_source, monkeypatch
):
    manager, tools, scan = console_source
    mask = tools[0] > 3
    assert mask.data.dtype == bool
    tools.itool(mask, manager=True, execute=False)
    assert tools[1].data.dtype == np.float64
    assert _replay_console_result(monkeypatch, manager, 1).dtype == np.float64
    # Adding two booleans would give one at positions where both are true.
    tools.itool(tools[1] + tools[1], manager=True, execute=False)
    expected = (scan > 3).astype(float) * 2
    xr.testing.assert_identical(tools[2].data, expected)
    assert manager._operations.update(tools[2].uid)
    xr.testing.assert_identical(tools[2].data, expected)
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 2), expected
    )


def test_shared_intermediate_mask_stays_boolean(console_source, monkeypatch):
    manager, tools, scan = console_source
    mask = tools[0] > 3
    tools.itool(mask + mask, manager=True, execute=False)
    # Boolean addition differs from adding the two published masks above.
    expected = (scan > 3).astype("float64")
    graph = manager._operations.graph
    for refresh in (False, True):
        if refresh:
            assert manager._operations.update(tools[1].uid)
        key = graph.current_revision(tools[1].uid)
        (_, first), (_, second) = graph.revision(key).producer.inputs
        assert first == second
        assert graph.data(first).dtype == bool
        assert graph.data(key).dtype == np.float64
        xr.testing.assert_identical(tools[1].data, expected)
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1), expected
        )

    # Opening the same intermediate as a window creates an image boundary.
    opened = manager._operations.open_recorded(first)
    assert graph.data(first).dtype == bool
    assert graph.data(graph.current_revision(opened)).dtype == np.float64


def test_manager_console_arithmetic_operators(console_source):
    _, tools, scan = console_source
    for calculate in (
        lambda a: 10 + a,
        lambda a: 10 - a,
        lambda a: 2 * a,
        lambda a: a @ a,
        lambda a: a / 2,
        lambda a: 10 / a,
        lambda a: a // 2,
        lambda a: 10 // a,
        lambda a: a % 2,
        lambda a: 10 % a,
        lambda a: a**2,
        lambda a: 2**a,
        lambda a: a < 3,
        lambda a: a <= 3,
        lambda a: a > 3,
        lambda a: a >= 3,
        lambda a: a == 3,
        lambda a: a != 3,
        lambda a: (a < 3) & True,
        lambda a: True & (a < 3),
        lambda a: (a < 3) | False,
        lambda a: False | (a < 3),
        lambda a: (a < 3) ^ True,
        lambda a: True ^ (a < 3),
    ):
        result = calculate(tools[0])
        assert isinstance(result._calculation.operation, ArithmeticOperation)
        xr.testing.assert_identical(result.data, calculate(scan))


def test_manager_console_unsupported_calls_require_snapshot(console_source):
    manager, tools, scan = console_source
    for calculate in (
        lambda a: np.asarray(a),
        lambda a: a.reduce(np.sum, dim="eV"),
        lambda a: a.pipe(console_helper),
        lambda a: a.shift(alpha=1),
        lambda a: a.roll(alpha=1),
        lambda a: a.coarsen(alpha=2).mean(skipna=True),
        lambda a: a + xr.ones_like(scan),
        lambda a: np.add(a, np.array([1.0])),
        lambda a: a.assign_coords(first=a.alpha, second=a.eV),
    ):
        with pytest.raises(TypeError, match="snapshot"):
            calculate(tools[0])
        np.testing.assert_equal(
            np.asarray(calculate(tools[0].snapshot())), np.asarray(calculate(scan))
        )
    with pytest.raises(TypeError, match="snapshot"):
        np.add.reduce(tools[0])
    with pytest.raises(TypeError, match="snapshot"):
        tools.itool(tools[0] + 1, manager=True, rad2deg=True)
    with pytest.raises(TypeError, match="snapshot"):
        tools.itool([tools[0], tools[0] + 1], manager=True)
    with pytest.raises(TypeError, match="snapshot"):
        tools.apply(xr.concat, [tools[0], scan], dim="source")
    assert manager.ntools == 1
    xr.testing.assert_identical(tools[0].data, scan)


def test_console_invalid_indexing_does_not_change_source(console_source):
    manager, tools, scan = console_source
    source = tools[0]
    mask = source > 0
    graph = manager._operations.graph
    before = graph.current_revision(source.uid)
    with pytest.raises(IndexError):
        _ = source[..., ...]
    with pytest.raises(IndexError):
        _ = source[:, :, :]
    with pytest.raises(TypeError, match="snapshot"):
        _ = source[mask]
    assert graph.current_revision(source.uid) == before
    xr.testing.assert_identical(source.data, scan)


def test_console_apply_replaces_last_window_and_replays_shift(
    console_source, monkeypatch
):
    manager, tools, scan = console_source
    manager.add_imagetool(itool(scan + 1, manager=False, execute=False), show=False)
    target = tools[1].uid
    step = float(scan.eV[1] - scan.eV[0]) / 2
    options = {"along": "eV", "mode": "grid-constant"}
    shift = erlab.analysis.transform.shift
    result = tools.apply(shift, tools[0], step, **options)
    tools.apply(itool, tools.apply(np.negative, result), manager=True, replace=[-1])
    expected = -shift(scan, step, **options)
    assert manager.ntools == 2
    assert tools[1].uid == target
    assert manager._operations.graph.followed_entries(target) == {tools[0].uid}
    xr.testing.assert_identical(tools[1].data, expected)
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 1), expected
    )


@pytest.mark.parametrize("options", [{}, {"join": "inner", "combine_attrs": "drop"}])
def test_manager_console_apply_records_nested_inputs(
    console_source, monkeypatch, options
):
    manager, tools, scan = console_source
    result = tools.apply(xr.concat, [tools[0], tools[0] + 1], dim="source", **options)
    expected = xr.concat([scan, scan + 1], dim="source", **options)
    xr.testing.assert_identical(result.data, expected)
    tools.itool(result, manager=True, execute=False)
    operation = _console_application(manager, 1).operation
    assert isinstance(operation, ConcatOperation)
    assert operation.kwargs == {"dim": "source", **options}
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 1), expected
    )


def test_manager_console_targets_active_manager(manager_context):
    with manager_context() as manager:
        tools = manager_console.ToolsNamespace(manager)
        assert tools._manager_argument_targets_this_manager(None)
        assert tools._manager_argument_targets_this_manager(True)
        assert tools._manager_argument_targets_this_manager(manager.manager_index)
        assert not tools._manager_argument_targets_this_manager(False)
        assert not tools._manager_argument_targets_this_manager(
            manager.manager_index + 1
        )
        assert not tools._manager_argument_targets_this_manager("other")


def test_manager_console_tree_namespace_helper_branches() -> None:
    class FakeNode:
        def __init__(
            self,
            uid: str,
            *,
            parent_uid: str | None = None,
            is_imagetool: bool = False,
            name: str = "",
            kind: str | None = "tool",
        ) -> None:
            self.uid = uid
            self.parent_uid = parent_uid
            self.is_imagetool = is_imagetool
            self.name = name
            self.type_badge_text = kind
            self._childtool_indices: list[str] = []
            self.added_time_display = "2026-06-17 12:00:00 UTC (+0000)"
            self.imagetool = object()
            self.window = object()
            self.calls: list[str] = []
            self.non_callable = "value"
            self.manager = None

        def show(self) -> None:
            self.calls.append("show")

        def hide(self) -> None:
            self.calls.append("hide")

        def dispose(self) -> None:
            self.calls.append("dispose")

        def callable_method(self) -> str:
            return "called"

    class FakeManager:
        def __init__(self) -> None:
            self._tool_graph = _ManagerToolGraph()

        def get_imagetool(self, uid: str) -> object:
            return self._tool_graph.nodes[uid].imagetool

    manager = FakeManager()
    root = FakeNode("root", is_imagetool=True, name="root-data")
    tool = FakeNode("tool", parent_uid="root", name="Tool Row", kind="customtool")
    child = FakeNode("child", parent_uid="tool", is_imagetool=True, name="child-data")
    unnamed_tool = FakeNode("unnamed", parent_uid="tool", name="", kind=None)
    wrong_parent = FakeNode("wrong", parent_uid="other", is_imagetool=True)
    skip_parent = FakeNode("skip", is_imagetool=True)
    skip_child = FakeNode("skip-child", parent_uid="skip", is_imagetool=True)
    detached = FakeNode("detached", is_imagetool=True, name="detached")
    orphan = FakeNode("orphan", parent_uid="missing", is_imagetool=True)
    omitted = FakeNode("omitted", parent_uid="root", is_imagetool=True)
    root._childtool_indices = ["tool"]
    tool._childtool_indices = ["child", "unnamed"]
    skip_parent._childtool_indices = ["missing-node", "wrong", "skip-child"]
    manager._tool_graph.root_wrappers[0] = root
    manager._tool_graph.nodes.update(
        {
            "root": root,
            "tool": tool,
            "child": child,
            "unnamed": unnamed_tool,
            "wrong": wrong_parent,
            "skip": skip_parent,
            "skip-child": skip_child,
            "detached": detached,
            "orphan": orphan,
            "omitted": omitted,
        }
    )
    for node in manager._tool_graph.nodes.values():
        node.manager = manager
    tools = manager_console.ToolsNamespace(manager)

    root_handle = manager_console.ToolNamespace(root, tools)
    assert root_handle.window is root.imagetool
    assert root_handle.uid == "root"
    assert root_handle.name == "root-data"
    assert root_handle.kind == "ImageTool"
    assert root_handle.is_imagetool

    tool_handle = typing.cast(
        "manager_console._ManagedToolNamespace",
        root_handle.children[0],
    )
    assert tool_handle.window is tool.window
    assert tool_handle.uid == "tool"
    assert tool_handle.name == "Tool Row"
    assert tool_handle.kind == "customtool"
    assert not tool_handle.is_imagetool
    assert tool_handle.callable_method() == "called"
    with pytest.raises(AttributeError):
        _ = tool_handle.non_callable
    with pytest.raises(AttributeError):
        _ = tool_handle.missing_attribute

    tool_handle.show()
    tool_handle.hide()
    tool_handle.dispose()
    assert tool.calls == ["show", "hide", "dispose"]

    rejected_operations = (
        lambda: tool_handle.data,
        lambda: tool_handle[0],
        lambda: tool_handle + 1,
        lambda: 1 + tool_handle,
        lambda: tool_handle - 1,
        lambda: 1 - tool_handle,
        lambda: tool_handle * 1,
        lambda: 1 * tool_handle,
        lambda: tool_handle @ 1,
        lambda: 1 @ tool_handle,
        lambda: tool_handle / 1,
        lambda: 1 / tool_handle,
        lambda: tool_handle // 1,
        lambda: 1 // tool_handle,
        lambda: tool_handle % 1,
        lambda: 1 % tool_handle,
        lambda: tool_handle**1,
        lambda: 1**tool_handle,
        lambda: -tool_handle,
        lambda: +tool_handle,
        lambda: abs(tool_handle),
    )
    for operation in rejected_operations:
        with pytest.raises(TypeError, match="not an ImageTool"):
            operation()

    child_handles = tool_handle.children
    assert len(child_handles) == 2
    assert [handle.uid for handle in child_handles[:]] == ["child", "unnamed"]
    assert [handle.uid for handle in child_handles] == ["child", "unnamed"]
    assert (
        repr(child_handles) == "Children for customtool 0.0:\n"
        "├─ [0] ImageTool 0.0.0: child-data\n"
        "└─ [1] tool"
    )
    assert repr(typing.cast("typing.Any", child_handles[0]).children) == (
        "No children for ImageTool 0.0.0"
    )

    no_tools_handle = manager_console._ManagedToolNamespace(tool)
    assert no_tools_handle._console_tools is None
    assert "customtool: Tool Row" in repr(no_tools_handle)
    assert repr(no_tools_handle.children) == "No children"
    with pytest.raises(LookupError):
        no_tools_handle.children[0]
    no_tools_handle.children._append_tree_lines([], tool, "")

    assert tools._node_path(orphan) is None
    assert tools._node_path(omitted) is None
    assert tools._node_path(detached) is None
    assert tools._child_nodes(root) == [tool]
    assert tools._child_nodes(skip_parent) == [skip_child]
    assert isinstance(tools._node_handle(child), manager_console.ToolNamespace)
    assert isinstance(tools._node_handle(tool), manager_console._ManagedToolNamespace)
    assert tools._node_kind(root) == "ImageTool"
    assert tools._node_kind(unnamed_tool) == "tool"
    assert tools._tree_node_label(unnamed_tool) == "tool"


def test_manager_console_assignment_tracks_until_explicit_show(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    data1 = data0 + 2.0

    with manager_context() as manager:
        manager.show()
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)

        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        manager.console._console_widget.execute("diff = tools[0] - tools[1]")
        assert manager.ntools == 2

        manager.console._console_widget.execute(
            "diff.qshow(manager=True, execute=False)"
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data, data0 - data1
        )
        qshow_call = _console_application(manager, 2)
        assert qshow_call.operation == ArithmeticOperation(symbol="-")

        manager.console._console_widget.execute(
            "non_manager = itool(diff, manager=False, execute=False)"
        )
        assert manager.ntools == 3

        manager.console._console_widget.execute(
            "itool(diff, manager=True, execute=False)"
        )
        qtbot.wait_until(lambda: manager.ntools == 4, timeout=5000)
        xr.testing.assert_identical(
            manager.get_imagetool(3).slicer_area.data, data0 - data1
        )
        assert _console_application(manager, 3) == qshow_call

        manager.console._console_widget.execute("diff + tools[0]")
        qtbot.wait_until(lambda: manager.ntools == 5, timeout=5000)
        xr.testing.assert_identical(
            manager.get_imagetool(4).slicer_area.data,
            data0 - data1 + data0,
        )
        graph = manager._operations.graph
        nested_uid = manager._node_for_target(4).uid
        inputs = {manager._node_for_target(i).uid for i in (0, 1)}
        assert graph.followed_entries(nested_uid) == inputs
        assert not graph.is_stale(nested_uid)
        nested_data = manager.get_imagetool(4).slicer_area.data.copy()
        manager.get_imagetool(1).slicer_area.replace_source_data(data1 + 5.0)
        qtbot.wait_until(
            lambda: graph.is_stale(nested_uid),
            timeout=5000,
        )
        xr.testing.assert_identical(
            manager.get_imagetool(4).slicer_area.data,
            nested_data,
        )

        manager.console._console_widget.shutdown_kernel()
        InteractiveShell.clear_instance()


def test_manager_console_selected_expression_opens_provenance_root(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    data1 = data0 + 3.0

    with manager_context() as manager:
        manager.show()
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)

        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        manager.console._console_widget.execute("xr.DataArray([1.0], dims=['x'])")
        assert manager.ntools == 2

        select_tools(manager, [0, 1])
        manager.console._console_widget.execute("tools.selected[0] - tools.selected[1]")
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            data0 - data1,
        )
        graph = manager._operations.graph
        assert _console_application(manager, 2).inputs == (
            ("data", graph.current_revision(manager._node_for_target(0).uid)),
            ("other", graph.current_revision(manager._node_for_target(1).uid)),
        )

        manager.console._console_widget.shutdown_kernel()
        InteractiveShell.clear_instance()


def test_manager_console_child_imagetool_access_tracks_provenance(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
        name="parent",
    )
    data1 = data0 + 2.0
    data1.name = "right"
    child_data = data0 + 10.0
    child_data.name = "child"
    second_child_data = data0 + 20.0
    second_child_data.name = "second"

    with manager_context() as manager:
        manager.show()
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)

        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        intermediate_tool = _ScriptInputTreeTool(data0)
        intermediate_uid = manager.add_childtool(
            intermediate_tool,
            script_inputs={"data": 0},
            show=False,
        )
        intermediate_node = manager._child_node(intermediate_uid)
        intermediate_node.name = "Derivative"
        child_tool = itool(child_data, manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool, intermediate_uid, show=False
        )
        second_child_tool = itool(second_child_data, manager=False, execute=False)
        assert isinstance(second_child_tool, erlab.interactive.imagetool.ImageTool)
        second_child_uid = manager.add_imagetool_child(
            second_child_tool, intermediate_uid, show=False
        )

        shell = manager.console._console_widget.kernel_manager.kernel.shell
        console_widget = manager.console._console_widget
        tree_model = typing.cast(
            "_ImageToolWrapperItemModel", manager.tree_view.model()
        )
        child_mime = tree_model.mimeData([tree_model._row_index(child_uid)])
        assert child_mime.text() == "tools[0].children[0].children[0]"

        qtbot.wait_until(
            lambda: (
                not console_widget._executing
                and not console_widget._reading
                and not console_widget._control.isReadOnly()
                and console_widget._prompt_pos > 0
                and console_widget._prompt_pos == console_widget._get_end_pos()
            ),
            timeout=5000,
        )
        console_widget.input_buffer = "dropped =  + 1"
        qtbot.wait_until(
            lambda: console_widget.input_buffer == "dropped =  + 1", timeout=5000
        )
        cursor = console_widget._control.textCursor()
        cursor.setPosition(console_widget._prompt_pos + len("dropped = "))
        console_widget._control.setTextCursor(cursor)
        child_order_before_drop = list(intermediate_node._childtool_indices)
        drop_event = QtGui.QDropEvent(
            QtCore.QPointF(console_widget._control.cursorRect(cursor).center()),
            QtCore.Qt.DropAction.CopyAction,
            child_mime,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )

        console_widget.dropEvent(drop_event)

        assert (
            console_widget.input_buffer
            == "dropped = tools[0].children[0].children[0] + 1"
        )
        assert "dropped" not in shell.user_ns
        assert intermediate_node._childtool_indices == child_order_before_drop
        console_widget.input_buffer = ""
        console_widget.execute(f"dropped = {child_mime.text()}")
        assert shell.user_ns["dropped"].uid == child_uid
        console_widget.execute("del dropped", hidden=True)

        manager.console._console_widget.execute("child_handles = tools[0].children")
        child_handles = shell.user_ns["child_handles"]
        assert len(child_handles) == 1
        assert (
            repr(child_handles) == "Children for ImageTool 0:\n"
            "└─ [0] dtool: Derivative\n"
            "   ├─ [0] ImageTool 0.0.0: child\n"
            "   └─ [1] ImageTool 0.0.1: second"
        )
        intermediate_handle = child_handles[0]
        assert not intermediate_handle.is_imagetool
        assert intermediate_handle.uid == intermediate_uid
        assert intermediate_handle.kind == "dtool"
        assert intermediate_handle.name == "Derivative"
        assert intermediate_handle.window is intermediate_tool
        assert len(intermediate_handle.children) == 2

        with pytest.raises(TypeError, match="not an ImageTool"):
            _ = intermediate_handle.data

        tools_namespace = manager_console.ToolsNamespace(manager)
        top_left = tools_namespace[0]
        top_right = tools_namespace[1]
        assert top_left is not None
        assert top_right is not None
        with pytest.raises(TypeError, match="not an ImageTool"):
            top_left.children[0] - top_right

        manager.console._console_widget.execute(
            "isinstance(tools[0].children[0].children[0].data, xr.DataArray)"
        )
        assert shell.user_ns["_"] is True
        first_nested_child = intermediate_handle.children[0]
        assert first_nested_child.is_imagetool
        xr.testing.assert_identical(first_nested_child.data, child_data)
        xr.testing.assert_identical(
            top_left.children[0].children[1].data,
            second_child_data,
        )

        manager.console._console_widget.execute(
            "tools[0].children[0].children[0] - tools[1]"
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            child_data - data1,
        )
        graph = manager._operations.graph
        assert _console_application(manager, 2).inputs == (
            ("data", graph.current_revision(child_uid)),
            ("other", graph.current_revision(manager._node_for_target(1).uid)),
        )

        manager.tree_view.clearSelection()
        select_child_tool(manager, child_uid)
        manager.console._console_widget.execute("tools.selected[0].data")
        xr.testing.assert_identical(shell.user_ns["_"], child_data)
        manager.console._console_widget.execute("tools.selected_data")
        assert len(shell.user_ns["_"]) == 1
        xr.testing.assert_identical(shell.user_ns["_"][0], child_data)

        derived_uid = manager._tool_graph.root_wrappers[2].uid
        updated_child = child_data + 5.0
        child_tool.slicer_area.replace_source_data(updated_child)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "changed",
            timeout=5000,
        )

        manager.tree_view.clearSelection()
        select_tools(manager, [2])
        manager.reload_selected()
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            updated_child - data1,
        )
        assert manager.dependency_status_for_uid(derived_uid) == "current"

        manager._remove_childtool(child_uid)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "missing",
            timeout=5000,
        )
        assert intermediate_node._childtool_indices == [second_child_uid]

        manager.console._console_widget.shutdown_kernel()
        InteractiveShell.clear_instance()


def test_manager_console_refresh_uses_public_nested_1d_child_data(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    x = np.arange(3.0)
    eV = np.arange(5.0)
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": x, "eV": eV},
        name="cut",
    )
    shift = xr.DataArray(
        [0.1, -0.1, 0.0],
        dims=("x",),
        coords={"x": x},
        name="fit_shift",
    )
    updated_shift = shift + xr.DataArray(
        [0.1, 0.1, -0.1],
        dims=("x",),
        coords={"x": x},
    )

    with manager_context() as manager:
        manager.show()
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        intermediate_tool = _ScriptInputTreeTool(data, tool_name="ftool")
        intermediate_uid = manager.add_childtool(
            intermediate_tool,
            script_inputs={"data": 0},
            show=False,
        )
        manager._child_node(intermediate_uid).name = "Fit"
        child_tool = itool(shift, manager=False, execute=False)
        assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
        child_uid = manager.add_imagetool_child(
            child_tool, intermediate_uid, show=False
        )
        manager._child_node(child_uid).name = "fit_shift"

        tools = manager_console.ToolsNamespace(manager)
        source = tools[0]
        shift_handle = source.children[0].children[0]
        assert shift_handle.data.dims == ("x",)
        assert child_tool.slicer_area.data.dims == ("x", "stack_dim")

        era_proxy = manager_console._ConsoleModuleProxy(erlab.analysis, "era")
        shifted = era_proxy.transform.shift(
            source,
            -shift_handle,
            along="eV",
            shift_coords=True,
        )
        assert isinstance(shifted, manager_console._DerivedDataNamespace)
        tools.itool(shifted, manager=True, execute=False)
        uid = manager._node_for_target(1).uid
        assert manager._operations.graph.followed_entries(uid) == {
            manager._node_for_target(0).uid,
            child_uid,
        }
        child_tool.slicer_area.replace_source_data(updated_shift)
        assert manager._operations.update(uid)
        rebuilt = tools[1].data
        assert "stack_dim" not in rebuilt.dims
        xr.testing.assert_identical(
            rebuilt,
            erlab.analysis.transform.shift(
                data,
                -updated_shift,
                along="eV",
                shift_coords=True,
            ),
        )


def test_manager_console_replays_custom_and_uniform_interpolation(
    qtbot, manager_context, monkeypatch
):
    source = xr.DataArray(
        np.arange(12.0).reshape(3, 4), dims=("x", "y"), coords={"x": [2.0, 1.25, 0.0]}
    )
    with manager_context() as manager:
        manager.show()
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)
        itool(source, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        console = manager.console._console_widget
        console.execute(
            "grid = era.interpolate.interp_uniform("
            "era.interpolate.interp(tools[0], {'y': [0.5, 1.5]}), "
            "{'x': 5}, method='nearest')"
        )
        console.execute("itool(grid, manager=True, execute=False)")
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        graph = manager._operations.graph
        key = graph.current_revision(manager._node_for_target(1).uid)
        operations = [
            revision.producer.operation.op
            for revision in graph.recorded_lineage(key)
            if isinstance(revision.producer, Application)
        ]
        assert operations == ["interpolate", "uniform_interpolation"]
        expected = source.interp(y=[0.5, 1.5]).interp(
            x=np.linspace(2, 0, 5), method="nearest"
        )
        xr.testing.assert_identical(
            manager.get_imagetool(1).slicer_area.displayed_data, expected
        )
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1), expected
        )


def test_manager_console_structures_erlab_and_xarray_calls(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("alpha", "eV"),
        coords={"alpha": np.arange(3.0), "eV": np.linspace(-1.0, 1.0, 4)},
    )
    data1 = data0 + 10.0

    with manager_context() as manager:
        manager.show()
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)

        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        shell = manager.console._console_widget.kernel_manager.kernel.shell

        manager.console._console_widget.execute("tools[0].qsel(alpha=slice(0.0, 1.0))")
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        assert _console_application(manager, 2).operation.op == "qsel"
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            data0.qsel(alpha=slice(0.0, 1.0)),
        )

        manager.console._console_widget.execute("avg = tools[0].qsel.average('alpha')")
        assert manager.ntools == 3
        manager.console._console_widget.execute(
            "itool(avg, manager=True, execute=False)"
        )
        qtbot.wait_until(lambda: manager.ntools == 4, timeout=5000)
        assert _console_application(manager, 3).operation == QSelAggregationOperation(
            dims=("alpha",), func="mean"
        )
        avg_data = manager.get_imagetool(3).slicer_area.data
        xr.testing.assert_identical(
            avg_data.isel(stack_dim=0, drop=True),
            data0.qsel.average("alpha"),
        )

        manager.console._console_widget.execute("summed = tools[0].qsel.sum('alpha')")
        summed = shell.user_ns["summed"]
        assert summed._calculation.operation == QSelAggregationOperation(
            dims=("alpha",), func="sum"
        )
        xr.testing.assert_identical(summed.data, data0.qsel.sum("alpha"))

        manager.console._console_widget.execute(
            "rot = era.transform.rotate("
            "tools[0], 5.0, axes=('alpha', 'eV'), center=(1.0, 0.0), "
            "reshape=False)"
        )
        manager.console._console_widget.execute(
            "itool(rot, manager=True, execute=False)"
        )
        qtbot.wait_until(lambda: manager.ntools == 5, timeout=5000)
        assert _console_application(manager, 4).operation.op == "rotate"
        xr.testing.assert_identical(
            manager.get_imagetool(4).slicer_area.data,
            erlab.analysis.transform.rotate(
                data0,
                5.0,
                axes=("alpha", "eV"),
                center=(1.0, 0.0),
                reshape=False,
            ),
        )

        manager.console._console_widget.execute(
            "rot_kw = era.transform.rotate("
            "darr=tools[0], angle=0.0, axes=('alpha', 'eV'), "
            "center=(1.0, 0.0), reshape=False)"
        )
        manager.console._console_widget.execute(
            "itool(rot_kw, manager=True, execute=False)"
        )
        qtbot.wait_until(lambda: manager.ntools == 6, timeout=5000)
        assert _console_application(manager, 5).operation.op == "rotate"
        xr.testing.assert_identical(
            manager.get_imagetool(5).slicer_area.data,
            erlab.analysis.transform.rotate(
                data0,
                0.0,
                axes=("alpha", "eV"),
                center=(1.0, 0.0),
                reshape=False,
            ),
        )

        manager.console._console_widget.execute(
            "cat = xr.concat([tools[0], tools[1]], dim='source')"
        )
        assert manager.ntools == 6
        manager.console._console_widget.execute(
            "itool(cat, manager=True, execute=False)"
        )
        qtbot.wait_until(lambda: manager.ntools == 7, timeout=5000)
        assert isinstance(_console_application(manager, 6).operation, ConcatOperation)
        xr.testing.assert_identical(
            manager.get_imagetool(6).slicer_area.data,
            xr.concat([data0, data1], dim=xr.IndexVariable("source", [0, 1])),
        )

        manager.console._console_widget.execute(
            "chain = tools[0].interp(eV=np.array([-0.5, 0.5])).transpose('eV', 'alpha')"
        )
        manager.console._console_widget.execute(
            "itool(chain, manager=True, execute=False)"
        )
        qtbot.wait_until(lambda: manager.ntools == 8, timeout=5000)
        graph = manager._operations.graph
        transpose = _console_application(manager, 7)
        assert isinstance(transpose.operation, TransposeOperation)
        interpolation = graph.revision(transpose.inputs[0][1]).producer
        assert isinstance(interpolation, Application)
        assert interpolation.operation.op == "interpolate"
        expected_chain = data0.interp(eV=np.array([-0.5, 0.5])).transpose("eV", "alpha")
        xr.testing.assert_identical(
            manager.get_imagetool(7).slicer_area.data,
            expected_chain,
        )
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 7),
            expected_chain,
        )

        manager.console._console_widget.execute(
            "import importlib, inspect\n"
            "real_rotate = importlib.import_module("
            "'erlab.analysis.transform').rotate\n"
            "signature_ok = str(inspect.signature(era.transform.rotate)) "
            "== str(inspect.signature(real_rotate))\n"
            "wrapped_ok = era.transform.rotate.__wrapped__ is real_rotate\n"
            "dir_ok = 'rotate' in dir(era.transform)\n"
            "qsel_signature_ok = str(inspect.signature(tools[0].qsel)) "
            "== str(inspect.signature(tools[0].data.qsel))\n"
            "qsel_wrapped_signature_ok = str("
            "inspect.signature(tools[0].qsel.__wrapped__)) "
            "== str(inspect.signature(tools[0].data.qsel))\n"
            "qsel_doc_ok = tools[0].qsel.__doc__ == tools[0].data.qsel.__doc__\n"
            "interp_signature_ok = str(inspect.signature(tools[0].interp)) "
            "== str(inspect.signature(tools[0].data.interp))\n"
            "interp_wrapped_signature_ok = str("
            "inspect.signature(tools[0].interp.__wrapped__)) "
            "== str(inspect.signature(tools[0].data.interp))\n"
            "interp_doc_ok = tools[0].interp.__doc__ == tools[0].data.interp.__doc__\n"
            "interp_dir_ok = 'interp' in dir(tools[0])\n"
            "assign_coords_dir_ok = 'assign_coords' in dir(tools[0])\n"
            "qsel_dir_ok = 'average' in dir(tools[0].qsel)\n"
            "qsel_sum_dir_ok = 'sum' in dir(tools[0].qsel)\n"
            "leading_edge_dir_ok = 'leading_edge' in dir(era.interpolate)"
        )
        assert shell.user_ns["signature_ok"]
        assert shell.user_ns["wrapped_ok"]
        assert shell.user_ns["dir_ok"]
        assert shell.user_ns["qsel_signature_ok"]
        assert shell.user_ns["qsel_wrapped_signature_ok"]
        assert shell.user_ns["qsel_doc_ok"]
        assert shell.user_ns["interp_signature_ok"]
        assert shell.user_ns["interp_wrapped_signature_ok"]
        assert shell.user_ns["interp_doc_ok"]
        assert shell.user_ns["interp_dir_ok"]
        assert shell.user_ns["assign_coords_dir_ok"]
        assert shell.user_ns["qsel_dir_ok"]
        assert shell.user_ns["qsel_sum_dir_ok"]
        assert shell.user_ns["leading_edge_dir_ok"]

        manager.console._console_widget.shutdown_kernel()
        InteractiveShell.clear_instance()


def test_manager_console_user_functions_record_only_operations_run(
    qtbot, manager_context, test_data, monkeypatch
):
    scan = test_data.astype(float)
    with manager_context() as manager:
        manager.show()
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        console = manager.console._console_widget
        shell = console.kernel_manager.kernel.shell
        with monkeypatch.context() as patch:
            opens = []
            patch.setattr(shell.user_ns["tools"], "itool", opens.append)
            console.execute("tools[0].mean()")
            assert shell.user_ns["_"].item() == pytest.approx(scan.mean().item())
            assert not opens
        console.execute(
            "scale = 2.0\n"
            "def add_scale(data):\n"
            "    return data + scale\n"
            "def offset_data(data, enabled=True):\n"
            "    if enabled:\n"
            "        return add_scale(data)\n"
            "    return data - scale\n"
            "original = offset_data"
        )
        assert isinstance(shell.user_ns["offset_data"], types.FunctionType)
        assert shell.user_ns["offset_data"] is shell.user_ns["original"]
        console.execute("data_0 = offset_data(tools[0], enabled=False)")
        console.execute("scale = 30.0")
        console.execute("itool(data_0, manager=True, execute=False)")
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert _console_application(manager, 1).operation == ArithmeticOperation(
            symbol="-", scalar=2.0
        )
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 1), scan - 2.0
        )
        console.execute("add_scale(tools[0])")
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 2), scan + 30.0
        )
        console.execute(
            "calls = []\n"
            "def custom(data):\n"
            "    calls.append(data)\n"
            "    return data.roll(alpha=1)"
        )
        custom = shell.user_ns["custom"]
        tools = shell.user_ns["tools"]
        source = tools[0]
        with pytest.raises(TypeError, match="snapshot"):
            tools.apply(custom, source)
        assert not shell.user_ns["calls"]
        with pytest.raises(TypeError, match="snapshot"):
            custom(source)
        (argument,) = shell.user_ns["calls"]
        assert argument is source
        assert manager.ntools == 3
        xr.testing.assert_identical(source.data, scan)
        console.shutdown_kernel()
        InteractiveShell.clear_instance()


def test_console_result_updates_without_a_disk_source(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(9.0).reshape(3, 3),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(3)},
    )
    data1 = data0 + 1.0

    with manager_context() as manager:
        manager.show()
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)

        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        manager.console._console_widget.execute("tools[0] - tools[1]")
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        derived = manager.get_imagetool(2)
        derived_uid = manager._tool_graph.root_wrappers[2].uid
        updated0 = data0 + 10.0
        manager.get_imagetool(0).slicer_area.replace_source_data(updated0)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "changed",
            timeout=5000,
        )

        assert derived.slicer_area.reloadable
        menu_bar = typing.cast("typing.Any", derived.menuBar())
        menu_bar._file_menu_visibility()
        assert not derived.slicer_area.reload_act.isVisible()
        manager._set_metadata_node(manager._node_for_target(2))
        manager.metadata_provenance_page.update_button.click()

        xr.testing.assert_identical(
            derived.slicer_area.data,
            updated0 - data1,
        )
        assert manager.dependency_status_for_uid(derived_uid) == "current"

        manager.console._console_widget.shutdown_kernel()
        InteractiveShell.clear_instance()


def test_manager_console_derived_reload_reapplies_filter(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(9.0).reshape(3, 3),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(3)},
    )
    data1 = data0 + 1.0
    operation = GaussianFilterOperation(sigma={"x": 1.0})

    with manager_context() as manager:
        manager.show()
        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)

        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        manager.console._console_widget.execute("tools[0] + tools[1]")
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        derived = manager.get_imagetool(2)
        derived_uid = manager._tool_graph.root_wrappers[2].uid
        derived.slicer_area.apply_filter_operation(operation, emit_edited=True)

        updated0 = data0 + 10.0
        manager.get_imagetool(0).slicer_area.replace_source_data(updated0)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "changed",
            timeout=5000,
        )

        derived.slicer_area.reload()
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "current",
            timeout=5000,
        )

        raw_expected = updated0 + data1
        expected = operation.apply(raw_expected)
        xr.testing.assert_identical(derived.slicer_area.data, expected)
        xr.testing.assert_identical(derived.slicer_area.displayed_data, expected)
        display_spec = manager._tool_graph.root_wrappers[2].displayed_provenance_spec
        assert display_spec is not None
        assert any(
            row.entry.label.startswith("Gaussian Filter")
            for row in display_spec.display_rows()
        )

        manager.console._console_widget.shutdown_kernel()
        InteractiveShell.clear_instance()


def test_manager_concat_records_dependencies_and_handles_removed_inputs(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    data1 = data0 + 10.0

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        expected = xr.concat(
            [
                manager.get_imagetool(0).slicer_area.data,
                manager.get_imagetool(1).slicer_area.data,
            ],
            dim="concat_dim",
            coords="minimal",
            compat="override",
            join="outer",
            combine_attrs="override",
        )
        expected_raw = expected
        expected = expected.assign_coords(concat_dim=np.arange(2))

        select_tools(manager, [0, 1])
        accept_dialog(manager.concat_action.trigger)
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        xr.testing.assert_identical(manager.get_imagetool(2).slicer_area.data, expected)
        concat_wrapper = manager._tool_graph.root_wrappers[2]
        provenance = concat_wrapper.provenance_spec
        assert provenance is not None
        assert [source.name for source in provenance.script_inputs] == [
            "data",
            "other_0",
        ]
        assert [source.node_uid for source in provenance.script_inputs] == [
            manager._tool_graph.root_wrappers[0].uid,
            manager._tool_graph.root_wrappers[1].uid,
        ]
        assert [source.node_snapshot_token for source in provenance.script_inputs] == [
            manager._tool_graph.root_wrappers[0].snapshot_token,
            manager._tool_graph.root_wrappers[1].snapshot_token,
        ]
        assert isinstance(provenance.operations[-1], ConcatOperation)
        assert provenance.primary_input == "data"
        assert provenance.steps[-1].input_bindings == {"other_0": "other_0"}
        assert provenance_code_trust_entries(provenance, location_prefix="concat") == ()
        code = provenance.display_code()
        assert code is not None
        namespace = _exec_generated_code(code, {"data": data0, "other_0": data1})
        xr.testing.assert_identical(namespace["derived"], expected_raw)
        assert manager.dependency_status_for_uid(concat_wrapper.uid) == "current"

        manager.get_imagetool(0).slicer_area.replace_source_data(data0 + 1.0)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(concat_wrapper.uid) == "changed",
            timeout=5000,
        )
        xr.testing.assert_identical(manager.get_imagetool(2).slicer_area.data, expected)

        select_tools(manager, [0, 1])
        expected_removed_inputs = xr.concat(
            [
                manager.get_imagetool(0).slicer_area.data,
                manager.get_imagetool(1).slicer_area.data,
            ],
            dim="concat_dim",
            coords="minimal",
            compat="override",
            join="outer",
            combine_attrs="override",
        )
        expected_removed_inputs = expected_removed_inputs.assign_coords(
            concat_dim=np.arange(2)
        )

        def _remove_originals(dialog: _ConcatDialog) -> None:
            dialog._sources_combo.setCurrentIndex(
                dialog._sources_combo.findData(_ConcatDialog._SOURCES_REMOVE)
            )

        accept_dialog(manager.concat_action.trigger, pre_call=_remove_originals)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        removed_inputs_wrapper = manager._tool_graph.root_wrappers[3]
        assert (
            manager.dependency_status_for_uid(removed_inputs_wrapper.uid) == "missing"
        )
        xr.testing.assert_identical(
            manager.get_imagetool(3).slicer_area.data,
            expected_removed_inputs,
        )


@pytest.mark.parametrize("replace", [False, True])
def test_manager_concat_preserves_three_input_order(
    qtbot, accept_dialog, manager_context, monkeypatch, tmp_path, replace
) -> None:
    inputs = [
        xr.DataArray(
            np.full((2, 3), value),
            dims=("y", "x"),
            coords={"y": [0, 1], "x": [0, 1, 2], "scan": value},
        )
        for value in (2.0, 0.0, 1.0)
    ]
    expected = xr.concat(
        inputs,
        dim="scan",
        coords="minimal",
        compat="override",
        join="outer",
        combine_attrs="override",
    )
    with manager_context() as manager:
        for data in inputs:
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data), show=False
            )
        area = manager.get_imagetool(0).slicer_area
        area.apply_filter_operation(
            NormalizeOperation(dims=("x",), mode="min"), emit_edited=True
        )
        assert not area.displayed_data.identical(inputs[0])
        select_tools(manager, [0, 1, 2])

        def configure(dialog: _ConcatDialog) -> None:
            dialog._dim_line.setText("scan")
            if replace:
                dialog._result_combo.setCurrentIndex(
                    dialog._result_combo.findData(_ConcatDialog._RESULT_REPLACE)
                )
                dialog._replace_target_combo.setCurrentIndex(
                    dialog._replace_target_combo.findData(1)
                )

        accept_dialog(manager.concat_action.trigger, pre_call=configure)
        target = 1 if replace else 3
        node = manager._node_for_target(target)
        xr.testing.assert_identical(node.current_source_data(), expected)
        uid = node.uid
        graph = manager._operations.graph
        recorded = graph.revision(graph.source_revision(uid)).producer
        assert isinstance(recorded.operation, ConcatOperation)
        assert [name for name, _ in recorded.inputs] == ["data", "other_0", "other_1"]
        for (_, key), data in zip(recorded.inputs, inputs, strict=True):
            xr.testing.assert_identical(graph.data(key), data)

        area.replace_source_data(inputs[0] + 10)
        qtbot.wait_until(lambda: graph.is_stale(uid))
        manager.remove_imagetool(2)
        workspace = tmp_path / "concat.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        manager.get_imagetool(uid)
        node = manager._node_for_target(uid)
        manager._set_metadata_node(node)
        xr.testing.assert_identical(node.current_source_data(), expected)
        namespace = {}

        def checkpoint_name(key, reserved):
            name = f"input_{len(namespace)}"
            namespace[name] = manager_console.ToolsNamespace(manager).checkpoint(key)
            return name

        copied = []
        monkeypatch.setattr(manager._details_panel, "_checkpoint_name", checkpoint_name)
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        manager._metadata_copy_full_action.trigger()
        replayed = _exec_generated_code(copied.pop(), namespace)
        xr.testing.assert_identical(replayed["derived"], expected)

        manager.metadata_provenance_page.update_button.click()
        refreshed = xr.concat([inputs[0] + 10, *inputs[1:]], dim="scan")
        xr.testing.assert_identical(node.current_source_data(), refreshed)


def test_manager_concat_cancel_preserves_sources(qtbot, accept_dialog, manager_context):
    data = xr.DataArray(np.ones((2, 3)), dims=("y", "x"))
    with manager_context() as manager:
        for offset in (0, 1):
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data + offset), show=False
            )
        select_tools(manager, [0, 1])
        before = [manager._node_for_target(index).snapshot_token for index in (0, 1)]
        accept_dialog(
            manager.concat_action.trigger, accept_call=lambda dialog: dialog.reject()
        )
        assert manager.ntools == 2
        assert [
            manager._node_for_target(index).snapshot_token for index in (0, 1)
        ] == before


@pytest.mark.parametrize("failure", ["options", "replace_options", "open"])
def test_manager_concat_failure_preserves_sources(
    accept_dialog, manager_context, monkeypatch, failure
) -> None:
    data = xr.DataArray(np.ones((2, 3)), dims=("y", "x"))
    errors = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *args, **kwargs: errors.append(args),
    )
    with manager_context() as manager:
        for offset in (0, 1):
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data + offset), show=False
            )
        select_tools(manager, [0, 1])
        before = [manager._node_for_target(index).snapshot_token for index in (0, 1)]

        def fail_open(*args, **kwargs):
            raise RuntimeError("Could not open the new ImageTool")

        if failure == "open":
            monkeypatch.setattr(manager, "add_imagetool", fail_open)

        def configure(dialog: _ConcatDialog) -> None:
            dialog._dim_line.setText("scan")
            if failure != "open":
                dialog._concat_options["coords"].setCurrentText("different")
            dialog._sources_combo.setCurrentIndex(
                dialog._sources_combo.findData(_ConcatDialog._SOURCES_REMOVE)
            )
            if failure == "replace_options":
                dialog._result_combo.setCurrentIndex(
                    dialog._result_combo.findData(_ConcatDialog._RESULT_REPLACE)
                )

        accept_dialog(manager.concat_action.trigger, pre_call=configure)
        assert len(errors) == 1
        assert manager.ntools == 2
        assert not manager._operations.graph.entry_ids
        assert [
            manager._node_for_target(index).snapshot_token for index in (0, 1)
        ] == before


def test_manager_concat_can_replace_source_tool_and_preserve_children(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    data1 = data0 + 10.0
    operation = NormalizeOperation(
        dims=("x",),
        mode="min",
    )
    expected = xr.concat(
        [data0, data1],
        dim="concat_dim",
        coords="minimal",
        compat="override",
        join="outer",
        combine_attrs="override",
    ).assign_coords(concat_dim=np.arange(2))

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        old_root_provenance = full_data()
        manager._tool_graph.root_wrappers[0].set_detached_provenance(
            old_root_provenance,
            replay_source_data=None,
        )
        manager.get_imagetool(0).slicer_area.apply_filter_operation(
            operation,
            emit_edited=True,
        )

        compatible_child = typing.cast(
            "erlab.interactive.imagetool.ImageTool",
            itool(data0.copy(deep=True), manager=False, execute=False),
        )
        incompatible_child = typing.cast(
            "erlab.interactive.imagetool.ImageTool",
            itool(data0.transpose("y", "x"), manager=False, execute=False),
        )
        compatible_uid = manager.add_imagetool_child(
            compatible_child,
            0,
            source_spec=full_data(),
            source_auto_update=True,
            show=False,
        )
        incompatible_uid = manager.add_imagetool_child(
            incompatible_child,
            0,
            source_spec=full_data(TransposeOperation(dims=("y", "x"))),
            source_auto_update=True,
            show=False,
        )

        select_tools(manager, [0, 1])

        def _replace_first_source(dialog: _ConcatDialog) -> None:
            assert dialog.result_mode() == _ConcatDialog._RESULT_NEW
            assert dialog.sources_mode() == _ConcatDialog._SOURCES_KEEP
            assert not dialog._replace_target_combo.isEnabled()

            dialog._result_combo.setCurrentIndex(
                dialog._result_combo.findData(_ConcatDialog._RESULT_REPLACE)
            )
            assert dialog._replace_target_combo.isEnabled()
            dialog._replace_target_combo.setCurrentIndex(
                dialog._replace_target_combo.findData(0)
            )

        accept_dialog(manager.concat_action.trigger, pre_call=_replace_first_source)
        qtbot.wait_until(
            lambda: manager.get_imagetool(compatible_uid).slicer_area.data.identical(
                expected
            ),
            timeout=5000,
        )

        xr.testing.assert_identical(manager.get_imagetool(0).slicer_area.data, expected)
        assert not manager.get_imagetool(0).slicer_area.has_active_filter
        xr.testing.assert_identical(manager.get_imagetool(1).slicer_area.data, data1)
        assert compatible_uid in manager._tool_graph.root_wrappers[0]._childtool_indices
        assert (
            incompatible_uid in manager._tool_graph.root_wrappers[0]._childtool_indices
        )

        compatible_node = manager._child_node(compatible_uid)
        incompatible_node = manager._child_node(incompatible_uid)
        assert compatible_node.source_state == "fresh"
        assert incompatible_node.source_state == "unavailable"
        xr.testing.assert_identical(
            manager.get_imagetool(incompatible_uid).slicer_area.data,
            data0.transpose("y", "x"),
        )

        replacement_wrapper = manager._tool_graph.root_wrappers[0]
        replacement_provenance = replacement_wrapper.provenance_spec
        assert replacement_provenance is not None
        assert isinstance(replacement_provenance.operations[-1], ConcatOperation)
        assert (
            provenance_code_trust_entries(
                replacement_provenance, location_prefix="concat", include_inputs=False
            )
            == ()
        )
        assert manager.dependency_status_for_uid(replacement_wrapper.uid) == "current"
        assert [source.node_uid for source in replacement_provenance.script_inputs] == [
            None,
            manager._tool_graph.root_wrappers[1].uid,
        ]
        assert [
            source.node_snapshot_token
            for source in replacement_provenance.script_inputs
        ] == [
            None,
            manager._tool_graph.root_wrappers[1].snapshot_token,
        ]
        captured = replacement_provenance.script_inputs[0]
        assert manager._provenance_revisions.input_producer(
            captured
        ) == to_replay_provenance_spec(old_root_provenance)
        assert captured.revision_id is not None
        assert not captured.follow_source
        assert replacement_wrapper.replay_source_data is None
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(captured.revision_id), data0
        )

        updated_data1 = data1 + 5.0
        manager.get_imagetool(1).slicer_area.replace_source_data(updated_data1)
        qtbot.wait_until(
            lambda: (
                manager.dependency_status_for_uid(replacement_wrapper.uid) == "changed"
            ),
            timeout=5000,
        )
        assert replacement_wrapper.reload_source_data()
        updated_expected = xr.concat(
            [data0, updated_data1],
            dim="concat_dim",
            coords="minimal",
            compat="override",
            join="outer",
            combine_attrs="override",
        ).assign_coords(concat_dim=np.arange(2))
        xr.testing.assert_identical(
            manager.get_imagetool(0).slicer_area.data,
            updated_expected,
        )
        assert manager.dependency_status_for_uid(replacement_wrapper.uid) == "current"

        dialog = manager._actions_controller._concat_dialog
        dialog._result_combo.setCurrentIndex(
            dialog._result_combo.findData(_ConcatDialog._RESULT_REPLACE)
        )
        dialog._sources_combo.setCurrentIndex(
            dialog._sources_combo.findData(_ConcatDialog._SOURCES_REMOVE)
        )
        select_tools(manager, [0, 1])
        dialog.open()
        assert dialog.result_mode() == _ConcatDialog._RESULT_NEW
        assert dialog.sources_mode() == _ConcatDialog._SOURCES_KEEP
        assert not dialog._replace_target_combo.isEnabled()
        dialog.reject()


def test_manager_concat_replace_can_remove_unpreserved_sources(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    data1 = data0 + 10.0
    expected = xr.concat(
        [data0, data1],
        dim="concat_dim",
        coords="minimal",
        compat="override",
        join="outer",
        combine_attrs="override",
    ).assign_coords(concat_dim=np.arange(2))

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        child = typing.cast(
            "erlab.interactive.imagetool.ImageTool",
            itool(data0.copy(deep=True), manager=False, execute=False),
        )
        child_uid = manager.add_imagetool_child(
            child,
            0,
            source_spec=full_data(),
            source_auto_update=True,
            show=False,
        )

        select_tools(manager, [0, 1])

        def _replace_first_source_and_remove_others(dialog: _ConcatDialog) -> None:
            dialog._result_combo.setCurrentIndex(
                dialog._result_combo.findData(_ConcatDialog._RESULT_REPLACE)
            )
            dialog._replace_target_combo.setCurrentIndex(
                dialog._replace_target_combo.findData(0)
            )
            dialog._sources_combo.setCurrentIndex(
                dialog._sources_combo.findData(_ConcatDialog._SOURCES_REMOVE)
            )

        accept_dialog(
            manager.concat_action.trigger,
            pre_call=_replace_first_source_and_remove_others,
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        qtbot.wait_until(lambda: manager._child_node(child_uid).source_state == "fresh")

        assert list(manager._tool_graph.root_wrappers) == [0]
        assert child_uid in manager._tool_graph.nodes
        assert child_uid in manager._tool_graph.root_wrappers[0]._childtool_indices
        xr.testing.assert_identical(manager.get_imagetool(0).slicer_area.data, expected)
        xr.testing.assert_identical(
            manager.get_imagetool(child_uid).slicer_area.data,
            expected,
        )


def test_manager_concat_remove_preserves_replacement_branch(
    accept_dialog, manager_context
):
    def window(offset):
        data = xr.DataArray(
            np.full((2, 3), offset, dtype=float),
            dims=("y", "x"),
            coords={"y": [0, 1], "x": [0, 1, 2], "scan": float(offset)},
        )
        return erlab.interactive.imagetool.ImageTool(data, _in_manager=True)

    with manager_context() as manager:
        manager.add_imagetool(window(0), show=False)
        manager.add_imagetool(window(1), show=False)
        replacement = manager.add_imagetool_child(window(2), 0, show=False)
        child = manager.add_imagetool_child(window(3), replacement, show=False)
        select_tools(manager, [0, 1])
        select_child_tool(manager, replacement)
        select_child_tool(manager, child)

        def configure(dialog):
            dialog._dim_line.setText("scan")
            dialog._result_combo.setCurrentIndex(
                dialog._result_combo.findData(_ConcatDialog._RESULT_REPLACE)
            )
            dialog._replace_target_combo.setCurrentIndex(
                dialog._replace_target_combo.findData(replacement)
            )
            dialog._sources_combo.setCurrentIndex(
                dialog._sources_combo.findData(_ConcatDialog._SOURCES_REMOVE)
            )

        accept_dialog(manager.concat_action.trigger, pre_call=configure)
        assert list(manager._tool_graph.root_wrappers) == [0]
        parent = manager._node_for_target(0)
        assert parent._childtool_indices == [replacement]
        node = manager._node_for_target(replacement)
        assert node._childtool_indices == [child]
        assert node.current_source_data().sizes["scan"] == 4


def test_manager_concat_uses_unfiltered_source_data(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    data1 = data0 + 10.0
    operation = NormalizeOperation(
        dims=("x",),
        mode="min",
    )

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        manager.get_imagetool(0).slicer_area.apply_filter_operation(
            operation,
            emit_edited=True,
        )
        expected = xr.concat(
            [data0, data1],
            dim="concat_dim",
            coords="minimal",
            compat="override",
            join="outer",
            combine_attrs="override",
        ).assign_coords(concat_dim=np.arange(2))

        select_tools(manager, [0, 1])
        accept_dialog(manager.concat_action.trigger)
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        xr.testing.assert_identical(manager.get_imagetool(2).slicer_area.data, expected)
        provenance = manager._tool_graph.root_wrappers[2].provenance_spec
        assert provenance is not None
        assert provenance.script_inputs[0].parsed_provenance_spec() is None
        assert {source.data_role for source in provenance.script_inputs} == {"source"}

        source_wrapper = manager._tool_graph.root_wrappers[0]
        concat_wrapper = manager._tool_graph.root_wrappers[2]
        source_token = source_wrapper.source_snapshot_token
        displayed_token = source_wrapper.snapshot_token
        assert provenance.script_inputs[0].node_snapshot_token == source_token

        manager.get_imagetool(0).slicer_area.apply_filter_operation(
            None,
            emit_edited=True,
        )
        qtbot.wait_until(
            lambda: source_wrapper.snapshot_token != displayed_token,
            timeout=5000,
        )
        assert source_wrapper.source_snapshot_token == source_token
        assert manager.dependency_status_for_uid(concat_wrapper.uid) == "current"

        manager.get_imagetool(0).slicer_area.apply_filter_operation(
            operation,
            emit_edited=True,
        )
        manager.get_imagetool(2).slicer_area.reload()
        xr.testing.assert_identical(manager.get_imagetool(2).slicer_area.data, expected)
        assert manager.dependency_status_for_uid(concat_wrapper.uid) == "current"

        updated_data0 = data0 + 20.0
        manager.get_imagetool(0).slicer_area._replace_reload_data(updated_data0, {})
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(concat_wrapper.uid) == "changed",
            timeout=5000,
        )
        manager.get_imagetool(2).slicer_area.reload()
        updated_expected = xr.concat(
            [updated_data0, data1],
            dim="concat_dim",
            coords="minimal",
            compat="override",
            join="outer",
            combine_attrs="override",
        ).assign_coords(concat_dim=np.arange(2))
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            updated_expected,
        )
        assert manager.dependency_status_for_uid(concat_wrapper.uid) == "current"


def test_manager_displayed_script_inputs_track_and_reload_filters(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    data1 = data0 + 10.0
    operation = NormalizeOperation(dims=("x",), mode="min")
    filtered0 = operation.apply(data0)

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        manager.get_imagetool(0).slicer_area.apply_filter_operation(
            operation,
            emit_edited=True,
        )
        created_index = show_legacy_script_result(
            manager,
            filtered0 + data1,
            (0, 1),
            operation_label="Add displayed ImageTools",
            operation_code="derived = data_0 + data_1",
        )
        assert created_index == 2
        derived_wrapper = manager._tool_graph.root_wrappers[2]
        provenance = derived_wrapper.provenance_spec
        assert provenance is not None
        assert {source.data_role for source in provenance.script_inputs} == {
            "displayed"
        }
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            filtered0 + data1,
        )

        manager.get_imagetool(0).slicer_area.apply_filter_operation(
            None,
            emit_edited=True,
        )
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_wrapper.uid) == "changed",
            timeout=5000,
        )
        manager.get_imagetool(2).slicer_area.reload()
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            data0 + data1,
        )
        assert manager.dependency_status_for_uid(derived_wrapper.uid) == "current"


def test_manager_reload_script_inputs_replaces_compatible_and_preserves_cursor(
    qtbot,
    accept_dialog,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(9.0).reshape(3, 3),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(3)},
    )
    data1 = data0 + 1.0

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert (
            show_legacy_script_result(
                manager,
                data0 - data1,
                (0, 1),
                operation_label="Subtract inputs",
                operation_code="derived = data_0 - data_1",
            )
            == 2
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        derived = manager.get_imagetool(2)
        derived.slicer_area.array_slicer.set_indices(0, [2, 1], update=False)
        before_token = manager._tool_graph.root_wrappers[2].snapshot_token
        manager.get_imagetool(0).slicer_area.replace_source_data(data0 + 10.0)
        derived_uid = manager._tool_graph.root_wrappers[2].uid
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "changed",
            timeout=5000,
        )

        manager.tree_view.deselect_all()
        select_tools(manager, [2])
        manager._update_actions()
        assert not manager.reload_action.isVisible()
        assert manager.source_update_action.isVisible()
        assert (
            manager.tree_view._menu.actions().count(manager.source_update_action) == 1
        )
        assert not hasattr(manager, "rebuild_inputs_action")
        badge_rect, badge_index = dependency_status_badge(manager, 2)
        delegate = typing.cast(
            "_ImageToolWrapperItemDelegate", manager.tree_view.itemDelegate()
        )
        badge = delegate._badge_at(
            delegate._option_for_index(manager.tree_view, badge_index),
            badge_index,
            badge_rect.center(),
        )
        assert badge is not None
        assert badge.kind == "dependency_status"
        manager.tree_view.deselect_all()
        select_tools(manager, [0])

        def check_changed_input(dialog):
            assert "ImageTool 0" in dialog.informativeText()
            assert "ImageTool 1" not in dialog.informativeText()
            dialog.reject()

        accept_dialog(
            lambda: click_tree_view_pos(manager.tree_view, badge_rect.center()),
            accept_call=check_changed_input,
        )
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            data0 - data1,
        )
        assert manager.dependency_status_for_uid(derived_uid) == "changed"
        assert manager._tool_graph.root_wrappers[2].snapshot_token == before_token

        accept_dialog(
            lambda: click_tree_view_pos(manager.tree_view, badge_rect.center()),
            accept_call=lambda dialog: dialog.update_button.click(),
        )

        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            (data0 + 10.0) - data1,
        )
        assert manager.get_imagetool(2).slicer_area.array_slicer.get_indices(0) == [
            2,
            1,
        ]
        assert manager.dependency_status_for_uid(derived_uid) == "current"
        assert manager._tool_graph.root_wrappers[2].snapshot_token != before_token


def test_manager_reload_script_inputs_normalizes_derived_1d_stack_dim(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(9.0).reshape(3, 3),
        dims=("x", "y"),
        coords={"x": np.arange(3.0), "y": np.arange(3.0)},
    )

    with manager_context() as manager:
        manager.show()
        itool([data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        assert (
            show_legacy_script_result(
                manager,
                data.mean("y"),
                (0,),
                operation_label="Average input",
                operation_code='derived = data_0.mean("y")',
            )
            == 1
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        derived = manager.get_imagetool(1)
        assert derived.slicer_area.data.dims == ("x", "stack_dim")
        derived.slicer_area.array_slicer.set_indices(0, [2, 0], update=False)
        before_token = manager._tool_graph.root_wrappers[1].snapshot_token
        updated = data + 10.0
        manager.get_imagetool(0).slicer_area.replace_source_data(updated)
        derived_uid = manager._tool_graph.root_wrappers[1].uid
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "changed",
            timeout=5000,
        )

        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _details: pytest.fail("compatible 1D reload prompted"),
        )
        manager.tree_view.deselect_all()
        select_tools(manager, [1])
        manager.reload_selected()

        xr.testing.assert_identical(
            manager.get_imagetool(1).slicer_area.data.squeeze("stack_dim", drop=True),
            updated.mean("y"),
        )
        assert manager.get_imagetool(1).slicer_area.array_slicer.get_indices(0) == [
            2,
            0,
        ]
        assert manager.dependency_status_for_uid(derived_uid) == "current"
        assert manager._tool_graph.root_wrappers[1].snapshot_token != before_token


def test_manager_reload_script_reports_runtime_error(
    accept_dialog, manager_context
) -> None:
    data = xr.DataArray(np.arange(9.0).reshape(3, 3), dims=("x", "y"))
    with manager_context() as manager:
        source = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        target = show_legacy_script_result(
            manager,
            data.copy(deep=True),
            (source,),
            operation_label="Select a point",
            operation_code="derived = data_0.isel(not_a_dim=0)",
        )
        node = manager._node_for_target(target)
        original = node.snapshot_token

        def reload_result():
            assert not manager._lineage_controller._reload_target(target)

        def check_error(dialog):
            assert "derived" in dialog.text()
            assert "not_a_dim" in dialog.text()
            assert "ValueError" in dialog.detailedText()
            assert "not_a_dim" in dialog.detailedText()

        accept_dialog(reload_result, pre_call=check_error)
        assert node.snapshot_token == original


def test_reload_unapproved_script_keeps_the_original_result(
    manager_context, monkeypatch
) -> None:
    from erlab.interactive._code_trust import untrusted_document_trust
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    data = xr.DataArray(np.arange(9.0).reshape(3, 3), dims=("x", "y"))
    with manager_context() as manager:
        source = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        target = show_legacy_script_result(
            manager,
            data * 2,
            (source,),
            operation_label="Double",
            operation_code="derived = data_0 * 2",
        )
        manager.get_imagetool(source).slicer_area.replace_source_data(data + 1)
        manager._flush_idle_work(force=True)
        node = manager._node_for_target(target)
        token = node.snapshot_token
        inventory = current_workspace_code_trust_manifest(manager)
        workspace = manager._workspace_controller
        workspace._set_workspace_code_trust(untrusted_document_trust(inventory))
        monkeypatch.setattr(
            erlab.interactive.utils.MessageDialog,
            "critical",
            lambda *args, **kwargs: pytest.fail("A blocked reload reported an error"),
        )
        assert not manager._lineage_controller._reload_target(target)
        assert node.snapshot_token == token
        xr.testing.assert_identical(node.current_source_data(), data * 2)
        assert current_workspace_code_trust_manifest(manager) == inventory


def test_manager_reload_script_inputs_use_physical_nonuniform_dims(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(4, 3),
        dims=("x", "y"),
        coords={"x": [0.0, 0.2, 0.8, 1.5], "y": np.arange(3.0)},
    )
    operation_code = "derived = data_0 + 1"

    with manager_context() as manager:
        manager.show()
        itool([data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        assert manager.get_imagetool(0).slicer_area.data.dims == ("x_idx", "y")
        assert (
            show_legacy_script_result(
                manager,
                data + 1.0,
                (0,),
                operation_label="Offset input",
                operation_code=operation_code,
            )
            == 1
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert manager.get_imagetool(1).slicer_area.data.dims == ("x_idx", "y")
        derived = manager._tool_graph.root_wrappers[1]
        assert derived.displayed_provenance_spec is not None
        assert (
            "restore_nonuniform"
            not in derived.displayed_provenance_spec.model_dump_json()
        )

        updated = data + 10.0
        manager.get_imagetool(0).slicer_area.replace_source_data(updated)
        derived_uid = manager._tool_graph.root_wrappers[1].uid
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "changed",
            timeout=5000,
        )

        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _details: pytest.fail("compatible nonuniform reload prompted"),
        )
        manager.tree_view.deselect_all()
        select_tools(manager, [1])
        manager.reload_selected()

        xr.testing.assert_identical(
            manager.get_imagetool(1).slicer_area.displayed_data,
            updated + 1.0,
        )
        assert manager.dependency_status_for_uid(derived_uid) == "current"


def test_manager_reload_script_inputs_rebuilds_live_nested_input(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(9.0).reshape(3, 3),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(3)},
    )
    data1 = data0 + 1.0

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert (
            show_legacy_script_result(
                manager,
                data0 - data1,
                (0, 1),
                operation_label="Subtract inputs",
                operation_code="derived = data_0 - data_1",
            )
            == 2
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        assert (
            show_legacy_script_result(
                manager,
                (data0 - data1) + data0,
                (2, 0),
                operation_label="Add derived input",
                operation_code="derived = data_2 + data_0",
            )
            == 3
        )
        qtbot.wait_until(lambda: manager.ntools == 4, timeout=5000)

        final_uid = manager._tool_graph.root_wrappers[3].uid
        updated0 = data0 + 10.0
        manager.get_imagetool(0).slicer_area.replace_source_data(updated0)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(final_uid) == "changed",
            timeout=5000,
        )

        manager.tree_view.deselect_all()
        select_tools(manager, [3])
        manager.reload_selected()

        xr.testing.assert_identical(
            manager.get_imagetool(3).slicer_area.data,
            (updated0 - data1) + updated0,
        )
        assert manager.dependency_status_for_uid(final_uid) == "current"
        rebuilt_spec = manager._tool_graph.root_wrappers[3].provenance_spec
        assert rebuilt_spec is not None
        rebuilt_input = rebuilt_spec.script_inputs[0]
        nested_wrapper = manager._tool_graph.root_wrappers[2]
        assert rebuilt_input.node_uid == nested_wrapper.uid
        assert rebuilt_input.node_snapshot_token == nested_wrapper.snapshot_token
        assert rebuilt_input.revision_id == manager._operations.graph.current_revision(
            nested_wrapper.uid
        )
        nested_spec = manager._provenance_revisions.input_producer(rebuilt_input)
        assert nested_spec is not None
        assert [source.node_uid for source in nested_spec.script_inputs] == [
            manager._tool_graph.root_wrappers[0].uid,
            manager._tool_graph.root_wrappers[1].uid,
        ]


def test_manager_reload_script_inputs_after_workspace_roundtrip(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(9.0).reshape(3, 3),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(3)},
    )
    data1 = data0 + 1.0

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert (
            show_legacy_script_result(
                manager,
                data0 - data1,
                (0, 1),
                operation_label="Subtract inputs",
                operation_code="derived = data_0 - data_1",
            )
            == 2
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        workspace_path = tmp_path / "script-derived-reload.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        loaded_result = manager.get_imagetool(2).slicer_area.data.copy()
        xr.testing.assert_identical(loaded_result, data0 - data1)
        derived_uid = manager._tool_graph.root_wrappers[2].uid
        provenance = manager._tool_graph.root_wrappers[2].provenance_spec
        assert provenance is not None
        assert [source.node_uid for source in provenance.script_inputs] == [
            manager._tool_graph.root_wrappers[0].uid,
            manager._tool_graph.root_wrappers[1].uid,
        ]
        assert manager.dependency_status_for_uid(derived_uid) == "current"

        updated0 = data0 + 10.0
        manager.get_imagetool(0).slicer_area.replace_source_data(updated0)
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "changed",
            timeout=5000,
        )
        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data, loaded_result
        )

        before_token = manager._tool_graph.root_wrappers[2].snapshot_token
        manager.tree_view.deselect_all()
        select_tools(manager, [2])
        manager._update_actions()
        assert not manager.reload_action.isVisible()
        assert manager.source_update_action.isVisible()
        manager.reload_selected()

        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            updated0 - data1,
        )
        assert manager.dependency_status_for_uid(derived_uid) == "current"
        assert manager._tool_graph.root_wrappers[2].snapshot_token != before_token


def test_manager_reload_script_inputs_incompatible_prompt_paths(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0], "y": [0.0, 1.0]},
    )
    data1 = data0 + 1.0
    shifted0 = data0.assign_coords(x=[10.0, 11.0]) + 10.0
    shifted1 = data1.assign_coords(x=[10.0, 11.0])
    expected = shifted0 - shifted1

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert (
            show_legacy_script_result(
                manager,
                data0 - data1,
                (0, 1),
                operation_label="Subtract inputs",
                operation_code="derived = data_0 - data_1",
            )
            == 2
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        original = manager.get_imagetool(2).slicer_area.data.copy()
        manager.get_imagetool(0).slicer_area.replace_source_data(shifted0)
        manager.get_imagetool(1).slicer_area.replace_source_data(shifted1)
        manager.tree_view.deselect_all()
        select_tools(manager, [2])

        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _details: "cancel",
        )
        manager.reload_selected()
        assert manager.ntools == 3
        xr.testing.assert_identical(manager.get_imagetool(2).slicer_area.data, original)

        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _details: "new",
        )
        manager.reload_selected()
        qtbot.wait_until(lambda: manager.ntools == 4, timeout=5000)
        xr.testing.assert_identical(manager.get_imagetool(2).slicer_area.data, original)
        xr.testing.assert_identical(manager.get_imagetool(3).slicer_area.data, expected)

        manager.tree_view.deselect_all()
        select_tools(manager, [2])
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _details: "replace",
        )
        manager.reload_selected()
        xr.testing.assert_identical(manager.get_imagetool(2).slicer_area.data, expected)


def test_manager_reload_script_inputs_uses_recorded_file_for_removed_parent(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    data1 = data0 + 5.0
    path1 = tmp_path / "right.nc"
    data1.to_netcdf(path1)
    file_spec = file_load(
        start_label="Load right",
        seed_code=f"derived = xr.load_dataarray({str(path1)!r})",
        file_load_source=FileLoadSource(
            path=str(path1),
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

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        manager._tool_graph.root_wrappers[1].set_detached_provenance(
            file_spec,
            replay_source_data=None,
        )
        assert (
            show_legacy_script_result(
                manager,
                data0 - data1,
                (0, 1),
                operation_label="Subtract inputs",
                operation_code="derived = data_0 - data_1",
            )
            == 2
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        manager.remove_imagetool(1)
        derived_uid = manager._tool_graph.root_wrappers[2].uid
        qtbot.wait_until(
            lambda: manager.dependency_status_for_uid(derived_uid) == "missing",
            timeout=5000,
        )
        manager.tree_view.deselect_all()
        select_tools(manager, [2])
        manager._update_info()
        details = metadata_detail_map(manager)
        assert metadata_detail_labels(manager).count("Inputs") == 1
        assert manager._metadata_detail_labels["Inputs"].wordWrap()
        assert (
            manager.metadata_details_widget.sizePolicy().verticalPolicy()
            == QtWidgets.QSizePolicy.Policy.Maximum
        )
        assert (
            manager._metadata_detail_labels["Inputs"].sizePolicy().verticalPolicy()
            == QtWidgets.QSizePolicy.Policy.Preferred
        )
        assert (
            manager.metadata_group.sizePolicy().verticalPolicy()
            == QtWidgets.QSizePolicy.Policy.Preferred
        )
        assert manager.metadata_group.parentWidget() is manager.right_splitter
        assert (
            manager.metadata_details_widget.parentWidget()
            is manager.metadata_details_page
        )
        assert (
            manager.metadata_derivation_list.parentWidget()
            is manager.metadata_provenance_page
        )
        assert not isinstance(
            manager.metadata_details_widget.parentWidget(), QtWidgets.QSplitter
        )
        handle = manager.right_splitter.handle(2)
        assert handle is not None
        qtbot.wait_until(handle.isVisible, timeout=5000)
        assert (
            manager.metadata_group.maximumHeight() == manager_widgets._QWIDGETSIZE_MAX
        )
        assert (
            manager.metadata_details_widget.maximumHeight()
            == manager_widgets._QWIDGETSIZE_MAX
        )
        manager.resize(640, 700)
        manager.right_splitter.setSizes([180, 120, 280])
        manager.inspector_tabs.setCurrentWidget(manager.metadata_provenance_page)
        QtWidgets.QApplication.processEvents()
        before_right_sizes = manager.right_splitter.sizes()
        before_list_height = manager.metadata_derivation_list.height()
        manager.right_splitter.moveSplitter(
            before_right_sizes[0] + before_right_sizes[1] - 40, 2
        )
        QtWidgets.QApplication.processEvents()
        after_right_sizes = manager.right_splitter.sizes()
        assert after_right_sizes[2] > before_right_sizes[2]
        assert manager.metadata_derivation_list.height() > before_list_height
        assert "\n" in details["Inputs"]
        assert "\n\n" not in details["Inputs"]
        assert all(line.strip() for line in details["Inputs"].splitlines())
        assert "data_1: right.nc" in details["Inputs"]

        updated = data1 + 20
        updated.to_netcdf(path1)
        manager.reload_selected()

        xr.testing.assert_identical(
            manager.get_imagetool(2).slicer_area.data,
            data0 - updated,
        )
        rebuilt_spec = manager._tool_graph.root_wrappers[2].provenance_spec
        assert rebuilt_spec is not None
        assert (
            rebuilt_spec.script_inputs[0].node_uid
            == manager._tool_graph.root_wrappers[0].uid
        )
        right = rebuilt_spec.script_inputs[1]
        assert right.node_uid is None
        assert right.provenance_spec is None
        load = manager._operations.graph.recorded_load(right.revision_id)
        assert load is not None
        assert load.source.path == str(path1)


@pytest.mark.parametrize("different_options", [False, True], ids=["shared", "distinct"])
def test_manager_reload_script_inputs_reuses_shared_recorded_file_prefix(
    different_options,
    qtbot,
    tmp_path,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = xr.DataArray(
        np.arange(24.0).reshape(2, 2, 3, 2),
        dims=("pol", "energy", "k", "beta"),
        coords={
            "pol": ["LH", "LV"],
            "energy": [0.0, 1.0],
            "k": [0, 1, 2],
            "beta": [10.0, 20.0],
        },
    )
    path = tmp_path / "polarization.nc"
    source.encoding["scale_factor"] = 2.0
    source.to_netcdf(path)

    def recorded_file(**options):
        return file_load(
            start_label="Load both polarizations",
            seed_code=f"derived = xr.load_dataarray({str(path)!r}, **{options!r})",
            file_load_source=FileLoadSource(
                path=str(path),
                loader_label="xarray.load_dataarray",
                loader_text="xarray.load_dataarray",
                kwargs_text="",
                replay_call=FileReplayCall(
                    kind="callable",
                    target="xarray.load_dataarray",
                    kwargs=options,
                    selected_index=0,
                ),
            ),
        )

    options = {"mask_and_scale": False} if different_options else {}
    shared_stage = full_data(QSelAggregationOperation(dims=("k",)))
    left_stage = selection(
        SelOperation(kwargs={"pol": "LH"}),
        SqueezeOperation(),
    )
    right_stage = selection(
        SelOperation(kwargs={"pol": "LV"}),
        SqueezeOperation(),
    )
    left_data = left_stage.apply(shared_stage.apply(source))
    right_data = right_stage.apply(
        shared_stage.apply(xr.load_dataarray(path, **options))
    )
    left_spec = compose_full_provenance(
        compose_full_provenance(recorded_file(), shared_stage),
        left_stage,
    )
    right_spec = compose_full_provenance(
        compose_full_provenance(recorded_file(**options), shared_stage),
        right_stage,
    )
    assert left_spec is not None
    assert right_spec is not None
    read = _execution._load_file_source_data
    load_count = 0

    def count_read(*args, **kwargs):
        nonlocal load_count
        load_count += 1
        return read(*args, **kwargs)

    with manager_context() as manager:
        manager.show()
        itool([left_data, right_data], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        manager._tool_graph.root_wrappers[0].set_detached_provenance(
            left_spec,
            replay_source_data=None,
        )
        manager._tool_graph.root_wrappers[1].set_detached_provenance(
            right_spec,
            replay_source_data=None,
        )
        assert (
            show_legacy_script_result(
                manager,
                left_data - right_data,
                (0, 1),
                operation_label="Subtract inputs",
                operation_code="derived = data_0 - data_1",
            )
            == 2
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)

        workspace_path = tmp_path / "shared-replay.itws"
        manager._workspace_controller.saving._save_workspace_document(workspace_path)
        assert manager._workspace_controller.loading._load_workspace_file(
            workspace_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        monkeypatch.setattr(_execution, "_load_file_source_data", count_read)

        manager.remove_imagetool(1)
        manager.remove_imagetool(0)
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _details: "replace",
        )
        for command, factor in enumerate((1, 3), start=1):
            updated = source * factor
            updated.encoding["scale_factor"] = 2.0
            updated.to_netcdf(path)
            assert manager._lineage_controller._reload_target(2)
            xr.testing.assert_identical(
                manager.get_imagetool(2).slicer_area.data,
                (left_data - right_data) * factor,
            )
            assert load_count == command * (2 if different_options else 1)


def test_manager_reload_script_inputs_missing_parent_uses_captured_input(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    data1 = data0 + 1.0
    errors: list[tuple[str, str, str, str]] = []
    unavailable_reasons = _record_reload_unavailable_dialog(monkeypatch)

    def _critical(
        parent, title, text, informative_text="", detailed_text=None, buttons=None
    ):
        errors.append((title, text, informative_text, detailed_text or ""))
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", _critical)

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert (
            show_legacy_script_result(
                manager,
                data0 - data1,
                (0, 1),
                operation_label="Subtract inputs",
                operation_code="derived = data_0 - data_1",
            )
            == 2
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        original = manager.get_imagetool(2).slicer_area.data.copy()
        wrapper = manager._tool_graph.root_wrappers[2]
        missing_input = wrapper.provenance_spec.script_inputs[1]
        assert missing_input.revision_id is not None
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(missing_input.revision_id), data1
        )

        manager.remove_imagetool(1)
        manager.tree_view.deselect_all()
        select_tools(manager, [2])
        manager._update_actions()

        assert not manager.reload_action.isVisible()
        assert manager.source_update_action.isVisible()
        assert manager._lineage_controller._node_can_reload_script_inputs(wrapper)
        manager.reload_selected()

        xr.testing.assert_identical(manager.get_imagetool(2).slicer_area.data, original)
        assert not unavailable_reasons
        assert not errors


def test_manager_reload_helper_status_dialog_and_workspace_branches(
    qtbot,
    tmp_path,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    data1 = data0 + 1.0
    path = tmp_path / "recorded.nc"
    data0.to_netcdf(path)
    file_spec = file_load(
        start_label="Load recorded",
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

    class FakeMessageBox:
        Icon = types.SimpleNamespace(Warning=object(), Question=object())
        ButtonRole = types.SimpleNamespace(AcceptRole=object(), ActionRole=object())
        StandardButton = types.SimpleNamespace(Cancel=object(), Close=object())
        clicked_index: int | None = 0
        instances: typing.ClassVar[list["FakeMessageBox"]] = []

        def __init__(self, _parent=None) -> None:
            self.buttons: list[object] = []
            self.clicked: object | None = None
            self.standard_buttons = None
            FakeMessageBox.instances.append(self)

        def setWindowTitle(self, _value) -> None: ...

        def setDetailedText(self, _value) -> None: ...

        def setIcon(self, _value) -> None: ...

        def setText(self, _value) -> None: ...

        def setInformativeText(self, _value) -> None: ...

        def setStandardButtons(self, value) -> None:
            self.standard_buttons = value

        def addButton(self, *_args) -> object:
            button = object()
            self.buttons.append(button)
            return button

        def setDefaultButton(self, _value) -> None: ...

        def exec(self) -> None:
            if (
                FakeMessageBox.clicked_index is not None
                and FakeMessageBox.clicked_index < len(self.buttons)
            ):
                self.clicked = self.buttons[FakeMessageBox.clicked_index]

        def clickedButton(self) -> object | None:
            return self.clicked

    with manager_context() as manager:
        manager.show()
        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert (
            show_legacy_script_result(
                manager,
                data0 - data1,
                (0, 1),
                operation_label="Subtract inputs",
                operation_code="derived = data_0 - data_1",
            )
            == 2
        )
        qtbot.wait_until(lambda: manager.ntools == 3, timeout=5000)
        derived_wrapper = manager._tool_graph.root_wrappers[2]
        derived_uid = derived_wrapper.uid
        script_spec = derived_wrapper.provenance_spec
        assert script_spec is not None

        assert manager.dependency_status_label_for_uid(derived_uid) is not None
        manager.dependency_status_badge_for_uid(derived_uid)
        assert manager.dependency_status_tooltip_for_uid(derived_uid) is not None
        dependency_summary = manager.dependency_input_summary_for_uid(derived_uid)
        assert dependency_summary is not None
        assert "data_0: ImageTool 0" in dependency_summary
        assert manager.dependency_status_label_for_uid("missing") is None
        assert manager.dependency_status_badge_for_uid("missing") is None
        assert manager.dependency_status_tooltip_for_uid("missing") is None
        assert manager.dependency_input_summary_for_uid("missing") is None

        full_data_input = ScriptInput(
            name="full",
            label="Full data",
            provenance_spec=full_data().model_dump(mode="json"),
        )
        assert (
            manager._lineage_controller._script_input_unavailable_reason(
                full_data_input
            )
            is not None
        )
        missing_file_input = ScriptInput(
            name="missing_file",
            label="Missing file",
            provenance_spec=file_spec.model_copy(
                update={
                    "file_load_source": file_spec.file_load_source.model_copy(
                        update={"path": str(tmp_path / "missing.nc")}
                    )
                }
            ).model_dump(mode="json"),
        )
        missing_file_reason = (
            manager._lineage_controller._script_input_unavailable_reason(
                missing_file_input
            )
        )
        assert missing_file_reason is not None
        assert str(tmp_path / "missing.nc") in missing_file_reason
        load_source = file_spec.file_load_source
        assert load_source is not None
        replay_call = load_source.replay_call
        assert replay_call is not None
        no_replay_call_input = ScriptInput(
            name="no_replay_call",
            node_uid=None,
            label="No replay call",
            provenance_spec=file_spec.model_copy(
                update={
                    "kind": "script",
                    "active_name": "derived",
                    "file_load_source": load_source.model_copy(
                        update={"replay_call": None}
                    ),
                }
            ).model_dump(mode="json"),
        )
        assert manager._lineage_controller._script_input_unavailable_reason(
            no_replay_call_input
        )
        valid_file_input = ScriptInput(
            name="valid_file",
            label="Valid file",
            provenance_spec=file_spec.model_dump(mode="json"),
        )
        assert (
            manager._lineage_controller._script_input_unavailable_reason(
                valid_file_input
            )
            is None
        )

        script_file_spec = script(
            start_label="Load recorded",
            seed_code=typing.cast("str", file_spec.seed_code),
            active_name="derived",
            file_load_source=load_source,
        ).append_replay_stage(full_data(QSelAggregationOperation(dims=("x",))))
        script_file_input = ScriptInput(
            name="script_file",
            label="Script-backed file",
            provenance_spec=script_file_spec.model_dump(mode="json"),
        )
        assert (
            manager._lineage_controller._script_input_unavailable_reason(
                script_file_input
            )
            is None
        )

        missing_script_file = tmp_path / "missing-script.nc"
        missing_script_file_input = ScriptInput(
            name="missing_script_file",
            label="Missing script-backed file",
            provenance_spec=script_file_spec.model_copy(
                update={
                    "file_load_source": load_source.model_copy(
                        update={"path": str(missing_script_file)}
                    )
                }
            ).model_dump(mode="json"),
        )
        missing_script_reason = (
            manager._lineage_controller._script_input_unavailable_reason(
                missing_script_file_input
            )
        )
        assert missing_script_reason is not None
        assert str(missing_script_file) in missing_script_reason

        missing_loader = "definitely-missing-erlab-loader"
        missing_loader_input = ScriptInput(
            name="missing_loader",
            label="Missing loader",
            provenance_spec=file_spec.model_copy(
                update={
                    "file_load_source": load_source.model_copy(
                        update={
                            "loader_label": "Loader",
                            "loader_text": missing_loader,
                            "replay_call": replay_call.model_copy(
                                update={
                                    "kind": "erlab_loader",
                                    "target": missing_loader,
                                }
                            ),
                        }
                    )
                }
            ).model_dump(mode="json"),
        )
        reason = manager._lineage_controller._script_input_unavailable_reason(
            missing_loader_input
        )
        assert reason is not None
        assert missing_loader in reason

        nonreplayable_script_input = ScriptInput(
            name="nonreplayable",
            label="Nonreplayable script",
            provenance_spec=script(
                ScriptCodeOperation(label="Opaque", code=None),
                start_label="Run script",
                active_name="derived",
                script_inputs=(valid_file_input,),
            ).model_dump(mode="json"),
        )
        assert (
            manager._lineage_controller._script_input_unavailable_reason(
                nonreplayable_script_input
            )
            is not None
        )
        nested_missing_input = ScriptInput(
            name="nested_missing",
            label="Nested missing file",
            provenance_spec=script(
                ScriptCodeOperation(label="Use missing", code="derived = missing_file"),
                start_label="Run script",
                active_name="derived",
                script_inputs=(missing_file_input,),
            ).model_dump(mode="json"),
        )
        nested_reason = manager._lineage_controller._script_input_unavailable_reason(
            nested_missing_input
        )
        assert nested_reason is not None
        assert str(tmp_path / "missing.nc") in nested_reason
        nested_valid_input = ScriptInput(
            name="nested_valid",
            label="Nested valid file",
            provenance_spec=script(
                ScriptCodeOperation(label="Use valid", code="derived = valid_file"),
                start_label="Run script",
                active_name="derived",
                script_inputs=(valid_file_input,),
            ).model_dump(mode="json"),
        )
        assert (
            manager._lineage_controller._script_input_unavailable_reason(
                nested_valid_input
            )
            is None
        )

        file_marker = "file-marker"
        child_marker = "child-marker"
        saved_marker = "saved-marker"
        file_input = ScriptInput(
            name="file_input",
            label="File input",
            node_uid="missing-file-node",
            node_snapshot_token=file_marker,
            provenance_spec=file_spec.model_dump(mode="json"),
        )
        nested_spec = script(
            ScriptCodeOperation(label="Use file", code="derived = file_input"),
            start_label="Run script",
            active_name="derived",
            script_inputs=(file_input,),
        )
        derived_wrapper.set_displayed_provenance(nested_spec)
        tooltip = manager.dependency_status_tooltip_for_uid(derived_uid)
        assert tooltip is not None
        assert manager.dependency_status_for_uid(derived_uid) == "missing"

        child_revision = manager._provenance_revisions.add(data0, file_spec)
        fake_child = types.SimpleNamespace(
            uid="1 child-node",
            provenance_spec=file_spec,
            displayed_provenance_spec=file_spec,
            display_text="Child node",
            is_imagetool=False,
            snapshot_token=child_marker,
            source_snapshot_token=child_marker,
            snapshot_token_for_role=lambda _role: child_marker,
            provenance_for_role=lambda _role: file_spec,
            type_badge_text="tool",
            data_for_role=lambda _role: data0,
            revision_id_for_role=lambda _role, *, owner: child_revision,
        )
        script_input = manager._lineage_controller._script_input_for_node(fake_child)
        assert script_input.name.startswith("data__1_child")
        assert script_input.label == "Child node"
        assert script_input.parsed_provenance_spec() == file_spec

        monkeypatch.setattr(manager_mainwindow.QtWidgets, "QMessageBox", FakeMessageBox)
        FakeMessageBox.instances.clear()
        for clicked_index, expected in (
            (0, "replace"),
            (1, "new"),
            (2, "cancel"),
            (None, "cancel"),
        ):
            FakeMessageBox.clicked_index = clicked_index
            assert (
                manager._lineage_controller._prompt_incompatible_reload_commit(
                    [("Scan", "details")]
                )
                == expected
            )

        details = manager._lineage_controller._reload_incompatibility_details(
            data0,
            data0.rename({"x": "energy"}).assign_coords(y=[10.0, 11.0]),
        )
        assert "Current dims" in details
        assert "Reloaded dims" in details

        lineage = manager._lineage_controller
        non_imagetool_node = types.SimpleNamespace(is_imagetool=False)
        assert lineage._node_reload_unavailable_reason(non_imagetool_node)
        closed_imagetool_node = types.SimpleNamespace(
            uid="closed",
            is_imagetool=True,
            imagetool=None,
            tool_window=None,
            pending_workspace_memory_payload=None,
        )
        assert lineage._node_reload_unavailable_reason(closed_imagetool_node)
        pending_memory_node = types.SimpleNamespace(
            uid="pending-memory",
            is_imagetool=True,
            imagetool=None,
            tool_window=None,
            pending_workspace_memory_payload=(
                tmp_path / "workspace.itws",
                "0/imagetool",
            ),
            provenance_spec=full_data(),
            _load_source_details=lambda: None,
        )
        assert lineage._node_reload_unavailable_reason(pending_memory_node)
        pending_file_node = types.SimpleNamespace(
            uid="pending-file",
            is_imagetool=True,
            imagetool=None,
            tool_window=None,
            pending_workspace_memory_payload=(
                tmp_path / "workspace.itws",
                "0/imagetool",
            ),
            provenance_spec=file_spec,
        )
        assert lineage._node_reload_unavailable_reason(pending_file_node) is None
        script_no_inputs_node = types.SimpleNamespace(
            uid="script-no-inputs",
            is_imagetool=True,
            imagetool=object(),
            tool_window=None,
            slicer_area=types.SimpleNamespace(
                _direct_reloadable=lambda: False,
                _provenance_reloadable=lambda: False,
                _local_reload_unavailable_reason=lambda: "local reason",
            ),
            provenance_spec=script(
                ScriptCodeOperation(label="Use input", code="derived = data"),
                start_label="Run script",
                active_name="derived",
            ),
        )
        assert lineage._node_reload_unavailable_reason(script_no_inputs_node)
        script_file_input_node = types.SimpleNamespace(
            uid="script-file-input",
            is_imagetool=True,
            imagetool=object(),
            tool_window=None,
            slicer_area=script_no_inputs_node.slicer_area,
            provenance_spec=script(
                ScriptCodeOperation(label="Use file", code="derived = valid_file"),
                start_label="Run script",
                active_name="derived",
                script_inputs=(valid_file_input,),
            ),
        )
        assert lineage._node_reload_unavailable_reason(script_file_input_node) is None

        with monkeypatch.context() as patch:
            patch.setattr(
                manager,
                "_node_for_target",
                lambda _target: (_ for _ in ()).throw(KeyError("missing")),
            )
            assert manager._reload_unavailable_reason_for_target(0)
        with monkeypatch.context() as patch:
            patch.setattr(
                manager, "_node_for_target", lambda uid: types.SimpleNamespace(uid=uid)
            )
            patch.setattr(
                manager._lineage_controller,
                "_reload_target_for_child",
                lambda _uid: 0,
            )
            assert manager._reload_unavailable_reason_for_target("child") is None
            patch.setattr(
                manager._lineage_controller,
                "_reload_target_for_child",
                lambda _uid: None,
            )
            patch.setattr(
                manager._lineage_controller,
                "_reload_unavailable_reason_for_child",
                lambda _uid: "child reason",
            )
            assert manager._reload_unavailable_reason_for_target("child")

        old_parent_uid = "saved-parent"
        derived_wrapper.set_displayed_provenance(
            script(
                ScriptCodeOperation(label="Copy", code="derived = data_0"),
                start_label="Run script",
                active_name="derived",
                script_inputs=(
                    ScriptInput(
                        name="data_0",
                        label="Saved parent",
                        node_uid=old_parent_uid,
                        node_snapshot_token=saved_marker,
                    ),
                ),
            )
        )
        manager._lineage_controller._rebase_loaded_workspace_dependency_refs(
            {old_parent_uid: 0, derived_wrapper.uid: 2, "missing": "missing"}
        )
        rebased_spec = derived_wrapper.provenance_spec
        assert rebased_spec is not None
        assert (
            rebased_spec.script_inputs[0].node_uid
            == manager._tool_graph.root_wrappers[0].uid
        )


def test_manager_reload_self_replacement_uses_recorded_source(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
        name="source",
    )
    path = tmp_path / "source.nc"
    data.to_netcdf(path)
    file_spec = file_load(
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

    with manager_context() as manager:
        manager.show()
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        wrapper = manager._tool_graph.root_wrappers[0]
        wrapper.set_detached_provenance(file_spec, replay_source_data=None)

        tools = manager_console.ToolsNamespace(manager)
        tool = tools[0]
        assert tool is not None
        tool.replace(tool + 1.0)
        expected = data + 1.0
        xr.testing.assert_identical(manager.get_imagetool(0).slicer_area.data, expected)

        manager.tree_view.deselect_all()
        select_tools(manager, [0])
        manager._update_actions()
        assert manager.reload_action.isVisible()
        assert manager.reload_action.isEnabled()

        manager.reload_selected()

        xr.testing.assert_identical(manager.get_imagetool(0).slicer_area.data, expected)
        rebuilt_spec = wrapper.provenance_spec
        assert rebuilt_spec is not None
        assert rebuilt_spec.script_inputs[0].node_uid is None
        assert rebuilt_spec.script_inputs[0].node_snapshot_token is None
        graph = manager._operations.graph
        original = graph.revision(_console_application(manager, 0).inputs[0][1])
        assert original.producer.source.path == str(path)
        assert not graph.followed_entries(wrapper.uid)


def test_manager_reload_raw_self_replacement_uses_captured_input(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    unavailable_reasons = _record_reload_unavailable_dialog(monkeypatch)
    data = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )

    with manager_context() as manager:
        manager.show()
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tools = manager_console.ToolsNamespace(manager)
        tool = tools[0]
        assert tool is not None
        tool.data = tool + 1.0
        expected = data + 1.0
        xr.testing.assert_identical(manager.get_imagetool(0).slicer_area.data, expected)

        wrapper = manager._tool_graph.root_wrappers[0]
        captured = wrapper.provenance_spec.script_inputs[0]
        assert captured.revision_id is not None
        assert captured.provenance_spec is None
        assert captured.node_uid is None
        assert captured.node_snapshot_token is None
        assert wrapper.replay_source_data is None
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(captured.revision_id), data
        )
        manager.tree_view.deselect_all()
        select_tools(manager, [0])
        manager._update_actions()
        assert manager._lineage_controller._node_can_reload_script_inputs(wrapper)
        assert not manager.reload_action.isVisible()

        manager.reload_selected()

        assert not unavailable_reasons
        xr.testing.assert_identical(manager.get_imagetool(0).slicer_area.data, expected)


def test_unavailable_replay_code_details_lists_unique_labels_and_fallback() -> None:
    manager = types.SimpleNamespace()
    manager._operations = _ManagedOperations(manager)
    controller = _DetailsPanelController(manager)
    start_entry = DerivationEntry("Start from data", None, False)
    unavailable_entry = DerivationEntry("Opaque step", None, False)

    details = controller._unavailable_replay_code_details(
        types.SimpleNamespace(
            uid="unrecorded",
            derivation_display_rows=tuple(
                _ProvenanceDisplayRow(entry)
                for entry in (start_entry, unavailable_entry, unavailable_entry)
            ),
            displayed_provenance_spec=None,
            passive_displayed_provenance_spec=None,
        )
    )
    assert details.count("Opaque step") == 1

    fallback = controller._unavailable_replay_code_details(
        types.SimpleNamespace(
            uid="unrecorded",
            derivation_display_rows=(_ProvenanceDisplayRow(start_entry),),
            displayed_provenance_spec=None,
            passive_displayed_provenance_spec=None,
        )
    )
    assert fallback

    no_spec_node = types.SimpleNamespace(
        uid="unrecorded",
        derivation_display_rows=tuple(
            _ProvenanceDisplayRow(entry) for entry in (start_entry, unavailable_entry)
        ),
        displayed_provenance_spec=None,
        passive_displayed_provenance_spec=None,
    )
    assert controller._unavailable_replay_code_traceback(no_spec_node) is None
    dialog_details = controller._unavailable_replay_code_dialog_details(no_spec_node)
    assert "Opaque step" in dialog_details
    assert "Traceback" not in dialog_details


def test_unavailable_replay_code_traceback_ignores_successful_emit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(_DetailsPanelController)
    spec = types.SimpleNamespace(
        kind="script",
        operations=(object(),),
        active_name="derived",
    )
    node = types.SimpleNamespace(displayed_provenance_spec=spec)
    calls: list[tuple[typing.Any, str]] = []

    monkeypatch.setattr(
        manager_details_panel,
        "compile_replay_graph",
        lambda received_spec, *, display: ("graph", received_spec, display),
    )

    def _emit_replay_code(graph, *, output_name: str) -> str:
        calls.append((graph, output_name))
        return "derived = data"

    monkeypatch.setattr(
        manager_details_panel,
        "emit_replay_code",
        _emit_replay_code,
    )

    assert controller._unavailable_replay_code_traceback(node) is None
    assert calls == [(("graph", spec, True), "derived")]


def test_manager_reload_data_explains_non_replayable_script_provenance(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    dialogs: list[erlab.interactive.utils.MessageDialog] = []

    class _RecordingMessageDialog(erlab.interactive.utils.MessageDialog):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            dialogs.append(self)

        def exec(self) -> int:
            return int(QtWidgets.QDialog.DialogCode.Accepted)

    monkeypatch.setattr(
        erlab.interactive.utils,
        "MessageDialog",
        _RecordingMessageDialog,
    )

    with manager_context() as manager:
        manager.show()
        itool(data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        wrapper = manager._tool_graph.root_wrappers[0]
        wrapper.set_detached_provenance(
            script(
                ScriptCodeOperation(
                    label="Run opaque code",
                    code=None,
                    copyable=False,
                ),
                start_label="Run opaque code",
                active_name="derived",
                script_inputs=(
                    manager._lineage_controller._script_input_for_node(
                        wrapper, detached_input_uid=wrapper.uid
                    ),
                ),
            ),
            replay_source_data=None,
        )

        manager.tree_view.deselect_all()
        select_tools(manager, [0])
        manager._update_actions()

        assert not manager.reload_action.isVisible()
        copied: list[str] = []
        monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
        manager._set_metadata_node(wrapper)
        manager._copy_full_derivation_code()
        assert not copied
        assert len(dialogs) == 1
        assert dialogs[0].windowTitle() == "Replay Code Unavailable"
        assert dialogs[0].text()
        assert dialogs[0].informativeText()
        details = dialogs[0].detailedText()
        assert "Run opaque code" in details
        assert "ReplayGraphError" in details
        assert "non-replayable code" in details


def test_manager_console_replacement_updates_provenance_and_descendants(
    monkeypatch,
    tmp_path,
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data0 = xr.DataArray(
        np.arange(25, dtype=float).reshape(5, 5),
        dims=("x", "y"),
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    data1 = data0.assign_coords(time=("x", np.linspace(10.0, 50.0, 5)))

    with manager_context() as manager:
        manager.show()

        itool([data0, data1], manager=True)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)

        parent_tool = manager.get_imagetool(0)
        parent_tool.slicer_area.images[0].open_in_dtool()
        qtbot.wait_until(
            lambda: len(manager._tool_graph.root_wrappers[0]._childtools) == 1,
            timeout=5000,
        )
        child = next(iter(manager._tool_graph.root_wrappers[0]._childtools.values()))

        manager.toggle_console()
        qtbot.wait_until(manager.console.isVisible, timeout=5000)

        manager.console._console_widget.execute(
            "tools[0].replace(tools[0].assign_coords(time=tools[1].time))"
        )
        qtbot.wait_until(lambda: child.source_state == "stale", timeout=5000)

        xr.testing.assert_identical(
            manager.get_imagetool(0).slicer_area.data,
            data0.assign_coords(time=data1.time),
        )
        provenance = manager._tool_graph.root_wrappers[0].provenance_spec
        assert provenance is not None
        assert manager._tool_graph.root_wrappers[0].source_spec is None
        graph = manager._operations.graph
        target, source = (manager._node_for_target(i).uid for i in (0, 1))
        assert graph.followed_entries(target) == {source}
        application = _console_application(manager, 0)
        assert application.operation.op == "assign_coord_from_input"
        assert (
            graph.revision(application.inputs[1][1]).producer.operation.op
            == "select_coord"
        )
        expected = data0.assign_coords(time=data1.time)
        xr.testing.assert_identical(
            _replay_console_result(monkeypatch, manager, 0), expected
        )

        workspace = manager._workspace_controller
        path = tmp_path / "console-coordinate.itws"
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        tools = manager_console.ToolsNamespace(manager)
        updated = data1.assign_coords(time=data1.time + 10)
        tools[1].replace(updated)
        assert manager._operations.graph.is_stale(target)
        assert manager._operations.update(target)
        xr.testing.assert_identical(
            tools[0].data, data0.assign_coords(time=updated.time)
        )

        manager.console._console_widget.shutdown_kernel()
        InteractiveShell.clear_instance()


def test_console_records_scalar_missing_values(console_source, monkeypatch):
    manager, tools, scan = console_source
    scan = scan.where(scan > 2)
    tools[0].replace(scan)
    tools.itool(tools[0].fillna(0), manager=True, execute=False)
    assert _console_application(manager, 1).operation.op == "fillna"
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 1), scan.fillna(0)
    )


def test_many_console_inputs_leave_the_calculation_visible(
    console_source, qtbot, monkeypatch
):
    from tests.interactive.imagetool.manager.helpers import legacy_script_provenance

    manager, tools, scan = console_source
    for i in range(1, 6):
        manager.add_imagetool(itool(scan + i, manager=False, execute=False), show=False)
    names = tuple(f"scan_{i}" for i in range(6))
    spec = legacy_script_provenance(
        manager,
        tuple(range(6)),
        operation_label="Average scans",
        operation_code=f"derived = ({' + '.join(names)}) / 6",
        input_names=names,
    )
    manager.add_imagetool(
        itool(scan + 2.5, manager=False, execute=False),
        show=False,
        provenance_spec=spec,
    )
    result = manager._node_for_target(6)
    manager._set_metadata_node(result)
    page = manager.metadata_provenance_page
    assert page.steps.topLevelItemCount() == 1
    assert page.steps.topLevelItem(0).data(1, QtCore.Qt.ItemDataRole.AccessibleTextRole)
    tools[5].replace(scan + 10)
    manager._flush_idle_work(force=True)
    manager._set_metadata_node(result)
    assert page.sources.text().count("<br>") <= 1
    assert names[-1] in page.sources.text()
    assert not page.update_button.isHidden()
    assert page.steps.topLevelItemCount() == 2
    previous = page.steps.topLevelItem(0)
    assert previous.childIndicatorPolicy() != (
        QtWidgets.QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator
    )
    assert previous.data(1, QtCore.Qt.ItemDataRole.AccessibleTextRole) == "Open copy"

    def choose_source(accept):
        menu = QtWidgets.QApplication.activePopupWidget()
        assert isinstance(menu, QtWidgets.QMenu)
        try:
            actions = menu.actions()
            assert len(actions) == len(names)
            assert names[-1] in actions[-1].text()
            if accept:
                qtbot.mouseClick(
                    menu,
                    QtCore.Qt.MouseButton.LeftButton,
                    pos=menu.actionGeometry(actions[-1]).center(),
                )
        finally:
            menu.close()

    revealed = []
    monkeypatch.setattr(manager, "reveal_nodes", revealed.append)
    QtCore.QTimer.singleShot(0, lambda: choose_source(False))
    page.sources.linkActivated.emit("inputs:recorded")
    assert not revealed
    QtCore.QTimer.singleShot(0, lambda: choose_source(True))
    page.sources.linkActivated.emit("inputs:recorded")
    assert revealed == [(manager._node_for_target(5).uid,)]


def test_console_inspector_local_steps_and_recorded_source(
    console_source, qtbot, accept_dialog
):
    manager, tools, scan = console_source
    tools.itool(tools[0].fillna(0), manager=True, execute=False)
    tools.itool((-tools[1]).clip(min=0.0), manager=True, execute=False)
    parent = manager._node_for_target(1)
    child = manager._node_for_target(2)
    graph = manager._operations.graph
    manager.show()
    select_tools(manager, [2])
    manager._set_metadata_node(child)
    page = manager.metadata_provenance_page
    manager.inspector_tabs.setCurrentWidget(page)
    tree = manager.metadata_derivation_list
    assert page.update_button.isHidden()
    assert not page.auto_check.isHidden()
    assert graph.current_revision(parent.uid)[:8] not in page.sources.text()
    assert tree.topLevelItemCount() == 3
    earlier, negate, clip = (tree.topLevelItem(i) for i in range(3))
    assert earlier.childCount() == 0
    assert [negate.text(0), clip.text(0)] == ["Negate", "Clip"]
    assert clip.data(1, QtCore.Qt.ItemDataRole.AccessibleTextRole) == "Edit code…"
    earlier.setExpanded(True)
    assert earlier.childCount() == 1
    assert earlier.child(0).text(0) == "Fill missing values"
    earlier.setExpanded(False)

    def edit(dialog):
        assert dialog.code_edit.toPlainText() == "data.clip(min=0.0)"
        dialog.code_edit.setPlainText("data.clip(min=-2)")

    qtbot.wait_until(tree.isVisible)
    tree.scrollToItem(clip)
    index = tree.indexFromItem(clip, 1)
    qtbot.wait_until(
        lambda: tree.viewport().rect().contains(tree.visualRect(index).center())
    )
    action = tree.visualRect(index)
    accept_dialog(
        lambda: qtbot.mouseClick(
            tree.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=action.center()
        ),
        pre_call=edit,
    )
    xr.testing.assert_identical(tools[2].data, (-scan).clip(min=-2))
    assert graph.live_sources(child.uid) == (parent.uid,)
    page.sources.linkActivated.emit(parent.uid)
    assert manager._selected_imagetool_targets() == [1]


@pytest.mark.parametrize("step", [0, 1])
def test_console_edit_individual_expression(
    console_source, monkeypatch, accept_dialog, step
):
    manager, tools, scan = console_source
    tools.itool((-tools[0]).clip(min=0.0), manager=True, execute=False)
    node = manager._node_for_target(1)
    graph = manager._operations.graph
    manager._set_metadata_node(node)
    owner = manager._provenance_edit_controller
    steps = [
        row
        for row in manager._details_panel._current_derivation_display_rows(node)
        if row.application_id
    ]
    assert len(steps) == 2
    row = steps[step]
    assert owner.can_edit_row(row)[0]
    before = graph.current_revision(node.uid)

    def edit(dialog):
        assert dialog.code_edit.toPlainText() == (
            "-data" if step == 0 else "data.clip(min=0.0)"
        )
        dialog.code_edit.setPlainText(
            "data * 3" if step == 0 else "data.clip(min=-2.0)"
        )

    accept_dialog(lambda: owner.edit_row(row), pre_call=edit)
    expected = (scan * 3).clip(min=0.0) if step == 0 else (-scan).clip(min=-2.0)
    assert graph.current_revision(node.uid) != before
    assert [
        graph.revision(key).producer.operation.op
        for key in graph.reorderable_steps(node.uid)
    ] == ["arithmetic", "clip"]
    assert graph.live_sources(node.uid) == (tools[0].uid,)
    xr.testing.assert_identical(tools[1].data, expected)
    xr.testing.assert_identical(
        _replay_console_result(monkeypatch, manager, 1), expected
    )


def test_edit_code_binds_both_recorded_inputs(
    console_source, accept_dialog, monkeypatch, tmp_path
):
    import os

    manager, tools, scan = console_source
    other = scan * 2
    manager.add_imagetool(itool(other, manager=False, execute=False), show=False)
    tools.itool((tools[0] + tools[1]).clip(min=0), manager=True, execute=False)
    node = manager._node_for_target(2)
    manager._set_metadata_node(node)
    graph = manager._operations.graph

    def first_step(graph, uid):
        clip = graph.revision(graph.source_revision(uid)).producer
        return clip.inputs[0][1]

    step = first_step(graph, node.uid)
    original = graph.revision(step).producer
    row = next(
        row for row in node.derivation_display_rows if row.application_id == step
    )
    editor = manager._provenance_edit_controller
    assert editor.can_edit_row(row)[0]
    errors = []
    monkeypatch.setattr(editor, "_show_failed", lambda title, exc: errors.append(exc))
    code = "import os\nresult = (other - data / 2).assign_attrs(worker=os.getpid())"

    def edit(text):
        accept_dialog(
            lambda: editor.edit_row(row),
            pre_call=lambda dialog: dialog.code_edit.setPlainText(text),
        )

    before = graph.current_revision(node.uid)
    edit("data.missing_method()")
    assert errors
    assert graph.current_revision(node.uid) == before
    xr.testing.assert_identical(tools[2].data, (scan + other).clip(min=0))
    edit(code)
    assert len(errors) == 1, errors[-1]
    saved = graph.revision(first_step(graph, node.uid)).producer
    assert saved.inputs == original.inputs
    assert saved.operation.code == code
    assert saved.code_owner
    assert tools[2].data.attrs["worker"] != os.getpid()
    expected = (other - scan / 2).clip(min=0)
    xr.testing.assert_equal(tools[2].data, expected)
    xr.testing.assert_equal(_replay_console_result(monkeypatch, manager, 2), expected)
    with pytest.raises(PermissionError):
        saved.apply({key: graph.data(key) for _, key in saved.inputs})

    path = tmp_path / "code.itws"
    manager._workspace_controller.saving._save_workspace_document(path)
    assert manager._workspace_controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    restored = manager._node_for_target(2)
    assert graph.followed_entries(restored.uid) == {
        manager._node_for_target(i).uid for i in (0, 1)
    }
    assert (
        graph.revision(first_step(graph, restored.uid)).producer.operation.code == code
    )
    manager._data_replace([scan * 3], [0])
    assert manager._operations.update(restored.uid)
    xr.testing.assert_equal(
        restored.current_public_data(), (other - scan * 1.5).clip(min=0)
    )

    manager._set_metadata_node(restored)
    current = first_step(graph, restored.uid)
    used = graph.revision(current).producer.inputs
    row = next(
        r for r in restored.derivation_display_rows if r.application_id == current
    )

    def use_native_expression(dialog):
        assert dialog.code() == code
        dialog.code_edit.setPlainText("result = data - other")

    accept_dialog(lambda: editor.edit_row(row), pre_call=use_native_expression)
    native = graph.revision(first_step(graph, restored.uid)).producer
    assert native.operation == ArithmeticOperation(symbol="-")
    assert native.inputs == used
    assert not native.code_owner
    xr.testing.assert_equal(
        restored.current_public_data(), (scan * 3 - other).clip(min=0)
    )


def test_unchanged_python_editor_does_not_replay(
    console_source, monkeypatch, accept_dialog
):
    manager, tools, _ = console_source
    tools.itool(tools[0].mean("alpha"), manager=True, execute=False)
    node = manager._node_for_target(1)
    manager._set_metadata_node(node)
    graph = manager._operations.graph
    key = graph.current_revision(node.uid)
    row = next(row for row in node.derivation_display_rows if row.application_id == key)
    editor = manager._provenance_edit_controller
    assert editor.can_edit_row(row)[0]

    def fail(*args, **kwargs):
        pytest.fail("An unchanged step should not resolve or evaluate any input.")

    monkeypatch.setattr(graph, "change_history", fail)
    monkeypatch.setattr(graph, "data", fail)
    monkeypatch.setattr(
        manager._workspace_controller, "issue_code_execution_capability", fail
    )
    accept_dialog(lambda: editor.edit_row(row))
    assert graph.current_revision(node.uid) == key


def test_edit_shared_expression_uses_each_selected_owners_input(
    console_source, monkeypatch, accept_dialog
):
    manager, tools, scan = console_source
    manager.add_imagetool(itool(scan + 2, manager=False, execute=False), show=False)
    for index in (0, 1):
        tools.itool(-tools[index], manager=True, execute=False)
    select_tools(manager, [2, 3])
    graph = manager._operations.graph
    targets = []
    for index in (2, 3):
        node = manager._node_for_target(index)
        key = graph.current_revision(node.uid)
        row = next(r for r in node.derivation_display_rows if r.application_id == key)
        targets.append((node.uid, row))
    editor = manager._provenance_edit_controller
    assert editor.can_edit_rows(targets)[0]
    errors = []
    monkeypatch.setattr(editor, "_show_failed", lambda title, exc: errors.append(exc))
    accept_dialog(
        lambda: editor.edit_rows(targets),
        pre_call=lambda dialog: dialog.code_edit.setPlainText("data**2 + 7"),
    )
    assert not errors
    for index, data in enumerate((scan, scan + 2)):
        xr.testing.assert_equal(tools[index + 2].data, data**2 + 7)
        uid = targets[index][0]
        assert graph.followed_entries(uid) == {manager._node_for_target(index).uid}


@pytest.mark.parametrize("route", ["menu", "badge", "panel", "auto"])
def test_root_update_uses_loaded_input(console_source, qtbot, accept_dialog, route):
    manager, tools, scan = console_source
    manager.show()
    tools.itool(-tools[0], manager=True, execute=False)
    result = manager._node_for_target(1)
    graph = manager._operations.graph
    tools[0].replace(scan + 5)
    manager.tree_view.clearSelection()
    select_tools(manager, [1])
    manager._update_info()
    manager._update_actions()
    page = manager.metadata_provenance_page
    assert graph.is_stale(result.uid)
    assert not manager.reload_action.isVisible()
    assert manager.source_update_action.isVisible()
    assert not page.update_button.isHidden()
    if route == "panel":
        page.update_button.click()
    elif route == "auto":
        page.auto_check.click()
    else:

        def click():
            if route == "menu":
                manager.source_update_action.trigger()
            else:
                rect, _ = dependency_status_badge(manager, result.index)
                click_tree_view_pos(manager.tree_view, rect.center())

        accept_dialog(click, accept_call=lambda dialog: dialog.update_button.click())
    qtbot.wait_until(lambda: not graph.is_stale(result.uid))
    xr.testing.assert_identical(tools[1].data, -(scan + 5))
    assert graph.auto_enabled(result.uid) == (route == "auto")


def test_closed_console_source_keeps_its_data_without_update_controls(
    console_source, accept_dialog, monkeypatch
):
    manager, tools, scan = console_source
    tools.itool(-tools[0], manager=True, execute=False)
    result = manager._node_for_target(1)
    manager.remove_imagetool(0)
    manager._flush_idle_work(force=True)
    assert manager.dependency_status_for_uid(result.uid) == "missing"

    def close(dialog):
        assert dialog.auto_update_check.isHidden()
        assert dialog.save_button.isHidden()
        assert dialog.update_button.isHidden()
        dialog.cancel_button.click()

    accept_dialog(result.show_source_update_dialog, accept_call=close)
    warnings = _record_reload_unavailable_dialog(monkeypatch)
    assert not manager._lineage_controller.confirm_disk_reload([result.uid])
    assert len(warnings) == 1
    xr.testing.assert_identical(result.current_public_data(), -scan)
    xr.testing.assert_identical(_replay_console_result(monkeypatch, manager, 1), -scan)


def test_result_update_and_file_reload_are_distinct(
    qtbot, tmp_path, manager_context, accept_dialog
):
    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        manager.show()
        open_netcdf_scans(qtbot, manager, [path])
        tools = manager_console.ToolsNamespace(manager)
        tools.itool(-tools[0], manager=True, execute=False)
        result = manager._node_for_target(1)
        manager.rename_imagetool(0, "renamed")
        manager.tree_view.clearSelection()
        select_tools(manager, [1])
        manager._update_info()
        manager._update_actions()
        graph = manager._operations.graph
        assert graph.is_stale(result.uid)
        assert manager.reload_action.isVisible()
        replacement = tmp_path / "new.h5"
        (scan + 10).to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(path)
        manager.metadata_provenance_page.update_button.click()
        xr.testing.assert_identical(tools[1].data, -scan.rename("renamed"))
        current = graph.current_revision(result.uid)

        def cancel(box):
            assert path.name in box.informativeText()
            assert result.display_text in box.informativeText()
            box.reject()

        accept_dialog(manager.reload_action.trigger, accept_call=cancel)
        assert graph.current_revision(result.uid) == current
        accept_dialog(manager.reload_action.trigger)
        xr.testing.assert_identical(tools[1].data, -(scan + 10).rename("renamed"))


@pytest.mark.parametrize("owner", ["current", "changed", "closed"])
def test_recorded_steps_open_the_exact_input(console_source, owner, qtbot, tmp_path):
    manager, tools, scan = console_source
    manager.show()
    tools.itool(-tools[0], manager=True, execute=False)
    tools.itool(tools[1].clip(min=0), manager=True, execute=False)
    parent = manager._node_for_target(1)
    child = manager._node_for_target(2)
    child_uid = child.uid
    graph = manager._operations.graph
    used = graph.current_revision(parent.uid)
    displayed = graph.current_revision(child_uid)
    manager.tree_view.clearSelection()
    select_tools(manager, [2])
    manager._update_info()
    tree = manager.metadata_derivation_list
    manager.inspector_tabs.setCurrentWidget(manager.metadata_provenance_page)
    action = QtCore.Qt.ItemDataRole.AccessibleTextRole
    assert tree.topLevelItem(0).data(1, action) == "Show source"
    if owner != "current":
        tools[0].replace(scan + 10)
        assert manager._operations.update(parent.uid)
        assert graph.current_revision(parent.uid) != used
        if owner == "closed":
            manager.remove_imagetool(1)
        manager._update_info()
        assert tree.topLevelItem(0).data(1, action) == "Open copy"
    item = tree.topLevelItem(0)
    item.setExpanded(True)
    # After a change the recorded raw input also has its own Open copy action.
    inherited = item.child(item.childCount() - 1)
    assert inherited.text(0) == "Negate"
    tree.setCurrentItem(inherited)
    before = set(manager._tool_graph.nodes)
    tree.itemActivated.emit(inherited, 0)
    if owner == "current":
        qtbot.wait_until(lambda: manager._metadata_node_uid == parent.uid)
        assert set(manager._tool_graph.nodes) == before
        return
    (copy_uid,) = set(manager._tool_graph.nodes) - before
    opened = manager._node_for_target(copy_uid)
    xr.testing.assert_identical(opened.current_public_data(), -scan)
    assert graph.current_revision(copy_uid) == used
    assert graph.is_stale(copy_uid)
    assert graph.current_revision(child_uid) == displayed
    assert graph.followed_entries(copy_uid) == {manager._node_for_target(0).uid}
    manager._set_metadata_node(opened)
    step = opened.derivation_display_rows[-1]
    assert manager._provenance_edit_controller.can_edit_row(step)[0]
    path = tmp_path / "history.itws"
    workspace = manager._workspace_controller
    workspace.saving._save_workspace_document(path)
    assert workspace.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    graph = manager._operations.graph
    assert graph.current_revision(copy_uid) == used
    assert graph.is_stale(copy_uid)
    assert manager._operations.update(copy_uid)
    xr.testing.assert_identical(
        manager._node_for_target(copy_uid).current_public_data(), -(scan + 10)
    )
    assert graph.current_revision(child_uid) == displayed


def test_edit_saved_console_expression_before_denoising(
    manager_context, accept_dialog, tmp_path, monkeypatch
):
    from erlab._provenance import Follow
    from erlab._provenance._operations import (
        ChunkOperation,
        ComputeOperation,
        DenoiseOperation,
        ImageDerivativeOperation,
    )
    from erlab.analysis.image.ml import _denoise
    from tests.interactive.imagetool.manager.helpers import legacy_script_provenance

    monkeypatch.setattr(_denoise, "_load_session", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        _denoise, "_predict", lambda session, image, tta, **kwargs: image
    )
    scan = xr.DataArray(
        np.arange(64.0).reshape((8, 8)),
        coords={"alpha": np.arange(8.0), "eV": np.arange(8.0)},
    )
    scan[2, 3] = np.nan
    denoise = DenoiseOperation(resize=(8, 8), tta=True, num_threads=1)
    smooth = GaussianFilterOperation(sigma={"alpha": 1.1, "eV": 0.6})
    curve = ImageDerivativeOperation(
        method="curvature1d", kwargs={"along": "alpha", "a0": 1.0}
    )

    def process(value):
        return curve.apply(smooth.apply(denoise.apply(scan.fillna(value)).T))

    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = legacy_script_provenance(
            manager,
            (0,),
            operation_label="Evaluate console expression",
            operation_code="derived = data_0.fillna(0)",
            input_names=("data_0",),
        ).append_operations(
            denoise, ChunkOperation(chunks={"eV": 4}), ComputeOperation()
        )
        data = denoise.apply(scan.fillna(0))
        manager.add_imagetool(
            itool(data, manager=False, execute=False),
            show=False,
            provenance_spec=source,
        )
        parent = manager._node_for_target(1)
        parent.slicer_area.transpose_main_image()
        ops = manager._operations
        result = ops.submit(
            smooth,
            {"data": Follow(parent.uid)},
            then=(curve,),
            placement="replace",
            destination=parent.uid,
            output_name="derived",
        )
        tools = manager_console.ToolsNamespace(manager)
        tools.itool((-tools[1]).clip(min=0.0), manager=True, execute=False)
        workspace = manager._workspace_controller
        path = tmp_path / "history.itws"
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(result)
        manager.get_imagetool(result)
        manager._set_metadata_node(node)
        editor = manager._provenance_edit_controller
        rows = manager._details_panel._current_derivation_display_rows(node)
        rows = [row for row in rows if row.operation is not None]
        assert [row.operation.op for row in rows] == [
            "fillna",
            "denoise",
            "gaussian_filter",
            "image_derivative",
        ]
        assert all(editor.can_edit_row(row)[0] for row in rows)
        xr.testing.assert_allclose(node.current_public_data(), process(0))

        def edit(dialog):
            assert dialog.code() == "data.fillna(0)"
            dialog.code_edit.setPlainText("result = data.fillna(4)")

        accept_dialog(lambda: editor.edit_row(rows[0]), pre_call=edit)
        xr.testing.assert_allclose(node.current_public_data(), process(4))
        edited_rows = manager._details_panel._current_derivation_display_rows(node)
        fill = next(
            row for row in edited_rows if getattr(row.operation, "op", None) == "fillna"
        )
        assert fill.operation.value == 4
        assert editor.can_edit_row(fill)[0]
        recorded = editor._display_spec_for_row(node, fill)
        assert recorded.primary_input == "data_0"
        assert [op.op for op in recorded.operations] == [
            "fillna",
            "denoise",
            "chunk",
            "compute",
        ]
        child = manager._node_for_target(2)
        assert manager._operations.graph.is_stale(child.uid)
        assert manager._operations.update(child.uid)
        expected = (-process(4)).clip(min=0.0)
        xr.testing.assert_allclose(child.current_public_data(), expected)
        xr.testing.assert_allclose(
            _replay_console_result(monkeypatch, manager, 2), expected
        )
        workspace.saving._save_workspace_document(path)
        assert workspace.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        xr.testing.assert_allclose(
            manager._node_for_target(2).current_public_data(), expected
        )


@pytest.mark.parametrize("reload_child", [True, False])
def test_reload_uses_the_new_scan_dtype(
    qtbot, tmp_path, manager_context, monkeypatch, reload_child
):
    scan = xr.DataArray(
        np.full((3, 4), 2001.0, dtype="float32"), dims=("x", "y"), name="scan"
    )
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        tools = manager_console.ToolsNamespace(manager)
        tools.itool(tools[0] * 100, manager=True, execute=False)
        for dtype in ("int16", "float32"):
            replacement = tmp_path / "next.h5"
            scan.astype(dtype).to_netcdf(replacement, engine="h5netcdf")
            replacement.replace(path)
            if not reload_child:
                assert manager._operations.update(tools[0].uid, reload=True)
            assert manager._operations.update(tools[1].uid, reload=reload_child)
            expected = scan.astype(float) if dtype == "int16" else scan
            graph = manager._operations.graph
            parent = graph.data(graph.source_revision(tools[0].uid))
            assert parent.dtype == expected.dtype
            xr.testing.assert_identical(tools[1].data, expected * 100)
            copied = _replay_console_result(monkeypatch, manager, 1)
            assert copied.dtype == expected.dtype
            xr.testing.assert_identical(copied, expected * 100)


def test_edit_to_mask_normalizes_only_the_published_image(
    console_source, accept_dialog, monkeypatch, tmp_path
):
    manager, tools, scan = console_source
    tools.itool(tools[0].clip(min=0), manager=True, execute=False)
    node = manager._node_for_target(1)
    manager._set_metadata_node(node)
    graph = manager._operations.graph
    row = next(
        r
        for r in node.derivation_display_rows
        if r.application_id == graph.source_revision(node.uid)
    )
    editor = manager._provenance_edit_controller
    accept_dialog(
        lambda: editor.edit_row(row),
        pre_call=lambda dialog: dialog.code_edit.setPlainText("result = data > 3"),
    )
    mask = (scan > 3).astype(float)
    xr.testing.assert_identical(tools[1].data, mask)
    tools.itool(tools[1] + tools[1], manager=True, execute=False)
    xr.testing.assert_identical(tools[2].data, mask * 2)
    path = tmp_path / "mask.itws"
    manager._workspace_controller.saving._save_workspace_document(path)
    assert manager._workspace_controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    assert manager._operations.update(manager._node_for_target(2).uid)
    for index in (1, 2):
        replayed = _replay_console_result(monkeypatch, manager, index)
        assert replayed.dtype == np.float64
        xr.testing.assert_identical(replayed, mask * index)
