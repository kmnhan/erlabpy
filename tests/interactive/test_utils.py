import builtins
import contextlib
import enum
import importlib
import io
import json
import logging
import sys
import types
import typing
import warnings
from collections.abc import Callable, Mapping

import dask
import dask.array
import lmfit
import numpy as np
import pydantic
import pyqtgraph as pg
import pytest
import qtpy
import xarray as xr
from qtpy import PYQT6, QtCore, QtGui, QtTest, QtWidgets

import erlab.interactive._plot_state
import erlab.interactive.colors
import erlab.interactive.utils
from erlab._provenance._model import (
    FileDataSelection,
    FileLoadSource,
    FileReplayCall,
    ScriptInput,
    ToolProvenanceSpec,
    compose_full_provenance,
    file_load,
    full_data,
    script,
    selection,
)
from erlab._provenance._operations import (
    ImageToolSelectionSourceBinding,
    IselOperation,
    ModelFitOperation,
    ScriptCodeOperation,
    _ModelFitParameterSpec,
)
from erlab.interactive import _persistence_constants
from erlab.interactive._code_trust import (
    create_entry,
    create_manifest,
    execution_capability_allows,
    issue_local_edit_capability,
    new_document_trust,
    untrusted_document_trust,
)
from erlab.interactive._code_trust._api import _document_trust_after_save
from erlab.interactive._file_loaders import (
    BUILTIN_FILE_LOADER_SPECS,
    builtin_file_loader_for_id,
    builtin_file_loader_for_name_filter,
)
from erlab.interactive.imagetool import ImageTool
from erlab.interactive.imagetool._provenance._execution import rebuild_script_inputs
from erlab.interactive.imagetool._provenance._trust import (
    provenance_operation_code_trust_entries,
)
from erlab.interactive.imagetool.manager._dependency import _ManagerDependencyTracker
from erlab.interactive.imagetool.manager._modelview import (
    _FIGURE_SOURCE_MIME,
    _MIME,
    _NODE_UID_ROLE,
    _TOOL_TYPE_ROLE,
    _ImageToolWrapperItemModel,
)
from erlab.interactive.imagetool.manager._node_change import _ManagedNodeChange
from erlab.interactive.imagetool.manager._operation_graph import _ManagedOperations
from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevisionStore
from erlab.interactive.imagetool.manager._tool_graph import _ManagerToolGraph
from erlab.interactive.imagetool.manager._workspace._state import _ManagerWorkspaceState
from erlab.interactive.imagetool.manager._wrapper import (
    _ImageToolWrapper,
    _ManagedWindowNode,
)
from erlab.interactive.utils import (
    ChunkEditDialog,
    IconActionButton,
    IdentifierValidator,
    MessageDialog,
    PythonCodeEditor,
    PythonHighlighter,
    SingleLinePlainTextEdit,
    activate_window,
    array_rect,
    generate_code,
    load_fit_ui,
    load_ui,
    qt_is_valid,
    save_fit_ui,
    single_shot,
    xImageItem,
)


def _exec_generated_code(
    code: str, namespace: dict[str, typing.Any]
) -> dict[str, typing.Any]:
    output = {"__builtins__": vars(builtins), **namespace}
    exec(code, output, output)  # noqa: S102
    return output


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
@pytest.mark.parametrize("state", ["hidden", "minimized", "maximized", "fullscreen"])
def test_activate_window_restores_window(qtbot, monkeypatch, platform, state) -> None:
    window = QtWidgets.QWidget()
    qtbot.addWidget(window)
    window.setGeometry(120, 140, 320, 240)
    if state == "maximized":
        window.showMaximized()
        window.showMinimized()
    elif state == "fullscreen":
        window.showFullScreen()
        window.showMinimized()
    elif state == "minimized":
        window.showMinimized()
    else:
        window.show()
        window.hide()
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", platform)

    activate_window(window)

    assert window.isVisible()
    assert not window.isMinimized()
    assert window.isMaximized() is (state == "maximized")
    assert window.isFullScreen() is (state == "fullscreen")


def test_activate_window_windows_workaround_preserves_window(
    qtbot, monkeypatch
) -> None:
    window = QtWidgets.QWidget()
    qtbot.addWidget(window)
    window.setGeometry(120, 140, 320, 240)
    window.show()
    window.hide()
    flags = window.windowFlags()
    geometry = window.geometry()
    transitions: list[QtCore.Qt.WindowType] = []
    set_flags = window.setWindowFlags

    def track_flags(value) -> None:
        transitions.append(value)
        set_flags(value)

    monkeypatch.setattr(window, "setWindowFlags", track_flags)
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "win32")

    activate_window(window)

    assert transitions == [flags | QtCore.Qt.WindowType.WindowStaysOnTopHint, flags]
    assert window.windowFlags() == flags
    assert window.geometry() == geometry
    assert window.isVisible()


@pytest.mark.parametrize("window_state", ["new", "native-created", "topmost"])
def test_activate_window_skips_unnecessary_windows_workaround(
    qtbot, monkeypatch, window_state
) -> None:
    window = QtWidgets.QWidget()
    qtbot.addWidget(window)
    already_topmost = window_state == "topmost"
    if already_topmost:
        window.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint)
        window.show()
        window.hide()
    elif window_state == "native-created":
        window.winId()
        assert window.windowHandle() is not None
    else:
        assert window.windowHandle() is None
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "win32")
    monkeypatch.setattr(
        window,
        "setWindowFlags",
        lambda _flags: pytest.fail("this window needs no flag changes"),
    )

    activate_window(window)

    assert window.isVisible()
    assert (
        bool(window.windowFlags() & QtCore.Qt.WindowType.WindowStaysOnTopHint)
        is already_topmost
    )


@pytest.mark.parametrize("minimized", [False, True])
def test_activate_window_without_show_preserves_visibility(
    qtbot, monkeypatch, minimized
) -> None:
    window = QtWidgets.QWidget()
    qtbot.addWidget(window)
    if minimized:
        window.showMinimized()
    else:
        window.show()
        window.hide()
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "win32")
    monkeypatch.setattr(
        window,
        "setWindowFlags",
        lambda _flags: pytest.fail("activation alone must not change window flags"),
    )

    activate_window(window, show=False)

    assert window.isVisible() is minimized
    assert window.isMinimized() is minimized


def test_activate_window_ignores_missing_and_deleted_windows(qtbot) -> None:
    window = QtWidgets.QWidget()
    window.deleteLater()
    qtbot.wait_until(lambda: not qt_is_valid(window))

    activate_window(None)
    activate_window(window)


@pytest.mark.parametrize(
    ("override", "configured_size", "expected"),
    [
        (0, None, 0),
        (0, 0, 0),
        (0, 1048576, 1048576),
        (0, "0x1000000", 16777216),
        (2097152, "0x1000000", 2097152),
    ],
)
def test_python_thread_stack_size(
    monkeypatch, override: int, configured_size: str | int | None, expected: int
) -> None:
    monkeypatch.setattr("threading.stack_size", lambda: override)
    monkeypatch.setattr(
        "sysconfig.get_config_var", {"THREAD_STACK_SIZE": configured_size}.get
    )

    assert erlab.interactive.utils._python_thread_stack_size() == expected


@pytest.mark.parametrize(
    "order",
    [(0, 1, 2), (1, 2, 0), (2, 0, 1)],
)
def test_file_loaders_prefers_most_general(
    monkeypatch,
    order: tuple[int, int, int],
) -> None:
    name_filter = "Test files (*.test)"

    class BaseLoader:
        @property
        def file_dialog_methods(self):
            return {name_filter: (self.load, {})}

        def load(self) -> None:
            pass

    class FirstLoader(BaseLoader):
        pass

    class SecondLoader(BaseLoader):
        pass

    loaders = [
        ("base", BaseLoader()),
        ("first", FirstLoader()),
        ("second", SecondLoader()),
    ]
    registry = dict(loaders[index] for index in order)
    monkeypatch.setattr(erlab.io, "loaders", registry)

    func, kwargs = erlab.interactive.utils.file_loaders()[name_filter]

    assert func.__self__ is registry["base"]
    assert kwargs == {}


def test_file_loaders_rejects_ambiguous_filter(monkeypatch) -> None:
    name_filter = "Test files (*.test)"

    class BaseLoader:
        @property
        def file_dialog_methods(self):
            return {name_filter: (self.load, {})}

        def load(self) -> None:
            pass

    class FirstLoader(BaseLoader):
        pass

    class SecondLoader(BaseLoader):
        pass

    monkeypatch.setattr(
        erlab.io,
        "loaders",
        {"first": FirstLoader(), "second": SecondLoader()},
    )

    with pytest.raises(ValueError, match="Conflicting file dialog filter"):
        erlab.interactive.utils.file_loaders()


def test_file_loaders_resolve_da30_filter_to_da30() -> None:
    da30_loader = erlab.io.loaders["da30"]
    name_filter = next(iter(da30_loader.file_dialog_methods))

    for loader_name in ("esm", "kriss"):
        assert name_filter in erlab.io.loaders[loader_name].file_dialog_methods

    func, _ = erlab.interactive.utils.file_loaders()[name_filter]

    assert func.__self__ is da30_loader


def test_file_loaders_hide_disabled_plugins() -> None:
    da30_loader = erlab.io.loaders["da30"]
    name_filter = next(iter(da30_loader.file_dialog_methods))
    erlab.interactive.options["io/disabled_loaders"] = ["da30", "missing-plugin"]

    valid_loaders = erlab.interactive.utils.file_loaders()

    assert name_filter not in valid_loaders
    assert erlab.io.loaders["da30"] is da30_loader
    assert (
        erlab.interactive.utils.file_loaders(include_disabled=True)[name_filter][
            0
        ].__self__
        is da30_loader
    )
    for spec in BUILTIN_FILE_LOADER_SPECS:
        if spec.file_dialog:
            assert spec.name_filter in valid_loaders
    assert all(
        getattr(getattr(func, "__self__", None), "name", None) != "da30"
        for func, _ in valid_loaders.values()
    )

    erlab.interactive.options["io/disabled_loaders"] = []

    assert erlab.interactive.utils.file_loaders()[name_filter][0].__self__ is (
        da30_loader
    )


def test_file_loaders_keep_enabled_child_filters(monkeypatch) -> None:
    shared_filter = "Shared (*.test)"

    class BaseLoader:
        @property
        def file_dialog_methods(self):
            return {shared_filter: (self.load, {})}

        def load(self) -> None:
            pass

    class FirstLoader(BaseLoader):
        @property
        def file_dialog_methods(self):
            return super().file_dialog_methods | {"First (*.first)": (self.load, {})}

    class SecondLoader(BaseLoader):
        @property
        def file_dialog_methods(self):
            return super().file_dialog_methods | {"Second (*.second)": (self.load, {})}

    loaders = {
        "base": BaseLoader(),
        "first": FirstLoader(),
        "second": SecondLoader(),
    }
    monkeypatch.setattr(erlab.io, "loaders", loaders)
    erlab.interactive.options["io/disabled_loaders"] = ["base"]

    valid_loaders = erlab.interactive.utils.file_loaders()

    assert shared_filter not in valid_loaders
    assert valid_loaders["First (*.first)"][0].__self__ is loaders["first"]
    assert valid_loaders["Second (*.second)"][0].__self__ is loaders["second"]

    monkeypatch.setattr(
        erlab.io, "loaders", {"first": loaders["first"], "second": loaders["second"]}
    )
    erlab.interactive.options["io/disabled_loaders"] = ["first"]

    valid_loaders = erlab.interactive.utils.file_loaders()

    assert valid_loaders[shared_filter][0].__self__ is loaders["second"]
    assert "First (*.first)" not in valid_loaders


def test_file_loaders_match_mixed_extensions() -> None:
    da30_filter = next(iter(erlab.io.loaders["da30"].file_dialog_methods))

    valid_loaders = erlab.interactive.utils.file_loaders(
        ["first_scan.pxt", "second_scan.zip"]
    )

    assert da30_filter in valid_loaders
    assert (xr.load_dataarray, {"engine": "erlab-igor"}) not in valid_loaders.values()


def test_builtin_file_loader_specs_match_file_dialog_entries() -> None:
    specs = BUILTIN_FILE_LOADER_SPECS

    assert {spec.id for spec in specs} == {
        "builtin:xarray-hdf5",
        "builtin:xarray-netcdf",
        "builtin:xarray-zarr",
        "builtin:igor-binary-wave",
        "builtin:igor-packed-experiment",
    }
    assert len({spec.name_filter for spec in specs}) == len(specs)

    valid_loaders = erlab.interactive.utils.file_loaders()
    for spec in specs:
        assert builtin_file_loader_for_id(spec.id) is spec
        assert builtin_file_loader_for_name_filter(spec.name_filter) is spec
        if not spec.file_dialog:
            assert spec.name_filter not in valid_loaders
            continue
        func, kwargs = valid_loaders[spec.name_filter]
        assert func is spec.load_func
        assert kwargs == dict(spec.default_kwargs)


class _PersistentToolState(pydantic.BaseModel):
    value: int = 0


class _PersistentTool(erlab.interactive.utils.ToolWindow[_PersistentToolState]):
    StateModel = _PersistentToolState
    tool_name = "persistent-dummy"

    def __init__(self, data: xr.DataArray) -> None:
        super().__init__()
        self._data = data
        self._status = _PersistentToolState()

    @property
    def tool_status(self) -> _PersistentToolState:
        return self._status

    @tool_status.setter
    def tool_status(self, status: _PersistentToolState) -> None:
        self._status = status

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._data = inputs["data"]


class _TwoInputPersistentTool(_PersistentTool):
    def __init__(
        self,
        data: xr.DataArray,
        weights: xr.DataArray | None = None,
    ) -> None:
        super().__init__(data)
        self.weights = xr.zeros_like(data) if weights is None else weights
        self.result = data + self.weights
        self.update_calls = 0

    def _persistence_data_items(self) -> Mapping[str, xr.DataArray]:
        return {
            _persistence_constants.SAVED_TOOL_DATA_NAME: self._data,
            "weights": self.weights,
        }

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self.update_calls += 1
        self._data = inputs["data"]
        self.weights = inputs["weights"]
        self.result = self._data + self.weights

    def _append_persistence_payload(self, ds: xr.Dataset) -> xr.Dataset:
        return ds.assign(cached_result=self.result)

    def _restore_persistence_payload(self, ds: xr.Dataset) -> None:
        self.result = ds["cached_result"]


def _expression_fit_operation(expression: str = "2 * c0") -> ModelFitOperation:
    return ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={
            "c0": _ModelFitParameterSpec(value=0.0),
            "c1": _ModelFitParameterSpec(expr=expression),
        },
        method="leastsq",
        parameter="c0",
    )


class _FailingPersistentTool(_PersistentTool):
    @property
    def tool_status(self) -> _PersistentToolState:
        return self._status

    @tool_status.setter
    def tool_status(self, status: _PersistentToolState) -> None:
        self._status = status
        raise RuntimeError("status update failed")


class _PlotPersistentTool(_PersistentTool):
    tool_name = "plot-persistent-dummy"

    def __init__(self, data: xr.DataArray) -> None:
        super().__init__(data)
        self.graphics = pg.GraphicsLayoutWidget()
        self.setCentralWidget(self.graphics)
        self.image_plot = self.graphics.addPlot(row=0, col=0)
        self.image = xImageItem(axisOrder="row-major")
        self.image.setImage(np.asarray(data))
        self.image.set_colormap("viridis", 1.0)
        self.image_plot.addItem(self.image)
        self.colorbar = erlab.interactive.colors.BetterColorBarItem(image=self.image)
        self.graphics.addItem(self.colorbar, row=0, col=1)
        self._register_plot_appearance("data", self.colorbar)

    def replace_plot(self) -> erlab.interactive.colors.BetterColorBarItem:
        old_colorbar = self.colorbar
        self.graphics.removeItem(old_colorbar)
        self.image_plot.removeItem(self.image)
        self.image = xImageItem(axisOrder="row-major")
        self.image.setImage(np.asarray(self.tool_data))
        self.image.set_colormap("viridis", 1.0)
        self.image_plot.addItem(self.image)
        self.colorbar = erlab.interactive.colors.BetterColorBarItem(image=self.image)
        self.graphics.addItem(self.colorbar, row=0, col=1)
        self._register_plot_appearance("data", self.colorbar)
        return old_colorbar


class _DeferredInputTool(_PersistentTool):
    def __init__(self, data: xr.DataArray) -> None:
        super().__init__(data)
        self.pending_data: xr.DataArray | None = None
        self.update_calls = 0
        self.events: list[str] = []

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
        self.update_calls += 1
        self.events.append(f"update-{self.update_calls}")
        self.pending_data = inputs["data"]
        self._defer_source_refresh()
        return False

    def finish_deferred_update(self) -> None:
        if self.pending_data is None:
            raise RuntimeError("No deferred update is pending")
        self._data = self.pending_data
        self.pending_data = None
        self.finalize_source_refresh()
        self.events.append(f"cleanup-{self.update_calls}")


class _DeferredRestoreToolState(pydantic.BaseModel):
    value: int = 0


class _DeferredRestoreTool(
    erlab.interactive.utils.ToolWindow[_DeferredRestoreToolState]
):
    StateModel = _DeferredRestoreToolState
    tool_name = "deferred-dummy"
    COPY_PROVENANCE: typing.ClassVar = (
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current deferred dummy input data",
            label="Compute deferred dummy output",
            expression_method="_copy_expression",
            assign="result",
        )
    )

    class Output(enum.StrEnum):
        RESULT = "deferred-dummy.result"

    IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
        Output.RESULT: erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_result_output_data",
            provenance=erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current deferred dummy input data",
                label="Compute deferred dummy output",
                expression_method="_copy_expression",
                assign="result",
            ),
        )
    }

    def __init__(self, data: xr.DataArray) -> None:
        super().__init__()
        self._data = data
        self._status = _DeferredRestoreToolState()
        self.construct_restoring = self._dataset_restore_in_progress
        self.construct_deferred = self._should_defer_restore_work
        self.deferred_runs = 0
        self.fail_next_deferred_restore = False
        if self._dataset_restore_in_progress:
            self._run_or_defer_restore_work(
                self._run_deferred_restore_task,
                key="dummy-restore-task",
                run_on_show=True,
            )

    @property
    def tool_status(self) -> _DeferredRestoreToolState:
        return self._status

    @tool_status.setter
    def tool_status(self, status: _DeferredRestoreToolState) -> None:
        self._status = status

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._data = inputs["data"]

    def _run_deferred_restore_task(self) -> None:
        if self.fail_next_deferred_restore:
            self.fail_next_deferred_restore = False
            raise RuntimeError("deferred restore failed")
        self.deferred_runs += 1

    def _copy_expression(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del primary_input, data
        return f"data + {self.deferred_runs}"

    def _result_output_data(self) -> xr.DataArray:
        return self._data + self.deferred_runs


@pytest.fixture
def deferred_restore_tool(qtbot) -> _DeferredRestoreTool:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    restored = erlab.interactive.utils.ToolWindow.from_dataset(
        _DeferredRestoreTool(data).to_dataset(),
        _defer_restore_work=True,
    )
    qtbot.addWidget(restored)
    if not isinstance(restored, _DeferredRestoreTool):  # pragma: no cover
        raise TypeError("Expected deferred restore test tool")
    return restored


def test_tool_window_history_actions_undo_redo(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    win._reset_history_stack()

    undo_action = win.findChild(QtGui.QAction, "tool_undo_action")
    redo_action = win.findChild(QtGui.QAction, "tool_redo_action")
    assert undo_action is not None
    assert redo_action is not None
    assert not win.undoable
    assert not win.redoable
    assert not undo_action.isEnabled()
    assert not redo_action.isEnabled()
    assert undo_action.shortcut() in QtGui.QKeySequence.keyBindings(
        QtGui.QKeySequence.StandardKey.Undo
    )
    assert redo_action.shortcut() in QtGui.QKeySequence.keyBindings(
        QtGui.QKeySequence.StandardKey.Redo
    )
    assert (
        undo_action.shortcutContext()
        == QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
    )
    assert (
        redo_action.shortcutContext()
        == QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
    )

    win.tool_status = _PersistentToolState(value=1)
    win._write_state()

    assert win._history_write_pending
    assert not win.undoable
    win._flush_pending_history_write()
    assert win.undoable
    assert undo_action.isEnabled()

    win.undo()
    assert win.tool_status == _PersistentToolState(value=0)
    assert not win.undoable
    assert win.redoable
    assert redo_action.isEnabled()

    win.redo()
    assert win.tool_status == _PersistentToolState(value=1)
    assert win.undoable
    assert not win.redoable


def test_tool_window_history_shortcuts_from_child_widget(qtbot):
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    button = QtWidgets.QPushButton(win)
    win.setCentralWidget(button)
    win.show()
    win.activateWindow()
    button.setFocus()
    win._reset_history_stack()
    win.tool_status = _PersistentToolState(value=1)
    win._write_state()
    qtbot.wait_until(lambda: win.undo_action.isEnabled())
    QtTest.QTest.keySequence(button, win.undo_action.shortcut())
    assert win.tool_status == _PersistentToolState(value=0)
    QtTest.QTest.keySequence(button, win.redo_action.shortcut())
    assert win.tool_status == _PersistentToolState(value=1)


def test_tool_window_history_changes_emit_provenance_signal(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    win._reset_history_stack()
    provenance_changes: list[None] = []
    win.sigProvenanceChanged.connect(lambda: provenance_changes.append(None))

    win._status = _PersistentToolState(value=1)
    win._write_state()
    assert len(provenance_changes) == 1

    win.undo()
    assert len(provenance_changes) == 2

    win.redo()
    assert len(provenance_changes) == 3

    win._status = _PersistentToolState(value=2)
    win._replace_last_state()
    assert len(provenance_changes) == 4


def test_tool_window_status_setter_commits_revision_after_failure(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _FailingPersistentTool(data)
    qtbot.addWidget(win)
    initial_revision = win.provenance_revision
    provenance_changes: list[int] = []
    win.sigProvenanceChanged.connect(
        lambda: provenance_changes.append(win.provenance_revision)
    )

    with pytest.raises(RuntimeError, match="status update failed"):
        win.tool_status = _PersistentToolState(value=1)

    assert win.tool_status.value == 1
    assert win.provenance_revision == initial_revision + 1
    assert provenance_changes == [win.provenance_revision]


def test_tool_window_history_suppression_does_not_suppress_revision(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    win._reset_history_stack()
    initial_history = tuple(win._prev_states)
    initial_revision = win.provenance_revision

    with win._history_suppressed():
        win._status = _PersistentToolState(value=1)
        win._write_state()

    assert tuple(win._prev_states) == initial_history
    assert win.provenance_revision == initial_revision + 1


def test_tool_window_provenance_revision_tracks_mutation_signals(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    provenance_changes: list[int] = []
    win.sigProvenanceChanged.connect(
        lambda: provenance_changes.append(win.provenance_revision)
    )

    initial_revision = win.provenance_revision
    win.sigInfoChanged.emit()
    assert win.provenance_revision == initial_revision

    win.sigStateChanged.emit()
    win.sigDataChanged.emit()
    assert win.provenance_revision == initial_revision + 2
    assert provenance_changes == []

    with win._coalesce_provenance_changes():
        win.sigStateChanged.emit()
        win.sigDataChanged.emit()
        win._notify_provenance_changed()

    assert win.provenance_revision == initial_revision + 3
    assert provenance_changes == [initial_revision + 3]


def test_tool_window_provenance_setters_advance_revision_once(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    provenance_changes: list[int] = []
    win.sigProvenanceChanged.connect(
        lambda: provenance_changes.append(win.provenance_revision)
    )
    source_spec = full_data(IselOperation(kwargs={"x": slice(0, 2)}))
    first_snapshot = "first"
    second_snapshot = "second"
    script_input = ScriptInput(
        name="data",
        data_role="source",
        source_spec=source_spec.model_dump(mode="json"),
        node_snapshot_token=first_snapshot,
    )

    win.set_script_inputs((script_input,), primary_input="data")
    first_revision = win.provenance_revision
    win.set_script_inputs(
        (script_input.model_copy(update={"node_snapshot_token": second_snapshot}),),
        primary_input="data",
    )
    second_revision = win.provenance_revision

    assert first_revision == 1
    assert second_revision == first_revision + 1
    assert provenance_changes == [first_revision, second_revision]

    win.set_script_inputs(win.script_inputs, primary_input="data")
    assert win.provenance_revision == second_revision
    assert provenance_changes == [first_revision, second_revision]


def test_tool_window_script_input_transforms_are_defensive_copies(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    tool = _PersistentTool(data)
    qtbot.addWidget(tool)
    binding = ScriptInput(
        name="data",
        source_spec=selection(IselOperation(kwargs={"x": slice(0, 2)})).model_dump(
            mode="json"
        ),
    )
    expected = binding.model_copy(deep=True)

    tool.set_script_inputs((binding,), primary_input="data")
    assert binding.source_spec is not None
    binding.source_spec["operations"].clear()
    assert tool.script_inputs == (expected,)

    exposed = tool.script_inputs[0]
    assert exposed.source_spec is not None
    exposed.source_spec["operations"].clear()
    assert tool.script_inputs == (expected,)

    refreshed = expected.model_copy(update={"node_snapshot_token": "new"})
    assert tool._apply_inputs({"data": data}, (refreshed,))
    assert tool.script_inputs == (refreshed,)


@pytest.mark.parametrize(
    ("script_inputs", "primary_input", "error_type", "message"),
    [
        ((object(),), "data", TypeError, "ScriptInput"),
        (
            (ScriptInput(name="data"), ScriptInput(name="data")),
            "data",
            ValueError,
            "unique",
        ),
        (
            (ScriptInput(name="data"),),
            None,
            ValueError,
            "explicit primary_input",
        ),
        (
            (ScriptInput(name="data"),),
            "missing",
            ValueError,
            "must name",
        ),
        ((), "data", ValueError, "requires at least"),
    ],
)
def test_tool_window_rejects_invalid_script_input_bindings(
    qtbot,
    script_inputs: tuple[object, ...],
    primary_input: str | None,
    error_type: type[Exception],
    message: str,
) -> None:
    tool = _PersistentTool(xr.DataArray([1.0], dims="x"))
    qtbot.addWidget(tool)

    with pytest.raises(error_type, match=message):
        tool.set_script_inputs(
            typing.cast("tuple[ScriptInput, ...]", script_inputs),
            primary_input=primary_input,
        )

    assert tool.script_inputs == ()
    assert tool.primary_input is None


def test_tool_window_custom_history_cannot_skip_provenance_signal(
    qtbot, monkeypatch
) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    win._reset_history_stack()
    provenance_changes: list[None] = []
    recorded_changes: list[None] = []
    win.sigProvenanceChanged.connect(lambda: provenance_changes.append(None))
    monkeypatch.setattr(
        win,
        "_record_state_change",
        lambda: recorded_changes.append(None),
    )

    win._status = _PersistentToolState(value=1)
    win._write_state()

    assert provenance_changes == [None]
    assert recorded_changes == [None]


def test_tool_window_history_guard_edges(qtbot, monkeypatch) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    win._reset_history_stack()

    initial = win.tool_status
    win.undo()
    win.redo()
    assert win.tool_status == initial

    win._prev_states.clear()
    win.tool_status = _PersistentToolState(value=2)
    win._replace_last_state()

    assert tuple(win._prev_states) == (_PersistentToolState(value=2),)
    assert not win.undoable
    assert not win.redoable

    monkeypatch.delattr(win, "undo_action")
    monkeypatch.delattr(win, "redo_action")
    win._update_history_actions()


def test_tool_window_history_write_coalesces_burst(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    win._reset_history_stack()

    for value in (1, 2, 3):
        win.tool_status = _PersistentToolState(value=value)
        win._write_state()

    assert win._history_write_pending
    assert tuple(win._prev_states) == (_PersistentToolState(value=0),)

    assert win._flush_pending_history_write()
    assert tuple(win._prev_states) == (
        _PersistentToolState(value=0),
        _PersistentToolState(value=3),
    )


def test_tool_window_history_perf_timing_logs(qtbot, monkeypatch, caplog) -> None:
    monkeypatch.setenv("ERLAB_MANAGER_PERF_TIMING", "1")
    caplog.set_level(logging.DEBUG, logger="erlab.interactive.utils")
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    win._reset_history_stack()

    win.tool_status = _PersistentToolState(value=1)
    win._write_state()

    assert win._flush_pending_history_write()
    assert any(
        "ToolWindow history flush appended state" in record.message
        for record in caplog.records
    )


def test_tool_window_undo_flushes_pending_history_write(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    win._reset_history_stack()

    win.tool_status = _PersistentToolState(value=1)
    win._write_state()
    win.undo()

    assert not win._history_write_pending
    assert win.tool_status == _PersistentToolState(value=0)
    assert win.redoable


def test_tool_window_suppressed_history_does_not_queue_write(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    win._reset_history_stack()

    with win._history_suppressed():
        win.tool_status = _PersistentToolState(value=1)
        win._write_state()

    assert not win._history_write_pending
    assert tuple(win._prev_states) == (_PersistentToolState(value=0),)


def test_tool_window_from_dataset_starts_with_clean_history(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _PersistentTool(data)
    qtbot.addWidget(win)
    win._reset_history_stack()
    win.tool_status = _PersistentToolState(value=1)
    win._write_state()
    assert win._history_write_pending

    restored = erlab.interactive.utils.ToolWindow.from_dataset(win.to_dataset())
    qtbot.addWidget(restored)
    assert isinstance(restored, _PersistentTool)
    assert restored.tool_status == _PersistentToolState(value=1)
    assert not restored.undoable
    assert not restored.redoable

    duplicated = win.duplicate()
    qtbot.addWidget(duplicated)
    assert duplicated.tool_status == _PersistentToolState(value=1)
    assert not duplicated.undoable
    assert not duplicated.redoable


def test_tool_window_plot_appearance_roundtrip_duplicate_and_rebuild(qtbot) -> None:
    data = xr.DataArray(
        np.arange(100.0).reshape(10, 10),
        dims=("y", "x"),
        name="data",
    )
    win = _PlotPersistentTool(data)
    qtbot.addWidget(win)
    state_changes: list[None] = []
    info_changes: list[None] = []
    data_changes: list[None] = []
    win.sigStateChanged.connect(lambda: state_changes.append(None))
    win.sigInfoChanged.connect(lambda: info_changes.append(None))
    win.sigDataChanged.connect(lambda: data_changes.append(None))

    win.colorbar.set_colormap(
        "plasma",
        0.4,
        reverse=True,
        high_contrast=True,
        zero_centered=True,
    )
    win.colorbar.setSpanRegion((10.0, 60.0))

    qtbot.wait_until(lambda: len(state_changes) == 1)
    assert len(info_changes) == 1
    assert len(data_changes) == 0
    saved = win.to_dataset()
    view_state = json.loads(saved.attrs["tool_view_state"])
    assert view_state["version"] == 1
    assert set(view_state["plots"]) == {"data"}

    for restored in (
        erlab.interactive.utils.ToolWindow.from_dataset(saved),
        win.duplicate(),
    ):
        qtbot.addWidget(restored)
        assert isinstance(restored, _PlotPersistentTool)
        assert restored.colorbar.colormap_properties == {
            "cmap": "plasma",
            "gamma": pytest.approx(0.4),
            "reverse": True,
            "high_contrast": True,
            "zero_centered": True,
        }
        assert restored.colorbar.spanRegion() == pytest.approx((10.0, 60.0))

        restored.image.setImage(
            np.arange(100.0, 200.0).reshape(10, 10),
            autoLevels=True,
        )
        qtbot.wait_until(
            lambda restored=restored: (
                restored.colorbar.spanRegion() == pytest.approx((10.0, 60.0))
            )
        )

    old_colorbar = win.replace_plot()
    assert win.colorbar.colormap_properties == {
        "cmap": "plasma",
        "gamma": pytest.approx(0.4),
        "reverse": True,
        "high_contrast": True,
        "zero_centered": True,
    }
    assert win.colorbar.spanRegion() == pytest.approx((10.0, 60.0))

    old_colorbar.set_colormap("magma", 1.0)
    qtbot.wait(1)
    assert win.colorbar.colormap_properties["cmap"] == "plasma"


def test_tool_window_custom_plot_colormap_roundtrip(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="data",
    )
    win = _PlotPersistentTool(data)
    qtbot.addWidget(win)
    custom = pg.ColorMap(
        (0.0, 0.35, 1.0),
        ((5, 10, 20, 255), (60, 120, 180, 200), (250, 240, 220, 255)),
    )
    win.colorbar.set_pg_colormap(custom)

    restored = erlab.interactive.utils.ToolWindow.from_dataset(win.to_dataset())
    qtbot.addWidget(restored)
    assert isinstance(restored, _PlotPersistentTool)
    assert restored.colorbar.colormap_properties is None
    actual_positions, actual_colors = restored.image.getColorMap().getStops(
        pg.ColorMap.BYTE
    )
    expected_positions, expected_colors = custom.getStops(pg.ColorMap.BYTE)
    np.testing.assert_allclose(actual_positions, expected_positions)
    np.testing.assert_array_equal(actual_colors, expected_colors)


def test_tool_window_equal_plot_limits_roundtrip(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="data",
    )
    win = _PlotPersistentTool(data)
    qtbot.addWidget(win)
    win.colorbar.setSpanRegion((5.0, 5.0))

    saved = win.to_dataset()
    assert json.loads(saved.attrs["tool_view_state"])["plots"]["data"]["levels"] == [
        5.0,
        5.0,
    ]

    restored = erlab.interactive.utils.ToolWindow.from_dataset(saved)
    qtbot.addWidget(restored)
    assert isinstance(restored, _PlotPersistentTool)
    assert restored.colorbar.spanRegion() == pytest.approx((5.0, 5.0))
    assert restored.image.getLevels() == pytest.approx((5.0, 5.0))


@pytest.mark.parametrize("levels", [(5.0, 20.0), (5.0, 5.0)])
def test_tool_window_plot_appearance_survives_nonfinite_image_range(
    qtbot, levels: tuple[float, float]
) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="data",
    )
    win = _PlotPersistentTool(data)
    qtbot.addWidget(win)
    win.colorbar.setSpanRegion(levels)
    qtbot.wait_until(lambda: win.colorbar.spanRegion() == pytest.approx(levels))

    win.image.setImage(np.full((5, 5), np.nan), autoLevels=True)
    qtbot.wait_until(lambda: win.colorbar.spanRegion() == pytest.approx(levels))

    assert win.image.getLevels() == pytest.approx(levels)
    saved = json.loads(win.to_dataset().attrs["tool_view_state"])
    assert saved["plots"]["data"]["levels"] == list(levels)


def test_tool_window_preserves_plot_state_awaiting_registration(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="data",
    )
    saved = _PlotPersistentTool(data).to_dataset()
    view_state = json.loads(saved.attrs["tool_view_state"])
    view_state["plots"]["deferred"] = view_state["plots"]["data"]
    saved.attrs["tool_view_state"] = json.dumps(view_state)

    restored = erlab.interactive.utils.ToolWindow.from_dataset(saved)
    qtbot.addWidget(restored)
    assert isinstance(restored, _PlotPersistentTool)

    resaved = json.loads(restored.to_dataset().attrs["tool_view_state"])
    assert resaved["plots"]["deferred"] == view_state["plots"]["deferred"]


def test_tool_window_plot_registry_outlives_window_for_cleanup(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="data",
    )
    win = _PlotPersistentTool(data)
    qtbot.addWidget(win)
    registry = win._plot_state_registry
    assert registry._adapters
    assert registry.parent() is None

    win.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    qtbot.wait_until(lambda: not qt_is_valid(win), timeout=1000)
    assert registry._adapters == {}

    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    qtbot.wait_until(lambda: not qt_is_valid(registry), timeout=1000)


@pytest.mark.parametrize(
    "payload",
    [
        "{not-json",
        json.dumps({"version": 999, "plots": {}}),
        json.dumps({"version": 1, "plots": []}),
    ],
)
def test_tool_window_ignores_invalid_plot_appearance(
    qtbot, caplog, payload: str
) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="data",
    )
    saved = _PlotPersistentTool(data).to_dataset()
    saved.attrs["tool_view_state"] = payload

    with caplog.at_level(logging.WARNING, logger="erlab.interactive._plot_state"):
        restored = erlab.interactive.utils.ToolWindow.from_dataset(saved)
    qtbot.addWidget(restored)
    assert isinstance(restored, _PlotPersistentTool)
    assert restored.colorbar.colormap_properties["cmap"] == "viridis"
    assert "Ignoring invalid saved tool view state" in caplog.text


def test_tool_window_plot_appearance_skips_bad_plot_and_missing_colormap(
    qtbot, caplog
) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="data",
    )
    saved = _PlotPersistentTool(data).to_dataset()
    view_state = json.loads(saved.attrs["tool_view_state"])
    view_state["plots"]["data"] = {
        "colormap": {
            "kind": "named",
            "name": "__missing_erlab_colormap__",
            "reverse": True,
        },
        "norm": {
            "kind": "power",
            "gamma": 0.75,
            "high_contrast": True,
            "zero_centered": True,
        },
        "levels": [5.0, 20.0],
    }
    view_state["plots"]["invalid"] = {"colormap": {"kind": "gradient", "stops": []}}
    saved.attrs["tool_view_state"] = json.dumps(view_state)

    with caplog.at_level(logging.WARNING, logger="erlab.interactive._plot_state"):
        restored = erlab.interactive.utils.ToolWindow.from_dataset(saved)
    qtbot.addWidget(restored)
    assert isinstance(restored, _PlotPersistentTool)
    assert restored.colorbar.colormap_properties == {
        "cmap": "viridis",
        "gamma": pytest.approx(0.75),
        "reverse": True,
        "high_contrast": True,
        "zero_centered": True,
    }
    assert restored.colorbar.spanRegion() == pytest.approx((5.0, 20.0))
    assert "Ignoring invalid saved plot appearance for invalid" in caplog.text
    assert "__missing_erlab_colormap__" in caplog.text
    assert (
        sum(
            "__missing_erlab_colormap__" in record.getMessage()
            for record in caplog.records
        )
        == 1
    )

    caplog.clear()
    restored.image.setImage(
        np.arange(100.0, 125.0).reshape(5, 5),
        autoLevels=True,
    )
    qtbot.wait_until(
        lambda: restored.colorbar.spanRegion() == pytest.approx((5.0, 20.0))
    )
    assert restored.colorbar.colormap_properties == {
        "cmap": "viridis",
        "gamma": pytest.approx(0.75),
        "reverse": True,
        "high_contrast": True,
        "zero_centered": True,
    }
    assert "__missing_erlab_colormap__" not in caplog.text
    canonical = json.loads(restored.to_dataset().attrs["tool_view_state"])
    assert canonical["plots"]["data"]["colormap"] == {
        "kind": "named",
        "name": "viridis",
        "reverse": True,
    }


def test_tool_window_without_plot_appearance_attr_uses_defaults(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="data",
    )
    saved = _PlotPersistentTool(data).to_dataset()
    del saved.attrs["tool_view_state"]

    restored = erlab.interactive.utils.ToolWindow.from_dataset(saved)
    qtbot.addWidget(restored)
    assert isinstance(restored, _PlotPersistentTool)
    assert restored.colorbar.colormap_properties["cmap"] == "viridis"


def test_plot_appearance_validation_and_colormap_sampling(caplog) -> None:
    plot_state = erlab.interactive._plot_state

    with pytest.raises(pydantic.ValidationError):
        plot_state.GradientStopState(
            position=np.nan,
            color=(0, 0, 0, 255),
        )
    with pytest.raises(pydantic.ValidationError):
        plot_state.GradientStopState(
            position=0.5,
            color=(0, 0, 0, 256),
        )
    with pytest.raises(pydantic.ValidationError):
        plot_state.PowerNormState(gamma=np.inf)
    with pytest.raises(pydantic.ValidationError):
        plot_state.PlotAppearanceState(
            colormap=plot_state.NamedColormapState(name="viridis"),
            levels=(2.0, 1.0),
        )
    with pytest.raises(TypeError):
        plot_state._parse_tool_view_state(1)
    with pytest.raises(TypeError):
        plot_state._parse_tool_view_state("[]")

    payload = json.dumps(
        {
            "version": 1,
            "plots": {
                "": {
                    "colormap": {
                        "kind": "named",
                        "name": "viridis",
                    }
                }
            },
        }
    ).encode()
    with caplog.at_level(logging.WARNING, logger="erlab.interactive._plot_state"):
        parsed = plot_state._parse_tool_view_state(payload)
    assert parsed.plots == {}

    positions = np.linspace(0.0, 1.0, 300)
    colors = np.column_stack(
        (
            np.linspace(0, 255, 300, dtype=np.uint8),
            np.zeros(300, dtype=np.uint8),
            np.full(300, 127, dtype=np.uint8),
            np.full(300, 255, dtype=np.uint8),
        )
    )
    sampled = plot_state._sample_colormap(pg.ColorMap(positions, colors))
    assert len(sampled.stops) == 256
    assert sampled.stops[0].position == 0.0
    assert sampled.stops[-1].position == 1.0

    gradient = plot_state._gradient_state(
        {
            "mode": "unsupported",
            "ticks": [
                (1.0, (255, 255, 255, 255)),
                (0.0, (0, 0, 0, 255)),
            ],
        }
    )
    assert gradient.mode == "rgb"
    assert tuple(stop.position for stop in gradient.stops) == (0.0, 1.0)


def test_better_colorbar_plot_adapter_fallbacks(qtbot, caplog) -> None:
    plot_state = erlab.interactive._plot_state
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="data",
    )
    win = _PlotPersistentTool(data)
    qtbot.addWidget(win)
    adapter = win._plot_state_registry._adapters["data"]

    custom = pg.ColorMap(
        (0.0, 1.0),
        ((10, 20, 30, 255), (240, 230, 220, 255)),
    )
    win.colorbar.set_pg_colormap(custom)
    missing = plot_state.PlotAppearanceState(
        colormap=plot_state.NamedColormapState(
            name="__missing_erlab_colormap__",
            reverse=True,
        ),
        norm=plot_state.PowerNormState(gamma=0.75),
    )
    with caplog.at_level(logging.WARNING, logger="erlab.interactive._plot_state"):
        adapter.set_desired_state(missing)

    assert isinstance(
        adapter.desired_state.colormap,
        plot_state.GradientColormapState,
    )
    assert adapter.desired_state.norm is None

    gradient = plot_state.PlotAppearanceState(
        colormap=plot_state.GradientColormapState(
            stops=(
                plot_state.GradientStopState(
                    position=0.0,
                    color=(0, 0, 0, 255),
                ),
                plot_state.GradientStopState(
                    position=1.0,
                    color=(255, 255, 255, 255),
                ),
            )
        ),
        norm=plot_state.PowerNormState(
            gamma=0.5,
            high_contrast=True,
            zero_centered=True,
        ),
    )
    adapter.set_desired_state(gradient)
    assert win.colorbar.colormap_properties == {
        "cmap": "saved-gradient",
        "gamma": pytest.approx(0.5),
        "reverse": False,
        "high_contrast": True,
        "zero_centered": True,
    }

    adapter._target_ref = lambda: None
    assert adapter.capture() is None
    adapter.apply(gradient)


def test_histogram_plot_adapter_named_colormaps_and_level_changes(
    qtbot, caplog
) -> None:
    plot_state = erlab.interactive._plot_state
    image = pg.ImageItem(np.arange(25.0).reshape(5, 5))
    histogram = pg.HistogramLUTItem(image=image)
    changed: list[str] = []
    adapter = plot_state._HistogramLUTAdapter(
        histogram,
        changed=changed.append,
        image_changed=lambda: None,
    )

    named = plot_state.PlotAppearanceState(
        colormap=plot_state.NamedColormapState(name="plasma", reverse=True),
        levels=(2.0, 20.0),
    )
    adapter.set_desired_state(named)
    assert histogram.getLevels() == pytest.approx((2.0, 20.0))
    saved = adapter.capture()
    assert isinstance(saved.colormap, plot_state.GradientColormapState)

    positions_before, colors_before = histogram.gradient.colorMap().getStops(
        pg.ColorMap.BYTE
    )
    missing = named.model_copy(
        update={
            "colormap": plot_state.NamedColormapState(name="__missing_erlab_colormap__")
        }
    )
    with caplog.at_level(logging.WARNING, logger="erlab.interactive._plot_state"):
        adapter.apply(missing)
    positions_after, colors_after = histogram.gradient.colorMap().getStops(
        pg.ColorMap.BYTE
    )
    np.testing.assert_array_equal(positions_after, positions_before)
    np.testing.assert_array_equal(colors_after, colors_before)

    histogram.region.moving = True
    adapter._level_region_changed()
    adapter._level_change_finished()
    assert changed == ["levels"]
    adapter._level_change_finished()
    assert changed == ["levels"]

    adapter._applying = True
    adapter._level_change_start()
    adapter._applying = False
    assert not adapter._level_change_started

    adapter._target_ref = lambda: None
    assert adapter.capture() is None
    adapter.apply(named)


def test_plot_state_registry_defensive_paths(monkeypatch) -> None:
    plot_state = erlab.interactive._plot_state
    parent = QtCore.QObject()
    state_changes: list[None] = []
    info_changes: list[None] = []
    registry = plot_state.ToolPlotStateRegistry(
        parent,
        state_changed=lambda: state_changes.append(None),
        info_changed=lambda: info_changes.append(None),
    )

    assert registry.state_json() is None
    registry.restore_json(None)
    with pytest.raises(ValueError, match="non-empty"):
        registry.register("", pg.HistogramLUTItem())
    with pytest.raises(TypeError):
        registry.register("unsupported", object())

    restored = plot_state.ToolViewState(
        plots={
            "late": plot_state.PlotAppearanceState(
                colormap=plot_state.NamedColormapState(name="viridis")
            )
        }
    )
    registry.restore_json(restored.model_dump_json())
    histogram = pg.HistogramLUTItem()
    registry.register("late", histogram)
    assert "late" not in registry._restored_states

    registry._queue_change("missing", "color")
    adapter = registry._adapters["late"]
    adapter._target_ref = lambda: None
    registry._queue_change("late", "color")

    adapter.desired_state = None
    registry._pending_changes.update(("late", "missing"))
    registry._flush_pending()
    assert not state_changes
    assert not info_changes

    base_adapter = plot_state._PlotAppearanceAdapter(
        parent,
        changed=lambda _component: None,
        image_changed=lambda: None,
    )
    with pytest.raises(NotImplementedError):
        base_adapter.capture()
    with pytest.raises(NotImplementedError):
        base_adapter.apply(
            plot_state.PlotAppearanceState(
                colormap=plot_state.NamedColormapState(name="viridis")
            )
        )
    base_adapter._connect(parent, parent.destroyed, lambda: None)
    monkeypatch.setattr(erlab.interactive.utils, "qt_is_valid", lambda _obj: False)
    base_adapter.disconnect()
    assert base_adapter._connections == []


@pytest.mark.parametrize("defer", [False, True])
def test_tool_window_restore_runs_or_queues_constructor_task(
    qtbot, defer: bool
) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    saved = _DeferredRestoreTool(data).to_dataset()

    restored = erlab.interactive.utils.ToolWindow.from_dataset(
        saved,
        _defer_restore_work=defer,
    )
    qtbot.addWidget(restored)

    assert isinstance(restored, _DeferredRestoreTool)
    assert restored.construct_restoring is True
    assert restored.construct_deferred is defer
    assert restored.deferred_runs == int(not defer)
    if defer:
        assert restored._flush_restore_work(key="dummy-restore-task")
    assert restored.deferred_runs == 1


@pytest.mark.parametrize("action", ["save", "output", "copy"])
def test_tool_window_deferred_restore_flushes_before_use(
    deferred_restore_tool, monkeypatch, action: str
) -> None:
    if action == "save":
        deferred_restore_tool.to_dataset()
    elif action == "output":
        xr.testing.assert_identical(
            deferred_restore_tool.output_imagetool_data(
                _DeferredRestoreTool.Output.RESULT
            ),
            deferred_restore_tool.tool_data + 1,
        )
    else:
        monkeypatch.setattr(
            erlab.interactive.utils, "copy_to_clipboard", lambda code: code
        )
        deferred_restore_tool.copy_code()

    assert deferred_restore_tool.deferred_runs == 1


def test_tool_window_deferred_restore_flushes_on_show(
    deferred_restore_tool, qtbot
) -> None:
    deferred_restore_tool.show()
    qtbot.waitUntil(lambda: deferred_restore_tool.deferred_runs == 1, timeout=1000)


def test_tool_window_deferred_restore_is_discarded_on_close(
    deferred_restore_tool,
) -> None:
    deferred_restore_tool.close()

    assert deferred_restore_tool.deferred_runs == 0
    assert not deferred_restore_tool._flush_restore_work()


def test_tool_window_failed_deferred_restore_can_retry(deferred_restore_tool) -> None:
    deferred_restore_tool.fail_next_deferred_restore = True

    with pytest.raises(RuntimeError, match="deferred restore failed"):
        deferred_restore_tool._flush_restore_work(key="dummy-restore-task")

    assert deferred_restore_tool.deferred_runs == 0
    assert deferred_restore_tool._flush_restore_work(key="dummy-restore-task")
    assert deferred_restore_tool.deferred_runs == 1


def test_tool_window_deferred_restore_helper_edges(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims=("x",), name="data")
    win = _DeferredRestoreTool(data)
    qtbot.addWidget(win)
    win._restoring_from_dataset = True
    win._defer_restored_tool_work = True

    with pytest.raises(TypeError, match="requires a callback or key"):
        win._defer_restore_work(typing.cast("typing.Callable[[], None]", None))

    calls: list[None] = []
    win._defer_restore_work(lambda: calls.append(None), key="manual")
    assert not win._flush_restore_work(run_on_show_only=True)
    assert calls == []
    assert win._flush_restore_work(key="manual")
    assert calls == [None]

    win._discard_restore_work()

    win._flushing_restore_work = True
    try:
        assert not win._flush_restore_work()
    finally:
        win._flushing_restore_work = False


def test_tool_window_deferred_restore_flush_skips_canceled_and_replaced_work(
    qtbot,
) -> None:
    win = _DeferredRestoreTool(xr.DataArray(np.arange(3.0), dims=("x",)))
    qtbot.addWidget(win)
    win._restoring_from_dataset = True
    win._defer_restored_tool_work = True
    calls: list[str] = []

    def first() -> None:
        calls.append("first")
        win._discard_restore_work(key="canceled")
        win._deferred_restore_work["replaced"] = (
            lambda: calls.append("replacement"),
            False,
        )

    assert win._defer_restore_work(first, key="first")
    assert win._defer_restore_work(lambda: calls.append("canceled"), key="canceled")
    assert win._defer_restore_work(lambda: calls.append("stale"), key="replaced")

    assert win._flush_restore_work()

    assert calls == ["first"]
    assert tuple(win._deferred_restore_work) == ("replaced",)
    assert win._flush_restore_work()
    assert calls == ["first", "replacement"]


@pytest.fixture
def action():
    action = QtGui.QAction("Test Action")
    action.setCheckable(True)
    return action


def test_icon_action_button_initialization(qtbot, action) -> None:
    button = IconActionButton(action, on="mdi6.plus", off="mdi6.minus")
    assert button._action == action
    assert button.icon_key_on == "mdi6.plus"
    assert button.icon_key_off == "mdi6.minus"
    assert button.isCheckable()


def test_icon_action_button_set_action(qtbot, action) -> None:
    button = IconActionButton(action, on="mdi6.plus", off="mdi6.minus")
    new_action = QtGui.QAction("New Action")
    new_action.setCheckable(True)
    button.setAction(new_action)
    assert button._action == new_action


def test_icon_action_button_update_from_action(qtbot, action) -> None:
    button = IconActionButton(action, on="mdi6.plus", off="mdi6.minus")
    action.setText("Updated Action")
    action.setEnabled(False)
    action.setChecked(True)
    action.setToolTip("Updated Tooltip")
    assert not button.isEnabled()
    assert button.isChecked()
    assert button.toolTip() == "Updated Tooltip"


def test_icon_action_button_click(qtbot, action) -> None:
    button = IconActionButton(action, on="mdi6.plus", off="mdi6.minus")
    qtbot.addWidget(button)
    qtbot.mouseClick(button, QtCore.Qt.LeftButton)
    assert action.isChecked()


def _commit_spin_text(spin: erlab.interactive.utils.BetterSpinBox, text: str) -> None:
    line = spin.lineEdit()
    assert line is not None
    line.setText(text)
    spin.editingFinishedEvent()


@pytest.mark.parametrize(
    ("options", "value", "numeric_text"),
    [
        ({}, 12.34567, "12.346"),
        ({"significant": True}, 12.34567, "12.3"),
        ({"integer": True}, 12, "12"),
        ({"scientific": True}, 12.34567, "1.235e+1"),
        ({"exact_float": True}, 12.34567, "12.34567"),
        ({"exact_float": True, "scientific": True}, 12.34567, "1.234567e+1"),
    ],
)
@pytest.mark.parametrize("suffix", ["°", " eV"])
def test_better_spinbox_suffix_format_and_parse(
    qtbot, options, value, numeric_text, suffix
):
    spin = erlab.interactive.utils.BetterSpinBox(
        **options, value=value, prefix="x=", suffix=suffix
    )
    qtbot.addWidget(spin)

    rendered = "x=" + numeric_text + suffix
    assert spin.text() == rendered
    assert spin.lineEdit().text() == rendered
    assert spin.valueFromText(rendered) == float(numeric_text)
    assert spin.valueFromText(numeric_text) == float(numeric_text)
    assert spin.value() == value


@pytest.mark.parametrize("exact_float", [False, True])
@pytest.mark.parametrize("with_suffix", [False, True])
def test_better_spinbox_suffix_keyboard_commit(qtbot, exact_float, with_suffix):
    spin = erlab.interactive.utils.BetterSpinBox(
        suffix=" eV", exact_float=exact_float, trim="0"
    )
    qtbot.addWidget(spin)
    spin.show()
    line = spin.lineEdit()
    literal = "1.23456789012345"
    if with_suffix:
        line.setText(literal + " eV")
    else:
        line.selectAll()
        qtbot.keyClicks(line, literal)
    qtbot.keyClick(line, QtCore.Qt.Key.Key_Return)

    assert spin.value() == float(literal)
    assert spin.text() == (literal if exact_float else "1.235") + " eV"
    assert line.text() == spin.text()
    spin.stepBy(1)
    assert spin.value() == float(literal) + spin.singleStep()
    assert spin.valueFromText(spin.text()) == (
        spin.value() if exact_float else round(spin.value(), spin.decimals())
    )


def test_better_spinbox_suffix_changes_width_without_changing_value(qtbot):
    spin = erlab.interactive.utils.BetterSpinBox(
        minimum=-180, maximum=180, value=1.23456789
    )
    qtbot.addWidget(spin)
    width = spin.minimumWidth()
    value = spin.value()

    spin.setSuffix(" eV")
    assert spin.suffix() == " eV"
    assert spin.text().endswith(" eV")
    assert spin.minimumWidth() > width
    assert spin.value() == value

    spin.setSuffix("")
    assert spin.suffix() == ""
    assert spin.minimumWidth() == width
    assert spin.value() == value


def test_better_spinbox_width_measurement_leaves_no_child_spinboxes(qtbot):
    spin = erlab.interactive.utils.BetterSpinBox(minimum=-180, maximum=180)
    qtbot.addWidget(spin)
    spin.setSuffix("°")
    spin.setDecimals(4)

    assert spin.findChildren(QtWidgets.QAbstractSpinBox) == []


@pytest.mark.parametrize("entered", [False, True])
def test_better_spinbox_unchanged_commit_preserves_full_value(qtbot, entered):
    value = 12.346
    spin = erlab.interactive.utils.BetterSpinBox(
        significant=True, decimals=4, value=0 if entered else value, suffix=" eV"
    )
    qtbot.addWidget(spin)
    if entered:
        _commit_spin_text(spin, str(value))
    assert spin.text() == "12.35 eV"
    assert spin.value() == value

    spin.editingFinishedEvent()
    assert spin.value() == value
    assert spin.text() == "12.35 eV"


@pytest.mark.parametrize("exact_float", [False, True])
def test_better_spinbox_interpret_text_commits_pending_value(qtbot, exact_float):
    spin = erlab.interactive.utils.BetterSpinBox(
        significant=True, decimals=4, value=1.0, suffix=" eV", exact_float=exact_float
    )
    qtbot.addWidget(spin)
    spin.lineEdit().setText("12.346")

    spin.interpretText()

    assert spin.value() == 12.346
    assert spin.text() == ("12.346" if exact_float else "12.35") + " eV"
    spin.interpretText()
    assert spin.value() == 12.346


@pytest.mark.parametrize("exact_float", [False, True])
@pytest.mark.parametrize("text", ["invalid", "", "1e", "-5"])
def test_better_spinbox_interpret_text_corrects_invalid_input(qtbot, exact_float, text):
    spin = erlab.interactive.utils.BetterSpinBox(
        value=1.25, minimum=0, suffix=" eV", exact_float=exact_float, trim="0"
    )
    qtbot.addWidget(spin)
    spin.lineEdit().setText(text)

    spin.interpretText()

    assert spin.value() == 1.25
    assert spin.lineEdit().text() == spin.text()
    assert spin.valueFromText(spin.text()) == 1.25


def test_better_spinbox_exact_float_preserves_user_literal(qtbot) -> None:
    spin = erlab.interactive.utils.BetterSpinBox(decimals=3, exact_float=True, trim="0")
    qtbot.addWidget(spin)

    literal = "1.23456789012345"
    _commit_spin_text(spin, literal)

    assert spin.value() == float(literal)
    assert spin.text() == literal
    assert spin.lineEdit().text() == literal


def test_better_spinbox_exact_float_programmatic_paths_format(qtbot) -> None:
    spin = erlab.interactive.utils.BetterSpinBox(decimals=3, exact_float=True, trim="0")
    qtbot.addWidget(spin)

    _commit_spin_text(spin, "1.23456789012345")
    spin.setValue(2.34567)
    assert spin.text() == np.format_float_positional(2.34567, unique=True, trim="0")

    _commit_spin_text(spin, "1.23456789012345")
    spin.stepBy(1)
    assert spin.text() == np.format_float_positional(
        float("1.23456789012345") + spin.singleStep(),
        unique=True,
        trim="0",
    )


def test_better_spinbox_exact_float_programmatic_paths_round_trip(qtbot) -> None:
    spin = erlab.interactive.utils.BetterSpinBox(decimals=3, exact_float=True, trim="0")
    qtbot.addWidget(spin)

    value = 0.04683876037597656
    spin.setValue(value)

    assert spin.text() == "0.04683876037597656"
    assert float(spin.text()) == value


def test_better_spinbox_exact_float_scientific_programmatic_paths_format(
    qtbot,
) -> None:
    spin = erlab.interactive.utils.BetterSpinBox(
        decimals=3, exact_float=True, scientific=True, trim="0"
    )
    qtbot.addWidget(spin)

    value = 0.04683876037597656
    spin.setValue(value)

    assert spin.text() == np.format_float_scientific(
        value, unique=True, trim="0", exp_digits=1
    )
    assert float(spin.text()) == value


def test_better_spinbox_non_exact_programmatic_paths_format(qtbot) -> None:
    spin = erlab.interactive.utils.BetterSpinBox(decimals=3, trim="0")
    qtbot.addWidget(spin)

    spin.setValue(2.34567)

    assert spin.text() == np.format_float_positional(
        2.34567, precision=3, unique=False, fractional=True, trim="0"
    )


def test_better_spinbox_exact_float_invalid_input_uses_formatted_value(qtbot) -> None:
    spin = erlab.interactive.utils.BetterSpinBox(decimals=3, exact_float=True, trim="0")
    qtbot.addWidget(spin)

    literal = "1.23456789012345"
    _commit_spin_text(spin, literal)
    _commit_spin_text(spin, "not-a-number")

    assert spin.value() == float(literal)
    assert spin.text() == np.format_float_positional(
        float(literal), unique=True, trim="0"
    )


def test_better_spinbox_exact_float_fixup_uses_formatted_value(qtbot) -> None:
    spin = erlab.interactive.utils.BetterSpinBox(decimals=3, exact_float=True, trim="0")
    qtbot.addWidget(spin)

    literal = "1.23456789012345"
    _commit_spin_text(spin, literal)

    assert spin.fixup("") == np.format_float_positional(
        float(literal), unique=True, trim="0"
    )

    regular_spin = erlab.interactive.utils.BetterSpinBox(decimals=3, trim="0")
    qtbot.addWidget(regular_spin)
    assert regular_spin.fixup("") == regular_spin.text()


def test_better_spinbox_exact_float_out_of_range_formats_correction(qtbot) -> None:
    spin = erlab.interactive.utils.BetterSpinBox(
        decimals=3,
        exact_float=True,
        maximum=1.0,
        trim="0",
    )
    qtbot.addWidget(spin)

    _commit_spin_text(spin, "1.23456789012345")

    assert spin.value() == 1.0
    assert spin.text() == np.format_float_positional(1.0, unique=True, trim="0")


def test_better_spinbox_non_exact_invalid_input_raises(qtbot) -> None:
    spin = erlab.interactive.utils.BetterSpinBox(decimals=3, trim="0")
    qtbot.addWidget(spin)
    line = spin.lineEdit()
    assert line is not None

    line.setText("not-a-number")
    with pytest.raises(ValueError, match="could not convert string to float"):
        spin.editingFinishedEvent()


def test_icon_action_button_toggle(qtbot, action) -> None:
    button = IconActionButton(action, on="mdi6.plus", off="mdi6.minus")
    qtbot.addWidget(button)
    qtbot.mouseClick(button, QtCore.Qt.LeftButton)
    assert button.isChecked()
    qtbot.mouseClick(button, QtCore.Qt.LeftButton)
    assert not button.isChecked()


def test_icon_action_button_ignores_deleted_action(qtbot, action) -> None:
    button = IconActionButton(action, on="mdi6.plus", off="mdi6.minus")
    qtbot.addWidget(button)

    action.deleteLater()
    qtbot.waitUntil(lambda: not qt_is_valid(action))

    button.refresh_icons()

    assert button._action is None


def test_icon_action_button_set_action_after_deleted_action(qtbot, action) -> None:
    old_triggered: list[bool] = []
    action.triggered.connect(lambda: old_triggered.append(True))

    button = IconActionButton(action, on="mdi6.plus", off="mdi6.minus")
    qtbot.addWidget(button)

    action.deleteLater()
    qtbot.waitUntil(lambda: not qt_is_valid(action))

    new_action = QtGui.QAction("New Action")
    new_action.setCheckable(True)
    new_triggered: list[bool] = []
    new_action.triggered.connect(lambda: new_triggered.append(True))

    button.setAction(new_action)
    qtbot.mouseClick(button, QtCore.Qt.LeftButton)

    assert old_triggered == []
    assert new_triggered == [True]


@pytest.fixture
def fit_result_ds():
    rng = np.random.default_rng(1)
    xvals = np.linspace(0, 20, 100)
    yvals = 2 * np.sin(xvals) + 0.1 * rng.normal(size=xvals.shape)
    test_data = xr.DataArray(yvals, dims=["x"], coords={"x": xvals})

    def model_func(x, a, b):
        return a * np.sin(x) + b

    model = lmfit.Model(model_func, independent_vars=["x"])
    return test_data.xlm.modelfit("x", model=model, params={"a": 2, "b": 0})


def test_save_fit_ui(accept_dialog, fit_result_ds, tmp_path):
    path = tmp_path / "fit_save.h5"

    def _go_to_file(dialog: QtWidgets.QFileDialog):
        dialog.setDirectory(str(tmp_path))
        dialog.selectFile(str(path))
        focused = dialog.focusWidget()
        if isinstance(focused, QtWidgets.QLineEdit):
            focused.setText(path.name)

    def _approve_file(dialog: QtWidgets.QMessageBox):
        # A file change while the user reviews the model must not affect the result.
        path.write_bytes(b"replaced")
        (approve,) = (
            button
            for button in dialog.buttons()
            if dialog.buttonRole(button) == QtWidgets.QMessageBox.ButtonRole.AcceptRole
        )
        approve.click()

    accept_dialog(lambda: save_fit_ui(fit_result_ds), pre_call=_go_to_file)
    loaded = []
    accept_dialog(
        lambda: loaded.append(load_fit_ui()),
        chained_dialogs=2,
        pre_call=_go_to_file,
        accept_call=[None, _approve_file],
    )
    (result,) = loaded
    xr.testing.assert_identical(
        result.drop_vars("modelfit_results"),
        fit_result_ds.drop_vars("modelfit_results"),
    )
    np.testing.assert_allclose(
        result.modelfit_results.item().eval(),
        fit_result_ds.modelfit_results.item().eval(),
    )


@pytest.mark.parametrize("outcome", ["cancel", "deny", "changed", "invalid"])
def test_load_fit_ui_requires_approval_before_decode(monkeypatch, tmp_path, outcome):
    import xarray_lmfit

    utils = erlab.interactive.utils
    path = tmp_path / "selected.h5"
    if outcome == "invalid":
        path.write_bytes(b"invalid file")
    else:
        data = _fit_dataset_with_hint("expression").drop_vars("sample temperature")
        xarray_lmfit.save_fit(data, path, engine="h5netcdf")
    events = []

    def review(_parent, manifest, **_kwargs):
        events.append("review")
        if outcome == "changed":
            manifest.entries[0].context["changed"] = True
        return outcome != "deny"

    monkeypatch.setattr(QtWidgets.QFileDialog, "exec", lambda _: outcome != "cancel")
    monkeypatch.setattr(QtWidgets.QFileDialog, "selectedFiles", lambda _: [str(path)])
    monkeypatch.setattr(utils, "confirm_code_trust", review)
    monkeypatch.setattr(
        utils,
        "_deserialize_fit_dataset_blob",
        lambda _: pytest.fail("Unexpected decode"),
    )
    monkeypatch.setattr(MessageDialog, "critical", lambda *_: events.append("error"))
    assert load_fit_ui() is None
    assert events == {"cancel": [], "invalid": ["error"]}.get(outcome, ["review"])


@pytest.mark.parametrize("kind", ["builtin", "erlab", "netcdf3", "coefficients"])
def test_load_fit_ui_safe_inputs_need_no_review(monkeypatch, tmp_path, kind):
    import xarray_lmfit

    utils = erlab.interactive.utils
    path = tmp_path / "selected.nc"
    if kind == "erlab":
        data = _fit_dataset_with_hint("erlab")
        path.write_bytes(utils._serialize_fit_dataset_blob(data).tobytes())
    elif kind == "coefficients":
        data = xr.Dataset(
            {"modelfit_coefficients": ("param", [0.1, 0.2])},
            coords={"param": ["c0", "c1"]},
        )
        data.to_netcdf(path, engine="h5netcdf")
    else:
        data = _fit_dataset_with_hint("builtin").drop_vars("sample temperature")
        xarray_lmfit.save_fit(
            data, path, engine="scipy" if kind == "netcdf3" else "h5netcdf"
        )

    monkeypatch.setattr(QtWidgets.QFileDialog, "exec", lambda _: True)
    monkeypatch.setattr(QtWidgets.QFileDialog, "selectedFiles", lambda _: [str(path)])
    monkeypatch.setattr(
        utils, "confirm_code_trust", lambda *_a, **_k: pytest.fail("Unexpected review")
    )
    monkeypatch.setattr(
        MessageDialog, "critical", lambda *_: pytest.fail("Load failed")
    )
    result = load_fit_ui()
    xr.testing.assert_identical(
        result.modelfit_coefficients, data.modelfit_coefficients
    )
    if kind != "coefficients":
        np.testing.assert_allclose(
            result.modelfit_results.item().eval(), data.modelfit_results.item().eval()
        )


def test_fit_dataset_private_coord_data_name_edge_cases() -> None:
    utils = erlab.interactive.utils

    assert utils._fit_dataset_private_coord_data_name(xr.Dataset()) is None
    result_only = xr.Dataset({"modelfit_results": xr.DataArray("serialized")})
    assert utils._fit_dataset_private_coord_data_name(result_only) == "modelfit_results"


def test_empty_fit_dataset_blob_roundtrip_has_no_private_coord_data() -> None:
    utils = erlab.interactive.utils
    empty = xr.Dataset()

    blob = utils._serialize_fit_dataset_blob(empty)
    restored = utils._deserialize_fit_dataset_blob(blob)

    xr.testing.assert_identical(restored, empty)


def _fit_dataset_with_hint(kind: str = "builtin") -> xr.Dataset:
    slope, intercept = "slope", "intercept"
    if kind == "callable":

        def custom_line(x, slope=1.25, intercept=0.2):
            return slope * x + intercept

        model = lmfit.Model(custom_line, prefix="line_")
    elif kind.startswith("erlab"):
        model = erlab.analysis.fit.models.PolynomialModel(degree=1, prefix="line_")
        slope, intercept = "c1", "c0"
    else:
        model = lmfit.models.LinearModel(prefix="line_")
    model.set_param_hint(slope, value=1.25, min=0.2, max=3.0)
    if kind.endswith("expression"):
        model.set_param_hint(intercept, expr=f"2 * line_{slope}")
    params = model.make_params(**{f"line_{intercept}": 0.2})
    angles = np.linspace(-1.0, 1.0, 11)
    signal = xr.DataArray(
        model.eval(params=params, x=angles),
        dims="alpha",
        coords={"alpha": angles},
        name="edge_center",
    ).assign_coords({"sample temperature": 18.0})
    return signal.xlm.modelfit("alpha", model=model, params=params, guess=False)


@pytest.mark.parametrize("released", [False, True])
@pytest.mark.parametrize(
    "kind", ["builtin", "erlab", "expression", "erlab-expression", "callable"]
)
def test_fit_dataset_blob_preserves_model_data_and_code_boundary(kind, released):
    import xarray_lmfit

    from erlab.interactive._fit_code_trust import lmfit_result_code_entry

    dataset = _fit_dataset_with_hint(kind)
    original = dataset.modelfit_results.item()
    if released:
        buffer = io.BytesIO()
        xarray_lmfit.save_fit(dataset, buffer, engine="h5netcdf", invalid_netcdf=True)
        blob = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
        external = xarray_lmfit.load_fit(io.BytesIO(blob.tobytes()), engine="h5netcdf")
        np.testing.assert_allclose(
            external.modelfit_results.item().eval(), original.eval()
        )
    else:
        blob = erlab.interactive.utils._serialize_fit_dataset_blob(dataset)

    for _roundtrip in range(2):
        entry = lmfit_result_code_entry(
            blob, feature="test.fit-result", location="fit-result"
        )
        requires_code = (
            kind.endswith("expression")
            or kind == "callable"
            or (released and kind.startswith("erlab") and _roundtrip == 0)
        )
        assert (entry is not None) is requires_code
        restored = erlab.interactive.utils._deserialize_fit_dataset_blob(blob)
        xr.testing.assert_identical(
            restored.drop_vars("modelfit_results"),
            dataset.drop_vars("modelfit_results"),
        )
        result = restored.modelfit_results.item()
        np.testing.assert_allclose(result.eval(), original.eval())
        assert result.model.param_hints == original.model.param_hints
        assert result.params.keys() == original.params.keys()
        for name, parameter in original.params.items():
            actual = result.params[name]
            assert actual.value == pytest.approx(parameter.value)
            assert (actual.min, actual.max, actual.expr, actual.vary) == (
                parameter.min,
                parameter.max,
                parameter.expr,
                parameter.vary,
            )
        normalized = erlab.interactive.utils._normalize_fit_dataset_blob(blob)
        if kind == "callable":
            np.testing.assert_array_equal(normalized, blob)
        normalized_entry = lmfit_result_code_entry(
            normalized, feature="test.fit-result", location="fit-result"
        )
        assert (normalized_entry is not None) is (
            kind.endswith("expression") or kind == "callable"
        )
        if kind == "expression":
            assert normalized_entry.execution_identity() == entry.execution_identity()
        normalized_dataset = erlab.interactive.utils._deserialize_fit_dataset_blob(
            normalized
        )
        xr.testing.assert_identical(
            normalized_dataset.drop_vars("modelfit_results"),
            dataset.drop_vars("modelfit_results"),
        )
        blob = erlab.interactive.utils._serialize_fit_dataset_blob(restored)


@pytest.mark.parametrize("consumer", ["figure", "provenance"])
def test_builtin_fit_result_consumers_need_no_code_approval(qtbot, consumer):
    from erlab._provenance._model import parse_tool_provenance_spec
    from erlab._provenance._operations import CorrectWithEdgeOperation
    from erlab.interactive._figurecomposer import (
        FigureComposerTool,
        FigureOperationState,
        FigureSourceState,
        _rendering,
    )
    from erlab.interactive._figurecomposer._fit_sources import FigureFitSourceSnapshot
    from erlab.interactive.imagetool._provenance._trust import (
        provenance_requires_code_trust,
    )

    dataset = _fit_dataset_with_hint()
    if consumer == "figure":
        snapshot = FigureFitSourceSnapshot.from_dataset(dataset)
        tool = FigureComposerTool.from_fit_sources(
            {"edge": snapshot},
            sources=(FigureSourceState(name="edge", kind="fit"),),
            operations=(
                FigureOperationState.fit_plot(source="edge").model_copy(
                    update={"fit_numpoints": 41, "show_data": False}
                ),
            ),
        )
        qtbot.addWidget(tool)
        restored = erlab.interactive.utils.ToolWindow.from_dataset(tool.to_dataset())
        qtbot.addWidget(restored)
        assert restored._current_code_trust_manifest().entries == ()
        assert restored._code_trust_banner.isHidden()
        _rendering._render_into_figure(restored, restored.figure, sync_visible=False)
        assert not restored._operation_render_errors
        line = restored.figure.axes[0].lines[0]
        assert len(line.get_xdata()) == 41
        np.testing.assert_allclose(
            line.get_ydata(),
            dataset.modelfit_results.item().eval(x=line.get_xdata()),
        )
    else:
        spec = full_data(CorrectWithEdgeOperation(edge_fit=dataset, shift_coords=False))
        restored = parse_tool_provenance_spec(spec.model_dump(mode="json"))
        assert restored is not None
        assert not provenance_requires_code_trust(restored)
        image = xr.DataArray(
            np.tile(np.arange(13.0), (11, 1)),
            dims=("alpha", "eV"),
            coords={"alpha": dataset.alpha, "eV": np.linspace(-3.0, 3.0, 13)},
        )
        xr.testing.assert_identical(
            restored.apply(image),
            erlab.analysis.gold.correct_with_edge(image, dataset, shift_coords=False),
        )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("prefix", ["", "peak_"])
def test_fit_dataset_blob_restores_multipeak_components(nested, prefix) -> None:
    model = erlab.analysis.fit.models.MultiPeakModel(
        2, fd=True, convolve=True, name="saved peaks", prefix=prefix
    )
    if nested:
        model = lmfit.models.ConstantModel(prefix="constant_") + (
            model + lmfit.models.LinearModel(prefix="linear_")
        )
    params = model.make_params()
    for name, value in {
        "p0_center": -0.2,
        "p1_center": -0.6,
        "p0_height": 2.0,
        "p1_height": 1.0,
        "p0_width": 0.1,
        "p1_width": 0.15,
        "temp": 30.0,
        "resolution": 0.03,
    }.items():
        params[prefix + name].set(value=value)
    xvals = np.linspace(-1.0, 0.3, 81)
    result = model.fit(model.eval(params=params, x=xvals), params=params, x=xvals)
    original_components = result.eval_components(x=xvals)
    dataset = xr.Dataset(
        {"spectrum_modelfit_results": xr.DataArray([[result, result]], dims=("a", "b"))}
    )

    restored = erlab.interactive.utils._deserialize_fit_dataset_blob(
        erlab.interactive.utils._serialize_fit_dataset_blob(dataset)
    )

    assert restored.spectrum_modelfit_results.shape == (1, 2)
    for restored_result in restored.spectrum_modelfit_results.values.flat:
        components = restored_result.eval_components(x=xvals)
        assert components.keys() == original_components.keys()
        for name in components:
            np.testing.assert_allclose(components[name], original_components[name])
        np.testing.assert_allclose(restored_result.eval(x=xvals), result.eval(x=xvals))
        assert restored_result.params.valuesdict() == result.params.valuesdict()
        for name, parameter in result.params.items():
            loaded_parameter = restored_result.params[name]
            assert loaded_parameter.min == parameter.min
            assert loaded_parameter.max == parameter.max
            assert loaded_parameter.expr == parameter.expr
            assert loaded_parameter.vary == parameter.vary
        for original, loaded in zip(
            result.model.components, restored_result.model.components, strict=True
        ):
            assert loaded.name == original.name
            assert loaded.prefix == original.prefix
            assert loaded.param_hints == original.param_hints
            if isinstance(original, erlab.analysis.fit.models.MultiPeakModel):
                assert type(loaded) is erlab.analysis.fit.models.MultiPeakModel


def test_lmfit_erlab_callable_warning_filter_reemits_unrelated_warning() -> None:
    import erlab.analysis.fit.models
    from erlab.interactive._fit1d import _load_lmfit_for_ftool_restore

    model = erlab.analysis.fit.models.MultiPeakModel(
        fd=False, background="none", convolve=False
    )
    message = (
        "Could not unpack dill-encoded callable 'NotErlab', saved with Python "
        "version 3.13"
    )

    def _load():
        warnings.warn(message, UserWarning, stacklevel=2)
        return model

    with pytest.warns(UserWarning, match="NotErlab"):
        restored = _load_lmfit_for_ftool_restore(_load)

    assert restored is model


def test_lmfit_erlab_callable_warning_filter_reemits_when_load_fails() -> None:
    from erlab.interactive._fit1d import _load_lmfit_for_ftool_restore

    message = (
        "Could not unpack dill-encoded callable 'MultiPeakFunction', saved with Python "
        "version 3.13"
    )

    def _load():
        warnings.warn(message, UserWarning, stacklevel=2)
        raise RuntimeError("load failed")

    with (
        pytest.warns(UserWarning, match="MultiPeakFunction"),
        pytest.raises(RuntimeError, match="load failed"),
    ):
        _load_lmfit_for_ftool_restore(_load)


def test_load_ui_temporarily_disables_autoconnect(monkeypatch) -> None:
    restored_calls: list[object] = []

    def _original_autoconnect(obj) -> None:
        restored_calls.append(obj)

    def _fake_load_ui(_uifile, baseinstance=None):
        QtCore.QMetaObject.connectSlotsByName(baseinstance)
        return baseinstance

    monkeypatch.setattr(
        erlab.interactive.utils.QtCore.QMetaObject,
        "connectSlotsByName",
        _original_autoconnect,
    )
    monkeypatch.setattr(erlab.interactive.utils.uic, "loadUi", _fake_load_ui)

    widget = QtWidgets.QWidget()
    loaded = load_ui("dummy.ui", widget)
    assert loaded is widget

    if PYQT6:
        # The autoconnect callback should be suppressed inside load_ui.
        assert restored_calls == []
    else:
        assert restored_calls == [widget]

    # Outside the context manager, the original callback should be restored.
    QtCore.QMetaObject.connectSlotsByName(widget)
    expected_restored = [widget]
    if not PYQT6:
        expected_restored = [widget, widget]
    assert restored_calls == expected_restored


def test_load_ui_restores_autoconnect_after_error(monkeypatch) -> None:
    restored_calls: list[object] = []

    def _original_autoconnect(obj) -> None:
        restored_calls.append(obj)

    def _failing_load_ui(*_args, **_kwargs):
        raise RuntimeError("load failed")

    monkeypatch.setattr(
        erlab.interactive.utils.QtCore.QMetaObject,
        "connectSlotsByName",
        _original_autoconnect,
    )
    monkeypatch.setattr(erlab.interactive.utils.uic, "loadUi", _failing_load_ui)

    with pytest.raises(RuntimeError, match="load failed"):
        load_ui("dummy.ui", QtWidgets.QWidget())

    QtCore.QMetaObject.connectSlotsByName(object())
    assert len(restored_calls) == 1


def test_qt_is_valid_ignores_none() -> None:
    assert qt_is_valid(None)


def test_qt_object_is_valid_fallback() -> None:
    assert erlab.interactive.utils._qt_object_is_valid_fallback(object())
    assert not erlab.interactive.utils._qt_object_is_valid_fallback(None)


def test_qt_object_is_valid_shiboken_helper_ignores_none() -> None:
    sentinel = object()
    checker = erlab.interactive.utils._make_qt_object_is_valid_from_shiboken(
        lambda obj: obj is sentinel
    )

    assert checker(sentinel)
    assert not checker(object())
    assert not checker(None)


def test_qt_is_valid_rejects_deleted_widget(qtbot) -> None:
    widget = QtWidgets.QWidget()
    widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
    widget.show()

    assert qt_is_valid(widget, None)

    widget.close()
    QtWidgets.QApplication.sendPostedEvents(None, 0)
    QtWidgets.QApplication.processEvents()

    qtbot.wait_until(lambda: not qt_is_valid(widget), timeout=1000)


def test_accept_dialog_queries_modal_state_on_gui_thread(
    qapp, accept_dialog, monkeypatch
) -> None:
    original_active_modal_widget = QtWidgets.QApplication.activeModalWidget
    query_threads: list[QtCore.QThread] = []

    def _active_modal_widget() -> QtWidgets.QWidget | None:
        query_threads.append(QtCore.QThread.currentThread())
        return original_active_modal_widget()

    monkeypatch.setattr(
        QtWidgets.QApplication,
        "activeModalWidget",
        _active_modal_widget,
    )

    dialog = QtWidgets.QDialog()
    accept_dialog(dialog.exec)

    assert query_threads
    assert all(thread == qapp.thread() for thread in query_threads)


def test_accept_dialog_finds_visible_modal_when_active_modal_is_missing(
    accept_dialog, monkeypatch
) -> None:
    monkeypatch.setattr(
        QtWidgets.QApplication,
        "activeModalWidget",
        lambda: None,
    )
    dialog = QtWidgets.QDialog()

    accept_dialog(dialog.exec)

    assert not dialog.isVisible()


def test_accept_dialog_processes_visible_modal_after_deadline(accept_dialog) -> None:
    dialog = QtWidgets.QDialog()

    def _show_after_deadline() -> None:
        dialog.setModal(True)
        dialog.show()
        accept_dialog._deadline = float("-inf")

    accept_dialog(_show_after_deadline)

    assert not dialog.isVisible()


def test_accept_dialog_times_out_when_no_modal_exists(accept_dialog) -> None:
    def _expire_deadline() -> None:
        accept_dialog._deadline = float("-inf")

    with pytest.raises(pytest.fail.Exception, match="No dialog for index 0"):
        accept_dialog(_expire_deadline)


def test_accept_dialog_unwinds_modal_when_callback_raises(accept_dialog) -> None:
    dialog = QtWidgets.QDialog()

    def _raise_from_callback(_dialog: QtWidgets.QDialog) -> None:
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        accept_dialog(dialog.exec, pre_call=_raise_from_callback)

    assert not dialog.isVisible()


@pytest.mark.parametrize(
    ("platform", "indicator_type_name"),
    [("darwin", "_WaitDialog"), ("win32", "_WaitPanel")],
)
def test_wait_dialog_uses_platform_indicator_and_suppresses_nested(
    qtbot, monkeypatch, platform: str, indicator_type_name: str
) -> None:
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", platform)
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)

    with erlab.interactive.utils.wait_dialog(parent, "Outer") as outer:
        assert isinstance(outer, getattr(erlab.interactive.utils, indicator_type_name))
        if isinstance(outer, erlab.interactive.utils._WaitDialog):
            assert outer.layout().getContentsMargins() == (24, 20, 24, 20)
            assert (
                outer.sizeHint().height() >= outer._label.sizeHint().height() + 20 * 2
            )
        else:
            assert outer.margin() == 20
            assert outer.sizeHint().height() >= outer.fontMetrics().height() + 20 * 2
        outer.set_message("A substantially longer outer message")
        updated_width = outer.sizeHint().width()

        with erlab.interactive.utils.wait_dialog(parent, "Inner") as inner:
            assert isinstance(inner, erlab.interactive.utils._SuppressedWaitDialog)
            inner.set_message("Inner ignored")
            assert outer.sizeHint().width() == updated_width


def test_wait_panel_paints_synchronously_and_repaints_message_updates(
    qtbot, monkeypatch
) -> None:
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "win32")
    paint_sizes: list[QtCore.QSize] = []

    class RecordingWaitPanel(erlab.interactive.utils._WaitPanel):
        def paintEvent(self, event: QtGui.QPaintEvent | None) -> None:
            paint_sizes.append(self.size())
            super().paintEvent(event)

    monkeypatch.setattr(erlab.interactive.utils, "_WaitPanel", RecordingWaitPanel)
    window = QtWidgets.QMainWindow()
    child = QtWidgets.QWidget()
    window.setCentralWidget(child)
    window.resize(640, 360)
    qtbot.addWidget(window)
    with qtbot.waitExposed(window):
        window.show()

    with erlab.interactive.utils.wait_dialog(child, "Short") as panel:
        assert isinstance(panel, RecordingWaitPanel)
        assert panel.parentWidget() is window
        assert paint_sizes
        initial_width = panel.width()

        for message in (
            "Loading workspace... (1/12)",
            "Loading workspace... (2/12)",
            "Loading workspace... (12/12)",
        ):
            paint_count = len(paint_sizes)
            panel.set_message(message)
            assert len(paint_sizes) > paint_count

        assert panel.width() > initial_width
        center_delta = panel.geometry().center() - window.rect().center()
        assert center_delta.manhattanLength() <= 1


def test_wait_panel_discards_input_queued_during_synchronous_work(
    qtbot, monkeypatch
) -> None:
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "win32")
    window = QtWidgets.QMainWindow()
    button = QtWidgets.QPushButton()
    window.setCentralWidget(button)
    window.resize(640, 360)
    qtbot.addWidget(window)
    with qtbot.waitExposed(window):
        window.show()
    click_count = 0
    shortcut_blocking_states: list[bool] = []

    def _record_click() -> None:
        nonlocal click_count
        click_count += 1

    def _record_shortcut() -> None:
        shortcut_blocking_states.append(panel._blocking)

    button.clicked.connect(_record_click)
    shortcut_action = QtGui.QAction(window)
    shortcut_action.setObjectName("wait_panel_test_shortcut")
    shortcut_action.setShortcut(QtGui.QKeySequence("Shift+V"))
    shortcut_action.setShortcutContext(QtCore.Qt.ShortcutContext.WindowShortcut)
    shortcut_action.triggered.connect(_record_shortcut)
    window.addAction(shortcut_action)
    window.raise_()
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    button.setFocus()
    qtbot.waitUntil(button.hasFocus)
    click_position = button.mapTo(window, button.rect().center())
    input_attempted = False
    active_modal = QtWidgets.QApplication.activeModalWidget()

    def _send_parent_input() -> None:
        nonlocal input_attempted
        input_attempted = True
        QtTest.QTest.keyClick(
            button,
            QtCore.Qt.Key.Key_V,
            QtCore.Qt.KeyboardModifier.ShiftModifier,
        )
        QtTest.QTest.mouseClick(
            window.windowHandle(),
            QtCore.Qt.MouseButton.LeftButton,
            pos=click_position,
        )

    with erlab.interactive.utils.wait_dialog(window, "Blocking input") as panel:
        assert isinstance(panel, erlab.interactive.utils._WaitPanel)
        assert window.isEnabled()
        assert panel._blocking
        assert QtWidgets.QApplication.activeModalWidget() is active_modal

        QtCore.QTimer.singleShot(0, _send_parent_input)

    assert not panel.isVisible()
    assert window.isEnabled()
    assert panel._blocking
    qtbot.waitUntil(lambda: not panel._blocking, timeout=1000)

    assert input_attempted
    assert click_count == 0
    assert shortcut_blocking_states == []
    assert QtWidgets.QApplication.activeModalWidget() is active_modal
    assert qt_is_valid(panel)
    QtTest.QTest.mouseClick(
        window.windowHandle(),
        QtCore.Qt.MouseButton.LeftButton,
        pos=click_position,
    )
    QtTest.QTest.keyClick(
        button,
        QtCore.Qt.Key.Key_V,
        QtCore.Qt.KeyboardModifier.ShiftModifier,
    )
    QtWidgets.QApplication.processEvents()
    assert click_count == 1
    assert shortcut_blocking_states == [False]


def test_wait_panel_uses_qt_input_event_classification(qtbot) -> None:
    window = QtWidgets.QMainWindow()
    child = QtWidgets.QWidget()
    window.setCentralWidget(child)
    qtbot.addWidget(window)
    panel = erlab.interactive.utils._WaitPanel(child, "Blocking input")

    key_event = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress,
        QtCore.Qt.Key.Key_V,
        QtCore.Qt.KeyboardModifier.ShiftModifier,
    )
    drop_event = QtGui.QDropEvent(
        QtCore.QPointF(),
        QtCore.Qt.DropAction.CopyAction,
        QtCore.QMimeData(),
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    drag_leave_event = QtGui.QDragLeaveEvent()
    gesture_event = QtWidgets.QGestureEvent([])

    assert not panel.eventFilter(child, key_event)
    panel.open()
    assert key_event.isInputEvent()
    assert panel.eventFilter(child, key_event)
    assert not drop_event.isInputEvent()
    assert panel.eventFilter(child, drop_event)
    assert not drag_leave_event.isInputEvent()
    assert panel.eventFilter(child, drag_leave_event)
    assert not gesture_event.isInputEvent()
    assert panel.eventFilter(child, gesture_event)
    assert not panel.eventFilter(child, QtCore.QEvent(QtCore.QEvent.Type.User))
    native_window = QtGui.QWindow()
    assert not panel.eventFilter(native_window, key_event)
    native_window.destroy()

    panel.setParent(None)
    assert not panel.eventFilter(child, key_event)
    panel._release(panel._generation)


def test_wait_panel_pending_input_drain_is_safe_if_parent_is_destroyed(
    qtbot, monkeypatch
) -> None:
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "win32")
    parent = QtWidgets.QWidget()

    with erlab.interactive.utils.wait_dialog(parent, "Lifetime check") as panel:
        assert isinstance(panel, erlab.interactive.utils._WaitPanel)

    assert qt_is_valid(panel)
    parent.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    assert not qt_is_valid(parent)
    assert not qt_is_valid(panel)
    QtWidgets.QApplication.processEvents()


def test_wait_panel_releases_after_bounded_event_drain(qtbot) -> None:
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    panel = erlab.interactive.utils._WaitPanel(parent, "Event drain")

    panel.open()
    assert parent.isEnabled()
    assert panel._blocking
    caller_state = {"owned": True}
    observed_states: list[bool] = []
    QtCore.QTimer.singleShot(0, lambda: observed_states.append(caller_state["owned"]))
    panel._finish()

    assert parent.isEnabled()
    assert panel._blocking
    assert observed_states == []
    caller_state["owned"] = False
    qtbot.waitUntil(lambda: not panel._blocking)
    assert observed_states == [False]
    assert qt_is_valid(panel)
    assert not panel.isVisible()
    panel._finish()
    panel._release(panel._generation)


def test_wait_panel_event_drain_is_safe_if_parent_is_destroyed(
    qtbot, monkeypatch
) -> None:
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "win32")
    parent = QtWidgets.QWidget()
    panel = erlab.interactive.utils._WaitPanel(parent, "Lifetime check")
    panel.open()

    def _destroy_parent() -> None:
        parent.deleteLater()
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)

    QtCore.QTimer.singleShot(0, _destroy_parent)
    panel._drain_and_release(panel._generation)

    assert not qt_is_valid(parent)
    assert not qt_is_valid(panel)


def test_wait_panel_ignores_centering_after_reparenting(qtbot) -> None:
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    panel = erlab.interactive.utils._WaitPanel(parent, "Detached")
    qtbot.addWidget(panel)
    panel.setParent(None)

    panel.show_centered()

    assert not panel.isVisible()


def test_wait_panel_reuses_input_blocker_across_back_to_back_waits(
    qtbot, monkeypatch
) -> None:
    release_callbacks: list[Callable[[], None]] = []

    def capture_single_shot(
        _receiver: QtCore.QObject,
        _msec: int,
        callback: Callable[[], None],
        *_guards: QtCore.QObject | None,
    ) -> None:
        release_callbacks.append(callback)

    monkeypatch.setattr(erlab.interactive.utils, "single_shot", capture_single_shot)
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "win32")

    window = QtWidgets.QWidget()
    qtbot.addWidget(window)

    with erlab.interactive.utils.wait_dialog(window, "First") as first:
        assert isinstance(first, erlab.interactive.utils._WaitPanel)
        assert window.isEnabled()
        assert first._blocking

    stale_callback = release_callbacks.pop()
    with erlab.interactive.utils.wait_dialog(window, "Second") as second:
        assert second is first
        assert second._blocking

    current_callback = release_callbacks.pop()
    stale_callback()
    assert second._blocking
    current_callback()
    assert not second._blocking
    assert qt_is_valid(second)


def test_wait_panel_preserves_pre_disabled_window(qtbot, monkeypatch) -> None:
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "win32")
    window = QtWidgets.QWidget()
    window.setEnabled(False)
    qtbot.addWidget(window)

    with erlab.interactive.utils.wait_dialog(window, "Already disabled") as panel:
        assert isinstance(panel, erlab.interactive.utils._WaitPanel)
        assert not window.isEnabled()

    assert not window.isEnabled()
    qtbot.waitUntil(lambda: not panel._blocking)

    assert not panel._blocking


@pytest.mark.parametrize(
    ("platform", "indicator_type_name"),
    [("darwin", "_WaitDialog"), ("win32", "_WaitPanel")],
)
def test_wait_indicator_constructor_failure_does_not_suppress_later_indicators(
    qtbot, monkeypatch, platform: str, indicator_type_name: str
) -> None:
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", platform)
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    original_depth = erlab.interactive.utils._WAIT_DIALOG_DEPTH

    class BrokenWaitIndicator:
        def __init__(self, *_args, **_kwargs) -> None:
            raise RuntimeError("indicator construction failed")

    original_indicator_type = getattr(erlab.interactive.utils, indicator_type_name)
    monkeypatch.setattr(
        erlab.interactive.utils, indicator_type_name, BrokenWaitIndicator
    )
    with (
        pytest.raises(RuntimeError, match="indicator construction failed"),
        erlab.interactive.utils.wait_dialog(parent, "Broken"),
    ):
        pass

    current_depth = erlab.interactive.utils._WAIT_DIALOG_DEPTH
    assert current_depth == original_depth
    monkeypatch.setattr(
        erlab.interactive.utils, indicator_type_name, original_indicator_type
    )
    with erlab.interactive.utils.wait_dialog(parent, "Outer") as indicator:
        assert isinstance(indicator, original_indicator_type)


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_wait_indicator_parent_destruction_is_safe(
    qtbot, monkeypatch, platform: str
) -> None:
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", platform)
    parent = QtWidgets.QWidget()
    original_depth = erlab.interactive.utils._WAIT_DIALOG_DEPTH

    with erlab.interactive.utils.wait_dialog(parent, "Lifetime check") as indicator:
        parent.deleteLater()
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        assert not qt_is_valid(parent)
        assert not qt_is_valid(indicator)

        indicator.set_message("Ignored after destruction")
        indicator._finish()
        if isinstance(indicator, erlab.interactive.utils._WaitPanel):
            indicator.open()
            indicator.show_centered()

    assert original_depth == erlab.interactive.utils._WAIT_DIALOG_DEPTH


@pytest.mark.parametrize(
    ("platform", "indicator_type_name"),
    [("darwin", "_WaitDialog"), ("win32", "_WaitPanel")],
)
def test_wait_indicator_body_exception_restores_depth(
    qtbot, monkeypatch, platform: str, indicator_type_name: str
) -> None:
    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", platform)
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    original_depth = erlab.interactive.utils._WAIT_DIALOG_DEPTH

    with (
        pytest.raises(RuntimeError, match="operation failed"),
        erlab.interactive.utils.wait_dialog(parent, "Outer"),
    ):
        raise RuntimeError("operation failed")

    assert original_depth == erlab.interactive.utils._WAIT_DIALOG_DEPTH
    with erlab.interactive.utils.wait_dialog(parent, "Later") as indicator:
        assert isinstance(
            indicator, getattr(erlab.interactive.utils, indicator_type_name)
        )


def test_set_widget_cursor_skips_native_cursor_updates_on_macos(
    qtbot, monkeypatch
) -> None:
    class CursorWidget(QtWidgets.QWidget):
        def setCursor(self, cursor: object) -> None:
            del cursor
            raise AssertionError("setCursor should not be called on macOS")

        def unsetCursor(self) -> None:
            raise AssertionError("unsetCursor should not be called on macOS")

    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "darwin")
    widget = CursorWidget()
    qtbot.addWidget(widget)

    erlab.interactive.utils.set_widget_cursor(
        widget, QtCore.Qt.CursorShape.SizeAllCursor
    )
    erlab.interactive.utils.set_widget_cursor(
        widget, QtCore.Qt.CursorShape.SizeAllCursor
    )
    erlab.interactive.utils.set_widget_cursor(widget, None)

    assert not widget.testAttribute(QtCore.Qt.WidgetAttribute.WA_SetCursor)


def test_set_widget_cursor_keeps_idempotent_native_updates(qtbot, monkeypatch) -> None:
    calls: list[object | None] = []

    class CursorWidget(QtWidgets.QWidget):
        def setCursor(self, cursor: object) -> None:
            calls.append(cursor)
            self.setAttribute(QtCore.Qt.WidgetAttribute.WA_SetCursor, True)

        def unsetCursor(self) -> None:
            calls.append(None)
            self.setAttribute(QtCore.Qt.WidgetAttribute.WA_SetCursor, False)

    monkeypatch.setattr(erlab.interactive.utils.sys, "platform", "linux")
    widget = CursorWidget()
    qtbot.addWidget(widget)

    erlab.interactive.utils.set_widget_cursor(
        widget, QtCore.Qt.CursorShape.SizeAllCursor
    )
    erlab.interactive.utils.set_widget_cursor(
        widget, QtCore.Qt.CursorShape.SizeAllCursor
    )
    erlab.interactive.utils.set_widget_cursor(widget, None)
    erlab.interactive.utils.set_widget_cursor(widget, None)

    assert calls == [QtCore.Qt.CursorShape.SizeAllCursor, None]


def test_single_shot_ignores_pyside_deleted_wrapper_error(qtbot) -> None:
    widget = QtWidgets.QWidget()
    qtbot.addWidget(widget)
    called = False

    def callback() -> None:
        nonlocal called
        called = True
        raise RuntimeError(
            "Internal C++ object (PySide6.QtWidgets.QWidget) already deleted."
        )

    single_shot(widget, 0, callback)

    qtbot.wait_until(lambda: called, timeout=1000)


def test_better_axis_item_paint_ignores_deleted_axis(qtbot) -> None:
    axis = erlab.interactive.utils.BetterAxisItem("bottom")
    axis.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    qtbot.wait_until(lambda: not qt_is_valid(axis), timeout=1000)

    pixmap = QtGui.QPixmap(8, 8)
    painter = QtGui.QPainter(pixmap)
    try:
        assert axis.paint(painter, None, None) is None
    finally:
        painter.end()


def test_better_axis_item_paint_ignores_deleted_wrapper_error(
    qtbot, monkeypatch
) -> None:
    import pyqtgraph as pg

    axis = erlab.interactive.utils.BetterAxisItem("bottom")

    def paint(self, painter, option, widget=None):
        raise RuntimeError("wrapped C/C++ object has been deleted")

    monkeypatch.setattr(pg.AxisItem, "paint", paint)

    assert axis.paint(None, None, None) is None


def test_better_axis_item_paint_reraises_unexpected_error(qtbot, monkeypatch) -> None:
    import pyqtgraph as pg

    axis = erlab.interactive.utils.BetterAxisItem("bottom")

    def paint(self, painter, option, widget=None):
        raise RuntimeError("unrelated failure")

    monkeypatch.setattr(pg.AxisItem, "paint", paint)

    with pytest.raises(RuntimeError, match="unrelated failure"):
        axis.paint(None, None, None)


@pytest.mark.parametrize(
    ("axis_max", "scale", "prefix"),
    [
        (1e-6, 1e6, "µ"),
        (1e-3, 1.0, ""),
        (1.0, 1.0, ""),
        (1e3, 1.0, ""),
        (1e6, 1e-6, "M"),
        (1e9, 1e-9, "G"),
    ],
)
def test_better_axis_item_preserves_unitless_si_prefix_behavior(
    qtbot, axis_max: float, scale: float, prefix: str
) -> None:
    axis = erlab.interactive.utils.BetterAxisItem("bottom")
    axis.setLabel("Intensity", units="")
    axis.setRange(0.0, axis_max)

    assert axis.autoSIPrefixScale == pytest.approx(scale)
    assert axis.labelUnitPrefix == prefix


def test_better_axis_item_preserves_tick_and_empty_label_behavior(qtbot) -> None:
    axis = erlab.interactive.utils.BetterAxisItem("bottom")

    assert axis.tickStrings([-1.0, 0.0, 1.0], 1.0, 1.0) == ["−1", "0", "1"]

    axis.logMode = True
    values = [-3.0, 0.0, 3.0]
    assert axis.tickStrings(values, 1.0, 1.0) == axis.logTickStrings(values, 1.0, 1.0)

    axis.setLabel("", "")
    assert axis.label.isVisible()
    axis.setLabel(None, None)
    assert not axis.label.isVisible()


def test_better_axis_item_forwards_current_axis_label_options(qtbot) -> None:
    axis = erlab.interactive.utils.BetterAxisItem("bottom")
    si_prefix_ranges = ((0.0, float("inf")),)

    axis.setLabel(
        "Area",
        units="m²",
        unitPower=2,
        siPrefixEnableRanges=si_prefix_ranges,
        color="red",
    )
    axis.setRange(0.0, 1e-6)

    assert axis.unitPower == 2
    assert axis.getSIPrefixEnableRanges() == si_prefix_ranges
    assert axis.labelStyle == {"color": "red"}
    assert axis.autoSIPrefixScale == pytest.approx(1e6)
    assert axis.labelUnitPrefix == "m"


def test_better_axis_item_explicit_unitless_si_prefix_ranges_take_precedence(
    qtbot,
) -> None:
    axis = erlab.interactive.utils.BetterAxisItem("bottom")
    axis.setLabel(
        "Counts",
        units="",
        siPrefixEnableRanges=((1e3, 1e3),),
    )
    axis.setRange(0.0, 1e3)

    assert axis.autoSIPrefixScale == pytest.approx(1e-3)
    assert axis.labelUnitPrefix == "k"

    axis.setSIPrefixEnableRanges(None)
    axis.setRange(0.0, 2e3)

    assert axis.autoSIPrefixScale == pytest.approx(1.0)
    assert axis.labelUnitPrefix == ""


@pytest.mark.parametrize(
    ("axis_max", "scale", "prefix"),
    [
        (1e-6, 1e6, "m"),
        (1e-3, 1.0, ""),
        (1e6, 1e-6, "k"),
    ],
)
def test_better_axis_item_applies_unitless_thresholds_with_unit_power(
    qtbot, axis_max: float, scale: float, prefix: str
) -> None:
    axis = erlab.interactive.utils.BetterAxisItem("bottom")
    axis.setLabel("Area", units="", unitPower=2)
    axis.setRange(0.0, axis_max)

    assert axis.autoSIPrefixScale == pytest.approx(scale)
    assert axis.labelUnitPrefix == prefix


def test_better_axis_item_preserves_negative_axis_scale_si_prefix(qtbot) -> None:
    axis = erlab.interactive.utils.BetterAxisItem("bottom")
    axis.setLabel("Energy", units="eV")
    axis.setScale(-1.0)
    axis.setRange(0.0, 1e-3)

    assert axis.autoSIPrefixScale == pytest.approx(1e3)
    assert axis.labelUnitPrefix == "m"
    values = [0.0, 5e-4, 1e-3]
    scale = axis.autoSIPrefixScale * axis.scale
    spacing = 5e-4
    upstream_strings = pg.AxisItem.tickStrings(
        axis,
        [-value for value in values],
        -scale,
        spacing,
    )

    assert axis.tickStrings(values, scale, spacing) == [
        string.replace("-", "−") for string in upstream_strings
    ]


def test_tool_window_reload_refresh_ignores_deleted_file_menu(qtbot) -> None:
    tool = erlab.interactive.utils.ToolWindow()
    qtbot.addWidget(tool)
    tool._set_managed_source_reload(lambda: True, lambda: True)

    menu = tool._tool_file_menu
    menu.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    QtWidgets.QApplication.processEvents()
    qtbot.wait_until(lambda: not qt_is_valid(menu), timeout=1000)

    tool._set_managed_source_reload(None)
    assert not tool.reload_source_data()


def test_reload_unavailable_dialog_executes_information_message(
    qtbot,
    monkeypatch,
) -> None:
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    exec_calls: list[MessageDialog] = []

    def _exec(dialog: MessageDialog) -> int:
        exec_calls.append(dialog)
        return int(QtWidgets.QDialog.DialogCode.Accepted)

    monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "exec", _exec)

    result = erlab.interactive.utils._show_reload_unavailable_dialog(
        parent,
        "specific reason",
    )

    assert result == int(QtWidgets.QDialog.DialogCode.Accepted)
    assert exec_calls
    assert exec_calls[0].informativeText() == "specific reason"


def test_tool_window_reload_unavailable_reason_falls_back_after_callback_error(
    qtbot,
    monkeypatch,
) -> None:
    tool = erlab.interactive.utils.ToolWindow()
    qtbot.addWidget(tool)
    unavailable_reasons: list[str] = []
    monkeypatch.setattr(
        erlab.interactive.utils,
        "_show_reload_unavailable_dialog",
        lambda _parent, reason: unavailable_reasons.append(reason),
    )

    tool._set_managed_source_reload(
        lambda: True,
        lambda: False,
        lambda: "custom reason",
    )
    assert tool._source_reload_unavailable_reason() == "custom reason"
    assert tool.reload_data_action.isVisible()
    assert tool.reload_data_action.isEnabled()
    tool._set_managed_source_reload(lambda: True, lambda: False)
    assert tool._source_reload_unavailable_reason()

    def _raise_reason() -> str:
        raise RuntimeError("boom")

    tool._set_managed_source_reload(
        lambda: True,
        lambda: False,
        _raise_reason,
    )
    assert not tool.reload_source_data()
    assert unavailable_reasons
    assert unavailable_reasons[-1]
    assert unavailable_reasons[-1] == tool.reload_data_action.toolTip()


def test_close_shortcut_reaches_child_line_edit(qtbot) -> None:
    window = QtWidgets.QMainWindow()
    line_edit = QtWidgets.QLineEdit(window)
    calls: list[str] = []
    window.setCentralWidget(line_edit)
    qtbot.addWidget(window)

    shortcut = erlab.interactive.utils._install_close_shortcut(
        window, lambda: calls.append("close")
    )
    with qtbot.waitExposed(window):
        window.show()
    line_edit.setFocus(QtCore.Qt.FocusReason.ShortcutFocusReason)

    qtbot.keyClick(
        line_edit,
        QtCore.Qt.Key.Key_W,
        QtCore.Qt.KeyboardModifier.ControlModifier,
    )

    qtbot.waitUntil(lambda: calls == ["close"])
    assert (
        shortcut.key().toString(QtGui.QKeySequence.SequenceFormat.PortableText)
        == "Ctrl+W"
    )


def test_close_shortcut_filter_removed_with_widget(qtbot) -> None:
    window = QtWidgets.QMainWindow()
    erlab.interactive.utils._install_close_shortcut(window, lambda: None)
    shortcut_filter = window._erlab_close_shortcut_refs[1]

    assert shortcut_filter.parent() is QtWidgets.QApplication.instance()
    assert shortcut_filter._widget_ref() is window
    assert shortcut_filter._callback_or_none() is not None

    window.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    qtbot.wait_until(lambda: not qt_is_valid(window), timeout=1000)
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    qtbot.wait_until(lambda: not qt_is_valid(shortcut_filter), timeout=1000)


def test_close_shortcut_filter_weakly_refs_bound_callback(qtbot) -> None:
    calls: list[str] = []

    class _Window(QtWidgets.QMainWindow):
        def record_close(self) -> None:
            calls.append("close")

    window = _Window()
    qtbot.addWidget(window)
    erlab.interactive.utils._install_close_shortcut(window, window.record_close)
    shortcut_filter = window._erlab_close_shortcut_refs[1]

    assert shortcut_filter._callback is None
    callback = shortcut_filter._callback_or_none()
    assert callback is not None

    callback()

    assert calls == ["close"]

    with qtbot.waitExposed(window):
        window.show()
    event = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress,
        QtCore.Qt.Key.Key_W,
        QtCore.Qt.KeyboardModifier.ControlModifier,
    )
    event.ignore()

    assert shortcut_filter.eventFilter(window, event)
    assert event.isAccepted()
    assert calls == ["close", "close"]


def test_close_shortcut_filter_skips_non_key_events_before_validity_check(
    qtbot,
    monkeypatch,
) -> None:
    window = QtWidgets.QMainWindow()
    qtbot.addWidget(window)
    erlab.interactive.utils._install_close_shortcut(window, lambda: None)
    shortcut_filter = window._erlab_close_shortcut_refs[1]
    validity_calls: list[tuple[object, ...]] = []

    def _record_validity_call(*objects: object) -> bool:
        validity_calls.append(objects)
        return True

    monkeypatch.setattr(
        erlab.interactive.utils,
        "qt_is_valid",
        _record_validity_call,
    )

    event = QtCore.QEvent(QtCore.QEvent.Type.UpdateRequest)

    assert not shortcut_filter.eventFilter(window, event)
    assert validity_calls == []


def test_close_shortcut_default_callback_closes_live_widget(qtbot) -> None:
    window = QtWidgets.QMainWindow()
    qtbot.addWidget(window)
    erlab.interactive.utils._install_close_shortcut(window)
    shortcut_filter = window._erlab_close_shortcut_refs[1]

    with qtbot.waitExposed(window):
        window.show()
    callback = shortcut_filter._callback_or_none()
    assert callback is not None

    callback()

    qtbot.wait_until(lambda: not window.isVisible(), timeout=1000)


def test_close_shortcut_default_callback_ignores_invalid_widget(
    qtbot, monkeypatch
) -> None:
    window = QtWidgets.QMainWindow()
    qtbot.addWidget(window)
    erlab.interactive.utils._install_close_shortcut(window)
    shortcut_filter = window._erlab_close_shortcut_refs[1]

    with qtbot.waitExposed(window):
        window.show()
    callback = shortcut_filter._callback_or_none()
    assert callback is not None

    def _qt_is_valid(*objects) -> bool:
        if window in objects:
            return False
        return qt_is_valid(*objects)

    monkeypatch.setattr(erlab.interactive.utils, "qt_is_valid", _qt_is_valid)

    callback()

    assert window.isVisible()


def test_close_shortcut_destroyed_cleanup_ignores_invalid_filter(
    qtbot, monkeypatch
) -> None:
    window = QtWidgets.QMainWindow()
    qtbot.addWidget(window)
    erlab.interactive.utils._install_close_shortcut(window, lambda: None)
    shortcut_filter = window._erlab_close_shortcut_refs[1]

    def _qt_is_valid(*objects) -> bool:
        if shortcut_filter in objects:
            return False
        return qt_is_valid(*objects)

    monkeypatch.setattr(erlab.interactive.utils, "qt_is_valid", _qt_is_valid)

    window.destroyed.emit()

    assert qt_is_valid(shortcut_filter)


def test_close_shortcut_filter_ignores_missing_callback(qtbot) -> None:
    window = QtWidgets.QMainWindow()
    qtbot.addWidget(window)
    erlab.interactive.utils._install_close_shortcut(window, window.hide)
    shortcut_filter = window._erlab_close_shortcut_refs[1]
    shortcut_filter._callback_ref = None
    shortcut_filter._callback = None

    with qtbot.waitExposed(window):
        window.show()
    event = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress,
        QtCore.Qt.Key.Key_W,
        QtCore.Qt.KeyboardModifier.ControlModifier,
    )
    event.ignore()

    assert not shortcut_filter.eventFilter(window, event)
    assert not event.isAccepted()


def test_qt_object_is_valid_uses_shiboken_when_available(monkeypatch) -> None:
    sentinel = object()
    other = object()
    calls: list[object] = []
    fake_shiboken6 = types.ModuleType("shiboken6")

    def _fake_is_valid(obj: object) -> bool:
        calls.append(obj)
        return obj is sentinel

    fake_shiboken6.isValid = _fake_is_valid

    try:
        with monkeypatch.context() as context:
            context.setattr(qtpy, "PYSIDE6", True, raising=False)
            context.setattr(qtpy, "PYQT6", False, raising=False)
            context.setitem(sys.modules, "shiboken6", fake_shiboken6)

            reloaded = importlib.reload(erlab.interactive.utils)

            assert reloaded._qt_object_is_valid(sentinel)
            assert not reloaded._qt_object_is_valid(other)
            assert not reloaded._qt_object_is_valid(None)
            assert calls.count(sentinel) == 1
            assert calls.count(other) == 1
            assert None not in calls
    finally:
        importlib.reload(erlab.interactive.utils)


def test_toolwindow_subclass_checks_survive_utils_reload(qtbot) -> None:
    class _ReloadedBaseTool(erlab.interactive.utils.ToolWindow):
        pass

    try:
        reloaded = importlib.reload(erlab.interactive.utils)

        tool = _ReloadedBaseTool()
        qtbot.addWidget(tool)

        assert issubclass(_ReloadedBaseTool, reloaded.ToolWindow)
        assert isinstance(tool, reloaded.ToolWindow)
    finally:
        importlib.reload(erlab.interactive.utils)


def test_format_kwargs_treats_python_keywords_as_mapping_keys() -> None:
    assert erlab.interactive.utils.format_kwargs({"for": 1}) == '{"for": 1}'
    assert erlab.interactive.utils.format_call_kwargs({"for": 1}) == '**{"for": 1}'


@pytest.mark.parametrize(
    "value",
    [
        "$\\Delta y$",
        "line\\nbreak",
        'double " quote',
        "single ' quote",
    ],
)
def test_parse_single_arg_emits_warning_free_literal_string(value: str) -> None:
    code = f"result = {erlab.interactive.utils._parse_single_arg(value)}"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SyntaxWarning)
        compiled = compile(code, "<generated>", "exec")

    assert not any(isinstance(warning.message, SyntaxWarning) for warning in caught)
    namespace: dict[str, typing.Any] = {}
    exec(compiled, {}, namespace)  # noqa: S102
    assert namespace["result"] == value


def test_generate_code_expands_python_keyword_argument_names() -> None:
    def _dummy(**kwargs):
        return kwargs

    code = generate_code(_dummy, args=(), kwargs={"for": 1, "value": 2})

    assert code == '_dummy(value=2, **{"for": 1})'
    compile(code, "<generated>", "eval")


def test_generate_code_handles_invalid_kwargs_for_empty_signature() -> None:
    def _dummy():
        return None

    code = generate_code(_dummy, args=(), kwargs={"bad key": 1})

    assert code == '_dummy(**{"bad key": 1})'
    compile(code, "<generated>", "eval")


@pytest.mark.parametrize(
    ("input_str", "expected_state"),
    [
        ("valid_name", QtGui.QValidator.State.Acceptable),
        ("", QtGui.QValidator.State.Intermediate),
        ("1invalid", QtGui.QValidator.State.Invalid),
        ("with space", QtGui.QValidator.State.Invalid),
        ("for", QtGui.QValidator.State.Intermediate),  # Python keyword
        ("_hidden", QtGui.QValidator.State.Acceptable),
        ("invalid-char!", QtGui.QValidator.State.Invalid),
        (None, QtGui.QValidator.State.Intermediate),
    ],
)
def test_identifier_validator_validate(input_str, expected_state):
    validator = IdentifierValidator()
    state, _, _ = validator.validate(input_str, 0)
    assert state == expected_state


def test_array_rect_handles_singleton_dimension() -> None:
    data = xr.DataArray(
        np.zeros((1, 5)),
        dims=("y", "x"),
        coords={"y": np.array([2.0]), "x": np.arange(5, dtype=float)},
    )

    rect = array_rect(data)

    assert rect.height() == pytest.approx(1.0)
    assert rect.width() == pytest.approx(5.0)


def test_ximageitem_set_cut_tolerance_scalar(qtbot) -> None:
    item = xImageItem()
    item.set_cut_tolerance(10)
    assert item.cut_tolerance == [10, 10]


def test_ximageitem_set_cut_tolerance_iterable(qtbot) -> None:
    item = xImageItem()
    item.set_cut_tolerance([5, 15])
    assert item.cut_tolerance == [5, 15]


@pytest.mark.parametrize(
    ("input_str", "expected"),
    [
        ("valid_name", "valid_name"),
        ("1invalid", "_1invalid"),
        ("with space", "with_space"),
        ("for", "for_"),
        ("", "var"),
        ("___", "var"),
        ("!@#", "var"),
        ("class", "class_"),
        (None, "var"),
    ],
)
def test_identifier_validator_fixup(input_str, expected):
    validator = IdentifierValidator()
    assert validator.fixup(input_str) == expected


class CustomException(Exception):
    pass


@pytest.fixture
def raise_exception():
    def _func():
        raise CustomException("Dialog test error")

    return _func


@pytest.mark.parametrize(
    "informative_text", ["Additional info", ""], ids=["with_info", "no_info"]
)
def test_message_dialog_critical(
    qtbot, raise_exception, accept_dialog, informative_text
):
    try:
        raise_exception()
    except CustomException:
        parent = QtWidgets.QWidget()
        qtbot.addWidget(parent)
        parent.show()

        def _call_messagebox_critical():
            MessageDialog.critical(
                parent=parent,
                title="Show Traceback",
                text="An error occurred",
                informative_text=informative_text,
            )

        accept_dialog(_call_messagebox_critical)


def test_message_dialog_with_details_toggle(qtbot):
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    parent.show()

    dialog = MessageDialog(
        parent=parent,
        title="Title",
        text="Main text",
        informative_text="Info text",
        detailed_text="<b>Details</b>",
        buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
    )
    qtbot.addWidget(dialog)
    dialog.show()

    assert dialog.windowTitle() == "Title"
    assert dialog.text() == "Main text"
    assert dialog.informativeText() == "Info text"
    assert dialog.detailedText() == "<b>Details</b>"

    assert dialog._details_toggle.isVisible()
    assert not dialog._details_container.isVisible()

    dialog._details_toggle.setChecked(True)
    qtbot.wait_until(lambda: dialog._details_container.isVisible(), timeout=200)
    assert dialog._details_toggle.arrowType() == QtCore.Qt.ArrowType.DownArrow
    assert dialog._details_toggle.text() == "Hide Details"

    dialog._details_toggle.setChecked(False)
    qtbot.wait_until(lambda: not dialog._details_container.isVisible(), timeout=200)
    assert dialog._details_toggle.arrowType() == QtCore.Qt.ArrowType.RightArrow
    assert dialog._details_toggle.text() == "Show Details…"

    ok_btn = dialog._button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
    ok_btn.click()
    assert dialog.result() == QtWidgets.QDialog.Accepted


def test_single_line_plain_text_edit_newlines(qtbot) -> None:
    widget = SingleLinePlainTextEdit()
    qtbot.addWidget(widget)

    widget.setText("alpha\nbeta")
    assert widget.text() == "alpha beta"
    assert "\n" not in widget.text()

    mime = QtCore.QMimeData()
    mime.setText("a\nb\r\nc")
    widget.clear()
    widget.insertFromMimeData(mime)
    assert widget.text() == "abc"


def test_single_line_plain_text_edit_block_return(qtbot) -> None:
    widget = SingleLinePlainTextEdit()
    qtbot.addWidget(widget)
    widget.setText("abc")

    qtbot.keyPress(widget, QtCore.Qt.Key_Return)
    assert widget.text() == "abc"


def test_python_highlighter_formats_operator(qtbot) -> None:
    doc = QtGui.QTextDocument("a+b")
    highlighter = PythonHighlighter(doc, style="default")
    qtbot.addWidget(QtWidgets.QWidget())

    highlighter._relex_document_if_needed()
    spans = highlighter._block_spans.get(0, [])

    has_operator_format = any(
        start <= 1 < (start + length) and not fmt.isEmpty()
        for start, length, fmt in spans
    )
    assert has_operator_format


def test_python_code_editor_has_line_number_area(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.setPlainText("\n".join(f"line_{i}" for i in range(120)))
    editor.resize(320, 180)
    editor.show()

    area = editor.findChild(QtWidgets.QWidget, "pythonCodeEditorLineNumberArea")
    if area is None:
        raise AssertionError("Missing line number area")

    qtbot.waitUntil(lambda: area.width() > editor.fontMetrics().horizontalAdvance("99"))
    assert editor.viewport().geometry().left() >= area.width()
    assert area.sizeHint().width() > 0


def test_python_code_editor_alt_z_toggles_line_wrap(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.setLineWrapMode(QtWidgets.QTextEdit.LineWrapMode.NoWrap)

    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.AltModifier)
    assert editor.lineWrapMode() == QtWidgets.QTextEdit.LineWrapMode.WidgetWidth

    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.AltModifier)
    assert editor.lineWrapMode() == QtWidgets.QTextEdit.LineWrapMode.NoWrap


def test_python_code_editor_reports_python_syntax(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)

    assert editor.has_valid_python_syntax("ax.set_title('ok')")
    assert editor.python_syntax_error("ax.set_title(") is not None


def test_python_code_editor_tracks_settled_text(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.set_text_editing_settle_delay(20)
    started: list[bool] = []
    settled: list[str] = []
    editor.sigTextEditingStarted.connect(lambda: started.append(True))
    editor.sigTextEditingSettled.connect(settled.append)

    editor.setPlainText("first")
    editor.setPlainText("second")

    assert editor.text_editing_active()
    assert started == [True]
    qtbot.waitUntil(lambda: settled == ["second"], timeout=1000)
    assert not editor.text_editing_active()


def test_python_code_editor_editing_activity_edges(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.set_text_editing_settle_delay(-10)

    assert editor.text_editing_settle_delay() == 0

    editor._mark_text_editing_activity(0, 0, 0)
    assert not editor.text_editing_active()

    editor._finish_text_editing_activity()
    assert not editor.text_editing_active()


def _press_editor_key(
    editor: PythonCodeEditor,
    key: QtCore.Qt.Key,
    text: str = "",
    modifiers: QtCore.Qt.KeyboardModifier = QtCore.Qt.KeyboardModifier.NoModifier,
) -> None:
    event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, modifiers, text)
    editor.keyPressEvent(event)


def _set_editor_cursor(
    editor: PythonCodeEditor,
    position: int,
    anchor: int | None = None,
) -> None:
    cursor = editor.textCursor()
    cursor.setPosition(position)
    if anchor is not None:
        cursor.setPosition(anchor, QtGui.QTextCursor.MoveMode.KeepAnchor)
    editor.setTextCursor(cursor)


def test_python_code_editor_auto_pairs_delimiters(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)

    _press_editor_key(editor, QtCore.Qt.Key.Key_ParenLeft, "(")

    assert editor.toPlainText() == "()"
    assert editor.textCursor().position() == 1


def test_python_code_editor_surrounds_selection_with_delimiters(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.setPlainText("value")
    _set_editor_cursor(editor, 0, 5)

    _press_editor_key(editor, QtCore.Qt.Key.Key_BracketLeft, "[")

    assert editor.toPlainText() == "[value]"
    assert editor.textCursor().selectionStart() == 1
    assert editor.textCursor().selectionEnd() == 6
    assert editor.textCursor().selectedText() == "value"

    editor.setPlainText("value")
    _set_editor_cursor(editor, 5, 0)

    _press_editor_key(editor, QtCore.Qt.Key.Key_BraceLeft, "{")

    assert editor.toPlainText() == "{value}"
    assert editor.textCursor().selectionStart() == 1
    assert editor.textCursor().selectionEnd() == 6
    assert editor.textCursor().position() == 1


def test_python_code_editor_skips_and_deletes_empty_pairs(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)

    _press_editor_key(editor, QtCore.Qt.Key.Key_ParenLeft, "(")
    _press_editor_key(editor, QtCore.Qt.Key.Key_ParenRight, ")")

    assert editor.toPlainText() == "()"
    assert editor.textCursor().position() == 2

    _set_editor_cursor(editor, 1)
    _press_editor_key(editor, QtCore.Qt.Key.Key_Backspace)

    assert editor.toPlainText() == ""


def test_python_code_editor_quotes_pair_conservatively(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.setPlainText("x = ")
    _set_editor_cursor(editor, len("x = "))

    _press_editor_key(editor, QtCore.Qt.Key.Key_Apostrophe, "'")

    assert editor.toPlainText() == "x = ''"
    assert editor.textCursor().position() == len("x = '")

    editor.setPlainText("spam eggs")
    _set_editor_cursor(editor, 4)

    _press_editor_key(editor, QtCore.Qt.Key.Key_Apostrophe, "'")

    assert editor.toPlainText() == "spam' eggs"


def test_python_code_editor_pair_helper_edges(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)

    assert not editor._handle_pair_text("ab")
    assert not editor._handle_pair_text("x")

    editor.setPlainText("abc")
    _set_editor_cursor(editor, 0)
    assert editor._previous_character(editor.textCursor()) == ""
    assert not editor._delete_empty_pair()

    _set_editor_cursor(editor, 0, 2)
    assert not editor._delete_empty_pair()

    editor.setPlainText("x = \\")
    _set_editor_cursor(editor, len(editor.toPlainText()))

    _press_editor_key(editor, QtCore.Qt.Key.Key_Apostrophe, "'")

    assert editor.toPlainText() == "x = \\'"


def test_python_code_editor_toggle_comments_current_and_selected_lines(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.setPlainText("alpha\n    beta")
    _set_editor_cursor(editor, len("alpha\n    be"))

    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Slash,
        "/",
        QtCore.Qt.KeyboardModifier.ControlModifier,
    )

    assert editor.toPlainText() == "alpha\n    # beta"

    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Slash,
        "/",
        QtCore.Qt.KeyboardModifier.ControlModifier,
    )

    assert editor.toPlainText() == "alpha\n    beta"

    _set_editor_cursor(editor, 0, len(editor.toPlainText()))
    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Slash,
        "/",
        QtCore.Qt.KeyboardModifier.MetaModifier,
    )

    assert editor.toPlainText() == "# alpha\n    # beta"

    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Slash,
        "/",
        QtCore.Qt.KeyboardModifier.MetaModifier,
    )

    assert editor.toPlainText() == "alpha\n    beta"


def test_python_code_editor_toggle_comments_edge_selections(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.setPlainText("# a\n\n# b")
    _set_editor_cursor(editor, 0, len(editor.toPlainText()))

    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Slash,
        "/",
        QtCore.Qt.KeyboardModifier.ControlModifier,
    )

    assert editor.toPlainText() == "a\n\nb"

    editor.setPlainText("a\nb\nc")
    _set_editor_cursor(editor, 0, len("a\n"))

    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Slash,
        "/",
        QtCore.Qt.KeyboardModifier.ControlModifier,
    )

    assert editor.toPlainText() == "# a\nb\nc"
    assert editor._adjust_line_column(0, 3, {}) == 3
    assert editor._adjust_line_column(0, 1, {0: (2, 2)}) == 1


def test_python_code_editor_moves_lines_with_alt_up_down(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.setPlainText("a\nb\nc")
    _set_editor_cursor(editor, len("a\nb"))

    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Up,
        modifiers=QtCore.Qt.KeyboardModifier.AltModifier,
    )

    assert editor.toPlainText() == "b\na\nc"

    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Up,
        modifiers=QtCore.Qt.KeyboardModifier.AltModifier,
    )

    assert editor.toPlainText() == "b\na\nc"

    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Down,
        modifiers=QtCore.Qt.KeyboardModifier.AltModifier,
    )

    assert editor.toPlainText() == "a\nb\nc"

    editor.setPlainText("a\nb\nc\nd")
    _set_editor_cursor(editor, len("a\n"), len("a\nb\nc"))
    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Down,
        modifiers=QtCore.Qt.KeyboardModifier.AltModifier,
    )

    assert editor.toPlainText() == "a\nd\nb\nc"
    assert editor.textCursor().selectedText().replace("\u2029", "\n") == "b\nc"

    editor.setPlainText("a\nb")
    _set_editor_cursor(editor, len("a\nb"))
    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Down,
        modifiers=QtCore.Qt.KeyboardModifier.AltModifier,
    )

    assert editor.toPlainText() == "a\nb"

    editor.setPlainText("a\nb\nc")
    _set_editor_cursor(editor, len("a\nb"), 0)
    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Down,
        modifiers=QtCore.Qt.KeyboardModifier.AltModifier,
    )

    assert editor.toPlainText() == "c\na\nb"
    assert editor.textCursor().selectedText().replace("\u2029", "\n") == "a\nb"


def test_python_code_editor_duplicates_lines_with_shift_alt_up_down(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.setPlainText("a\nb\nc")
    _set_editor_cursor(editor, len("a\nb"))

    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Down,
        modifiers=(
            QtCore.Qt.KeyboardModifier.ShiftModifier
            | QtCore.Qt.KeyboardModifier.AltModifier
        ),
    )

    assert editor.toPlainText() == "a\nb\nb\nc"

    editor.setPlainText("a\nb\nc")
    _set_editor_cursor(editor, 0, len("a\nb"))
    _press_editor_key(
        editor,
        QtCore.Qt.Key.Key_Up,
        modifiers=(
            QtCore.Qt.KeyboardModifier.ShiftModifier
            | QtCore.Qt.KeyboardModifier.AltModifier
        ),
    )

    assert editor.toPlainText() == "a\nb\na\nb\nc"


def test_python_code_editor_unindent_handles_tabs_and_plain_lines(qtbot) -> None:
    editor = PythonCodeEditor()
    qtbot.addWidget(editor)
    editor.setPlainText("\tfoo\nbar")
    _set_editor_cursor(editor, 0, len(editor.toPlainText()))

    _press_editor_key(editor, QtCore.Qt.Key.Key_Backtab)

    assert editor.toPlainText() == "foo\nbar"


def test_generate_code_multiple_assignment() -> None:
    def _dummy(a, b=1):
        return a + b

    code = generate_code(
        _dummy, args=(1,), kwargs={"b": 2}, module="dummy", assign=("x", "y")
    )

    assert code.startswith("x, y = dummy._dummy(1")
    assert "b=2" in code


def test_message_dialog_without_details(qtbot):
    dialog = MessageDialog(
        parent=None,
        title="No Details",
        text="Text",
        informative_text="",
        detailed_text="",
        buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
    )
    qtbot.addWidget(dialog)
    dialog.show()

    assert not dialog._details_toggle.isVisible()
    assert not dialog._details_container.isVisible()

    dialog._button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    assert dialog.result() == QtWidgets.QDialog.Accepted


def test_message_dialog_custom_buttons_and_default(qtbot):
    dialog = MessageDialog(
        parent=None,
        title="Custom Buttons",
        text="Choose",
        informative_text="",
        detailed_text="<p>detail</p>",
        buttons=(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        ),
        default_button=QtWidgets.QDialogButtonBox.StandardButton.Cancel,
    )
    qtbot.addWidget(dialog)
    dialog.show()

    ok_btn = dialog._button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
    cancel_btn = dialog._button_box.button(
        QtWidgets.QDialogButtonBox.StandardButton.Cancel
    )
    assert ok_btn is not None
    assert cancel_btn is not None
    assert cancel_btn.isDefault() or cancel_btn.autoDefault()

    cancel_btn.click()
    assert dialog.result() == QtWidgets.QDialog.Rejected


def test_message_dialog_setters_update_labels(qtbot):
    dialog = MessageDialog(parent=None)
    qtbot.addWidget(dialog)
    dialog.show()

    dialog.setText("Hello")
    dialog.setInformativeText("Info")
    dialog.setDetailedText("<i>Details</i>")

    assert dialog.text() == "Hello"
    assert dialog.informativeText() == "Info"
    assert dialog.detailedText() == "<i>Details</i>"
    assert dialog._details_toggle.isVisible()

    dialog._button_box.setStandardButtons(QtWidgets.QDialogButtonBox.StandardButton.Ok)
    dialog._button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()

    assert dialog.result() == QtWidgets.QDialog.Accepted


@pytest.mark.parametrize(
    ("chunks", "inputs", "expected"),
    [
        (
            {"x": (10, 10, 10), "y": (30, 30)},
            ["auto", "None"],
            {"x": "auto"},
        ),
        (
            {"x": (15, 15), "y": (60,)},
            ["15, 15", "60"],
            {"x": (15, 15), "y": 60},
        ),
        (
            {"x": (20, 20, 20), "y": (30, 30)},
            ["10, 10, 10", "30, 30"],
            {},  # invalid: sum does not match dimension size
        ),
        (
            {"x": (10, 10, 10), "y": (30, 30)},
            ["", ""],
            {},  # empty input, should skip
        ),
    ],
)
def test_chunk_edit_dialog_accept(qtbot, chunks, inputs, expected, accept_dialog):
    arr = xr.DataArray(
        np.zeros((sum(chunks["x"]), sum(chunks["y"]))),
        dims=("x", "y"),
    ).chunk(chunks)
    chunk_dialog = ChunkEditDialog(arr)
    qtbot.addWidget(chunk_dialog)
    chunk_dialog.show()
    qtbot.waitExposed(chunk_dialog)

    # Set user inputs
    for row, val in enumerate(inputs):
        item = chunk_dialog.table.item(row, 2)
        item.setText(val)

    # Patch QMessageBox to avoid actual dialogs
    if expected:
        chunk_dialog.accept()
        assert chunk_dialog.result_chunks == expected
    else:
        accept_dialog(chunk_dialog.accept)
        assert chunk_dialog.result_chunks == {}


def test_chunk_edit_dialog_populate_and_parse(qtbot):
    arr = xr.DataArray(np.zeros((20, 60)), dims=("x", "y")).chunk(
        {"x": (10, 10), "y": (30, 30)}
    )
    dialog = ChunkEditDialog(arr)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitExposed(dialog)

    # Check table population
    assert dialog.table.rowCount() == 2
    assert dialog.table.item(0, 0).text() == "x"
    assert dialog.table.item(1, 0).text() == "y"
    assert dialog.table.item(0, 1).text() == "10"
    assert dialog.table.item(1, 1).text() == "30"

    # Test _parse_chunk_string
    assert dialog._parse_chunk_string("auto") == "auto"
    assert dialog._parse_chunk_string("None") is None
    assert dialog._parse_chunk_string("  42 ") == 42
    assert dialog._parse_chunk_string("5, 6, 7") == (5, 6, 7)


def test_chunk_edit_dialog_invalid_input(qtbot, accept_dialog):
    arr = xr.DataArray(np.zeros((10,)), dims=("x",)).chunk({"x": (10,)})
    dialog = ChunkEditDialog(arr)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitExposed(dialog)

    # Set invalid input
    dialog.table.item(0, 2).setText("notanumber")
    accept_dialog(dialog.accept)
    assert dialog.result_chunks == {}


def test_chunk_edit_dialog_cancel(qtbot):
    arr = xr.DataArray(np.zeros((10,)), dims=("x",)).chunk({"x": (10,)})
    dialog = ChunkEditDialog(arr)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitExposed(dialog)
    # Simulate cancel
    dialog.reject()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected


def test_tool_window_declared_output_dispatch_and_validation(qtbot) -> None:
    class _DummyState(pydantic.BaseModel):
        value: int = 0

    class _DummyTool(erlab.interactive.utils.ToolWindow[_DummyState]):
        StateModel = _DummyState
        tool_name = "dummy"
        COPY_PROVENANCE: typing.ClassVar = (
            erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current dummy input data",
                label_method="_result_output_label",
                expression_method="_result_output_expression",
                assign="result",
            )
        )

        class Output(enum.StrEnum):
            RESULT = "dummy.result"

        IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
            Output.RESULT: erlab.interactive.utils.ToolImageOutputDefinition(
                data_method="_result_output_data",
                provenance=erlab.interactive.utils.ToolScriptProvenanceDefinition(
                    start_label="Start from current dummy input data",
                    label_method="_result_output_label",
                    expression_method="_result_output_expression",
                    assign="result",
                ),
            )
        }

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data

        @property
        def tool_status(self) -> _DummyState:
            return _DummyState()

        @tool_status.setter
        def tool_status(self, status: _DummyState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

        def _result_output_data(self) -> xr.DataArray:
            return self._data + 1

        def _result_output_label(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            return "Compute dummy output"

        def _result_output_expression(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del data
            return f"{primary_input or 'data'} + 1"

    tool = _DummyTool(xr.DataArray(np.arange(4.0), dims=("x",), name="data"))
    qtbot.addWidget(tool)

    expected = tool.tool_data + 1
    xr.testing.assert_identical(
        tool.output_imagetool_data(_DummyTool.Output.RESULT),
        expected,
    )

    spec = tool.output_imagetool_provenance(_DummyTool.Output.RESULT, expected)
    assert spec is not None
    assert spec.active_name == "result"
    spec_code = spec.display_code()
    assert spec_code is not None
    spec_namespace = _exec_generated_code(
        spec_code,
        {"data": tool.tool_data.copy(deep=True)},
    )
    spec_result = spec_namespace["result"]
    assert isinstance(spec_result, xr.DataArray)
    xr.testing.assert_identical(spec_result, expected)
    assert tool.current_provenance_spec() is not None
    assert tool.current_provenance_spec().active_name == "result"
    current_code = tool.current_provenance_spec().display_code()
    assert current_code is not None
    current_namespace = _exec_generated_code(
        current_code,
        {"data": tool.tool_data.copy(deep=True)},
    )
    current_result = current_namespace["result"]
    assert isinstance(current_result, xr.DataArray)
    xr.testing.assert_identical(current_result, expected)

    with pytest.raises(ValueError, match="does not define ImageTool output"):
        tool.output_imagetool_data("dummy.unknown")


def test_tool_window_copy_code_uses_canonical_script_input(qtbot) -> None:

    class _DummyState(pydantic.BaseModel):
        value: int = 0

    class _DummyTool(erlab.interactive.utils.ToolWindow[_DummyState]):
        StateModel = _DummyState
        tool_name = "dummy"
        COPY_PROVENANCE: typing.ClassVar = (
            erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current dummy input data",
                label="Compute dummy output",
                expression_method="_result_output_expression",
                assign="result",
            )
        )

        class Output(enum.StrEnum):
            RESULT = "dummy.result"

        IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
            Output.RESULT: erlab.interactive.utils.ToolImageOutputDefinition(
                data_method="_result_output_data",
                provenance=erlab.interactive.utils.ToolScriptProvenanceDefinition(
                    start_label="Start from current dummy input data",
                    label="Compute dummy output",
                    expression_method="_result_output_expression",
                    assign="result",
                ),
            )
        }

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data

        @property
        def tool_status(self) -> _DummyState:
            return _DummyState()

        @tool_status.setter
        def tool_status(self, status: _DummyState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

        def _result_output_data(self) -> xr.DataArray:
            return self._data.mean()

        def _result_output_expression(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del data
            return f"{primary_input or 'data'}.mean()"

    data = xr.DataArray(np.arange(16).reshape((4, 4)), dims=("x", "y"), name="data")
    source = selection(IselOperation(kwargs={"y": slice(1, 3)}))
    tool = _DummyTool(source.apply(data))
    qtbot.addWidget(tool)
    tool.set_script_inputs(
        (
            ScriptInput(
                name="data",
                data_role="source",
                source_spec=source.model_dump(mode="json"),
            ),
        ),
        primary_input="data",
    )

    code = tool.copy_code()
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    result = namespace["result"]
    assert isinstance(result, xr.DataArray)
    xr.testing.assert_identical(result, data.isel(y=slice(1, 3)).mean())
    assert "y=slice" in code


def test_tool_script_provenance_definition_validates_assignments() -> None:
    with pytest.raises(ValueError, match="tuple `assign` must define `active_name`"):
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current dummy input data",
            label="Compute dummy output",
            expression_method="_result_output_expression",
            assign=("result", "other"),
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "label": "Compute dummy output",
                "expression_method": "_result_output_expression",
                "operations_method": "_result_output_operations",
                "assign": "result",
            },
            "must define exactly one",
        ),
        (
            {
                "expression_method": "_result_output_expression",
                "assign": "result",
            },
            "`label` or `label_method`",
        ),
        (
            {
                "label": "Compute dummy output",
                "expression_method": "_result_output_expression",
            },
            "`assign` or `assign_method`",
        ),
        (
            {
                "operations_method": "_result_output_operations",
                "label": "Compute dummy output",
            },
            "must not define `label`",
        ),
        (
            {
                "label": "Compute dummy output",
                "label_method": "_result_output_label",
                "expression_method": "_result_output_expression",
                "assign": "result",
            },
            "both `label` and `label_method`",
        ),
        (
            {
                "label": "Compute dummy output",
                "expression_method": "_result_output_expression",
                "assign": "result",
                "active_name": "other",
            },
            "single-target `assign`",
        ),
        (
            {
                "label": "Compute dummy output",
                "expression_method": "_result_output_expression",
                "assign": ("result", "other"),
                "active_name": "missing",
            },
            "tuple `assign` must include",
        ),
    ],
)
def test_tool_script_provenance_definition_rejects_invalid_configurations(
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current dummy input data",
            **kwargs,
        )


def test_tool_script_helper_validation_branches() -> None:
    with pytest.raises(TypeError, match="field must be a string"):
        erlab.interactive.utils._validate_script_identifier(1, field_name="field")
    with pytest.raises(ValueError, match="field must be a valid"):
        erlab.interactive.utils._validate_script_identifier("for", field_name="field")
    with pytest.raises(TypeError, match="field must be a string"):
        erlab.interactive.utils._normalize_script_assign(1, field_name="field")
    with pytest.raises(ValueError, match="field must not be empty"):
        erlab.interactive.utils._normalize_script_assign([], field_name="field")
    assert (
        erlab.interactive.utils._validate_script_expression("   ", field_name="expr")
        == ""
    )
    with pytest.raises(ValueError, match="valid Python statements"):
        erlab.interactive.utils._validate_script_prelude("for", field_name="prelude")

    assert erlab.interactive.utils._normalize_tool_output_id("out") == "out"
    with pytest.raises(TypeError, match="output_id must be a string"):
        erlab.interactive.utils._normalize_tool_output_id(1)
    with pytest.raises(ValueError, match="must not be empty"):
        erlab.interactive.utils._normalize_tool_output_id("")


def test_tool_window_output_definition_rejects_duplicate_normalized_ids() -> None:
    class _DuplicateOutputTool(_PersistentTool):
        class Output(enum.Enum):
            RESULT = "duplicate.result"

        IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
            Output.RESULT: erlab.interactive.utils.ToolImageOutputDefinition(
                data_method="_result_output_data"
            ),
            "duplicate.result": erlab.interactive.utils.ToolImageOutputDefinition(
                data_method="_result_output_data"
            ),
        }

        def _result_output_data(self) -> xr.DataArray:
            return self.tool_data

    with pytest.raises(ValueError, match="duplicate ImageTool output"):
        _DuplicateOutputTool._image_output_definitions()


@pytest.mark.parametrize(
    ("first", "second", "additional", "message"),
    [
        ("", "b", True, "non-empty"),
        ("a", None, True, "non-empty"),
        (_persistence_constants.SAVED_TOOL_DATA_NAME, "b", True, "reserved"),
        ("a", "a", True, "Duplicate"),
        ("a", "b", False, "one primary"),
        (None, "b", True, "one primary"),
    ],
)
def test_tool_window_rejects_ambiguous_results(first, second, additional, message):
    output = erlab.interactive.utils.ToolImageOutputDefinition

    class _InvalidTool(_PersistentTool):
        IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
            "input.a": output("_first", result_key=first),
            "input.b": output(
                "_second", result_key=second, additional_result=additional
            ),
        }

    with pytest.raises(ValueError, match=message):
        _InvalidTool._result_definitions()


def test_tool_results_require_the_same_replay_inputs() -> None:
    from erlab._provenance._settings import ExecutionSettings
    from erlab.interactive.utils import _ToolPreview

    data = xr.DataArray(np.arange(4.0), dims="x")
    step = IselOperation(kwargs={"x": slice(0, 2)})
    recipe = script(step, start_label="Data", active_name="out")
    settings = ExecutionSettings()
    other = {"tool.extra": _ToolPreview(data[:2], settings, recipe)}
    with pytest.raises(ValueError, match="replay"):
        _ToolPreview(data, settings, None, outputs=other)
    different_input = script(step, step, start_label="Data", active_name="out")
    with pytest.raises(ValueError, match="inputs"):
        _ToolPreview(data[:2], settings, different_input, outputs=other)


def test_tool_results_require_one_complete_calculation(qtbot) -> None:
    output = erlab.interactive.utils.ToolImageOutputDefinition

    class _PairTool(_PersistentTool):
        IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
            "pair.mean": output("_mean", result_key="mean"),
            "pair.std": output("_std", result_key="std", additional_result=True),
        }
        deviation = None
        average = None

        def _mean(self):
            return self.average

        def _std(self):
            return self.deviation

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    tool = _PairTool(data)
    qtbot.addWidget(tool)
    tool.average = data.mean("y")
    with pytest.raises(ValueError, match="incomplete"):
        tool.to_dataset()
    tool.deviation = 1.0
    with pytest.raises(TypeError, match="DataArray"):
        tool._graph_preview()
    tool.deviation = data.std("y")
    with pytest.raises(ValueError, match="output_id"):
        tool._launch_output_imagetool(data, output_id="pair.std")
    with (
        tool._save_tool_data_reference_context(graph_results=frozenset({"mean"})),
        pytest.raises(ValueError, match="workspace checkpoints"),
    ):
        tool.to_dataset()
    assert tool.to_dataset()["std"].size

    class _ConflictingTool(_PairTool):
        def _persistence_data_items(self):
            return {**super()._persistence_data_items(), "std": self.tool_data}

    conflict = _ConflictingTool(data)
    qtbot.addWidget(conflict)
    conflict.average = tool.average
    conflict.deviation = tool.deviation
    with pytest.raises(ValueError, match="conflicts"):
        conflict.to_dataset()


def test_tool_script_provenance_rejects_invalid_expression(qtbot) -> None:
    class _DummyState(pydantic.BaseModel):
        value: int = 0

    class _DummyTool(erlab.interactive.utils.ToolWindow[_DummyState]):
        StateModel = _DummyState
        tool_name = "dummy"
        COPY_PROVENANCE: typing.ClassVar = (
            erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current dummy input data",
                label="Compute dummy output",
                expression_method="_invalid_expression",
                assign="result",
            )
        )

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data

        @property
        def tool_status(self) -> _DummyState:
            return _DummyState()

        @tool_status.setter
        def tool_status(self, status: _DummyState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

        def _invalid_expression(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del primary_input, data
            return "result = data + 1"

    tool = _DummyTool(xr.DataArray(np.arange(4.0), dims=("x",), name="data"))
    qtbot.addWidget(tool)

    with pytest.raises(ValueError, match="must return a valid Python expression"):
        tool.current_provenance_spec()


def test_tool_window_dynamic_expression_provenance_uses_input_provenance(qtbot) -> None:

    class _DynamicTool(erlab.interactive.utils.ToolWindow[_PersistentToolState]):
        StateModel = _PersistentToolState
        tool_name = "dynamic-dummy"
        COPY_PROVENANCE: typing.ClassVar = (
            erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from dynamic input",
                label_method="_dynamic_label",
                expression_method="_dynamic_expression",
                assign_method="_dynamic_assign",
                prelude_method="_dynamic_prelude",
                active_name_method="_dynamic_active_name",
                seed_code_method="_dynamic_seed_code",
            )
        )

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data

        @property
        def tool_status(self) -> _PersistentToolState:
            return _PersistentToolState()

        @tool_status.setter
        def tool_status(self, status: _PersistentToolState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

        def _dynamic_label(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del data
            assert primary_input == "watched"
            return "Build dynamic outputs"

        def _dynamic_expression(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del data
            assert primary_input == "watched"
            return "(watched * scale, watched + 1)"

        def _dynamic_assign(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> tuple[str, str]:
            del primary_input, data
            return ("left", "right")

        def _dynamic_prelude(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del primary_input, data
            return "scale = 2"

        def _dynamic_active_name(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del primary_input, data
            return "right"

        def _dynamic_seed_code(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del primary_input, data
            return "derived = watched"

    tool = _DynamicTool(xr.DataArray(np.arange(4.0), dims=("x",), name="data"))
    qtbot.addWidget(tool)
    input_spec = script(
        start_label="Start from watched data",
        seed_code="derived = watched",
        active_name="derived",
    )
    tool.set_script_inputs(
        (
            ScriptInput(
                name="watched",
                provenance_spec=input_spec.model_dump(mode="json"),
            ),
        ),
        primary_input="watched",
    )

    spec = tool.current_provenance_spec()

    assert spec is not None
    assert spec.start_label == "Start from dynamic input"
    input_provenance = spec.script_inputs[0].parsed_provenance_spec()
    assert input_provenance is not None
    assert input_provenance.start_label == "Start from watched data"
    assert spec.active_name == "right"
    code = spec.display_code()
    assert code is not None
    assert "derived = watched" not in code
    namespace = {"watched": tool.tool_data}
    exec(code, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["left"], tool.tool_data * 2)
    xr.testing.assert_identical(namespace["right"], tool.tool_data + 1)


def test_tool_window_operations_provenance_methods_normalize_results(qtbot) -> None:
    class _OperationsTool(erlab.interactive.utils.ToolWindow[_PersistentToolState]):
        StateModel = _PersistentToolState
        tool_name = "operations-dummy"
        COPY_PROVENANCE: typing.ClassVar = (
            erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from operations input",
                operations_method="_dynamic_operations",
                active_name_method="_dynamic_active_name",
                seed_code_method="_dynamic_seed_code",
            )
        )

        def __init__(
            self,
            data: xr.DataArray,
            operations: object,
        ) -> None:
            super().__init__()
            self._data = data
            self._operations = operations

        @property
        def tool_status(self) -> _PersistentToolState:
            return _PersistentToolState()

        @tool_status.setter
        def tool_status(self, status: _PersistentToolState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

        def _dynamic_operations(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> object:
            del primary_input, data
            return self._operations

        def _dynamic_active_name(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del primary_input, data
            return "derived"

        def _dynamic_seed_code(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del primary_input, data
            return "derived = data"

    operation = ScriptCodeOperation(
        label="Scale values",
        code="derived = data * 2",
    )
    tool = _OperationsTool(
        xr.DataArray(np.arange(4.0), dims=("x",), name="data"),
        operation,
    )
    qtbot.addWidget(tool)

    single_spec = tool.current_provenance_spec()
    assert single_spec is not None
    expected_operation = operation.model_copy(
        update={"uses_implicit_framework_imports": True}
    )
    assert single_spec.operations == (expected_operation,)
    assert operation.uses_implicit_framework_imports is False

    tool._operations = [operation]
    sequence_spec = tool.current_provenance_spec()
    assert sequence_spec is not None
    assert sequence_spec.operations == (expected_operation,)
    assert sequence_spec.seed_code == "derived = data"

    tool._operations = None
    assert tool.current_provenance_spec() is None


def test_tool_window_copy_provenance_code_handles_empty_specs(
    qtbot,
    monkeypatch,
) -> None:
    copied: list[str] = []
    tool = _PersistentTool(xr.DataArray(np.arange(4.0), dims=("x",), name="data"))
    qtbot.addWidget(tool)

    monkeypatch.setattr(
        erlab.interactive.utils,
        "copy_to_clipboard",
        lambda content: copied.append(content) or content,
    )
    spec = script(
        ScriptCodeOperation(label="Compute output", code="result = data + 1"),
        start_label="Start from current data",
        active_name="result",
    )

    assert tool._copy_provenance_code(None) == ""
    assert copied == []

    expected_code = spec.display_code()
    assert expected_code is not None
    assert tool._copy_provenance_code(spec) == expected_code
    assert copied == [expected_code]


def test_tool_window_output_target_cleanup_branches(qtbot, monkeypatch) -> None:
    manager_module = erlab.interactive.imagetool.manager
    tool = _PersistentTool(xr.DataArray(np.arange(4.0), dims=("x",), name="data"))
    qtbot.addWidget(tool)

    tool._output_imagetool_targets["out"] = "child"
    monkeypatch.setattr(manager_module, "_manager_instance", None)
    assert tool._output_imagetool_target("out") is None
    assert "out" not in tool._output_imagetool_targets

    widget = QtWidgets.QWidget()
    qtbot.addWidget(widget)
    tool._output_imagetool_targets["out"] = widget
    monkeypatch.setattr(erlab.interactive.utils, "qt_is_valid", lambda *_args: False)
    assert tool._output_imagetool_target("out") is None

    class _FakeManager:
        def __init__(self) -> None:
            self._tool_graph = _ManagerToolGraph()

        def _node_uid_from_window(self, window: object) -> str:
            assert window is tool
            return "parent"

        def _node_for_target(self, target: int | str) -> object:
            return self._tool_graph.node(target)

    fake_manager = _FakeManager()
    monkeypatch.setattr(manager_module, "_manager_instance", fake_manager)
    monkeypatch.setattr(erlab.interactive.utils, "qt_is_valid", lambda *_args: True)

    stale_widget = QtWidgets.QWidget()
    qtbot.addWidget(stale_widget)
    tool._output_imagetool_targets["out"] = stale_widget
    assert tool._output_imagetool_target("out") is None
    assert "out" not in tool._output_imagetool_targets

    tool._output_imagetool_targets["out"] = "missing"
    assert tool._output_imagetool_target("out") is None

    fake_manager._tool_graph.nodes["wrong-parent"] = types.SimpleNamespace(
        is_imagetool=True,
        parent_uid="other",
    )
    tool._output_imagetool_targets["out"] = "wrong-parent"
    assert tool._output_imagetool_target("out") is None

    fake_manager._tool_graph.nodes["child"] = types.SimpleNamespace(
        is_imagetool=True,
        parent_uid="parent",
        output_id="out",
    )
    tool._output_imagetool_targets["out"] = "child"
    assert tool._output_imagetool_target("out") == "child"

    del tool._output_imagetool_targets
    tool._clear_output_imagetool_target_if_matches("out", "child")
    assert tool._output_imagetool_targets == {}


def test_tool_window_prompt_existing_output_choices(qtbot, monkeypatch) -> None:
    tool = _PersistentTool(xr.DataArray(np.arange(4.0), dims=("x",), name="data"))
    qtbot.addWidget(tool)

    class _FakeMessageBox:
        class Icon:
            Question = object()

        class ButtonRole:
            AcceptRole = object()
            ActionRole = object()

        class StandardButton:
            Cancel = object()

        next_choice = "update"

        def __init__(self, parent: QtWidgets.QWidget) -> None:
            assert parent is tool
            self._buttons: dict[str, object] = {}

        def setIcon(self, icon: object) -> None:
            assert icon is self.Icon.Question

        def setWindowTitle(self, _title: str) -> None:
            return

        def setText(self, _text: str) -> None:
            return

        def setInformativeText(self, _text: str) -> None:
            return

        def addButton(self, *args: object) -> object:
            button = object()
            if args[0] == "Update Existing":
                self._buttons["update"] = button
            elif args[0] == "Open New":
                self._buttons["new"] = button
            else:
                self._buttons["cancel"] = button
            return button

        def setDefaultButton(self, _button: QtWidgets.QPushButton) -> None:
            return

        def setEscapeButton(self, _button: object) -> None:
            return

        def exec(self) -> int:
            return 0

        def clickedButton(self) -> object:
            return self._buttons[self.next_choice]

    monkeypatch.setattr(
        erlab.interactive.utils.QtWidgets, "QMessageBox", _FakeMessageBox
    )

    for choice in ("update", "new", "cancel"):
        _FakeMessageBox.next_choice = choice
        assert tool._prompt_existing_output_imagetool() == choice


def test_tool_window_dataset_roundtrips_transformed_script_input(qtbot) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",), coords={"x": np.arange(4)})
    tool = _PersistentTool(data)
    qtbot.addWidget(tool)

    source_spec = full_data(IselOperation(kwargs={"x": slice(0, 2)}))
    input_spec = script(
        ScriptCodeOperation(label="Use watched data", code="derived = watched"),
        start_label="Start from watched data",
        seed_code="derived = watched",
        active_name="derived",
    )
    inputs = (
        ScriptInput(
            name="watched",
            data_role="source",
            source_spec=source_spec.model_dump(mode="json"),
            provenance_spec=input_spec.model_dump(mode="json"),
        ),
    )
    tool.set_script_inputs(
        inputs,
        primary_input="watched",
        auto_update=True,
        state="stale",
    )

    restored = erlab.interactive.utils.ToolWindow.from_dataset(tool.to_dataset())
    qtbot.addWidget(restored)

    assert isinstance(restored, _PersistentTool)
    assert restored.script_inputs == inputs
    assert restored.primary_input == "watched"
    assert restored.source_auto_update is True
    assert restored.source_state == "stale"


def test_tool_window_file_preserves_nonfinite_state(qtbot, tmp_path) -> None:
    class _NonfiniteState(_PersistentToolState):
        scalar: float = np.nan
        nested: dict[str, typing.Any] = pydantic.Field(default_factory=dict)

    class _NonfiniteTool(_PersistentTool):
        StateModel = _NonfiniteState

    data = xr.DataArray(np.arange(4.0), dims="x")
    tool = _NonfiniteTool(data)
    qtbot.addWidget(tool)
    tool.tool_status = _NonfiniteState(
        nested={"values": [np.nan, np.inf, -np.inf, 1.5, None]}
    )
    path = tmp_path / "nonfinite.h5"
    tool.to_file(path)
    restored = erlab.interactive.utils.ToolWindow.from_file(path)
    qtbot.addWidget(restored)

    assert isinstance(restored.tool_status, _NonfiniteState)
    assert np.isnan(restored.tool_status.scalar)
    values = restored.tool_status.nested["values"]
    assert np.isnan(values[0])
    assert values[1:] == [np.inf, -np.inf, 1.5, None]
    xr.testing.assert_identical(restored.tool_data, data)


def test_tool_window_dataset_normalizes_invalid_source_state(qtbot) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",), coords={"x": np.arange(4)})
    tool = _PersistentTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs(
        (
            ScriptInput(
                name="data",
                source_spec=full_data().model_dump(mode="json"),
            ),
        ),
        primary_input="data",
        auto_update=True,
        state="stale",
    )
    saved = tool.to_dataset()
    saved.attrs[_persistence_constants.TOOL_SOURCE_STATE_ATTR] = "unknown"

    restored = erlab.interactive.utils.ToolWindow.from_dataset(saved)
    qtbot.addWidget(restored)

    assert isinstance(restored, _PersistentTool)
    assert restored.source_state == "fresh"


def test_tool_window_dataset_prefers_source_spec_over_legacy_binding(qtbot) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",), coords={"x": np.arange(4)})
    source_spec = ImageToolSelectionSourceBinding(
        selection_mode="isel",
        selection_indexers={"x": slice(1, 3)},
    ).materialize(data)
    tool = _PersistentTool(source_spec.apply(data))
    qtbot.addWidget(tool)
    tool.set_script_inputs(
        (
            ScriptInput(
                name="data",
                source_spec=source_spec.model_dump(mode="json"),
            ),
        ),
        primary_input="data",
        auto_update=True,
        state="stale",
    )

    saved = tool.to_dataset()
    assert "tool_source_binding" not in saved.attrs
    saved.attrs["tool_source_binding"] = json.dumps(
        ImageToolSelectionSourceBinding(
            selection_mode="isel",
            selection_indexers={"x": 0},
        ).model_dump(mode="json")
    )

    restored = erlab.interactive.utils.ToolWindow.from_dataset(
        saved,
        _source_parent_data=data,
    )
    qtbot.addWidget(restored)

    assert isinstance(restored, _PersistentTool)
    assert restored.script_inputs[0].parsed_source_spec() == source_spec
    assert restored.source_auto_update is True
    assert restored.source_state == "stale"


def test_tool_window_dataset_roundtrips_script_inputs(qtbot) -> None:
    data = xr.DataArray(np.arange(4.0), dims="x")
    weights = xr.ones_like(data).rename("weights")
    tool = _TwoInputPersistentTool(data, weights)
    qtbot.addWidget(tool)
    inputs = (
        ScriptInput(name="data", label="Data", node_uid="old-data"),
        ScriptInput(name="weights", label="Weights", node_uid="old-weights"),
    )
    tool.set_script_inputs(
        inputs,
        primary_input="data",
        auto_update=True,
        state="stale",
    )

    saved = tool.to_dataset()
    saved["cached_result"] = xr.full_like(data, 99.0)
    restored = erlab.interactive.utils.ToolWindow.from_dataset(saved)
    qtbot.addWidget(restored)

    assert isinstance(restored, _TwoInputPersistentTool)
    assert restored.update_calls == 1
    xr.testing.assert_identical(restored.weights, weights)
    xr.testing.assert_identical(
        restored.result,
        xr.full_like(data, 99.0).rename("cached_result"),
    )
    assert restored.script_inputs == inputs
    assert restored.primary_input == "data"
    assert restored.source_auto_update is True
    assert restored.source_state == "stale"

    missing = _PersistentTool(data)
    qtbot.addWidget(missing)
    missing.set_script_inputs(inputs, primary_input="data")
    with pytest.raises(ValueError, match="canonical input item 'weights'"):
        missing.to_dataset()


def test_tool_window_file_roundtrips_nested_input_attrs(qtbot, tmp_path) -> None:
    strings = {
        "unicode": np.str_("β😀\x00\x00"),
        "bytes": np.bytes_(b"\xff\x00\x00"),
        "empty_unicode": np.str_(""),
        "empty_bytes": np.bytes_(b""),
        "null_unicode": np.str_("\x00"),
        "null_bytes": np.bytes_(b"\x00"),
    }
    keyed = {
        "sample": 1,
        np.str_("sample\x00"): 2,
        b"sample": 3,
        np.bytes_(b"sample\x00"): 4,
        (np.str_("\x00"), np.bytes_(b"\x00")): 5,
    }
    data = xr.DataArray(
        np.arange(4.0),
        dims="x",
        coords={"x": np.arange(4.0), "Fake Motor": ("x", np.arange(4.0) + 10)},
        attrs={"nested": {"values": [1, 2, 3]}},
        name="source",
    )
    data.coords["Fake Motor"].attrs["calibration"] = {"offset": None}
    weights = data.copy(deep=True).rename("weights")
    weights.attrs["nested"] = {"values": [4, 5, 6]}
    # Add the scalars after copying: NumPy's deep copy strips trailing NULs.
    for input_data in (data, weights):
        input_data.attrs["strings"] = strings
        input_data.attrs["keyed"] = keyed
        input_data.coords["x"].attrs["strings"] = strings
        input_data.coords["x"].attrs["keyed"] = keyed
        input_data.coords["Fake Motor"].attrs["strings"] = strings
        input_data.coords["Fake Motor"].attrs["keyed"] = keyed
    tool = _TwoInputPersistentTool(data, weights)
    qtbot.addWidget(tool)
    tool.set_script_inputs(
        (ScriptInput(name="data"), ScriptInput(name="weights")), primary_input="data"
    )
    path = tmp_path / "tool.nc"

    for _ in range(2):
        tool.to_file(path)
        restored = erlab.interactive.utils.ToolWindow.from_file(path)
        qtbot.addWidget(restored)
        xr.testing.assert_identical(restored.tool_data, data)
        xr.testing.assert_identical(restored.weights, weights)
        for restored_input in (restored.tool_data, restored.weights):
            for attrs in (
                restored_input.attrs,
                restored_input.coords["x"].attrs,
                restored_input.coords["Fake Motor"].attrs,
            ):
                assert attrs["keyed"] == keyed
                for key, expected in strings.items():
                    actual = attrs["strings"][key]
                    assert type(actual) is type(expected)
                    assert actual.dtype == expected.dtype
                    assert len(actual) == len(expected)
                    assert actual.tobytes() == expected.tobytes()
        tool = restored


def test_tool_window_named_input_update_validates_before_mutation(qtbot) -> None:
    class _MultiInputTool(_PersistentTool):
        def __init__(self, data: xr.DataArray) -> None:
            super().__init__(data)
            self.update_calls = 0

        def validate_update_inputs(
            self, inputs: Mapping[str, xr.DataArray]
        ) -> Mapping[str, xr.DataArray]:
            validated = dict(super().validate_update_inputs(inputs))
            if validated["data"].sizes != validated["weights"].sizes:
                raise ValueError("input sizes differ")
            return validated

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self.update_calls += 1
            self._data = inputs["data"] * inputs["weights"]

    data = xr.DataArray([1.0, 2.0], dims="x")
    tool = _MultiInputTool(data)
    qtbot.addWidget(tool)
    bindings = (ScriptInput(name="data"), ScriptInput(name="weights"))
    tool.set_script_inputs(bindings, primary_input="data", auto_update=True)

    with pytest.raises(ValueError, match="input sizes differ"):
        tool._apply_inputs(
            {"data": data, "weights": xr.DataArray([2.0], dims="x")},
            bindings,
        )
    assert tool.update_calls == 0
    xr.testing.assert_identical(tool.tool_data, data)
    assert tool.source_state == "fresh"

    weights = xr.DataArray([3.0, 4.0], dims="x")
    assert tool._apply_inputs(
        {"data": data, "weights": weights},
        bindings,
    )
    assert tool.update_calls == 1
    xr.testing.assert_identical(tool.tool_data, data * weights)
    assert tool.source_state == "fresh"


def test_tool_window_input_transaction_rejects_name_changes(qtbot, monkeypatch) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    tool = _PersistentTool(data)
    qtbot.addWidget(tool)

    def update(_inputs: Mapping[str, xr.DataArray]) -> typing.NoReturn:
        pytest.fail("invalid inputs must not be applied")

    with pytest.raises(ValueError, match="declared input names"):
        tool._update_inputs_transaction(
            {"data": data},
            expected_names={"data", "weights"},
            update=update,
        )

    monkeypatch.setattr(
        tool,
        "validate_update_inputs",
        lambda inputs: {"data": inputs["data"]},
    )
    with pytest.raises(ValueError, match="validated inputs"):
        tool._update_inputs_transaction(
            {"data": data, "weights": data},
            expected_names={"data", "weights"},
            update=update,
        )


def test_tool_window_source_refresh_guards(qtbot, monkeypatch) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    tool = _PersistentTool(data)
    qtbot.addWidget(tool)
    update_calls: list[None] = []
    monkeypatch.setattr(
        tool,
        "_update_from_input_source",
        lambda: update_calls.append(None),
    )

    tool.abort_source_refresh()
    assert tool.source_state == "fresh"
    with pytest.raises(RuntimeError, match="only be deferred"):
        tool._defer_source_refresh()

    tool._source_auto_update = True
    tool._source_refreshing = True
    tool._rerun_source_refresh()
    tool._source_refreshing = False
    tool._source_refresh_deferred = True
    tool._rerun_source_refresh()
    assert update_calls == []

    tool._source_refresh_deferred = False
    tool._source_auto_update = False
    tool._rerun_source_refresh()
    assert update_calls == []
    assert tool.source_state == "stale"


def test_tool_window_persistence_replacement_uses_complete_named_inputs(
    qtbot,
    monkeypatch,
) -> None:
    events: list[str] = []

    class _TwoInputPersistenceTool(_PersistentTool):
        def __init__(
            self,
            data: xr.DataArray,
            weights: xr.DataArray,
            auxiliary: xr.DataArray,
        ) -> None:
            super().__init__(data)
            self.weights = weights
            self.auxiliary = auxiliary

        def _persistence_data_items(self) -> Mapping[str, xr.DataArray]:
            return {
                _persistence_constants.SAVED_TOOL_DATA_NAME: self._data,
                "weights": self.weights,
                "auxiliary": self.auxiliary,
            }

        def validate_update_inputs(
            self, inputs: Mapping[str, xr.DataArray]
        ) -> Mapping[str, xr.DataArray]:
            events.append("validate")
            if set(inputs) != {"data", "weights"}:
                raise ValueError("incomplete inputs")
            return dict(inputs)

        def _cancel_background_work(self, *, timeout_ms: int) -> bool:
            assert timeout_ms == self.BACKGROUND_TASK_TIMEOUT_MS
            events.append("cancel")
            return True

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            events.append("update")
            self._data = inputs["data"]
            self.weights = inputs["weights"]

        def _restore_persistence_data_items(
            self, data_items: Mapping[str, xr.DataArray], ds: xr.Dataset
        ) -> None:
            assert ds.attrs["marker"] == "replacement"
            events.append("restore")
            self.auxiliary = data_items["auxiliary"]

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("y", "x"), name="data")
    weights = xr.full_like(data, 0.5).rename("weights")
    auxiliary = xr.DataArray(1.0)
    tool = _TwoInputPersistenceTool(data, weights, auxiliary)
    qtbot.addWidget(tool)
    bindings = (
        ScriptInput(name="data", node_uid="data-node"),
        ScriptInput(name="weights", node_uid="weights-node"),
    )
    tool.set_script_inputs(
        bindings,
        primary_input="data",
        auto_update=True,
        state="stale",
    )

    saved_name = _persistence_constants.SAVED_TOOL_DATA_NAME
    replacement_data = (data + 10.0).rename("stored-data")
    replacement_weights = (weights + 1.0).rename("stored-weights")
    replacement_auxiliary = xr.DataArray(2.0)
    replacement_ds = xr.Dataset(attrs={"marker": "replacement"})

    for incomplete, missing in (
        ({saved_name: replacement_data}, "weights"),
        ({"weights": replacement_weights}, saved_name),
    ):
        with pytest.raises(ValueError, match=rf"missing '{missing}'"):
            tool._replace_persistence_data_items(incomplete, replacement_ds)
    assert events == []

    tool._replace_persistence_data_items(
        {
            saved_name: replacement_data,
            "weights": replacement_weights,
            "auxiliary": replacement_auxiliary,
        },
        replacement_ds,
    )

    assert events == ["validate", "cancel", "update", "restore"]
    xr.testing.assert_identical(tool.tool_data, replacement_data.rename(data.name))
    xr.testing.assert_identical(tool.weights, replacement_weights)
    xr.testing.assert_identical(tool.auxiliary, replacement_auxiliary)
    assert tool.script_inputs == bindings
    assert tool.primary_input == "data"
    assert tool.source_auto_update is True
    assert tool.source_state == "stale"

    monkeypatch.setattr(tool, "update_inputs", lambda _inputs: False)
    with pytest.raises(RuntimeError, match="replacement was deferred"):
        tool._replace_persistence_data_items(
            {saved_name: replacement_data, "weights": replacement_weights},
            replacement_ds,
        )


def test_source_free_persistence_replacement_requires_direct_restore(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims="x")
    saved_name = _persistence_constants.SAVED_TOOL_DATA_NAME
    tool = _PersistentTool(data)
    qtbot.addWidget(tool)
    with pytest.raises(NotImplementedError, match="_restore_persistence_data_items"):
        tool._replace_persistence_data_items({saved_name: data + 1.0}, xr.Dataset())

    class _DirectRestoreTool(_PersistentTool):
        def _restore_persistence_data_items(
            self, data_items: Mapping[str, xr.DataArray], ds: xr.Dataset
        ) -> None:
            del ds
            self._data = data_items[saved_name]

    direct = _DirectRestoreTool(data)
    qtbot.addWidget(direct)
    replacement = data + 2.0
    direct._replace_persistence_data_items({saved_name: replacement}, xr.Dataset())
    xr.testing.assert_identical(direct.tool_data, replacement)


def test_tool_window_deferred_named_input_update_commits_current_bindings(
    qtbot,
) -> None:
    class _DeferredMultiInputTool(_PersistentTool):
        def _persistence_data_items(self) -> Mapping[str, xr.DataArray]:
            return {
                _persistence_constants.SAVED_TOOL_DATA_NAME: self._data,
                "weights": self.weights,
            }

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            self.weights = inputs["weights"]
            self._data = inputs["data"] * inputs["weights"]
            self._defer_source_refresh()
            return False

    data = xr.DataArray([1.0, 2.0], dims="x")
    weights = xr.DataArray([3.0, 4.0], dims="x")
    old_bindings = tuple(
        ScriptInput(
            name=name,
            node_uid=f"{name}-node",
            node_snapshot_token=f"old-{name}",
        )
        for name in ("data", "weights")
    )
    refreshed_bindings = tuple(
        item.model_copy(
            update={"node_snapshot_token": f"new-{item.name}"},
        )
        for item in old_bindings
    )
    tool = _DeferredMultiInputTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs(
        old_bindings,
        primary_input="data",
        auto_update=True,
    )

    assert not tool._apply_inputs(
        {"data": data, "weights": weights},
        refreshed_bindings,
    )
    assert tool.source_state == "stale"
    assert tool.script_inputs == old_bindings
    saved_inputs = json.loads(tool.to_dataset().attrs["tool_script_inputs"])
    assert tuple(item["node_snapshot_token"] for item in saved_inputs) == (
        "old-data",
        "old-weights",
    )

    tool.finalize_source_refresh()

    assert tool.source_state == "fresh"
    assert tool.script_inputs == refreshed_bindings
    xr.testing.assert_identical(tool.tool_data, data * weights)


def test_tool_window_false_update_discards_pending_bindings(qtbot) -> None:
    class _RejectedInputTool(_PersistentTool):
        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            del inputs
            return False

    data = xr.DataArray([1.0, 2.0], dims="x")
    old_snapshot = "old"
    old_binding = ScriptInput(name="data", node_snapshot_token=old_snapshot)
    refreshed_binding = old_binding.model_copy(update={"node_snapshot_token": "new"})
    tool = _RejectedInputTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs((old_binding,), primary_input="data")

    assert not tool._apply_inputs({"data": data + 1.0}, (refreshed_binding,))
    assert tool.source_state == "stale"
    assert tool.script_inputs == (old_binding,)
    assert tool._input_state().pending is None
    assert tool._source_refresh_deferred is False


def test_tool_window_false_update_clears_reentrant_rerun(qtbot) -> None:
    class _ReentrantRejectedInputTool(_PersistentTool):
        def __init__(self, data: xr.DataArray) -> None:
            super().__init__(data)
            self.update_calls = 0

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            del inputs
            self.update_calls += 1
            self.handle_input_sources_replaced()
            return False

    data = xr.DataArray([1.0, 2.0], dims="x")
    old_snapshot = "old"
    binding = ScriptInput(name="data", node_snapshot_token=old_snapshot)
    refreshed_binding = binding.model_copy(update={"node_snapshot_token": "new"})
    tool = _ReentrantRejectedInputTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs((binding,), primary_input="data", auto_update=True)
    tool._set_input_resolver(lambda: ({"data": data + 2.0}, (refreshed_binding,)))

    assert not tool._apply_inputs({"data": data + 1.0}, (refreshed_binding,))

    assert tool.update_calls == 1
    assert tool.source_state == "stale"
    assert tool._source_refresh_rerun_requested is False
    assert tool._input_state().pending is None


def test_tool_window_abort_discards_deferred_bindings_without_data_signal(
    qtbot,
) -> None:
    class _DeferredInputTool(_PersistentTool):
        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            del inputs
            self._defer_source_refresh()
            return False

    data = xr.DataArray([1.0, 2.0], dims="x")
    old_snapshot = "old"
    old_binding = ScriptInput(name="data", node_snapshot_token=old_snapshot)
    refreshed_binding = old_binding.model_copy(update={"node_snapshot_token": "new"})
    tool = _DeferredInputTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs((old_binding,), primary_input="data")
    data_changes: list[None] = []
    tool.sigDataChanged.connect(lambda: data_changes.append(None))
    revision = tool.provenance_revision

    assert not tool._apply_inputs({"data": data + 1.0}, (refreshed_binding,))
    tool.abort_source_refresh()

    assert tool.source_state == "stale"
    assert tool.script_inputs == (old_binding,)
    assert tool._input_state().pending is None
    assert tool._source_refresh_deferred is False
    assert tool.provenance_revision == revision
    assert data_changes == []


def test_tool_window_standalone_deferred_refresh_coalesces_latest_input(
    qtbot,
) -> None:
    initial = xr.DataArray([1.0, 2.0], dims="x")
    first = initial + 10.0
    latest = initial + 20.0
    initial_snapshot = "initial"
    binding = ScriptInput(name="data", node_snapshot_token=initial_snapshot)
    resolved: dict[str, typing.Any] = {"data": first, "snapshot": "first"}

    def resolve_inputs() -> tuple[dict[str, xr.DataArray], tuple[ScriptInput, ...]]:
        return {"data": resolved["data"]}, (
            binding.model_copy(update={"node_snapshot_token": resolved["snapshot"]}),
        )

    tool = _DeferredInputTool(initial)
    qtbot.addWidget(tool)
    tool.set_script_inputs(
        (binding,),
        primary_input="data",
        auto_update=True,
    )
    tool._set_input_resolver(resolve_inputs)

    tool.handle_input_sources_replaced()
    assert tool.update_calls == 1
    latest_snapshot = "latest"
    resolved["data"] = latest
    resolved["snapshot"] = latest_snapshot
    tool.handle_input_sources_replaced()
    assert tool.update_calls == 1

    tool.finish_deferred_update()
    assert tool.update_calls == 1
    assert tool.events == ["update-1", "cleanup-1"]
    qtbot.wait_until(lambda: tool.update_calls == 2)
    assert tool.events == ["update-1", "cleanup-1", "update-2"]
    assert tool._source_refresh_deferred is True
    tool.finish_deferred_update()

    assert tool.source_state == "fresh"
    assert tool.script_inputs[0].node_snapshot_token == latest_snapshot
    xr.testing.assert_identical(tool.tool_data, latest)


def test_tool_window_standalone_rerun_stops_when_auto_update_is_disabled(
    qtbot,
) -> None:
    initial = xr.DataArray([1.0, 2.0], dims="x")
    completed = initial + 10.0
    latest = initial + 20.0
    initial_snapshot = "initial"
    completed_snapshot = "completed"
    binding = ScriptInput(name="data", node_snapshot_token=initial_snapshot)
    resolved: dict[str, typing.Any] = {
        "data": completed,
        "snapshot": completed_snapshot,
    }

    def resolve_inputs() -> tuple[dict[str, xr.DataArray], tuple[ScriptInput, ...]]:
        return {"data": resolved["data"]}, (
            binding.model_copy(update={"node_snapshot_token": resolved["snapshot"]}),
        )

    tool = _DeferredInputTool(initial)
    qtbot.addWidget(tool)
    tool.set_script_inputs((binding,), primary_input="data", auto_update=True)
    tool._set_input_resolver(resolve_inputs)

    tool.handle_input_sources_replaced()
    resolved["data"] = latest
    resolved["snapshot"] = "latest"
    tool.handle_input_sources_replaced()
    tool.finish_deferred_update()
    tool._set_source_auto_update(False)
    qtbot.wait(10)

    assert tool.events == ["update-1", "cleanup-1"]
    assert tool.update_calls == 1
    assert tool.source_state == "stale"
    assert tool.script_inputs[0].node_snapshot_token == completed_snapshot
    xr.testing.assert_identical(tool.tool_data, completed)


@pytest.mark.parametrize(
    "started_automatically",
    [False, True],
    ids=["manual-update", "disabled-during-update"],
)
def test_tool_window_deferred_refresh_respects_disabled_auto_update(
    qtbot,
    started_automatically: bool,
) -> None:
    initial = xr.DataArray([1.0, 2.0], dims="x")
    first = initial + 10.0
    latest = initial + 20.0
    initial_snapshot = "initial"
    first_snapshot = "first"
    latest_snapshot = "latest"
    binding = ScriptInput(name="data", node_snapshot_token=initial_snapshot)
    resolved: dict[str, typing.Any] = {
        "data": first,
        "snapshot": first_snapshot,
    }

    def resolve_inputs() -> tuple[dict[str, xr.DataArray], tuple[ScriptInput, ...]]:
        return {"data": resolved["data"]}, (
            binding.model_copy(update={"node_snapshot_token": resolved["snapshot"]}),
        )

    tool = _DeferredInputTool(initial)
    qtbot.addWidget(tool)
    tool.set_script_inputs(
        (binding,),
        primary_input="data",
        auto_update=started_automatically,
    )
    tool._set_input_resolver(resolve_inputs)

    if started_automatically:
        tool.handle_input_sources_replaced()
        tool._set_source_auto_update(False)
    else:
        assert not tool._update_from_input_source()
    assert tool.update_calls == 1

    resolved["data"] = latest
    resolved["snapshot"] = latest_snapshot
    tool.handle_input_sources_replaced()
    tool.finish_deferred_update()
    qtbot.wait(10)

    assert tool.update_calls == 1
    assert tool.source_state == "stale"
    assert tool._source_refresh_rerun_requested is False
    assert tool.script_inputs[0].node_snapshot_token == first_snapshot
    xr.testing.assert_identical(tool.tool_data, first)


@pytest.mark.parametrize("auto_update", [False, True])
def test_tool_window_standalone_abort_rerun_waits_for_event_loop(
    qtbot,
    auto_update: bool,
) -> None:
    class _DeferredInputTool(_PersistentTool):
        def __init__(self, data: xr.DataArray) -> None:
            super().__init__(data)
            self.update_calls = 0

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            del inputs
            self.update_calls += 1
            self._defer_source_refresh()
            return False

    data = xr.DataArray([1.0, 2.0], dims="x")
    old_snapshot = "old"
    binding = ScriptInput(name="data", node_snapshot_token=old_snapshot)
    refreshed_binding = binding.model_copy(update={"node_snapshot_token": "new"})
    tool = _DeferredInputTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs((binding,), primary_input="data", auto_update=auto_update)
    tool._set_input_resolver(lambda: ({"data": data + 1.0}, (refreshed_binding,)))

    if auto_update:
        tool.handle_input_sources_replaced()
    else:
        assert not tool._update_from_input_source()
    tool.handle_input_sources_replaced()
    assert tool.update_calls == 1

    tool.abort_source_refresh()
    assert tool.update_calls == 1
    if not auto_update:
        qtbot.wait(10)
        assert tool.source_state == "stale"
        assert tool._source_refresh_rerun_requested is False
        return
    qtbot.wait_until(lambda: tool.update_calls == 2)

    assert tool._source_refresh_deferred is True
    assert tool.script_inputs == (binding,)
    tool.abort_source_refresh()


def test_tool_window_failed_named_input_update_discards_pending_bindings(qtbot) -> None:
    class _FailingMultiInputTool(_PersistentTool):
        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            raise RuntimeError("update failed")

    data = xr.DataArray([1.0, 2.0], dims="x")
    old_bindings = tuple(
        ScriptInput(name=name, node_snapshot_token=f"old-{name}")
        for name in ("data", "weights")
    )
    refreshed_bindings = tuple(
        item.model_copy(update={"node_snapshot_token": f"new-{item.name}"})
        for item in old_bindings
    )
    tool = _FailingMultiInputTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs(old_bindings, primary_input="data")

    with pytest.raises(RuntimeError, match="update failed"):
        tool._apply_inputs(
            {"data": data, "weights": data},
            refreshed_bindings,
        )

    assert tool.script_inputs == old_bindings
    assert tool._input_state().pending is None


def test_tool_window_rebinding_discards_deferred_named_input_bindings(qtbot) -> None:
    class _DeferredMultiInputTool(_PersistentTool):
        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
            self._defer_source_refresh()
            return False

    data = xr.DataArray([1.0, 2.0], dims="x")
    old_bindings = tuple(
        ScriptInput(name=name, node_snapshot_token=f"old-{name}")
        for name in ("data", "weights")
    )
    refreshed_bindings = tuple(
        item.model_copy(
            update={"node_snapshot_token": f"new-{item.name}"},
        )
        for item in old_bindings
    )
    replacement_bindings = tuple(
        item.model_copy(
            update={"node_snapshot_token": f"replacement-{item.name}"},
        )
        for item in old_bindings
    )
    tool = _DeferredMultiInputTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs(
        old_bindings,
        primary_input="data",
        auto_update=True,
    )

    assert not tool._apply_inputs(
        {"data": data, "weights": data},
        refreshed_bindings,
    )
    pending_bindings = tool._input_state().pending
    invalid_contracts = (
        (
            (old_bindings[0].model_copy(update={"name": "renamed"}), old_bindings[1]),
            "data",
        ),
        (tuple(reversed(old_bindings)), "data"),
        (
            (
                old_bindings[0],
                old_bindings[1].model_copy(update={"data_role": "source"}),
            ),
            "data",
        ),
        (
            (
                old_bindings[0],
                old_bindings[1].model_copy(
                    update={"source_spec": full_data().model_dump(mode="json")}
                ),
            ),
            "data",
        ),
        ((), None),
        (old_bindings, "weights"),
    )
    for invalid_bindings, primary_input in invalid_contracts:
        with pytest.raises(ValueError, match="fixed"):
            tool.set_script_inputs(
                invalid_bindings,
                primary_input=primary_input,
                auto_update=True,
            )
        assert tool.script_inputs == old_bindings
        assert tool._input_state().pending == pending_bindings

    invalid_refresh = (
        refreshed_bindings[0],
        refreshed_bindings[1].model_copy(update={"data_role": "source"}),
    )
    with pytest.raises(ValueError, match="fixed input binding"):
        tool._apply_inputs(
            {"data": data, "weights": data},
            invalid_refresh,
        )
    assert tool._input_state().pending == pending_bindings

    tool.set_script_inputs(
        replacement_bindings,
        primary_input="data",
        auto_update=True,
    )
    tool.finalize_source_refresh()

    assert tool.script_inputs == replacement_bindings


def test_tool_window_dataset_migrates_legacy_input_metadata(qtbot) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",), coords={"x": np.arange(4)})
    tool = _PersistentTool(data.isel(x=slice(1, 3)))
    qtbot.addWidget(tool)

    source_binding = ImageToolSelectionSourceBinding(
        selection_mode="isel",
        selection_indexers={"x": slice(1, 3)},
    )
    source_spec = source_binding.materialize(data)
    saved = tool.to_dataset()
    saved.attrs["tool_source_spec"] = json.dumps(source_spec.model_dump(mode="json"))
    saved.attrs["tool_source_binding"] = json.dumps(
        ImageToolSelectionSourceBinding(
            selection_mode="isel",
            selection_indexers={"x": 0},
        ).model_dump(mode="json")
    )

    restored = erlab.interactive.utils.ToolWindow.from_dataset(saved)
    qtbot.addWidget(restored)

    assert isinstance(restored, _PersistentTool)
    assert restored.primary_input == "data"
    assert len(restored.script_inputs) == 1
    assert restored.script_inputs[0].parsed_source_spec() == source_spec

    legacy = _PersistentTool(data.isel(x=slice(1, 3))).to_dataset()
    legacy.attrs["tool_source_binding"] = json.dumps(
        source_binding.model_dump(mode="json")
    )
    legacy_restored = erlab.interactive.utils.ToolWindow.from_dataset(
        legacy,
        _source_parent_data=data,
    )
    qtbot.addWidget(legacy_restored)

    assert isinstance(legacy_restored, _PersistentTool)
    assert legacy_restored.primary_input == "data"
    assert len(legacy_restored.script_inputs) == 1
    assert legacy_restored.script_inputs[0].parsed_source_spec() == source_spec

    legacy.attrs["tool_source_spec"] = "{not-json"
    legacy.attrs["tool_input_provenance_spec"] = "{not-json"
    fallback_restored = erlab.interactive.utils.ToolWindow.from_dataset(
        legacy,
        _source_parent_data=data,
    )
    qtbot.addWidget(fallback_restored)

    assert fallback_restored.script_inputs[0].parsed_source_spec() == source_spec


@pytest.mark.parametrize("attribute_format", ["unary", "named"])
def test_tool_window_legacy_input_fallback_replays_source_transform_once(
    qtbot,
    tmp_path,
    attribute_format,
) -> None:
    data = xr.DataArray(
        np.arange(6.0),
        dims=("x",),
        coords={"x": np.arange(6)},
        name="data",
    )
    path = tmp_path / "legacy-input.nc"
    data.to_netcdf(path)
    source_spec = selection(IselOperation(kwargs={"x": slice(1, 5, 2)}))
    parent_spec = file_load(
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
                selection=FileDataSelection(kind="dataarray"),
            ),
        ),
    )
    complete_fallback = compose_full_provenance(parent_spec, source_spec)
    assert complete_fallback is not None
    expected = source_spec.apply(data)
    saved = _PersistentTool(expected).to_dataset()
    if attribute_format == "unary":
        saved.attrs["tool_source_spec"] = json.dumps(
            source_spec.model_dump(mode="json")
        )
        saved.attrs["tool_input_provenance_spec"] = json.dumps(
            complete_fallback.model_dump(mode="json")
        )
    else:
        saved.attrs["tool_script_inputs"] = json.dumps(
            [
                {
                    "name": "data",
                    "source_spec": source_spec.model_dump(mode="json"),
                    "provenance_spec": complete_fallback.model_dump(mode="json"),
                }
            ]
        )
        saved.attrs["tool_primary_input"] = "data"

    restored = erlab.interactive.utils.ToolWindow.from_dataset(saved)
    qtbot.addWidget(restored)
    resolved, _refreshed = rebuild_script_inputs(restored.script_inputs)

    xr.testing.assert_identical(resolved["data"], expected)
    assert restored.script_inputs[0].input_version == 2
    assert restored.script_inputs[0].parsed_provenance_spec() == complete_fallback
    assert restored.script_inputs[0].fallback_role == "resolved"
    roundtrip_inputs, _ = restored._saved_script_input_metadata(
        restored.to_dataset().attrs
    )
    assert roundtrip_inputs == restored.script_inputs


def test_tool_window_saved_reference_requires_matching_resolved_data(qtbot) -> None:
    parent_data = xr.DataArray(np.arange(4.0), dims=("x",), coords={"x": range(4)})
    tool_data = parent_data.isel(x=slice(0, 2))
    tool_data_with_scalar = tool_data.assign_coords(hv=21.2)
    tool = _PersistentTool(tool_data)
    qtbot.addWidget(tool)

    assert (
        erlab.interactive.utils.ToolWindow._reference_resolves_current_tool_data(
            tool_data.expand_dims("z"), tool_data
        )
        is False
    )
    assert (
        erlab.interactive.utils.ToolWindow._reference_resolves_current_tool_data(
            parent_data, tool_data
        )
        is False
    )
    assert (
        erlab.interactive.utils.ToolWindow._reference_resolves_current_tool_data(
            tool_data.rename({"x": "y"}), tool_data
        )
        is False
    )
    square_data = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=("x", "y"))
    assert (
        erlab.interactive.utils.ToolWindow._reference_resolves_current_tool_data(
            square_data.transpose("y", "x"), square_data
        )
        is False
    )
    assert (
        erlab.interactive.utils.ToolWindow._reference_resolves_current_tool_data(
            tool_data, tool_data_with_scalar
        )
        is False
    )
    assert (
        erlab.interactive.utils.ToolWindow._reference_resolves_current_tool_data(
            tool_data.assign_coords(hv=21.3), tool_data_with_scalar
        )
        is False
    )
    assert (
        erlab.interactive.utils.ToolWindow._reference_resolves_current_tool_data(
            tool_data.assign_coords(x=tool_data.x + 1), tool_data
        )
        is False
    )
    assert (
        erlab.interactive.utils.ToolWindow._reference_resolves_current_tool_data(
            tool_data, tool_data
        )
        is True
    )

    tool.set_script_inputs(
        (
            ScriptInput(
                name="data",
                node_uid="parent",
                source_spec=full_data(
                    IselOperation(kwargs={"x": slice(0, 2)})
                ).model_dump(mode="json"),
            ),
        ),
        primary_input="data",
        state="fresh",
    )
    with tool._save_tool_data_reference_context(available_node_uids=frozenset()):
        assert (
            tool._tool_data_reference_payload(
                _persistence_constants.SAVED_TOOL_DATA_NAME,
                tool_data,
            )
            is None
        )


def test_tool_window_dataset_ignores_invalid_saved_provenance(
    qtbot,
    caplog,
) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",), coords={"x": np.arange(4)})
    tool = _PersistentTool(data)
    qtbot.addWidget(tool)
    ds = tool.to_dataset()
    ds.attrs["tool_source_spec"] = "{not-json"
    ds.attrs["tool_source_binding"] = "{not-json"
    ds.attrs["tool_input_provenance_spec"] = "{not-json"
    ds.attrs["tool_script_inputs"] = "{not-json"

    with caplog.at_level("WARNING", logger="erlab.interactive.utils"):
        restored = erlab.interactive.utils.ToolWindow.from_dataset(ds)
    qtbot.addWidget(restored)

    assert isinstance(restored, _PersistentTool)
    assert restored.script_inputs == ()
    assert restored.primary_input is None
    assert "Ignoring invalid saved ToolWindow script inputs" in caplog.text
    assert "Ignoring invalid legacy ToolWindow input metadata" in caplog.text


def test_application_quit_requested_handles_missing_and_closing_app(
    monkeypatch,
) -> None:
    class _ClosingApp:
        def closingDown(self) -> bool:
            return True

        def property(self, _name: str) -> bool:
            return False

        def processEvents(self) -> None:
            return

    monkeypatch.setattr(
        erlab.interactive.utils.QtWidgets.QApplication,
        "instance",
        staticmethod(lambda: None),
    )
    assert not erlab.interactive.utils._application_quit_requested()

    monkeypatch.setattr(
        erlab.interactive.utils.QtWidgets.QApplication,
        "instance",
        staticmethod(_ClosingApp),
    )
    assert erlab.interactive.utils._application_quit_requested()


def test_tool_window_rejects_invalid_reference_payload(qtbot) -> None:
    class _PayloadTool(_PersistentTool):
        def __init__(self, data: xr.DataArray, payload: object) -> None:
            super().__init__(data)
            self._payload = payload

        def _tool_data_reference_payload(
            self, variable_name: str, data: xr.DataArray
        ) -> dict[str, typing.Any] | None:
            del variable_name, data
            return typing.cast("dict[str, typing.Any] | None", self._payload)

    data = xr.DataArray(np.arange(2.0), dims=("x",))

    list_payload_tool = _PayloadTool(data, ["not", "a", "dict"])
    qtbot.addWidget(list_payload_tool)
    with pytest.raises(TypeError, match="must be a dictionary"):
        list_payload_tool._reference_saved_tool_data(
            _persistence_constants.SAVED_TOOL_DATA_NAME, data
        )

    missing_kind_tool = _PayloadTool(data, {"kind": ""})
    qtbot.addWidget(missing_kind_tool)
    with pytest.raises(ValueError, match="non-empty kind"):
        missing_kind_tool._reference_saved_tool_data(
            _persistence_constants.SAVED_TOOL_DATA_NAME, data
        )


def test_tool_window_rejects_invalid_persistence_data_items(qtbot) -> None:
    class _BadItemsTool(_PersistentTool):
        def __init__(self, data: xr.DataArray, items: dict[str, xr.DataArray]) -> None:
            super().__init__(data)
            self._items = items

        def _persistence_data_items(self) -> dict[str, xr.DataArray]:
            return self._items

    data = xr.DataArray(np.arange(2.0), dims=("x",))

    missing_primary = _BadItemsTool(data, {"secondary": data})
    qtbot.addWidget(missing_primary)
    with pytest.raises(ValueError, match="must include"):
        missing_primary.to_dataset()

    empty_name = _BadItemsTool(
        data,
        {
            _persistence_constants.SAVED_TOOL_DATA_NAME: data,
            "": data,
        },
    )
    qtbot.addWidget(empty_name)
    with pytest.raises(ValueError, match="non-empty"):
        empty_name.to_dataset()


def test_tool_window_rejects_invalid_saved_reference_metadata() -> None:
    ds = xr.Dataset({_persistence_constants.SAVED_TOOL_DATA_NAME: xr.DataArray(0)})
    ds.attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR] = ["not-json"]
    with pytest.raises(TypeError, match="JSON text"):
        erlab.interactive.utils.ToolWindow._saved_tool_data_references(ds)

    ds.attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR] = json.dumps([])
    with pytest.raises(TypeError, match="JSON object"):
        erlab.interactive.utils.ToolWindow._saved_tool_data_references(ds)

    ds.attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR] = json.dumps(
        {"": {"kind": "manager_node"}}
    )
    with pytest.raises(TypeError, match="names must be strings"):
        erlab.interactive.utils.ToolWindow._saved_tool_data_references(ds)

    ds.attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR] = json.dumps(
        {"data": "manager_node"}
    )
    with pytest.raises(TypeError, match="must be an object"):
        erlab.interactive.utils.ToolWindow._saved_tool_data_references(ds)


def test_tool_window_rejects_unreplayable_saved_source_reference() -> None:
    data = xr.DataArray(np.arange(2.0), dims=("x",))
    tool = _PersistentTool(data)
    ds = tool.to_dataset()

    for raw_source_spec in (
        None,
        json.dumps(None),
        json.dumps(
            script(
                ScriptCodeOperation(label="derive", code="out = data"),
                start_label="Start from data",
                active_name="out",
            ).model_dump(mode="json")
        ),
    ):
        if raw_source_spec is None:
            ds.attrs.pop("tool_source_spec", None)
        else:
            ds.attrs["tool_source_spec"] = raw_source_spec
        with pytest.raises(ValueError, match="not replayable"):
            erlab.interactive.utils.ToolWindow._resolve_saved_tool_data_reference(
                "data",
                {"kind": "parent_source"},
                ds,
                source_parent_data=data,
                reference_resolver=None,
            )


@pytest.mark.parametrize("name", ["denoised", "unknown"])
def test_tool_window_requires_the_saved_graph_result(name) -> None:
    from erlab.interactive._dntool import DenoiseTool

    with pytest.raises(ValueError, match=name):
        DenoiseTool._resolve_saved_tool_data_reference(
            name,
            {"kind": "graph_result"},
            xr.Dataset(),
            source_parent_data=None,
            reference_resolver=lambda _reference: None,
        )


def test_tool_window_resolves_saved_reference_errors() -> None:
    data = xr.DataArray(np.arange(2.0), dims=("x",))
    ds = xr.Dataset({_persistence_constants.SAVED_TOOL_DATA_NAME: data})

    with pytest.raises(ValueError, match="parent data is unavailable"):
        erlab.interactive.utils.ToolWindow._resolve_saved_tool_data_reference(
            "data",
            {"kind": "parent_source"},
            ds,
            source_parent_data=None,
            reference_resolver=None,
        )

    with pytest.raises(ValueError, match="no manager-node resolver"):
        erlab.interactive.utils.ToolWindow._resolve_saved_tool_data_reference(
            "data",
            {"kind": "manager_node"},
            ds,
            source_parent_data=None,
            reference_resolver=None,
        )

    with pytest.raises(ValueError, match="could not be resolved"):
        erlab.interactive.utils.ToolWindow._resolve_saved_tool_data_reference(
            "data",
            {"kind": "manager_node", "node_uid": "missing"},
            ds,
            source_parent_data=None,
            reference_resolver=lambda _reference: None,
        )

    with pytest.raises(ValueError, match="Unsupported"):
        erlab.interactive.utils.ToolWindow._resolve_saved_tool_data_reference(
            "data",
            {"kind": "unexpected"},
            ds,
            source_parent_data=None,
            reference_resolver=None,
        )


def test_tool_window_saved_source_reference_authorizes_before_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",), coords={"x": np.arange(4.0)})
    operation = _expression_fit_operation()
    ds = xr.Dataset({_persistence_constants.SAVED_TOOL_DATA_NAME: data})
    ds.attrs[_persistence_constants.TOOL_SOURCE_SPEC_ATTR] = json.dumps(
        full_data(operation).model_dump(mode="json")
    )
    executions: list[None] = []

    def apply(
        operation: ModelFitOperation,
        source: xr.DataArray,
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        entries = provenance_operation_code_trust_entries(
            operation,
            location_prefix="runtime-operation",
        )
        assert execution_capability_allows(authorization, entries)
        executions.append(None)
        return source

    monkeypatch.setattr(ModelFitOperation, "apply", apply)

    with pytest.raises(ValueError, match="untrusted code"):
        erlab.interactive.utils.ToolWindow._resolve_saved_tool_data_reference(
            "data",
            {"kind": "parent_source"},
            ds,
            source_parent_data=data,
            reference_resolver=None,
            document_trust=untrusted_document_trust(),
        )
    assert executions == []

    resolved = erlab.interactive.utils.ToolWindow._resolve_saved_tool_data_reference(
        "data",
        {"kind": "parent_source"},
        ds,
        source_parent_data=data,
        reference_resolver=None,
        document_trust=new_document_trust(),
    )
    xr.testing.assert_identical(resolved, data)
    assert executions == [None]


def test_tool_window_manifest_includes_saved_source_expressions() -> None:
    script_input = ScriptInput(
        name="data",
        source_spec=full_data(_expression_fit_operation()).model_dump(mode="json"),
    )
    attrs = erlab.interactive.utils.ToolWindow._saved_script_input_attrs(
        (script_input,),
        "data",
    )

    manifest = _PersistentTool._code_trust_manifest_from_saved_metadata(
        _PersistentToolState(),
        attrs,
    )

    assert manifest is not None
    assert [entry.feature for entry in manifest.entries] == [
        "erlab.provenance.model-fit-parameter-expression"
    ]
    assert manifest.entries[0].location == (
        "tool-inputs/0:data/source/operations/0/parameters/c1"
    )


def test_tool_window_saved_script_input_attrs_validate_primary_input() -> None:
    assert erlab.interactive.utils.ToolWindow._saved_script_input_attrs((), None) == {}

    with pytest.raises(ValueError, match="requires at least"):
        erlab.interactive.utils.ToolWindow._saved_script_input_attrs((), "data")
    with pytest.raises(ValueError, match="must name"):
        erlab.interactive.utils.ToolWindow._saved_script_input_attrs(
            (ScriptInput(name="data"),),
            "missing",
        )


def test_tool_window_current_manifest_includes_input_expressions(qtbot) -> None:
    data = xr.DataArray(np.arange(3.0), dims="x")
    tool = _PersistentTool(data)
    qtbot.addWidget(tool)

    assert tool._current_code_trust_manifest() is None

    tool.set_script_inputs(
        (
            ScriptInput(
                name="data",
                provenance_spec=full_data(_expression_fit_operation()).model_dump(
                    mode="json"
                ),
            ),
        ),
        primary_input="data",
    )
    manifest = tool._current_code_trust_manifest()

    assert manifest is not None
    assert [entry.feature for entry in manifest.entries] == [
        "erlab.provenance.model-fit-parameter-expression"
    ]
    assert manifest.entries[0].location == (
        "tool-inputs/0:data/provenance/operations/0/parameters/c1"
    )


def _released_tool_fit_input(kind: str):
    import base64

    import xarray_lmfit

    from erlab._provenance._code import _FIT_DATASET_MARKER
    from erlab._provenance._operations import CorrectWithEdgeOperation

    fitted = _fit_dataset_with_hint(
        "callable" if kind == "callable" else f"erlab-{kind}"
    )
    buffer = io.BytesIO()
    xarray_lmfit.save_fit(fitted, buffer, engine="h5netcdf", invalid_netcdf=True)
    operation = CorrectWithEdgeOperation(
        edge_fit={_FIT_DATASET_MARKER: base64.b64encode(buffer.getvalue()).decode()},
        shift_coords=False,
    )
    energy = np.linspace(-3.0, 3.0, 31)
    data = xr.DataArray(
        np.exp(-((energy[None, :] - fitted.alpha.values[:, None]) ** 2)),
        dims=("alpha", "eV"),
        coords={"alpha": fitted.alpha, "eV": energy},
    )
    expected = erlab.analysis.gold.correct_with_edge(data, fitted, shift_coords=False)
    provenance = full_data(operation).model_dump(mode="json")
    return (
        data,
        expected,
        ScriptInput(name="data", source_spec=provenance, provenance_spec=provenance),
    )


@pytest.mark.parametrize("kind", ["builtin", "expression", "callable"])
@pytest.mark.parametrize("signed", [False, True])
def test_standalone_tool_adopts_released_fit_provenance(
    qtbot, tmp_path, monkeypatch, kind, signed
) -> None:
    from erlab.analysis.fit import _serialization as fit_serialization
    from erlab.interactive._code_trust import document_trust_is_trusted
    from erlab.interactive._code_trust._application import (
        reset_saved_code_trust,
        save_document_trust,
    )

    data, expected, saved_input = _released_tool_fit_input(kind)
    original = _PersistentTool(expected)
    qtbot.addWidget(original)
    released = original.to_dataset()
    released.attrs.update(original._saved_script_input_attrs((saved_input,), "data"))
    manifest = original._code_trust_manifest_from_saved_metadata(
        original.tool_status, released.attrs
    )
    assert manifest is not None
    assert manifest.entries
    if signed:
        _trust, stored = save_document_trust(new_document_trust(), manifest)
        assert stored
    path = tmp_path / "released-tool.h5"
    released.to_netcdf(path, engine="h5netcdf", invalid_netcdf=True)

    loads: list[str] = []
    load_result = fit_serialization.loads_result

    def tracked_load(serialized):
        loads.append(serialized)
        return load_result(serialized)

    monkeypatch.setattr(fit_serialization, "loads_result", tracked_load)
    restored = _PersistentTool.from_file(path)
    qtbot.addWidget(restored)
    assert document_trust_is_trusted(restored._current_document_trust()) is signed
    if not signed:
        assert restored.script_inputs == (saved_input,)
        restored.to_file(tmp_path / "unapproved-tool.h5")
        assert restored.script_inputs == (saved_input,)
        monkeypatch.setattr(
            erlab.interactive.utils,
            "confirm_code_trust",
            lambda *_args, **_kwargs: False,
        )
        restored._review_code_trust()
        assert restored.script_inputs == (saved_input,)
        assert not document_trust_is_trusted(restored._current_document_trust())
        monkeypatch.setattr(
            erlab.interactive.utils,
            "confirm_code_trust",
            lambda *_args, **_kwargs: True,
        )
        restored._review_code_trust()
    assert document_trust_is_trusted(restored._current_document_trust())
    assert loads == []
    normalized = restored.script_inputs[0]
    assert (normalized != saved_input) is (kind != "callable")
    assert normalized.source_spec == normalized.provenance_spec
    current = restored._current_code_trust_manifest()
    assert bool(current is not None and current.entries) is (kind != "builtin")
    if kind == "expression":
        assert current is not None
        assert all("serialized-callable" not in entry.code for entry in current.entries)
        assert any("2 * line_c1" in entry.code for entry in current.entries)

    spec = normalized.parsed_provenance_spec()
    assert spec is not None
    entries = tuple(
        restored._source_spec_code_trust_entries(spec, location_prefix="use")
    )
    capability = restored._issue_code_execution_capability(entries)
    xr.testing.assert_identical(spec.apply(data, authorization=capability), expected)
    assert loads
    saved = tmp_path / "normalized-tool.h5"
    restored.to_file(saved)
    signed_copy = _PersistentTool.from_file(saved)
    qtbot.addWidget(signed_copy)
    assert document_trust_is_trusted(signed_copy._current_document_trust())
    assert signed_copy.script_inputs == (normalized,)
    reset_saved_code_trust(domain=erlab.interactive.utils._TOOL_INPUT_CODE_TRUST_DOMAIN)
    reopened = _PersistentTool.from_file(saved)
    qtbot.addWidget(reopened)
    assert reopened.script_inputs == (normalized,)
    assert document_trust_is_trusted(reopened._current_document_trust()) is (
        kind == "builtin"
    )
    xr.testing.assert_identical(reopened.tool_data, expected)


def test_standalone_tool_normalizes_approved_provenance_before_save(qtbot) -> None:
    _data, expected, saved_input = _released_tool_fit_input("builtin")
    tool = _PersistentTool(expected)
    qtbot.addWidget(tool)
    tool.set_script_inputs((saved_input,), primary_input="data")

    saved = tool.to_dataset()

    assert tool.script_inputs != (saved_input,)
    assert tool._current_code_trust_manifest() is None
    inputs, primary = tool._saved_script_input_metadata(saved.attrs)
    assert primary == "data"
    assert inputs == tool.script_inputs
    xr.testing.assert_identical(tool.tool_data, expected)


@pytest.mark.parametrize("auto_update", [False, True])
def test_standalone_fit_child_save_refresh_save_preserves_trust(
    qtbot, tmp_path, auto_update
) -> None:
    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive._code_trust import document_trust_is_trusted
    from erlab.interactive._code_trust._core import CodeTrustReason
    from erlab.interactive._fit1d import Fit1DTool
    from erlab.interactive.imagetool._provenance._trust import (
        provenance_code_trust_entries,
    )

    _data, corrected, released_input = _released_tool_fit_input("builtin")
    parent = ImageTool(corrected)
    qtbot.addWidget(parent)
    parent.set_provenance_spec(released_input.parsed_provenance_spec())
    source = selection(IselOperation(kwargs={"alpha": 5}))
    model = erlab.analysis.fit.models.PolynomialModel(1)
    model.set_param_hint("c0", expr="2 * c1")
    child = Fit1DTool(source.apply(corrected), model, model.make_params(c1=0.1))
    sibling = _PersistentTool(source.apply(corrected))
    for tool in (child, sibling):
        qtbot.addWidget(tool)
        tool.set_script_inputs(
            (ScriptInput(name="data", source_spec=source.model_dump(mode="json")),),
            primary_input="data",
            auto_update=auto_update,
        )
        parent.slicer_area.add_tool_window(tool, transfer_to_manager=False)
    child.refit_on_source_update_check.setChecked(False)
    saved = tmp_path / "fit-child.h5"

    child.to_file(saved)

    assert child._current_document_trust().reason == CodeTrustReason.SIGNATURE
    assert not provenance_code_trust_entries(
        parent.provenance_spec, location_prefix="parent"
    )
    assert child.script_inputs[0].parsed_provenance_spec() == parent.provenance_spec
    operation = NormalizeOperation(dims=("eV",), mode="area")
    normalized = operation.apply(corrected)
    parent.set_provenance_spec(parent.provenance_spec.append_operations(operation))
    parent.slicer_area.replace_source_data(normalized)
    if not auto_update:
        assert child.source_state == "stale"
        assert child.reload_source_data()
        assert sibling.reload_source_data()
    assert child.source_state == "fresh"
    assert sibling.source_state == "fresh"
    xr.testing.assert_identical(child.tool_data, source.apply(normalized))
    xr.testing.assert_identical(sibling.tool_data, source.apply(normalized))
    assert child.script_inputs == sibling.script_inputs
    assert child._params["c0"].expr == "2 * c1"

    child.to_file(saved)

    assert child._current_document_trust().reason == CodeTrustReason.SIGNATURE
    entries = child._current_code_trust_manifest().entries
    assert entries
    assert all("serialized-callable" not in entry.code for entry in entries)
    reopened = Fit1DTool.from_file(saved)
    qtbot.addWidget(reopened)
    assert document_trust_is_trusted(reopened._current_document_trust())
    assert reopened._params["c0"].expr == "2 * c1"
    xr.testing.assert_identical(reopened.tool_data, source.apply(normalized))


@pytest.mark.parametrize("nonuniform", [False, True])
def test_standalone_profile_child_replays_source_selection_once(
    qtbot, tmp_path, nonuniform
) -> None:
    from erlab.interactive._fit1d import Fit1DTool

    data = xr.DataArray(
        np.arange(155.0).reshape(31, 5),
        dims=("eV", "alpha"),
        coords={
            "eV": np.linspace(-1.0, 1.0, 31),
            "alpha": [0.0, 1.0, 3.0, 6.0, 10.0] if nonuniform else np.arange(5.0),
        },
        name="spectrum",
    )
    path = tmp_path / "spectrum.nc"
    data.to_netcdf(path)
    parent = ImageTool(
        xr.load_dataarray(path),
        file_path=path,
        load_func=(xr.load_dataarray, {}, FileDataSelection(kind="dataarray")),
    )
    qtbot.addWidget(parent)
    parent.slicer_area.profiles[0].open_in_ftool()
    child = parent.slicer_area._associated_tools_list[-1]
    assert isinstance(child, Fit1DTool)
    qtbot.addWidget(child)
    child.refit_on_source_update_check.setChecked(False)
    expected = child.tool_data.copy(deep=True)
    assert expected.ndim == 1

    for refresh_count in range(3):
        if refresh_count:
            assert child.reload_source_data()
        captured = child.script_inputs[0]
        assert captured.input_version == 2
        assert captured.fallback_role == "raw"
        assert captured.parsed_provenance_spec() == parent.provenance_spec
        resolved, _refreshed = rebuild_script_inputs(child.script_inputs)
        xr.testing.assert_identical(resolved["data"], expected)
        exported = script(
            start_label="Use selected input",
            active_name="data",
            primary_input="data",
            script_inputs=child.script_inputs,
        )
        code = exported.display_code()
        assert code is not None
        namespace = _exec_generated_code(code, {"xr": xr, "erlab": erlab})
        xr.testing.assert_identical(namespace["data"], expected)
        xr.testing.assert_identical(child.tool_data, expected)


def _saved_imagetool_with_fit_provenance(qtbot, tmp_path, kind):
    _data, corrected, released_input = _released_tool_fit_input(kind)
    original = ImageTool(corrected)
    qtbot.addWidget(original)
    original.set_provenance_spec(released_input.parsed_provenance_spec())
    parent_file = tmp_path / "external-imagetool.h5"
    original.to_file(parent_file)
    return parent_file


@pytest.mark.parametrize("kind", ["builtin", "expression", "callable"])
def test_external_imagetool_fit_child_requires_provenance_approval(
    qtbot, tmp_path, monkeypatch, kind
) -> None:
    from erlab.analysis.fit import _serialization as fit_serialization
    from erlab.interactive._code_trust import document_trust_is_trusted
    from erlab.interactive._code_trust._application import reset_saved_code_trust
    from erlab.interactive._fit1d import Fit1DTool

    parent_file = _saved_imagetool_with_fit_provenance(qtbot, tmp_path, kind)
    unapproved_file = tmp_path / "unapproved-child.h5"
    approved_file = tmp_path / "approved-child.h5"
    reset_saved_code_trust(domain=Fit1DTool._CODE_TRUST_DOMAIN)

    def unexpected_decode(*_args, **_kwargs):
        pytest.fail("Unapproved inherited fit provenance must stay opaque")

    with monkeypatch.context() as patch:
        patch.setattr(fit_serialization, "normalize_result", unexpected_decode)
        patch.setattr(fit_serialization, "loads_result", unexpected_decode)
        patch.setattr(lmfit.jsonutils.dill, "loads", unexpected_decode)
        patch.setattr(
            erlab.interactive.utils,
            "confirm_code_trust",
            lambda *_args, **_kwargs: False,
        )
        parent = ImageTool.from_file(parent_file)
        qtbot.addWidget(parent)
        parent.slicer_area.profiles[0].open_in_ftool()
        child = parent.slicer_area._associated_tools_list[-1]
        assert isinstance(child, Fit1DTool)
        qtbot.addWidget(child)
        child.refit_on_source_update_check.setChecked(False)
        expected = child.tool_data.copy(deep=True)
        inherited = child.script_inputs
        assert tuple(child._script_inputs_code_trust_entries(inherited))
        assert not document_trust_is_trusted(child._current_document_trust())
        assert child.reload_source_data()
        assert child.script_inputs == inherited
        assert not document_trust_is_trusted(child._current_document_trust())

        child.to_file(unapproved_file)
        child._review_code_trust()

        assert child.script_inputs == inherited
        assert not document_trust_is_trusted(child._current_document_trust())
        reopened = Fit1DTool.from_file(unapproved_file)
        qtbot.addWidget(reopened)
        reopened._flush_restore_work()
        assert reopened.script_inputs == inherited
        assert not document_trust_is_trusted(reopened._current_document_trust())
        xr.testing.assert_identical(reopened.tool_data, expected)

    monkeypatch.setattr(
        erlab.interactive.utils, "confirm_code_trust", lambda *_args, **_kwargs: True
    )
    child._review_code_trust()

    assert document_trust_is_trusted(child._current_document_trust())
    if kind != "callable":
        assert child.script_inputs != inherited
    approved_inputs = child.script_inputs
    assert child.reload_source_data()
    assert child.script_inputs == approved_inputs
    assert document_trust_is_trusted(child._current_document_trust())
    xr.testing.assert_identical(child.tool_data, expected)
    child.to_file(approved_file)
    approved = Fit1DTool.from_file(approved_file)
    qtbot.addWidget(approved)
    approved._flush_restore_work()
    assert document_trust_is_trusted(approved._current_document_trust())
    assert approved.script_inputs == approved_inputs
    xr.testing.assert_identical(approved.tool_data, expected)


def _standalone_child_from_imagetool(qtbot, parent: ImageTool) -> _PersistentTool:
    data, _state = parent.slicer_area.persistence_data_and_state()
    child = _PersistentTool(data)
    qtbot.addWidget(child)
    child.set_script_inputs(
        (ScriptInput(name="data", data_role="source"),), primary_input="data"
    )
    parent.slicer_area.add_tool_window(child, transfer_to_manager=False)
    return child


def test_external_imagetool_derived_windows_keep_provenance_unapproved(
    qtbot, tmp_path, monkeypatch
) -> None:
    from erlab.interactive._code_trust import document_trust_is_trusted
    from erlab.interactive.imagetool.dialogs import RotationDialog

    saved = _saved_imagetool_with_fit_provenance(qtbot, tmp_path, "builtin")
    parent = ImageTool.from_file(saved)
    qtbot.addWidget(parent)
    duplicate = parent.duplicate()
    qtbot.addWidget(duplicate)
    launched = []
    itool = erlab.interactive.itool

    def capture_itool(*args, **kwargs):
        kwargs.update(manager=False, execute=False)
        tool = itool(*args, **kwargs)
        assert isinstance(tool, ImageTool)
        qtbot.addWidget(tool)
        launched.append(tool)
        return tool

    monkeypatch.setattr(erlab.interactive, "itool", capture_itool)
    parent.slicer_area.main_image.open_in_new_window()
    dialog = RotationDialog(parent.slicer_area)
    qtbot.addWidget(dialog)
    dialog.angle_spin.setValue(5.0)
    dialog.accept()

    assert len(launched) == 2
    for source in (duplicate, *launched):
        child = _standalone_child_from_imagetool(qtbot, source)
        assert child._current_code_trust_manifest().entries
        assert not document_trust_is_trusted(child._current_document_trust())


def test_standalone_tool_outputs_transfer_only_approved_provenance(
    qtbot, tmp_path, monkeypatch
) -> None:
    from erlab.interactive._code_trust import document_trust_is_trusted

    saved = _saved_imagetool_with_fit_provenance(qtbot, tmp_path, "expression")
    parent = ImageTool.from_file(saved)
    qtbot.addWidget(parent)
    producer = _standalone_child_from_imagetool(qtbot, parent)
    monkeypatch.setattr(
        erlab.interactive.utils, "confirm_code_trust", lambda *_args, **_kwargs: True
    )

    for approved in (False, True):
        if approved:
            producer._review_code_trust()
        output = producer._launch_detached_output_imagetool(
            producer.tool_data,
            provenance_spec=producer.script_inputs[0].parsed_provenance_spec(),
        )
        assert isinstance(output, ImageTool)
        qtbot.addWidget(output)
        child = _standalone_child_from_imagetool(qtbot, output)
        assert child._current_code_trust_manifest().entries
        assert document_trust_is_trusted(child._current_document_trust()) is approved


def test_managed_imagetool_duplicates_transfer_host_provenance_approval(
    qtbot, monkeypatch, manager_context
) -> None:
    from erlab.interactive._code_trust import document_trust_is_trusted
    from erlab.interactive.imagetool.manager._workspace._trust import (
        current_workspace_code_trust_manifest,
    )

    data, corrected, released_input = _released_tool_fit_input("expression")
    monkeypatch.setattr(
        "erlab.interactive.imagetool.manager._workspace._controller.confirm_code_trust",
        lambda *_args, **_kwargs: True,
    )
    with manager_context() as manager:
        source = ImageTool(corrected, _in_manager=True)
        manager.add_imagetool(
            source,
            provenance_spec=released_input.parsed_provenance_spec(),
            replay_source_data=data,
            show=False,
        )
        controller = manager._workspace_controller
        controller._set_workspace_code_trust(
            untrusted_document_trust(current_workspace_code_trust_manifest(manager))
        )
        for approved in (False, True):
            if approved:
                controller.review_and_approve_workspace_code_trust()
            duplicate = source.duplicate()
            qtbot.addWidget(duplicate)
            child = _standalone_child_from_imagetool(qtbot, duplicate)
            assert child._current_code_trust_manifest().entries
            assert (
                document_trust_is_trusted(child._current_document_trust()) is approved
            )


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("incoming_kind", ["expression", "callable"])
def test_standalone_refresh_adopts_physical_data_without_authorizing_new_code(
    qtbot, tmp_path, monkeypatch, deferred, incoming_kind
) -> None:
    from erlab.analysis.fit import _serialization as fit_serialization
    from erlab.interactive._code_trust import document_trust_is_trusted
    from erlab.interactive._code_trust._core import CodeTrustReason

    _data, previous_data, previous_input = _released_tool_fit_input(
        "callable" if incoming_kind == "expression" else "expression"
    )
    _incoming_data, expected, incoming_input = _released_tool_fit_input(incoming_kind)
    tool = (_DeferredInputTool if deferred else _PersistentTool)(previous_data)
    qtbot.addWidget(tool)
    tool.set_script_inputs(
        (
            previous_input.model_copy(
                update={"source_spec": full_data().model_dump(mode="json")}
            ),
        ),
        primary_input="data",
    )
    tool.to_file(tmp_path / "approved-input.h5")
    assert tool._current_document_trust().reason == CodeTrustReason.SIGNATURE
    previous = tool.script_inputs
    refreshed = previous[0].model_copy(
        update={"provenance_spec": incoming_input.provenance_spec}
    )

    def unexpected_decode(*_args, **_kwargs):
        pytest.fail("Refreshing physical data must not execute incoming fit code")

    monkeypatch.setattr(fit_serialization, "loads_result", unexpected_decode)
    monkeypatch.setattr(lmfit.jsonutils.dill, "loads", unexpected_decode)
    completed = tool._apply_inputs({"data": expected}, (refreshed,))
    if deferred:
        assert not completed
        assert tool.script_inputs == previous
        assert document_trust_is_trusted(tool._current_document_trust())
        tool.finish_deferred_update()
    else:
        assert completed
    assert tool.source_state == "fresh"
    assert tool.script_inputs == (refreshed,)
    xr.testing.assert_identical(tool.tool_data, expected)
    assert not document_trust_is_trusted(tool._current_document_trust())
    entries = tuple(tool._script_inputs_code_trust_entries((refreshed,)))
    assert entries
    assert tool._issue_code_execution_capability(entries) is None
    monkeypatch.setattr(
        erlab.interactive.utils, "confirm_code_trust", lambda *_args, **_kwargs: False
    )
    tool._review_code_trust()
    assert not document_trust_is_trusted(tool._current_document_trust())
    assert tool.script_inputs == (refreshed,)
    saved = tool.to_dataset()
    inputs, _primary = tool._saved_script_input_metadata(saved.attrs)
    assert inputs == (refreshed,)


def test_standalone_provenance_normalization_rolls_back_source_owner(
    qtbot, monkeypatch
) -> None:
    _data, corrected, released_input = _released_tool_fit_input("builtin")
    parent = ImageTool(corrected)
    qtbot.addWidget(parent)
    parent.set_provenance_spec(released_input.parsed_provenance_spec())
    child = _PersistentTool(corrected)
    qtbot.addWidget(child)
    child.set_script_inputs(
        (ScriptInput(name="data", source_spec=full_data().model_dump(mode="json")),),
        primary_input="data",
    )
    parent.slicer_area.add_tool_window(child, transfer_to_manager=False)
    previous_parent = parent.provenance_spec
    previous_inputs = child.script_inputs
    previous_trust = child._current_document_trust()

    def fail_publication(_previous, _candidate, _evaluation, change):
        assert parent.provenance_spec != previous_parent
        change()
        assert child.script_inputs != previous_inputs
        raise RuntimeError("Provenance publication failed")

    monkeypatch.setattr(child, "_apply_local_code_inventory_change", fail_publication)
    with pytest.raises(RuntimeError, match="Provenance publication failed"):
        child.to_dataset()
    assert parent.provenance_spec == previous_parent
    assert child.script_inputs == previous_inputs
    assert child._current_document_trust() == previous_trust


@pytest.mark.parametrize("changed", ["producer", "source", "nested", "none"])
def test_standalone_normalization_retires_only_changed_foreign_captures(
    qtbot, tmp_path, monkeypatch, changed
) -> None:
    data, expected, saved_input = _released_tool_fit_input(
        "callable" if changed == "none" else "builtin"
    )
    producer = saved_input.parsed_provenance_spec()
    assert producer is not None
    source = full_data() if changed != "source" else producer
    if changed == "source":
        producer = full_data()
    store = _ProvenanceRevisionStore()
    raw_id = store.add(data if changed == "source" else expected, producer)
    resolved_id = store.add(expected, compose_full_provenance(producer, source))
    source_snapshot = "source-snapshot"
    captured = saved_input.model_copy(
        update={
            "node_uid": "source-node",
            "node_snapshot_token": source_snapshot,
            "revision_id": raw_id,
            "resolved_revision_id": resolved_id,
            "follow_source": False,
            "source_spec": source.model_dump(mode="json"),
            "provenance_spec": producer.model_dump(mode="json"),
        }
    )
    if changed == "nested":
        nested = script(start_label="Saved input", root_input=captured)
        outer_id = store.add(expected, nested)
        captured = ScriptInput(
            name="data",
            revision_id=outer_id,
            resolved_revision_id=outer_id,
            follow_source=False,
            provenance_spec=nested.model_dump(mode="json"),
        )
    original_ids = store.revision_ids
    original = _PersistentTool(expected)
    qtbot.addWidget(original)
    dataset = original.to_dataset()
    dataset.attrs.update(original._saved_script_input_attrs((captured,), "data"))
    path = tmp_path / "captured-tool.h5"
    dataset.to_netcdf(path, engine="h5netcdf", invalid_netcdf=True)
    restored = _PersistentTool.from_file(path)
    qtbot.addWidget(restored)
    assert restored.script_inputs == (captured,)
    monkeypatch.setattr(
        erlab.interactive.utils, "confirm_code_trust", lambda *_args, **_kwargs: True
    )

    restored._review_code_trust()

    normalized = restored.script_inputs[0]
    assert normalized.revision_id == (raw_id if changed in {"source", "none"} else None)
    assert normalized.resolved_revision_id == (
        resolved_id if changed == "none" else None
    )
    metadata = {"revision_id", "resolved_revision_id", "source_spec", "provenance_spec"}
    assert normalized.model_dump(exclude=metadata) == captured.model_dump(
        exclude=metadata
    )
    if changed == "nested":
        nested = normalized.parsed_provenance_spec()
        assert nested is not None
        inner = nested.root_input
        assert inner is not None
        assert inner.revision_id is None
        assert inner.resolved_revision_id is None
        assert inner.node_uid == "source-node"
        assert inner.node_snapshot_token == source_snapshot
        assert not inner.follow_source
        assert inner.parsed_provenance_spec() != producer
    assert store.revision_ids == original_ids
    assert store.bind(raw_id, producer).revision_id == raw_id
    xr.testing.assert_identical(restored.tool_data, expected)
    saved = restored.to_dataset()
    inputs, _primary = restored._saved_script_input_metadata(saved.attrs)
    assert inputs == (normalized,)


def test_tool_window_local_code_edit_commits_only_after_success(qtbot) -> None:
    tool = _PersistentTool(xr.DataArray(np.arange(3.0), dims="x"))
    qtbot.addWidget(tool)
    saved_entry = create_entry("test.code", "operations/0", "saved()")
    edited_entry = create_entry("test.code", "operations/0", "edited()")
    signed = _document_trust_after_save(
        new_document_trust(),
        create_manifest("test.tool", 1, (saved_entry,)),
        saved_trusted_lineage=True,
        signature_stored=True,
    )
    tool.set_document_trust(signed)

    def fail_edit() -> None:
        with tool._local_code_edit(
            (edited_entry,),
            edited_entries=(edited_entry,),
        ) as capability:
            assert tool._document_trust == signed
            assert tool._issue_code_execution_capability((edited_entry,)) is capability
            raise RuntimeError("validation failed")

    with pytest.raises(RuntimeError, match="validation failed"):
        fail_edit()

    assert tool._document_trust == signed

    with tool._local_code_edit(
        (edited_entry,),
        edited_entries=(edited_entry,),
    ):
        assert tool._document_trust == signed

    assert tool._document_trust != signed


def test_tool_window_managed_authorization_uses_document_host(qtbot) -> None:
    approved_entry = create_entry(
        "test.code",
        "operations/0",
        "value = 1",
    )
    denied_entry = create_entry(
        "test.code",
        "operations/0",
        "value = 2",
    )
    manifest = create_manifest("test.tool", 1, (approved_entry,))
    calls: list[object] = []
    current_trust = signed = _document_trust_after_save(
        new_document_trust(),
        manifest,
        saved_trusted_lineage=True,
        signature_stored=True,
    )

    def issue(entries, **kwargs):
        calls.append((tuple(entries), kwargs))
        return

    @contextlib.contextmanager
    def local_edit_context(entries, *, edited_entries, **kwargs):
        calls.append((tuple(entries), tuple(edited_entries), kwargs))
        yield "local-edit-capability"

    tool = _PersistentTool(xr.DataArray(np.arange(3.0), dims="x"))
    qtbot.addWidget(tool)
    tool._set_code_trust_host(
        issue,
        local_edit_context=local_edit_context,
        state_getter=lambda: current_trust,
    )

    assert not tool._authorize_code_execution((denied_entry,))
    with tool._local_code_edit(
        (denied_entry,), edited_entries=(denied_entry,)
    ) as capability:
        assert capability == "local-edit-capability"
    tool._review_code_trust()
    assert tool._current_document_trust() is signed
    assert calls == [
        ((denied_entry,), {"focus_on_block": False}),
        ((denied_entry,), (denied_entry,), {"focus_on_block": False}),
    ]


def test_tool_window_rejects_partial_capability_from_document_host(qtbot) -> None:
    local_entry = create_entry("test.code", "operations/local", "local()")
    external_entry = create_entry("test.code", "operations/external", "external()")
    trust = untrusted_document_trust()
    _prospective, partial_capability = issue_local_edit_capability(
        trust,
        (local_entry, external_entry),
        edited_entries=(local_entry,),
    )
    assert execution_capability_allows(partial_capability, (local_entry,))
    assert not execution_capability_allows(partial_capability, (external_entry,))

    tool = _PersistentTool(xr.DataArray(np.arange(3.0), dims="x"))
    qtbot.addWidget(tool)
    tool._set_code_trust_host(
        lambda *_args, **_kwargs: partial_capability,
        local_edit_context=lambda *_args, **_kwargs: contextlib.nullcontext(
            partial_capability
        ),
        state_getter=lambda: trust,
    )

    assert tool._issue_code_execution_capability((local_entry,)) is partial_capability
    assert tool._issue_code_execution_capability((local_entry, external_entry)) is None


def test_tool_window_resolves_references_with_missing_placeholder_variables() -> None:
    ds = xr.Dataset({_persistence_constants.SAVED_TOOL_DATA_NAME: xr.DataArray(0)})
    ds.attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR] = json.dumps(
        {"missing": {"kind": "manager_node", "node_uid": "missing"}}
    )

    data_items = erlab.interactive.utils.ToolWindow._tool_data_items_from_dataset(
        ds,
        source_parent_data=None,
        reference_resolver=lambda _reference: xr.DataArray(1),
    )

    xr.testing.assert_identical(data_items["missing"], xr.DataArray(1))
    xr.testing.assert_identical(
        data_items[_persistence_constants.SAVED_TOOL_DATA_NAME],
        xr.DataArray(0, name=_persistence_constants.SAVED_TOOL_DATA_NAME),
    )
    primary_only = erlab.interactive.utils.ToolWindow._tool_data_items_from_dataset(
        ds,
        source_parent_data=None,
        reference_resolver=None,
        variable_names={_persistence_constants.SAVED_TOOL_DATA_NAME},
    )
    assert tuple(primary_only) == (_persistence_constants.SAVED_TOOL_DATA_NAME,)

    with pytest.raises(ValueError, match="could not be resolved"):
        erlab.interactive.utils.ToolWindow._tool_data_items_from_dataset(
            ds,
            source_parent_data=None,
            reference_resolver=lambda _reference: None,
        )

    empty = xr.Dataset()
    with pytest.raises(ValueError, match="missing primary tool data"):
        erlab.interactive.utils.ToolWindow._tool_data_items_from_dataset(
            empty,
            source_parent_data=None,
            reference_resolver=None,
        )


def test_tool_window_materializes_referenced_data_without_mutating_source() -> None:
    source = xr.DataArray(np.arange(4.0), dims=("x",)).chunk({"x": 2})
    variable_name = _persistence_constants.SAVED_TOOL_DATA_NAME
    ds = xr.Dataset(
        attrs={
            _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                {variable_name: {"kind": "manager_node", "node_uid": "source"}}
            )
        }
    )

    data_items = erlab.interactive.utils.ToolWindow._tool_data_items_from_dataset(
        ds,
        source_parent_data=None,
        reference_resolver=lambda _reference: source,
        materialize_references=True,
    )

    assert source.chunks is not None
    assert data_items[variable_name].chunks is None
    xr.testing.assert_identical(data_items[variable_name], source.compute())


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("lazy_data", [False, True])
@pytest.mark.parametrize("lazy_coordinate", [False, True])
def test_tool_window_reuses_materialized_references_with_independent_items(
    materialize: bool,
    lazy_data: bool,
    lazy_coordinate: bool,
) -> None:
    values = np.arange(6.0).reshape(2, 3)
    reads = {"data": 0, "coordinate": 0}

    @dask.delayed
    def read_values(kind: str) -> np.ndarray:
        reads[kind] += 1
        return values.copy() + (10 if kind == "coordinate" else 0)

    source = xr.DataArray(
        dask.array.from_delayed(read_values("data"), shape=(2, 3), dtype=float)
        if lazy_data
        else values.copy(),
        name="source",
        dims=("x", "y"),
        coords={
            "calibration": (
                ("x", "y"),
                dask.array.from_delayed(
                    read_values("coordinate"), shape=(2, 3), dtype=float
                )
                if lazy_coordinate
                else values.copy() + 10,
            )
        },
        attrs={"metadata": {"label": "source"}},
    )
    expected = xr.DataArray(
        values,
        name="source",
        dims=("x", "y"),
        coords={"calibration": (("x", "y"), values + 10)},
        attrs={"metadata": {"label": "source"}},
    )
    source_data = source.data
    source_coordinate = source.calibration.data
    primary = _persistence_constants.SAVED_TOOL_DATA_NAME
    ds = xr.Dataset(
        attrs={
            _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                {
                    name: {"kind": "manager_node", "node_uid": "source"}
                    for name in (primary, "secondary")
                }
            )
        }
    )
    resolutions = []

    def resolve(reference):
        resolutions.append(reference)
        return source

    for restoration in range(1, 3):
        items = erlab.interactive.utils.ToolWindow._tool_data_items_from_dataset(
            ds,
            source_parent_data=None,
            reference_resolver=resolve,
            materialize_references=materialize,
        )
        assert len(resolutions) == 2 * restoration
        assert source.data is source_data
        assert source.calibration.data is source_coordinate
        assert reads == {
            "data": restoration if materialize and lazy_data else 0,
            "coordinate": restoration if materialize and lazy_coordinate else 0,
        }
        if materialize:
            for item in items.values():
                assert item.chunks is None
                xr.testing.assert_identical(item, expected)
            assert (
                np.shares_memory(items[primary].data, items["secondary"].data)
                is not lazy_data
            )
            assert (
                np.shares_memory(
                    items[primary].calibration.data, items["secondary"].calibration.data
                )
                is not lazy_coordinate
            )
            if lazy_data:
                items["secondary"].data[0, 0] = -1
            else:
                assert np.shares_memory(items["secondary"].data, source_data)
            if lazy_coordinate:
                items["secondary"].calibration.data[0, 0] = -2
            else:
                assert np.shares_memory(
                    items["secondary"].calibration.data, source_coordinate
                )
            xr.testing.assert_identical(items[primary], expected)
            assert source.attrs == expected.attrs
        else:
            assert items[primary] is items["secondary"] is source


def test_tool_window_materialization_keeps_distinct_reference_results() -> None:
    source = xr.DataArray(np.arange(6.0), dims="x").chunk({"x": 2})
    primary = _persistence_constants.SAVED_TOOL_DATA_NAME
    selection_spec = full_data(IselOperation(kwargs={"x": slice(0, 2)}))
    ds = xr.Dataset(
        attrs={
            _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                {
                    primary: {"kind": "manager_node", "node_uid": "source"},
                    "selection": {
                        "kind": "manager_node",
                        "node_uid": "source",
                        "source_spec": selection_spec.model_dump(mode="json"),
                    },
                    "other": {"kind": "manager_node", "node_uid": "other"},
                }
            )
        }
    )
    other = source + 10
    items = erlab.interactive.utils.ToolWindow._tool_data_items_from_dataset(
        ds,
        source_parent_data=None,
        reference_resolver=lambda reference: (
            source if reference["node_uid"] == "source" else other
        ),
        materialize_references=True,
    )

    xr.testing.assert_identical(items[primary], source.compute())
    xr.testing.assert_identical(
        items["selection"], source.isel(x=slice(0, 2)).compute()
    )
    xr.testing.assert_identical(items["other"], other.compute())
    assert source.chunks is not None
    assert other.chunks is not None


@pytest.mark.parametrize("resident", [None, "data", "calibration"])
def test_tool_window_materializes_backend_references_once(
    tmp_path, monkeypatch, resident: str | None
) -> None:
    import xarray.backends.h5netcdf_

    expected = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        name="data",
        dims=("x", "y"),
        coords={
            "x": [0.0, 1.0],
            "y": [2.0, 3.0, 4.0],
            "calibration": (("x", "y"), np.arange(6.0).reshape(2, 3) + 10),
        },
    )
    path = tmp_path / "reference.h5"
    expected.to_netcdf(path, engine="h5netcdf")
    primary = _persistence_constants.SAVED_TOOL_DATA_NAME
    ds = xr.Dataset(
        attrs={
            _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                {
                    name: {"kind": "manager_node", "node_uid": "source"}
                    for name in (primary, "secondary", "third")
                }
            )
        }
    )
    with xr.open_dataarray(path, engine="h5netcdf", chunks=None) as source:
        if resident == "data":
            source.variable.load()
        elif resident == "calibration":
            source.calibration.variable.load()
        source_data = source.variable._data
        source_coordinate = source.calibration.variable._data
        reads: list[str] = []
        original_getitem = xarray.backends.h5netcdf_.H5NetCDFArrayWrapper._getitem

        def read_values(self, key):
            reads.append(self.variable_name)
            return original_getitem(self, key)

        monkeypatch.setattr(
            xarray.backends.h5netcdf_.H5NetCDFArrayWrapper, "_getitem", read_values
        )
        items = erlab.interactive.utils.ToolWindow._tool_data_items_from_dataset(
            ds,
            source_parent_data=None,
            reference_resolver=lambda _reference: source,
            materialize_references=True,
        )
        assert sorted(reads) == sorted(
            name for name in ("data", "calibration") if name != resident
        )
        assert source.variable._data is source_data
        assert source.calibration.variable._data is source_coordinate
        assert source.variable._in_memory is (resident == "data")
        assert source.calibration.variable._in_memory is (resident == "calibration")
        for item in items.values():
            xr.testing.assert_identical(item, expected)
            for dim in expected.dims:
                assert item.indexes[dim].equals(expected.indexes[dim])
        for name in ("secondary", "third"):
            assert np.shares_memory(items[primary].data, items[name].data) is (
                resident == "data"
            )
            assert np.shares_memory(
                items[primary].calibration.data, items[name].calibration.data
            ) is (resident == "calibration")
        if resident != "data":
            items["secondary"].data[0, 0] = -1
        if resident != "calibration":
            items["secondary"].calibration.data[0, 0] = -2
        xr.testing.assert_identical(items[primary], expected)
        xr.testing.assert_identical(items["third"], expected)


def test_tool_window_materialization_keeps_unindexed_lazy_coordinates() -> None:
    reads: list[None] = []

    @dask.delayed
    def read_coordinate() -> np.ndarray:
        reads.append(None)
        return np.arange(3.0)

    source = xr.DataArray(
        np.arange(3.0),
        dims="x",
        coords=xr.Coordinates(
            {
                "x": xr.Variable(
                    "x",
                    dask.array.from_delayed(read_coordinate(), shape=(3,), dtype=float),
                )
            },
            indexes={},
        ),
    )
    primary = _persistence_constants.SAVED_TOOL_DATA_NAME
    ds = xr.Dataset(
        attrs={
            _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                {
                    name: {"kind": "manager_node", "node_uid": "source"}
                    for name in (primary, "secondary")
                }
            )
        }
    )
    items = erlab.interactive.utils.ToolWindow._tool_data_items_from_dataset(
        ds,
        source_parent_data=None,
        reference_resolver=lambda _reference: source,
        materialize_references=True,
    )
    assert reads == [None]
    assert source.x.chunks is not None
    for item in items.values():
        assert not item.xindexes
        assert item.x.chunks is None
        np.testing.assert_array_equal(item.x.data, np.arange(3.0))
    assert not np.shares_memory(items[primary].x.data, items["secondary"].x.data)
    assert np.shares_memory(items[primary].data, items["secondary"].data)
    xr.testing.assert_identical(items[primary], items["secondary"])


@pytest.mark.parametrize("kind", ["eager", "lazy", "index", "level"])
def test_tool_window_materialization_preserves_multiindex_references(kind: str) -> None:
    stacked = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [10, 20], "y": [1, 2, 3]},
    ).stack(z=("x", "y"))
    if kind == "index":
        source = stacked.z
    elif kind == "level":
        source = stacked.x
    elif kind == "lazy":
        source = stacked.chunk({"z": 2})
    else:
        source = stacked
    primary = _persistence_constants.SAVED_TOOL_DATA_NAME
    ds = xr.Dataset(
        attrs={
            _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                {
                    name: {"kind": "manager_node", "node_uid": "source"}
                    for name in (primary, "secondary")
                }
            )
        }
    )
    items = erlab.interactive.utils.ToolWindow._tool_data_items_from_dataset(
        ds,
        source_parent_data=None,
        reference_resolver=lambda _reference: source,
        materialize_references=True,
    )
    for item in items.values():
        xr.testing.assert_identical(item, source.compute())
        assert set(item.xindexes) == set(source.xindexes)
        assert item.indexes["z"].equals(source.indexes["z"])
        xr.testing.assert_identical(
            item.sel(z=(10, 2)), source.sel(z=(10, 2)).compute()
        )
        assert type(item.variable) is type(source.variable)
    if kind in {"eager", "lazy"}:
        assert np.shares_memory(items[primary].data, items["secondary"].data) is (
            kind == "eager"
        )
        assert (source.chunks is not None) is (kind == "lazy")


def test_tool_window_without_inputs_has_no_source_controls(qtbot) -> None:
    tool = _PersistentTool(xr.DataArray(np.arange(4.0), dims=("x",), name="data"))
    qtbot.addWidget(tool)

    assert tool.source_status_text == ""
    assert tool.show_source_update_dialog() == int(
        QtWidgets.QDialog.DialogCode.Rejected
    )


def test_managed_window_node_kind_specific_source_branches(qtbot, monkeypatch) -> None:

    class _FakeTreeView:
        def __init__(self) -> None:
            self.refreshed: list[str] = []

        def refresh(self, uid: str) -> None:
            self.refreshed.append(uid)

    class _FakeManager(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self._workspace_state = _ManagerWorkspaceState()
            self._operations = _ManagedOperations(self)
            self.tree_view = _FakeTreeView()
            self.updated: list[str] = []
            self.propagated: list[tuple[str, object | None]] = []
            self.marked: list[tuple[str, str]] = []
            self.unavailable: list[str] = []
            self.removed: list[str] = []
            self.figure_gallery_updates: list[str] = []
            self._figure_collection = types.SimpleNamespace(
                update_gallery_icon=self.figure_gallery_updates.append
            )
            self.registered_interaction_windows: list[QtWidgets.QWidget | None] = []
            self.unregistered_interaction_windows: list[QtWidgets.QWidget | None] = []
            self.retired_windows: list[QtWidgets.QWidget] = []
            self.interaction_activity_count = 0
            self._tool_graph = _ManagerToolGraph(self._handle_node_change)
            self._metadata_node_uid: str | None = None
            self._dependency_tracker = _ManagerDependencyTracker(
                self._tool_graph, operation_graph=lambda: self._operations.graph
            )
            self._workspace_controller = types.SimpleNamespace(
                _configure_tool_code_trust=lambda _tool, **_kwargs: None,
                _configure_imagetool_code_trust=lambda _tool, **_kwargs: None,
            )
            self._lineage_controller = types.SimpleNamespace(
                _propagate_source_change_from_uid=(
                    self._propagate_source_change_from_uid
                ),
                _propagate_source_state_from_uid=(
                    self._propagate_source_state_from_uid
                ),
                _resume_pending_source_refreshes=(
                    self._resume_pending_source_refreshes
                ),
                _refresh_tool_inputs=self._refresh_tool_inputs,
            )

        def _handle_node_change(
            self,
            uid: str | None,
            change: _ManagedNodeChange,
        ) -> None:
            if uid is not None and change & (
                _ManagedNodeChange.PRESENTATION | _ManagedNodeChange.ROW
            ):
                self.tree_view.refresh(uid)

        def _update_info(self, *, uid: str) -> None:
            self.updated.append(uid)

        def _propagate_source_change_from_uid(
            self,
            uid: str,
            parent_data: object | None = None,
        ) -> None:
            self.propagated.append((uid, parent_data))

        def _propagate_source_state_from_uid(self, uid: str, state: str) -> None:
            self.marked.append((uid, state))
            node = self._tool_graph.nodes.get(uid)
            if node is not None:
                node._set_source_state(state)
            if state == "unavailable":
                self.unavailable.append(uid)

        def _resume_pending_source_refreshes(self, uid: str) -> None:
            self.updated.append(f"resumed:{uid}")

        def _refresh_tool_inputs(self, uid: str, **_kwargs) -> bool:
            self.updated.append(f"reload:{uid}")
            return True

        def _remove_childtool(self, uid: str) -> None:
            self.removed.append(uid)
            self._tool_graph.nodes.pop(uid, None)

        def _install_workspace_save_shortcut(self, _widget: QtWidgets.QWidget) -> None:
            return

        def _register_interaction_window(
            self, widget: QtWidgets.QWidget | None
        ) -> None:
            self.registered_interaction_windows.append(widget)

        def _unregister_interaction_window(
            self, widget: QtWidgets.QWidget | None
        ) -> None:
            self.unregistered_interaction_windows.append(widget)

        def _retain_window_until_destroyed(self, widget: QtWidgets.QWidget) -> None:
            self.retired_windows.append(widget)

        def _release_retired_window(self, widget: QtWidgets.QWidget) -> None:
            with contextlib.suppress(ValueError):
                self.retired_windows.remove(widget)

        def _note_interaction_activity(self) -> None:
            self.interaction_activity_count += 1

        def _queue_idle_work(
            self,
            _key: typing.Hashable,
            callback: typing.Callable[[], None],
            *,
            require_idle: bool = True,
        ) -> None:
            _ = require_idle
            callback()

        def _mark_node_state_dirty(self, _uid: str) -> None:
            return

        def _mark_tool_info_dirty(self, uid: str) -> None:
            self._mark_node_state_dirty(uid)

        def _schedule_details_refresh(self, uid: str) -> None:
            self._update_info(uid=uid)

        def _mark_node_data_dirty(self, _uid: str) -> None:
            return

        def _refresh_dependency_dependents(self, _uid: str) -> None:
            return

    manager = _FakeManager()
    qtbot.addWidget(manager)
    tool = _PersistentTool(xr.DataArray(np.arange(4.0), dims=("x",), name="data"))
    qtbot.addWidget(tool)
    node = _ManagedWindowNode(
        manager,
        "child",
        None,
        tool,
    )
    manager._tool_graph.nodes["child"] = node

    with pytest.raises(TypeError, match="ImageTool nodes"):
        node.set_source_binding(full_data())
    with pytest.raises(TypeError, match="ImageTool nodes"):
        node.set_output_binding("out")
    with pytest.raises(TypeError, match="ImageTool nodes"):
        node.set_detached_provenance(None, replay_source_data=None)

    image_node = _ManagedWindowNode(
        manager,
        "image-child",
        None,
        None,
        window_kind="imagetool",
    )
    manager._tool_graph.nodes["image-child"] = image_node
    with pytest.raises(TypeError, match="source_spec must be"):
        image_node.set_source_binding(typing.cast("object", {"kind": "full_data"}))
    with pytest.raises(TypeError, match="source_binding must be"):
        image_node.set_source_binding(
            None,
            source_binding=typing.cast(
                "ImageToolSelectionSourceBinding",
                object(),
            ),
        )
    with pytest.raises(ValueError, match="output_id must not be None"):
        image_node.set_output_binding(typing.cast("str", None))
    with pytest.raises(TypeError, match="output_id must be a string"):
        image_node.set_output_binding(typing.cast("str", 1))
    with pytest.raises(ValueError, match="output_id must not be empty"):
        image_node.set_output_binding("")
    with pytest.raises(TypeError, match="provenance_spec must be"):
        image_node.set_output_binding(
            "out",
            provenance_spec=typing.cast("object", {"kind": "script"}),
        )

    image_node.set_output_binding("out", auto_update=True, state="stale")
    assert image_node.output_id == "out"
    assert image_node._source_state == "stale"
    assert image_node._source_auto_update is True
    assert image_node._output_id == "out"
    assert manager.tree_view.refreshed[-1] == "image-child"

    source_spec = full_data()
    tool.set_script_inputs(
        (
            ScriptInput(
                name="data",
                source_spec=source_spec.model_dump(mode="json"),
            ),
        ),
        primary_input="data",
        auto_update=True,
        state="stale",
    )
    assert node.source_spec is None
    assert node.tool_script_inputs[0].parsed_source_spec() == source_spec
    assert node.source_binding is None
    assert node.source_state == "stale"
    assert node.source_auto_update is True
    assert node.has_source_binding is True
    assert node.tree_uid_text == "child"
    with pytest.raises(TypeError, match="Window transfer"):
        node.take_window()

    xr.testing.assert_identical(node.current_source_data(), tool.tool_data)

    node._handle_tool_data_changed()
    assert manager.marked[-1] == ("child", "stale")

    tool.set_script_inputs(
        tool.script_inputs,
        primary_input="data",
        state="fresh",
    )
    node._handle_tool_data_changed()
    assert manager.propagated[-1] == ("child", None)

    node._suspend_descendant_signal_propagation = True
    node._handle_tool_data_changed()
    assert manager.propagated[-1] == ("child", None)
    node._suspend_descendant_signal_propagation = False

    unbound_tool = _PersistentTool(tool.tool_data)
    qtbot.addWidget(unbound_tool)
    unbound_node = _ManagedWindowNode(
        manager,
        "unbound",
        None,
        unbound_tool,
    )
    manager._tool_graph.nodes["unbound"] = unbound_node
    assert not unbound_node.handle_parent_source_replaced(tool.tool_data)

    tool.set_script_inputs(
        tool.script_inputs,
        primary_input="data",
        state="stale",
    )
    assert node.reload_source_data()
    assert manager.updated[-1] == "reload:child"

    node.window = None
    assert node._detach_imagetool() is None
    assert node._metadata_data() is None
    with pytest.raises(ValueError, match="ImageTool is not available"):
        _ = node.slicer_area
    with pytest.raises(ValueError, match="Managed node is not available"):
        node.current_source_data()
    node._handle_source_data_replaced(object())
    assert manager.unavailable[-1] == "child"

    stale_tool = _PersistentTool(tool.tool_data)
    stale_imagetool = QtWidgets.QWidget()
    qtbot.addWidget(stale_tool)
    qtbot.addWidget(stale_imagetool)
    node._tool_window = stale_tool
    node._imagetool = typing.cast(
        "erlab.interactive.imagetool.ImageTool", stale_imagetool
    )
    monkeypatch.setattr(erlab.interactive.utils, "qt_is_valid", lambda *_args: False)
    assert node.tool_window is None
    assert node.imagetool is None


def test_managed_imagetool_node_detached_update_branches(qtbot) -> None:
    parent_data = xr.DataArray(np.arange(4.0), dims=("x",), name="parent")

    class _FakeTreeView:
        def __init__(self) -> None:
            self.refreshed: list[str] = []

        def refresh(self, uid: str) -> None:
            self.refreshed.append(uid)

    class _OutputTool(_PersistentTool):
        def __init__(self, data: xr.DataArray) -> None:
            super().__init__(data)
            self.output_data: xr.DataArray | None = None
            self.output_provenance: ToolProvenanceSpec | None = None

        def output_imagetool_data(
            self, output_id: str | enum.Enum
        ) -> xr.DataArray | None:
            assert output_id == "out"
            return self.output_data

        def output_imagetool_provenance(
            self,
            output_id: str | enum.Enum,
            data: xr.DataArray,
        ) -> ToolProvenanceSpec | None:
            assert output_id == "out"
            assert data is self.output_data
            return self.output_provenance

    class _FakeManager(QtWidgets.QWidget):
        def __init__(self, parent_tool: _OutputTool) -> None:
            super().__init__()
            self._workspace_state = _ManagerWorkspaceState()
            self._operations = _ManagedOperations(self)
            self.tree_view = _FakeTreeView()
            self.updated: list[str] = []
            self.marked: list[tuple[str, str]] = []
            self.unavailable: list[str] = []
            self.removed: list[str] = []
            self.registered_interaction_windows: list[QtWidgets.QWidget | None] = []
            self.unregistered_interaction_windows: list[QtWidgets.QWidget | None] = []
            self.retired_windows: list[QtWidgets.QWidget] = []
            self.interaction_activity_count = 0
            self._tool_graph = _ManagerToolGraph()
            self._provenance_revisions = _ProvenanceRevisionStore()
            self._metadata_node_uid: str | None = None
            self._dependency_tracker = _ManagerDependencyTracker(
                self._tool_graph, operation_graph=lambda: self._operations.graph
            )
            self._extensions = types.SimpleNamespace(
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
                )
            )
            self._workspace_controller = types.SimpleNamespace(
                local_provenance_change=lambda **_kwargs: contextlib.nullcontext(),
                _configure_tool_code_trust=lambda _tool, **_kwargs: None,
                _configure_imagetool_code_trust=lambda _tool, **_kwargs: None,
            )
            self._lineage_controller = types.SimpleNamespace(
                _parent_source_data_for_uid=self._parent_source_data_for_uid,
                _has_recorded_script_input=lambda item: (
                    item.revision_id is not None
                    and self._provenance_revisions.has_data(item.revision_id)
                ),
                _propagate_source_state_from_uid=(
                    self._propagate_source_state_from_uid
                ),
                _refresh_source_chain_to_uid=self._refresh_source_chain_to_uid,
                _resume_pending_source_refreshes=(
                    self._resume_pending_source_refreshes
                ),
            )
            self.parent_node = types.SimpleNamespace(
                tool_window=parent_tool,
                provenance_spec=None,
                displayed_provenance_spec=None,
                current_source_data=lambda: parent_tool.tool_data,
            )

        def _update_info(self, *, uid: str) -> None:
            self.updated.append(uid)

        def _parent_node(self, _node: _ManagedWindowNode) -> object:
            return self.parent_node

        def _parent_source_data_for_uid(self, uid: str) -> xr.DataArray:
            assert uid == "child"
            return typing.cast("_OutputTool", self.parent_node.tool_window).tool_data

        def _propagate_source_state_from_uid(self, uid: str, state: str) -> None:
            self.marked.append((uid, state))
            node = self._tool_graph.nodes.get(uid)
            if node is not None:
                node._set_source_state(state)
            if state == "unavailable":
                self.unavailable.append(uid)

        def _resume_pending_source_refreshes(self, uid: str) -> None:
            self.updated.append(f"resumed:{uid}")

        def _refresh_source_chain_to_uid(self, uid: str) -> bool:
            self.updated.append(f"refresh:{uid}")
            return True

        def _remove_childtool(self, uid: str) -> None:
            self.removed.append(uid)
            self._tool_graph.nodes.pop(uid, None)

        def _install_workspace_save_shortcut(self, _widget: QtWidgets.QWidget) -> None:
            return

        def _register_interaction_window(
            self, widget: QtWidgets.QWidget | None
        ) -> None:
            self.registered_interaction_windows.append(widget)

        def _unregister_interaction_window(
            self, widget: QtWidgets.QWidget | None
        ) -> None:
            self.unregistered_interaction_windows.append(widget)

        def _retain_window_until_destroyed(self, widget: QtWidgets.QWidget) -> None:
            self.retired_windows.append(widget)

        def _release_retired_window(self, widget: QtWidgets.QWidget) -> None:
            with contextlib.suppress(ValueError):
                self.retired_windows.remove(widget)

        def _note_interaction_activity(self) -> None:
            self.interaction_activity_count += 1

        def _queue_idle_work(
            self,
            _key: typing.Hashable,
            callback: typing.Callable[[], None],
            *,
            require_idle: bool = True,
        ) -> None:
            _ = require_idle
            callback()

        def _mark_node_state_dirty(self, _uid: str) -> None:
            return

        def _mark_tool_info_dirty(self, uid: str) -> None:
            self._mark_node_state_dirty(uid)

        def _schedule_details_refresh(self, uid: str) -> None:
            self._update_info(uid=uid)

        def _mark_node_data_dirty(self, _uid: str) -> None:
            return

        def _refresh_dependency_dependents(self, _uid: str) -> None:
            return

    parent_tool = _OutputTool(parent_data)
    qtbot.addWidget(parent_tool)
    parent_tool.set_script_inputs(
        (ScriptInput(name="data"),),
        primary_input="data",
    )
    manager = _FakeManager(parent_tool)
    qtbot.addWidget(manager)
    node = _ManagedWindowNode(
        manager,
        "child",
        "parent",
        None,
        window_kind="imagetool",
    )
    manager._tool_graph.nodes["child"] = node
    with pytest.raises(RuntimeError, match="not bound"):
        node._materialized_source_spec(parent_data)

    source_binding = ImageToolSelectionSourceBinding(
        selection_mode="isel",
        selection_indexers={"x": slice(0, 2)},
    )
    bound_node = _ManagedWindowNode(
        manager,
        "bound",
        "parent",
        None,
        window_kind="imagetool",
        source_binding=source_binding,
    )
    manager._tool_graph.nodes["bound"] = bound_node
    assert bound_node._source_binding is None
    assert bound_node._source_spec == source_binding.materialize(parent_data)

    with pytest.raises(TypeError, match="provenance_spec must be"):
        node.set_source_binding(
            full_data(),
            provenance_spec=typing.cast("object", {"kind": "full_data"}),
        )
    with pytest.raises(TypeError, match="provenance_spec must be"):
        node.set_detached_provenance(
            typing.cast("object", {"kind": "script"}),
            replay_source_data=None,
        )

    display_spec = script(
        ScriptCodeOperation(label="Use output", code="result = data + 1"),
        start_label="Start from data",
        active_name="result",
    )
    node.set_detached_provenance(display_spec, replay_source_data=None)
    assert node._provenance_spec == display_spec

    assert node._resolved_output_payload() is None
    node.set_output_binding("out", state="fresh")
    manager.parent_node.tool_window = None
    assert node._resolved_output_payload() is None
    manager.parent_node.tool_window = parent_tool
    assert node._resolved_output_payload() is None

    parent_tool.output_data = xr.DataArray(np.arange(4.0) + 1.0, dims=("x",))
    payload = node._resolved_output_payload()
    assert payload is not None
    xr.testing.assert_identical(payload[0], parent_tool.output_data)

    node.window = None
    node.set_detached_provenance(display_spec, replay_source_data=None)
    assert node.derivation_lines == ["Start from data", "Use output"]
    node._handle_tool_data_changed()
    node.show()

    node.set_output_binding("out", state="fresh")
    parent_tool.set_script_inputs(
        parent_tool.script_inputs,
        primary_input="data",
        state="stale",
    )
    assert not node._update_from_parent_source()
    assert node.source_state == "stale"
    assert manager.marked[-1] == ("child", "stale")

    parent_tool.set_script_inputs(
        parent_tool.script_inputs,
        primary_input="data",
        state="fresh",
    )
    parent_tool.output_data = None
    assert not node._update_from_parent_source()
    assert node.source_state == "unavailable"

    node.set_detached_provenance(None, replay_source_data=None)
    assert not node._update_from_parent_source()

    parent_tool.output_data = xr.DataArray(np.arange(4.0) + 2.0, dims=("x",))
    node.set_output_binding("out", auto_update=True, state="fresh")
    assert not node._update_from_parent_source()
    assert manager.unavailable[-1] == "child"

    node.set_output_binding("out", auto_update=False, state="fresh")
    assert not node.handle_parent_source_replaced(parent_data)
    assert node.source_state == "stale"

    node.set_output_binding("out", auto_update=True, state="fresh")
    parent_tool.output_data = None
    assert not node.handle_parent_source_replaced(parent_data)
    assert node.source_state == "stale"

    node.set_detached_provenance(None, replay_source_data=None)
    assert not node.handle_parent_source_replaced(parent_data)


def test_imagetool_wrapper_item_model_child_edge_branches(qtbot, monkeypatch) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",), name="data")

    class _FakeTreeView:
        def refresh(self, _uid: str) -> None:
            return

    class _FakeManager(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.tree_view = _FakeTreeView()
            self._operations = _ManagedOperations(self)
            self._tool_graph = _ManagerToolGraph()
            self._metadata_node_uid: str | None = None
            self._dependency_tracker = _ManagerDependencyTracker(
                self._tool_graph, operation_graph=lambda: self._operations.graph
            )
            self._workspace_controller = types.SimpleNamespace(
                _configure_tool_code_trust=lambda _tool, **_kwargs: None,
                _configure_imagetool_code_trust=lambda _tool, **_kwargs: None,
            )
            self._figure_workflows = types.SimpleNamespace(
                _figure_node_is_source=lambda _node: False
            )
            self.updated: list[str] = []
            self.removed: list[str] = []
            self.renamed: list[tuple[int, object]] = []
            self.registered_interaction_windows: list[QtWidgets.QWidget | None] = []
            self.unregistered_interaction_windows: list[QtWidgets.QWidget | None] = []
            self.retired_windows: list[QtWidgets.QWidget] = []
            self.interaction_activity_count = 0

        def _update_info(self, *, uid: str) -> None:
            self.updated.append(uid)

        def _remove_childtool(self, uid: str) -> None:
            self.removed.append(uid)
            self._tool_graph.nodes.pop(uid, None)

        def _child_node(self, uid: str) -> _ManagedWindowNode:
            return typing.cast("_ManagedWindowNode", self._tool_graph.nodes[uid])

        def _is_figure_node(
            self, _node: _ImageToolWrapper | _ManagedWindowNode
        ) -> bool:
            return False

        def rename_imagetool(self, index: int, value: object) -> None:
            self.renamed.append((index, value))

        def label_of_imagetool(self, index: int) -> str:
            return f"label {index}"

        def name_of_imagetool(self, index: int) -> str:
            return f"name {index}"

        def _retain_window_until_destroyed(self, widget: QtWidgets.QWidget) -> None:
            self.retired_windows.append(widget)

        def _release_retired_window(self, widget: QtWidgets.QWidget) -> None:
            with contextlib.suppress(ValueError):
                self.retired_windows.remove(widget)

        def _install_workspace_save_shortcut(self, _widget: QtWidgets.QWidget) -> None:
            return

        def _register_interaction_window(
            self, widget: QtWidgets.QWidget | None
        ) -> None:
            self.registered_interaction_windows.append(widget)

        def _unregister_interaction_window(
            self, widget: QtWidgets.QWidget | None
        ) -> None:
            self.unregistered_interaction_windows.append(widget)

        def _note_interaction_activity(self) -> None:
            self.interaction_activity_count += 1

        def _queue_idle_work(
            self,
            _key: typing.Hashable,
            callback: typing.Callable[[], None],
            *,
            require_idle: bool = True,
        ) -> None:
            _ = require_idle
            callback()

        def _mark_node_state_dirty(self, _uid: str) -> None:
            return

        def _mark_tool_info_dirty(self, uid: str) -> None:
            self._mark_node_state_dirty(uid)

        def _schedule_details_refresh(self, uid: str) -> None:
            self._update_info(uid=uid)

    manager = _FakeManager()
    qtbot.addWidget(manager)
    parent_tool = ImageTool(data)
    child_tool = _PersistentTool(data + 1)
    orphan_tool = _PersistentTool(data + 2)
    qtbot.addWidget(parent_tool)
    qtbot.addWidget(child_tool)
    qtbot.addWidget(orphan_tool)

    parent_node = _ImageToolWrapper(
        manager,
        0,
        "parent",
        parent_tool,
    )
    child_node = _ManagedWindowNode(
        manager,
        "child",
        "parent",
        child_tool,
    )
    orphan_node = _ManagedWindowNode(
        manager,
        "orphan",
        None,
        orphan_tool,
    )
    parent_node.add_child_reference("child", child_tool)
    manager._tool_graph.displayed_indices.append(0)
    manager._tool_graph.root_wrappers[0] = parent_node
    manager._tool_graph.nodes.update(
        {
            "parent": parent_node,
            "child": child_node,
            "orphan": orphan_node,
        }
    )

    model = _ImageToolWrapperItemModel(manager)
    model_tester = QtTest.QAbstractItemModelTester(
        model,
        QtTest.QAbstractItemModelTester.FailureReportingMode.Fatal,
        model,
    )
    assert model_tester.model() is model
    wrong_pointer = object()
    missing_index = model.createIndex(0, 0, "missing")
    object_index = model.createIndex(0, 0, wrong_pointer)
    child_index = model._row_index("child")
    orphan_index = model.createIndex(0, 0, "orphan")
    nonzero_column_index = model.createIndex(0, 1, "child")

    assert model.data(object_index, QtCore.Qt.ItemDataRole.DisplayRole) is None
    assert model.data(missing_index, QtCore.Qt.ItemDataRole.DisplayRole) is None
    assert model.data(nonzero_column_index, QtCore.Qt.ItemDataRole.DisplayRole) is None
    assert model.flags(QtCore.QModelIndex()) == QtCore.Qt.ItemFlag.ItemIsDropEnabled
    assert model.flags(object_index) == QtCore.Qt.ItemFlag.NoItemFlags
    assert model.flags(nonzero_column_index) == QtCore.Qt.ItemFlag.NoItemFlags
    assert not model.setData(missing_index, "unused")
    assert not model.setData(nonzero_column_index, "unused")
    assert not model.parent(missing_index).isValid()
    assert not model.parent(orphan_index).isValid()
    assert isinstance(model.parent(child_index), QtCore.QModelIndex)
    assert model.parent(child_index).internalPointer() is parent_node
    assert model.rowCount(nonzero_column_index) == 0
    assert not model.hasChildren(nonzero_column_index)
    assert model.mimeTypes() == [_MIME, _FIGURE_SOURCE_MIME, "text/plain"]
    with pytest.raises(KeyError):
        model._childtool_uid(0, "missing-parent")

    assert model._childtool(model.createIndex(0, 0, "child"), "parent") is child_node
    assert not model._row_index("orphan").isValid()
    assert model.data(child_index, QtCore.Qt.ItemDataRole.DisplayRole) == ""
    assert model.data(child_index, _TOOL_TYPE_ROLE) == "persistent-dummy"
    assert model.data(child_index, _NODE_UID_ROLE) == "child"
    assert model.data(child_index, QtCore.Qt.ItemDataRole.SizeHintRole) == QtCore.QSize(
        100, 25
    )
    assert model.data(child_index, QtCore.Qt.ItemDataRole.UserRole) is None

    child_node.window = None
    child_node.name = "Closed Child"
    assert model.data(child_index, QtCore.Qt.ItemDataRole.EditRole) == "Closed Child"
    assert model.flags(child_index) & QtCore.Qt.ItemFlag.ItemIsEditable

    model.remove_rows(0, 1, missing_index)
    with monkeypatch.context() as patch:
        patch.setattr(model, "_row_index", lambda _idx: missing_index)
        model._insert_childtool("child", "missing-parent")
    mime_data = model.mimeData([model._row_index("child")])
    payload = json.loads(bytes(mime_data.data(_MIME)).decode())
    assert payload == {"parent_id": "parent", "rows": [0]}
    assert not mime_data.hasFormat(_FIGURE_SOURCE_MIME)
    assert _ImageToolWrapperItemModel._decode_mime(QtCore.QMimeData()) is None


def test_tool_window_launch_paths_keep_declared_outputs_and_unbound_windows_separate(
    qtbot, monkeypatch
) -> None:

    class _DummyState(pydantic.BaseModel):
        value: int = 0

    class _DummyTool(erlab.interactive.utils.ToolWindow[_DummyState]):
        StateModel = _DummyState
        tool_name = "dummy"
        COPY_PROVENANCE: typing.ClassVar = (
            erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current dummy input data",
                label_method="_result_output_label",
                expression_method="_result_output_expression",
                assign="result",
            )
        )

        class Output(enum.StrEnum):
            RESULT = "dummy.result"

        IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
            Output.RESULT: erlab.interactive.utils.ToolImageOutputDefinition(
                data_method="_result_output_data",
                provenance=erlab.interactive.utils.ToolScriptProvenanceDefinition(
                    start_label="Start from current dummy input data",
                    label_method="_result_output_label",
                    expression_method="_result_output_expression",
                    assign="result",
                ),
            )
        }

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data

        @property
        def tool_status(self) -> _DummyState:
            return _DummyState()

        @tool_status.setter
        def tool_status(self, status: _DummyState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

        def _result_output_data(self) -> xr.DataArray:
            return self._data + 1

        def _result_output_label(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            return "Compute dummy output"

        def _result_output_expression(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del data
            return f"{primary_input or 'data'} + 1"

    tool = _DummyTool(xr.DataArray(np.arange(4.0), dims=("x",), name="data"))
    qtbot.addWidget(tool)

    calls: list[dict[str, object]] = []

    def _open_stub(
        data: xr.DataArray,
        *,
        output_id: str | None,
        provenance_spec: object,
        prompt_on_reuse: bool,
    ) -> None:
        calls.append(
            {
                "data": data.copy(deep=True),
                "output_id": output_id,
                "provenance_spec": provenance_spec,
                "prompt_on_reuse": prompt_on_reuse,
            }
        )

    monkeypatch.setattr(tool, "_open_output_imagetool", _open_stub)

    live_data = tool.output_imagetool_data(_DummyTool.Output.RESULT)
    assert live_data is not None
    tool._launch_output_imagetool(live_data, output_id=_DummyTool.Output.RESULT)

    detached_data = tool.tool_data * 2
    detached_spec = script(
        ScriptCodeOperation(
            label="Compute detached dummy output",
            code="result = data * 2",
        ),
        start_label="Start from current dummy input data",
        active_name="result",
    )
    tool._launch_detached_output_imagetool(
        detached_data,
        provenance_spec=detached_spec,
    )

    assert len(calls) == 2
    xr.testing.assert_identical(
        typing.cast("xr.DataArray", calls[0]["data"]),
        live_data,
    )
    assert calls[0]["output_id"] == _DummyTool.Output.RESULT.value
    assert calls[0]["prompt_on_reuse"] is True
    assert calls[0]["provenance_spec"] is not None

    xr.testing.assert_identical(
        typing.cast("xr.DataArray", calls[1]["data"]),
        detached_data,
    )
    assert calls[1]["output_id"] is None
    assert calls[1]["prompt_on_reuse"] is False
    assert calls[1]["provenance_spec"] is detached_spec


def test_tool_window_managed_detached_output_preserves_provenance(
    qtbot, manager_context
) -> None:
    class _DummyState(pydantic.BaseModel):
        value: int = 0

    class _DummyTool(erlab.interactive.utils.ToolWindow[_DummyState]):
        StateModel = _DummyState
        tool_name = "dummy"

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data

        @property
        def tool_status(self) -> _DummyState:
            return _DummyState()

        @tool_status.setter
        def tool_status(self, status: _DummyState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

    root_data = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=("x", "y"))
    output_data = xr.DataArray(np.arange(3.0), dims=("x",), name="detached")
    detached_spec = script(
        ScriptCodeOperation(
            label="Compute detached dummy output",
            code="result = data.sum('y')",
        ),
        start_label="Start from current dummy input data",
        active_name="result",
    )

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        erlab.interactive.itool(root_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        tool = _DummyTool(root_data)
        tool.set_script_inputs((ScriptInput(name="data"),), primary_input="data")
        child_uid = manager.add_childtool(
            tool,
            script_inputs={"data": 0},
            show=False,
        )
        assert manager._child_node(child_uid).tool_window is tool

        launched = tool._launch_detached_output_imagetool(
            output_data,
            provenance_spec=detached_spec,
        )

        assert isinstance(launched, erlab.interactive.imagetool.ImageTool)
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        node = manager._tool_graph.root_wrappers[1]
        assert node.parent_uid is None
        assert node.source_spec is None
        assert node.output_id is None
        assert node.provenance_spec == detached_spec
        xr.testing.assert_identical(
            manager.get_imagetool(1).slicer_area._data, output_data
        )


def test_tool_window_unbound_launches_open_distinct_windows(qtbot) -> None:
    class _DummyState(pydantic.BaseModel):
        value: int = 0

    class _DummyTool(erlab.interactive.utils.ToolWindow[_DummyState]):
        StateModel = _DummyState
        tool_name = "dummy"

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data

        @property
        def tool_status(self) -> _DummyState:
            return _DummyState()

        @tool_status.setter
        def tool_status(self, status: _DummyState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

    tool = _DummyTool(xr.DataArray(np.arange(4.0), dims=("x",), name="data"))
    qtbot.addWidget(tool)

    first = tool._launch_detached_output_imagetool(tool.tool_data)
    second = tool._launch_detached_output_imagetool(tool.tool_data + 10)

    assert isinstance(first, erlab.interactive.imagetool.ImageTool)
    assert isinstance(second, erlab.interactive.imagetool.ImageTool)
    assert first is not second
    xr.testing.assert_identical(first.slicer_area._data, tool.tool_data)
    xr.testing.assert_identical(second.slicer_area._data, tool.tool_data + 10)

    first.close()
    second.close()


class _StateOnlyWindow(
    erlab.interactive._stateful_window.StatefulWindow[_PersistentToolState]
):
    def __init__(self):
        super().__init__()
        self.spin = QtWidgets.QSpinBox(self)
        self.setCentralWidget(self.spin)
        self.spin.valueChanged.connect(self._write_state)
        self._register_history_spinboxes((self.spin,))
        self._reset_history_stack()

    @property
    def _history_state(self):
        return _PersistentToolState(value=self.spin.value())

    @_history_state.setter
    def _history_state(self, state):
        self.spin.setValue(state.value)


def test_stateful_window_standalone_history_and_suppression(qtbot):
    win = _StateOnlyWindow()
    qtbot.addWidget(win)
    assert not isinstance(win, erlab.interactive.utils.ToolWindow)
    win.spin.setValue(1)

    def suppressed_failure():
        with win._history_suppressed():
            assert not win._write_history
            with win._history_suppressed():
                win.spin.setValue(2)
            assert not win._write_history
            raise ValueError("stop")

    with pytest.raises(ValueError, match="stop"):
        suppressed_failure()
    assert win._write_history
    assert [state.value for state in win._prev_states] == [0, 1]
    win._replace_last_state()
    win.undo()
    assert win.spin.value() == 0
    win.redo()
    assert win.spin.value() == 2
    win._write_state()
    assert not win._flush_pending_history_write()
    win.undo()
    win.spin.setValue(3)
    win._flush_pending_history_write()
    assert not win.redoable
    win._prev_states.clear()
    win._write_state()
    assert [state.value for state in win._prev_states] == [3]
    win._prev_states.clear()
    win._replace_last_state()
    assert [state.value for state in win._prev_states] == [3]
    with win._history_suppressed():
        win._replace_last_state()
        win._history_write_pending = True
        assert not win._flush_pending_history_write()


def test_stateful_window_deleted_controls_actions_and_pending_timer(qtbot):
    win = _StateOnlyWindow()
    qtbot.addWidget(win)
    win.spin.setValue(2)
    win.undo_action.deleteLater()
    win.redo_action.deleteLater()
    qtbot.wait_until(lambda: not qt_is_valid(win.undo_action, win.redo_action))
    win._flush_pending_history_write()
    win.spin.deleteLater()
    qtbot.wait_until(lambda: not qt_is_valid(win.spin))
    win.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
    win.close()
    qtbot.wait_until(lambda: not qt_is_valid(win))
    qtbot.wait(200)


@pytest.mark.parametrize(("text", "expected"), [("2", 2), ("", 1)])
@pytest.mark.parametrize("shortcut", [False, True])
def test_stateful_window_close_commits_focused_editor(qtbot, text, expected, shortcut):
    win = _StateOnlyWindow()
    qtbot.addWidget(win)
    win.spin.setKeyboardTracking(False)
    win.spin.setValue(1)
    win._flush_pending_history_write()
    win.show()
    win.activateWindow()
    win.spin.setFocus()
    qtbot.wait_until(win.spin.hasFocus)
    win.spin.selectAll()
    qtbot.keyClick(win.spin, QtCore.Qt.Key.Key_Backspace)
    qtbot.keyClicks(win.spin, text)
    assert win.spin.value() == 1
    assert not win._history_write_pending
    if shortcut:
        qtbot.keySequence(win.spin, QtGui.QKeySequence("Ctrl+W"))
    else:
        assert win.close()
    assert not win.isVisible()
    assert win.spin.value() == expected
    assert not win._history_write_pending
    assert not win._history_write_timer.isActive()
    assert [state.value for state in win._prev_states] == (
        [0, 1, 2] if text else [0, 1]
    )
    win.show()
    win.undo()
    assert win.spin.value() == (1 if text else 0)
    win.redo()
    assert win.spin.value() == expected


@pytest.mark.parametrize("managed", [False, True])
def test_tool_window_close_shortcut_preserves_manager_behavior(
    qtbot, monkeypatch, managed
):
    win = _PersistentTool(xr.DataArray([1.0], dims="x"))
    qtbot.addWidget(win)
    editor = QtWidgets.QLineEdit(win)
    win.setCentralWidget(editor)
    monkeypatch.setattr(win, "_is_in_manager", lambda: managed)
    closed = []
    close = win.close

    def track_close():
        closed.append(True)
        return close()

    monkeypatch.setattr(win, "close", track_close)
    win.show()
    win.activateWindow()
    editor.setFocus()
    qtbot.wait_until(editor.hasFocus)
    qtbot.keySequence(editor, QtGui.QKeySequence("Ctrl+W"))
    assert not win.isVisible()
    assert closed == ([] if managed else [True])


def test_tool_window_suppressed_edit_notifies_after_history_resumes(qtbot):
    win = _PersistentTool(xr.DataArray([1.0], dims="x"))
    qtbot.addWidget(win)
    win._reset_history_stack()

    def update_dependent_setting():
        if win.tool_status.value == 1:
            win._status = _PersistentToolState(value=2)
            win._write_state()

    win.sigProvenanceChanged.connect(update_dependent_setting)
    with win._history_suppressed():
        win._status = _PersistentToolState(value=1)
        win._write_state()
    assert win._flush_pending_history_write()
    assert win.tool_status.value == 2
    win.undo()
    assert win.tool_status.value == 0


@pytest.mark.parametrize("outcome", ["accept", "abort", "reject", "fail", "replace"])
def test_tool_window_input_commit_follows_acceptance(qtbot, outcome: str) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    old_snapshot = "old"
    binding = ScriptInput(name="data", node_snapshot_token=old_snapshot)
    refreshed = binding.model_copy(update={"node_snapshot_token": "new"})
    tool = _DeferredInputTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs((binding,), primary_input="data")
    committed: list[str] = []
    if outcome == "reject":
        tool.update_inputs = lambda _inputs: False
    elif outcome == "fail":

        def fail(_inputs):
            raise ValueError("stop")

        tool.update_inputs = fail
    if outcome == "fail":
        with pytest.raises(ValueError, match="stop"):
            tool._apply_inputs(
                {"data": data + 1},
                (refreshed,),
                on_commit=lambda: committed.append("first"),
            )
    else:
        assert not tool._apply_inputs(
            {"data": data + 1},
            (refreshed,),
            on_commit=lambda: committed.append("first"),
        )
    assert not committed
    if outcome == "accept":
        tool.finish_deferred_update()
        assert committed == ["first"]
        assert tool.script_inputs == (refreshed,)
        tool.finalize_source_refresh()
        assert committed == ["first"]
    elif outcome == "replace":
        assert not tool._apply_inputs(
            {"data": data + 2},
            (refreshed,),
            on_commit=lambda: committed.append("second"),
        )
        tool.finish_deferred_update()
        assert committed == ["second"]
    else:
        tool.abort_source_refresh()
        tool.finalize_source_refresh()
        assert not committed
        assert tool.script_inputs == (binding,)
    assert tool._input_state().pending is None


@pytest.mark.parametrize("changed_code", [False, True])
def test_tool_window_failed_input_commit_discards_transaction(
    qtbot, changed_code
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    binding = ScriptInput(name="data", revision_id="accepted")
    refreshed = binding.model_copy(update={"revision_id": "pending"})
    if changed_code:
        refreshed = refreshed.model_copy(
            update={
                "provenance_spec": full_data(
                    ScriptCodeOperation(label="Changed source", code="data = data + 1")
                ).model_dump(mode="json")
            }
        )
    tool = _DeferredInputTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs((binding,), primary_input="data")
    previous_trust = tool._current_document_trust()
    data_changes: list[None] = []
    tool.sigDataChanged.connect(lambda: data_changes.append(None))

    def fail_commit() -> None:
        raise ValueError("commit failed")

    assert not tool._apply_inputs(
        {"data": data + 1}, (refreshed,), on_commit=fail_commit
    )
    assert tool.active_script_inputs == (binding, refreshed)
    with pytest.raises(ValueError, match="commit failed"):
        tool.finalize_source_refresh()
    assert tool.script_inputs == (binding,)
    assert tool.active_script_inputs == (binding,)
    assert tool._input_state().pending is None
    assert not tool._source_refresh_deferred
    assert tool.source_state == "stale"
    assert tool._current_document_trust() == previous_trust
    assert not data_changes


@pytest.mark.parametrize("terminal", ["unavailable", "close"])
def test_tool_window_terminal_state_releases_deferred_input_callback(
    qtbot, terminal: str
) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    binding = ScriptInput(name="data", revision_id="accepted")
    refreshed = binding.model_copy(update={"revision_id": "pending"})
    tool = _DeferredInputTool(data)
    qtbot.addWidget(tool)
    tool.set_script_inputs((binding,), primary_input="data", auto_update=True)
    committed: list[None] = []
    assert not tool._apply_inputs(
        {"data": data + 1}, (refreshed,), on_commit=lambda: committed.append(None)
    )
    tool._source_refresh_rerun_requested = True
    if terminal == "close":
        assert tool.close()
    else:
        tool._set_source_state("unavailable")
    assert tool.active_script_inputs == (binding,)
    assert tool._input_state().pending is None
    assert not tool._source_refresh_deferred
    assert not tool._source_refresh_rerun_requested
    tool.finalize_source_refresh()
    assert not committed
    assert tool.script_inputs == (binding,)
