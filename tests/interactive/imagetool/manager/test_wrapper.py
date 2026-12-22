import contextlib
import dataclasses
import datetime
import json
import logging
import pathlib
import types
import typing
from collections.abc import Callable

import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtGui

import erlab
from erlab._provenance import ProvenanceGraph
from erlab._provenance._files import (
    _load_provenance_from_file_details,
    _load_source_details_from_file,
    _loader_callable_text,
)
from erlab._provenance._model import (
    FileDataSelection,
    ScriptInput,
    ToolProvenanceSpec,
    full_data,
)
from erlab._provenance._trust import remap_script_input_provenance
from erlab.interactive import _persistence_constants
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager._wrapper import (
    _coerce_added_time,
    _coerce_note,
    _format_added_time,
    _format_chunk_summary,
    _ImageToolWrapper,
    _ManagedWindowNode,
    _NodeProvenanceOwnerSnapshot,
    _preview_from_imagetool,
)


def test_wrapper_show_restores_minimized_window(
    qtbot, test_data, manager_context
) -> None:
    with manager_context() as manager:
        itool(test_data, manager=True)
        wrapper = manager._tool_graph.root_wrappers[0]
        window = manager.get_imagetool(0)
        window.showMaximized()
        window.showMinimized()

        wrapper.show()

        assert window.isVisible()
        assert not window.isMinimized()
        assert window.isMaximized()


@pytest.mark.parametrize("show", [False, True])
@pytest.mark.parametrize("activate", [False, True])
def test_manager_activation_respects_show_option(
    qtbot, test_data, manager_context, show, activate
) -> None:
    with manager_context() as manager:
        window = erlab.interactive.imagetool.ImageTool(test_data)

        manager.add_imagetool(window, show=show, activate=activate)

        assert window.isVisible() is show


def test_reapplying_workspace_link_state_keeps_color_cache_valid(
    manager_context,
) -> None:
    with manager_context() as manager:
        data = xr.DataArray(np.arange(12.0).reshape(3, 4))
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        node = manager._node_for_target(0)
        node.set_workspace_link_state("link-group", link_colors=True)
        manager._reconcile_workspace_link_color_cache()
        state = manager._workspace_state
        previous = state.binding_generation

        node.set_workspace_link_state("link-group", link_colors=False)

        assert not manager._workspace_link_color_cache_dirty
        assert node.workspace_link_key == "link-group"
        assert not node.workspace_link_colors
        assert state.binding_generation > previous


def test_wrapper_provenance_value_remap_updates_input_specs() -> None:
    provenance = full_data()

    assert _ManagedWindowNode._remap_provenance_value(None, lambda value: value) is None
    assert (
        _ManagedWindowNode._remap_provenance_value(provenance, lambda value: value)
        == provenance
    )
    script_input = ScriptInput(
        name="data",
        source_spec=provenance.model_dump(mode="json"),
        provenance_spec=provenance.model_dump(mode="json"),
    )
    remapped = remap_script_input_provenance(
        script_input,
        lambda _value: ToolProvenanceSpec(kind="public_data"),
    )
    assert remapped.parsed_source_spec() == ToolProvenanceSpec(kind="public_data")
    assert remapped.parsed_provenance_spec() == ToolProvenanceSpec(kind="public_data")


def test_wrapper_materializes_source_binding_without_changing_provenance() -> None:
    source = xr.DataArray([1.0], dims=("x",))
    spec = full_data()
    invalidations: list[None] = []
    node = types.SimpleNamespace(
        _source_spec=None,
        _source_binding=types.SimpleNamespace(materialize=lambda _data: spec),
        _invalidate_provenance_caches=lambda: invalidations.append(None),
    )

    assert (
        _ManagedWindowNode._materialized_source_spec(
            typing.cast("_ManagedWindowNode", node), source
        )
        == spec
    )
    assert node._source_spec == spec
    assert node._source_binding is None
    assert invalidations == [None]


def test_watched_source_dtype_change_marks_provenance_changed() -> None:
    changes: list[None] = []
    dirty: list[str] = []
    node = types.SimpleNamespace(
        uid="watched",
        watched=True,
        _source_input_dtype=None,
        _mark_provenance_changed=lambda: changes.append(None),
        manager=types.SimpleNamespace(
            _mark_node_state_dirty=lambda uid: dirty.append(uid)
        ),
    )

    _ImageToolWrapper.set_source_input_dtype(
        typing.cast("_ImageToolWrapper", node), np.dtype("int64")
    )

    assert node._source_input_dtype == np.dtype("int64")
    assert changes == [None]
    assert dirty == ["watched"]


def test_wrapper_provenance_owner_remap_rolls_back_atomically(
    qtbot,
    test_data,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        tool = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        index = manager.add_imagetool(tool, show=False)
        node = manager._tool_graph.root_wrappers[index]
        node._source_spec = full_data()
        before = node._provenance_owner_snapshot()

        with pytest.raises(RuntimeError, match="ownership changed"):
            node._apply_provenance_owner_snapshot(
                dataclasses.replace(
                    before,
                    pending_payload=(pathlib.Path("other.itws"), "/0/imagetool"),
                )
            )

        applied: list[object] = []

        def _apply(snapshot) -> None:
            applied.append(snapshot)
            if len(applied) == 1:
                raise RuntimeError("apply failed")

        monkeypatch.setattr(node, "_apply_provenance_owner_snapshot", _apply)
        with pytest.raises(RuntimeError, match="apply failed"):
            node.remap_provenance_owners(
                lambda spec: spec.model_copy(update={"kind": "public_data"})
            )
        assert len(applied) == 2
        assert applied[-1] == before

        with monkeypatch.context() as detached:
            detached.setattr(node, "_manager", lambda: None)
            node.commit_provenance_owner_remap()


def test_wrapper_applies_tool_owned_script_inputs(qtbot) -> None:
    changed: list[str | None] = []
    previous = ScriptInput(name="data", source_spec=full_data().model_dump(mode="json"))
    replacement = ScriptInput(
        name="data",
        source_spec=ToolProvenanceSpec(kind="public_data").model_dump(mode="json"),
        provenance_spec=ToolProvenanceSpec(kind="public_data").model_dump(mode="json"),
    )
    tool = erlab.interactive.utils.ToolWindow()
    qtbot.addWidget(tool)
    tool.set_script_inputs((previous,), primary_input="data")
    tool._pending_input_transaction = erlab.interactive.utils._ToolInputTransaction(
        (previous,)
    )
    tool.sigProvenanceChanged.connect(lambda: changed.append(None))
    node = types.SimpleNamespace(
        imagetool=None,
        tool_window=tool,
        _pending_workspace_payload=None,
        _pending_workspace_payload_kind=None,
        _pending_workspace_payload_attrs=None,
        _workspace_tool_data_references={},
        _set_workspace_tool_data_references=lambda _references: None,
        _source_spec=None,
        _provenance_spec=None,
        _legacy_source_history_id=None,
        _revision_ids_by_role={},
        _mark_provenance_changed=lambda **_kwargs: None,
    )

    def commit() -> None:
        changed.append("commit")

    state = erlab.interactive.utils._ToolInputState(
        (replacement,),
        "data",
        erlab.interactive.utils._ToolInputTransaction((replacement,), commit),
    )
    snapshot = _NodeProvenanceOwnerSnapshot(
        imagetool=None,
        tool_window=tool,
        pending_payload=None,
        pending_payload_kind=None,
        node_source_spec=None,
        node_provenance_spec=None,
        tool_input_state=state,
        pending_payload_attrs=None,
        workspace_tool_data_references={},
        node_legacy_source_history_id=None,
        node_revision_ids_by_role={},
    )

    _ManagedWindowNode._apply_provenance_owner_snapshot(
        typing.cast("_ManagedWindowNode", node), snapshot
    )

    assert tool.script_inputs == (replacement,)
    assert tool.primary_input == "data"
    assert tool._input_state() == state
    assert tool.active_script_inputs == (replacement, replacement)
    assert changed == [None]
    tool._input_state().pending.commit()
    assert changed == [None, "commit"]


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("native", [True, False], ids=["graph", "callback"])
def test_wrapper_remaps_only_tool_owned_references(
    tmp_path, manager_context, pending: bool, native: bool
) -> None:
    from tests.interactive.imagetool.manager.workspace._support import (
        _AddedTimeChildTool,
    )

    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"))
    original = full_data().model_dump(mode="json")
    replacement = ToolProvenanceSpec(kind="public_data")
    workspace = tmp_path / "references.itws"
    data_key = _persistence_constants.SAVED_TOOL_DATA_NAME
    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True), show=False
        )
        tool = (
            erlab.interactive.derivative.DerivativeTool(data)
            if native
            else _AddedTimeChildTool(data)
        )
        tool.set_script_inputs(
            (ScriptInput(name="data", source_spec=original),), primary_input="data"
        )
        uid = manager.add_childtool(
            tool, script_inputs={"data": 0}, parent=0, show=False
        )
        manager._workspace_controller.saving._save_workspace_document(workspace)
        if pending:
            assert manager._workspace_controller.loading._load_workspace_file(
                workspace, replace=True, associate=False, mark_dirty=False, select=False
            )
        node = manager._child_node(uid)
        before = node._provenance_owner_snapshot()
        if native:
            graph = manager._operations.graph
            tracked = graph.tracked_inputs(uid)
            assert before.tool_input_state is None
            if pending:
                assert (
                    _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR
                    not in node.pending_workspace_payload_attrs
                )
            _, changed = node.remap_provenance_owners(lambda _spec: replacement)
            assert not changed
            assert graph.tracked_inputs(uid) == tracked
            assert manager.get_childtool(uid).script_inputs[0].source_spec == original
            return
        if not pending:
            assert (
                before.workspace_tool_data_references[data_key]["source_spec"]
                == original
            )

        snapshot, changed = node.remap_provenance_owners(lambda _spec: replacement)

        assert changed
        if pending:
            references = json.loads(
                node.pending_workspace_payload_attrs[
                    _persistence_constants.TOOL_DATA_REFERENCES_ATTR
                ]
            )
            assert references[data_key]["source_spec"] == replacement.model_dump(
                mode="json"
            )
        else:
            assert node._workspace_tool_data_references[data_key]["source_spec"] == (
                replacement.model_dump(mode="json")
            )
        node.restore_provenance_owners(snapshot)
        assert node._provenance_owner_snapshot() == before


def test_wrapper_parent_refresh_marks_missing_output_unavailable() -> None:
    states: list[str] = []
    node = types.SimpleNamespace(
        uid="output",
        tool_window=None,
        _output_id="missing-output",
        _source_auto_update=True,
        imagetool=object(),
        source_state="fresh",
        manager=types.SimpleNamespace(
            _operations=types.SimpleNamespace(graph=ProvenanceGraph()),
            _extensions=types.SimpleNamespace(
                execution=types.SimpleNamespace(
                    capture_replay_sources=lambda: contextlib.nullcontext()
                )
            ),
        ),
        _resolved_output_payload=lambda: None,
        _set_source_state=states.append,
    )

    assert not _ManagedWindowNode.handle_parent_source_replaced(
        typing.cast("_ManagedWindowNode", node), xr.DataArray([1.0])
    )
    assert states == ["unavailable"]


def test_wrapper_preview_fallback_branches(monkeypatch) -> None:
    fallback = QtGui.QPixmap(3, 2)
    fallback.fill(QtGui.QColor("red"))
    rendered = QtGui.QPixmap(4, 6)
    rendered.fill(QtGui.QColor("blue"))
    invalid = object()
    default_pixmap = object()

    class _FakeImageItem:
        def __init__(
            self,
            pixmap: QtGui.QPixmap | object | None = default_pixmap,
            *,
            raise_pixmap: bool = False,
        ) -> None:
            self.pixmap = (
                rendered
                if pixmap is default_pixmap
                else typing.cast("QtGui.QPixmap | None", pixmap)
            )
            self.raise_pixmap = raise_pixmap

        def getPixmap(self) -> QtGui.QPixmap | None:
            if self.raise_pixmap:
                raise RuntimeError("pixmap unavailable")
            return self.pixmap

    class _FakeViewBox:
        def __init__(self, width: float, height: float) -> None:
            self._rect = QtCore.QRectF(0.0, 0.0, width, height)

        def rect(self) -> QtCore.QRectF:
            return self._rect

    class _FakeMainImage:
        def __init__(
            self,
            *,
            view_box: object = None,
            items: list[object] | None = None,
        ) -> None:
            self._view_box = (
                view_box if view_box is not None else _FakeViewBox(2.0, 8.0)
            )
            self.slicer_data_items = [_FakeImageItem()] if items is None else items

        def getViewBox(self) -> object:
            return self._view_box

    class _FakeSlicerArea:
        def __init__(
            self,
            main_image: object = None,
            *,
            raise_main: bool = False,
            current_cursor: int = 0,
        ) -> None:
            self._main_image = _FakeMainImage() if main_image is None else main_image
            self._raise_main = raise_main
            self.current_cursor = current_cursor

        def _update_if_delayed(self) -> None:
            return

        @property
        def main_image(self) -> object:
            if self._raise_main:
                raise RuntimeError("main image unavailable")
            return self._main_image

    class _FakeImageTool:
        def __init__(self, slicer_area: _FakeSlicerArea) -> None:
            self.slicer_area = slicer_area

    def _preview(slicer_area: _FakeSlicerArea) -> tuple[float, QtGui.QPixmap]:
        return _preview_from_imagetool(
            typing.cast(
                "erlab.interactive.imagetool.ImageTool",
                _FakeImageTool(slicer_area),
            ),
            1.5,
            fallback,
        )

    monkeypatch.setattr(
        erlab.interactive.utils,
        "qt_is_valid",
        lambda obj, *_args: obj is not invalid,
    )

    assert _preview_from_imagetool(None, 1.5, fallback) == (1.5, fallback)
    assert _preview(_FakeSlicerArea(raise_main=True)) == (1.5, fallback)
    assert _preview(_FakeSlicerArea(invalid)) == (1.5, fallback)
    assert _preview(_FakeSlicerArea(_FakeMainImage(view_box=invalid))) == (
        1.5,
        fallback,
    )
    assert _preview(
        _FakeSlicerArea(_FakeMainImage(view_box=_FakeViewBox(0.0, 2.0)))
    ) == (
        1.5,
        fallback,
    )
    assert _preview(_FakeSlicerArea(_FakeMainImage(items=[]))) == (1.5, fallback)
    for cursor in (-1, 1):
        assert _preview(_FakeSlicerArea(current_cursor=cursor)) == (1.5, fallback)
    assert _preview(_FakeSlicerArea(_FakeMainImage(items=[invalid]))) == (1.5, fallback)
    assert _preview(
        _FakeSlicerArea(
            _FakeMainImage(items=[_FakeImageItem(), invalid]), current_cursor=1
        )
    ) == (1.5, fallback)
    assert _preview(
        _FakeSlicerArea(_FakeMainImage(items=[_FakeImageItem(raise_pixmap=True)]))
    ) == (1.5, fallback)
    assert _preview(_FakeSlicerArea(_FakeMainImage(items=[_FakeImageItem(None)]))) == (
        1.5,
        fallback,
    )
    assert _preview(
        _FakeSlicerArea(_FakeMainImage(items=[_FakeImageItem(QtGui.QPixmap())]))
    ) == (1.5, fallback)

    ratio, pixmap = _preview(_FakeSlicerArea(_FakeMainImage()))
    assert ratio == 4.0
    assert not pixmap.isNull()


def test_wrapper_note_coercion_and_setter_validation(
    caplog,
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    assert _coerce_note(None) == ""
    assert _coerce_note(b"encoded note") == "encoded note"
    assert _coerce_note("plain note") == "plain note"

    with caplog.at_level(logging.WARNING):
        assert _coerce_note(b"\xff") == ""
        assert _coerce_note(1) == ""
    assert "Ignoring invalid saved manager note" in caplog.text

    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        tool = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        index = manager.add_imagetool(tool, show=False, note=b"stored note")
        wrapper = manager._tool_graph.root_wrappers[index]
        assert wrapper.note == "stored note"
        assert wrapper.has_note
        wrapper.note = "   "
        assert not wrapper.has_note
        with pytest.raises(TypeError, match="note must be a string"):
            wrapper.note = typing.cast("str", object())


def test_wrapper_loader_code_and_metadata_helper_branches(
    tmp_path: pathlib.Path,
) -> None:
    import math

    file_path = tmp_path / "data.nc"

    def _local_loader() -> None:
        return None

    def _missing_module_loader() -> None:
        return None

    _missing_module_loader.__module__ = "missing_erlab_loader_module"
    _missing_module_loader.__qualname__ = "load"

    def _missing_attr_loader() -> None:
        return None

    _missing_attr_loader.__module__ = "math"
    _missing_attr_loader.__qualname__ = "missing_loader"
    dataarray_selection = FileDataSelection(kind="dataarray")

    assert _load_source_details_from_file(file_path, None).load_code is None
    assert _load_provenance_from_file_details(file_path, None) is None
    with pytest.raises(TypeError, match="FileDataSelection"):
        _load_source_details_from_file(
            file_path,
            typing.cast("typing.Any", ("example", {}, 0)),
        )
    provenance = _load_provenance_from_file_details(
        file_path,
        (
            xr.load_dataarray,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataarray"),
        ),
    )
    assert provenance is not None
    assert provenance.kind == "file"
    assert provenance.file_load_source is not None
    assert provenance.file_load_source.replay_call is not None
    assert provenance.file_load_source.replay_call.target == "xarray.load_dataarray"
    selected_code = _load_source_details_from_file(
        file_path,
        ("example", {}, FileDataSelection(kind="sequence_index", value=1)),
    ).load_code
    assert selected_code is not None
    assert "data_loaded" not in selected_code
    assert "isinstance" not in selected_code
    assert "imagetool" not in selected_code

    expected = xr.DataArray([3.0, 4.0], dims="x")
    selected_loaders: list[str] = []
    fake_io = types.SimpleNamespace(
        set_loader=selected_loaders.append,
        load=lambda _path: [xr.DataArray([1.0, 2.0], dims="x"), expected],
    )
    namespace = {"erlab": types.SimpleNamespace(io=fake_io)}
    exec(selected_code, namespace)  # noqa: S102
    assert selected_loaders == ["example"]
    xr.testing.assert_identical(namespace["data"], expected)
    assert (
        _load_source_details_from_file(
            file_path,
            ("example", {}, FileDataSelection(kind="parsed_index", value=0)),
        ).load_code
        is None
    )
    assert (
        _load_provenance_from_file_details(
            file_path,
            ("example", {}, FileDataSelection(kind="parsed_index", value=0)),
        )
        is None
    )
    assert (
        _load_source_details_from_file(
            file_path,
            (_local_loader, {}, dataarray_selection),
        ).load_code
        is None
    )
    assert (
        _load_provenance_from_file_details(
            file_path,
            (_local_loader, {}, dataarray_selection),
        )
        is None
    )
    assert _loader_callable_text(_local_loader) is None
    for loader, label, text in (
        (None, "Loader", "(unavailable)"),
        (("example", {}, dataarray_selection), "Loader", "example"),
        (
            (_local_loader, {}, dataarray_selection),
            "Load Function",
            repr(_local_loader),
        ),
    ):
        details = _load_source_details_from_file(file_path, loader)
        assert (details.loader_label, details.loader_text) == (label, text)
    assert _loader_callable_text(_missing_module_loader) == (
        "missing_erlab_loader_module.load"
    )
    assert _loader_callable_text(_missing_attr_loader) == "math.missing_loader"

    math_code = _load_source_details_from_file(
        file_path,
        (math.sqrt, {"bad-key": 1}, dataarray_selection),
    ).load_code
    assert math_code == (
        f'import math\n\ndata = math.sqrt({str(file_path)!r}, **{{"bad-key": 1}})'
    )

    missing_module_code = _load_source_details_from_file(
        file_path,
        (_missing_module_loader, {}, dataarray_selection),
    ).load_code
    assert missing_module_code == (
        "import missing_erlab_loader_module\n\n"
        f"data = missing_erlab_loader_module.load({str(file_path)!r})"
    )

    chunked = xr.DataArray(
        np.zeros((5, 4)),
        dims=("x", "y"),
    ).chunk({"x": (2, 3), "y": 2})
    assert _format_chunk_summary(xr.DataArray(np.zeros(2), dims=("x",))) == "In memory"
    assert _format_chunk_summary(chunked) == "x=2, 3; y=2"


def test_added_time_helpers_use_aware_datetimes(caplog) -> None:
    added = datetime.datetime(
        2024,
        1,
        2,
        3,
        4,
        5,
        987654,
        tzinfo=datetime.timezone(datetime.timedelta(hours=9), "KST"),
    )

    assert _coerce_added_time(added) == added.replace(microsecond=0)
    assert _coerce_added_time(added.isoformat().encode()) == added.replace(
        microsecond=0
    )
    assert _format_added_time(added) == added.astimezone().strftime(
        "%Y-%m-%d %H:%M:%S %Z (%z)"
    )
    fallback = _coerce_added_time(None)
    assert fallback.tzinfo is not None
    assert fallback.utcoffset() is not None

    caplog.set_level(logging.WARNING)
    for invalid in (
        "not-a-date",
        b"\xff",
        object(),
        datetime.datetime(2024, 1, 2, 3, 4, 5),
    ):
        fallback = _coerce_added_time(invalid, node_uid="bad-node")
        assert fallback.tzinfo is not None
        assert fallback.utcoffset() is not None

    assert (
        "Ignoring invalid saved manager added timestamp for node bad-node"
        in caplog.text
    )


def test_take_window_clears_and_reattach_restores_manager_execution_host(
    qtbot,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        index = manager.add_imagetool(tool, show=False)
        wrapper = manager._tool_graph.root_wrappers[index]

        assert tool.slicer_area._stored_code_authorizer is not None
        assert tool.slicer_area._in_manager

        detached = wrapper.take_window()

        assert detached is tool
        assert tool.slicer_area._stored_code_authorizer is None
        assert not tool.slicer_area._in_manager

        wrapper.window = tool

        assert tool.slicer_area._stored_code_authorizer is not None
        assert tool.slicer_area._in_manager


def test_wrapper_source_data_replaced_uses_parent_fallback(
    qtbot,
    monkeypatch,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        manager.show()
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)

        itool(test_data, manager=True)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        wrapper = manager._tool_graph.root_wrappers[0]
        updated = test_data.copy(deep=True)
        updated.data = np.asarray(updated.data) * 7
        reads = 0

        def read():
            nonlocal reads
            reads += 1
            return updated

        monkeypatch.setattr(wrapper, "current_source_data", read)
        wrapper._handle_source_data_replaced(object())
        assert reads == 0
        children = [
            manager.add_imagetool_child(
                itool(test_data, manager=False, execute=False),
                wrapper.index,
                source_spec=full_data(),
                source_auto_update=True,
                show=False,
            )
            for _ in range(2)
        ]

        # Registration reads the parent to compose each initial history.
        reads = 0
        wrapper._handle_source_data_replaced(object())

        assert reads == 1
        for uid in children:
            xr.testing.assert_identical(
                manager._child_node(uid).current_public_data(), updated
            )


@pytest.mark.parametrize("case", ["ordinary", "filtered", "promoted_1d", "no_array"])
def test_graph_captures_the_signaled_public_data(manager_context, monkeypatch, case):
    from erlab._provenance._operations import NormalizeOperation

    arr = xr.DataArray(
        np.arange(12.0).reshape(4, 3) + 1,
        dims=("x", "y"),
        coords={"x": [0.0, 1.0, 3.0, 7.0], "y": [0.0, 1.0, 2.0]},
        attrs={"sample": ["original"]},
        name="test",
    )
    if case == "promoted_1d":
        arr = arr.isel(y=0, drop=True)
    with manager_context() as manager:
        tool = itool(arr, manager=False, execute=False)
        index = manager.add_imagetool(tool, show=False, source_input_ndim=arr.ndim)
        node = manager._node_for_target(index)
        operations = manager._operations
        operations.observe(node)
        previous = operations.graph.current_revision(node.uid)
        requested = []
        data_for_role = node.data_for_role

        def record(role, **kwargs):
            requested.append(role)
            return data_for_role(role, **kwargs)

        monkeypatch.setattr(node, "data_for_role", record)
        if case == "filtered":
            tool.slicer_area.apply_filter_operation(
                NormalizeOperation(dims=("x",), mode="min"), emit_edited=True
            )
        elif case == "no_array":
            node._handle_source_data_replaced(None)
        else:
            manager._data_replace(
                [(arr + 3).assign_attrs(arr.attrs).rename(arr.name)], [index]
            )

        key = operations.graph.current_revision(node.uid)
        assert key != previous
        assert key in node.active_revision_ids()
        if case != "filtered":
            assert previous not in node.active_revision_ids()
        assert requested.count("displayed") == (1 if case == "no_array" else 0)
        expected = data_for_role("displayed")
        stored = operations.graph.data(key)
        xr.testing.assert_identical(stored, expected)
        if case == "promoted_1d":
            xr.testing.assert_identical(
                stored, (arr + 3).assign_attrs(arr.attrs).rename(arr.name)
            )
        if case == "filtered":
            assert not stored.equals(data_for_role("source"))
        with pytest.raises(ValueError, match="read-only"):
            expected.values[:] = -123
        xr.testing.assert_identical(operations.graph.data(key), stored)


@pytest.mark.parametrize("grid_size", [2, 512])
def test_managed_operation_shares_published_result_on_create_and_refresh(
    qtbot, manager_context, grid_size
):
    from erlab.interactive.imagetool.dialogs import InterpolationDialog

    def window(data):
        return itool(data, manager=False, execute=False)

    spectrum = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        coords={"x": np.arange(3.0), "y": np.arange(4.0)},
        name="source",
    )
    spectrum = spectrum.assign_coords(detector=spectrum + 100)
    axis = np.linspace(0, 2, grid_size)
    grid = xr.DataArray(
        np.zeros((grid_size, grid_size)),
        dims=("x", "y"),
        coords={"x": axis, "y": axis},
        name="grid",
    )
    with manager_context() as manager:
        source = manager._node_for_target(
            manager.add_imagetool(window(spectrum), show=False)
        )
        target = manager._node_for_target(
            manager.add_imagetool(window(grid), show=False)
        )
        dialog = InterpolationDialog(source.slicer_area)
        qtbot.addWidget(dialog)
        dialog.target_tabs.setCurrentIndex(1)
        dialog.target_tool_selector.set_current_uid(target.uid)
        dialog.accept()
        child = manager._child_node(source._childtool_indices[-1])
        graph = manager._operations.graph

        def check_published(expected):
            key = graph.current_revision(child.uid)
            public = child.slicer_area.displayed_data
            stored = manager._provenance_revisions._captured_data(key)
            xr.testing.assert_identical(public, expected)
            captured = graph._displayed[key].data
            for value in (public, stored):
                for actual, reference in (
                    (value, captured),
                    (value.detector, captured.detector),
                ):
                    assert np.shares_memory(actual.values, reference.values)
                    assert not actual.values.flags.writeable
            return public

        before = check_published(spectrum.interp_like(grid))
        changed = grid.assign_coords(x=0.5 + 0.5 * grid.x)
        target.slicer_area.replace_source_data(changed)
        manager._set_metadata_node(child)
        manager.refresh_revision_button.click()
        check_published(spectrum.interp_like(changed))
        xr.testing.assert_identical(before, spectrum.interp_like(grid))


@pytest.mark.parametrize("nonuniform", [False, True])
def test_managed_slicer_shares_the_owned_dimension_in_a_promoted_spectrum(
    manager_context, nonuniform
):
    indices = np.arange(2048, dtype=np.float64)
    if nonuniform:
        indices[-1] += 0.5
    spectrum = xr.DataArray(np.zeros_like(indices), dims="x", coords={"x": indices})
    with manager_context() as manager:
        index = manager.add_imagetool(
            itool(spectrum, manager=False, execute=False), show=False
        )
        area = manager._node_for_target(index).slicer_area
        stored = area.displayed_data.x.values
        rendered = area.data
        assert len(rendered.stack_dim) == 1
        assert ("x_idx" in rendered.dims) is nonuniform
        assert not np.shares_memory(stored, indices)
        assert np.shares_memory(rendered.x.values, stored)
        assert not stored.flags.writeable
        indices[:] = -1
        assert rendered.x.values[-1] == (2047.5 if nonuniform else 2047.0)
