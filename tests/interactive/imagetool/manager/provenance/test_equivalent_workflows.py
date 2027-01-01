"""Compare the same calculation across Manager workflows."""

import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtWidgets

import erlab
from erlab._provenance import FileVersion
from erlab._provenance._model import FileDataSelection, full_data, script
from erlab._provenance._operations import (
    ArithmeticOperation,
    GaussianFilterOperation,
    NormalizeOperation,
    ScriptCodeOperation,
)
from erlab.interactive._code_trust import _ui
from erlab.interactive.imagetool import ImageTool, itool
from erlab.interactive.imagetool.dialogs import ThinDialog
from erlab.interactive.imagetool.manager._console import ToolsNamespace
from erlab.interactive.imagetool.manager._details_panel import (
    _PROVENANCE_STEPS_CLIPBOARD_MIME,
    _provenance_step_clipboard_payload,
)
from erlab.interactive.imagetool.manager._io import _MultiFileHandler
from tests.interactive.imagetool.manager.helpers import (
    _exec_generated_code,
    copy_full_code_for_uid,
    open_netcdf_scans,
    select_calculations,
    select_tools,
    set_transform_launch_mode,
)
from tests.interactive.imagetool.manager.workspace._support import _released_workspace


def _scan(start=1):
    return xr.DataArray(
        np.arange(20, dtype=np.float32).reshape(4, 5) + start,
        coords={"x": np.arange(4.0), "y": np.arange(5.0)},
        name="scan",
    )


def _open(manager, path):
    assert manager._workspace_controller.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )


def _reopen(manager, path):
    manager._workspace_controller.saving._save_workspace_document(path)
    _open(manager, path)


def _assert_image(actual, expected):
    xr.testing.assert_identical(actual, expected)
    assert actual.dtype == expected.dtype


def _check_export(manager, monkeypatch, index, expected):
    item = ToolsNamespace(manager)[index]
    _assert_image(item.data, expected)
    code = copy_full_code_for_uid(monkeypatch, manager, item.uid)
    _assert_image(_exec_generated_code(code, {})["derived"], expected)


def _copy_step(manager, index, step=-1):
    manager.tree_view.clearSelection()
    select_tools(manager, [index])
    manager._update_info()
    select_calculations(manager, step)
    clipboard = QtWidgets.QApplication.clipboard()
    clipboard.clear()
    menu = manager._build_metadata_derivation_menu()
    action = manager._metadata_copy_selected_action
    assert action in menu.actions()
    assert action.isEnabled()
    action.trigger()
    payload = clipboard.mimeData().data(_PROVENANCE_STEPS_CLIPBOARD_MIME)
    assert payload
    return bytes(payload)


def _check_selection(target, other, expected):
    clipboard = QtWidgets.QApplication.clipboard()
    selected = _provenance_step_clipboard_payload(clipboard.mimeData()).spec
    names = selected.history.source_names(selected.lineage(), selected_only=True)
    namespace = {
        name: target if key == selected.primary else other
        for key, name in names.items()
    }
    _assert_image(
        _exec_generated_code(clipboard.text(), namespace)[selected.output_name],
        expected,
    )


def _paste(manager, index, payload):
    manager.tree_view.clearSelection()
    select_tools(manager, [index])
    mime = QtCore.QMimeData()
    mime.setData(_PROVENANCE_STEPS_CLIPBOARD_MIME, payload)
    QtWidgets.QApplication.clipboard().setMimeData(mime)
    manager._paste_provenance_steps_from_clipboard()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = [tmp_path / f"input-{i}.nc" for i in (1, 5)]
    for path, start in zip(paths, (1, 5), strict=True):
        _scan(start).to_netcdf(path, engine="h5netcdf")
    return paths


@pytest.fixture
def released(inputs, tmp_path):
    return _released_workspace(tmp_path, "v3.30.1-console-images")


@pytest.mark.parametrize("route", ["open", "replace", "watch", "observed"])
def test_small_frame_has_one_value(manager_context, tmp_path, request, route):
    import dask
    import dask.array as da
    from dask.callbacks import Callback

    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    erlab.interactive.options[option] = 256
    frame = _scan(101).expand_dims(z=np.arange(4), axis=-1)
    path = tmp_path / "detector.npy"
    np.save(path, frame.values)
    lazy = frame.copy(
        data=da.from_delayed(
            dask.delayed(np.load)(path), shape=frame.shape, dtype=frame.dtype
        )
    )
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        if route == "open":
            itool(lazy, manager=True, execute=False)
        elif route == "watch":
            manager._data_watched_update("scan", "kernel", frame - 100)
            manager._data_watched_update("scan", "kernel", lazy)
        else:
            itool(frame - 100, manager=True, execute=False)
            if route == "observed":
                tools.itool(tools[0] * 3, manager=True, execute=False)
            itool(lazy, manager=True, execute=False, replace=0)
        manager._flush_idle_work(force=True)
        np.save(path, frame.values + 100)
        area = manager.get_imagetool(0).slicer_area
        tasks = []
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            area.set_index(2, 3)
            manager._flush_idle_work(force=True)
        child = manager.ntools
        tools.itool(tools[0] * 2, manager=True, execute=False)
        _assert_image(tools[child].data, frame * 2)
        assert not area.data_chunked
        assert not tasks
        _reopen(manager, tmp_path / "frame.itws")
        _assert_image(tools[0].data, frame)


@pytest.mark.parametrize(
    "route", ["open", "replace", "observed", "transpose-first", "transpose", "filter"]
)
def test_watched_integer_image_agrees_with_the_notebook(
    manager_context, monkeypatch, route
):
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        scan = _scan().astype("int16")
        expected = scan.astype(float)
        manager._data_watched_update(
            "scan", "kernel", scan if route == "open" else _scan(19)
        )
        area = manager.get_imagetool(0).slicer_area
        if route == "observed":
            tools.itool(tools[0] + 1, manager=True, execute=False)
        if route == "transpose-first":
            area.transpose_main_image()
        if route != "open":
            manager._data_watched_update("scan", "kernel", scan)
        if route == "transpose":
            area.transpose_main_image()
        if route.startswith("transpose"):
            _assert_image(area.data, expected.T)
        if route == "filter":
            area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
            expected = expected - expected.min("x")

        tools.itool(tools[0] * 5000, manager=True, execute=False)
        result = tools[manager.ntools - 1]
        _assert_image(result.data, expected * 5000)
        code = copy_full_code_for_uid(monkeypatch, manager, result.uid)
        exported = _exec_generated_code(code, {"scan": scan})
        _assert_image(exported["derived"], expected * 5000)


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("reopen", [False, True])
def test_duplicate_preserves_explicit_chunks(
    manager_context, tmp_path, observed, reopen
):
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        frame = _scan().chunk({"x": 3})
        manager.add_imagetool(
            itool(frame, manager=False, execute=False, auto_compute=False), show=False
        )
        if observed:
            tools.itool(tools[0] + 1, manager=True, execute=False)
        if reopen:
            _reopen(manager, tmp_path / "chunks.itws")

        copy = manager.duplicate_imagetool(0)
        data = manager.get_imagetool(copy).slicer_area._data
        assert data.chunks == frame.chunks
        _assert_image(data, frame)


def test_file_load_records_the_viewer_conversion(
    manager_context, qtbot, tmp_path, monkeypatch
):
    from erlab._provenance import _checkpoint

    policy = _checkpoint.image_display_dtype
    decisions = []

    def record(dtype):
        if dtype.kind == "i":
            decisions.append(dtype)
        return policy(dtype)

    monkeypatch.setattr(_checkpoint, "image_display_dtype", record)
    path = tmp_path / "scan.nc"
    frame = _scan().astype("int16")
    frame.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 5000, manager=True, execute=False)
        _check_export(manager, monkeypatch, 1, frame.astype(float) * 5000)
        _reopen(manager, tmp_path / "scan.itws")
        _check_export(manager, monkeypatch, 1, frame.astype(float) * 5000)
        assert decisions == [frame.dtype]


def _replace_scan(path, scan):
    updated = path.with_name("updated.nc")
    scan.to_netcdf(updated, engine="h5netcdf")
    updated.replace(path)


def _read_scan(path, **options):
    return xr.load_dataarray(path, **options)


def _standalone_scan(qtbot, path, scan, *, reader=xr.load_dataarray):
    scan.to_netcdf(path, engine="h5netcdf")
    options = {"engine": "h5netcdf"}
    tool = ImageTool(
        reader(path, **options),
        file_path=path,
        load_func=(reader, options, FileDataSelection(kind="dataarray")),
        _file_backing=FileVersion.capture(path)
        if reader is xr.load_dataarray
        else None,
    )
    qtbot.addWidget(tool)
    return tool


@pytest.mark.parametrize("view", ["standalone", "custom", "workspace"])
def test_reload_standalone_filter_before_thin(
    qtbot, manager_context, tmp_path, monkeypatch, view
):
    scan = xr.DataArray(
        np.zeros((12, 8), dtype=np.int16),
        coords={"x": np.arange(12), "y": np.arange(8)},
        name="scan",
    )
    scan[6] = 1

    def filter_and_thin(data):
        return erlab.analysis.image.gaussian_filter(data, sigma={"x": 1.0}).thin(y=2)

    expected = filter_and_thin(scan.astype(float))
    path = tmp_path / "scan.nc"
    reader = _read_scan if view == "custom" else xr.load_dataarray
    tool = _standalone_scan(qtbot, path, scan, reader=reader)
    tool.slicer_area.apply_filter_operation(GaussianFilterOperation(sigma={"x": 1.0}))
    dialog = ThinDialog(tool.slicer_area)
    qtbot.addWidget(dialog)
    dialog.dim_checks["y"].setChecked(True)
    dialog.factor_spins["y"].setValue(2)
    set_transform_launch_mode(dialog, "replace")
    dialog.accept()
    _assert_image(tool.slicer_area.displayed_data, expected)
    exported = tmp_path / "filtered.itool"
    tool.to_file(exported)
    restored = ImageTool.from_file(exported)
    _assert_image(restored.slicer_area.displayed_data, expected)
    if view != "workspace":
        qtbot.addWidget(restored)
        for incoming in (scan.astype("float32"), scan):
            _replace_scan(path, incoming)
            assert restored.slicer_area._reload()
            spec = restored.provenance_spec
            copied = _exec_generated_code(spec.display_code(), {})[spec.active_name]
            filtered = (
                expected if incoming.dtype.kind == "i" else filter_and_thin(incoming)
            )
            _assert_image(copied, filtered)
            _assert_image(restored.slicer_area.displayed_data, filtered)
    else:
        with manager_context() as manager:
            manager.add_imagetool(restored, show=False)
            _reopen(manager, tmp_path / "filtered.itws")
            item = ToolsNamespace(manager)[0]
            _assert_image(item.data, expected)
            monkeypatch.setattr(
                erlab.interactive.utils.MessageDialog,
                "critical",
                lambda *args, **kwargs: pytest.fail(str(args)),
            )
            monkeypatch.setattr(manager._operations, "show_reload_problem", pytest.fail)
            assert manager._operations.update(item.uid, reload=True)
            _check_export(manager, monkeypatch, 0, expected)
            _replace_scan(path, scan * 2)
            assert manager._operations.update(item.uid, reload=True)
            _check_export(manager, monkeypatch, 0, expected * 2)
            _reopen(manager, tmp_path / "resaved.itws")
            _check_export(manager, monkeypatch, 0, expected * 2)


def test_reload_standalone_drops_only_missing_chunk_axes(qtbot, tmp_path, monkeypatch):
    path = tmp_path / "scan.nc"
    scan = xr.DataArray(
        np.arange(144.0).reshape(6, 8, 3),
        coords={"x": np.arange(6), "y": np.arange(8), "z": np.arange(3)},
        name="scan",
    )
    tool = _standalone_scan(qtbot, path, scan)
    area = tool.slicer_area
    area._set_chunks({"x": 3, "z": 2})
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *_: pytest.fail("Reload failed after the axes changed"),
    )
    for updated in (scan.isel(z=0, drop=True), scan + 1):
        _replace_scan(path, updated)
        assert area._reload()
        expected = updated.chunk({"x": 3})
        spec = tool.provenance_spec
        copied = _exec_generated_code(spec.display_code(), {})[spec.active_name]
        for actual in (area.displayed_data, copied):
            _assert_image(actual, expected)
            assert actual.chunks == expected.chunks


def _reload_export(qtbot, exported):
    tool = erlab.interactive.imagetool.ImageTool.from_file(exported)
    qtbot.addWidget(tool)
    with qtbot.wait_signal(tool.slicer_area.sigDataChanged):
        tool.slicer_area.reload()
    return tool


@pytest.mark.parametrize(
    ("before", "after"), [("float32", "int16"), ("int16", "float32")]
)
def test_reload_export_uses_incoming_dtype(
    manager_context, qtbot, tmp_path, monkeypatch, before, after
):
    path = tmp_path / "scan.nc"
    _scan().astype(before).to_netcdf(path, engine="h5netcdf")
    exported = tmp_path / "scaled.itool"
    updated = _scan(2001).astype(after)
    expected = updated.astype(float if after == "int16" else np.float32) * 100
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 100, manager=True, execute=False)
        tools[1].tool.to_file(exported)
        _replace_scan(path, updated)
        assert manager._operations.update(tools[1].uid, reload=True)
        _check_export(manager, monkeypatch, 1, expected)

    tool = _reload_export(qtbot, exported)
    spec = tool.provenance_spec
    replayed = _exec_generated_code(spec.display_code(), {})[spec.active_name]
    _assert_image(tool.slicer_area.displayed_data, expected)
    _assert_image(replayed, expected)


def _open_chunked_scan(qtbot, manager, path, *, chunks=None):
    options = {"engine": "h5netcdf", "chunks": {"y": 2} if chunks is None else chunks}
    reader = _MultiFileHandler(manager, [path], xr.open_dataarray, options)
    with qtbot.wait_signal(reader.sigFinished):
        reader.start()
    assert reader.loaded == [path]


@pytest.mark.parametrize("layout", ["unchanged", "transpose", "chunk"])
def test_reload_reset_computes_the_first_frame(
    manager_context, qtbot, inputs, monkeypatch, request, layout
):
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    with manager_context() as manager:
        erlab.interactive.options[option] = 0
        _open_chunked_scan(qtbot, manager, inputs[0])
        area = manager.get_imagetool(0).slicer_area
        if layout == "transpose":
            area.transpose_main_image()
        elif layout == "chunk":
            area._set_chunks({"x": 3})
        monkeypatch.setattr(
            manager._lineage_controller,
            "_prompt_incompatible_reload_commit",
            lambda _: "replace",
        )
        erlab.interactive.options[option] = 1
        updated = _scan(11).rename(x="z")
        _replace_scan(inputs[0], updated)
        chunks = []
        for _ in range(2):
            area.reload()
            _assert_image(area.displayed_data, updated)
            chunks.append(area.displayed_data.chunks)
        assert chunks == [None, None]


@pytest.mark.parametrize("view", ["manager", "standalone"])
@pytest.mark.parametrize("storage", ["drop", "partial", "sibling"])
def test_reload_duplicate_drops_only_missing_chunk_axes(
    manager_context, qtbot, tmp_path, monkeypatch, request, view, storage
):
    def frame(start):
        return _scan(start).expand_dims(w=np.arange(4), axis=-1)

    path = tmp_path / "scan.nc"
    frame(1).to_netcdf(path, engine="h5netcdf")
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    with manager_context() as manager:
        erlab.interactive.options[option] = 0
        _open_chunked_scan(qtbot, manager, path)
        manager.duplicate_imagetool(0)
        tools = ToolsNamespace(manager)
        chunks = {"x": 3, "y": 3} if storage == "partial" else {"x": 3}
        tools[1].tool.slicer_area._set_chunks(chunks)
        total = tools[0] + tools[1]
        if storage == "sibling":
            # A second duplicate still needs the loader's original y chunks.
            manager.duplicate_imagetool(0)
            tools[2].tool.slicer_area._set_chunks({"w": 2})
            total = total + tools[2]
        tools.itool(total, manager=True, execute=False)
        result = tools[manager.ntools - 1]
        if view == "standalone":
            exported = tmp_path / "sum.itool"
            result.tool.to_file(exported)
            tool = erlab.interactive.imagetool.ImageTool.from_file(exported)
            qtbot.addWidget(tool)
            monkeypatch.setattr(
                erlab.interactive.utils.MessageDialog,
                "critical",
                lambda *_: pytest.fail("Reload failed after the axes changed"),
            )
        else:
            monkeypatch.setattr(
                manager._lineage_controller,
                "_prompt_incompatible_reload_commit",
                lambda _: "replace",
            )
        erlab.interactive.options[option] = 1
        # First keep both storage choices. After x disappears, its chunk size
        # must no longer apply, even when the next scan has x again.
        for i, dim in enumerate(("x", "x", "z", "x")):
            scan = frame(101 + i)
            if dim == "z":
                scan = scan.rename(x=dim)
            _replace_scan(path, scan)
            duplicate = scan
            if i < 2:
                duplicate = scan.chunk({"y": 2}).chunk(chunks)
            elif storage == "partial":
                duplicate = scan.chunk({"y": 3})
            expected = scan + duplicate
            if storage == "sibling":
                expected = expected + scan.chunk({"y": 2, "w": 2})
            if view == "standalone":
                assert tool.slicer_area._reload()
                actual = tool.slicer_area.displayed_data
                spec = tool.provenance_spec
                replayed = _exec_generated_code(spec.display_code(), {})[
                    spec.active_name
                ]
            else:
                assert manager._operations.update(result.uid, reload=True)
                assert tools[0].data.chunks is None
                assert tools[1].data.chunks == duplicate.chunks
                actual = result.data
                code = copy_full_code_for_uid(monkeypatch, manager, result.uid)
                replayed = _exec_generated_code(code, {})["derived"]
            for value in (actual, replayed):
                _assert_image(value, expected)
                assert value.chunks == expected.chunks


def _open_chunked_pair(qtbot, manager, path, request, *, shared):
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    erlab.interactive.options[option] = 0
    _open_chunked_scan(qtbot, manager, path)
    if shared:
        manager.duplicate_imagetool(0)
    else:
        _open_chunked_scan(qtbot, manager, path)
    return ToolsNamespace(manager)


def _count_scan_reads(monkeypatch):
    from xarray.backends.h5netcdf_ import H5NetCDFArrayWrapper

    reads = []
    read = H5NetCDFArrayWrapper._getitem

    def track(self, key):
        if self.variable_name == "scan":
            reads.append(key)
        return read(self, key)

    monkeypatch.setattr(H5NetCDFArrayWrapper, "_getitem", track)
    return reads


@pytest.mark.parametrize("view", ["closed", "export"])
@pytest.mark.parametrize("chunk", [False, True])
def test_reload_selection_reuses_the_full_image(
    manager_context, qtbot, tmp_path, monkeypatch, request, view, chunk
):
    path = tmp_path / "scan.nc"
    scan = _scan().expand_dims(z=np.arange(3), axis=-1)
    scan.to_netcdf(path, engine="h5netcdf")
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    erlab.interactive.options[option] = 0
    with manager_context() as manager:
        _open_chunked_scan(qtbot, manager, path)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0].isel(z=1), manager=True, execute=False)
        if chunk:
            tools[1].tool.slicer_area._set_chunks({"x": 3})
        tools.itool(tools[0] + tools[1], manager=True, execute=False)
        if view == "export":
            exported = tmp_path / "sum.itool"
            tools[2].tool.to_file(exported)
            tool = ImageTool.from_file(exported)
            qtbot.addWidget(tool)
        else:
            manager.remove_imagetool(1)
            manager.remove_imagetool(0)
        erlab.interactive.options[option] = 1
        updated = scan + 10
        _replace_scan(path, updated)
        reads = _count_scan_reads(monkeypatch)
        if view == "export":
            assert tool.slicer_area._reload()
            actual = tool.slicer_area.displayed_data
        else:
            assert manager._operations.update(tools[2].uid, reload=True)
            actual = tools[2].data
        plane = updated.isel(z=1)
        expected = updated + (plane.chunk({"x": 3}) if chunk else plane)
        _assert_image(actual, expected)
        assert actual.chunks == expected.chunks
        assert len(reads) == 3


@pytest.mark.parametrize("view", ["closed", "export"])
@pytest.mark.parametrize("layout", ["contiguous", "shared", "split"])
def test_reload_shares_only_required_scan_chunks(
    manager_context, qtbot, tmp_path, monkeypatch, request, view, layout
):
    path = tmp_path / "scan.nc"
    scan = _scan().expand_dims(pol=np.arange(4.0), beta=np.arange(2.0))
    scan.to_netcdf(path, engine="h5netcdf")
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    erlab.interactive.options[option] = 0
    with manager_context() as manager:
        chunks = {"contiguous": {}, "shared": {"y": 2}, "split": {"y": 2, "pol": 1}}
        _open_chunked_scan(qtbot, manager, path, chunks=chunks[layout])
        tools = ToolsNamespace(manager)
        source = tools[0] if layout == "contiguous" else tools[0].qsel.mean("y")
        tools.itool(
            source.isel(pol=0) - source.isel(pol=1), manager=True, execute=False
        )
        if view == "export":
            exported = tmp_path / "difference.itool"
            tools[1].tool.to_file(exported)
            tool = ImageTool.from_file(exported)
            qtbot.addWidget(tool)
        else:
            manager.remove_imagetool(0)
        erlab.interactive.options[option] = 1
        updated = (scan * (scan.pol + 2)).rename("scan")
        _replace_scan(path, updated)
        reads = _count_scan_reads(monkeypatch)
        if view == "export":
            assert tool.slicer_area._reload()
            actual = tool.slicer_area.displayed_data
        else:
            assert manager._operations.update(tools[1].uid, reload=True)
            actual = tools[1].data
        expected = updated if layout == "contiguous" else updated.qsel.mean("y")
        _assert_image(actual, expected.isel(pol=0) - expected.isel(pol=1))
        if layout == "contiguous":
            assert sorted(read[0] for read in reads) == [0, 1]
        else:
            assert len(reads) == (6 if layout == "split" else 3)


@pytest.mark.parametrize("shared", [True, False], ids=["duplicate", "independent"])
def test_reload_transposed_scan_reads_each_chunk_once_per_origin(
    manager_context, qtbot, inputs, monkeypatch, request, shared
):
    path = inputs[0]
    with manager_context() as manager:
        tools = _open_chunked_pair(qtbot, manager, path, request, shared=shared)
        tools[1].tool.slicer_area.transpose_main_image()
        tools.itool(tools[0] + tools[1], manager=True, execute=False)
        erlab.interactive.options["io/dask/compute_threshold"] = 1
        updated = _scan(101)
        _replace_scan(path, updated)
        reads = _count_scan_reads(monkeypatch)
        assert manager._operations.update(tools[2].uid, reload=True)
        assert tools[0].data.chunks is tools[1].data.chunks is None
        _assert_image(tools[0].data, updated)
        _assert_image(tools[1].data, updated)
        _assert_image(tools[1].tool.slicer_area.data, updated.T)
        _assert_image(tools[2].data, updated * 2)
        # The five columns load in chunks of two, two and one.
        assert len(reads) == (3 if shared else 6)


@pytest.mark.parametrize("shared", [True, False], ids=["duplicate", "independent"])
def test_reload_and_export_read_each_file_origin_once(
    manager_context, qtbot, inputs, tmp_path, monkeypatch, request, shared
):
    from xarray.backends import api

    path = inputs[0]
    exported = tmp_path / "sum.itool"
    # Count actual file opens below both the saved loader and the notebook call.
    calls = []
    open_dataset = api.open_dataset

    def counted(filename, *args, **kwargs):
        if str(filename) == str(path):
            calls.append(filename)
        return open_dataset(filename, *args, **kwargs)

    with manager_context() as manager:
        tools = _open_chunked_pair(qtbot, manager, path, request, shared=shared)
        tools[1].tool.slicer_area._set_chunks({"x": 3})
        tools.itool(tools[0] + tools[1], manager=True, execute=False)
        erlab.interactive.options["io/dask/compute_threshold"] = 1
        updated = _scan(101)
        _replace_scan(path, updated)
        monkeypatch.setattr(api, "open_dataset", counted)
        assert manager._operations.update(tools[2].uid, reload=True)
        counts = [len(calls)]
        chunks = updated.chunk({"x": 3, "y": 2}).chunks
        assert tools[0].data.chunks is None
        assert tools[1].data.chunks == chunks
        calls.clear()
        code = copy_full_code_for_uid(monkeypatch, manager, tools[2].uid)
        replayed = _exec_generated_code(code, {})["derived"]
        for result in (tools[2].data, replayed):
            _assert_image(result, updated * 2)
            assert result.chunks == chunks
        counts.append(len(calls))
        tools[2].tool.to_file(exported)

    updated = _scan(201)
    _replace_scan(path, updated)
    calls.clear()
    tool = _reload_export(qtbot, exported)
    counts.append(len(calls))
    _assert_image(tool.slicer_area.displayed_data, updated * 2)
    assert tool.slicer_area.displayed_data.chunks == chunks
    assert counts == [1 if shared else 2] * 3


def test_viewer_accepts_the_graph_image_without_preparing_it_again(
    manager_context, monkeypatch, tmp_path
):
    from erlab._provenance._files import _PreparedInputData

    prepare = _PreparedInputData.for_image
    received = []

    def record(frame, *args, **kwargs):
        received.append(frame.data.dtype)
        return prepare(frame, *args, **kwargs)

    monkeypatch.setattr(_PreparedInputData, "for_image", record)
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        for i in range(3):
            frame = _scan(i).astype("int16")
            itool(frame, manager=True, execute=False, replace=0 if i else None)
            _assert_image(tools[0].data, frame.astype(float))
            if i == 1:
                tools.itool(tools[0] > 3, manager=True, execute=False)

        assert manager._operations.update(tools[1].uid)
        manager.get_imagetool(1).slicer_area.transpose_main_image()
        duplicate = manager.duplicate_imagetool(1)
        expected = (frame > 3).astype(float)
        _assert_image(tools[duplicate].data, expected)
        _assert_image(tools[duplicate].tool.slicer_area.data, expected.T)
        _reopen(manager, tmp_path / "accepted.itws")
        _assert_image(tools[1].data, expected)
        _assert_image(tools[1].tool.slicer_area.data, expected.T)
        assert received == [np.dtype("int16")] * 3


@pytest.mark.parametrize("origin", ["native", "selection", "promoted"])
def test_add_published_masks(
    manager_context, qtbot, tmp_path, inputs, monkeypatch, origin
):
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, inputs[:1])
        tools = ToolsNamespace(manager)
        if origin == "native":
            tools.itool(tools[0] > 2, manager=True, execute=False)
            mask = tools[1]
        else:
            uid = manager.add_imagetool_child(
                itool(_scan() > 2, manager=False, execute=False),
                0,
                show=False,
                source_spec=full_data(ArithmeticOperation(symbol=">", scalar=2)),
            )
            mask = tools[0].children[0]
            if origin == "promoted":
                mask = tools[manager.promote_child_imagetool(uid)]
        tools.itool(mask + mask, manager=True, execute=False)
        index = manager.ntools - 1
        expected = (_scan() > 2).astype(float) * 2
        _check_export(manager, monkeypatch, index, expected)
        _reopen(manager, tmp_path / "images.itws")
        _check_export(manager, monkeypatch, index, expected)


def test_select_the_mask_inside_an_expression(manager_context):
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        itool(_scan(), manager=True, execute=False)
        tools.itool((tools[0] > 2) * 5, manager=True, execute=False)
        payload = _copy_step(manager, 1, 0)
        target = _scan(-3)
        expected = (target > 2).astype(float)
        _check_selection(target, None, expected)
        itool(target, manager=True, execute=False)
        _paste(manager, 2, payload)
        _assert_image(tools[2].data, expected)


@pytest.mark.parametrize("origin", ["duplicate", "import", "recovery"])
def test_use_a_restored_mask_twice(
    manager_context, qtbot, tmp_path, inputs, monkeypatch, origin
):
    import shutil

    import h5py

    from erlab.interactive import _persistence_constants
    from tests.interactive.imagetool.manager.workspace._support import (
        _current_workspace_payload_path,
    )

    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, inputs[:1])
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] > 2, manager=True, execute=False)
        path = tmp_path / "masks.itws"
        workspace = manager._workspace_controller
        if origin == "duplicate":
            index = manager.duplicate_imagetool(1)
        elif origin == "import":
            workspace.saving._save_workspace_document(path)
            assert workspace.loading._load_workspace_file(
                path, replace=False, associate=False, mark_dirty=True, select=False
            )
            index = 3
        else:
            workspace.saving._save_workspace_document(path)
            manager._data_replace([_scan(10)], [1])
            workspace.saving._save_workspace_document(path)
            damaged = shutil.copyfile(path, tmp_path / "damaged.itws")
            key = _current_workspace_payload_path(damaged, "1")
            with h5py.File(damaged, "r+") as store:
                del store[key][_persistence_constants.ITOOL_DATA_NAME]
            _open(manager, damaged)
            index = 1

        mask = tools[index]
        total = manager.ntools
        tools.itool(mask + mask, manager=True, execute=False)
        graph = manager._operations.graph
        uid = tools[total].uid

        def check(scan):
            _check_export(manager, monkeypatch, total, (scan > 2).astype(float) * 2)
            revision = graph.current_revision(mask.uid)
            assert [key for _, key in graph.next_inputs(uid)] == [revision, revision]
            assert not graph.is_stale(uid)

        check(_scan())
        revised = tmp_path / "revised.nc"
        _scan(-5).to_netcdf(revised, engine="h5netcdf")
        revised.replace(inputs[0])
        assert manager._operations.update(uid, reload=True)
        check(_scan(-5))
        if origin != "recovery":
            _assert_image(tools[1].data, (_scan() > 2).astype(float))


@pytest.mark.parametrize("index", [3, 4, 5, 6])
def test_released_image_boundary(
    manager_context, released, tmp_path, monkeypatch, index
):
    with manager_context() as manager:
        _open(manager, released)
        mask = (_scan() > 2).astype(float)
        counts = _scan().astype(float)
        expected = {3: mask, 4: mask * 2, 5: counts, 6: counts * 5000}[index]
        _check_export(manager, monkeypatch, index, expected)
        _reopen(manager, tmp_path / "migrated.itws")
        _check_export(manager, monkeypatch, index, expected)


def test_reload_a_released_scan_after_its_dtype_changes(
    manager_context, inputs, released, tmp_path, monkeypatch
):
    with manager_context() as manager:
        _open(manager, released)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 5000, manager=True, execute=False)
        index = manager.ntools - 1
        # The released loader stored a relative name. The first Reload
        # records the actual file version and the new image conversion.
        scan = _scan().astype("int16")
        updated = tmp_path / "updated.nc"
        scan.to_netcdf(updated, engine="h5netcdf")
        updated.replace(inputs[0])
        assert manager._operations.update(tools[index].uid, reload=True)
        expected = scan.astype(float) * 5000
        _check_export(manager, monkeypatch, index, expected)
        _reopen(manager, tmp_path / "reloaded.itws")
        _check_export(manager, monkeypatch, index, expected)


@pytest.mark.parametrize("origin", ["native", "released", "transferred", "authored"])
def test_paste_uses_target(
    manager_context, qtbot, inputs, released, monkeypatch, origin
):
    monkeypatch.setattr(_ui, "confirm_code_trust", lambda *args, **kwargs: True)
    target = _scan(-23)
    expected = target * 2 if origin == "authored" else target - _scan(5)
    if origin == "transferred":
        with manager_context() as sender:
            _open(sender, released)
            payload = _copy_step(sender, 2)
            _check_selection(target, _scan(5), expected)
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        if origin == "released":
            _open(manager, released)
        elif origin in ("native", "authored"):
            open_netcdf_scans(qtbot, manager, inputs)
            if origin == "native":
                tools.itool(tools[0] - tools[1], manager=True, execute=False)
            else:
                item = manager._lineage_controller._script_input_for_node(
                    manager._node_for_target(0), name="intensity"
                )
                spec = script(
                    ScriptCodeOperation(label="Double", code="out = intensity * 2"),
                    active_name="out",
                    start_label="Scale",
                    script_inputs=(item,),
                )
                manager.add_imagetool(
                    itool(_scan() * 2, manager=False, execute=False),
                    show=False,
                    provenance_spec=spec,
                )
        if origin != "transferred":
            payload = _copy_step(manager, 2)
            _check_selection(target, _scan(5), expected)
        index = manager.add_imagetool(
            itool(target, manager=False, execute=False), show=False
        )
        _paste(manager, index, payload)
        _assert_image(tools[index].data, expected)
        if origin == "transferred":
            return
        graph = manager._operations.graph
        uid = tools[index].uid
        manager._data_replace([_scan(10)], [0])
        assert not graph.is_stale(uid)
        if origin != "authored":
            manager._data_replace([_scan(20)], [1])
            assert graph.is_stale(uid)
            assert manager._operations.update(uid)
            _assert_image(tools[index].data, target - _scan(20))


@pytest.mark.parametrize("left", ["left", "data"])
def test_choose_operand_of_authored_program(
    manager_context, inputs, qtbot, monkeypatch, left
):
    monkeypatch.setattr(_ui, "confirm_code_trust", lambda *args, **kwargs: True)
    choices = []

    def choose(_parent, _title, _label, names, *args, **kwargs):
        choices.append(tuple(names))
        return "right", True

    monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", choose)
    with manager_context() as manager:
        monkeypatch.setattr(
            manager._provenance_edit_controller, "_show_unavailable", pytest.fail
        )
        open_netcdf_scans(qtbot, manager, inputs)
        operands = tuple(
            manager._lineage_controller._script_input_for_node(
                manager._node_for_target(i), name=name
            )
            for i, name in enumerate((left, "right"))
        )
        spec = script(
            ScriptCodeOperation(label="Difference", code=f"out = {left} - right"),
            active_name="out",
            start_label="Custom difference",
            script_inputs=operands,
        )
        manager.add_imagetool(
            itool(_scan() - _scan(5), manager=False, execute=False),
            show=False,
            provenance_spec=spec,
        )
        payload = _copy_step(manager, 2)
        assert choices == [(left, "right")]
        scan = _scan(-23)
        _check_selection(scan, _scan(), _scan() - scan)
        target = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        _paste(manager, target, payload)
        _assert_image(ToolsNamespace(manager)[target].data, _scan() - scan)
        assert len(choices) == 1

        # Cancel Copy without replacing the clipboard or pasting anything.
        manager.tree_view.clearSelection()
        select_tools(manager, [2])
        manager._update_info()
        select_calculations(manager, -1)
        previous = QtWidgets.QApplication.clipboard()
        previous.setText("keep")
        monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", lambda *_: ("", False))
        manager._copy_selected_derivation_code()
        assert previous.text() == "keep"


@pytest.mark.parametrize(
    "origin", ["native", "authored-prefix", "authored", "released"]
)
def test_paste_mask_between_calculations(
    manager_context, monkeypatch, released, origin
):
    monkeypatch.setattr(_ui, "confirm_code_trust", lambda *args, **kwargs: True)
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        index = 0
        target = _scan(-7)
        if origin == "released":
            _open(manager, released)
            index = 3
        elif origin == "authored":
            itool(_scan(), manager=True, execute=False)
            item = manager._lineage_controller._script_input_for_node(
                manager._node_for_target(0), name="scan"
            )
            # The first statement defines a local variable in the same program.
            spec = script(
                ScriptCodeOperation(label="Offset", code="offset = scan + 1"),
                ScriptCodeOperation(label="Mask", code="mask = offset > 3"),
                start_label="Mask",
                active_name="mask",
                script_inputs=(item,),
            )
            index = manager.add_imagetool(
                itool(_scan() > 2, manager=False, execute=False),
                show=False,
                provenance_spec=spec,
            )
        elif origin == "authored-prefix":
            spec = script(
                ScriptCodeOperation(label="Square", code="squared = derived ** 2"),
                start_label="Square",
                seed_code="derived = data",
                active_name="squared",
            )
            manager.add_imagetool(
                itool(_scan() ** 2, manager=False, execute=False),
                show=False,
                provenance_spec=spec,
            )
        else:
            itool(_scan(), manager=True, execute=False)
            tools[0].replace(tools[0] ** 2)
        if origin in ("native", "authored-prefix"):
            tools[index].replace(tools[index] > 9)
            mask = target**2 > 9
        else:
            mask = target > 2
        tools[index].replace(-tools[index])
        source = manager._node_for_target(index)
        manager._set_metadata_node(source)
        manager.metadata_derivation_list.selectAll()
        clipboard = QtWidgets.QApplication.clipboard()
        clipboard.clear()
        manager._copy_selected_derivation_code()
        payload = bytes(clipboard.mimeData().data(_PROVENANCE_STEPS_CLIPBOARD_MIME))
        assert payload
        expected = -mask.astype(float)
        _check_selection(target, None, expected)
        dest = manager.add_imagetool(
            itool(target, manager=False, execute=False), show=False
        )
        _paste(manager, dest, payload)
        _assert_image(tools[dest].data, expected)


@pytest.mark.parametrize("transpose_on_open", [True, False])
def test_first_calculation_uses_the_source_axes(manager_context, transpose_on_open):
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        scan = _scan()
        itool(scan, manager=True, execute=False, transpose=transpose_on_open)
        area = tools[0].tool.slicer_area
        if not transpose_on_open:
            area.transpose_main_image()
        _assert_image(area.data, scan.T)
        tools.itool(tools[0] + 1)
        _assert_image(tools[1].data, scan + 1)
        _assert_image(tools[0].data, scan)
        _assert_image(area.data, scan.T)


@pytest.mark.parametrize("option", ["transpose", "state", "filter"])
def test_console_image_options_survive_duplicate_and_reopen(
    manager_context, qtbot, inputs, tmp_path, monkeypatch, option
):
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, inputs[:1])
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2)
        donor = tools[1].tool.slicer_area
        expected = _scan() + 1
        operation = NormalizeOperation(dims=("x",), mode="min")
        if option == "filter":
            donor.apply_filter_operation(operation)
            expected = expected - expected.min("x")
        elif option == "state":
            donor.transpose_main_image()

        calls = []
        evaluate = NormalizeOperation.evaluate

        def count(op, operands):
            calls.append(op)
            return evaluate(op, operands)

        with monkeypatch.context() as patch:
            patch.setattr(NormalizeOperation, "evaluate", count)
            if option == "transpose":
                tools.itool(tools[0] + 1, transpose=True)
            else:
                tools.itool(tools[0] + 1, state=tools[1].tool.slicer_area.state)
        assert calls == ([operation] if option == "filter" else [])

        def check(index):
            area = tools[index].tool.slicer_area
            view = expected if option == "filter" else expected.T
            _assert_image(area.data, view)
            _check_export(manager, monkeypatch, index, expected)

        check(2)
        copy = manager.duplicate_imagetool(2)
        check(copy)
        _reopen(manager, tmp_path / "options.itws")
        check(2)
        check(copy)


def test_console_filter_keeps_the_view_when_updating(manager_context, monkeypatch):
    with manager_context() as manager:
        scan = _scan()
        itool(scan, manager=True, execute=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2)
        donor = tools[1].tool.slicer_area
        donor.transpose_main_image()
        donor.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
        installed = []
        install = type(donor)._apply_filter_result

        def count(area, *args, **kwargs):
            installed.append(area)
            return install(area, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(type(donor), "_apply_filter_result", count)
            tools.itool(tools[0] + 1, state=donor.state)
        area = tools[2].tool.slicer_area
        assert installed == [area]
        _assert_image(area.data, (scan - scan.min("x")).T)

        incoming = _scan(11) ** 2
        manager._data_replace([incoming], [0])
        assert manager._operations.update(tools[2].uid)
        expected = incoming - incoming.min("x")
        _assert_image(tools[2].data, expected)
        _assert_image(area.data, expected.T)


def _duplicate_with_two_views(manager, *, transpose=True, copy_first=False):
    tools = ToolsNamespace(manager)
    tools.itool(tools[0] * 2, manager=True, execute=False)
    copy = manager.duplicate_imagetool(1)
    manager.get_imagetool(1).slicer_area.apply_filter_operation(
        NormalizeOperation(dims=("x",), mode="min")
    )
    if transpose:
        manager.get_imagetool(copy).slicer_area.transpose_main_image()
    if copy_first:
        root = QtCore.QModelIndex()
        assert manager.tree_view._model._apply_moves(None, [(2, 1)], root, root)
    return tools


@pytest.mark.parametrize("mode", ["update", "auto", "watch"])
def test_update_keeps_the_duplicates_own_display(manager_context, qtbot, mode):
    with manager_context() as manager:
        if mode == "watch":
            manager._data_watched_update("scan", "kernel", _scan())
        else:
            itool(_scan(), manager=True, execute=False)
        tools = _duplicate_with_two_views(manager)
        tools.itool(tools[2] - tools[1], manager=True, execute=False)
        graph = manager._operations.graph
        for i in (1, 2, 3):
            graph.set_auto(tools[i].uid, enabled=mode != "update")
        scan = _scan(11) ** 2
        if mode == "watch":
            manager._data_watched_update("scan", "kernel", scan)
        else:
            manager._data_replace([scan], [0])
        uid = tools[3].uid
        if mode == "update":
            assert graph.is_stale(uid)
            assert manager._operations.update(uid)
        else:
            qtbot.wait_until(lambda: not graph.is_stale(uid))
        filtered = (scan - scan.min("x")) * 2
        _assert_image(tools[1].data, filtered)
        _assert_image(tools[2].data, scan * 2)
        _assert_image(tools[2].tool.slicer_area.data, scan.T * 2)
        _assert_image(tools[3].data, scan * 2 - filtered)
        assert not any(graph.is_stale(tools[i].uid) for i in (1, 2, 3))


@pytest.mark.parametrize("copy_first", [False, True])
def test_reload_duplicate_views_after_reopen(
    manager_context, qtbot, inputs, tmp_path, accept_dialog, copy_first
):
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, inputs[:1])
        tools = _duplicate_with_two_views(manager, copy_first=copy_first)
        for reopen, scan in ((False, _scan(11) ** 2), (True, _scan(21) ** 2)):
            if reopen:
                _reopen(manager, tmp_path / "views.itws")
            manager.tree_view.clearSelection()
            select_tools(manager, [1, 2])
            assert manager.tree_view.selected_imagetool_indices == (
                [2, 1] if copy_first else [1, 2]
            )
            revised = tmp_path / "next.nc"
            scan.to_netcdf(revised, engine="h5netcdf")
            revised.replace(inputs[0])
            accept_dialog(manager.reload_action.trigger)
            _assert_image(tools[1].data, (scan - scan.min("x")) * 2)
            _assert_image(tools[2].data, scan * 2)
            _assert_image(tools[2].tool.slicer_area.data, scan.T * 2)


@pytest.mark.parametrize("copy_first", [False, True])
def test_reload_preserves_the_accepted_label_of_a_closed_input(
    manager_context, qtbot, inputs, tmp_path, accept_dialog, copy_first
):
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, inputs[:1])
        reference = _scan(7)
        itool(reference, manager=True, execute=False)
        tools = ToolsNamespace(manager)
        tools.itool(tools[1] - tools[0], manager=True, execute=False)
        manager.duplicate_imagetool(2)
        graph = manager._operations.graph

        def recorded_input(index):
            key = graph.source_revision(tools[index].uid)
            return manager._operations.revisions.recorded_spec(key).script_inputs[0]

        # Only the original accepted the renamed reference before it closed.
        manager.rename_imagetool(1, "reference")
        assert manager._operations.update(tools[2].uid)
        accepted = recorded_input(2)
        assert accepted.label == manager._node_for_target(1).display_text
        assert accepted.revision_id != recorded_input(3).revision_id
        manager.remove_imagetool(1)
        if copy_first:
            root = QtCore.QModelIndex()
            assert manager.tree_view._model._apply_moves(None, [(2, 1)], root, root)
        manager.tree_view.clearSelection()
        select_tools(manager, [2, 3])
        scan = _scan(21)
        revised = tmp_path / "next.nc"
        scan.to_netcdf(revised, engine="h5netcdf")
        revised.replace(inputs[0])
        accept_dialog(manager.reload_action.trigger)
        for index in (2, 3):
            _assert_image(tools[index].data, reference.rename("reference") - scan)
            assert recorded_input(index).revision_id == accepted.revision_id
        current = recorded_input(2)
        assert current.label == accepted.label
        assert current.node_snapshot_token == accepted.node_snapshot_token


@pytest.mark.parametrize("copy_first", [False, True])
def test_open_as_new_keeps_both_independent_duplicates(
    manager_context, qtbot, inputs, tmp_path, accept_dialog, copy_first
):
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, inputs[:1])
        tools = _duplicate_with_two_views(
            manager, transpose=False, copy_first=copy_first
        )
        graph = manager._operations.graph
        before = [graph.entry(tools[i].uid) for i in range(3)]
        manager.tree_view.clearSelection()
        select_tools(manager, [1, 2])
        scan = _scan(11).isel(x=slice(1, None)) ** 2
        revised = tmp_path / "next.nc"
        scan.to_netcdf(revised, engine="h5netcdf")
        revised.replace(inputs[0])
        # Confirm the read, then accept Open as New for the changed coordinates.
        accept_dialog(manager.reload_action.trigger, chained_dialogs=2)
        assert manager.ntools == 5
        assert [graph.entry(tools[i].uid) for i in range(3)] == before
        original, copy = (4, 3) if copy_first else (3, 4)
        _assert_image(tools[original].data, (scan - scan.min("x")) * 2)
        _assert_image(tools[copy].data, scan * 2)


@pytest.mark.parametrize("lifetime", ["open", "closed", "reopened"])
@pytest.mark.parametrize("slices", [3, 6])
def test_reload_shared_calculation_is_atomic(
    manager_context, qtbot, tmp_path, monkeypatch, lifetime, slices
):
    scan = _scan().expand_dims(z=np.arange(6), axis=-1)
    path = tmp_path / "stack.nc"
    scan.to_netcdf(path, engine="h5netcdf")
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, [path])
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        tools.itool(tools[1] + 3, manager=True, execute=False)
        tools.itool(tools[1].isel(z=4), manager=True, execute=False)
        if lifetime != "open":
            manager.remove_imagetool(1)
            manager.remove_imagetool(0)
        if lifetime == "reopened":
            _reopen(manager, tmp_path / "stack.itws")
        indices = list(manager._tool_graph.displayed_indices)[-2:]
        graph = manager._operations.graph
        uids = [tools[i].uid for i in indices]
        before = [graph.current_revision(uid) for uid in uids]
        revised = tmp_path / "next.nc"
        updated = scan.isel(z=slice(0, slices)) + 30
        updated.to_netcdf(revised, engine="h5netcdf")
        revised.replace(path)
        independent = tmp_path / "independent.nc"
        _scan().to_netcdf(independent, engine="h5netcdf")
        open_netcdf_scans(qtbot, manager, [independent])
        separate = list(manager._tool_graph.displayed_indices)[-1]
        _scan(10).to_netcdf(revised, engine="h5netcdf")
        revised.replace(independent)
        reads = []
        read = graph._read_file

        def counted(source, call):
            reads.append(source.path)
            return read(source, call)

        monkeypatch.setattr(graph, "_read_file", counted)
        errors = []
        monkeypatch.setattr(graph, "_update_failed", errors.append)
        monkeypatch.setattr(
            manager._lineage_controller, "_choose_reload_commit", lambda _: "replace"
        )
        manager.tree_view.clearSelection()
        select_tools(manager, [*indices, separate])
        manager.reload_selected()
        _assert_image(tools[separate].data, _scan(10))
        assert sorted(reads) == sorted((str(path), str(independent)))
        after = [graph.current_revision(uid) for uid in uids]
        if slices < 5:
            assert len(errors) == 1
            assert after == before
            updated = scan
        else:
            assert not errors
            assert (
                len({graph.revision(key).producer.operands[0][1] for key in after}) == 1
            )
        _assert_image(tools[indices[0]].data, updated * 2 + 3)
        _assert_image(tools[indices[1]].data, (updated * 2).isel(z=4))


@pytest.mark.parametrize("closed", [False, True])
def test_reload_checks_each_shared_file_once(
    manager_context, qtbot, inputs, monkeypatch, closed
):
    import pathlib

    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, inputs)
        tools = ToolsNamespace(manager)
        for result in (tools[0] - tools[1], tools[0] + tools[1]):
            tools.itool(result, manager=True, execute=False)
        if closed:
            manager.remove_imagetool(1)
            manager.remove_imagetool(0)
        graph = manager._operations.graph
        expected = {tools[index].uid for index in ([2, 3] if closed else range(4))}
        checked = []
        reviewed = []
        is_file = pathlib.Path.is_file

        def check(path, *args, **kwargs):
            if path in inputs:
                checked.append(path)
            return is_file(path, *args, **kwargs)

        def cancel(windows, paths):
            reviewed.append((set(windows), sorted(paths)))
            return False

        monkeypatch.setattr(pathlib.Path, "is_file", check)
        monkeypatch.setattr(graph, "_read_file", lambda *_: pytest.fail("cancelled"))
        ok, _ = graph.request_reloads((tools[2].uid, tools[3].uid), confirm=cancel)
        assert not ok
        assert reviewed == [(expected, sorted(map(str, inputs)))]
        assert sorted(checked) == sorted(inputs)


@pytest.mark.parametrize("origin", ["manager", "window", "disk", "tool", "tool-disk"])
def test_reload_plans_the_accepted_read_once(
    qtbot, manager_context, monkeypatch, inputs, tmp_path, origin
):
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, inputs[:1])
        tools = ToolsNamespace(manager)
        tools.itool(-tools[0], manager=True, execute=False)
        area = manager.get_imagetool(1).slicer_area
        select_tools(manager, [1])
        if origin in ("tool", "tool-disk"):
            area.images[0].open_in_dtool()
            child = manager.get_childtool(
                manager._node_for_target(1)._childtool_indices[0]
            )
        updated = _scan(21)
        path = tmp_path / "updated.nc"
        updated.to_netcdf(path, engine="h5netcdf")
        path.replace(inputs[0])

        graph = manager._operations.graph
        plan = graph._plan
        read = graph._read_file
        calls = []

        def count(*args, **kwargs):
            if kwargs.get("mode") == "reload" and "read" not in calls:
                calls.append("plan")
            return plan(*args, **kwargs)

        def load(*args, **kwargs):
            calls.append("read")
            return read(*args, **kwargs)

        monkeypatch.setattr(graph, "_plan", count)
        monkeypatch.setattr(graph, "_read_file", load)
        monkeypatch.setattr(
            manager._lineage_controller, "confirm_disk_reload", lambda *_: True
        )
        if origin == "manager":
            manager.reload_selected()
        elif origin == "window":
            area.reload()
        elif origin == "disk":
            area._request_disk_reload()
        else:
            if origin == "tool":
                assert child.reload_source_data()
            else:
                child._request_disk_reload()
            _assert_image(child.tool_data, -updated.transpose(*child.tool_data.dims))

        _assert_image(tools[0].data, updated)
        _assert_image(tools[1].data, -updated)
        assert calls == ["plan", "read"]


@pytest.mark.parametrize("selection", ["direct", "mixed", "nested"])
@pytest.mark.parametrize("accept", [False, True])
def test_disk_reload_waits_for_the_edited_calculation_before_confirmation(
    qtbot, manager_context, inputs, monkeypatch, accept, selection
):
    from erlab._provenance._calculation import Calculation
    from tests.interactive.imagetool.manager.provenance.test_dependencies import (
        _ManagedUnaryTool,
    )

    with manager_context() as manager:
        paths = inputs if selection == "mixed" else inputs[:1]
        open_netcdf_scans(qtbot, manager, paths)
        manager.get_imagetool(0).slicer_area.images[0].open_in_dtool()
        source = manager._node_for_target(0)
        editor = source._childtool_indices[0]
        targets = (editor,)
        expected = {editor, source.uid}
        if selection != "direct":
            parent = manager._node_for_target(1 if selection == "mixed" else editor)
            callback = manager.add_childtool(
                _ManagedUnaryTool(parent.current_public_data()),
                script_inputs={"data": parent.uid},
                show=False,
            )
            targets = (editor, callback) if selection == "mixed" else (callback,)
            expected.update((callback, parent.uid))
        graph = manager._operations.graph
        jobs = []
        with monkeypatch.context() as patch:
            patch.setattr(Calculation, "synchronous", False)
            patch.setattr(
                graph, "_schedule_tool", lambda job, run: jobs.append((job, run))
            )
            graph.apply_tool(editor, *graph.tool_steps(editor))
        ((job, run),) = jobs
        reviews = []
        reads = []
        load = graph._read_file

        def read(file, call):
            reads.append(file.path)
            return load(file, call)

        def confirm(windows, files):
            active = graph.pending_request(editor)
            reviews.append((active, set(windows), set(files), reads.copy()))
            # Approval of a previous calculation cannot authorize its replacement.
            return active is not None or accept

        before = graph.current_revision(source.uid)
        monkeypatch.setattr(graph, "_read_file", read)
        graph.request_reloads(targets, confirm=confirm)
        run()
        graph.finish_worker(job)
        qtbot.wait_until(lambda: any(active is None for active, *_ in reviews))
        assert reviews == [(None, expected, set(map(str, paths)), [])]
        assert sorted(reads) == (sorted(map(str, paths)) if accept else [])
        assert (graph.current_revision(source.uid) != before) is accept


def test_reload_discards_a_changed_request_before_reading(
    manager_context, qtbot, inputs, accept_dialog, monkeypatch
):
    with manager_context() as manager:
        open_netcdf_scans(qtbot, manager, inputs)
        tools = ToolsNamespace(manager)
        tools.itool(-tools[0], manager=True, execute=False)
        graph = manager._operations.graph
        key = graph.current_revision(tools[2].uid)
        monkeypatch.setattr(
            graph, "_read_file", lambda *_: pytest.fail("superseded file read")
        )
        errors = []
        monkeypatch.setattr(graph, "_update_failed", errors.append)

        def change(box):
            assert inputs[0].name in box.informativeText()
            assert inputs[1].name not in box.informativeText()
            manager.rename_imagetool(0, "New scan")
            box.defaultButton().click()

        accept_dialog(
            lambda: manager._lineage_controller.reload_selected(disk_targets=(2,)),
            accept_call=change,
        )
        assert graph.current_revision(tools[2].uid) == key
        assert graph.is_stale(tools[2].uid)
        _assert_image(tools[2].data, -_scan())


@pytest.mark.parametrize("mode", ["update", "auto", "watch", "reload"])
@pytest.mark.parametrize("transpose_first", [False, True])
def test_filter_with_new_axes_after_paste(
    manager_context, qtbot, inputs, tmp_path, monkeypatch, mode, transpose_first
):
    scan = _scan()
    incoming = (scan + 5).expand_dims(z=[3.0, 4.0, 5.0], axis=-1)
    with manager_context() as manager:
        errors = []
        monkeypatch.setattr(manager._operations.graph, "_update_failed", errors.append)
        monkeypatch.setattr(
            manager._lineage_controller, "_choose_reload_commit", lambda _: "replace"
        )
        if mode == "watch":
            manager._data_watched_update("scan", "kernel", scan)
        else:
            open_netcdf_scans(qtbot, manager, inputs[:1])
        tools = ToolsNamespace(manager)
        tools.itool(tools[0] * 2, manager=True, execute=False)
        target = manager._node_for_target(1)
        area = target.slicer_area
        if transpose_first:
            area.transpose_main_image()
        area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
        if not transpose_first:
            area.transpose_main_image()
        tools.itool(tools[0] + 2, manager=True, execute=False)
        _paste(manager, 1, _copy_step(manager, 2))
        expected = (scan - scan.min("x")) * 2 + 2
        _assert_image(tools[1].data, expected)
        _assert_image(area.data, expected.T)
        graph = manager._operations.graph
        uid = target.uid
        auto = mode in ("auto", "watch")
        graph.set_auto(uid, enabled=auto)
        if mode == "watch":
            manager._data_watched_update("scan", "kernel", incoming)
        elif mode == "reload":
            revised = tmp_path / "updated.nc"
            incoming.to_netcdf(revised, engine="h5netcdf")
            revised.replace(inputs[0])
        else:
            manager._data_replace([incoming], [0])
        if auto:
            qtbot.wait_until(
                lambda: not graph.is_stale(uid) or graph.auto_error(uid) is not None
            )
            assert graph.auto_error(uid) is None
        else:
            assert manager._operations.update(uid, reload=mode == "reload"), errors
        _assert_image(tools[1].data, (incoming - incoming.min("x")) * 2 + 2)


def test_selected_filter_uses_the_new_image_axes(manager_context):
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        itool(_scan(), manager=True, execute=False)
        area = manager._node_for_target(0).slicer_area
        area.apply_filter_operation(NormalizeOperation(dims=("x",), mode="min"))
        area.transpose_main_image()
        payload = _copy_step(manager, 0)
        incoming = _scan(6).expand_dims(z=[0, 1, 2], axis=1)
        expected = incoming - incoming.min("x")
        _check_selection(incoming, None, expected)
        itool(incoming, manager=True, execute=False)
        _paste(manager, 1, payload)
        _assert_image(tools[1].data, expected)
        selected = _provenance_step_clipboard_payload(
            QtWidgets.QApplication.clipboard().mimeData()
        )
        assert len(selected.spec.selected) == 1


def test_explicit_transpose_requires_the_requested_axes(manager_context, monkeypatch):
    with manager_context() as manager:
        tools = ToolsNamespace(manager)
        scan = _scan()
        itool(scan, manager=True, execute=False)
        tools.itool(tools[0].transpose("y", "x"), manager=True, execute=False)
        graph = manager._operations.graph
        uid = tools[1].uid
        before = graph.current_revision(uid)
        errors = []
        monkeypatch.setattr(manager._operations, "_update_failed", errors.append)
        manager._data_replace([scan.expand_dims(z=[1, 2])], [0])
        assert not manager._operations.update(uid)
        assert len(errors) == 1
        assert graph.current_revision(uid) == before
        assert graph.is_stale(uid)
        _assert_image(tools[1].data, scan.T)
