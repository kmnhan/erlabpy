"""Grow both inputs of a Manager interpolation while moving an ImageTool cursor."""

import json
from importlib.util import find_spec
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
from qtpy import QtCore, QtWidgets

from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.dialogs import InterpolationDialog
from scripts.benchmarks.provenance._manager import manager_context

NATIVE = find_spec("erlab._provenance") is not None
if TYPE_CHECKING or NATIVE:
    from erlab._provenance._operations import NormalizeOperation
else:
    from erlab.interactive.imagetool._provenance._operations import NormalizeOperation


def _frame(i, filtered):
    x = np.arange(48.0 + i)
    y = np.arange(32.0)
    scan = xr.DataArray(
        (x[:, None] + 1) * (y + i), coords={"x": x, "y": y}, name="scan"
    )
    grid = xr.DataArray(
        np.zeros((32 + i, 16)),
        coords={"x": x[: 32 + i] + 0.5, "y": y[::2] + 0.5},
        name="grid",
    )
    displayed = scan - scan.min("x") if filtered else scan
    return scan, grid, displayed.interp_like(grid)


def _open_interpolation(manager, scan, grid, normalize):
    for data in (scan, grid):
        manager.add_imagetool(itool(data, manager=False, execute=False), show=True)
    source, target = manager._tool_graph.root_wrappers.values()
    if normalize is not None:
        source.slicer_area.apply_filter_operation(normalize)
    dialog = InterpolationDialog(source.slicer_area)
    dialog.target_tabs.setCurrentIndex(1)
    dialog.target_tool_selector.set_current_uid(target.uid)
    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData("detach")
    )
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    dialog.deleteLater()
    # processEvents alone would keep the closed selector listening to new frames.
    QtCore.QCoreApplication.sendPostedEvents(
        dialog, QtCore.QEvent.Type.DeferredDelete.value
    )
    return source.slicer_area, target.slicer_area, manager._node_for_target(2)


def _times_ms(seconds):
    median, tail, worst = np.percentile(seconds, [50, 95, 100]) * 1000
    return {"median": median, "p95": tail, "max": worst}


def _run(manager, filtered, mode):
    # Start one row before warm-up. The last measured target is 56 x 16.
    scan, grid, initial = _frame(-1, filtered)
    frames = [_frame(i, filtered) for i in range(25)]
    normalize = NormalizeOperation(dims=("x",), mode="min") if filtered else None
    source, target, result = _open_interpolation(manager, scan, grid, normalize)
    lineage = manager._lineage_controller
    lineage._prompt_incompatible_reload_commit = lambda details: "replace"
    if NATIVE:
        result._set_source_auto_update(mode == "auto")
        graph = manager._operations.graph

    def refresh():
        if NATIVE:
            updated = manager._operations.update(result.uid)
        else:
            updated = lineage._reload_target_with_continuations(result.index, ())
        assert updated

    def replace(scan, grid):
        source.replace_source_data(scan)
        if filtered:
            source.apply_filter_operation(normalize)
        target.replace_source_data(grid)

    moves = []
    publications = []

    def move():
        source.set_index(0, (len(moves) % 11) + 2)
        moves.append(perf_counter())

    def published(*_):
        publications.append(perf_counter())

    result.slicer_area.sigSourceDataReplaced.connect(published)
    timer = QtCore.QTimer(source)
    timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
    timer.timeout.connect(move)
    latencies = []
    peak_pending = 0
    publish_times = []
    for i, (scan, grid, expected) in enumerate(frames):
        if i == 1:
            publications.clear()
            move()
            timer.start(5)
        start = perf_counter()
        replace(scan, grid)
        if NATIVE:
            peak_pending = max(peak_pending, len(graph._auto_pending))
        if mode == "per_pair":
            refresh()
        # Dispatch queued Auto, then the resulting view updates.
        QtWidgets.QApplication.processEvents()
        QtWidgets.QApplication.processEvents()
        elapsed = perf_counter() - start
        if i:
            latencies.append(elapsed)
            if mode != "manual":
                assert len(publications) == i
                publish_times.append(publications[-1] - start)
        xr.testing.assert_allclose(
            result.current_source_data(), initial if mode == "manual" else expected
        )
    timer.stop()
    move()
    if mode == "manual":
        assert not publications
        refresh()
    assert len(publications) == (1 if mode == "manual" else len(latencies))
    xr.testing.assert_allclose(result.current_source_data(), frames[-1][2])
    if NATIVE:
        assert peak_pending == int(mode == "auto")
        assert not graph._auto_pending

    measurements = {
        "pairs_per_s": len(latencies) / sum(latencies),
        "pair_ms": _times_ms(latencies),
        "cursor_gap_ms": _times_ms(np.diff(moves)),
        "publish_ms": _times_ms(publish_times) if publish_times else None,
        "peak_pending": peak_pending if NATIVE else None,
        "publications": len(publications),
    }
    if mode == "auto":
        # Three more input pairs before the next event turn must queue only
        # the result ID and publish only the final pair. Exclude this from timing.
        publications.clear()
        for i in range(len(frames), len(frames) + 3):
            scan, grid, expected = _frame(i, filtered)
            replace(scan, grid)
            assert graph._auto_pending == {result.uid: None}
        QtWidgets.QApplication.processEvents()
        assert len(publications) == 1
        measurements["burst_publications"] = len(publications)
        assert not graph._auto_pending
        xr.testing.assert_allclose(result.current_source_data(), expected)
    return measurements


if __name__ == "__main__":
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rows = {}
    modes = ["manual", "per_pair"]
    if NATIVE:
        modes.append("auto")
    for filtered in (False, True):
        for mode in modes:
            with manager_context() as manager:
                rows[mode + ("_filtered" if filtered else "")] = _run(
                    manager, filtered, mode
                )
            app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete.value)
            app.processEvents()
    print(json.dumps(rows))
