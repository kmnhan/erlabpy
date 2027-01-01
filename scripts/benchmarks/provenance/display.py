"""Measure Save As, Open and one-window visibility saves with signed inputs.

Run in a new process for each combination of recorded/live and 1/6/24
operands. The default 64 results give 64, 384 and 1,536 input references.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import xarray as xr
from qtpy import QtCore, QtWidgets

from erlab._provenance._model import ScriptInput, script
from erlab._provenance._operations import ScriptCodeOperation
from erlab._provenance._trust import provenance_code_trust_entries
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager._workspace import _format
from scripts.benchmarks.provenance._manager import manager_context


def _events():
    for _ in range(3):
        QtWidgets.QApplication.sendPostedEvents(
            None, QtCore.QEvent.Type.DeferredDelete.value
        )
        QtWidgets.QApplication.processEvents()


def _prepare(manager, kind, width, rows):
    rng = np.random.default_rng(80)
    controller = manager._workspace_controller

    def scan():
        values = rng.random((32, 32), dtype=np.float32)
        return xr.DataArray(values, dims=("x", "eV"), name="scan")

    def add(data, spec=None):
        window = itool(data, manager=False, execute=False)
        return manager.add_imagetool(window, show=False, provenance_spec=spec)

    names = tuple(f"input_{i}" for i in range(width))
    code = "average = (" + " + ".join(names) + f") / {width}"
    owners = ()
    if kind == "live":
        sources = [scan() for _ in names]
        nodes = [manager._node_for_target(add(data)) for data in sources]
        inputs = tuple(
            manager._lineage_controller._script_input_for_node(node, name=name)
            for node, name in zip(nodes, names, strict=True)
        )
        owners = tuple(node.uid for node in nodes)

    def average(sources, inputs):
        spec = script(
            ScriptCodeOperation(label="Average", code=code),
            active_name="average",
            start_label="Run code",
            script_inputs=inputs,
        )
        result = sum(sources) / width
        with controller.local_provenance_change(
            edited_entries=lambda: controller._locate_imagetool_code_trust_entries(
                provenance_code_trust_entries(
                    spec, location_prefix="runtime", include_inputs=False
                ),
                node_getter=lambda: manager._node_for_target(created),
            ),
            source_owners=lambda: {manager._node_for_target(created).uid: owners},
        ):
            created = add(result, spec)
        return created, result

    for i in range(rows):
        if kind == "recorded":
            sources = [scan() for _ in names]
            inputs = tuple(
                ScriptInput(
                    name=name,
                    revision_id=manager._provenance_revisions.add(data),
                    follow_source=False,
                )
                for name, data in zip(names, sources, strict=True)
            )
        created, result = average(sources, inputs)
        if i == 0:
            first, expected = created, result
    _events()
    return first, expected


def _settle(controller):
    deadline = time.monotonic() + 60
    while (
        controller._workspace_gc_worker is not None
        or controller._workspace_gc_requested
    ):
        assert time.monotonic() < deadline
        QtWidgets.QApplication.processEvents()
        time.sleep(0.001)
    _events()


def _save(controller, action):
    loop = QtCore.QEventLoop()
    done = []

    def completed(ok):
        done.append((ok, perf_counter_ns()))
        loop.quit()

    start = perf_counter_ns()
    requested = action(native=False, on_finished=completed)
    sent = perf_counter_ns()
    if requested and not done:
        loop.exec()
    (completion,) = done
    assert completion[0]
    _settle(controller)
    return (completion[1] - start) / 1e6, (sent - start) / 1e6


def _measure(manager, path, kind, width, rows, saves):
    controller = manager._workspace_controller
    controller._workspace_save_dialog = lambda **_kwargs: str(path)
    index, expected = _prepare(manager, kind, width, rows)
    full, _ = _save(controller, controller.save_as)
    size = path.stat().st_size
    opens = []
    for _ in range(2):
        start = perf_counter_ns()
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        opens.append((perf_counter_ns() - start) / 1e6)
        _settle(controller)
    trust = str(manager._workspace_state.code_trust.reason)
    assert trust == "signature"
    node = manager._node_for_target(index)
    display_save = controller.saving._display_save
    fast = []

    def measured(*args, **kwargs):
        snapshot = display_save(*args, **kwargs)
        fast.append(snapshot is not None)
        return snapshot

    controller.saving._display_save = measured
    timings = []
    for _ in range(saves):
        visible = node.window is None or not node.window.isVisible()
        if visible:
            node.show()
        else:
            node.hide()
        _events()
        deadline = time.monotonic() + 1
        while not manager.is_workspace_modified:
            assert time.monotonic() < deadline
            _events()
            time.sleep(0.001)
        assert node.window.isVisible() == visible
        timings.append(_save(controller, controller.save))

    manifest = controller._workspace_store.current_generation().manifest
    windows, _ = _format._split_workspace_display(dict(manifest))
    assert json.loads(windows[node.uid])["visible"] == visible
    assert len(windows) == rows + (width if kind == "live" else 0)
    assert len(fast) == saves
    assert all(fast[4:])
    xr.testing.assert_identical(node.current_source_data(), expected)
    elapsed, gui = zip(*timings, strict=True)
    return {
        "kind": kind,
        "width": width,
        "rows": rows,
        "trust": trust,
        "size": size,
        "growth": path.stat().st_size - size,
        "full": full,
        "opens": opens,
        "visibility": elapsed,
        "gui": gui,
        "fast": fast,
        "median_ms": median(elapsed[4:]),
        "p95_ms": np.percentile(elapsed[4:], 95),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("recorded", "live"))
    parser.add_argument("width", type=int, choices=(1, 6, 24))
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--saves", type=int, default=32)
    args = parser.parse_args()
    if args.windows < 1 or args.saves < 5:
        parser.error("Use at least one window and five saves.")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    QtWidgets.QApplication.setQuitOnLastWindowClosed(False)
    with tempfile.TemporaryDirectory() as temp, manager_context() as manager:
        result = _measure(
            manager,
            Path(temp) / "test.itws",
            args.kind,
            args.width,
            args.windows,
            args.saves,
        )
    print(json.dumps(result))
