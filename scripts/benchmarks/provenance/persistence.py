"""Exercise a nested Aggregate through repeated Manager save and restore cycles."""

import argparse
import gc
import json
import os
import sys
import tempfile
import weakref
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import xarray as xr
from qtpy import QtCore, QtWidgets

from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.dialogs import AggregateDialog
from erlab.interactive.imagetool.manager._workspace._storage import (
    _compact_workspace_store,
)
from erlab.interactive.imagetool.manager._workspace._store import WorkspaceStore
from scripts.benchmarks.provenance._manager import manager_context
from scripts.benchmarks.provenance._memory import memory_mib


def _aggregate(manager, scan):
    tool = itool(scan, manager=False, execute=False)
    index = manager.add_imagetool(tool, show=False)
    dialog = AggregateDialog(tool.slicer_area)
    for dim, check in dialog.dim_checks.items():
        check.setChecked(dim == "z")
    dialog.reducer_combo.setCurrentIndex(dialog.reducer_combo.findData("mean"))
    dialog.launch_mode_combo.setCurrentIndex(dialog.launch_mode_combo.findData("nest"))
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    dialog.deleteLater()
    parent = manager._node_for_target(index)
    (uid,) = parent._childtool_indices
    manager._child_node(uid)._set_source_auto_update(False)
    return index, uid


def _buffers(manager):
    """Track unique signal arrays, including the owners of NumPy views."""
    arrays = [
        node.slicer_area.displayed_data for node in manager._tool_graph.nodes.values()
    ]
    arrays.extend(manager._provenance_revisions._data.values())
    owners = {}
    for array in arrays:
        data = array.data
        while isinstance(data, np.ndarray) and isinstance(data.base, np.ndarray):
            data = data.base
        owners[id(data)] = weakref.ref(data)
    return list(owners.values())


def _measure(manager, path):
    scan = xr.DataArray(
        np.random.default_rng(36).random((4, 256, 256)),
        coords={"z": np.arange(4.0), "x": np.arange(256.0), "y": np.arange(256.0)},
        name="scan",
    )
    index, uid = _aggregate(manager, scan)
    refs = _buffers(manager)
    wc = manager._workspace_controller
    save = wc.saving._save_workspace_document
    start = perf_counter()
    save(path)
    saved = perf_counter()
    assert wc.loading._load_workspace_file(
        path, replace=True, associate=True, mark_dirty=False, select=False
    )
    opened = perf_counter()
    child = manager._child_node(uid)
    xr.testing.assert_identical(child.current_public_data(), scan.qsel.mean("z"))
    changed = scan + 1
    manager.get_imagetool(index).slicer_area.replace_source_data(changed)
    assert child.source_state == "stale", child.source_state
    start_update = perf_counter()
    assert manager._lineage_controller._refresh_source_chain_to_uid(uid)
    updated = perf_counter()
    xr.testing.assert_identical(child.current_public_data(), changed.qsel.mean("z"))
    refs.extend(_buffers(manager))
    store = WorkspaceStore.active(path)
    assert store is not None
    # Release an unpublished snapshot, then reject one publication before retrying.
    wc.saving._workspace_save_snapshot(path).close()
    sequence = store.current_generation().sequence
    with patch.object(store, "publish", side_effect=OSError("write failed")) as publish:
        try:
            save(path)
        except OSError:
            pass
        else:
            raise AssertionError("Publish unexpectedly succeeded")
    publish.assert_called_once()
    assert store.current_generation().sequence == sequence
    assert manager.is_workspace_modified
    retry = perf_counter()
    save(path)
    finished = perf_counter()
    generation = store.current_generation()
    assert generation.sequence > sequence
    manifest = generation.manifest
    payloads = len(store.manifest_object_ids(manifest))
    manager.remove_all_tools()
    wc._set_workspace_path(None)
    wc._mark_workspace_clean()
    return refs, {
        "save_ms": 1e3 * (saved - start),
        "reopen_ms": 1e3 * (opened - saved),
        "refresh_ms": 1e3 * (updated - start_update),
        "retry_ms": 1e3 * (finished - retry),
        "payloads": payloads,
    }


def _cycle(manager, path):
    refs, result = _measure(manager, path)
    for _ in range(3):
        QtCore.QCoreApplication.sendPostedEvents(
            None, QtCore.QEvent.Type.DeferredDelete.value
        )
        QtCore.QCoreApplication.processEvents()
    gc.collect()
    store = WorkspaceStore(path)
    try:
        _compact_workspace_store(store)
    finally:
        store.close()
    wc = manager._workspace_controller
    jobs = (wc._background_save_worker, wc._workspace_gc_worker)
    process = psutil.Process()
    if sys.platform == "win32":
        handles = process.num_handles()
        peak = process.memory_info().peak_wset
    else:
        import resource

        handles = process.num_fds()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    return {
        **result,
        "bytes": path.stat().st_size,
        "rss": process.memory_info().rss,
        "handles": handles,
        "peak_rss": peak,
        "tracked": len(refs),
        "live": sum(ref() is not None for ref in refs),
        "jobs": sum(job is not None for job in jobs),
        "revisions": len(manager._provenance_revisions._data),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=6)
    parser.add_argument(
        "--footprint",
        action="store_true",
        help="Sample memory after closing each workspace.",
    )
    args = parser.parse_args()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with (
        tempfile.TemporaryDirectory() as temp,
        manager_context() as manager,
    ):
        runs = []
        for i in range(args.cycles + 1):
            row = _cycle(manager, Path(temp) / f"{i}.itws")
            if args.footprint:
                row["closed_mib"] = memory_mib({os.getpid()})
            runs.append(row)

    print(json.dumps({"warmup": runs[0], "cycles": runs[1:]}))
