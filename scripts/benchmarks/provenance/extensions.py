"""Measure replay of a registered routine and the lifetime of its interpreter."""

import json
import os
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np
import psutil
import xarray as xr
from qtpy import QtWidgets

from erlab.interactive.imagetool.manager._extensions import _execution
from scripts.benchmarks.provenance._manager import manager_context
from scripts.benchmarks.provenance._memory import memory_mib

_SCRIPT = """import os
import xarray as xr
from erlab.extensions import routine

@routine(name="Mean")
def average(data: xr.DataArray) -> xr.DataArray:
    return data.mean("x").assign_attrs(pid=os.getpid())
"""


def _wait_for_exit(pid: int, start: float, *, timeout: float) -> float:
    # The original implementation ran in the Manager process.
    if pid == os.getpid():
        return 0.0
    while psutil.pid_exists(pid):
        if time.perf_counter() - start > timeout:
            raise TimeoutError("The routine interpreter did not exit")
        time.sleep(0.01)
    return time.perf_counter() - start


def _measure(manager, script: Path) -> dict:
    extensions = manager._extensions
    execution = extensions.execution
    script.write_text(_SCRIPT)
    catalog, digest = extensions.catalog.store.register_script(script)
    initial = memory_mib({os.getpid()})
    existing = {p.pid for p in psutil.Process().children()}
    start = time.perf_counter()
    execution.validate_script(
        script.name,
        digest,
        expected_record_generation=catalog.extensions[script.name].record_generation,
    )
    validation_ms = (time.perf_counter() - start) * 1000
    extensions.catalog.refresh()
    operation = _execution.ExtensionRoutineOperation(
        script_name=script.name,
        source_hash=digest,
        routine_id="average",
        routine_name="Mean",
        parameters={},
    )
    data = xr.DataArray(
        np.arange(256**2, dtype=float).reshape(256, 256), dims=("x", "y")
    )
    expected = data.mean("x")
    if hasattr(execution, "routine_source"):
        from erlab._provenance import Application

        step = Application.from_inputs(operation, (("data", "scan"),))
        replay = partial(
            step.apply, {"scan": data}, routine_source=execution.routine_source
        )
    else:
        # The main branch used the Manager to run the routine directly.
        replay = partial(execution.run_operation, operation, data)
    times = []
    pids = set()
    for _ in range(26):
        start = time.perf_counter()
        result = replay()
        end = time.perf_counter()
        times.append((end - start) * 1000)
        xr.testing.assert_equal(result, expected)
        pids.add(result.attrs["pid"])

    (pid,) = pids
    assert pid not in existing
    active = memory_mib({os.getpid(), pid})
    idle_seconds = _wait_for_exit(pid, end, timeout=45)
    idle = memory_mib({os.getpid()})
    result = replay()
    xr.testing.assert_equal(result, expected)
    start = time.perf_counter()
    execution.shutdown()
    close_seconds = _wait_for_exit(result.attrs["pid"], start, timeout=10)
    return {
        "isolated": pid != os.getpid(),
        "validation_ms": validation_ms,
        "first_call_ms": times[0],
        "warm_ms": float(np.median(times[1:])),
        "warm_p90_ms": float(np.percentile(times[1:], 90)),
        "memory": "footprint" if sys.platform == "darwin" else "RSS",
        "active_delta_mib": active - initial,
        "idle_delta_mib": idle - initial,
        "closed_delta_mib": memory_mib({os.getpid()}) - initial,
        "idle_seconds": idle_seconds,
        "close_seconds": close_seconds,
    }


if __name__ == "__main__":
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as directory:
        os.environ["ERLAB_EXTENSION_CATALOG"] = directory
        with manager_context() as manager:
            measurements = _measure(manager, Path(directory) / "average.py")
    print(json.dumps(measurements))
