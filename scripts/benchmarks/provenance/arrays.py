"""Count native file reads at capture, during inspection and for a single plane."""

import gc
import json
import tempfile
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import dask
import h5netcdf
import numpy as np
import psutil
import pyqtgraph as pg
import xarray as xr
from xarray.backends.h5netcdf_ import H5NetCDFArrayWrapper

from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevisionStore

NATIVE = find_spec("erlab._provenance") is not None


class ReadLimitExceeded(Exception):
    """Prevent a full materialization of the sparse 32 GiB test volume."""


def _create(path, depth):
    # Only the plane used for verification needs storage.
    x = np.arange(2048, dtype=np.float32)
    with h5netcdf.File(path, "w") as f:
        f.dimensions = {"z": depth, "y": x.size, "x": x.size}
        data = f.create_variable(
            "scan", ("z", "y", "x"), dtype="f4", chunks=(1, 1024, 1024)
        )
        data.attrs["coordinates"] = "angle"
        data[1] = np.broadcast_to(x, (x.size, x.size))
        f.create_variable("angle", ("x",), dtype="f4", chunks=(2048,))[:] = x
    return x


def _open(path):
    options = {"chunks": {}, "engine": "h5netcdf"}
    if NATIVE:
        from erlab._provenance._checkpoint import FileVersion, _read_versioned_file

        version = FileVersion.capture(path)
        return _read_versioned_file(xr.open_dataarray, path, options, version), {
            "backing": version
        }
    return xr.open_dataarray(path, **options), {}


def _measure(path, depth):
    x = _create(path, depth)
    store = _ProvenanceRevisionStore()
    read = H5NetCDFArrayWrapper._getitem
    counts = Counter()

    def observe(variable, key):
        # Do not let an eager checkpoint allocate the whole test volume.
        if (
            variable.variable_name == "scan"
            and depth > 4
            and (counts["scan"] >= 4 or key[0] not in (1, slice(1, 2, 1)))
        ):
            raise ReadLimitExceeded(key)
        counts[variable.variable_name] += 1
        return read(variable, key)

    gc.collect()
    process = psutil.Process()
    before = process.memory_info().rss
    with patch.object(H5NetCDFArrayWrapper, "_getitem", observe):
        start = perf_counter()
        source, options = _open(path)
        with source:
            revision = store.add(source, **options)
            captured = perf_counter()
            capture_reads = counts["scan"]
            captured_rss = process.memory_info().rss - before
            assert store.get(revision).checkpoint is not None
            data = store._captured_data(revision)
            assert data.shape == (depth, 2048, 2048)
            assert capture_reads == (0 if NATIVE else 4 * depth)
            assert isinstance(data.data, np.ndarray) != NATIVE
            assert counts["scan"] == capture_reads
            np.testing.assert_array_equal(data.angle.values, x)
            assert counts["scan"] == capture_reads
            plane_start = perf_counter()
            plane = data.isel(z=1).values
            loaded = perf_counter()
            np.testing.assert_array_equal(plane, np.broadcast_to(x, (2048, 2048)))
            assert counts["scan"] - capture_reads == (4 if NATIVE else 0)
    item = pg.ImageItem(axisOrder="row-major")
    start_render = perf_counter()
    item.setImage(plane, autoLevels=False, levels=(0, 2047))
    item.render()
    assert item.qimage.width() == 2048
    return {
        "capture_ms": (captured - start) * 1000,
        "capture_rss_mib": captured_rss / 2**20,
        "capture_signal_reads": capture_reads,
        "eager_signal_bytes": data.nbytes if isinstance(data.data, np.ndarray) else 0,
        "angle_reads": counts["angle"],
        "plane_signal_reads": counts["scan"] - capture_reads,
        "plane_ms": (loaded - plane_start) * 1000,
        "render_ms": (perf_counter() - start_render) * 1000,
    }


if __name__ == "__main__":
    app = pg.mkQApp()
    with (
        tempfile.TemporaryDirectory() as directory,
        dask.config.set(scheduler="synchronous"),
    ):
        folder = Path(directory)
        _measure(folder / "warm.nc", 2)
        small = _measure(folder / "small.nc", 4)
        try:
            large = _measure(folder / "large.nc", 2048)
        except ReadLimitExceeded:
            if NATIVE:
                raise
            large = "stopped at an unrelated signal read"
    print(json.dumps({"64MiB": small, "32GiB": large}))
