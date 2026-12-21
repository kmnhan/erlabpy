"""Compare Manager dependency indexes and count work in a native graph refresh."""

from __future__ import annotations

import gc
import json
import statistics
import tracemalloc
from importlib.util import find_spec
from time import perf_counter_ns
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import xarray as xr

from erlab.interactive.imagetool.manager._dependency import _ManagerDependencyTracker

NATIVE = find_spec("erlab._provenance") is not None


def index(size):
    """Index independent source and result pairs outside the Qt event loop."""
    nodes = {}
    host = SimpleNamespace(nodes=nodes)
    if NATIVE:
        from erlab._provenance import Follow, ProvenanceGraph, Recipe
        from erlab._provenance._model import _SourceViewOperation

        graph = ProvenanceGraph()
        data = xr.DataArray(np.arange(16).reshape(4, 4))
        view = _SourceViewOperation(source_kind="full_data")
    else:
        if TYPE_CHECKING:
            from erlab._provenance._model import ScriptInput
        else:
            from erlab.interactive.imagetool._provenance._model import ScriptInput

    for number in range(size // 2):
        source, result = f"s{number}", f"r{number}"
        spec = None
        if NATIVE:
            graph.adopt_checkpoint(source, f"input{number}", data)
            graph.derive(result, Recipe.bind(view, Follow(source)))
        else:
            spec = SimpleNamespace(
                replay_inputs=(ScriptInput(name="data", node_uid=source),)
            )
        for uid, parent, history in ((source, None, None), (result, source, spec)):
            nodes[uid] = SimpleNamespace(
                is_imagetool=True,
                provenance_spec=history,
                dependency_inputs=() if history is None else history.replay_inputs,
                parent_uid=parent,
                has_source_binding=False,
                provenance_revision=0,
            )

    def build():
        tracker = (
            _ManagerDependencyTracker(host, operation_graph=lambda: graph)
            if NATIVE
            else _ManagerDependencyTracker(host)
        )
        for uid in nodes:
            tracker.note_uid(uid)
        assert tracker.dependent_uids("s0") == ["r0"]
        return tracker

    def lookup(tracker):
        for _ in range(10_000):
            assert tracker.dependent_uids("s0") == ["r0"]
            assert tracker.transitively_depends_on("r0", "s0")
            assert tracker.status_for_uid("r0") == "current"

    lookup(build())
    builds, queries = [], []
    for _ in range(5):
        gc.collect()
        start = perf_counter_ns()
        tracker = build()
        built = perf_counter_ns()
        lookup(tracker)
        builds.append((built - start) / 1e6)
        queries.append((perf_counter_ns() - built) / 1e7)
        del tracker
    gc.collect()
    tracemalloc.start()
    tracker = build()
    kept, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del tracker
    return {
        "build_ms": statistics.median(builds),
        "query_us": statistics.median(queries),
        "retained_bytes": kept,
        "peak_bytes": peak,
    }


def refresh(size):
    """Update one diamond beside unopened entries from a workspace document."""
    from erlab._provenance import Follow, ProvenanceGraph, Recipe
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import ConcatOperation, IselOperation

    def reject_read(key):
        raise AssertionError(f"Unrelated checkpoint opened: {key}")

    saved = ProvenanceGraph()
    data = xr.DataArray(np.arange(24).reshape(6, 4), dims=("x", "y"))
    for n in range(size - 5):
        saved.adopt_checkpoint(f"entry{n}", f"revision{n}", data)
    document = GraphDocument.capture(saved)
    graph = ProvenanceGraph()
    document.restore(
        graph,
        open_entries={uid: uid for uid in document.entries},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=saved.checkpoint_ids,
        checkpoint=reject_read,
    )
    del saved, document
    graph.add_source("scan", data)
    graph.derive(
        "crop", Recipe.bind(IselOperation(kwargs={"x": slice(1, 5)}), Follow("scan"))
    )
    for name, start in (("even", 0), ("odd", 1)):
        graph.derive(
            name,
            Recipe.bind(
                IselOperation(kwargs={"x": slice(start, None, 2)}), Follow("crop")
            ),
        )
    graph.derive(
        "result",
        Recipe.bind(
            ConcatOperation(input_count=2, dim="x"),
            Follow("even"),
            other_0=Follow("odd"),
        ),
    )
    times = []
    for cycle in range(17):
        updated = data + cycle
        graph.adopt_checkpoint("scan", f"scan{cycle}", updated)
        assert graph.is_stale("result")
        if cycle == 0:
            with (
                patch.object(graph, "_plan_input", wraps=graph._plan_input) as visits,
                patch.object(
                    graph, "_stage_revision", wraps=graph._stage_revision
                ) as calculations,
            ):
                result = graph.refresh("result")
            assert calculations.call_count == 4
            assert visits.call_count == 5
        else:
            start = perf_counter_ns()
            result = graph.refresh("result")
            times.append((perf_counter_ns() - start) / 1e6)
        xr.testing.assert_identical(graph.data(result), updated.isel(x=[1, 3, 2, 4]))
    return {
        "refresh_ms": statistics.median(times),
        "visits": visits.call_count,
        "evaluations": calculations.call_count,
    }


if __name__ == "__main__":
    results = {}
    for size in (1_000, 10_000):
        results[size] = index(size)
        if NATIVE:
            results[size].update(refresh(size))
    print(json.dumps(results))
