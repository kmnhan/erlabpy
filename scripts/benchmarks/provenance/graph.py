"""Measure graph registration, dependency queries and the cost of one update."""

from __future__ import annotations

import gc
import json
import statistics
import tracemalloc
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import xarray as xr

from erlab._provenance import Follow, ProvenanceGraph, Recipe
from erlab._provenance._model import ScriptInput
from erlab._provenance._records import script_input_declarations


def index(size):
    """Register independent source and result pairs without reading any arrays."""
    windows = []
    for i in range(size // 2):
        source = f"s{i}"
        inputs = (
            ScriptInput(name="data", node_uid=source, node_snapshot_token=f"v{i}"),
        )
        windows.extend(((source, ()), (f"r{i}", inputs)))

    def build():
        graph = ProvenanceGraph(snapshot_token=lambda uid, role: f"v{uid[1:]}")
        for uid, inputs in windows:
            graph.declare_inputs(uid, script_input_declarations(inputs))
        return graph

    def lookup(graph):
        for _ in range(10_000):
            assert graph.followers("s0") == ("r0",)
            assert graph.depends_on("r0", "s0")
            assert graph.dependency_status("r0") == "current"

    lookup(build())
    builds, queries = [], []
    for _ in range(5):
        gc.collect()
        start = perf_counter_ns()
        graph = build()
        built = perf_counter_ns()
        lookup(graph)
        builds.append((built - start) / 1e6)
        queries.append((perf_counter_ns() - built) / 1e7)
        del graph
    gc.collect()
    tracemalloc.start()
    graph = build()
    kept, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del graph
    return {
        "build_ms": statistics.median(builds),
        "query_us": statistics.median(queries),
        "retained_bytes": kept,
        "peak_bytes": peak,
    }


def refresh(size):
    """Update one diamond beside unopened entries from a workspace document."""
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
        results[size].update(refresh(size))
    print(json.dumps(results))
