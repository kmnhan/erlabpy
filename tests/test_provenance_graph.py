from __future__ import annotations

import subprocess
import sys
import textwrap
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from erlab._provenance import (
    Application,
    CapturedCalculation,
    DataRevision,
    Follow,
    ProvenanceGraph,
    Recipe,
)
from erlab._provenance._calculation import Calculation, CalculationResult
from erlab._provenance._calls import Call, CallOperation
from erlab._provenance._graph import CheckpointLink, Installation
from erlab._provenance._model import ToolProvenanceOperation
from erlab._provenance._operations import GoldFitOperation
from erlab._provenance._recorded_code import _emit_recorded_lineage
from erlab._provenance._records import DeclaredInput, ToolInput
from erlab._provenance._revisions import _ProvenanceRevisionStore


def _checkpoints(inputs):
    store = _ProvenanceRevisionStore()
    store.checkpoint_inputs = inputs
    return store


class Scale(ToolProvenanceOperation):
    factor: int

    def __init__(self, factor: int):
        super().__init__(factor=factor)

    def apply(self, data):
        return self.factor * data


class Add:
    def frame_action(self):
        return None

    def input_slots(self):
        return ("other",)

    def apply_with_inputs(self, data, inputs, *, authorization=None):
        return data + inputs["other"]


def _restore_frame(graph, uid, key, data, source=None, revision=None):
    from erlab._provenance._model import ScriptInput, script

    store = graph.checkpoints
    spec = None
    if source is not None:
        spec = script(
            start_label="Recorded input",
            active_name="data",
            root_input=ScriptInput(name="data", node_uid=source, revision_id=revision),
        )
    if key not in store:
        store.add(data, spec, revision_id=key)
    return graph.prepare_restore(uid, store.bind(key, spec))


def _replace_source(graph, uid, key, data):
    from erlab._provenance._graph import CapturedCheckpoint

    graph.replace_frames(
        [CapturedCheckpoint(uid, key, data)], mode="independent", on_commit=lambda: None
    )


@pytest.fixture
def graph() -> ProvenanceGraph:
    return ProvenanceGraph()


def test_migration_uses_declared_selection_without_window_history():
    from erlab._provenance._migration import LegacyGraph
    from erlab._provenance._model import full_data
    from erlab._provenance._operations import IselOperation, NormalizeOperation

    scan = xr.DataArray(np.arange(6.0).reshape(3, 2) + 1, dims=("x", "y"))
    saved = {"frame": scan, "cut": scan.isel(x=slice(1, 3))}
    store = _ProvenanceRevisionStore()
    for key, data in saved.items():
        store.add(data, revision_id=key)
    graph = ProvenanceGraph(checkpoints=store, snapshot_token=lambda uid, role: uid)
    selected = DeclaredInput(Follow("scan", "source"), "frame", "scan")
    selection = full_data(IselOperation(kwargs={"x": slice(1, 3)}))
    graph.declare_inputs("child", (selected.with_selection(selection),), auto=True)
    migration = LegacyGraph(graph)
    images = {"child": "cut", "scan": "frame"}
    document = migration.recover(images, capture=pytest.fail)
    assert document is not None
    restored = ProvenanceGraph()
    document.restore(
        restored,
        open_entries={uid: uid for uid in images},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=frozenset(saved),
        checkpoint=saved.__getitem__,
    )
    assert restored.auto_enabled("child")
    assert list(restored.update_inputs("child")) == [("data", Follow("scan", "source"))]
    restored.set_display_operation("scan", NormalizeOperation(dims=("x",), mode="min"))
    assert not restored.is_stale("child")
    xr.testing.assert_identical(restored.data(restored.refresh("child")), saved["cut"])


def test_publication_cannot_pair_an_expression_with_unrelated_values(graph):
    graph.add_source("scan", xr.DataArray([1.0, 2.0], dims="x", name="scan"))
    result = CapturedCalculation(Scale(2), (graph.capture("scan"),))
    other = xr.DataArray([10.0, 20.0], dims="x")
    with pytest.raises(TypeError):
        graph.publish_calculation("result", result, other)
    assert "result" not in graph

    copy = result.data
    copy.data = other.data
    copy.attrs["modified"] = True
    key = graph.publish_calculation("result", result)
    expected = xr.DataArray([2.0, 4.0], dims="x", name="scan")
    xr.testing.assert_identical(graph.data(key), expected)
    xr.testing.assert_identical(graph.data(graph.refresh("result")), expected)


def test_substituted_display_data_cannot_become_a_graph_result(graph):
    class WithOffset(CapturedCalculation):
        @property
        def data(self):
            return super().data + 1000

    original = graph.add_source("scan", xr.DataArray(5))
    altered = WithOffset(Scale(1), (graph.capture("scan"),))
    with pytest.raises(TypeError):
        graph.publish_calculation("scan", altered, replace_existing=True)
    with pytest.raises(TypeError):
        CapturedCalculation(Scale(2), (altered,))
    assert graph.current_revision("scan") == original
    assert graph.data(original).item() == 5


def test_shared_expression_releases_intermediate_values(graph):
    import weakref

    graph.add_source("scan", xr.DataArray(3))
    doubled = CapturedCalculation(Scale(2), (graph.capture("scan"),))
    value = weakref.ref(doubled)
    result = CapturedCalculation(Add(), (doubled, doubled))
    del doubled
    assert value() is None
    key = graph.publish_calculation("result", result)
    assert graph.data(key).item() == 12


def test_publish_reuses_evaluated_steps_and_refreshes_delayed_reads(graph, monkeypatch):
    from erlab._provenance._operations import ArithmeticOperation

    calls = []
    apply = Application.apply

    def record(application, values, **kwargs):
        output = apply(application, values, **kwargs)
        calls.append(output)
        return output

    monkeypatch.setattr(Application, "apply", record)
    source = graph.add_source("scan", xr.DataArray(2))
    with xr.set_options(keep_attrs=True):
        doubled = CapturedCalculation(
            ArithmeticOperation(symbol="*", scalar=2), (graph.capture("scan"),)
        )
        total = CapturedCalculation(ArithmeticOperation(symbol="+"), (doubled, doubled))
    graph.adopt_checkpoint(
        "scan", "changed", xr.DataArray(3, attrs={"units": "counts"})
    )
    assert [array.item() for array in calls] == [4, 8]
    calls.clear()
    key = graph.publish_calculation("result", total)
    assert graph.is_stale("result")
    assert graph.followed_entries("result") == {"scan"}
    assert graph.data(key).item() == 8
    used = graph.revision(key).producer.revisions_by_slot()
    assert used["data"] == used["other"]
    assert graph.is_virtual(used["data"])
    assert graph.revision(used["data"]).producer.revisions_by_slot() == {"data": source}
    assert not calls
    with xr.set_options(keep_attrs=False):
        refreshed = graph.refresh("result")
    assert graph.data(refreshed).item() == 12
    assert [array.item() for array in calls] == [6, 12]
    assert not calls[0].attrs
    assert not graph.is_stale("result")


def test_publish_preserves_two_revisions_and_closed_inputs_across_restore(graph):
    from erlab._provenance import Pin
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import ConcatOperation, FillNaOperation

    raw = xr.DataArray([1.0, np.nan], dims="x")
    first = graph.add_source("scan", raw)
    old = graph.capture("scan")
    graph.adopt_checkpoint("scan", "changed", raw + 10)
    current = graph.capture("scan")
    reference = graph.add_source("reference", raw + 20)
    filled = CapturedCalculation(
        FillNaOperation(value=3), (graph.capture("reference"),)
    )
    graph.remove_entry("reference")
    assert reference not in graph.checkpoint_ids
    assert first not in GraphDocument.capture(graph).revisions
    stack = CapturedCalculation(
        ConcatOperation(dim="scan", input_count=4), (current, old, filled, current)
    )
    data = xr.concat([raw + 10, raw, (raw + 20).fillna(3), raw + 10], dim="scan")
    graph.publish_calculation("stack", stack)
    xr.testing.assert_identical(graph.data(graph.current_revision("stack")), data)
    assert not graph.is_stale("stack")
    assert graph.followed_entries("stack") == {"scan"}
    assert {first, reference} <= graph.checkpoint_ids
    bindings = [binding for _, binding in graph.entry("stack").recipe.inputs]
    assert bindings[0] == bindings[3] == Follow("scan")
    assert bindings[1] == Pin(first)

    restored = ProvenanceGraph()
    document = GraphDocument.capture(graph)
    GraphDocument.model_validate_json(document.model_dump_json()).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    restored.adopt_checkpoint("scan", "new", raw + 30)
    assert restored.is_stale("stack")
    expected = xr.concat([raw + 30, raw, (raw + 20).fillna(3), raw + 30], dim="scan")
    xr.testing.assert_identical(restored.data(restored.refresh("stack")), expected)


def test_only_latest_of_two_delayed_reads_follows_on_refresh(graph):
    from erlab._provenance import Pin

    first = graph.add_source("scan", xr.DataArray(1))
    old = graph.capture("scan")
    graph.adopt_checkpoint("scan", "second", xr.DataArray(2))
    total = CapturedCalculation(Add(), (graph.capture("scan"), old))
    graph.adopt_checkpoint("scan", "third", xr.DataArray(4))
    graph.publish_calculation("total", total)
    assert graph.is_stale("total")
    assert graph.entry("total").recipe.inputs == (
        ("data", Follow("scan")),
        ("other", Pin(first)),
    )
    assert graph.data(graph.refresh("total")).item() == 5


@pytest.mark.parametrize("changed", [False, True])
def test_imported_program_retains_snapshot_only_version(changed):
    from erlab._provenance import EarlierStep
    from erlab._provenance._graph import CheckpointInputs

    def inputs(key, _graph_revisions):
        if key == "copy":
            source = CheckpointLink("data", Follow("scan"), None, "original")
            return CheckpointInputs(links=(source,))
        return CheckpointInputs()

    token = "new" if changed else "original"
    graph = ProvenanceGraph(
        checkpoints=_checkpoints(inputs), snapshot_token=lambda uid, role: token
    )
    graph.add_source("scan", xr.DataArray(2 if changed else 1))
    graph.adopt_checkpoint("result", "copy", xr.DataArray(1))
    assert graph.is_stale("result") == changed
    assert graph.changed_inputs("result") == ({Follow("scan")} if changed else set())
    graph.declare_inputs("downstream", (EarlierStep("copy"),))
    assert graph.is_stale("downstream") == changed


def test_first_read_rejects_a_program_that_drops_a_declared_input():
    from erlab._provenance._graph import CheckpointInputs

    def inputs(key, _graph_revisions):
        if key == "previous":
            return CheckpointInputs(
                (scan,), (CheckpointLink("data", Follow("scan"), scan),)
            )
        return CheckpointInputs()

    graph = ProvenanceGraph(checkpoints=_checkpoints(inputs))
    scan = graph.add_source("scan", xr.DataArray(1))
    graph.add_source("offset", xr.DataArray(2))
    graph.declare_inputs(
        "result", (DeclaredInput(Follow("scan")), DeclaredInput(Follow("offset")))
    )
    with pytest.raises(ValueError, match="disconnect"):
        graph.adopt_checkpoint("result", "previous", xr.DataArray(3))
    assert "result" not in graph
    assert graph.live_sources("result") == ("scan", "offset")
    assert graph.followers("offset") == ("result",)


def test_replace_rejects_unrecorded_live_inputs(graph):
    graph.add_source("scan", xr.DataArray(3))
    graph.declare_inputs("result", (DeclaredInput(Follow("scan")),))
    graph.adopt_checkpoint("result", "previous", xr.DataArray(3))
    before = graph.revision_ids
    with pytest.raises(ValueError, match="disconnect"):
        graph.replace("result", Recipe.bind(Scale(2), Follow("result")))
    assert graph.revision_ids == before
    assert graph.current_revision("result") == "previous"
    assert graph.data("previous").item() == 3


@pytest.mark.parametrize(
    ("target", "key"), [("a", "next-b"), ("b", "next-a"), ("b", "existing")]
)
def test_frame_batch_rejects_duplicate_windows_and_revisions(graph, target, key):
    from erlab._provenance._graph import CapturedCheckpoint

    initial = graph.add_source("a", xr.DataArray(1))
    graph.adopt_checkpoint("b", "existing", xr.DataArray(2))
    frames = [
        CapturedCheckpoint("a", "next-a", xr.DataArray(3)),
        CapturedCheckpoint(target, key, xr.DataArray(4)),
    ]
    before = graph.revision_ids
    with pytest.raises(ValueError, match=r"one array per window|new ImageTool frame"):
        graph.replace_frames(frames, on_commit=lambda: pytest.fail("Invalid batch"))
    assert graph.revision_ids == before
    assert graph.current_revision("a") == initial
    assert graph.current_revision("b") == "existing"


@pytest.mark.parametrize("variable", ["scan", "np"])
def test_watched_frame_uses_the_accepted_filter(graph, variable):
    from erlab._provenance._graph import CapturedCheckpoint
    from erlab._provenance._records import WatchedInput

    graph.add_source("scan", xr.DataArray(1.0))
    graph.set_display_operation("scan", Scale(2))
    frame = xr.DataArray(3.0)
    graph.replace_frames(
        [CapturedCheckpoint("scan", "incoming", frame)],
        watch=WatchedInput("scan", variable, "kernel", None),
        on_commit=lambda: None,
    )

    assert graph.data(graph.source_revision("scan")).item() == 3
    assert graph.data(graph.current_revision("scan")).item() == 6
    assert (graph.watched_input("incoming") is not None) == (variable == "scan")


def test_new_scan_supersedes_entire_frame_batch_during_filtering(graph):
    from erlab._provenance._graph import CapturedCheckpoint

    class ReceiveScan(Scale):
        def apply(self, data):
            graph.adopt_checkpoint("a", "latest", xr.DataArray(5))
            return super().apply(data)

    graph.add_source("a", xr.DataArray(1))
    original = graph.add_source("b", xr.DataArray(2))
    frames = [
        CapturedCheckpoint("a", "next-a", xr.DataArray(3)),
        CapturedCheckpoint("b", "next-b", xr.DataArray(4), display=ReceiveScan(2)),
    ]
    with pytest.raises(RuntimeError, match="changed during replacement"):
        graph.replace_frames(frames, on_commit=lambda: pytest.fail("Superseded batch"))
    assert graph.current_revision("a") == "latest"
    assert graph.current_revision("b") == original
    assert not graph.revision_ids.intersection({"next-a", "next-b"})


def test_published_replacement_owns_earlier_display_and_keeps_live_inputs(graph):
    graph.add_source("scan", xr.DataArray(1))
    graph.add_source("offset", xr.DataArray(4))
    graph.derive("result", Recipe.bind(Scale(2), Follow("scan")))
    graph.set_display_operation("result", Scale(3))
    scaled = CapturedCalculation(Scale(5), (graph.capture("result"),))
    total = CapturedCalculation(Add(), (graph.capture("offset"), scaled))
    graph.publish_calculation("result", total, replace_existing=True)
    assert graph.followed_entries("result") == {"scan", "offset"}
    graph.adopt_checkpoint("scan", "changed", xr.DataArray(2))
    graph.adopt_checkpoint("offset", "updated", xr.DataArray(7))
    assert graph.is_stale("result")
    assert graph.data(graph.refresh("result")).item() == 67

    past = CapturedCalculation(Scale(2), (graph.capture("result"),))
    _replace_source(graph, "result", "later", xr.DataArray(99))
    graph.publish_calculation("result", past, replace_existing=True)
    assert not graph.followed_entries("result")
    assert graph.data(graph.refresh("result")).item() == 134


def test_replace_from_descendant_keeps_the_previous_recipe_but_no_cycle(graph):
    from erlab._provenance._model import _SourceViewOperation

    graph.add_source("scan", xr.DataArray(1))
    graph.add_source("offset", xr.DataArray(3))
    graph.derive("first", Recipe.bind(Scale(2), Follow("scan")))
    graph.derive("next", Recipe.bind(Add(), Follow("first"), other=Follow("offset")))
    graph.replace("next", Recipe.bind(Scale(4), Follow("next")))
    graph.derive("last", Recipe.bind(Scale(5), Follow("next")))
    graph.adopt_checkpoint("scan", "new", xr.DataArray(2))
    last = graph.refresh("last")
    captured = CapturedCalculation(
        _SourceViewOperation(source_kind="public_data"), (graph.capture("last"),)
    )
    key = graph.publish_calculation("first", captured, replace_existing=True)
    assert graph.revision(key).producer.revisions_by_slot() == {"data": last}
    assert graph.followed_entries("first") == {"scan", "offset"}
    assert not graph.is_stale("first")
    assert graph.is_stale("next")
    assert graph.is_stale("last")
    graph.remove_entry("last")
    graph.remove_entry("next")
    graph.adopt_checkpoint("offset", "changed", xr.DataArray(7))
    assert graph.is_stale("first")
    assert graph.data(graph.refresh("first")).item() == (4 + 7) * 4 * 5
    assert not graph.is_stale("first")


def test_temporary_capture_lifetime_and_failed_publication():
    import contextlib
    import weakref

    @contextlib.contextmanager
    def reject(updates):
        (update,) = updates
        assert len(update.earlier) == 1
        raise RuntimeError("installation failed")
        yield Installation()

    graph = ProvenanceGraph(install=reject)
    source = graph.add_source("scan", xr.DataArray(3))
    held = CapturedCalculation(Scale(2), (graph.capture("scan"),))
    total = CapturedCalculation(Add(), (held, held))
    graph.remove_entry("scan")
    assert graph.revision_ids == {source}
    assert not graph.workspace_revision_ids
    with pytest.raises(RuntimeError, match="installation failed"):
        graph.publish_calculation("result", total)
    assert graph.revision_ids == {source}
    assert not graph.entry_ids
    other = ProvenanceGraph()
    other.adopt_checkpoint("scan", source, xr.DataArray(7))
    with pytest.raises(ValueError, match="another graph"):
        other.publish_calculation("result", total)
    del held, total
    assert not graph.revision_ids
    graph.add_source("next", xr.DataArray(1))
    capture = graph.capture("next")
    owner = weakref.ref(graph)
    del graph
    assert owner() is None
    assert capture.entry_id == "next"


def test_replace_preserves_recorded_input_until_refresh(graph) -> None:
    b_buffer = np.array([1, 2])
    a0 = graph.add_source("A", xr.DataArray([10, 20]))
    b0 = graph.add_source("B", xr.DataArray(b_buffer))
    c0 = graph.derive("C", Recipe.bind(Scale(factor=2), Follow("B")), auto=False)

    def check(entry_id, revision_id, values):
        assert graph.entry(entry_id).entry_id == entry_id
        assert graph.entry(entry_id).revision_id == revision_id
        xr.testing.assert_identical(graph.data(revision_id), xr.DataArray(values))

    check("A", a0, [10, 20])
    check("B", b0, [1, 2])
    check("C", c0, [2, 4])
    assert graph.revision(c0).producer.revisions_by_slot() == {"data": b0}
    assert graph.next_inputs("C") == (("data", b0),)
    assert not graph.is_stale("C")

    b1 = graph.replace("B", Recipe.bind(Add(), Follow("B"), other=Follow("A")))
    assert b1 != b0
    check("A", a0, [10, 20])
    check("B", b1, [11, 22])
    check("C", c0, [2, 4])
    assert graph.entry_ids == ("A", "B", "C")
    assert tuple(graph.revision(b1).producer.revisions_by_slot().items()) == (
        ("data", b0),
        ("other", a0),
    )
    assert graph.revision(c0).producer.revisions_by_slot() == {"data": b0}
    assert graph.next_inputs("C") == (("data", b1),)
    assert graph.is_stale("C")
    assert not graph.entry("C").auto
    b_buffer[:] = -1
    assert graph.is_virtual(b0)
    xr.testing.assert_identical(graph.data(b0), xr.DataArray([1, 2]))

    c1 = graph.refresh("C")
    assert c1 != c0
    check("A", a0, [10, 20])
    check("B", b1, [11, 22])
    check("C", c1, [22, 44])
    assert graph.entry_ids == ("A", "B", "C")
    assert graph.revision(c1).producer.revisions_by_slot() == {"data": b1}
    assert graph.next_inputs("C") == (("data", b1),)
    assert not graph.is_stale("C")


def test_replacing_a_derived_entry_reapplies_its_previous_step(graph) -> None:
    from erlab._provenance import EarlierStep
    from erlab._provenance._operations import IselOperation

    a0 = graph.add_source("A", xr.DataArray([1, 2, 3], dims="x"))
    b0 = graph.derive(
        "B", Recipe.bind(IselOperation(kwargs={"x": slice(1, None)}), Follow("A"))
    )
    b1 = graph.replace("B", Recipe.bind(Scale(factor=2), Follow("B")))
    assert graph.revision(b1).producer.revisions_by_slot() == {"data": b0}
    assert graph.next_inputs("B") == (("data", EarlierStep(b0)),)
    a1 = graph.replace("A", Recipe.bind(Scale(factor=10), Follow("A")))
    assert graph.is_stale("B")

    # A reader of the original selection can keep it across Refresh.
    with graph.retain(b0):
        b2 = graph.refresh("B")
        ((_, crop),) = graph.revision(b2).producer.operands
        assert crop != b0
        assert graph.is_virtual(crop)
        with pytest.raises(ValueError, match="no data checkpoint"):
            graph.checkpoint_snapshot(crop)
        assert graph.revision(crop).producer.revisions_by_slot() == {"data": a1}
        assert graph.revision(b0).producer.revisions_by_slot() == {"data": a0}
        xr.testing.assert_identical(graph.data(b0), xr.DataArray([2, 3], dims="x"))
        assert graph.next_inputs("B") == (("data", EarlierStep(crop)),)
    assert not graph.has_revision(b0)
    xr.testing.assert_identical(graph.data(b2), xr.DataArray([40, 60], dims="x"))
    assert not graph.is_stale("B")


def test_failed_refresh_keeps_displayed_data_and_prerequisites(graph) -> None:
    from erlab._provenance._operations import IselOperation

    graph.add_source("A", xr.DataArray([1, 2], dims="x"))
    b0 = graph.derive("B", Recipe.bind(Scale(factor=2), Follow("A")))
    c0 = graph.derive("C", Recipe.bind(Scale(factor=3), Follow("B")))
    graph.replace("A", Recipe.bind(Scale(factor=10), Follow("A")))
    graph.set_recipe("C", Recipe.bind(IselOperation(kwargs={"x": 5}), Follow("B")))
    before = graph.revision_ids
    with pytest.raises(IndexError):
        graph.refresh("C")

    assert graph.revision_ids == before
    assert graph.entry("B").revision_id == b0
    assert graph.is_stale("B")
    assert graph.entry("C").revision_id == c0
    assert graph.is_stale("C")
    assert graph.revision(c0).producer.operation.factor == 3
    xr.testing.assert_identical(graph.data(c0), xr.DataArray([6, 12], dims="x"))
    graph.set_recipe("C", Recipe.bind(Scale(factor=4), Follow("B")))
    c1 = graph.refresh("C")
    assert graph.revision(c1).producer.revisions_by_slot() == {
        "data": graph.entry("B").revision_id
    }
    xr.testing.assert_identical(graph.data(c1), xr.DataArray([80, 160], dims="x"))


def test_refresh_keeps_pending_file_load_until_reload(tmp_path) -> None:
    from erlab._provenance import FileLoad
    from erlab._provenance._model import FileDataSelection, FileReplayCall

    path = tmp_path / "source.nc"
    xr.Dataset({"first": ("x", [1, 2]), "second": ("x", [10, 20])}).to_netcdf(
        path, engine="h5netcdf"
    )
    reads = []

    def read_file(source, call):
        reads.append((source.path, call.selection.value))
        return xr.load_dataset(source.path, **call.kwargs)[call.selection.value]

    graph = ProvenanceGraph(read_file=read_file)
    source = graph.file_source(str(path))
    first = FileLoad(
        source,
        FileReplayCall(
            kind="callable",
            target="xarray.load_dataset",
            kwargs={"engine": "h5netcdf"},
            selection=FileDataSelection(kind="dataset_variable", value="first"),
        ),
    )
    f0 = graph.derive("F", first)
    graph.derive("L", Recipe.bind(Scale(factor=2), Follow("F", "source")))
    graph.derive("R", Recipe.bind(Scale(factor=3), Follow("F")))
    graph.derive("C", Recipe.bind(Add(), Follow("L"), other=Follow("R")))
    assert graph.revision(f0).producer.inputs == (("file", source.source_id),)
    assert graph.revision(f0).producer.call == first.call
    assert graph.revision(f0).image_cast

    second = FileLoad(
        source,
        first.call.model_copy(
            update={
                "selection": FileDataSelection(kind="dataset_variable", value="second")
            }
        ),
    )
    graph.set_recipe("F", second)
    assert graph.is_stale("C")
    assert graph.next_inputs("C") == (("data", Follow("L")), ("other", Follow("R")))
    assert not graph.plan_update("C", command="refresh").file_loads
    assert graph.refresh("F") == f0
    c = graph.refresh("C")
    assert graph.is_stale("F")
    assert graph.entry("F").revision_id == f0
    assert reads == [(str(path), "first")]
    xr.testing.assert_identical(
        graph.data(c), xr.DataArray([5, 10], dims="x", name="first")
    )

    c1 = graph.reload("C")
    f1 = graph.entry("F").revision_id
    assert f0 != f1
    assert reads == [(str(path), "first"), (str(path), "second")]
    assert graph.revision(f1).producer.call == second.call
    assert graph.revision(f1).image_cast
    for name in ["L", "R"]:
        assert graph.revision(
            graph.entry(name).revision_id
        ).producer.revisions_by_slot() == {"data": f1}
    xr.testing.assert_identical(
        graph.data(c1), xr.DataArray([50, 100], dims="x", name="second")
    )


@pytest.mark.parametrize("route", ["preview", "rename", "transpose"])
def test_reusing_a_filter_keeps_its_image_dtype(graph, route):
    from erlab._provenance._operations import RenameOperation, TransposeOperation
    from erlab._provenance._records import DisplayFilter

    class Mask(CallOperation):
        def invocation(self):
            return Call.method("astype", args=("bool",))

    scan = xr.DataArray([[0.0, 2.0, 3.0], [1.0, 0.0, 4.0]], dims=("x", "eV"))
    source = graph.add_source("scan", scan)
    expected = (scan != 0).astype("float64")
    view = DisplayFilter(operation=Mask(), input_dims=scan.dims)
    if route == "preview":
        preview = graph.preview_filter("scan", view)
        xr.testing.assert_identical(preview.data, expected)
    graph.set_display_operation("scan", view)
    if route == "rename":
        graph.rename("scan", RenameOperation(name="occupied"))
        expected = expected.rename("occupied")
    key = graph.current_revision("scan")
    if route == "transpose":
        operation = TransposeOperation(dims=("eV", "x"))
        key = graph.derive("transposed", Recipe.bind(operation, Follow("scan")))
        assert graph.frame_input("transposed") == (key, ())
        expected = expected.T

    lineage = graph.recorded_lineage(key)
    values = {source: scan}
    for row in lineage[1:]:
        values[row.revision_id] = row.restore_image(row.producer.apply(values))
    code = _emit_recorded_lineage(
        lineage, source_names={source: "scan"}, output_name="result"
    )
    namespace = {"scan": scan}
    exec(code, namespace)  # noqa: S102
    for data in graph.data(key), values[key], namespace["result"]:
        xr.testing.assert_identical(data, expected)
        assert data.dtype == np.float64


def test_capture_image_after_converting_the_result(graph, monkeypatch):
    from erlab._provenance._checkpoint import _ReadOnlyBuffer

    # Both the raw result and the displayed image exceed the buffer threshold.
    scan = xr.DataArray(
        np.arange(1024**2, dtype="int32").reshape(1024, 1024).T,
        dims=("x", "eV"),
        coords={"x": np.arange(1024, dtype="int32")},
        attrs={"units": "counts"},
    )
    graph.add_source("scan", scan)
    allocations = []
    capture = _ReadOnlyBuffer.__init__

    def count(owner, values, *args, **kwargs):
        capture(owner, values, *args, **kwargs)
        allocations.append(owner._root.nbytes)

    monkeypatch.setattr(_ReadOnlyBuffer, "__init__", count)
    key = graph.derive("out", Recipe.bind(Scale(2), Follow("scan")))
    expected = (scan * 2).astype("float64")
    assert allocations == [expected.nbytes]
    result = graph.data(key)
    xr.testing.assert_identical(result, expected)
    assert result.dtype == np.float64
    assert result.x.dtype == np.int32


def test_ordered_slots_and_applied_code_with_repeated_input(graph) -> None:
    from erlab._provenance._operations import ConcatOperation

    left = xr.DataArray([1, 2], dims="x")
    right = xr.DataArray([10, 20], dims="x")
    a = graph.add_source("A", left)
    b = graph.add_source("B", right)
    op = ConcatOperation(dim="scan", input_count=3)
    result = graph.derive(
        "C", Recipe.bind(op, Follow("B"), other_1=Follow("B"), other_0=Follow("A"))
    )
    applied = graph.revision(result).producer
    assert tuple(applied.revisions_by_slot().items()) == (
        ("data", b),
        ("other_0", a),
        ("other_1", b),
    )
    ns = {"xr": xr, "left": left, "right": right}
    code = _emit_recorded_lineage(
        graph.recorded_lineage(result),
        source_names={a: "left", b: "right"},
        output_name="combined",
    )
    exec(code, ns)  # noqa: S102
    expected = xr.concat([right, left, right], dim="scan")
    xr.testing.assert_identical(ns["combined"], expected)
    xr.testing.assert_identical(graph.data(result), expected)


def test_document_preserves_ordered_slots_and_reads_checkpoints_on_demand(graph):
    import json

    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import ConcatOperation

    data = xr.DataArray([1, 2], dims="x")
    graph.add_source("A", data)
    graph.add_source("B", data + 10)
    concat = ConcatOperation(dim="scan", input_count=13)
    slots = {
        slot: Follow("A" if i % 2 else "B", "source")
        for i, slot in enumerate(concat.input_slots())
    }
    key = graph.derive("C", Recipe.bind(concat, Follow("A"), **slots))
    graph.remove_entry("B")
    document = GraphDocument.capture(graph)
    # A JSON object writer may sort other_10 before other_2.
    encoded = json.dumps(document.model_dump(mode="json"), sort_keys=True)
    restored = ProvenanceGraph()
    reads = []

    def read_checkpoint(key):
        reads.append(key)
        return graph.data(key)

    GraphDocument.model_validate_json(encoded).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={"B": "B"},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=read_checkpoint,
    )
    assert GraphDocument.capture(restored).model_dump() == document.model_dump()
    assert restored.plan_update("C", command="refresh") == graph.plan_update(
        "C", command="refresh"
    )
    assert not reads
    refreshed = restored.refresh("C")
    xr.testing.assert_identical(restored.data(refreshed), graph.data(key))
    assert len(reads) == 2


def test_failed_import_does_not_release_unpublished_arrays(graph):
    import gc

    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import RenameOperation

    graph.add_source("scan", xr.DataArray([1.0, 2.0]))
    result = graph.derive(
        "cut", Recipe.bind(RenameOperation(name="cut"), Follow("scan"))
    )
    document = GraphDocument.capture(graph)
    released = []
    store = _ProvenanceRevisionStore()
    store.release_checkpoint = released.append
    destination = ProvenanceGraph(checkpoints=store)
    existing = destination.add_source("existing", xr.DataArray([3.0]))
    before = destination.workspace_version

    with pytest.raises(ValueError, match="missing graph checkpoints"):
        document.restore(
            destination,
            open_entries={uid: uid for uid in graph.entry_ids},
            entry_ids={},
            revision_ids={},
            checkpoint_ids=graph.checkpoint_ids - {result},
            checkpoint=lambda _: pytest.fail("Import cannot read the scan"),
        )
    gc.collect()
    assert not released
    assert destination.workspace_version == before
    assert destination.revision_ids == {existing}
    assert not destination.followers("scan")


def test_released_average_migrates_before_graph_capture(graph) -> None:
    from erlab._provenance._code import _TUPLE_MARKER
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._migration import parse_legacy_history
    from erlab._provenance._operations import QSelAggregationOperation

    data = xr.DataArray([[1, 2], [4, 5]], dims=("x", "y"), coords={"x": [2, 6]})
    graph.add_source("A", data)
    history = parse_legacy_history(
        {
            "schema_version": 1,
            "kind": "full_data",
            "operations": [{"op": "average", "dims": {_TUPLE_MARKER: ["x"]}}],
        }
    )
    (mean,) = history.operations
    assert mean == QSelAggregationOperation(dims=("x",), func="mean")
    key = graph.derive("B", Recipe.bind(mean, Follow("A")))
    document = GraphDocument.capture(graph)
    payload = document.model_dump(mode="json")
    (call,) = payload["calculations"]
    assert call["operation"]["op"] == "qsel_aggregate"

    restored = ProvenanceGraph()
    GraphDocument.model_validate(payload).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    assert restored.revision(key).producer.operation == mean
    assert GraphDocument.capture(restored).model_dump(
        mode="json"
    ) == document.model_dump(mode="json")
    restored.replace("A", Recipe.bind(Scale(factor=2), Follow("A")))
    xr.testing.assert_identical(
        restored.data(restored.refresh("B")), (data * 2).qsel.mean("x")
    )


def test_cycle_checks_apply_to_followed_entries_only(graph) -> None:
    from erlab._provenance import Pin

    a0 = graph.add_source("A", xr.DataArray([1]))
    b0 = graph.derive("B", Recipe.bind(Scale(factor=2), Follow("A")))
    with pytest.raises(ValueError, match="cycle"):
        graph.replace("A", Recipe.bind(Add(), Follow("A"), other=Follow("B")))
    with pytest.raises(ValueError, match="cycle"):
        graph.set_recipe("A", Recipe.bind(Scale(factor=2), Follow("A")))
    assert graph.entry("A").revision_id == a0
    assert not graph.is_stale("B")

    a1 = graph.replace("A", Recipe.bind(Add(), Follow("A"), other=Pin(b0)))
    assert tuple(graph.revision(a1).producer.revisions_by_slot().items()) == (
        ("data", a0),
        ("other", b0),
    )
    graph.set_auto("B", enabled=True)
    assert graph.entry("B").auto
    assert not graph.is_stale("B")
    xr.testing.assert_identical(
        graph.data(graph.entry("B").revision_id), xr.DataArray([6])
    )


def test_invalid_ids_and_slots_are_rejected_before_publication(graph) -> None:
    from erlab._provenance import Pin

    a = graph.add_source("A", xr.DataArray([1]))
    with pytest.raises(ValueError, match="already exists"):
        graph.add_source("A", xr.DataArray([2]))
    with pytest.raises(ValueError, match="Invalid provenance ID"):
        graph.add_source("../bad", xr.DataArray([2]))
    with pytest.raises(KeyError, match="unknown"):
        graph.derive("C", Recipe.bind(Add(), Pin("unknown"), other=Follow("A")))
    with pytest.raises(KeyError, match="absent"):
        graph.derive("C", Recipe.bind(Scale(factor=2), Follow("absent")))
    with pytest.raises(ValueError, match="slots"):
        Recipe.bind(Add(), Follow("A"), target=Pin(a))
    with pytest.raises(ValueError, match="ordered"):
        Recipe(Add(), (("other", Pin(a)), ("data", Follow("A"))))
    with pytest.raises(KeyError, match="C"):
        graph.entry("C")


def _declare_scale(graph, uid, parent, factor):
    from erlab._provenance._model import selection
    from erlab._provenance._operations import ArithmeticOperation

    spec = selection(ArithmeticOperation.from_scalar("*", factor))
    operand = graph.selection_input(Follow(parent)).with_selection(spec)
    graph.declare_inputs(uid, (operand,))


def test_checkpoint_callback_cannot_mutate_a_stored_operand(graph, monkeypatch):
    from erlab._provenance._model import ToolProvenanceSpec

    def reject(self, data, **kwargs):
        data.attrs["notes"].append("edited")
        raise ValueError("Rejected checkpoint")

    source = graph.add_source("scan", xr.DataArray(1, attrs={"notes": []}))
    previous = graph.add_source("external", xr.DataArray(2))
    _declare_scale(graph, "external", "scan", 2)
    monkeypatch.setattr(ToolProvenanceSpec, "apply", reject)
    graph.set_checkpoint_stale("external", stale=True)
    with pytest.raises(ValueError, match="Rejected checkpoint"):
        graph.refresh("external")
    assert graph.current_revision("external") == previous
    assert graph.data(source).attrs["notes"] == []


@pytest.mark.parametrize("route", ["derive", "editor", "filter", "selection", "parent"])
def test_failed_call_cannot_change_the_input_metadata(graph, route):
    from erlab._provenance._calls import InputRef
    from erlab._provenance._model import apply_live_operations
    from erlab._provenance._records import DisplayFilter

    def edit(data):
        data.attrs["labels"].append("edited")
        data.x.attrs["units"] = "edited"
        data.x.encoding["meta"].clear()
        raise ValueError("Rejected selection")

    class Edit(CallOperation):
        def invocation(self):
            return Call.function(edit, args=(InputRef("data"),))

    class ParentEdit(Edit):
        def apply(self, data, *, parent_data):
            return edit(parent_data)

    data = xr.DataArray([3.0, 4.0], coords={"x": [0, 1]}, attrs={"labels": ["scan"]})
    data.x.attrs["units"] = "eV"
    data.x.encoding["meta"] = [1]
    source = graph.add_source("scan", data)
    op = ParentEdit() if route == "parent" else Edit()

    def run():
        if route == "derive":
            graph.derive("out", Recipe.bind(op, Follow("scan")))
        elif route == "editor":
            graph.register_tool(
                "out",
                (ToolInput("data", Follow("scan"), source, primary=True),),
                {},
                op,
            )
        elif route == "filter":
            graph.preview_filter(
                "scan", DisplayFilter(operation=op, input_dims=data.dims)
            )
        else:
            apply_live_operations(
                data, (op,), sort_coords=False, routine_source=None, authorization=None
            )

    with pytest.raises(ValueError, match="Rejected selection"):
        run()
    assert graph.entry_ids == ("scan",)
    assert graph.current_revision("scan") == source
    for original in (graph.data(source), data):
        assert original.attrs["labels"] == ["scan"]
        assert original.x.attrs["units"] == "eV"
        assert original.x.encoding["meta"] == [1]


@pytest.mark.parametrize("route", ["derive", "expression", "editor"])
def test_running_a_call_cannot_consume_its_recorded_arguments(graph, route):
    from erlab._provenance._operations import IselOperation

    class Select(IselOperation):
        def invocation(self):
            return Call.method("isel", kwargs={"x": self.kwargs.pop("x", [0])})

    data = xr.DataArray([1, 2, 3], dims="x")
    source = graph.add_source("scan", data)
    operation = Select(kwargs={"x": [2, 1]})
    if route == "derive":
        key = graph.derive("out", Recipe.bind(operation, Follow("scan")))
    elif route == "expression":
        result = CapturedCalculation(operation, (graph.capture("scan"),))
        key = graph.publish_calculation("out", result)
    else:
        graph.register_tool(
            "out",
            (ToolInput("data", Follow("scan"), source, primary=True),),
            {},
            operation,
        )
        key = graph.current_revision("out")
    expected = data.isel(x=[2, 1])
    xr.testing.assert_identical(graph.data(key), expected)
    call = graph.revision(key).producer
    xr.testing.assert_identical(call.apply({source: data}), expected)
    assert call.operation.kwargs == {"x": [2, 1]}

    graph.adopt_checkpoint("scan", "short", data[:1])
    with pytest.raises(IndexError):
        graph.refresh("out")
    assert graph.current_revision("out") == key
    graph.adopt_checkpoint("scan", "new", data + 10)
    xr.testing.assert_identical(graph.data(graph.refresh("out")), expected + 10)


def test_checkpoints_and_nested_operation_settings_are_owned(graph) -> None:
    from erlab._provenance._operations import IselOperation

    original = xr.DataArray([10, 20], dims="x", attrs={"labels": ["source"]})
    a = graph.add_source("A", original)
    op = IselOperation(kwargs={"x": [1, 0]})
    b = graph.derive("B", Recipe.bind(op, Follow("A")))
    original.attrs["labels"].clear()
    original.values[:] = -1
    graph.data(a).values[:] = -2
    op.kwargs["x"].reverse()
    graph.revision(b).producer.operation.kwargs["x"].clear()
    graph.entry("B").recipe.operation.kwargs["x"].clear()
    xr.testing.assert_identical(
        graph.data(graph.refresh("B")),
        xr.DataArray([20, 10], dims="x", attrs={"labels": ["source"]}),
    )


@pytest.mark.parametrize("chunked", [False, True])
def test_fit_refresh_keeps_the_recorded_uncertainty_until_requested(graph, chunked):
    import erlab.analysis as era
    from erlab._provenance._operations import ModelFitOperation

    x = np.linspace(-1.0, 1.0, 15)
    data = xr.DataArray(2.0 + 3 * x + 0.5 * x**2, coords={"x": x})
    sigma = xr.ones_like(data)
    if chunked:
        data = data.chunk(x=4)
        sigma = sigma.chunk(x=3)
    source = graph.add_source("curve", data)
    errors = graph.add_source("errors", sigma)
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={"c0": {"value": 1.0}, "c1": {"value": 1.0}},
        method="leastsq",
        parameter="c1",
        output="value_valid_stderr",
        weighting="uncertainty",
        scale_covar=False,
    )
    first = graph.derive(
        "slope", Recipe.bind(operation, Follow("curve"), uncertainty=Follow("errors"))
    )
    changed = sigma + data.x / 2
    graph.adopt_checkpoint("errors", "changed", changed)
    assert graph.is_stale("slope")

    def check(revision, error_id, error_data):
        application = graph.revision(revision).producer
        assert tuple(application.revisions_by_slot().items()) == (
            ("data", source),
            ("uncertainty", error_id),
        )
        code = _emit_recorded_lineage(
            graph.recorded_lineage(revision),
            source_names={source: "curve", error_id: "sigma"},
            output_name="slope",
        )
        namespace = {"curve": data, "sigma": error_data, "era": era, "xr": xr}
        exec(code, namespace)  # noqa: S102
        expected = (
            data.compute()
            .xlm.modelfit(
                "x",
                model=era.fit.models.PolynomialModel(degree=1),
                params={"c0": 1.0, "c1": 1.0},
                weights=1 / error_data.compute(),
                method="leastsq",
                scale_covar=False,
            )
            .modelfit_coefficients.sel(param="c1", drop=True)
            .rename("c1_values")
        )
        xr.testing.assert_identical(graph.data(revision), expected)
        xr.testing.assert_identical(namespace["slope"], expected)
        return expected.item()

    old = check(first, errors, sigma)
    new = check(graph.refresh("slope"), "changed", changed)
    assert not np.isclose(old, new)


def test_coordinate_selection_and_fit_storage_without_a_window():
    from lmfit.models import LinearModel

    from erlab._provenance._model import (
        decode_provenance_value,
        encode_provenance_value,
    )
    from erlab._provenance._operations import (
        ImageToolSelectionSourceBinding,
        ModelFitOperation,
    )

    data = xr.DataArray(np.arange(6.0), coords={"x": np.arange(6.0)})
    selection = ImageToolSelectionSourceBinding(
        selection_mode="qsel", selection_indexers={"x": 2}
    ).materialize(data)
    xr.testing.assert_identical(selection.apply(data), data.sel(x=2))
    assert ".qsel(" in selection.display_code()

    fit = LinearModel().fit(data.values, x=data.x.values, slope=0.5, intercept=0)
    dataset = data.assign_coords({"sample angle": ("x", data.values)}).to_dataset(
        name="scan"
    )
    dataset["modelfit_results"] = xr.DataArray(fit)
    saved = encode_provenance_value(dataset)
    restored = decode_provenance_value(saved, allow_code_payload=True)
    xr.testing.assert_identical(restored.scan, dataset.scan)
    assert restored.modelfit_results.item().params["slope"].value == pytest.approx(1.0)

    expression = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={"c0": {"value": 1.0}, "c1": {"expr": "2 * c0"}},
        method="leastsq",
        parameter="c1",
        output="value_valid_stderr",
    )
    with pytest.raises(PermissionError):
        expression.apply(data)


def test_graph_workflows_without_qt_or_manager(tmp_path):
    # A fresh interpreter catches lazy imports, even when pytest has loaded Qt.
    code = textwrap.dedent("""
        import pathlib
        import runpy
        import sys

        class BlockHost:
            def find_spec(self, fullname, path, target=None):
                blocked = {"qtpy", "PyQt6", "PySide6", "pyqtgraph"}
                if (fullname.partition(".")[0] in blocked
                        or fullname == "erlab.interactive"):
                    raise AssertionError(f"Unexpected host import: {fullname}")
                return None

        sys.meta_path.insert(0, BlockHost())
        suite = runpy.run_path(sys.argv[1])
        suite["_check_graph_workflows"](pathlib.Path(sys.argv[2]))
        assert "erlab.interactive" not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", code, __file__, str(tmp_path)], check=True)


def _check_graph_workflows(tmp_path):
    test_replace_preserves_recorded_input_until_refresh(ProvenanceGraph())
    test_reload_from_memory_keeps_the_source_checkpoint(ProvenanceGraph())
    test_auto_coalesces_updates_and_waits_for_auto_off_prerequisites()
    test_fit_refresh_keeps_the_recorded_uncertainty_until_requested(
        ProvenanceGraph(), chunked=True
    )
    test_tool_view_owns_only_its_group_across_copy_and_restore(ProvenanceGraph())
    test_accepted_tool_uses_one_selection_for_all_results(ProvenanceGraph())
    test_tool_output_reapplies_accepted_inputs_without_refresh()
    test_tool_result_and_changed_targets_publish_together()
    test_calculation_request_owns_report_and_rejects_superseded_inputs()
    test_graph_replays_a_selected_preview_without_an_editor()
    test_refresh_waits_for_one_fit_and_resumes_only_requested_views()
    test_mixed_history_is_reviewed_and_published_by_the_graph()
    test_coordinate_selection_and_fit_storage_without_a_window()
    test_native_records_and_code_keep_only_operation_arguments(ProvenanceGraph())
    _check_saved_operations()
    _check_tool_operations()
    _check_saved_file_call(tmp_path)


def test_registration_distinguishes_shared_and_independent_dask_inputs():
    import dask.array as da
    from dask import delayed

    from erlab._provenance._checkpoint import protected_data, same_input

    @delayed
    def read():
        pytest.fail("The tool already has the same data")

    scan = xr.DataArray(da.from_delayed(read(), shape=(2,), dtype=float))
    assert same_input(scan, protected_data(scan))
    assert same_input(scan, protected_data(scan), read=False)
    assert not same_input(scan, scan + 1, read=False)
    # Task names alone cannot establish that the calculations share values.
    left = xr.DataArray(da.from_array([1.0, 2.0], name="scan"))
    right = xr.DataArray(da.from_array([3.0, 4.0], name="scan"))
    assert not same_input(left, right, read=False)
    assert not same_input(left, right)


@pytest.mark.parametrize("ufunc", [False, True])
def test_graph_and_tool_align_inputs_at_execution(graph, ufunc):
    from erlab._provenance._operations import ArithmeticOperation, UfuncOperation

    left = xr.DataArray([1, 2, 3], coords={"x": [0, 1, 2]}, name="scan")
    right = xr.DataArray([4, 5, 6], coords={"x": [1, 2, 3]}, name="scan")
    source = graph.add_source("left", left.chunk(x=2))
    other = graph.add_source("right", right.chunk(x=2))
    graph.register_tool(
        "editor",
        (
            ToolInput("signal", Follow("left"), source, primary=True),
            ToolInput("reference", Follow("right"), other),
        ),
        {},
    )
    operation = UfuncOperation(name="add") if ufunc else ArithmeticOperation(symbol="+")
    with xr.set_options(arithmetic_join="outer"):
        recipe = Recipe.bind(operation, Follow("left"), other=Follow("right"))
    with xr.set_options(arithmetic_join="inner"):
        key = graph.derive("sum", recipe)
        graph.apply_tool("editor", operation)
        actual = graph.data(key)
        assert actual.chunks is not None
        expected = xr.DataArray([6, 8], coords={"x": [1, 2]}, name="scan")
        xr.testing.assert_identical(actual.compute(), expected)
        xr.testing.assert_identical(
            graph.data(graph.current_revision("editor")), expected
        )
        application = graph.revision(key).producer
        replay = application.apply({k: graph.data(k) for _, k in application.operands})
        xr.testing.assert_identical(replay.compute(), expected)


def test_mesh_selection_matches_the_published_operation(graph):
    from erlab._provenance._operations import RemoveMeshOperation

    scan = xr.DataArray(
        np.random.default_rng(7).uniform(1.0, 20.0, (11, 11)),
        coords={"alpha": np.arange(-5.0, 6.0), "eV": np.arange(11.0)},
    )
    source = graph.add_source("scan", scan)
    operation = RemoveMeshOperation(
        first_order_peaks=((5, 5), (5, 7), (3, 5)), order=1, n_pad=0, roi_hw=2
    )
    selected = operation.model_copy(update={"output": "mesh"})
    graph.register_tool(
        "editor",
        (ToolInput("data", Follow("scan"), source, primary=True),),
        {},
        selected,
    )
    mesh = selected.apply(scan)
    corrected = operation.apply(scan)
    assert not mesh.identical(corrected)

    def check(expected):
        outputs = graph.tool_result_revisions("editor")
        for name, array in expected.items():
            key = outputs[name]
            result = graph.data(key)
            xr.testing.assert_identical(result, array)
            replay = graph.revision(key).producer.apply({source: scan})
            xr.testing.assert_identical(result, replay)
        assert outputs.keys() == expected.keys()

    check({None: mesh})
    graph.apply_tool("editor", operation)
    check({None: corrected, operation.secondary_id: mesh})
    graph.apply_tool("editor", selected)
    check({None: mesh})


def test_multi_output_calculations_match_the_public_call(gold):
    from erlab._provenance._operations import RemoveMeshOperation

    scan = xr.DataArray(
        np.random.default_rng(7).uniform(1.0, 20.0, (11, 11)),
        coords={"alpha": np.arange(-5.0, 6.0), "eV": np.arange(11.0)},
        attrs={"units": "counts"},
    )
    mesh = RemoveMeshOperation(
        first_order_peaks=((5, 5), (5, 7), (3, 5)),
        order=1,
        n_pad=0,
        roi_hw=2,
        output="corrected",
    )
    fit = GoldFitOperation(
        mode="poly",
        angle_range=(-12.0, 12.0),
        eV_range=(-0.1, 0.1),
        bin_size=(2, 1),
        use_step_edge=True,
        degree=2,
    )

    for operation, source in ((mesh, scan), (fit, gold)):
        result = Calculation({"data": source}, (operation,)).run(lambda: False)
        xr.testing.assert_allclose(result.data, operation.apply(source))
        if operation is mesh:
            xr.testing.assert_identical(
                result.secondary[0],
                mesh.model_copy(update={"output": "mesh"}).apply(scan),
            )
        else:
            assert result.report is not None


class MeanSpectrum(GoldFitOperation):
    # A new call can reuse the parent's fields without performing the parent fit.
    def invocation(self):
        return Call.method("mean", args=(self.along,))


def test_tool_uses_the_recorded_call_for_a_subclass(graph):
    scan = xr.DataArray(np.arange(24.0).reshape(3, 8), dims=("alpha", "eV"))
    source = graph.add_source("scan", scan)
    operation = MeanSpectrum(mode="poly", angle_range=(-1.0, 1.0), eV_range=(-0.1, 0.1))
    graph.register_tool(
        "editor", (ToolInput("data", Follow("scan"), source, primary=True),), {}
    )
    graph.apply_tool("editor", operation)
    key = graph.current_revision("editor")
    expected = scan.mean("alpha")
    xr.testing.assert_identical(graph.data(key), expected)
    xr.testing.assert_identical(
        graph.revision(key).producer.apply({source: scan}), expected
    )


@pytest.mark.parametrize("method", ["mean", "coarsen", "qsel", "window", "normalize"])
def test_native_reductions_use_the_public_operation_locally(graph, monkeypatch, method):
    from erlab._provenance._operations import (
        CoarsenOperation,
        NormalizeOperation,
        QSelAggregationOperation,
        QSelOperation,
        ReductionOperation,
    )
    from erlab.extensions._routine import routine_processes

    # Backends can add floating-point values in a different order.
    values = np.ones((4, 65), dtype=np.float32)
    values[:, :2] = (1e8, -1e8)
    scan = xr.DataArray(values, coords={"x": np.arange(4), "eV": np.arange(65)})
    operation = {
        "mean": ReductionOperation(method="mean", dim="eV"),
        "coarsen": CoarsenOperation(
            dim={"eV": 65},
            boundary="trim",
            side="left",
            coord_func="mean",
            reducer="mean",
        ),
        "qsel": QSelAggregationOperation(dims=("eV",)),
        "window": QSelOperation(kwargs={"eV": 32.0, "eV_width": 64.0}),
        "normalize": NormalizeOperation(dims=("eV",), mode="area"),
    }[method]

    def unexpected_worker(*args, **kwargs):
        pytest.fail("A native reduction started an interpreter")

    monkeypatch.setattr(routine_processes, "run", unexpected_worker)
    original = graph.add_source("scan", scan)
    with xr.set_options(use_numbagg=False, use_bottleneck=False):
        key = graph.derive("output", Recipe.bind(operation, Follow("scan")))
        xr.testing.assert_identical(graph.data(key), operation.apply(scan))
    with xr.set_options(use_bottleneck=True):
        expected = operation.apply(scan)
        xr.testing.assert_identical(
            graph.revision(key).producer.apply({original: scan}), expected
        )
        xr.testing.assert_identical(graph.data(graph.refresh("output")), expected)


def test_shift_grid_matches_the_mean_of_the_offsets(graph):
    from erlab._provenance._operations import ShiftFromInputOperation

    # A rounding difference at half a pixel can change the integer grid offset.
    scan = xr.DataArray(
        np.arange(192.0).reshape(16, 12),
        coords={"x": np.arange(16), "eV": np.arange(12.0)},
    )
    offsets = np.random.default_rng(18).uniform(-1.9, 1.9, 16)
    offsets += 0.5 - offsets.mean()
    shifts = xr.DataArray(offsets, coords={"x": scan.x})
    graph.add_source("scan", scan)
    graph.add_source("offsets", shifts)
    op = ShiftFromInputOperation(along="eV", shift_coords=True)
    with xr.set_options(use_numbagg=False):
        expected = op.apply_with_inputs(scan, {"shift": shifts})
        recipe = Recipe.bind(op, Follow("scan"), shift=Follow("offsets"))
        key = graph.derive("aligned", recipe)
    xr.testing.assert_identical(graph.data(key), expected)


def test_live_selection_does_not_copy_unrelated_metadata():
    import threading

    from erlab._provenance._model import apply_live_operations
    from erlab._provenance._operations import (
        QSelOperation,
        ReductionOperation,
        SelectCoordOperation,
    )

    # The signal owns a resource that cannot be sent to another process.
    scan = xr.DataArray(
        [[3.0, 4.0], [5.0, 6.0]],
        coords={"y": [1.0, 2.0], "x": [1.0, 2.0]},
        attrs={"lock": threading.Lock()},
    )
    result = apply_live_operations(
        scan,
        (
            QSelOperation(kwargs={"y": 1.0}),
            SelectCoordOperation(coord_name="x"),
            ReductionOperation(method="mean", dim="x"),
        ),
        sort_coords=False,
        routine_source=None,
        authorization=None,
    )
    xr.testing.assert_identical(result, scan.qsel(y=1.0).x.mean())


@pytest.mark.parametrize(
    "method", ["normalize", "leading_edge", "divide", "symmetrize", "scalar"]
)
def test_native_calls_match_selection_and_replay(graph, method):
    from erlab._provenance._model import apply_live_operations
    from erlab._provenance._operations import (
        ArithmeticOperation,
        DivideByCoordOperation,
        LeadingEdgeOperation,
        NormalizeOperation,
        SymmetrizeOperation,
    )

    op = {
        "normalize": NormalizeOperation(dims=("x",), mode="area"),
        "leading_edge": LeadingEdgeOperation(fraction=0.5, dim="x"),
        "divide": DivideByCoordOperation(coord_name="monitor"),
        "symmetrize": SymmetrizeOperation(dim="x", center=1.0, average=True),
        "scalar": ArithmeticOperation.from_scalar("+", np.int16(2)),
    }[method]
    scan = xr.DataArray(
        np.arange(1.0, 49.0).reshape(12, 4),
        coords={"x": np.arange(12.0), "y": np.arange(4.0)},
        attrs={"units": "counts"},
    ).assign_coords(monitor=("x", np.arange(1.0, 13.0)))
    scan["y"].attrs["units"] = "degree"
    source = graph.add_source("scan", scan)
    with xr.set_options(keep_attrs=False):
        recipe = Recipe.bind(op, Follow("scan"))
    with xr.set_options(keep_attrs=True):
        expected = op.apply(scan)
        key = graph.derive("result", recipe)
        xr.testing.assert_identical(graph.data(key), expected)
        replay = graph.revision(key).producer
        xr.testing.assert_identical(replay.apply({source: scan}), expected)
        selected = apply_live_operations(
            scan, (op,), sort_coords=False, routine_source=None, authorization=None
        )
        xr.testing.assert_identical(selected, expected)


@pytest.mark.parametrize("keep", ["default", True, False])
@pytest.mark.parametrize(
    "method", ["__add__", "__array_ufunc__", "mean", "clip", "coarsen"]
)
def test_lazy_operations_follow_the_current_attribute_policy(graph, method, keep):
    from erlab._provenance._operations import (
        ArithmeticOperation,
        ClipOperation,
        CoarsenOperation,
        ReductionOperation,
        UfuncOperation,
    )

    operation = {
        "__add__": ArithmeticOperation(symbol="+", scalar=1),
        "__array_ufunc__": UfuncOperation(name="sin"),
        "mean": ReductionOperation(method="mean", dim="x"),
        "clip": ClipOperation(min=2),
        "coarsen": CoarsenOperation(
            dim={"eV": 2},
            boundary="trim",
            side="left",
            coord_func="mean",
            reducer="mean",
        ),
    }[method]
    scan = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=("x", "eV"),
        coords={"eV": [0.0, 0.1]},
        attrs={"units": "counts"},
    )
    scan["eV"].attrs["units"] = "eV"
    source = graph.add_source("scan", scan.chunk(x=1))
    with xr.set_options(keep_attrs=keep is False):
        recipe = Recipe.bind(operation, Follow("scan"))
    with xr.set_options(keep_attrs=keep):
        expected = operation.apply(scan)
        result = graph.data(graph.derive("result", recipe))
    assert result.chunks is not None
    xr.testing.assert_identical(result.compute(), expected)
    xr.testing.assert_identical(graph.data(source).compute(), scan)


@pytest.mark.parametrize("keep", [True, False])
def test_explicit_attribute_argument_overrides_the_default(graph, keep):
    from erlab._provenance._operations import ClipOperation, ReductionOperation

    scan = xr.DataArray([1.0, 2.0], attrs={"units": "counts"})
    graph.add_source("scan", scan)
    with xr.set_options(keep_attrs=not keep):
        for operation in (
            ClipOperation(min=2, keep_attrs=keep),
            ReductionOperation(method="mean", keep_attrs=keep),
        ):
            key = graph.derive(operation.op, Recipe.bind(operation, Follow("scan")))
            xr.testing.assert_identical(graph.data(key), operation.apply(scan))


def test_native_replay_with_other_settings_shares_lazy_input_reads(tmp_path):
    import dask.array as da
    from dask import compute, delayed

    from erlab._provenance._operations import ArithmeticOperation

    log = tmp_path / "reads"

    @delayed
    def read(index):
        with log.open("a") as stream:
            print(index, file=stream)
        return np.array([1.0, 2.0])

    scan = xr.DataArray(
        da.concatenate([da.from_delayed(read(i), (2,), float) for i in range(2)]),
        dims="x",
        name="counts",
        attrs={"sample": "Au"},
    )
    with xr.set_options(keep_attrs=True):
        steps = [
            Application.from_inputs(
                ArithmeticOperation.from_scalar("+", n), (("data", "scan"),)
            )
            for n in (1, 2)
        ]
    with xr.set_options(keep_attrs=False):
        results = [step.apply({"scan": scan}) for step in steps]
        assert all(result.chunks == scan.chunks for result in results)
        assert not log.exists()
        first, second = compute(
            *(result.isel(x=slice(0, 2)) for result in results), scheduler="synchronous"
        )
        assert xr.get_options()["keep_attrs"] is False
    for actual, expected in ((first, [2.0, 3.0]), (second, [3.0, 4.0])):
        xr.testing.assert_identical(
            actual,
            xr.DataArray(expected, dims="x", name="counts"),
        )
    assert log.read_text().splitlines() == ["0"]


def test_status_and_provenance_queries_preserve_lazy_data(graph) -> None:
    import dask.array as da
    from dask import delayed

    calls = []

    class LazyDouble(Scale):
        def apply(self, data):
            @delayed
            def read():
                calls.append(True)
                return data.values * self.factor

            return data.copy(
                data=da.from_delayed(read(), shape=data.shape, dtype=data.dtype)
            )

    a0 = graph.add_source("A", xr.DataArray([1, 2]))
    b0 = graph.derive("B", Recipe.bind(LazyDouble(2), Follow("A")))
    a1 = graph.replace("A", Recipe.bind(Scale(3), Follow("A")))
    assert graph.revision(b0).producer.revisions_by_slot() == {"data": a0}
    assert graph.next_inputs("B") == (("data", a1),)
    assert graph.is_stale("B")
    assert graph.data(b0).chunks is not None
    plan = graph.plan_update("B", command="reload")
    assert plan.entries == ("B",)
    assert plan.current_inputs == (("A", a1),)
    assert graph.recorded_lineage(b0)[0].revision_id == a0
    assert calls == []
    np.testing.assert_array_equal(graph.data(b0).values, [2, 4])
    assert calls == [True]


def _record_planned_inputs(graph, monkeypatch):
    visits = []
    plan_input = graph._plan_input

    def visit(binding, **options):
        visits.append(binding)
        return plan_input(binding, **options)

    monkeypatch.setattr(graph, "_plan_input", visit)
    return visits


def test_chain_and_diamond_visit_only_affected_entries(graph, monkeypatch) -> None:
    from collections import Counter

    from erlab._provenance import Pin

    calls = []

    class CountScale(Scale):
        def apply(self, data):
            calls.append(self.factor)
            return super().apply(data)

    # Long enough to catch a recursive graph walk.
    length = 1100
    graph.add_source("A", xr.DataArray(1))
    parent = "A"
    for index in range(length):
        child = f"chain{index}"
        graph.derive(child, Recipe.bind(CountScale(1), Follow(parent)))
        parent = child
    graph.derive("L", Recipe.bind(CountScale(2), Follow(parent)))
    graph.derive("R", Recipe.bind(CountScale(3), Follow(parent)))
    graph.derive("C", Recipe.bind(Add(), Follow("L"), other=Follow("R")))

    other = graph.add_source("other", xr.DataArray(90))
    graph.derive("independent", Recipe.bind(CountScale(7), Follow("other")))
    graph.derive("pinned", Recipe.bind(CountScale(7), Pin(other)))
    calls.clear()
    visits = _record_planned_inputs(graph, monkeypatch)
    followers_read = []

    class CountFollowers(dict):
        def get(self, entry_id, default=None):
            followers_read.append(entry_id)
            return super().get(entry_id, default)

    monkeypatch.setattr(graph, "_followers", CountFollowers(graph._followers))
    a1 = graph.replace("A", Recipe.bind(CountScale(4), Follow("A")))
    assert graph.is_stale("C")
    assert not graph.is_stale("independent")
    assert not graph.is_stale("pinned")
    affected = {"C", "L", "R", *(f"chain{index}" for index in range(length))}
    assert Counter(followers_read) == dict.fromkeys(affected | {"A"}, 1)
    visits.clear()
    followers_read.clear()
    c1 = graph.refresh("C")
    assert Counter(followers_read) == dict.fromkeys(affected, 1)
    assert Counter(calls) == {4: 1, 1: length, 2: 1, 3: 1}
    assert len(visits) == len(set(visits)) == length + 4
    assert set(visits) == {
        Follow("A"),
        Pin(a1),
        Follow("L"),
        Follow("R"),
        *(Follow(f"chain{index}") for index in range(length)),
    }
    xr.testing.assert_identical(graph.data(c1), xr.DataArray(20))


def test_superseded_calculation_cannot_publish(graph) -> None:
    from erlab._provenance import Pin

    a0 = graph.add_source("A", xr.DataArray([1]))

    class ReplaceInputDuringApply(Scale):
        def apply(self, data):
            graph.replace("A", Recipe.bind(Scale(10), Pin(a0)))
            return super().apply(data)

    with pytest.raises(RuntimeError, match="changed during evaluation"):
        graph.derive("B", Recipe.bind(ReplaceInputDuringApply(2), Follow("A")))
    with pytest.raises(KeyError, match="B"):
        graph.entry("B")
    xr.testing.assert_identical(
        graph.data(graph.entry("A").revision_id), xr.DataArray([10])
    )


def test_expanding_one_step_cannot_drop_an_operand(graph):
    from erlab._provenance._operations import ArithmeticOperation, IselOperation

    graph.add_source("scan", xr.DataArray([2.0, 3.0], dims="x"))
    graph.add_source("dark", xr.DataArray([1.0, 1.0], dims="x"))
    key = graph.derive(
        "cut",
        Recipe.bind(
            ArithmeticOperation(symbol="-"), Follow("scan"), other=Follow("dark")
        ),
    )
    step = IselOperation(kwargs={"x": slice(1)})
    with pytest.raises(ValueError, match="unary"):
        graph.change_history([graph.operation_change("cut", key, (step, step))])
    assert graph.current_revision("cut") == key
    assert graph.followed_entries("cut") == {"scan", "dark"}


def test_submit_keeps_selection_steps_editable_after_refresh(graph) -> None:
    from erlab._provenance._operations import IselOperation, QSelOperation, SelOperation

    def expected(data, bounds):
        return data.isel(x=slice(1, 3)).sel(y=bounds).qsel(z=2.0, z_width=2.0)

    scan = xr.DataArray(
        np.arange(60.0).reshape(3, 4, 5),
        dims=("x", "y", "z"),
        coords={"x": [0.0, 0.2, 1.0], "y": [3.0, 2.0, 1.0, 0.0], "z": np.arange(5.0)},
    )
    graph.add_source("scan", scan)
    graph.submit(
        {"cut": Recipe.bind(IselOperation(kwargs={"x": slice(1, 3)}), Follow("scan"))},
        then={
            "cut": (
                SelOperation(kwargs={"y": slice(3.0, 1.0)}),
                QSelOperation(kwargs={"z": 2.0, "z_width": 2.0}),
            )
        },
    )
    original = graph.current_revision("cut")
    graph.replace("scan", Recipe.bind(Scale(2), Follow("scan")))
    assert graph.is_stale("cut")
    assert graph.current_revision("cut") == original
    xr.testing.assert_identical(graph.data(original), expected(scan, slice(3.0, 1.0)))
    refreshed = graph.refresh("cut")
    xr.testing.assert_identical(
        graph.data(refreshed), expected(2 * scan, slice(3.0, 1.0))
    )
    first, middle, last = graph.editable_history("cut")
    assert last == refreshed
    assert graph.is_virtual(first)
    assert graph.is_virtual(middle)
    edited = graph.edit_application(
        "cut", middle, SelOperation(kwargs={"y": slice(2.0, 0.0)})
    )

    xr.testing.assert_identical(graph.data(edited), expected(2 * scan, slice(2.0, 0.0)))
    graph.replace("scan", Recipe.bind(Scale(3), Follow("scan")))
    xr.testing.assert_identical(
        graph.data(graph.refresh("cut")), expected(6 * scan, slice(2.0, 0.0))
    )


def test_submit_captures_later_steps_before_evaluation(graph) -> None:
    from erlab._provenance._operations import IselOperation

    following = [IselOperation(kwargs={"x": slice(0, 2)})]

    class ChangeSelection(Scale):
        def apply(self, data):
            following[0].kwargs["x"] = slice(2, 3)
            return super().apply(data)

    scan = xr.DataArray([1, 2, 3], dims="x")
    graph.add_source("scan", scan)
    request = {"cut": Recipe.bind(ChangeSelection(2), Follow("scan"))}
    with pytest.raises(ValueError, match="additional inputs"):
        graph.submit(request, then={"cut": (Add(),)})
    assert graph.entry_ids == ("scan",)
    graph.submit(request, then={"cut": following})
    xr.testing.assert_identical(
        graph.data(graph.current_revision("cut")), 2 * scan.isel(x=slice(0, 2))
    )


def test_batch_captures_each_sequence_before_the_first_calculation(graph) -> None:
    from erlab._provenance._operations import IselOperation

    scan = xr.DataArray([1, 2, 3], dims="x")
    graph.add_source("scan", scan)
    selection = IselOperation(kwargs={"x": slice(0, 2)})

    class ChangeLaterSelection(Scale):
        def apply(self, data):
            selection.kwargs["x"] = slice(2, 3)
            return super().apply(data)

    requests = {
        "whole": Recipe.bind(ChangeLaterSelection(2), Follow("scan")),
        "cut": Recipe.bind(Scale(3), Follow("scan")),
    }
    with pytest.raises(ValueError, match="matching result"):
        graph.submit(requests, then={"missing": (selection,)})
    with pytest.raises(ValueError, match="additional inputs"):
        graph.submit(requests, then={"cut": (Add(),)})
    assert graph.entry_ids == ("scan",)
    graph.submit(requests, then={"cut": (selection,)})
    xr.testing.assert_identical(graph.data(graph.current_revision("whole")), 2 * scan)
    xr.testing.assert_identical(graph.data(graph.current_revision("cut")), 3 * scan[:2])
    graph.replace("scan", Recipe.bind(Scale(5), Follow("scan")))
    xr.testing.assert_identical(graph.data(graph.refresh("cut")), 15 * scan[:2])


def test_batch_replace_uses_both_displays_before_auto_refresh() -> None:
    callbacks = []
    graph = ProvenanceGraph(schedule_update=callbacks.append)
    a0 = graph.add_source("A", xr.DataArray(2))
    b0 = graph.derive("B", Recipe.bind(Scale(3), Follow("A")), auto=True)
    graph.submit(
        {
            "A": Recipe.bind(Scale(2), Follow("A")),
            "B": Recipe.bind(Scale(5), Follow("B")),
        },
        replace_existing=True,
    )
    a1 = graph.entry("A").revision_id
    b1 = graph.entry("B").revision_id
    assert graph.revision(a1).producer.revisions_by_slot() == {"data": a0}
    assert graph.revision(b1).producer.revisions_by_slot() == {"data": b0}
    xr.testing.assert_identical(graph.data(b1), xr.DataArray(30))
    assert graph.entry("B").auto
    assert graph.is_stale("B")
    assert len(callbacks) == 1
    callbacks.pop()()
    assert not graph.is_stale("B")
    xr.testing.assert_identical(
        graph.data(graph.entry("B").revision_id), xr.DataArray(60)
    )


def test_batch_rejects_a_change_to_a_later_input_during_calculation(graph) -> None:
    graph.add_source("A", xr.DataArray(1))
    graph.add_source("B", xr.DataArray(2))

    class ReplaceLaterInput(Scale):
        def apply(self, data):
            graph.replace("B", Recipe.bind(Scale(10), Follow("B")))
            return super().apply(data)

    with pytest.raises(RuntimeError, match="changed during evaluation"):
        graph.submit(
            {
                "C": Recipe.bind(ReplaceLaterInput(2), Follow("A")),
                "D": Recipe.bind(Scale(3), Follow("B")),
            },
        )
    assert graph.entry_ids == ("A", "B")
    xr.testing.assert_identical(
        graph.data(graph.entry("B").revision_id), xr.DataArray(20)
    )


def test_batch_rejects_a_cycle_between_replacements(graph) -> None:
    a = graph.add_source("A", xr.DataArray(1))
    b = graph.add_source("B", xr.DataArray(2))
    with pytest.raises(ValueError, match="cycle"):
        graph.submit(
            {
                "A": Recipe.bind(Scale(2), Follow("B")),
                "B": Recipe.bind(Scale(3), Follow("A")),
            },
            replace_existing=True,
        )
    assert graph.entry("A").revision_id == a
    assert graph.entry("B").revision_id == b


def test_batch_cancellation_preserves_all_displayed_inputs(graph) -> None:
    from concurrent.futures import CancelledError

    class Cancel(Scale):
        def apply(self, data):
            raise CancelledError

    a = graph.add_source("A", xr.DataArray(1))
    b = graph.add_source("B", xr.DataArray(2))
    first = Recipe.bind(Scale(2), Follow("A"))
    with pytest.raises(TypeError, match="Expected an operation recipe"):
        graph.submit({"A": first, "B": None}, replace_existing=True)
    with pytest.raises(CancelledError):
        graph.submit(
            {"A": first, "B": Recipe.bind(Cancel(2), Follow("B"))},
            replace_existing=True,
        )
    assert graph.revision_ids == {a, b}
    assert graph.entry("A").revision_id == a
    assert graph.entry("B").revision_id == b


def test_only_owner_can_publish(graph) -> None:
    from concurrent.futures import ThreadPoolExecutor

    a = graph.add_source("A", xr.DataArray(1))
    with ThreadPoolExecutor(max_workers=1) as pool:
        attempt = pool.submit(graph.replace, "A", Recipe.bind(Scale(2), Follow("A")))
        with pytest.raises(RuntimeError, match="owner thread"):
            attempt.result()
    assert graph.entry("A").revision_id == a


def test_editing_a_binding_keeps_the_recorded_step_and_pinned_input(graph) -> None:
    from erlab._provenance import Pin

    a = graph.add_source("A", xr.DataArray(1))
    graph.add_source("B", xr.DataArray(10))
    b = graph.derive("B view", Recipe.bind(Scale(2), Follow("B")))
    c = graph.derive("C", Recipe.bind(Scale(3), Follow("A")))
    graph.set_recipe("C", Recipe.bind(Scale(5), Pin(b)))
    graph.replace("B view", Recipe.bind(Scale(4), Follow("B")))
    assert graph.revision(c).producer.revisions_by_slot() == {"data": a}
    assert graph.next_inputs("C") == (("data", b),)
    updated = graph.refresh("C")
    xr.testing.assert_identical(graph.data(updated), xr.DataArray(100))
    graph.replace("A", Recipe.bind(Scale(10), Follow("A")))
    assert not graph.is_stale("C")


def test_replacing_a_stale_derived_value_records_what_was_on_screen(graph) -> None:
    graph.add_source("A", xr.DataArray([1]))
    b0 = graph.derive("B", Recipe.bind(Scale(2), Follow("A")))
    graph.replace("A", Recipe.bind(Scale(10), Follow("A")))
    b1 = graph.replace("B", Recipe.bind(Scale(3), Follow("B")))
    assert graph.revision(b1).producer.revisions_by_slot() == {"data": b0}
    xr.testing.assert_identical(graph.data(b1), xr.DataArray([6]))
    assert graph.is_stale("B")
    xr.testing.assert_identical(graph.data(graph.refresh("B")), xr.DataArray([60]))


def test_retained_history_and_stale_results_own_file_checkpoints() -> None:
    from erlab._provenance import FileLoad
    from erlab._provenance._model import FileDataSelection, FileReplayCall

    values = iter(range(5))
    graph = ProvenanceGraph(read_file=lambda _source, _call: xr.DataArray(next(values)))
    file_recipe = FileLoad(
        graph.file_source("input"),
        FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            selection=FileDataSelection(kind="dataarray"),
        ),
    )
    f0 = graph.derive("F", file_recipe)
    c0 = graph.derive("C", Recipe.bind(Scale(2), Follow("F")))
    with graph.retain(c0):
        for _ in range(4):
            graph.reload("F")
            assert graph.is_stale("C")
            graph.refresh("C")
        xr.testing.assert_identical(graph.data(c0), xr.DataArray(0))
        xr.testing.assert_identical(graph.data(f0), xr.DataArray(0))
        assert len(graph.revision_ids) == 4
    assert len(graph.revision_ids) == 2
    assert sum(graph.revision(node).checkpointed for node in graph.revision_ids) == 1


@pytest.mark.parametrize("derived", [True, False])
def test_replace_keeps_pending_producer_and_its_pinned_input(graph, derived) -> None:
    from erlab._provenance import Pin

    a = graph.add_source("A", xr.DataArray(1))
    pin = graph.derive("input", Recipe.bind(Scale(5), Follow("A")))
    if derived:
        b0 = graph.derive("B", Recipe.bind(Scale(2), Follow("A")))
    else:
        b0 = graph.add_source("B", xr.DataArray(2))
    graph.set_recipe("B", Recipe.bind(Scale(3), Pin(pin)))
    graph.set_recipe("input", Recipe.bind(Scale(7), Follow("A")))
    graph.refresh("input")

    b1 = graph.replace("B", Recipe.bind(Scale(4), Follow("B")))
    assert graph.revision(b1).producer.revisions_by_slot() == {"data": b0}
    xr.testing.assert_identical(graph.data(b1), xr.DataArray(8))
    assert graph.is_stale("B")
    # A second Replace must also consume what is on screen.
    b2 = graph.replace("B", Recipe.bind(Scale(2), Follow("B")))
    xr.testing.assert_identical(graph.data(b2), xr.DataArray(16))
    assert graph.is_stale("B")

    with graph.retain(b1):
        refreshed = graph.refresh("B")
        xr.testing.assert_identical(graph.data(refreshed), xr.DataArray(120))
        assert not graph.is_stale("B")
        ((_, middle),) = graph.revision(refreshed).producer.operands
        ((_, earlier),) = graph.revision(middle).producer.operands
        assert graph.revision(earlier).producer.revisions_by_slot() == {"data": pin}
        assert graph.revision(pin).producer.revisions_by_slot() == {"data": a}
        assert graph.revision(b1).producer.revisions_by_slot() == {"data": b0}
    assert not graph.has_revision(b1)
    graph.replace("B", Recipe.bind(Scale(1), Follow("B")))
    assert not graph.is_stale("B")


def test_replaced_entry_follows_the_edited_source(graph) -> None:
    from erlab._provenance._operations import IselOperation

    graph.add_source("A", xr.DataArray([1, 2], dims="x"))
    graph.add_source("X", xr.DataArray([10, 20], dims="x"))
    b0 = graph.derive("B", Recipe.bind(IselOperation(kwargs={"x": 0}), Follow("A")))
    graph.set_recipe("B", Recipe.bind(IselOperation(kwargs={"x": 1}), Follow("X")))
    b1 = graph.replace("B", Recipe.bind(Scale(2), Follow("B")))
    assert graph.is_stale("B")
    assert graph.revision(b1).producer.revisions_by_slot() == {"data": b0}
    xr.testing.assert_identical(graph.data(b1), xr.DataArray(2))

    # Inspecting the pending edit must not expose the graph's operation parameters.
    ((_, earlier),) = graph.next_inputs("B")
    earlier.pending.recipe.operation.kwargs["x"] = 0
    xr.testing.assert_identical(graph.data(graph.refresh("B")), xr.DataArray(40))
    graph.replace("A", Recipe.bind(Scale(2), Follow("A")))
    assert not graph.is_stale("B")
    graph.replace("X", Recipe.bind(Scale(3), Follow("X")))
    assert graph.is_stale("B")
    xr.testing.assert_identical(graph.data(graph.refresh("B")), xr.DataArray(120))


@pytest.fixture
def file_graph(tmp_path):
    from erlab._provenance import FileLoad
    from erlab._provenance._model import FileDataSelection, FileReplayCall

    path = tmp_path / "scan.nc"
    reads = []

    def read(source, call):
        reads.append(source.path)
        return xr.load_dataarray(source.path, **call.kwargs)

    graph = ProvenanceGraph(read_file=read)
    load = FileLoad(
        graph.file_source(str(path)),
        FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            kwargs={"engine": "h5netcdf"},
            selection=FileDataSelection(kind="dataarray"),
        ),
    )
    xr.DataArray([1, 2]).to_netcdf(path, engine="h5netcdf")
    return graph, path, load, reads


@pytest.mark.parametrize("chunked", [False, True])
def test_portable_reload_releases_intermediate_arrays(file_graph, monkeypatch, chunked):
    import gc
    import weakref

    from erlab._provenance import FileLoad, _records
    from erlab._provenance._document import RecordedHistory
    from erlab._provenance._execution import reload_provenance
    from erlab._provenance._files import _read_file
    from erlab._provenance._operations import ArithmeticOperation

    graph, path, load, _ = file_graph
    if chunked:
        call = load.call.model_copy(
            update={
                "target": "xarray.open_dataarray",
                "kwargs": {"engine": "h5netcdf", "chunks": {}},
            }
        )
        load = FileLoad(load.source, call)
    monkeypatch.setattr(graph, "_read_file", _read_file)
    graph.derive("scan", load)
    offset = Recipe.bind(ArithmeticOperation.from_scalar("+", 1), Follow("scan"))
    for _ in range(4):
        root = graph.replace("scan", offset)
    history = RecordedHistory.from_graph(graph, {root: "result"})
    incoming = xr.DataArray([10.0, 20.0])
    replacement = path.with_name("incoming.nc")
    incoming.to_netcdf(replacement, engine="h5netcdf")
    replacement.replace(path)
    apply = _records.apply_operation
    inputs = []

    def observe(operation, data, **kwargs):
        assert data.chunks is None
        inputs.append(weakref.ref(data.data))
        if len(inputs) == 4:
            # A portable history keeps the file description. Only the latest
            # sum still needs its array.
            gc.collect()
            assert all(ref() is None for ref in inputs[:-1])
        return apply(operation, data, **kwargs)

    monkeypatch.setattr(_records, "apply_operation", observe)
    result, _ = reload_provenance(history.as_spec(), threshold_mb=1, authorize=None)
    assert len(inputs) == 4
    xr.testing.assert_identical(result, incoming + 4)


def test_local_paste_uses_the_live_file_after_releasing_the_copied_result(file_graph):
    import gc
    from contextlib import ExitStack

    from erlab._provenance import FileLoad
    from erlab._provenance._document import RecordedHistory, SelectedSteps
    from erlab._provenance._operations import ArithmeticOperation

    graph, path, load, reads = file_graph
    graph.add_source("scan", xr.DataArray([5.0, 6.0]))
    original = graph.derive("reference", load)
    result = graph.derive(
        "result",
        Recipe.bind(
            ArithmeticOperation(symbol="-"), Follow("scan"), other=Follow("reference")
        ),
    )
    selection = SelectedSteps.capture(
        graph,
        [(result, 0, ())],
        output_name=lambda _: "difference",
        input_names=lambda _: {},
        portable=lambda roots: RecordedHistory.from_graph(graph, roots),
    )
    graph.remove_entry("result")
    replacement = path.with_name("replacement.nc")
    xr.DataArray([3, 4]).to_netcdf(replacement, engine="h5netcdf")
    graph.replace("reference", FileLoad(graph.file_source(str(replacement)), load.call))
    gc.collect()
    assert not graph.has_revision(original)
    reads.clear()

    graph.add_source("target", xr.DataArray([30.0, 40.0]))
    with ExitStack() as undo:
        graph.paste(
            ("target",),
            selection,
            source_graph_id=graph.link_id,
            undo=undo,
            bind_code=lambda *_: None,
        )
        undo.pop_all()
    xr.testing.assert_identical(
        graph.data(graph.current_revision("target")), xr.DataArray([27.0, 36.0])
    )
    assert graph.followed_entries("target") == {"reference"}
    assert not reads


@pytest.mark.parametrize("command", ["refresh", "reload"])
def test_stale_result_uses_the_inputs_shown_in_its_command_plan(file_graph, command):
    graph, path, load, reads = file_graph
    a = graph.add_source("A", xr.DataArray([10, 20]))
    b0 = graph.derive("B", load)
    c0 = graph.derive("C", Recipe.bind(Scale(2), Follow("B")))
    b1 = graph.replace("B", Recipe.bind(Add(), Follow("B"), other=Follow("A")))
    sibling = graph.derive("sibling", Recipe.bind(Scale(5), Follow("B")))
    xr.DataArray([3, 4]).to_netcdf(path, engine="h5netcdf")

    with graph.retain(c0):
        plan = graph.plan_update("C", command=command)
        assert graph.revision(c0).producer.revisions_by_slot() == {"data": b0}
        assert graph.next_inputs("C") == (("data", b1),)
        assert graph.is_stale("C")
        assert reads == [str(path)]
        if command == "reload":
            assert plan.entries == ("B", "C")
            assert plan.affected_followers == {"sibling"}
            assert plan.file_loads == (load,)
            assert plan.current_inputs == (("A", a),)
            c1 = graph.reload("C")
            b2 = graph.entry("B").revision_id
            assert b2 != b1
            ((_, original), (_, used_a)) = graph.revision(b2).producer.operands
            assert used_a == a
            assert original != b0
            recorded = graph.revision(original).producer
            assert recorded.source == load.source
            assert recorded.call == load.call
            assert graph.revision(original).image_cast
            xr.testing.assert_identical(graph.data(b2), xr.DataArray([13, 24]))
            xr.testing.assert_identical(graph.data(c1), xr.DataArray([26, 48]))
            assert reads == [str(path), str(path)]
            assert graph.is_stale("sibling")
        else:
            assert plan.entries == ("C",)
            assert not plan.affected_followers
            assert plan.file_loads == ()
            assert plan.current_inputs == (("B", b1),)
            c1 = graph.refresh("C")
            assert graph.entry("B").revision_id == b1
            xr.testing.assert_identical(graph.data(c1), xr.DataArray([22, 44]))
            assert reads == [str(path)]
            assert not graph.is_stale("sibling")
        assert graph.entry("sibling").revision_id == sibling
        assert graph.revision(c1).producer.revisions_by_slot() == {
            "data": graph.entry("B").revision_id
        }
        assert not graph.is_stale("C")
        xr.testing.assert_identical(graph.data(c0), xr.DataArray([2, 4]))
        xr.testing.assert_identical(graph.data(b0), xr.DataArray([1, 2]))


def test_reload_shares_live_producer_and_preserves_pinned_file_revision(file_graph):
    from erlab._provenance import Pin

    graph, path, load, reads = file_graph
    f0 = graph.derive("F", load)
    graph.derive("L", Recipe.bind(Scale(2), Follow("F")))
    graph.derive("R", Recipe.bind(Add(), Follow("F"), other=Pin(f0)))
    graph.derive("C", Recipe.bind(Add(), Follow("L"), other=Follow("R")))
    p = graph.derive("P", Recipe.bind(Scale(5), Pin(f0)))
    xr.DataArray([10, 20]).to_netcdf(path, engine="h5netcdf")

    # The same load is editable through both live branches, never through a pin.
    assert list(graph.recorded_file_owners("C")) == [("F", graph.revision(f0))]
    assert not list(graph.recorded_file_owners("P"))
    plan = graph.plan_update("C", command="reload")
    assert plan.pinned_inputs == (f0,)
    assert set(plan.entries) == {"F", "L", "R", "C"}
    assert plan.file_loads == (load,)
    assert tuple(graph.reload_paths("C")) == (load.source.path,)
    pinned = graph.plan_update("P", command="reload")
    assert pinned.entries == ("P",)
    assert pinned.pinned_inputs == (f0,)
    assert tuple(graph.reload_paths("P")) == ()
    assert len(reads) == 1
    for request in range(2):
        c = graph.reload("C")
        assert len(reads) == 2 + request
        f = graph.entry("F").revision_id
        assert f != f0
        assert tuple(
            graph.revision(graph.entry("R").revision_id)
            .producer.revisions_by_slot()
            .items()
        ) == (
            ("data", f),
            ("other", f0),
        )
        assert graph.revision(
            graph.entry("L").revision_id
        ).producer.revisions_by_slot() == {"data": f}
        xr.testing.assert_identical(graph.data(c), xr.DataArray([31, 62]))
    assert graph.entry("P").revision_id == p
    assert not graph.is_stale("P")
    assert graph.plan_update("P", command="reload").file_loads == ()
    graph.reload("P")
    assert len(reads) == 3


def test_reload_checks_file_versions_across_selected_results(
    file_graph, tmp_path, monkeypatch
):
    from erlab._provenance import FileLoad, FileVersion, Pin

    graph, path, load, reads = file_graph
    replacement = tmp_path / "next.nc"
    other = tmp_path / "other.nc"
    xr.DataArray([10, 20]).to_netcdf(replacement, engine="h5netcdf")
    xr.DataArray([100, 200]).to_netcdf(other, engine="h5netcdf")
    read = graph._read_file
    swapping = False

    def versioned_read(source, call):
        if swapping and source.path == str(path) and reads.count(source.path) == 1:
            replacement.replace(path)
        version = FileVersion.capture(source.path)
        return read(source, call), version

    # Independent windows read the same path. The selected results also use
    # a pinned copy of the first scan and a separate file.
    monkeypatch.setattr(graph, "_read_file", versioned_read)
    first = graph.derive("first", load)
    graph.derive("second", load)
    graph.derive("other", FileLoad(graph.file_source(str(other)), load.call))
    graph.derive("A", Recipe.bind(Add(), Follow("first"), other=Pin(first)))
    graph.derive("B", Recipe.bind(Add(), Follow("second"), other=Follow("other")))
    before = {uid: graph.current_revision(uid) for uid in graph.entry_ids}
    revisions = graph.revision_ids
    reads.clear()
    swapping = True
    published = set()
    with pytest.raises(OSError, match="changed between reads") as error:
        graph.reload("A", additional=("B",), reloaded_uids=published)
    assert path.name in str(error.value)
    assert reads.count(str(path)) == 2
    assert not published
    assert graph.revision_ids == revisions
    assert {uid: graph.current_revision(uid) for uid in graph.entry_ids} == before

    # Retry must be free to accept the new version. The pin stays at [1, 2].
    swapping = False
    reads.clear()
    graph.reload("A", additional=("B",))
    assert sorted(reads) == sorted([str(path), str(path), str(other)])
    xr.testing.assert_identical(
        graph.data(graph.current_revision("A")), xr.DataArray([11, 22])
    )
    xr.testing.assert_identical(
        graph.data(graph.current_revision("B")), xr.DataArray([110, 220])
    )


def test_reload_closed_file_keeps_sibling_and_pin_at_recorded_version(file_graph):
    from erlab._provenance import Pin

    graph, path, load, reads = file_graph
    original = graph.derive("scan", load)
    graph.derive(
        "sum", Recipe.bind(Add(), Follow("scan", "source"), other=Follow("scan"))
    )
    graph.derive("sibling", Recipe.bind(Add(), Follow("scan"), other=Pin(original)))
    graph.remove_entry("scan")
    xr.DataArray([10, 20]).to_netcdf(path, engine="h5netcdf")
    assert graph.plan_update("sum", command="refresh").file_loads == ()
    plan = graph.plan_update("sum", command="reload")
    assert plan.entries == ("sum",)
    assert plan.file_loads == (load,)
    xr.testing.assert_identical(graph.data(graph.reload("sum")), xr.DataArray([20, 40]))
    assert graph.followed_entries("sum") == set()
    assert graph.followed_entries("sibling") == {"scan"}
    xr.testing.assert_identical(
        graph.data(graph.refresh("sibling")), xr.DataArray([2, 4])
    )
    xr.testing.assert_identical(
        graph.data(graph.refresh("sum")), xr.DataArray([20, 40])
    )
    assert reads == [str(path)] * 2
    xr.testing.assert_identical(
        graph.data(graph.reload("sibling")), xr.DataArray([11, 22])
    )
    assert not graph.has_followers("scan")


@pytest.mark.parametrize("other", ["closed", "live", "pin", "memory"])
def test_reload_closed_calculation_requires_only_closed_files(file_graph, other):
    from erlab._provenance import FileLoad, Pin
    from erlab._provenance._operations import ConcatOperation, RenameOperation

    graph, path, load, reads = file_graph
    second_path = path.with_name("offset.nc")
    offset = xr.DataArray([3, 4])
    offset.to_netcdf(second_path, engine="h5netcdf")
    second = FileLoad(graph.file_source(str(second_path)), load.call)
    graph.derive("scan", load)
    reference = (
        graph.add_source("offset", offset)
        if other == "memory"
        else graph.derive("offset", second)
    )
    contents = graph.derive(
        "stack",
        Recipe.bind(
            ConcatOperation(dim="scan", input_count=3),
            Follow("scan"),
            other_0=Pin(reference) if other == "pin" else Follow("offset"),
            other_1=Follow("scan"),
        ),
    )
    original = graph.data(contents).rename("result")
    calculation = CapturedCalculation(
        RenameOperation(name="result"), (graph.capture("stack"),)
    )
    graph.publish_calculation("result", calculation)
    graph.derive(
        "sibling", Recipe.bind(RenameOperation(name="result"), Follow("stack"))
    )
    graph.remove_entry("scan")
    if other != "live":
        graph.remove_entry("offset")
    assert not graph.can_reload_closed(Follow("stack"))
    graph.remove_entry("stack")
    assert graph.can_reload_closed(Follow("stack")) == (other == "closed")
    xr.DataArray([11, 12]).to_netcdf(path, engine="h5netcdf")
    (offset + 10).to_netcdf(second_path, engine="h5netcdf")
    reads.clear()
    xr.testing.assert_identical(graph.data(graph.refresh("result")), original)
    assert not reads

    plan = graph.plan_update("result", command="reload")
    assert plan.entries == ("result",)
    assert len(plan.file_loads) == (2 if other == "closed" else 0)
    expected = original + 10 if other == "closed" else original
    xr.testing.assert_identical(graph.data(graph.reload("result")), expected)
    xr.testing.assert_identical(graph.data(graph.refresh("result")), expected)
    xr.testing.assert_identical(graph.data(graph.refresh("sibling")), original)
    assert sorted(reads) == (
        sorted([str(path), str(second_path)]) if other == "closed" else []
    )


@pytest.mark.parametrize("source", ["live", "closed", "file"])
def test_reload_distinguishes_closed_and_owned_copies_of_one_step(file_graph, source):
    from erlab._provenance import FileLoad, Pin
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._duplicate import EntryBranch
    from erlab._provenance._operations import ArithmeticOperation, ConcatOperation

    graph, path, load, reads = file_graph
    graph.derive("scan", load)
    original = graph.derive(
        "doubled",
        Recipe.bind(ArithmeticOperation(symbol="*", scalar=2), Follow("scan")),
    )
    EntryBranch(graph, {"doubled": "stack"}).attach({})
    graph.replace(
        "stack",
        Recipe.bind(
            ConcatOperation(dim="scan", input_count=3),
            Follow("stack"),
            other_0=Follow("doubled"),
            other_1=Pin(original),
        ),
    )
    # The copy still follows the scan. The closed window retains the operation
    # on the original file. The pin keeps the original values in both cases.
    replacement = xr.DataArray([7, 8])
    other_path = path.with_name("replacement.nc")
    if source == "file":
        replacement.to_netcdf(other_path, engine="h5netcdf")
        graph.replace("scan", FileLoad(graph.file_source(str(other_path)), load.call))
    else:
        _replace_source(graph, "scan", "changed", replacement)
    graph.remove_entry("doubled")
    if source != "live":
        graph.remove_entry("scan")

    restored = ProvenanceGraph(read_file=graph._read_file)
    document = GraphDocument.capture(graph)
    GraphDocument.model_validate_json(document.model_dump_json()).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    reads.clear()
    raw = xr.DataArray([1, 2])
    (raw + 10).to_netcdf(path, engine="h5netcdf")
    (replacement + 100).to_netcdf(other_path, engine="h5netcdf")
    refreshed = restored.refresh("stack")
    xr.testing.assert_identical(
        restored.data(refreshed), 2 * xr.concat([replacement, raw, raw], dim="scan")
    )
    assert not reads

    plan = restored.plan_update("stack", command="reload")
    loaded = restored.reload("stack")
    current = replacement + 100 if source == "file" else replacement
    closed = raw if source == "live" else raw + 10
    expected = 2 * xr.concat([current, closed, raw], dim="scan")
    xr.testing.assert_identical(restored.data(loaded), expected)
    xr.testing.assert_identical(restored.data(restored.refresh("stack")), expected)
    assert sorted(reads) == sorted(step.source.path for step in plan.file_loads)
    assert len(reads) == {"live": 0, "closed": 1, "file": 2}[source]


def test_missing_file_leaves_recorded_result_available(file_graph):
    from erlab._provenance import MissingFileSource

    graph, path, load, _ = file_graph
    f = graph.derive("F", load)
    c = graph.derive("C", Recipe.bind(Scale(2), Follow("F")))
    graph.set_recipe("F", load)
    path.unlink()
    with pytest.raises(MissingFileSource) as error:
        graph.reload("C")
    assert error.value.source == load.source
    assert error.value.displayed_revision_id == c
    assert str(path) in str(error.value)
    assert graph.entry("F").revision_id == f
    assert graph.entry("C").revision_id == c
    assert graph.is_stale("F")
    assert graph.is_stale("C")
    xr.testing.assert_identical(graph.data(c), xr.DataArray([2, 4]))


def test_cancelled_reload_discards_already_prepared_prerequisite(file_graph):
    from concurrent.futures import CancelledError

    graph, path, load, reads = file_graph
    f0 = graph.derive("F", load)
    c0 = graph.derive("C", Recipe.bind(Scale(2), Follow("F")))
    graph.set_recipe("F", load)
    xr.DataArray([10, 20]).to_netcdf(path, engine="h5netcdf")
    before = graph.revision_ids
    with pytest.raises(CancelledError):
        graph.reload("C", is_cancelled=lambda: len(reads) > 1)

    assert len(reads) == 2
    assert graph.revision_ids == before
    assert graph.entry("F").revision_id == f0
    assert graph.entry("C").revision_id == c0
    assert graph.is_stale("F")
    assert graph.is_stale("C")
    c1 = graph.reload("C")
    xr.testing.assert_identical(graph.data(c1), xr.DataArray([20, 40]))


def test_cancellation_after_last_calculation_keeps_displayed_value(graph):
    from concurrent.futures import CancelledError

    cancelled = False

    class CancelDuringApply(Scale):
        def apply(self, data):
            nonlocal cancelled
            cancelled = True
            return super().apply(data)

    a0 = graph.add_source("A", xr.DataArray(1))
    with pytest.raises(CancelledError):
        graph.replace(
            "A",
            Recipe.bind(CancelDuringApply(2), Follow("A")),
            is_cancelled=lambda: cancelled,
        )
    assert graph.revision_ids == {a0}
    assert graph.entry("A").revision_id == a0


@pytest.mark.parametrize(
    "command", ["submit", "captured", "replace", "refresh", "reload"]
)
def test_cancellation_during_review_keeps_last_publication(graph, command, monkeypatch):
    import threading
    from concurrent.futures import CancelledError
    from contextlib import contextmanager

    recipe = Recipe.bind(Scale(2), Follow("scan"))
    graph.add_source("scan", xr.DataArray(3))
    before = graph.derive("result", recipe)
    graph.adopt_checkpoint("scan", "new", xr.DataArray(4))
    revisions = graph.revision_ids
    version = graph.workspace_version
    cancel = threading.Event()
    events = []

    @contextmanager
    def install(updates):
        try:
            yield Installation(
                review=cancel.set,
                bind=lambda: events.append("bind"),
                after_commit=lambda: events.append("notify"),
            )
        except CancelledError:
            events.append("rollback")
            raise

    if command == "submit":
        call, args = graph.submit, ({"copy": recipe},)
    elif command == "captured":
        value = CapturedCalculation(Scale(2), (graph.capture("scan"),))
        call, args = graph.publish_calculation, ("copy", value)
    elif command == "replace":
        call, args = graph.replace, ("result", recipe)
    else:
        call, args = getattr(graph, command), ("result",)

    monkeypatch.setattr(graph, "_install", install)
    with pytest.raises(CancelledError):
        call(*args, is_cancelled=cancel.is_set)

    assert events == ["rollback"]
    assert graph.workspace_version == version
    assert graph.revision_ids == revisions
    assert "copy" not in graph
    assert graph.current_revision("result") == before
    assert graph.is_stale("result")


@pytest.mark.parametrize("filtered", [False, True])
def test_reader_attached_during_installation_observes_the_change(
    graph, filtered, monkeypatch
):
    from contextlib import contextmanager

    raw = graph.add_source("scan", xr.DataArray(1))

    def attach(*args):
        graph.declare_inputs("reader", (DeclaredInput(Follow("scan"), raw),))

    if filtered:
        graph.set_display_operations({"scan": Scale(2)}, stage=attach)
    else:

        @contextmanager
        def install(_updates):
            attach()
            yield Installation()

        monkeypatch.setattr(graph, "_install", install)
        graph.replace("scan", Recipe.bind(Scale(2), Follow("scan")))
    assert graph.data(graph.current_revision("scan")).item() == 2
    assert graph.is_stale("reader")


def test_new_selection_supersedes_an_incoming_edit(monkeypatch):
    from contextlib import contextmanager

    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())

    first = graph.add_source("first", xr.DataArray(1))
    other = graph.add_source("other", xr.DataArray(1))
    old = graph.add_source("cut", xr.DataArray(1))
    selected = DeclaredInput(Follow("first"), first)
    graph.declare_inputs("cut", (selected,))
    edit = _restore_frame(graph, "cut", "edited", xr.DataArray(1), "first", first)

    @contextmanager
    def install(_updates):
        graph.declare_inputs("cut", (DeclaredInput(Follow("other"), other),))
        yield Installation()

    monkeypatch.setattr(graph, "_install", install)
    with pytest.raises(RuntimeError, match="changed"):
        graph.change_history([], programs=(edit,))
    assert graph.followed_entries("cut") == {"other"}
    assert not graph.followers("first")
    assert graph.current_revision("cut") == old


def test_new_reader_cannot_complete_a_cycle_during_installation(monkeypatch):
    from contextlib import contextmanager

    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())

    raw = graph.add_source("scan", xr.DataArray(1))
    other = graph.add_source("other", xr.DataArray(2))
    edit = _restore_frame(graph, "scan", "edited", xr.DataArray(2), "other", other)

    @contextmanager
    def install(_updates):
        graph.declare_inputs("other", (DeclaredInput(Follow("scan"), raw),))
        yield Installation()

    monkeypatch.setattr(graph, "_install", install)
    with pytest.raises(ValueError, match="cycle"):
        graph.change_history([], programs=(edit,))
    assert graph.followers("scan") == ("other",)
    assert not graph.followers("other")
    assert graph.current_revision("scan") == raw
    assert not graph.is_stale("other")


def test_unrelated_publication_during_calculation_is_allowed(graph):
    class UpdateOther(Scale):
        def apply(self, data):
            graph.replace("other", Recipe.bind(Scale(5), Follow("other")))
            return super().apply(data)

    graph.add_source("A", xr.DataArray(1))
    graph.add_source("other", xr.DataArray(10))
    b = graph.derive("B", Recipe.bind(UpdateOther(2), Follow("A")))
    xr.testing.assert_identical(graph.data(b), xr.DataArray(2))
    xr.testing.assert_identical(
        graph.data(graph.entry("other").revision_id), xr.DataArray(50)
    )


def test_reverting_a_recipe_preserves_other_reasons_to_refresh(graph):
    from erlab._provenance import Pin
    from erlab._provenance._operations import ArithmeticOperation

    scale = ArithmeticOperation(symbol="*", scalar=2)

    graph.add_source("scan", xr.DataArray(2))
    other = graph.add_source("other", xr.DataArray(2))
    with xr.set_options(keep_attrs=True):
        original = Recipe.bind(scale, Follow("scan"))
        source_role = Recipe.bind(scale, Follow("scan", "source"))
        different_input = Recipe.bind(scale, Pin(other))
    with xr.set_options(keep_attrs=False):
        same_call = Recipe.bind(scale, Follow("scan"))
    graph.derive("cut", original)
    result = graph.derive("result", Recipe.bind(Scale(3), Follow("cut")))

    graph.set_recipe("cut", same_call)
    assert not graph.is_stale("cut")
    assert not graph.is_stale("result")
    for changed in (source_role, different_input):
        graph.set_recipe("cut", changed)
        assert graph.is_stale("cut")
        assert graph.is_stale("result")
        graph.set_recipe("cut", original)
        assert not graph.is_stale("cut")
        assert not graph.is_stale("result")
        assert graph.current_revision("result") == result

    graph.set_checkpoint_stale("scan", stale=True)
    graph.set_recipe("cut", original)
    assert graph.is_stale("result")
    graph.set_checkpoint_stale("scan", stale=False)
    assert not graph.is_stale("result")


@pytest.mark.parametrize("invalidate_copy", [False, True])
def test_accepted_tool_inputs_survive_copy_reopen_and_partial_reversal(
    graph, invalidate_copy
):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._duplicate import EntryBranch
    from erlab._provenance._operations import RenameOperation

    scan = xr.DataArray([1, 2], name="measurement")
    raw = graph.add_source("scan", scan)
    ref = graph.add_source("error", scan / 10)
    from erlab._provenance._operations import ConcatOperation

    graph.register_tool(
        "fit",
        (
            ToolInput("data", Follow("scan", "source"), raw, primary=True),
            ToolInput("error", Follow("error"), ref),
            ToolInput("display", Follow("scan"), raw),
        ),
        {},
    )
    graph.apply_tool("fit", ConcatOperation(dim="scan", input_count=3))
    accepted = graph.current_revision("fit")
    graph.derive("view", Recipe.bind(RenameOperation(name="values"), Follow("fit")))
    EntryBranch(graph, {"fit": "copy", "scan": "other"}).attach({})
    graph.set_display_operation("scan", RenameOperation(name="one"))
    assert graph.is_stale("fit")
    assert graph.is_stale("view")
    assert not graph.is_stale("copy")
    graph.set_display_operation("error", RenameOperation(name="two"))
    assert graph.is_stale("copy")
    if invalidate_copy:
        graph.set_checkpoint_stale("copy", stale=True)
    document = GraphDocument.capture(graph)
    restored = ProvenanceGraph()
    GraphDocument.model_validate_json(document.model_dump_json()).restore(
        restored,
        open_entries={uid: "new-" + uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    assert restored.followed_entries("new-copy") == {"new-other", "new-error"}
    restored.set_display_operation("new-error", None)
    assert restored.is_stale("new-copy") == invalidate_copy
    assert restored.is_stale("new-fit")
    assert restored.is_stale("new-view")
    restored.set_display_operation("new-scan", None)
    assert not restored.is_stale("new-fit")
    assert not restored.is_stale("new-view")
    assert restored.current_revision("new-fit") == accepted


def test_admission_keeps_imported_arrays_separate_from_calculations(graph):
    from erlab._provenance._operations import RenameOperation

    key = graph.add_source("scan", xr.DataArray([1.0]))
    args = ("editor", (ToolInput("data", Follow("scan"), key, primary=True),), {})
    from erlab._provenance._graph import ImportedResult

    raw = xr.DataArray([12.0])
    rename = RenameOperation(name="derived")
    with pytest.raises(ValueError, match="imported array"):
        graph.register_tool(*args, rename, source=ImportedResult(raw))
    assert "editor" not in graph
    graph.register_tool(*args, source=ImportedResult(raw))
    revision = graph.current_revision("editor")
    assert graph.revision(revision).producer is None
    raw.values[:] = 0
    with pytest.raises(ValueError, match="already exists"):
        graph.register_tool(*args, source=ImportedResult(raw))
    xr.testing.assert_identical(graph.data(revision), xr.DataArray([12.0]))
    graph.apply_tool("editor", rename)
    applied = graph.tool_application("editor")
    assert applied.operation == rename
    assert applied.revisions_by_slot() == {"data": key}
    xr.testing.assert_identical(
        graph.data(graph.current_revision("editor")),
        xr.DataArray([1.0], name="derived"),
    )


def test_tool_cannot_take_over_a_scan(graph):

    measured = graph.add_source("scan", xr.DataArray([1.0]))
    with pytest.raises(ValueError, match="calculation"):
        graph.clear_tool("scan")
    with pytest.raises(ValueError, match="already exists"):
        graph.register_tool(
            "scan", (ToolInput("data", Follow("scan"), measured, primary=True),), {}
        )
    assert graph.current_revision("scan") == measured


@pytest.mark.parametrize("change", ["checkpoint", "display", "replace", "recipe"])
def test_window_edits_cannot_replace_a_tool_calculation(graph, change):
    from erlab._provenance._operations import RenameOperation

    raw = graph.add_source("scan", xr.DataArray([1.0]))
    result = xr.DataArray([2.0])
    graph.register_tool(
        "fit", (ToolInput("data", Follow("scan"), raw, primary=True),), {}
    )
    graph.apply_tool("fit", RenameOperation(name="accepted"))
    accepted = graph.current_revision("fit")
    original = graph.entry("fit")
    operation = RenameOperation(name="wrong")
    recipe = Recipe.bind(operation, Follow("scan"))

    def apply_edit():
        if change == "checkpoint":
            graph.adopt_checkpoint("fit", "wrong", result * 10)
        elif change == "display":
            graph.set_display_operation("fit", operation)
        elif change == "replace":
            graph.replace("fit", recipe)
        else:
            graph.set_recipe("fit", recipe)

    with pytest.raises(ValueError, match=r"calculation|tool"):
        apply_edit()
    assert graph.entry("fit") == original
    assert graph.current_revision("fit") == accepted
    assert graph.tool_application("fit").operation == RenameOperation(name="accepted")


def _finish_one(graph, jobs):
    request, run = jobs.pop(0)
    run()
    graph.finish_worker(request)
    return request


def _worker_graph(**kwargs):
    requests = []

    def schedule(request, run):
        requests.append((request, run))

    return ProvenanceGraph(schedule_tool=schedule, **kwargs), requests


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_overlapping_calculations_leave_unrelated_arithmetic_alone(monkeypatch, order):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from erlab._provenance._operations import DenoiseOperation
    from erlab.analysis.image.ml import _denoise

    entered = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]

    def predict(plane, **kwargs):
        i = int(plane[0, 0]) - 1
        entered[i].set()
        if not release[i].wait(10):
            raise TimeoutError
        return plane * 2

    monkeypatch.setattr(_denoise, "_denoise_2d", predict)
    first = xr.DataArray([2, 3, 4], coords={"eV": [0, 1, 2]}, attrs={"units": "counts"})
    second = xr.DataArray([5, 6, 7], coords={"eV": [1, 2, 3]})
    scan = xr.DataArray(np.ones((8, 8)), dims=("eV", "alpha"))
    operation = DenoiseOperation(resize=8, tta=False)
    jobs = [Calculation({"data": scan + i}, (operation,)) for i in range(2)]

    observed = []
    with (
        xr.set_options(
            arithmetic_join="inner", arithmetic_broadcast=True, keep_attrs=True
        ),
        ThreadPoolExecutor(2) as pool,
    ):
        expected = xr.get_options()
        futures = []
        try:
            for i, job in enumerate(jobs):
                futures.append(pool.submit(job.run, lambda: False))
                assert entered[i].wait(10)
                observed.append((xr.get_options(), first + second))
            for i in order:
                release[i].set()
                result = futures[i].result(timeout=10)
                np.testing.assert_array_equal(result.data, 2 * (i + 1))
                observed.append((xr.get_options(), first + second))
        finally:
            for gate in release:
                gate.set()
    for settings, value in observed:
        assert settings == expected
        xr.testing.assert_identical(
            value, xr.DataArray([8, 10], coords={"eV": [1, 2]}, attrs=first.attrs)
        )


def test_cancel_isolated_calculation_and_reuse_worker(tmp_path):
    import threading
    import time
    from concurrent.futures import CancelledError

    from erlab._provenance._settings import ExecutionSettings
    from erlab.extensions._routine import run_stored_python

    started = tmp_path / "fitting"
    cancel = threading.Event()

    def fit():
        started.touch()
        # The test must finish even if the parent stops observing cancellation.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            time.sleep(0.02)
        raise AssertionError("The cancelled fit was allowed to finish")

    def interrupted():
        if started.exists():
            cancel.set()
        return cancel.is_set()

    with xr.set_options(arithmetic_join="inner", keep_attrs=False):
        saved = ExecutionSettings.from_options({"arithmetic_join": "outer"})
        with pytest.raises(CancelledError):
            run_stored_python(saved, fit, cancelled=interrupted)
        assert cancel.is_set()
        left = xr.DataArray([1, 2], coords={"x": [0, 1]}, attrs={"sample": "Au"})
        right = xr.DataArray([4, 5], coords={"x": [1, 2]})
        xr.testing.assert_identical(
            run_stored_python(saved, left.__add__, right),
            xr.DataArray([np.nan, 6, np.nan], coords={"x": [0, 1, 2]}),
        )
        xr.testing.assert_identical(left + right, xr.DataArray([6], coords={"x": [1]}))


def test_unfitted_tool_cannot_acquire_instructions_from_a_report():
    from erlab._provenance._fit import FIT_CURVE, FIT_ROWS

    graph, jobs = _worker_graph(authorize=lambda _: pytest.fail("Ambiguous fit"))
    data = xr.DataArray([1.0, 2.0], dims="x")
    key = graph.add_source("scan", data)
    graph.register_tool(
        "fit", (ToolInput("data", Follow("scan"), key, primary=True),), {}
    )
    payload = np.zeros(1, dtype=np.uint8)
    report = xr.Dataset({FIT_CURVE: ("curve", payload), FIT_ROWS: ("rows", payload)})
    graph.rebind_tool_report("fit", report)
    assert graph.tool_report("fit") is None
    graph.adopt_checkpoint("scan", "new", data * 2)
    graph.refresh("fit")
    assert not jobs
    assert not graph.tool_result_revisions("fit")
    assert graph.tool_report("fit") is None


@patch.object(Calculation, "synchronous", False)
def test_calculation_request_owns_report_and_rejects_superseded_inputs():
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._duplicate import EntryBranch
    from erlab._provenance._operations import RenameOperation

    graph, jobs = _worker_graph()
    data = xr.DataArray([3.0], name="measurement")
    key = graph.add_source("scan", data)
    graph.register_tool(
        "fit", (ToolInput("data", Follow("scan"), key, primary=True),), {}
    )
    report = xr.Dataset({"coefficients": ("row", [3.0], {"fit": {"order": 1}})})
    step = RenameOperation(name="fitted")
    original = Calculation.run

    def measure(self, *args, **kwargs):
        return CalculationResult(original(self, *args, **kwargs).data, report)

    graph.set_auto("fit", enabled=True)
    with patch.object(Calculation, "run", measure):
        graph.apply_tool("fit", step)
    # The graph binds the calculation before the scheduler receives it.
    first = _finish_one(graph, jobs)
    assert not graph.request_current(first)
    assert graph.entry("fit").auto
    accepted = graph.current_revision("fit")
    report.coefficients.values[:] = 4
    observed = graph.tool_report("fit").coefficients
    assert observed.item() == 3
    assert not observed.values.flags.writeable
    observed.attrs["fit"]["order"] = 2
    reread = graph.tool_report("fit").coefficients
    assert reread.attrs["fit"]["order"] == 1
    assert np.shares_memory(observed.values, reread.values)
    assert graph.data(accepted).item() == 3
    graph.apply_tool("fit", step)
    request, run = jobs.pop()
    graph.adopt_checkpoint("scan", "new", data + 1)
    run()
    # An aborted command is private even if its callback ran to completion.
    graph.abort_tool(request)
    graph.finish_worker(request)
    assert graph.current_revision("fit") == accepted
    assert graph.is_stale("fit")
    assert graph.tracked_inputs("fit")[0].revision_id == key
    graph.refresh("fit")
    ((refresh, run),) = jobs
    assert refresh.inputs[0].revision_id == "new"
    EntryBranch(graph, {"fit": "copy"}).attach({})
    document = GraphDocument.capture(graph)
    restored = ProvenanceGraph()
    document.restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
        reports={uid: graph.tool_report(uid) for uid in ("fit", "copy")},
    )
    for uid in ("fit", "copy"):
        assert restored.tool_report(uid).coefficients.item() == 3
        assert restored.is_stale(uid)
    with pytest.raises(ValueError, match="refresh"):
        graph.apply_tool("fit", step)
    run()
    with pytest.raises(ValueError, match="report"):
        graph.finish_worker(refresh)
    assert graph.tool_report("fit").coefficients.item() == 3
    assert graph.tool_report("copy").coefficients.item() == 3
    assert graph.current_revision("fit") == accepted


@patch.object(Calculation, "synchronous", False)
def test_worker_cannot_redirect_the_accepted_input():
    from dataclasses import FrozenInstanceError

    from erlab._provenance._operations import IselOperation, RenameOperation

    graph, jobs = _worker_graph()
    raw = xr.DataArray([1.0, 2.0], dims="x")
    key = graph.add_source("scan", raw)
    other = graph.add_source("other", raw * 10)
    view = IselOperation(kwargs={"x": slice(1, None)})
    graph.register_tool(
        "fit", (ToolInput("data", Follow("scan"), key, (view,), primary=True),), {}
    )
    graph.apply_tool("fit", RenameOperation(name="selected"))
    request = graph.pending_request("fit")
    with pytest.raises(FrozenInstanceError):
        request.inputs[0].revision_id = other
    with pytest.raises(FrozenInstanceError):
        request.inputs[0].source = Follow("other", "source")
    request.inputs[0].selection[0].kwargs["x"] = slice(None, 1)
    _finish_one(graph, jobs)
    xr.testing.assert_identical(
        graph.data(graph.current_revision("fit")), raw[1:].rename("selected")
    )


@pytest.mark.parametrize(
    ("kind", "order"), [("public_data", ("row", "x")), ("selection", ("x", "row"))]
)
def test_tool_request_preserves_selection_kind_without_a_host(graph, kind, order):
    from erlab._provenance._operations import IselOperation

    raw = xr.DataArray([[1.0, 2.0], [3.0, 4.0]], coords={"row": [10, 20], "x": [5, 7]})
    key = graph.add_source("scan", raw)
    operand = ToolInput(
        "data",
        Follow("scan"),
        key,
        (IselOperation(kwargs={"row": 1}),),
        primary=True,
        source_kind=kind,
    )
    graph.register_tool("fit", (operand,), {})
    selected = graph.read_operand(graph.tracked_inputs("fit")[0])
    xr.testing.assert_identical(selected, raw.isel(row=1))
    assert tuple(selected.coords) == order


def test_later_calculation_preserves_explicit_selection_arguments(graph):
    from erlab._provenance._operations import ReductionOperation, RenameOperation

    raw = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]], dims=("run", "x"), attrs={"units": "counts"}
    )
    key = graph.add_source("scan", raw)
    with xr.set_options(keep_attrs=True):
        mean = ReductionOperation(method="mean", dim="run", keep_attrs=True)
        item = ToolInput("data", Follow("scan"), key, (mean,), primary=True)
        graph.register_tool("tool", (item,), {})
        selected = raw.mean("run")
    with xr.set_options(keep_attrs=False):
        xr.testing.assert_identical(
            graph.read_operand(graph.tracked_inputs("tool")[0]), selected
        )
        expected = selected.rename("preview")
        graph.apply_tool("tool", RenameOperation(name="preview"))
        code = _emit_recorded_lineage(
            graph.recorded_lineage(graph.current_revision("tool")),
            output_name="preview",
            source_names={key: "scan"},
        )
        scope = {"scan": raw}
        exec(code, scope)  # noqa: S102
        xr.testing.assert_identical(scope["preview"], expected)
        assert xr.get_options()["keep_attrs"] is False


def test_request_does_not_expose_mutable_selection_parameters(graph):
    from erlab._provenance._operations import IselOperation

    raw = xr.DataArray([1.0, 2.0, 3.0], dims="x")
    key = graph.add_source("scan", raw)
    step = IselOperation(kwargs={"x": slice(1, None)})
    graph.register_tool(
        "fit", (ToolInput("data", Follow("scan"), key, (step,), primary=True),), {}
    )
    graph.tracked_inputs("fit")[0].selection[0].kwargs["x"] = slice(0, 1)
    xr.testing.assert_identical(
        graph.read_operand(graph.tracked_inputs("fit")[0]), raw[1:]
    )
    graph.clear_tool("fit")
    xr.testing.assert_identical(
        graph.read_operand(graph.entry("fit").tracked_inputs[0]), raw[1:]
    )


@pytest.mark.parametrize("change", ["selection", "role", "revision", "hidden"])
def test_restore_rejects_tool_inputs_that_disagree_with_the_run(graph, change):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import IselOperation, RenameOperation

    raw = xr.DataArray([1.0, 2.0, 3.0], dims="x", name="scan")
    key = graph.add_source("scan", raw)
    other = graph.add_source("other", raw * 2)
    if change == "hidden":
        key = graph.replace(
            "scan", Recipe.bind(RenameOperation(name="data"), Follow("other"))
        )
    selection = (IselOperation(kwargs={"x": slice(1, None)}),)
    graph.register_tool(
        "editor", (ToolInput("data", Follow("scan"), key, selection, primary=True),), {}
    )
    graph.apply_tool("editor", RenameOperation(name="preview"))
    document = GraphDocument.capture(graph)
    entry = document.entries["editor"]
    (item,) = entry.tracked_inputs
    if change == "selection":
        (step,) = item.steps
        altered = step.model_copy(
            update={"operation": IselOperation(kwargs={"x": slice(None, -1)})}
        )
        item = item.model_copy(update={"steps": (altered,)})
    elif change == "hidden":
        item = item.model_copy(update={"binding": ("earlier", key, None)})
    elif change == "role":
        item = item.model_copy(update={"binding": ("follow", "scan", "source")})
    else:
        item = item.model_copy(update={"binding": ("pin", other), "revision_id": other})
    document.entries["editor"] = entry.model_copy(update={"tracked_inputs": (item,)})
    restored = ProvenanceGraph()
    with pytest.raises(ValueError, match="tool input"):
        GraphDocument.model_validate_json(document.model_dump_json()).restore(
            restored,
            open_entries={uid: uid for uid in graph.entry_ids},
            entry_ids={},
            revision_ids={},
            checkpoint_ids=graph.checkpoint_ids,
            checkpoint=lambda _: pytest.fail("Validation should not read arrays"),
        )
    assert not restored.entry_ids


@pytest.mark.parametrize("copy_storage", [False, True])
def test_restore_and_copy_keep_the_accepted_input_of_a_stale_tool(graph, copy_storage):
    import gc

    from erlab._provenance._document import GraphDocument
    from erlab._provenance._duplicate import EntryBranch
    from erlab._provenance._operations import FillNaOperation, RenameOperation

    raw = xr.DataArray([np.nan, 1.0], name="raw")
    scan = raw.rename("selected")
    graph.add_source("raw", raw)
    key = graph.derive(
        "scan", Recipe.bind(RenameOperation(name=scan.name), Follow("raw"))
    )
    graph.register_tool(
        "tool", (ToolInput("data", Follow("scan"), key, primary=True),), {}
    )
    result, _ = _calculate_pair(
        graph, "tool", FillNaOperation(value=2), FillNaOperation(value=-2), "other"
    )
    graph.derive("view", Recipe.bind(RenameOperation(name="shown"), Follow("tool")))
    _replace_source(graph, "scan", "new", raw * 2)
    # Only the tool still holds the selected array.
    assert not graph.revision(key).checkpointed
    arrays = {uid: graph.checkpoint_snapshot(uid) for uid in graph.checkpoint_ids}
    reads = []

    def read(revision):
        reads.append(revision)
        return arrays[revision]

    def release(revision):
        arrays.pop(revision, None)

    store = _ProvenanceRevisionStore()
    store.release_checkpoint = release
    restored = ProvenanceGraph(checkpoints=store)
    GraphDocument.capture(graph).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=read,
    )
    assert not reads
    xr.testing.assert_identical(restored.checkpoint_snapshot(key), scan)
    reads.clear()

    branch = EntryBranch(restored, {uid: f"other-{uid}" for uid in graph.entry_ids})
    ids = {}
    if copy_storage:
        ids = {key: f"other-{key}" for key in branch.rebound_revisions}
        for old, new in ids.items():
            if old in arrays:
                arrays[new] = arrays.pop(old)
    branch.attach(ids)
    del branch
    for uid in ("view", "tool", "scan", "raw"):
        restored.remove_entry(uid)
    assert not reads
    (operand,) = restored.tracked_inputs("other-tool")
    current = restored.current_revision("other-tool")
    view = restored.current_revision("other-view")
    assert current != result
    xr.testing.assert_identical(restored.data(current), scan.fillna(2))
    other = restored.tool_result_revisions("other-tool")["other"]
    xr.testing.assert_identical(restored.data(other), scan.fillna(-2))
    xr.testing.assert_identical(restored.data(view), scan.fillna(2).rename("shown"))
    xr.testing.assert_identical(restored.checkpoint_snapshot(operand.revision_id), scan)
    assert operand.revision_id in restored.checkpoint_ids

    restored.remove_entry("other-view")
    restored.remove_entry("other-tool")
    storage_key = ids.get(key, key)
    if storage_key in arrays:
        gc.collect()
    assert storage_key not in arrays


def test_graph_replays_a_selected_preview_without_an_editor():
    from erlab._provenance._operations import IselOperation, RenameOperation

    def unexpected(*args):
        pytest.fail("A recorded calculation must not ask a host to plan its inputs")

    graph = ProvenanceGraph(schedule_tool=unexpected)
    raw = xr.DataArray([1.0, 2.0, 3.0], dims="x", name="scan")
    key = graph.add_source("scan", raw)
    steps = (IselOperation(kwargs={"x": slice(1, None)}),)
    slot = ToolInput("data", Follow("scan"), key, steps, primary=True)
    graph.register_tool("editor", (slot,), {})
    graph.apply_tool("editor", RenameOperation(name="preview"))
    graph.derive("child", Recipe.bind(RenameOperation(name="child"), Follow("editor")))
    graph.adopt_checkpoint("scan", "new", raw * 2)
    assert graph.plan_update("child", command="refresh").entries == ("editor", "child")
    graph.refresh("child")
    assert not graph.is_stale("editor")
    assert graph.entry("editor").tracked_inputs[0].revision_id == "new"
    xr.testing.assert_identical(
        graph.data(graph.current_revision("child")), (raw[1:] * 2).rename("child")
    )


def test_tool_keeps_a_pending_file_separate_from_its_recorded_input(file_graph):
    from erlab._provenance import EarlierStep
    from erlab._provenance._records import PendingRecipe

    graph, path, load, reads = file_graph
    original = xr.DataArray([5, 6])
    key = graph.add_source("scan", original)
    source = EarlierStep(key, PendingRecipe(load))
    graph.register_tool("editor", (ToolInput("data", source, key, primary=True),), {})
    assert list(graph.recorded_inputs("editor")) == []
    assert list(graph.update_inputs("editor")) == [("file", load.source)]
    assert not reads
    xr.testing.assert_identical(graph.data(graph.current_revision("editor")), original)
    graph.reload("editor")
    assert reads == [str(path)]
    assert list(graph.recorded_inputs("editor")) == [("file", load.source)]
    xr.testing.assert_identical(
        graph.data(graph.current_revision("editor")), xr.DataArray([1, 2])
    )


@pytest.mark.parametrize("shared_file", [False, True])
def test_tool_keeps_file_operands_in_slot_order_on_reload(file_graph, shared_file):
    from erlab._provenance import EarlierStep
    from erlab._provenance._operations import ArithmeticOperation
    from erlab._provenance._records import PendingRecipe

    graph, path, load, reads = file_graph
    key = graph.add_source("scan", xr.DataArray([5, 6]))
    source = EarlierStep(key, PendingRecipe(load))
    signal = ToolInput("signal", source, key, primary=True)
    if shared_file:
        reference = ToolInput("reference", source, key)
        other = ("file", load.source)
    else:
        raw = graph.add_source("raw", xr.DataArray([10, 20]))
        reference = ToolInput("reference", Follow("raw"), raw)
        other = ("reference", Follow("raw"))

    graph.register_tool("editor", (signal, reference), {})
    graph.apply_tool("editor", ArithmeticOperation(symbol="+"))
    graph.reload("editor")
    assert reads == [str(path)]
    expected = [("file", load.source), other]
    assert list(graph.recorded_inputs("editor")) == expected
    assert list(graph.update_inputs("editor")) == expected


@pytest.mark.parametrize("renamed", [False, True])
def test_reloading_a_calculation_advances_only_its_closed_file_input(
    file_graph, renamed
):
    from erlab._provenance import Pin
    from erlab._provenance._operations import RenameOperation

    graph, path, load, reads = file_graph
    key = graph.derive("scan", load)
    if renamed:
        key = graph.replace(
            "scan", Recipe.bind(RenameOperation(name="data"), Follow("scan"))
        )
    for uid, binding in (("live", Follow("scan")), ("fixed", Pin(key))):
        graph.register_tool(uid, (ToolInput("data", binding, key, primary=True),), {})
        graph.apply_tool(uid, RenameOperation(name="preview"))
    graph.remove_entry("scan")
    for k in (2, 3):
        scan = xr.DataArray([k, 2 * k])
        scan.to_netcdf(path, engine="h5netcdf")
        assert graph.plan_update("live", command="reload").file_loads == (load,)
        assert graph.plan_update("fixed", command="reload").file_loads == ()
        graph.reload("live")
        graph.reload("fixed")
        assert list(graph.update_inputs("live")) == [("file", load.source)]
        assert list(graph.update_inputs("fixed")) == [("data", Pin(key))]
        graph.set_checkpoint_stale("live", stale=True)
        graph.refresh("live")
        xr.testing.assert_identical(
            graph.data(graph.current_revision("live")), scan.rename("preview")
        )
        xr.testing.assert_identical(
            graph.data(graph.current_revision("fixed")),
            xr.DataArray([1, 2], name="preview"),
        )
        assert not graph.is_stale("live")
    assert reads == [str(path)] * 3


def _file_calculations(file_graph, *names):
    from erlab._provenance._operations import ArithmeticOperation, RenameOperation

    graph, _, load, _ = file_graph
    jobs = []
    key = graph.derive("scan", load)
    for name in names:
        graph.register_tool(
            name, (ToolInput("data", Follow("scan"), key, primary=True),), {}
        )
        graph.apply_tool(name, ArithmeticOperation.from_scalar("*", 2))
        graph.derive(
            f"view-{name}", Recipe.bind(RenameOperation(name="view"), Follow(name))
        )
    graph._schedule_tool = lambda request, run: jobs.append((request, run))
    return jobs


@patch.object(Calculation, "synchronous", False)
def test_group_reload_waits_for_a_submitted_edit(file_graph):
    from erlab._provenance._operations import ArithmeticOperation

    graph, path, _, reads = file_graph
    jobs = _file_calculations(file_graph, "first", "second")
    graph.apply_tool("second", ArithmeticOperation.from_scalar("*", 3))
    edit = graph.pending_request("second")
    assert edit is not None
    xr.DataArray([4, 8]).to_netcdf(path, engine="h5netcdf")
    graph.reload("view-first", additional=("view-second",))
    assert len(jobs) == 1
    assert len(reads) == 1
    assert graph.request_current(edit)
    _finish_one(graph, jobs)
    for _ in range(2):
        request, run = jobs.pop()
        run()
        graph.finish_worker(request)
    assert len(reads) == 2
    for view, expected in (("view-first", [8, 16]), ("view-second", [12, 24])):
        np.testing.assert_array_equal(
            graph.data(graph.current_revision(view)), expected
        )


@patch.object(Calculation, "synchronous", False)
def test_refresh_binds_worker_operands_by_the_recorded_slots():
    from erlab._provenance._operations import ConcatOperation

    graph, jobs = _worker_graph()
    first, second = xr.DataArray([1, 2]), xr.DataArray([3, 4])
    a, b = graph.add_source("a", first), graph.add_source("b", second)
    graph.register_tool(
        "joined",
        (
            ToolInput("reference", Follow("b"), b),
            ToolInput("signal", Follow("a"), a, primary=True),
        ),
        {},
    )
    graph.apply_tool("joined", ConcatOperation(dim="scan", input_count=2))
    _finish_one(graph, jobs)
    graph.adopt_checkpoint("b", "updated", second * 2)
    graph.refresh("joined")
    ((request, run),) = jobs
    run()
    graph.finish_worker(request)
    current = graph.current_revision("joined")
    assert tuple(graph.revision(current).producer.revisions_by_slot().items()) == (
        ("data", a),
        ("other_0", "updated"),
    )
    np.testing.assert_array_equal(graph.data(current), [[1, 2], [6, 8]])


@patch.object(Calculation, "synchronous", False)
def test_refresh_rechecks_a_deferred_file_after_the_worker_reads_it(tmp_path):
    from erlab._provenance import FileVersion
    from erlab._provenance._operations import ArithmeticOperation

    path = tmp_path / "source.nc"
    graph, jobs = _worker_graph()
    data = xr.DataArray([1.0, 2.0], dims="x", name="scan")
    data.to_netcdf(path, engine="h5netcdf")
    with xr.open_dataarray(path, engine="h5netcdf", chunks={}) as source:
        key = graph.add_source("scan", source, backing=FileVersion.capture(path))
    graph.register_tool(
        "fit", (ToolInput("data", Follow("scan"), key, primary=True),), {}
    )
    graph.apply_tool("fit", ArithmeticOperation.from_scalar("*", 2))
    _finish_one(graph, jobs)
    first = graph.current_revision("fit")
    graph.set_checkpoint_stale("fit", stale=True)
    assert not graph.has_independent_checkpoint(key)
    assert graph.refresh("fit") is None
    ((request, run),) = jobs
    run()
    replacement = tmp_path / "replacement.nc"
    (data * 3).to_netcdf(replacement, engine="h5netcdf")
    replacement.replace(path)
    with pytest.raises(OSError, match="has changed"):
        graph.finish_worker(request)
    assert graph.current_revision("fit") == first
    assert graph.is_stale("fit")


@patch.object(Calculation, "synchronous", False)
def test_refresh_does_not_duplicate_a_staged_worker(file_graph):
    graph, path, _, reads = file_graph
    jobs = _file_calculations(file_graph, "first", "second")
    xr.DataArray([3, 6]).to_netcdf(path, engine="h5netcdf")
    graph.reload("view-first", additional=("view-second",))
    request, run = jobs.pop()
    run()
    graph.finish_worker(request)
    second, run = jobs.pop()
    graph.reload(f"view-{request.entry_id}")
    assert not jobs
    with pytest.raises(ValueError, match="refresh"):
        graph.clear_tool(request.entry_id)
    assert graph.pending_request(request.entry_id) is request
    graph.abort_tool(request)
    assert graph.pending_request(request.entry_id) is None
    assert not graph.request_current(second)
    assert len(reads) == 2


@pytest.mark.parametrize("action", ["open", "close", "edit"])
@patch.object(Calculation, "synchronous", False)
def test_reload_uses_current_sibling_views_when_publishing(file_graph, action):
    from erlab._provenance._operations import ArithmeticOperation, ConcatOperation

    graph, path, _, _ = file_graph
    jobs = _file_calculations(file_graph, "other")
    key = graph.current_revision("scan")
    graph.register_tool(
        "fit",
        (
            ToolInput(
                "data",
                Follow("scan"),
                key,
                primary=True,
                views=(("compare", "other_0"),),
            ),
        ),
        {},
    )
    graph.apply_tool("fit", ArithmeticOperation.from_scalar("*", 3))
    _finish_one(graph, jobs)

    def add_view():
        graph.submit_tool_output(
            "compare",
            graph.tool_output("fit", "compare"),
            (ConcatOperation(dim="run", input_count=2),),
        )

    if action != "open":
        add_view()
    xr.DataArray([3, 6]).to_netcdf(path, engine="h5netcdf")
    graph.reload("fit", additional=("other",))
    request, run = jobs.pop()
    assert request.entry_id == "fit"
    run()
    graph.finish_worker(request)
    second, run = jobs.pop()
    if action == "open":
        add_view()
    elif action == "close":
        graph.remove_entry("compare")
    else:
        graph.set_auto("compare", enabled=True)
    run()
    graph.finish_worker(second)
    assert graph.current_revision("fit") != "first"
    if action == "close":
        assert "compare" not in graph
    else:
        assert graph.entry("compare").auto == (action == "edit")
        assert graph.next_inputs("compare")[1] == (
            "other_0",
            graph.current_revision("scan"),
        )
        graph.refresh("compare")
        np.testing.assert_array_equal(
            graph.data(graph.current_revision("compare")), [[9, 18], [3, 6]]
        )


def test_reload_groups_wait_for_every_selected_prerequisite():
    graph = ProvenanceGraph()
    graph.declare_inputs("offset", (DeclaredInput(Follow("manual")),))
    graph.add_source("scan", xr.DataArray(1))
    graph.add_source("offset", xr.DataArray(2))
    graph.derive("left", Recipe.bind(Scale(2), Follow("scan")))
    graph.derive("right", Recipe.bind(Add(), Follow("scan"), other=Follow("offset")))
    # The first row alone is ready, but the shared file must be read once.
    first, second = graph.plan_reloads(("left", "right", "manual"))
    assert first.entries == ("manual",)
    assert second.entries == ("left", "right")
    assert second.prerequisites == {"manual"}
    assert not second.also_open

    # An intervening host action needs the first result before it can run.
    graph.derive("last", Recipe.bind(Add(), Follow("left"), other=Follow("right")))
    graph.declare_inputs("manual", (DeclaredInput(Follow("left")),))
    first, middle, last = graph.plan_reloads(("last", "right", "manual", "left"))
    assert first.entries == ("left",)
    assert middle.entries == ("manual",)
    assert middle.prerequisites == {"left"}
    assert last.entries == ("right", "last")
    assert last.prerequisites == {"manual", "left"}


def test_reload_groups_keep_independent_files_and_forks_separate():
    graph = ProvenanceGraph()
    for uid in ("scan", "independent"):
        graph.add_source(uid, xr.DataArray(1))
    graph.derive("first", Recipe.bind(Scale(2), Follow("scan")))
    graph.derive("next", Recipe.bind(Scale(3), Follow("first")))
    graph.derive("other", Recipe.bind(Scale(4), Follow("scan")))
    graph.derive("separate", Recipe.bind(Scale(5), Follow("independent")))
    shared, separate = graph.plan_reloads(("first", "separate", "other"))
    assert shared.entries == ("first", "other")
    assert shared.also_open == ("other",)
    assert separate.entries == ("separate",)
    (chain,) = graph.plan_reloads(("next", "first"))
    assert chain.entries == ("first", "next")
    assert not chain.also_open


@patch.object(Calculation, "synchronous", False)
def test_plan_checks_later_calculations_before_reading_files(file_graph):
    graph, _, _, reads = file_graph
    jobs = _file_calculations(file_graph, "left", "right")
    initial_reads = list(reads)
    graph.set_recalculate("right", enabled=False)
    assert graph.plan_update("view-right", command="reload").blocked == ("right",)
    assert not graph.plan_update("right", command="reload").blocked
    with pytest.raises(ValueError, match="run the calculation"):
        graph.reload("view-left", additional=("view-right",))
    assert not jobs
    assert reads == initial_reads
    graph.set_recalculate("right", enabled=True)
    assert graph.reload("view-left", additional=("view-right",)) is None
    ((request, _),) = jobs
    with pytest.raises(ValueError, match="refresh"):
        graph.clear_tool(request.entry_id)
    graph.abort_tool(request)


@patch.object(Calculation, "synchronous", False)
def test_worker_cannot_supply_a_different_report(file_graph, monkeypatch):
    graph, _, _, _ = file_graph
    jobs = _file_calculations(file_graph, "fit")
    previous = graph.entry("fit")
    graph.set_checkpoint_stale("fit", stale=True)
    original = Calculation.run

    def wrong_report(self, *args, **kwargs):
        return CalculationResult(original(self, *args, **kwargs).data, xr.Dataset())

    monkeypatch.setattr(Calculation, "run", wrong_report)
    assert graph.refresh("fit") is None
    ((request, run),) = jobs
    with pytest.raises(RuntimeError, match="not finished"):
        graph.finish_worker(request)
    run()
    with pytest.raises(ValueError, match="report"):
        graph.finish_worker(request)
    assert not graph.request_current(request)
    assert graph.current_revision("fit") == previous.revision_id
    assert graph.is_stale("fit")


@pytest.mark.parametrize("finish", ["commit", "cancel", "file_changed", "superseded"])
@patch.object(Calculation, "synchronous", False)
def test_reload_resumes_all_selected_views_after_shared_file_read(file_graph, finish):
    from erlab._provenance._document import GraphDocument

    graph, path, _, reads = file_graph
    jobs = _file_calculations(file_graph, "left", "right")
    initial = GraphDocument.capture(graph)
    revisions = graph.revision_ids
    latest = xr.DataArray([2, 4])
    latest.to_netcdf(path, engine="h5netcdf")
    published = set()
    assert (
        graph.reload("view-left", additional=("view-right",), reloaded_uids=published)
        is None
    )
    completed = set()
    for index in range(2):
        ((job, run),) = jobs
        jobs.clear()
        completed.add(job.entry_id)
        run()
        assert not published
        assert GraphDocument.capture(graph) == initial
        assert graph.revision_ids == revisions
        if index and finish != "commit":
            if finish == "file_changed":
                (latest * 4).to_netcdf(path, engine="h5netcdf")
                with pytest.raises(OSError, match="changed"):
                    graph.finish_worker(job)
            elif finish == "superseded":
                graph.set_auto("view-left", enabled=True)
                initial = GraphDocument.capture(graph)
                assert not graph.request_current(job)
            graph.abort_tool(job)
            assert not graph.request_current(job)
            assert not published
            assert GraphDocument.capture(graph) == initial
            assert graph.revision_ids == revisions
            return
        graph.finish_worker(job)
    assert completed == {"left", "right"}
    assert published == {"scan", "left", "right", "view-left", "view-right"}
    assert reads == [str(path)] * 2
    for uid in published:
        assert not graph.is_stale(uid)
    for name in ("left", "right"):
        xr.testing.assert_identical(
            graph.data(graph.current_revision(f"view-{name}")),
            (latest * 2).rename("view"),
        )


@pytest.mark.parametrize("destination", [None, {"scan": "independent"}])
@patch.object(Calculation, "synchronous", False)
def test_prompt_before_replacing_a_worker_input(file_graph, destination):
    from concurrent.futures import CancelledError

    from erlab._provenance._document import GraphDocument

    graph, path, _, _ = file_graph
    jobs = _file_calculations(file_graph, "fit")
    latest = xr.DataArray([2, 4])
    latest.to_netcdf(path, engine="h5netcdf")
    old = GraphDocument.capture(graph)

    def choose(updates, targets):
        assert targets == ("scan",)
        assert set(updates) == {"scan"}
        xr.testing.assert_identical(updates["scan"], latest)
        return destination

    if destination is None:
        with pytest.raises(CancelledError):
            graph.reload("view-fit", choose_destination=choose)
    else:
        assert graph.reload("view-fit", choose_destination=choose) is not None
        xr.testing.assert_identical(
            graph.data(graph.current_revision("independent")), latest
        )
        graph.remove_entry("independent")
    assert not jobs
    assert GraphDocument.capture(graph) == old


@pytest.mark.parametrize("incomplete", [False, True])
def test_open_as_new_requires_every_selected_result(file_graph, incomplete):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import ArithmeticOperation

    graph, path, load, _ = file_graph
    graph.derive("scan", load)
    for name in ("left", "right"):
        graph.derive(
            name, Recipe.bind(ArithmeticOperation.from_scalar("*", 2), Follow("scan"))
        )
    before = GraphDocument.capture(graph)
    xr.DataArray([4, 8]).to_netcdf(path, engine="h5netcdf")

    def choose(views, targets):
        assert set(views) == {"scan", "left", "right"}
        assert targets == ("left", "right")
        return {"left": "a"} if incomplete else {"left": "a", "right": "b"}

    if incomplete:
        with pytest.raises(ValueError, match="destination"):
            graph.reload("left", additional=("right",), choose_destination=choose)
        assert GraphDocument.capture(graph) == before
    else:
        graph.reload("left", additional=("right",), choose_destination=choose)
        for uid in ("a", "b"):
            xr.testing.assert_identical(
                graph.data(graph.current_revision(uid)), xr.DataArray([8, 16])
            )
            graph.remove_entry(uid)
        assert GraphDocument.capture(graph) == before


@pytest.mark.parametrize(
    ("first", "second"), [("view-fit", "direct"), ("direct", "view-fit")]
)
@patch.object(Calculation, "synchronous", False)
def test_reload_mixed_selection_decides_together(file_graph, first, second):
    from erlab._provenance._operations import ArithmeticOperation

    graph, path, _, _ = file_graph
    jobs = _file_calculations(file_graph, "fit")
    graph.derive(
        "direct", Recipe.bind(ArithmeticOperation.from_scalar("*", 3), Follow("scan"))
    )
    original = {uid: graph.current_revision(uid) for uid in graph.entry_ids}
    calibrated = xr.DataArray([3, 6], coords={"dim_0": [4, 5]})
    calibrated.to_netcdf(path, engine="h5netcdf")
    decisions = []

    def choose(views, targets):
        decisions.append((set(views), set(targets)))
        return {uid: "new-" + uid for uid in targets}

    graph.reload(first, additional=(second,), choose_destination=choose)
    while jobs:
        job, run = jobs.pop()
        run()
        graph.finish_worker(job)

    assert decisions == [({"scan", first, second}, {first, second})]
    assert all(graph.current_revision(uid) == rev for uid, rev in original.items())
    for uid, expected in (
        ("direct", calibrated * 3),
        ("view-fit", (calibrated * 2).rename("view")),
    ):
        xr.testing.assert_identical(
            graph.data(graph.current_revision("new-" + uid)), expected
        )


@pytest.mark.parametrize("closed", [False, True])
@patch.object(Calculation, "synchronous", False)
def test_open_after_worker_does_not_change_original_branch(file_graph, closed):
    from erlab._provenance._document import GraphDocument

    graph, path, _, reads = file_graph
    jobs = _file_calculations(file_graph, "fit")
    if closed:
        graph.remove_entry("scan")
    before = GraphDocument.capture(graph)
    published = set()
    reviewed = []

    def choose(updates, targets):
        assert targets == (("view-fit",) if "view-fit" in updates else ("scan",))
        reviewed.extend(updates)
        if "view-fit" in updates:
            return {"view-fit": "new"}
        return "replace"

    xr.DataArray([3, 6]).to_netcdf(path, engine="h5netcdf")
    assert (
        graph.reload("view-fit", choose_destination=choose, reloaded_uids=published)
        is None
    )
    (job, run) = jobs.pop()
    run()
    graph.finish_worker(job)
    assert published == {"new"}
    assert reviewed.count("view-fit") == 1
    assert reviewed.count("scan") == int(not closed)
    assert not graph.followed_entries("new")
    xr.testing.assert_identical(
        graph.data(graph.current_revision("new")), xr.DataArray([6, 12], name="view")
    )
    xr.DataArray([4, 8]).to_netcdf(path, engine="h5netcdf")
    graph.reload("new")
    while jobs:
        request, calculate = jobs.pop()
        calculate()
        graph.finish_worker(request)
    xr.testing.assert_identical(
        graph.data(graph.current_revision("new")), xr.DataArray([8, 16], name="view")
    )
    graph.remove_entry("new")
    assert GraphDocument.capture(graph) == before
    assert reads == [str(path)] * 3


@pytest.mark.parametrize("closed", [False, True])
@patch.object(Calculation, "synchronous", False)
def test_worker_reload_keeps_prerequisites_private_until_acceptance(file_graph, closed):
    from erlab._provenance._document import GraphDocument

    graph, path, load, reads = file_graph
    jobs = _file_calculations(file_graph, "fit")
    if closed:
        graph.remove_entry("scan")
    previous = GraphDocument.capture(graph)
    initial_ids = graph.revision_ids
    assert graph.plan_update("view-fit", command="reload").file_loads == (load,)

    def reload(value):
        scan = xr.DataArray([value, 2 * value])
        scan.to_netcdf(path, engine="h5netcdf")
        assert graph.reload("view-fit") is None
        assert GraphDocument.capture(graph) == previous
        assert graph.revision_ids == initial_ids
        ((job, run),) = jobs
        jobs.clear()
        run()
        return job

    cancelled = reload(2)
    graph.abort_tool(cancelled)
    assert GraphDocument.capture(graph) == previous
    superseded = reload(3)
    xr.DataArray([4, 8]).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(OSError, match="has changed"):
        graph.finish_worker(superseded)
    graph.abort_tool(superseded)
    assert GraphDocument.capture(graph) == previous
    job = reload(5)
    graph.finish_worker(job)
    result = xr.DataArray([10, 20])
    assert not graph.is_stale("fit")
    assert not graph.is_stale("view-fit")
    assert graph.current_revision("fit") not in initial_ids
    used = graph.entry("fit").tracked_inputs[0]
    if not closed:
        assert graph.current_revision("scan") == used.revision_id
    xr.testing.assert_identical(
        graph.checkpoint_snapshot(used.revision_id), result // 2
    )
    xr.testing.assert_identical(
        graph.data(graph.current_revision("view-fit")), result.rename("view")
    )
    assert reads == [str(path)] * 4


@pytest.mark.parametrize("choice", ["replace", "new", "cancel", "file_changed"])
@patch.object(Calculation, "synchronous", False)
def test_review_resolved_views_together_after_both_workers(
    file_graph, choice, monkeypatch
):
    from erlab._provenance import _graph
    from erlab._provenance._document import GraphDocument

    graph, path, _, reads = file_graph
    jobs = _file_calculations(file_graph, "left", "right")
    before = GraphDocument.capture(graph)
    reviewed = []
    published = set()
    destinations = {"view-left": "a", "view-right": "b"}
    updated = xr.DataArray([3, 4, 5])
    updated.to_netcdf(path, engine="h5netcdf")
    publications = []

    class Publication(_graph._Publication):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            publications.append(self.entries)

    monkeypatch.setattr(_graph, "_Publication", Publication)

    def choose(views, targets):
        assert not publications
        reviewed.append(set(views))
        assert GraphDocument.capture(graph) == before
        if "scan" in views:
            assert targets == ("scan",)
            return "replace"
        assert targets == tuple(destinations)
        if choice == "file_changed":
            (updated * 2).to_netcdf(path, engine="h5netcdf")
        if choice == "new":
            return destinations
        return None if choice == "cancel" else "replace"

    assert (
        graph.reload(
            "view-left",
            additional=("view-right",),
            choose_destination=choose,
            reloaded_uids=published,
        )
        is None
    )
    for i in range(2):
        assert reviewed == [{"scan"}]
        ((request, run),) = jobs
        jobs.clear()
        run()
        if i == 1 and choice == "file_changed":
            with pytest.raises(OSError, match="changed"):
                graph.finish_worker(request)
        else:
            graph.finish_worker(request)
    assert reviewed == [{"scan"}, set(destinations)]
    assert reads == [str(path)] * 2
    if choice in ("new", "replace"):
        results = set(destinations.values()) if choice == "new" else set(destinations)
        assert published == (results if choice == "new" else set(graph.entry_ids))
        (entries,) = publications
        assert entries.keys() == published
        for uid in results:
            xr.testing.assert_identical(
                graph.data(graph.current_revision(uid)), (updated * 2).rename("view")
            )
            if choice == "new":
                graph.remove_entry(uid)
    else:
        assert not publications
        assert not published
    if choice != "replace":
        assert GraphDocument.capture(graph) == before


@patch.object(Calculation, "synchronous", False)
def test_refresh_waits_for_one_fit_and_resumes_only_requested_views():
    from erlab._provenance._operations import ArithmeticOperation, RenameOperation

    callbacks = []
    graph, jobs = _worker_graph(schedule_update=callbacks.append)
    raw = graph.add_source("scan", xr.DataArray(1))
    graph.register_tool(
        "fit", (ToolInput("data", Follow("scan"), raw, primary=True),), {}
    )
    graph.apply_tool("fit", ArithmeticOperation.from_scalar("*", 3))
    _finish_one(graph, jobs)
    accepted = graph.current_revision("fit")
    for name in ("requested", "second", "other"):
        graph.derive(name, Recipe.bind(RenameOperation(name=name), Follow("fit")))
    graph.adopt_checkpoint("scan", "new", xr.DataArray(2))
    assert graph.refresh("other") is None
    ((cancelled, _),) = jobs
    graph.abort_tool(cancelled)
    assert not graph.request_current(cancelled)
    assert graph.refresh("requested") is None
    assert graph.refresh("second") is None
    # A separate editor request cannot discard the planned inputs or
    # the requirement to produce a result for the two waiting views.
    with pytest.raises(ValueError, match="refresh"):
        graph.clear_tool("fit")
    assert len(jobs) == 2
    request, run = jobs[-1]
    assert request.inputs[0].revision_id == "new"
    assert graph.current_revision("fit") == accepted
    run()
    graph.finish_worker(request)
    assert not callbacks  # Manual updates finish without scheduling Auto.
    for name in ("requested", "second"):
        assert not graph.is_stale(name)
        assert graph.data(graph.current_revision(name)).item() == 6
    assert graph.is_stale("other")
    assert graph.data(graph.current_revision("other")).item() == 3


def test_editor_tracks_an_input_before_its_first_run():
    from erlab._provenance._operations import RenameOperation

    graph, jobs = _worker_graph()
    raw = graph.add_source("source", xr.DataArray(1))
    graph.register_tool(
        "editor", (ToolInput("data", Follow("source"), raw, primary=True),), {}
    )
    assert not graph.tool_result_revisions("editor")
    assert graph.followed_entries("editor") == {"source"}
    with pytest.raises(ValueError, match="no result"):
        graph.derive("output", Recipe.bind(Scale(2), Follow("editor")))
    graph.set_display_operation("source", RenameOperation(name="filtered"))
    assert graph.is_stale("editor")
    graph.set_checkpoint_stale("editor", stale=False)
    assert graph.is_stale("editor")
    graph.set_display_operation("source", None)
    assert not graph.is_stale("editor")
    assert not graph.tool_result_revisions("editor")

    graph.adopt_checkpoint("source", "second", xr.DataArray(2))
    with pytest.raises(ValueError, match="already exists"):
        graph.register_tool(
            "editor", (ToolInput("data", Follow("source"), "second", primary=True),), {}
        )
    assert graph.is_stale("editor")
    assert graph.refresh("editor") == "second"
    assert not jobs
    assert not graph.is_stale("editor")
    assert not graph.tool_result_revisions("editor")
    assert raw not in graph.checkpoint_ids


def test_new_input_skips_history_of_stale_followers(graph, monkeypatch):
    from erlab._provenance._operations import RenameOperation

    graph.add_source("scan", xr.DataArray(1))
    graph.submit(
        {"cut": Recipe.bind(RenameOperation(name="first"), Follow("scan"))},
        then={"cut": (*(RenameOperation(name=f"step{i}") for i in range(32)),)},
    )
    graph.adopt_checkpoint("scan", "new", xr.DataArray(2))
    assert graph.is_stale("cut")

    def unexpected(*args, **kwargs):
        pytest.fail("Publishing a new input walked the history of a stale result")

    with monkeypatch.context() as patch:
        patch.setattr(graph, "_earlier_recipe", unexpected)
        graph.adopt_checkpoint("scan", "latest", xr.DataArray(3))
    assert graph.is_stale("cut")
    assert graph.data(graph.refresh("cut")).item() == 3


@pytest.mark.parametrize("action", ["clear_filter", "delete_filter", "revert_step"])
def test_reverting_an_input_reconciles_only_affected_followers(graph, action):
    from erlab._provenance import HistoryChange

    graph.add_source("raw", xr.DataArray(1))
    scan = graph.derive("scan", Recipe.bind(Scale(3), Follow("raw")))
    graph.add_source("grid", xr.DataArray(2))
    first = graph.derive("cut", Recipe.bind(Scale(2), Follow("scan")))
    last = graph.derive("result", Recipe.bind(Scale(3), Follow("cut")))
    graph.derive("other", Recipe.bind(Add(), Follow("cut"), other=Follow("grid")))

    if action == "revert_step":
        graph.replace("scan", Recipe.bind(Scale(4), Follow("scan")))
    else:
        graph.set_display_operation("scan", Scale(4))
    assert all(graph.is_stale(uid) for uid in ("cut", "result", "other"))
    graph.set_display_operation("grid", Scale(5))
    if action == "revert_step":
        graph.change_history([HistoryChange("scan", scan, "revert")])
    elif action == "delete_filter":
        key = graph.filtered_checkpoint_id("scan")
        graph.change_history([HistoryChange("scan", key, "delete")])
    else:
        graph.set_display_operation("scan", None)
    assert graph.current_revision("scan") == scan
    assert not graph.is_stale("cut")
    assert not graph.is_stale("result")
    assert graph.is_stale("other")
    assert graph.current_revision("cut") == first
    assert graph.current_revision("result") == last
    graph.set_display_operation("grid", None)
    assert not graph.is_stale("other")


def _angle_scan():
    return xr.DataArray(
        np.arange(1.0, 65.0).reshape(8, 8),
        dims=("alpha", "eV"),
        coords={
            "alpha": np.linspace(-4, 4, 8),
            "eV": np.linspace(-0.3, 0.3, 8),
            "beta": 0.0,
            "hv": 21.2,
            "xi": 0.0,
        },
        attrs={"configuration": 1, "analyzer_work_function": 4.7},
    )


def _conversion(scan, work_function=4.7, *, hv=None, dx=0.02):
    from erlab._provenance._kspace_conversion import kspace_conversion_operations

    return kspace_conversion_operations(
        scan,
        target_configuration=1,
        work_function=work_function,
        inner_potential=None,
        normal_emission=(0.0, 0.0),
        delta=0.0,
        bounds={"kx": (-0.08, 0.08)},
        resolution={"kx": dx},
        input_coordinates=None if hv is None else {"hv": hv},
        force_scalars=False,
    )


def _converted(scan, steps):
    for step in steps:
        scan = step.apply(scan)
    return scan


def _change_conversion(steps):
    from erlab._provenance._kspace_conversion import KspaceConversionEdit

    return KspaceConversionEdit.capture(
        steps, fields=("kspace_work_function", "coord:hv")
    )


@pytest.mark.parametrize("action", ["edit", "submit", "publish", "clear"])
def test_tool_edits_cannot_replace_operations(graph, action):
    from erlab._provenance._operations import FillNaOperation, RenameOperation

    class Replacement:
        def apply(self, group):
            return (RenameOperation(name="overwritten"),)

    graph.add_source("editor", xr.DataArray([np.nan, 2.0]))
    binding = graph.tool_output("editor", "cleaned")
    graph.derive("result", Recipe.bind(FillNaOperation(value=0.0), binding))
    before = graph.entry("result")
    if action == "edit":
        with pytest.raises(TypeError, match="edit"):
            graph.update_tool_output(binding, Replacement())
    elif action == "submit":
        with pytest.raises(ValueError, match="calculation"):
            graph.submit_tool_output(
                "result",
                binding,
                (RenameOperation(name="wrong"),),
                replace_existing=True,
            )
    elif action == "publish":
        with pytest.raises(ValueError, match="already exists"):
            graph.register_tool("result", (), {})
    else:
        with pytest.raises(ValueError, match="calculation"):
            graph.clear_tool("result")
    assert graph.entry("result") == before
    assert not graph.is_stale("result")


def test_grid_edit_keeps_the_recorded_order_of_angle_calibration(graph):
    from erlab._provenance._kspace_conversion import (
        KspaceConversionEdit,
        stamp_kspace_conversion_groups,
    )
    from erlab._provenance._model import strip_operation_groups
    from erlab._provenance._operations import AssignScalarCoordOperation

    scan = _angle_scan()
    normal, convert = strip_operation_groups(_conversion(scan))
    # A console calculation can change xi after establishing the offsets.
    xi = AssignScalarCoordOperation(coord_name="xi", value=1.0)
    steps = stamp_kspace_conversion_groups((normal, xi, convert))
    graph.add_source("editor", scan)
    binding = graph.tool_output("editor", "converted")
    graph.submit_tool_output("view", binding, steps)
    edited = _conversion(scan, dx=0.03)
    graph.update_tool_output(
        binding, KspaceConversionEdit.capture(edited, fields=("resolution",))
    )
    expected = _converted(scan, (normal, xi, edited[-1]))
    xr.testing.assert_identical(graph.data(graph.refresh("view")), expected)

    changes = graph.update_tool_output(
        binding, KspaceConversionEdit.capture(edited, fields=("coord:xi",))
    )
    without_xi = graph.data(graph.refresh("view"))
    redo = graph.revert_tool_edits(changes)
    xr.testing.assert_identical(graph.data(graph.refresh("view")), expected)
    graph.revert_tool_edits(redo)
    xr.testing.assert_identical(graph.data(graph.refresh("view")), without_xi)


@pytest.mark.parametrize(
    ("fields", "angle", "offset"),
    [
        (("alpha", "alpha_scale"), 2.2, -2.75),
        (("alpha_scale", "alpha"), 2.2, -2.75),
        (("alpha", "alpha_scale"), 1.5, -1.875),
        (("alpha_scale",), 2.2, -1.68),
    ],
)
def test_conversion_undo_restores_the_exact_normal_and_scale(
    graph, fields, angle, offset
):
    from erlab._provenance._kspace_conversion import (
        KspaceConversionEdit,
        stamp_kspace_conversion_groups,
    )
    from erlab._provenance._model import strip_operation_groups

    scan = _angle_scan()
    normal, convert = strip_operation_groups(_conversion(scan))

    def calibration(angle, scale):
        step = normal.model_copy(update={"alpha": angle, "alpha_scale": scale})
        return stamp_kspace_conversion_groups((step, convert))

    graph.add_source("editor", scan)
    link = graph.tool_output("editor", "converted")
    graph.submit_tool_output("view", link, calibration(1.5, 1.12))
    before = graph.data(graph.current_revision("view"))
    edit = KspaceConversionEdit.capture(calibration(angle, 1.25), fields=fields)
    changes = graph.update_tool_output(link, edit)
    after = graph.data(graph.refresh("view"))
    assert after.attrs["xi_offset"] == pytest.approx(offset)
    redo = graph.revert_tool_edits(changes)
    xr.testing.assert_identical(graph.data(graph.refresh("view")), before)
    graph.revert_tool_edits(redo)
    xr.testing.assert_identical(graph.data(graph.refresh("view")), after)


def test_edit_one_momentum_axis_preserves_automatic_sampling():
    from erlab._provenance._kspace_conversion import KspaceConversionEdit

    # History uses automatic bounds and sampling. The editor has custom values
    # for both axes and submits only the kx edits.
    steps = _conversion(_angle_scan())
    first, final = steps[:-1], steps[-1]
    original = (*first, final.model_copy(update={"bounds": None, "resolution": None}))
    editor = (
        *first,
        final.model_copy(
            update={
                "bounds": {"kx": (-0.09, 0.08), "ky": (-0.12, 0.12)},
                "resolution": {"kx": 0.04, "ky": 0.01},
            }
        ),
    )
    bound = KspaceConversionEdit.capture(editor, fields=("bounds",), axis="kx", limit=0)
    resolution = KspaceConversionEdit.capture(editor, fields=("resolution",), axis="kx")
    updated = resolution.apply(bound.apply(original))[-1]
    assert updated.bounds == {"kx": (-0.09, 0.08)}
    assert updated.resolution == {"kx": 0.04}


def test_conversion_edit_cannot_inject_an_unrelated_step(graph):
    from erlab._provenance._kspace_conversion import KspaceConversionEdit
    from erlab._provenance._operations import RenameOperation

    scan = _angle_scan()
    graph.add_source("editor", scan)
    binding = graph.tool_output("editor", "converted")
    graph.submit_tool_output("result", binding, _conversion(scan))
    before = graph.entry("result")
    edit = KspaceConversionEdit({"kspace_work_function": RenameOperation(name="wrong")})
    with pytest.raises(ValueError, match="conversion"):
        graph.update_tool_output(binding, edit)
    assert graph.entry("result") == before
    assert not graph.is_stale("result")


def test_output_history_targets_only_the_original_links(graph):
    from erlab._provenance._kspace_conversion import KspaceConversionEdit
    from erlab._provenance._operations import RenameOperation

    scan = _angle_scan()
    graph.add_source("editor", scan)
    link = graph.tool_output("editor", "converted")
    for key in ("old", "detached", "closed"):
        graph.submit_tool_output(key, link, _conversion(scan))
    graph.replace("old", Recipe.bind(RenameOperation(name="view"), Follow("old")))
    changes = graph.update_tool_output(
        link, _change_conversion(_conversion(scan, 4.2, hv=62.0))
    )
    graph.remove_entry("closed")
    _replace_source(graph, "detached", "unrelated", scan)
    graph.submit_tool_output("new", link, _conversion(scan, 4.2, hv=62.0))
    # Leave a separate, pending resolution edit on both remaining conversions.
    graph.update_tool_output(
        link,
        KspaceConversionEdit.capture(
            _conversion(scan, dx=0.04), fields=("resolution",)
        ),
    )
    redo = graph.revert_tool_edits(changes)
    xr.testing.assert_identical(
        graph.data(graph.refresh("old")),
        _converted(scan, _conversion(scan, dx=0.04)).rename("view"),
    )
    xr.testing.assert_identical(
        graph.data(graph.refresh("new")),
        _converted(scan, _conversion(scan, 4.2, hv=62.0, dx=0.04)),
    )
    assert graph.current_revision("detached") == "unrelated"
    graph.revert_tool_edits(redo)
    xr.testing.assert_identical(
        graph.data(graph.refresh("old")),
        _converted(scan, _conversion(scan, 4.2, hv=62.0, dx=0.04)).rename("view"),
    )
    assert not graph.is_stale("new")


@pytest.mark.parametrize("independent", [4.5, 4.2, 4.7])
def test_undo_preserves_a_later_change_to_one_of_two_settings(graph, independent):
    from erlab._provenance._kspace_conversion import KspaceConversionEdit

    scan = _angle_scan()
    graph.add_source("editor", scan)
    link = graph.tool_output("editor", "converted")
    graph.submit_tool_output("cut", link, _conversion(scan))
    changes = graph.update_tool_output(
        link, _change_conversion(_conversion(scan, 4.2, hv=62.0))
    )
    changes += graph.update_tool_output(
        link, _change_conversion(_conversion(scan, 4.3, hv=62.0))
    )
    # A later change can select even the initial or an intermediate value.
    graph.update_tool_output(
        link,
        KspaceConversionEdit.capture(
            _conversion(scan, independent), fields=("kspace_work_function",)
        ),
    )
    redo = graph.revert_tool_edits(changes)
    xr.testing.assert_identical(
        graph.data(graph.refresh("cut")),
        _converted(scan, _conversion(scan, independent)),
    )
    graph.revert_tool_edits(redo)
    xr.testing.assert_identical(
        graph.data(graph.refresh("cut")),
        _converted(scan, _conversion(scan, independent, hv=62.0)),
    )


def test_reverting_a_tool_edit_cancels_only_obsolete_auto_work():

    callbacks = []
    graph = ProvenanceGraph(schedule_update=callbacks.append)
    raw = _angle_scan()
    graph.add_source("editor", raw)
    binding = graph.tool_output("editor", "converted")
    original = _conversion(raw)
    changed = _change_conversion(_conversion(raw, 4.1))
    for name in ("left", "right"):
        graph.submit_tool_output(name, binding, original)
    key = graph.derive(
        "sum", Recipe.bind(Add(), Follow("left"), other=Follow("right")), auto=True
    )
    graph.update_tool_output(binding, changed)
    assert graph.is_stale("sum")
    graph.update_tool_output(binding, _change_conversion(original))
    assert not graph.is_stale("sum")
    callbacks.pop()()
    assert graph.current_revision("sum") == key
    assert not callbacks

    graph.set_checkpoint_stale("editor", stale=True)
    graph.update_tool_output(binding, changed)
    graph.set_checkpoint_stale("editor", stale=False)
    assert graph.is_stale("left")
    assert graph.is_stale("sum")
    graph.update_tool_output(binding, _change_conversion(original))
    assert not graph.is_stale("sum")


def test_auto_coalesces_updates_and_waits_for_auto_off_prerequisites():
    callbacks = []
    calls = []

    class Count(Scale):
        def apply(self, data):
            calls.append(self.factor)
            return super().apply(data)

    graph = ProvenanceGraph(schedule_update=callbacks.append)
    graph.add_source("A", xr.DataArray(1))
    b0 = graph.derive("B", Recipe.bind(Count(2), Follow("A")), auto=True)
    c0 = graph.derive("C", Recipe.bind(Count(3), Follow("B")), auto=True)
    graph.derive("D", Recipe.bind(Count(4), Follow("B")), auto=True)
    graph.derive("E", Recipe.bind(Add(), Follow("C"), other=Follow("D")), auto=True)
    calls.clear()

    graph.replace("A", Recipe.bind(Scale(10), Follow("A")))
    graph.replace("A", Recipe.bind(Scale(2), Follow("A")))
    assert len(callbacks) == 1
    assert not calls
    assert graph.entry("B").revision_id == b0
    graph.set_auto("B", enabled=False)
    callbacks.pop()()
    assert graph.entry("B").revision_id == b0
    assert graph.entry("C").revision_id == c0
    assert graph.is_stale("E")
    assert graph.auto_blockers("C") == {"B"}
    assert not calls
    assert not callbacks

    # Explicit Refresh of B makes its Auto-enabled followers eligible.
    graph.refresh("B")
    assert len(callbacks) == 1
    callbacks.pop()()
    assert not callbacks
    assert sorted(calls) == [2, 3, 4]
    xr.testing.assert_identical(
        graph.data(graph.entry("E").revision_id), xr.DataArray(280)
    )
    assert not graph.is_stale("E")


def test_refresh_resolves_a_stale_host_checkpoint_once_for_both_roles(
    graph, monkeypatch
):
    from erlab._provenance import Pin

    reads = []
    evaluate = graph._read_program

    def read(result, key, step, inputs):
        reads.append(key)
        return evaluate(result, key, step, inputs)

    monkeypatch.setattr(graph, "_read_program", read)
    graph.add_source("scan", xr.DataArray(2))
    old = graph.add_source("window", xr.DataArray(1))
    _declare_scale(graph, "window", "scan", 2)
    graph.set_display_operation("window", Scale(3))
    graph.derive(
        "live",
        Recipe.bind(Add(), Follow("window", "source"), other=Follow("window")),
    )
    graph.derive("pinned", Recipe.bind(Scale(2), Pin(old)))
    graph.set_checkpoint_stale("window", stale=True)

    plan = graph.plan_update("live", command="refresh")
    assert plan.entries == ("window", "live")
    assert plan.current_inputs == (("scan", graph.current_revision("scan")),)
    assert graph.data(graph.refresh("pinned")).item() == 2
    assert not reads
    key = graph.refresh("live")
    source = graph.source_revision("window")
    displayed = graph.current_revision("window")
    assert reads == [source]
    assert not graph.has_recipe("window")
    assert not graph.is_stale("window")
    assert graph.data(source).item() == 4
    assert graph.data(displayed).item() == 12
    assert tuple(graph.revision(key).producer.revisions_by_slot().items()) == (
        ("data", source),
        ("other", displayed),
    )
    assert graph.data(key).item() == 16


@pytest.mark.parametrize("command", ["refresh", "reload"])
def test_stale_checkpoint_requires_an_update_before_use(graph, command):
    original = graph.add_source("legacy", xr.DataArray(2))
    output = graph.derive("result", Recipe.bind(Scale(3), Follow("legacy")))
    graph.set_checkpoint_stale("legacy", stale=True)
    with pytest.raises(ValueError, match="Update") as error:
        getattr(graph, command)("result")
    # The entry ID belongs in the traceback, outside the message shown in the UI.
    assert "legacy" not in str(error.value)
    assert any("legacy" in note for note in error.value.__notes__)
    assert graph.revision_ids == {original, output}
    assert graph.current_revision("legacy") == original
    assert graph.current_revision("result") == output
    assert graph.is_stale("legacy")
    assert graph.is_stale("result")


@pytest.mark.parametrize("failure", ["checkpoint", "result", "install"])
def test_refresh_discards_all_staged_updates_on_failure(failure, monkeypatch):
    from contextlib import contextmanager

    from erlab._provenance._model import ToolProvenanceSpec

    apply = ToolProvenanceSpec.apply
    fail = None

    def evaluate(self, data, **kwargs):
        assert data.item() == 8
        if fail == "checkpoint":
            raise ValueError("failed checkpoint")
        return apply(self, data, **kwargs)

    monkeypatch.setattr(ToolProvenanceSpec, "apply", evaluate)

    class FinalScale(Scale):
        def apply(self, data):
            if fail == "result":
                raise ValueError("failed result")
            return super().apply(data)

    @contextmanager
    def install(updates):
        if fail == "install":
            assert {update.entry_id for update in updates} == {
                "doubled",
                "legacy",
                "result",
            }
            raise ValueError("failed install")
        yield Installation()

    graph = ProvenanceGraph(install=install)
    graph.add_source("scan", xr.DataArray(1))
    graph.derive("doubled", Recipe.bind(Scale(2), Follow("scan")))
    graph.add_source("legacy", xr.DataArray(6))
    _declare_scale(graph, "legacy", "doubled", 3)
    graph.derive("result", Recipe.bind(FinalScale(5), Follow("legacy")))
    graph.adopt_checkpoint("scan", "changed", xr.DataArray(4))
    graph.set_checkpoint_stale("legacy", stale=True)
    before = {
        uid: graph.current_revision(uid) for uid in ("doubled", "legacy", "result")
    }
    revisions = graph.revision_ids
    fail = failure
    with pytest.raises(ValueError, match=f"failed {failure}"):
        graph.refresh("result")
    assert graph.revision_ids == revisions
    for uid, old in before.items():
        assert graph.current_revision(uid) == old
        assert graph.is_stale(uid)

    fail = None
    assert graph.data(graph.refresh("result")).item() == 120
    assert graph.data(graph.current_revision("legacy")).item() == 24
    for uid in before:
        assert not graph.is_stale(uid)


@pytest.mark.parametrize("changed", [False, True])
def test_closing_stale_prerequisite_resumes_auto_with_remaining_inputs(changed):
    callbacks = []
    graph = ProvenanceGraph(schedule_update=callbacks.append)
    graph.add_source("A", xr.DataArray(1))
    graph.add_source("D", xr.DataArray(10))
    b = graph.derive("B", Recipe.bind(Scale(2), Follow("A")))
    c = graph.derive("C", Recipe.bind(Add(), Follow("B"), other=Follow("D")), auto=True)
    graph.replace("A", Recipe.bind(Scale(2), Follow("A")))
    if changed:
        d = graph.replace("D", Recipe.bind(Scale(2), Follow("D")))
    callbacks.pop()()
    assert graph.current_revision("C") == c
    assert graph.auto_blockers("C") == {"B"}
    assert not callbacks

    graph.remove_entry("B")
    assert not graph.auto_blockers("C")
    if not changed:
        assert not graph.is_stale("C")
        assert not callbacks
        assert graph.current_revision("C") == c
        return
    callbacks.pop()()
    updated = graph.current_revision("C")
    assert tuple(graph.revision(updated).producer.revisions_by_slot().items()) == (
        ("data", b),
        ("other", d),
    )
    xr.testing.assert_identical(graph.data(updated), xr.DataArray(22))
    assert not graph.is_stale("C")


def test_auto_failure_is_isolated_and_retried_on_next_change(graph):
    from erlab._provenance._operations import RenameOperation

    attempts = []

    class FailOnTwo(Scale):
        def apply(self, data):
            attempts.append(data.item())
            if data.item() == 2:
                raise ValueError("input equals two")
            return super().apply(data)

    graph.add_source("A", xr.DataArray(1))
    b0 = graph.derive("B", Recipe.bind(FailOnTwo(2), Follow("A")), auto=True)
    c0 = graph.derive("C", Recipe.bind(Scale(3), Follow("B")), auto=True)
    d0 = graph.derive("D", Recipe.bind(Scale(4), Follow("A")), auto=True)
    a1 = graph.replace("A", Recipe.bind(Scale(2), Follow("A")))
    assert graph.entry("A").revision_id == a1
    assert graph.entry("B").revision_id == b0
    assert graph.entry("C").revision_id == c0
    assert graph.is_stale("B")
    assert graph.is_stale("C")
    assert graph.entry("D").revision_id != d0
    assert graph.auto_error("B") == "input equals two"
    graph.rename("B", RenameOperation(name="cut"))
    assert attempts == [1, 2]
    assert graph.source_state("B") == "unavailable"
    graph.replace("A", Recipe.bind(Scale(2), Follow("A")))
    assert graph.auto_error("B") is None
    assert not graph.is_stale("C")
    xr.testing.assert_identical(
        graph.data(graph.entry("C").revision_id), xr.DataArray(24, name="cut")
    )


def test_full_code_uses_recorded_inputs_and_verified_file_or_checkpoint(file_graph):
    from erlab._provenance import FileVersion
    from erlab._provenance._operations import ConcatOperation, IselOperation
    from erlab._provenance._replay import ReplayGraphError

    graph, path, load, reads = file_graph
    f0 = "original"
    graph.adopt_checkpoint(
        "F",
        f0,
        xr.load_dataarray(path, **load.call.kwargs),
        file_load=load,
        backing=FileVersion.capture(path),
    )
    a0 = graph.add_source("A", xr.DataArray([10, 20]))
    b0 = graph.derive(
        "B",
        Recipe.bind(
            ConcatOperation(dim="scan", input_count=3),
            Follow("F"),
            other_0=Follow("A"),
            other_1=Follow("F"),
        ),
    )
    c0 = graph.derive("C", Recipe.bind(IselOperation(kwargs={"dim_0": 1}), Follow("B")))
    graph.set_recipe("C", Recipe.bind(IselOperation(kwargs={"dim_0": 0}), Follow("B")))
    graph.replace(
        "B", Recipe.bind(IselOperation(kwargs={"scan": slice(1, None)}), Follow("B"))
    )
    assert graph.is_stale("C")
    assert [node.revision_id for node in graph.recorded_lineage(c0)] == [f0, a0, b0, c0]

    code = _emit_recorded_lineage(
        graph.recorded_lineage(c0),
        output_name="cut",
        source_names={a0: "sample"},
    )
    namespace = {"sample": graph.data(a0)}
    exec(code, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["cut"], graph.data(c0))
    assert not reads

    xr.DataArray([100, 200]).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(OSError, match="has changed"):
        exec(code, {"sample": graph.data(a0)})  # noqa: S102
    with pytest.raises(ReplayGraphError, match=f0):
        _emit_recorded_lineage(
            graph.recorded_lineage(c0),
            output_name="cut",
            source_names={a0: "sample"},
        )
    # The historical Python still works when the original file is gone.
    path.unlink()
    with pytest.raises(OSError, match="unavailable"):
        exec(code, {"sample": graph.data(a0)})  # noqa: S102
    with pytest.raises(ReplayGraphError, match=f0):
        _emit_recorded_lineage(
            graph.recorded_lineage(c0),
            output_name="cut",
            source_names={a0: "sample"},
        )
    code = _emit_recorded_lineage(
        graph.recorded_lineage(c0),
        output_name="cut",
        source_names={a0: "sample", f0: "original_scan"},
    )
    namespace = {"sample": graph.data(a0), "original_scan": graph.data(f0)}
    exec(code, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["cut"], graph.data(c0))
    assert graph.entry("C").revision_id == c0


def test_full_code_requires_unambiguous_checkpoint_names(graph):
    from erlab._provenance._replay import ReplayGraphError

    a = graph.add_source("A", xr.DataArray(1))
    b = graph.add_source("B", xr.DataArray(2))
    c = graph.derive("C", Recipe.bind(Add(), Follow("A"), other=Follow("B")))
    with pytest.raises(ValueError, match="Distinct revisions"):
        _emit_recorded_lineage(
            graph.recorded_lineage(c),
            output_name="result",
            source_names={a: "data", b: "data"},
        )
    with pytest.raises(ValueError, match="Distinct revisions"):
        _emit_recorded_lineage(
            graph.recorded_lineage(c),
            output_name="result",
            source_names={a: "mu", b: "\N{FULLWIDTH LATIN SMALL LETTER M}u"},
        )
    with pytest.raises(ValueError, match="recorded origins"):
        _emit_recorded_lineage(
            graph.recorded_lineage(c), output_name="result", source_names={c: "result"}
        )
    with pytest.raises(ReplayGraphError, match=a):
        _emit_recorded_lineage(graph.recorded_lineage(a), output_name="result")
    code = _emit_recorded_lineage(
        graph.recorded_lineage(a), output_name="result", source_names={a: "source"}
    )
    namespace = {"source": graph.data(a)}
    exec(code, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["result"], graph.data(a))


@pytest.mark.parametrize("scheduler", ["default", "inline", "deferred"])
@pytest.mark.parametrize("fail_on_obsolete", [False, True])
def test_auto_keeps_latest_input_after_repeated_supersession(
    scheduler, fail_on_obsolete
):
    callbacks = []
    schedule = {
        "default": None,
        "inline": lambda callback: callback(),
        "deferred": callbacks.append,
    }
    graph = ProvenanceGraph(schedule_update=schedule[scheduler])
    updates = 0
    evaluated = []

    class UpdateSource(Scale):
        def apply(self, data):
            nonlocal updates
            evaluated.append(data.item())
            if updates:
                updates -= 1
                graph.replace("A", Recipe.bind(Scale(2), Follow("A")))
                if fail_on_obsolete:
                    raise ValueError("failed on obsolete input")
            return super().apply(data)

    graph.add_source("A", xr.DataArray(1))
    b0 = graph.derive("B", Recipe.bind(UpdateSource(3), Follow("A")), auto=True)
    updates = 3
    graph.replace("A", Recipe.bind(Scale(5), Follow("A")))
    if scheduler == "deferred":
        for value in [5, 10, 20]:
            assert len(callbacks) == 1
            callbacks.pop()()
            assert evaluated[-1] == value
            assert graph.entry("B").revision_id == b0
            assert graph.auto_error("B") is None
        assert len(callbacks) == 1
        callbacks.pop()()
        assert not callbacks
    a = graph.entry("A").revision_id
    b = graph.entry("B").revision_id
    assert graph.revision(b).producer.revisions_by_slot() == {"data": a}
    xr.testing.assert_identical(graph.data(b), xr.DataArray(120))
    assert evaluated == [1, 5, 10, 20, 40]
    assert graph.auto_error("B") is None
    assert not graph.is_stale("B")


def test_scheduling_failure_preserves_source_and_allows_retry():
    def schedule(callback):
        if fail:
            raise RuntimeError("executor unavailable")
        callback()

    fail = True
    graph = ProvenanceGraph(schedule_update=schedule)
    graph.add_source("A", xr.DataArray(1))
    b = graph.derive("B", Recipe.bind(Scale(2), Follow("A")), auto=True)
    a = graph.replace("A", Recipe.bind(Scale(5), Follow("A")))
    assert graph.entry("A").revision_id == a
    assert graph.entry("B").revision_id == b
    assert graph.is_stale("B")
    assert "executor unavailable" in graph.auto_error("B")
    fail = False
    graph.set_auto("B", enabled=True)
    assert not graph.is_stale("B")
    assert graph.auto_error("B") is None


def test_concurrent_auto_chunks_do_not_change_caller(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import dask

    from erlab._provenance._operations import ChunkOperation

    data = xr.DataArray(
        np.arange(24 * 24, dtype=float).reshape(24, 24), dims=("x", "y")
    )

    def recipe(size):
        with dask.config.set({"array.chunk-size": size}):
            return Recipe.bind(ChunkOperation.capture("auto"), Follow("s"))

    recipes = [recipe("512 B"), recipe("128 B")]
    base = dask.config.get("array.chunk-size")
    barrier = threading.Barrier(2)
    observed = []
    original = xr.DataArray.chunk

    def read_settings(self, *args, **kwargs):
        observed.append(dask.config.get("array.chunk-size"))
        return original(self, *args, **kwargs)

    def run(plan):
        graph = ProvenanceGraph()
        graph.add_source("s", data)
        barrier.wait(timeout=10)
        key = graph.derive("r", plan)
        return tuple(c[0] for c in graph.data(key).chunks)

    monkeypatch.setattr(xr.DataArray, "chunk", read_settings)
    with ThreadPoolExecutor(2) as pool:
        chunks = list(pool.map(run, recipes))
    assert chunks == [(8, 8), (4, 4)]
    assert observed == [base, base]
    assert base == dask.config.get("array.chunk-size")


def test_full_code_shares_dask_import_across_automatic_chunks(graph):
    import dask

    from erlab._provenance._operations import ChunkOperation

    scan = xr.DataArray(np.arange(288).reshape(24, 12), dims=("x", "y"))
    source = graph.add_source("scan", scan)
    with dask.config.set({"array.chunk-size": "384 B"}):
        graph.derive(
            "result", Recipe.bind(ChunkOperation.capture("auto"), Follow("scan"))
        )
    with dask.config.set({"array.chunk-size": "64 B"}):
        graph.replace(
            "result",
            Recipe.bind(
                ChunkOperation.capture({"x": "auto", "y": 2}),
                Follow("result", "source"),
            ),
        )
    revision = graph.current_revision("result")
    code = _emit_recorded_lineage(
        graph.recorded_lineage(revision),
        source_names={source: "dask"},
        output_name="dask_",
    )
    namespace = {"dask": scan}
    exec(code, namespace)  # noqa: S102
    expected = graph.data(revision)
    assert namespace["dask"] is scan
    assert namespace["dask_"].chunks == expected.chunks
    xr.testing.assert_identical(namespace["dask_"].compute(), expected.compute())
    assert code.count("import dask") == 1


def test_full_code_preserves_a_shared_auxiliary_input(graph):
    from erlab._provenance._operations import (
        ConcatOperation,
        KspaceWorkFunctionOperation,
    )

    data = xr.DataArray([1, 2], dims="x", attrs={"analyzer_work_function": 3.0})
    a = graph.add_source("A", data)
    graph.derive(
        "B", Recipe.bind(KspaceWorkFunctionOperation(work_function=4.0), Follow("A"))
    )
    c = graph.derive(
        "C",
        Recipe.bind(
            ConcatOperation(input_count=2, dim="k", combine_attrs="drop_conflicts"),
            Follow("B"),
            other_0=Follow("A"),
        ),
    )
    ns = {"sample": graph.data(a)}
    exec(  # noqa: S102
        _emit_recorded_lineage(
            graph.recorded_lineage(c),
            source_names={a: "sample"},
            output_name="combined",
        ),
        ns,
    )
    xr.testing.assert_identical(ns["combined"], graph.data(c))
    xr.testing.assert_identical(ns["sample"], data)


@pytest.mark.parametrize("scales", [{}, {"alpha_scale": 1.0, "beta_scale": 1.000001}])
def test_kspace_recipe_rechecks_memory_and_preserves_input(graph, scales):
    import dask.array as da
    from dask import delayed

    from erlab._provenance import _kspace_memory
    from erlab._provenance._operations import (
        KspaceConfigurationOperation,
        KspaceConvertOperation,
        KspaceInnerPotentialOperation,
        KspaceSetNormalOperation,
        KspaceWorkFunctionOperation,
    )

    data = xr.DataArray(
        np.arange(27.0).reshape(3, 3, 3),
        dims=("alpha", "hv", "eV"),
        coords={
            "alpha": [-1.0, 0.0, 1.0],
            "hv": [20.0, 22.0, 24.0],
            "eV": [-0.2, 0.0, 0.2],
            "beta": 0.0,
            "xi": 0.0,
        },
        attrs={"configuration": 2, "alpha_scale": 1.25, "beta_scale": 0.75},
    )
    source = graph.add_source("scan", data)
    normal = {"alpha": 0.1, "beta": -0.1, "delta": 0.5, **scales}
    options = {
        "bounds": {"kx": (-0.02, 0.02), "kz": (2.65, 2.69)},
        "resolution": {"kx": 0.02, "kz": 0.02},
        "jacobian": True,
    }
    graph.submit(
        {
            "map": Recipe.bind(
                KspaceConfigurationOperation(configuration=1), Follow("scan")
            )
        },
        then={
            "map": (
                KspaceWorkFunctionOperation(work_function=4.5),
                KspaceInnerPotentialOperation(inner_potential=10.0),
                KspaceSetNormalOperation(**normal),
                KspaceConvertOperation(**options),
            )
        },
    )

    def check_result(input_revision, angles):
        prepared = angles.kspace.as_configuration(1)
        prepared.kspace.analyzer_work_function = 4.5
        prepared.kspace.inner_potential = 10.0
        prepared.kspace.set_normal(**normal)
        expected = prepared.kspace.convert(**options)
        result = graph.current_revision("map")
        xr.testing.assert_identical(graph.data(result), expected)
        xr.testing.assert_identical(graph.data(input_revision), angles)
        namespace = {"angles": angles.copy(deep=True)}
        code = _emit_recorded_lineage(
            graph.recorded_lineage(result),
            source_names={input_revision: "angles"},
            output_name="momentum",
        )
        exec(code, namespace)  # noqa: S102
        xr.testing.assert_identical(namespace["angles"], angles)
        xr.testing.assert_identical(namespace["momentum"], expected)

    check_result(source, data)
    updated = data.copy(data=data.values + 2).assign_attrs(alpha_scale=0.8)
    previous = graph.current_revision("map")

    # A larger repeat dimension can exceed the memory budget on Refresh.
    # There is no payload to allocate. Only the shape and coordinates are needed.
    @delayed
    def unread():
        pytest.fail("Conversion started before checking the size of the grid")

    too_large = xr.DataArray(
        da.from_delayed(unread(), (10**12, *updated.shape), updated.dtype),
        dims=("repeat", *updated.dims),
        coords=updated.coords,
        attrs=updated.attrs,
    )
    graph.adopt_checkpoint("scan", "large", too_large)
    before = graph.revision_ids
    with pytest.raises(_kspace_memory.KspaceConversionMemoryError) as err:
        graph.refresh("map")
    assert err.value.estimate.axis_sizes == {"kx": 3, "kz": 3}
    assert graph.revision_ids == before
    assert graph.current_revision("map") == previous
    assert graph.is_stale("map")
    graph.adopt_checkpoint("scan", "current", updated)
    check_result(source, data)
    graph.refresh("map")
    check_result("current", updated)


@pytest.mark.parametrize("after", [True, False])
def test_edit_and_delete_unary_group_keep_recorded_and_future_inputs(graph, after):
    from erlab._provenance import HistoryChange
    from erlab._provenance._model import stamp_operation_group
    from erlab._provenance._operations import (
        IselOperation,
        RenameOperation,
        ScriptCodeOperation,
        ThinOperation,
    )

    def group(*steps):
        return stamp_operation_group(steps, kind="selection")

    original = xr.DataArray(np.arange(12), dims="x", name="signal")
    updated = original + 100
    start = graph.add_source("scan", original)
    short = group(
        IselOperation(kwargs={"x": slice(1, None)}), RenameOperation(name="cut")
    )
    long = group(
        IselOperation(kwargs={"x": slice(2, None)}),
        ThinOperation(mode="global", factor=2),
        RenameOperation(name="edited"),
    )
    graph.submit(
        {"cut": Recipe.bind(short[0], Follow("scan"))},
        then={
            "cut": (
                *short[1:],
                *((ThinOperation(mode="global", factor=2),) if after else ()),
            )
        },
    )

    def check(expected, source_id, expected_group):
        result = graph.current_revision("cut")
        if after:
            expected = expected.thin(2)
            result_step = graph.revision(result).producer.operands[0][1]
        else:
            result_step = result
        xr.testing.assert_identical(graph.data(result), expected)
        ids = graph.operation_group("cut", result_step)
        assert len(ids) == len(expected_group)
        if not ids:
            return ids
        applications, name = graph.history_block(result_step)
        assert tuple(item.operation for item in applications) == expected_group
        assert applications[0].revisions_by_slot() == {"data": source_id}
        assert name == "derived"
        for key, operation in zip(reversed(ids), reversed(expected_group), strict=True):
            assert graph.operation_group("cut", key) == ids
            assert graph.editable_applications("cut", key) == applications
            if key != ids[-1]:
                assert graph.history_block(key) is None
                assert graph.history_output_name(key) is None
            assert key == result_step
            applied = graph.revision(key).producer
            assert applied.operation == operation
            result_step = applied.operands[0][1]
        assert result_step == source_id
        return ids

    first = check(original[1:].rename("cut"), start, short)[0]
    graph.adopt_checkpoint("scan", "updated", updated)
    before = graph.revision_ids
    with pytest.raises(ValueError, match="final row"):
        graph.change_history([HistoryChange("cut", first, "revert")])
    for invalid in (
        long[:-1],
        stamp_operation_group(long, kind="other"),
        group(short[0], ScriptCodeOperation(label="script", code="result = data")),
    ):
        with pytest.raises(ValueError, match="complete operation group"):
            graph.change_history(
                [HistoryChange("cut", first, "edit", operation_block=invalid)]
            )
    assert graph.revision_ids == before
    graph.change_history([graph.operation_change("cut", first, long)])
    assert graph.is_stale("cut")
    previous = check(original[2::2].rename("edited"), start, long)
    graph.refresh("cut")
    assert not graph.is_stale("cut")
    # The dialog opened before Refresh. Its edit cannot replace the new group.
    with pytest.raises(ValueError, match="Reopen the editor"):
        graph.change_history([graph.operation_change("cut", previous[1], short)])
    ids = check(updated[2::2].rename("edited"), "updated", long)
    graph.change_history([graph.operation_change("cut", ids[1], short)])
    ids = check(updated[1:].rename("cut"), "updated", short)
    graph.change_history([HistoryChange("cut", ids[0], "delete")])
    check(updated, "updated", ())


@pytest.mark.parametrize(("accepted", "pending"), [(3, 2), (2, 3), (2, 4), (4, 2)])
def test_pending_tool_setup_keeps_displayed_group_and_next_input(
    graph, accepted, pending
):

    scan = _angle_scan()
    groups = {
        2: _conversion(scan),
        3: _conversion(scan, 4.1),
        4: _conversion(scan, 4.1, hv=23.0),
    }
    graph.add_source("editor", scan)
    binding = graph.tool_output("editor", "converted")
    graph.submit_tool_output("cut", binding, groups[accepted])
    result = graph.current_revision("cut")
    ids = graph.operation_group("cut", result)
    assert len(ids) == accepted

    graph.adopt_checkpoint("editor", "next", scan + 100)
    graph.update_tool_output(binding, _change_conversion(groups[pending]))
    assert graph.is_stale("cut")
    applications, _ = graph.history_block(result)
    assert set(graph.editable_history("cut")) == set(ids)
    for key in ids:
        assert graph.operation_group("cut", key) == ids
        assert graph.editable_applications("cut", key) == applications

    edited = _conversion(scan, 4.3)
    graph.change_history([graph.operation_change("cut", ids[0], edited)])
    xr.testing.assert_identical(
        graph.data(graph.current_revision("cut")), _converted(scan, edited)
    )
    assert graph.image_input("cut") == binding
    xr.testing.assert_identical(
        graph.data(graph.refresh("cut")), _converted(scan + 100, edited)
    )


def test_group_membership_follows_recorded_steps_on_each_branch(graph):
    from erlab._provenance import EarlierStep, HistoryChange
    from erlab._provenance._model import stamp_operation_group
    from erlab._provenance._operations import IselOperation, RenameOperation

    select, rename = stamp_operation_group(
        (
            IselOperation(kwargs={"x": slice(None, None, -1)}),
            RenameOperation(name="reversed"),
        ),
        kind="selection",
    )
    # Two applications of the same marked operations feed one calculation.
    branches = []
    for name, offset in (("left", 0), ("right", 10)):
        source = f"{name}_scan"
        graph.add_source(source, xr.DataArray(np.arange(4) + offset, dims="x"))
        graph.submit(
            {name: Recipe.bind(select, Follow(source))}, then={name: (rename,)}
        )
        last = graph.current_revision(name)
        first = graph.revision(last).producer.operands[0][1]
        branches.append((first, last))
    left, right = branches
    graph.derive(
        "total", Recipe.bind(Add(), EarlierStep(left[1]), other=EarlierStep(right[1]))
    )
    for branch in branches:
        for member in branch:
            assert graph.operation_group("total", member) == branch
    graph.change_history([HistoryChange("total", left[0], "delete")])
    assert graph.operation_group("total", right[0]) == right
    np.testing.assert_array_equal(graph.data(graph.current_revision("total")), [13] * 4)

    # Matching markers cannot join two independently managed entries.
    graph.derive("start", Recipe.bind(select, Follow("left_scan")))
    end = graph.derive("end", Recipe.bind(rename, Follow("start")))
    assert graph.history_block(end) is None
    assert graph.operation_group("end", end) == ()
    with pytest.raises(ValueError, match="operation group"):
        graph.editable_applications("end", end)
    with pytest.raises(ValueError, match="operation group"):
        graph.change_history([HistoryChange("end", end, "delete")])


def test_saved_group_rejects_a_cycle_before_graph_restore(graph):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._model import stamp_operation_group
    from erlab._provenance._operations import IselOperation, RenameOperation

    select, rename = stamp_operation_group(
        (IselOperation(kwargs={"x": slice(1, None)}), RenameOperation(name="tail")),
        kind="selection",
    )
    graph.add_source("scan", xr.DataArray(np.arange(4), dims="x"))
    graph.submit(
        {"result": Recipe.bind(select, Follow("scan"))},
        then={"result": (rename,)},
    )
    key = graph.current_revision("result")
    payload = GraphDocument.capture(graph).model_dump(mode="json")
    payload["revisions"][key]["operands"][0][1] = key
    document = GraphDocument.model_validate(payload)
    target = ProvenanceGraph()
    with pytest.raises(ValueError, match="cycle"):
        document.restore(
            target,
            open_entries={"result": "result"},
            entry_ids={},
            revision_ids={},
            checkpoint_ids=graph.checkpoint_ids,
            checkpoint=lambda _: pytest.fail("Read checkpoint before validation"),
        )
    assert not target.entry_ids


def test_reload_from_memory_keeps_the_source_checkpoint(graph):
    a = graph.add_source("A", xr.DataArray(1))
    b = graph.derive("B", Recipe.bind(Scale(2), Follow("A")))
    c = graph.derive("C", Recipe.bind(Scale(3), Follow("B")))
    assert graph.reload("A") == a
    plan = graph.plan_update("C", command="reload")
    assert plan.current_inputs == (("B", b),)
    assert plan.entries == ("C",)
    assert not plan.file_loads
    assert graph.reload("C") != c
    assert graph.entry("B").revision_id == b
    assert graph.entry("A").revision_id == a
    xr.testing.assert_identical(
        graph.data(graph.entry("C").revision_id), xr.DataArray(6)
    )


def test_batch_reload_recomputes_intermediate_between_selected_results(graph):
    graph.add_source("A", xr.DataArray(1))
    graph.derive("B", Recipe.bind(Scale(2), Follow("A")))
    previous = graph.derive("C", Recipe.bind(Scale(3), Follow("B")))
    graph.derive("D", Recipe.bind(Scale(4), Follow("C")))

    (group,) = graph.plan_reloads(("D", "B"))
    assert group.entries == ("B", "D")
    graph.reload("D", additional=("B",))
    assert graph.current_revision("C") != previous
    assert not graph.is_stale("C")
    assert not graph.is_stale("D")
    assert [
        row.revision_id for row in graph.recorded_lineage(graph.current_revision("D"))
    ] == [graph.current_revision(uid) for uid in ("A", "B", "C", "D")]


def test_edit_supersedes_reload_before_downstream_operation():
    from erlab._provenance import FileLoad
    from erlab._provenance._model import FileDataSelection, FileReplayCall

    edit = False
    calls = []

    class Count(Scale):
        def apply(self, data):
            calls.append(self.factor)
            return super().apply(data)

    def read(_source, _call):
        if edit:
            graph.set_recipe("C", Recipe.bind(Count(3), Follow("F")))
        return xr.DataArray(10 if edit else 1)

    graph = ProvenanceGraph(read_file=read)
    f = graph.derive(
        "F",
        FileLoad(
            graph.file_source("input"),
            FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                selection=FileDataSelection(kind="dataarray"),
            ),
        ),
    )
    c = graph.derive("C", Recipe.bind(Count(2), Follow("F")))
    edit = True
    with pytest.raises(RuntimeError, match="changed during evaluation"):
        graph.reload("C")
    assert graph.entry("F").revision_id == f
    assert graph.entry("C").revision_id == c
    assert calls == [2]
    assert graph.is_stale("C")
    xr.testing.assert_identical(graph.data(graph.refresh("C")), xr.DataArray(3))


@pytest.mark.parametrize("earlier_first", [True, False])
def test_follow_and_earlier_step_share_one_reload(file_graph, earlier_first):
    from erlab._provenance import EarlierStep

    graph, path, load, reads = file_graph
    f0 = graph.derive("F", load)
    earlier = EarlierStep(f0)
    inputs = (earlier, Follow("F")) if earlier_first else (Follow("F"), earlier)
    graph.derive("C", Recipe.bind(Add(), inputs[0], other=inputs[1]))
    plan = graph.plan_update("C", command="reload")
    assert plan.entries == ("F", "C")
    assert plan.earlier_steps == (earlier,)
    assert plan.file_loads == (load,)
    assert reads == [str(path)]

    for value in [4, 8]:
        xr.DataArray(value).to_netcdf(path, engine="h5netcdf")
        before = len(reads)
        c = graph.reload("C")
        assert len(reads) == before + 1
        f = graph.entry("F").revision_id
        assert tuple(graph.revision(c).producer.revisions_by_slot().items()) == (
            ("data", f),
            ("other", f),
        )
        xr.testing.assert_identical(graph.data(c), xr.DataArray(2 * value))


def test_mixed_bindings_with_edited_recipe_evaluate_separately(graph):
    from erlab._provenance import EarlierStep

    graph.add_source("A", xr.DataArray(2))
    b0 = graph.derive("B", Recipe.bind(Scale(3), Follow("A")))
    graph.derive("C", Recipe.bind(Add(), EarlierStep(b0), other=Follow("B")))
    graph.set_recipe("B", Recipe.bind(Scale(5), Follow("A")))
    c = graph.reload("C")
    (_, past), (_, live) = graph.revision(c).producer.operands
    assert past != live
    assert live == graph.entry("B").revision_id
    xr.testing.assert_identical(graph.data(past), xr.DataArray(6))
    xr.testing.assert_identical(graph.data(live), xr.DataArray(10))
    xr.testing.assert_identical(graph.data(c), xr.DataArray(16))


@pytest.mark.parametrize(
    "submission", ["original", "resubmit", "round_trip", "edited", "independent"]
)
def test_array_indexer_sharing_depends_on_the_captured_snapshot(
    graph, monkeypatch, submission
) -> None:
    from erlab._provenance import EarlierStep
    from erlab._provenance._operations import IselOperation

    graph.add_source("A", xr.DataArray([1, 2, 3], dims="x"))
    indices = np.array([0, 2])
    recipe = Recipe.bind(IselOperation(kwargs={"x": indices}), Follow("A"))
    b = graph.derive("B", recipe)
    graph.derive("C", Recipe.bind(Add(), Follow("B"), other=EarlierStep(b)))
    indices[:] = 1
    if submission == "resubmit":
        graph.set_recipe("B", recipe)
    elif submission == "round_trip":
        graph.set_recipe("B", graph.entry("B").recipe)
    elif submission == "edited":
        editor = graph.entry("B").recipe
        writable = editor.operation.kwargs["x"]
        writable[:] = [1, 2]
        graph.set_recipe("B", editor)
        writable[:] = 0
    elif submission == "independent":
        graph.set_recipe(
            "B", Recipe.bind(IselOperation(kwargs={"x": np.array([0, 2])}), Follow("A"))
        )

    calls = 0
    evaluate = IselOperation.evaluate

    def count_evaluation(self, operands):
        nonlocal calls
        calls += 1
        return evaluate(self, operands)

    monkeypatch.setattr(IselOperation, "evaluate", count_evaluation)
    c = graph.reload("C")
    (_, followed), (_, earlier) = graph.revision(c).producer.operands
    separate = submission in {"independent", "edited"}
    if separate:
        assert calls == 2
        assert followed != earlier
    else:
        assert calls == 0
        assert followed == earlier == b
    expected = [3, 6] if submission == "edited" else [2, 6]
    xr.testing.assert_identical(graph.data(c), xr.DataArray(expected, dims="x"))


@pytest.mark.parametrize("transformed", [False, True])
def test_edit_file_load_uses_recorded_version_and_keeps_live_inputs(
    tmp_path, transformed
):
    from erlab._provenance import FileLoad, FileVersion
    from erlab._provenance._model import FileDataSelection, FileReplayCall

    path = tmp_path / "input.nc"
    original = xr.Dataset({"first": ("x", [1, 2]), "second": ("x", [10, 20])})
    original.to_netcdf(path, engine="h5netcdf")
    reads = []

    def read(source, call):
        version = FileVersion.capture(source.path)
        reads.append((version, call.selection.value))
        return xr.load_dataset(source.path, **call.kwargs)[
            call.selection.value
        ], version

    def call(name):
        return FileReplayCall(
            kind="callable",
            target="xarray.load_dataset",
            kwargs={"engine": "h5netcdf"},
            selection=FileDataSelection(kind="dataset_variable", value=name),
        )

    graph = ProvenanceGraph(read_file=read)
    initial_file = graph.derive(
        "scan", FileLoad(graph.file_source(str(path)), call("first"))
    )
    original_version = graph.revision(initial_file).backing
    initial_offset = None
    recorded_offset = xr.DataArray([2, 2], dims="x")
    changed_offset = xr.DataArray([5, 5], dims="x")
    if transformed:
        initial_offset = graph.add_source("offset", recorded_offset)
        graph.replace(
            "scan", Recipe.bind(Add(), Follow("scan"), other=Follow("offset"))
        )
        graph.replace("scan", Recipe.bind(Scale(2), Follow("scan")))
        graph.adopt_checkpoint("offset", "changed", changed_offset)

    assert (
        graph.file_load_change("scan", initial_file, str(path), call("first")) is None
    )
    change = graph.file_load_change("scan", initial_file, str(path), call("second"))
    assert change is not None
    graph.change_history((change,))
    (file,) = graph.owned_file_loads("scan")
    assert file.revision_id != initial_file
    assert file.backing == original_version
    assert reads == [(original_version, "first"), (original_version, "second")]
    expected = original["second"]
    if transformed:
        assert graph.is_stale("scan")
        assert graph.followed_entries("scan") == {"offset"}
        assert any(
            initial_offset in record.producer.revisions_by_slot().values()
            for record in graph.recorded_lineage(graph.source_revision("scan"))
            if isinstance(record.producer, Application)
        )
        expected = 2 * (expected + recorded_offset)
    xr.testing.assert_identical(graph.data(graph.source_revision("scan")), expected)

    # Atomic replacement keeps the previous file contents out of the new edit.
    replacement = tmp_path / "replacement.nc"
    (100 * original).to_netcdf(replacement, engine="h5netcdf")
    replacement.replace(path)
    current = graph.source_revision("scan")
    before = graph.revision_ids
    change = graph.file_load_change("scan", file.revision_id, str(path), call("first"))
    assert change is not None
    with pytest.raises(OSError, match="has changed"):
        graph.change_history((change,))
    assert graph.source_revision("scan") == current
    assert graph.revision_ids == before
    assert len(reads) == 2
    if transformed:
        refreshed = graph.refresh("scan")
        xr.testing.assert_identical(
            graph.data(refreshed), 2 * (original["second"] + changed_offset)
        )
        assert len(reads) == 2

    # A different path is an explicit new file binding.
    new_path = tmp_path / "different.nc"
    (10 * original).to_netcdf(new_path, engine="h5netcdf")
    change = graph.file_load_change(
        "scan", file.revision_id, str(new_path), call("first")
    )
    assert change is not None
    graph.change_history((change,))
    (rebound,) = graph.owned_file_loads("scan")
    assert rebound.backing == FileVersion.capture(new_path)
    expected = 10 * original["first"]
    if transformed:
        expected = 2 * (expected + changed_offset)
    xr.testing.assert_identical(graph.data(graph.source_revision("scan")), expected)


def test_edit_file_load_in_an_owned_auxiliary_input(file_graph):
    graph, path, load, reads = file_graph
    grid = graph.derive("grid", load)
    graph.add_source("scan", xr.DataArray([5, 6]))
    original = graph.derive(
        "original", Recipe.bind(Add(), Follow("scan"), other=Follow("grid"))
    )
    assert graph.owned_file_loads("original") == ()
    with pytest.raises(ValueError, match="Reopen the editor"):
        graph.file_load_change("original", grid, str(path), load.call)

    new_values = xr.DataArray([10, 20])
    new_values.to_netcdf(path, engine="h5netcdf")
    graph.reload(
        "original", choose_destination=lambda _updates, targets: {targets[0]: "fork"}
    )
    (auxiliary,) = graph.owned_file_loads("fork")
    assert auxiliary.revision_id != graph.source_revision("fork")
    assert auxiliary.revision_id in graph.editable_history("fork")
    assert auxiliary.revision_id != grid
    assert list(graph.recorded_file_owners("fork")) == [("fork", auxiliary)]
    assert list(graph.recorded_file_owners("original")) == [
        ("grid", graph.revision(grid))
    ]

    graph.adopt_checkpoint("scan", "changed", xr.DataArray([7, 8]))
    different = path.with_name("different.nc")
    xr.DataArray([100, 200]).to_netcdf(different, engine="h5netcdf")
    change = graph.file_load_change(
        "fork", auxiliary.revision_id, str(different), load.call
    )
    assert change is not None
    graph.change_history((change,))
    (edited_file,) = graph.owned_file_loads("fork")
    assert edited_file.revision_id != auxiliary.revision_id
    assert graph.followed_entries("fork") == {"scan"}
    assert graph.source_revision("original") == original
    assert graph.source_revision("grid") == grid
    assert graph.is_stale("fork")
    xr.testing.assert_identical(
        graph.data(graph.source_revision("fork")), xr.DataArray([105, 206])
    )
    xr.testing.assert_identical(
        graph.data(graph.refresh("fork")), xr.DataArray([107, 208])
    )
    assert reads == [str(path), str(path), str(different)]


def test_mixed_bindings_keep_current_and_pinned_values_out_of_reload_cache(file_graph):
    from erlab._provenance import EarlierStep, Pin

    graph, path, load, reads = file_graph
    f = graph.derive("F", load)
    graph.derive("mixed", Recipe.bind(Add(), Follow("F"), other=EarlierStep(f)))
    graph.derive("with pin", Recipe.bind(Add(), Follow("mixed"), other=Pin(f)))
    xr.DataArray([10, 20]).to_netcdf(path, engine="h5netcdf")

    plan = graph.plan_update("mixed", command="refresh")
    assert plan.current_inputs == (("F", f),)
    assert plan.entries == ("mixed",)
    assert plan.pinned_inputs == (f,)
    assert not plan.file_loads
    mixed = graph.refresh("mixed")
    assert tuple(graph.revision(mixed).producer.revisions_by_slot().items()) == (
        ("data", f),
        ("other", f),
    )
    assert graph.entry("F").revision_id == f
    assert reads == [str(path)]
    xr.testing.assert_identical(graph.data(mixed), xr.DataArray([2, 4]))

    result = graph.reload("with pin")
    new_f = graph.entry("F").revision_id
    new_mixed = graph.entry("mixed").revision_id
    assert tuple(graph.revision(result).producer.revisions_by_slot().items()) == (
        ("data", new_mixed),
        ("other", f),
    )
    assert tuple(graph.revision(new_mixed).producer.revisions_by_slot().items()) == (
        ("data", new_f),
        ("other", new_f),
    )
    xr.testing.assert_identical(graph.data(result), xr.DataArray([21, 42]))
    assert reads == [str(path)] * 2

    xr.DataArray([100, 200]).to_netcdf(path, engine="h5netcdf")
    mixed = graph.refresh("mixed")
    assert tuple(graph.revision(mixed).producer.revisions_by_slot().items()) == (
        ("data", new_f),
        ("other", new_f),
    )
    xr.testing.assert_identical(graph.data(mixed), xr.DataArray([20, 40]))
    assert reads == [str(path)] * 2


def test_independent_producers_with_identical_file_settings_remain_distinct(file_graph):
    from erlab._provenance import EarlierStep
    from erlab._provenance._records import PendingRecipe

    graph, path, load, reads = file_graph
    f = graph.derive("F", load)
    g = graph.derive("G", load)
    # Even a shared recipe snapshot does not identify two independent producers.
    edit = PendingRecipe(load)
    left, right = EarlierStep(f, edit), EarlierStep(g, edit)
    graph.derive("C", Recipe.bind(Add(), left, other=right))
    plan = graph.plan_update("C", command="reload")
    assert plan.file_loads == (load, load)
    c = graph.reload("C")
    (_, first), (_, second) = graph.revision(c).producer.operands
    assert first != second
    assert graph.entry("F").revision_id == f
    assert graph.entry("G").revision_id == g
    assert reads == [str(path)] * 4


def test_refresh_shares_a_stale_derived_producer(graph):
    from erlab._provenance import EarlierStep

    calls = []

    class Count(Scale):
        def apply(self, data):
            calls.append(data.item())
            return super().apply(data)

    graph.add_source("A", xr.DataArray(2))
    b = graph.derive("B", Recipe.bind(Count(3), Follow("A")))
    graph.derive("C", Recipe.bind(Add(), Follow("B"), other=EarlierStep(b)))
    graph.replace("A", Recipe.bind(Scale(5), Follow("A")))
    plan = graph.plan_update("C", command="refresh")
    assert plan.entries == ("B", "C")
    assert plan.earlier_steps == (EarlierStep(b),)
    c = graph.refresh("C")
    updated_b = graph.entry("B").revision_id
    assert calls == [2, 10]
    assert tuple(graph.revision(c).producer.revisions_by_slot().items()) == (
        ("data", updated_b),
        ("other", updated_b),
    )
    xr.testing.assert_identical(graph.data(c), xr.DataArray(60))


def test_current_producer_failure_does_not_spin_on_redundant_auto_request(graph):
    attempts = []

    class Fail(Scale):
        def apply(self, data):
            if data.item() == 2:
                attempts.append(2)
                if len(attempts) == 1:
                    graph.set_auto("B", enabled=True)
                raise RuntimeError("Provenance changed during evaluation")
            return super().apply(data)

    graph.add_source("A", xr.DataArray(1))
    b = graph.derive("B", Recipe.bind(Fail(3), Follow("A")), auto=True)
    graph.replace("A", Recipe.bind(Scale(2), Follow("A")))
    assert attempts == [2]
    assert graph.entry("B").revision_id == b
    assert graph.is_stale("B")
    assert graph.auto_error("B") == "Provenance changed during evaluation"


@pytest.mark.parametrize("edited", [False, True])
def test_reload_compares_effective_file_settings_for_the_same_producer(
    tmp_path, edited
):
    from erlab._provenance import EarlierStep, FileLoad
    from erlab._provenance._model import FileDataSelection, FileReplayCall

    path = tmp_path / "offsets.nc"
    xr.Dataset({"a": ("x", [1]), "b": ("x", [5])}).to_netcdf(path, engine="h5netcdf")
    reads = []

    def read(source, call):
        reads.append(call.selection.value)
        return xr.load_dataset(source.path, **call.kwargs)[call.selection.value]

    graph = ProvenanceGraph(read_file=read)
    source = graph.file_source(str(path))

    def load(variable):
        return FileLoad(
            source,
            FileReplayCall(
                kind="callable",
                target="xarray.load_dataset",
                kwargs={"engine": "h5netcdf"},
                selection=FileDataSelection(kind="dataset_variable", value=variable),
            ),
        )

    f = graph.derive("F", load("a"))
    graph.derive("C", Recipe.bind(Add(), Follow("F"), other=EarlierStep(f)))
    graph.set_recipe("F", load("b" if edited else "a"))
    plan = graph.plan_update("C", command="reload")
    reads.clear()
    c = graph.reload("C")
    assert len(plan.file_loads) == len(reads)
    (_, live), (_, earlier) = graph.revision(c).producer.operands
    if edited:
        assert sorted(reads) == ["a", "b"]
        assert live != earlier
        assert graph.data(c).item() == 6
    else:
        assert reads == ["a"]
        assert live == earlier
        assert graph.data(c).item() == 2


def test_preview_reuses_captured_file_kwargs_without_copying_the_array(tmp_path):
    from erlab._provenance import EarlierStep, FileLoad
    from erlab._provenance._model import FileDataSelection, FileReplayCall

    copies = []
    reads = []

    class Variables(np.ndarray):
        def __deepcopy__(self, memo):
            copies.append(self.item())
            return self.copy()

        def __eq__(self, other):
            raise AssertionError("Planning compared array contents")

        def __hash__(self):
            raise AssertionError("Planning hashed an array")

    path = tmp_path / "source.nc"
    xr.Dataset({"a": 1, "b": 2}).to_netcdf(path, engine="h5netcdf")

    def read(source, call):
        reads.append(call.kwargs["drop_variables"].item())
        data = xr.load_dataset(source.path, **call.kwargs)[call.selection.value]
        call.kwargs["drop_variables"][:] = "a"
        return data

    graph = ProvenanceGraph(read_file=read)
    names = np.array(["b"]).view(Variables)
    load = FileLoad(
        graph.file_source(str(path)),
        FileReplayCall(
            kind="callable",
            target="xarray.load_dataset",
            kwargs={"engine": "h5netcdf", "drop_variables": names},
            selection=FileDataSelection(kind="dataset_variable", value="a"),
        ),
    )
    f = graph.derive("F", load)
    graph.derive("C", Recipe.bind(Add(), Follow("F"), other=EarlierStep(f)))
    names[:] = "a"
    copies.clear()
    graph.set_recipe("F", graph.entry("F").recipe)
    plan = graph.plan_update("C", command="reload")
    assert len(plan.file_loads) == 1
    assert reads == ["b"]
    assert copies == []

    c = graph.reload("C")
    assert reads == ["b", "b"]
    (_, live), (_, earlier) = graph.revision(c).producer.operands
    assert live == earlier
    assert graph.data(c).item() == 2


def test_versioned_copy_keeps_unchunked_selected_variable_and_cast_lazy(
    tmp_path, monkeypatch
):
    import psutil
    from xarray.backends.h5netcdf_ import H5NetCDFArrayWrapper

    from erlab._provenance import FileLoad, FileVersion
    from erlab._provenance._model import FileDataSelection, FileReplayCall

    path = tmp_path / "counts.nc"
    counts = xr.DataArray(np.arange(12, dtype=np.int16), dims="x", name="counts")
    dataset = xr.Dataset({"counts": counts, "other": counts * 3})
    dataset.to_netcdf(
        path, engine="h5netcdf", encoding={"counts": {"chunksizes": (2,)}}
    )
    version = FileVersion.capture(path)
    call = FileReplayCall(
        kind="callable",
        target="xarray.open_dataset",
        kwargs={"engine": "h5netcdf"},
        selection=FileDataSelection(kind="dataset_variable", value="counts"),
        cast_float64=True,
    )
    graph = ProvenanceGraph()
    graph.adopt_checkpoint(
        "source",
        "original",
        counts.astype("float64"),
        file_load=FileLoad(graph.file_source(str(path)), call),
        backing=version,
    )
    code = _emit_recorded_lineage(
        graph.recorded_lineage("original"),
        output_name="measured",
    )
    assert "measured = erlab.io.read_file_version(\n" in code
    assert "\n    xarray.open_dataset," in code
    reads = []
    read = H5NetCDFArrayWrapper._getitem

    def read_chunk(self, key):
        reads.append((self.variable_name, key))
        return read(self, key)

    monkeypatch.setattr(H5NetCDFArrayWrapper, "_getitem", read_chunk)
    notebook = {}
    exec(code, notebook)  # noqa: S102
    result = notebook["measured"]
    assert result.dtype == np.float64
    assert reads == []
    xr.testing.assert_identical(result.isel(x=0).compute(), counts[0].astype("float64"))
    assert reads == [("counts", (slice(0, 2, 1),))]

    result.close()
    assert str(path.resolve()) not in {f.path for f in psutil.Process().open_files()}
    path.unlink()
    with pytest.raises(OSError, match="unavailable"):
        result.isel(x=-1).compute()


def test_recorded_file_code_distinguishes_none_and_tuple_variable_keys(
    tmp_path, monkeypatch
):
    import dask

    from erlab._provenance import FileLoad, FileVersion
    from erlab._provenance._model import FileDataSelection, FileReplayCall

    path = tmp_path / "names.nc"
    values = xr.Dataset({"raw": ("x", [3.0, 4.0]), "clean": ("x", [1.0, 2.0])})
    values.to_netcdf(path, engine="h5netcdf")
    version = FileVersion.capture(path)
    open_dataset = xr.open_dataset

    def restore_keys(path, **kwargs):
        # NetCDF variable names are strings. Restore the xarray keys that a
        # previously recorded reader can expose after opening the file.
        dataset = open_dataset(path, **kwargs)
        renamed = dataset.rename_vars({"raw": None, "clean": ("counts", "cleaned")})
        renamed.set_close(dataset.close)
        return renamed

    graph = ProvenanceGraph()
    codes = []
    for entry, key in (("raw", None), ("clean", ("counts", "cleaned"))):
        call = FileReplayCall(
            kind="callable",
            target="xarray.open_dataset",
            kwargs={"engine": "h5netcdf", "chunks": {}},
            selection=FileDataSelection(kind="dataset_variable", value=key),
        )
        restored = FileReplayCall.model_validate_json(call.model_dump_json())
        graph.adopt_checkpoint(
            entry,
            entry,
            values[entry].rename(key),
            file_load=FileLoad(graph.file_source(str(path)), restored),
            backing=version,
        )
        codes.append(
            _emit_recorded_lineage(
                graph.recorded_lineage(entry),
                output_name="measured",
            )
        )
    monkeypatch.setattr(xr, "open_dataset", restore_keys)
    arrays = []
    for code in codes:
        notebook = {}
        exec(code, notebook)  # noqa: S102
        arrays.append(notebook["measured"])
    raw, clean = arrays
    assert raw.name is None
    assert clean.name == ("counts", "cleaned")
    assert raw.data.name != clean.data.name
    assert dask.compute(raw.data[1], clean.data[1]) == (4.0, 2.0)
    raw.close()
    clean.close()


def test_file_replay_imports_without_optional_eager_datatree_loader() -> None:
    code = textwrap.dedent("""
        import xarray as xr

        if hasattr(xr, "load_datatree"):
            del xr.load_datatree
        from erlab._provenance._files import _SUPPORTED_CALLABLE_LOADERS

        assert _SUPPORTED_CALLABLE_LOADERS["xarray.open_datatree"] is xr.open_datatree
        assert "xarray.load_datatree" not in _SUPPORTED_CALLABLE_LOADERS
    """)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_xarray_file_capture_bounds_layout_checks(tmp_path, monkeypatch):
    import h5py

    from erlab._provenance import _files

    path = tmp_path / "multiple.h5"
    with h5py.File(path, "w") as f:
        f["first"] = [0]
        f["second"] = [1]
    monkeypatch.setattr(_files, "_MAX_STORAGE_LINKS", 1)
    assert _files._capture_loader_file(path, xr.open_dataarray, {}) is None
    monkeypatch.setattr(_files, "_MAX_STORAGE_LINKS", 2)
    assert _files._capture_loader_file(path, xr.open_dataarray, {}) is not None


@pytest.mark.parametrize("layout", ["virtual", "external_link", "external_storage"])
def test_xarray_loader_does_not_pin_only_the_container_of_multifile_data(
    graph, tmp_path, layout
):
    import h5py

    from erlab._provenance import FileLoad
    from erlab._provenance._files import _capture_loader_file
    from erlab._provenance._model import FileDataSelection, FileReplayCall
    from erlab._provenance._replay import ReplayGraphError

    path = tmp_path / "container.h5"
    other = tmp_path / "values.h5"
    values = np.array([1.0, 2.0])
    with h5py.File(other, "w") as f:
        f["values"] = values
    with h5py.File(path, "w") as f:
        if layout == "virtual":
            mapping = h5py.VirtualLayout(shape=values.shape, dtype=values.dtype)
            mapping[:] = h5py.VirtualSource(str(other), "/values", shape=values.shape)
            f.create_virtual_dataset("values", mapping)
        elif layout == "external_link":
            f["values"] = h5py.ExternalLink(str(other), "/values")
        else:
            f.create_dataset(
                "values",
                data=values,
                external=[(str(tmp_path / "raw"), 0, values.nbytes)],
            )

    kwargs = {"engine": "h5netcdf", "phony_dims": "sort", "chunks": {}}
    backing = _capture_loader_file(path, xr.open_dataset, kwargs)
    assert backing is None
    with xr.open_dataset(path, **kwargs) as ds:
        revision = graph.add_source("A", ds["values"], backing=backing)
    call = FileReplayCall(
        kind="callable",
        target="xarray.open_dataset",
        kwargs=kwargs,
        selection=FileDataSelection(kind="dataset_variable", value="values"),
    )
    graph.adopt_checkpoint(
        "file",
        "old_file",
        graph.data(revision),
        file_load=FileLoad(graph.file_source(str(path)), call),
    )
    with pytest.raises(ReplayGraphError, match="Supply a notebook name"):
        _emit_recorded_lineage(
            graph.recorded_lineage("old_file"),
            output_name="sample",
        )
    code = _emit_recorded_lineage(
        graph.recorded_lineage("old_file"),
        output_name="sample",
        source_names={"old_file": "saved"},
    )
    with h5py.File(path, "r+") as f:
        f["values"][:] = values + 2
    namespace = {"saved": graph.data("old_file")}
    exec(code, namespace)  # noqa: S102
    np.testing.assert_equal(namespace["sample"].values, values)
    np.testing.assert_equal(graph.data(revision).values, values)


def test_checkpoint_owns_numeric_categorical_labels(graph):
    import pandas as pd

    labels = np.array([10, 20])
    categories = pd.Index(labels, copy=False)
    detector = pd.CategoricalIndex(
        pd.Categorical.from_codes([0, 1, 0, 1], categories=categories)
    )
    data = xr.DataArray(np.arange(4), dims="detector", coords={"detector": detector})
    revision = graph.add_source("sample", data)
    labels += 100
    np.testing.assert_array_equal(data.detector, [110, 120, 110, 120])
    np.testing.assert_array_equal(graph.data(revision).detector, [10, 20, 10, 20])


@pytest.mark.parametrize(
    "layout", ["index", "categorical", "multi_index", "values", "dropped_index"]
)
def test_snapshots_own_mutable_members_of_pandas_coordinates(graph, layout):
    from dataclasses import dataclass, field

    import pandas as pd

    @dataclass(frozen=True)
    class Label:
        key: str
        notes: list[str] = field(compare=False)

    labels = [Label("a", ["original"]), Label("b", [])]
    if layout == "values":
        incoming = xr.DataArray(pd.Categorical(labels, categories=labels), dims="x")

        def first(array):
            return array.values[0]

    else:
        if layout == "multi_index":
            index = pd.MultiIndex.from_product(
                [labels, [1]], names=["sample", "channel"]
            )
            coords = xr.Coordinates.from_pandas_multiindex(index, "x")
        else:
            index = (
                pd.CategoricalIndex(labels, categories=labels)
                if layout == "categorical"
                else pd.Index(labels)
            )
            coords = {"x": index}
        incoming = xr.DataArray([1, 2], dims="x", coords=coords)

        if layout == "dropped_index":
            incoming = incoming.drop_indexes("x")

        def first(array):
            if layout == "dropped_index":
                return array.x.values[0]
            item = array.indexes["x"][0]
            return item[0] if layout == "multi_index" else item

    revision = graph.add_source("A", incoming)
    labels[0].notes.clear()
    public = graph.data(revision)
    assert first(public).notes == ["original"]
    first(public).notes.append("edited")
    saved = graph.data(revision)
    assert first(saved).notes == ["original"]
    assert saved.dtype == incoming.dtype
    if layout not in {"values", "dropped_index"}:
        assert type(saved.indexes["x"]) is type(incoming.indexes["x"])
        assert saved.coords.keys() == incoming.coords.keys()


@pytest.mark.parametrize("route", ["derive", "replace", "expression"])
def test_mutating_repeated_operand_preserves_source_and_sibling(graph, route):
    from dataclasses import field

    from erlab._provenance._operations import IselOperation

    @dataclass(frozen=True)
    class Label:
        name: str
        notes: list[str] = field(compare=False)

    class EditNotes:
        def frame_action(self):
            return None

        def input_slots(self):
            return ("other",)

        def apply_with_inputs(self, data, inputs, *, authorization=None):
            other = inputs["other"]
            assert other is data
            other.values[0]["notes"].append("edited")
            other.x.values[0].notes.append("edited")
            other.x.attrs["notes"].append("edited")
            other.x.encoding["notes"].append("edited")
            return data

    incoming = xr.DataArray(
        np.array([{"notes": []}], dtype=object),
        dims="x",
        coords={"x": [Label("sample", [])]},
    )
    incoming.x.attrs["notes"] = []
    incoming.x.encoding["notes"] = []
    source = graph.add_source("A", incoming)
    sibling = graph.derive(
        "B", Recipe.bind(IselOperation(kwargs={"x": slice(None)}), Follow("A"))
    )
    if route == "expression":
        calculation = CapturedCalculation(
            EditNotes(), (graph.capture("A"), graph.capture("A"))
        )
        result = graph.publish_calculation("C", calculation)
    else:
        recipe = Recipe.bind(EditNotes(), Follow("A"), other=Follow("A"))
        result = (
            graph.replace("A", recipe)
            if route == "replace"
            else graph.derive("C", recipe)
        )
    assert tuple(graph.revision(result).producer.revisions_by_slot().items()) == (
        ("data", source),
        ("other", source),
    )
    for revision, notes in ((result, ["edited"]), (source, []), (sibling, [])):
        array = graph.data(revision)
        assert array.values[0]["notes"] == notes
        assert array.x.values[0].notes == notes
        assert array.x.attrs["notes"] == notes
        assert array.x.encoding["notes"] == notes


def test_unversioned_source_and_public_reads_isolate_mutable_buffers(graph, tmp_path):
    import dask.array as da
    from dask import delayed

    values = np.array([{"items": [1]}], dtype=object)
    incoming = xr.DataArray(
        da.from_delayed(delayed(lambda: values)(), shape=(1,), dtype=object),
        dims="x",
        coords={"x": [1], "label": ("x", [12])},
        attrs={"labels": ["sample"]},
    )
    # Xarray can propagate the source encoding through an arbitrary calculation.
    # This path says nothing about the buffer closed over by the delayed task.
    incoming.encoding["source"] = str(tmp_path / "old-source")
    incoming.x.attrs["calibration"] = {"labels": ["position"]}
    incoming.x.encoding["metadata"] = {"codes": [3]}
    revision = graph.add_source("A", incoming)
    values[0]["items"].append(2)
    incoming.attrs["labels"].clear()
    incoming.label.values[:] = -1
    incoming.x.attrs["calibration"]["labels"].clear()
    incoming.x.encoding["metadata"]["codes"].clear()
    editable = graph.data(revision)
    editable.values[0]["items"].clear()
    editable.attrs["labels"].clear()
    editable.label.values[:] = -2
    editable.x.attrs["calibration"]["labels"].append("edited")
    editable.x.encoding["metadata"]["codes"].append(4)

    original = graph.data(revision)
    assert original.chunks == incoming.chunks
    assert original.values[0] == {"items": [1]}
    assert original.x.attrs["calibration"]["labels"] == ["position"]
    assert original.x.encoding["metadata"]["codes"] == [3]
    assert original.attrs == {"labels": ["sample"]}
    np.testing.assert_array_equal(original.label.values, [12])


def test_unversioned_checkpoint_preserves_independently_chunked_variables(graph):
    import dask.array as da
    from dask import delayed

    values = np.arange(6)
    reads = []

    @delayed
    def read():
        reads.append(None)
        return values

    lazy = da.from_delayed(read(), shape=(6,), dtype=values.dtype)
    source = xr.DataArray(
        lazy.rechunk(((2, 3, 1),)),
        dims="x",
        coords={"x": np.arange(6), "label": ("x", lazy.rechunk(((1, 3, 2),)))},
    )
    revision = graph.add_source("scan", source)
    values[:] = -1

    saved = graph.data(revision)
    assert saved.chunks == ((2, 3, 1),)
    assert saved.label.chunks == ((1, 3, 2),)
    assert saved.x.chunks is None
    np.testing.assert_array_equal(saved.values, np.arange(6))
    np.testing.assert_array_equal(saved.label.values, np.arange(6))
    assert len(reads) == 1


@pytest.mark.parametrize("chunked", [False, True])
def test_versioned_source_reads_only_requested_chunks_and_checks_file(
    graph, tmp_path, monkeypatch, chunked
):
    from xarray.backends.h5netcdf_ import H5NetCDFArrayWrapper

    from erlab._provenance import FileVersion
    from erlab._provenance._operations import SelectCoordOperation

    path = tmp_path / "source.nc"
    volume = np.arange(8 * 12).reshape(8, 12)
    source = xr.DataArray(
        volume, dims=("y", "x"), coords={"line": ("x", np.arange(12))}, name="volume"
    )
    source.to_netcdf(
        path, engine="h5netcdf", encoding={"volume": {"chunksizes": (2, 4)}}
    )
    reads = []
    original_get = H5NetCDFArrayWrapper._getitem

    def record_get(self, key):
        reads.append((self.variable_name, key))
        return original_get(self, key)

    monkeypatch.setattr(H5NetCDFArrayWrapper, "_getitem", record_get)
    version = FileVersion.capture(path)
    with xr.open_dataarray(
        path, engine="h5netcdf", chunks={} if chunked else None
    ) as incoming:
        revision = graph.add_source("A", incoming, backing=version)
    assert not graph.has_independent_checkpoint(revision)
    line = graph.derive(
        "line", Recipe.bind(SelectCoordOperation(coord_name="line"), Follow("A"))
    )
    assert graph.entry("line").revision_id == line
    assert reads == []
    np.testing.assert_array_equal(graph.data(line).values, np.arange(12))
    result = graph.data(revision)
    assert result.chunks == ((2, 2, 2, 2), (4, 4, 4))
    tile = result.isel(y=slice(2, 4), x=slice(8, 12))
    np.testing.assert_array_equal(tile.values, volume[2:4, 8:12])
    assert [key for name, key in reads if name == "volume"] == [
        (slice(2, 4, 1), slice(8, 12, 1))
    ]

    # Replace the file after the caller has obtained a deferred result.
    replacement = tmp_path / "replacement.nc"
    (source + 1000).to_netcdf(replacement, engine="h5netcdf")
    replacement.replace(path)
    with pytest.raises(OSError, match="has changed"):
        tile.compute()


def test_file_backed_checkpoint_releases_source_after_last_owner(tmp_path):
    import gc
    import weakref

    import psutil

    from erlab._provenance import FileLoad, FileVersion
    from erlab._provenance._model import FileDataSelection, FileReplayCall

    path = tmp_path / "scan.nc"
    data = xr.DataArray(np.arange(4))
    data.to_netcdf(path, engine="h5netcdf")

    def read_file(source, call):
        version = FileVersion.capture(source.path)
        with xr.open_dataarray(source.path, engine="h5netcdf") as opened:
            return opened, version

    graph = ProvenanceGraph(read_file=read_file)
    for _ in range(6):
        source = graph.file_source(str(path))
        source_ref = weakref.ref(source)
        load = FileLoad(
            source,
            FileReplayCall(
                kind="callable",
                target="xarray.open_dataarray",
                selection=FileDataSelection(kind="dataarray"),
            ),
        )
        revision = graph.derive("scan", load)
        with graph.retain(revision):
            graph.remove_entry("scan")
            del load, source
            assert source_ref() is graph.file_source(str(path))
            np.testing.assert_array_equal(graph.data(revision).values, data.values)
        # A full collection can scan thousands of unrelated Qt objects.
        if source_ref() is not None:
            gc.collect()
        assert source_ref() is None
        assert graph.revision_ids == frozenset()
        assert str(path.resolve()) not in {
            f.path for f in psutil.Process().open_files()
        }


def _check_tool_operations():
    """Run the named selections and both forms of setting edit without Qt."""
    import erlab
    from erlab._provenance._kspace_conversion import KspaceConversionEdit
    from erlab._provenance._operations import (
        DenoiseOperation,
        FitParameterSelectionOperation,
        GoldCorrectionOperation,
        GoldEdgeOperation,
        ImageDerivativeOperation,
    )
    from erlab._provenance._operations._analysis import GoldShiftEdit
    from erlab.analysis.fit._parameter import _parameter_table
    from erlab.analysis.image.ml import _denoise

    graph = ProvenanceGraph()
    scan = _angle_scan()
    graph.add_source("scan", scan)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_denoise, "_load_session", lambda *a, **kw: (None, None))
        # Change the values so returning the original scan cannot pass.
        patch.setattr(_denoise, "_predict", lambda _, image, *a, **kw: 2 * image)
        denoise = DenoiseOperation(resize=8, tta=False)
        graph.derive("clean", Recipe.bind(denoise, Follow("scan")))
        xr.testing.assert_allclose(graph.data(graph.refresh("clean")), 2 * scan)
    derivative = ImageDerivativeOperation(
        method="diffn", kwargs={"coord": "eV", "order": 2}
    )
    graph.derive("result", Recipe.bind(derivative, Follow("scan")))
    xr.testing.assert_identical(
        graph.data(graph.refresh("result")),
        erlab.analysis.image.diffn(scan, "eV", order=2),
    )

    values = xr.DataArray([[2.0], [4.0]], coords={"y": [0, 1], "param": ["c1"]})
    errors = values.copy(data=np.array([[0.1], [np.nan]]))
    graph.add_source("table", _parameter_table(values, errors))
    for output, expected in (
        ("value", values),
        ("stderr", errors),
        ("value_valid_stderr", values.where(errors.notnull())),
    ):
        selection = FitParameterSelectionOperation(parameter="c1", output=output)
        graph.derive(output, Recipe.bind(selection, graph.tool_output("table", output)))
        xr.testing.assert_equal(
            graph.data(graph.refresh(output)), expected.sel(param="c1", drop=True)
        )

    model = xr.DataArray(
        [0.05, 0.01],
        coords={"param": ["c0", "c1"]},
        attrs={"gold_edge_model": "polynomial"},
    )
    graph.add_source("model", model)
    for name, operation in (
        ("edge", GoldEdgeOperation()),
        ("corrected", GoldCorrectionOperation()),
    ):
        graph.derive(
            name,
            Recipe.bind(
                operation, graph.tool_output("model", name), target=Follow("scan")
            ),
        )
    graph.update_tool_output(
        graph.tool_output("model", "corrected"), GoldShiftEdit(False)
    )
    assert not graph.is_stale("edge")
    xr.testing.assert_identical(
        graph.data(graph.refresh("corrected")),
        erlab.analysis.gold.correct_with_edge(scan, model, shift_coords=False),
    )

    binding = graph.tool_output("scan", "converted")
    graph.submit_tool_output("converted", binding, _conversion(scan, 4.1))
    graph.update_tool_output(
        binding,
        KspaceConversionEdit.capture(
            _conversion(scan, 4.7, dx=0.03), fields=("resolution",)
        ),
    )
    expected = _converted(scan, _conversion(scan, 4.1, dx=0.03))
    xr.testing.assert_identical(graph.data(graph.refresh("converted")), expected)


def _check_saved_operations():
    import erlab
    from erlab._provenance._model import parse_tool_provenance_operation
    from erlab._provenance._operations import (
        AffineCoordOperation,
        ConcatOperation,
        KspaceWorkFunctionOperation,
        NormalizeOperation,
        RemoveMeshOperation,
        RenameOperation,
        TransposeOperation,
    )

    data = xr.DataArray(
        np.array([-1, 1, 2, 6], dtype=np.float32).reshape(2, 2),
        dims=("y", "x"),
        coords={"x": np.arange(2, dtype=np.float32) * 1e-6, "ref": 21.2},
        name="signal",
        attrs={"sample": {"labels": ["original"]}},
    )
    before = data.copy(deep=True)
    # This expectation does not invoke the normalization helper under test.
    normalized = data.copy(
        data=np.array([[np.nan, np.nan], [0.5, 1.5]], dtype="float32")
    )
    setter_result = data.copy(deep=True)
    setter_result.kspace.analyzer_work_function = 4.2
    operand = (("data", "A"),)
    cases = [
        (RenameOperation(name="data"), operand, {"A": data}, data.rename("data")),
        (
            TransposeOperation(dims=("x", "y")),
            operand,
            {"A": data},
            data.transpose("x", "y"),
        ),
        (
            AffineCoordOperation(
                coord_name="x",
                scale=1,
                offset=21.2,
                offset_coord="ref",
                offset_coord_sign=-1,
            ),
            operand,
            {"A": data},
            data,
        ),
        (NormalizeOperation(dims=("x",)), operand, {"A": data}, normalized),
        (
            KspaceWorkFunctionOperation(work_function=4.2),
            operand,
            {"A": data},
            setter_result,
        ),
        (
            ConcatOperation(dim="part", input_count=3),
            (*operand, ("other_0", "B"), ("other_1", "A")),
            {"A": data, "B": -data},
            xr.concat([data, -data, data], dim="part"),
        ),
    ]
    spectrum = xr.DataArray(
        np.arange(1, 65, dtype=float).reshape(8, 8),
        dims=("alpha", "eV"),
        coords={"alpha": np.arange(8), "eV": np.arange(8)},
    )
    peaks = ((4, 4), (4, 6), (4, 2))
    args = {"first_order_peaks": peaks, "order": 1, "n_pad": 0, "roi_hw": 2}
    corrected, mesh = erlab.analysis.mesh.remove_mesh(spectrum, **args)
    for output, expected in (("corrected", corrected), ("mesh", mesh)):
        cases.append(
            (
                RemoveMeshOperation(**args, output=output),
                operand,
                {"A": spectrum},
                expected,
            )
        )
    for operation, slots, inputs, expected in cases:
        restored = parse_tool_provenance_operation(operation.model_dump(mode="json"))
        applied = Application.from_inputs(restored, slots)
        names = {key: f"input_{key}" for key in inputs}
        namespace = {names[k]: v.copy(deep=True) for k, v in inputs.items()}
        namespace.update(xr=xr, np=np, era=erlab.analysis)
        live = applied.apply(inputs)
        roots = tuple(DataRevision(key, None, True) for key in names)
        code = _emit_recorded_lineage(
            (*roots, DataRevision("output", applied, False)),
            source_names=names,
            output_name="result",
        )
        exec(code, namespace)  # noqa: S102
        for result in (live, namespace["result"]):
            assert result.dtype == expected.dtype
            xr.testing.assert_identical(result, expected)
    xr.testing.assert_identical(data, before)


def _check_saved_file_call(tmp_path):
    from erlab._provenance._files import _load_file_source_data, _resolve_load_func
    from erlab._provenance._model import (
        FileDataSelection,
        FileLoadSource,
        FileReplayCall,
    )

    expected = xr.DataArray(
        np.array([3, 7], dtype="float32"),
        dims="energy",
        name="counts",
        attrs={"unit": "Hz"},
    )
    path = tmp_path / "scan.nc"
    xr.Dataset({"other": -expected, "counts": expected}).to_netcdf(
        path, engine="h5netcdf"
    )
    selection = FileDataSelection(kind="dataset_variable", value="counts")
    resolved = _resolve_load_func((xr.load_dataset, {"engine": "h5netcdf"}, selection))
    call = FileReplayCall.model_validate_json(resolved.replay_call().model_dump_json())
    record = FileLoadSource(
        path=str(path),
        replay_call=call,
        loader_text=call.target,
        loader_label="Loader",
        kwargs_text="",
    )
    actual = _load_file_source_data(record)
    assert actual.dtype == expected.dtype
    xr.testing.assert_identical(actual, expected)
    from erlab._provenance._files import _registered_local_callable_loader

    saved_loader = _registered_local_callable_loader(call.target)
    restored = _resolve_load_func((saved_loader, call.kwargs, call.selection))
    namespace = {}
    exec(restored.load_code(path, assign="result"), namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["result"], expected)


def test_checkpoint_reuses_only_immutable_numeric_values():
    from erlab._provenance._checkpoint import _buffer_owner, checkpoint_data

    mutable = np.arange(12)
    saved = checkpoint_data(xr.DataArray(mutable)).values
    owner = _buffer_owner(saved)
    for values, share in (
        (saved, True),
        (mutable.view(type(owner)), False),
        (owner.copy(), False),
        (np.frombuffer(mutable.tobytes(), dtype=mutable.dtype), False),
        (mutable.view(), False),
    ):
        values.setflags(write=False)
        source = xr.DataArray(values, dims="x", attrs={"groups": [1]})
        owned = checkpoint_data(source)
        assert np.shares_memory(owned.values, source.values) is share
        owned.attrs["groups"].clear()
        assert source.attrs == {"groups": [1]}


@pytest.mark.parametrize("layout", ["fortran", "strided", "non_native", "annotated"])
def test_numeric_checkpoint_shares_its_own_read_only_slices(layout):
    from erlab._provenance._checkpoint import checkpoint_data

    raw = np.arange(1024**2, dtype="i4").reshape(1024, 1024)
    if layout == "fortran":
        raw = raw.T
    elif layout == "strided":
        raw = raw[::-2, ::2]
    elif layout == "non_native":
        raw = raw.astype(raw.dtype.newbyteorder("S"))
    elif layout == "annotated":
        raw = raw.view(np.dtype("i4", metadata={"sensor": "counts"}))
    expected = raw.copy()
    captured = checkpoint_data(xr.DataArray(raw))
    raw[:] = -1
    np.testing.assert_array_equal(captured.values, expected)
    assert captured.dtype == raw.dtype
    assert captured.dtype.metadata == raw.dtype.metadata
    if layout == "fortran":
        assert captured.values.flags.f_contiguous
    section = captured[::2]
    repeated = checkpoint_data(section)
    assert np.shares_memory(repeated.values, captured.values)
    with pytest.raises(ValueError, match="WRITEABLE"):
        repeated.values.setflags(write=True)


def test_whole_plot_shares_protected_values_with_the_source():
    from erlab._provenance._checkpoint import checkpoint_data
    from erlab._provenance._model import ReplayStep, selection

    source = checkpoint_data(xr.DataArray(np.arange(20.0), dims="x"))
    (view,) = ReplayStep.from_source_spec(selection())
    application = Application.from_inputs(view.operation, (("data", "scan"),))
    result = application.apply({"scan": source})
    assert result is not source
    assert np.shares_memory(result.values, source.values)
    assert not result.values.flags.writeable


def test_foreign_capsule_and_pickled_checkpoint_remain_independent():
    import pickle

    from erlab._provenance._checkpoint import _buffer_owner, checkpoint_data

    expected = np.arange(512**2, dtype="f4")
    producer = expected.copy()
    foreign = np.from_dlpack(producer)
    foreign.setflags(write=False)
    captured = checkpoint_data(xr.DataArray(foreign, dims="x", name="scan"))
    assert not np.shares_memory(captured.values, producer)
    producer[:] = -1
    np.testing.assert_array_equal(captured, expected)
    # The default NumPy pickle can restore writable values over a bytes object.
    # A fresh view of those bytes does not identify its independent writable peer.
    restored_input = pickle.loads(pickle.dumps(producer, protocol=4))
    foreign_bytes = _buffer_owner(restored_input)
    if type(foreign_bytes) is bytes and restored_input.flags.writeable:
        fresh_view = np.frombuffer(foreign_bytes, dtype=producer.dtype)
        protected = checkpoint_data(xr.DataArray(fresh_view))
        small = checkpoint_data(xr.DataArray(fresh_view[:8]))
        restored_input[0] = 37
        assert fresh_view[0] == 37
        assert protected.values[0] == small.values[0] == -1

    owner = _buffer_owner(captured.values)
    small_owner = _buffer_owner(checkpoint_data(captured[:8].copy(deep=True)).values)
    for protocol in (4, 5):
        plain = pickle.loads(pickle.dumps(small_owner, protocol=protocol))
        assert type(plain) is np.ndarray
        np.testing.assert_array_equal(plain, expected[:8])
        restored_owner = pickle.loads(pickle.dumps(owner, protocol=protocol))
        buffer = np.asarray(restored_owner)
        assert not np.shares_memory(buffer, captured.values)
        with pytest.raises(ValueError, match="WRITEABLE"):
            buffer.setflags(write=True)
        restored = pickle.loads(pickle.dumps(captured, protocol=protocol))
        xr.testing.assert_identical(restored, captured)
        edited = restored.copy(deep=True)
        edited.values[:] = 0
        np.testing.assert_array_equal(captured.values, expected)
        xr.testing.assert_identical(checkpoint_data(restored), captured)


@pytest.mark.parametrize("structured", [False, True])
def test_public_read_detaches_objects_in_deferred_results(graph, structured):
    import dask.array as da
    from dask import delayed

    class DeferredObjects:
        def input_slots(self):
            return ()

        def apply(self, data):
            # One durable delayed task can hand out the same Python objects.
            values = (
                np.array([([data.item()],)], dtype=[("scan", object)])
                if structured
                else np.array([{"scan": [data.item()]}], dtype=object)
            )
            return xr.DataArray(
                da.from_delayed(
                    delayed(lambda: values)(), shape=(1,), dtype=values.dtype
                )
            )

    graph.add_source("A", xr.DataArray(12))
    revision = graph.derive("B", Recipe.bind(DeferredObjects(), Follow("A")))
    graph.data(revision).values[0]["scan"].clear()
    assert graph.data(revision).values[0]["scan"] == [12]


@pytest.mark.parametrize("size", [1000, 10000])
def test_unrelated_workspace_rows_do_not_add_refresh_work(graph, size, monkeypatch):
    from erlab._provenance import Pin

    arr = xr.DataArray(1)
    source = graph.add_source("source", arr)
    graph.derive("child", Recipe.bind(Scale(2), Follow("source")))
    for n in range(size - 2):
        graph.add_source(f"row{n}", arr)
    visits = _record_planned_inputs(graph, monkeypatch)
    revision = graph.refresh("child")
    assert visits == [Follow("source"), Pin(source)]
    xr.testing.assert_identical(graph.data(revision), xr.DataArray(2))


def test_call_keeps_nested_input_references_distinct_from_literals():
    from erlab._provenance._calls import Call, InputRef

    primary = xr.DataArray(np.ones(2), dims="x")
    source = xr.DataArray([1, 2], dims="x", name="a")
    literal = np.array([3, 5], dtype=np.int16)
    call = Call.method(
        "assign_coords",
        args=({"data": InputRef("grid"), "|grid|": ("x", literal), "label": "grid"},),
    )
    result = call.evaluate({"data": primary, "grid": source})
    scope = {"a": primary.copy(), "b": source.copy(), "np": np}
    code = call.expression({"data": "a", "grid": "b"})
    exec("result = " + code, scope)  # noqa: S102
    expected = primary.assign_coords(
        {"data": source, "|grid|": ("x", literal), "label": "grid"}
    )
    for actual in (result, scope["result"]):
        xr.testing.assert_identical(actual, expected)
        assert actual.coords["|grid|"].dtype == np.int16


@pytest.fixture
def accepted_samples(graph):
    from erlab._provenance._document import RecordedHistory
    from erlab._provenance._operations import ThinOperation

    data = xr.DataArray(np.arange(8), dims="x")
    original = graph.add_source("scan", data)
    graph.add_source("next", data + 100)
    key = graph.derive(
        "result", Recipe.bind(ThinOperation(mode="global", factor=2), Follow("scan"))
    )
    graph.set_recipe(
        "result", Recipe.bind(ThinOperation(mode="global", factor=3), Follow("next"))
    )
    history = RecordedHistory.capture(
        graph.recorded_lineage(key),
        {key: "samples"},
        input_names={key: {"data": "scan"}},
    )
    return data, original, key, history


def test_metadata_ignores_obsolete_assignments_and_unchanged_cells(graph):
    from erlab._provenance._metadata import (
        MetadataCellEdit,
        MetadataField,
        plan_assignments,
    )
    from erlab._provenance._operations import AssignAttrsOperation

    scan = xr.DataArray([1.0], dims="x")
    graph.add_source("scan", scan)
    step = AssignAttrsOperation(attrs={"sample": "Au"})
    key = graph.derive("image", Recipe.bind(step, Follow("scan")))
    sample = MetadataField(kind="attribute", name="sample")
    unchanged = MetadataCellEdit(sample, "Au")
    revert = MetadataCellEdit(sample, revert=True)
    assert plan_assignments(graph, "image", graph.data(key), [unchanged]) is None
    for newer in (scan, scan.assign_attrs(sample="Ag")):
        assert plan_assignments(graph, "image", newer, [revert]) is None
    assert graph.current_revision("image") == key


def test_terminal_editor_requires_compatible_coordinates_without_reading_intensities():
    from dask.callbacks import Callback

    from erlab._provenance._metadata import editor_coordinates
    from erlab._provenance._operations import BoxcarFilterOperation, SortByOperation

    scan = xr.DataArray(np.ones((4, 5)), dims=("x", "y")).chunk(x=1)
    scan = scan.assign_coords(energy=scan * 2)
    with Callback(pretask=lambda *_: pytest.fail("Read intensities to open an editor")):
        for op in (
            BoxcarFilterOperation(size={"eV": 3}),
            SortByOperation(variables=("energy",)),
        ):
            assert editor_coordinates((op,), lambda: scan) is None
        result = editor_coordinates(
            (BoxcarFilterOperation(size={"x": 3}),), lambda: scan
        )
        assert result.dims == scan.dims
        assert result.chunks == scan.chunks


def test_copy_rejects_disconnected_calculations_and_stale_steps(
    graph, accepted_samples
):
    from erlab._provenance._document import SelectedSteps
    from erlab._provenance._operations import RenameOperation

    _, _, key, _ = accepted_samples
    other = graph.derive(
        "sibling", Recipe.bind(RenameOperation(name="other"), Follow("scan"))
    )

    def select(*blocks):
        return SelectedSteps.capture(
            graph, blocks, output_name=lambda _: "result", input_names=lambda _: {}
        )

    with pytest.raises(ValueError, match="connected steps"):
        select((key, 0, (0,)), (other, 0, (1,)))
    with pytest.raises(ValueError, match="changed"):
        select((key, 1, ()))
    with pytest.raises(ValueError, match="Select a calculation"):
        select()

    # Check the same constraints after the data went through the clipboard.
    copied = select((key, 0, ()))
    payload = copied.model_dump(mode="json")
    source = next(iter(set(payload["history"]["revisions"]) - set(payload["selected"])))
    for extra, reason in ((copied.selected[-1], "one result"), (source, "connected")):
        corrupt = dict(payload, selected=[extra, *copied.selected])
        with pytest.raises(ValueError, match=reason):
            SelectedSteps.model_validate(corrupt).lineage()


def test_portable_program_cannot_substitute_an_unrelated_local_scan(accepted_samples):
    from erlab._provenance._model import ScriptInput, script

    scan, original, _, history = accepted_samples
    history.scripts[original] = script(
        seed_code="scan = source * 2",
        start_label="Double",
        script_inputs=(
            ScriptInput(name="source", node_uid="foreign", revision_id="missing"),
        ),
        active_name="scan",
    )
    store = _ProvenanceRevisionStore()
    receiver = ProvenanceGraph(checkpoints=store)
    receiver.add_source("foreign", scan + 100)
    result = scan.thin(x=2)
    current = store.add(result)
    held = store.revision_ids
    # Keep the supplied checkpoint if the program's actual input did not travel.
    assert history.admit(receiver, "copy", current, None, None) is None
    assert "copy" not in receiver
    assert not receiver.followers("foreign")
    assert store.revision_ids == held
    xr.testing.assert_identical(store._captured_data(current), result)


def test_portable_calculation_rejects_an_unrelated_code_owner(accepted_samples):
    from erlab._provenance._document import RecordedHistory

    _, _, _, history = accepted_samples
    saved = history.model_dump(mode="json")
    saved["calculations"][0]["code_owner"] = "foreign"
    with pytest.raises(ValueError, match="code owner"):
        RecordedHistory.model_validate(saved)


def test_admit_portable_history_keeps_its_labels_and_fresh_ids(accepted_samples):
    scan, original, key, history = accepted_samples
    store = _ProvenanceRevisionStore()
    receiver = ProvenanceGraph(checkpoints=store)
    result = scan.thin(x=2)
    current = store.add(result)
    assert history.admit(receiver, "copy", current, None, None) == ()
    assert receiver.current_revision("copy") == current != key
    assert not receiver.has_revision(original)
    xr.testing.assert_identical(receiver.data(current), result)
    assert dict(store.input_labels(current))["data"].name == "scan"
    assert not receiver.followed_entries("copy")


def test_portable_history_uses_only_accepted_inputs(accepted_samples):
    from erlab._provenance._model import parse_tool_provenance_spec

    data, original, key, history = accepted_samples
    saved = history.model_dump(mode="json")
    assert set(saved["revisions"]) == {key, original}
    assert len(saved["calculations"]) == 1
    spec = parse_tool_provenance_spec(saved)
    namespace = {"scan": data}
    exec(spec.display_code(), namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["samples"], data.thin(x=2))


@pytest.mark.parametrize("cycle", [False, True])
def test_portable_history_rejects_invalid_edges(accepted_samples, cycle):
    from erlab._provenance._model import parse_tool_provenance_spec

    _, _, key, history = accepted_samples
    saved = history.model_dump(mode="json")
    saved["revisions"][key]["operands"][0][1] = key if cycle else "missing"
    with pytest.raises(
        ValueError, match="cycle" if cycle else "Missing recorded revision"
    ):
        parse_tool_provenance_spec(saved)


def test_replacing_a_portable_name_keeps_the_original_calculation(accepted_samples):
    scan, original, key, history = accepted_samples
    spec = history.as_spec()
    renamed = spec.append_final_rename("old").append_final_rename("new")
    saved = renamed.model_dump(mode="json")
    (root,) = saved["roots"]
    assert set(saved["revisions"]) == {original, key, root}
    assert len(saved["calculations"]) == 2
    namespace = {"scan": scan}
    exec(renamed.display_code(), namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["samples"], scan.thin(x=2).rename("new"))


def test_composed_python_uses_the_recorded_input_after_export(accepted_samples):
    from erlab._provenance._model import (
        compose_full_provenance,
        parse_tool_provenance_spec,
        script,
    )
    from erlab._provenance._operations import ScriptCodeOperation

    scan, _original, key, history = accepted_samples
    local = script(
        ScriptCodeOperation(label="Double", code="derived = derived * 2"),
        start_label="Use samples",
        active_name="derived",
    )
    composed = compose_full_provenance(
        history.as_spec(), local, script_context_names=("derived",)
    )
    copy = parse_tool_provenance_spec(composed.model_dump(mode="json"))
    assert copy.root_input.revision_id == key
    namespace = {"scan": scan}
    exec(copy.display_code(), namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["derived"], scan.thin(x=2) * 2)


@pytest.mark.parametrize("selected", [False, True])
def test_composing_a_script_shares_the_recorded_primary_and_other_inputs(
    accepted_samples, selected
):
    from erlab._provenance._model import (
        ScriptInput,
        compose_full_provenance,
        parse_tool_provenance_spec,
        script,
        selection,
    )
    from erlab._provenance._operations import (
        IselOperation,
        RenameOperation,
        ScriptCodeOperation,
    )

    scan, original, key, history = accepted_samples
    parent = history.append((RenameOperation(name="renamed"),), "values")
    (renamed,) = parent._recording.roots
    relative = selection(IselOperation(kwargs={"x": 1})) if selected else None
    local = script(
        ScriptCodeOperation(label="Add", code="out = left + right"),
        start_label="Use samples",
        active_name="out",
        primary_input="left",
        script_inputs=(
            ScriptInput(
                name="left",
                revision_id=key,
                resolved_revision_id=key,
                source_spec=relative,
            ),
            ScriptInput(name="right", revision_id=key, resolved_revision_id=key),
        ),
    ).model_copy(update={"recorded_inputs": history})
    composed = compose_full_provenance(parent, local)
    restored = parse_tool_provenance_spec(composed.model_dump(mode="json"))
    left, right = restored.script_inputs
    assert left.producer_revision_id == renamed
    assert left.resolved_revision_id == (None if selected else renamed)
    assert right.producer_revision_id == key
    assert set(restored.recorded_inputs.roots) == {renamed, key}
    assert set(restored.recorded_inputs.revisions) == {original, key, renamed}
    namespace = {"scan": scan}
    code = restored.display_code()
    exec(code, namespace)  # noqa: S102
    assert code.count(".thin(") == 1
    values = scan.thin(x=2)
    left_values = values.rename("renamed")
    expected = (left_values.isel(x=1) if selected else left_values) + values
    xr.testing.assert_identical(namespace["out"], expected)


def test_composing_histories_rejects_different_calculations_with_the_same_id(
    accepted_samples,
):
    from erlab._provenance._model import parse_tool_provenance_spec

    _, _, _, history = accepted_samples
    changed = history.model_dump(mode="json")
    changed["calculations"][0]["operation"]["factor"] = 3
    incoming = parse_tool_provenance_spec(changed)._script_with_recorded_input()
    with pytest.raises(ValueError, match="Conflicting recorded revision"):
        history.bind_inputs(incoming)


def test_native_records_and_code_keep_only_operation_arguments(graph):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import NormalizeOperation, ReductionOperation

    scan = xr.DataArray(
        [[1.0, 3.0], [2.0, 4.0]], dims=("x", "y"), attrs={"unit": "count"}
    )
    source = graph.add_source("scan", scan)
    with xr.set_options(keep_attrs=True):
        key = graph.derive(
            "result", Recipe.bind(NormalizeOperation(dims=("x",)), Follow("scan"))
        )
    with xr.set_options(keep_attrs=False):
        operation = ReductionOperation(method="mean", dim="x", keep_attrs=True)
        edited = graph.edit_application("result", key, operation)
        expected = scan.mean("x", keep_attrs=True)
        xr.testing.assert_identical(graph.data(edited), expected)
        refreshed = graph.refresh("result")
        xr.testing.assert_identical(graph.data(refreshed), expected)
        code = _emit_recorded_lineage(
            graph.recorded_lineage(refreshed),
            output_name="result",
            source_names={source: "input_data"},
        )
        assert "set_options" not in code
        scope = {"input_data": scan}
        exec(code, scope)  # noqa: S102
        xr.testing.assert_identical(scope["result"], expected)
        records = GraphDocument.capture(graph).model_dump()["calculations"]
        assert records
        assert all(set(record) == {"operation"} for record in records)


def test_native_filters_and_rechunking_need_no_execution_context(graph, monkeypatch):
    from erlab._provenance._operations import ChunkOperation, NormalizeOperation
    from erlab._provenance._settings import ExecutionSettings
    from erlab.extensions._routine import routine_processes

    def unexpected(*args, **kwargs):
        pytest.fail("A native calculation requested an interpreter or its settings")

    monkeypatch.setattr(ExecutionSettings, "capture", unexpected)
    monkeypatch.setattr(routine_processes, "run", unexpected)
    data = xr.DataArray(np.arange(1.0, 17.0), dims="x").chunk({"x": 4})
    graph.add_source("scan", data)
    key = graph.derive(
        "chunked", Recipe.bind(ChunkOperation.capture("auto"), Follow("scan"))
    )
    graph.set_display_operation("chunked", NormalizeOperation(dims=("x",)))
    assert graph.data(key).chunks == data.chunk("auto").chunks
    xr.testing.assert_identical(
        graph.data(graph.current_revision("chunked")), data / data.mean()
    )


def test_graph_runs_only_the_recorded_routine_source(tmp_path):
    import contextlib
    import hashlib
    import os

    from erlab._provenance._operations import ExtensionRoutineOperation
    from erlab.extensions import ExtensionImportError

    script = tmp_path / "scale.py"
    payload = f"""import os
import xarray as xr
from erlab.extensions import routine

@routine()
def scale(data: xr.DataArray, factor: float) -> xr.DataArray:
    if os.getpid() == {os.getpid()}:
        raise RuntimeError("Ran user code in the host")
    return data * factor
""".encode()
    digest = hashlib.sha256(payload).hexdigest()
    operation = ExtensionRoutineOperation(
        script_name=script.name,
        source_hash=digest,
        routine_id="scale",
        routine_name="Scale",
        parameters={"factor": 3.0},
    )
    raw = xr.DataArray([1.0, 4.0], dims="x", attrs={"units": "counts"})
    supplied = payload
    available = True
    suppress_error = False

    @contextlib.contextmanager
    def source(name, source_hash, routine_id):
        assert (name, source_hash, routine_id) == (script.name, digest, "scale")
        try:
            yield script, supplied
        except ExtensionImportError:
            if suppress_error:
                return
            raise
        if not available:
            raise PermissionError("Revoked during execution")

    graph, jobs = _worker_graph(routine_source=source)
    input_id = graph.add_source("input", raw)
    with xr.set_options(keep_attrs=True):
        recipe = Recipe.bind(operation, Follow("input"))
    with xr.set_options(keep_attrs=False):
        key = graph.derive("child", recipe)
    xr.testing.assert_identical(graph.data(key), raw.copy(data=raw.values * 3))

    with xr.set_options(keep_attrs=True):
        graph.register_tool(
            "editor",
            (ToolInput("data", Follow("input"), input_id, primary=True),),
            {},
            operation,
        )
        xr.testing.assert_identical(
            graph.data(graph.current_revision("editor")), graph.data(key)
        )

        with patch.object(Calculation, "synchronous", False):
            graph.apply_tool(
                "editor", operation.model_copy(update={"parameters": {"factor": 4.0}})
            )
            _finish_one(graph, jobs)
        xr.testing.assert_identical(
            graph.data(graph.current_revision("editor")), raw.copy(data=raw.values * 4)
        )
        graph.replace("input", Recipe.bind(Scale(2), Follow("input")))
    supplied = payload.replace(b"data * factor", b"data / factor")

    with pytest.raises(ExtensionImportError, match="hash"):
        graph.refresh("child")
    assert graph.current_revision("child") == key
    suppress_error = True
    with pytest.raises(RuntimeError, match="suppressed"):
        graph.refresh("child")
    assert graph.current_revision("child") == key
    supplied = payload
    available = False
    with pytest.raises(PermissionError, match="Revoked"):
        graph.refresh("child")
    assert graph.current_revision("child") == key
    available = True
    updated = graph.refresh("child")
    xr.testing.assert_identical(graph.data(updated), raw.copy(data=raw.values * 6))


def test_worker_application_keeps_saved_options_at_dispatch(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from erlab._provenance._operations import ExtensionRoutineOperation
    from erlab.extensions import _api

    script = tmp_path / "scale.py"
    script.write_text(
        """import xarray as xr
from erlab.extensions import routine

@routine()
def scale(data: xr.DataArray) -> xr.DataArray:
    return data * 2
"""
    )
    source_hash = hashlib.sha256(script.read_bytes()).hexdigest()
    monkeypatch.setattr(
        _api,
        "_resolve_registered_script_capability",
        lambda *_: SimpleNamespace(registered_path=script, source_hash=source_hash),
    )

    operation = ExtensionRoutineOperation(
        script_name=script.name,
        source_hash=source_hash,
        routine_id="scale",
        routine_name="Scale",
        parameters={},
        execution_options={"keep_attrs": False},
    )
    with xr.set_options(keep_attrs=True, arithmetic_broadcast=False):
        recipe = Recipe.bind(operation, Follow("A"))
        applied = Application.from_inputs(operation, (("data", "revision"),))
    assert applied.operation == recipe.operation
    assert applied.operation.execution_options["keep_attrs"] is False
    assert applied.operation.execution_options["arithmetic_broadcast"] is False
    code = _emit_recorded_lineage(
        (DataRevision("revision", None, True), DataRevision("output", applied, False)),
        source_names={"revision": "data"},
        output_name="result",
    )
    assert "with xr.set_options" not in code
    assert "'keep_attrs': False" in code
    namespace = {"data": xr.DataArray([2.0], attrs={"units": "counts"})}
    exec(code, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["result"], xr.DataArray([4.0]))


def test_copied_array_method_uses_edited_arguments():
    from erlab._provenance._operations import RenameOperation, TransposeOperation

    source = xr.DataArray([[1], [2]], dims=("x", "y"), name="source")
    rename = RenameOperation(name="first")
    assert rename.apply(source).name == "first"
    updated = rename.model_copy(update={"name": "next"})
    assert updated.apply(source).name == "next"
    assert updated.model_dump(mode="json") == RenameOperation(name="next").model_dump(
        mode="json"
    )
    transpose = TransposeOperation(dims=("y", "x"))
    assert transpose.apply(source).dims == ("y", "x")
    assert (
        transpose.model_copy(update={"dims": ("x", "y")}, deep=True).apply(source).dims
        == source.dims
    )


def test_foreign_dask_graph_with_guarded_name_keeps_its_actual_tasks(tmp_path):
    import dask.array as da

    from erlab._provenance._checkpoint import (
        FileVersion,
        _guard_file_variables,
        _read_versioned_file,
    )

    path = tmp_path / "source.nc"
    original = xr.DataArray(np.arange(8), dims="x", name="scan")
    original.to_netcdf(path, engine="h5netcdf")
    version = FileVersion.capture(path)
    with _read_versioned_file(
        xr.open_dataarray, path, {"engine": "h5netcdf", "chunks": {}}, version
    ) as source:
        # A different graph may use exactly the same public collection name.
        name = source.data.name
        foreign = da.Array(
            {(name, 0): np.arange(8)[::-1]}, name, ((8,),), dtype=source.dtype
        )
        guarded = _guard_file_variables(xr.DataArray(foreign, dims="x"), version)
        np.testing.assert_array_equal(guarded.compute(), np.arange(8)[::-1])
        replacement = tmp_path / "changed.nc"
        replacement.touch()
        replacement.replace(path)
        with pytest.raises(OSError, match="has changed"):
            guarded.compute()


@pytest.mark.parametrize("command", ["refresh", "reload"])
def test_closed_producer_retains_last_displayed_revision_for_each_slot(graph, command):
    source = graph.add_source("input", xr.DataArray(2))
    assert graph.next_inputs("input") == ()
    produced = graph.derive("scale", Recipe.bind(Scale(3), Follow("input")))
    graph.derive("sum", Recipe.bind(Add(), Follow("scale"), other=Follow("scale")))
    graph.replace("input", Recipe.bind(Scale(5), Follow("input")))
    assert graph.is_stale("scale")
    graph.remove_entry("scale")

    expected_slots = (("data", produced), ("other", produced))
    assert graph.next_inputs("sum") == expected_slots
    assert graph.is_virtual(produced)
    plan = graph.plan_update("sum", command=command)
    assert plan.current_inputs == (("scale", produced),)
    assert plan.entries == ("sum",)
    updated = getattr(graph, command)("sum")
    assert (
        tuple(graph.revision(updated).producer.revisions_by_slot().items())
        == expected_slots
    )
    assert [r.revision_id for r in graph.recorded_lineage(updated)] == [
        source,
        produced,
        updated,
    ]
    xr.testing.assert_identical(graph.data(updated), xr.DataArray(12))

    graph.remove_entry("sum")
    for query in (graph.auto_error, graph.is_stale):
        with pytest.raises(KeyError, match="sum"):
            query("sum")
    with pytest.raises(KeyError, match=updated):
        graph.is_virtual(updated)


def test_historical_edit_keeps_the_closed_inputs_last_revision_for_refresh(graph):
    original = graph.add_source("A", xr.DataArray(1))
    b = graph.derive("B", Recipe.bind(Scale(2), Follow("A")))
    last = graph.replace("A", Recipe.bind(Scale(10), Follow("A")))
    graph.remove_entry("A")

    edited = graph.edit_application("B", b, Scale(3))
    assert graph.revision(edited).producer.revisions_by_slot() == {"data": original}
    assert graph.next_inputs("B") == (("data", last),)
    assert graph.is_stale("B")
    xr.testing.assert_identical(graph.data(edited), xr.DataArray(3))
    xr.testing.assert_identical(graph.data(graph.refresh("B")), xr.DataArray(30))
    assert not graph.is_stale("B")


def test_tool_output_replays_each_accepted_preview_after_editor_closes(graph):
    from erlab._provenance._operations import FillNaOperation, TransposeOperation

    raw = xr.DataArray([[np.nan, 1.0]], dims=("x", "y"))
    source = graph.add_source("raw", raw)
    transpose = TransposeOperation(dims=("y", "x"))
    graph.register_tool(
        "editor", (ToolInput("data", Follow("raw"), source, primary=True),), {}
    )

    graph.apply_tool("editor", FillNaOperation(value=0))
    first = graph.current_revision("editor")
    output = graph.derive("output", Recipe.bind(transpose, Follow("editor")))
    assert graph.history_output_name(first) == "derived"
    assert graph.history_block(first)[0] == (graph.revision(first).producer,)
    assert graph.history_output_name(output) == "derived"
    graph.apply_tool("editor", FillNaOperation(value=2))
    assert graph.is_stale("output")
    graph.remove_entry("editor")
    assert graph.is_virtual(first)
    xr.testing.assert_identical(graph.data(first), raw.fillna(0.0))
    xr.testing.assert_identical(graph.data(output), raw.fillna(0.0).T)
    xr.testing.assert_identical(graph.data(graph.refresh("output")), raw.fillna(2.0).T)
    xr.testing.assert_identical(graph.data(source), raw)


def test_pending_tool_steps_survive_restore_and_revert(graph):
    from erlab._provenance._document import GraphDocument

    raw = _angle_scan()
    graph.add_source("tool", raw)
    binding = graph.tool_output("tool", "converted")
    original = _conversion(raw)
    graph.submit_tool_output("result", binding, original)
    output = graph.current_revision("result")
    steps = _conversion(raw, 4.1)
    graph.update_tool_output(binding, _change_conversion(steps))
    assert graph.is_stale("result")
    assert graph.current_revision("result") == output
    graph.update_tool_output(binding, _change_conversion(original))
    assert not graph.is_stale("result")
    assert graph.current_revision("result") == output
    graph.update_tool_output(binding, _change_conversion(steps))

    restored = ProvenanceGraph()
    document = GraphDocument.capture(graph)
    GraphDocument.model_validate_json(document.model_dump_json()).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    assert restored.is_stale("result")
    xr.testing.assert_identical(restored.data(output), _converted(raw, original))
    refreshed = restored.refresh("result")
    xr.testing.assert_identical(restored.data(refreshed), _converted(raw, steps))
    assert not restored.is_stale("result")
    restored.update_tool_output(binding, _change_conversion(original))
    restored.update_tool_output(binding, _change_conversion(steps))
    assert not restored.is_stale("result")
    assert restored.current_revision("result") == refreshed
    restored.update_tool_output(binding, _change_conversion(original))
    restored.adopt_checkpoint("tool", "changed", raw + 4)
    restored.update_tool_output(binding, _change_conversion(steps))
    assert restored.is_stale("result")
    xr.testing.assert_identical(
        restored.data(restored.refresh("result")), _converted(raw + 4, steps)
    )


def test_tool_view_owns_only_its_group_across_copy_and_restore(graph):
    from erlab._provenance import Pin
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._duplicate import EntryBranch
    from erlab._provenance._operations import (
        ClipOperation,
        ConcatOperation,
        IselOperation,
    )

    raw = _angle_scan()
    original = _conversion(raw, 4.1)
    steps = _conversion(raw)
    reference = _converted(raw, original) + 4
    graph.add_source("editor", raw)
    pin = graph.add_source("reference", reference)
    view = graph.tool_output("editor", "converted")
    with pytest.raises(ValueError, match="complete group"):
        graph.submit_tool_output("result", view, original[:1])
    graph.submit_tool_output("result", view, original)
    assert not graph.is_stale("result")
    graph.replace(
        "result",
        Recipe.bind(
            ConcatOperation(dim="scan", input_count=3),
            Follow("result"),
            other_0=Pin(pin),
            other_1=Follow("result"),
        ),
    )
    # A crop changes the image geometry and cannot be a display filter.
    accepted = graph.current_revision("result")
    with pytest.raises(ValueError, match="shape"):
        graph.set_display_operation("result", IselOperation(kwargs={"kx": slice(0, 2)}))
    assert graph.current_revision("result") == accepted
    displayed = graph.set_display_operation("result", ClipOperation(max=2))
    graph.adopt_checkpoint("reference", "replacement", raw + 10)
    before = graph.workspace_version
    graph.update_tool_output(view, _change_conversion(original))
    assert graph.workspace_version == before
    graph.update_tool_output(view, _change_conversion(steps))
    assert graph.is_stale("result")
    assert graph.current_revision("result") == displayed
    EntryBranch(graph, {"editor": "copy", "result": "copy-result"}).attach({})

    restored = ProvenanceGraph()
    document = GraphDocument.capture(graph)
    GraphDocument.model_validate_json(document.model_dump_json()).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    assert restored.tool_views("copy") == ("converted",)
    assert restored.tool_views("editor") == ("converted",)
    restored.update_tool_output(view, _change_conversion(original))
    assert not restored.is_stale("result")
    assert restored.is_stale("copy-result")
    revision = restored.refresh("copy-result")
    converted = _converted(raw, steps)
    expected = xr.concat([converted, reference, converted], dim="scan")
    xr.testing.assert_identical(restored.data(revision), expected.clip(max=2))
    joined = restored.revision(restored.source_revision("copy-result")).producer
    assert joined.operands[0][1] == joined.operands[2][1]
    assert joined.revisions_by_slot()["other_0"] == pin
    assert restored.current_revision("result") == displayed


@pytest.mark.parametrize("grouped", [False, True])
def test_deleting_tool_step_does_not_transfer_ownership_to_next_step(graph, grouped):
    from erlab._provenance import HistoryChange
    from erlab._provenance._model import stamp_operation_group
    from erlab._provenance._operations import IselOperation, RenameOperation

    raw = xr.DataArray(np.arange(8), dims="x")
    graph.add_source("editor", raw)
    view = graph.tool_output("editor", "cut")
    steps = (IselOperation(kwargs={"x": slice(2, None)}),)
    if grouped:
        steps = stamp_operation_group(
            (*steps, RenameOperation(name="cut")), kind="selection"
        )
    graph.submit({"cut": Recipe.bind(steps[0], view)}, then={"cut": steps[1:]})
    key = graph.current_revision("cut")
    later = IselOperation(kwargs={"x": slice(None, 3)})
    graph.replace("cut", Recipe.bind(later, Follow("cut")))
    graph.change_history([HistoryChange("cut", key, "delete")])
    assert graph.image_input("cut") == Follow("editor")
    assert graph.tool_views("editor") == ()
    graph.update_tool_output(view, _change_conversion(_conversion(_angle_scan())))
    assert not graph.is_stale("cut")
    graph.adopt_checkpoint("editor", "new", raw + 100)
    xr.testing.assert_identical(graph.data(graph.refresh("cut")), raw[:3] + 100)


@patch.object(Calculation, "synchronous", False)
def test_tool_output_reapplies_accepted_inputs_without_refresh():
    from erlab._provenance._operations import (
        ArithmeticOperation,
        ConcatOperation,
        IselOperation,
    )

    def unexpected(*args):
        pytest.fail("Reapplying the accepted result asked the host for a new input")

    graph, jobs = _worker_graph()
    data = xr.DataArray(np.arange(6), dims="x")
    from erlab._provenance import Pin

    raw = graph.add_source("scan", data)
    graph.adopt_checkpoint("target", "second", data + 1)
    graph.register_tool(
        "editor",
        (
            ToolInput("data", Follow("scan"), raw, primary=True),
            ToolInput(
                "reference",
                Pin("third"),
                "third",
                views=(("compare", "other_1"),),
                fixed_role="source",
            ),
            ToolInput(
                "target", Follow("target"), "second", views=(("compare", "other_0"),)
            ),
        ),
        {"third": data + 2},
    )
    graph.apply_tool("editor", ArithmeticOperation.from_scalar("+", 0))
    _finish_one(graph, jobs)
    with pytest.raises(TypeError, match="calculation"):
        graph.reapply("editor")
    view = graph.tool_output("editor", "compare")
    operation = ConcatOperation(dim="scan", input_count=3)
    with pytest.raises(ValueError, match="slots"):
        graph.submit_tool_output(
            "result", graph.tool_output("editor", "undeclared"), (operation,)
        )
    graph.submit_tool_output("result", view, (operation,))
    result = graph.current_revision("result")
    assert graph.reapply("result") == result
    graph.replace(
        "result",
        Recipe.bind(IselOperation(kwargs={"x": slice(1, 4)}), Follow("result")),
    )
    # Changing the concatenation belongs to History. Reapplying the output
    # and accepting another run must preserve that independent change.
    edit = graph.operation_change(
        "result", result, (ConcatOperation(dim="run", input_count=3),)
    )
    graph.change_history([edit])
    graph.set_checkpoint_stale("editor", stale=True)
    displayed = graph.reapply("result")
    expected = xr.concat([data, data + 1, data + 2], dim="run").isel(x=slice(1, 4))
    xr.testing.assert_identical(graph.data(displayed), expected)
    assert graph.is_stale("editor")
    assert graph.is_stale("result")
    joined = graph.revision(graph.revision(displayed).producer.operands[0][1]).producer
    assert tuple(joined.revisions_by_slot().items())[1:] == (
        ("other_0", "second"),
        ("other_1", "third"),
    )
    assert joined.origin("other_1").role == "source"
    graph.adopt_checkpoint("target", "new", data + 20)
    assert graph.refresh("editor") is None
    ((request, run),) = jobs
    run()
    graph.finish_worker(request)
    expected = xr.concat([data, data + 20, data + 2], dim="run")
    xr.testing.assert_identical(
        graph.data(graph.refresh("result")), expected.isel(x=slice(1, 4))
    )
    assert not graph.is_stale("result")


def _reference_with_target(graph):
    reference = graph.add_source("raw", xr.DataArray([1.0]))
    sample = graph.add_source("sample", xr.DataArray([2.0]))
    graph.register_tool(
        "editor",
        (
            ToolInput(
                "sample", Follow("sample"), sample, views=(("corrected", "target"),)
            ),
            ToolInput("scan", Follow("raw"), reference, primary=True),
        ),
        {},
    )


def test_tool_cannot_hide_a_live_operand_inside_an_earlier_step(graph):
    from erlab._provenance import EarlierStep

    graph.add_source("raw", xr.DataArray(3))
    total = graph.derive("total", Recipe.bind(Scale(2), Follow("raw")))
    scaled = graph.derive("scaled", Recipe.bind(Scale(3), EarlierStep(total)))
    before = graph.followers("raw")
    with pytest.raises(ValueError, match="live source"):
        graph.register_tool(
            "editor",
            (ToolInput("data", EarlierStep(scaled), scaled, primary=True),),
            {},
        )
    assert not graph.has_source("editor")
    assert graph.followers("raw") == before


def test_request_reads_only_calculation_operands(graph, monkeypatch):
    _reference_with_target(graph)
    read = graph.read_operand
    reads = []

    def observe(item, *args, **kwargs):
        reads.append(item.name)
        return read(item, *args, **kwargs)

    monkeypatch.setattr(graph, "read_operand", observe)
    graph.adopt_checkpoint("raw", "next", xr.DataArray([3.0]))
    graph.refresh("editor")
    assert reads == ["scan"]
    assert graph.current_revision("editor") == graph.current_revision("raw")


def test_followed_target_outlives_window_without_an_open_view(graph):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._duplicate import EntryBranch

    _reference_with_target(graph)
    graph.adopt_checkpoint("sample", "new-sample", xr.DataArray([3.0]))
    assert not graph.is_stale("editor")
    assert graph.followers("sample") == ()
    assert graph.followed_entries("editor") == {"raw"}
    assert list(graph.update_inputs("editor")) == [("scan", Follow("raw"))]
    graph.remove_entry("sample")
    assert not graph.is_stale("editor")
    assert graph.tool_target("editor", "sample").revision_id == "new-sample"

    restored = ProvenanceGraph()
    GraphDocument.capture(graph).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    EntryBranch(restored, {"editor": "duplicate"}).attach({})
    restored.remove_entry("editor")
    target = restored.tool_target("duplicate", "sample")
    assert target.revision_id == "new-sample"
    assert restored.read_operand(target).item() == 3.0
    restored.remove_entry("duplicate")
    assert not restored.has_source(target.node_uid)


@patch.object(Calculation, "synchronous", False)
def test_tool_result_and_changed_targets_publish_together():
    from erlab._provenance._operations import ConcatOperation, FillNaOperation

    graph, jobs = _worker_graph()
    data = xr.DataArray([np.nan, 1.0], dims="x")
    compare = ConcatOperation(dim="run", input_count=2)
    graph.adopt_checkpoint("raw", "first-raw", data)
    # Both views compare the accepted result with the very same raw operand.
    scan = ToolInput(
        "scan",
        Follow("raw", "source"),
        "first-raw",
        primary=True,
        views=(("one", "other_0"), ("two", "other_0")),
    )
    graph.register_tool("editor", (scan,), {})

    graph.apply_tool("editor", FillNaOperation(value=0))
    _finish_one(graph, jobs)
    first = graph.current_revision("editor")
    for name in ("one", "two"):
        graph.submit_tool_output(name, graph.tool_output("editor", name), (compare,))
    graph.adopt_checkpoint("raw", "next-raw", data + 10)
    before = graph.workspace_version
    revisions = graph.revision_ids
    assert graph.refresh("editor") is None
    ((request, run),) = jobs
    with pytest.raises(ValueError, match="refresh"):
        graph.apply_tool("editor", FillNaOperation(value=9))
    assert graph.revision_ids == revisions
    assert graph.workspace_version == before
    assert graph.current_revision("editor") == first
    assert graph.next_inputs("one") == (
        ("data", Follow("editor", view_id="one")),
        ("other_0", "first-raw"),
    )

    observed = {}

    def observe():
        for name in ("one", "two"):
            observed[name] = (graph.current_revision("editor"), graph.next_inputs(name))

    from contextlib import nullcontext

    graph._install = lambda updates: nullcontext(Installation(after_commit=observe))
    run()
    graph.finish_worker(request)
    graph._install = None
    assert graph.workspace_version[0] == before[0] + 1
    current = graph.current_revision("editor")
    assert current != first
    for name in ("one", "two"):
        assert observed[name] == (current, (("data", current), ("other_0", "next-raw")))
        accepted = graph.revision(graph.refresh(name)).producer
        assert accepted.origin("other_0").role == "source"
        expected = xr.concat([(data + 10).fillna(0), data + 10], dim="run")
        xr.testing.assert_identical(graph.data(graph.current_revision(name)), expected)


def _calculate_pair(graph, uid, primary, secondary, slot="second"):
    """Run two cheap operations on the same selection in place of a full mesh FFT."""
    from dataclasses import replace

    run = Calculation.run

    def pair(self, *args, **kwargs):
        left = run(self, *args, **kwargs)
        right = run(replace(self, operations=(secondary,)), *args, **kwargs)
        return replace(left, secondary=(right.data,))

    with (
        patch.object(Calculation, "run", pair),
        patch.object(Calculation, "secondary_steps", ((slot, secondary),)),
    ):
        graph.apply_tool(uid, primary)
    return graph.current_revision(uid), graph.tool_result_revisions(uid)[slot]


def test_accepted_tool_uses_one_selection_for_all_results(graph):
    from erlab._provenance._operations import ConcatOperation, IselOperation

    data = xr.DataArray([1.0, 2.0, 3.0], dims="x")
    raw = graph.add_source("source", data)
    reference = graph.add_source("reference", data[1:])
    selected = IselOperation(kwargs={"x": slice(1, None)})
    operation = ConcatOperation(dim="run", input_count=2)
    table = xr.concat([data[1:], data[1:]], dim="run")
    graph.register_tool(
        "editor",
        (
            ToolInput("reference", Follow("reference", "source"), reference),
            ToolInput(
                "data", Follow("source", "source"), raw, (selected,), primary=True
            ),
        ),
        {},
    )
    primary, secondary = _calculate_pair(graph, "editor", operation, operation)
    first = graph.revision(primary).producer
    second = graph.revision(secondary).producer
    assert first.operands == second.operands
    chosen = first.operands[0][1]
    assert graph.revision(chosen).producer.data_role == "source"
    for step in (first, second):
        assert step.origin("other_0").role == "source"
        assert step.origin("other_0").entry_id is None
        xr.testing.assert_identical(
            step.apply({chosen: data[1:], reference: data[1:]}), table
        )


def test_tool_checkpoints_reject_unverified_calculations(graph):
    from erlab._provenance._operations import ScriptCodeOperation

    scan = xr.DataArray([np.nan, 1.0], dims="scan")
    source = graph.add_source("scan", scan)
    program = ScriptCodeOperation(label="Scale", code="derived = data * 2")
    with pytest.raises(ValueError, match="script"):
        Recipe.bind(program, Follow("scan"))
    graph.register_tool(
        "editor", (ToolInput("data", Follow("scan"), source, primary=True),), {}
    )
    with pytest.raises(ValueError, match=r"script|calculation"):
        graph.apply_tool("editor", program)
    with pytest.raises(ValueError, match="primary"):
        graph.register_tool("missing", (), {})
    assert "missing" not in graph
    assert not graph.tool_result_revisions("editor")
    assert graph.revision_ids == {source}


def test_named_tool_outputs_survive_copy_close_and_restore(graph):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._duplicate import EntryBranch
    from erlab._provenance._model import _SourceViewOperation
    from erlab._provenance._operations import FillNaOperation

    scan = xr.DataArray([np.nan, 1.0], dims="scan")
    source = graph.add_source("scan", scan)
    view = _SourceViewOperation(source_kind="full_data")

    graph.register_tool(
        "editor", (ToolInput("data", Follow("scan"), source, primary=True),), {}
    )

    def accept(editor, value):
        return _calculate_pair(
            graph, editor, FillNaOperation(value=value), FillNaOperation(value=-value)
        )

    accept("editor", 1)
    graph.derive("window", Recipe.bind(view, Follow("editor", output_id="second")))
    before = graph.current_revision("window")
    with pytest.raises(ValueError, match="callback"):
        graph.publish_callback("window", "editor", "second", scan + 100, None)
    assert graph.current_revision("window") == before
    xr.testing.assert_identical(graph.data(before), scan.fillna(-1))
    branch = EntryBranch(graph, {"editor": "copy", "window": "result"})
    branch.attach({})
    _first, other2 = accept("copy", 2)
    assert graph.next_inputs("result") == (("data", other2),)
    assert not graph.is_stale("window")
    graph.clear_tool("copy")
    with pytest.raises(ValueError, match="no result"):
        graph.refresh("result")
    xr.testing.assert_identical(
        graph.data(graph.current_revision("result")), scan.fillna(-1)
    )
    first3, other3 = accept("copy", 3)
    graph.derive("primary", Recipe.bind(view, Follow("copy")))
    graph.remove_entry("copy")
    assert first3 in graph.checkpoint_ids

    def restore():
        restored = ProvenanceGraph()
        document = GraphDocument.capture(graph)
        GraphDocument.model_validate_json(document.model_dump_json()).restore(
            restored,
            open_entries={uid: uid for uid in graph.entry_ids},
            entry_ids={},
            revision_ids={},
            checkpoint_ids=graph.checkpoint_ids,
            checkpoint=graph.data,
        )
        return restored

    # Both followers must keep their distinct roles when the producer is closed.
    restored = restore()
    assert tuple(restored.recorded_inputs("window")) == (
        ("data", Follow("editor", output_id="second")),
    )
    xr.testing.assert_identical(
        restored.data(restored.refresh("primary")), scan.fillna(3)
    )
    xr.testing.assert_identical(
        restored.data(restored.refresh("result")), scan.fillna(-3)
    )
    graph.remove_entry("primary")
    assert first3 not in graph.checkpoint_ids
    assert GraphDocument.capture(graph).closed["copy"] == {"second": other3}

    restored = restore()
    xr.testing.assert_identical(
        restored.data(restored.refresh("result")), scan.fillna(-3)
    )
    xr.testing.assert_identical(
        restored.data(restored.refresh("window")), scan.fillna(-1)
    )
    graph.clear_tool("editor")
    restored = restore()
    with pytest.raises(ValueError, match="no result"):
        restored.refresh("window")
    first4, other4 = accept("editor", 4)
    graph.remove_entry("editor")
    assert first4 not in graph.checkpoint_ids
    assert GraphDocument.capture(graph).closed["editor"] == {"second": other4}
    with pytest.raises(ValueError, match="distinct"):
        Follow("editor", output_id="displayed")


def test_checkpoint_notifications_and_editor_errors_preserve_current_data(graph):
    from erlab._provenance._operations import RenameOperation

    data = xr.DataArray([1, 2], name="input")
    graph.adopt_checkpoint("source", "saved", data)
    graph.derive("copy", Recipe.bind(RenameOperation(name="first"), Follow("source")))
    graph.adopt_checkpoint("source", "saved", data)
    assert not graph.is_stale("copy")
    before = graph.current_revision("copy")
    sources = graph.followed_entries("copy")
    with pytest.raises(TypeError, match="checkpoint must be a DataArray"):
        graph.adopt_checkpoint("source", "invalid", [3, 4])
    with pytest.raises(TypeError, match="no editable operation"):
        graph.edit_application("source", "saved", RenameOperation(name="bad"))
    with pytest.raises(ValueError, match="Reopen the editor"):
        graph.edit_application("copy", "obsolete", RenameOperation(name="bad"))
    with pytest.raises(ValueError, match="Expected refresh or reload"):
        graph.plan_update("copy", command="replace")

    assert graph.entry_ids == ("source", "copy")
    assert graph.revision_ids == {"saved", before}
    assert graph.current_revision("source") == "saved"
    assert graph.followed_entries("copy") == sources == {"source"}
    assert not graph.is_stale("copy")
    xr.testing.assert_identical(graph.data(before), data.rename("first"))


def test_adopting_file_view_publishes_only_the_final_value(file_graph, monkeypatch):
    from contextlib import contextmanager

    from erlab._provenance import FileVersion

    graph, path, load, _reads = file_graph
    raw = xr.load_dataarray(path, engine="h5netcdf")
    graph.add_source("source", raw)
    graph.derive("child", Recipe.bind(Scale(factor=2), Follow("source")), auto=True)
    updates = []

    @contextmanager
    def install(rows):
        updates.extend(rows)
        yield Installation()

    monkeypatch.setattr(graph, "_install", install)
    named = raw.rename("named")
    filtered = 3 * named

    class Fail(Scale):
        def apply(self, data):
            raise ValueError("Cannot filter this source")

    def adopt(operation):
        from erlab._provenance._graph import SourceLayout

        graph.adopt_view(
            "source",
            SourceLayout(raw.name),
            file_load=load,
            backing=FileVersion.capture(path),
            source=("named", named),
            display=operation,
        )

    original = graph.revision_ids
    with pytest.raises(ValueError, match="Cannot filter this source"):
        adopt(Fail(3))
    assert graph.revision_ids == original
    assert not updates
    adopt(Scale(3))
    assert [row.entry_id for row in updates] == ["child"]
    assert graph.source_revision("source") == "named"
    xr.testing.assert_identical(graph.data(graph.current_revision("source")), filtered)
    xr.testing.assert_identical(updates[0].data, 2 * filtered)


def test_shared_revision_stays_displayed_until_the_last_window_closes(graph):
    raw = xr.DataArray([2.0, 3.0], dims="x")
    key = graph.add_source("first", raw)
    graph.adopt_checkpoint("second", key, graph.data(key))
    with graph.retain(key):
        graph.remove_entry("first")
        assert not graph.is_virtual(key)
        shown = graph.set_display_operation("second", Scale(factor=2))
        xr.testing.assert_identical(graph.data(shown), 2 * raw)
        assert graph.set_display_operation("second", None) == key
        graph.remove_entry("second")
        assert graph.is_virtual(key)
        xr.testing.assert_identical(graph.data(key), raw)


@pytest.mark.parametrize("input_role", ["source", "displayed"])
def test_replacement_retains_pins_needed_only_by_pending_recipe(graph, input_role):
    from erlab._provenance import Pin

    graph.add_source("A", xr.DataArray(2))
    pin = graph.add_source("to_close", xr.DataArray(3))
    graph.derive("result", Recipe.bind(Scale(2), Follow("A")))
    graph.set_display_operation("result", Scale(10))
    graph.set_recipe("result", Recipe.bind(Scale(5), Pin(pin)))
    graph.remove_entry("to_close")
    graph.submit(
        {"result": Recipe.bind(Scale(3), Follow("result", input_role))},
        replace_existing=True,
        preserve_display=input_role == "source",
    )
    assert graph.is_stale("result")
    xr.testing.assert_identical(
        graph.data(graph.current_revision("result")), xr.DataArray(120)
    )
    graph.replace("result", Recipe.bind(Scale(2), Follow("result")))
    assert graph.is_stale("result")
    xr.testing.assert_identical(graph.data(graph.refresh("result")), xr.DataArray(900))
    graph.remove_entry("result")
    assert pin not in graph.revision_ids


def test_replacing_source_retains_the_recorded_input(graph):
    from erlab._provenance._operations import RenameOperation

    data = xr.DataArray([2, 3], dims="x", name="old")
    source = graph.add_source("source", data)
    key = graph.replace(
        "source", Recipe.bind(RenameOperation(name="new"), Follow("source", "source"))
    )
    with graph.retain(key):
        assert graph.revision(key).producer.revisions_by_slot() == {"data": source}
        _replace_source(graph, "source", "later", data + 100)
        assert graph.is_virtual(key)
        xr.testing.assert_identical(graph.data(key), data.rename("new"))


def test_admission_rechecks_row_after_copying_external_metadata(graph):
    class LateArrival:
        def __deepcopy__(self, memo):
            graph.add_source("row", xr.DataArray([17]))
            return "copied"

    arriving = xr.DataArray([99], attrs={"metadata": LateArrival()})
    with pytest.raises(ValueError, match="already exists"):
        graph.add_source("row", arriving)
    current = graph.current_revision("row")
    assert graph.revision_ids == {current}
    xr.testing.assert_identical(graph.data(current), xr.DataArray([17]))


def test_failed_file_admission_and_replacement_preserve_existing_row(file_graph):
    from erlab._provenance import FileLoad, MissingFileSource

    graph, path, load, reads = file_graph
    path.unlink()
    with pytest.raises(MissingFileSource) as failure:
        graph.derive("file", load)
    assert failure.value.source == load.source
    assert failure.value.displayed_revision_id is None
    assert graph.entry_ids == ()
    assert graph.revision_ids == set()
    xr.DataArray([2]).to_netcdf(path, engine="h5netcdf")
    source = graph.add_source("existing", xr.DataArray([3]))
    loaded = graph.replace("existing", load)
    assert loaded != source
    assert graph.next_inputs("existing") == (("file", load.source.source_id),)
    xr.testing.assert_identical(graph.data(loaded), xr.DataArray([2]))

    unknown = ProvenanceGraph()
    with pytest.raises(ValueError, match="needs a path"):
        unknown.file_source("")
    with pytest.raises(ValueError, match="Unknown file source"):
        unknown.derive("file", load)
    with pytest.raises(ValueError, match="No file reader"):
        unknown.derive("file", FileLoad(unknown.file_source(str(path)), load.call))
    assert not unknown.revision_ids
    assert reads == [str(path), str(path)]


@pytest.mark.parametrize("failure", ["non-array", "missing-operation-input"])
def test_operation_failures_do_not_publish_or_report_an_unrelated_source(
    graph, failure
):
    from erlab._provenance import MissingFileSource

    class Fails(Scale):
        def apply(self, data):
            if failure == "non-array":
                return data.values
            raise FileNotFoundError("analysis calibration")

    original = graph.add_source("source", xr.DataArray(7))
    old = graph.derive("child", Recipe.bind(Scale(2), Follow("source")))
    graph.set_recipe("child", Recipe.bind(Fails(2), Follow("source")))
    error = TypeError if failure == "non-array" else FileNotFoundError
    message = (
        "must produce a DataArray" if failure == "non-array" else "analysis calibration"
    )
    with pytest.raises(error, match=message) as caught:
        graph.refresh("child")
    assert not isinstance(caught.value, MissingFileSource)
    assert graph.current_revision("child") == old
    assert graph.is_stale("child")
    assert graph.revision_ids == {old, original}
    xr.testing.assert_identical(graph.data(old), xr.DataArray(14))


@pytest.mark.parametrize("when", ["choosing", "installing"])
def test_reload_destination_conflict_preserves_independent_publication(
    file_graph, when
):
    from contextlib import contextmanager

    from erlab._provenance import FileLoad

    _, path, load, _ = file_graph
    active = False

    @contextmanager
    def install(updates):
        if active and when == "installing":
            assert {u.entry_id for u in updates} == {"fork"}
            graph.add_source("fork", xr.DataArray(19))
        yield Installation()

    graph = ProvenanceGraph(
        read_file=lambda source, call: xr.load_dataarray(source.path, **call.kwargs),
        install=install,
    )
    original = graph.derive("source", FileLoad(graph.file_source(str(path)), load.call))
    xr.DataArray([3, 5]).to_netcdf(path, engine="h5netcdf")
    active = True

    def choose(updates, targets):
        assert targets == ("source",)
        assert set(updates) == {"source"}
        xr.testing.assert_identical(updates["source"], xr.DataArray([3, 5]))
        if when == "choosing":
            graph.add_source("fork", xr.DataArray(19))
        return {"source": "fork"}

    with pytest.raises(ValueError, match="already exists"):
        graph.reload("source", choose_destination=choose)
    fork = graph.current_revision("fork")
    assert graph.revision_ids == {original, fork}
    assert graph.current_revision("source") == original
    xr.testing.assert_identical(graph.data(original), xr.DataArray([1, 2]))
    xr.testing.assert_identical(graph.data(fork), xr.DataArray(19))


@pytest.mark.parametrize("targets", [("scan", "cut"), ("cut", "scan")])
def test_duplicate_file_read_rolls_back_both_views_on_failure(file_graph, targets):
    from erlab._provenance._duplicate import EntryBranch
    from erlab._provenance._operations import IselOperation, NormalizeOperation

    graph, path, load, reads = file_graph
    graph.derive("scan", load)
    EntryBranch(graph, {"scan": "cut"}).attach({})
    graph.replace("cut", Recipe.bind(IselOperation(kwargs={"dim_0": 1}), Follow("cut")))
    graph.set_display_operation("scan", NormalizeOperation(dims=("dim_0",), mode="min"))
    before = [graph.entry(uid) for uid in targets]
    (group,) = graph.plan_reloads(targets)
    assert set(group.entries) == set(targets)

    # A shorter scan can update the first view but has no second sample.
    xr.DataArray([10.0]).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(IndexError):
        graph.reload(targets[0], additional=targets[1:])
    assert reads == [str(path)] * 2
    assert [graph.entry(uid) for uid in targets] == before

    scan = xr.DataArray([7.0, 11.0])
    scan.to_netcdf(path, engine="h5netcdf")
    graph.reload(targets[0], additional=targets[1:])
    assert reads == [str(path)] * 3
    xr.testing.assert_identical(
        graph.data(graph.current_revision("scan")), scan - scan.min()
    )
    xr.testing.assert_identical(
        graph.data(graph.current_revision("cut")), scan.isel(dim_0=1)
    )
    assert group.also_open == group.entries[1:]


@pytest.mark.parametrize("original", ["raw", "filter", "rename", "both"])
@pytest.mark.parametrize("copy", ["raw", "filter", "rename", "both"])
@pytest.mark.parametrize("original_role", ["source", "displayed"])
@pytest.mark.parametrize("copy_role", ["source", "displayed"])
@pytest.mark.parametrize("copy_first", [False, True])
def test_duplicate_views_keep_independent_operands(
    graph, original, copy, original_role, copy_role, copy_first
):
    from erlab._provenance._duplicate import EntryBranch
    from erlab._provenance._operations import (
        ArithmeticOperation,
        NormalizeOperation,
        RenameOperation,
    )

    scan = xr.DataArray(
        np.arange(12, dtype=np.float32).reshape(3, 4),
        coords={"x": [1, 2, 3], "y": [4, 5, 6, 7]},
        name="scan",
    )
    graph.add_source("scan", scan)
    graph.derive("original", Recipe.bind(Scale(2), Follow("scan")))
    EntryBranch(graph, {"original": "copy"}).attach({})
    views = {"original": (original, "x"), "copy": (copy, "y")}
    for uid, (view, dim) in views.items():
        if view in ("rename", "both"):
            graph.rename(uid, RenameOperation(name=uid))
        if view in ("filter", "both"):
            graph.set_display_operation(
                uid, NormalizeOperation(dims=(dim,), mode="min")
            )

    left, right = Follow("original", original_role), Follow("copy", copy_role)
    if copy_first:
        left, right = right, left
    graph.derive(
        "difference", Recipe.bind(ArithmeticOperation(symbol="-"), left, other=right)
    )
    slots = (("data", left), ("other", right))
    for frame, update in enumerate((graph.refresh, graph.reload), start=1):
        incoming = (scan + frame) ** 2
        graph.adopt_checkpoint("scan", f"frame{frame}", incoming)
        assert graph.is_stale("difference")
        with patch.object(
            Scale, "apply", autospec=True, side_effect=Scale.apply
        ) as run:
            key = update("difference")
        run.assert_called_once()

        expected = {}
        revisions = {}
        for uid, (view, dim) in views.items():
            raw = incoming * 2
            if view in ("rename", "both"):
                raw = raw.rename(uid)
            shown = raw - raw.min(dim) if view in ("filter", "both") else raw
            expected[Follow(uid, "source")] = raw
            expected[Follow(uid)] = shown
            revisions[Follow(uid, "source")] = graph.source_revision(uid)
            revisions[Follow(uid)] = graph.current_revision(uid)
            xr.testing.assert_identical(graph.data(graph.source_revision(uid)), raw)
            xr.testing.assert_identical(graph.data(graph.current_revision(uid)), shown)
            assert not graph.is_stale(uid)
        xr.testing.assert_identical(graph.data(key), expected[left] - expected[right])
        used = tuple((slot, revisions[source]) for slot, source in slots)
        assert (
            tuple(graph.revision(key).producer.revisions_by_slot().items())
            == graph.next_inputs("difference")
            == used
        )
        assert tuple(graph.recorded_inputs("difference")) == slots
        assert tuple(graph.update_inputs("difference")) == slots
        assert not graph.is_stale("difference")


@pytest.mark.parametrize("edited", [False, True])
def test_repeated_producer_compares_nested_coordinate_selections(
    graph, monkeypatch, edited
):
    from erlab._provenance import EarlierStep
    from erlab._provenance._operations import SelOperation

    coords = [0.5, 1.5, 2.5]
    graph.add_source(
        "source",
        xr.DataArray(
            np.arange(9).reshape(3, 3),
            dims=("x", "y"),
            coords={"x": coords, "y": coords},
        ),
    )

    def selection(end):
        return Recipe.bind(
            SelOperation(kwargs={"x": slice(0.5, end), "y": [0.5, 2.5]}),
            Follow("source"),
        )

    old = graph.derive("selected", selection(2.5))
    graph.derive("sum", Recipe.bind(Add(), Follow("selected"), other=EarlierStep(old)))
    graph.set_recipe("selected", selection(1.5 if edited else 2.5))
    calls = []
    evaluate = SelOperation.evaluate

    def count_evaluation(operation, operands):
        calls.append(operation.kwargs["x"].stop)
        return evaluate(operation, operands)

    monkeypatch.setattr(SelOperation, "evaluate", count_evaluation)
    refreshed = graph.reload("sum")
    expected = np.array([[0, 4], [6, 10], [12, 16]])
    if edited:
        expected = expected[:2]
    actual = graph.data(refreshed)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual.x, coords[: expected.shape[0]])
    np.testing.assert_array_equal(actual.y, [0.5, 2.5])
    assert sorted(calls) == ([1.5, 2.5] if edited else [2.5])


def test_invalid_refresh_bindings_preserve_the_previous_recipe_and_value(graph):
    from erlab._provenance import EarlierStep

    source = graph.add_source("source", xr.DataArray(5))
    child = graph.derive("child", Recipe.bind(Scale(3), Follow("source")))
    with pytest.raises(ValueError, match="source revision has no earlier"):
        graph.set_recipe("child", Recipe.bind(Scale(7), EarlierStep(source)))
    with pytest.raises(TypeError, match="Invalid refresh binding"):
        graph.set_recipe("child", Recipe.bind(Scale(7), "source"))
    with pytest.raises(TypeError, match="Expected an operation recipe"):
        graph.set_recipe("child", Follow("source"))
    assert graph.revision_ids == {source, child}
    assert not graph.is_stale("child")
    assert graph.next_inputs("child") == (("data", source),)
    xr.testing.assert_identical(graph.data(graph.refresh("child")), xr.DataArray(15))


def test_derived_revision_captures_buffers_retained_by_operation(graph):
    retained = []

    class RetainResult(Scale):
        def apply(self, data):
            result = (self.factor * data).assign_coords(detector=("x", [2.0, 4.0]))
            result.attrs["labels"] = ["accepted"]
            retained.append(result)
            return result

    graph.add_source("input", xr.DataArray([3.0, 5.0], dims="x"))
    key = graph.derive("output", Recipe.bind(RetainResult(2), Follow("input")))
    original = retained.pop()
    expected = original.copy(deep=True)
    original.values[:] = -1
    original.detector.values[:] = -2
    original.attrs["labels"].clear()
    xr.testing.assert_identical(graph.data(key), expected)


def test_repeated_earlier_producer_updates_once_while_an_unrelated_row_changes(graph):
    from erlab._provenance import EarlierStep

    calls = []
    updating = False

    class RecordScale(Scale):
        def apply(self, data):
            if updating:
                calls.append(data.item())
                graph.adopt_checkpoint("independent", "second", xr.DataArray(17))
            return super().apply(data)

    graph.add_source("source", xr.DataArray(2))
    graph.adopt_checkpoint("independent", "first", xr.DataArray(11))
    earlier = graph.derive("scaled", Recipe.bind(RecordScale(3), Follow("source")))
    last = EarlierStep(earlier)
    graph.derive("sum", Recipe.bind(Add(), last, other=last))
    graph.replace("source", Recipe.bind(Scale(5), Follow("source")))
    updating = True
    result = graph.reload("sum")
    used = graph.revision(result).producer.revisions_by_slot()
    assert used["data"] == used["other"] != earlier
    assert calls == [10]
    assert graph.current_revision("independent") == "second"
    assert graph.current_revision("scaled") == earlier
    xr.testing.assert_identical(graph.data(result), xr.DataArray(60))


def test_filtered_entry_keeps_source_recipe_and_historical_display(graph):
    source = xr.DataArray([1.0, 2.0], dims="x")
    a = graph.add_source("A", source)
    raw = graph.derive("B", Recipe.bind(Scale(factor=2), Follow("A")))
    old = graph.set_display_operation("B", Scale(factor=3))
    assert graph.source_revision("B") == raw
    assert graph.next_inputs("B") == (("data", a),)
    c = graph.derive("C", Recipe.bind(Scale(factor=5), Follow("B")))
    assert graph.revision(c).producer.revisions_by_slot() == {"data": old}
    with graph.retain(old):
        a = graph.replace("A", Recipe.bind(Scale(factor=10), Follow("A")))
        graph.refresh("C")
        assert graph.revision(
            graph.source_revision("B")
        ).producer.revisions_by_slot() == {"data": a}
        assert graph.revision(
            graph.current_revision("C")
        ).producer.revisions_by_slot() == {"data": graph.current_revision("B")}
        xr.testing.assert_identical(
            graph.data(graph.current_revision("C")), source * 300
        )
        assert graph.edit_application("B", graph.source_revision("B"), Scale(factor=4))
        xr.testing.assert_identical(
            graph.data(graph.current_revision("B")), source * 120
        )
        graph.set_auto("B", enabled=True)
        newest = graph.set_display_operation("B", None)
        assert graph.entry("B").auto
        assert graph.source_revision("B") == newest
        xr.testing.assert_identical(graph.data(newest), source * 40)
        xr.testing.assert_identical(graph.data(old), source * 6)
        assert graph.is_stale("C")


def test_open_recorded_keeps_local_steps_after_all_ancestors_close(graph):
    graph.add_source("scan", xr.DataArray(2))
    first = graph.derive("parent", Recipe.bind(Scale(3), Follow("scan")))
    key = graph.replace("parent", Recipe.bind(Scale(5), Follow("parent")))
    graph.derive("child", Recipe.bind(Scale(7), Follow("parent")))
    graph.remove_entry("parent")
    graph.remove_entry("scan")
    assert not graph.has_source("scan")
    graph.open_recorded("copy", key)
    assert graph.current_revision("copy") == key
    assert set(graph.editable_history("copy")) == {first, key}
    assert not graph.followed_entries("copy")
    edited = graph.edit_application("copy", first, Scale(4))
    assert graph.data(edited).item() == 40
    assert graph.data(graph.current_revision("child")).item() == 210


def test_failed_install_preserves_bindings_and_never_notifies():
    from contextlib import contextmanager

    reject = False

    @contextmanager
    def install(updates):
        yield Installation()
        if reject:
            raise RuntimeError("installation failed")

    stale = []
    callbacks = []
    graph = ProvenanceGraph(
        source_state_changed=stale.append,
        schedule_update=callbacks.append,
        install=install,
    )
    graph.add_source("a", xr.DataArray(2))
    graph.add_source("b", xr.DataArray(5))
    old = graph.derive("row", Recipe.bind(Scale(2), Follow("a")))
    graph.derive("child", Recipe.bind(Scale(3), Follow("row")), auto=True)
    revisions = graph.revision_ids

    change = {"row": Recipe.bind(Scale(3), Follow("b"))}
    reject = True
    with pytest.raises(RuntimeError, match="installation failed"):
        graph.submit(change, replace_existing=True)
    with pytest.raises(RuntimeError, match="installation failed"):
        graph.open_recorded("copy", old)
    assert "copy" not in graph
    assert graph.followers("a") == ("row",)
    reject = False
    assert graph.current_revision("row") == old
    assert graph.revision_ids == revisions
    assert graph.followed_entries("row") == {"a"}
    assert graph.has_followers("a")
    assert not graph.has_followers("b")
    assert not graph.is_stale("child")
    assert not stale
    assert not callbacks
    graph.submit(change, replace_existing=True)
    assert stale == ["child"]
    callbacks.pop()()
    assert graph.data(graph.current_revision("child")).item() == 45


@pytest.mark.parametrize("action", ["replace", "adopt", "filter", "recipe"])
def test_observer_failure_keeps_the_commit_and_auto(action, caplog):
    callbacks = []
    seen = []

    def observe(uid):
        seen.append(uid)
        if len(seen) == 1:
            raise RuntimeError("broken observer")

    graph = ProvenanceGraph(
        schedule_update=callbacks.append, source_state_changed=observe
    )
    graph.add_source("input", xr.DataArray(2))
    graph.derive("a", Recipe.bind(Scale(3), Follow("input")), auto=True)
    graph.derive("b", Recipe.bind(Scale(5), Follow("a")), auto=True)
    if action == "adopt":
        graph.adopt_checkpoint("input", "next", xr.DataArray(4))
    elif action == "filter":
        graph.set_display_operation("input", Scale(2))
    elif action == "recipe":
        graph.set_recipe("a", Recipe.bind(Scale(6), Follow("input")))
    else:
        graph.replace("input", Recipe.bind(Scale(2), Follow("input")))
    assert set(seen) == {"a", "b"}
    assert graph.is_stale("a")
    assert graph.is_stale("b")
    assert "broken observer" in caplog.text
    assert len(callbacks) == 1
    callbacks.pop()()
    assert graph.data(graph.current_revision("b")).item() == 60
    assert not graph.is_stale("b")


@pytest.mark.parametrize("change", ["none", "source", "operation", "axes", "cancel"])
def test_only_reuse_a_filter_for_its_exact_calculation(graph, monkeypatch, change):
    import weakref

    from erlab._provenance._records import DisplayFilter

    evaluated = []
    apply = Scale.apply

    def record(self, data):
        evaluated.append(data.dims)
        return apply(self, data)

    monkeypatch.setattr(Scale, "apply", record)
    raw = xr.DataArray([[2.0, 3.0]], dims=("x", "y"))
    key = graph.add_source("scan", raw)
    view = DisplayFilter(operation=Scale(3), input_dims=("y", "x"))
    preview = graph.preview_filter("scan", view)
    shown = preview.data
    xr.testing.assert_identical(shown, raw * 3)
    shown.data = np.zeros_like(shown.data)
    assert graph.current_revision("scan") == key

    if change == "source":
        raw = raw + 5
        graph.adopt_checkpoint("scan", "new", raw)
    elif change == "operation":
        view = view.with_operation(Scale(5))
    elif change == "axes":
        view = DisplayFilter(operation=view.operation, input_dims=raw.dims)
    elif change == "cancel":
        ref = weakref.ref(preview)
        del preview
        assert ref() is None

    accepted = graph.set_display_operation("scan", view)
    xr.testing.assert_identical(graph.data(accepted), raw * view.operation.factor)
    assert evaluated == [("y", "x")] + ([] if change == "none" else [view.input_dims])


def test_display_batch_publishes_before_invalidating_selected_followers():
    callbacks = []
    observed = []

    def record_display(uid):
        observed.append((uid, graph.current_revision("A"), graph.current_revision("B")))

    graph = ProvenanceGraph(
        schedule_update=callbacks.append, source_state_changed=record_display
    )
    a = graph.add_source("A", xr.DataArray(2))
    b = graph.derive("B", Recipe.bind(Scale(3), Follow("A")), auto=True)
    raw = graph.derive("raw", Recipe.bind(Scale(5), Follow("A", "source")), auto=True)
    graph.derive("C", Recipe.bind(Scale(7), Follow("B", "source")), auto=True)
    keys = graph.set_display_operations(
        {
            "B": Scale(5),
            "A": Scale(2),
            "raw": None,
        }
    )
    assert keys["raw"] == raw
    assert len({keys["A"], keys["B"], a, b, raw}) == 5
    assert graph.revision(keys["A"]).producer.revisions_by_slot() == {"data": a}
    assert graph.revision(keys["B"]).producer.revisions_by_slot() == {"data": b}
    assert graph.data(keys["B"]).item() == 30
    assert graph.entry("B").auto
    assert graph.next_inputs("B") == (("data", keys["A"]),)
    assert observed == [(uid, keys["A"], keys["B"]) for uid in ("B", "C")]
    assert graph.is_stale("B")
    assert graph.is_stale("C")
    assert not graph.is_stale("raw")
    assert len(callbacks) == 1
    callbacks.pop()()
    assert graph.data(graph.current_revision("B")).item() == 60
    assert graph.data(graph.current_revision("C")).item() == 84
    assert graph.current_revision("raw") == raw

    latest = graph.source_revision("B")
    assert graph.set_display_operations({"A": None, "B": None}) == {"A": a, "B": latest}
    assert graph.is_stale("B")
    assert graph.is_stale("C")
    assert not graph.is_stale("raw")
    assert len(callbacks) == 1
    callbacks.pop()()
    assert graph.data(graph.current_revision("B")).item() == 6
    assert graph.data(graph.current_revision("C")).item() == 42


@pytest.mark.parametrize("failure", ["staging", "calculation"])
def test_failed_display_batch_keeps_filters_and_followers(graph, failure):
    class Fail(Scale):
        def apply(self, data):
            raise ValueError("filter failed")

    def stage(uid, key, view, data):
        if failure == "staging" and uid == "C":
            raise ValueError("filter failed")

    graph.add_source("A", xr.DataArray(2))
    graph.add_source("B", xr.DataArray(3))
    graph.add_source("C", xr.DataArray(4))
    graph.set_display_operation("A", Scale(5))
    graph.derive("follower", Recipe.bind(Scale(7), Follow("A")))
    before = {uid: graph.current_revision(uid) for uid in graph.entry_ids}
    revisions = graph.revision_ids
    from erlab._provenance._graph import BatchCalculationError

    with pytest.raises(BatchCalculationError, match="filter failed") as error:
        graph.set_display_operations(
            {
                "A": None,
                "B": Scale(2),
                "C": Fail(2) if failure == "calculation" else Scale(2),
            },
            stage=stage,
        )
    assert error.value.entry_id == "C"
    assert graph.revision_ids == revisions
    assert {uid: graph.current_revision(uid) for uid in graph.entry_ids} == before
    assert graph.data(before["A"]).item() == 10
    assert not graph.is_stale("follower")


def test_display_batch_rejects_a_replaced_input_during_calculation(graph):
    class ReplaceLaterInput(Scale):
        def apply(self, data):
            graph.replace("B", Recipe.bind(Scale(10), Follow("B")))
            return super().apply(data)

    a = graph.add_source("A", xr.DataArray(1))
    graph.add_source("B", xr.DataArray(2))
    with pytest.raises(RuntimeError, match="filter source changed during evaluation"):
        graph.set_display_operations(
            {"A": ReplaceLaterInput(2), "B": Scale(3)},
            stage=lambda *_: pytest.fail("A superseded filter reached a window"),
        )
    assert graph.current_revision("A") == a
    assert graph.data(graph.current_revision("B")).item() == 20


def test_input_roles_track_only_changes_to_the_selected_data(graph):
    graph.add_source("input", xr.DataArray(2))
    graph.derive("filtered", Recipe.bind(Scale(3), Follow("input")))
    raw = Follow("filtered", "source")
    shown = Follow("filtered", "displayed")
    graph.derive("raw_copy", Recipe.bind(Scale(1), raw))
    graph.derive("sum", Recipe.bind(Add(), raw, other=shown))

    graph.set_display_operation("filtered", Scale(4))
    assert not graph.is_stale("raw_copy")
    assert graph.is_stale("sum")
    assert graph.data(graph.refresh("sum")).item() == 30

    graph.replace("input", Recipe.bind(Scale(5), Follow("input")))
    assert graph.is_stale("raw_copy")
    result = graph.refresh("sum")
    expected_inputs = (
        ("data", graph.source_revision("filtered")),
        ("other", graph.current_revision("filtered")),
    )
    assert (
        tuple(graph.revision(result).producer.revisions_by_slot().items())
        == expected_inputs
    )
    assert graph.data(result).item() == 150
    graph.remove_entry("filtered")
    assert graph.next_inputs("sum") == expected_inputs
    assert graph.data(graph.reload("raw_copy")).item() == 30
    assert graph.data(graph.refresh("sum")).item() == 150


def test_normalize_history_distinguishes_transform_and_display(graph):
    from erlab._provenance._operations import NormalizeOperation

    source = graph.add_source("scan", xr.DataArray([2.0, 3.0], dims="x"))
    normalize = NormalizeOperation(dims=("x",), mode="min")
    result = graph.derive("result", Recipe.bind(normalize, Follow("scan")))
    display = graph.set_display_operation("scan", normalize)
    xr.testing.assert_identical(graph.data(result), graph.data(display))
    assert not graph.has_display_filter(result)
    assert graph.has_display_filter(display)
    for key in (result, display):
        assert graph.history_output_name(key) == "derived"
        (application,), _ = graph.history_block(key)
        assert application.operation == (
            graph.display_filter("scan") if key == display else normalize
        )
        assert application.revisions_by_slot() == {"data": source}


def test_recorded_display_history_keeps_original_order_after_reset(graph):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import GaussianFilterOperation, ThinOperation
    from erlab._provenance._records import DisplayFilter

    data = xr.DataArray(
        np.random.default_rng(77).normal(size=(11, 13)).astype(np.float32),
        dims=("x", "y"),
        coords={"x": np.arange(11.0), "y": np.arange(13.0)},
    )
    source = graph.add_source("scan", data.T)
    operation = GaussianFilterOperation(sigma={"x": 1.0, "y": 1.5})
    view = DisplayFilter(operation=operation, input_dims=data.dims)
    shown = graph.set_display_operation("scan", view)
    graph.derive(
        "child", Recipe.bind(ThinOperation(mode="global", factor=2), Follow("scan"))
    )
    graph.set_display_operation("scan", None)
    assert graph.is_stale("child")
    assert graph.is_virtual(shown)

    def unexpected_read(key):
        pytest.fail(f"Reading filter history opened checkpoint {key}")

    restored = ProvenanceGraph()
    GraphDocument.capture(graph).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=unexpected_read,
    )
    assert not restored.has_display_filter(restored.current_revision("scan"))
    assert restored.has_display_filter(shown)
    steps, _ = restored.history_block(shown)
    assert steps[0].revisions_by_slot() == {"data": source}
    (step,) = steps
    assert step.operation == view
    assert restored.revision(
        restored.current_revision("child")
    ).producer.revisions_by_slot() == {"data": shown}


@pytest.mark.parametrize("action", ["edit", "revert", "delete"])
def test_consumed_display_keeps_its_axes_during_history_changes(graph, action):
    from erlab._provenance import HistoryChange
    from erlab._provenance._operations import GaussianFilterOperation, ThinOperation
    from erlab._provenance._records import DisplayFilter

    scan = xr.DataArray(
        np.random.default_rng(77).normal(size=(22, 13)).astype(np.float32),
        dims=("x", "y"),
        coords={"x": np.arange(22.0), "y": np.arange(13.0)},
    )
    graph.add_source("scan", scan.T)
    first = ThinOperation(mode="per_dim", factors={"x": 2})
    last = ThinOperation(mode="per_dim", factors={"y": 2})
    graph.derive("result", Recipe.bind(first, Follow("scan")))
    operation = GaussianFilterOperation(sigma={"x": 2.0, "y": 1.5})
    view = DisplayFilter(operation=operation, input_dims=scan.dims)
    graph.set_display_operation("result", view)
    graph.replace("result", Recipe.bind(last, Follow("result")))

    graph.refresh("result")
    (key,) = [
        key for key in graph.editable_history("result") if graph.has_display_filter(key)
    ]
    assert graph.display_filter_for_edit("result", key) is None
    replacement = GaussianFilterOperation(sigma={"x": 3.0, "y": 2.0})
    graph.change_history(
        [
            HistoryChange(
                "result", key, action, replacement if action == "edit" else None
            )
        ]
    )
    raw = scan.thin(x=2)
    for refresh in (False, True):
        if refresh:
            graph.refresh("result")
        current = graph.current_revision("result")
        if action == "delete":
            assert len(graph.editable_history("result")) == 2
            expected = raw.T.thin(y=2)
        else:
            active = replacement if action == "edit" else operation
            expected = active.apply(raw).T
            shown = current
            if action == "edit":
                expected = expected.thin(y=2)
                shown = graph.revision(current).producer.operands[0][1]
            steps, _ = graph.history_block(shown)
            (step,) = steps
            assert step.operation == view.with_operation(active)
            assert graph.has_display_filter(shown)
        xr.testing.assert_identical(graph.data(current), expected)


@pytest.mark.parametrize(
    ("used", "future"), [("source", "displayed"), ("displayed", "source")]
)
def test_document_keeps_recorded_input_role_after_rebind(graph, used, future):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import NormalizeOperation, ThinOperation

    data = xr.DataArray(np.arange(2.0, 10.0), dims="x")
    source = graph.add_source("scan", data)
    displayed = graph.set_display_operation(
        "scan", NormalizeOperation(dims=("x",), mode="min")
    )
    thin = ThinOperation(mode="global", factor=2)
    inputs = {"source": source, "displayed": displayed}
    scans = {"source": data, "displayed": data - data.min()}
    key = graph.derive("result", Recipe.bind(thin, Follow("scan", used)))
    graph.set_recipe("result", Recipe.bind(thin, Follow("scan", future)))
    edited = graph.edit_application(
        "result", key, ThinOperation(mode="global", factor=3)
    )

    restored = ProvenanceGraph()
    document = GraphDocument.capture(graph)
    GraphDocument.model_validate_json(document.model_dump_json()).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    recorded = restored.revision(edited).producer
    assert recorded.data_role == used
    assert recorded.revisions_by_slot() == {"data": inputs[used]}
    xr.testing.assert_identical(restored.data(edited), scans[used].thin(3))
    assert restored.entry("result").recipe.data_role == future
    refreshed = restored.refresh("result")
    applied = restored.revision(refreshed).producer
    assert applied.data_role == future
    assert applied.revisions_by_slot() == {"data": inputs[future]}
    xr.testing.assert_identical(restored.data(refreshed), scans[future].thin(3))


@pytest.mark.parametrize(
    ("used", "future"), [("source", "displayed"), ("displayed", "source")]
)
def test_named_history_keeps_its_own_view_and_window_until_refresh(graph, used, future):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._duplicate import EntryBranch
    from erlab._provenance._operations import ConcatOperation, NormalizeOperation

    scan = xr.DataArray([2.0, 3.0], dims="x")
    first = graph.add_source("first", scan)
    for uid, values in (("old", scan + 5), ("new", scan + 10)):
        graph.add_source(uid, values)
        graph.set_display_operation(uid, NormalizeOperation(dims=("x",), mode="min"))
    operation = ConcatOperation(input_count=2, dim="run")
    original = graph.derive(
        "stack", Recipe.bind(operation, Follow("first"), other_0=Follow("old", used))
    )
    other = graph.revision(original).producer.operands[1][1]
    graph.set_recipe(
        "stack", Recipe.bind(operation, Follow("first"), other_0=Follow("new", future))
    )
    edited = graph.edit_application(
        "stack", original, ConcatOperation(input_count=2, dim="repeat")
    )
    # The old window is present only in the recorded calculation.
    EntryBranch(graph, {"old": "copied", "stack": "copy"}).attach({})
    restored = ProvenanceGraph()
    reads = []

    def checkpoint(key):
        reads.append(key)
        return graph.data(key)

    document = GraphDocument.capture(graph)
    GraphDocument.model_validate_json(document.model_dump_json()).restore(
        restored,
        open_entries={uid: uid + "_import" for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=checkpoint,
    )
    for uid, recorded_window in (
        ("stack_import", "old_import"),
        ("copy_import", "copied_import"),
    ):
        revision = restored.current_revision(uid)
        assert (revision == edited) == (uid == "stack_import")
        (applied,), name = restored.history_block(revision)
        assert name == "derived"
        assert tuple(applied.revisions_by_slot().items()) == (
            ("data", first),
            ("other_0", other),
        )
        assert applied.origin("other_0").role == used
        assert applied.origin("other_0").entry_id == recorded_window
        assert dict(restored.entry(uid).recipe.inputs)["other_0"] == Follow(
            "new_import", future
        )
    assert not reads
    selected = {"source": scan + 5, "displayed": scan - scan.min()}
    xr.testing.assert_identical(
        restored.data(edited), xr.concat([scan, selected[used]], dim="repeat")
    )
    refreshed = restored.refresh("copy_import")
    (applied,), _ = restored.history_block(refreshed)
    assert applied.origin("other_0").role == future
    assert applied.origin("other_0").entry_id == "new_import"
    selected["source"] = scan + 10
    xr.testing.assert_identical(
        restored.data(refreshed), xr.concat([scan, selected[future]], dim="repeat")
    )


def test_replace_uses_the_role_of_each_reference_to_the_destination(graph):
    graph.add_source("input", xr.DataArray(2))
    graph.derive("result", Recipe.bind(Scale(3), Follow("input")))
    graph.set_display_operation("result", Scale(4))
    replaced = graph.replace(
        "result",
        Recipe.bind(
            Add(), Follow("result", "source"), other=Follow("result", "displayed")
        ),
    )
    assert graph.data(replaced).item() == 30
    assert not graph.is_stale("result")
    graph.replace("input", Recipe.bind(Scale(5), Follow("input")))
    assert graph.data(graph.refresh("result")).item() == 150


def test_replace_filtered_entry_consumes_display_and_refreshes_its_source(graph):
    source = xr.DataArray([1.0, 2.0], dims="x")
    graph.add_source("A", source)
    graph.derive("B", Recipe.bind(Scale(factor=2), Follow("A")))
    filtered = graph.set_display_operation("B", Scale(factor=3))
    replaced = graph.replace("B", Recipe.bind(Scale(factor=5), Follow("B")))
    assert graph.revision(replaced).producer.revisions_by_slot() == {"data": filtered}
    assert graph.source_revision("B") == replaced
    xr.testing.assert_identical(graph.data(replaced), source * 30)
    graph.replace("A", Recipe.bind(Scale(factor=10), Follow("A")))
    xr.testing.assert_identical(graph.data(graph.refresh("B")), source * 300)


def test_edit_an_earlier_application_keeps_recorded_and_live_inputs(graph):
    original = graph.add_source("input", xr.DataArray(2))
    earlier = graph.derive("first", Recipe.bind(Scale(2), Follow("input")))
    graph.derive("sibling", Recipe.bind(Scale(5), Follow("first")))
    latest = graph.replace("first", Recipe.bind(Scale(3), Follow("first")))
    graph.replace("input", Recipe.bind(Scale(10), Follow("input")))
    assert graph.is_stale("first")
    before = graph.revision_ids
    with pytest.raises(ValueError, match="cycle"):
        graph.edit_application(
            "first", earlier, Scale(4), changed_inputs={"data": Follow("sibling")}
        )
    assert graph.revision_ids == before
    assert graph.current_revision("first") == latest

    with graph.retain(latest):
        changed = graph.edit_application("first", earlier, Scale(4))
        primary = graph.revision(changed).producer.operands[0][1]
        assert primary != earlier
        assert graph.revision(primary).producer.revisions_by_slot() == {
            "data": original
        }
        assert graph.followed_entries("first") == {"input"}
        assert graph.is_stale("first")
        xr.testing.assert_identical(graph.data(changed), xr.DataArray(24))
        xr.testing.assert_identical(graph.data(latest), xr.DataArray(12))
        xr.testing.assert_identical(
            graph.data(graph.current_revision("sibling")), xr.DataArray(20)
        )
        xr.testing.assert_identical(
            graph.data(graph.refresh("first")), xr.DataArray(240)
        )
        assert not graph.is_stale("first")


def test_edit_replaced_secondary_operand_used_in_two_slots(graph):
    @dataclass(frozen=True)
    class Combine:
        def frame_action(self):
            return None

        def input_slots(self):
            return ("first", "second")

        def apply_with_inputs(self, data, inputs, *, authorization=None):
            return data + inputs["first"] * inputs["second"]

    graph.add_source("signal", xr.DataArray(10))
    graph.add_source("offset", xr.DataArray(2))
    previous = graph.derive("result", Recipe.bind(Scale(3), Follow("offset")))
    graph.replace(
        "result",
        Recipe.bind(
            Combine(), Follow("signal"), first=Follow("result"), second=Follow("result")
        ),
    )
    edited = graph.edit_application("result", previous, Scale(4))
    operands = graph.revision(edited).producer.revisions_by_slot()
    assert operands["first"] == operands["second"] != previous
    xr.testing.assert_identical(graph.data(edited), xr.DataArray(74))
    graph.replace("offset", Recipe.bind(Scale(2), Follow("offset")))
    assert graph.is_stale("result")
    xr.testing.assert_identical(graph.data(graph.refresh("result")), xr.DataArray(266))


def test_edit_repeated_recorded_input_preserves_distinct_pending_recipes(graph):
    from erlab._provenance import EarlierStep
    from erlab._provenance._records import PendingRecipe

    graph.add_source("a", xr.DataArray(1))
    graph.add_source("b", xr.DataArray(3))
    used = graph.derive("scaled", Recipe.bind(Scale(2), Follow("a")))
    alternate = PendingRecipe(Recipe.bind(Scale(2), Follow("b")))
    graph.derive(
        "total",
        Recipe.bind(Add(), EarlierStep(used), other=EarlierStep(used, alternate)),
    )
    edited = graph.edit_application("total", used, Scale(10))
    xr.testing.assert_identical(graph.data(edited), xr.DataArray(20))
    assert graph.followed_entries("total") == {"a", "b"}
    assert graph.is_stale("total")
    xr.testing.assert_identical(graph.data(graph.refresh("total")), xr.DataArray(40))


def test_mixed_history_is_reviewed_and_published_by_the_graph():
    from contextlib import contextmanager

    from erlab._provenance import HistoryChange
    from erlab._provenance._graph import CheckpointInputs

    stale = []
    inputs = {}
    graph = ProvenanceGraph(
        source_state_changed=stale.append,
        checkpoints=_checkpoints(
            lambda key, _graph_revisions: CheckpointInputs(inputs.get(key, ()))
        ),
    )
    graph.add_source("source", xr.DataArray(2))
    operand = graph.add_source("reference", xr.DataArray(4))
    inputs["new"] = (operand,)
    initial = graph.derive("native", Recipe.bind(Scale(2), Follow("source")))
    original = graph.add_source("external", xr.DataArray(5))
    graph.derive("dependent", Recipe.bind(Scale(3), Follow("external")))
    before = graph.workspace_version
    revisions = graph.revision_ids
    events = []

    # Two imported windows can restore the same saved checkpoint together.
    shared = xr.DataArray(8)
    peers = (
        _restore_frame(graph, "external", "new", shared),
        _restore_frame(graph, "first", "new", shared),
    )

    @contextmanager
    def install(accept):
        def review():
            events.append("review")
            assert graph.current_revision("native") != initial
            assert graph.current_revision("external") == "new"
            assert graph.current_revision("first") == "new"
            assert not graph.is_stale("dependent")
            with pytest.raises(RuntimeError, match="review"):
                graph.remove_entry("source")
            if not accept:
                raise ValueError("rejected")

        def published():
            events.append(("published", graph.is_stale("dependent")))

        try:
            yield Installation(review, lambda: events.append("bind"), published)
        except ValueError:
            assert "first" not in graph
            assert graph.current_revision("external") == original
            assert graph.current_revision("native") == initial
            events.append("undo")
            raise

    change = HistoryChange("native", initial, "edit", Scale(4))
    with pytest.raises(ValueError, match="rejected"):
        graph.change_history([change], programs=peers, install_peers=install(False))
    assert events == ["review", "undo"]
    assert not stale
    assert graph.workspace_version == before
    assert graph.revision_ids == revisions
    assert not graph.is_stale("dependent")

    graph.change_history([change], programs=peers, install_peers=install(True))
    assert events == ["review", "undo", "review", "bind", ("published", True)]
    assert stale == ["dependent"]
    assert graph.workspace_version[0] == before[0] + 1
    assert graph.data(graph.current_revision("native")).item() == 8
    assert graph.data(graph.current_revision("first")).item() == 8
    graph.remove_entry("first")
    assert graph.data(graph.current_revision("external")).item() == 8
    assert graph.data(graph.refresh("dependent")).item() == 24
    graph.remove_entry("reference")
    assert operand in graph.checkpoint_ids
    xr.testing.assert_identical(graph.data(operand), xr.DataArray(4))


@pytest.mark.parametrize("peer", [False, True], ids=["native", "peer"])
def test_history_review_rechecks_shared_files_before_commit(
    graph, tmp_path, monkeypatch, peer
):
    from contextlib import nullcontext

    from erlab._provenance import HistoryChange
    from erlab._provenance._checkpoint import FileReads

    path = tmp_path / "scan.dat"
    path.write_bytes(b"one")
    reads = FileReads()
    reads.watch(str(path))
    graph.add_source("source", xr.DataArray(2))
    original = graph.derive("native", Recipe.bind(Scale(2), Follow("source")))
    before = graph.workspace_version
    change = HistoryChange("native", original, "edit", Scale(4))
    published = []
    review = Installation(
        lambda: path.write_bytes(b"changed"),
        lambda: published.append("bind"),
        lambda: published.append("published"),
    )
    if not peer:
        monkeypatch.setattr(graph, "_install", lambda updates: nullcontext(review))
    with pytest.raises(OSError, match=r"scan\.dat"):
        graph.change_history(
            [change], files=reads, install_peers=nullcontext(review) if peer else None
        )
    assert graph.workspace_version == before
    assert graph.current_revision("native") == original
    assert not published


def test_history_batch_evaluates_all_windows_before_publication(graph):
    from erlab._provenance import HistoryChange
    from erlab._provenance._operations import IselOperation

    graph.add_source("signal", xr.DataArray([1.0, 2.0], dims="x"))
    older = {
        uid: graph.derive(uid, Recipe.bind(Scale(2), Follow("signal")), auto=True)
        for uid in ("first", "second")
    }
    with pytest.raises((ValueError, IndexError)):
        graph.change_history(
            [
                HistoryChange("first", older["first"], "edit", Scale(3)),
                HistoryChange(
                    "second", older["second"], "edit", IselOperation(kwargs={"x": 3})
                ),
            ]
        )
    with pytest.raises(ValueError, match="cycle"):
        graph.change_history(
            [
                HistoryChange(
                    "first",
                    older["first"],
                    "edit",
                    Scale(3),
                    {"data": Follow("second")},
                ),
                HistoryChange(
                    "second",
                    older["second"],
                    "edit",
                    Scale(3),
                    {"data": Follow("first")},
                ),
            ]
        )
    assert {uid: graph.current_revision(uid) for uid in older} == older
    assert all(graph.entry(uid).auto for uid in older)


def test_deleting_an_earlier_operation_connects_its_inputs_directly(graph):
    from erlab._provenance import HistoryChange

    signal = graph.add_source("signal", xr.DataArray(3))
    graph.add_source("offset", xr.DataArray(4))
    first = graph.derive("result", Recipe.bind(Scale(2), Follow("signal")))
    graph.replace(
        "result", Recipe.bind(Add(), Follow("offset"), other=Follow("result"))
    )
    graph.change_history([HistoryChange("result", first, "delete")])
    current = graph.source_revision("result")
    assert graph.revision(current).producer.revisions_by_slot()["other"] == signal
    assert graph.followed_entries("result") == {"offset", "signal"}
    xr.testing.assert_identical(graph.data(current), xr.DataArray(7))
    graph.replace("signal", Recipe.bind(Scale(3), Follow("signal")))
    xr.testing.assert_identical(graph.data(graph.refresh("result")), xr.DataArray(13))


def test_deleting_the_only_operation_restores_its_input_checkpoint(graph):
    from erlab._provenance import HistoryChange

    original = graph.add_source("signal", xr.DataArray(3))
    first = graph.derive("result", Recipe.bind(Scale(2), Follow("signal")))
    graph.change_history([HistoryChange("result", first, "delete")])
    assert graph.source_revision("result") == original
    assert graph.entry("result").recipe is None
    assert graph.source_revision("signal") == original
    xr.testing.assert_identical(graph.data(original), xr.DataArray(3))


def test_delete_reconnects_a_fixed_source_as_a_named_input(graph):
    from erlab._provenance import HistoryChange, Pin

    signal = graph.add_source("signal", xr.DataArray(3))
    graph.add_source("offset", xr.DataArray(4))
    first = graph.replace("signal", Recipe.bind(Scale(2), Follow("signal", "source")))
    graph.replace(
        "signal", Recipe.bind(Add(), Follow("offset"), other=Follow("signal"))
    )
    graph.change_history([HistoryChange("signal", first, "delete")])
    assert dict(graph.entry("signal").recipe.inputs)["other"] == Pin(signal)

    def check(key):
        applied = graph.revision(key).producer
        assert applied.origin("other").role == "source"
        assert applied.origin("other").entry_id is None
        assert applied.revisions_by_slot()["other"] == signal
        xr.testing.assert_identical(graph.data(key), xr.DataArray(7))

    check(graph.source_revision("signal"))
    check(graph.refresh("signal"))


@pytest.mark.parametrize("child_first", [False, True])
def test_shared_history_edit_leaves_child_stale_until_it_uses_new_parent(
    graph, child_first
):
    from erlab._provenance import HistoryChange

    graph.add_source("scan", xr.DataArray(2))
    old_parent = graph.derive("parent", Recipe.bind(Scale(3), Follow("scan")))
    old_child = graph.derive("child", Recipe.bind(Scale(5), Follow("parent")))
    changes = [
        HistoryChange("parent", old_parent, "edit", Scale(4)),
        HistoryChange("child", old_child, "edit", Scale(7)),
    ]
    graph.change_history(changes[::-1] if child_first else changes)
    parent = graph.source_revision("parent")
    child = graph.source_revision("child")
    assert graph.revision(child).producer.revisions_by_slot() == {"data": old_parent}
    xr.testing.assert_identical(graph.data(child), xr.DataArray(42))
    assert not graph.is_stale("parent")
    assert graph.is_stale("child")
    refreshed = graph.refresh("child")
    assert graph.revision(refreshed).producer.revisions_by_slot() == {"data": parent}
    xr.testing.assert_identical(graph.data(refreshed), xr.DataArray(56))
    assert not graph.is_stale("child")


@pytest.mark.parametrize("child_first", [False, True])
def test_batch_filter_edit_invalidates_only_the_displayed_operand(graph, child_first):
    from erlab._provenance import HistoryChange

    raw = graph.add_source("scan", xr.DataArray(2))
    shown = graph.set_display_operation("scan", Scale(3))
    a = graph.derive("raw", Recipe.bind(Scale(2), Follow("scan", "source")))
    b = graph.derive("filtered", Recipe.bind(Scale(2), Follow("scan", "displayed")))
    changes = [
        HistoryChange("scan", shown, "edit", Scale(5)),
        HistoryChange("raw", a, "edit", Scale(7)),
        HistoryChange("filtered", b, "edit", Scale(7)),
    ]
    graph.change_history(changes[::-1] if child_first else changes)
    assert graph.source_revision("scan") == raw
    assert graph.data(graph.current_revision("raw")).item() == 14
    assert graph.data(graph.current_revision("filtered")).item() == 42
    assert not graph.is_stale("raw")
    assert graph.is_stale("filtered")
    assert graph.data(graph.refresh("filtered")).item() == 70


def test_failed_refresh_discards_only_dependent_requests(graph):
    graph.queue_source_refresh("upstream", "failed")
    graph.queue_source_refresh("failed", "child")
    graph.queue_source_refresh("child", "grandchild")
    graph.queue_source_refresh("other-upstream", "grandchild")
    graph.queue_source_refresh("unrelated", "kept")

    graph.discard_source_refreshes(("failed",), failed=True)

    assert not graph.source_refresh_queued("upstream", "failed")
    assert not graph.source_refresh_queued("failed", "child")
    assert not graph.source_refresh_queued("child", "grandchild")
    assert not graph.source_refresh_queued("other-upstream", "grandchild")
    assert graph.source_refresh_queued("unrelated", "kept")


@pytest.mark.parametrize("observed", [False, True])
def test_pending_readers_follow_only_their_declared_data_role(graph, observed):
    key = graph.add_source("scan", xr.DataArray(3))
    for role in ("source", "displayed"):
        graph.declare_inputs(
            role,
            (DeclaredInput(Follow("scan", role), revision_id=key),),
        )
        if observed:
            graph.add_source(role, xr.DataArray(3))
        assert graph.dependency_status(role) == "current"
    graph.set_display_operation("scan", Scale(2))
    assert graph.dependency_status("displayed") == "changed"
    assert graph.dependency_status("source") == "current"
    graph.set_display_operation("scan", None)
    assert graph.dependency_status("displayed") == "current"
    assert not graph.is_stale("displayed")
    graph.set_display_operation("scan", Scale(3))
    graph.remove_entry("scan")
    assert graph.dependency_status("displayed") == "missing"
    assert graph.is_stale("displayed")
    assert not graph.is_stale("source")


@pytest.mark.parametrize("requested", [False, True])
def test_observation_cannot_accept_a_new_input(requested):
    changed = []
    graph = ProvenanceGraph(source_state_changed=changed.append)
    raw = graph.add_source("scan", xr.DataArray(3))
    graph.declare_inputs("cut", (DeclaredInput(Follow("scan"), revision_id=raw),))
    graph.adopt_checkpoint("cut", "first", xr.DataArray(3))
    if requested:
        graph.set_checkpoint_stale("cut", stale=True)
    changed.clear()
    graph.set_display_operation("scan", Scale(2))
    assert changed == ["cut"]
    graph.adopt_checkpoint("cut", "renamed", xr.DataArray(3, name="cut"))
    assert graph.source_state("cut") == "stale"
    assert graph.dependency_status("cut") == "changed"
    graph.set_display_operation("scan", None)
    assert graph.source_state("cut") == ("stale" if requested else "fresh")
    assert graph.dependency_status("cut") == "current"


@pytest.mark.parametrize("after_frame", [False, True])
def test_undo_rename_restores_filtered_revision_and_freshness(graph, after_frame):
    from erlab._provenance._graph import CapturedCheckpoint
    from erlab._provenance._operations import RenameOperation

    scan = xr.DataArray(np.arange(6).reshape(2, 3), dims=("x", "y"))
    graph.add_source("scan", scan)
    if after_frame:
        graph.rename("scan", RenameOperation(name="image"))
        graph.replace_frames(
            [CapturedCheckpoint("scan", "frame", scan)], on_commit=lambda: None
        )
        scan = scan.rename("image")
    graph.set_display_operation("scan", Scale(2))
    accepted = graph.current_revision("scan")
    graph.derive("result", Recipe.bind(Scale(3), Follow("scan")))
    graph.rename("scan", RenameOperation(name="cut"))
    assert graph.is_stale("result")
    xr.testing.assert_identical(
        graph.data(graph.current_revision("scan")), scan.rename("cut") * 2
    )
    graph.rename("scan", RenameOperation(name=scan.name))
    assert graph.current_revision("scan") == accepted
    assert not graph.is_stale("result")
    xr.testing.assert_identical(graph.data(accepted), scan * 2)


@pytest.mark.parametrize(
    "change", ["scan", "refresh", "override", "reopen", "duplicate"]
)
def test_new_frames_keep_only_the_effective_rename(graph, change):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._duplicate import EntryBranch
    from erlab._provenance._graph import CapturedCheckpoint
    from erlab._provenance._operations import ArithmeticOperation, RenameOperation

    scan = xr.DataArray(np.arange(6).reshape(2, 3), dims=("x", "y"), name="raw")
    source, result = "scan", "result"
    graph.add_source(source, scan)
    if change == "scan":
        result = source
    else:
        graph.derive(
            result,
            Recipe.bind(
                ArithmeticOperation(symbol="+"), Follow(source), other=Follow(source)
            ),
        )

    sizes = []
    for i in range(8):
        name = f"cut_{i}"
        graph.rename(result, RenameOperation(name=name))
        if change in {"scan", "override"}:
            expected = scan + i
            graph.replace_frames(
                [CapturedCheckpoint(result, f"frame{i}", expected)],
                on_commit=lambda: None,
            )
        elif change == "refresh":
            graph.adopt_checkpoint(source, f"frame{i}", scan + i)
            graph.refresh(result)
            expected = (scan + i) * 2
        elif change == "reopen":
            saved = GraphDocument.capture(graph).model_dump_json()
            restored = ProvenanceGraph()
            GraphDocument.model_validate_json(saved).restore(
                restored,
                open_entries={source: source, result: result},
                entry_ids={},
                revision_ids={},
                checkpoint_ids=graph.checkpoint_ids,
                checkpoint=graph.data,
            )
            graph = restored
            expected = scan * 2
        else:
            copied = {source: f"scan{i}", result: f"result{i}"}
            EntryBranch(graph, copied).attach({})
            graph.remove_entry(result)
            graph.remove_entry(source)
            source, result = copied[source], copied[result]
            expected = scan * 2
        shown = graph.data(graph.current_revision(result))
        xr.testing.assert_identical(shown, expected.rename(name))
        assert len(graph.frame_input(result)[1]) == 1
        if change in {"scan", "override"}:
            assert not list(graph.recorded_inputs(result))
            if change == "scan":
                assert not list(graph.update_inputs(result))
        sizes.append(len(GraphDocument.capture(graph).revisions))

    assert sizes[-2:] == sizes[2:4]
    if change != "scan":
        graph.adopt_checkpoint(source, "new", scan + 10)
        xr.testing.assert_identical(
            graph.data(graph.refresh(result)), ((scan + 10) * 2).rename(name)
        )


def test_rename_keeps_the_pending_recipe_and_accepted_filter(graph):
    from erlab._provenance._operations import RenameOperation

    raw = xr.DataArray(np.arange(6).reshape(2, 3), dims=("x", "y"), name="scan")
    graph.add_source("scan", raw)
    graph.derive("result", Recipe.bind(Scale(2), Follow("scan")))
    graph.set_display_operation("result", Scale(3))
    graph.set_recipe("result", Recipe.bind(Scale(5), Follow("scan")))
    graph.rename("result", RenameOperation(name="cut"))
    expected = raw.rename("cut")
    assert graph.is_stale("result")
    xr.testing.assert_identical(
        graph.data(graph.source_revision("result")), expected * 2
    )
    xr.testing.assert_identical(
        graph.data(graph.current_revision("result")), expected * 6
    )

    graph.set_display_operation("scan", Scale(7))
    graph.set_display_operation("scan", None)
    assert graph.is_stale("result")
    refreshed = graph.refresh("result")
    xr.testing.assert_identical(graph.data(refreshed), expected * 15)
    assert not graph.is_stale("result")


def test_reading_a_failed_auto_result_does_not_retry_it():
    attempts = []

    def fail(uid):
        attempts.append(uid)
        raise ValueError("No data")

    seen = []
    graph = ProvenanceGraph(
        refresh_declared=fail,
        source_state_changed=lambda uid: seen.append(graph.source_state(uid)),
    )
    first = graph.add_source("scan", xr.DataArray(1))
    graph.declare_inputs(
        "cut", (DeclaredInput(Follow("scan"), revision_id=first),), auto=True
    )
    graph.replace("scan", Recipe.bind(Scale(2), Follow("scan")))
    assert graph.source_state("cut") == "unavailable"
    assert graph.auto_error("cut") == "No data"
    assert seen == ["stale", "unavailable"]
    graph.adopt_checkpoint("cut", "original", xr.DataArray(1))
    assert attempts == ["cut"]
    assert graph.source_state("cut") == "unavailable"
    graph.replace("scan", Recipe.bind(Scale(2), Follow("scan")))
    assert attempts == ["cut", "cut"]
    graph.set_auto("cut", enabled=False)
    assert seen[-1] == "stale"


def test_status_reads_do_not_query_live_windows():
    version = "first"
    reads = []

    def snapshot(uid, role):
        reads.append(uid)
        return version

    graph = ProvenanceGraph(snapshot_token=snapshot)
    graph.declare_inputs(
        "result", (DeclaredInput(Follow("scan"), snapshot_token=version),)
    )
    for token, status in (("second", "changed"), ("first", "current")):
        version = token
        graph.source_changed("scan")
        reads.clear()
        assert graph.source_state("result") == (
            "stale" if status == "changed" else "fresh"
        )
        assert graph.dependency_status("result") == status
        assert not reads


def test_new_snapshot_checks_only_the_changed_input():
    tokens = {"scan": "initial", "other": "fixed"}
    checked = []

    def snapshot(uid, role):
        checked.append((uid, role))
        return tokens[uid]

    graph = ProvenanceGraph(snapshot_token=snapshot)
    for uid in ("left", "right"):
        graph.declare_inputs(
            uid,
            (
                DeclaredInput(Follow("other"), snapshot_token=tokens["other"]),
                DeclaredInput(Follow("scan"), snapshot_token=tokens["scan"]),
            ),
        )
    for version in ("second", "third"):
        checked.clear()
        tokens["scan"] = version
        graph.source_changed("scan")
        assert graph.is_stale("left")
        assert graph.is_stale("right")
        assert checked == [("scan", "displayed")]

    # Returning to the original snapshot must still check the other input.
    tokens["other"] = "new"
    graph.source_changed("other")
    tokens["scan"] = "initial"
    graph.source_changed("scan")
    assert graph.is_stale("left")
    assert graph.is_stale("right")
    tokens["other"] = "fixed"
    graph.source_changed("other")
    assert not graph.is_stale("left")
    assert not graph.is_stale("right")


@pytest.mark.parametrize("reloaded", [False, True])
def test_first_checkpoint_compares_the_versions_accepted_before_reload(reloaded):
    from erlab._provenance._graph import CheckpointReader

    def reject_read(key):
        pytest.fail(f"Checking the input version read {key}")

    snapshots = {"scan": "original", "tool": "sum"}
    graph = ProvenanceGraph(snapshot_token=lambda uid, role: snapshots[uid])
    graph.declare_inputs(
        "tool", (DeclaredInput(Follow("scan", "source"), "first", snapshots["scan"]),)
    )
    graph.declare_inputs(
        "result", (DeclaredInput(Follow("tool"), snapshot_token=snapshots["tool"]),)
    )
    # A file reload can supply the first array that the graph sees.
    key = "second" if reloaded else "first"
    if reloaded:
        snapshots["scan"] = "replacement"
    graph.adopt_checkpoint("scan", key, CheckpointReader(key, reject_read))
    for uid in ("tool", "result"):
        assert graph.is_stale(uid) == reloaded
        assert graph.dependency_status(uid) == ("changed" if reloaded else "current")


@pytest.mark.parametrize("read_at", ["never", "before", "during", "after"])
def test_unopened_program_between_a_scan_and_a_native_result(read_at):
    """The state visible to an observer must include the entire branch."""
    states = []
    branch = ("program", "tool", "result")

    def changed(uid):
        states.append((uid, tuple(graph.is_stale(key) for key in branch)))

    graph = ProvenanceGraph(source_state_changed=changed)
    scan = graph.add_source("scan", xr.DataArray(3))
    graph.declare_inputs("program", (DeclaredInput(Follow("scan"), scan),))
    graph.declare_inputs("tool", (DeclaredInput(Follow("program"), "double"),))
    graph.add_source("tool", xr.DataArray(6))
    graph.derive("result", Recipe.bind(Scale(3), Follow("tool")))

    def read(when):
        if when == read_at:
            graph.adopt_checkpoint("program", "double", xr.DataArray(6))

    read("before")
    states.clear()
    for value, when in [(Scale(2), "during"), (None, "after")]:
        graph.set_display_operation("scan", value)
        expected = (value is not None,) * len(branch)
        assert sorted(states) == [(key, expected) for key in sorted(branch)]
        states.clear()
        read(when)
        assert not states
        assert tuple(graph.is_stale(key) for key in branch) == expected
        assert graph.data(graph.current_revision("result")).item() == 18


def test_reset_unblocks_auto_for_a_tool_waiting_for_two_inputs():
    graph = ProvenanceGraph()
    scan = graph.add_source("scan", xr.DataArray(3))
    weights = graph.add_source("weights", xr.DataArray(4))
    graph.declare_inputs("program", (DeclaredInput(Follow("scan"), scan),))
    graph.adopt_checkpoint("program", "double", xr.DataArray(6))
    graph.register_tool(
        "tool",
        (
            ToolInput("data", Follow("weights"), weights, primary=True),
            ToolInput("other", Follow("program"), "double"),
        ),
        {},
        auto=True,
    )
    graph.set_display_operation("scan", Scale(2))
    graph.set_display_operation("weights", Scale(3))
    assert graph.auto_blockers("tool") == {"program"}
    assert graph.data(graph.current_revision("tool")).item() == 4
    graph.set_display_operation("scan", None)
    assert not graph.is_stale("tool")
    assert graph.data(graph.current_revision("tool")).item() == 12


def test_freshness_at_each_step_of_a_join():
    """Compare with the original inputs for every order of these four actions."""
    import itertools

    from erlab._provenance import Pin

    for order in itertools.permutations(("left", "right", "request", "read")):
        graph = ProvenanceGraph()
        left = graph.add_source("left", xr.DataArray(3))
        right = graph.add_source("right", xr.DataArray(4))
        graph.declare_inputs("a", (DeclaredInput(Follow("left"), left),))
        graph.declare_inputs("b", (DeclaredInput(Follow("right"), right),))
        graph.declare_inputs(
            "sum", (DeclaredInput(Follow("a"), "a1"), DeclaredInput(Follow("b"), "b1"))
        )
        graph.add_source("sum", xr.DataArray(7))
        graph.derive("result", Recipe.bind(Scale(2), Follow("sum")))
        graph.derive("fixed", Recipe.bind(Scale(2), Pin(left)))
        graph.declare_inputs("raw", (DeclaredInput(Follow("left", "source"), left),))

        # This model uses only the actions. It has no concept of checkpoints,
        # subscriptions or the order in which the graph visits readers.
        active = set()
        for action in (*order, *(item for item in order if item != "read")):
            if action == "read":
                graph.adopt_checkpoint("a", "a1", xr.DataArray(3))
            else:
                active.symmetric_difference_update({action})
                if action == "request":
                    graph.set_checkpoint_stale("sum", stale=action in active)
                else:
                    graph.set_display_operation(
                        action, Scale(2) if action in active else None
                    )
            expected = {
                "a": "left" in active,
                "b": "right" in active,
                "sum": bool(active),
                "result": bool(active),
                "fixed": False,
                "raw": False,
            }
            actual = {key: graph.is_stale(key) for key in expected}
            assert actual == expected, (order, action, active)


def test_reader_attached_to_an_already_stale_input(graph):
    scan = graph.add_source("scan", xr.DataArray(3))
    graph.declare_inputs("pending", (DeclaredInput(Follow("scan"), scan),))
    graph.set_display_operation("scan", Scale(2))
    graph.declare_inputs("reader", (DeclaredInput(Follow("pending"), "p"),))
    assert graph.is_stale("reader")
    graph.adopt_checkpoint("pending", "p", xr.DataArray(3))
    assert graph.is_stale("pending")
    assert graph.is_stale("reader")
    graph.set_display_operation("scan", None)
    assert not graph.is_stale("reader")


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("request_first", [False, True])
def test_resetting_a_filter_preserves_an_independent_tool_invalidation(
    graph, observed, request_first
):
    from erlab._provenance._duplicate import EntryBranch

    key = graph.add_source("scan", xr.DataArray(3))
    graph.declare_inputs("tool", (DeclaredInput(Follow("scan"), key),))
    if observed:
        graph.add_source("tool", xr.DataArray(3))
    if not request_first:
        graph.set_display_operation("scan", Scale(2))
    graph.set_checkpoint_stale("tool", stale=True)
    EntryBranch(graph, {"tool": "copy"}).attach({})
    if request_first:
        graph.set_display_operation("scan", Scale(2))
    graph.set_display_operation("scan", None)
    assert graph.dependency_status("tool") == "current"
    assert graph.is_stale("tool")
    graph.set_checkpoint_stale("tool", stale=False)
    assert not graph.is_stale("tool")
    assert graph.is_stale("copy")


def test_export_code_cannot_replace_a_live_selection():
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._graph import CheckpointInputs

    def inputs(key, _graph_revisions):
        if key == "export":
            return CheckpointInputs(
                (scan,), (CheckpointLink("data", Follow("scan"), scan),)
            )
        return CheckpointInputs()

    graph = ProvenanceGraph(checkpoints=_checkpoints(inputs))
    scan = graph.add_source("scan", xr.DataArray(2))
    parent = graph.add_source("parent", xr.DataArray(6))
    selection = DeclaredInput(Follow("parent"), parent)
    graph.declare_inputs("view", (selection,))
    graph.adopt_checkpoint("view", "export", xr.DataArray(6))

    restored = ProvenanceGraph(checkpoints=_checkpoints(inputs))
    GraphDocument.capture(graph).restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    for current in (graph, restored):
        assert current.image_input("view") == Follow("parent")
        current.set_display_operation("scan", Scale(3))
        assert not current.is_stale("view")
        current.set_display_operation("parent", Scale(2))
        assert current.is_stale("view")


def test_first_read_of_a_stored_program_preserves_its_update_request():
    from erlab._provenance._graph import CheckpointInputs

    def inputs(key, _graph_revisions):
        if key == "double":
            return CheckpointInputs(
                (scan,), (CheckpointLink("data", Follow("scan"), scan),)
            )
        return CheckpointInputs()

    graph = ProvenanceGraph(checkpoints=_checkpoints(inputs))
    scan = graph.add_source("scan", xr.DataArray(3))
    graph.declare_inputs("program", (DeclaredInput(Follow("scan"), scan, name="data"),))
    graph.set_display_operation("scan", Scale(3))
    graph.set_checkpoint_stale("program", stale=True)
    graph.adopt_checkpoint("program", "double", xr.DataArray(6))
    assert graph.has_calculation("program")
    graph.set_display_operation("scan", None)
    assert graph.is_stale("program")
    assert graph.dependency_status("program") == "current"
    graph.set_checkpoint_stale("program", stale=False)
    assert not graph.is_stale("program")


def test_an_image_binding_is_independent_of_named_tool_inputs(graph):
    selection = Follow("scan")
    result = Follow("editor", output_id="fit")
    graph.declare_inputs("view", (DeclaredInput(selection),))
    assert graph.image_input("view") == selection
    graph.declare_inputs("view", (DeclaredInput(result),))
    assert graph.image_input("view") == result
    assert graph.followers("scan") == ()
    assert graph.followers("editor", selector="fit") == ("view",)
    graph.declare_inputs("view", (DeclaredInput(selection, name="sample"),))
    assert graph.image_input("view") is None
    assert graph.live_sources("view") == ("scan",)
    assert graph.followers("editor") == ()


def test_declared_bindings_retain_closed_inputs_only_while_needed(graph):
    graph.add_source("scan", xr.DataArray(1))
    graph.add_source("grid", xr.DataArray(2))
    scan = DeclaredInput(Follow("scan"))
    grid = DeclaredInput(Follow("grid", "source"))
    graph.declare_inputs("pending", (scan, grid))
    graph.declare_inputs("other", (scan,))
    assert graph.followers("scan") == ("pending", "other")
    assert graph.live_sources("pending") == ("scan", "grid")
    assert graph.dependency_status("pending") == "current"
    graph.remove_entry("scan")
    assert graph.has_source("scan")
    assert graph.dependency_status("pending") == "missing"
    graph.declare_inputs("pending", (grid,))
    assert graph.followers("scan") == ("other",)
    graph.remove_entry("other")
    assert not graph.has_source("scan")
    assert graph.dependency_status("pending") == "current"
    graph.remove_entry("pending")
    assert not graph.followers("grid")


@pytest.mark.parametrize("observed", [False, True])
def test_duplicate_keeps_pending_inputs_inside_and_outside_the_branch(observed):
    from erlab._provenance._duplicate import EntryBranch

    graph = ProvenanceGraph()
    weights = graph.add_source("weights", xr.DataArray(2))
    graph.declare_inputs(
        "reader",
        (
            DeclaredInput(Follow("scan", "source"), name="data"),
            DeclaredInput(Follow("weights"), revision_id=weights, name="weights"),
        ),
    )
    if observed:
        graph.add_source("scan", xr.DataArray(3))
        graph.add_source("reader", xr.DataArray(5))
    EntryBranch(graph, {"scan": "second", "reader": "copy"}).attach({})
    assert graph.live_sources("copy") == ("second", "weights")
    assert graph.followers("scan") == ("reader",)
    assert graph.followers("second", selector="source") == ("copy",)
    assert graph.followers("weights") == ("reader", "copy")
    graph.remove_entry("reader")
    graph.remove_entry("weights")
    assert graph.has_source("weights")
    graph.remove_entry("copy")
    assert not graph.has_source("weights")
    assert not graph.followers("second")


def test_declared_input_rejects_a_cycle_through_a_live_recipe(graph):
    graph.declare_inputs("reader", (DeclaredInput(Follow("scan")),))
    graph.add_source("reader", xr.DataArray(3))
    graph.derive("result", Recipe.bind(Scale(2), Follow("reader")))
    with pytest.raises(ValueError, match="cycle"):
        graph.declare_inputs("reader", (DeclaredInput(Follow("result")),))
    assert graph.live_sources("reader") == ("scan",)
    assert graph.followers("scan") == ("reader",)
    assert not graph.followers("result")
    assert graph.data(graph.current_revision("result")).item() == 6


def test_checkpoint_rejects_cycle_through_a_live_recipe():
    from erlab._provenance._graph import CheckpointInputs

    def inputs(key, _revisions):
        if key == "new":
            return CheckpointInputs(
                (twice,), (CheckpointLink("data", Follow("twice"), twice),)
            )
        return CheckpointInputs()

    graph = ProvenanceGraph(checkpoints=_checkpoints(inputs))
    before = graph.add_source("scan", xr.DataArray(1))
    twice = graph.derive("twice", Recipe.bind(Scale(2), Follow("scan")))
    with pytest.raises(ValueError, match="cycle"):
        graph.adopt_checkpoint("scan", "new", xr.DataArray(2))
    assert graph.current_revision("scan") == before
    assert graph.current_revision("twice") == twice
    assert graph.followers("scan") == ("twice",)
    assert not graph.followers("twice")


def test_a_host_checkpoint_cannot_overwrite_a_calculation(graph):
    graph.add_source("scan", xr.DataArray(2))
    key = graph.derive("cut", Recipe.bind(Scale(2), Follow("scan")))
    with pytest.raises(ValueError, match="calculation"):
        graph.adopt_checkpoint("cut", "other", xr.DataArray(100))
    assert graph.current_revision("cut") == key
    assert graph.followers("scan") == ("cut",)
    graph.adopt_checkpoint("scan", "new", xr.DataArray(3))
    assert graph.data(graph.refresh("cut")).item() == 6


def test_installing_a_checkpoint_does_not_complete_a_pending_selection():

    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())

    raw = graph.add_source("scan", xr.DataArray(1))
    inputs = (DeclaredInput(Follow("scan"), revision_id=raw),)
    graph.declare_inputs("cut", inputs)
    graph.adopt_checkpoint("cut", "first", xr.DataArray(1))
    graph.set_checkpoint_stale("cut", stale=True)
    peer = _restore_frame(graph, "cut", "restored", xr.DataArray(1), "scan", raw)
    graph.change_history([], programs=(peer,))
    assert graph.source_state("cut") == "stale"
    assert graph.dependency_status("cut") == "current"


def test_checkpoints_cannot_create_a_cycle_together():

    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())

    left = graph.add_source("left", xr.DataArray(1))
    right = graph.add_source("right", xr.DataArray(2))
    peers = tuple(
        _restore_frame(graph, uid, f"{uid}-new", xr.DataArray(3), other)
        for uid, other in (("left", "right"), ("right", "left"))
    )
    with pytest.raises(ValueError, match="cycle"):
        graph.change_history([], programs=peers)
    assert graph.current_revision("left") == left
    assert graph.current_revision("right") == right
    assert not graph.followers("left")
    assert not graph.followers("right")


@pytest.mark.parametrize("child_first", [False, True])
def test_batch_checkpoint_uses_the_matching_revision_in_either_order(child_first):
    from erlab._provenance import EarlierStep
    from erlab._provenance._graph import CheckpointInputs

    def inputs(key, _revisions):
        if key == "mean":
            return CheckpointInputs(
                ("raw",), (CheckpointLink("data", Follow("scan"), "raw"),)
            )
        if key == "scaled":
            return CheckpointInputs(
                ("mean",), (CheckpointLink("data", EarlierStep("mean"), "mean"),)
            )
        return CheckpointInputs()

    graph = ProvenanceGraph(checkpoints=_checkpoints(inputs))
    graph.add_source("scan", xr.DataArray(1))
    graph.add_source("result", xr.DataArray(1))
    peers = (
        _restore_frame(graph, "scan", "raw", xr.DataArray(3)),
        _restore_frame(graph, "result", "mean", xr.DataArray(3)),
        _restore_frame(graph, "derived", "scaled", xr.DataArray(6)),
    )
    graph.change_history([], programs=peers[::-1] if child_first else peers)

    assert set(graph.followers("scan")) == {"result", "derived"}
    assert not graph.is_stale("result")
    assert not graph.is_stale("derived")
    graph.remove_entry("result")
    graph.adopt_checkpoint("scan", "next", xr.DataArray(4))
    assert graph.is_stale("derived")
    assert graph.data("raw").item() == 3
    graph.remove_entry("derived")
    assert not graph.has_revision("raw")


def test_mixed_edit_can_reverse_a_dependency_in_one_publication(graph):
    from erlab._provenance import HistoryChange

    graph.add_source("scan", xr.DataArray(1))
    cut = graph.derive("cut", Recipe.bind(Scale(2), Follow("scan")))
    original = graph.derive("parent", Recipe.bind(Scale(3), Follow("cut")))
    change = HistoryChange(
        "cut", cut, "edit", Scale(4), changed_inputs={"data": Follow("parent")}
    )
    graph.add_source("other", xr.DataArray(1))
    peer = HistoryChange(
        "parent", original, "edit", Scale(7), changed_inputs={"data": Follow("other")}
    )
    graph.change_history([change, peer])

    assert graph.followers("parent") == ("cut",)
    assert not graph.followers("cut")
    assert not graph.followers("scan")
    # The edit used the previous value, so the new parent requires an update.
    assert graph.revision(
        graph.current_revision("cut")
    ).producer.revisions_by_slot() == {"data": original}
    assert graph.is_stale("cut")
    assert graph.data(graph.refresh("cut")).item() == 28


def test_invalid_mixed_edit_never_reaches_the_window_installer():
    from contextlib import contextmanager

    from erlab._provenance import HistoryChange

    @contextmanager
    def install(updates=()):
        pytest.fail("The final bindings must be valid before installation.")
        yield Installation()

    graph = ProvenanceGraph(checkpoints=_ProvenanceRevisionStore())
    scan = graph.add_source("scan", xr.DataArray(1))
    cut = graph.derive("cut", Recipe.bind(Scale(2), Follow("scan")))
    graph._install = install
    change = HistoryChange("cut", cut, "edit", Scale(3))
    peer = _restore_frame(graph, "scan", "new", xr.DataArray(2), "cut")
    with pytest.raises(ValueError, match="cycle"):
        graph.change_history([change], programs=(peer,), install_peers=install())
    assert graph.current_revision("scan") == scan
    assert graph.current_revision("cut") == cut
    assert graph.followers("scan") == ("cut",)
    assert not graph.followers("cut")


def test_live_recipe_rejects_cycle_through_a_host_checkpoint():
    graph = ProvenanceGraph()
    graph.declare_inputs("legacy", (DeclaredInput(Follow("native")),))
    graph.add_source("input", xr.DataArray(3))
    graph.derive("native", Recipe.bind(Scale(factor=2), Follow("input")))
    graph.add_source("legacy", xr.DataArray(6))
    with pytest.raises(ValueError, match="cycle"):
        graph.replace("native", Recipe.bind(Scale(factor=2), Follow("legacy")))
    assert graph.live_sources("native") == ("input",)


@pytest.mark.parametrize("destination", [None, "consumer", "fork"])
def test_reload_reads_shared_file_once_across_a_host_checkpoint(
    file_graph, monkeypatch, destination
):
    from concurrent.futures import CancelledError

    graph, path, load, reads = file_graph
    graph.derive("file", load)
    graph.add_source("legacy", xr.DataArray([3, 6]))
    source = Follow("file")
    graph.derive("consumer", Recipe.bind(Add(), Follow("legacy"), other=source))
    before = {
        uid: graph.current_revision(uid) for uid in ("file", "legacy", "consumer")
    }
    staged = []

    _declare_scale(graph, "legacy", "file", 3)
    evaluate = graph._read_program

    def read(result, key, step, inputs):
        staged.append((key, inputs[source][0]))
        return evaluate(result, key, step, inputs)

    monkeypatch.setattr(graph, "_read_program", read)

    def choose(updates, targets):
        assert targets == ("consumer",)
        assert updates.keys() == before.keys()
        xr.testing.assert_identical(updates["file"], xr.DataArray([10, 20]))
        xr.testing.assert_identical(updates["legacy"], xr.DataArray([30, 60]))
        xr.testing.assert_identical(updates["consumer"], xr.DataArray([40, 80]))
        for uid, old in before.items():
            assert graph.current_revision(uid) == old
        if destination is None:
            return None
        return "replace" if destination == "consumer" else {"consumer": destination}

    xr.DataArray([10, 20]).to_netcdf(path, engine="h5netcdf")
    reads.clear()
    plan = graph.plan_update("consumer", command="reload")
    assert plan.entries == ("file", "legacy", "consumer")
    assert plan.file_loads == (load,)
    assert not reads
    assert not staged
    published = set()
    if destination is None:
        revisions = graph.revision_ids
        with pytest.raises(CancelledError):
            graph.reload("consumer", choose_destination=choose, reloaded_uids=published)
        assert not published
        assert graph.revision_ids == revisions
        assert reads == [str(path)]
        assert len(staged) == 1
        for uid, old in before.items():
            assert graph.current_revision(uid) == old
            assert not graph.is_stale(uid)
        # The same request can be retried without stale candidates.
        staged.clear()
        reads.clear()
        destination = "consumer"
    revision = graph.reload(
        "consumer", choose_destination=choose, reloaded_uids=published
    )
    xr.testing.assert_identical(graph.data(revision), xr.DataArray([40, 80]))
    assert reads == [str(path)]
    ((legacy_key, file_key),) = staged
    assert tuple(graph.revision(revision).producer.revisions_by_slot().items()) == (
        ("data", legacy_key),
        ("other", file_key),
    )
    if destination == "consumer":
        assert published == set(before)
        assert graph.current_revision("legacy") == legacy_key
        assert graph.current_revision("file") == file_key
        assert not graph.has_recipe("legacy")
    else:
        assert published == {"fork"}
        for uid, old in before.items():
            assert graph.current_revision(uid) == old
            assert not graph.is_stale(uid)
        assert not graph.followed_entries("fork")
        graph.adopt_checkpoint("legacy", "unrelated", xr.DataArray([7, 8]))
        xr.testing.assert_identical(
            graph.data(graph.refresh("fork")), xr.DataArray([40, 80])
        )
        assert reads == [str(path)]


@pytest.mark.parametrize("destination", [None, "original", "fork"])
def test_reload_publishes_only_the_chosen_branch(file_graph, destination):
    from concurrent.futures import CancelledError

    graph, path, load, reads = file_graph
    file = graph.derive("file", load)
    doubled = graph.derive("doubled", Recipe.bind(Scale(2), Follow("file")))
    graph.add_source("bias", xr.DataArray([1, 1]))
    original = graph.derive(
        "original",
        Recipe.bind(Add(), Follow("doubled"), other=Follow("bias")),
        auto=True,
    )
    original_bindings = graph.entry("original").recipe.inputs
    xr.DataArray([10, 20]).to_netcdf(path, engine="h5netcdf")
    published = set()

    def choose(updates, targets):
        assert targets == ("original",)
        assert set(updates) == {"file", "doubled", "original"}
        xr.testing.assert_identical(updates["file"], xr.DataArray([10, 20]))
        xr.testing.assert_identical(updates["doubled"], xr.DataArray([20, 40]))
        xr.testing.assert_identical(updates["original"], xr.DataArray([21, 41]))
        # The host can change a preview while choosing where to open it.
        updates["original"].data = np.array([-1, -1])
        updates["original"].attrs["preview"] = True
        assert graph.source_revision("file") == file
        assert graph.source_revision("doubled") == doubled
        assert graph.source_revision("original") == original
        if destination is None:
            return None
        return "replace" if destination == "original" else {"original": destination}

    if destination is None:
        before = graph.revision_ids
        with pytest.raises(CancelledError):
            graph.reload("original", choose_destination=choose, reloaded_uids=published)
        assert graph.revision_ids == before
        assert not published
        return

    result = graph.reload(
        "original", choose_destination=choose, reloaded_uids=published
    )
    xr.testing.assert_identical(graph.data(result), xr.DataArray([21, 41]))
    assert len(reads) == 2
    if destination == "original":
        assert published == {"file", "doubled", "original"}
        assert graph.source_revision("file") != file
        assert graph.source_revision("doubled") != doubled
        return

    assert published == {"fork"}
    assert graph.source_revision("file") == file
    assert graph.source_revision("doubled") == doubled
    assert graph.source_revision("original") == original
    assert graph.entry("original").recipe.inputs == original_bindings
    assert graph.entry("original").auto
    assert graph.followed_entries("fork") == {"bias"}
    assert not graph.is_stale("fork")

    xr.DataArray([100, 200]).to_netcdf(path, engine="h5netcdf")
    graph.adopt_checkpoint("bias", "new-bias", xr.DataArray([3, 3]))
    refreshed = graph.refresh("fork")
    xr.testing.assert_identical(graph.data(refreshed), xr.DataArray([23, 43]))
    xr.testing.assert_identical(
        graph.data(graph.source_revision("original")), xr.DataArray([5, 7])
    )
    assert len(reads) == 2

    reloaded = graph.reload("fork")
    xr.testing.assert_identical(graph.data(reloaded), xr.DataArray([203, 403]))
    assert graph.source_revision("file") == file
    assert graph.source_revision("doubled") == doubled
    assert len(reads) == 3


@pytest.mark.parametrize("reopen", [False, True])
def test_recorded_datetime_indexer(graph, reopen):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import SelOperation

    times = np.arange(4).astype("datetime64[s]").astype("datetime64[ns]")
    sample = times + np.timedelta64(400, "ns")
    scan = xr.DataArray(
        np.arange(16.0).reshape(2, 8),
        dims=("angle", "time"),
        coords={"time": np.column_stack((times, sample)).ravel()},
    )
    labels = xr.DataArray(
        sample,
        dims="point",
        coords={
            "point": np.arange(4, dtype=np.float32),
            "timestamp": ("point", sample),
        },
    )
    expected = scan.sel(time=labels)
    np.testing.assert_array_equal(expected[0], [1, 3, 5, 7])
    source = graph.add_source("scan", scan)
    key = graph.derive(
        "result", Recipe.bind(SelOperation(kwargs={"time": labels}), Follow("scan"))
    )
    if reopen:
        restored = ProvenanceGraph()
        GraphDocument.model_validate_json(
            GraphDocument.capture(graph).model_dump_json()
        ).restore(
            restored,
            open_entries={uid: uid for uid in graph.entry_ids},
            entry_ids={},
            revision_ids={},
            checkpoint_ids=graph.checkpoint_ids,
            checkpoint=graph.data,
        )
        graph = restored
        key = graph.refresh("result")
    actual = graph.data(key)
    code = _emit_recorded_lineage(
        graph.recorded_lineage(key), source_names={source: "scan"}, output_name="result"
    )
    env = {"scan": scan, "xr": xr, "np": np}
    exec(code, env)  # noqa: S102
    for result in (actual, env["result"]):
        xr.testing.assert_identical(result, expected)
        assert result.point.dtype == np.float32
        assert result.timestamp.dtype == np.dtype("datetime64[ns]")


def test_reorder_cannot_split_an_accepted_group(graph):
    from erlab._provenance import HistoryChange
    from erlab._provenance._model import (
        _ProvenanceOperationBlockRef,
        stamp_operation_group,
    )
    from erlab._provenance._operations import ArithmeticOperation

    scan = xr.DataArray([1.0, 4.0], dims="x")
    graph.add_source("scan", scan)
    add, double = stamp_operation_group(
        (
            ArithmeticOperation.from_scalar("+", 1),
            ArithmeticOperation.from_scalar("*", 2),
        ),
        kind="calibration",
    )
    graph.derive("out", Recipe.bind(add, Follow("scan")))
    graph.replace("out", Recipe.bind(double, Follow("out")))
    last = graph.replace(
        "out", Recipe.bind(ArithmeticOperation.from_scalar("-", 3), Follow("out"))
    )
    (section,) = graph.reorder_sections("out")
    group, subtract = (block.ref for block in section.blocks)
    split = (
        _ProvenanceOperationBlockRef(0, 1),
        subtract,
        _ProvenanceOperationBlockRef(1, 2),
    )
    with pytest.raises(ValueError, match="every block"):
        graph.change_history(
            (HistoryChange("out", last, "reorder", order={section.ref: split}),)
        )
    assert graph.current_revision("out") == last
    xr.testing.assert_identical(graph.data(last), (scan + 1) * 2 - 3)

    graph.change_history(
        (HistoryChange("out", last, "reorder", order={section.ref: (subtract, group)}),)
    )
    xr.testing.assert_identical(
        graph.data(graph.current_revision("out")), (scan - 3 + 1) * 2
    )


def test_reorder_preserves_each_operation_and_follows_the_next_scan(graph):
    from erlab._provenance import HistoryChange
    from erlab._provenance._operations import ArithmeticOperation

    scan = xr.DataArray([1.0, 4.0], dims="x")
    graph.add_source("scan", scan)
    graph.derive(
        "out", Recipe.bind(ArithmeticOperation.from_scalar("+", 1), Follow("scan"))
    )
    second = graph.replace(
        "out", Recipe.bind(ArithmeticOperation.from_scalar("*", 2), Follow("out"))
    )
    (section,) = graph.reorder_sections("out")
    order = {section.ref: tuple(block.ref for block in reversed(section.blocks))}
    change = HistoryChange("out", second, "reorder", order=order)
    graph.adopt_checkpoint("scan", "next", scan + 3)
    graph.change_history((change,))
    key = graph.current_revision("out")
    xr.testing.assert_identical(graph.data(key), scan * 2 + 1)
    assert graph.is_stale("out")
    _, multiply, increment = graph.recorded_lineage(key)
    assert multiply.producer.operation == ArithmeticOperation.from_scalar("*", 2)
    assert increment.producer.operation == ArithmeticOperation.from_scalar("+", 1)
    xr.testing.assert_identical(graph.data(graph.refresh("out")), (scan + 3) * 2 + 1)
    assert graph.followed_entries("out") == {"scan"}
    with pytest.raises(ValueError, match="calculation changed"):
        graph.change_history((change,))


def test_refresh_rebases_earlier_steps_on_current_inputs(graph):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import ArithmeticOperation, ThinOperation

    scan = xr.DataArray(np.arange(6.0).reshape(3, 2), dims=("x", "y"))
    graph.add_source("scan", scan)
    graph.derive(
        "result",
        Recipe.bind(ThinOperation(mode="per_dim", factors={"x": 2}), Follow("scan")),
    )
    increment = Recipe.bind(ArithmeticOperation.from_scalar("+", 1.0), Follow("result"))
    graph.replace("result", increment)
    for n in range(1, 7):
        source = f"scan-{n}"
        graph.adopt_checkpoint("scan", source, scan + n * 10)
        graph.refresh("result")
        key = graph.replace("result", increment)
        xr.testing.assert_identical(graph.data(key), scan[::2] + n * 10 + n + 1)
        assert not graph.is_stale("result")
        lineage = {r.revision_id for r in graph.recorded_lineage(key)}
        assert len(lineage) == n + 3
        assert set(GraphDocument.capture(graph).revisions) == lineage
        assert graph.checkpoint_ids == {source, key}


@pytest.mark.parametrize("read_from", ["record", "document"])
def test_loader_arguments_are_isolated_from_history_and_reload(file_graph, read_from):
    from erlab._provenance._document import GraphDocument

    graph, _, load, _ = file_graph
    key = graph.derive("scan", load)
    if read_from == "record":
        call = graph.recorded_load(key).call
    else:
        document = GraphDocument.capture(graph)
        call = document.calculations[document.revisions[key].calculation].call
    call.kwargs["engine"] = "scipy"
    assert graph.recorded_load(key).call.kwargs == {"engine": "h5netcdf"}
    xr.testing.assert_identical(graph.data(graph.reload("scan")), xr.DataArray([1, 2]))


def test_workspace_tracks_readers_without_retaining_their_owners(graph):
    import gc

    class Reader:
        pass

    source = graph.add_source("scan", xr.DataArray([1.0]))
    step = Recipe.bind(Scale(factor=2), Follow("scan"))
    first = graph.replace("scan", step)
    second = graph.replace("scan", step)
    last = graph.replace("scan", step)
    baseline = graph.workspace_version
    with graph.retain(first):
        assert graph.workspace_version == baseline
        assert graph.checkpoint_ids == {source, last}
    owner = Reader()
    graph.retain_inputs(owner, (first,))
    retained = graph.workspace_version
    assert retained != baseline
    graph.retain_inputs(owner, (first,))
    assert graph.workspace_version == retained
    restore = graph.restore_inputs_on_failure(owner)
    graph.retain_inputs(owner, (second,))
    replaced = graph.workspace_version
    assert retained != replaced
    assert graph.checkpoint_ids == {source, second, last}
    restore()
    assert graph.checkpoint_ids == {source, first, last}
    restored = graph.workspace_version
    assert restored != replaced
    del restore, owner
    if graph.workspace_version == restored:
        gc.collect()
    assert graph.workspace_version != restored
    assert graph.checkpoint_ids == {source, last}


@pytest.mark.parametrize(
    "damage", ["layout", "recipe", "calculation", "source", "axes", "nested", "operand"]
)
def test_workspace_rejects_inconsistent_display_filter(graph, damage):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import AssignAttrsOperation, TransposeOperation
    from erlab._provenance._records import DisplayFilter

    data = xr.DataArray([[1, 2], [3, 4]], dims=("x", "y"))
    graph.add_source("scan", data)
    other = graph.add_source("other", data + 1)
    view = DisplayFilter(
        operation=AssignAttrsOperation(attrs={"view": 1}), input_dims=data.T.dims
    )
    shown = graph.set_display_operation("scan", view)
    saved = GraphDocument.capture(graph).model_dump(mode="json")
    row = saved["revisions"][shown]
    operation = saved["calculations"][row["calculation"]]["operation"]
    if damage in ("nested", "operand"):
        from erlab._provenance._operations import ShiftFromInputOperation

        invalid = view if damage == "nested" else ShiftFromInputOperation(along="x")
        operation["operation"] = invalid.model_dump(mode="json")
        with pytest.raises(ValueError, match="one operation"):
            GraphDocument.model_validate(saved)
        return
    if damage == "layout":
        del operation["input_dims"]
        with pytest.raises(ValueError, match="input_dims"):
            GraphDocument.model_validate(saved)
        return
    if damage == "recipe":
        row["recipe"] = None
    elif damage == "calculation":
        applied = row["operands"][0][1]
        row["recipe"] = saved["revisions"][applied]["recipe"]
    elif damage == "source":
        saved["entries"]["scan"]["source"] = other
    else:
        saved["calculations"][row["calculation"]]["operation"] = TransposeOperation(
            dims=("x", "z")
        ).model_dump(mode="json")

    document = GraphDocument.model_validate(saved)
    restored = ProvenanceGraph()
    with pytest.raises(ValueError, match="display filter"):
        document.restore(
            restored,
            open_entries={uid: uid for uid in graph.entry_ids},
            entry_ids={},
            revision_ids={},
            checkpoint_ids=graph.checkpoint_ids,
            checkpoint=graph.data,
        )
    assert not restored.entry_ids


def test_workspace_preserves_recorded_operands_when_the_live_input_changes(graph):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import ArithmeticOperation, RenameOperation
    from erlab._provenance._records import Pin

    data = xr.DataArray([1, 2], dims="x")
    graph.add_source("scan", data)
    key = graph.add_source("reference", data * 2)
    operation = ArithmeticOperation(symbol="-")
    result = graph.derive("out", Recipe.bind(operation, Follow("scan"), other=Pin(key)))
    graph.rename("out", RenameOperation(name="difference"))
    assert list(graph.update_inputs("out")) == [
        ("data", Follow("scan")),
        ("other", Pin(key)),
    ]
    graph.set_recipe(
        "out", Recipe.bind(operation, Follow("scan"), other=Follow("reference"))
    )

    saved = GraphDocument.capture(graph).model_dump(mode="json")
    # A window operand is stored as [slot, role, window] in .itws files.
    assert saved["revisions"][result]["origins"][0] == ["data", "displayed", "scan"]
    restored = ProvenanceGraph()
    GraphDocument.model_validate(saved).restore(
        restored,
        open_entries={"scan": "copy", "out": "out", "reference": "reference"},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    assert tuple(restored.recorded_inputs("out")) == (
        ("data", Follow("copy")),
        ("other", Pin(key)),
    )
    assert tuple(restored.update_inputs("out")) == (
        ("data", Follow("copy")),
        ("other", Follow("reference")),
    )


def test_workspace_document_owns_its_operation_settings(graph):
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._operations import AssignAttrsOperation

    graph.add_source("scan", xr.DataArray([1, 2], dims="x"))
    key = graph.derive(
        "out", Recipe.bind(AssignAttrsOperation(attrs={"kind": "raw"}), Follow("scan"))
    )
    shown = graph.set_display_operation("out", AssignAttrsOperation(attrs={"view": 1}))
    document = GraphDocument.capture(graph)
    restored = ProvenanceGraph()
    document.restore(
        restored,
        open_entries={uid: uid for uid in graph.entry_ids},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=graph.checkpoint_ids,
        checkpoint=graph.data,
    )
    document.calculations[document.revisions[key].calculation].operation.attrs.clear()
    view = document.display_filter("out")
    view.operation.attrs.clear()
    assert view.input_dims == ("x",)
    assert document.display_filter("out").operation.attrs == {}
    for owner in (graph, restored):
        assert owner.revision(key).producer.operation.attrs == {"kind": "raw"}
        assert owner.revision(shown).producer.operation == owner.display_filter("out")
        assert owner.display_filter_for_edit("out", shown).operation.attrs == {
            "view": 1
        }
        assert owner.data(owner.refresh("out")).attrs == {"kind": "raw", "view": 1}


@pytest.mark.parametrize("request_kind", ["edit", "submit"])
def test_batch_rejects_different_versions_of_one_path(
    file_graph, tmp_path, request_kind
):
    from erlab._provenance import FileLoad, FileVersion
    from erlab._provenance._graph import BatchCalculationError

    _, path, initial, _ = file_graph
    target = tmp_path / "target.nc"
    replacement = tmp_path / "replacement.nc"
    xr.DataArray([3, 4]).to_netcdf(target, engine="h5netcdf")
    xr.DataArray([5, 6]).to_netcdf(replacement, engine="h5netcdf")
    reads = []

    def read(source, call):
        if source.path == str(target):
            if len(reads) == 1:
                replacement.replace(target)
            reads.append(source.path)
        version = FileVersion.capture(source.path)
        return xr.load_dataarray(source.path, **call.kwargs), version

    graph = ProvenanceGraph(read_file=read)
    load = FileLoad(graph.file_source(str(path)), initial.call)
    before = {uid: graph.derive(uid, load) for uid in ("a", "b")}
    changes = [
        graph.file_load_change(uid, key, str(target), load.call)
        for uid, key in before.items()
    ]

    def submit():
        if request_kind == "edit":
            graph.change_history(changes)
        else:
            new_load = FileLoad(graph.file_source(str(target)), load.call)
            graph.submit(dict.fromkeys(before, new_load), replace_existing=True)

    error = OSError if request_kind == "edit" else BatchCalculationError
    with pytest.raises(error, match="changed between reads"):
        submit()
    assert {uid: graph.current_revision(uid) for uid in before} == before
    assert graph.checkpoint_ids == set(before.values())
    submit()
    assert len(reads) == 4
    for uid in before:
        xr.testing.assert_identical(
            graph.data(graph.current_revision(uid)), xr.DataArray([5, 6])
        )


def test_reload_rechecks_files_after_choosing_destination(file_graph):
    graph, path, load, _ = file_graph
    initial = graph.derive("scan", load)

    def replace_scan(_updates, targets):
        xr.DataArray([5, 6]).to_netcdf(path, engine="h5netcdf")
        return {targets[0]: "another"}

    with pytest.raises(OSError, match="changed"):
        graph.reload("scan", choose_destination=replace_scan)
    assert graph.entry_ids == ("scan",)
    assert graph.current_revision("scan") == initial
    assert graph.checkpoint_ids == {initial}


def test_worker_cannot_rewrite_the_submitted_settings(graph, monkeypatch):
    from erlab._provenance._operations import IselOperation

    source = xr.DataArray([1.0, 2.0, 3.0], dims="x")
    key = graph.add_source("raw", source)
    graph.register_tool(
        "view", (ToolInput("data", Follow("raw"), key, primary=True),), {}
    )
    original = Calculation.run

    def mutate(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        self.operations[-1].kwargs["x"] = slice(None, 1)
        return result

    monkeypatch.setattr(Calculation, "run", mutate)
    graph.apply_tool("view", IselOperation(kwargs={"x": slice(1, None)}))
    accepted = graph.tool_application("view")
    xr.testing.assert_identical(graph.data(graph.current_revision("view")), source[1:])
    xr.testing.assert_identical(accepted.apply({key: source}), source[1:])


def test_nested_graph_edits_wait_for_all_observers():
    from contextlib import contextmanager

    from erlab._provenance._operations import RenameOperation

    seen = []

    @contextmanager
    def install(_updates):
        def delivered():
            if graph.tool_application("editor") is None:
                return

            def name():
                return graph.data(graph.current_revision("editor")).name

            start = name()
            if start == "a":
                for target in ("b", "c"):
                    graph.apply_tool("editor", RenameOperation(name=target))
            if start == "b":
                graph.apply_tool("editor", RenameOperation(name="d"))
            seen.append((start, name()))

        yield Installation(after_commit=delivered)

    graph = ProvenanceGraph(install=install)
    key = graph.add_source("scan", xr.DataArray([1.0]))
    graph.register_tool(
        "editor", (ToolInput("data", Follow("scan"), key, primary=True),), {}
    )
    graph.apply_tool("editor", RenameOperation(name="a"))
    assert seen == [(s, s) for s in "abcd"]
    assert graph.data(graph.current_revision("editor")).name == "d"


@patch.object(Calculation, "synchronous", False)
def test_worker_return_during_delivery_waits_for_observers():
    from erlab._provenance._operations import RenameOperation

    graph, jobs = _worker_graph()
    key = graph.add_source("scan", xr.DataArray([1.0]))
    graph.register_tool(
        "tool", (ToolInput("data", Follow("scan"), key, primary=True),), {}
    )
    graph.apply_tool("tool", RenameOperation(name="done"))
    with graph.deliver():
        request = _finish_one(graph, jobs)
        assert graph.request_current(request)
        assert graph.current_revision("tool") == key
    assert graph.pending_request("tool") is None
    assert graph.data(graph.current_revision("tool")).name == "done"


def test_queued_edit_keeps_submitted_settings(graph):
    from erlab._provenance._operations import RenameOperation

    key = graph.add_source("scan", xr.DataArray([1.0]))
    graph.register_tool(
        "tool", (ToolInput("data", Follow("scan"), key, primary=True),), {}
    )
    with graph.deliver():
        graph.apply_tool("tool", RenameOperation(name="derived"))
        assert graph.current_revision("tool") == key
    assert graph.data(graph.current_revision("tool")).name == "derived"


def test_auto_callback_and_direct_write_during_delivery():
    pending = []
    graph = ProvenanceGraph(schedule_update=pending.append)
    graph.add_source("scan", xr.DataArray(1))
    previous = graph.derive("child", Recipe.bind(Scale(2), Follow("scan")), auto=True)
    graph.replace("scan", Recipe.bind(Scale(4), Follow("scan")))
    with graph.deliver():
        with pytest.raises(RuntimeError, match="delivery"):
            graph.add_source("unrelated", xr.DataArray(3))
        pending.pop()()
        assert graph.current_revision("child") == previous
    assert "unrelated" not in graph
    assert graph.data(graph.current_revision("child")).item() == 8
    assert not pending


@patch.object(Calculation, "synchronous", False)
def test_manual_edit_uses_displayed_input_even_when_parent_is_cancelled():
    from erlab._provenance._operations import RenameOperation

    graph, jobs = _worker_graph()
    raw = graph.add_source("scan", xr.DataArray([1.0]))
    graph.register_tool(
        "first", (ToolInput("data", Follow("scan"), raw, primary=True),), {}
    )
    graph.apply_tool("first", RenameOperation(name="initial"))
    _finish_one(graph, jobs)
    key = graph.current_revision("first")
    graph.register_tool(
        "second", (ToolInput("data", Follow("first"), key, primary=True),), {}
    )
    graph.apply_tool("first", RenameOperation(name="discarded"))
    graph.apply_tool("second", RenameOperation(name="manual"))
    graph.abort_tool(jobs.pop(0)[0])
    assert len(jobs) == 1
    _finish_one(graph, jobs)
    saved = graph.tool_application("second")
    assert saved.revisions_by_slot() == {"data": key}
    assert graph.data(graph.current_revision("second")).name == "manual"


@pytest.mark.parametrize("override", [None, "before", "after"])
def test_rename_separates_recorded_and_pending_operands(graph, override):
    from erlab._provenance._graph import CapturedCheckpoint
    from erlab._provenance._operations import ArithmeticOperation, RenameOperation

    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    for uid, data in (("A", scan), ("B", scan * 2), ("C", scan * 3)):
        graph.add_source(uid, data)

    def difference(other):
        return Recipe.bind(
            ArithmeticOperation(symbol="-"), Follow("A"), other=Follow(other)
        )

    graph.derive("result", difference("B"))
    graph.set_recipe("result", difference("C"))
    manual = CapturedCheckpoint("result", "manual", scan + 10)
    if override == "before":
        graph.replace_frames([manual], on_commit=lambda: None)
    accepted = graph.current_revision("result")
    graph.rename("result", RenameOperation(name="cut"))
    graph.rename("result", RenameOperation(name=scan.name))
    assert graph.current_revision("result") == accepted
    graph.rename("result", RenameOperation(name="cut"))
    if override == "after":
        graph.replace_frames([manual], on_commit=lambda: None)
    expected = scan + 10 if override else -scan
    xr.testing.assert_identical(
        graph.data(graph.current_revision("result")), expected.rename("cut")
    )
    assert graph.followers("B") == ()
    assert graph.followers("C") == ("result",)
    assert tuple(graph.update_inputs("result")) == (
        ("data", Follow("A")),
        ("other", Follow("C")),
    )
    recorded = tuple(graph.recorded_inputs("result"))
    assert recorded == (
        () if override else (("data", Follow("A")), ("other", Follow("B")))
    )
    xr.testing.assert_identical(
        graph.data(graph.refresh("result")), (-2 * scan).rename("cut")
    )


def test_publication_checks_the_final_bindings_together(graph):
    from dataclasses import replace

    from erlab._provenance._graph import _Publication

    scan = xr.DataArray([1.0, 2.0])
    graph.add_source("scan", scan)
    graph.derive("cut", Recipe.bind(Scale(2), Follow("scan")))
    graph.derive("image", Recipe.bind(Scale(2), Follow("cut")))

    def bind(pairs):
        update = _Publication(graph)
        for uid, parent in pairs:
            entry = graph.entry(uid)
            data = graph.data(entry.revision_id)
            proposed = replace(entry, recipe=Recipe.bind(Scale(2), Follow(parent)))
            update.bind(proposed, data, data)
        update.commit()

    # The first change alone would be cyclic. Both are valid together.
    bind([("cut", "image"), ("image", "scan")])
    assert graph.followers("image") == ("cut",)
    assert graph.followers("scan") == ("image",)
    assert not graph.followers("cut")
    with pytest.raises(ValueError, match="cycle"):
        bind([("scan", "cut"), ("image", "scan")])
    assert graph.followers("image") == ("cut",)
    assert graph.followers("scan") == ("image",)
    assert not graph.live_sources("scan")


def test_rename_rejects_rebinding_before_installation(monkeypatch):
    from contextlib import contextmanager

    from erlab._provenance._operations import RenameOperation

    installs = []

    @contextmanager
    def install(updates):
        installs.append(updates)
        yield Installation()

    graph = ProvenanceGraph(install=install)
    scan = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    graph.add_source("scan", scan)
    graph.add_source("other", scan + 100)
    before = graph.derive("cut", Recipe.bind(Scale(2), Follow("scan")), auto=True)
    installs.clear()
    record = graph._record_unary

    def wrong_parent(parent, key, operation, binding, **kwargs):
        return record(parent, key, operation, Follow("other"), **kwargs)

    monkeypatch.setattr(graph, "_record_unary", wrong_parent)
    with pytest.raises(ValueError, match="rename"):
        graph.rename("cut", RenameOperation(name="new"))
    assert not installs
    assert graph.current_revision("cut") == before
    assert graph.entry("cut").auto
    assert graph.followers("scan") == ("cut",)
    assert not graph.followers("other")


@pytest.mark.parametrize("choice", ["filter", "transpose", "chunks"])
def test_update_checks_new_axes_before_publishing(graph, choice):
    from erlab._provenance._operations import (
        ChunkOperation,
        NormalizeOperation,
        TransposeOperation,
    )

    scan = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "eV"))
    graph.add_source("scan", scan)
    if choice == "chunks":
        operation = ChunkOperation.capture({"x": 2, "eV": 2})
    elif choice == "transpose":
        operation = TransposeOperation(dims=("eV", "x"))
    else:
        operation = Scale(1)
    graph.derive("result", Recipe.bind(operation, Follow("scan")))
    if choice == "filter":
        graph.set_display_operation(
            "result", NormalizeOperation(dims=("eV",), mode="min")
        )
    old = graph.entry("result")
    displayed = graph.data(old.revision_id)
    incoming = scan.rename(eV="ky") + 10
    graph.adopt_checkpoint("scan", "frame", incoming)
    if choice == "chunks":
        data = graph.data(graph.refresh("result"))
        xr.testing.assert_identical(data, incoming)
        assert data.chunksizes == {"x": (2, 1), "ky": (4,)}
    else:
        with pytest.raises((ValueError, KeyError), match="eV"):
            graph.refresh("result")
        assert graph.entry("result") == old
        xr.testing.assert_identical(graph.data(old.revision_id), displayed)
        assert graph.is_stale("result")


def test_document_owns_inputs_before_reading_an_image():
    import json

    from erlab._provenance._document import GraphDocument
    from erlab._provenance._model import full_data
    from erlab._provenance._operations import AssignAttrsOperation

    frame = "frame"
    graph = ProvenanceGraph(snapshot_token=lambda uid, role: frame)
    spec = full_data(AssignAttrsOperation(attrs={"test": 2}))
    graph.declare_inputs(
        "image",
        (graph.selection_input(Follow("source", "source")).with_selection(spec),),
        auto=True,
    )
    graph.declare_inputs(
        "plot",
        (
            DeclaredInput(
                Follow("source"),
                name="left",
                snapshot_token=frame,
                requires_live=True,
            ),
            DeclaredInput(
                Follow("image"),
                name="right",
                snapshot_token=frame,
                requires_live=True,
            ),
        ),
    )
    saved = GraphDocument.capture(graph).model_dump_json()
    plot = json.loads(saved)["declarations"]["plot"]
    assert plot["inputs"][0] == {
        "source": {"entry_id": "source"},
        "name": "left",
        "snapshot_token": frame,
        "requires_live": True,
    }
    doc = GraphDocument.model_validate_json(saved)
    restored = ProvenanceGraph(snapshot_token=lambda uid, role: frame)
    doc.restore(
        restored,
        open_entries={"image": "copy", "source": "parent", "plot": "figure"},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=frozenset(),
        checkpoint=lambda key: pytest.fail(
            "Loading the declarations must not read data"
        ),
    )
    assert restored.live_sources("copy") == ("parent",)
    assert restored.auto_enabled("copy")
    selected = restored.declared_selection("copy")
    assert selected.source == Follow("parent", "source")
    assert selected.selection == spec.operations
    assert selected.snapshot_token == frame
    assert restored.declared_inputs("figure") == (
        DeclaredInput(
            Follow("parent"), name="left", snapshot_token=frame, requires_live=True
        ),
        DeclaredInput(
            Follow("copy"), name="right", snapshot_token=frame, requires_live=True
        ),
    )
