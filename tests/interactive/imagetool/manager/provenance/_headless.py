"""Replay actual tool submissions in a fresh interpreter without the GUI."""

import sys
from unittest.mock import patch

import pytest


def block_gui():
    blocked = {"erlab.interactive", "qtpy", "PyQt6", "PySide6", "pyqtgraph"}
    assert not blocked.intersection(sys.modules)

    class NoGUI:
        def find_spec(self, fullname, path, target=None):
            if fullname in blocked:
                raise AssertionError(f"Unexpected host import: {fullname}")

    sys.meta_path.insert(0, NoGUI())


def refresh(document, arrays, reports, editor, views, source):
    from erlab._provenance import ProvenanceGraph
    from erlab._provenance._document import GraphDocument
    from erlab.analysis.image.ml import _denoise

    saved = GraphDocument.model_validate_json(document)
    graph = ProvenanceGraph()
    saved.restore(
        graph,
        open_entries={key: key for key in saved.entries},
        entry_ids={},
        revision_ids={},
        checkpoint_ids=frozenset(arrays),
        checkpoint=arrays.__getitem__,
        reports=reports,
    )
    previous = graph.current_revision(editor)
    if source is not None:
        scan = graph.data(graph.current_revision(source))
        graph.adopt_checkpoint(source, "new", scan * 2)
    if views and not graph.recalculate_on_update(editor):
        for uid in views:
            assert graph.plan_update(uid, command="refresh").blocked == (editor,)
            with pytest.raises(ValueError, match="calculation"):
                graph.refresh(uid)
        assert graph.current_revision(editor) == previous
        assert graph.refresh(editor) is not None
        assert not graph.tool_result_revisions(editor)
        return None

    # Substitute only the optional inference backend, as in the GUI test.
    with (
        patch.object(_denoise, "_load_session", return_value=(None, None)),
        patch.object(_denoise, "_predict", lambda _, image, tta, **kwargs: image * 2),
    ):
        for uid in views or (editor,):
            assert graph.refresh(uid) is not None
            assert not graph.is_stale(uid)
    assert graph.current_revision(editor) != previous
    assert (graph.tool_report(editor) is not None) == (editor in reports)
    if source is not None:
        assert graph.tracked_inputs(editor)[0].revision_id == "new"
    return {
        uid: graph.data(graph.current_revision(uid)).compute()
        for uid in (editor, *views)
    }


def blocking_line(directory, manager_pid):
    """Keep the function's module importable in a worker without the Qt tests."""

    def line(x, slope=1.0, offset=0.0):
        import os
        import threading
        import time
        from pathlib import Path

        import xarray as xr

        # Synchronize across interpreters. Only the first model evaluation in
        # the background job needs to overlap the unrelated calculation.
        root = Path(directory)
        with (root / "evaluations").open("a") as log:
            print(os.getpid(), file=log)
        if (root / "armed").exists() and (
            os.getpid() != manager_pid
            or threading.current_thread() is not threading.main_thread()
        ):
            (root / "armed").unlink()
            with xr.set_options(arithmetic_join="outer"):
                (root / "started").touch()
                deadline = time.monotonic() + 10
                while not (root / "release").exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError
                    time.sleep(0.01)
        return x * slope + offset

    return line


def custom_line(x, slope=1.0, intercept=0.0):
    """Return a line from a model that a worker can import."""
    return slope * x + intercept
