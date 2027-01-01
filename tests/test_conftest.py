import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import textwrap
import types
import weakref

import pyperclip
import pytest


def _load_conftest_module() -> types.ModuleType:
    path = pathlib.Path(__file__).with_name("conftest.py")
    spec = importlib.util.spec_from_file_location("tests_conftest_module", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_CONFTEST = _load_conftest_module()


def test_coverage_matrix_runs_each_case_once():
    groups = _CONFTEST._CI_TEST_GROUPS
    cases = [f"tests/test_example.py::test_example[{i}]" for i in range(50)]
    matrix = groups.coverage_matrix()
    assert {entry["group"] for entry in matrix} == set(groups.COVERAGE_GROUPS)
    for group in groups.COVERAGE_GROUPS:
        selected = [
            nodeid
            for job in matrix
            if job["group"] == group
            for nodeid in cases
            if groups.shard_for(nodeid, job["total"]) == job["part"]
        ]
        assert sorted(selected) == sorted(cases)


def test_qt_clipboard_is_process_local_and_resettable() -> None:
    first = _CONFTEST.QtWidgets.QApplication.clipboard()
    assert isinstance(first, _CONFTEST.InMemoryClipboard)
    assert first is _CONFTEST.QtGui.QGuiApplication.clipboard()
    first.setText("test-only clipboard value")
    changes: list[None] = []
    first.dataChanged.connect(lambda: changes.append(None))

    second = _CONFTEST.reset_test_qt_clipboard()

    assert second is _CONFTEST.QtWidgets.QApplication.clipboard()
    assert second is _CONFTEST.QtGui.QGuiApplication.clipboard()
    assert second is first
    assert second.text() == ""
    second.setText("next test value")
    assert changes == []


def test_pyperclip_is_process_local_and_resettable() -> None:
    pyperclip.copy("test-only clipboard value")
    assert pyperclip.paste() == "test-only clipboard value"

    _CONFTEST.reset_test_text_clipboard()

    assert pyperclip.paste() == ""


def test_extension_catalog_uses_a_test_temporary_directory() -> None:
    catalog_directory = pathlib.Path(os.environ["ERLAB_EXTENSION_CATALOG"])

    assert catalog_directory.parent == pathlib.Path(tempfile.gettempdir())
    assert catalog_directory.name.startswith("erlabpy-test-extension-catalog-")


class _DummyPytestConfig:
    def __init__(self, cov_source: list[str] | None = None) -> None:
        self.option = types.SimpleNamespace(
            cov_source=[] if cov_source is None else cov_source
        )


def test_coverage_is_active_requires_requested_cov_source() -> None:
    assert not _CONFTEST._coverage_is_active(_DummyPytestConfig())
    assert _CONFTEST._coverage_is_active(_DummyPytestConfig(["erlab"]))


def test_conftest_import_defaults_pyside6_to_offscreen() -> None:
    if importlib.util.find_spec("PySide6") is None:
        pytest.skip("PySide6 is not installed")

    path = pathlib.Path(__file__).with_name("conftest.py")
    env = os.environ.copy()
    env.pop("QT_QPA_PLATFORM", None)
    env["DISPLAY"] = ":99.0"
    env["PYTEST_QT_API"] = "pyside6"
    env["QT_API"] = "pyside6"

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, os, pathlib, sys; "
                "path = pathlib.Path(sys.argv[1]); "
                "spec = importlib.util.spec_from_file_location("
                "'platform_conftest', path); "
                "module = importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(module); "
                "print(os.environ['QT_QPA_PLATFORM'])"
            ),
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.stdout.strip().splitlines()[-1] == "offscreen"


def test_is_deleted_qt_wrapper_error_matches_deleted_wrapper_message() -> None:
    assert _CONFTEST._is_deleted_qt_wrapper_error(
        RuntimeError("wrapped C/C++ object of type InfiniteLine has been deleted")
    )
    assert _CONFTEST._is_deleted_qt_wrapper_error(
        RuntimeError("wrapped C/C++ object has been deleted")
    )
    assert _CONFTEST._is_deleted_qt_wrapper_error(
        RuntimeError("Internal C++ object (PySide6.QtWidgets.QWidget) already deleted.")
    )
    assert not _CONFTEST._is_deleted_qt_wrapper_error(RuntimeError("different error"))


def test_loadgroup_keeps_hdf5_cache_tests_on_one_worker(tmp_path) -> None:
    (tmp_path / "conftest.py").write_text(
        textwrap.dedent(
            f"""\
            import sys
            from pathlib import Path

            sys.path.insert(0, {str(_CONFTEST.REPO_ROOT)!r})
            from tests import conftest

            conftest.REPO_ROOT = Path(__file__).parent
            pytest_addoption = conftest.pytest_addoption
            pytest_collection_modifyitems = conftest.pytest_collection_modifyitems
            """
        ),
        encoding="utf-8",
    )
    plugins = tmp_path / "tests" / "io" / "plugins"
    plugins.mkdir(parents=True)
    for name in ("test_erpes", "test_maestro"):
        (plugins / f"{name}.py").write_text(
            textwrap.dedent(
                """\
                from pathlib import Path

                def test_load(worker_id):
                    Path(__file__).with_suffix(".worker").write_text(
                        worker_id, encoding="utf-8"
                    )
                """
            ),
            encoding="utf-8",
        )

    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-n",
            "2",
            "--dist=loadgroup",
            "-m",
            "not gui",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    workers = {
        (plugins / f"{name}.worker").read_text(encoding="utf-8")
        for name in ("test_erpes", "test_maestro")
    }
    assert workers in ({"gw0"}, {"gw1"}), result.stdout


def test_qtbot_teardown_drops_deleted_widget_wrappers(monkeypatch) -> None:
    class Widget:
        pass

    valid_widget = Widget()
    invalid_widget = Widget()
    item = types.SimpleNamespace(
        qt_widgets=[
            (weakref.ref(valid_widget), None),
            (weakref.ref(invalid_widget), None),
        ]
    )
    monkeypatch.setattr(
        _CONFTEST,
        "qt_is_valid",
        lambda widget: widget is valid_widget,
    )

    _CONFTEST._drop_invalid_qtbot_widgets(item)

    assert item.qt_widgets == [(weakref.ref(valid_widget), None)]


def test_qtbot_widgets_survive_event_processing_and_release_after_teardown(
    tmp_path,
) -> None:
    path = pathlib.Path(__file__).with_name("conftest.py")
    (tmp_path / "conftest.py").write_text(
        textwrap.dedent(
            f"""\
            import gc
            import importlib.util
            import json
            import sys
            import weakref

            import pytest
            from pytestqt import plugin as qt_plugin

            sys.path.insert(0, {str(path.parent.parent)!r})
            spec = importlib.util.spec_from_file_location(
                "lifetime_conftest", {str(path)!r}
            )
            actual = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(actual)
            pytest_runtest_call = actual.pytest_runtest_call
            pytest_runtest_teardown = actual.pytest_runtest_teardown
            _drain_deferred_qt_deletes_after_test = (
                actual._drain_deferred_qt_deletes_after_test
            )

            # Force collection at the event-processing boundary instead of relying
            # on the number of allocations needed to start automatic collection.
            gc.disable()
            current = {{}}
            results = []
            outcomes = []
            process_events = qt_plugin._process_events

            def checked_process_events():
                if current:
                    gc.collect()
                    widget = current["widget"]()
                    scene = current["scene"]()
                    assert widget is not None, "widget collected during events"
                    valid = actual.qt_is_valid(widget)
                    assert valid == (not current["destroyed"])
                    if valid:
                        assert scene is not None, "scene collected during events"
                        assert actual.qt_is_valid(scene)
                    current["checks"].append(valid)
                process_events()

            qt_plugin._process_events = checked_process_events

            def register_view(qtbot, *, raise_on_destroy=False):
                widget = actual.QtWidgets.QGraphicsView()
                widget.cycle = widget
                scene = actual.QtWidgets.QGraphicsScene(widget)
                widget.setScene(scene)
                qtbot.addWidget(widget)
                current.update(
                    widget=weakref.ref(widget),
                    scene=weakref.ref(scene),
                    destroyed=False,
                    checks=[],
                )

                def destroyed():
                    current["destroyed"] = True
                    if raise_on_destroy:
                        raise RuntimeError("expected destroyed callback failure")

                widget.destroyed.connect(destroyed)

            def pytest_runtest_logreport(report):
                outcomes.append((report.nodeid, report.when, report.outcome))
                if report.when == "teardown" and current:
                    gc.collect()
                    results.append({{
                        "name": report.nodeid,
                        "checks": current["checks"],
                        "destroyed": current["destroyed"],
                        "collected": (
                            current["widget"]() is None
                            and current["scene"]() is None
                        ),
                    }})
                    current.clear()

            def pytest_terminal_summary(terminalreporter):
                terminalreporter.write_line("LIFETIME_RESULTS=" + json.dumps(results))
                terminalreporter.write_line("LIFETIME_OUTCOMES=" + json.dumps(outcomes))
            """
        ),
        encoding="utf-8",
    )
    (tmp_path / "test_lifetime.py").write_text(
        textwrap.dedent(
            """\
            import gc
            import weakref

            import pytest
            from conftest import actual, register_view

            def test_registered_cycle(qtbot):
                register_view(qtbot)

            def test_explicit_collection_in_body(qtbot):
                widget = actual.QtWidgets.QWidget()
                widget.cycle = widget
                qtbot.addWidget(widget)
                ref = weakref.ref(widget)
                del widget
                gc.collect()
                assert ref() is None

            def test_already_deleted_wrapper(qtbot):
                class Widget(actual.QtWidgets.QWidget):
                    def close(self):
                        assert actual.qt_is_valid(self), "closed an invalid wrapper"
                        return super().close()

                widget = Widget()
                widget.cycle = widget
                qtbot.addWidget(widget)
                widget.deleteLater()
                actual.QtWidgets.QApplication.sendPostedEvents(
                    None, actual.QtCore.QEvent.Type.DeferredDelete.value
                )
                assert not actual.qt_is_valid(widget)

            def test_body_failure(qtbot):
                register_view(qtbot)
                raise RuntimeError("expected test body failure")

            @pytest.fixture
            def failed_setup(qtbot):
                register_view(qtbot)
                raise RuntimeError("expected setup failure")

            def test_setup_failure(failed_setup):
                raise AssertionError("test body must not run")

            def test_destroyed_callback_failure(qtbot):
                register_view(qtbot, raise_on_destroy=True)
            """
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["QT_API"] = _CONFTEST.API_NAME.lower()
    env["PYTEST_QT_API"] = _CONFTEST.API_NAME.lower()
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.TESTS_FAILED, output
    summaries = {
        line.partition("=")[0]: json.loads(line.partition("=")[2])
        for line in result.stdout.splitlines()
        if line.startswith(("LIFETIME_RESULTS=", "LIFETIME_OUTCOMES="))
    }
    results = summaries["LIFETIME_RESULTS"]
    assert len(results) == 4, output
    for lifecycle in results:
        assert lifecycle["destroyed"], lifecycle
        assert lifecycle["collected"], lifecycle
        assert lifecycle["checks"][-1] is False, lifecycle
        assert all(lifecycle["checks"][:-1]), lifecycle
        assert len(lifecycle["checks"]) >= 3, lifecycle
    assert len(results[0]["checks"]) == 4, results[0]
    failures = [
        (nodeid, when)
        for nodeid, when, outcome in summaries["LIFETIME_OUTCOMES"]
        if outcome == "failed"
    ]
    assert failures == [
        ("test_lifetime.py::test_body_failure", "call"),
        ("test_lifetime.py::test_setup_failure", "setup"),
        ("test_lifetime.py::test_destroyed_callback_failure", "teardown"),
    ], output


def test_xdist_worker_error_fails_session(monkeypatch) -> None:
    node = types.SimpleNamespace(gateway=types.SimpleNamespace(id="gw0"))
    session = types.SimpleNamespace(exitstatus=pytest.ExitCode.OK)
    monkeypatch.setattr(_CONFTEST.QtWidgets.QApplication, "instance", lambda: None)
    monkeypatch.setattr(_CONFTEST, "_XDIST_WORKER_ERRORS", [])

    _CONFTEST.pytest_testnodedown(node, "Not properly terminated")
    _CONFTEST.pytest_sessionfinish(session, pytest.ExitCode.OK)

    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED


def test_pyqt_exit_cleanup_is_captured_before_runtime_imports() -> None:
    if _CONFTEST.API_NAME != "PyQt6":
        pytest.skip("PyQt6 is not active")

    assert _CONFTEST.QTCORE_EXIT_CLEANUP is not None


def test_pyqt_wrapper_release_ignores_dead_weak_proxies(monkeypatch) -> None:
    if _CONFTEST.API_NAME != "PyQt6":
        pytest.skip("PyQt6 is not active")

    class Value:
        pass

    value = Value()
    proxy = weakref.proxy(value)
    del value

    monkeypatch.setattr(_CONFTEST.gc, "get_objects", lambda: [proxy])

    _CONFTEST._release_pyqt_owned_wrappers()


@pytest.mark.parametrize(
    ("worker_id", "expected_py_owned", "expected_retained"),
    [(None, False, False), ("gw0", True, True)],
)
def test_pyqt_sessionfinish_releases_wrapper_ownership_only_in_serial_process(
    worker_id: str | None,
    expected_py_owned: bool,
    expected_retained: bool,
) -> None:
    if importlib.util.find_spec("PyQt6") is None:
        pytest.skip("PyQt6 is not installed")

    path = pathlib.Path(__file__).with_name("conftest.py")
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTEST_QT_API"] = "pyqt6"
    env["QT_API"] = "pyqt6"
    env["PYQTGRAPH_QT_LIB"] = "PyQt6"
    if worker_id is None:
        env.pop("PYTEST_XDIST_WORKER", None)
    else:
        env["PYTEST_XDIST_WORKER"] = worker_id

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, pathlib, sys, types; "
                "path = pathlib.Path(sys.argv[1]); "
                "spec = importlib.util.spec_from_file_location("
                "'sessionfinish_conftest', path); "
                "module = importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(module); "
                "from PyQt6 import sip; "
                "from pytestqt import plugin as pytestqt_plugin; "
                "app = module.QtWidgets.QApplication([]); "
                "pytestqt_plugin._qapp_instance = app; "
                "unregistered = []; "
                "original_unregister = module.atexit.unregister; "
                "module.atexit.unregister = lambda func: ("
                "unregistered.append(func), original_unregister(func)"
                ")[1]; "
                "widget = module.QtWidgets.QWidget(); "
                "widget.deleteLater(); "
                "drain = module._drain_deferred_qt_deletes_after_test.__wrapped__(); "
                "next(drain); "
                "next(drain, None); "
                "drained = sip.isdeleted(widget); "
                "widget = module.QtWidgets.QWidget(); "
                "graphics_item = module.QtWidgets.QGraphicsLineItem(); "
                "session = types.SimpleNamespace("
                "exitstatus=module.pytest.ExitCode.OK); "
                "module.pytest_sessionfinish(session, module.pytest.ExitCode.OK); "
                "owned = ("
                "sip.ispyowned(app), "
                "sip.ispyowned(widget), "
                "sip.ispyowned(graphics_item)"
                "); "
                "app_deleted = sip.isdeleted(app); "
                "widget_deleted = sip.isdeleted(widget); "
                "retained = pytestqt_plugin._qapp_instance is app; "
                "cleanup_captured = "
                "module.QTCORE_EXIT_CLEANUP is not None; "
                "cleanup_unregistered = "
                "module.QTCORE_EXIT_CLEANUP in unregistered; "
                "print("
                "owned, app_deleted, widget_deleted, drained, retained, "
                "cleanup_captured, cleanup_unregistered"
                ")"
            ),
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.stdout.strip().splitlines()[-1] == (
        f"({expected_py_owned}, {expected_py_owned}, {expected_py_owned}) "
        f"False False True {expected_retained} True {worker_id is None}"
    )


def test_serial_xdist_group_serializes_manager_context_tests() -> None:
    slicer_group = _CONFTEST.serial_xdist_group(
        "tests/interactive/imagetool/test_slicer.py",
        "tests/interactive/imagetool/test_slicer.py::test_array_rect",
    )
    workspace_group = _CONFTEST.serial_xdist_group(
        "tests/interactive/imagetool/manager/workspace/test_loading.py",
        "tests/interactive/imagetool/manager/workspace/"
        "test_loading.py::test_manager_workspace_load_preserves_added_time",
    )
    explorer_group = _CONFTEST.serial_xdist_group(
        "tests/interactive/test_explorer.py",
        "tests/interactive/test_explorer.py::test_explorer_general",
    )
    watcher_group = _CONFTEST.serial_xdist_group(
        "tests/interactive/imagetool/test_watcher.py",
        "tests/interactive/imagetool/test_watcher.py::test_watcher_real",
    )
    console_group = _CONFTEST.serial_xdist_group(
        "tests/interactive/imagetool/manager/test_console.py",
        "tests/interactive/imagetool/manager/test_console.py::test_console",
    )
    kspace_group = _CONFTEST.serial_xdist_group(
        "tests/interactive/test_kspace.py",
        "tests/interactive/test_kspace.py::test_kspace_conversion_dialog_code_and_result",
    )

    assert slicer_group == "qt-tests-interactive-imagetool-test_slicer"
    assert workspace_group == (
        "qt-tests-interactive-imagetool-manager-workspace-test_loading"
    )
    assert explorer_group == "qt-tests-interactive-test_explorer"
    assert watcher_group == "qt-tests-interactive-imagetool-test_watcher"
    assert console_group == "qt-tests-interactive-imagetool-manager-test_console"
    assert kspace_group == "qt-tests-interactive-test_kspace"
    assert slicer_group != workspace_group
    assert console_group != workspace_group


def test_pyqtgraph_boundingrect_ignores_deleted_infinite_line(qtbot) -> None:
    import pyqtgraph as pg
    from qtpy import QtCore, QtWidgets

    from erlab.interactive.utils import qt_is_valid

    line = pg.InfiniteLine()
    line.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    qtbot.waitUntil(lambda: not qt_is_valid(line), timeout=1000)

    assert line.boundingRect() == QtCore.QRectF()
