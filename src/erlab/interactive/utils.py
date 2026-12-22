"""Various helper functions and extensions to Qt and pyqtgraph.

This module contains various helper functions and classes that extend the functionality
of pyqtgraph and Qt.
"""

from __future__ import annotations

import ast
import bisect
import collections
import contextlib
import contextvars
import enum
import fnmatch
import functools
import importlib
import inspect
import io
import itertools
import json
import keyword
import logging
import os
import pathlib
import re
import sys
import sysconfig
import threading
import time
import traceback
import types
import typing
import warnings
import weakref
import webbrowser
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt
import pydantic
import pydantic_core
import pyqtgraph as pg
import xarray as xr
from qtpy import PYQT6, PYSIDE6, QtCore, QtGui, QtWidgets, uic

import erlab
from erlab.interactive import (
    _persistence_constants,
    _qt_state,
    _saved_tools,
    _shortcut_sequences,
)
from erlab.interactive._code_trust import (
    approve_document_trust,
    bind_document_trust_manifest,
    commit_local_edit_trust,
    create_manifest,
    document_trust_has_trusted_lineage,
    document_trust_is_trusted,
    execution_capability_allows,
    external_document_trust,
    issue_complete_execution_capability,
    issue_execution_capability,
    issue_local_edit_capability,
    manifest_has_code,
    merge_document_trust,
    new_document_trust,
    verify_document_payload_entries,
)
from erlab.interactive._code_trust._application import (
    load_document_trust,
    save_document_trust,
)
from erlab.interactive._code_trust._payloads import (
    code_payload_entries_from_metadata,
    store_code_payload_entries,
)
from erlab.interactive._code_trust._ui import (
    confirm_code_trust,
    create_code_trust_banner,
)
from erlab.interactive._file_loaders import BUILTIN_FILE_LOADER_SPECS
from erlab.interactive._options.runtime import initialize_plot_defaults
from erlab.interactive._plot_state import ToolPlotStateRegistry
from erlab.interactive._stateful_window import StatefulWindow
from erlab.interactive._widgets import _Separator
from erlab.utils import _netcdf
from erlab.utils._code import (
    _parse_single_arg,
    format_1d_numeric_array_code,
    format_call_kwargs,
    format_kwargs,
)

if typing.TYPE_CHECKING:
    from collections.abc import Collection, Iterator

    import pyperclip
    import qtawesome
    import varname
    from pyqtgraph.GraphicsScene.mouseEvents import MouseDragEvent

    from erlab._code_trust import (
        CodeTrustEntry,
        CodeTrustEntrySource,
        CodeTrustManifest,
    )
    from erlab._provenance._document import _ToolOperand
    from erlab._provenance._graph import (
        EvaluatedPreview,
        ProvenanceGraph,
        ToolOutputChange,
        ToolRequest,
    )
    from erlab._provenance._model import (
        ScriptInput,
        ToolOutputEdit,
        ToolProvenanceOperation,
        ToolProvenanceSpec,
    )
    from erlab._provenance._records import Application, ToolInput
    from erlab._provenance._replay import ReplayStore
    from erlab._provenance._settings import ExecutionSettings
    from erlab.interactive._code_trust._api import _DocumentTrust
    from erlab.interactive._figurecomposer._providers import FigureSourceProvider
else:
    import lazy_loader as _lazy

    pyperclip = _lazy.load("pyperclip")
    qtawesome = _lazy.load("qtawesome")
    varname = _lazy.load("varname")

__all__ = [
    "AnalysisWidgetBase",
    "AnalysisWindow",
    "BetterAxisItem",
    "BetterSpinBox",
    "DictMenuBar",
    "ExclusiveComboGroup",
    "IconActionButton",
    "IconButton",
    "IdentifierValidator",
    "KeyboardEventFilter",
    "MessageDialog",
    "ParameterGroup",
    "PythonCodeEditor",
    "PythonHighlighter",
    "ResizingLineEdit",
    "RotatableLine",
    "SingleLinePlainTextEdit",
    "ToolImageOutputDefinition",
    "ToolScriptProvenanceDefinition",
    "ToolWindow",
    "activate_window",
    "copy_to_clipboard",
    "file_loaders",
    "format_1d_numeric_array_code",
    "format_call_kwargs",
    "format_kwargs",
    "generate_code",
    "load_fit_ui",
    "load_ui",
    "make_crosshairs",
    "parse_data",
    "patch_macos_matplotlib_qt_cursor",
    "qt_is_valid",
    "save_fit_ui",
    "set_widget_cursor",
    "single_shot",
    "wait_dialog",
    "xImageItem",
]

_LOAD_UI_LOCK = threading.RLock()
logger = logging.getLogger(__name__)


_TOOL_WINDOW_RESTORE_DEFER: contextvars.ContextVar[bool | None] = (
    contextvars.ContextVar("_TOOL_WINDOW_RESTORE_DEFER", default=None)
)
_WAIT_DIALOG_DEPTH = 0


def _python_thread_stack_size() -> int:
    """Return Python's explicit or configured worker stack size for Qt.

    Qt does not apply CPython's build-time stack setting, which avoids hard crashes
    during cold Numba compilation on macOS. Zero preserves the OS default when
    Python provides neither an explicit override nor a build-time setting.
    """
    if stack_size := threading.stack_size():
        return stack_size
    configured_size = sysconfig.get_config_var("THREAD_STACK_SIZE")
    if isinstance(configured_size, str):
        return int(configured_size, 0)
    return configured_size or 0


def _tool_window_restore_in_progress() -> bool:
    return _TOOL_WINDOW_RESTORE_DEFER.get() is not None


def _tool_window_argname(
    value: str | None,
    argument: str,
    *,
    func: Callable[..., object],
    fallback: str,
) -> str:
    """Return a deterministic ToolWindow argument name.

    ToolWindow constructors call this directly for optional display/source names
    that historically used :mod:`varname`. Saved workspace restore uses the stable
    fallback without inspecting Python caller frames. Normal live construction still
    infers the caller's argument expression, falling back to the same stable default
    when inference fails.
    """
    if value is not None:
        return value
    if _tool_window_restore_in_progress():
        return fallback
    try:
        return str(varname.argname(argument, func=func, frame=2, vars_only=False))
    except (varname.ImproperUseError, varname.VarnameRetrievingError):
        return fallback


def _manager_perf_timing_enabled() -> bool:
    return os.environ.get("ERLAB_MANAGER_PERF_TIMING") == "1"


def _qt_bytearray_to_base64(value: QtCore.QByteArray) -> str:
    return _qt_state.qt_bytearray_to_base64(value)


def _qt_bytearray_from_base64(value: object) -> QtCore.QByteArray | None:
    return _qt_state.qt_bytearray_from_base64(value)


def _qt_object_is_valid_fallback(arg__1: object) -> bool:
    return arg__1 is not None


def _make_qt_object_is_valid_from_sip(
    sip_module: typing.Any,
) -> Callable[[object], bool]:
    def _qt_object_is_valid(arg__1: object) -> bool:
        return arg__1 is not None and not sip_module.isdeleted(arg__1)

    return _qt_object_is_valid


def _make_qt_object_is_valid_from_shiboken(
    is_valid: Callable[[object], bool],
) -> Callable[[object], bool]:
    def _qt_object_is_valid(arg__1: object) -> bool:
        return arg__1 is not None and is_valid(arg__1)

    return _qt_object_is_valid


_qt_object_is_valid: Callable[[object], bool] = _qt_object_is_valid_fallback


if PYSIDE6:
    try:
        _shiboken_is_valid = typing.cast(
            "Callable[[object], bool]",
            importlib.import_module("shiboken6").isValid,
        )
    except Exception:  # pragma: no cover - varies by Qt binding
        _qt_object_is_valid = _qt_object_is_valid_fallback
    else:
        _qt_object_is_valid = _make_qt_object_is_valid_from_shiboken(_shiboken_is_valid)

elif PYQT6:
    try:
        from PyQt6 import sip as _pyqt6_sip
    except Exception:  # pragma: no cover - fallback for older sip layouts
        try:
            import sip as _legacy_sip  # type: ignore[import-not-found]
        except Exception:  # pragma: no cover - unknown binding layout
            _qt_object_is_valid = _qt_object_is_valid_fallback
        else:
            _qt_object_is_valid = _make_qt_object_is_valid_from_sip(_legacy_sip)

    else:
        _qt_object_is_valid = _make_qt_object_is_valid_from_sip(_pyqt6_sip)


def qt_is_valid(*objects: object) -> bool:
    """Return True only if every object is a valid Qt object.

    For PySide, uses ``shiboken6.isValid`` to check validity.

    For PyQt6, uses ``PyQt6.sip.isdeleted``.

    Parameters
    ----------
    *objects
        Objects to validate. ``None`` values are ignored.
    """
    return all(obj is None or _qt_object_is_valid(obj) for obj in objects)


def _is_deleted_qt_wrapper_error(exc: RuntimeError) -> bool:
    message = str(exc)
    return ("wrapped C/C++ object" in message and "has been deleted" in message) or (
        "Internal C++ object" in message and "already deleted" in message
    )


def activate_window(window: QtWidgets.QWidget | None, *, show: bool = True) -> None:
    """Show a window, restore it if minimized, and request activation.

    On Windows, a previously shown native window briefly becomes topmost when shown.
    This works around windows that do not rise when activated. The original
    window flags, geometry, and maximized or full-screen state are preserved.
    Operating system restrictions can still prevent foreground activation.

    Parameters
    ----------
    window
        Window to activate. Missing or deleted Qt objects are ignored.
    show
        If `False`, only raise and request activation. Do not show a hidden
        window or restore a minimized window.

    """
    if window is None or not qt_is_valid(window):
        return

    if show:
        if window.isMinimized():
            window.setWindowState(
                window.windowState() & ~QtCore.Qt.WindowState.WindowMinimized
            )
        if (
            sys.platform == "win32"
            and window.windowHandle() is not None
            and window.testAttribute(
                QtCore.Qt.WidgetAttribute.WA_WState_ExplicitShowHide
            )
            and not window.windowFlags() & QtCore.Qt.WindowType.WindowStaysOnTopHint
        ):
            window_flags = window.windowFlags()
            window_geometry = window.saveGeometry()
            window.setWindowFlags(
                window_flags | QtCore.Qt.WindowType.WindowStaysOnTopHint
            )
            window.show()
            window.setWindowFlags(window_flags)
            window.restoreGeometry(window_geometry)
        window.show()

    window.raise_()
    window.activateWindow()


_ERLAB_CURSOR_SHAPE_PROPERTY = "_erlab_cursor_shape"
_ERLAB_CURSOR_UNSET = "unset"
_MPL_QT_CURSOR_PATCH_ATTR = "_erlab_original_set_cursor"


def patch_macos_matplotlib_qt_cursor() -> None:
    """Disable Matplotlib Qt cursor updates on macOS.

    Matplotlib's QtAgg backend updates the canvas cursor during navigation and
    draw/expose handling. On macOS this can enter Qt Cocoa's cursor-image
    conversion while another top-level window is being shown, which has caused
    native crashes in the manager. Losing Matplotlib's cursor shape feedback is
    preferable to crashing the process.
    """
    if sys.platform != "darwin":
        return

    try:
        backend_qt = importlib.import_module("matplotlib.backends.backend_qt")
    except Exception:  # pragma: no cover - Matplotlib backend availability varies
        logger.debug("Could not import Matplotlib Qt backend for cursor patch")
        return

    canvas_cls = typing.cast("typing.Any", getattr(backend_qt, "FigureCanvasQT", None))
    if canvas_cls is None or hasattr(canvas_cls, _MPL_QT_CURSOR_PATCH_ATTR):
        return

    original_set_cursor = canvas_cls.set_cursor

    def _set_cursor_noop(self: object, cursor: object) -> None:
        return None

    setattr(canvas_cls, _MPL_QT_CURSOR_PATCH_ATTR, original_set_cursor)
    canvas_cls.set_cursor = _set_cursor_noop


def set_widget_cursor(
    widget: QtWidgets.QWidget | None,
    shape: QtCore.Qt.CursorShape | None,
) -> None:
    """Set or clear a QWidget cursor after validity and idempotence checks."""
    if widget is None or not qt_is_valid(widget):
        return
    shape_key = _ERLAB_CURSOR_UNSET if shape is None else shape.name
    current_key = widget.property(_ERLAB_CURSOR_SHAPE_PROPERTY)
    if current_key == shape_key:
        return
    if sys.platform == "darwin":
        # Qt/Cocoa can crash inside QImage::toCGImage() while applying cursor
        # images. Keep hover cursor changes as a nonessential affordance on
        # macOS instead of risking a process abort.
        widget.setProperty(_ERLAB_CURSOR_SHAPE_PROPERTY, shape_key)
        return
    if shape is None:
        if widget.testAttribute(QtCore.Qt.WidgetAttribute.WA_SetCursor):
            widget.unsetCursor()
        widget.setProperty(_ERLAB_CURSOR_SHAPE_PROPERTY, _ERLAB_CURSOR_UNSET)
        return
    widget.setCursor(shape)
    widget.setProperty(_ERLAB_CURSOR_SHAPE_PROPERTY, shape_key)


def single_shot(
    receiver: QtCore.QObject,
    msec: int,
    callback: Callable[[], None],
    *guards: QtCore.QObject | None,
) -> None:
    """Invoke a delayed callback without crashing if the receiver is deleted.

    This is a safe wrapper around `QtCore.QTimer.singleShot` that checks the receiver
    with the active Qt binding's validity predicate before invoking the callback. It
    avoids segmentation faults that can happen when a queued callback targets a deleted
    QObject.

    In the original Qt implementation, singleShot takes a context object that is used to
    determine whether the callback should be invoked. But for some reason, this argument
    is not exposed in the Python bindings. This function implements similar
    functionality by checking the validity of the receiver and any additional guard
    objects.

    Parameters
    ----------
    receiver
        QObject that owns the callback. The callback is skipped if this object has been
        destroyed.
    msec
        Delay in milliseconds.
    callback
        Zero-argument callable to invoke after the delay.
    *guards
        Additional QObjects that must remain valid. If any guard is deleted, the
        callback is skipped.
    """

    def _call() -> None:
        if not qt_is_valid(receiver, *guards):
            return
        try:
            callback()
        except RuntimeError as exc:  # pragma: no cover
            if _is_deleted_qt_wrapper_error(exc):
                return
            raise

    QtCore.QTimer.singleShot(msec, _call)


_APPLICATION_QUIT_REQUESTED_PROPERTY = "_erlab_application_quit_requested"


def _set_application_quit_requested(requested: bool) -> None:
    app = QtWidgets.QApplication.instance()
    if app is not None:
        app.setProperty(_APPLICATION_QUIT_REQUESTED_PROPERTY, bool(requested))


def _application_quit_requested() -> bool:
    app = QtWidgets.QApplication.instance()
    if app is None:
        return False
    if app.closingDown():
        return True
    return bool(app.property(_APPLICATION_QUIT_REQUESTED_PROPERTY))


class _CloseShortcutEventFilter(QtCore.QObject):
    def __init__(
        self,
        widget: QtWidgets.QWidget,
        callback: Callable[[], None],
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._widget_ref = weakref.ref(widget)
        self._callback_ref: weakref.WeakMethod[Callable[[], None]] | None
        self._callback: Callable[[], None] | None
        try:
            self._callback_ref = weakref.WeakMethod(callback)
        except TypeError:
            self._callback_ref = None
            self._callback = callback
        else:
            self._callback = None

    def _callback_or_none(self) -> Callable[[], None] | None:
        if self._callback_ref is None:
            return self._callback
        return self._callback_ref()

    def eventFilter(
        self,
        watched: QtCore.QObject | None,
        event: QtCore.QEvent | None,
    ) -> bool:
        if (
            event is None
            or event.type() != QtCore.QEvent.Type.KeyPress
            or not isinstance(event, QtGui.QKeyEvent)
        ):
            return False

        widget = self._widget_ref()
        if widget is None or not qt_is_valid(widget):
            return False

        focused = watched if isinstance(watched, QtWidgets.QWidget) else None
        if (
            focused is None
            or not widget.isVisible()
            or (focused is not widget and focused.window() is not widget)
        ):
            return False

        relevant_modifiers = (
            QtCore.Qt.KeyboardModifier.ControlModifier
            | QtCore.Qt.KeyboardModifier.ShiftModifier
            | QtCore.Qt.KeyboardModifier.AltModifier
            | QtCore.Qt.KeyboardModifier.MetaModifier
        )
        modifiers = event.modifiers() & relevant_modifiers
        close_shortcut = event.matches(QtGui.QKeySequence.StandardKey.Close) or (
            event.key() == QtCore.Qt.Key.Key_W
            and modifiers == QtCore.Qt.KeyboardModifier.ControlModifier
        )
        if not close_shortcut:
            return False

        callback = self._callback_or_none()
        if callback is None:
            return False
        callback()
        event.accept()
        return True


def _hide_or_close_with_manager(widget: QtWidgets.QWidget) -> None:
    if erlab.interactive.imagetool.manager._manager_instance is None:
        widget.close()
    else:
        widget.hide()


def _install_close_shortcut(
    widget: QtWidgets.QWidget, callback: Callable[[], None] | None = None
) -> QtWidgets.QShortcut:
    """Install robust Ctrl+W handling on a widget and its child widgets."""
    if callback is None:
        widget_ref = weakref.ref(widget)

        def callback() -> None:
            target = widget_ref()
            if target is not None and qt_is_valid(target):
                _hide_or_close_with_manager(target)

    if isinstance(widget, QtWidgets.QMainWindow):
        widget.menuBar()

    shortcut = QtWidgets.QShortcut(_shortcut_sequences.WINDOW_CLOSE, widget, callback)
    shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)

    application = QtWidgets.QApplication.instance()
    if isinstance(application, QtWidgets.QApplication):
        shortcut_filter = _CloseShortcutEventFilter(widget, callback, application)
        application.installEventFilter(shortcut_filter)

        def _remove_shortcut_filter(*_args: object) -> None:
            if qt_is_valid(application, shortcut_filter):
                application.removeEventFilter(shortcut_filter)
                shortcut_filter.deleteLater()

        widget.destroyed.connect(_remove_shortcut_filter)
        widget._erlab_close_shortcut_refs = (shortcut, shortcut_filter)  # type: ignore[attr-defined]
    else:
        widget._erlab_close_shortcut_refs = (shortcut,)  # type: ignore[attr-defined]
    return shortcut


@contextlib.contextmanager
def _without_connect_slots_by_name() -> Iterator[None]:
    """Disable Qt auto-connect while loading .ui files on PyQt6.

    PyQt6's ``uic.loadUi`` always calls ``QMetaObject.connectSlotsByName``. Under
    coverage tracing this can deadlock while walking Python properties, so we suppress
    auto-connect for the duration of the load.

    This is OK since we don't connect signals in .ui files. All runtime connections
    should be made in Python code after loading.
    """
    if not PYQT6:
        yield
        return

    def _noop_connect_slots_by_name(*_args: object, **_kwargs: object) -> None:
        return None

    with _LOAD_UI_LOCK:
        meta_object: typing.Any = QtCore.QMetaObject
        attr_name = "connectSlotsByName"
        connect_slots_by_name = typing.cast(
            "Callable[..., None]", getattr(meta_object, attr_name)
        )
        setattr(meta_object, attr_name, _noop_connect_slots_by_name)
        try:
            yield
        finally:
            setattr(meta_object, attr_name, connect_slots_by_name)


def load_ui(
    uifile: str | os.PathLike[str],
    baseinstance: QtWidgets.QWidget | None = None,
) -> QtWidgets.QWidget:
    """Load a Qt Designer .ui file with stable behavior under coverage tracing."""
    with _without_connect_slots_by_name():
        return typing.cast("QtWidgets.QWidget", uic.loadUi(uifile, baseinstance))


def parse_data(data: xr.DataArray | np.ndarray) -> xr.DataArray:
    """Prepare array data for an interactive tool.

    Parameters
    ----------
    data
        DataArray or NumPy array. A NumPy array is wrapped in a DataArray with default
        dimension names and no coordinates, name, or attributes.

    Returns
    -------
    xarray.DataArray
        The original DataArray, or a DataArray that wraps the NumPy input. This function
        does not define a copy contract for NumPy data.

    Raises
    ------
    TypeError
        If `data` is an :class:`xarray.Dataset`. Select one variable or use
        :meth:`xarray.Dataset.to_array` before calling this function.
    """
    if isinstance(data, xr.Dataset):
        raise TypeError(
            "input argument data must be a xarray.DataArray or a "
            "numpy.ndarray. Create an xarray.DataArray "
            "first, either with indexing on the Dataset or by "
            "invoking the `to_array()` method."
        ) from None
    if isinstance(data, np.ndarray):
        data = xr.DataArray(data)
    return data  # .astype(float, order="C")


@contextlib.contextmanager
def setup_qapp(execute: bool | None = None) -> Iterator[bool]:
    """Set up a Qt application instance and manage its execution.

    This function initializes a Qt application instance if one does not already exist.
    It sets the application style to "Fusion" and determines whether to execute the
    application based on the environment (interactive or not). The function yields a
    boolean indicating whether the application is executed.

    Generally, a Qt application in a Python script is executed like this:

    .. code-block:: python

        qapp = QtWidgets.QApplication.instance()

        if not qapp:
            qapp = QtWidgets.QApplication(sys.argv)

        win = MyMainWindow()

        win.show()

        qapp.exec()

    In an interactive environment like IPython and jupyter, the event loop is handled by
    IPython, so ``qapp.exec()`` changes to:

    .. code-block:: python

        from IPython.lib.guisupport import start_event_loop_qt4

        start_event_loop_qt4(qapp)

    This function combines the two approaches and determines whether to execute the
    event loop based on the environment. The resulting code is:

    .. code-block:: python

        with setup_qapp():
            win = MyMainWindow() win.show()

    Parameters
    ----------
    execute : bool or None, optional
        If True, the application will be executed. If False, it will not be executed. If
        None, the function will determine the value based on the environment. See notes.
        Default is None.

    Yields
    ------
    bool
        A boolean indicating whether the application should be executed. If ``execute``
        is provided, the value will be the same as the input. Otherwise, the
        automatically determined value will be returned.

    Notes
    -----
    If the environment is interactive (e.g., IPython), the application will not be
    executed, and the event loop will be handled by IPython. If the environment is not
    interactive, the application will be executed unless `execute` is explicitly set to
    False.

    """
    try:
        qapp = QtWidgets.QApplication.instance()
        if not qapp:
            qapp = QtWidgets.QApplication(sys.argv)
            qapp.setStyle("Fusion")

        initialize_plot_defaults()
        is_ipython: bool = False

        if execute is None:
            execute = True
            is_ipython = erlab.utils.misc.is_interactive()
            if is_ipython:
                execute = False
        yield execute
    except Exception:  # noqa: TRY203
        raise
    else:
        if is_ipython:
            from IPython.lib.guisupport import start_event_loop_qt4

            start_event_loop_qt4(qapp)

        elif execute and (qapp is not None):
            qapp.exec()


class _WaitDialog(QtWidgets.QDialog):
    def __init__(self, parent: QtWidgets.QWidget | None, message: str) -> None:
        super().__init__(parent)
        self.setModal(True)
        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        layout = QtWidgets.QVBoxLayout()
        layout.setContentsMargins(24, 20, 24, 20)
        self._label = QtWidgets.QLabel(message)
        layout.addWidget(self._label)
        self.setLayout(layout)
        self.setWindowFlags(
            QtCore.Qt.WindowType.Tool | QtCore.Qt.WindowType.FramelessWindowHint
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)

    def set_message(self, message: str) -> None:
        if not qt_is_valid(self, self._label):
            return
        self._label.setText(message)
        self.adjustSize()

    def _finish(self) -> None:
        if not qt_is_valid(self):
            return
        self.close()
        if qt_is_valid(self):
            self.deleteLater()


class _WaitPanel(QtWidgets.QLabel):
    def __init__(self, parent: QtWidgets.QWidget, message: str) -> None:
        window = typing.cast("QtWidgets.QWidget", parent.window())
        super().__init__(message, window)
        self.setObjectName("_erlab_wait_panel")
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.setMargin(20)
        self.setAutoFillBackground(True)
        self._generation = 0
        self._blocking = False

    def open(self) -> None:
        if not qt_is_valid(self) or self.parentWidget() is None:
            return
        self._generation += 1
        if not self._blocking:
            application = QtWidgets.QApplication.instance()
            if application is not None:
                application.installEventFilter(self)
        self._blocking = True
        self.show_centered()

    def eventFilter(
        self,
        watched: QtCore.QObject | None,
        event: QtCore.QEvent | None,
    ) -> bool:
        if not self._blocking or event is None:
            return False
        try:
            # Qt classifies raw input itself. Drag-and-drop, gesture, and shortcut
            # dispatch use separate QEvent subclasses.
            if not (
                event.isInputEvent()
                or isinstance(
                    event,
                    (
                        QtGui.QDropEvent,
                        QtGui.QDragLeaveEvent,
                        QtGui.QShortcutEvent,
                        QtWidgets.QGestureEvent,
                    ),
                )
            ):
                return False
        except RuntimeError:
            return False
        window = self.parentWidget()
        if window is None or not qt_is_valid(window):
            return False
        # Native input first reaches QWindow. Let Qt translate it, then discard the
        # widget or action event that belongs to this window.
        if isinstance(watched, QtGui.QWindow):
            return False
        current = watched
        with contextlib.suppress(RuntimeError):
            while current is not None:
                if current is window:
                    return True
                current = current.parent()
        return False

    def show_centered(self) -> None:
        if not qt_is_valid(self):
            return
        parent = self.parentWidget()
        if parent is None or not qt_is_valid(parent):
            return
        previous_geometry = self.geometry() if self.isVisible() else QtCore.QRect()
        self.adjustSize()
        self.move(parent.rect().center() - self.rect().center())
        self.show()
        self.raise_()
        dirty_region = self.geometry()
        if previous_geometry.isValid():
            dirty_region = dirty_region.united(previous_geometry)
        parent.repaint(dirty_region)
        self.repaint()

    def set_message(self, message: str) -> None:
        if not qt_is_valid(self):
            return
        self.setText(message)
        if self.isVisible():
            self.show_centered()

    def _finish(self) -> None:
        if not qt_is_valid(self):
            return
        self.hide()
        if not self._blocking:
            return
        generation = self._generation
        single_shot(
            self,
            0,
            lambda: self._drain_and_release(generation),
        )

    def _drain_and_release(self, generation: int) -> None:
        if generation != self._generation or not self._blocking:
            return
        # The synchronous caller has unwound. Drain events that are already available
        # while the filter remains installed. Socket activity is unrelated to input
        # release and can outlive its owning widget during teardown.
        QtWidgets.QApplication.processEvents(
            QtCore.QEventLoop.ProcessEventsFlag.ExcludeSocketNotifiers
        )
        if qt_is_valid(self):
            self._release(generation)

    def _release(self, generation: int) -> None:
        if generation != self._generation or not self._blocking:
            return
        self._blocking = False
        application = QtWidgets.QApplication.instance()
        if application is not None:
            application.removeEventFilter(self)


def _wait_panel(parent: QtWidgets.QWidget, message: str) -> _WaitPanel:
    window = typing.cast("QtWidgets.QWidget", parent.window())
    # Reuse one child widget instead of creating and deleting hidden modal windows.
    existing = window.findChild(
        QtWidgets.QLabel,
        "_erlab_wait_panel",
        QtCore.Qt.FindChildOption.FindDirectChildrenOnly,
    )
    if isinstance(existing, _WaitPanel) and qt_is_valid(existing):
        existing.set_message(message)
        return existing
    return _WaitPanel(parent, message)


class _SuppressedWaitDialog:
    def set_message(self, message: str) -> None:
        del message


@contextlib.contextmanager
def wait_dialog(
    parent: QtWidgets.QWidget, message: str
) -> Iterator[_WaitDialog | _WaitPanel | _SuppressedWaitDialog]:
    """Show a wait dialog while executing a block of code.

    This context manager creates a simple dialog with a message while the block of code
    is being executed. The dialog is closed when the block is done.

    Parameters
    ----------
    parent
        Parent widget.
    message
        Message to display in the dialog.

    Example
    -------
    >>> with wait_dialog(self, "Processing data..."):
    >>>    some_long_running_code()

    """
    global _WAIT_DIALOG_DEPTH
    if _WAIT_DIALOG_DEPTH > 0:
        yield _SuppressedWaitDialog()
        return

    if sys.platform == "darwin":
        indicator = _WaitDialog(parent, message)
    else:
        indicator = _wait_panel(parent, message)

    _WAIT_DIALOG_DEPTH += 1
    try:
        indicator.open()
        yield indicator
    finally:
        try:
            if qt_is_valid(indicator):
                indicator._finish()
        finally:
            _WAIT_DIALOG_DEPTH -= 1


def _format_traceback(exc_text: str) -> str:
    """Format a traceback string with syntax highlighting if possible.

    The traceback will be formatted into an HTML string with syntax highlighting using
    `pygments`.
    """
    import pygments
    import pygments.formatters
    import pygments.lexers.python

    formatter = pygments.formatters.HtmlFormatter(
        style="github-dark" if erlab.interactive.colors.is_dark_mode() else "default",
        noclasses=True,
    )
    return pygments.highlight(
        exc_text, pygments.lexers.python.PythonTracebackLexer(), formatter
    )


class MessageDialog(QtWidgets.QDialog):
    """A QDialog that mimics some syntax and look of a QMessageBox.

    The difference is that this supports rich detailed text, whereas QMessageBox only
    supports plain text for detailed text. Mainly used for showing tracebacks.

    As such, the ``critical()`` static method is implemented, which mimics the API
    of :meth:`QtWidgets.QMessageBox.critical`.
    """

    def __init__(
        self,
        parent=None,
        title: str = "",
        text: str = "",
        informative_text: str = "",
        detailed_text: str = "",
        buttons: QtWidgets.QDialogButtonBox.StandardButton | None = None,
        default_button: QtWidgets.QDialogButtonBox.StandardButton | None = None,
        icon_pixmap: QtWidgets.QStyle.StandardPixmap | None = None,
    ) -> None:
        super().__init__(parent)

        if buttons is None:
            buttons = QtWidgets.QDialogButtonBox.StandardButton.Ok

        if default_button is None:
            default_button = QtWidgets.QDialogButtonBox.StandardButton.NoButton

        if icon_pixmap is None:
            icon_pixmap = QtWidgets.QStyle.StandardPixmap.SP_MessageBoxCritical

        self.setWindowTitle(title)
        self.setModal(True)

        style = self.style()
        if style is not None:  # pragma: no branch
            icon_size = (
                style.pixelMetric(QtWidgets.QStyle.PixelMetric.PM_MessageBoxIconSize)
                or 48
            )
            icon = style.standardIcon(icon_pixmap)
            pm = icon.pixmap(icon_size, icon_size)

        icon_label = QtWidgets.QLabel()
        icon_label.setPixmap(pm)
        icon_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignHCenter
        )

        self._text_label = QtWidgets.QLabel()
        self._text_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        font = self._text_label.font()
        font.setBold(True)
        self._text_label.setFont(font)
        self._text_label.setWordWrap(True)

        self._info_label = QtWidgets.QLabel()
        self._info_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._info_label.setWordWrap(True)

        # Buttons
        self._button_box = QtWidgets.QDialogButtonBox(self)
        self._button_box.setStandardButtons(buttons)
        self._button_box.accepted.connect(self.accept)
        self._button_box.rejected.connect(self.reject)

        # Default button (if any)
        if default_button != QtWidgets.QDialogButtonBox.StandardButton.NoButton:
            default_btn = self._button_box.button(default_button)
            if default_btn:
                default_btn.setDefault(True)
                default_btn.setAutoDefault(True)

        # "Show Details…" toggle button
        self._details_toggle = QtWidgets.QToolButton()
        self._details_toggle.setObjectName("messageDialogDetailsToggle")
        self._details_toggle.setCheckable(True)
        self._details_toggle.setChecked(False)
        self._details_toggle.setArrowType(QtCore.Qt.ArrowType.RightArrow)
        self._details_toggle.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self._details_toggle.setAutoRaise(True)
        self._details_toggle.setText("Show Details…")
        self._details_toggle.toggled.connect(self._toggle_details)

        # Details (HTML)
        self._details = QtWidgets.QPlainTextEdit()
        self._details.setReadOnly(True)

        _hline = _Separator()

        self._details_container = QtWidgets.QWidget()

        v_details = QtWidgets.QVBoxLayout(self._details_container)
        v_details.setContentsMargins(0, 0, 0, 0)
        v_details.addWidget(_hline)
        v_details.addWidget(self._details)

        # Layouts
        text_layout = QtWidgets.QVBoxLayout()
        text_layout.addWidget(self._text_label)
        text_layout.addWidget(self._info_label)

        top_row = QtWidgets.QHBoxLayout()
        top_row.addWidget(icon_label, 0)
        top_row.addLayout(text_layout, 1)

        main = QtWidgets.QVBoxLayout(self)
        main.addLayout(top_row)
        main.addWidget(self._button_box)
        main.addWidget(self._details_toggle)
        main.addWidget(self._details_container)

        # Reasonable minimum sizes
        self._info_label.setMinimumWidth(360)
        self._details.setMinimumHeight(160)

        self.setText(text)
        self.setInformativeText(informative_text)
        self.setDetailedText(detailed_text)

    @QtCore.Slot(bool)
    def _toggle_details(self, checked: bool) -> None:
        self._details_container.setVisible(checked)
        self._details_toggle.setArrowType(
            QtCore.Qt.ArrowType.DownArrow if checked else QtCore.Qt.ArrowType.RightArrow
        )
        self._details_toggle.setText("Hide Details" if checked else "Show Details…")
        self.adjustSize()

    def _update_details_visible(self) -> None:
        details_visible = bool(self._detailed_text)
        self.setSizeGripEnabled(details_visible)
        self._details_toggle.setVisible(details_visible)
        self._details.setVisible(details_visible)
        self._details_container.setVisible(details_visible)
        self._details_container.hide()  # Start collapsed

    def setDetailedText(self, text: str) -> None:
        self._detailed_text = text
        self._details.clear()
        self._details.appendHtml(text)
        self._update_details_visible()

    def detailedText(self) -> str:
        return self._detailed_text

    def setInformativeText(self, text: str) -> None:
        self._info_label.setText(text)

    def informativeText(self) -> str:
        return self._info_label.text()

    def setText(self, text: str) -> None:
        self._text_label.setText(text)

    def text(self) -> str:
        return self._text_label.text()

    @staticmethod
    def critical(
        parent: QtWidgets.QWidget | None,
        title: str,
        text: str,
        informative_text: str = "",
        detailed_text: str | None = None,
        buttons: QtWidgets.QDialogButtonBox.StandardButton | None = None,
    ) -> int:
        """Show a critical message dialog.

        Works like :meth:`QtWidgets.QMessageBox.critical` when showing an error message,
        but automatically adds the traceback to the informative text if called from
        within an exception handler (i.e., :func:`sys.exception` does not return
        `None`).

        Parameters
        ----------
        parent
            Parent widget.
        title
            Title of the dialog.
        text
            Main text of the dialog.
        informative_text
            Additional informative text.
        detailed_text
            Detailed text to show when expanding the details. If `None`, the current
            exception traceback will be used. If no exception is being handled, the
            detailed text will be empty. If you want to provide custom detailed text,
            pass a string.
        buttons
            Buttons to show. If `None`, only an "OK" button is shown.

        Returns
        -------
        int
            Result of the dialog (e.g., `QDialog.Accepted` or `QDialog.Rejected`).

        """
        dialog = MessageDialog(
            parent=parent,
            title=title,
            text=text,
            informative_text=informative_text,
            buttons=buttons,
            icon_pixmap=QtWidgets.QStyle.StandardPixmap.SP_MessageBoxCritical,
        )
        if detailed_text is None:  # pragma: no branch
            e = sys.exception()
            if e is None:
                detailed_text = ""
            else:
                detailed_text = _format_traceback(traceback.format_exc())
        dialog.setDetailedText(detailed_text)
        dialog.adjustSize()
        return dialog.exec()


def _show_reload_unavailable_dialog(
    parent: QtWidgets.QWidget | None,
    reason: str,
) -> int:
    """Show a non-error dialog explaining why Reload Data cannot run."""
    dialog = MessageDialog(
        parent=parent,
        title="Reload Data",
        text="This data cannot be reloaded yet.",
        informative_text=reason,
        icon_pixmap=QtWidgets.QStyle.StandardPixmap.SP_MessageBoxInformation,
    )
    dialog.adjustSize()
    return dialog.exec()


def array_rect(data):
    data_coords = tuple(data[dim].values for dim in data.dims)
    data_incs = tuple(
        (coord[1] - coord[0]) if coord.size > 1 else 1.0 for coord in data_coords
    )
    data_lims = tuple((coord[0], coord[-1]) for coord in data_coords)
    y, x = data_lims[0][0] - data_incs[0], data_lims[1][0] - data_incs[1]
    h, w = data_lims[0][-1] - y, data_lims[1][-1] - x
    y += 0.5 * data_incs[0]
    x += 0.5 * data_incs[1]
    return QtCore.QRectF(x, y, w, h)


def copy_to_clipboard(content: str | list[str]) -> str:
    """Copy content to the clipboard.

    Parameters
    ----------
    content
        The content to be copied. If a list of strings is passed, the strings are joined
        by newlines.

    Returns
    -------
    str
        The copied content.
    """
    if isinstance(content, list):
        content = "\n".join(content)
    pyperclip.copy(str(content))
    return content


_TOOL_INPUT_CODE_TRUST_DOMAIN = "erlab.tool-inputs"
_TOOL_INPUT_CODE_TRUST_POLICY_VERSION = 1


def _normalize_tool_source_state(
    value: typing.Any,
) -> typing.Literal["fresh", "stale", "unavailable"]:
    if isinstance(value, bytes):
        try:
            value = value.decode()
        except UnicodeDecodeError:
            return "fresh"
    if isinstance(value, str) and value in {"fresh", "stale", "unavailable"}:
        return typing.cast("typing.Literal['fresh', 'stale', 'unavailable']", value)
    return "fresh"


def _model_dump_json(
    model: pydantic.BaseModel, *, exclude: set[str] | None = None
) -> str:
    """Serialize persisted models without replacing non-finite values with null."""
    config = typing.cast(
        "pydantic_core.CoreConfig",
        {**model.model_config, "ser_json_inf_nan": "constants"},
    )
    # JSON-mode Any fields use the serializer's config, including nested metadata.
    serializer = pydantic_core.SchemaSerializer(
        model.__pydantic_core_schema__, config=config
    )
    return json.dumps(serializer.to_python(model, mode="json", exclude=exclude))


class _ConflictingToolState(ValueError):
    """The saved window duplicates state owned by a graph calculation."""


class _MissingSavedToolDataReferenceError(ValueError):
    """Raised when a saved tool-data reference cannot be resolved."""


def _tool_data_placeholder() -> xr.DataArray:
    return xr.DataArray(
        np.empty((0,), dtype=np.uint8),
        dims=(_persistence_constants.SAVED_TOOL_DATA_REFERENCE_DIM,),
    )


def _tool_data_to_blob(data: xr.DataArray, variable_name: str) -> xr.DataArray:
    from erlab.interactive.imagetool import _serialization

    data_name = (
        _persistence_constants.NONE_TOOL_DATA_NAME
        if data.name is None
        else str(data.name)
    )
    ds = data.to_dataset(
        name=_persistence_constants.SAVED_TOOL_DATA_NAME, promote_attrs=False
    )
    ds.attrs[_persistence_constants.TOOL_DATA_BLOB_NAME_ATTR] = data_name
    encoded = _netcdf.encode_private_coords(
        ds, _persistence_constants.SAVED_TOOL_DATA_NAME
    )
    encoded = _serialization.prepare_tool_dataset(encoded, strip_backend_encoding=True)
    blob = encoded.to_netcdf(
        path=None,
        engine="h5netcdf",
        invalid_netcdf=True,
    )
    return xr.DataArray(
        np.frombuffer(blob, dtype=np.uint8).copy(),
        dims=(_serialization.tool_data_blob_dim(variable_name),),
        attrs={_persistence_constants.TOOL_DATA_BLOB_NAME_ATTR: data_name},
    )


def _tool_data_from_blob(blob: xr.DataArray) -> xr.DataArray:
    from erlab.interactive.imagetool import _serialization

    ds = xr.load_dataset(
        memoryview(np.asarray(blob.values, dtype=np.uint8).tobytes()),
        engine="h5netcdf",
    )
    ds = _serialization.restore_tool_dataset_attrs(ds)
    restored = _netcdf.restore_private_coords(
        ds, _persistence_constants.SAVED_TOOL_DATA_NAME
    )
    data_name = restored.attrs.get(
        _persistence_constants.TOOL_DATA_BLOB_NAME_ATTR,
        _persistence_constants.NONE_TOOL_DATA_NAME,
    )
    if data_name == _persistence_constants.NONE_TOOL_DATA_NAME:
        data_name = None
    return restored[_persistence_constants.SAVED_TOOL_DATA_NAME].rename(data_name)


class _ToolWindowMeta(type(QtWidgets.QMainWindow)):  # type: ignore[misc]
    """Keep ToolWindow subclass checks stable across module reloads."""

    def __instancecheck__(cls, instance: object) -> bool:
        return super().__instancecheck__(instance) or cls.__subclasscheck__(
            type(instance)
        )

    def __subclasscheck__(cls, subclass: type) -> bool:
        if super().__subclasscheck__(subclass):
            return True

        target = (cls.__module__, cls.__qualname__)
        return any(
            (base.__module__, base.__qualname__) == target
            for base in getattr(subclass, "__mro__", ())
        )


class _ToolSourceUpdateDialog(MessageDialog):
    def __init__(
        self,
        parent: QtWidgets.QWidget | None,
        *,
        state: typing.Literal["fresh", "stale", "unavailable", "missing_result"],
        auto_update: bool,
    ) -> None:
        if state == "stale":
            text = "Update this item from its source?"
            informative_text = (
                "The ImageTool or tool that created this item has changed. Update "
                "now to use the latest compatible data."
            )
            icon_pixmap = QtWidgets.QStyle.StandardPixmap.SP_MessageBoxInformation
        elif state == "missing_result":
            text = "The parent tool has no result to use."
            informative_text = (
                "Run the calculation in the parent tool before updating this "
                "ImageTool. You can still use the displayed data."
            )
            icon_pixmap = QtWidgets.QStyle.StandardPixmap.SP_MessageBoxInformation
        elif state == "unavailable":
            text = "This item cannot be updated from its source."
            informative_text = (
                "The saved selection or operation cannot be repeated on the current "
                "data. Reopen this item after the data becomes compatible again."
            )
            icon_pixmap = QtWidgets.QStyle.StandardPixmap.SP_MessageBoxWarning
        else:
            text = "Automatic updates are configured for this item."
            informative_text = (
                "This item is up to date. Configure whether it should update "
                "automatically when the window that created it changes."
            )
            icon_pixmap = QtWidgets.QStyle.StandardPixmap.SP_MessageBoxInformation

        super().__init__(
            parent=parent,
            title="Automatic Updates",
            text=text,
            informative_text=informative_text,
            buttons=QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            icon_pixmap=icon_pixmap,
        )
        self.update_requested = False

        self.auto_update_check = QtWidgets.QCheckBox("Update automatically", self)
        self.auto_update_check.setChecked(auto_update)
        layout = self.layout()
        if isinstance(layout, QtWidgets.QVBoxLayout):  # pragma: no branch
            layout.insertWidget(1, self.auto_update_check)

        self.button_box = self._button_box
        self.save_button = typing.cast(
            "QtWidgets.QPushButton",
            self.button_box.addButton(
                "Save", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
            ),
        )
        self.update_button = typing.cast(
            "QtWidgets.QPushButton",
            self.button_box.addButton(
                "Update Now", QtWidgets.QDialogButtonBox.ButtonRole.ActionRole
            ),
        )
        self.cancel_button = typing.cast(
            "QtWidgets.QPushButton",
            self.button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel),
        )
        self.update_button.setEnabled(state == "stale")
        self.update_button.setVisible(state == "stale")
        default_button = self.update_button if state == "stale" else self.save_button
        default_button.setDefault(True)
        default_button.setAutoDefault(True)
        self.save_button.clicked.connect(self._save)
        self.update_button.clicked.connect(self._update_now)

    @QtCore.Slot()
    def _save(self) -> None:
        self.update_requested = False
        self.accept()

    @QtCore.Slot()
    def _update_now(self) -> None:
        self.update_requested = True
        self.accept()


# @functools.cache
def _filter_to_patterns(name_filter: str) -> list[str]:
    """Extract a list of patterns from a name filter."""
    split = name_filter.split("(", 1)
    return (split[0] if len(split) == 1 else split[1].rstrip(")")).split(" ")


def file_loaders(
    file_name: str | os.PathLike | Iterable[str | os.PathLike] | None = None,
    *,
    include_disabled: bool = False,
) -> dict[str, tuple[Callable, dict]]:
    """Generate a dictionary of namefilters and loader functions for file dialogs.

    Parameters
    ----------
    file_name
        Name of the file to load. If provided, only the loaders that match the file name
        are returned. If an iterable of file names is provided, the loaders that match
        all file names are returned.
    include_disabled
        Include disabled loader plugins when validating file dialog filter conflicts.

    Returns
    -------
    dict
        Dictionary of file loaders. The keys are name filters(argument to
        :meth:`QtWidgets.QFileDialog.setNameFilter`), and the values are tuples of the
        loader function and additional keyword arguments.

    Notes
    -----
    .. versionchanged:: 3.30.0

       Loader plugins disabled in the interactive settings are omitted.

    When a loader and its subclasses provide the same name filter through inheritance,
    the base loader owns the filter. Subclasses should provide a filter with a different
    name to avoid conflicts. Duplicate filters from separate loader hierarchies raise a
    ValueError.
    """
    valid_loaders: dict[str, tuple[Callable, dict]] = {}
    for spec in BUILTIN_FILE_LOADER_SPECS:
        if not spec.file_dialog:
            continue
        valid_loaders[spec.name_filter] = (
            spec.load_func,
            dict(spec.default_kwargs),
        )
        if spec.id == "builtin:xarray-hdf5":
            valid_loaders["xarray HDF5 Files Chunked (*.h5)"] = (
                xr.open_dataarray,
                {"engine": "h5netcdf", "chunks": "auto"},
            )
    if importlib.util.find_spec("zarr"):  # pragma: no branch
        valid_loaders["Zarr Store (*.zarr)"] = (
            xr.open_dataarray,
            {"engine": "zarr", "chunks": "auto"},
        )

    candidates: dict[
        str,
        list[tuple[str, object, tuple[Callable, dict]]],
    ] = collections.defaultdict(list)
    for loader_name in erlab.io.loaders:
        loader = erlab.io.loaders[loader_name]
        for name_filter, method in loader.file_dialog_methods.items():
            candidates[name_filter].append((loader_name, loader, method))

    additional_loaders: dict[str, tuple[Callable, dict]] = {}
    disabled_loaders = (
        set()
        if include_disabled
        else set(erlab.interactive.options.model.io.disabled_loaders)
    )
    for name_filter, filter_candidates in candidates.items():
        # Keep inherited filters owned by their base loader, even when it is hidden.
        if any(
            loader_name in disabled_loaders
            and all(
                isinstance(other_loader, type(loader))
                for _, other_loader, _ in filter_candidates
            )
            for loader_name, loader, _ in filter_candidates
        ):
            continue
        filter_candidates = [
            candidate
            for candidate in filter_candidates
            if candidate[0] not in disabled_loaders
        ]
        if not filter_candidates:
            continue
        most_general = [
            candidate
            for candidate in filter_candidates
            if all(
                isinstance(other_loader, type(candidate[1]))
                for _, other_loader, _ in filter_candidates
            )
        ]
        if not most_general:
            loader_names = ", ".join(
                sorted(loader_name for loader_name, _, _ in filter_candidates)
            )
            raise ValueError(
                f"Conflicting file dialog filter {name_filter!r} implemented by "
                f"loader plugins: {loader_names}"
            )
        additional_loaders[name_filter] = most_general[0][2]

    valid_loaders = valid_loaders | dict(sorted(additional_loaders.items()))

    if not file_name:
        return valid_loaders

    if isinstance(file_name, (str, os.PathLike)):
        file_paths = [pathlib.Path(file_name)]
    else:
        file_paths = [pathlib.Path(f) for f in file_name]

    valid_keys: list[str] = []
    for name_filter in valid_loaders:
        patterns = _filter_to_patterns(name_filter)
        if all(
            any(fnmatch.fnmatch(path.name, pattern) for pattern in patterns)
            for path in file_paths
        ):
            valid_keys.append(name_filter)

    return {k: valid_loaders[k] for k in valid_keys}


def generate_code(
    func: Callable,
    args: Collection[typing.Any],
    kwargs: dict[str, typing.Any],
    module: str | None = None,
    name: str | None = None,
    assign: str | tuple[str, ...] | None = None,
    prefix: str | None = None,
    remove_defaults: bool = True,
    line_length: int = 88,
    copy: bool = False,
) -> str:
    r"""Generate Python code for a function call.

    The result can be copied to your clipboard in a form that can be pasted into an
    interactive Python session or Jupyter notebook cell.

    Parameters
    ----------
    func
        Function to generate code for.
    args
        Positional arguments passed onto the function. Non-string arguments are
        converted to strings. If given a string, quotes are added. If surrounded by
        vertical bars (``|``), the string is not quoted.
    kwargs
        Keyword arguments passed onto the function.
    module
        Prefix to add to the function name. For example, ``"scipy.ndimage"``.
    name
        Name of the function. If `None`, `func.__name__` is used.
    assign
        If provided, the return value will be assigned to this variable. For multiple
        assignment, pass a tuple.
    prefix
        Prefix to add to the generated string.
    remove_defaults
        If `True`, keyword arguments that have values identical to the defaults are
        removed.
    line_length
        Maximum length of the line. If the line is longer than this, it will be split
        into multiple lines.
    copy
        If `True`, the result is copied to the clipboard.

    Examples
    --------
    >>> import numpy as np
    >>> from erlab.interactive.utils import generate_code
    >>> generate_code(
    >>>     np.linalg.norm,
    >>>     args=["|np.array([1, 2, 3])|"],
    >>>     kwargs=dict(ord=2, keepdims=False),
    >>>     module="np.linalg",
    >>>     assign="value",
    >>> )
    'value = np.linalg.norm(np.array([1, 2, 3]), ord=2)'

    """
    if remove_defaults:
        kwargs = _remove_default_kwargs(func, dict(kwargs))

    args, kwargs = _handle_xarray_dict_or_kwargs(func, args, kwargs)

    module = "" if module is None else f"{module.strip(' .')}."

    if name is None:
        name = func.__name__
    if assign is not None:
        if isinstance(assign, tuple):
            assign = ", ".join(assign)
        module = f"{assign} = {module}"
    if prefix is not None:
        module = f"{prefix}{module}"

    code_str = _gen_single_function_code(
        f"{module}{name}", args, kwargs, line_length=line_length
    )

    if copy:
        return copy_to_clipboard(code_str)
    return code_str


def _handle_xarray_dict_or_kwargs(
    func: Callable, args: Collection[typing.Any], kwargs: dict[str, typing.Any]
):
    """Handle compatibility with xarray methods that accept either kwargs or a dict.

    Many xarray methods accept either keyword arguments or a dictionary as the first
    positional argument.

    Where no positional arguments are given for such functions and the keyword argument
    dictionary contains at least one key that contains spaces, a conversion of kwargs to
    the first positional argument is attempted.
    """
    if len(args) != 0 or all(erlab.utils.misc._is_valid_identifier(k) for k in kwargs):
        return args, kwargs

    params = inspect.signature(func).parameters

    param_order = list(params.keys())
    if not param_order:
        return args, kwargs
    if param_order[0] == "self":
        param_order = param_order[1:]
    if not param_order:
        return args, kwargs

    # Name of first positional argument
    arg_name = param_order[0]
    kwarg_name = param_order[0] + "_kwargs"

    if func.__name__ == "coarsen" and arg_name == "dim" and kwarg_name not in params:
        # DataArray.coarsen is a special case where the positional arg is 'dim' but the
        # kwargs name is 'window_kwargs'
        kwarg_name = "window_kwargs"

    if (
        (kwarg_name not in params)
        or (params[kwarg_name].kind != inspect.Parameter.VAR_KEYWORD)
        or (params[arg_name].default is not None)
        or (params[arg_name].kind != inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ):
        return args, kwargs

    pos_arg = {}
    for k in list(kwargs.keys()):
        if k not in param_order:
            pos_arg[k] = f"|{_parse_single_arg(kwargs.pop(k))}|"
            # pos_arg[k] = _parse_single_arg(kwargs.pop(k))

    return [pos_arg], kwargs


def _remove_default_kwargs(
    func: Callable, kwargs: dict[str, typing.Any]
) -> dict[str, typing.Any]:
    """Clean up keyword arguments for a function.

    Given a function and a dictionary of keyword arguments, remove any keys that already
    have the default value in the function signature.

    Parameters
    ----------
    func
        Function to clean up keyword arguments for.
    kwargs
        Dictionary of keyword arguments.

    Returns
    -------
    dict
        Cleaned up dictionary of keyword arguments.
    """
    params = inspect.signature(func).parameters

    for k, v in dict(kwargs).items():
        if k not in params:
            continue
        if params[k].default is not inspect.Parameter.empty and v == params[k].default:
            kwargs.pop(k)
    return kwargs


def _gen_single_function_code(
    funcname: str,
    args: Collection[typing.Any],
    kwargs: Mapping[str, typing.Any],
    *,
    line_length: int = 88,
) -> str:
    """Generate the string for a Python function call.

    The first argument is the name of the function, and subsequent arguments are passed
    as positional arguments. Keyword arguments are also supported. For strings in
    arguments and keyword arguments, surrounding the string with vertical bars (``|``)
    will prevent the string from being quoted.

    Parameters
    ----------
    funcname
        Name of the function.
    args
        Mandatory arguments passed onto the function.
    kwargs
        Keyword arguments passed onto the function.
    line_length
        Maximum length of the line. If the line is longer than this, it will be split
        into multiple lines.

    Returns
    -------
    code : str
        generated code.

    """
    if len(args) == 0 and len(kwargs) == 0:
        # If no arguments are passed, return the function name
        return f"{funcname}()"

    TAB = "    "

    # Start with function call and open parenthesis
    code = f"{funcname}(\n"

    for v in args:
        # Add positional argument to code string
        code += f"{TAB}{_parse_single_arg(v)},\n"

    invalid_kwargs: dict[str, typing.Any] = {}
    for k, v in kwargs.items():
        if erlab.utils.misc._is_valid_identifier(k):
            code += f"{TAB}{k}={_parse_single_arg(v)},\n"
        else:
            invalid_kwargs[k] = v

    if invalid_kwargs:
        code += f"{TAB}**{_parse_single_arg(invalid_kwargs)},\n"

    # Add closing parenthesis
    code += ")"

    if len(code.replace("\n", "")) <= line_length:
        # If code fits in one line, remove newlines
        code = " ".join([s.strip() for s in code.split("\n")])
        # Remove trailing comma and space
        code = code.replace(", )", ")").replace("( ", "(")

    return code


def save_fit_ui(
    fit_result: xr.Dataset, *, parent: QtWidgets.QWidget | None = None
) -> None:
    """Save a fit result to a file using a file dialog.

    When called, a file dialog is opened to select the file name and format. The fit
    result dataset is saved to the selected file in the chosen format using
    :func:`xarray_lmfit.save_fit`.

    Parameters
    ----------
    fit_result
        The fit result to save.
    parent
        Parent widget for the file dialog.

    """
    dialog = QtWidgets.QFileDialog(parent)
    dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
    dialog.setFileMode(QtWidgets.QFileDialog.FileMode.AnyFile)
    dialog.setNameFilters(["HDF5 Files (*.h5)", "All files (*)"])
    dialog.setDefaultSuffix("h5")

    recent_dir: str = erlab.interactive.imagetool.manager._get_recent_directory()
    if recent_dir:
        dialog.setDirectory(recent_dir)

    if dialog.exec():
        file_name: str = dialog.selectedFiles()[0]
        import xarray_lmfit

        xarray_lmfit.save_fit(
            fit_result, file_name, engine="h5netcdf", invalid_netcdf=True
        )


def _review_external_code(
    parent: QtWidgets.QWidget,
    manifest: CodeTrustManifest,
    *,
    document_name: str,
    object_name: str,
    window_title: str,
) -> object | None:
    """Review one external candidate without changing the open document."""
    candidate_trust = approve_document_trust(
        external_document_trust(manifest), manifest
    )
    _trust, capability = issue_execution_capability(candidate_trust, manifest.entries)
    if not confirm_code_trust(
        parent,
        manifest,
        document_name=document_name,
        object_name=object_name,
        window_title=window_title,
    ):
        return None
    return capability


def _load_fit_file(parent: QtWidgets.QWidget, path: pathlib.Path) -> xr.Dataset | None:
    from erlab._provenance._fit_code_trust import lmfit_result_code_entry
    from erlab.analysis.fit import _serialization as fit_serialization

    # Read once so replacing the file during review cannot change what runs.
    payload = path.read_bytes()
    try:
        saved = xr.open_dataset(io.BytesIO(payload), engine="h5netcdf")
    except (OSError, ValueError):
        # Convert older NetCDF files before inspecting any serialized result.
        with xr.open_dataset(io.BytesIO(payload)) as legacy:
            payload = fit_serialization.dataset_to_blob(legacy).tobytes()
        saved = xr.open_dataset(io.BytesIO(payload), engine="h5netcdf")
    with saved:
        if not any(str(name).endswith("modelfit_results") for name in saved.data_vars):
            return saved.load()

    entry = lmfit_result_code_entry(
        payload, feature="erlab.provenance.lmfit-result", location="fit-result"
    )
    if entry is not None:
        capability = _review_external_code(
            parent,
            create_manifest("erlab.fit-result-file", 1, (entry,)),
            document_name="lmfit result file",
            object_name="fit_result_file_code_trust_review_dialog",
            window_title="Review lmfit Result File",
        )
        if not execution_capability_allows(capability, (entry,)):
            return None
    return fit_serialization.deserialize_dataset(np.frombuffer(payload, dtype=np.uint8))


def load_fit_ui(*, parent: QtWidgets.QWidget | None = None) -> xr.Dataset | None:
    """Load a fit result from a file.

    Select a file saved with :func:`xarray_lmfit.save_fit`. If the fit
    contains Python code, the dialog asks for approval before loading it.
    Approve the file only if you trust its source.

    Parameters
    ----------
    parent
        Parent widget for the file dialog.

    Returns
    -------
    result : xr.Dataset or None
        The loaded fit result. Returns None if you cancel either dialog or if the
        file cannot be loaded.

    """
    dialog = QtWidgets.QFileDialog(parent)
    dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptOpen)
    dialog.setFileMode(QtWidgets.QFileDialog.FileMode.ExistingFile)
    dialog.setNameFilters(["HDF5 Files (*.h5)", "All files (*)"])
    dialog.setDefaultSuffix("h5")

    if dialog.exec():
        file_name: str = dialog.selectedFiles()[0]

        try:
            return _load_fit_file(dialog, pathlib.Path(file_name))
        except Exception:
            erlab.interactive.utils.MessageDialog.critical(
                None,
                "Error",
                f"Could not load fit result from file '{file_name}'.",
            )

    return None


def make_help_actions(parent: QtCore.QObject) -> tuple[QtGui.QAction, ...]:
    """Create shared help actions for ImageTool and ImageTool Manager."""
    release_notes_action = QtWidgets.QAction("Release Notes", parent)
    release_notes_action.triggered.connect(
        lambda _: webbrowser.open("https://github.com/kmnhan/erlabpy/releases")
    )

    open_docs_action = QtWidgets.QAction("Documentation", parent)
    open_docs_action.triggered.connect(
        lambda _: webbrowser.open(
            "https://erlabpy.readthedocs.io/en/stable/reference/gui/imagetool.html"
        )
    )
    report_issue_action = QtWidgets.QAction("Report an Issue", parent)
    report_issue_action.triggered.connect(
        lambda _: webbrowser.open("https://github.com/kmnhan/erlabpy/issues")
    )

    return release_notes_action, open_docs_action, report_issue_action


class KeyboardEventFilter(QtCore.QObject):
    """Event filter that intercepts select all and copy shortcuts.

    For some operating systems, shortcuts are often intercepted by actions in the menu
    bar. This filter ensures that the shortcuts work as expected when the target widget
    has focus.

    This filter can be used when the target widget does receive the shortcut event with
    type `QtCore.QEvent.Type.ShortcutOverride`, but does not respond to it. If the
    target widget never receives the event, a different approach using the current focus
    widget is needed.
    """

    def eventFilter(
        self, obj: QtCore.QObject | None = None, event: QtCore.QEvent | None = None
    ) -> bool:
        if (
            event is not None
            and event.type() == QtCore.QEvent.Type.ShortcutOverride
            and isinstance(obj, QtWidgets.QWidget)
            and obj.hasFocus()
        ):
            event = typing.cast("QtGui.QKeyEvent", event)
            if event.matches(QtGui.QKeySequence.StandardKey.SelectAll) or event.matches(
                QtGui.QKeySequence.StandardKey.Copy
            ):
                event.accept()
                return True
        return super().eventFilter(obj, event)


class BetterSpinBox(QtWidgets.QAbstractSpinBox):
    """An improved spinbox.

    Signals
    ----------
    valueChanged
        Emitted when the value is changed.
    textChanged
        Emitted when the text is changed.

    Parameters
    ----------
    integer
        If `True`, the spinbox will only display integer values.
    compact
        Whether to reduce the height of the spinbox.
    discrete
        If `True` the spinbox will only step to pre-determined discrete values.

        If `False`, the spinbox will just add or subtract the predetermined
        increment when increasing or decreasing the step.
    decimals
        The precision of the spinbox. See the `significant` argument for the
        meaning. When `integer` is `True`, this argument is ignored.
    significant
        If `True`, `decimals` will specify the total number of significant digits,
        before or after the decimal point, ignoring leading zeros.

        If `False`, `decimals` will specify the total number of digits after the
        decimal point, including leading zeros.

        When `integer` or `scientific` is `True`, this argument is ignored.
    scientific
        Whether to print in scientific notation.
    exact_float
        If `True`, floating-point text entered by the user is kept as the accepted
        display text and parsed directly with :class:`float` instead of being
        reformatted to ``decimals`` on commit. Programmatic value changes use the
        shortest round-tripping float representation.
    value
        Initial value of the spinbox.
    prefix, suffix
        Text displayed before and after the value.

        .. versionadded:: 3.28.0
           The ``suffix`` parameter.

    """

    valueChanged = QtCore.Signal(object)  #: :meta private:
    textChanged = QtCore.Signal(object)  #: :meta private:
    editingStarted = QtCore.Signal()  #: :meta private:

    def __init__(
        self,
        *args,
        integer: bool = False,
        compact: bool = True,
        discrete: bool = False,
        decimals: int = 3,
        significant: bool = False,
        scientific: bool = False,
        exact_float: bool = False,
        value: float = 0.0,
        prefix: str = "",
        suffix: str = "",
        trim: typing.Literal["k", ".", "0", "-"] = "k",
        **kwargs,
    ) -> None:
        self._only_int = integer
        self._is_compact = compact
        self._is_discrete = discrete
        self._is_scientific = scientific
        self._exact_float = exact_float
        self._decimal_significant = significant
        self._decimals = decimals

        self._value = value
        self._lastvalue: float | None = None
        self._exact_text: str | None = None
        self._min = -np.inf
        self._max = np.inf
        self._step = 1 if self._only_int else 0.01
        self._prefix = prefix
        self._suffix = suffix
        self._trim = trim

        kwargs.setdefault("correctionMode", self.CorrectionMode.CorrectToPreviousValue)
        kwargs.setdefault("keyboardTracking", False)

        # PyQt6 compatibility: set options with keyword arguments
        set_dict = {}
        for k in ["singleStep", "minimum", "maximum"]:
            set_dict[k] = kwargs.pop(k, None)
        super().__init__(*args, **kwargs)
        for k, v in set_dict.items():
            if v is not None:
                getattr(self, f"set{k[0].capitalize()}{k[1:]}")(v)

        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.MinimumExpanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.editingFinished.connect(self.editingFinishedEvent)
        self._updateHeight()
        self._updateWidth()

        if self.isReadOnly():
            line_edit = self.lineEdit()
            if line_edit is not None:
                line_edit.setReadOnly(True)
            self.setButtonSymbols(self.ButtonSymbols.NoButtons)
        self.setValue(self.value())

    @QtCore.Slot(str)
    def setPrefix(self, prefix: str) -> None:
        self._prefix = prefix
        self._updateWidth()
        self.setValue(self.value())

    def prefix(self) -> str:
        return self._prefix

    @QtCore.Slot(str)
    def setSuffix(self, suffix: str) -> None:
        self._suffix = suffix
        self._updateWidth()
        self.setValue(self.value())

    def suffix(self) -> str:
        return self._suffix

    @QtCore.Slot(int)
    def setDecimals(self, decimals: int) -> None:
        self._decimals = decimals
        self._updateWidth()
        self.setValue(self.value())

    def decimals(self) -> int:
        return self._decimals

    def setRange(self, mn, mx) -> None:
        self.setMinimum(min(mn, mx))
        self.setMaximum(max(mn, mx))

    @QtCore.Slot(str, result=int)
    def widthFromText(self, text: str) -> int:
        return QtGui.QFontMetrics(self.font()).boundingRect(text).width()

    def widthFromValue(self, value) -> int:
        return self.widthFromText(self.textFromValue(value))

    def setMaximum(self, mx) -> None:
        if self._only_int and np.isfinite(mx):
            mx = round(mx)
        elif np.isnan(mx):
            mx = np.inf
        self._max = mx
        self._updateWidth()

    def setMinimum(self, mn) -> None:
        if self._only_int and np.isfinite(mn):
            mn = round(mn)
        elif np.isnan(mn):
            mn = -np.inf
        self._min = mn
        self._updateWidth()

    def setSingleStep(self, step) -> None:
        if self._only_int:
            step = round(step)
        self._step = abs(step)

    def singleStep(self):
        return self._step

    def maximum(self):
        return self._max

    def minimum(self):
        return self._min

    def value(self):
        if self._only_int and np.isfinite(self._value):
            return int(self._value)
        return self._value

    def text(self) -> str:
        if self._exact_float and self._exact_text is not None:
            return self._exact_text
        return self.textFromValue(self.value())

    def textFromValue(self, value) -> str:
        if (not self._only_int) or (not np.isfinite(value)):
            if self._is_scientific:
                if self._exact_float and not self._only_int:
                    text = np.format_float_scientific(
                        value,
                        unique=True,
                        trim=self._trim,
                        exp_digits=1,
                    )
                else:
                    text = np.format_float_scientific(
                        value,
                        precision=self.decimals(),
                        unique=False,
                        trim=self._trim,
                        exp_digits=1,
                    )
            elif self._exact_float and not self._only_int:
                text = np.format_float_positional(
                    value,
                    unique=True,
                    trim=self._trim,
                )
            else:
                text = np.format_float_positional(
                    value,
                    precision=self.decimals(),
                    unique=False,
                    fractional=not self._decimal_significant,
                    trim=self._trim,
                )
        else:
            text = str(int(value))
        return self.prefix() + text + self.suffix()

    def valueFromText(self, text: str):
        text = text.removeprefix(self.prefix()).removesuffix(self.suffix())
        if text == "":
            return np.nan
        if self._only_int:
            return int(text)
        return float(text)

    def stepBy(self, steps) -> None:
        self.editingStarted.emit()
        inc = self.singleStep()
        if (
            all(np.isfinite([self.maximum(), self.minimum(), self.value()]))
            and self._is_discrete
        ):
            self.setValue(
                self.minimum()
                + inc
                * max(
                    min(
                        round((self.value() + steps * inc - self.minimum()) / inc),
                        int((self.maximum() - self.minimum()) / inc),
                    ),
                    0,
                )
            )
        elif steps > 0:
            self.setValue(min(inc * steps + self.value(), self.maximum()))
        else:
            self.setValue(max(inc * steps + self.value(), self.minimum()))

    def stepEnabled(self):
        if self.isReadOnly():
            return self.StepEnabledFlag.StepNone
        if self.wrapping():
            return (
                self.StepEnabledFlag.StepDownEnabled
                | self.StepEnabledFlag.StepUpEnabled
            )
        if self.value() < self.maximum():
            if self.value() > self.minimum():
                return (
                    self.StepEnabledFlag.StepDownEnabled
                    | self.StepEnabledFlag.StepUpEnabled
                )
            return self.StepEnabledFlag.StepUpEnabled
        if self.value() > self.minimum():
            return self.StepEnabledFlag.StepDownEnabled
        return self.StepEnabledFlag.StepNone

    def setValue(self, val) -> None:
        val = np.nan if np.isnan(val) else max(self.minimum(), min(val, self.maximum()))

        if self._only_int and np.isfinite(val):
            val = round(val)

        self._lastvalue, self._value = self._value, val
        self._exact_text = None

        self.valueChanged.emit(self.value())
        line = self.lineEdit()
        if line is not None:
            line.setText(self.text())
        self.textChanged.emit(self.text())

    def fixup(self, _):
        # Called when the spinbox loses focus with an invalid or intermediate string
        if self._exact_float:
            return self.textFromValue(self.value())
        return self.textFromValue(self._lastvalue)

    def validate(self, strn, pos):
        if strn == "-":
            ret = QtGui.QValidator.State.Intermediate
        else:
            ret = QtGui.QValidator.State.Intermediate
            try:
                val = self.valueFromText(strn)
                if val <= self.maximum() and val >= self.minimum():
                    ret = QtGui.QValidator.State.Acceptable
            except ValueError:
                # sys.excepthook(*sys.exc_info())
                ret = QtGui.QValidator.State.Invalid

        # note: if text is invalid, we don't change the textValid flag since the text
        # will be forced to its previous state anyway
        return (ret, strn, pos)

    def interpretText(self) -> None:
        super().interpretText()
        if self.hasAcceptableInput():
            self.editingFinishedEvent()
        else:
            self.setValue(self.value())

    def editingFinishedEvent(self) -> None:
        line = self.lineEdit()
        if line is not None:
            text = line.text()
            if text == self.text():
                return
            try:
                value = self.valueFromText(text)
            except ValueError:
                if self._exact_float:
                    self.setValue(self.value())
                    return
                raise
            if (
                self._exact_float
                and not self._only_int
                and value >= self.minimum()
                and value <= self.maximum()
            ):
                self._lastvalue, self._value = self._value, value
                text = (
                    self.prefix()
                    + text.removeprefix(self.prefix()).removesuffix(self.suffix())
                    + self.suffix()
                )
                self._exact_text = text
                self.valueChanged.emit(self.value())
                line.setText(text)
                self.textChanged.emit(self.text())
            else:
                self.setValue(value)

    def keyPressEvent(self, evt) -> None:
        line = self.lineEdit()
        if line is not None:
            if evt == QtGui.QKeySequence.StandardKey.Copy:
                if (not evt.isAutoRepeat()) and line.hasSelectedText():
                    copy_to_clipboard(line.selectedText())
            else:
                super().keyPressEvent(evt)
        else:
            super().keyPressEvent(evt)

    def focusInEvent(self, evt) -> None:
        self.editingStarted.emit()
        super().focusInEvent(evt)

    def _updateHeight(self) -> None:
        if self._is_compact:
            self.setFixedHeight(QtGui.QFontMetrics(self.font()).height() + 3)

    def _get_offset(self):
        spin = QtWidgets.QDoubleSpinBox(self)
        spin.setRange(0, 0)
        w = (
            spin.minimumSizeHint().width()
            - QtGui.QFontMetrics(spin.font())
            .boundingRect(spin.textFromValue(0.0))
            .width()
        )
        spin.setDisabled(True)
        spin.setVisible(False)
        spin.setParent(None)
        spin.deleteLater()
        return w

    def _updateWidth(self) -> None:
        self.setMinimumWidth(
            max(
                self.widthFromValue(self.maximum()), self.widthFromValue(self.minimum())
            )
            + self._get_offset()
        )


class BetterAxisItem(pg.AxisItem):
    """Axis item with ERLab label formatting and Qt lifetime guards."""

    def paint(self, painter, option, widget=None):
        if not qt_is_valid(self):
            return None
        try:
            return super().paint(painter, option, widget)
        except RuntimeError as exc:
            if _is_deleted_qt_wrapper_error(exc):
                return None
            raise

    def updateAutoSIPrefix(self) -> None:
        has_explicit_ranges = getattr(
            self, "_erlab_has_explicit_si_prefix_ranges", False
        )
        if self.scale >= 0.0 and (self.labelUnits != "" or has_explicit_ranges):
            super().updateAutoSIPrefix()
            return

        if self.label.isVisible():
            range_ = 10 ** np.array(self.range) if self.logMode else self.range
            scaling_value = max(
                abs(range_[0] * self.scale), abs(range_[1] * self.scale)
            )
            if has_explicit_ranges:
                scaling_enabled = any(
                    low <= scaling_value <= high
                    for low, high in self.getSIPrefixEnableRanges()
                )
            elif self.labelUnits == "":
                # Keep ERLab's unitless scaling thresholds independently of the
                # prefix selected for unitPower.
                scaling_enabled = scaling_value < 1e-3 or scaling_value >= 1e6
            else:
                scaling_enabled = True
            if scaling_enabled:
                scale, prefix = pg.siScale(scaling_value, power=self.unitPower)
            else:
                scale, prefix = 1.0, ""
            self.autoSIPrefixScale = scale
            self.labelUnitPrefix = prefix
        else:
            self.autoSIPrefixScale = 1.0

        self._updateLabel()

    def tickStrings(self, values, scale, spacing):
        if scale < 0.0 and not self.logMode:
            # Pyqtgraph rejects negative scales when it calculates the number of
            # decimal places. Format the equivalent signed values with its current
            # positive-scale implementation.
            values = [-value for value in values]
            scale = -scale
        strings = super().tickStrings(values, scale, spacing)
        if self.logMode:
            return strings
        return [string.replace("-", "−") for string in strings]

    def setSIPrefixEnableRanges(self, ranges=None) -> None:
        super().setSIPrefixEnableRanges(ranges)
        self._erlab_has_explicit_si_prefix_ranges = ranges is not None

    def labelString(self) -> str:
        if self.labelUnits == "":
            if not self.autoSIPrefix or self.autoSIPrefixScale == 1.0:
                units = ""
            else:
                # units = re.sub(
                #     r"1E\+?(\-?)0?(\d?\d)",
                #     r"10<sup>\1\2</sup>",
                #     f"(×{1.0 / self.autoSIPrefixScale:.3G})",
                # )#.replace("-", "−")
                search = re.search(
                    r"1E\+?(\-?)0?(\d?\d)", f"{1.0 / self.autoSIPrefixScale:.3G}"
                )
                if search is not None:
                    units = "".join(search.groups())

                    for k, v in zip(
                        ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "-"),
                        ("⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹", "⁻"),
                        strict=True,
                    ):
                        units = units.replace(k, v)
                    units = f"10{units}"
                else:
                    units = f"{1.0 / self.autoSIPrefixScale:.3G}"
                units = f"(×{units})"

        else:
            units = f"({self.labelUnitPrefix}{self.labelUnits})"

        s = units if self.labelText == "" else f"{self.labelText} {units}"

        style = ";".join([f"{k}: {v}" for k, v in self.labelStyle.items()])

        return f"<span style='{style}'>{s}</span>"

    def setLabel(self, text=None, units=None, unitPrefix=None, **kwargs) -> None:
        keep_empty_label_visible = text == units == ""
        super().setLabel(
            text=text,
            units=units,
            unitPrefix=unitPrefix,
            **kwargs,
        )
        if keep_empty_label_visible:
            self.showLabel(True)


class FittingParameterWidget(QtWidgets.QWidget):
    sigParamChanged = QtCore.Signal()

    def __init__(
        self,
        name: str,
        spin_kw: dict | None = None,
        checkable: bool = True,
        fixed: bool = False,
        label: str | None = None,
        show_label: bool = True,
    ) -> None:
        super().__init__()
        if spin_kw is None:
            spin_kw = {}
        layout = QtWidgets.QHBoxLayout(self)
        self.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)

        self.param_name = name
        self._prefix = ""
        if label is None:
            label = self.param_name
        self.label = QtWidgets.QLabel(label)
        spin_kw.setdefault("keyboardTracking", False)
        # spin_min_width = spin_kw.pop("minimumWidth", 80)
        self.spin_value = BetterSpinBox(**spin_kw)
        self.spin_lb = BetterSpinBox(
            value=-np.inf,
            minimumWidth=60,
            toolTip="Lower Bound",
            keyboardTracking=False,
        )
        self.spin_ub = BetterSpinBox(
            value=np.inf, minimumWidth=60, toolTip="Upper Bound", keyboardTracking=False
        )
        self.spin_lb.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Minimum, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self.spin_ub.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Minimum, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self.check = QtWidgets.QCheckBox()
        self.check.setToolTip("Fix parameter")

        if show_label:
            layout.addWidget(self.label)
        layout.addWidget(self.spin_value)
        layout.addWidget(self.spin_lb)
        layout.addWidget(self.spin_ub)
        layout.addWidget(self.check)

        for spin in (self.spin_value, self.spin_lb, self.spin_ub):
            spin.valueChanged.connect(lambda: self.sigParamChanged.emit())
        self.spin_lb.valueChanged.connect(self._refresh_bounds)
        self.spin_ub.valueChanged.connect(self._refresh_bounds)
        self.check.stateChanged.connect(self.setFixed)

        self.setCheckable(checkable)
        self.setFixed(fixed)

    def _refresh_bounds(self) -> None:
        self.spin_value.setRange(self.spin_lb.value(), self.spin_ub.value())

    def setValue(self, value) -> None:
        self.spin_value.setValue(value)

    def checkable(self):
        return self._checkable

    def setCheckable(self, value: bool) -> None:
        self._checkable = value
        self.check.setVisible(value)

    def fixed(self):
        if self.checkable():
            return self.check.isChecked()
        return False

    def setFixed(self, value: bool | QtCore.Qt.CheckState) -> None:
        if isinstance(value, QtCore.Qt.CheckState):
            if value == QtCore.Qt.CheckState.Unchecked:
                value = False
            elif value == QtCore.Qt.CheckState.Checked:
                value = True
        else:
            self.check.setChecked(value)
        if value:
            self.spin_lb.setDisabled(True)
            self.spin_ub.setDisabled(True)
        else:
            self.spin_lb.setEnabled(True)
            self.spin_ub.setEnabled(True)

    def value(self):
        return self.spin_value.value()

    def prefix(self):
        return self._prefix

    def set_prefix(self, prefix) -> None:
        self._prefix = prefix

    def minimum(self):
        return self.spin_lb.value()

    def maximum(self):
        return self.spin_ub.value()

    @property
    def param_dict(self):
        param_info = {"value": self.value()}
        if self.checkable():
            param_info["vary"] = not self.fixed()
        if np.isfinite(self.minimum()):
            param_info["min"] = float(self.minimum())
        if np.isfinite(self.maximum()):
            param_info["max"] = float(self.maximum())
        return {self.prefix() + self.param_name: param_info}


@contextlib.contextmanager
def _suppress_all_nan_image_warnings():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            r"All-NaN (slice|axis) encountered",
            RuntimeWarning,
        )
        yield


class xImageItem(erlab.interactive.colors.BetterImageItem):
    """:class:`pyqtgraph.ImageItem` with additional functionality.

    This class provides :class:`xarray.DataArray` support and auto limits based on
    histogram analysis.

    Parameters
    ----------
    image
        Image data.
    **kwargs
        Additional arguments to :class:`pyqtgraph.ImageItem`.

    Signals
    -------
    sigToleranceChanged()

    """

    sigToleranceChanged = QtCore.Signal(float, float)  #: :meta private:

    def __init__(self, image: npt.NDArray | None = None, **kwargs) -> None:
        super().__init__(image, **kwargs)
        self.cut_tolerance = [30, 30]
        self.data_array: xr.DataArray | None = None

    def quickMinMax(self, *args, **kwargs):
        with _suppress_all_nan_image_warnings():
            return super().quickMinMax(*args, **kwargs)

    def getHistogram(self, *args, **kwargs):
        with _suppress_all_nan_image_warnings():
            return super().getHistogram(*args, **kwargs)

    def set_cut_tolerance(self, cut_tolerance) -> None:
        try:
            values = list(cut_tolerance)
        except TypeError:
            self.cut_tolerance = [cut_tolerance] * 2
        else:
            if len(values) == 1:
                values = values * 2
            elif len(values) < 2:
                raise ValueError("cut_tolerance must have at least one value.")
            self.cut_tolerance = values[:2]
        self.setImage(levels=self.data_cut_levels())

    def data_cut_levels(self, data=None):
        """Return appropriate levels estimated from the data."""
        if data is None:
            data = self.image
            if data is None:
                return (np.nan, np.nan)
        data = np.nan_to_num(data)
        q3, q1, pu, pl = np.percentile(
            data, [75, 25, 100 - self.cut_tolerance[0], self.cut_tolerance[1]]
        )
        ql, qu = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        self.sigToleranceChanged.emit(
            100 * (data > qu).mean(), 100 * (data < ql).mean()
        )
        mn, mx = max(min(pl, ql), data.min()), min(max(pu, qu), data.max())
        return (mn, mx)

    def setImage(self, image=None, autoLevels=None, cut_to_data=False, **kargs) -> None:
        if cut_to_data:
            kargs["levels"] = self.data_cut_levels(data=image)
        with _suppress_all_nan_image_warnings():
            super().setImage(image=image, autoLevels=autoLevels, **kargs)

        if image is not None and self.data_array is not None:
            self.data_array = None

    def setDataArray(
        self, data: xr.DataArray, update_labels: bool = True, **kargs
    ) -> None:
        rect = array_rect(data)
        if self.axisOrder == "row-major":
            img = np.ascontiguousarray(data.values)
        else:
            img = np.asfortranarray(data.values.T)

        if update_labels:
            pi = self.getPlotItem()
            if pi is not None:
                pi.setLabel("left", data.dims[0])
                pi.setLabel("bottom", data.dims[1])

        self.setImage(img, rect=rect, **kargs)
        self.data_array = data

    def getMenu(self):
        if self.menu is None:
            if not self.removable:
                self.menu = QtWidgets.QMenu()
            else:
                super().getMenu()
            if self.menu is not None:
                itoolAct = QtGui.QAction("Open in ImageTool", self.menu)
                itoolAct.triggered.connect(self.open_itool)
                self.menu.addAction(itoolAct)
                self.menu.itoolAct = itoolAct
        return self.menu

    def getPlotItem(self) -> pg.PlotItem | None:
        p: typing.Self | None = self
        while True:
            try:
                if p is not None:
                    p = p.parentItem()
            except RuntimeError:
                return None
            if p is None:
                return None
            if isinstance(p, pg.PlotItem):
                return p

    def _owner_tool_window(self) -> ToolWindow | None:
        scene = self.scene()
        if scene is None:
            return None
        for view in scene.views():
            owner_window = view.window()
            if isinstance(owner_window, ToolWindow):
                return owner_window
        return None

    def _imagetool_data(self) -> xr.DataArray | None:
        if self.data_array is None:
            if self.image is None:
                return None
            return xr.DataArray(np.asarray(self.image)).T
        return self.data_array.T

    @QtCore.Slot()
    def open_itool(self) -> None:
        da = self._imagetool_data()
        if da is None:
            return

        owner_tool = self._owner_tool_window()
        if owner_tool is not None:
            provenance_spec = owner_tool.detached_output_imagetool_provenance(
                da,
                source=self,
            )
            tool: (
                erlab.interactive.imagetool.ImageTool
                | list[erlab.interactive.imagetool.ImageTool]
                | None
            ) = owner_tool._launch_detached_output_imagetool(
                da,
                provenance_spec=provenance_spec,
            )
            if tool is not None:
                self._itool = tool
            return

        tool = erlab.interactive.itool(da, execute=False)
        if isinstance(tool, QtWidgets.QWidget):
            # Not in manager, must keep reference
            tool.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
            self._itool = tool
            self._itool.show()


class ParameterGroup(QtWidgets.QGroupBox):
    """Easy creation of groupboxes with multiple varying parameters.

    Can be used in many different interactive tools for dynamic data analysis.

    Parameters
    ----------
    ncols
        Number of columns in the layout.
    groupbox_kw
        Keyword arguments passed onto :class:`PySide6.QtWidgets.QGroupBox`.
    params
        See Examples.


    Signals
    -------
    sigParameterChanged(dict)

    Examples
    --------
    >>> ParameterGroup(
        **{
            "a": QtWidgets.QDoubleSpinBox(range=(0, 1), singleStep=0.01, value=0.2),
            "b": dict(qwtype="dblspin", range=(0, 2), singleStep=0.04),
            "c": QtWidgets.QSlider(range=(0, 10000))
        }
    )

    """

    VALID_QWTYPE: Mapping[str, type[QtWidgets.QWidget]] = types.MappingProxyType(
        {
            "spin": QtWidgets.QSpinBox,
            "dblspin": QtWidgets.QDoubleSpinBox,
            "btspin": BetterSpinBox,
            "slider": QtWidgets.QSlider,
            "chkbox": QtWidgets.QCheckBox,
            "pushbtn": QtWidgets.QPushButton,
            "chkpushbtn": QtWidgets.QPushButton,
            "combobox": QtWidgets.QComboBox,
            "fitparam": FittingParameterWidget,
        }
    )  # : Dictionary of valid widgets that can be added.

    sigParameterChanged: QtCore.SignalInstance = QtCore.Signal(dict)  #: :meta private:

    def __init__(
        self,
        widgets: dict[str, dict] | None = None,
        ncols: int = 1,
        groupbox_kw: dict | None = None,
        **widgets_kwargs,
    ) -> None:
        if groupbox_kw is None:
            groupbox_kw = {}
        super().__init__(**groupbox_kw)
        layout = QtWidgets.QGridLayout(self)
        self.setLayout(layout)

        self.labels = []
        self.untracked = []
        self.widgets: dict[str, QtWidgets.QWidget] = {}

        kwargs = widgets if widgets is not None else widgets_kwargs

        j = 0
        for i, (k, v) in enumerate(kwargs.items()):
            if isinstance(v, dict):
                showlabel = v.pop("showlabel", k)
                ind_eff = v.pop("colspan", 1)
                if ind_eff == "ncols":
                    ind_eff = ncols
                if v.pop("notrack", False):
                    self.untracked.append(k)
                self.widgets[k] = self.getParameterWidget(**v)
            elif isinstance(v, QtWidgets.QWidget):
                showlabel = k
                ind_eff = 1
                self.widgets[k] = v
            else:
                raise TypeError(
                    "Each value must be a QtWidgets.QWidget instance"
                    "or a dictionary of keyword arguments to getParameterWidget."
                )

            self.labels.append(QtWidgets.QLabel(str(showlabel)))
            self.labels[i].setBuddy(self.widgets[k])
            if showlabel:
                layout.addWidget(self.labels[i], j // ncols, 2 * (j % ncols))
                layout.addWidget(
                    self.widgets[k], j // ncols, 2 * (j % ncols) + 1, 1, 2 * ind_eff - 1
                )
            else:
                layout.addWidget(
                    self.widgets[k], j // ncols, 2 * (j % ncols), 1, 2 * ind_eff
                )
            j += ind_eff

        self.global_connect()

    def layout(self) -> QtWidgets.QGridLayout:
        return typing.cast("QtWidgets.QGridLayout", super().layout())

    @staticmethod
    def getParameterWidget(
        qwtype: (
            typing.Literal[
                "spin",
                "dblspin",
                "btspin",
                "slider",
                "chkbox",
                "pushbtn",
                "chkpushbtn",
                "combobox",
                "fitparam",
            ]
            | None
        ) = None,
        **kwargs,
    ):
        """
        Initialize the :class:`PySide6.QtWidgets.QWidget` corresponding to ``qwtype``.

        Parameters
        ----------
        qwtype
            Type of the widget, must a key of :obj:`ParameterGroup.VALID_QWTYPE`.

        """
        if qwtype is None:
            widget = kwargs.pop("widget")
            if not isinstance(widget, QtWidgets.QWidget):
                raise ValueError("widget is not a valid QWidget")
            return widget
        if qwtype not in ParameterGroup.VALID_QWTYPE:
            raise ValueError(
                f"qwtype must be one of {list(ParameterGroup.VALID_QWTYPE.keys())}"
            )

        if qwtype == "combobox":
            items = kwargs.pop("items", None)
            currtxt = kwargs.pop("currentText", None)
            curridx = kwargs.pop("currentIndex", None)

        elif qwtype.endswith("pushbtn"):
            pressed = kwargs.pop("pressed", None)
            released = kwargs.pop("released", None)
            if qwtype == "chkpushbtn":
                kwargs["checkable"] = True
                toggled = kwargs.pop("toggled", None)
            else:
                clicked = kwargs.pop("clicked", None)
        newrange = kwargs.pop("range", None)

        valueChanged = kwargs.pop("valueChanged", None)
        textChanged = kwargs.pop("textChanged", None)

        policy = kwargs.pop("policy", None)

        alignment = kwargs.pop("alignment", None)

        if qwtype == "fitparam":
            show_param_label = kwargs.pop("show_param_label", False)
            kwargs["show_label"] = show_param_label

        fixedWidth = kwargs.pop("fixedWidth", None)
        fixedHeight = kwargs.pop("fixedHeight", None)

        value = kwargs.pop("value", None)

        widget = ParameterGroup.VALID_QWTYPE[qwtype](**kwargs)

        if isinstance(widget, QtWidgets.QComboBox):
            # qwtype is "combobox"
            widget.addItems(items)
            if currtxt is not None:
                widget.setCurrentText(currtxt)
            if curridx is not None:
                widget.setCurrentIndex(curridx)
        elif isinstance(widget, QtWidgets.QPushButton):
            # qwtype is either "pushbtn" or "chkpushbtn"
            if pressed is not None:
                widget.pressed.connect(pressed)
            if released is not None:
                widget.released.connect(released)
            if qwtype == "chkpushbtn":
                if toggled is not None:
                    widget.toggled.connect(toggled)
            elif clicked is not None:
                widget.clicked.connect(clicked)

        if newrange is not None and hasattr(widget, "setRange"):
            widget.setRange(*newrange)

        if valueChanged is not None and hasattr(widget, "valueChanged"):
            widget.valueChanged.connect(valueChanged)
        if textChanged is not None and hasattr(widget, "textChanged"):
            widget.textChanged.connect(textChanged)

        if fixedWidth is not None:
            widget.setFixedWidth(fixedWidth)
        if fixedHeight is not None:
            widget.setFixedHeight(fixedHeight)
        if policy is not None:
            widget.setSizePolicy(*policy)
        if alignment is not None and hasattr(widget, "setAlignment"):
            widget.setAlignment(alignment)

        if value is not None and hasattr(widget, "setValue"):
            widget.setValue(value)

        return widget

    def set_values(self, **kwargs) -> None:
        for k, v in kwargs.items():
            widget = self.widgets[k]
            widget.blockSignals(True)
            if hasattr(widget, "setValue"):
                widget.setValue(v)
            widget.blockSignals(False)

        self.sigParameterChanged.emit(kwargs)

    def widget_value(self, widget: str | QtWidgets.QWidget):
        if isinstance(widget, str):
            widget = self.widgets[widget]
        if isinstance(
            widget,
            QtWidgets.QSpinBox
            | QtWidgets.QDoubleSpinBox
            | pg.SpinBox
            | BetterSpinBox
            | FittingParameterWidget,
        ):
            return widget.value()
        if isinstance(widget, QtWidgets.QAbstractSpinBox):
            return widget.text()
        if isinstance(widget, QtWidgets.QAbstractSlider):
            return widget.value()
        if isinstance(widget, QtWidgets.QCheckBox):
            if widget.isTristate():
                return widget.checkState()
            return widget.isChecked()
        if isinstance(widget, QtWidgets.QAbstractButton):
            if widget.isCheckable():
                return widget.isChecked()
            return widget.isDown()
        if isinstance(widget, QtWidgets.QComboBox):
            return widget.currentText()
        return None

    def widget_change_signal(self, widget):
        if isinstance(widget, pg.SpinBox):
            return widget.sigValueChanging
        if isinstance(
            widget, QtWidgets.QSpinBox | QtWidgets.QDoubleSpinBox | BetterSpinBox
        ):
            return widget.valueChanged
        if isinstance(widget, FittingParameterWidget):
            return widget.sigParamChanged
        if isinstance(widget, QtWidgets.QAbstractSpinBox):
            return widget.editingFinished
        if isinstance(widget, QtWidgets.QAbstractSlider):
            return widget.valueChanged
        if isinstance(widget, QtWidgets.QCheckBox):
            return widget.stateChanged
        if isinstance(widget, QtWidgets.QAbstractButton):
            if widget.isCheckable():
                return widget.clicked
            return widget.toggled
        if isinstance(widget, QtWidgets.QComboBox):
            return widget.currentTextChanged
        return None

    def global_connect(self) -> None:
        for k, v in self.widgets.items():
            if k not in self.untracked:
                self.widget_change_signal(v).connect(
                    # pyqtgraph emits (widget, value); Qt emits only the value.
                    lambda *args, name=k: self.sigParameterChanged.emit(
                        {name: args[-1] if args else None}
                    )
                )

    def widgets_of_type(self, widgetclass):
        if isinstance(widgetclass, str):
            widgetclass = self.VALID_QWTYPE[widgetclass]
        return [w for w in self.widgets.values() if isinstance(w, widgetclass)]

    @property
    def values(self) -> dict[str, float | int | bool]:
        return {k: self.widget_value(v) for k, v in self.widgets.items()}

    # "spin": QtWidgets.QSpinBox,
    # "dblspin": QtWidgets.QDoubleSpinBox,
    # "slider": QtWidgets.QSlider,
    # "chkbox": QtWidgets.QCheckBox,
    # "pushbtn": QtWidgets.QPushButton,
    # "chkpushbtn": QtWidgets.QPushButton,
    # "combobox": QtWidgets.QComboBox,


class ROIControls(ParameterGroup):
    def __init__(
        self,
        roi: pg.ROI,
        x_decimals: int = 3,
        y_decimals: int = 3,
        spinbox_kw: dict | None = None,
        **kwargs,
    ) -> None:
        if spinbox_kw is None:
            spinbox_kw = {}
        self.roi = roi
        self._x_decimals = x_decimals
        self._y_decimals = y_decimals
        x0, y0, x1, y1 = self.roi_limits
        xm, ym, xM, yM = self.max_bounds

        default_properties = {
            "singleStep": 0.002,
            "keyboardTracking": False,
        }
        for k, v in default_properties.items():
            spinbox_kw.setdefault(k, v)

        super().__init__(
            x0=dict(
                qwtype="btspin",
                value=x0,
                valueChanged=lambda x: self.modify_roi(x0=x),
                minimum=xm,
                maximum=xM,
                decimals=self._x_decimals,
                **spinbox_kw,
            ),
            x1=dict(
                qwtype="btspin",
                value=x1,
                valueChanged=lambda x: self.modify_roi(x1=x),
                minimum=xm,
                maximum=xM,
                decimals=self._x_decimals,
                **spinbox_kw,
            ),
            y0=dict(
                qwtype="btspin",
                value=y0,
                valueChanged=lambda x: self.modify_roi(y0=x),
                minimum=ym,
                maximum=yM,
                decimals=self._y_decimals,
                **spinbox_kw,
            ),
            y1=dict(
                qwtype="btspin",
                value=y1,
                valueChanged=lambda x: self.modify_roi(y1=x),
                minimum=ym,
                maximum=yM,
                decimals=self._y_decimals,
                **spinbox_kw,
            ),
            drawbtn={
                "qwtype": "chkpushbtn",
                "toggled": self.draw_mode,
                "showlabel": False,
                "text": "Draw",
            },
            **kwargs,
        )
        self.draw_button = typing.cast("QtWidgets.QPushButton", self.widgets["drawbtn"])
        self.roi_spin = [self.widgets[i] for i in ["x0", "y0", "x1", "y1"]]
        self.roi.sigRegionChanged.connect(self.update_pos)

    @property
    def roi_limits(self) -> tuple[float, float, float, float]:
        x0, y0 = self.roi.state["pos"]
        w, h = self.roi.state["size"]
        x1, y1 = x0 + w, y0 + h
        return (
            round(x0, self._x_decimals),
            round(y0, self._y_decimals),
            round(x1, self._x_decimals),
            round(y1, self._y_decimals),
        )

    @property
    def max_bounds(self) -> tuple[float, float, float, float]:
        bounds: QtCore.QRectF | None = self.roi.maxBounds
        if bounds is None:
            coords = (-np.inf, -np.inf, np.inf, np.inf)
        else:
            coords = bounds.getCoords()
        return coords

    @typing.no_type_check
    def update_pos(self) -> None:
        self.widgets["x0"].setMaximum(self.widgets["x1"].value())
        self.widgets["y0"].setMaximum(self.widgets["y1"].value())
        self.widgets["x1"].setMinimum(self.widgets["x0"].value())
        self.widgets["y1"].setMinimum(self.widgets["y0"].value())
        for pos, spin in zip(self.roi_limits, self.roi_spin, strict=True):
            spin.blockSignals(True)
            spin.setValue(pos)
            spin.blockSignals(False)

    def modify_roi(self, x0=None, y0=None, x1=None, y1=None, update=True) -> None:
        lim_new = (x0, y0, x1, y1)
        lim_old = self.roi_limits
        x0, y0, x1, y1 = (
            (f if f is not None else i) for i, f in zip(lim_old, lim_new, strict=True)
        )
        xm, ym, xM, yM = self.max_bounds
        x0, y0, x1, y1 = max(x0, xm), max(y0, ym), min(x1, xM), min(y1, yM)
        self.roi.setPos((x0, y0), update=False)
        self.roi.setSize((x1 - x0, y1 - y0), update=update)

    def draw_mode(self, toggle) -> None:
        vb = self.roi.parentItem().getViewBox()

        if not toggle:
            vb.mouseDragEvent = self._drag_evt_old
            vb.setMouseMode(self._state_old)
            vb.rbScaleBox.setPen(pg.mkPen((255, 255, 100), width=1))
            vb.rbScaleBox.setBrush(pg.mkBrush(255, 255, 0, 100))

            vb.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
            return

        vb.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor))
        self._state_old: int = vb.state["mouseMode"]
        self._drag_evt_old: MouseDragEvent = vb.mouseDragEvent

        vb.setMouseMode(pg.ViewBox.RectMode)
        vb.rbScaleBox.setPen(pg.mkPen((255, 255, 255), width=1))
        vb.rbScaleBox.setBrush(pg.mkBrush(255, 255, 255, 100))

        def mouseDragEventCustom(ev, axis=None) -> None:
            ev.accept()
            pos = ev.pos()
            lastPos = ev.lastPos()
            dif = pos - lastPos

            mouseEnabled = np.array(vb.state["mouseEnabled"], dtype=np.float64)
            mask = mouseEnabled.copy()
            if axis is not None:
                mask[1 - axis] = 0.0

            if ev.button() & QtCore.Qt.MouseButton.LeftButton:
                if vb.state["mouseMode"] == pg.ViewBox.RectMode and axis is None:
                    if ev.isFinish():
                        vb.rbScaleBox.hide()
                        ax = QtCore.QRectF(
                            pg.Point(ev.buttonDownPos(ev.button())), pg.Point(pos)
                        )
                        ax = vb.childGroup.mapRectFromParent(ax)
                        self.modify_roi(*ax.getCoords())
                    else:
                        vb.updateScaleBox(ev.buttonDownPos(), ev.pos())
            elif ev.button() & QtCore.Qt.MouseButton.MiddleButton:
                tr = vb.childGroup.transform()
                tr = pg.invertQTransform(tr)
                tr = tr.map(dif * mask) - tr.map(pg.Point(0, 0))

                x = tr.x() if mask[0] == 1 else None
                y = tr.y() if mask[1] == 1 else None

                vb._resetTarget()
                if x is not None or y is not None:
                    vb.translateBy(x=x, y=y)
                vb.sigRangeChangedManually.emit(vb.state["mouseEnabled"])
            elif ev.button() & QtCore.Qt.MouseButton.RightButton:
                if vb.state["aspectLocked"] is not False:
                    mask[0] = 0

                dif = ev.screenPos() - ev.lastScreenPos()
                dif = np.array([dif.x(), dif.y()])
                dif[0] *= -1
                s = ((mask * 0.02) + 1) ** dif

                tr = pg.invertQTransform(vb.childGroup.transform())
                x = s[0] if mouseEnabled[0] == 1 else None
                y = s[1] if mouseEnabled[1] == 1 else None

                center = pg.Point(
                    tr.map(ev.buttonDownPos(QtCore.Qt.MouseButton.RightButton))
                )
                vb._resetTarget()
                vb.scaleBy(x=x, y=y, center=center)
                vb.sigRangeChangedManually.emit(vb.state["mouseEnabled"])

        vb.mouseDragEvent = mouseDragEventCustom  # set to modified mouseDragEvent


M = typing.TypeVar("M", bound="pydantic.BaseModel")


class _OutputEditState(pydantic.BaseModel):
    """Undo information belongs to this transition, never to a saved tool."""

    _output_changes: tuple[ToolOutputChange, ...] = pydantic.PrivateAttr(default=())


def _validate_script_identifier(value: typing.Any, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.isidentifier() or keyword.iskeyword(value):
        raise ValueError(f"{field_name} must be a valid Python identifier")
    return value


def _normalize_script_assign(
    value: typing.Any, *, field_name: str
) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return (_validate_script_identifier(value, field_name=field_name),)
    if not isinstance(value, Sequence):
        raise TypeError(f"{field_name} must be a string, a tuple of strings, or None")
    assign = tuple(
        _validate_script_identifier(item, field_name=field_name) for item in value
    )
    if not assign:
        raise ValueError(f"{field_name} must not be empty")
    return assign


def _validate_script_expression(value: str, *, field_name: str) -> str:
    expression = value.strip()
    if not expression:
        return ""
    try:
        ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"{field_name} must return a valid Python expression") from exc
    return expression


def _validate_script_prelude(value: str, *, field_name: str) -> str:
    prelude = value.strip()
    if not prelude:
        return ""
    try:
        ast.parse(prelude, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"{field_name} must return valid Python statements") from exc
    return prelude


def _script_assignment_code(assign: tuple[str, ...], expression: str) -> str:
    lhs = assign[0] if len(assign) == 1 else ", ".join(assign)
    return f"{lhs} = {expression}"


@dataclass(frozen=True)
class ToolScriptProvenanceDefinition:
    """Declarative script-style provenance for a ToolWindow action or output."""

    start_label: str
    label: str | None = None
    label_method: str | None = None
    expression_method: str | None = None
    operations_method: str | None = None
    assign: str | tuple[str, ...] | None = None
    assign_method: str | None = None
    prelude: str | None = None
    prelude_method: str | None = None
    active_name: str | None = None
    active_name_method: str | None = None
    seed_code: str | None = None
    seed_code_method: str | None = None

    def __post_init__(self) -> None:
        if (self.expression_method is None) == (self.operations_method is None):
            raise ValueError(
                "ToolScriptProvenanceDefinition must define exactly one of "
                "`expression_method` or `operations_method`"
            )
        if (
            self.expression_method is not None
            and self.label is None
            and self.label_method is None
        ):
            raise ValueError(
                "ToolScriptProvenanceDefinition with `expression_method` must define "
                "`label` or `label_method`"
            )
        if (
            self.expression_method is not None
            and self.assign is None
            and self.assign_method is None
        ):
            raise ValueError(
                "ToolScriptProvenanceDefinition with `expression_method` must define "
                "`assign` or `assign_method`"
            )
        if self.operations_method is not None:
            for field_name in (
                "label",
                "label_method",
                "assign",
                "assign_method",
                "prelude",
                "prelude_method",
            ):
                if getattr(self, field_name) is not None:
                    raise ValueError(
                        "ToolScriptProvenanceDefinition with `operations_method` "
                        f"must not define `{field_name}`"
                    )
        for field_name, method_name in (
            ("label", "label_method"),
            ("assign", "assign_method"),
            ("prelude", "prelude_method"),
            ("active_name", "active_name_method"),
            ("seed_code", "seed_code_method"),
        ):
            if (
                getattr(self, field_name) is not None
                and getattr(self, method_name) is not None
            ):
                raise ValueError(
                    f"ToolScriptProvenanceDefinition must not define both "
                    f"`{field_name}` and `{method_name}`"
                )
        assign = _normalize_script_assign(self.assign, field_name="assign")
        if self.active_name is not None:
            _validate_script_identifier(self.active_name, field_name="active_name")
        if assign is not None and self.active_name is not None:
            if len(assign) == 1 and self.active_name != assign[0]:
                raise ValueError(
                    "ToolScriptProvenanceDefinition single-target `assign` must "
                    "match `active_name` when both are defined"
                )
            if len(assign) > 1 and self.active_name not in assign:
                raise ValueError(
                    "ToolScriptProvenanceDefinition tuple `assign` must include "
                    "`active_name`"
                )
        if (
            assign is not None
            and len(assign) > 1
            and self.active_name is None
            and self.active_name_method is None
        ):
            raise ValueError(
                "ToolScriptProvenanceDefinition tuple `assign` must define "
                "`active_name` or `active_name_method`"
            )


@dataclass(frozen=True)
class ToolImageOutputDefinition:
    """Definition for a manager-tracked ImageTool output exposed by a ToolWindow.

    Set `result_key` to the saved name of an accepted array. The data method
    must return that array without recalculating it, or `None` before acceptance.
    Set `additional_result` for other arrays from the same calculation. Leave
    `result_key` unset for a view or a calculation performed on demand.
    """

    data_method: str
    provenance: ToolScriptProvenanceDefinition | None = None
    result_key: str | None = None
    additional_result: bool = False


def _normalize_tool_output_id(output_id: str | enum.Enum) -> str:
    if isinstance(output_id, enum.Enum):
        output_id = output_id.value
    if not isinstance(output_id, str):
        raise TypeError("output_id must be a string or a str-valued enum member")
    if not output_id:
        raise ValueError("output_id must not be empty")
    return output_id


@dataclass(frozen=True, kw_only=True)
class _ToolPreview:
    """An accepted calculation shared by the named outputs of one tool."""

    data: xr.DataArray
    settings: ExecutionSettings
    operations: tuple[ToolProvenanceOperation, ...]
    report: xr.Dataset | None = None
    retain: bool = False
    outputs: Mapping[
        str, tuple[xr.DataArray, ToolProvenanceOperation | None, str | None]
    ] = field(default_factory=dict)
    output_alias: str | None = None


@dataclass(frozen=True)
class _ManagedCalculation:
    """Bind one editor to its graph entry for the lifetime of the window."""

    uid: str
    graph: ProvenanceGraph
    replay_store: ReplayStore
    publish: Callable[[_ToolPreview | None, ToolRequest], None]


@dataclass(frozen=True)
class _AcceptedCalculation:
    """Accepted scan, controls and report during an input change."""

    inputs: Mapping[str, xr.DataArray]
    status: pydantic.BaseModel
    report: xr.Dataset | None
    restore: Callable[[], None]
    current: bool


@dataclass(frozen=True)
class _ToolInputTransaction:
    script_inputs: tuple[ScriptInput, ...]
    commit: Callable[[], None] | None = None
    publication_context: Callable[[], contextlib.AbstractContextManager[None]] = (
        contextlib.nullcontext
    )
    request: ToolRequest | None = None
    previous: _AcceptedCalculation | None = None


@dataclass(frozen=True)
class _ToolInputState:
    script_inputs: tuple[ScriptInput, ...]
    primary_input: str | None
    pending: _ToolInputTransaction | None = None

    @property
    def active_script_inputs(self) -> tuple[ScriptInput, ...]:
        return self.script_inputs + (
            () if self.pending is None else self.pending.script_inputs
        )

    def map_inputs(
        self, transform: Callable[[ScriptInput], ScriptInput]
    ) -> _ToolInputState:
        return replace(
            self,
            script_inputs=tuple(transform(item) for item in self.script_inputs),
            pending=(
                None
                if self.pending is None
                else replace(
                    self.pending,
                    script_inputs=tuple(
                        transform(item) for item in self.pending.script_inputs
                    ),
                )
            ),
        )


class ToolWindow(StatefulWindow[M], metaclass=_ToolWindowMeta):
    """A window that can be saved and restored from a netcdf file.

    Mainly for interactive tools used in the ImageTool manager.

    For the saving and restoring to work, subclasses must follow some rules:

    - Subclasses must have single positional argument ``data`` in their constructor,
      which is an :class:`xarray.DataArray` containing the main data to be analyzed.
      Additional arguments can be added as needed.

    - Subclasses must implement a pydantic model which contains all the information
      needed to restore the state of the tool. The model should be assigned to the class
      attribute `StateModel`.

    - The property `tool_status` must be implemented so that its getter returns an
      instance of `StateModel` by gathering the current state of child widgets, and its
      setter applies a given instance of `StateModel` to set the state of child widgets.
      The base class wraps each subclass setter in one provenance mutation transaction.
      Thus, a partial state change still invalidates manager caches if later setter work
      fails.

    - The property `tool_data` must be implemented to return the main
      :class:`xarray.DataArray` being analyzed, which will be passed to the constructor
      of the subclass when restoring from a file.

    - Optional restored caches, preview data, and calculated results should use
      `_run_or_defer_restore_work` or `_defer_restore_work` instead of running
      expensive work unconditionally during restore. Direct calls to
      `from_dataset` remain eager; the ImageTool manager uses this protected framework
      internally so hidden restored tools do not slow down workspace loading. Deferred
      work is materialized only when its data is needed, such as for show, save, copy,
      or output access. Closing a tool discards any work that was never needed.

    For tools that support refreshing their inputs, subclasses should also override
    the following hooks:

    - `update_inputs` must apply all replacement inputs to the existing window without
      recreating it. Return `False` when the input was not applied. If asynchronous
      work will apply it later, call `_defer_source_refresh()` before returning
      `False`.

    - `validate_update_inputs` can normalize or reject the complete input mapping
      before `update_inputs` runs. Raise an exception to mark the source as
      unavailable.

    - `rebase_source_node_uids` should update any internal source-node references
      when a manager workspace is imported and saved node IDs are remapped.

    - `_cancel_background_work` can stop worker threads or other asynchronous work
      before `update_inputs` mutates the tool state. Override
      `BACKGROUND_TASK_TIMEOUT_MS` as needed to change the default wait timeout.

    For full compatibility with the ImageTool manager, the following optional
    attributes, properties, or hooks can also be set:

    - The class attribute `tool_name` should be set to a short string identifying the
      tool. For example, `"dtool"`, `"ktool"`, etc.

    - The class attribute `IMAGE_TOOL_OUTPUTS` can be populated with named
      manager-tracked outputs that should open as refreshable child ImageTools. Each
      output id maps to a `ToolImageOutputDefinition`.

    - The property `preview_imageitem` can be implemented to return a
      :class:`pyqtgraph.ImageItem` which will be used to generate a preview image in the
      ImageTool manager.

    - The property `info_text` can be implemented to return a HTML string that describes
      the current state of the tool, which will be shown in the ImageTool manager.

    - If you implement `preview_imageitem` or `info_text`, you should emit the signal
      ``sigInfoChanged`` without any arguments whenever the content of these properties
      changes. This will ensure that the ImageTool manager updates its display.

    - Call ``_write_state`` whenever a user action changes the tool state. This final
      method advances ``provenance_revision`` before it records undo history, so the
      manager can discard cached provenance without generating replacement code.
      A tool that needs custom history behavior can override
      ``_record_state_change``, ``_replace_recorded_state``,
      ``_undo_recorded_state``, or ``_redo_recorded_state``. The revision remains owned
      by the base class.

    - Emit ``sigStateChanged`` whenever tool settings changed and the manager should
      mark the workspace state dirty, but preview/info/output refreshes can wait. This
      signal also advances ``provenance_revision``.

    - A callback tool calls ``_notify_data_changed()`` when it accepts new data.
      A tool with graph results starts with ``_calculation_request()`` and
      installs the result with ``_install_calculation(request)``. Use
      ``_notify_output_settings_changed`` to change one output of a calculation.
    """

    tool_name: str = "tool"
    manager_collection: str = "tools"
    BACKGROUND_TASK_TIMEOUT_MS: typing.ClassVar[int] = 5000
    COPY_PROVENANCE: typing.ClassVar[ToolScriptProvenanceDefinition | None] = None
    _COPY_GRAPH_PREVIEW: typing.ClassVar[bool] = False
    # Standalone files store these fields. Workspaces use the accepted operation.
    _GRAPH_STATE_FIELDS: typing.ClassVar[tuple[str, ...]] = ()
    _refit_control: QtWidgets.QCheckBox | None = None
    IMAGE_TOOL_OUTPUTS: typing.ClassVar[
        Mapping[str | enum.Enum, ToolImageOutputDefinition]
    ] = {}
    # Set this only when one central state owner calls ``_notify_provenance_changed``
    # for every mutation. It prevents later history and semantic signals from counting
    # the same mutation again.
    _PROVENANCE_IS_MODEL_OWNED: typing.ClassVar[bool] = False
    _CODE_TRUST_DOMAIN: typing.ClassVar[str | None] = None
    _CODE_TRUST_POLICY_VERSION: typing.ClassVar[int] = 1
    __tool_display_name: str = ""

    StateModel: type[M]

    def figure_source_providers(self) -> tuple[FigureSourceProvider, ...]:
        """Return outputs available to Figure Composer.

        .. versionadded:: 3.28.0
        """
        return ()

    sigInfoChanged = QtCore.Signal()  #: :meta private:
    sigStateChanged = QtCore.Signal()  #: :meta private:
    sigDataChanged = QtCore.Signal()  #: :meta private:
    sigProvenanceChanged = QtCore.Signal()  #: :meta private:
    _sigSourceRefreshAborted = QtCore.Signal(bool)  #: :meta private:
    _sigInputStateChanged = QtCore.Signal(str)  #: :meta private:

    def __init_subclass__(cls, **kwargs: typing.Any) -> None:
        """Put each concrete status setter inside the mutation boundary."""
        super().__init_subclass__(**kwargs)
        _saved_tools.register_saved_tool_class(cls)
        status_property = cls.__dict__.get("tool_status")
        if not isinstance(status_property, property) or status_property.fset is None:
            return
        setter = status_property.fset

        @functools.wraps(setter)
        def tracked_setter(self: ToolWindow, status: typing.Any) -> None:
            if not hasattr(self, "_provenance_change_depth"):
                setter(self, status)
                return
            with self._provenance_mutation(
                changed=self._status_assignment_affects_provenance(status)
            ):
                setter(self, status)

        type(cls).__setattr__(
            cls,
            "tool_status",
            status_property.setter(tracked_setter),
        )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        restore_defer = _TOOL_WINDOW_RESTORE_DEFER.get()

        initialize_plot_defaults()

        self._tool_root_widget = QtWidgets.QWidget(self)
        self._tool_root_layout = QtWidgets.QVBoxLayout(self._tool_root_widget)
        self._tool_root_layout.setContentsMargins(0, 0, 0, 0)
        self._tool_root_layout.setSpacing(0)
        self._tool_content_widget: QtWidgets.QWidget | None = None

        self._source_status_bar = QtWidgets.QFrame(self._tool_root_widget)
        self._source_status_bar.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._source_status_bar.hide()
        self._source_status_layout = QtWidgets.QHBoxLayout(self._source_status_bar)
        self._source_status_layout.setContentsMargins(8, 6, 8, 0)
        self._source_status_layout.setSpacing(0)
        self._source_status_button = QtWidgets.QPushButton(self._source_status_bar)
        self._source_status_button.setFlat(True)
        self._source_status_button.setCursor(
            QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        )
        self._source_status_button.clicked.connect(self.show_source_update_dialog)
        self._source_status_layout.addWidget(self._source_status_button, 0)
        self._source_status_layout.addStretch(1)
        self._tool_root_layout.addWidget(self._source_status_bar, 0)

        self._code_trust_banner = create_code_trust_banner(self._tool_root_widget)
        self._code_trust_banner.review_requested.connect(self._review_code_trust)
        self._code_trust_banner.hide()
        self._tool_root_layout.addWidget(self._code_trust_banner, 0)
        QtWidgets.QMainWindow.setCentralWidget(self, self._tool_root_widget)

        self._document_trust = new_document_trust()
        self._code_trust_capability_issuer: Callable[..., object | None] | None = None
        self._code_trust_local_edit_context: Callable[..., typing.Any] | None = None
        self._code_trust_local_edit_capability: object | None = None
        self._code_trust_state_getter: Callable[[], _DocumentTrust] | None = None
        self._code_trust_entry_locator: (
            Callable[[Iterable[CodeTrustEntry]], tuple[CodeTrustEntry, ...]] | None
        ) = None
        self._script_inputs: tuple[ScriptInput, ...] = ()
        self._pending_input_transaction: _ToolInputTransaction | None = None
        self._primary_input: str | None = None
        self._provenance_revision = 0
        self._provenance_change_depth = 0
        self._provenance_change_pending = False
        if not self._PROVENANCE_IS_MODEL_OWNED:
            self.sigStateChanged.connect(self._advance_provenance_revision)
            self.sigDataChanged.connect(self._advance_provenance_revision)
        self._input_resolver: (
            Callable[
                [],
                tuple[Mapping[str, xr.DataArray], tuple[ScriptInput, ...]],
            ]
            | None
        ) = None
        self._input_provenance_context: (
            Callable[
                [Callable[[ToolProvenanceSpec], ToolProvenanceSpec]],
                contextlib.AbstractContextManager[None],
            ]
            | None
        ) = None
        self._source_refreshing: bool = False
        self._source_refresh_deferred: bool = False
        self._source_refresh_rerun_requested: bool = False
        self._source_state: typing.Literal["fresh", "stale", "unavailable"] = "fresh"
        self._source_auto_update: bool = False
        self._managed_calculation: _ManagedCalculation | None = None
        self._managed_output_edit: Callable[[str, ToolOutputEdit], None] | None = None
        self._pending_output_changes: list[ToolOutputChange] = []
        self._managed_source_update_dialog: Callable[..., int] | None = None
        self._managed_secondary_window_callback: (
            Callable[[QtWidgets.QWidget], None] | None
        ) = None
        self._managed_reveal_callback: Callable[[], bool] | None = None
        self._standalone_outputs: dict[str, QtWidgets.QWidget] = {}
        self._plot_state_registry = ToolPlotStateRegistry(
            self,
            state_changed=self.sigStateChanged.emit,
            info_changed=self.sigInfoChanged.emit,
        )
        self._save_tool_data_references = False
        self._save_graph_results: frozenset[str] | None = None
        self._save_tool_data_reference_node_uids: frozenset[str] | None = None
        self._save_tool_data_reference_validator: (
            Callable[[Mapping[str, typing.Any], xr.DataArray], bool] | None
        ) = None
        self._restoring_from_dataset = restore_defer is not None
        self._defer_restored_tool_work = bool(restore_defer)
        self._deferred_restore_work: dict[
            Hashable, tuple[Callable[[], None], bool]
        ] = {}
        self._flushing_restore_work = False

        menu_bar = typing.cast("QtWidgets.QMenuBar", self.menuBar())
        self._tool_file_menu = typing.cast("QtWidgets.QMenu", menu_bar.addMenu("&File"))
        self._tool_file_menu.setObjectName("tool_file_menu")
        self.reload_data_action = QtWidgets.QAction("&Reload Data", self)
        self.reload_data_action.setObjectName("tool_reload_data_action")
        self.reload_data_action.setShortcut(QtGui.QKeySequence.StandardKey.Refresh)
        self.reload_data_action.setShortcutContext(
            QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        self.reload_data_action.setIcon(QtGui.QIcon.fromTheme("view-refresh"))
        self.reload_data_action.triggered.connect(self.reload_source_data)
        self._tool_file_menu.addAction(self.reload_data_action)
        self._tool_file_menu.aboutToShow.connect(self._refresh_reload_tooltip)
        self._set_managed_source_reload(None)

        self._tool_edit_menu = typing.cast("QtWidgets.QMenu", menu_bar.addMenu("&Edit"))
        self._tool_edit_menu.setObjectName("tool_edit_menu")
        self._tool_edit_menu.addActions((self.undo_action, self.redo_action))

        self._tool_window_menu = typing.cast(
            "QtWidgets.QMenu", menu_bar.addMenu("&Window")
        )
        self._tool_window_menu.setObjectName("tool_window_menu")
        self.reveal_in_manager_action = QtWidgets.QAction(
            "Reveal in ImageTool Manager", self
        )
        self.reveal_in_manager_action.setObjectName("tool_reveal_in_manager_action")
        self.reveal_in_manager_action.setIcon(QtGui.QIcon.fromTheme("go-jump"))
        self.reveal_in_manager_action.setShortcut("Ctrl+Shift+M")
        self.reveal_in_manager_action.setShortcutContext(
            QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        self.reveal_in_manager_action.triggered.connect(self._reveal_in_manager)
        self._tool_window_menu.addAction(self.reveal_in_manager_action)
        typing.cast("QtGui.QAction", self._tool_window_menu.menuAction()).setVisible(
            False
        )

        # Enable removing from the manager with keyboard shortcut
        self.__remove_shortcut = QtWidgets.QShortcut(
            QtGui.QKeySequence.StandardKey.Delete, self, self._remove_from_manager
        )
        self.__remove_shortcut.setContext(
            QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
        )

    @property
    def _history_state(self) -> M:
        state = self.tool_status
        if isinstance(state, _OutputEditState):
            state._output_changes = tuple(self._pending_output_changes)
        return state

    @_history_state.setter
    def _history_state(self, state: M) -> None:
        self._restore_history_state(state)

    def _restore_history_state(self, state: M) -> None:
        """Apply an explicit Undo or Redo. Loading tool_status alone is passive."""
        self.tool_status = state

    def _remember_output_changes(self, changes: tuple[ToolOutputChange, ...]) -> None:
        if self._write_history:
            self._pending_output_changes.extend(changes)
            self._record_state_change()

    def _reset_history_stack(self) -> None:
        self._pending_output_changes.clear()
        super()._reset_history_stack()

    @staticmethod
    def _history_state_equal(left: M | None, right: M | None) -> bool:
        # A control can return to its initial value within one edit while
        # changing a view that had a different setting.
        if isinstance(right, _OutputEditState) and right._output_changes:
            return False
        return StatefulWindow._history_state_equal(left, right)

    def _register_plot_appearance(self, plot_id: str, target: object) -> None:
        """Register a colorbar or histogram under a stable semantic plot ID."""
        self._plot_state_registry.register(plot_id, target)

    def _clear_manual_plot_levels(self, plot_id: str) -> None:
        """Let image updates control the levels for a registered plot."""
        self._plot_state_registry.clear_manual_levels(plot_id)

    def _history_suppression_context(self) -> contextlib.AbstractContextManager[None]:
        return self._coalesce_provenance_changes()

    @typing.final
    @contextlib.contextmanager
    def _history_transition(self, target_state: M, *, undo: bool):
        with self._coalesce_provenance_changes():
            if self._history_transition_affects_provenance(target_state):
                self._notify_provenance_changed()
            with super()._history_transition(target_state, undo=undo):
                edited = self._prev_states[-1] if undo else target_state
                if isinstance(edited, _OutputEditState) and edited._output_changes:
                    manager, uid = self._managed_output_imagetool_parent()
                    if manager is not None and uid is not None:
                        edited._output_changes = (
                            manager._operations.graph.revert_tool_edits(
                                edited._output_changes
                            )
                        )
                yield

    @typing.final
    @QtCore.Slot()
    def _write_state(self, *_args: typing.Any) -> None:
        if self._restoring_from_dataset or (
            not self._write_history and not self._provenance_change_depth
        ):
            return
        with self._coalesce_provenance_changes():
            if not self._PROVENANCE_IS_MODEL_OWNED:
                self._notify_provenance_changed()
            if self._write_history:
                self._record_state_change()

    @property
    def provenance_revision(self) -> int:
        """Return the revision of inputs used by ``current_provenance_spec``."""
        return self._provenance_revision

    @typing.final
    @contextlib.contextmanager
    def _coalesce_provenance_changes(self):
        """Advance provenance once for a nested group of related mutations."""
        self._provenance_change_depth += 1
        try:
            yield
        finally:
            self._provenance_change_depth -= 1
            if self._provenance_change_depth == 0 and self._provenance_change_pending:
                self._provenance_change_pending = False
                self._provenance_revision += 1
                self.sigProvenanceChanged.emit()

    @typing.final
    @contextlib.contextmanager
    def _provenance_mutation(self, *, changed: bool = True):
        """Invalidate provenance after one exception-safe mutation transaction.

        Set ``changed`` to ``False`` when nested operations determine whether a
        mutation occurred. Any nested provenance notification still commits the
        transaction.
        """
        with self._coalesce_provenance_changes():
            if changed:
                self._notify_provenance_changed()
            yield

    @typing.final
    @QtCore.Slot()
    def _advance_provenance_revision(self) -> None:
        """Record a provenance input mutation without scheduling another signal."""
        if self._provenance_change_depth:
            self._provenance_change_pending = True
            return
        self._provenance_revision += 1

    @typing.final
    def _notify_provenance_changed(self) -> None:
        """Advance provenance and schedule manager cache invalidation."""
        self._advance_provenance_revision()
        if not self._provenance_change_depth:
            self.sigProvenanceChanged.emit()

    @QtCore.Slot()
    def _flush_pending_history_write(self) -> bool:
        if self._restoring_from_dataset:
            self._history_write_timer.stop()
            self._history_write_pending = False
            return False
        if not self._history_write_pending:
            return False
        timing_enabled = _manager_perf_timing_enabled()
        start_time = time.perf_counter() if timing_enabled else 0.0
        appended = super()._flush_pending_history_write()
        self._pending_output_changes.clear()
        if timing_enabled:
            logger.debug(
                "ToolWindow history flush %s for %s in %.1f ms",
                "appended state" if appended else "skipped unchanged state",
                type(self).__name__,
                (time.perf_counter() - start_time) * 1000.0,
            )
        return appended

    @typing.final
    @QtCore.Slot()
    def _replace_last_state(self, *_args: typing.Any) -> None:
        if not self._write_history:
            return
        with self._coalesce_provenance_changes():
            if not self._PROVENANCE_IS_MODEL_OWNED:
                self._notify_provenance_changed()
            self._flush_pending_history_changes()
            previous = self._prev_states[-1] if self._prev_states else None
            self._replace_recorded_state()
            if isinstance(previous, _OutputEditState):
                current = typing.cast("_OutputEditState", self._prev_states[-1])
                current._output_changes = previous._output_changes

    def _status_assignment_affects_provenance(self, target_state: M) -> bool:
        """Return whether applying a complete state changes provenance output."""
        return True

    def _history_transition_affects_provenance(self, target_state: M) -> bool:
        """Return whether moving to a history state changes provenance output."""
        return self._status_assignment_affects_provenance(target_state)

    @property
    def _dataset_restore_in_progress(self) -> bool:
        """Return whether saved dataset state is currently being applied."""
        return self._restoring_from_dataset

    @property
    def _should_defer_restore_work(self) -> bool:
        """Return whether optional restore work should be queued instead of run."""
        return (
            self._dataset_restore_in_progress
            and self._defer_restored_tool_work
            and not self._flushing_restore_work
        )

    @staticmethod
    def _restore_work_key(
        callback: Callable[[], None] | None = None,
        *,
        key: Hashable | None = None,
    ) -> Hashable | None:
        if key is not None:
            return key
        if callback is None:
            return None
        return typing.cast("Hashable", callback)

    def _defer_restore_work(
        self,
        callback: Callable[[], None],
        *,
        key: Hashable | None = None,
        run_on_show: bool = False,
    ) -> bool:
        """Queue optional work only when dataset restore is currently deferred.

        Subclasses can call this from restore hooks when the eager fallback needs a
        different execution path. It returns ``True`` only when the callback was queued;
        otherwise the caller remains responsible for running the work.

        Use this only for derived UI/cache/result work. Required validation and state
        needed to make the restored tool structurally valid must still run eagerly.
        Queued callbacks are discarded if the window closes before they are needed, so
        they must not own required teardown or cleanup work.
        """
        if not self._should_defer_restore_work:
            return False
        task_key = self._restore_work_key(callback, key=key)
        if task_key is None:
            raise TypeError("restore work requires a callback or key")
        self._deferred_restore_work[task_key] = (callback, run_on_show)
        return True

    def _run_or_defer_restore_work(
        self,
        callback: Callable[[], None],
        *,
        key: Hashable | None = None,
        run_on_show: bool = False,
    ) -> bool:
        """Run optional restore work now, or queue it while restore is deferred.

        This is the default hook for subclass authors. Call it where restore-time work
        would otherwise deserialize, render, or recompute optional data. The callback is
        run immediately for normal standalone restores and queued during manager
        workspace restore. Set ``run_on_show=True`` when hidden tools can wait until the
        user shows the window. If the window closes first, its queued work is discarded
        without running.

        The callback itself is normally the queue key, so repeated calls coalesce. Pass
        ``key`` only when another method must address the work by a stable handle, for
        example to preserve a raw persisted payload while saving.
        """
        if self._defer_restore_work(
            callback,
            key=key,
            run_on_show=run_on_show,
        ):
            return True
        if key is None:
            self._discard_restore_work(callback)
        else:
            self._discard_restore_work(key=key)
        callback()
        return False

    def _discard_restore_work(
        self,
        callback: Callable[[], None] | None = None,
        *,
        key: Hashable | None = None,
    ) -> None:
        """Drop queued restore work that has been superseded by fresher work.

        Subclasses should call this sparingly, only when explicit recomputation has
        already produced the data that a queued restore callback would produce. This
        prevents stale restore-time previews or caches from running later.
        """
        task_key = self._restore_work_key(callback, key=key)
        if task_key is not None:
            self._deferred_restore_work.pop(task_key, None)

    def _flush_restore_work(
        self,
        callback: Callable[[], None] | None = None,
        *,
        key: Hashable | None = None,
        run_on_show_only: bool = False,
        skip: Iterable[Hashable] = (),
    ) -> bool:
        """Materialize queued work before returning data or serialized state.

        `ToolWindow` already calls this before save, copy/provenance generation, output
        access, and show. Subclasses should call it only at narrower correctness
        boundaries they own, such as a property that returns a derived result. Use
        ``skip`` only when saving can preserve a still-deferred raw payload unchanged.
        """
        if self._flushing_restore_work:
            return False
        attached = self._managed_calculation
        if (
            run_on_show_only
            and attached is not None
            and attached.uid not in attached.graph
        ):
            # A workspace may show the editor before its calculation is bound.
            return False
        skip_keys = frozenset(skip)
        flushed = False
        task_key = self._restore_work_key(callback, key=key)
        if task_key is None:
            tasks = list(self._deferred_restore_work.items())
        elif task_key in self._deferred_restore_work:
            tasks = [(task_key, self._deferred_restore_work[task_key])]
        else:
            return False
        for pending_key, pending_work in tasks:
            if self._deferred_restore_work.get(pending_key) is not pending_work:
                continue
            pending_callback, run_on_show = pending_work
            if pending_key in skip_keys:
                continue
            if run_on_show_only and not run_on_show:
                continue
            self._flushing_restore_work = True
            try:
                pending_callback()
            finally:
                self._flushing_restore_work = False
            if self._deferred_restore_work.get(pending_key) is pending_work:
                self._deferred_restore_work.pop(pending_key)
            flushed = True
        return flushed

    def centralWidget(self) -> QtWidgets.QWidget | None:
        """Return the content widget shown below the source-status banner."""
        if self._tool_content_widget is not None:
            return self._tool_content_widget
        return QtWidgets.QMainWindow.centralWidget(self)

    def setCentralWidget(self, widget: QtWidgets.QWidget | None) -> None:
        """Set the main content widget while preserving the source-status banner."""
        if widget is self._tool_root_widget:
            current = self._tool_content_widget
            if current is not None:
                self._tool_root_layout.removeWidget(current)
                current.setParent(None)
                current.deleteLater()
                self._tool_content_widget = None
            QtWidgets.QMainWindow.setCentralWidget(self, widget)
            return

        current = self._tool_content_widget
        if current is widget:
            return
        if current is not None:
            self._tool_root_layout.removeWidget(current)
            current.setParent(None)
            current.deleteLater()

        self._tool_content_widget = widget
        if widget is not None:
            self._tool_root_layout.addWidget(widget, 1)

    def _is_in_manager(self) -> bool:
        """Check whether this tool window is currently owned by ImageTool manager."""
        manager = erlab.interactive.imagetool.manager._manager_instance
        if manager is None:
            return False
        return manager._node_uid_from_window(self) is not None

    def _show_warning_if_not_in_manager(self, title: str, text: str) -> bool:
        """Show a warning dialog unless managed by ImageTool manager.

        Returns
        -------
        bool
            `True` if a local warning dialog was shown, `False` if the window is in
            manager (caller should defer to manager exception handling).
        """
        if self._is_in_manager():
            return False
        QtWidgets.QMessageBox.warning(self, title, text)
        return True

    @QtCore.Slot()
    def _hide_or_close(self) -> None:
        """Hide or close the tool window based on its presence in the manager."""
        if self._is_in_manager():
            self.hide()
        else:
            self.close()

    @QtCore.Slot()
    def _remove_from_manager(self) -> None:
        """Remove this tool from the ImageTool manager, if present."""
        manager = erlab.interactive.imagetool.manager._manager_instance
        if manager:  # pragma: no branch
            uid = manager._node_uid_from_window(self)
            if uid is not None:  # pragma: no branch
                msg_box = QtWidgets.QMessageBox(self)
                msg_box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
                msg_box.setText("Remove window?")
                msg_box.setInformativeText(
                    f"The current {self.tool_name} window will be removed. "
                    "This cannot be undone."
                )
                msg_box.setStandardButtons(
                    QtWidgets.QMessageBox.StandardButton.Yes
                    | QtWidgets.QMessageBox.StandardButton.Cancel
                )
                msg_box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Yes)

                if msg_box.exec() == QtWidgets.QMessageBox.StandardButton.Yes:
                    single_shot(manager, 0, lambda: manager._remove_childtool(uid))

    def _managed_output_imagetool_parent(
        self,
    ) -> tuple[erlab.interactive.imagetool.manager.ImageToolManager | None, str | None]:
        manager = erlab.interactive.imagetool.manager._manager_instance
        if manager is None:
            return None, None
        return manager, manager._node_uid_from_window(self)

    @classmethod
    def _image_output_definitions(cls) -> dict[str, ToolImageOutputDefinition]:
        definitions: dict[str, ToolImageOutputDefinition] = {}
        for output_id, definition in cls.IMAGE_TOOL_OUTPUTS.items():
            normalized_id = _normalize_tool_output_id(output_id)
            if normalized_id in definitions:
                raise ValueError(
                    f"{cls.__name__} defines duplicate ImageTool output "
                    f"{normalized_id!r}"
                )
            definitions[normalized_id] = definition
        return definitions

    @classmethod
    def _result_definitions(
        cls,
    ) -> dict[str, tuple[str | None, ToolImageOutputDefinition]]:
        """Index accepted arrays by saved name, with None for the main revision."""
        results: dict[str, tuple[str | None, ToolImageOutputDefinition]] = {}
        for output_id, definition in cls._image_output_definitions().items():
            key = definition.result_key
            if key is None and not definition.additional_result:
                continue
            if not isinstance(key, str) or not key.strip():
                raise ValueError("An accepted result needs a non-empty result_key")
            if key in results or key == _persistence_constants.SAVED_TOOL_DATA_NAME:
                raise ValueError(f"Duplicate or reserved result key {key!r}")
            results[key] = (
                output_id if definition.additional_result else None,
                definition,
            )
        if results and sum(name is None for name, _ in results.values()) != 1:
            raise ValueError("A calculation must have exactly one primary result")
        return results

    def _image_output_definition(
        self, output_id: str | enum.Enum
    ) -> tuple[str, ToolImageOutputDefinition]:
        normalized_id = _normalize_tool_output_id(output_id)
        definition = self._image_output_definitions().get(normalized_id)
        if definition is None:
            raise ValueError(
                f"{type(self).__name__} does not define ImageTool output "
                f"{normalized_id!r}"
            )
        return normalized_id, definition

    def _track_standalone_output(self, key: str, tool: QtWidgets.QWidget) -> None:
        self._standalone_outputs[key] = tool

        def forget() -> None:
            if self._standalone_outputs.get(key) is tool:
                del self._standalone_outputs[key]

        tool.destroyed.connect(forget)

    def _output_imagetool_target(self, key: str) -> str | QtWidgets.QWidget | None:
        manager, parent_uid = self._managed_output_imagetool_parent()
        target = self._standalone_outputs.get(key)
        if target is not None and not qt_is_valid(target):
            del self._standalone_outputs[key]
            target = None
        if manager is None or parent_uid is None:
            return target
        if target is not None:
            del self._standalone_outputs[key]
            target.close()
            target.deleteLater()
        # Hidden and promoted results can be available before their widgets.
        return manager._tool_graph.output_target(parent_uid, key)

    def current_provenance_spec(
        self, *, flush_deferred_restore: bool = True
    ) -> ToolProvenanceSpec | None:
        """Return replay provenance for the main copy-code action.

        Set ``COPY_PROVENANCE`` for the common declarative script-based case. Override
        this method only when the tool needs custom behavior beyond
        ``ToolScriptProvenanceDefinition``. This describes the main tool action, not
        any manager-tracked child ImageTool outputs declared in ``IMAGE_TOOL_OUTPUTS``.

        Parameters
        ----------
        flush_deferred_restore
            Whether to materialize optional restored work before building provenance.
            Keep the default for user-facing copy/export paths. Manager metadata scans
            may pass ``False`` so dependency checks do not slow down workspace loading.
        """
        return self._resolve_script_provenance(
            self.COPY_PROVENANCE,
            flush_deferred_restore=flush_deferred_restore,
        )

    def _call_script_provenance_method(
        self,
        method_name: str,
        *,
        primary_input: str | None,
        data: xr.DataArray | None,
    ) -> typing.Any:
        return getattr(self, method_name)(primary_input=primary_input, data=data)

    def _declared_active_name(
        self,
        definition: ToolScriptProvenanceDefinition,
        *,
        primary_input: str | None,
        data: xr.DataArray | None,
    ) -> str | None:
        if definition.active_name_method is None:
            return definition.active_name
        return typing.cast(
            "str | None",
            self._call_script_provenance_method(
                definition.active_name_method, primary_input=primary_input, data=data
            ),
        )

    def _declared_operations(
        self, method: str, *, primary_input: str | None, data: xr.DataArray | None
    ) -> tuple[ToolProvenanceOperation, ...]:
        from erlab._provenance._model import ToolProvenanceOperation

        operations = self._call_script_provenance_method(
            method, primary_input=primary_input, data=data
        )
        if operations is None:
            return ()
        if isinstance(operations, ToolProvenanceOperation):
            return (operations,)
        return tuple(operations)

    def _build_script_provenance(
        self,
        definition: ToolScriptProvenanceDefinition,
        *,
        data: xr.DataArray | None,
        script_inputs: Sequence[ScriptInput] = (),
        primary_input: str | None = None,
    ) -> ToolProvenanceSpec | None:
        from erlab._provenance._model import script
        from erlab._provenance._operations import ScriptCodeOperation

        operations: tuple[
            ToolProvenanceOperation,
            ...,
        ]
        if definition.operations_method is None:
            label = definition.label
            if definition.label_method is not None:
                label = typing.cast(
                    "str | None",
                    self._call_script_provenance_method(
                        definition.label_method,
                        primary_input=primary_input,
                        data=data,
                    ),
                )
            expression = typing.cast(
                "str | None",
                self._call_script_provenance_method(
                    typing.cast("str", definition.expression_method),
                    primary_input=primary_input,
                    data=data,
                ),
            )
            raw_assign: typing.Any = definition.assign
            if definition.assign_method is not None:
                raw_assign = self._call_script_provenance_method(
                    definition.assign_method,
                    primary_input=primary_input,
                    data=data,
                )
            if not label or not expression or raw_assign is None:
                return None
            expression = _validate_script_expression(
                expression,
                field_name=typing.cast("str", definition.expression_method),
            )
            if not expression:
                return None
            assign = _normalize_script_assign(raw_assign, field_name="assign")
            if assign is None:
                return None
            prelude = definition.prelude
            if definition.prelude_method is not None:
                prelude = typing.cast(
                    "str | None",
                    self._call_script_provenance_method(
                        definition.prelude_method,
                        primary_input=primary_input,
                        data=data,
                    ),
                )
                if prelude is None:
                    return None
            if prelude is not None:
                prelude = _validate_script_prelude(
                    prelude,
                    field_name=(
                        definition.prelude_method
                        if definition.prelude_method is not None
                        else "prelude"
                    ),
                )
            active_name = self._declared_active_name(
                definition, primary_input=primary_input, data=data
            )
            if active_name is None and len(assign) == 1:
                active_name = assign[0]
            elif active_name is not None:
                active_name = _validate_script_identifier(
                    active_name,
                    field_name="active_name",
                )
                if len(assign) == 1 and active_name != assign[0]:
                    raise ValueError(
                        "single-target `assign` must match `active_name` when both "
                        "are defined"
                    )
                if len(assign) > 1 and active_name not in assign:
                    raise ValueError(
                        "tuple `assign` must include `active_name` when both are "
                        "defined"
                    )
            if active_name is None and len(assign) > 1:
                raise ValueError("tuple `assign` must define `active_name`")
            code = _script_assignment_code(assign, expression)
            if prelude:
                code = f"{prelude}\n{code}"
            operations = (
                ScriptCodeOperation(
                    label=label,
                    code=code,
                ),
            )
        else:
            operations = self._declared_operations(
                definition.operations_method, primary_input=primary_input, data=data
            )
            if not operations:
                return None
            active_name = self._declared_active_name(
                definition, primary_input=primary_input, data=data
            )
            if active_name is None and primary_input is not None:
                active_name = primary_input

        operations = tuple(
            operation.model_copy(update={"uses_implicit_framework_imports": True})
            if isinstance(operation, ScriptCodeOperation)
            else operation
            for operation in operations
        )

        seed_code = definition.seed_code
        if definition.seed_code_method is not None:
            seed_code = typing.cast(
                "str | None",
                self._call_script_provenance_method(
                    definition.seed_code_method,
                    primary_input=primary_input,
                    data=data,
                ),
            )
        if (
            seed_code is None
            and script_inputs
            and definition.operations_method is not None
            and active_name is not None
            and primary_input is not None
            and active_name != primary_input
        ):
            seed_code = f"{active_name} = {primary_input}"

        return script(
            *operations,
            start_label=definition.start_label,
            seed_code=seed_code,
            active_name=active_name,
            script_inputs=script_inputs,
        )

    def _resolve_script_provenance(
        self,
        definition: ToolScriptProvenanceDefinition | None,
        *,
        data: xr.DataArray | None = None,
        flush_deferred_restore: bool = True,
    ) -> ToolProvenanceSpec | None:
        if flush_deferred_restore and not self._flushing_restore_work:
            self._flush_restore_work()
        if definition is None:
            return None
        return self._build_script_provenance(
            definition,
            data=data,
            script_inputs=self.script_inputs,
            primary_input=self.primary_input,
        )

    def output_imagetool_data(self, output_id: str | enum.Enum) -> xr.DataArray | None:
        """Return the current data for a manager-tracked output declared in the class.

        Subclasses should declare outputs in ``IMAGE_TOOL_OUTPUTS`` instead of
        overriding this method directly. Read a managed result from its graph
        revision. For other outputs, call the declared data method.
        """
        key, definition = self._image_output_definition(output_id)
        if definition.result_key is not None and self._input_owner is not None:
            return self._recorded_preview_data(
                key if definition.additional_result else None
            )
        self._flush_restore_work()
        data = typing.cast(
            "Callable[[], xr.DataArray | None]",
            getattr(self, definition.data_method),
        )()
        if data is not None and definition.result_key is not None:
            return self._data_view(data)
        return data

    def output_imagetool_provenance(
        self, output_id: str | enum.Enum, data: xr.DataArray
    ) -> ToolProvenanceSpec | None:
        """Return replay provenance for a manager-tracked output declared in the class.

        Subclasses should declare outputs in ``IMAGE_TOOL_OUTPUTS`` instead of
        overriding this method directly. The base implementation resolves
        ``output_id`` against that mapping, flushes any deferred restored work, and
        resolves the declared provenance definition.
        """
        self._flush_restore_work()
        _, definition = self._image_output_definition(output_id)
        return self._resolve_script_provenance(definition.provenance, data=data)

    def detached_output_imagetool_provenance(
        self,
        data: xr.DataArray,
        *,
        source: QtCore.QObject | None = None,
    ) -> ToolProvenanceSpec | None:
        """Return replay provenance for an unbound ImageTool opened from this tool.

        Override this only when an unbound ImageTool should display different replay
        provenance from `current_provenance_spec()`. A caller that opens an ImageTool
        directly must pass the returned spec to `_launch_detached_output_imagetool()`;
        that helper does not invoke this hook implicitly. Standalone and managed
        detached launches both preserve a supplied spec, so this hook must stay free
        of blocking side effects such as warning dialogs.
        """
        del data, source
        return self.current_provenance_spec()

    @classmethod
    def _uses_graph(cls) -> bool:
        """Distinguish an accepted run from a tool with only output callbacks."""
        return cls._graph_preview is not ToolWindow._graph_preview or bool(
            cls._result_definitions()
        )

    def _accepted_result_settings(self) -> ExecutionSettings:
        """Return the execution settings captured when the tool computed its results."""
        from erlab._provenance._settings import ExecutionSettings

        return ExecutionSettings()

    def _make_refit_control(
        self, parent: QtWidgets.QWidget | None = None
    ) -> QtWidgets.QCheckBox:
        check = QtWidgets.QCheckBox("Refit after update", parent)
        self._refit_control = check
        check.toggled.connect(self._set_refit_on_update)
        return check

    @QtCore.Slot(bool)
    def _set_refit_on_update(self, enabled: bool) -> None:
        # Undo and Redo can restore the control with its signals blocked.
        if (owner := self._input_owner) is not None:
            owner.graph.set_recalculate(owner.uid, enabled=enabled)
        if self._refit_control is not None:
            self._refit_control.setChecked(enabled)

    def _can_recalculate(self) -> bool:
        """Check whether an input update can supply the requested result."""
        if (owner := self._input_owner) is not None:
            return owner.graph.recalculate_on_update(owner.uid)
        return self._refit_control is None or self._refit_control.isChecked()

    def _output_needs_calculation(self, output_id: str) -> bool:
        """Check for a missing accepted array without running deferred work."""
        if self._pending_input_transaction is not None or self._deferred_restore_work:
            return False
        definition = self._image_output_definitions().get(output_id)
        return (
            definition is not None
            and definition.result_key is not None
            and not self._accepted_result_items()
        )

    def _accepted_result_items(self) -> dict[str, xr.DataArray]:
        """Read a completed calculation without flushing deferred plots or fits."""
        definitions = self._result_definitions()
        items = {}
        for key, (_, definition) in definitions.items():
            data = getattr(self, definition.data_method)()
            if data is not None:
                if not isinstance(data, xr.DataArray):
                    raise TypeError(f"Accepted result {key!r} must be a DataArray")
                items[key] = data
        if items and items.keys() != definitions.keys():
            raise ValueError("The tool has an incomplete set of accepted results")
        return items

    def _install_graph_preview(
        self, preview: EvaluatedPreview, undo: contextlib.ExitStack
    ) -> None:
        """Install a result computed from the recorded operations during Refresh."""
        raise NotImplementedError

    def _fit_curve_preview(self, result: xr.Dataset | None) -> _ToolPreview | None:
        """Retain the fitted curve and its report even without a named view."""
        if result is None:
            return None
        return _ToolPreview(
            data=result.modelfit_best_fit,
            settings=self._accepted_result_settings(),
            operations=(),
            report=self._calculation_report(),
        )

    def _calculation_report(self) -> xr.Dataset | None:
        """Supply the report once, when accepting a completed calculation."""
        return None

    def _recorded_report(self) -> xr.Dataset | None:
        """Read the last complete run, including during a pending refit."""
        if (owner := self._input_owner) is not None:
            return owner.graph.tool_report(owner.uid)
        pending = self._pending_input_transaction
        if pending is not None and pending.previous is not None:
            return pending.previous.report
        return self._calculation_report()

    def _recorded_preview_data(
        self, output_id: str | None = None
    ) -> xr.DataArray | None:
        """Read an accepted array without asking the editor to recompute it."""
        attached = self._managed_calculation
        if attached is None:
            return None
        key = attached.graph.tool_result_revisions(attached.uid).get(output_id)
        return None if key is None else attached.graph.data(key)

    def _graph_preview(self) -> _ToolPreview | None:
        """Return the accepted arrays and operations without generating a script."""
        items = self._accepted_result_items()
        if not items:
            return None
        outputs = {}
        setup = None
        for key, (output_id, definition) in self._result_definitions().items():
            data = items[key]
            declaration = definition.provenance
            steps = (
                ()
                if declaration is None or declaration.operations_method is None
                else self._declared_operations(
                    declaration.operations_method,
                    primary_input=self.primary_input,
                    data=data,
                )
            )
            inputs = (steps[:-1], steps[-1].input_slots()) if steps else ()
            if setup is not None and inputs != setup:
                raise ValueError("Tool results must share their input operations")
            setup = inputs
            name = (
                None
                if declaration is None or not steps
                else self._declared_active_name(
                    declaration, primary_input=self.primary_input, data=data
                )
            )
            if output_id is None:
                primary = data
                operations = steps
                alias = name
            else:
                outputs[output_id] = (data, steps[-1] if steps else None, name)
        return _ToolPreview(
            data=primary,
            settings=self._accepted_result_settings(),
            operations=operations,
            retain=True,
            outputs=outputs,
            output_alias=alias,
        )

    def _graph_output_name(self, output_id: str) -> str | None:
        """Return a specific variable name for a calculated output."""
        return None

    def _graph_output_operations(
        self, output_id: str
    ) -> tuple[ToolProvenanceOperation, ...] | None:
        """Return steps that track editor settings, or None for a fixed view."""
        return None

    def _graph_output_inputs(self, output_id: str) -> Mapping[str, str]:
        """Map additional operation inputs to the editor's named input arrays."""
        return {}

    def _graph_output_step(self, output_id: str) -> ToolProvenanceOperation:
        """Open the accepted array directly unless the tool selects a subset."""
        from erlab._provenance._model import _SourceViewOperation

        _, definition = self._image_output_definition(output_id)
        if definition.result_key is None:
            raise ValueError("A view of a result needs an explicit operation")
        return _SourceViewOperation(source_kind="full_data")

    @property
    def _replay_store(self) -> ReplayStore | None:
        attached = self._managed_calculation
        return None if attached is None else attached.replay_store

    def _copy_provenance_code(
        self,
        spec: ToolProvenanceSpec | None,
    ) -> str:
        code = (
            None if spec is None else spec.display_code(input_store=self._replay_store)
        )
        if not code:
            return ""
        return copy_to_clipboard(code)

    @QtCore.Slot()
    def copy_code(self) -> str:
        """Copy the current tool provenance code to the clipboard."""
        return self._copy_provenance_code(
            self._resolve_script_provenance(
                self.COPY_PROVENANCE,
            )
        )

    @typing.final
    def _notify_output_settings_changed(
        self, output_id: str, edit: ToolOutputEdit
    ) -> None:
        """Submit a setting edit synchronously, before any deferred preview work."""
        if self._restoring_from_dataset or self._flushing_restore_work:
            return
        output_id, _ = self._image_output_definition(output_id)
        if not self._source_refreshing and self._managed_output_edit is not None:
            self._managed_output_edit(output_id, edit)
        self.sigStateChanged.emit()
        self.sigInfoChanged.emit()

    @typing.final
    def _publish_accepted_data(self, request: ToolRequest | None = None) -> None:
        # A listener may save or edit the tool from either public signal.
        # Supply this run to the graph before notifying those listeners.
        if self._managed_calculation is not None:
            if request is None:
                raise ValueError("A managed calculation needs a graph request")
            try:
                self._managed_calculation.publish(self._graph_preview(), request)
            except Exception:
                self._abort_calculation(request)
                raise
        self.sigDataChanged.emit()

    @contextlib.contextmanager
    def _install_calculation(
        self, request: ToolRequest | None
    ) -> Iterator[contextlib.ExitStack]:
        """Keep editor changes reversible until the graph accepts this run."""
        if (
            not self._restoring_from_dataset
            and not self._flushing_restore_work
            and not self._request_current(request)
        ):
            raise ValueError("A managed calculation needs a current graph request")
        try:
            with contextlib.ExitStack() as undo:
                with (
                    QtCore.QSignalBlocker(self)
                    if request is not None
                    else contextlib.nullcontext()
                ):
                    yield undo
                if self._source_refresh_deferred:
                    self._finish_source_refresh(request)
                else:
                    self._notify_data_changed(request=request)
                undo.pop_all()
        except Exception:
            if self._source_refresh_deferred:
                self.abort_source_refresh()
            else:
                self._abort_calculation(request)
            raise

    @typing.final
    def _notify_data_changed(self, *, request: ToolRequest | None = None) -> None:
        """Report new input data or a completed or discarded calculation."""
        if (
            self._managed_calculation is not None
            and self._pending_input_transaction is not None
        ):
            return
        if not (
            self._source_refreshing
            or self._source_refresh_deferred
            or self._restoring_from_dataset
            or self._flushing_restore_work
        ):
            self._publish_accepted_data(request)
        self.sigInfoChanged.emit()

    def _prompt_existing_output_imagetool(
        self,
    ) -> typing.Literal["update", "new", "cancel"]:
        msg_box = QtWidgets.QMessageBox(self)
        msg_box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        msg_box.setWindowTitle("ImageTool output already open")
        msg_box.setText("An ImageTool opened from this action is already available.")
        msg_box.setInformativeText(
            "Update the existing child ImageTool, open a new child ImageTool, "
            "or cancel."
        )
        update_button = msg_box.addButton(
            "Update Existing", QtWidgets.QMessageBox.ButtonRole.AcceptRole
        )
        new_button = msg_box.addButton(
            "Open New", QtWidgets.QMessageBox.ButtonRole.ActionRole
        )
        cancel_button = msg_box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        msg_box.setDefaultButton(typing.cast("QtWidgets.QPushButton", update_button))
        msg_box.setEscapeButton(cancel_button)
        msg_box.exec()

        clicked = msg_box.clickedButton()
        if clicked is update_button:
            return "update"
        if clicked is new_button:
            return "new"
        return "cancel"

    def _launch_output_imagetool(
        self,
        data: xr.DataArray | None = None,
        *,
        output_id: str | enum.Enum,
        prompt_on_reuse: bool = True,
    ) -> erlab.interactive.imagetool.ImageTool | None:
        """Open or refresh a declared output by its stable ID.

        Only tools that supply a callback without an accepted run can pass
        the array directly. A recorded calculation supplies its own data.
        """
        output_id, definition = self._image_output_definition(output_id)
        native = self._uses_graph()
        if native and data is not None:
            raise ValueError(
                "Open an accepted result by output_id without passing data"
            )
        manager, parent_uid = self._managed_output_imagetool_parent()
        spec = None
        if manager is None or parent_uid is None or not native:
            if data is None:
                data = self.output_imagetool_data(output_id)
            if data is None:
                return None
            spec = self.output_imagetool_provenance(output_id, data)
            if manager is None or parent_uid is None:
                return self._open_standalone_output(data, spec, output_id)
        else:
            results = manager._operations.graph.tool_result_revisions(parent_uid)
            if not results or (
                definition.additional_result and output_id not in results
            ):
                return None

        target = self._output_imagetool_target(output_id)
        existing = None
        if isinstance(target, str):
            action = (
                self._prompt_existing_output_imagetool()
                if prompt_on_reuse
                else "update"
            )
            if action == "cancel":
                return None
            if action == "update":
                existing = target
        try:
            if data is None:
                uid = manager._operations.submit_tool_output(
                    parent_uid, output_id, existing
                )
            else:
                uid = manager._child_node(parent_uid).open_callback_output(
                    output_id, existing, data, spec
                )
        except Exception as exc:
            self._show_output_error(exc)
            return None
        tool = manager.get_imagetool(uid)
        if existing is not None:
            manager._node_for_target(uid).show()
        return tool

    def _launch_detached_output_imagetool(
        self,
        data: xr.DataArray,
        *,
        provenance_spec: (ToolProvenanceSpec | None) = None,
    ) -> erlab.interactive.imagetool.ImageTool | None:
        """Open a new unbound ImageTool from this tool.

        Managed tools create a fresh independent top-level manager window with
        detached replay provenance when the caller provides it. Standalone tools create
        a fresh standalone ImageTool window. To use the tool's detached-output
        provenance hook, call it explicitly and pass its result as ``provenance_spec``.
        """
        self._flush_restore_work()
        manager, parent_uid = self._managed_output_imagetool_parent()
        if manager is None or parent_uid is None:
            return self._open_standalone_output(data, provenance_spec)
        tool = erlab.interactive.itool(data, manager=False, execute=False)
        if not isinstance(tool, erlab.interactive.imagetool.ImageTool):
            return None
        manager.add_imagetool(
            tool,
            show=True,
            activate=True,
            provenance_spec=provenance_spec,
            source_spec=None,
            source_auto_update=False,
            source_state="fresh",
        )
        return tool

    def _open_standalone_output(
        self,
        data: xr.DataArray,
        provenance_spec: ToolProvenanceSpec | None,
        output_id: str | None = None,
    ) -> erlab.interactive.imagetool.ImageTool | None:
        manifest = self._current_code_trust_manifest()
        trust = (
            new_document_trust()
            if manifest is None
            or self._issue_code_execution_capability(manifest.entries) is not None
            else external_document_trust(manifest)
        )
        if output_id is not None:
            existing = self._output_imagetool_target(output_id)
            if isinstance(existing, erlab.interactive.imagetool.ImageTool):
                existing.set_provenance_spec(provenance_spec, _code_trust=trust)
                existing.slicer_area.replace_source_data(data)
                activate_window(existing)
                return existing
            if isinstance(existing, QtWidgets.QWidget):
                existing.close()
                existing.deleteLater()
        tool = erlab.interactive.itool(data, manager=False, execute=False)
        if not isinstance(tool, erlab.interactive.imagetool.ImageTool):
            return None
        tool.set_provenance_spec(provenance_spec, _code_trust=trust)
        tool.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        if output_id is not None:
            self._track_standalone_output(output_id, tool)
        activate_window(tool)
        return tool

    def _show_output_error(self, error: Exception) -> None:
        MessageDialog.critical(
            self,
            "Cannot Open Result",
            str(error),
            "Check the tool input and calculation settings, then try again.",
        )

    @property
    def tool_status(self) -> M:
        raise NotImplementedError(
            "Subclasses of ToolWindow must implement the tool_status property."
        )

    @tool_status.setter
    def tool_status(self, status: M) -> None:
        raise NotImplementedError(
            "Subclasses of ToolWindow must implement the tool_status property."
        )

    @property
    def tool_data(self) -> xr.DataArray:
        raise NotImplementedError(
            "Subclasses of ToolWindow must implement the tool_data property."
        )

    def _data_view(self, data: xr.DataArray) -> xr.DataArray:
        """Expose arrays without sharing mutable xarray objects with callers."""
        if not self._uses_graph():
            return data
        from erlab._provenance._checkpoint import protected_data

        return protected_data(data)

    @property
    def _input_owner(self) -> _ManagedCalculation | None:
        attached = self._managed_calculation
        if attached is not None and attached.graph.owns_inputs(attached.uid):
            return attached
        return None

    def _use_graph_inputs(self, *, restored: bool) -> None:
        """Release the standalone declarations once the graph owns the inputs."""
        if self._input_owner is not None:
            if restored:
                # Loading or copying a window can allocate writable arrays.
                self._bind_calculation_inputs(
                    {
                        name: self._data_view(data)
                        for name, data in self._calculation_inputs().items()
                    }
                )
            self._script_inputs = ()
            self._primary_input = None
            self._set_input_resolver(None)
            if self._refit_control is not None:
                with QtCore.QSignalBlocker(self._refit_control):
                    self._refit_control.setChecked(self._can_recalculate())
            self._refresh_source_status_widget()

    @property
    def script_inputs(self) -> tuple[ScriptInput, ...]:
        """Return the fixed named inputs consumed by this tool."""
        attached = self._managed_calculation
        if attached is not None and (
            inputs := attached.graph.tracked_inputs(attached.uid)
        ):
            from erlab._provenance._document import tool_input_descriptions

            return tool_input_descriptions(inputs)[0]
        return tuple(item.model_copy(deep=True) for item in self._script_inputs)

    def _input_state(self) -> _ToolInputState:
        return _ToolInputState(
            self.script_inputs, self.primary_input, self._pending_input_transaction
        ).map_inputs(lambda item: item.model_copy(deep=True))

    def _restore_input_state(self, state: _ToolInputState) -> None:
        if self._input_state() == state:
            return
        copied = state.map_inputs(lambda item: item.model_copy(deep=True))
        with self._coalesce_provenance_changes():
            self._script_inputs = copied.script_inputs
            self._primary_input = copied.primary_input
            self._pending_input_transaction = copied.pending
            self._notify_provenance_changed()

    @property
    def active_script_inputs(self) -> tuple[ScriptInput, ...]:
        """Return accepted inputs and inputs held by an active refresh."""
        return self._input_state().active_script_inputs

    def _calculation_request(
        self, *, execution: ExecutionSettings | None = None
    ) -> ToolRequest | None:
        """Capture a worker's operands before the worker starts."""
        attached = self._managed_calculation
        if attached is None or attached.uid not in attached.graph:
            return None
        pending = self._pending_input_transaction
        if pending is not None:
            return pending.request
        return attached.graph.tool_request(attached.uid, execution=execution)

    def _request_current(self, request: ToolRequest | None) -> bool:
        if request is None:
            return self._managed_calculation is None
        return (
            self._managed_calculation is not None
            and self._managed_calculation.graph.request_current(request)
        )

    def _abort_calculation(self, request: ToolRequest | None) -> None:
        if request is not None and self._managed_calculation is not None:
            self._managed_calculation.graph.abort_tool(request)

    def _pending_inputs_current(self) -> bool:
        pending = self._pending_input_transaction
        return pending is None or self._request_current(pending.request)

    def _retain_before_input_change(
        self,
        status: M,
        rollback: Callable[[], None],
        *,
        current: bool = True,
    ) -> None:
        """Keep the accepted scan until the graph commits the replacement."""
        pending = self._pending_input_transaction
        if pending is None:
            return
        self._flush_pending_history_changes()
        previous, following = self._prev_states.copy(), self._next_states.copy()

        def restore() -> None:
            restoring = self._restoring_from_dataset
            self._restoring_from_dataset = True
            try:
                rollback()
                self._prev_states, self._next_states = previous, following
                self._update_history_actions()
            finally:
                self._restoring_from_dataset = restoring

        # A managed result remains in the graph until the new run commits.
        report = None if pending.request is not None else self._calculation_report()
        accepted = _AcceptedCalculation(
            self._persistence_data_items(), status, report, restore, current
        )
        self._pending_input_transaction = replace(pending, previous=accepted)

    def _discard_input_transaction(
        self, *, accepted: bool = False, resume_pending: bool = True
    ) -> None:
        transaction = self._pending_input_transaction
        self._pending_input_transaction = None
        self._source_refresh_deferred = False
        if accepted or transaction is None:
            return
        try:
            if transaction.previous is not None:
                with QtCore.QSignalBlocker(self):
                    transaction.previous.restore()
        finally:
            if (
                transaction.request is not None
                and self._managed_calculation is not None
            ):
                self._managed_calculation.graph.abort_tool(
                    transaction.request, resume_pending=resume_pending
                )

    @property
    def primary_input(self) -> str | None:
        """Return the input used as the primary tool data source."""
        if (attached := self._input_owner) is not None:
            return attached.graph.primary_input_name(attached.uid)
        return self._primary_input

    @property
    def source_state(self) -> typing.Literal["fresh", "stale", "unavailable"]:
        """Return whether the bound ImageTool source is fresh, stale, or unavailable."""
        if (attached := self._input_owner) is not None:
            return attached.graph.source_state(attached.uid)
        return self._source_state

    @property
    def source_auto_update(self) -> bool:
        """Return whether compatible source changes should be applied automatically."""
        if (attached := self._input_owner) is not None:
            return attached.graph.auto_enabled(attached.uid)
        return self._source_auto_update

    @property
    def source_status_text(self) -> str:
        """Return the status label shown for source bindings that need attention."""
        if self.primary_input is None:
            return ""
        if self.source_state == "stale":
            return "Update Available"
        if self.source_state == "unavailable":
            return "Update Unavailable"
        if self.source_auto_update:
            return "Automatic Updates Enabled"
        return ""

    def set_script_inputs(
        self,
        script_inputs: Sequence[ScriptInput],
        *,
        primary_input: str | None = None,
        auto_update: bool = False,
        state: typing.Literal["fresh", "stale", "unavailable"] = "fresh",
    ) -> None:
        """Set the fixed named input bindings for this tool."""
        from erlab._provenance._model import ScriptInput

        provided = tuple(script_inputs)
        if any(not isinstance(item, ScriptInput) for item in provided):
            raise TypeError("script_inputs must contain ScriptInput values")
        normalized = tuple(item.model_copy(deep=True) for item in provided)
        names = tuple(item.name for item in normalized)
        if len(set(names)) != len(names):
            raise ValueError("script input names must be unique")
        if normalized and primary_input is None:
            raise ValueError("script inputs require an explicit primary_input")
        current = self.script_inputs
        if current:
            current_signature = tuple(
                (item.name, item.data_role, item.source_spec) for item in current
            )
            new_signature = tuple(
                (item.name, item.data_role, item.source_spec) for item in normalized
            )
            if (
                new_signature != current_signature
                or primary_input != self.primary_input
            ):
                raise ValueError(
                    "script input names, roles, transforms, order, and primary input "
                    "are fixed"
                )
        if normalized:
            if primary_input not in names:
                raise ValueError("primary_input must name a script input")
        elif primary_input is not None:
            raise ValueError("primary_input requires at least one script input")

        if (attached := self._input_owner) is not None:
            if normalized != current:
                raise ValueError(
                    "A managed tool must accept new inputs with its result"
                )
            if state != "fresh":
                attached.graph.set_checkpoint_stale(
                    attached.uid, stale=True, unavailable=state == "unavailable"
                )
            self._set_source_auto_update(auto_update)
            return

        # Restoring the accepted inputs can still discard a pending result.
        changed = (
            self._pending_input_transaction is not None
            or normalized != self._script_inputs
            or primary_input != self._primary_input
        )
        self._discard_input_transaction()
        self._source_refresh_rerun_requested = False
        with self._coalesce_provenance_changes():
            self._script_inputs = normalized
            self._primary_input = primary_input
            self._source_auto_update = bool(auto_update)
            if changed:
                self._notify_provenance_changed()
        previous = self._source_state
        self._set_source_state(state if normalized else "fresh")
        if self._source_state != previous:
            self._sigInputStateChanged.emit(self._source_state)

    def _set_input_resolver(
        self,
        resolver: Callable[
            [], tuple[Mapping[str, xr.DataArray], tuple[ScriptInput, ...]]
        ]
        | None,
        *,
        provenance_context: (
            Callable[
                [Callable[[ToolProvenanceSpec], ToolProvenanceSpec]],
                contextlib.AbstractContextManager[None],
            ]
            | None
        ) = None,
    ) -> None:
        """Set the standalone owner callback that resolves all current inputs."""
        self._input_resolver = resolver
        self._input_provenance_context = provenance_context

    def _set_managed_source_update_dialog(
        self, callback: Callable[..., int] | None
    ) -> None:
        """Set the manager-owned source update dialog callback."""
        self._managed_source_update_dialog = callback

    def _set_managed_source_reload(
        self,
        callback: Callable[[], bool] | None,
        available: Callable[[], bool] | None = None,
        unavailable_reason: Callable[[], str | None] | None = None,
    ) -> None:
        """Set the manager-owned reload callback for this tool source."""
        self._managed_source_reload = callback
        self._managed_source_reload_available = available
        self._managed_source_reload_unavailable_reason = unavailable_reason
        if not qt_is_valid(self.reload_data_action):
            return
        relevant = callback is not None
        self.reload_data_action.setVisible(relevant)
        self.reload_data_action.setEnabled(relevant)
        if qt_is_valid(self._tool_file_menu):
            menu_action = self._tool_file_menu.menuAction()
            if menu_action is not None and qt_is_valid(menu_action):
                menu_action.setVisible(relevant)

    def _set_managed_secondary_window_callback(
        self, callback: Callable[[QtWidgets.QWidget], None] | None
    ) -> None:
        """Set the manager-owned callback for secondary tool windows."""
        self._managed_secondary_window_callback = callback

    def _set_managed_reveal_callback(self, callback: Callable[[], bool] | None) -> None:
        """Set the manager-owned callback that reveals this window's row."""
        self._managed_reveal_callback = callback
        if not qt_is_valid(self):  # pragma: no cover
            # Deleted Qt wrappers are binding-dependent during manager teardown.
            return
        available = callback is not None
        if qt_is_valid(self.reveal_in_manager_action):  # pragma: no branch
            self.reveal_in_manager_action.setVisible(available)
        if qt_is_valid(self._tool_window_menu):  # pragma: no branch
            menu_action = self._tool_window_menu.menuAction()
            if menu_action is not None and qt_is_valid(
                menu_action
            ):  # pragma: no branch
                menu_action.setVisible(available)

    @QtCore.Slot()
    def _reveal_in_manager(self) -> None:
        callback = self._managed_reveal_callback
        if callback is not None:
            callback()

    def _configure_managed_secondary_window(self, window: QtWidgets.QWidget) -> None:
        """Apply manager-owned behavior to a secondary tool window."""
        if self._managed_secondary_window_callback is not None:
            self._managed_secondary_window_callback(window)

    def _managed_secondary_windows(
        self,
    ) -> tuple[tuple[QtWidgets.QWidget, str], ...]:
        """Return secondary managed windows with their base titles."""
        return ()

    def _source_reloadable(self) -> bool:
        if self._managed_source_reload is None:
            return False
        if self._managed_source_reload_available is None:
            return True
        try:
            return self._managed_source_reload_available()
        except Exception:
            return False

    def _source_reload_unavailable_reason(self) -> str:
        if self._managed_source_reload is None:
            return (
                "This tool does not have a recorded reload source. Reopen or "
                "recreate it from reloadable ImageTool data to enable reload."
            )
        if self._managed_source_reload_unavailable_reason is not None:
            try:
                reason = self._managed_source_reload_unavailable_reason()
            except Exception:
                reason = None
            if reason:
                return reason
        return (
            "This tool cannot reload because its source chain has no reloadable "
            "ImageTool. Restore or reopen the source data, then try again."
        )

    @QtCore.Slot()
    def _refresh_reload_tooltip(self) -> str | None:
        # Resolving the source chain requires a fully installed workspace graph.
        reason = (
            None
            if self._source_reloadable()
            else self._source_reload_unavailable_reason()
        )
        self.reload_data_action.setToolTip(
            reason or "Reload data from its saved files, parent, or inputs"
        )
        return reason

    def _finish_source_refresh(self, request: ToolRequest | None) -> None:
        if request is None:
            self.finalize_source_refresh()
            return
        transaction = self._pending_input_transaction
        if transaction is None or transaction.request is not request:
            return
        if not self._request_current(request):
            self.abort_source_refresh()
            return
        with transaction.publication_context(), self._coalesce_provenance_changes():
            try:
                self._publish_accepted_data(request)
            except Exception:
                self.abort_source_refresh()
                raise
            self._refresh_source_status_widget()
            self._notify_provenance_changed()
            self.sigInfoChanged.emit()

    def finalize_source_refresh(self) -> None:
        """Complete a callback tool's deferred input update."""
        if self._managed_calculation is not None:
            # Only the worker with the pending graph request can complete it.
            return
        rerun_requested = self._source_refresh_rerun_requested
        self._source_refresh_rerun_requested = False
        transaction = self._pending_input_transaction
        with (
            transaction.publication_context()
            if transaction is not None
            else contextlib.nullcontext(),
            self._input_provenance_change(transaction.script_inputs)
            if transaction is not None
            else contextlib.nullcontext(),
            self._coalesce_provenance_changes(),
        ):
            if transaction is not None:
                try:
                    if transaction.commit is not None:
                        transaction.commit()
                except Exception:
                    self.abort_source_refresh()
                    raise
                with self._provenance_mutation(
                    changed=transaction.script_inputs != self._script_inputs
                ):
                    self._script_inputs = transaction.script_inputs
            self._discard_input_transaction(accepted=True)
            state: typing.Literal["stale", "fresh"] = (
                "stale" if rerun_requested and not self._source_auto_update else "fresh"
            )
            self._set_source_state(state)
            self._publish_accepted_data()
        if rerun_requested and self._source_auto_update:
            single_shot(self, 0, self._rerun_source_refresh)

    def _rerun_source_refresh(self) -> None:
        """Apply a queued standalone refresh after terminal callback cleanup."""
        if self._source_refreshing or self._source_refresh_deferred:
            return
        if not self._source_auto_update:
            self._set_source_state("stale")
            return
        self._update_from_input_source()

    def _defer_source_refresh(self) -> None:
        """Keep the current input transaction pending until explicit completion."""
        if not self._source_refreshing or self._pending_input_transaction is None:
            raise RuntimeError(
                "source refresh can only be deferred from update_inputs()"
            )
        self._source_refresh_deferred = True

    def abort_source_refresh(self, *, resume_pending: bool = True) -> None:
        """Discard pending inputs and optionally resume queued refreshes.

        Set ``resume_pending=False`` to cancel queued work when the tool closes.
        """
        active = (
            self._pending_input_transaction is not None or self._source_refresh_deferred
        )
        if not active and resume_pending:
            return
        rerun_requested = self._source_refresh_rerun_requested
        self._source_refresh_rerun_requested = False
        self._discard_input_transaction(resume_pending=resume_pending)
        if active:
            self._set_source_state("stale")
        self._sigSourceRefreshAborted.emit(resume_pending)
        if resume_pending and rerun_requested and self._source_auto_update:
            single_shot(self, 0, self._rerun_source_refresh)

    def _set_source_auto_update(self, value: bool) -> None:
        """Update the auto-refresh flag and notify manager-facing UI state."""
        if (attached := self._input_owner) is not None:
            attached.graph.set_auto(attached.uid, enabled=value)
        else:
            self._source_auto_update = bool(value)
        self._refresh_source_status_widget()
        self.sigInfoChanged.emit()

    def _set_source_state(
        self, state: typing.Literal["fresh", "stale", "unavailable"]
    ) -> None:
        """Update the source state, refresh the banner, and emit info changes."""
        if self._input_owner is not None:
            self._refresh_source_status_widget()
            return
        if state != "stale":
            self._discard_input_transaction()
            self._source_refresh_rerun_requested = False
        self._source_state = state
        self._refresh_source_status_widget()
        self.sigInfoChanged.emit()

    def _refresh_source_status_widget(self) -> None:
        """Refresh the inline banner that reports update availability."""
        if self.primary_input is None or (
            self.source_state == "fresh" and not self.source_auto_update
        ):
            self._source_status_bar.hide()
            self._source_status_button.setToolTip("")
            return

        if self.source_state == "stale":
            bgcolor = "#f4c26b"
            fgcolor = "#2d2212"
            tooltip = "Click to review or apply the latest compatible data."
        elif self.source_state == "unavailable":
            bgcolor = "#ef8a8a"
            fgcolor = "#3b1111"
            tooltip = (
                "Click to review why this item cannot update from the current data."
            )
        else:
            bgcolor = "#d8dee4"
            fgcolor = "#24292f"
            tooltip = "Click to configure automatic updates."
        if self.source_auto_update:
            tooltip += " Automatic updates are enabled."
        self._source_status_button.setText(self.source_status_text)
        self._source_status_button.setToolTip(tooltip)
        self._source_status_button.setStyleSheet(
            "QPushButton {"
            f"background-color: {bgcolor};"
            f"color: {fgcolor};"
            "border: 1px solid transparent;"
            "border-radius: 4px;"
            "padding: 4px 8px;"
            "font-weight: 600;"
            "text-align: left;"
            "}"
        )
        self._source_status_bar.show()

    @QtCore.Slot()
    def reload_source_data(self) -> bool:
        """Reload this tool from its managed ImageTool source chain."""
        if (
            self._managed_source_reload is None
            or not qt_is_valid(self.reload_data_action)
            or not self.reload_data_action.isEnabled()
        ):
            return False
        if (reason := self._refresh_reload_tooltip()) is not None:
            _show_reload_unavailable_dialog(self, reason)
            return False
        return self._managed_source_reload()

    def validate_update_inputs(
        self, inputs: Mapping[str, xr.DataArray]
    ) -> Mapping[str, xr.DataArray]:
        """Validate or normalize the complete named input mapping."""
        return dict(inputs)

    def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool | None:
        """Apply validated inputs to a standalone window.

        .. versionchanged:: 3.31.0
            Managed calculations reject direct input changes. Use Refresh to
            update them from the recorded inputs.
        """
        self._require_standalone()
        # A completed standalone run can join a Manager later. Keep its
        # operands independent of any arrays the caller might reuse.
        if self._uses_graph():
            from erlab._provenance._checkpoint import checkpoint_data

            inputs = {key: checkpoint_data(data) for key, data in inputs.items()}
        return self._update_inputs(inputs)

    def _require_standalone(self) -> None:
        if self._managed_calculation is not None:
            raise RuntimeError(
                "Use Refresh or run the managed calculation to replace its data"
            )

    def _update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool | None:
        del inputs
        raise NotImplementedError(
            f"{type(self).__name__} must implement update_inputs() to support "
            "source updates."
        )

    def _cancel_background_work(self, *, timeout_ms: int) -> bool:
        """Stop any running background work before mutating the tool state.

        Subclasses should override this when updates from ImageTool must wait for worker
        shutdown before tearing down widgets or replacing internal state.
        """
        return True

    def _prepare_close(self, *, timeout_ms: int) -> bool:
        """Return whether manager-owned removal can close this tool safely.

        A subclass that rejects close events while work is active must stop that work
        here or return `False`. The method must not close or delete widgets.
        """
        del timeout_ms
        return True

    @staticmethod
    def _wait_for_threadpool(
        threadpool: QtCore.QThreadPool,
        *,
        timeout_ms: int,
        poll_interval_ms: int = 100,
    ) -> bool:
        """Wait for a QThreadPool to quiesce within a bounded timeout."""
        if threadpool.activeThreadCount() == 0:
            return True

        if not hasattr(
            threadpool, "waitForDone"
        ):  # pragma: no cover - Qt 6.8+ has waitForDone
            deadline = time.monotonic() + max(timeout_ms, 0) / 1000
            while threadpool.activeThreadCount() > 0:
                remaining_ms = int((deadline - time.monotonic()) * 1000)
                if remaining_ms <= 0:
                    return False
                QtCore.QThread.msleep(min(poll_interval_ms, remaining_ms))
            return True
        return bool(threadpool.waitForDone(timeout_ms))

    def _apply_inputs(
        self,
        inputs: Mapping[str, xr.DataArray] | ToolRequest,
        refreshed_script_inputs: Sequence[ScriptInput] = (),
        *,
        on_commit: Callable[[], None] | None = None,
        publication_context: Callable[[], contextlib.AbstractContextManager[None]] = (
            contextlib.nullcontext
        ),
    ) -> bool:
        """Validate and apply one complete input transaction."""
        from concurrent.futures import CancelledError

        from erlab._provenance._graph import ToolRequest

        attached = self._managed_calculation
        request = None
        if isinstance(inputs, ToolRequest):
            request = inputs
            if (
                attached is None
                or attached.uid != request.entry_id
                or not request.refresh
                or not attached.graph.request_current(request)
                or refreshed_script_inputs
                or on_commit is not None
            ):
                raise ValueError("Invalid managed calculation request")
            refreshed_inputs: tuple[ScriptInput, ...] = ()
            inputs = attached.graph.request_data(request)
            expected_names = set(inputs)
        else:
            if attached is not None:
                raise RuntimeError("A managed calculation requires a graph request")
            if not self._script_inputs:
                raise RuntimeError("ToolWindow does not define script inputs")
            refreshed_inputs = tuple(
                item.model_copy(deep=True) for item in refreshed_script_inputs
            )
            expected_signature = tuple(
                (item.name, item.data_role, item.source_spec)
                for item in self._script_inputs
            )
            refreshed_signature = tuple(
                (item.name, item.data_role, item.source_spec)
                for item in refreshed_inputs
            )
            expected_names = {name for name, _role, _source in expected_signature}
            if refreshed_signature != expected_signature:
                raise ValueError(
                    "refreshed inputs do not match the fixed input binding"
                )

        def _update(validated: Mapping[str, xr.DataArray]) -> bool | None:
            if not self._request_current(request):
                raise CancelledError("The calculation's inputs changed")
            self._discard_input_transaction()
            self._source_refreshing = True
            self._pending_input_transaction = _ToolInputTransaction(
                refreshed_inputs, on_commit, publication_context, request
            )
            try:
                if request is not None:
                    with QtCore.QSignalBlocker(self):
                        return self._update_inputs(validated)
                return self.update_inputs(validated)
            except Exception:
                self.abort_source_refresh()
                raise
            finally:
                self._source_refreshing = False

        update_complete = self._update_inputs_transaction(
            inputs, expected_names=expected_names, update=_update
        )
        if update_complete is False:
            if not self._source_refresh_deferred:
                self._discard_input_transaction()
                self._source_refresh_rerun_requested = False
            self._set_source_state("stale")
            return False
        self._finish_source_refresh(request)
        return True

    def _update_from_input_source(self) -> bool:
        """Resolve and apply all inputs owned by a standalone source."""
        if self._input_resolver is None:
            return False
        try:
            self._normalize_approved_provenance()
            inputs, refreshed_inputs = self._input_resolver()
            return self._apply_inputs(inputs, refreshed_inputs)
        except Exception:
            logger.exception("Failed to update %s from its inputs", self.tool_name)
            self._set_source_state("unavailable")
            return False

    def handle_input_sources_replaced(self, _source: object = None) -> None:
        """React to replacement of a standalone input producer."""
        if self._input_resolver is None or not self._script_inputs:
            return
        if self._source_refreshing or self._source_refresh_deferred:
            self._source_refresh_rerun_requested = True
            self._set_source_state("stale")
            return
        try:
            self._normalize_approved_provenance()
            inputs, refreshed_inputs = self._input_resolver()
        except Exception:
            self._set_source_state("unavailable")
            return
        if self._source_auto_update:
            try:
                self._apply_inputs(inputs, refreshed_inputs)
            except Exception:
                logger.exception("Failed to auto-update %s inputs", self.tool_name)
                self._set_source_state("unavailable")
            return
        try:
            self.validate_update_inputs(inputs)
        except Exception:
            self._set_source_state("unavailable")
            return
        if self._source_state != "stale":
            self._set_source_state("stale")

    def show_source_update_dialog(
        self, *, parent: QtWidgets.QWidget | None = None
    ) -> int:
        """Show automatic update controls and apply the user's selection."""
        if self._managed_source_update_dialog is not None:
            return self._managed_source_update_dialog(parent=parent)

        if not self._script_inputs:
            return int(QtWidgets.QDialog.DialogCode.Rejected)

        dialog = _ToolSourceUpdateDialog(
            parent if parent is not None else self,
            state=self._source_state,
            auto_update=self._source_auto_update,
        )
        result = dialog.exec()
        if result == int(QtWidgets.QDialog.DialogCode.Accepted):
            self._set_source_auto_update(dialog.auto_update_check.isChecked())
            if dialog.update_requested and self._source_state == "stale":
                self._update_from_input_source()
        return result

    def rebase_source_node_uids(self, uid_map: Mapping[str, str]) -> None:
        """Rebase subclass-owned source-node references after workspace import."""
        del uid_map

    @property
    def preview_imageitem(self) -> pg.ImageItem | None:
        """Get the ImageItem to be used for preview in the ImageTool manager."""
        return None

    @property
    def preview_pixmap(self) -> QtGui.QPixmap | None:
        """Get a rendered preview pixmap for the ImageTool manager."""
        return None

    def _preview_thumbnail_pixmap(self, _size: QtCore.QSize) -> QtGui.QPixmap | None:
        """Get a preview suitable for an internal manager thumbnail.

        Manager-integrated subclasses may override this protected hook to provide a
        cached or cheaper thumbnail. The default preserves the generic
        :attr:`preview_pixmap` preview contract.
        """
        return self.preview_pixmap

    @property
    def info_text(self) -> str:
        """Get the HTML text to be shown in the ImageTool manager."""
        return ""

    @classmethod
    def _qual_name(cls) -> str:
        """Get the full qualified name of the class."""
        return f"{cls.__module__}:{cls.__qualname__}"

    @staticmethod
    def _tool_state_json(status: pydantic.BaseModel, exclude: set[str]) -> str:
        return _model_dump_json(status, exclude=exclude)

    def _saved_tool_attrs(
        self, data_name: Hashable | None, status: pydantic.BaseModel
    ) -> dict:
        self._flush_pending_history_write()
        if data_name is None:
            data_name = _persistence_constants.NONE_TOOL_DATA_NAME
        attrs: dict[str, typing.Any] = {
            "tool_state": self._tool_state_json(
                status,
                set(self._GRAPH_STATE_FIELDS) if self._saving_graph_inputs else set(),
            ),
            "tool_data_name": str(data_name),
            "tool_title": self.windowTitle(),
            "tool_cls_qualname": self._qual_name(),
            "tool_name": self.tool_name,
            "tool_display_name": self._tool_display_name,
            "tool_window_state": _qt_state.qt_window_state_json(self),
            "erlab_version": erlab.__version__,
        }
        view_state = self._plot_state_registry.state_json()
        if view_state is not None:
            attrs["tool_view_state"] = view_state
        # Workspace snapshots include in-memory rollback and branch copies.
        # Only a standalone document needs its own input descriptions.
        if self._save_tool_data_references and self._input_owner is not None:
            return attrs
        attrs.update(
            self._saved_script_input_attrs(self.script_inputs, self.primary_input)
        )
        if self.primary_input is not None:
            attrs[_persistence_constants.TOOL_SOURCE_STATE_ATTR] = self.source_state
            attrs[_persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR] = bool(
                self.source_auto_update
            )
        return attrs

    @staticmethod
    def _canonical_saved_script_inputs(
        script_inputs: Sequence[ScriptInput],
    ) -> tuple[ScriptInput, ...]:
        from erlab._provenance._model import _normalize_legacy_script_input

        return tuple(_normalize_legacy_script_input(item) for item in script_inputs)

    @staticmethod
    def _saved_script_input_attrs(
        script_inputs: Sequence[ScriptInput], primary_input: str | None
    ) -> dict[str, typing.Any]:
        """Encode one canonical saved-input attribute pair."""
        inputs = ToolWindow._canonical_saved_script_inputs(script_inputs)
        if not inputs:
            if primary_input is not None:
                raise ValueError("primary input requires at least one script input")
            return {}
        if primary_input not in {item.name for item in inputs}:
            raise ValueError("primary input must name a script input")
        return {
            _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR: json.dumps(
                [item.model_dump(mode="json") for item in inputs]
            ),
            _persistence_constants.TOOL_PRIMARY_INPUT_ATTR: primary_input,
        }

    def _saved_tool_status(self) -> M:
        """Return the state model to serialize for this tool."""
        return self.tool_status

    @staticmethod
    def _prepare_restored_tool_data_for_constructor(
        data: xr.DataArray, status: M
    ) -> xr.DataArray:
        """Prepare restored primary data before tool construction."""
        del status
        return data

    def _code_trust_payload_entries(self) -> Iterable[CodeTrustEntry]:
        """Return executable opaque-payload entries for the current tool state."""
        return ()

    @classmethod
    def _code_trust_payload_entries_from_saved_dataset(
        cls, ds: xr.Dataset
    ) -> Iterable[CodeTrustEntry] | None:
        """Inspect saved opaque payloads without constructing the tool.

        Return ``None`` when the tool does not provide a saved-payload inspector.
        A tool that overrides an opaque-payload trust hook must also override this
        method so a pending legacy tool can be reviewed without construction.
        """
        del cls, ds
        return None

    def _code_trust_payload_entries_from_dataset(
        self, ds: xr.Dataset
    ) -> Iterable[CodeTrustEntry]:
        """Return executable opaque-payload entries already serialized in ``ds``."""
        saved_entries = type(self)._code_trust_payload_entries_from_saved_dataset(ds)
        if saved_entries is not None:
            return saved_entries
        return self._code_trust_payload_entries()

    @classmethod
    def can_save_and_load(cls) -> bool:
        """Check if this tool can be saved and restored."""
        has_data = hasattr(cls, "tool_data") and isinstance(cls.tool_data, property)
        has_status = (
            hasattr(cls, "StateModel")
            and hasattr(cls, "tool_status")
            and isinstance(cls.tool_status, property)
        )
        return has_data and has_status

    def _append_persistence_payload(self, ds: xr.Dataset) -> xr.Dataset:
        """Include the accepted report without adding it to the Undo history."""
        report = self._recorded_report()
        return ds if report is None else ds.assign(report.data_vars)

    def _restore_graph_calculation(
        self, application: Application, data_items: Mapping[str, xr.DataArray]
    ) -> None:
        """Restore settings for the accepted result separately from the controls."""

    def _restore_persistence_payload(self, ds: xr.Dataset) -> None:
        """Restore optional payload saved by `_append_persistence_payload()`."""
        return

    def _persistence_data_items(self) -> Mapping[str, xr.DataArray]:
        """Return inputs and editor data. Declared results are included separately."""
        return {_persistence_constants.SAVED_TOOL_DATA_NAME: self.tool_data}

    @typing.final
    def _all_persistence_data_items(self) -> Mapping[str, xr.DataArray]:
        """Collect the same arrays for serialization, Save As and rollback."""
        items = self._persistence_data_items()
        definitions = self._result_definitions()
        if not definitions:
            return items
        reserved = set(items).union(self._persistence_input_item_keys().values())
        if conflicts := definitions.keys() & reserved:
            raise ValueError(f"Tool data conflicts with result key {min(conflicts)!r}")
        if self._save_graph_results is not None:
            # Workspace references do not require a read of the accepted arrays.
            return items
        manager, uid = self._managed_output_imagetool_parent()
        if manager is None or uid is None:
            return {**items, **self._accepted_result_items()}
        # Standalone exports, Save As and rollback embed the recorded result.
        graph = manager._operations.graph
        outputs = graph.tool_result_revisions(uid)
        if not outputs:
            return items
        return {
            **items,
            **{
                key: graph.data(outputs[output_id])
                for key, (output_id, _) in definitions.items()
            },
        }

    def _persistence_reference_node_uids(self) -> frozenset[str]:
        """Return manager node UIDs that saved data references may point to."""
        return frozenset()

    def _restore_persistence_data_items(
        self, data_items: Mapping[str, xr.DataArray], ds: xr.Dataset
    ) -> bool | None:
        """Restore named data artifacts saved by `_persistence_data_items()`."""
        del data_items, ds
        return False

    def _bind_calculation_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        """Replace caller buffers with the same graph-owned values on admission."""
        raise NotImplementedError

    def _calculation_inputs(self) -> Mapping[str, xr.DataArray]:
        """Return the arrays this editor received before applying its controls."""
        arrays = self._persistence_data_items()
        return {
            name: arrays[key]
            for name, key in self._persistence_input_item_keys().items()
        }

    def _persistence_input_item_keys(self) -> dict[str, str]:
        """Map canonical input names to their saved data item keys."""
        attached = self._managed_calculation
        if attached is not None and (
            inputs := attached.graph.tracked_inputs(attached.uid)
        ):
            return {
                item.name: _persistence_constants.SAVED_TOOL_DATA_NAME
                if item.primary
                else item.name
                for item in inputs
            }
        return {
            item.name: (
                _persistence_constants.SAVED_TOOL_DATA_NAME
                if item.name == self._primary_input
                else item.name
            )
            for item in self._script_inputs
        }

    def _update_inputs_transaction(
        self,
        inputs: Mapping[str, xr.DataArray],
        *,
        expected_names: Collection[str],
        update: Callable[[Mapping[str, xr.DataArray]], bool | None],
    ) -> bool | None:
        """Validate, stop background work, and apply one complete input update."""
        expected = set(expected_names)
        if set(inputs) != expected:
            raise ValueError("inputs do not match the declared input names")
        validated = dict(self.validate_update_inputs(inputs))
        if set(validated) != expected:
            raise ValueError("validated inputs do not match the declared input names")
        if not self._cancel_background_work(timeout_ms=self.BACKGROUND_TASK_TIMEOUT_MS):
            logger.warning(
                "Timed out waiting for background work to stop while updating %s",
                self.tool_name,
            )
            return False
        return update(validated)

    def _replace_persistence_data_items(
        self, data_items: Mapping[str, xr.DataArray], ds: xr.Dataset
    ) -> None:
        """Replace saved data artifacts in an already constructed tool window."""
        item_keys = self._persistence_input_item_keys()
        if not item_keys:
            if self._restore_persistence_data_items(data_items, ds) is False:
                raise NotImplementedError(
                    f"{type(self).__name__} must implement "
                    "_restore_persistence_data_items()"
                )
            return
        # Reading saved arrays never starts a new managed calculation.
        if (
            len(item_keys) == 1
            or self._managed_calculation is not None
            or (self._restoring_from_dataset and self._uses_graph())
        ):
            self._restore_persistence_data_items(data_items, ds)
            return

        primary_input = typing.cast("str", self.primary_input)
        try:
            inputs = {name: data_items[key] for name, key in item_keys.items()}
        except KeyError as exc:
            raise ValueError(
                f"{type(self).__name__}._persistence_data_items() must include each "
                f"script input persistence item; missing {exc.args[0]!r}"
            ) from exc
        inputs[primary_input] = inputs[primary_input].rename(self.tool_data.name)
        if (
            self._update_inputs_transaction(
                inputs, expected_names=inputs, update=self.update_inputs
            )
            is False
        ):
            raise RuntimeError(
                "Persisted ToolWindow input replacement was deferred or cancelled"
            )
        self._restore_persistence_data_items(data_items, ds)

    def _flush_restore_work_for_save(self) -> None:
        """Materialize deferred restore work required before serialization."""
        self._flush_restore_work()

    @contextlib.contextmanager
    def _save_tool_data_reference_context(
        self,
        available_node_uids: Iterable[str] | None = None,
        *,
        reference_validator: (
            Callable[[Mapping[str, typing.Any], xr.DataArray], bool] | None
        ) = None,
        graph_results: frozenset[str] | None = None,
    ) -> Iterator[None]:
        """Temporarily prefer manager references over embedded data payloads."""
        previous_graph_results = self._save_graph_results
        self._save_graph_results = graph_results
        previous_enabled = self._save_tool_data_references
        previous_uids = self._save_tool_data_reference_node_uids
        previous_validator = self._save_tool_data_reference_validator
        self._save_tool_data_references = True
        self._save_tool_data_reference_node_uids = (
            None if available_node_uids is None else frozenset(available_node_uids)
        )
        self._save_tool_data_reference_validator = reference_validator
        try:
            yield
        finally:
            self._save_graph_results = previous_graph_results
            self._save_tool_data_references = previous_enabled
            self._save_tool_data_reference_node_uids = previous_uids
            self._save_tool_data_reference_validator = previous_validator

    @staticmethod
    def _reference_resolves_current_tool_data(
        resolved: xr.DataArray, data: xr.DataArray
    ) -> bool:
        """Check reference structure and coordinates without loading primary values.

        Source freshness and snapshot tokens protect array values. Comparing those
        values here could materialize a large lazy array during every workspace save.
        """
        if resolved.ndim != data.ndim:
            return False
        if resolved.sizes != data.sizes:
            return False
        if tuple(resolved.dims) != tuple(data.dims):
            return False
        return resolved.coords.to_dataset().identical(data.coords.to_dataset())

    def _tool_data_reference_payload(
        self, variable_name: str, data: xr.DataArray
    ) -> dict[str, typing.Any] | None:
        """Return a saved reference payload for a persistence data item."""
        if (
            not self._save_tool_data_references
            or variable_name != _persistence_constants.SAVED_TOOL_DATA_NAME
            or self.source_state != "fresh"
            or len(self._script_inputs) != 1
        ):
            return None
        script_input = self._script_inputs[0]
        if (
            script_input.name != self._primary_input
            or script_input.node_uid is None
            or (
                self._save_tool_data_reference_node_uids is not None
                and script_input.node_uid
                not in self._save_tool_data_reference_node_uids
            )
        ):
            return None
        payload: dict[str, typing.Any] = {
            "kind": "manager_node",
            "input_name": script_input.name,
            "node_uid": script_input.node_uid,
            "node_snapshot_token": script_input.node_snapshot_token,
            "data_role": script_input.data_role,
        }
        if script_input.source_spec is not None:
            payload["source_spec"] = script_input.source_spec
        return payload

    @staticmethod
    def _apply_saved_tool_data_reference(
        reference: Mapping[str, typing.Any],
        data: xr.DataArray,
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        """Apply the optional canonical transform stored on a data reference."""
        from erlab._provenance._model import (
            parse_tool_provenance_spec,
            require_live_source_spec,
        )

        source_spec = require_live_source_spec(
            parse_tool_provenance_spec(reference.get("source_spec"))
        )
        return (
            data
            if source_spec is None
            else source_spec.apply(data, authorization=authorization)
        )

    def _reference_saved_tool_data(
        self, variable_name: str, data: xr.DataArray
    ) -> dict[str, typing.Any] | None:
        payload = self._tool_data_reference_payload(variable_name, data)
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise TypeError("tool data reference payload must be a dictionary")
        kind = payload.get("kind")
        if not isinstance(kind, str) or not kind:
            raise ValueError("tool data reference payload must define a non-empty kind")
        validator = self._save_tool_data_reference_validator
        if validator is not None and not validator(payload, data):
            return None
        if kind == "manager_node" and "input_name" in payload:
            # Validation looks up approval by script input name. The saved
            # reference uses the data item key for that lookup.
            payload = payload.copy()
            del payload["input_name"]
        return payload

    @property
    def _saving_graph_inputs(self) -> bool:
        return self._save_graph_results is not None and self._input_owner is not None

    def _saved_tool_data_dataset(self) -> xr.Dataset:
        pending = self._pending_input_transaction
        previous = None if pending is None else pending.previous
        data_items = (
            self._all_persistence_data_items() if previous is None else previous.inputs
        )
        input_keys = set(self._persistence_input_item_keys().values())
        required_items = {_persistence_constants.SAVED_TOOL_DATA_NAME, *input_keys}
        missing_items = required_items.difference(data_items)
        if missing_items:
            missing = min(missing_items)
            raise ValueError(
                f"{type(self).__name__}._persistence_data_items() must include "
                f"the canonical input item {missing!r}"
            )

        variables: dict[str, xr.DataArray] = {}
        references: dict[str, dict[str, typing.Any]] = {}
        if self._save_graph_results:
            if self._save_graph_results != self._result_definitions().keys():
                raise ValueError(
                    "The tool results do not match the workspace checkpoints"
                )
            for key in sorted(self._save_graph_results):
                variables[key] = _tool_data_placeholder()
                references[key] = {"kind": "graph_result"}
        graph_inputs = input_keys if self._saving_graph_inputs else set()
        for variable_name, data in data_items.items():
            if not variable_name:
                raise ValueError("tool data item names must be non-empty strings")
            if variable_name in variables:
                raise ValueError(f"duplicate tool data item {variable_name!r}")
            reference = (
                {"kind": "graph_input"}
                if variable_name in graph_inputs
                else self._reference_saved_tool_data(variable_name, data)
            )
            if reference is not None:
                variables[variable_name] = _tool_data_placeholder()
                references[variable_name] = reference
            elif variable_name == _persistence_constants.SAVED_TOOL_DATA_NAME:
                variables[variable_name] = data
            else:
                variables[variable_name] = _tool_data_to_blob(data, variable_name)

        data_name = data_items[_persistence_constants.SAVED_TOOL_DATA_NAME].name
        status = self._saved_tool_status() if previous is None else previous.status
        ds = xr.Dataset(variables, attrs=self._saved_tool_attrs(data_name, status))
        if references:
            ds.attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR] = json.dumps(
                references
            )
        return self._append_persistence_payload(ds)

    def to_dataset(self) -> xr.Dataset:
        """Get the :class:`xarray.Dataset` representation of the tool window.

        Deferred restore work is flushed before serialization unless a subclass
        save hook explicitly preserves a raw persisted payload unchanged.

        .. versionchanged:: 3.26.0
           Colormaps, normalization settings, and manually selected color limits
           for registered plots are included in saved tools and workspaces.

        Returns
        -------
        Dataset
            A dataset containing the data and attributes needed to restore the tool.

        """
        self._flush_restore_work_for_save()
        self._normalize_approved_provenance()
        self._flush_pending_history_write()
        ds = self._saved_tool_data_dataset()
        store_code_payload_entries(
            ds.attrs,
            self._code_trust_payload_entries_from_dataset(ds),
        )
        return ds

    @staticmethod
    def _saved_tool_data_references(
        ds: xr.Dataset,
    ) -> dict[str, dict[str, typing.Any]]:
        return ToolWindow._saved_tool_data_references_from_metadata(ds.attrs)

    @staticmethod
    def _saved_tool_data_references_from_metadata(
        attrs: Mapping[str, typing.Any],
    ) -> dict[str, dict[str, typing.Any]]:
        from erlab.interactive.imagetool import _serialization

        return _serialization.decode_tool_data_references(
            attrs.get(_persistence_constants.TOOL_DATA_REFERENCES_ATTR)
        )

    @staticmethod
    def _saved_script_input_metadata(
        attrs: Mapping[str, typing.Any],
        *,
        source_parent_data: xr.DataArray | None = None,
    ) -> tuple[tuple[ScriptInput, ...], str | None]:
        """Decode canonical inputs and the released unary metadata format."""
        from erlab._provenance._model import (
            ScriptInput,
            parse_script_inputs,
            parse_tool_provenance_spec,
            require_live_source_spec,
        )
        from erlab._provenance._operations import ImageToolSelectionSourceBinding

        def _legacy_value(name: str, decode: Callable[[typing.Any], typing.Any]):
            raw_value = attrs.get(name)
            if raw_value is None:
                return None
            try:
                return decode(json.loads(raw_value))
            except Exception:
                logger.warning(
                    "Ignoring invalid legacy ToolWindow input metadata", exc_info=True
                )
                return None

        def _materialized_source_spec(source_binding):
            if source_binding is None or source_parent_data is None:
                return None
            try:
                return source_binding.materialize(source_parent_data)
            except Exception:
                logger.warning(
                    "Ignoring invalid legacy ToolWindow input metadata", exc_info=True
                )
                return None

        raw_script_inputs = attrs.get(_persistence_constants.TOOL_SCRIPT_INPUTS_ATTR)
        if raw_script_inputs is not None:
            try:
                script_inputs = parse_script_inputs(raw_script_inputs)
                raw_primary = attrs.get(_persistence_constants.TOOL_PRIMARY_INPUT_ATTR)
                if isinstance(raw_primary, bytes):
                    raw_primary = raw_primary.decode()
                primary_input = raw_primary if isinstance(raw_primary, str) else None
                ToolWindow._saved_script_input_attrs(script_inputs, primary_input)
            except Exception:
                logger.warning(
                    "Ignoring invalid saved ToolWindow script inputs", exc_info=True
                )
            else:
                if (
                    script_inputs
                    and source_parent_data is not None
                    and _persistence_constants.TOOL_SOURCE_BINDING_ATTR in attrs
                ):
                    primary_index = tuple(item.name for item in script_inputs).index(
                        primary_input
                    )
                    if script_inputs[primary_index].source_spec is None:
                        source_spec = _materialized_source_spec(
                            _legacy_value(
                                _persistence_constants.TOOL_SOURCE_BINDING_ATTR,
                                ImageToolSelectionSourceBinding.model_validate,
                            )
                        )
                        if source_spec is not None:
                            updated = list(script_inputs)
                            updated[primary_index] = script_inputs[
                                primary_index
                            ].model_copy(
                                update={
                                    "source_spec": source_spec.model_dump(mode="json")
                                }
                            )
                            script_inputs = tuple(updated)
                return ToolWindow._canonical_saved_script_inputs(
                    script_inputs
                ), primary_input

        raw_source_spec = attrs.get(_persistence_constants.TOOL_SOURCE_SPEC_ATTR)
        raw_source_binding = attrs.get(_persistence_constants.TOOL_SOURCE_BINDING_ATTR)
        raw_input_provenance = attrs.get(
            _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR
        )
        if (
            raw_source_spec is None
            and raw_source_binding is None
            and raw_input_provenance is None
        ):
            return (), None
        source_spec = _legacy_value(
            _persistence_constants.TOOL_SOURCE_SPEC_ATTR,
            lambda value: require_live_source_spec(parse_tool_provenance_spec(value)),
        )
        source_binding = (
            None
            if source_spec is not None
            else _legacy_value(
                _persistence_constants.TOOL_SOURCE_BINDING_ATTR,
                ImageToolSelectionSourceBinding.model_validate,
            )
        )
        if source_spec is None:
            source_spec = _materialized_source_spec(source_binding)
        provenance_spec = _legacy_value(
            _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR,
            parse_tool_provenance_spec,
        )
        if source_spec is None and provenance_spec is None and source_binding is None:
            return (), None
        return ToolWindow._canonical_saved_script_inputs(
            (
                ScriptInput(
                    input_version=1,
                    name="data",
                    source_spec=(
                        None
                        if source_spec is None
                        else source_spec.model_dump(mode="json")
                    ),
                    provenance_spec=(
                        None
                        if provenance_spec is None
                        else provenance_spec.model_dump(mode="json")
                    ),
                ),
            )
        ), "data"

    @classmethod
    def _saved_provenance_capability(
        cls,
        source_spec: ToolProvenanceSpec,
        *,
        location_prefix: str,
        document_trust: _DocumentTrust | None,
        entry_locator: (
            Callable[[Iterable[CodeTrustEntry]], tuple[CodeTrustEntry, ...]] | None
        ),
    ) -> object | None:
        entries = tuple(
            cls._source_spec_code_trust_entries(
                source_spec,
                location_prefix=location_prefix,
            )
        )
        if not entries:
            return None
        if entry_locator is not None:
            entries = entry_locator(entries)
        capability = None
        if document_trust is not None:
            _trust, capability = issue_complete_execution_capability(
                document_trust,
                entries,
            )
        if capability is None:
            raise _MissingSavedToolDataReferenceError(
                "Saved tool source provenance contains untrusted code"
            )
        return capability

    @classmethod
    def _resolve_saved_tool_data_reference(
        cls,
        variable_name: str,
        reference: Mapping[str, typing.Any],
        ds: xr.Dataset,
        *,
        source_parent_data: xr.DataArray | None,
        reference_resolver: Callable[[Mapping[str, typing.Any]], xr.DataArray | None]
        | None,
        document_trust: _DocumentTrust | None = None,
        entry_locator: (
            Callable[[Iterable[CodeTrustEntry]], tuple[CodeTrustEntry, ...]] | None
        ) = None,
    ) -> xr.DataArray:
        from erlab._provenance._model import (
            parse_tool_provenance_spec,
            require_live_source_spec,
        )

        kind = reference.get("kind")
        if kind in {"graph_result", "graph_input"}:
            if kind == "graph_result":
                definitions = cls._result_definitions()
                if variable_name not in definitions:
                    raise ValueError(f"Unknown saved tool result {variable_name!r}")
                output_id, _ = definitions[variable_name]
                target = {"kind": kind, "output_id": output_id}
            else:
                target = {"kind": kind, "slot": variable_name}
            result = None if reference_resolver is None else reference_resolver(target)
            if result is None:
                raise _MissingSavedToolDataReferenceError(
                    f"Saved tool {'result' if kind == 'graph_result' else 'input'} "
                    f"{variable_name!r} has no workspace checkpoint"
                )
            return result
        if kind == "parent_source":
            inputs, primary = cls._saved_script_input_metadata(
                ds.attrs, source_parent_data=source_parent_data
            )
            for source_index, item in enumerate(inputs):
                if item.name == primary:
                    location = f"tool-inputs/{source_index}:{item.name}/source"
                    source_spec = item.parsed_source_spec()
                    break
            else:
                source_spec = None
            if source_spec is None:
                raise ValueError(
                    "Referenced tool data source provenance is not replayable"
                )
            if source_parent_data is None:
                raise _MissingSavedToolDataReferenceError(
                    "Saved tool data references parent ImageTool data, but the "
                    "parent data is unavailable."
                )
            capability = cls._saved_provenance_capability(
                source_spec,
                location_prefix=location,
                document_trust=document_trust,
                entry_locator=entry_locator,
            )
            return source_spec.apply(source_parent_data, authorization=capability)
        if kind == "manager_node":
            if reference_resolver is None:
                raise _MissingSavedToolDataReferenceError(
                    "Saved tool data references another manager node, but no "
                    "manager-node resolver is available."
                )
            resolved = reference_resolver(reference)
            if resolved is None:
                node_uid = reference.get("node_uid")
                raise _MissingSavedToolDataReferenceError(
                    "Saved tool data references a manager node that could not be "
                    f"resolved: {node_uid!r}"
                )
            source_spec = require_live_source_spec(
                parse_tool_provenance_spec(reference.get("source_spec"))
            )
            if source_spec is None:
                return resolved
            capability = cls._saved_provenance_capability(
                source_spec,
                location_prefix=f"tool-data-references/{variable_name}/source",
                document_trust=document_trust,
                entry_locator=entry_locator,
            )
            return cls._apply_saved_tool_data_reference(
                reference,
                resolved,
                authorization=capability,
            )
        raise ValueError(f"Unsupported saved tool data reference kind: {kind!r}")

    @classmethod
    def _missing_saved_tool_data_reference_optional(
        cls,
        variable_name: str,
        reference: Mapping[str, typing.Any],
        ds: xr.Dataset,
    ) -> bool:
        """Return whether an unresolved saved data reference can be skipped."""
        del variable_name, reference, ds
        return False

    @classmethod
    def _tool_data_items_from_dataset(
        cls,
        ds: xr.Dataset,
        *,
        source_parent_data: xr.DataArray | None,
        reference_resolver: Callable[[Mapping[str, typing.Any]], xr.DataArray | None]
        | None,
        document_trust: _DocumentTrust | None = None,
        entry_locator: (
            Callable[[Iterable[CodeTrustEntry]], tuple[CodeTrustEntry, ...]] | None
        ) = None,
        variable_names: Collection[str] | None = None,
        materialize_references: bool = False,
    ) -> dict[str, xr.DataArray]:
        requested = None if variable_names is None else frozenset(variable_names)
        references = cls._saved_tool_data_references(ds)
        data_items: dict[str, xr.DataArray] = {}
        materialized_references: dict[
            int, tuple[xr.DataArray, xr.DataArray, bool, tuple[Hashable, ...]]
        ] = {}
        for variable_name, reference in references.items():
            if requested is not None and variable_name not in requested:
                continue
            try:
                resolved = cls._resolve_saved_tool_data_reference(
                    variable_name,
                    reference,
                    ds,
                    source_parent_data=source_parent_data,
                    reference_resolver=reference_resolver,
                    document_trust=document_trust,
                    entry_locator=entry_locator,
                )
                if materialize_references:
                    cached = materialized_references.get(id(resolved))
                    if cached is None:
                        source_data = resolved
                        # IndexVariable.load() is a no-op, even when its index
                        # adapter reports that the expanded values are not in memory.
                        lazy_data = (
                            not isinstance(source_data.variable, xr.IndexVariable)
                            and not source_data.variable._in_memory
                        )
                        lazy_coords = tuple(
                            name
                            for name, coord in source_data.coords.variables.items()
                            if not isinstance(coord, xr.IndexVariable)
                            and not coord._in_memory
                        )
                        resolved = resolved.copy(deep=False).load()
                        # Keep the source alive so its identity cannot be reused.
                        # Loading a copy leaves the resolver's source lazy.
                        if lazy_data or lazy_coords:
                            materialized_references[id(source_data)] = (
                                source_data,
                                resolved,
                                lazy_data,
                                lazy_coords,
                            )
                    else:
                        _, loaded, lazy_data, lazy_coords = cached
                        resolved = loaded.copy(deep=False)
                        # Separate buffers created by loading. Keep existing eager
                        # buffers shared, as shallow-copy/load does without caching.
                        if lazy_data:
                            resolved.data = loaded.data.copy()
                        for name in lazy_coords:
                            resolved.coords[name].variable.data = loaded.coords[
                                name
                            ].data.copy()
                data_items[variable_name] = resolved
            except _MissingSavedToolDataReferenceError:
                if cls._missing_saved_tool_data_reference_optional(
                    variable_name, reference, ds
                ):
                    continue
                raise

        for variable_name, data_array in ds.data_vars.items():
            if requested is not None and variable_name not in requested:
                continue
            if variable_name in data_items:
                continue
            if _persistence_constants.TOOL_DATA_BLOB_NAME_ATTR in data_array.attrs:
                if not isinstance(variable_name, str):
                    raise TypeError("Saved tool data variable names must be strings")
                data_items[variable_name] = _tool_data_from_blob(data_array)

        if (
            requested is None
            or _persistence_constants.SAVED_TOOL_DATA_NAME in requested
        ) and _persistence_constants.SAVED_TOOL_DATA_NAME not in data_items:
            if _persistence_constants.SAVED_TOOL_DATA_NAME not in ds:
                raise ValueError("Saved tool dataset is missing primary tool data")
            data_items[_persistence_constants.SAVED_TOOL_DATA_NAME] = ds[
                _persistence_constants.SAVED_TOOL_DATA_NAME
            ]
        return data_items

    @classmethod
    def _parse_tool_state(cls, raw: str, *, graph_inputs: bool) -> M:
        status = cls.StateModel.model_validate_json(raw)
        if graph_inputs and status.model_fields_set.intersection(
            cls._GRAPH_STATE_FIELDS
        ):
            raise _ConflictingToolState("Duplicate calculation settings in workspace")
        return status

    @staticmethod
    def _saved_tool_class_from_dataset(ds: xr.Dataset) -> type[ToolWindow]:
        qualname = ds.attrs.get("tool_cls_qualname")
        if not isinstance(qualname, str):
            raise TypeError("Saved tool dataset is missing a valid tool class")
        mod_name, separator, qual = qualname.partition(":")
        if not separator or not mod_name or not qual or ":" in qual:
            raise TypeError("Saved tool dataset is missing a valid tool class")

        try:
            cls_obj = _saved_tools.resolve_saved_tool_class(qualname)
        except LookupError as exc:
            raise TypeError("Saved tool class is not registered") from exc
        if not issubclass(cls_obj, ToolWindow):
            raise TypeError("Saved tool class is not a ToolWindow subclass")
        return cls_obj

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, **kwargs) -> typing.Self:
        """Restore a tool window from a :class:`xarray.Dataset`.

        Normal standalone restores are eager: optional restored work runs before this
        method returns. The ImageTool manager passes private internal keywords to defer
        optional work for hidden workspace tools; those keywords are not part of the
        public user-facing API.

        Parameters
        ----------
        ds
            The dataset containing the saved tool data and attributes, as created by
            :meth:`to_dataset`.
        **kwargs
            Additional keyword arguments passed to the constructor.
        """
        source_parent_data = typing.cast(
            "xr.DataArray | None", kwargs.pop("_source_parent_data", None)
        )
        reference_resolver = typing.cast(
            "Callable[[Mapping[str, typing.Any]], xr.DataArray | None] | None",
            kwargs.pop("_tool_data_reference_resolver", None),
        )
        materialize_data_references = bool(
            kwargs.pop("_materialize_tool_data_references", False)
        )
        graph_inputs = typing.cast(
            "Sequence[ToolInput | _ToolOperand]", kwargs.pop("_graph_inputs", ())
        )
        application = typing.cast(
            "Application | None", kwargs.pop("_graph_calculation", None)
        )
        defer_restore_work = bool(kwargs.pop("_defer_restore_work", False))
        document_trust = typing.cast(
            "_DocumentTrust | None", kwargs.pop("_code_trust", None)
        )
        entry_locator = typing.cast(
            "Callable[[Iterable[CodeTrustEntry]], tuple[CodeTrustEntry, ...]] | None",
            kwargs.pop("_code_trust_entry_locator", None),
        )
        ds = _netcdf.restore_private_coords(
            ds, _persistence_constants.SAVED_TOOL_DATA_NAME
        )

        saved_version = ds.attrs.get("erlab_version", "0.0.0")
        if erlab.utils.misc.is_newer_version(saved_version):  # pragma: no cover
            erlab.utils.misc.emit_user_level_warning(
                f"This tool was saved with a newer version of erlab "
                f"({saved_version}) than the current version "
                f"({erlab.__version__}). Some features may not be supported.",
            )

        cls_obj = typing.cast(
            "type[typing.Self]", cls._saved_tool_class_from_dataset(ds)
        )
        saved_status = cls_obj._parse_tool_state(
            ds.attrs["tool_state"], graph_inputs=bool(graph_inputs)
        )
        saved_code_payload_entries = (
            ()
            if cls_obj._CODE_TRUST_DOMAIN is None
            else code_payload_entries_from_metadata(ds.attrs)
        )
        if document_trust is None:
            manifest = cls_obj._code_trust_manifest_from_saved_metadata(
                saved_status, ds.attrs, graph_inputs=graph_inputs
            )
            document_trust = external_document_trust(manifest)
        data_items = cls_obj._tool_data_items_from_dataset(
            ds,
            source_parent_data=source_parent_data,
            reference_resolver=reference_resolver,
            materialize_references=materialize_data_references,
            document_trust=document_trust,
            entry_locator=entry_locator,
        )

        # Instantiate the class and set the status
        tool_data_name: str | None = ds.attrs.get(
            "tool_data_name", _persistence_constants.NONE_TOOL_DATA_NAME
        )
        if tool_data_name == _persistence_constants.NONE_TOOL_DATA_NAME:
            tool_data_name = None
        token = _TOOL_WINDOW_RESTORE_DEFER.set(defer_restore_work)
        try:
            constructor_data = cls_obj._prepare_restored_tool_data_for_constructor(
                data_items[_persistence_constants.SAVED_TOOL_DATA_NAME].rename(
                    tool_data_name
                ),
                saved_status,
            )
            tool = cls_obj(
                constructor_data,
                **kwargs,
            )
        finally:
            _TOOL_WINDOW_RESTORE_DEFER.reset(token)
        previous_restoring = False
        previous_defer_restore = False
        tool._code_trust_entry_locator = entry_locator
        tool._restoring_from_dataset = True
        tool._defer_restored_tool_work = defer_restore_work
        restore_succeeded = False
        try:
            actual_code_payload_entries = (
                ()
                if cls_obj._CODE_TRUST_DOMAIN is None
                else tuple(tool._code_trust_payload_entries_from_dataset(ds))
            )
            if entry_locator is not None:
                saved_code_payload_entries = entry_locator(saved_code_payload_entries)
                actual_code_payload_entries = entry_locator(actual_code_payload_entries)
            verified_document_trust = verify_document_payload_entries(
                document_trust,
                saved_code_payload_entries,
                actual_code_payload_entries,
            )
            document_trust = verified_document_trust
            tool.set_document_trust(document_trust, notify=False)
            with tool._history_suppressed():
                tool.tool_status = saved_status
                if application is not None:
                    tool._restore_graph_calculation(application, data_items)
            tool._tool_display_name = ds.attrs.get("tool_display_name", "")
            script_inputs: tuple[ScriptInput, ...] = ()
            if not graph_inputs:
                script_inputs, primary_input = cls_obj._saved_script_input_metadata(
                    ds.attrs,
                    source_parent_data=source_parent_data,
                )

            if script_inputs:
                tool.set_script_inputs(
                    script_inputs,
                    primary_input=primary_input,
                    auto_update=bool(
                        ds.attrs.get(
                            _persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR, False
                        )
                    ),
                    state=_normalize_tool_source_state(
                        ds.attrs.get(_persistence_constants.TOOL_SOURCE_STATE_ATTR)
                    ),
                )
            if graph_inputs:
                tool._restore_persistence_data_items(data_items, ds)
                tool._restore_persistence_payload(ds)
            elif script_inputs:
                tool._replace_persistence_data_items(data_items, ds)
                tool._restore_persistence_payload(ds)
            else:
                tool._restore_persistence_payload(ds)
                tool._restore_persistence_data_items(data_items, ds)
            tool._plot_state_registry.restore_json(ds.attrs.get("tool_view_state"))
            tool.setWindowTitle(ds.attrs["tool_title"])
            if (
                not _qt_state.restore_qt_window_state(
                    tool, ds.attrs.get("tool_window_state")
                )
                and "tool_rect" in ds.attrs
            ):
                _qt_state.restore_qt_window_state(tool, {"rect": ds.attrs["tool_rect"]})
            tool._reset_history_stack()
            if not defer_restore_work:
                tool._flush_restore_work()
            tool._normalize_approved_provenance()
            tool._plot_state_registry.reapply()
            restore_succeeded = True
        finally:
            tool._restoring_from_dataset = previous_restoring
            tool._defer_restored_tool_work = previous_defer_restore
            if not restore_succeeded:
                tool._deferred_restore_work.clear()
                with contextlib.suppress(Exception):
                    tool._cancel_background_work(timeout_ms=0)
                if qt_is_valid(tool):
                    tool.hide()
                    tool.deleteLater()
        return tool

    def to_file(self, filename: str | os.PathLike) -> None:
        """Save the data, state, title, and geometry of the tool to a file.

        The saved netcdf dataset can be used to recreate the ImageTool with the class
        method :meth:`from_file`.

        .. versionchanged:: 3.28.0
           Nested attributes on data and coordinates are preserved in saved tool files.

        Parameters
        ----------
        filename
            The name of the target netcdf file.

        """
        from erlab.interactive.imagetool import _serialization

        dataset = self.to_dataset()
        saved_status = self.StateModel.model_validate_json(dataset.attrs["tool_state"])
        manifest = self._code_trust_manifest_from_saved_metadata(
            saved_status, dataset.attrs
        )
        encoded = _netcdf.encode_private_coords(
            dataset, _persistence_constants.SAVED_TOOL_DATA_NAME
        )
        _serialization.prepare_tool_dataset(encoded).to_netcdf(
            filename, engine="h5netcdf", invalid_netcdf=True
        )
        if manifest is not None:
            saved_trust, signature_stored = save_document_trust(
                self._current_document_trust(),
                manifest,
            )
            if self._code_trust_state_getter is None:
                self.set_document_trust(saved_trust, notify=False)
            if not signature_stored:
                logger.warning(
                    "Tool file was saved, but durable code trust could not be stored",
                )

    @classmethod
    def from_file(cls, filename: str | os.PathLike, **kwargs) -> typing.Self:
        """Restore a window from a file saved using :meth:`to_file`.

        .. versionchanged:: 3.28.0
           Restore typed attributes from new tool files. Older files remain supported.

        Parameters
        ----------
        filename
            The name of the file.
        **kwargs
            Additional keyword arguments passed to the constructor.
        """
        from erlab.interactive.imagetool import _serialization

        with xr.open_dataset(filename, engine="h5netcdf") as opened:
            opened = _serialization.restore_tool_dataset_attrs(opened)
            cls_obj = cls._saved_tool_class_from_dataset(opened)
            status = cls_obj.StateModel.model_validate_json(opened.attrs["tool_state"])
            manifest = cls_obj._code_trust_manifest_from_saved_metadata(
                status, opened.attrs
            )
            document_trust = (
                external_document_trust(None)
                if manifest is None
                else load_document_trust(manifest)
            )
            dataset = opened.load()
        kwargs["_code_trust"] = document_trust
        return cls.from_dataset(dataset, **kwargs)

    def duplicate(self, **kwargs) -> typing.Self:
        """Create a duplicate of the current tool window.

        This method creates a new instance of the tool with the same data and state as
        the current one.

        Parameters
        ----------
        kwargs
            Additional keyword arguments passed to the constructor of the new tool.

        Returns
        -------
        tool
            The duplicated tool window.

        """
        kwargs["_code_trust"] = self._current_document_trust()
        return self.from_dataset(self.to_dataset(), **kwargs)

    @classmethod
    def _code_trust_manifest_from_saved_metadata(
        cls,
        status: M,
        attrs: Mapping[str, typing.Any],
        *,
        graph_inputs: Sequence[ToolInput | _ToolOperand] = (),
    ) -> CodeTrustManifest | None:
        """Return executable content from saved state and opaque-payload metadata."""
        inputs: Sequence[ToolInput | _ToolOperand | ScriptInput] = graph_inputs
        if not inputs:
            inputs, _primary_input = cls._saved_script_input_metadata(attrs)
        references = cls._saved_tool_data_references_from_metadata(attrs)
        input_entries = tuple(cls._input_code_trust_entries(inputs))
        reference_entries = tuple(cls._saved_reference_code_trust_entries(references))
        if cls._CODE_TRUST_DOMAIN is None:
            entries = (*input_entries, *reference_entries)
            if not entries:
                return None
            return create_manifest(
                _TOOL_INPUT_CODE_TRUST_DOMAIN,
                _TOOL_INPUT_CODE_TRUST_POLICY_VERSION,
                entries,
            )
        return create_manifest(
            cls._CODE_TRUST_DOMAIN,
            cls._CODE_TRUST_POLICY_VERSION,
            (
                *cls._code_trust_entries_from_status(status),
                *code_payload_entries_from_metadata(attrs),
                *input_entries,
                *reference_entries,
            ),
        )

    def _current_code_trust_manifest(
        self, *, script_inputs: Sequence[ScriptInput] | None = None
    ) -> CodeTrustManifest | None:
        """Return executable content for the current in-memory document."""
        operands: Sequence[ScriptInput | ToolInput]
        if script_inputs is None and (owner := self._input_owner) is not None:
            operands = owner.graph.tracked_inputs(owner.uid)
        else:
            operands = self._script_inputs if script_inputs is None else script_inputs
        input_entries = tuple(self._input_code_trust_entries(operands))
        if self._CODE_TRUST_DOMAIN is None:
            if not input_entries:
                return None
            return create_manifest(
                _TOOL_INPUT_CODE_TRUST_DOMAIN,
                _TOOL_INPUT_CODE_TRUST_POLICY_VERSION,
                input_entries,
            )
        return create_manifest(
            self._CODE_TRUST_DOMAIN,
            self._CODE_TRUST_POLICY_VERSION,
            (
                *self._code_trust_entries_from_status(self._saved_tool_status()),
                *self._code_trust_payload_entries(),
                *input_entries,
            ),
        )

    def _normalize_approved_provenance(self) -> None:
        """Adopt approved fit metadata owned by a standalone tool document."""
        if (
            self._code_trust_state_getter is not None
            or self._code_trust_entry_locator is not None
            or not self._script_inputs
            or not document_trust_has_trusted_lineage(self._document_trust)
        ):
            return
        from erlab._provenance._trust import (
            provenance_spec_normalizer,
            remap_script_input_provenance,
        )

        manifest = self._current_code_trust_manifest()
        if manifest is None:
            return
        _trust, capability = issue_complete_execution_capability(
            self._document_trust, manifest.entries
        )
        if capability is None:
            return
        remap = provenance_spec_normalizer(authorization=capability)

        def normalize(spec: ToolProvenanceSpec) -> ToolProvenanceSpec:
            normalized = remap(spec)
            inputs = tuple(normalize_input(item) for item in spec.replay_inputs)
            return (
                normalized
                if inputs == normalized.replay_inputs
                else normalized.with_replay_inputs(inputs)
            )

        def normalize_input(item: ScriptInput) -> ScriptInput:
            return remap_script_input_provenance(
                item, normalize, retire_changed_revisions=True
            )

        previous = self._input_state()
        candidate = previous.map_inputs(normalize_input)
        previous_trust = self._document_trust
        try:
            with (
                self._input_provenance_context(normalize)
                if self._input_provenance_context is not None
                else contextlib.nullcontext()
            ):
                if candidate == previous:
                    return
                candidate_manifest = self._current_code_trust_manifest(
                    script_inputs=candidate.script_inputs
                )
                entries = (
                    () if candidate_manifest is None else candidate_manifest.entries
                )
                self._apply_local_code_inventory_change(
                    manifest.entries,
                    entries,
                    entries,
                    lambda: self._restore_input_state(candidate),
                )
        except Exception:
            self._restore_input_state(previous)
            self.set_document_trust(previous_trust, notify=False)
            raise

    @contextlib.contextmanager
    def _input_provenance_change(
        self,
        script_inputs: Sequence[ScriptInput],
        *,
        authorization: object | None = None,
    ) -> Iterator[None]:
        """Publish physical inputs under their existing code approval."""
        if (
            self._code_trust_state_getter is not None
            or self._code_trust_entry_locator is not None
        ):
            yield
            return
        previous = self._current_code_trust_manifest()
        candidate = self._current_code_trust_manifest(script_inputs=script_inputs)
        if candidate == previous:
            yield
            return
        previous_entries = () if previous is None else previous.entries
        incoming = tuple(self._input_code_trust_entries(script_inputs))
        previous_trust = self._document_trust
        _trust, capability = issue_execution_capability(
            previous_trust, previous_entries
        )
        approved = tuple(
            entry
            for entry in incoming
            if execution_capability_allows(capability, (entry,))
            or execution_capability_allows(authorization, (entry,))
        )
        unknown = tuple(entry for entry in incoming if entry not in approved)
        trust = previous_trust
        if unknown:
            candidate = typing.cast("CodeTrustManifest", candidate)
            baseline = create_manifest(
                candidate.domain, candidate.policy_version, previous_entries
            )
            trust = merge_document_trust(
                bind_document_trust_manifest(trust, baseline),
                external_document_trust(
                    create_manifest(candidate.domain, candidate.policy_version, unknown)
                ),
                replace=False,
            )
        _prospective, publication = issue_local_edit_capability(
            trust, (*previous_entries, *approved), edited_entries=approved
        )
        previous_inputs = self._input_state()
        self.set_document_trust(trust, notify=False)
        try:
            yield
            manifest = self._current_code_trust_manifest()
            committed = commit_local_edit_trust(
                trust,
                publication,
                previous_entries,
                () if manifest is None else manifest.entries,
                edited_entries=approved,
                document_manifest=manifest,
                adopt_derived_entries=False,
            )
            self.set_document_trust(committed)
        except Exception:
            self._restore_input_state(replace(previous_inputs, pending=None))
            self._discard_input_transaction()
            self._set_source_state("stale")
            self.set_document_trust(previous_trust, notify=False)
            raise

    @staticmethod
    def _source_spec_code_trust_entries(
        source_spec: ToolProvenanceSpec | None,
        *,
        location_prefix: str = "tool-source/provenance",
    ) -> Iterable[CodeTrustEntry]:
        if source_spec is None:
            return ()
        from erlab._provenance._trust import provenance_code_trust_entries

        return provenance_code_trust_entries(
            source_spec,
            location_prefix=location_prefix,
        )

    @classmethod
    def _input_code_trust_entries(
        cls,
        inputs: Sequence[ScriptInput | ToolInput | _ToolOperand],
    ) -> Iterable[CodeTrustEntry]:
        from erlab._provenance._model import ScriptInput
        from erlab._provenance._trust import selection_code_trust_entries

        for index, item in enumerate(inputs):
            prefix = f"tool-inputs/{index}:{item.name}"
            if not isinstance(item, ScriptInput):
                yield from selection_code_trust_entries(
                    item.selection, location_prefix=f"{prefix}/source"
                )
                continue
            yield from cls._source_spec_code_trust_entries(
                item.parsed_source_spec(),
                location_prefix=f"{prefix}/source",
            )
            yield from cls._source_spec_code_trust_entries(
                item.parsed_provenance_spec(),
                location_prefix=f"{prefix}/provenance",
            )

    @classmethod
    def _saved_reference_code_trust_entries(
        cls,
        references: Mapping[str, Mapping[str, typing.Any]],
    ) -> Iterable[CodeTrustEntry]:
        from erlab._provenance._model import (
            parse_tool_provenance_spec,
            require_live_source_spec,
        )

        for variable_name, reference in references.items():
            source_spec = require_live_source_spec(
                parse_tool_provenance_spec(reference.get("source_spec"))
            )
            yield from cls._source_spec_code_trust_entries(
                source_spec,
                location_prefix=f"tool-data-references/{variable_name}/source",
            )

    @classmethod
    def _code_trust_entries_from_status(cls, status: M) -> Iterable[CodeTrustEntry]:
        """Return feature entries included in the document trust manifest."""
        return ()

    def _current_document_trust(self) -> _DocumentTrust:
        """Return trust from the current document host."""
        if self._code_trust_state_getter is not None:
            return self._code_trust_state_getter()
        return self._document_trust

    def _set_code_trust_host(
        self,
        issue_capability: Callable[..., object | None],
        *,
        local_edit_context: Callable[..., typing.Any],
        state_getter: Callable[[], _DocumentTrust],
        entry_locator: (
            Callable[[Iterable[CodeTrustEntry]], tuple[CodeTrustEntry, ...]] | None
        ) = None,
    ) -> None:
        """Use one document host for all managed code-trust decisions."""
        previous_trust = self._current_document_trust()
        self._code_trust_capability_issuer = issue_capability
        self._code_trust_local_edit_context = local_edit_context
        self._code_trust_state_getter = state_getter
        self._code_trust_entry_locator = entry_locator
        self._code_trust_banner.hide()
        if self._current_document_trust() != previous_trust:
            self._code_trust_changed()

    @contextlib.contextmanager
    def _local_code_edit(
        self,
        execution_entries: CodeTrustEntrySource,
        *,
        edited_entries: CodeTrustEntrySource,
        focus_on_block: bool = False,
    ) -> Iterator[object | None]:
        """Authorize one explicit local edit and commit lineage on success."""
        resolved_execution_entries = tuple(
            execution_entries() if callable(execution_entries) else execution_entries
        )
        resolved_edited_entries = tuple(
            edited_entries() if callable(edited_entries) else edited_entries
        )
        if self._code_trust_local_edit_context is not None:
            if self._code_trust_entry_locator is not None:
                resolved_execution_entries = self._code_trust_entry_locator(
                    resolved_execution_entries
                )
                resolved_edited_entries = self._code_trust_entry_locator(
                    resolved_edited_entries
                )
            with self._code_trust_local_edit_context(
                resolved_execution_entries,
                edited_entries=resolved_edited_entries,
                focus_on_block=focus_on_block,
            ) as capability:
                yield capability
            return

        previous = self._document_trust
        prospective, capability = issue_local_edit_capability(
            previous,
            resolved_execution_entries,
            edited_entries=resolved_edited_entries,
        )
        previous_manifest = (
            self._current_code_trust_manifest() if prospective != previous else None
        )
        if capability is None and focus_on_block:
            self._code_trust_banner.setFocus()
        previous_capability = self._code_trust_local_edit_capability
        self._code_trust_local_edit_capability = capability
        try:
            yield capability
        finally:
            self._code_trust_local_edit_capability = previous_capability
        if prospective != previous and self._document_trust == previous:
            manifest = self._current_code_trust_manifest()
            committed = commit_local_edit_trust(
                previous,
                capability,
                () if previous_manifest is None else previous_manifest.entries,
                () if manifest is None else manifest.entries,
                edited_entries=resolved_edited_entries,
            )
            if committed != previous:
                self.set_document_trust(committed)

    def _authorize_code_execution(
        self,
        entries: CodeTrustEntrySource,
        *,
        focus_on_block: bool = False,
    ) -> bool:
        """Authorize executable entries with the current document decision."""
        return (
            self._issue_code_execution_capability(
                entries, focus_on_block=focus_on_block
            )
            is not None
        )

    def _apply_local_code_inventory_change(
        self,
        previous_entries: CodeTrustEntrySource,
        candidate_entries: CodeTrustEntrySource,
        evaluation_entries: CodeTrustEntrySource,
        change: Callable[[], None],
        *,
        focus_on_block: bool = False,
    ) -> bool:
        """Authorize evaluation, then apply and commit a code inventory change."""
        resolved_previous = tuple(
            previous_entries() if callable(previous_entries) else previous_entries
        )
        resolved_candidate = tuple(
            candidate_entries() if callable(candidate_entries) else candidate_entries
        )
        resolved_evaluation = tuple(
            evaluation_entries() if callable(evaluation_entries) else evaluation_entries
        )
        previous_identities = tuple(
            entry.document_identity() for entry in resolved_previous
        )
        previous_identity_set = frozenset(previous_identities)
        edited_entries = tuple(
            entry
            for entry in resolved_candidate
            if entry.document_identity() not in previous_identity_set
        )
        with self._local_code_edit(
            resolved_candidate,
            edited_entries=edited_entries,
            focus_on_block=focus_on_block,
        ) as capability:
            if not execution_capability_allows(capability, resolved_evaluation):
                if focus_on_block:
                    self._code_trust_banner.setFocus()
                return False
            change()
        return True

    def _review_code_candidate(
        self,
        entries: CodeTrustEntrySource,
        *,
        document_name: str,
        object_name: str,
        window_title: str,
    ) -> object | None:
        """Review external code and return a capability for only that candidate."""
        resolved_entries = tuple(entries() if callable(entries) else entries)
        if not resolved_entries:
            return None
        if self._CODE_TRUST_DOMAIN is None:
            raise RuntimeError("Code candidate review requires a trust domain")
        manifest = create_manifest(
            self._CODE_TRUST_DOMAIN,
            self._CODE_TRUST_POLICY_VERSION,
            resolved_entries,
        )
        return _review_external_code(
            self,
            manifest,
            document_name=document_name,
            object_name=object_name,
            window_title=window_title,
        )

    def _issue_code_execution_capability(
        self,
        entries: CodeTrustEntrySource,
        *,
        focus_on_block: bool = False,
    ) -> object | None:
        """Issue a capability that allows the complete execution request."""
        resolved_entries = tuple(entries() if callable(entries) else entries)
        if self._code_trust_local_edit_capability is not None and (
            execution_capability_allows(
                self._code_trust_local_edit_capability,
                resolved_entries,
            )
        ):
            return self._code_trust_local_edit_capability
        document_entries = resolved_entries
        if self._code_trust_entry_locator is not None:
            document_entries = self._code_trust_entry_locator(resolved_entries)
        if self._code_trust_capability_issuer is not None:
            capability = self._code_trust_capability_issuer(
                document_entries, focus_on_block=focus_on_block
            )
        else:
            trust, capability = issue_complete_execution_capability(
                self._document_trust,
                document_entries,
            )
            self.set_document_trust(trust, notify=False)
        if execution_capability_allows(capability, document_entries):
            return capability
        if focus_on_block:
            self._code_trust_banner.setFocus()
        return None

    def set_document_trust(
        self,
        trust: _DocumentTrust,
        *,
        notify: bool = True,
    ) -> _DocumentTrust:
        """Set standalone document trust and notify the feature when it changes."""
        changed = trust != self._document_trust
        self._document_trust = trust
        if self._code_trust_state_getter is None:
            self._code_trust_banner.setVisible(not document_trust_is_trusted(trust))
        if changed and notify:
            self._code_trust_changed()
        return trust

    def _code_trust_changed(self) -> None:
        """React after document trust changes."""

    def _review_code_trust(self) -> None:
        manifest = self._current_code_trust_manifest()
        if manifest is None:
            return
        if not manifest_has_code(manifest):
            self.set_document_trust(
                approve_document_trust(self._document_trust, manifest)
            )
            self._normalize_approved_provenance()
            return
        if not confirm_code_trust(
            self,
            manifest,
            document_name="Document",
            object_name="tool_code_trust_review_dialog",
            window_title="Review Stored Code",
        ):
            return
        self.set_document_trust(approve_document_trust(self._document_trust, manifest))
        self._normalize_approved_provenance()

    def showEvent(self, event: QtGui.QShowEvent | None) -> None:
        self._flush_restore_work(run_on_show_only=True)
        return super().showEvent(event)

    def closeEvent(self, event: QtGui.QCloseEvent | None) -> None:
        """Close without materializing optional work that was never requested."""
        # Teardown has no consumer for optional restored state, and running it here can
        # queue paints for widgets that Qt is already deleting.
        self._deferred_restore_work.clear()
        super().closeEvent(event)
        if event is None or event.isAccepted():
            self.abort_source_refresh(resume_pending=False)

    @property
    def _tool_display_name(self) -> str:
        """Display name of the tool, used in the ImageTool manager."""
        return self.__tool_display_name

    @_tool_display_name.setter
    def _tool_display_name(self, name: str) -> None:
        self.__tool_display_name = name

        if self.__tool_display_name:
            self.setWindowTitle(f"{self.tool_name}: {self.__tool_display_name}")
        else:
            self.setWindowTitle(self.tool_name)


class AnalysisWindow(ToolWindow):
    """Window that combines an analysis widget with a control panel.

    Parameters
    ----------
    data
        DataArray or NumPy array supplied to the analysis widget.
    title
        Window title. If omitted, use the DataArray name when one is available.
    layout
        ``"horizontal"`` places controls beside the analysis widget. ``"vertical"``
        places controls above or below it.
    data_is_input
        Pass `data` to the analysis widget during construction.
    analysisWidget
        Existing analysis widget or widget class. If omitted, use
        :class:`AnalysisWidgetBase`.
    *args, **kwargs
        Arguments used to construct the default analysis widget when `analysisWidget`
        is omitted, or to construct `analysisWidget` when it is a class.

    Notes
    -----
    The constructor creates a QApplication when one does not exist.
    """

    @property
    def data(self) -> xr.DataArray:
        return self._data_view(self._data)

    @data.setter
    def data(self, data: xr.DataArray) -> None:
        if self._uses_graph():
            self.update_inputs(self.validate_update_inputs({"data": data}))
        else:
            self._data = data

    def __init__(
        self,
        data,
        title=None,
        layout="horizontal",
        data_is_input=True,
        analysisWidget=None,
        *args,
        **kwargs,
    ) -> None:
        self.qapp = typing.cast(
            "QtWidgets.QApplication | None", QtWidgets.QApplication.instance()
        )
        if not self.qapp:
            self.qapp = QtWidgets.QApplication(sys.argv)
            self.qapp.setStyle("Fusion")

        super().__init__()

        self._data = parse_data(data)
        if title is None:
            title = self._data.name
        self.setWindowTitle("" if title is None else str(title))

        self._main = QtWidgets.QWidget(self)
        self.setCentralWidget(self._main)

        self.controlgroup = QtWidgets.QWidget()
        if layout == "vertical":
            layout = QtWidgets.QVBoxLayout(self._main)
            self.controls: QtWidgets.QBoxLayout = QtWidgets.QHBoxLayout(
                self.controlgroup
            )
        elif layout == "horizontal":
            layout = QtWidgets.QHBoxLayout(self._main)
            self.controls = QtWidgets.QVBoxLayout(self.controlgroup)
        else:
            raise ValueError("Layout must be 'vertical' or 'horizontal'.")

        if analysisWidget is None:
            self.aw = AnalysisWidgetBase(*args, **kwargs)
        elif isinstance(analysisWidget, type):
            self.aw = analysisWidget(*args, **kwargs)
        else:
            self.aw = analysisWidget

        for n in [
            "set_input",
            "add_roi",
            "axes",
            "hists",
            "images",
            # "set_pre_function",
            # "set_pre_function_args",
            # "set_main_function",
            # "set_main_function_args",
            # "refresh_output",
            # "refresh_all",
        ]:
            setattr(self, n, getattr(self.aw, n))
        for index, histogram in enumerate(self.aw.hists):
            self._register_plot_appearance(f"analysis-{index}", histogram)
        layout.addWidget(self.aw)
        layout.addWidget(self.controlgroup)

        layout.setContentsMargins(QtCore.QMargins(0, 0, 0, 0))
        layout.setSpacing(0)
        self.controlgroup.setContentsMargins(QtCore.QMargins(0, 0, 0, 0))
        if data_is_input:
            self.aw.set_input(data)

    def __post_init__(self, execute=None):
        with setup_qapp(execute) as execute:
            activate_window(self)

    def addParameterGroup(self, *args, **kwargs):
        group = ParameterGroup(*args, **kwargs)
        self.controls.addWidget(group)
        return group

    def closeEvent(self, event: QtGui.QCloseEvent | None) -> None:
        cb = typing.cast(
            "QtWidgets.QApplication", QtWidgets.QApplication.instance()
        ).clipboard()
        if event is not None and cb is not None and cb.text(cb.Mode.Clipboard) != "":
            pyperclip.copy(cb.text(cb.Mode.Clipboard))
        return super().closeEvent(event)


class AnalysisWidgetBase(pg.GraphicsLayoutWidget):
    """AnalysisWidgetBase.

    Parameters
    ----------
    orientation
        Sets the orientation of the plots, by default "vertical"
    num_ax
        Sets the number of axes.
    link
        Link axes, by default "both"
    cut_to_data
        Whether to remove outliers by adjusting color levels, by default "none"

    """

    def __init__(
        self,
        orientation: typing.Literal["vertical", "horizontal"] = "vertical",
        num_ax: int = 2,
        link: typing.Literal["x", "y", "both", "none"] = "both",
        cut_to_data: typing.Literal["in", "out", "both", "none"] = "none",
        **kwargs,
    ) -> None:
        initialize_plot_defaults()
        super().__init__(**kwargs)
        if orientation == "horizontal":
            self.is_vertical = False
        elif orientation == "vertical":
            self.is_vertical = True
        else:
            raise ValueError("Orientation must be 'vertical' or 'horizontal'.")
        self.cut_to_data = cut_to_data

        self.input: xr.DataArray | npt.NDArray | None = None

        self.initialize_layout(num_ax)

        for i in range(1, num_ax):
            if link in ("x", "both"):
                self.axes[i].setXLink(self.axes[0])
            if link in ("y", "both"):
                self.axes[i].setYLink(self.axes[0])

    def initialize_layout(self, nax: int) -> None:
        self.hists: pg.HistogramLUTItem = [pg.HistogramLUTItem() for _ in range(nax)]
        self.axes: list[pg.PlotItem] = [pg.PlotItem() for _ in range(nax)]
        self.images: list[xImageItem] = [
            xImageItem(axisOrder="row-major") for _ in range(nax)
        ]
        cmap = erlab.interactive.colors.pg_colormap_powernorm("terrain", 1.0, N=6)
        for i in range(nax):
            self.addItem(self.axes[i], *self.get_axis_pos(i))
            self.addItem(self.hists[i], *self.get_hist_pos(i))
            self.axes[i].addItem(self.images[i])
            self.hists[i].setImageItem(self.images[i])
            self.hists[i].gradient.setColorMap(cmap)
        self.roi = [None for _ in range(nax)]

    def get_axis_pos(self, ax):
        if self.is_vertical:
            return ax, 0, 1, 1
        return 0, 2 * ax, 1, 1

    def get_hist_pos(self, ax):
        if self.is_vertical:
            return ax, 1, 1, 1
        return 0, 2 * ax + 1, 1, 1

    def setStretchFactors(self, factors) -> None:
        for i, f in enumerate(factors):
            self.setStretchFactor(i, f)

    def setStretchFactor(self, i, factor) -> None:
        if self.is_vertical:
            self.ci.layout.setRowStretchFactor(i, factor)
        else:
            self.ci.layout.setColumnStretchFactor(i, factor)

    def set_input(self, data=None) -> None:
        if data is not None:
            self.input = parse_data(data)
            self.images[0].setDataArray(
                self.input, cut_to_data=self.cut_to_data in ("in", "both")
            )
            self.axes[0].autoRange()

    def add_roi(self, i: int) -> pg.ROI:
        vb: pg.ViewBox = self.axes[i].getViewBox()
        vb.updateAutoRange()
        vb.updateMatrix()
        rect = vb.itemBoundingRect(self.images[i])

        roi = pg.ROI(
            [-0.1, -0.5],
            [0.3, 0.5],
            parent=self.images[i],
            rotatable=False,
            resizable=True,
            maxBounds=rect,
        )
        roi.addScaleHandle([0.5, 1], [0.5, 0])
        roi.addScaleHandle([0.5, 0], [0.5, 1])
        roi.addScaleHandle([1, 0.5], [0, 0.5])
        roi.addScaleHandle([0, 0.5], [1, 0.5])
        self.axes[i].addItem(roi)
        roi.setZValue(10)

        self.roi[i] = roi
        return roi


class ComparisonWidget(AnalysisWidgetBase):
    def __init__(self, *args, **kwargs) -> None:
        kwargs["num_ax"] = 2
        super().__init__(*args, **kwargs)
        self.prefunc = lambda x: x
        self.mainfunc = lambda x: x
        self.prefunc_only_values = False
        self.mainfunc_only_values = False
        self.prefunc_kwargs: dict[str, typing.Any] = {}
        self.mainfunc_kwargs: dict[str, typing.Any] = {}

    def call_prefunc(self, x):
        xval = np.asarray(x) if self.prefunc_only_values else x
        return self.prefunc(xval, **self.prefunc_kwargs)

    def set_input(self, data=None) -> None:
        if data is not None:
            self.input_ = parse_data(data)

        self.input = self.call_prefunc(self.input_)
        if self.prefunc_only_values:
            if not isinstance(self.input, np.ndarray):
                raise TypeError(
                    "Pre-function must return a numpy array when `only_values` is True."
                )
            self.images[0].setImage(
                np.ascontiguousarray(self.input),
                rect=array_rect(self.input_),
                cut_to_data=self.cut_to_data in ("in", "both"),
            )
        else:
            if not isinstance(self.input, xr.DataArray):
                raise TypeError(
                    "Pre-function must return a DataArray when `only_values` is False."
                )
            self.images[0].setDataArray(
                self.input, cut_to_data=self.cut_to_data in ("in", "both")
            )
        self.axes[0].autoRange()

    def set_pre_function(self, func, only_values=False, **kwargs) -> None:
        self.prefunc_only_values = only_values
        self.prefunc = func
        self.set_pre_function_args(**kwargs)
        self.set_input()

    def set_main_function(self, func, only_values=False, **kwargs) -> None:
        self.mainfunc_only_values = only_values
        self.mainfunc = func
        self.set_main_function_args(**kwargs)
        self.refresh_output()

    def set_pre_function_args(self, **kwargs) -> None:
        for k, v in kwargs.items():
            self.prefunc_kwargs[k] = v
        self.refresh_output()

    def set_main_function_args(self, **kwargs) -> None:
        for k, v in kwargs.items():
            self.mainfunc_kwargs[k] = v
        self.refresh_output()

    def refresh_output(self) -> None:
        if self.mainfunc_only_values:
            self.output = self.mainfunc(np.asarray(self.input_), **self.mainfunc_kwargs)
            self.images[1].setImage(
                np.ascontiguousarray(self.output),
                rect=array_rect(self.input),
                cut_to_data=self.cut_to_data in ("out", "both"),
            )
        else:
            self.output = self.mainfunc(self.input_, **self.mainfunc_kwargs)
            self.images[1].setDataArray(
                self.output, cut_to_data=self.cut_to_data in ("out", "both")
            )

    def refresh_all(self) -> None:
        self.set_input()
        self.refresh_output()


class DictMenuBar(QtWidgets.QMenuBar):
    """Menu bar constructed from nested menu and action mappings.

    Parameters
    ----------
    parent
        Parent widget.
    **kwargs
        Named menu specifications passed to :meth:`add_items`. Created menus and
        actions are stored in `menu_dict` and `action_dict` under these names.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None, **kwargs) -> None:
        super().__init__(parent)

        self.menu_dict: dict[str, QtWidgets.QMenu] = {}
        self.action_dict: dict[str, QtWidgets.QAction] = {}

        self.add_items(**kwargs)

    def __getattribute__(self, __name: str, /) -> typing.Any:
        try:
            return super().__getattribute__(__name)
        except AttributeError:
            try:
                out: typing.Any = self.menu_dict[__name]
            except KeyError:
                out = self.action_dict[__name]
            warnings.warn(
                f"Menu or Action '{__name}' called as an attribute",
                PendingDeprecationWarning,
                stacklevel=2,
            )
            return out

    def add_items(self, **kwargs) -> None:
        self.parse_menu(self, **kwargs)

    def parse_menu(
        self, parent: QtWidgets.QMenuBar | QtWidgets.QMenu, **kwargs
    ) -> None:
        for name, opts in kwargs.items():
            menu_opt = opts.pop("menu", None)
            actions = opts.pop("actions", {})

            if menu_opt is None:
                title = opts.pop("title", None)
                icon = opts.pop("icon", None)
                if title is None:
                    title = name
                if icon is None:
                    menu = parent.addMenu(title)
                else:
                    menu = parent.addMenu(icon, title)
            else:
                if not isinstance(menu_opt, QtWidgets.QMenu):
                    raise TypeError("menu must be a QMenu instance")
                parent.addMenu(menu_opt)
                menu = menu_opt

            if menu is None:
                raise RuntimeError("Could not create menu")

            self.menu_dict[name] = menu

            for actname, actopts in actions.items():
                if isinstance(actopts, QtWidgets.QAction):
                    act = actopts
                    sep_before, sep_after = False, False
                else:
                    if "actions" in actopts or "menu" in actopts:
                        self.parse_menu(menu, **{actname: actopts})
                        continue
                    sep_before = actopts.pop("sep_before", False)
                    sep_after = actopts.pop("sep_after", False)
                    if "text" not in actopts:
                        actopts["text"] = actname
                    act = self.parse_action(actopts)
                if sep_before:
                    menu.addSeparator()
                menu.addAction(act)
                if (
                    act.text() is not None
                ):  # check whether it's a separator without text
                    self.action_dict[actname] = act
                if sep_after:
                    menu.addSeparator()

    def parse_action(self, actopts: dict):
        text = actopts.pop("text", None)
        tooltip = actopts.pop("tooltip", None)
        checkable = actopts.pop("checkable", None)
        shortcut = actopts.pop("shortcut", None)
        triggered = actopts.pop("triggered", None)
        toggled = actopts.pop("toggled", None)
        changed = actopts.pop("changed", None)
        separator = actopts.pop("separator", False)

        if shortcut is not None:
            shortcut = QtGui.QKeySequence(shortcut)

        parent = self.parent()
        if parent is None:
            parent = self

        action = QtGui.QAction(parent)
        if separator:
            action.setSeparator(separator)
            return action

        if text is not None:
            action.setText(text)
        if checkable is not None:
            action.setCheckable(checkable)
        if tooltip is not None:
            action.setToolTip(tooltip)
        if shortcut is not None:
            action.setShortcut(shortcut)
        if triggered is not None:
            action.triggered.connect(triggered)
        if toggled is not None:
            action.toggled.connect(toggled)
        if changed is not None:
            action.changed.connect(changed)
        return action


class ExclusiveComboGroup(QtCore.QObject):
    """A group of mutually exclusive comboboxes.

    Adapted from `<https://stackoverflow.com/a/66093311>`_.

    This group stores only weak references to the comboboxes, so it is necessary to keep
    a reference to the comboboxes elsewhere in the code.
    """

    def __init__(self, parent=None, exclude_first: bool = False) -> None:
        super().__init__(parent)
        self._combos: list[weakref.ref[QtWidgets.QComboBox]] = []
        self._role = QtCore.Qt.ItemDataRole.UserRole + 500
        self._exclude_first = exclude_first

    def addCombo(self, combo: QtWidgets.QComboBox) -> None:
        combo.activated.connect(lambda: self._handle_activated(combo))
        self._combos.append(weakref.ref(combo))

    def _handle_activated(self, target: QtWidgets.QComboBox) -> None:
        index = target.currentIndex()
        groupid = id(target)
        for cb in self._combos:
            combo = cb()
            if combo is None or combo is target:
                continue
            previous = combo.findData(groupid, self._role)

            view: QtWidgets.QAbstractItemView | None = combo.view()

            if isinstance(view, QtWidgets.QListView):
                if previous >= 0:
                    view.setRowHidden(previous, False)
                    combo.setItemData(previous, None, self._role)
                if (index > 0) or (index == 0 and not self._exclude_first):
                    combo.setItemData(index, groupid, self._role)
                    view.setRowHidden(index, True)


class IconButton(QtWidgets.QPushButton):
    """Convenience class for creating a QPushButton with a qtawesome icon (or a QIcon).

    This button adapts to dark mode changes by resetting the qtawesome cache when a
    color palette change is detected.

    Parameters
    ----------
    on : str or QIcon, optional
        The icon to display when the button is in the "on" state. If `off` is not
        provided, this will be the only icon displayed.
    off : str or QIcon, optional
        The icon to display when the button is in the "off" state. If provided, the
        button will be checkable, and the icon will change when the button is toggled.
    on_fallback : str or QIcon, optional
        Fallback icon for the "on" state if ``on`` is a null QIcon.
    off_fallback : str or QIcon, optional
        Fallback icon for the "off" state if ``off`` is a null QIcon.
    icon_kw : dict, optional
        Additional keyword arguments to pass to `qtawesome.icon()`. This can be used to
        customize the icon's appearance, such as size or color.
    **kwargs
        Additional keyword arguments passed to the QPushButton constructor.

    """

    def __init__(
        self,
        on: str | QtGui.QIcon | None = None,
        off: str | QtGui.QIcon | None = None,
        *,
        on_fallback: str | QtGui.QIcon | None = None,
        off_fallback: str | QtGui.QIcon | None = None,
        icon_kw: dict[str, typing.Any] | None = None,
        **kwargs,
    ) -> None:
        self.icon_key_on = None
        self.icon_key_off = None
        self._icon_kw = icon_kw or {}

        if isinstance(on_fallback, QtGui.QIcon) and on_fallback.isNull():
            raise ValueError("Fallback icon for `on` state cannot be a null QIcon.")
        if isinstance(off_fallback, QtGui.QIcon) and off_fallback.isNull():
            raise ValueError("Fallback icon for `off` state cannot be a null QIcon.")
        self._on_fallback = on_fallback
        self._off_fallback = off_fallback

        if on is not None:
            self.icon_key_on = on
            kwargs["icon"] = self.get_icon(self.icon_key_on)

        if off is not None:
            if on is None and kwargs["icon"] is None:
                raise ValueError("Icon for `on` state was not supplied.")
            self.icon_key_off = off
            kwargs.setdefault("checkable", True)

        super().__init__(**kwargs)
        self.toggled.connect(self.refresh_icons)

    def setChecked(self, value: bool) -> None:
        super().setChecked(value)
        self.refresh_icons()

    def get_icon(self, icon: str | QtGui.QIcon) -> QtGui.QIcon:
        if isinstance(icon, QtGui.QIcon) and icon.isNull():
            if icon == self.icon_key_on and self._on_fallback is not None:
                return self.get_icon(self._on_fallback)
            if icon == self.icon_key_off and self._off_fallback is not None:
                return self.get_icon(self._off_fallback)
        return qtawesome.icon(icon, **self._icon_kw) if isinstance(icon, str) else icon

    def refresh_icons(self) -> None:
        if self.icon_key_off is not None and self.isChecked():
            self.setIcon(self.get_icon(self.icon_key_off))
            return
        if self.icon_key_on is not None:
            self.setIcon(self.get_icon(self.icon_key_on))

    def changeEvent(self, evt: QtCore.QEvent | None) -> None:  # handles dark mode
        if evt is not None and evt.type() == QtCore.QEvent.Type.PaletteChange:
            qtawesome.reset_cache()
            self.refresh_icons()
        super().changeEvent(evt)


class IconActionButton(IconButton):
    """IconButton that supports linking to a QAction.

    Parameters
    ----------
    action : QtGui.QAction
        The QAction to be associated with this button.
    on : str or QIcon, optional
        The icon to display when the button is in the "on" state.
    off : str or QIcon, optional
        The icon to display when the button is in the "off" state. If `action` is not
        toggleable, this icon will never be displayed.
    text_from_action : bool, optional
        If True, the button's text will be set from the QAction's text. Otherwise, the
        text will be left empty.
    on_fallback : str or QIcon, optional
        Fallback icon for the "on" state if ``on`` is a null QIcon.
    off_fallback : str or QIcon, optional
        Fallback icon for the "off" state if ``off`` is a null QIcon.
    **kwargs
        Additional keyword arguments passed to the IconButton constructor.

    """

    def __init__(
        self,
        action: QtGui.QAction,
        on: str | QtGui.QIcon | None = None,
        off: str | QtGui.QIcon | None = None,
        text_from_action: bool = False,
        *,
        on_fallback: str | QtGui.QIcon | None = None,
        off_fallback: str | QtGui.QIcon | None = None,
        **kwargs,
    ):
        super().__init__(
            on=on, off=off, on_fallback=on_fallback, off_fallback=off_fallback, **kwargs
        )

        self._action: QtGui.QAction | None = None
        self.text_from_action = text_from_action
        self.setAction(action)

    def setAction(self, action: QtGui.QAction) -> None:
        """Associate a QAction with this button."""
        if self._action is not None and qt_is_valid(self._action):
            with contextlib.suppress(TypeError, RuntimeError):
                self._action.changed.disconnect(self._update_from_action)
            with contextlib.suppress(TypeError, RuntimeError):
                self.clicked.disconnect(self._action.trigger)

        self._action = action
        if qt_is_valid(action):
            self._update_from_action()
            action.changed.connect(self._update_from_action)
            self.clicked.connect(action.trigger)

    def _update_action_icon(self) -> None:
        """Update the icon of the associated QAction to match the button's icon."""
        action = self._action
        if action is None:
            return
        if not qt_is_valid(action):
            self._action = None
            return
        action.blockSignals(True)
        action.setIcon(self.icon())
        action.blockSignals(False)

    def _update_from_action(self) -> None:
        """Update the button's properties based on the associated QAction."""
        action = self._action
        if action is None or not qt_is_valid(action):
            self._action = None
            return

        if self.text_from_action:
            self.setText(action.text())
        self.setEnabled(action.isEnabled())
        self.setCheckable(action.isCheckable())
        self.setChecked(action.isChecked())
        self.setToolTip(action.toolTip())
        self.setWhatsThis(action.whatsThis())
        self._update_action_icon()

    def refresh_icons(self) -> None:
        super().refresh_icons()
        self._update_action_icon()


class IdentifierValidator(QtGui.QValidator):
    """Validator for Python identifiers.

    This validator checks if the input string is a valid Python identifier, and provides
    a fixup method to convert invalid identifiers into valid ones. Use with
    :class:`QtWidgets.QLineEdit` to restrict user input to valid Python identifiers.
    """

    def validate(
        self, input_str: str | None, pos: int
    ) -> tuple[QtGui.QValidator.State, str, int]:
        if input_str is None:
            return QtGui.QValidator.State.Intermediate, "", pos

        if (not input_str) or keyword.iskeyword(input_str):
            return QtGui.QValidator.State.Intermediate, input_str, pos

        if not input_str.isidentifier():
            return QtGui.QValidator.State.Invalid, input_str, pos

        return QtGui.QValidator.State.Acceptable, input_str, pos

    def fixup(self, input_str: str | None) -> str:
        return erlab.utils.misc._normalize_identifier(input_str)


class _GuidelineTargetItem(pg.TargetItem):
    """Target item that emits a signal when a drag starts."""

    sigPositionDragStarted = QtCore.Signal()  #: :meta private:

    def mouseDragEvent(self, ev) -> None:
        if (
            self.movable
            and ev.button() == QtCore.Qt.MouseButton.LeftButton
            and ev.isStart()
        ):
            self.sigPositionDragStarted.emit()
        super().mouseDragEvent(ev)


class RotatableLine(pg.InfiniteLine):
    """:class:`pyqtgraph.InfiniteLine` that rotates under drag.

    The position can be changed by providing a :class:`pyqtgraph.TargetItem` which will
    drag the line along with it.

    Using the constructor function :func:`make_crosshairs` is recommended for creating
    several lines at once.

    Parameters
    ----------
    offset
        Offset angle in degrees.
    target
        Target item to link the position of the line to.
    **kwargs
        Additional keyword arguments to pass to :class:`pyqtgraph.InfiniteLine`.

    Signals
    -------
    sigAngleChanged(float)
        Emitted when the angle of the line is changed.
    """

    sigAngleChanged = QtCore.Signal(float)  #: :meta private:
    _sigAngleChangeStarted = QtCore.Signal(float)  #: :meta private:
    _sigAngleDragStarted = QtCore.Signal()  #: :meta private:

    def __init__(
        self, offset: float = 0.0, target: pg.TargetItem | None = None, **kwargs
    ) -> None:
        self.offset: float = offset
        kwargs.setdefault("movable", True)
        super().__init__(**kwargs)

        if target is not None:
            self.set_target(target)

    @property
    def angle_effective(self) -> float:
        """The angle of the line relative to the initial angle."""
        return np.round(self.angle - self.offset - 90.0, 2)

    def link(self, other: typing.Self) -> None:
        """Link with another :class:`RotatableLine`.

        Providing another :class:`RotatableLine` will link the angles of both lines.
        """

        def _on_angle_changed_self(angle) -> None:
            self.blockSignals(True)
            self.setAngle(angle)
            self.blockSignals(False)
            self.sigAngleChanged.emit(angle)

        def _on_angle_changed_other(angle) -> None:
            other.blockSignals(True)
            other.setAngle(angle)
            other.blockSignals(False)
            other.sigAngleChanged.emit(angle)

        self._sigAngleChangeStarted.connect(_on_angle_changed_other)
        other._sigAngleChangeStarted.connect(_on_angle_changed_self)

    def setAngle(self, angle: float) -> None:
        self.viewTransformChanged()
        angle = angle % 180
        super().setAngle(np.round(angle + self.offset, 2))
        self._sigAngleChangeStarted.emit(angle)
        self.sigAngleChanged.emit(angle)

    def set_target(self, target: pg.TargetItem) -> None:
        target.sigPositionChanged.connect(lambda: self._target_moved(target))
        self.sigPositionChanged.connect(lambda: self._sync_target(target))

    def _sync_target(self, target: pg.TargetItem) -> None:
        target.blockSignals(True)
        target.setPos(self.pos())
        target.blockSignals(False)

    def _target_moved(self, target: pg.TargetItem) -> None:
        self.setPos(target.pos())

    def mouseDragEvent(self, ev) -> None:
        if self.movable and ev.button() == QtCore.Qt.MouseButton.LeftButton:
            if ev.isStart():
                self.moving = True
                self.cursorOffset = self.pos() - self.mapToParent(ev.buttonDownPos())
                self.startPosition = self.pos()
                self._sigAngleDragStarted.emit()
            ev.accept()

            if not self.moving:
                return

            lastpos = self.mapToParent(ev.pos())
            dx = lastpos.x() - self.startPosition.x()
            dy = lastpos.y() - self.startPosition.y()
            self.setAngle(np.rad2deg(np.arctan2(dy, dx)) - self.offset)

            self.sigDragged.emit(self)
            if ev.isFinish():
                self.moving = False

    def _computeBoundingRect(self):
        """RotatableLine debugging."""
        _ = self.getViewBox().size()
        return super()._computeBoundingRect()


def make_crosshairs(
    n: typing.Literal[1, 2, 3] = 1,
) -> list[pg.TargetItem | RotatableLine]:
    r"""Create a :class:`pyqtgraph.TargetItem` and associated `RotatableLine`\ s.

    Parameters
    ----------
    n
        Number of lines to create. Must be 1, 2, or 3. If 1, a single line is created.
        If 2, two lines are created at 0 and 90 degrees. If 3, three lines are created
        at 0, 120, and 240 degrees.

    """
    if n == 1:
        angles: tuple[int, ...] = (0,)
    elif n == 2:
        angles = (0, 90)
    else:
        angles = (0, 120, 240)

    target = _GuidelineTargetItem()
    lines = [RotatableLine(a, target, movable=True) for a in angles]

    for ln in lines:
        ln.set_target(target)

    for l0, l1 in itertools.combinations(lines, 2):
        l0.link(l1)

    return [*lines, target]


def _apply_qt_accent_color(html_string) -> str:
    """Replace accent colors in an HTML string with the system accent color.

    The formatting module uses a placeholder color for accent colors in HTML strings. If
    the Qt version supports it (Qt 6.6 or later), this function replaces the placeholder
    with the actual accent color of the system.

    """
    if hasattr(QtGui.QPalette.ColorRole, "Accent"):  # pragma: no branch
        # Accent color is available from Qt 6.6
        accent_color = QtWidgets.QApplication.palette().accent().color().name()
        html_string = html_string.replace(
            erlab.utils.formatting._DEFAULT_ACCENT_COLOR, accent_color
        )
    return html_string


class ChunkEditDialog(QtWidgets.QDialog):
    """Dialog to view and edit chunk sizes of a :class:`xarray.DataArray`."""

    def __init__(self, darr: xr.DataArray, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Edit Dask Chunks")
        self._darr = darr
        self.result_chunks: dict[
            Hashable, tuple[int, ...] | int | typing.Literal["auto"] | None
        ] = {}

        self._build_ui()
        self._populate_table()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)

        info_label = QtWidgets.QLabel(
            "Enter new chunk sizes as:"
            + erlab.utils.formatting.format_html_table(
                [
                    ["-1", "&emsp;", "Do not chunk along that dimension"],
                    ["None", "&emsp;", "Keep the current chunking"],
                    ["auto", "&emsp;", "Let dask choose automatically"],
                    ["single integer", "&emsp;", "Use fixed-size chunks of that size"],
                    [
                        "list of integers",
                        "&emsp;",
                        "Specify exact chunk sizes (comma-separated)",
                    ],
                ],
                header_cols=1,
            )
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        self.table = QtWidgets.QTableWidget(self)
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(
            ["Dimension", "Current chunks", "New chunks"]
        )
        horiz_hdr = self.table.horizontalHeader()
        vert_hdr = self.table.verticalHeader()
        if horiz_hdr:  # pragma: no branch
            horiz_hdr.setStretchLastSection(True)
        if vert_hdr:  # pragma: no branch
            vert_hdr.setVisible(False)
        layout.addWidget(self.table)

        btn_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

    def _populate_table(self) -> None:
        dims = list(self._darr.dims)
        self.table.setRowCount(len(dims))

        chunks: tuple[tuple[int, ...] | None, ...] = (
            self._darr.chunks or (None,) * self._darr.ndim
        )
        for row, dim in enumerate(dims):
            dim_item = QtWidgets.QTableWidgetItem(str(dim))
            dim_item.setFlags(
                QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
            )
            self.table.setItem(row, 0, dim_item)

            curr_chunks = chunks[row]
            if curr_chunks is None:
                current_str = "(not chunked)"
                default_new = "auto"
            else:
                if all(c == curr_chunks[0] for c in curr_chunks):
                    # All chunks are the same size
                    current_str = str(curr_chunks[0])
                else:
                    current_str = ", ".join(str(c) for c in curr_chunks)
                default_new = current_str

            current_item = QtWidgets.QTableWidgetItem(current_str)
            current_item.setFlags(
                QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
            )
            self.table.setItem(row, 1, current_item)

            new_item = QtWidgets.QTableWidgetItem(default_new)
            self.table.setItem(row, 2, new_item)

        self.table.resizeColumnsToContents()

    def _parse_chunk_string(
        self, s: str
    ) -> tuple[int, ...] | int | typing.Literal["auto"] | None:
        """Parse a user-entered string like "50, 50 30" -> [50, 50, 30].

        Also allow "auto", "None", and a single int.
        """
        s = s.strip()
        if s == "auto":
            return "auto"
        if s.casefold() == "None".casefold():
            return None
        try:
            return int(s)
        except ValueError:
            pass

        # Must be list of numbers (comma separated)
        return tuple(int(p.strip()) for p in s.split(","))

    def accept(self) -> None:
        new_chunks: dict[
            Hashable, tuple[int, ...] | int | typing.Literal["auto"] | None
        ] = {}
        errors: list[str] = []

        for row, (dim, size) in enumerate(self._darr.sizes.items()):
            new_item = self.table.item(row, 2)
            text = new_item.text() if new_item is not None else ""
            try:
                parsed = self._parse_chunk_string(text)
            except ValueError:
                errors.append(f"{dim}: invalid input '{text}'.")
                continue

            if isinstance(parsed, tuple) and sum(parsed) != size:
                errors.append(
                    f"{dim}: chunk sizes sum to {sum(parsed)}, but the "
                    f"dimension length is {size}."
                )
                continue

            if not parsed:
                continue

            new_chunks[dim] = parsed

        if errors:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid chunks",
                "Some dimensions have invalid chunk specs:\n\n" + "\n".join(errors),
            )
            return

        self.result_chunks = new_chunks
        super().accept()


class ResizingLineEdit(QtWidgets.QLineEdit):
    """:class:`QtWidgets.QLineEdit` that resizes itself to fit the text.

    This line edit automatically adjusts its size to fit the content as the user types.
    Adopted from `<https://stackoverflow.com/a/73663065>`_.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.textChanged.connect(self._on_text_changed)

    @QtCore.Slot(str)
    def _on_text_changed(self, text):
        font_metrics = QtGui.QFontMetrics(self.font())

        tm = self.textMargins()
        tm_size = QtCore.QSize(tm.left() + tm.right(), tm.top() + tm.bottom())

        cm = self.contentsMargins()
        cm_size = QtCore.QSize(cm.left() + cm.right(), cm.top() + cm.bottom())

        contents_size = (
            font_metrics.size(0, text) + tm_size + cm_size + QtCore.QSize(8, 4)
        )

        self.setFixedSize(
            self.style().sizeFromContents(
                QtWidgets.QStyle.ContentsType.CT_LineEdit, None, contents_size, self
            )
        )


class SingleLinePlainTextEdit(QtWidgets.QPlainTextEdit):
    """A QPlainTextEdit constrained to a single line (LineEdit-like).

    This mainly exists to allow for syntax highlighting in a single-line text input.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTabChangesFocus(True)
        self.setFixedHeight(self.fontMetrics().height() + 10)

    def keyPressEvent(self, e: QtGui.QKeyEvent | None) -> None:
        if e and e.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
            e.ignore()
            return
        super().keyPressEvent(e)

    def insertFromMimeData(self, source: QtCore.QMimeData | None) -> None:
        if source:  # pragma: no branch
            # Strip newlines on paste/drop
            text = source.text().replace("\r", "").replace("\n", "")
            self.insertPlainText(text)

    def setText(self, text: str) -> None:
        """Set the text of the widget, replacing newlines with spaces."""
        text = text.replace("\r", " ").replace("\n", " ")
        super().setPlainText(text)

    def text(self) -> str:
        """Get the text of the widget."""
        return self.toPlainText()


class PythonHighlighter(QtGui.QSyntaxHighlighter):
    """Syntax highlighter for Python code using Pygments."""

    def __init__(
        self, document: QtGui.QTextDocument | None = None, *, style: str | None = None
    ):
        import pygments.lexers

        super().__init__(document)

        self._lexer = pygments.lexers.PythonLexer()
        if style is None:  # pragma: no branch
            style = (
                "github-dark" if erlab.interactive.colors.is_dark_mode() else "default"
            )
        self._formats = self._build_formats(style)
        self._doc_rev: int = -1
        self._dirty: bool = True
        self._building_cache: bool = False
        self._block_spans: dict[int, list[tuple[int, int, QtGui.QTextCharFormat]]] = {}

        self._rehighlight_timer = QtCore.QTimer(self)
        self._rehighlight_timer.setSingleShot(True)
        self._rehighlight_timer.timeout.connect(self._do_rehighlight)

        doc = self.document()
        if doc is not None:
            doc.contentsChanged.connect(self._mark_dirty)

    def setDocument(self, doc: QtGui.QTextDocument | None) -> None:
        old = None
        try:
            old = self.document()
        except RuntimeError:
            old = None

        if old is not None:
            with contextlib.suppress(Exception):
                old.contentsChanged.disconnect(self._mark_dirty)

        super().setDocument(doc)

        self._dirty = True
        self._doc_rev = -1
        self._block_spans.clear()

        if doc is not None:
            doc.contentsChanged.connect(self._mark_dirty)

        self._mark_dirty()

    @QtCore.Slot()
    def _mark_dirty(self) -> None:
        self._dirty = True
        if not self._rehighlight_timer.isActive():
            self._rehighlight_timer.start(0)

    @QtCore.Slot()
    def _do_rehighlight(self) -> None:
        try:
            doc = self.document()
        except RuntimeError:
            return
        if doc is None or self._building_cache:
            return
        super().rehighlight()

    def _build_formats(self, style: str) -> dict:
        import pygments.styles
        import pygments.token

        fmts: dict = {}

        style_obj = pygments.styles.get_style_by_name(style)

        def make(fmt_str: str) -> QtGui.QTextCharFormat:
            f = QtGui.QTextCharFormat()
            if not fmt_str:
                return f
            for p in fmt_str.split():
                if p.startswith("#") and len(p) in (4, 7):
                    f.setForeground(QtGui.QColor(p))
                elif p == "bold":
                    f.setFontWeight(QtGui.QFont.Weight.Bold)
                elif p == "italic":
                    f.setFontItalic(True)
                elif p == "underline":
                    f.setFontUnderline(True)
            return f

        for tok, fmt_str in style_obj.styles.items():
            if fmt_str:
                fmts[tok] = make(fmt_str)

        fmts.setdefault(pygments.token.Operator, make("bold"))
        return fmts

    def _format_for_token(self, tok) -> QtGui.QTextCharFormat:
        t = tok
        while t is not None:
            f = self._formats.get(t)
            if f is not None:
                return f
            t = t.parent
        return QtGui.QTextCharFormat()

    def _relex_document_if_needed(self) -> None:
        import pygments
        import pygments.token

        try:
            doc = self.document()
        except RuntimeError:
            return
        if doc is None:  # pragma: no cover
            return

        rev = doc.revision()
        if not self._dirty and rev == self._doc_rev:
            return

        self._building_cache = True
        try:
            text = doc.toPlainText()
            self._block_spans.clear()

            blocks: list[QtGui.QTextBlock] = []
            b = doc.firstBlock()
            while b.isValid():
                blocks.append(b)
                b = b.next()

            if not blocks:
                self._doc_rev = rev
                self._dirty = False
                return

            block_positions = [blk.position() for blk in blocks]
            block_positions.append(len(text) + 1)

            def block_index_for_pos(pos: int) -> int:
                i = bisect.bisect_right(block_positions, pos) - 1
                return 0 if i < 0 else (len(blocks) - 1 if i >= len(blocks) else i)

            abs_pos = 0
            for tok, val in pygments.lex(text, self._lexer):
                if not val:
                    continue

                f = self._format_for_token(tok)
                if f.isEmpty() and tok is not pygments.token.Operator:
                    abs_pos += len(val)
                    continue

                start = abs_pos
                end = abs_pos + len(val)

                s = start
                while s < end:
                    bi = block_index_for_pos(s)
                    blk = blocks[bi]
                    blk_start = blk.position()
                    blk_end = blk_start + blk.length()  # includes newline
                    seg_end = min(end, blk_end)

                    col_start = s - blk_start
                    seg_len = seg_end - s
                    if seg_len > 0:
                        self._block_spans.setdefault(bi, []).append(
                            (col_start, seg_len, f)
                        )
                    s = seg_end

                abs_pos = end

            self._doc_rev = rev
            self._dirty = False
        finally:
            self._building_cache = False

    def highlightBlock(self, text: str | None) -> None:
        self._relex_document_if_needed()
        bi = self.currentBlock().blockNumber()
        for start, length, f in self._block_spans.get(bi, ()):
            self.setFormat(start, length, f)


class _PythonCodeLineNumberArea(QtWidgets.QWidget):
    def __init__(self, editor: PythonCodeEditor) -> None:
        super().__init__(editor)
        self._editor = editor
        self.setObjectName("pythonCodeEditorLineNumberArea")

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(self._editor._line_number_area_width(), 0)

    def paintEvent(self, event: QtGui.QPaintEvent | None) -> None:
        if event is not None:
            self._editor._paint_line_number_area(event)


class PythonCodeEditor(QtWidgets.QTextEdit):
    """Python code editor with syntax highlighting and block indentation."""

    sigTextEditingStarted = QtCore.Signal()  #: :meta private:
    sigTextEditingSettled = QtCore.Signal(str)  #: :meta private:

    TAB_SPACES = 4
    TEXT_EDITING_SETTLE_DELAY_MS = 800
    _PAIR_DELIMITERS: typing.ClassVar[dict[str, str]] = {
        "(": ")",
        "[": "]",
        "{": "}",
        '"': '"',
        "'": "'",
    }
    _CLOSING_DELIMITERS: typing.ClassVar[set[str]] = {")", "]", "}", '"', "'"}
    _QUOTE_DELIMITERS: typing.ClassVar[set[str]] = {'"', "'"}

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._line_number_area = _PythonCodeLineNumberArea(self)
        self._text_editing_active = False
        self._text_editing_settle_timer = QtCore.QTimer(self)
        self._text_editing_settle_timer.setSingleShot(True)
        self._text_editing_settle_timer.setInterval(self.TEXT_EDITING_SETTLE_DELAY_MS)
        self._text_editing_settle_timer.timeout.connect(
            self._finish_text_editing_activity
        )
        self.setAcceptRichText(False)
        self.setFont(
            QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        )
        document = self._text_document()
        self.highlighter = PythonHighlighter(document)
        document.contentsChange.connect(self._mark_text_editing_activity)
        document.blockCountChanged.connect(
            lambda _count: self._update_line_number_area_width()
        )
        document.contentsChanged.connect(self._line_number_area.update)
        self.cursorPositionChanged.connect(self._line_number_area.update)
        scroll_bar = self.verticalScrollBar()
        if scroll_bar is None:
            raise RuntimeError("PythonCodeEditor has no vertical scroll bar")
        scroll_bar.valueChanged.connect(lambda _value: self._line_number_area.update())
        self._update_line_number_area_width()

    def _text_document(self) -> QtGui.QTextDocument:
        document = self.document()
        if document is None:
            raise RuntimeError("PythonCodeEditor has no text document")
        return document

    def keyPressEvent(self, e: QtGui.QKeyEvent | None) -> None:
        if e is not None:
            key = e.key()
            mods = e.modifiers()

            is_tab = key == QtCore.Qt.Key.Key_Tab
            is_backtab = key == QtCore.Qt.Key.Key_Backtab
            shift = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)

            if self._handle_line_shortcut(key, mods):
                e.accept()
                return

            if (
                key == QtCore.Qt.Key.Key_Z
                and bool(mods & QtCore.Qt.KeyboardModifier.AltModifier)
                and not bool(
                    mods
                    & (
                        QtCore.Qt.KeyboardModifier.ControlModifier
                        | QtCore.Qt.KeyboardModifier.MetaModifier
                    )
                )
            ):
                self.toggle_line_wrap()
                e.accept()
                return

            if (
                key == QtCore.Qt.Key.Key_Backspace
                and self._plain_edit_modifiers(mods)
                and self._delete_empty_pair()
            ):
                e.accept()
                return

            if self._text_input_modifiers(mods) and self._handle_pair_text(e.text()):
                e.accept()
                return

            if (is_tab or is_backtab) and not (
                mods & QtCore.Qt.KeyboardModifier.ControlModifier
            ):
                cursor = self.textCursor()
                if is_backtab or (is_tab and shift):
                    self._unindent(cursor, self.TAB_SPACES)
                else:
                    self._indent(cursor, self.TAB_SPACES)
                e.accept()
                return

        super().keyPressEvent(e)

    def resizeEvent(self, event: QtGui.QResizeEvent | None) -> None:
        super().resizeEvent(event)
        self._update_line_number_area_geometry()

    def changeEvent(self, event: QtCore.QEvent | None) -> None:
        super().changeEvent(event)
        if not hasattr(self, "_line_number_area"):
            return
        if event is not None and event.type() in {
            QtCore.QEvent.Type.FontChange,
            QtCore.QEvent.Type.PaletteChange,
            QtCore.QEvent.Type.StyleChange,
        }:
            self._update_line_number_area_width()

    def setLineWrapMode(self, mode: QtWidgets.QTextEdit.LineWrapMode) -> None:
        super().setLineWrapMode(mode)
        if hasattr(self, "_line_number_area"):
            self._line_number_area.update()

    def toggle_line_wrap(self) -> None:
        """Toggle editor line wrapping."""
        mode = (
            QtWidgets.QTextEdit.LineWrapMode.WidgetWidth
            if self.lineWrapMode() == QtWidgets.QTextEdit.LineWrapMode.NoWrap
            else QtWidgets.QTextEdit.LineWrapMode.NoWrap
        )
        self.setLineWrapMode(mode)

    def set_text_editing_settle_delay(self, delay_ms: int) -> None:
        """Set the quiet interval used to mark text editing as settled."""
        self._text_editing_settle_timer.setInterval(max(0, delay_ms))

    def text_editing_settle_delay(self) -> int:
        """Return the quiet interval used to mark text editing as settled."""
        return self._text_editing_settle_timer.interval()

    def text_editing_active(self) -> bool:
        """Return whether the document is in an active editing burst."""
        return self._text_editing_active

    def reset_text_editing_activity(self) -> None:
        """Clear pending editing activity without emitting settled-text signals."""
        self._text_editing_settle_timer.stop()
        self._text_editing_active = False

    @staticmethod
    def python_syntax_error_for_text(code: str) -> SyntaxError | None:
        """Return the Python syntax error for *code*, or ``None`` if it parses."""
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return exc
        return None

    def python_syntax_error(self, code: str | None = None) -> SyntaxError | None:
        """Return the Python syntax error for *code* or the editor contents."""
        return self.python_syntax_error_for_text(
            self.toPlainText() if code is None else code
        )

    def has_valid_python_syntax(self, code: str | None = None) -> bool:
        """Return whether *code* or the editor contents parse as Python."""
        return self.python_syntax_error(code) is None

    def _mark_text_editing_activity(
        self, _position: int, chars_removed: int, chars_added: int
    ) -> None:
        if not chars_removed and not chars_added:
            return
        if not self._text_editing_active:
            self._text_editing_active = True
            self.sigTextEditingStarted.emit()
        self._text_editing_settle_timer.start()

    def _finish_text_editing_activity(self) -> None:
        if not self._text_editing_active:
            return
        self._text_editing_active = False
        self.sigTextEditingSettled.emit(self.toPlainText())

    @staticmethod
    def _plain_edit_modifiers(mods: QtCore.Qt.KeyboardModifier) -> bool:
        return not bool(
            mods
            & (
                QtCore.Qt.KeyboardModifier.ControlModifier
                | QtCore.Qt.KeyboardModifier.AltModifier
                | QtCore.Qt.KeyboardModifier.MetaModifier
            )
        )

    @staticmethod
    def _text_input_modifiers(mods: QtCore.Qt.KeyboardModifier) -> bool:
        return not bool(
            mods
            & (
                QtCore.Qt.KeyboardModifier.ControlModifier
                | QtCore.Qt.KeyboardModifier.AltModifier
                | QtCore.Qt.KeyboardModifier.MetaModifier
            )
        )

    def _handle_line_shortcut(self, key: int, mods: QtCore.Qt.KeyboardModifier) -> bool:
        ctrl_or_meta = bool(
            mods
            & (
                QtCore.Qt.KeyboardModifier.ControlModifier
                | QtCore.Qt.KeyboardModifier.MetaModifier
            )
        )
        alt = bool(mods & QtCore.Qt.KeyboardModifier.AltModifier)
        shift = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)
        if (
            key == QtCore.Qt.Key.Key_Slash
            and ctrl_or_meta
            and not alt
            and self._toggle_line_comments()
        ):
            return True
        if (
            key in (QtCore.Qt.Key.Key_Up, QtCore.Qt.Key.Key_Down)
            and alt
            and not ctrl_or_meta
        ):
            offset = -1 if key == QtCore.Qt.Key.Key_Up else 1
            if shift:
                return self._duplicate_selected_lines(offset)
            return self._move_selected_lines(offset)
        return False

    def _handle_pair_text(self, text: str) -> bool:
        if len(text) != 1:
            return False
        if text in self._CLOSING_DELIMITERS and self._skip_closing_delimiter(text):
            return True
        close = self._PAIR_DELIMITERS.get(text)
        if close is None:
            return False
        cursor = self.textCursor()
        if (
            text in self._QUOTE_DELIMITERS
            and not cursor.hasSelection()
            and not self._should_auto_pair_quote(cursor)
        ):
            return False
        if cursor.hasSelection():
            self._surround_selection(text, close)
        else:
            self._insert_pair(text, close)
        return True

    def _insert_pair(self, open_text: str, close_text: str) -> None:
        cursor = self.textCursor()
        position = cursor.position()
        cursor.beginEditBlock()
        cursor.insertText(open_text + close_text)
        cursor.setPosition(position + len(open_text))
        cursor.endEditBlock()
        self.setTextCursor(cursor)

    def _surround_selection(self, open_text: str, close_text: str) -> None:
        cursor = self.textCursor()
        start = cursor.selectionStart()
        end = cursor.selectionEnd()
        cursor_at_start = cursor.position() == start
        cursor.beginEditBlock()
        cursor.setPosition(start)
        cursor.insertText(open_text)
        cursor.setPosition(end + len(open_text))
        cursor.insertText(close_text)
        if cursor_at_start:
            cursor.setPosition(end + len(open_text))
            cursor.setPosition(
                start + len(open_text), QtGui.QTextCursor.MoveMode.KeepAnchor
            )
        else:
            cursor.setPosition(start + len(open_text))
            cursor.setPosition(
                end + len(open_text), QtGui.QTextCursor.MoveMode.KeepAnchor
            )
        cursor.endEditBlock()
        self.setTextCursor(cursor)

    def _skip_closing_delimiter(self, text: str) -> bool:
        cursor = self.textCursor()
        if cursor.hasSelection() or self._next_character(cursor) != text:
            return False
        cursor.movePosition(QtGui.QTextCursor.MoveOperation.NextCharacter)
        self.setTextCursor(cursor)
        return True

    def _delete_empty_pair(self) -> bool:
        cursor = self.textCursor()
        if cursor.hasSelection():
            return False
        previous = self._previous_character(cursor)
        next_character = self._next_character(cursor)
        if not previous or self._PAIR_DELIMITERS.get(previous) != next_character:
            return False
        position = cursor.position()
        cursor.beginEditBlock()
        cursor.setPosition(position - 1)
        cursor.setPosition(position + 1, QtGui.QTextCursor.MoveMode.KeepAnchor)
        cursor.removeSelectedText()
        cursor.endEditBlock()
        self.setTextCursor(cursor)
        return True

    def _previous_character(self, cursor: QtGui.QTextCursor) -> str:
        position = cursor.position()
        if position <= 0:
            return ""
        return self.toPlainText()[position - 1]

    def _next_character(self, cursor: QtGui.QTextCursor) -> str:
        position = cursor.position()
        text = self.toPlainText()
        if position >= len(text):
            return ""
        return text[position]

    def _should_auto_pair_quote(self, cursor: QtGui.QTextCursor) -> bool:
        previous = self._previous_character(cursor)
        next_character = self._next_character(cursor)
        if previous == "\\":
            return False
        return not (
            self._identifier_character(previous)
            or self._identifier_character(next_character)
        )

    @staticmethod
    def _identifier_character(text: str) -> bool:
        return bool(text) and (text.isalnum() or text == "_")

    def _toggle_line_comments(self) -> bool:
        cursor = self.textCursor()
        cursor_at_start = cursor.hasSelection() and (
            cursor.position() == cursor.selectionStart()
        )
        lines, offsets = self._document_lines_and_offsets()
        start_line, end_line, start_col, end_col, has_selection = (
            self._selected_line_range(cursor, lines, offsets)
        )
        selected_lines = lines[start_line : end_line + 1]
        non_empty = [line for line in selected_lines if line.strip()]
        uncomment = bool(non_empty) and all(
            self._line_comment_column(line) is not None for line in non_empty
        )
        new_lines = list(lines)
        deltas: dict[int, tuple[int, int]] = {}
        for line_number in range(start_line, end_line + 1):
            line = new_lines[line_number]
            indent = len(line) - len(line.lstrip(" \t"))
            if uncomment:
                comment_column = self._line_comment_column(line)
                if comment_column is None:
                    continue
                remove_count = 2 if line[comment_column:].startswith("# ") else 1
                new_lines[line_number] = (
                    line[:comment_column] + line[comment_column + remove_count :]
                )
                deltas[line_number] = (comment_column, -remove_count)
            else:
                new_lines[line_number] = line[:indent] + "# " + line[indent:]
                deltas[line_number] = (indent, 2)

        self._replace_document_text("\n".join(new_lines))
        self._restore_line_cursor(
            start_line,
            end_line,
            self._adjust_line_column(start_line, start_col, deltas),
            self._adjust_line_column(end_line, end_col, deltas),
            has_selection,
            cursor_at_start,
        )
        return True

    @staticmethod
    def _line_comment_column(line: str) -> int | None:
        indent = len(line) - len(line.lstrip(" \t"))
        return indent if line[indent:].startswith("#") else None

    @staticmethod
    def _adjust_line_column(
        line_number: int,
        column: int,
        deltas: dict[int, tuple[int, int]],
    ) -> int:
        edit = deltas.get(line_number)
        if edit is None:
            return column
        edit_column, delta = edit
        if column < edit_column:
            return column
        return max(edit_column, column + delta)

    def _move_selected_lines(self, offset: int) -> bool:
        cursor = self.textCursor()
        cursor_at_start = cursor.hasSelection() and (
            cursor.position() == cursor.selectionStart()
        )
        lines, offsets = self._document_lines_and_offsets()
        start_line, end_line, start_col, end_col, has_selection = (
            self._selected_line_range(cursor, lines, offsets)
        )
        if offset < 0:
            if start_line == 0:
                return True
            block = lines[start_line : end_line + 1]
            new_lines = [
                *lines[: start_line - 1],
                *block,
                lines[start_line - 1],
                *lines[end_line + 1 :],
            ]
            new_start = start_line - 1
            new_end = end_line - 1
        else:
            if end_line >= len(lines) - 1:
                return True
            block = lines[start_line : end_line + 1]
            new_lines = [
                *lines[:start_line],
                lines[end_line + 1],
                *block,
                *lines[end_line + 2 :],
            ]
            new_start = start_line + 1
            new_end = end_line + 1
        self._replace_document_text("\n".join(new_lines))
        self._restore_line_cursor(
            new_start,
            new_end,
            start_col,
            end_col,
            has_selection,
            cursor_at_start,
        )
        return True

    def _duplicate_selected_lines(self, offset: int) -> bool:
        cursor = self.textCursor()
        cursor_at_start = cursor.hasSelection() and (
            cursor.position() == cursor.selectionStart()
        )
        lines, offsets = self._document_lines_and_offsets()
        start_line, end_line, start_col, end_col, has_selection = (
            self._selected_line_range(cursor, lines, offsets)
        )
        block = lines[start_line : end_line + 1]
        if offset < 0:
            new_lines = [*lines[:start_line], *block, *lines[start_line:]]
            new_start = start_line
            new_end = start_line + len(block) - 1
        else:
            new_lines = [*lines[: end_line + 1], *block, *lines[end_line + 1 :]]
            new_start = end_line + 1
            new_end = end_line + len(block)
        self._replace_document_text("\n".join(new_lines))
        self._restore_line_cursor(
            new_start,
            new_end,
            start_col,
            end_col,
            has_selection,
            cursor_at_start,
        )
        return True

    def _document_lines_and_offsets(self) -> tuple[list[str], list[int]]:
        lines = self.toPlainText().split("\n")
        offsets: list[int] = []
        position = 0
        for index, line in enumerate(lines):
            offsets.append(position)
            position += len(line)
            if index < len(lines) - 1:
                position += 1
        return lines, offsets

    @staticmethod
    def _line_column_for_position(
        position: int, lines: list[str], offsets: list[int]
    ) -> tuple[int, int]:
        line_number = bisect.bisect_right(offsets, position) - 1
        line_number = max(0, min(line_number, len(lines) - 1))
        return line_number, min(
            position - offsets[line_number], len(lines[line_number])
        )

    def _selected_line_range(
        self,
        cursor: QtGui.QTextCursor,
        lines: list[str],
        offsets: list[int],
    ) -> tuple[int, int, int, int, bool]:
        start = cursor.selectionStart()
        end = cursor.selectionEnd()
        start_line, start_col = self._line_column_for_position(start, lines, offsets)
        end_line, end_col = self._line_column_for_position(end, lines, offsets)
        has_selection = cursor.hasSelection()
        if has_selection and end > start and end_col == 0 and end_line > start_line:
            end_line -= 1
            end_col = len(lines[end_line])
        return start_line, end_line, start_col, end_col, has_selection

    def _replace_document_text(self, text: str) -> None:
        cursor = QtGui.QTextCursor(self.document())
        cursor.beginEditBlock()
        cursor.select(QtGui.QTextCursor.SelectionType.Document)
        cursor.insertText(text)
        cursor.endEditBlock()

    def _restore_line_cursor(
        self,
        start_line: int,
        end_line: int,
        start_col: int,
        end_col: int,
        has_selection: bool,
        cursor_at_start: bool,
    ) -> None:
        lines, offsets = self._document_lines_and_offsets()
        start_line = max(0, min(start_line, len(lines) - 1))
        end_line = max(0, min(end_line, len(lines) - 1))
        start_position = offsets[start_line] + min(start_col, len(lines[start_line]))
        end_position = offsets[end_line] + min(end_col, len(lines[end_line]))
        cursor = self.textCursor()
        if has_selection and cursor_at_start:
            cursor.setPosition(end_position)
            cursor.setPosition(start_position, QtGui.QTextCursor.MoveMode.KeepAnchor)
        else:
            cursor.setPosition(start_position)
        if has_selection and not cursor_at_start:
            cursor.setPosition(end_position, QtGui.QTextCursor.MoveMode.KeepAnchor)
        self.setTextCursor(cursor)

    def _line_number_area_width(self) -> int:
        digits = len(str(max(1, self._text_document().blockCount())))
        font_width = self.fontMetrics().horizontalAdvance("9")
        style = self.style()
        frame_width = (
            style.pixelMetric(QtWidgets.QStyle.PixelMetric.PM_DefaultFrameWidth)
            if style is not None
            else 0
        )
        return frame_width + 8 + font_width * digits

    def _update_line_number_area_width(self) -> None:
        self.setViewportMargins(self._line_number_area_width(), 0, 0, 0)
        self._update_line_number_area_geometry()
        self._line_number_area.update()

    def _update_line_number_area_geometry(self) -> None:
        contents = self.contentsRect()
        self._line_number_area.setGeometry(
            QtCore.QRect(
                contents.left(),
                contents.top(),
                self._line_number_area_width(),
                contents.height(),
            )
        )

    def _paint_line_number_area(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self._line_number_area)
        palette = self.palette()
        painter.fillRect(event.rect(), palette.color(QtGui.QPalette.ColorRole.Window))
        painter.setPen(
            palette.color(
                QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.Text
            )
        )

        block = self.cursorForPosition(QtCore.QPoint(0, 0)).block()
        bottom = event.rect().bottom()
        width = self._line_number_area.width() - 4
        height = self.fontMetrics().height()
        while block.isValid():
            cursor = QtGui.QTextCursor(block)
            rect = self.cursorRect(cursor)
            if rect.top() > bottom:
                break
            if block.isVisible() and rect.bottom() >= event.rect().top():
                painter.drawText(
                    0,
                    rect.top(),
                    width,
                    height,
                    QtCore.Qt.AlignmentFlag.AlignRight,
                    str(block.blockNumber() + 1),
                )
            block = block.next()
        painter.end()

    def _indent(self, cursor: QtGui.QTextCursor, n: int) -> None:
        text = " " * n
        cursor.beginEditBlock()
        if cursor.hasSelection():
            self._for_each_selected_block(cursor, lambda c: c.insertText(text))
        else:
            cursor.insertText(text)
        cursor.endEditBlock()

    def _unindent(self, cursor: QtGui.QTextCursor, n: int) -> None:
        cursor.beginEditBlock()

        def unindent_block(c: QtGui.QTextCursor) -> None:
            c.movePosition(QtGui.QTextCursor.MoveOperation.StartOfBlock)

            c.movePosition(
                QtGui.QTextCursor.MoveOperation.Right,
                QtGui.QTextCursor.MoveMode.KeepAnchor,
                1,
            )
            if c.selectedText() == "\t":
                c.removeSelectedText()
                return
            c.clearSelection()

            removed = 0
            while removed < n:
                c.movePosition(QtGui.QTextCursor.MoveOperation.StartOfBlock)
                c.movePosition(
                    QtGui.QTextCursor.MoveOperation.Right,
                    QtGui.QTextCursor.MoveMode.KeepAnchor,
                    1,
                )
                if c.selectedText() == " ":
                    c.removeSelectedText()
                    removed += 1
                else:
                    c.clearSelection()
                    break

        if cursor.hasSelection():
            self._for_each_selected_block(cursor, unindent_block)
        else:
            unindent_block(cursor)

        cursor.endEditBlock()

    def _for_each_selected_block(
        self, cursor: QtGui.QTextCursor, fn: Callable[[QtGui.QTextCursor], None]
    ) -> None:
        start = cursor.selectionStart()
        end = cursor.selectionEnd()

        c = QtGui.QTextCursor(cursor.document())
        c.setPosition(start)
        start_block = c.blockNumber()

        c.setPosition(end)
        end_block = c.blockNumber()

        c.setPosition(start)
        c.movePosition(QtGui.QTextCursor.MoveOperation.StartOfBlock)

        for _ in range(start_block, end_block + 1):
            fn(c)
            c.movePosition(QtGui.QTextCursor.MoveOperation.NextBlock)
