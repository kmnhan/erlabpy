"""Interactive tool for setting initial conditions for curve fitting."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import json
import logging
import pathlib
import re
import threading
import time
import traceback
import typing
import warnings
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import CancelledError

import numpy as np
import pydantic
import pyqtgraph as pg
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab.interactive.utils
from erlab._provenance import _fit as recorded_fit
from erlab._provenance._checkpoint import checkpoint_data
from erlab._provenance._fit import (
    _broadcast_weights,
    _validate_uncertainty_input,
    _validate_uncertainty_values,
    _validate_weights_input,
    _validate_weights_values,
)
from erlab._provenance._fit_code_trust import (
    lmfit_expression_model_code_entries,
    lmfit_model_code_entry,
    lmfit_model_safe_parameter_expressions,
    lmfit_parameter_expression_entries,
)
from erlab._provenance._operations._rows import (
    CompletedFits,
    FitRowsOperation,
    FittedCurve,
)
from erlab._provenance._settings import ExecutionSettings
from erlab.analysis.fit import _serialization as fit_serialization
from erlab.analysis.fit._parameter import _broadcast_uncertainty
from erlab.interactive._code_trust import execution_capability_allows
from erlab.interactive._widgets import _Separator

if typing.TYPE_CHECKING:
    from collections.abc import Hashable, Mapping

    import lmfit
    import varname

    from erlab._provenance._model import ScriptInput, ToolProvenanceSpec
    from erlab.interactive._figurecomposer._fit_sources import (
        FigureFitParameterSourceSnapshot,
        FigureFitSourceSnapshot,
    )
    from erlab.interactive._figurecomposer._providers import FigureSourceProvider
    from erlab.interactive.imagetool.manager import ImageToolManager
    from erlab.interactive.imagetool.manager._wrapper import _ManagedWindowNode
else:
    import lazy_loader as _lazy

    varname = _lazy.load("varname")
    lmfit = _lazy.load("lmfit")

_P = typing.ParamSpec("_P")
_R = typing.TypeVar("_R")
_T = typing.TypeVar("_T")
logger = logging.getLogger(__name__)
_FIT_MULTI_LIVE_REFRESH_INTERVAL_S = 0.10
_REGISTERED_MODEL_CLASSES: dict[str, type[lmfit.Model]] = {}
_PERSISTED_UNCERTAINTY_VAR = "__ftool_uncertainty__"
_PERSISTED_WEIGHTS_VAR = "__ftool_weights__"
_LMFIT_CALLABLE_WARNING_RE = re.compile(
    r"^Could not unpack dill-encoded callable '([^']+)', saved with Python version .+$"
)
_PythonCodeEditor = erlab.interactive.utils.PythonCodeEditor


class _FitCodeEditRejected(Exception):
    """Abort one local fit-code edit without committing its trust transition."""


class _FitSetup(pydantic.BaseModel):
    """Model and current parameter settings, without source data or fit results."""

    model_name: str
    model_state: tuple[str, str]
    model_load_path: str | None = None
    params: list[tuple[typing.Any, ...]]
    params_from_coord: dict[str, str]
    slider_widths: dict[str, float] = pydantic.Field(default_factory=dict)

    @pydantic.field_validator("params")
    @classmethod
    def _validate_params(
        cls, params: list[tuple[typing.Any, ...]]
    ) -> list[tuple[typing.Any, ...]]:
        names = []
        for state in params:
            if len(state) != 11 or not isinstance(state[0], str):
                raise ValueError("Invalid saved parameter settings")
            names.append(state[0])
        if len(set(names)) != len(names):
            raise ValueError("Duplicate saved parameter names")
        return params

    def code_entries(self) -> tuple[typing.Any, ...]:
        model_entry = Fit1DTool._model_code_trust_entry(self.model_state)
        return (
            *((model_entry,) if model_entry is not None else ()),
            *Fit1DTool._parameter_code_trust_entries(
                ((state[0], state[3]) for state in self.params),
                location_prefix="parameters",
                safe_expressions=Fit1DTool._safe_model_parameter_expressions(
                    self.model_state
                ),
            ),
        )


class _ImportFitSetupDialog(QtWidgets.QDialog):
    def __init__(self, target: Fit1DTool) -> None:
        super().__init__(target)
        from erlab.interactive.imagetool.manager._source_selector import (
            ManagerSourceSelector,
        )

        self.setWindowTitle("Import fit setup")
        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self._target = target
        self._pending_setup_cache: tuple[str, object, _FitSetup] | None = None
        node = target._managed_node
        self._manager: ImageToolManager | None = None if node is None else node.manager
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetFixedSize)
        self._form = QtWidgets.QFormLayout()
        self._form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        layout.addLayout(self._form)
        self.source_selector = ManagerSourceSelector(
            self._manager, eligibility=self._candidate_error, parent=self
        )
        self.source_selector.setMinimumWidth(320)
        self.source_label = QtWidgets.QLabel("Source ftool", self)
        self.source_label.setBuddy(self.source_selector)
        self._form.addRow(self.source_label, self.source_selector)
        self.status_label = QtWidgets.QLabel(self)
        self.status_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        self._form.addRow("", self.status_label)
        self.button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        self.import_button = typing.cast(
            "QtWidgets.QPushButton",
            self.button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok),
        )
        self.import_button.setText("Import")
        self.import_button.setDefault(True)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)
        self.source_selector.refreshed.connect(self._refresh_status)
        self.source_selector.selectionChanged.connect(self._refresh_status)
        self._refresh_status()
        self.source_selector.setFocus()

    def _candidate_error(self, node: _ManagedWindowNode) -> str | None:
        from erlab.interactive._fit2d import Fit2DTool

        source = node.tool_window
        if source is self._target:
            return "Select another ftool."
        if isinstance(source, Fit1DTool) or (
            source is None
            and node.pending_workspace_tool_payload is not None
            and node.type_badge_text in {Fit1DTool.tool_name, Fit2DTool.tool_name}
        ):
            return None
        return "Open another ftool in this Manager to use it as a source."

    def _source_node(self) -> _ManagedWindowNode | None:
        manager = self._manager
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return None
        if manager._node_uid_from_window(self._target) is None:
            return None
        uid = self.source_selector.current_uid
        node = manager._tool_graph.nodes.get(uid) if uid is not None else None
        if node is None or self._candidate_error(node) is not None:
            return None
        return node

    def _source(self) -> Fit1DTool | None:
        node = self._source_node()
        source = None if node is None else node.tool_window
        return source if isinstance(source, Fit1DTool) else None

    def _pending_setup(self, node: _ManagedWindowNode) -> _FitSetup:
        attrs = node.pending_workspace_payload_attrs or {}
        state = attrs.get("tool_state")
        if not isinstance(state, (str, bytes, bytearray)):
            raise TypeError("Missing saved ftool settings")
        cached = self._pending_setup_cache
        if cached is not None and cached[0] == node.uid and cached[1] == state:
            return cached[2]
        setup = _FitSetup.model_validate_json(state)
        self._pending_setup_cache = (node.uid, state, setup)
        return setup

    def _pending_setup_allowed(
        self, node: _ManagedWindowNode, setup: _FitSetup
    ) -> bool:
        manager = typing.cast("ImageToolManager", self._manager)
        controller = manager._workspace_controller
        entries = controller._locate_tool_code_trust_entries(
            setup.code_entries(),
            location_getter=lambda: controller.saving._workspace_node_path_for_node(
                node
            ),
        )
        return controller.issue_code_execution_capability(entries) is not None

    def _refresh_status(self) -> None:
        from erlab.interactive._fit2d import Fit2DTool

        node = self._source_node()
        source = self._source()
        manager = self._manager
        available = (
            manager is not None
            and erlab.interactive.utils.qt_is_valid(manager)
            and manager._node_uid_from_window(self._target) is not None
        )
        if not available:
            reason = "Open this ftool in ImageTool Manager to import a setup."
        elif not self.source_selector.candidate_uids:
            reason = "Open another ftool in this Manager to import its setup."
        elif source is None:
            reason = None
            if node is not None:
                try:
                    setup = self._pending_setup(node)
                    reason = self._target._fit_setup_import_error(setup)
                except (TypeError, ValueError):
                    reason = (
                        "The saved ftool settings are invalid. Select another ftool."
                    )
                else:
                    if reason is None and not self._pending_setup_allowed(node, setup):
                        reason = (
                            "Review and allow the source model and expressions "
                            "in ImageTool Manager first."
                        )
        else:
            reason = self._target._fit_setup_import_error(source)
        self.source_selector.setEnabled(
            available and bool(self.source_selector.candidate_uids)
        )
        context = []
        if isinstance(source, Fit2DTool):
            context.append(f"Uses source curve {source._current_idx}.")
        elif node is not None and node.type_badge_text == Fit2DTool.tool_name:
            context.append("Uses the current source curve.")
        if isinstance(self._target, Fit2DTool):
            count = self._target.tool_data.sizes[self._target._y_dim_name]
            context.append(f"Applies to all {count} destination curves.")
        self.import_button.setToolTip(" ".join(context))
        self.status_label.setText(reason or "")
        self._form.setRowVisible(self.status_label, bool(reason))
        self.import_button.setEnabled(node is not None and reason is None)

    def accept(self) -> None:
        self.source_selector.refresh()
        node = self._source_node()
        if node is None:
            self._refresh_status()
            return
        source: Fit1DTool | _FitSetup | None = self._source()
        if source is None:
            try:
                setup = self._pending_setup(node)
                reason = self._target._fit_setup_import_error(setup)
            except (TypeError, ValueError):
                self._refresh_status()
                return
            if reason is not None or not self._pending_setup_allowed(node, setup):
                self._refresh_status()
                return
            source = setup
        if self._target._import_fit_setup(source):
            super().accept()
        else:
            self._refresh_status()


class _StandaloneFigureOwner(QtCore.QObject):
    """Keep a standalone figure alive independently of its originating ftool."""

    def __init__(
        self, tool: QtWidgets.QWidget, application: QtWidgets.QApplication
    ) -> None:
        super().__init__(application)
        self.tool = tool
        tool.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        tool.destroyed.connect(self.deleteLater)


class _FitTabScrollArea(QtWidgets.QScrollArea):
    """Scroll fit controls vertically without clipping them horizontally."""

    def minimumSizeHint(self) -> QtCore.QSize:
        hint = super().minimumSizeHint()
        content = self.widget()
        if content is None:
            return hint

        width = content.minimumSizeHint().width() + 2 * self.frameWidth()
        if (
            self.verticalScrollBarPolicy()
            != QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        ):
            scrollbar = typing.cast("QtWidgets.QScrollBar", self.verticalScrollBar())
            width += scrollbar.sizeHint().width()
        return QtCore.QSize(max(hint.width(), width), hint.height())


def _reject_fit_code_edit(reason: str = "") -> typing.NoReturn:
    """Exit a local edit through the framework rollback path."""
    raise _FitCodeEditRejected(reason)


def _model_class_reference(model_class: type[lmfit.Model]) -> str:
    return f"{model_class.__module__}:{model_class.__qualname__}"


@functools.cache
def _library_lmfit_model_classes() -> tuple[type[lmfit.Model], ...]:
    """Return model classes obtained from the installed lmfit package."""
    classes = {lmfit.Model, lmfit.model.CompositeModel}
    for candidate in vars(lmfit.models).values():
        if (
            isinstance(candidate, type)
            and issubclass(candidate, lmfit.Model)
            and candidate.__module__.startswith("lmfit.")
        ):
            classes.add(candidate)
    return tuple(classes)


def _uncertainty_from_weights(weights: xr.DataArray) -> xr.DataArray:
    """Return display uncertainty derived from direct fit weights."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / weights


def _capture_weighting(
    data: xr.DataArray,
    *,
    uncertainty: xr.DataArray | None = None,
    weights: xr.DataArray | None = None,
) -> tuple[xr.DataArray | None, xr.DataArray | None]:
    """Keep the weights or absolute uncertainty actually used to fit the scan."""
    if weights is not None:
        if uncertainty is not None:
            raise ValueError("Only one of `uncertainty` and direct weights can be set")
        if isinstance(weights, xr.DataArray):
            weights = checkpoint_data(weights)
        _validate_weights_input(data, weights)
        return weights, _uncertainty_from_weights(weights)
    if uncertainty is None:
        return None, None
    if isinstance(uncertainty, xr.DataArray):
        uncertainty = checkpoint_data(uncertainty)
    _validate_uncertainty_input(data, uncertainty)
    return None, uncertainty


def _load_lmfit_for_ftool_restore(
    load: Callable[[], _T], *, params: object | None = None
) -> _T:
    caught: list[warnings.WarningMessage] = []

    def _warn_again(
        warning_message: warnings.WarningMessage, suppressed_names: set[str]
    ) -> None:
        match = _LMFIT_CALLABLE_WARNING_RE.match(str(warning_message.message))
        if match is not None and match.group(1) in suppressed_names:
            return
        warnings.warn_explicit(
            warning_message.message,
            warning_message.category,
            warning_message.filename,
            warning_message.lineno,
            registry=None,
            source=warning_message.source,
        )

    def _model_from_loaded(value: object) -> object | None:
        if hasattr(value, "func"):
            return value
        if isinstance(value, xr.Dataset) and "modelfit_results" in value:
            results = value["modelfit_results"].compute().values
            if results.size:
                return getattr(results.flat[0], "model", None)
        return None

    def _erlab_callable_names(model: object | None) -> set[str]:
        if model is None:
            raise TypeError("Restored lmfit model is missing.")
        names: set[str] = set()
        stack = [model]
        while stack:
            submodel = stack.pop()
            func = getattr(submodel, "func", None)
            if not callable(func):
                raise TypeError(
                    "Restored lmfit model contains a non-callable function."
                )
            wrapped = getattr(func, "__func__", None)
            bound_self = getattr(func, "__self__", None)
            modules = (
                getattr(func, "__module__", None),
                getattr(type(func), "__module__", None),
                getattr(type(bound_self), "__module__", None)
                if bound_self is not None
                else None,
                getattr(wrapped, "__module__", None) if wrapped is not None else None,
            )
            if any(
                isinstance(module, str)
                and (module == "erlab" or module.startswith("erlab."))
                for module in modules
            ):
                for name_source in (func, wrapped, type(func)):
                    name = getattr(name_source, "__name__", None)
                    if isinstance(name, str) and name:
                        names.add(name)
            stack.extend(
                child
                for child in (
                    getattr(submodel, "left", None),
                    getattr(submodel, "right", None),
                )
                if child is not None
            )
        return names

    def _validate_params(model: object) -> None:
        if params is None:
            return
        if not isinstance(params, Iterable):
            raise TypeError("Restored lmfit parameters are not iterable.")
        param_names = set(params)
        missing = [
            name
            for name in list(getattr(model, "param_names", ()))
            if name not in param_names
        ]
        if missing:
            raise ValueError(
                "Restored lmfit model is missing saved parameters: "
                + ", ".join(map(str, missing))
            )

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load()
            model = _model_from_loaded(loaded)
            suppressed_names = _erlab_callable_names(model)
            _validate_params(model)
    except Exception:
        for warning_message in caught:
            _warn_again(warning_message, set())
        raise

    for warning_message in caught:
        _warn_again(warning_message, suppressed_names)
    return loaded


class _ExpressionInitScriptDialog(QtWidgets.QDialog):
    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self.setWindowTitle("Edit Expression Model Init Script")

        layout = QtWidgets.QVBoxLayout(self)

        self.text_edit = _PythonCodeEditor(self)
        self.text_edit.setAcceptRichText(False)
        self.text_edit.setPlaceholderText("# Write Python code here")
        self.text_edit.setToolTip(
            "Write Python code here to define functions or variables "
            "that will be available when evaluating the model expression."
        )
        layout.addWidget(self.text_edit)

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close,
            parent=self,
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def get_script(self) -> str | None:
        txt = self.text_edit.toPlainText().strip()
        if txt:
            return txt
        return None


class _SnapCursorLine(pg.InfiniteLine):
    _sigDragStarted = QtCore.Signal(object)  # :meta private:

    def value(self) -> float:
        return float(super().value())

    def mouseDragEvent(self, ev) -> None:
        if self.movable and ev.button() == QtCore.Qt.MouseButton.LeftButton:
            if ev.isStart():
                self.moving = True
                self.cursorOffset = self.pos() - self.mapToParent(ev.buttonDownPos())
                self.startPosition = self.pos()
                self._sigDragStarted.emit(self)
            ev.accept()

            if self.moving:
                new_position = self.cursorOffset + self.mapToParent(ev.pos())
                if self.angle % 180 == 0:
                    self.temp_value = new_position.y()
                elif self.angle % 180 == 90:
                    self.temp_value = new_position.x()

                self.sigDragged.emit(self)
                if ev.isFinish():
                    self.moving = False
                self.sigPositionChangeFinished.emit(self)


class _PeakPositionLine(pg.InfiniteLine):
    def __init__(self, tool: Fit1DTool, peak_index: int, *args, **kwargs) -> None:
        self._tool = tool
        self._peak_index = peak_index
        self._start_height: float | None = None
        self._start_width: float | None = None
        kwargs["movable"] = True
        super().__init__(*args, **kwargs)
        self.addMarker("o", -0.5)

    def mouseDragEvent(self, ev) -> None:
        if not self.movable:
            ev.ignore()
            return
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            if ev.isStart():
                self.moving = True
                self.cursorOffset = self.pos() - self.mapToParent(ev.buttonDownPos())
                self.startPosition = self.pos()
                self._start_height = self._tool._get_peak_param_value(
                    self._peak_index, "height"
                )
            ev.accept()

            if not self.moving:
                return

            pos = self.cursorOffset + self.mapToParent(ev.pos())
            self._tool._set_peak_param_value(self._peak_index, "center", pos.x())
            if self._start_height is not None:
                delta = self.mapToParent(ev.pos() - ev.buttonDownPos()).y()
                self._tool._set_peak_param_value(
                    self._peak_index, "height", self._start_height + delta
                )

        elif QtCore.Qt.MouseButton.RightButton in ev.buttons():
            if ev.isStart():
                self._start_width = self._tool._get_peak_param_value(
                    self._peak_index, "width"
                )
            ev.accept()

            if self._start_width is not None:
                val = self.mapToParent(ev.buttonDownPos() - ev.pos()).y()
                y0, _, y1, _ = self.boundingRect().getCoords()
                span = abs(y1 - y0)
                if span > 0:
                    amount = val / span
                    self._tool._set_peak_param_value(
                        self._peak_index, "width", self._start_width + amount
                    )
        if ev.isFinish():
            self.moving = False
            self.sigPositionChangeFinished.emit(self)

        self.setMouseHover(self.moving)

    def refresh_pos(self) -> None:
        center = self._tool._get_peak_param_value(self._peak_index, "center")
        if center is not None and np.isfinite(center):
            self.setPos(center)
            self.show()
        else:
            self.hide()


class _ParameterEditDelegate(QtWidgets.QStyledItemDelegate):
    def __init__(self, model: _ParameterTableModel, parent=None) -> None:
        super().__init__(parent)
        self._model = model

    def createEditor(self, parent, option, index):
        return QtWidgets.QLineEdit(parent)

    def setEditorData(self, editor, index):
        if isinstance(editor, QtWidgets.QLineEdit):
            text = self._model.edit_value_string(index.row(), index.column())
            editor.setText(text)
            return
        super().setEditorData(editor, index)

    def setModelData(self, editor, model, index):
        if isinstance(editor, QtWidgets.QLineEdit):
            model.setData(index, editor.text(), QtCore.Qt.ItemDataRole.EditRole)
            return
        super().setModelData(editor, model, index)


class _ParameterTableModel(QtCore.QAbstractTableModel):
    sigParamsChanged = QtCore.Signal()
    sigInvalidBounds = QtCore.Signal(str)

    _COLUMN_NAMES = ("Parameter", "Value", "StdErr", "Min", "Max", "Vary")

    def __init__(
        self,
        params: lmfit.Parameters,
        params_from_coord: dict[str, str],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._params = params
        self._params_from_coord: dict[str, str] = params_from_coord
        self._param_names = list(params.keys()) if params is not None else []

    @staticmethod
    def _value(param: lmfit.Parameter) -> float:
        """Read the cached value without evaluating a parameter expression."""
        return float(param._val)

    @property
    def params(self) -> lmfit.Parameters:
        return self._params

    def set_params(
        self,
        params: lmfit.Parameters,
        params_from_coord: dict[str, str],
        *,
        emit_changed: bool = True,
    ) -> None:
        self.beginResetModel()
        self._params = params
        self._params_from_coord = params_from_coord
        self._param_names = list(params.keys()) if params is not None else []
        self.endResetModel()
        if emit_changed:
            self.sigParamsChanged.emit()

    def rowCount(self, parent: QtCore.QModelIndex | None = None) -> int:
        if parent is not None and parent.isValid():
            return 0
        return len(self._param_names)

    def columnCount(self, parent: QtCore.QModelIndex | None = None) -> int:
        if parent is not None and parent.isValid():
            return 0
        return len(self._COLUMN_NAMES)

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = QtCore.Qt.ItemDataRole.DisplayRole,
    ) -> typing.Any:
        if (
            role == QtCore.Qt.ItemDataRole.DisplayRole
            and orientation == QtCore.Qt.Orientation.Horizontal
            and 0 <= section < len(self._COLUMN_NAMES)
        ):
            return self._COLUMN_NAMES[section]
        return None

    def data(
        self,
        index: QtCore.QModelIndex,
        role: int = QtCore.Qt.ItemDataRole.DisplayRole,
    ) -> typing.Any:
        if not index.isValid():
            return None
        param = self._params[self._param_names[index.row()]]
        col = index.column()

        if role in (
            QtCore.Qt.ItemDataRole.DisplayRole,
            QtCore.Qt.ItemDataRole.EditRole,
        ):
            if col == 0:
                return param.name
            if col == 1:
                return self._format_value(self._value(param))
            if col == 2:
                if param.stderr is None:
                    return ""
                return self._format_scientific(param.stderr)
            if col == 3:
                return "-inf" if not np.isfinite(param.min) else float(param.min)
            if col == 4:
                return "inf" if not np.isfinite(param.max) else float(param.max)
            if col == 5:
                return None

        if role == QtCore.Qt.ItemDataRole.ToolTipRole:
            return self._param_tooltip(param)

        if role == QtCore.Qt.ItemDataRole.CheckStateRole and col == 5:
            if self._is_expr_param(param):
                return None
            return (
                QtCore.Qt.CheckState.Checked
                if param.vary
                else QtCore.Qt.CheckState.Unchecked
            )
        return None

    def flags(self, index: QtCore.QModelIndex) -> QtCore.Qt.ItemFlag:
        if not index.isValid():
            return QtCore.Qt.ItemFlag.NoItemFlags
        param = self._params[self._param_names[index.row()]]
        flags = QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
        if (
            index.column() == 1
            and not self._is_expr_param(param)
            and not self._is_param_from_coord(param)
        ):
            flags |= QtCore.Qt.ItemFlag.ItemIsEditable
        if index.column() in (3, 4) and not self._is_expr_param(param):
            flags |= QtCore.Qt.ItemFlag.ItemIsEditable
        if index.column() == 5 and not self._is_expr_param(param):
            flags |= QtCore.Qt.ItemFlag.ItemIsUserCheckable
        if index.column() == 5 and self._is_expr_param(param):
            flags &= ~QtCore.Qt.ItemFlag.ItemIsEnabled
        return flags

    def setData(
        self,
        index: QtCore.QModelIndex,
        value: typing.Any,
        role: int = QtCore.Qt.ItemDataRole.EditRole,
    ) -> bool:
        if not index.isValid():
            return False
        param = self._params[self._param_names[index.row()]]
        if self._is_expr_param(param):
            return False
        col = index.column()

        if col == 5 and role in (
            QtCore.Qt.ItemDataRole.CheckStateRole,
            QtCore.Qt.ItemDataRole.EditRole,
        ):
            try:
                check_state = QtCore.Qt.CheckState(value)
            except Exception:
                check_state = (
                    QtCore.Qt.CheckState.Checked
                    if bool(value)
                    else QtCore.Qt.CheckState.Unchecked
                )
            param.vary = check_state == QtCore.Qt.CheckState.Checked
            if self._is_param_from_coord(param) and param.vary:
                del self._params_from_coord[param.name]
            self.dataChanged.emit(index, index, [QtCore.Qt.ItemDataRole.CheckStateRole])
            self.sigParamsChanged.emit()
            return True

        if role != QtCore.Qt.ItemDataRole.EditRole:
            return False

        try:
            new_value = float(value) if col == 1 else self._value(param)
            new_min = float(param.min)
            new_max = float(param.max)
            if col == 3:
                new_min = self._parse_bound(value, default=-np.inf)
            elif col == 4:
                new_max = self._parse_bound(value, default=np.inf)
            elif col != 1:
                return False
        except (TypeError, ValueError):
            return False

        if not new_min < new_max:
            self.sigInvalidBounds.emit(str(param.name))
            return False

        if new_value < new_min:
            new_value = new_min
        if new_value > new_max:
            new_value = new_max
        param.set(value=new_value, min=new_min, max=new_max)

        top_left = self.index(index.row(), 1)
        bottom_right = self.index(index.row(), 4)
        self.dataChanged.emit(
            top_left,
            bottom_right,
            [QtCore.Qt.ItemDataRole.DisplayRole, QtCore.Qt.ItemDataRole.EditRole],
        )
        self.sigParamsChanged.emit()
        return True

    def edit_value_string(self, row: int, column: int) -> str:
        param = self._params[self._param_names[row]]
        if column == 1:
            return self._format_value(self._value(param))
        if column == 2:
            if param.stderr is None:
                return ""
            return self._format_scientific(param.stderr)
        if column == 3:
            return self._format_bound(param.min, default="-inf")
        if column == 4:
            return self._format_bound(param.max, default="inf")
        return ""

    def param_name(self, row: int) -> str:
        return self._param_names[row]

    def param_at(self, row: int) -> lmfit.Parameter:
        return self._params[self._param_names[row]]

    def _is_param_from_coord(self, param: lmfit.Parameter) -> bool:
        return str(param.name) in self._params_from_coord

    @staticmethod
    def _is_expr_param(param: lmfit.Parameter) -> bool:
        return bool(param.expr)

    def _param_tooltip(self, param: lmfit.Parameter) -> str:
        expr = f"expr: {param.expr}\n" if param.expr else ""
        value = self._value(param)
        value_line = f"value: {value}"
        if param.stderr is not None and np.isfinite(param.stderr):
            uncertainty = _ParameterTableModel._format_uncertainty(value, param.stderr)
            value_line = f"value: {uncertainty}"
        return (
            f"name: {param.name}\n"
            f"{expr}{value_line}\n"
            f"min: {param.min}\n"
            f"max: {param.max}\n"
            f"vary: {param.vary}"
        )

    @staticmethod
    def _parse_bound(value: typing.Any, default: float) -> float:
        if value is None:
            return default
        if isinstance(value, str):
            stripped = value.strip()
            if stripped == "":
                return default
            if stripped.lower() in {"inf", "+inf", "infinity", "+infinity"}:
                return np.inf
            if stripped.lower() in {"-inf", "-infinity"}:
                return -np.inf
        return float(value)

    @staticmethod
    def _format_float(value: float) -> str:
        return f"{value:.16g}"

    @staticmethod
    def _format_value(value: float) -> str:
        if np.isnan(value):
            return "nan"
        if np.isposinf(value):
            return "inf"
        if np.isneginf(value):
            return "-inf"
        return f"{value:.16g}"

    @staticmethod
    def _format_scientific(value: float) -> str:
        if np.isnan(value):
            return "nan"
        if np.isposinf(value):
            return "inf"
        if np.isneginf(value):
            return "-inf"
        return f"{value:.3e}"

    @staticmethod
    def _format_uncertainty(value: float, stderr: float) -> str:
        if stderr == 0:
            return f"{value:.16g}±0"
        import uncertainties

        return f"{uncertainties.ufloat(value, stderr):P}"

    @staticmethod
    def _format_bound(value: float, default: str) -> str:
        if not np.isfinite(value):
            return default
        return f"{value:.16g}"


class _State2D(pydantic.BaseModel):
    current_idx: int
    data_name_full: str
    data_dims_full: tuple[typing.Any, ...] | None = None
    params_full: list[list[tuple[typing.Any, ...]] | None]
    initial_params_full: list[list[tuple[typing.Any, ...]] | None] | None = None
    initial_params_template: list[tuple[typing.Any, ...]] | None = None
    initial_params_from_coord: dict[str, str] = pydantic.Field(default_factory=dict)
    params_from_coord_full: list[dict[str, str]]
    fill_mode: typing.Literal["previous", "extrapolate", "none"]
    y_limits: tuple[int, int] | None = None
    param_plot_selection: str = ""
    param_plot_overlay_states: dict[str, bool] = pydantic.Field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class _FitRestoreState:
    data: xr.DataArray
    model: lmfit.Model
    params: lmfit.Parameters
    result: lmfit.model.ModelResult


class _FitWorkerOutcome(typing.NamedTuple):
    kind: typing.Literal["not_finished", "success", "timed_out", "error", "cancelled"]
    result: xr.Dataset | None = None
    error: str | None = None
    curve: FittedCurve | None = None


@dataclasses.dataclass(frozen=True)
class _FitJob:
    """Identify the fit configuration that owns one worker outcome."""

    revision: int
    target_index: int | None
    fit_range: tuple[float, float] | None = None
    figure_metadata: xr.Dataset | None = None
    standalone_inputs: tuple[ScriptInput, ...] | None = None


class _FitWorker(threading.Thread):
    def __init__(
        self,
        operation: FitRowsOperation,
        inputs: Mapping[str, xr.DataArray],
        authorization: object | None,
        *,
        completion_callback: Callable[[object], None] | None = None,
    ) -> None:
        # The application registry owns every worker through completion. A
        # non-daemon thread prevents Python from finalizing a live fit payload.
        super().__init__(name="ERLab fit worker", daemon=False)
        from erlab._provenance._checkpoint import protected_data

        self._operation: FitRowsOperation | None = operation
        self._inputs = {key: protected_data(data) for key, data in inputs.items()}
        self._authorization = authorization
        self._completion_callback = completion_callback
        self._cancel = threading.Event()
        self._outcome = _FitWorkerOutcome("not_finished")

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            self._run_fit()
        finally:
            if self._outcome.kind == "not_finished":
                self._outcome = _FitWorkerOutcome("error", error=traceback.format_exc())
            completion_callback = self._completion_callback
            if completion_callback is not None:
                with contextlib.suppress(RuntimeError):
                    completion_callback(self)

    def _run_fit(self) -> None:
        self._outcome = _FitWorkerOutcome("not_finished")
        if self._operation is None:
            raise RuntimeError("The fit worker has been released")
        try:
            curve = FittedCurve(
                self._operation, self._inputs, self._cancel.is_set, self._authorization
            )
        except CancelledError:
            self._outcome = _FitWorkerOutcome("cancelled")
        except TimeoutError:
            self._outcome = _FitWorkerOutcome("timed_out")
        except Exception:
            self._outcome = _FitWorkerOutcome("error", error=traceback.format_exc())
        else:
            self._outcome = _FitWorkerOutcome("success", result=curve.view, curve=curve)

    def release_payload(self) -> None:
        """Release submitted and returned objects on the GUI thread."""
        if self.is_alive():
            raise RuntimeError("Cannot release the payload of a running fit worker.")
        self._operation = None
        self._inputs = {}
        self._authorization = None
        self._completion_callback = None
        self._outcome = _FitWorkerOutcome("not_finished")


class _FitWorkerCallbacks(typing.NamedTuple):
    on_success: Callable[[xr.Dataset], None]
    on_timeout: Callable[[], None]
    on_error: Callable[[str], None]
    job: _FitJob


class _FitWorkerRegistry(QtCore.QObject):
    """Own fit workers until their payloads can be released on the GUI thread."""

    sigWorkerFinished = QtCore.Signal(object)

    def __init__(self, app: QtWidgets.QApplication) -> None:
        super().__init__(app)
        self._workers: dict[_FitWorker, QtWidgets.QWidget | None] = {}
        self._owner_destroy_callbacks: dict[_FitWorker, Callable[..., None]] = {}
        self.sigWorkerFinished.connect(
            self._worker_finished,
            QtCore.Qt.ConnectionType.QueuedConnection,
        )
        app.aboutToQuit.connect(self.shutdown)

    @property
    def workers(self) -> dict[_FitWorker, QtWidgets.QWidget | None]:
        """Return active worker ownership for diagnostics and tests."""
        return self._workers

    def register(self, thread: _FitWorker, owner: QtWidgets.QWidget) -> None:
        previous_owner = self._workers.get(thread)
        if previous_owner is owner and thread in self._owner_destroy_callbacks:
            return
        if thread in self._workers:
            self._disconnect_owner(thread, previous_owner)
        self._workers[thread] = owner
        owner_destroyed = functools.partial(self._owner_destroyed, thread, owner)
        self._owner_destroy_callbacks[thread] = owner_destroyed
        owner.destroyed.connect(owner_destroyed)

    def detach(self, thread: _FitWorker) -> None:
        if thread not in self._workers:
            return
        owner = self._workers[thread]
        self._disconnect_owner(thread, owner)
        self._workers[thread] = None

    def remove(self, thread: _FitWorker) -> None:
        owner = self._workers.pop(thread, None)
        self._disconnect_owner(thread, owner)

    def _disconnect_owner(
        self, thread: _FitWorker, owner: QtWidgets.QWidget | None
    ) -> None:
        callback = self._owner_destroy_callbacks.pop(thread, None)
        if callback is None or owner is None:
            return
        if erlab.interactive.utils.qt_is_valid(owner):
            owner.destroyed.disconnect(callback)

    def _owner_destroyed(
        self,
        thread: _FitWorker,
        owner: QtWidgets.QWidget,
        _destroyed_object: QtCore.QObject | None = None,
    ) -> None:
        """Detach only the worker registered to the destroyed owner."""
        if self._workers.get(thread) is not owner:
            return
        self._owner_destroy_callbacks.pop(thread, None)
        self._workers[thread] = None

    @QtCore.Slot(object)
    def _worker_finished(self, thread: _FitWorker) -> None:
        """Finalize one registered worker on the GUI thread."""
        if thread not in self._workers:
            return
        owner = self._workers[thread]
        thread.join()
        if thread not in self._workers or self._workers[thread] is not owner:
            return
        if owner is not None and erlab.interactive.utils.qt_is_valid(owner):
            typing.cast("Fit1DTool", owner)._finalize_fit_thread(thread)
            return
        thread.release_payload()
        self.remove(thread)

    @QtCore.Slot()
    def shutdown(self) -> None:
        """Cancel and join all workers before Qt and Python start teardown."""
        workers = tuple(self._workers)
        for thread in workers:
            thread.cancel()
        for thread, owner in tuple(self._workers.items()):
            if owner is not None and erlab.interactive.utils.qt_is_valid(owner):
                typing.cast("Fit1DTool", owner)._forget_fit_worker(thread)
            self._disconnect_owner(thread, owner)
            self._workers[thread] = None
        for thread in workers:
            thread.join()
            thread.release_payload()
            self.remove(thread)


_FIT_WORKER_REGISTRY: _FitWorkerRegistry | None = None


def _fit_worker_registry() -> _FitWorkerRegistry:
    """Return the registry owned by the current QApplication."""
    global _FIT_WORKER_REGISTRY

    app = QtWidgets.QApplication.instance()
    if not isinstance(app, QtWidgets.QApplication):
        # Fit tools cannot exist without QApplication, so this is an invariant guard.
        raise TypeError(  # pragma: no cover
            "A QApplication is required to create a fit worker registry."
        )
    registry = _FIT_WORKER_REGISTRY
    if registry is None or not erlab.interactive.utils.qt_is_valid(registry):
        registry = _FitWorkerRegistry(app)
        _FIT_WORKER_REGISTRY = registry
    return registry


def _register_running_fit_worker(thread: _FitWorker, owner: QtWidgets.QWidget) -> None:
    """Keep a fit worker and its owner alive until GUI-thread finalization."""
    _fit_worker_registry().register(thread, owner)


def _release_running_fit_worker(thread: _FitWorker) -> None:
    """Release a stopped fit worker after GUI-thread finalization."""
    _fit_worker_registry().remove(thread)


def _rebuild_ui(
    *,
    mark_fresh: bool = True,
    restore_fit_result: bool = False,
) -> Callable[
    [Callable[typing.Concatenate[Fit1DTool, _P], _R]],
    Callable[typing.Concatenate[Fit1DTool, _P], _R],
]:
    """Decorate a method to rebuild the UI after changing the data/model."""

    def decorator(
        func: Callable[typing.Concatenate[Fit1DTool, _P], _R],
    ) -> Callable[typing.Concatenate[Fit1DTool, _P], _R]:
        @functools.wraps(func)
        def wrapper(self: Fit1DTool, *args: _P.args, **kwargs: _P.kwargs) -> _R:
            old_geom = self.saveGeometry() if hasattr(self, "saveGeometry") else None
            self._cancel_fit_for_state_change()

            if hasattr(self, "centralWidget"):
                old_cw = self.centralWidget()
                if old_cw is not None:
                    old_cw.setParent(None)
                    old_cw.deleteLater()

            try:
                return func(self, *args, **kwargs)
            finally:
                self._build_ui()
                if restore_fit_result:
                    self._figure_fit_restore_configuration = (
                        self._figure_fit_configuration()
                    )
                self._update_fit_curve()
                self._write_history = True
                self._write_state()
                if mark_fresh:
                    self._mark_fit_fresh()

                if old_geom is not None and hasattr(self, "restoreGeometry"):
                    self.restoreGeometry(old_geom)

        return wrapper

    return decorator


class Fit1DTool(erlab.interactive.utils.ToolWindow):
    """GUI for selecting initial parameters and bounds for 1D curve fitting.

    Parameters
    ----------
    model
        The lmfit model to fit. If `None`, uses :class:`MultiPeakModel
        <erlab.analysis.fit.models.MultiPeakModel>`, and displays options for model
        initialization.
    data
        The 1D data to fit.
    data_name
        Optional display name for the dataset.

    Signals
    -------
    sigFitFinished(lmfit.Parameters)
        Emitted after a successful fit with the latest parameters.
    """

    tool_name = "ftool_1d"
    COPY_PROVENANCE: typing.ClassVar = (
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current ftool input data",
            label="Fit current data with the current model",
            prelude_method="_copy_prelude",
            expression_method="_fit_expression",
            assign="result",
        )
    )
    _PERSISTED_FIT_RESULT_VAR: typing.ClassVar[str] = recorded_fit.FIT_CURVE
    _PERSISTED_FIT_RESULT_DIM: typing.ClassVar[str] = "__ftool_fit_result_bytes__"
    _PERSISTED_FIT_CURRENT_ATTR: typing.ClassVar[str] = "__ftool_fit_is_current__"
    _GRAPH_STATE_FIELDS: typing.ClassVar[tuple[str, ...]] = ("refit_on_source_update",)
    _CODE_TRUST_DOMAIN = "erlab.fit1d-file"
    _CODE_TRUST_POLICY_VERSION = 3
    _MODEL_CODE_TRUST_FEATURE = "erlab.fit.serialized-model"
    _PARAMETER_CODE_TRUST_FEATURE = "erlab.fit.parameter-expression"
    _direct_weights: xr.DataArray | None
    _direct_weights_name: str

    class StateModel(pydantic.BaseModel):
        data_name: str
        model_name: str
        model_state: tuple[str, str]
        model_load_path: str | None
        domain: tuple[float, float] | None = None
        normalize_mean: bool = False
        show_components: bool
        refit_on_source_update: bool = False
        scale_covar: bool = True
        normalize_residuals: bool = True
        uncertainty_name: str = "uncertainty"
        weights_name: str = "weights"
        timeout: float
        max_nfev: int
        method: str
        slider_widths: dict[str, float]
        params: list[tuple[typing.Any, ...]]
        params_from_coord: dict[str, str]
        state2d: _State2D | None = None
        figure_fit_restore_configuration: str | None = None
        figure_fit_restored_indices: tuple[int, ...] = ()

    @classmethod
    def _model_code_trust_entry(cls, model_state: tuple[str, str]) -> typing.Any:
        return lmfit_model_code_entry(
            model_state[1],
            feature=cls._MODEL_CODE_TRUST_FEATURE,
            location="model",
            model_reference=model_state[0],
        )

    @staticmethod
    def _safe_model_parameter_expressions(
        model_state: tuple[str, str],
    ) -> dict[str, str]:
        return lmfit_model_safe_parameter_expressions(model_state[1], model_state[0])

    @classmethod
    def _parameter_code_trust_entries(
        cls,
        expressions: Iterable[tuple[typing.Any, typing.Any]],
        *,
        location_prefix: str,
        safe_expressions: Mapping[str, str] | None = None,
    ) -> tuple[typing.Any, ...]:
        return lmfit_parameter_expression_entries(
            expressions,
            feature=cls._PARAMETER_CODE_TRUST_FEATURE,
            location_prefix=location_prefix,
            safe_expressions=safe_expressions,
        )

    @classmethod
    def _code_trust_entries_from_status(
        cls, status: StateModel
    ) -> tuple[typing.Any, ...]:
        parameter_groups: list[tuple[str, Iterable[tuple[typing.Any, ...]]]] = [
            ("parameters", status.params)
        ]
        if status.state2d is not None:
            parameter_groups.extend(
                (f"parameters-full/{index}", params or ())
                for index, params in enumerate(status.state2d.params_full)
            )
            parameter_groups.extend(
                (f"initial-parameters-full/{index}", params or ())
                for index, params in enumerate(status.state2d.initial_params_full or ())
            )
            parameter_groups.append(
                (
                    "initial-parameters-template",
                    status.state2d.initial_params_template or (),
                )
            )
        safe_expressions = cls._safe_model_parameter_expressions(status.model_state)
        entries = [
            entry
            for location, params in parameter_groups
            for entry in cls._parameter_code_trust_entries(
                ((state[0], state[3]) for state in params if len(state) >= 4),
                location_prefix=location,
                safe_expressions=safe_expressions,
            )
        ]
        model_entry = cls._model_code_trust_entry(status.model_state)
        if model_entry is not None:
            entries.insert(0, model_entry)
        return tuple(entries)

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data_view(self._data)

    @property
    def uncertainty(self) -> xr.DataArray | None:
        """Absolute standard uncertainty used for weighted fitting."""
        return None if self._uncertainty is None else self._data_view(self._uncertainty)

    @property
    def _weighting_input_name(self) -> str:
        """Use the graph slot in managed code and the caller's expression elsewhere."""
        direct = self._direct_weights_for_persistence() is not None
        if self._input_owner is not None:
            return "weights" if direct else "uncertainty"
        return self._direct_weights_name if direct else self._uncertainty_name

    def _uncertainty_is_script_input(self) -> bool:
        return self._weighting_input_name in self._persistence_input_item_keys()

    def current_provenance_spec(
        self, *, flush_deferred_restore: bool = True
    ) -> ToolProvenanceSpec | None:
        if self._uncertainty is not None and not self._uncertainty_is_script_input():
            return None
        return super().current_provenance_spec(
            flush_deferred_restore=flush_deferred_restore
        )

    def _set_uncertainty(self, uncertainty: xr.DataArray | None) -> None:
        self._direct_weights, self._uncertainty = _capture_weighting(
            self._data, uncertainty=uncertainty
        )
        self._fit_configuration_changed()

    def _set_direct_weights(
        self, weights: xr.DataArray | None, *, weights_name: str | None = None
    ) -> None:
        self._direct_weights, self._uncertainty = _capture_weighting(
            self._data, weights=weights
        )
        if weights_name is not None:
            self._direct_weights_name = weights_name
            self._uncertainty_name = f"1 / ({weights_name})"
        self._fit_configuration_changed()
        self._refresh_weighting_ui()

    def _direct_weights_for_persistence(self) -> xr.DataArray | None:
        return self._direct_weights

    def _refresh_weighting_ui(self) -> None:
        self.normalize_residuals_check.setEnabled(self._uncertainty is not None)
        self._update_residual_axis_label()
        self._populate_data_curve()
        self._update_fit_curve()

    PLOT_RESAMPLE: int = 5
    FIT_COLOR: str = "c"
    BOUNDS_COLOR: str = "#adadad"
    HIGHLIGHT_COLOR: str = "#d62728"

    MODEL_CHOICES: typing.ClassVar[dict[str, type[lmfit.Model]]] = {
        "MultiPeakModel": erlab.analysis.fit.models.MultiPeakModel,
        "FermiEdgeModel": erlab.analysis.fit.models.FermiEdgeModel,
        "StepEdgeModel": erlab.analysis.fit.models.StepEdgeModel,
        "PolynomialModel": erlab.analysis.fit.models.PolynomialModel,
        "TLLModel": erlab.analysis.fit.models.TLLModel,
        "SymmetrizedGapModel": erlab.analysis.fit.models.SymmetrizedGapModel,
        "ExpressionModel": lmfit.models.ExpressionModel,
    }

    sigFitFinished = QtCore.Signal(object)

    @classmethod
    def _register_model_class(cls, model_class: type[lmfit.Model]) -> None:
        """Make one locally supplied model class available to saved state."""
        _REGISTERED_MODEL_CLASSES[_model_class_reference(model_class)] = model_class

    @classmethod
    def _serialize_model_state(
        cls, model: lmfit.Model, *, serialized: str | None = None
    ) -> tuple[str, str]:
        """Serialize a model only at a locally authorized mutation boundary."""
        model_class = type(model)
        cls._register_model_class(model_class)
        serialized = fit_serialization.dumps_model(model, serialized=serialized)
        reference = fit_serialization.inspect_model_reference(json.loads(serialized))
        return reference or _model_class_reference(model_class), serialized

    def __init__(
        self,
        data: xr.DataArray,
        model: lmfit.Model | None = None,
        params: lmfit.Parameters | Mapping[str, typing.Any] = None,
        *,
        uncertainty: xr.DataArray | None = None,
        data_name: str | None = None,
        model_name: str | None = None,
        uncertainty_name: str | None = None,
        scale_covar: bool | None = None,
    ) -> None:
        super().__init__()
        self._figure_fit_restore_configuration: str | None = None
        self._figure_fit_restored_indices: set[int] = set()
        self._fit_config_revision = 0
        self._fit_sequence_generation = 0
        self._fit_worker_registry = _fit_worker_registry()
        for model_class in (
            *_library_lmfit_model_classes(),
            *self.MODEL_CHOICES.values(),
        ):
            self._register_model_class(model_class)
        if model is not None:
            self._register_model_class(type(model))
        self._fit_execution_capability: object | None = None
        self._pending_fit_status: Fit1DTool.StateModel | None = None
        self._uncertainty_name = uncertainty_name or "uncertainty"
        self._direct_weights_name = "weights"
        self._scale_covar_default = (
            uncertainty is None if scale_covar is None else bool(scale_covar)
        )
        self._normalize_residuals_default = True
        self._fit_finished_connection_keys: set[tuple[object | None, object]] = set()
        self._reset_fit_state(
            data,
            model,
            params,
            uncertainty=uncertainty,
            data_name=data_name,
            model_name=model_name,
        )

        self._build_ui()
        self.import_fit_setup_action = QtGui.QAction("Import fit setup…", self)
        self.import_fit_setup_action.setObjectName("ftoolImportFitSetupAction")
        self.import_fit_setup_action.triggered.connect(self._show_import_fit_setup)
        self._tool_file_menu.addAction(self.import_fit_setup_action)
        self._update_fit_curve()
        self._write_history: bool = True
        self._write_state()

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(987, 610)

    def _emit_info_changed(self, *_args: typing.Any) -> None:
        self.sigInfoChanged.emit()

    def _scale_covar_toggled(self, checked: bool) -> None:
        self._scale_covar_default = checked
        self._fit_configuration_changed()
        self._mark_fit_stale()
        self._write_state()

    def _normalize_residuals_toggled(self, checked: bool) -> None:
        self._normalize_residuals_default = checked
        self._update_residual_axis_label()
        self._update_fit_curve()
        self._emit_info_changed()
        self._write_state()

    def _update_residual_axis_label(self) -> None:
        normalized = (
            self._uncertainty is not None and self.normalize_residuals_check.isChecked()
        )
        self.residual_plot.setLabel(
            "left", "Normalized residual" if normalized else "Residual"
        )

    @staticmethod
    def _bool_text(value: bool) -> str:
        return "On" if value else "Off"

    def _fit_status_text(self) -> str:
        if self._fit_running():
            return "Fit running"
        if self._last_result_ds is None:
            return "Not fit yet"
        if self._fit_is_current:
            return "Fit current"
        return "Fit stale"

    def _fit_stats_rows(self) -> list[tuple[str, str]]:
        if all(
            label.text() == "—"
            for label in (
                self.elapsed_value,
                self.nfev_out_value,
                self.redchi_value,
                self.rsq_value,
                self.aic_value,
                self.bic_value,
            )
        ):
            return []
        return [
            ("Elapsed", self.elapsed_value.text()),
            ("nfev", self.nfev_out_value.text()),
            ("redchi", self.redchi_value.text()),
            ("R²", self.rsq_value.text()),
            ("AIC", self.aic_value.text()),
            ("BIC", self.bic_value.text()),
        ]

    def _summary_setup_rows(self) -> list[tuple[str, str]]:
        model_cls = self._model.__class__
        domain = self._fit_domain()
        return [
            ("Model name", self._model_name),
            ("Model class", f"{model_cls.__module__}.{model_cls.__qualname__}"),
            (
                "X range",
                "Full domain" if domain is None else f"{domain[0]} to {domain[1]}",
            ),
            ("Normalize by mean", self._bool_text(self.normalize_check.isChecked())),
            ("Plot components", self._bool_text(self.components_check.isChecked())),
            (
                "Standard uncertainty",
                self._uncertainty_name if self._uncertainty is not None else "None",
            ),
        ]

    def _summary_fit_rows(self) -> list[tuple[str, str]]:
        return [
            ("Status", self._fit_status_text()),
            ("Method", self.method_combo.currentText()),
            (
                "Scale covariance",
                self._bool_text(self.scale_covar_check.isChecked()),
            ),
            (
                "Normalize residuals",
                self._bool_text(self.normalize_residuals_check.isChecked()),
            ),
            ("Timeout", f"{self.timeout_spin.value():.2f} s"),
            (
                "Max nfev",
                "Unlimited"
                if self.nfev_spin.value() == 0
                else str(self.nfev_spin.value()),
            ),
            (
                "Refit after update",
                self._bool_text(self._can_recalculate()),
            ),
        ]

    @staticmethod
    def _summary_section(title: str, rows: Iterable[tuple[str, str]]) -> str:
        from erlab.utils.formatting import format_html_accent, format_html_table

        normalized_rows = list(rows)
        if not normalized_rows:
            return ""
        return f"<br><b>{title}</b>" + format_html_table(
            [[format_html_accent(key), value] for key, value in normalized_rows]
        )

    @property
    def info_text(self) -> str:
        from erlab.utils.formatting import format_darr_shape_html

        info = f"<b>{self.tool_name}</b>" + format_darr_shape_html(self.tool_data)
        info += self._summary_section("Setup", self._summary_setup_rows())
        info += self._summary_section("Fit", self._summary_fit_rows())
        info += self._summary_section("Fit Stats", self._fit_stats_rows())
        return info

    def _reset_fit_state(
        self,
        data: xr.DataArray,
        model: lmfit.Model | None,
        params: lmfit.Parameters | Mapping[str, typing.Any] | None,
        *,
        uncertainty: xr.DataArray | None = None,
        direct_weights: xr.DataArray | None = None,
        data_name: str | None,
        model_name: str | None,
    ) -> None:
        if getattr(self, "_fit_thread", None) is not None:
            raise RuntimeError("A fit worker must stop or detach before state reset.")
        self._fit_config_revision = getattr(self, "_fit_config_revision", 0) + 1
        data = erlab.interactive.utils.parse_data(data)
        if data.ndim != 1:
            raise ValueError("`data` must be a 1D DataArray")

        self._data = checkpoint_data(data)
        self._direct_weights, self._uncertainty = _capture_weighting(
            self._data, uncertainty=uncertainty, weights=direct_weights
        )
        self._coord_name: Hashable = data.dims[0]
        self._user_model: lmfit.Model | None = model
        if model is None:
            self._model: lmfit.Model = self._make_default_model()
        else:
            self._model = model
        self._sanitize_model_convolution_for_x()
        self._serialized_model_state = self._serialize_model_state(self._model)

        self._model_load_path: str | None = None
        if data_name is None:
            data_name = "data"
        if model_name is None:
            model_name = "model"
        self._data_name: str = data_name
        self._model_name: str = model_name

        if params is None:
            params = self._model.make_params()
        if not isinstance(params, lmfit.Parameters):
            params = self._model.make_params(**params)

        self._params: lmfit.Parameters = typing.cast("lmfit.Parameters", params)
        self._initial_params: lmfit.Parameters = self._params.copy()
        self._params_from_coord: dict[str, str] = {}
        self._current_row: int | None = None
        self._slider_steps: int = 10000
        self._slider_updating: bool = False
        self._slider_dragging: bool = False
        self._slider_widths: dict[str, float] = {}
        self._last_fit_y: np.ndarray | None = None
        self._last_residual: np.ndarray | None = None
        self._last_result_ds: xr.Dataset | None = None
        if not self._restoring_from_dataset:
            self._figure_fit_restore_configuration = None
            self._figure_fit_restored_indices = set()
        self._serialized_fit_result_blob: np.ndarray | None = None
        self._pending_persisted_fit_is_current: bool | None = None
        self._slider_drag_range: tuple[float, float] | None = None
        self._fit_is_current: bool = False
        self._table_widths_initialized: bool = False
        self._fit_thread: _FitWorker | None = None
        self._fit_scale_covar: bool | None = None
        self._fit_start_time: float | None = None
        self._fit_running_multi: bool = False
        self._standalone_fits: dict[int, FittedCurve] = {}
        self._fit_cancel_requested: bool = False
        self._fit_worker_callbacks: dict[_FitWorker, _FitWorkerCallbacks] = {}
        self._peak_lines: list[_PeakPositionLine] = []
        self._fit_multi_total: int | None = None
        self._fit_multi_step: int = 0
        self._fit_multi_params: lmfit.Parameters | None = None
        self._fit_multi_job: _FitJob | None = None
        self._fit_multi_generation: int | None = None
        self._fit_multi_last_live_refresh: float = 0.0
        self._fit_multi_live_refresh_pending: bool = False
        self._fit_multi_refresh_pending: bool = False
        self._fit_multi_last_elapsed: float | None = None
        self._fit_multi_sequence_write_history: bool | None = None
        self._param_bounds_repair_names: list[str] | None = None
        self._write_history = False
        self._refresh_fit_code_entries()

    @staticmethod
    def _live_parameter_expressions(
        params: lmfit.Parameters,
    ) -> tuple[tuple[typing.Any, typing.Any], ...]:
        """Return nonempty expression source without evaluating parameter values."""
        return tuple(
            (param.name, param._expr) for param in params.values() if param._expr
        )

    def _parameter_value(self, param: lmfit.Parameter) -> float:
        """Read a parameter without evaluating its expression."""
        return float(param._val)

    def _replace_current_params(self, params: lmfit.Parameters) -> None:
        """Replace parameters and refresh the executable inventory if needed."""
        expressions_changed = self._live_parameter_expressions(
            self._params
        ) != self._live_parameter_expressions(params)
        self._params = params
        if expressions_changed:
            self._refresh_fit_code_entries()

    def _fit_parameter_groups(
        self,
    ) -> tuple[tuple[str, lmfit.Parameters | None], ...]:
        """Return each live parameter group represented in the saved state."""
        return (("parameters", self._params),)

    def _parameter_expression_edit_locations(self) -> frozenset[str]:
        """Return parameter groups changed by a current-row expression edit."""
        return frozenset({"parameters"})

    def _build_fit_code_entries(
        self,
        *,
        parameter_expression: tuple[str, str | None] | None = None,
        parameter_group_overrides: Mapping[str, lmfit.Parameters | None] | None = None,
    ) -> tuple[typing.Any, ...]:
        """Build the exact live or candidate executable inventory."""
        entries = []
        model_entry = type(self)._model_code_trust_entry(self._serialized_model_state)
        if model_entry is not None:
            entries.append(model_entry)
        edited_locations = self._parameter_expression_edit_locations()
        safe_expressions = self._safe_model_parameter_expressions(
            self._serialized_model_state
        )
        for location, params in self._fit_parameter_groups():
            if (
                parameter_group_overrides is not None
                and location in parameter_group_overrides
            ):
                params = parameter_group_overrides[location]
            if params is None:
                continue
            expressions = self._live_parameter_expressions(params)
            if parameter_expression is not None and location in edited_locations:
                parameter_name, expression = parameter_expression
                expressions = tuple(
                    (
                        param.name,
                        expression if param.name == parameter_name else param._expr,
                    )
                    for param in params.values()
                    if (expression if param.name == parameter_name else param._expr)
                )
            entries.extend(
                type(self)._parameter_code_trust_entries(
                    expressions,
                    location_prefix=location,
                    safe_expressions=safe_expressions,
                )
            )
        return tuple(entries)

    @staticmethod
    def _new_fit_code_entries(
        current: Iterable[typing.Any], candidate: Iterable[typing.Any]
    ) -> tuple[typing.Any, ...]:
        """Return candidate identities that are not in the committed inventory."""
        current_identities = {entry.document_identity() for entry in current}
        return tuple(
            entry
            for entry in candidate
            if entry.document_identity() not in current_identities
        )

    def _fit_code_entries_with_model(
        self, model_entries: Iterable[typing.Any]
    ) -> tuple[typing.Any, ...]:
        """Replace the current model entry and retain every parameter entry."""
        return (
            *model_entries,
            *(
                entry
                for entry in self._fit_code_entries
                if entry.feature != self._MODEL_CODE_TRUST_FEATURE
            ),
        )

    def _refresh_fit_code_entries(self) -> None:
        """Cache the exact executable inventory after a fit-code mutation."""
        self._fit_code_entries = self._build_fit_code_entries()
        self._fit_execution_capability = None

    def _current_fit_execution_allowed(self, *, focus_on_block: bool = False) -> bool:
        """Authorize the current model and parameter expressions."""
        if execution_capability_allows(
            self._fit_execution_capability, self._fit_code_entries
        ):
            return True
        self._fit_execution_capability = self._issue_code_execution_capability(
            self._fit_code_entries,
            focus_on_block=focus_on_block,
        )
        return self._fit_execution_capability is not None

    def _clear_model_curves(self) -> None:
        """Clear derived curves without evaluating the current model."""
        self.fit_curve.setData([], [])
        self.residual_curve.setData([], [])
        self._last_fit_y = None
        self._last_residual = None
        self._update_component_curves(np.array([]))

    def _code_trust_changed(self) -> None:
        """Retry deferred restores and refresh the guarded fit preview."""
        self._fit_execution_capability = None
        pending = self._pending_fit_status
        if pending is not None:
            with self._history_suppressed():
                self.tool_status = pending
            if self._pending_fit_status is not None:
                return
            self._reset_history_stack()
        elif not self._current_fit_execution_allowed():
            self._cancel_fit_for_state_change()
            self._clear_model_curves()
            return
        if self._PERSISTED_FIT_RESULT_VAR not in self._deferred_restore_work:
            self._restore_pending_fit_result()
        self._update_fit_curve()

    def _fit_finished_connection_key(
        self, slot: Callable[..., typing.Any]
    ) -> tuple[object | None, object]:
        return getattr(slot, "__self__", None), getattr(slot, "__func__", slot)

    def _connect_fit_finished_once(self, slot: Callable[..., typing.Any]) -> None:
        key = self._fit_finished_connection_key(slot)
        if key in self._fit_finished_connection_keys:
            return

        self.sigFitFinished.connect(slot)
        self._fit_finished_connection_keys.add(key)

    def _ensure_fit_finished_connections(self) -> None:
        self._connect_fit_finished_once(self._replace_last_state)

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        right_container = QtWidgets.QWidget(central)
        right_container.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        self._right_layout = QtWidgets.QVBoxLayout(right_container)
        self._right_tabs = QtWidgets.QTabWidget(right_container)
        self._right_tabs.setTabPosition(QtWidgets.QTabWidget.TabPosition.North)
        self._setup_tab_scroll = _FitTabScrollArea(self._right_tabs)
        self._setup_tab_scroll.setObjectName("ftoolSetupTabScrollArea")
        self._fit_tab_scroll = _FitTabScrollArea(self._right_tabs)
        self._fit_tab_scroll.setObjectName("ftoolFitTabScrollArea")
        for scroll_area in (self._setup_tab_scroll, self._fit_tab_scroll):
            scroll_area.setWidgetResizable(True)
            scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            scroll_area.setHorizontalScrollBarPolicy(
                QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            )
            scroll_area.setVerticalScrollBarPolicy(
                QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
            )

        self._setup_tab = QtWidgets.QWidget(self._setup_tab_scroll)
        self._fit_tab = QtWidgets.QWidget(self._fit_tab_scroll)
        for tab in (self._setup_tab, self._fit_tab):
            tab.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Preferred,
            )
        self._setup_tab_layout = QtWidgets.QVBoxLayout(self._setup_tab)
        self._fit_tab_layout = QtWidgets.QVBoxLayout(self._fit_tab)
        self._setup_tab_scroll.setWidget(self._setup_tab)
        self._fit_tab_scroll.setWidget(self._fit_tab)
        self._right_tabs.addTab(self._setup_tab_scroll, "Setup")
        self._right_tabs.addTab(self._fit_tab_scroll, "Fit")
        self._right_layout.addWidget(self._right_tabs, stretch=1)
        layout.addWidget(right_container)

        self.main_splitter = QtWidgets.QSplitter(
            QtCore.Qt.Orientation.Vertical, central
        )
        layout.addWidget(self.main_splitter, stretch=1)

        plot_container = QtWidgets.QWidget(self.main_splitter)
        plot_layout = QtWidgets.QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)

        self.plot_widget = pg.GraphicsLayoutWidget()
        plot_layout.addWidget(self.plot_widget)
        self.residual_plot = self.plot_widget.addPlot(row=0, col=0)
        self.main_plot = self.plot_widget.addPlot(row=1, col=0)
        fit_menu = self.main_plot.vb.menu
        fit_menu.addSeparator()
        self.add_to_figure_action = typing.cast(
            "QtGui.QAction", fit_menu.addAction("Add Fit to Figure")
        )
        self.add_to_figure_action.setObjectName("ftoolAddFitToFigureAction")
        self.add_to_figure_action.setEnabled(False)
        self.add_to_figure_action.triggered.connect(self._add_fit_to_figure)
        fit_menu.aboutToShow.connect(
            lambda: self.add_to_figure_action.setEnabled(self.has_figure_fit_source())
        )
        self.residual_plot.setXLink(self.main_plot)
        self.residual_plot.hideAxis("bottom")
        self.plot_widget.ci.layout.setRowStretchFactor(0, 1)
        self.plot_widget.ci.layout.setRowStretchFactor(1, 3)
        self.plot_widget.ci.layout.setRowSpacing(0, 20)
        self.main_plot.getAxis("bottom").autoSIPrefix = False
        self.residual_plot.getAxis("left").autoSIPrefix = False

        self.main_plot.getAxis("left").setWidth(50)
        self.residual_plot.getAxis("left").setWidth(50)

        for plot_item in (self.main_plot, self.residual_plot):
            plot_item.setDefaultPadding(0)
            font = QtGui.QFont()
            font.setPointSizeF(11.0)
            for ax in ("left", "top", "right", "bottom"):
                plot_item.getAxis(ax).setTickFont(font)
                plot_item.getAxis(ax).setStyle(
                    autoExpandTextSpace=True, autoReduceTextSpace=True
                )

        self.legend: pg.LegendItem = self.main_plot.addLegend(offset=(5, 5))

        self.data_curve = self.main_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=6,
            symbolBrush=pg.mkBrush(30, 30, 30),
            symbolPen=pg.mkPen(120, 120, 120),
            name="Data",
        )
        self.data_errorbar = pg.ErrorBarItem(pen=pg.mkPen(120, 120, 120))
        self.main_plot.addItem(self.data_errorbar)
        self.fit_curve = self.main_plot.plot(
            pen=pg.mkPen(self.FIT_COLOR, width=2), name="Fit"
        )
        self.residual_curve = self.residual_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=6,
            symbolBrush=pg.mkBrush(30, 30, 30),
            symbolPen=pg.mkPen(120, 120, 120),
        )
        self.residual_zero = self.residual_plot.addLine(
            y=0.0, pen=pg.mkPen(self.FIT_COLOR, width=2)
        )
        self.component_curves: dict[str, pg.PlotCurveItem] = {}
        self.main_plot.showGrid(x=True, y=True, alpha=0.2)
        self.residual_plot.showGrid(x=True, y=True, alpha=0.2)
        self.main_plot.setLabel("bottom", self._coord_name)
        self.main_plot.setLabel("left", self._data.name)
        self.residual_plot.setLabel("left", "Residual")

        xvals = self._x_values()
        x_min = float(np.nanmin(xvals))
        x_max = float(np.nanmax(xvals))
        self.domain_min_line = _SnapCursorLine(
            pos=x_min,
            angle=90,
            movable=True,
            bounds=(x_min, x_max),
            pen=pg.mkPen(self.BOUNDS_COLOR, width=2, style=QtCore.Qt.PenStyle.DashLine),
        )
        self.domain_max_line = _SnapCursorLine(
            pos=x_max,
            angle=90,
            movable=True,
            bounds=(x_min, x_max),
            pen=pg.mkPen(self.BOUNDS_COLOR, width=2, style=QtCore.Qt.PenStyle.DashLine),
        )
        self.main_plot.addItem(self.domain_min_line)
        self.main_plot.addItem(self.domain_max_line)
        self.domain_min_line.sigDragged.connect(self._domain_min_line_dragged)
        self.domain_max_line.sigDragged.connect(self._domain_max_line_dragged)

        table_container = QtWidgets.QWidget(self.main_splitter)
        table_layout = QtWidgets.QHBoxLayout(table_container)
        table_layout.setContentsMargins(0, 0, 0, 0)
        table_panel = QtWidgets.QWidget()
        table_panel_layout = QtWidgets.QVBoxLayout(table_panel)
        table_panel_layout.setContentsMargins(0, 0, 0, 0)
        components_controls = QtWidgets.QHBoxLayout()
        self.components_check = QtWidgets.QCheckBox("Plot components")
        self.components_check.setChecked(False)
        self.components_check.toggled.connect(self._update_fit_curve)
        self.components_check.toggled.connect(self._emit_info_changed)
        components_controls.addWidget(self.components_check)
        components_controls.addStretch(1)
        table_panel_layout.addLayout(components_controls)
        self.table_splitter = QtWidgets.QSplitter(
            QtCore.Qt.Orientation.Horizontal, table_container
        )
        self.table_splitter.setChildrenCollapsible(False)

        self.param_model: _ParameterTableModel = _ParameterTableModel(
            self._params,
            self._params_from_coord,
            self,
        )
        self.param_model.sigParamsChanged.connect(self._update_fit_curve)
        self.param_model.sigParamsChanged.connect(self._refresh_slider_from_model)
        self.param_model.sigParamsChanged.connect(self._fit_configuration_changed)
        self.param_model.sigParamsChanged.connect(self._mark_fit_stale)
        self.param_model.sigParamsChanged.connect(self._write_state)
        self.param_model.sigInvalidBounds.connect(
            self._show_invalid_parameter_bounds_warning
        )
        self._ensure_fit_finished_connections()

        self.param_view = QtWidgets.QTableView()
        self.param_view.setModel(self.param_model)
        self.param_view.setCornerButtonEnabled(False)
        vert_header = typing.cast(
            "QtWidgets.QHeaderView", self.param_view.verticalHeader()
        )
        horiz_header = typing.cast(
            "QtWidgets.QHeaderView", self.param_view.horizontalHeader()
        )
        vert_header.setVisible(False)
        self.param_view.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.param_view.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.param_view.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked
            | QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed
            | QtWidgets.QAbstractItemView.EditTrigger.SelectedClicked
        )
        horiz_header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Interactive)
        self._schedule_table_width_init()
        value_delegate = _ParameterEditDelegate(self.param_model, self.param_view)
        for col in (1, 3, 4):
            self.param_view.setItemDelegateForColumn(col, value_delegate)
        self.param_view.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.param_view.resizeColumnsToContents()
        self.param_view.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.param_view.customContextMenuRequested.connect(self._show_param_menu)
        table_panel_layout.addWidget(self.param_view)
        self.table_splitter.addWidget(table_panel)
        table_layout.addWidget(self.table_splitter)

        self.guess_button = QtWidgets.QPushButton("Guess")
        self.guess_button.clicked.connect(self._guess_params)
        self.guess_button.setToolTip(
            "Estimate initial parameters based on the data and model.\n"
            "Only works if a `.guess` method is implemented for the model."
        )
        self.fit_button = QtWidgets.QPushButton("Fit")
        self.fit_button.clicked.connect(self._run_fit)
        self.fit_button.setToolTip("Run the fit with the current parameters.")
        self.fit_multi_button = QtWidgets.QPushButton("Fit ×20")
        self.fit_multi_button.clicked.connect(lambda: self._run_fit_multiple(20))
        self.fit_multi_button.setToolTip(
            "Run multiple fits (20) with the result of each fit used as the "
            "initial parameters for the next fit."
        )
        self.reset_button = QtWidgets.QPushButton("Reset")
        self.reset_button.clicked.connect(self._reset_params)
        self.reset_button.setToolTip("Reset parameters to their initial values.")
        self.copy_button = QtWidgets.QPushButton("Copy code")
        self.copy_button.clicked.connect(self.copy_code)
        self.copy_button.setEnabled(False)
        self.save_button = QtWidgets.QPushButton("Save fit")
        self.save_button.clicked.connect(self._save_fit)
        self.save_button.setEnabled(False)
        self.cancel_fit_button = QtWidgets.QPushButton("Cancel")
        self.cancel_fit_button.setToolTip("Abort the running fit sequence.")
        self.cancel_fit_button.setEnabled(False)
        self.cancel_fit_button.clicked.connect(self._cancel_fit)
        self._build_model_group()
        for model_options in self._model_option_registry().values():
            group = model_options["controls"]()
            model_options["visible"](False)
            self._setup_tab_layout.addWidget(group)

        x_vals = self._x_values()
        x_min, x_max = float(np.nanmin(x_vals)), float(np.nanmax(x_vals))
        x_decimals = erlab.utils.array.effective_decimals(x_vals)
        self.preprocess_group = QtWidgets.QGroupBox("Preprocess")
        preprocess_layout = QtWidgets.QVBoxLayout(self.preprocess_group)
        domain_layout = QtWidgets.QHBoxLayout()
        self.domain_minmax_label = QtWidgets.QLabel("X range")
        self.domain_min_spin = QtWidgets.QDoubleSpinBox()
        self.domain_max_spin = QtWidgets.QDoubleSpinBox()
        self.domain_min_spin.setKeyboardTracking(False)
        self.domain_max_spin.setKeyboardTracking(False)

        for spin in (self.domain_min_spin, self.domain_max_spin):
            spin.setRange(x_min, x_max)
            spin.setDecimals(x_decimals)
            spin.setSingleStep(10**-x_decimals if x_decimals > 0 else 1.0)
        self.domain_min_spin.setValue(x_min)
        self.domain_max_spin.setValue(x_max)
        self.domain_min_spin.valueChanged.connect(self._domain_changed)
        self.domain_max_spin.valueChanged.connect(self._domain_changed)
        self.domain_min_spin.valueChanged.connect(self._emit_info_changed)
        self.domain_max_spin.valueChanged.connect(self._emit_info_changed)
        domain_layout.addWidget(self.domain_minmax_label)
        domain_layout.addStretch(1)
        domain_layout.addWidget(self.domain_min_spin)
        domain_layout.addWidget(self.domain_max_spin)
        preprocess_layout.addLayout(domain_layout)

        self.normalize_check = QtWidgets.QCheckBox("Normalize by mean")
        self.normalize_check.setChecked(False)
        self.normalize_check.setToolTip(
            "Normalize the data by its mean value before fitting."
        )
        self.normalize_check.toggled.connect(self._mark_fit_stale)
        self.normalize_check.toggled.connect(self._fit_configuration_changed)
        self.normalize_check.toggled.connect(self._emit_info_changed)
        self.normalize_check.toggled.connect(self._write_state)
        self.normalize_check.toggled.connect(self._populate_data_curve)
        self.normalize_check.toggled.connect(self._reset_slider_widths)
        preprocess_layout.addWidget(self.normalize_check)
        self._setup_tab_layout.addWidget(self.preprocess_group)

        self.current_param_group = QtWidgets.QGroupBox("Parameter")
        param_layout = QtWidgets.QGridLayout(self.current_param_group)

        self.expr_label = QtWidgets.QLabel("")
        self.expr_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.expr_label.setFont(
            QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        )
        self.expr_label.setWordWrap(True)

        self.slider_width_label = QtWidgets.QLabel("Range")
        self.slider_width_spin = pg.SpinBox(dec=True, compactHeight=False, finite=False)
        self.slider_width_spin.setOpts(decimals=6, step=0.1)

        self.param_value_label = QtWidgets.QLabel("Value")
        self.param_value_spin = pg.SpinBox(dec=True, compactHeight=False, finite=False)
        self.param_value_spin.setOpts(decimals=6, step=0.1)

        self.param_mode_label = QtWidgets.QLabel("Mode")
        self.param_mode_combo = QtWidgets.QComboBox()
        self.param_mode_combo.addItem("Manual", userData="__fixed")
        for k, v in self._data.coords.items():
            if v.size == 1:
                self.param_mode_combo.addItem(f"Take from '{k}'", userData=k)

        self.param_value_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.param_value_slider.setRange(0, self._slider_steps)

        self.slider_width_label.setToolTip("The range of the slider.")
        self.slider_width_spin.setToolTip("The range of the slider.")
        self.param_value_label.setToolTip("Parameter value used for the fit.")
        self.param_value_spin.setToolTip("Parameter value used for the fit.")
        self.param_value_slider.setToolTip("Drag to adjust the parameter value.")

        param_layout.addWidget(self.expr_label, 0, 0, 1, 2)
        param_layout.addWidget(self.param_mode_label, 1, 0)
        param_layout.addWidget(self.param_mode_combo, 1, 1)
        param_layout.addWidget(self.param_value_label, 2, 0)
        param_layout.addWidget(self.param_value_spin, 2, 1)
        param_layout.addWidget(self.param_value_slider, 3, 0, 1, 2)
        param_layout.addWidget(self.slider_width_label, 4, 0)
        param_layout.addWidget(self.slider_width_spin, 4, 1)

        self.fit_options_group = QtWidgets.QGroupBox("Fit options")
        fit_layout = QtWidgets.QFormLayout(self.fit_options_group)

        self.timeout_spin = QtWidgets.QDoubleSpinBox()
        self.timeout_spin.setRange(0.1, 1e6)
        self.timeout_spin.setDecimals(2)
        self.timeout_spin.setValue(1.0)
        self.timeout_spin.setSingleStep(1.0)
        self.timeout_spin.setSuffix(" s")
        self.timeout_spin.setToolTip("Timeout for the fit evaluation.")

        self.nfev_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.nfev_spin.setRange(0, 10_000_000)
        self.nfev_spin.setValue(100)
        self.nfev_spin.setSingleStep(100)
        self.nfev_spin.setToolTip("Maximum number of function evaluations.")

        self.method_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.method_combo.addItems(
            [
                "leastsq",
                "least_squares",
                "nelder",
                "powell",
                "cobyla",
                "trust-constr",
            ]
        )
        self.method_combo.setCurrentText("least_squares")
        self.refit_on_source_update_check = self._make_refit_control()
        self.refit_on_source_update_check.setToolTip(
            "If checked, rerun the fit after this tool updates from ImageTool."
        )
        self.refit_on_source_update_check.toggled.connect(self._emit_info_changed)
        self.scale_covar_check = QtWidgets.QCheckBox("Scale covariance")
        self.scale_covar_check.setObjectName("ftoolScaleCovarCheck")
        self.scale_covar_check.setChecked(self._scale_covar_default)
        self.scale_covar_check.setToolTip(
            "Scale the parameter covariance by reduced chi-square. Disable this "
            "when supplied standard uncertainties are absolute."
        )
        self.scale_covar_check.toggled.connect(self._scale_covar_toggled)
        self.normalize_residuals_check = QtWidgets.QCheckBox("Normalize residuals")
        self.normalize_residuals_check.setObjectName("ftoolNormalizeResidualsCheck")
        self.normalize_residuals_check.setChecked(self._normalize_residuals_default)
        self.normalize_residuals_check.setEnabled(self._uncertainty is not None)
        self._update_residual_axis_label()
        self.normalize_residuals_check.setToolTip(
            "Divide residuals by the supplied standard uncertainty."
        )
        self.normalize_residuals_check.toggled.connect(
            self._normalize_residuals_toggled
        )
        self.timeout_spin.valueChanged.connect(self._emit_info_changed)
        self.nfev_spin.valueChanged.connect(self._emit_info_changed)
        self.method_combo.currentTextChanged.connect(self._emit_info_changed)
        self.timeout_spin.valueChanged.connect(self._fit_configuration_changed)
        self.nfev_spin.valueChanged.connect(self._fit_configuration_changed)
        self.method_combo.currentTextChanged.connect(self._fit_configuration_changed)

        fit_layout.addRow("Timeout", self.timeout_spin)
        fit_layout.addRow("Max nfev", self.nfev_spin)
        fit_layout.addRow("Method", self.method_combo)
        fit_layout.addRow(self.scale_covar_check)
        fit_layout.addRow(self.normalize_residuals_check)
        fit_layout.addRow(self.refit_on_source_update_check)
        self._fit_tab_layout.addWidget(self.fit_options_group)

        self.fit_buttons = QtWidgets.QGridLayout()
        self.fit_buttons.setContentsMargins(0, 0, 0, 0)
        self.fit_buttons.addWidget(self.fit_button, 0, 0)
        self.fit_buttons.addWidget(self.fit_multi_button, 0, 1)
        self.fit_buttons.addWidget(self.cancel_fit_button, 2, 0, 1, 2)

        stats_group = QtWidgets.QGroupBox()
        stats_layout = QtWidgets.QGridLayout(stats_group)
        stats_layout.setContentsMargins(8, 3, 8, 3)

        self.elapsed_label = QtWidgets.QLabel("Elapsed")
        self.elapsed_value = QtWidgets.QLabel("—")
        self.nfev_out_label = QtWidgets.QLabel("nfev")
        self.nfev_out_value = QtWidgets.QLabel("—")
        self.redchi_label = QtWidgets.QLabel("redchi")
        self.redchi_value = QtWidgets.QLabel("—")
        self.rsq_label = QtWidgets.QLabel("R²")
        self.rsq_value = QtWidgets.QLabel("—")
        self.aic_label = QtWidgets.QLabel("AIC")
        self.aic_value = QtWidgets.QLabel("—")
        self.bic_label = QtWidgets.QLabel("BIC")
        self.bic_value = QtWidgets.QLabel("—")

        self.elapsed_label.setToolTip("Wall-clock time for the last fit run.")
        self.elapsed_value.setToolTip("Wall-clock time for the last fit run.")
        self.nfev_out_label.setToolTip("Number of function evaluations used.")
        self.nfev_out_value.setToolTip("Number of function evaluations used.")
        self.redchi_label.setToolTip(
            "Reduced chi-square (chi-square per degree of freedom)."
        )
        self.redchi_value.setToolTip(
            "Reduced chi-square (chi-square per degree of freedom)."
        )
        self.rsq_label.setToolTip("Coefficient of determination (R²).")
        self.rsq_value.setToolTip("Coefficient of determination (R²).")
        self.aic_label.setToolTip("Akaike Information Criterion; lower is better.")
        self.aic_value.setToolTip("Akaike Information Criterion; lower is better.")
        self.bic_label.setToolTip("Bayesian Information Criterion; lower is better.")
        self.bic_value.setToolTip("Bayesian Information Criterion; lower is better.")

        stats_layout.addWidget(self.elapsed_label, 0, 0)
        stats_layout.addWidget(self.elapsed_value, 0, 1)
        stats_layout.addWidget(self.nfev_out_label, 0, 2)
        stats_layout.addWidget(self.nfev_out_value, 0, 3)
        stats_layout.addWidget(self.redchi_label, 1, 0)
        stats_layout.addWidget(self.redchi_value, 1, 1)
        stats_layout.addWidget(self.rsq_label, 1, 2)
        stats_layout.addWidget(self.rsq_value, 1, 3)
        stats_layout.addWidget(self.aic_label, 2, 0)
        stats_layout.addWidget(self.aic_value, 2, 1)
        stats_layout.addWidget(self.bic_label, 2, 2)
        stats_layout.addWidget(self.bic_value, 2, 3)

        self.parameters_group = QtWidgets.QGroupBox("Parameters")
        self.parameters_layout = QtWidgets.QVBoxLayout(self.parameters_group)
        self.parameters_button_layout = QtWidgets.QHBoxLayout()
        self.parameters_button_layout.addWidget(self.guess_button)
        self.parameters_button_layout.addWidget(self.reset_button)
        self.parameters_layout.addLayout(self.parameters_button_layout)
        self._fit_tab_layout.addWidget(self.parameters_group)
        self._fit_tab_layout.addWidget(self.current_param_group)

        self.copy_layout = QtWidgets.QGridLayout()
        self.copy_layout.addWidget(self.copy_button, 0, 0)
        self.copy_layout.addWidget(self.save_button, 0, 1)
        self._setup_tab_layout.addStretch()
        self._fit_tab_layout.addStretch()

        separator = _Separator()
        self._right_layout.addWidget(separator)
        self._right_layout.addLayout(self.fit_buttons)
        self._right_layout.addWidget(stats_group)
        self._right_layout.addLayout(self.copy_layout)

        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 2)

        selection_model = typing.cast(
            "QtCore.QItemSelectionModel", self.param_view.selectionModel()
        )
        selection_model.currentChanged.connect(self._on_param_selected)

        self.slider_width_spin.valueChanged.connect(self._on_slider_width_changed)
        self.param_value_spin.valueChanged.connect(self._on_slider_value_changed)
        self.param_mode_combo.currentIndexChanged.connect(self._on_param_mode_changed)
        self.param_value_slider.valueChanged.connect(self._on_slider_moved)
        self.param_value_slider.sliderPressed.connect(self._on_slider_pressed)
        self.param_value_slider.sliderReleased.connect(self._on_slider_released)

        self._populate_data_curve()
        if self.param_model.rowCount() > 0:
            self.param_view.selectRow(0)
        self._update_history_actions()

        self._sync_model_display()
        self._sync_model_specific_controls()

    def _infer_model_choice(self, model: lmfit.Model) -> str | None:
        for name, model_cls in self.MODEL_CHOICES.items():
            if isinstance(model, model_cls):
                return name
        if isinstance(
            model.func, erlab.analysis.fit.functions.dynamic.MultiPeakFunction
        ):
            return "MultiPeakModel"
        if model.func == erlab.analysis.fit.models.FermiEdgeModel._lin_broad_fd:
            return "FermiEdgeModel"
        if model.func == erlab.analysis.fit.models.StepEdgeModel._step_linbkg_broad:
            return "StepEdgeModel"
        if isinstance(
            model.func, erlab.analysis.fit.functions.dynamic.PolynomialFunction
        ):
            return "PolynomialModel"
        if model.func == erlab.analysis.fit.functions.tll:
            return "TLLModel"
        if model.func == erlab.analysis.fit.functions.sc_spectral_function:
            return "SymmetrizedGapModel"

        return None

    def _make_default_model(self) -> lmfit.Model:
        return erlab.analysis.fit.models.MultiPeakModel(
            npeaks=1,
            peak_shapes="voigt",
            fd=False,
            background="none",
            convolve=False,
            segmented=False,
        )

    def _model_option_registry(self) -> dict[str, dict[str, Callable]]:
        return {
            "MultiPeakModel": {
                "kwargs": self._make_multipeak_model_kwargs,
                "controls": self._build_multipeak_group,
                "sync": self._sync_multipeak_controls,
                "visible": self._set_multipeak_group_visible,
            },
            "PolynomialModel": {
                "kwargs": self._make_polynomial_model_kwargs,
                "controls": self._build_polynomial_group,
                "sync": self._sync_polynomial_controls,
                "visible": self._set_polynomial_group_visible,
            },
            "ExpressionModel": {
                "kwargs": self._make_expression_model_kwargs,
                "controls": self._build_expression_group,
                "sync": self._sync_expression_controls,
                "visible": self._set_expression_group_visible,
            },
        }

    def _make_model_from_choice(self, model_choice: str) -> lmfit.Model:
        registry = self._model_option_registry()
        kwargs: dict[str, typing.Any] = {}
        if model_choice in registry:
            kwargs = registry[model_choice]["kwargs"]()
        model_cls = self.MODEL_CHOICES[model_choice]
        return model_cls(**kwargs)

    def _build_model_group(self) -> None:
        self.model_group = QtWidgets.QGroupBox("Model")
        model_layout = QtWidgets.QVBoxLayout(self.model_group)

        self.model_combo = QtWidgets.QComboBox()
        for name in self.MODEL_CHOICES:
            self.model_combo.addItem(name, userData=name)
        model_choice = self._infer_model_choice(self._model)
        if not model_choice and self._model_load_path is None:
            self.model_combo.addItem("User", userData="__user")
        self.model_combo.addItem("From file", userData="__file")
        self.model_combo.currentIndexChanged.connect(self._on_model_choice_changed)

        self.model_repr_label = QtWidgets.QLabel("")
        self.model_repr_label.setWordWrap(True)
        self.model_repr_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )

        model_layout.addWidget(self.model_repr_label)
        model_layout.addWidget(self.model_combo)
        self._setup_tab_layout.addWidget(self.model_group)

    def _sync_model_display(self) -> None:
        self.model_repr_label.setText(f"Current: {self._model!r}")
        with QtCore.QSignalBlocker(self.model_combo):
            label = self._infer_model_choice(self._model)
            if label is None:
                if self._model_load_path is not None:
                    idx = self.model_combo.findData("__file")
                else:
                    idx = self.model_combo.findData("__user")
                self.model_combo.setCurrentIndex(idx)
            else:
                self.model_combo.setCurrentIndex(self.model_combo.findData(label))

    def _sync_model_specific_controls(self) -> None:
        registry = self._model_option_registry()
        model_choice = self._infer_model_choice(self._model)

        for name, handlers in registry.items():
            is_active = name == model_choice
            handlers["visible"](is_active)
            if is_active:
                handlers["sync"]()

    def _make_multipeak_model_kwargs(self) -> dict[str, typing.Any]:
        convolve = self.convolve_check.isChecked()
        oversample = self.oversample_spin.value()
        return dict(
            npeaks=self.npeaks_spin.value(),
            peak_shapes=typing.cast(
                "typing.Literal['lorentzian', 'gaussian', 'voigt']",
                self.peak_shape_combo.currentText(),
            ),
            fd=self.fd_check.isChecked(),
            background=typing.cast(
                "typing.Literal['none', 'constant', 'linear', 'polynomial', 'shirley']",
                self.background_combo.currentText(),
            ),
            degree=self.degree_spin.value(),
            convolve=convolve,
            segmented=self._auto_segmented(convolve),
            **({"oversample": oversample} if convolve else {}),
        )

    @QtCore.Slot()
    def _refresh_multipeak_model(self) -> None:
        self._set_model_from_local_edit(
            self._make_model_from_choice("MultiPeakModel"),
            merge_params=True,
        )

    def _build_multipeak_group(self) -> QtWidgets.QWidget:
        self.multipeak_group = QtWidgets.QGroupBox("MultiPeakModel options")
        multipeak_layout = QtWidgets.QGridLayout(self.multipeak_group)

        self.npeaks_label = QtWidgets.QLabel("# Peaks")
        self.npeaks_spin = QtWidgets.QSpinBox()
        self.npeaks_spin.setRange(1, 20)
        self.npeaks_spin.setValue(1)

        self.peak_shape_label = QtWidgets.QLabel("Peak shape")
        self.peak_shape_combo = QtWidgets.QComboBox()
        self.peak_shape_combo.addItems(["lorentzian", "gaussian", "voigt"])
        self.peak_shape_combo.setCurrentText("voigt")

        self.fd_check = QtWidgets.QCheckBox("Fermi-Dirac")
        self.fd_check.setChecked(False)
        self.fd_check.setToolTip("Multiply with a Fermi-Dirac distribution.")

        self.background_label = QtWidgets.QLabel("Background")
        self.background_combo = QtWidgets.QComboBox()
        self.background_combo.addItems(
            ["none", "constant", "linear", "polynomial", "shirley"]
        )
        self.background_combo.setCurrentText("none")
        self.background_combo.setToolTip("Type of background to use.")

        self.degree_label = QtWidgets.QLabel("Degree")
        self.degree_spin = QtWidgets.QSpinBox()
        self.degree_spin.setRange(0, 10)
        self.degree_spin.setValue(2)
        self.degree_spin.setToolTip("Degree of the polynomial background.")

        self.convolve_check = QtWidgets.QCheckBox("Convolve")
        self.convolve_check.setChecked(False)
        self.convolve_check.setToolTip(
            "Convolve peaks with a Gaussian to account for instrumental "
            "broadening.\n"
            "Adds a parameter 'resolution' to the model, which "
            "corresponds to the FWHM of the Gaussian kernel."
        )

        self.oversample_label = QtWidgets.QLabel("Oversample")
        self.oversample_spin = QtWidgets.QSpinBox()
        self.oversample_spin.setRange(1, 64)
        self.oversample_spin.setToolTip(
            "Factor to oversample x during convolution to improve "
            "accuracy for narrow features."
        )
        self.oversample_spin.setValue(3)
        self._set_oversample_enabled(self.convolve_check.isChecked())

        multipeak_layout.addWidget(self.npeaks_label, 0, 0)
        multipeak_layout.addWidget(self.npeaks_spin, 0, 1)
        multipeak_layout.addWidget(self.peak_shape_label, 1, 0)
        multipeak_layout.addWidget(self.peak_shape_combo, 1, 1)
        multipeak_layout.addWidget(self.background_label, 2, 0)
        multipeak_layout.addWidget(self.background_combo, 2, 1)
        multipeak_layout.addWidget(self.degree_label, 3, 0)
        multipeak_layout.addWidget(self.degree_spin, 3, 1)
        multipeak_layout.addWidget(self.fd_check, 4, 0)
        multipeak_layout.addWidget(self.convolve_check, 4, 1)
        multipeak_layout.addWidget(self.oversample_label, 5, 0)
        multipeak_layout.addWidget(self.oversample_spin, 5, 1)

        self.npeaks_spin.valueChanged.connect(self._refresh_multipeak_model)
        self.peak_shape_combo.currentTextChanged.connect(self._refresh_multipeak_model)
        self.fd_check.toggled.connect(self._refresh_multipeak_model)
        self.background_combo.currentTextChanged.connect(self._on_bkg_changed)
        self.degree_spin.valueChanged.connect(self._refresh_multipeak_model)
        self.convolve_check.toggled.connect(self._refresh_multipeak_model)
        self.convolve_check.toggled.connect(self._set_oversample_enabled)
        self.oversample_spin.valueChanged.connect(self._refresh_multipeak_model)

        self._set_multipeak_group_visible(False)
        return self.multipeak_group

    def _on_bkg_changed(self, value: str) -> None:
        self._set_degree_visibility(value == "polynomial")
        self._refresh_multipeak_model()

    def _set_degree_visibility(self, visible: bool) -> None:
        self.degree_label.setVisible(visible)
        self.degree_spin.setVisible(visible)

    def _set_oversample_enabled(self, enabled: bool) -> None:
        self.oversample_label.setEnabled(enabled)
        self.oversample_spin.setEnabled(enabled)

    def _sync_multipeak_controls(self) -> None:
        if not isinstance(self._model, erlab.analysis.fit.models.MultiPeakModel):
            return
        with (
            QtCore.QSignalBlocker(self.npeaks_spin),
            QtCore.QSignalBlocker(self.peak_shape_combo),
            QtCore.QSignalBlocker(self.fd_check),
            QtCore.QSignalBlocker(self.background_combo),
            QtCore.QSignalBlocker(self.degree_spin),
            QtCore.QSignalBlocker(self.convolve_check),
            QtCore.QSignalBlocker(self.oversample_spin),
        ):
            self.npeaks_spin.setValue(self._model.func.npeaks)
            self.peak_shape_combo.setCurrentText(self._model.func._peak_shapes[0])
            self.fd_check.setChecked(self._model.func.fd)
            self.background_combo.setCurrentText(self._model.func.background)
            degree = (
                self._model.func.bkg_degree
                if self._model.func.background == "polynomial"
                else 2
            )
            self.degree_spin.setValue(degree)
            self.convolve_check.setChecked(self._model.func.convolve)
            self.oversample_spin.setValue(getattr(self._model.func, "oversample", 1))
        self._set_degree_visibility(self.background_combo.currentText() == "polynomial")
        self._set_oversample_enabled(self.convolve_check.isChecked())

    def _set_multipeak_group_visible(self, visible: bool) -> None:
        self.multipeak_group.setVisible(visible)
        self.multipeak_group.setEnabled(visible)

    @QtCore.Slot()
    def _refresh_polynomial_model(self) -> None:
        degree = int(self.poly_degree_spin.value())
        if degree == self._model.func.degree:
            return
        self._set_model_from_local_edit(
            self._make_model_from_choice("PolynomialModel"),
            merge_params=True,
        )

    def _make_polynomial_model_kwargs(self) -> dict[str, typing.Any]:
        return {"degree": int(self.poly_degree_spin.value())}

    def _build_polynomial_group(self) -> QtWidgets.QWidget:
        self.polynomial_group = QtWidgets.QGroupBox("PolynomialModel options")
        poly_layout = QtWidgets.QGridLayout(self.polynomial_group)

        self.poly_degree_label = QtWidgets.QLabel("Degree")
        self.poly_degree_spin = QtWidgets.QSpinBox()
        self.poly_degree_spin.setRange(0, 20)
        self.poly_degree_spin.setValue(9)

        poly_layout.addWidget(self.poly_degree_label, 0, 0)
        poly_layout.addWidget(self.poly_degree_spin, 0, 1)

        self.poly_degree_spin.valueChanged.connect(self._refresh_polynomial_model)
        return self.polynomial_group

    def _sync_polynomial_controls(self) -> None:
        if not isinstance(self._model, erlab.analysis.fit.models.PolynomialModel):
            return
        with QtCore.QSignalBlocker(self.poly_degree_spin):
            self.poly_degree_spin.setValue(self._model.func.degree)

    def _set_polynomial_group_visible(self, visible: bool) -> None:
        self.polynomial_group.setVisible(visible)
        self.polynomial_group.setEnabled(visible)

    def _expression_model_edit_entries(
        self, kwargs: Mapping[str, typing.Any]
    ) -> tuple[typing.Any, ...]:
        """Return the exact code that an ExpressionModel constructor can run."""
        return lmfit_expression_model_code_entries(
            str(kwargs["expr"]),
            str(init_script) if (init_script := kwargs.get("init_script")) else None,
            feature=self._MODEL_CODE_TRUST_FEATURE,
            location="model",
        )

    @QtCore.Slot()
    def _refresh_expression_model(self) -> None:
        kwargs = self._make_expression_model_kwargs()
        model_entries = self._expression_model_edit_entries(kwargs)
        execution_entries = self._fit_code_entries_with_model(model_entries)
        edited_entries = self._new_fit_code_entries(
            self._fit_code_entries, execution_entries
        )
        previous_trust = self._current_document_trust()
        applied = False
        try:
            with self._local_code_edit(
                execution_entries,
                edited_entries=edited_entries,
                focus_on_block=True,
            ) as capability:
                if not execution_capability_allows(capability, execution_entries):
                    return
                model = lmfit.models.ExpressionModel(**kwargs)
                self._apply_model(
                    model,
                    model_state=self._serialize_model_state(model),
                    merge_params=True,
                    refresh_views=False,
                )
                applied = True
        except Exception:
            self._show_error(
                "Expression error",
                "While creating the ExpressionModel from the given expression, "
                "an error occurred. Please check the expression syntax.",
            )
        if applied:
            self._finish_model_change(
                refresh_fit=self._current_document_trust() == previous_trust
            )

    def _make_expression_model_kwargs(self) -> dict[str, typing.Any]:
        kwargs = {
            "expr": self.expr_edit.toPlainText().strip().replace("\n", " "),
            "independent_vars": [self.indep_var_edit.text().strip()],
        }
        init_script: str | None = self.expr_init_script_dialog.get_script()
        if init_script:
            kwargs["init_script"] = init_script

        return kwargs

    def _build_expression_group(self) -> QtWidgets.QWidget:
        self.expression_group = QtWidgets.QGroupBox("ExpressionModel options")
        expr_layout = QtWidgets.QVBoxLayout(self.expression_group)

        indep_var_layout = QtWidgets.QHBoxLayout()
        self.indep_var_edit = erlab.interactive.utils.ResizingLineEdit()
        self.indep_var_edit.setText("x")
        indep_var_layout.setSpacing(0)
        indep_var_layout.addWidget(QtWidgets.QLabel("f("))
        indep_var_layout.addWidget(self.indep_var_edit)
        indep_var_layout.addWidget(QtWidgets.QLabel(")"))
        indep_var_layout.addStretch(1)

        expr_edit_layout = QtWidgets.QHBoxLayout()
        self.expr_edit = _PythonCodeEditor()
        self.expr_edit.setMinimumWidth(200)
        self.expr_edit.setAcceptRichText(False)
        self.expr_edit.setPlainText("a * x + b")
        expr_edit_layout.addWidget(QtWidgets.QLabel("="))
        expr_edit_layout.addWidget(self.expr_edit)

        button_layout = QtWidgets.QHBoxLayout()
        self.expr_apply_button = QtWidgets.QPushButton("Apply")
        self.expr_init_script_button = QtWidgets.QPushButton("Edit init script…")
        button_layout.addWidget(self.expr_init_script_button)
        button_layout.addWidget(self.expr_apply_button)

        self.expr_init_script_dialog = _ExpressionInitScriptDialog(self)

        expr_layout.addLayout(indep_var_layout)
        expr_layout.addLayout(expr_edit_layout)
        expr_layout.addLayout(button_layout)

        self.expr_apply_button.clicked.connect(self._refresh_expression_model)
        self.expr_init_script_button.clicked.connect(self._show_init_script_editor)
        return self.expression_group

    @QtCore.Slot()
    def _show_init_script_editor(self) -> None:
        if not isinstance(self._model, lmfit.models.ExpressionModel):
            return
        self.expr_init_script_dialog.show()
        self.expr_init_script_dialog.raise_()
        self.expr_init_script_dialog.activateWindow()

    def _sync_expression_controls(self) -> None:
        if not isinstance(self._model, lmfit.models.ExpressionModel):
            return
        self.indep_var_edit.setText(self._model.independent_vars[0])
        self.expr_edit.setText(self._model.expr)

    def _set_expression_group_visible(self, visible: bool) -> None:
        self.expression_group.setVisible(visible)
        self.expression_group.setEnabled(visible)
        if not visible:
            self.expr_init_script_dialog.hide()

    def set_model(
        self,
        model: lmfit.Model,
        *,
        model_load_path: str | None = None,
        merge_params: bool = False,
        reset_params_from_coord: bool = False,
    ) -> None:
        if merge_params and not self._current_fit_execution_allowed(
            focus_on_block=True
        ):
            return
        self._apply_model(
            model,
            model_load_path=model_load_path,
            merge_params=merge_params,
            reset_params_from_coord=reset_params_from_coord,
        )

    def _apply_model(
        self,
        model: lmfit.Model,
        *,
        model_state: tuple[str, str] | None = None,
        model_load_path: str | None = None,
        merge_params: bool = False,
        reset_params_from_coord: bool = False,
        refresh_views: bool = True,
    ) -> None:
        """Commit a model after its stored or local authorization succeeds."""
        if model_state is None:
            model_state = self._serialize_model_state(model)
        prev_params = self._params
        prev_model = self._model
        prev_widths = dict(self._slider_widths)
        params_from_coord = (
            {} if reset_params_from_coord else self._params_from_coord.copy()
        )
        self._sanitize_model_convolution_for_x(model)
        params = model.make_params()
        if merge_params and prev_params is not None and prev_model is not None:
            self._merge_params(prev_params, params, prev_model, model)
        params_from_coord = {
            name: coord for name, coord in params_from_coord.items() if name in params
        }
        initial_params = params.copy()
        slider_widths = {
            name: width for name, width in prev_widths.items() if name in params
        }
        self._model = model
        self._serialized_model_state = model_state
        self._model_load_path = model_load_path
        self._params = params
        self._initial_params = initial_params
        self._params_from_coord = params_from_coord
        self._slider_widths = slider_widths
        self._fit_configuration_changed()
        self._refresh_fit_code_entries()
        self.param_model.set_params(
            self._params,
            self._params_from_coord,
            emit_changed=False,
        )
        self._sync_model_display()
        self._sync_model_specific_controls()
        if self.param_model.rowCount() > 0:
            self.param_view.selectRow(0)
        if refresh_views:
            self._finish_model_change()
        self._register_model_class(type(model))

    def _finish_model_change(self, *, refresh_fit: bool = True) -> None:
        """Notify model consumers after executable trust is committed."""
        if refresh_fit:
            self._update_fit_curve()
        self._refresh_slider_from_model()
        self._mark_fit_stale()
        self._write_state()

    def _set_model_from_local_edit(
        self,
        model: lmfit.Model,
        *,
        model_state: tuple[str, str] | None = None,
        model_load_path: str | None = None,
        merge_params: bool = False,
        reset_params_from_coord: bool = False,
    ) -> bool:
        """Apply one explicit UI model edit under a scoped capability."""
        if model_state is None:
            model_state = self._serialize_model_state(model)
        model_entry = type(self)._model_code_trust_entry(model_state)
        model_entries = () if model_entry is None else (model_entry,)
        execution_entries = self._fit_code_entries_with_model(model_entries)
        edited_entries = self._new_fit_code_entries(
            self._fit_code_entries, execution_entries
        )
        previous_trust = self._current_document_trust()
        with self._local_code_edit(
            execution_entries,
            edited_entries=edited_entries,
            focus_on_block=True,
        ) as capability:
            if not execution_capability_allows(capability, execution_entries):
                return False
            self._apply_model(
                model,
                model_state=model_state,
                model_load_path=model_load_path,
                merge_params=merge_params,
                reset_params_from_coord=reset_params_from_coord,
                refresh_views=False,
            )
        self._finish_model_change(
            refresh_fit=self._current_document_trust() == previous_trust
        )
        return True

    @QtCore.Slot(int)
    def _on_model_choice_changed(self, _index: int) -> None:
        label = self.model_combo.currentData(role=QtCore.Qt.ItemDataRole.UserRole)
        if label == "__file":
            model_load_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Load lmfit model",
                "",
                "lmfit Model Files (*.sav *.json *.model);;All files (*)",
            )
            if not model_load_path:
                self._sync_model_display()
                return
            try:
                serialized = pathlib.Path(model_load_path).read_text()
                candidate_entry = type(self)._model_code_trust_entry(("", serialized))
                candidate_entries = (
                    () if candidate_entry is None else (candidate_entry,)
                )
                capability = self._review_code_candidate(
                    candidate_entries,
                    document_name="lmfit model file",
                    object_name="fit_model_file_code_trust_review_dialog",
                    window_title="Review lmfit Model File",
                )
                if not execution_capability_allows(capability, candidate_entries):
                    self._sync_model_display()
                    return
                loaded_model = _load_lmfit_for_ftool_restore(
                    lambda: fit_serialization.loads_model(serialized)
                )
                loaded_model_state = self._serialize_model_state(
                    loaded_model, serialized=serialized
                )
                if not self._set_model_from_local_edit(
                    loaded_model,
                    model_state=loaded_model_state,
                    model_load_path=model_load_path,
                    merge_params=True,
                    reset_params_from_coord=True,
                ):
                    self._sync_model_display()
            except Exception:
                self._show_error(
                    "Model creation failed",
                    "Failed to load the selected model file. Reverting to the "
                    "previous model.",
                )
                self._sync_model_display()
            return

        expression_kwargs: dict[str, typing.Any] | None = None
        model_state: tuple[str, str] | None = None
        model: lmfit.Model | None = None
        if label == "ExpressionModel":
            expression_kwargs = self._make_expression_model_kwargs()
            model_entries = self._expression_model_edit_entries(expression_kwargs)
        elif label == "__user":
            model = self._user_model
            if model is None:  # pragma: no cover - the User item requires a model.
                self._sync_model_display()
                return
            model_state = self._serialize_model_state(model)
            entry = type(self)._model_code_trust_entry(model_state)
            model_entries = () if entry is None else (entry,)
        else:
            try:
                model = self._make_model_from_choice(label)
                model_state = self._serialize_model_state(model)
                entry = type(self)._model_code_trust_entry(model_state)
                model_entries = () if entry is None else (entry,)
            except Exception:
                self._show_error(
                    "Model creation failed",
                    f"Failed to create model '{label}'. Reverting to previous model.",
                )
                self._sync_model_display()
                return

        execution_entries = self._fit_code_entries_with_model(model_entries)
        edited_entries = self._new_fit_code_entries(
            self._fit_code_entries, execution_entries
        )
        previous_trust = self._current_document_trust()
        applied = False
        try:
            with self._local_code_edit(
                execution_entries,
                edited_entries=edited_entries,
                focus_on_block=True,
            ) as capability:
                if not execution_capability_allows(capability, execution_entries):
                    self._sync_model_display()
                    return
                if expression_kwargs is not None:
                    model = lmfit.models.ExpressionModel(**expression_kwargs)
                    model_state = self._serialize_model_state(model)
                self._apply_model(
                    typing.cast("lmfit.Model", model),
                    model_state=typing.cast("tuple[str, str]", model_state),
                    merge_params=True,
                    reset_params_from_coord=True,
                    refresh_views=False,
                )
                applied = True
        except Exception:
            self._show_error(
                "Model creation failed",
                f"Failed to create model '{label}'. Reverting to previous model.",
            )
            self._sync_model_display()
        if applied:
            self._finish_model_change(
                refresh_fit=self._current_document_trust() == previous_trust
            )

    @property
    def tool_status(self) -> StateModel:
        return self.StateModel(
            data_name=self._data_name,
            model_name=self._model_name,
            model_state=self._serialized_model_state,
            model_load_path=self._model_load_path,
            domain=self._fit_domain(),
            normalize_mean=self.normalize_check.isChecked(),
            show_components=self.components_check.isChecked(),
            refit_on_source_update=self._can_recalculate(),
            scale_covar=self.scale_covar_check.isChecked(),
            normalize_residuals=self.normalize_residuals_check.isChecked(),
            uncertainty_name=self._uncertainty_name,
            weights_name=self._direct_weights_name,
            timeout=self.timeout_spin.value(),
            max_nfev=self.nfev_spin.value(),
            method=self.method_combo.currentText(),
            slider_widths=dict(self._slider_widths),
            params=self._serialize_params(self._params),
            params_from_coord=self._params_from_coord.copy(),
            figure_fit_restore_configuration=self._figure_fit_restore_configuration,
            figure_fit_restored_indices=tuple(
                sorted(self._figure_fit_restored_indices)
            ),
        )

    @tool_status.setter
    def tool_status(self, status: StateModel) -> None:
        self._restore_tool_status(status)

    def _restore_tool_status(
        self, status: StateModel, *, as_local_edit: bool = False
    ) -> bool:
        """Restore state and report whether its executable settings were applied."""
        try:
            with self._tool_status_code_execution(
                status, as_local_edit=as_local_edit
            ) as (
                entries,
                capability,
                local_edit,
            ):
                self._apply_fit_tool_status(
                    status,
                    entries,
                    capability,
                    local_edit=local_edit,
                )
        except _FitCodeEditRejected:
            return False
        return self._pending_fit_status is None

    def _apply_fit_tool_status(
        self,
        status: StateModel,
        entries: tuple[typing.Any, ...],
        capability: object | None,
        *,
        local_edit: bool,
    ) -> None:
        self._apply_fit1d_tool_status(
            status, entries, capability, local_edit=local_edit
        )

    @QtCore.Slot()
    def _show_import_fit_setup(self) -> None:
        dialog = _ImportFitSetupDialog(self)
        dialog.exec()
        if erlab.interactive.utils.qt_is_valid(dialog):
            dialog.deleteLater()

    def _fit_setup(self) -> _FitSetup:
        return _FitSetup(
            model_name=self._model_name,
            model_state=self._serialized_model_state,
            model_load_path=self._model_load_path,
            params=self._serialize_params(self._params),
            params_from_coord=self._params_from_coord.copy(),
            slider_widths=dict(self._slider_widths),
        )

    def _fit_setup_import_error(
        self, source: Fit1DTool | _FitSetup, *, data: xr.DataArray | None = None
    ) -> str | None:
        if source is self:
            return "Select another ftool."
        if isinstance(source, Fit1DTool):
            if (
                source._pending_fit_status is not None
                or not source._current_fit_execution_allowed()
            ):
                return (
                    "Review and allow the model and expressions "
                    "in the source ftool first."
                )
            setup = source._fit_setup()
        else:
            setup = source
        if data is None:
            data = self.tool_data
        sequence_dims = set(data.dims[:-1])
        params = {state[0]: state for state in setup.params}
        for name, coord_name in setup.params_from_coord.items():
            if name not in params:
                return (
                    f"Remove the invalid coordinate binding for {name!r} "
                    "in the source ftool."
                )
            if coord_name not in data.coords:
                return (
                    f"Missing coordinate {coord_name!r} for {name!r}. "
                    "Add it to the destination or change the source binding."
                )
            coord = data.coords[coord_name]
            if coord.size != 1 and not set(coord.dims).issubset(sequence_dims):
                return (
                    f"Coordinate {coord_name!r} must have one value "
                    "per destination curve. "
                    "Change the source binding or the destination coordinate."
                )
            values = np.asarray(coord.values)
            if (
                not np.issubdtype(values.dtype, np.number)
                or np.iscomplexobj(values)
                or not np.isfinite(values).all()
            ):
                return f"Coordinate {coord_name!r} must contain finite real numbers."
            state = params[name]
            if np.any(values < state[4]) or np.any(values > state[5]):
                return (
                    f"Coordinate {coord_name!r} is outside the bounds "
                    f"for parameter {name!r}. "
                    "Adjust the bounds in the source ftool."
                )
        return None

    @staticmethod
    def _fit_setup_params_for_data(
        params: list[tuple[typing.Any, ...]],
        bindings: Mapping[str, str],
        data: xr.DataArray,
    ) -> list[tuple[typing.Any, ...]]:
        imported = []
        for state in copy.deepcopy(params):
            value = (
                float(data.coords[bindings[state[0]]].item())
                if state[0] in bindings
                else state[1]
            )
            imported.append(
                (state[0], value, *state[2:7], None, None, value, state[10])
            )
        return imported

    def _fit_setup_code_entries(self, setup: _FitSetup) -> tuple[typing.Any, ...]:
        return setup.code_entries()

    def _apply_imported_fit_setup(
        self,
        setup: _FitSetup,
        model: lmfit.Model,
        params: lmfit.Parameters,
        initial_params: lmfit.Parameters,
    ) -> None:
        self._model = model
        self._serialized_model_state = setup.model_state
        self._model_name = setup.model_name
        self._model_load_path = setup.model_load_path
        self._params = params
        self._initial_params = initial_params
        self._params_from_coord = setup.params_from_coord.copy()
        self._slider_widths = dict(setup.slider_widths)
        self._pending_fit_status = None
        self._figure_fit_restore_configuration = None
        self._figure_fit_restored_indices.clear()
        self._invalidate_fit_result_payload()
        self._fit_configuration_changed()

    def _finish_fit_setup_import(self, *, refresh_fit: bool) -> None:
        if refresh_fit:
            self._update_fit_curve()
        self._refresh_slider_from_model()
        self._mark_fit_stale()
        self._write_state()

    def _import_fit_setup(self, source: Fit1DTool | _FitSetup) -> bool:
        reason = self._fit_setup_import_error(source)
        if reason is not None:
            self._show_warning("Cannot import fit setup", reason)
            return False
        setup = source._fit_setup() if isinstance(source, Fit1DTool) else source
        entries = self._fit_setup_code_entries(setup)
        previous_trust = self._current_document_trust()
        repaired_bounds: list[str] = []
        try:
            with self._local_code_edit(
                entries,
                edited_entries=self._new_fit_code_entries(
                    self._fit_code_entries, entries
                ),
                focus_on_block=True,
            ) as capability:
                if not execution_capability_allows(capability, entries):
                    return False
                try:
                    params = typing.cast(
                        "lmfit.Parameters",
                        self._deserialize_params(
                            self._fit_setup_params_for_data(
                                setup.params, setup.params_from_coord, self._data
                            ),
                            repaired_bounds=repaired_bounds,
                        ),
                    )
                    cls_info, model_state = setup.model_state
                    model = _load_lmfit_for_ftool_restore(
                        lambda: fit_serialization.loads_model(model_state),
                        params=params,
                    )
                    model_class = _REGISTERED_MODEL_CLASSES.get(cls_info)
                    if model_class is not None and (
                        type(model) is lmfit.Model
                        or issubclass(model_class, type(model))
                    ):
                        with contextlib.suppress(TypeError):
                            model.__class__ = model_class
                    self._sanitize_model_convolution_for_x(model)
                    initial_params = params.copy()
                except Exception:
                    self._show_error(
                        "Model restore failed", "Failed to import model settings."
                    )
                    _reject_fit_code_edit()
                if self._fit_running():
                    self._cancel_fit_for_state_change()
                with self._history_suppressed():
                    self._apply_imported_fit_setup(setup, model, params, initial_params)
                    self._refresh_fit_code_entries()
                    if self._fit_code_entries == entries:
                        self._fit_execution_capability = capability
                    self._sync_model_display()
                    self._sync_model_specific_controls()
                    self.param_model.set_params(
                        self._params, self._params_from_coord, emit_changed=False
                    )
        except _FitCodeEditRejected:
            return False
        self._finish_fit_setup_import(
            refresh_fit=self._current_document_trust() == previous_trust
        )
        self._show_repaired_parameter_bounds_warning(repaired_bounds)
        return True

    @contextlib.contextmanager
    def _tool_status_code_execution(
        self, status: StateModel, *, as_local_edit: bool = False
    ) -> Iterator[tuple[tuple[typing.Any, ...], object | None, bool]]:
        """Authorize status decoding as stored content or one explicit edit."""
        entries = tuple(type(self)._code_trust_entries_from_status(status))
        local_edit = as_local_edit or (
            entries != getattr(self, "_fit_code_entries", ())
            and not self._restoring_from_dataset
            and status is not self._pending_fit_status
        )
        if not local_edit:
            yield entries, self._issue_code_execution_capability(entries), False
            return

        edited_entries = self._new_fit_code_entries(self._fit_code_entries, entries)
        with self._local_code_edit(
            entries,
            edited_entries=edited_entries,
            focus_on_block=True,
        ) as capability:
            if not execution_capability_allows(capability, entries):
                _reject_fit_code_edit()
            yield entries, capability, True

    def _apply_fit1d_tool_status(
        self,
        status: StateModel,
        entries: tuple[typing.Any, ...],
        capability: object | None,
        *,
        local_edit: bool,
        restore_parameter_groups: Callable[[list[str]], None] | None = None,
    ) -> None:
        """Apply one status after its complete executable inventory is authorized."""
        if self._fit_running():
            self._cancel_fit_for_state_change()
        with self._history_suppressed():
            self._data_name = status.data_name
            if not local_edit:
                self._model_name = status.model_name
                self._figure_fit_restore_configuration = (
                    status.figure_fit_restore_configuration
                )
                self._figure_fit_restored_indices = set(
                    status.figure_fit_restored_indices
                )
            self.components_check.setChecked(status.show_components)
            self._set_refit_on_update(status.refit_on_source_update)
            self.timeout_spin.setValue(status.timeout)
            self.nfev_spin.setValue(status.max_nfev)
            self.method_combo.setCurrentText(status.method)
            with QtCore.QSignalBlocker(self.normalize_check):
                self.normalize_check.setChecked(status.normalize_mean)

            if not local_edit:
                self._slider_widths = dict(status.slider_widths)
            if status.domain is not None:
                with (
                    QtCore.QSignalBlocker(self.domain_min_spin),
                    QtCore.QSignalBlocker(self.domain_max_spin),
                ):
                    self.domain_min_spin.setValue(status.domain[0])
                    self.domain_max_spin.setValue(status.domain[1])
            self._domain_changed()

            if capability is None:
                self._pending_fit_status = status
                self._clear_model_curves()
                return
            self._pending_fit_status = None
            if not local_edit:
                self._fit_code_entries = entries
                self._fit_execution_capability = capability

            repaired_bounds = self._param_bounds_repair_names
            warn_repaired_bounds = repaired_bounds is None
            if repaired_bounds is None:
                repaired_bounds = []
            restored_params = (
                self._deserialize_params(status.params, repaired_bounds=repaired_bounds)
                if status.params
                else None
            )
            try:
                cls_info, model_state = status.model_state
                model = _load_lmfit_for_ftool_restore(
                    lambda: fit_serialization.loads_model(model_state),
                    params=restored_params,
                )
            except Exception:
                self._show_error("Model restore failed", "Failed to restore model.")
                if local_edit:
                    raise _FitCodeEditRejected from None
                model = self._model
                restored_model_state = self._serialized_model_state
                normalized_entries = entries
            else:
                model_class = _REGISTERED_MODEL_CLASSES.get(cls_info)
                if model_class is not None and (
                    type(model) is lmfit.Model or issubclass(model_class, type(model))
                ):
                    with contextlib.suppress(TypeError):
                        model.__class__ = model_class
                restored_model_state = self._serialize_model_state(
                    model, serialized=model_state
                )
                normalized_status = status.model_copy(
                    update={"model_state": restored_model_state}
                )
                normalized_entries = tuple(
                    type(self)._code_trust_entries_from_status(normalized_status)
                )

            def apply_restored_model() -> None:
                self._model_name = status.model_name
                self._figure_fit_restore_configuration = (
                    status.figure_fit_restore_configuration
                )
                self._figure_fit_restored_indices = set(
                    status.figure_fit_restored_indices
                )
                if restored_params is None or len(restored_params) == 0:
                    self._apply_model(
                        model,
                        model_state=restored_model_state,
                        model_load_path=status.model_load_path,
                        refresh_views=False,
                    )
                else:
                    # Saved params are authoritative during restore; generating model
                    # defaults here can evaluate incomplete deserialized model state.
                    self._model = model
                    self._sanitize_model_convolution_for_x()
                    self._model_load_path = status.model_load_path
                    self._params = restored_params
                    self._initial_params = self._params.copy()
                    self._sync_model_display()
                    self._sync_model_specific_controls()

                self._serialized_model_state = restored_model_state
                self.components_check.setChecked(status.show_components)
                self._set_refit_on_update(status.refit_on_source_update)
                self._scale_covar_default = status.scale_covar
                self._normalize_residuals_default = status.normalize_residuals
                self._uncertainty_name = status.uncertainty_name
                self._direct_weights_name = status.weights_name
                with QtCore.QSignalBlocker(self.scale_covar_check):
                    self.scale_covar_check.setChecked(status.scale_covar)
                with QtCore.QSignalBlocker(self.normalize_residuals_check):
                    self.normalize_residuals_check.setChecked(
                        status.normalize_residuals
                    )
                self._update_residual_axis_label()
                self.timeout_spin.setValue(status.timeout)
                self.nfev_spin.setValue(status.max_nfev)
                self.method_combo.setCurrentText(status.method)
                with QtCore.QSignalBlocker(self.normalize_check):
                    self.normalize_check.setChecked(status.normalize_mean)

                self._slider_widths = dict(status.slider_widths)

                self._params_from_coord = self._sanitize_params_from_coord(
                    status.params_from_coord
                )
                if restore_parameter_groups is not None:
                    restore_parameter_groups(repaired_bounds)
                self._refresh_fit_code_entries()
                if self._fit_code_entries == entries:
                    self._fit_execution_capability = capability
                self.param_model.set_params(
                    self._params, self._params_from_coord, emit_changed=False
                )
                self._update_fit_curve()
                self._fit_configuration_changed()
                self._refresh_slider_from_model()
                self._mark_fit_stale()

                if warn_repaired_bounds:
                    self._show_repaired_parameter_bounds_warning(repaired_bounds)

            if normalized_entries == entries:
                apply_restored_model()
            else:
                self._apply_local_code_inventory_change(
                    entries,
                    normalized_entries,
                    normalized_entries,
                    apply_restored_model,
                )

    def _saved_tool_status(self) -> StateModel:
        """Preserve blocked saved state until the document is approved."""
        return self._pending_fit_status or self.tool_status

    def _sanitize_params_from_coord(
        self, params_from_coord: Mapping[str, str]
    ) -> dict[str, str]:
        """Drop coord-backed parameter bindings incompatible with current data."""
        sanitized: dict[str, str] = {}
        for param_name, coord_name in params_from_coord.items():
            if param_name not in self._params or coord_name not in self._data.coords:
                continue
            if self._data.coords[coord_name].size != 1:
                continue
            sanitized[str(param_name)] = str(coord_name)
        return sanitized

    def _schedule_table_width_init(self) -> None:
        if self._table_widths_initialized:
            return
        erlab.interactive.utils.single_shot(self, 0, self._init_table_column_widths)

    def _init_table_column_widths(self) -> None:
        if self._table_widths_initialized:
            return
        self.param_view.resizeColumnsToContents()
        viewport = self.param_view.viewport()
        if viewport:  # pragma: no branch
            viewport_width = viewport.width()
            if viewport_width <= 0:
                self._schedule_table_width_init()
                return
        total = 0
        for col in range(self.param_model.columnCount()):
            total += self.param_view.columnWidth(col)
        stderr_col = 2
        stderr_min = max(self.param_view.sizeHintForColumn(stderr_col), 90)
        if self.param_view.columnWidth(stderr_col) < stderr_min:
            total += stderr_min - self.param_view.columnWidth(stderr_col)
            self.param_view.setColumnWidth(stderr_col, stderr_min)
        value_col = 1
        delta = viewport_width - total
        if delta != 0:
            min_width = self.param_view.sizeHintForColumn(value_col)

            target = max(self.param_view.columnWidth(value_col) + delta, min_width)

            style = self.param_view.style()
            if style:  # pragma: no branch
                target = target - style.pixelMetric(
                    QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent
                )
            self.param_view.setColumnWidth(value_col, target)
        self._table_widths_initialized = True

    def _domain_brushes(self, xvals: np.ndarray) -> list[QtGui.QBrush] | None:
        if xvals.size == 0:
            return None
        domain = self._fit_domain()
        if domain is None:
            mask = np.isfinite(xvals)
        else:
            lo, hi = sorted(domain)
            mask = np.isfinite(xvals) & (xvals >= lo) & (xvals <= hi)
        base = pg.mkBrush(30, 30, 30)
        tint_color = pg.mkColor(self.FIT_COLOR)
        tint_color.setAlpha(50)
        tint = pg.mkBrush(tint_color)
        return [tint if inside else base for inside in mask]

    def _update_domain_brushes(self) -> None:
        xvals = self._x_values()
        data_values = self._normalized_data_values()
        brushes = self._domain_brushes(xvals)
        if brushes is None:
            return
        self.data_curve.setData(xvals, data_values, symbolBrush=brushes)
        uncertainty_values = self._normalized_uncertainty_values()
        if uncertainty_values is None:
            self.data_errorbar.setData(x=None, y=None, top=None, bottom=None)
        else:
            self.data_errorbar.setData(
                x=xvals,
                y=data_values,
                top=uncertainty_values,
                bottom=uncertainty_values,
            )
        if self._last_residual is not None:
            self.residual_curve.setData(xvals, self._last_residual, symbolBrush=brushes)

    def _populate_data_curve(self) -> None:
        self._update_domain_brushes()

    def _x_values(self) -> np.ndarray:
        if self._coord_name in self._data.coords:
            coords = self._data.coords[self._coord_name]
            return np.asarray(coords.values)
        return np.arange(self._data.size, dtype=float)

    @QtCore.Slot()
    def _domain_changed(self) -> None:
        x0 = float(self.domain_min_spin.value())
        x1 = float(self.domain_max_spin.value())
        if x0 > x1:
            with (
                QtCore.QSignalBlocker(self.domain_min_spin),
                QtCore.QSignalBlocker(self.domain_max_spin),
            ):
                self.domain_min_spin.setValue(x1)
                self.domain_max_spin.setValue(x0)

        x_vals = self._x_values()
        x_min, x_max = float(np.nanmin(x_vals)), float(np.nanmax(x_vals))
        lo, hi = sorted((x0, x1))
        lo = float(np.clip(lo, x_min, x_max))
        hi = float(np.clip(hi, x_min, x_max))
        self.domain_min_line.setBounds((x_min, hi))
        self.domain_max_line.setBounds((lo, x_max))
        self.domain_min_line.setPos(lo)
        self.domain_max_line.setPos(hi)
        self._update_domain_brushes()
        self._fit_configuration_changed()
        self._mark_fit_stale()

    @QtCore.Slot(object)
    def _domain_min_line_dragged(self, line: _SnapCursorLine) -> None:
        x_vals = self._x_values()
        pos = line.temp_value
        idx = np.abs(x_vals - pos).argmin()
        snapped_pos = x_vals[idx]
        self.domain_min_spin.setValue(
            round(snapped_pos, self.domain_min_spin.decimals())
        )

    @QtCore.Slot(object)
    def _domain_max_line_dragged(self, line: _SnapCursorLine) -> None:
        x_vals = self._x_values()
        pos = line.temp_value
        idx = np.abs(x_vals - pos).argmin()
        snapped_pos = x_vals[idx]
        self.domain_max_spin.setValue(
            round(snapped_pos, self.domain_max_spin.decimals())
        )

    def _fit_domain(self) -> tuple[float, float] | None:
        x0 = float(self.domain_min_line.value())
        x1 = float(self.domain_max_line.value())
        x_vals = self._x_values()
        x_min, x_max = float(np.nanmin(x_vals)), float(np.nanmax(x_vals))
        x0, x1 = sorted((float(x0), float(x1)))
        if np.isclose(x0, x_min) and np.isclose(x1, x_max):
            return None
        if x_vals[-1] < x_vals[0]:
            x0, x1 = x1, x0
        x_decimals = erlab.utils.array.effective_decimals(x_vals)
        return round(x0, x_decimals), round(x1, x_decimals)

    def _fit_data_raw(self) -> xr.DataArray:
        domain = self._fit_domain()
        if domain is None:
            return self._data
        try:
            return self._data.sel({self._coord_name: slice(*domain)})
        except Exception:
            if self._coord_name in self._data.coords:
                coord = np.asarray(self._data.coords[self._coord_name].values)
                lo, hi = domain
                mask = np.isfinite(coord) & (coord >= lo) & (coord <= hi)
                if mask.any():
                    return self._data.isel({self._coord_name: np.where(mask)[0]})
            return self._data

    def _fit_normalization_factor(self) -> float | None:
        if not self.normalize_check.isChecked():
            return None
        mean_value = float(np.nanmean(self._fit_data_raw().values))
        if not np.isfinite(mean_value) or np.isclose(mean_value, 0.0):
            return None
        return mean_value

    def _fit_data(self) -> xr.DataArray:
        data = self._fit_data_raw()
        norm = self._fit_normalization_factor()
        if norm is None:
            return data
        return data / norm

    def _fit_uncertainty(self) -> xr.DataArray | None:
        if self._uncertainty is None:
            return None
        uncertainty = _broadcast_uncertainty(self._data, self._uncertainty)
        fit_data = self._fit_data_raw()
        if self._fit_domain() is not None:
            uncertainty = uncertainty.sel(
                {self._coord_name: fit_data[self._coord_name]}
            )
        _validate_uncertainty_values(fit_data, uncertainty)
        norm = self._fit_normalization_factor()
        if norm is not None:
            uncertainty = uncertainty / abs(norm)
        return uncertainty

    def _fit_weights(self) -> xr.DataArray | None:
        if self._direct_weights is not None:
            weights = self._direct_weights
            fit_data = self._fit_data_raw()
            if self._fit_domain() is not None and self._coord_name in weights.dims:
                weights = weights.sel({self._coord_name: fit_data[self._coord_name]})
            _validate_weights_values(fit_data, _broadcast_weights(fit_data, weights))
            norm = self._fit_normalization_factor()
            if norm is not None:
                weights = weights * abs(norm)
            return weights
        uncertainty = self._fit_uncertainty()
        return None if uncertainty is None else 1.0 / uncertainty

    def _normalized_data_values(self) -> np.ndarray:
        values = self._data.values
        norm = self._fit_normalization_factor()
        if norm is None:
            return values
        return values / norm

    def _normalized_uncertainty_values(self) -> np.ndarray | None:
        if self._uncertainty is None:
            return None
        if self._direct_weights is not None:
            weights = typing.cast(
                "np.ndarray", self._normalized_direct_weights_values()
            )
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                values = 1.0 / weights
            return np.where(np.isfinite(values), values, np.nan)
        uncertainty = _broadcast_uncertainty(self._data, self._uncertainty)
        values = np.asarray(
            _validate_uncertainty_values(self._data, uncertainty), dtype=float
        )
        norm = self._fit_normalization_factor()
        if norm is None:
            return values
        return values / abs(norm)

    def _normalized_direct_weights_values(self) -> np.ndarray | None:
        if self._direct_weights is None:
            return None
        weights = _broadcast_weights(self._data, self._direct_weights)
        values = np.asarray(_validate_weights_values(self._data, weights), dtype=float)
        norm = self._fit_normalization_factor()
        if norm is None:
            return values
        return values * abs(norm)

    def _evaluate_model(self, function: Callable[..., typing.Any], *args, **kwargs):
        if self._fit_code_entries:
            from erlab.extensions._routine import run_stored_python

            return run_stored_python(
                ExecutionSettings.capture(),
                functools.partial(function, **kwargs),
                *args,
            )
        return function(*args, **kwargs)

    def _guess_params(self) -> None:
        if not self._current_fit_execution_allowed(focus_on_block=True):
            return
        if not hasattr(self._model, "guess"):
            self._show_warning("Guess not supported", "Model does not support guess().")
            return
        try:
            fit_data = self._fit_data()
            if self._coord_name in fit_data.coords:
                x_vals = fit_data.coords[self._coord_name]
            else:
                x_vals = np.arange(fit_data.size, dtype=float)
            params = self._evaluate_model(
                self._model.guess, fit_data, **{self._independent_var(): x_vals}
            )
        except Exception:  # pragma: no cover - GUI feedback
            self._show_error("Guess failed", "Failed to estimate initial parameters.")
            return
        self._replace_current_params(typing.cast("lmfit.Parameters", params))
        self._params_from_coord = {}
        self.param_model.set_params(self._params, self._params_from_coord)
        self._mark_fit_stale()

    def _reset_params(self) -> None:
        match QtWidgets.QMessageBox.question(
            self,
            "Reset",
            "All parameters will be reset to their default values. Continue?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        ):
            case QtWidgets.QMessageBox.StandardButton.No:
                return
            case _:
                pass
        self._params_from_coord = {}
        self._replace_current_params(self._initial_params.copy())
        self.param_model.set_params(self._params, self._params_from_coord)
        self._set_fit_stats(None)
        self._mark_fit_stale()

    def _independent_var(self) -> str:
        if self._model.independent_vars:
            return str(self._model.independent_vars[0])
        return str(self._coord_name)

    def _model_eval_values(self, xvals: np.ndarray) -> np.ndarray:
        indep_var_kwargs = {self._independent_var(): xvals}
        if "y" in self._model.independent_vars:
            indep_var_kwargs["y"] = self._normalized_data_values()
        values = np.asarray(
            self._evaluate_model(
                self._model.eval, params=self._params, **indep_var_kwargs
            ),
            dtype=float,
        )
        if values.shape != xvals.shape:
            raise ValueError(
                "Model evaluation returned "
                f"{values.size} values for {xvals.size} x values"
            )
        return values

    def _update_fit_curve(self) -> None:
        if not self._current_fit_execution_allowed():
            self._clear_model_curves()
            return
        xvals = self._x_values()
        if self._has_non_finite_params():
            self._clear_model_curves()
            self._update_peak_lines(xvals)
            return

        x_min = float(np.nanmin(xvals)) if xvals.size else 0.0
        x_max = float(np.nanmax(xvals)) if xvals.size else 0.0
        fine_count = max(int(xvals.size) * self.PLOT_RESAMPLE, 2)
        x_fine = np.linspace(x_min, x_max, fine_count, dtype=float)
        if "y" in self._model.independent_vars:
            x_fine = xvals
        try:
            y_fine = self._model_eval_values(x_fine)
        except Exception:  # pragma: no cover - GUI feedback
            self._show_error("Evaluation failed", "Failed to evaluate model.")
            return
        self.fit_curve.setData(x_fine, y_fine)
        try:
            residuals = self._residuals_from_result(xvals)
        except Exception:
            logger.warning("Failed to evaluate fit residuals", exc_info=True)
            self.residual_curve.setData([], [])
            self._last_residual = None
        else:
            brushes = self._domain_brushes(xvals)
            if brushes is None:
                self.residual_curve.setData(xvals, residuals)
            else:
                self.residual_curve.setData(xvals, residuals, symbolBrush=brushes)
            self._last_residual = residuals
        self._last_fit_y = y_fine
        self._update_component_curves(x_fine)
        self._update_peak_lines(xvals)

    @staticmethod
    def _serialize_params(
        params: lmfit.Parameters,
    ) -> list[tuple[typing.Any, ...]]:
        # lmfit's Parameter.__getstate__ reads ``value``. For an expression
        # parameter, that read evaluates the expression. Copy the same stable state
        # fields directly so review, history, and save code never execute it.
        return [
            (
                param.name,
                param._val,
                param._vary,
                param._expr,
                param.min,
                param.max,
                param.brute_step,
                param.stderr,
                param.correl,
                param.init_value,
                param.user_data,
            )
            for param in params.values()
        ]

    @staticmethod
    def _repair_equal_bound_param_state(
        pstate: tuple[typing.Any, ...],
        repaired_bounds: list[str] | None,
    ) -> tuple[typing.Any, ...] | None:
        if len(pstate) < 6:
            return None
        try:
            lower = float(pstate[4])
            upper = float(pstate[5])
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(lower) and lower == upper):
            return None

        repaired = list(pstate)
        lower_bound = float(np.nextafter(lower, -np.inf))
        upper_bound = float(np.nextafter(lower, np.inf))
        if np.isclose(lower_bound, upper_bound, atol=1e-13, rtol=1e-13):
            padding = max(abs(lower), 1.0) * 1e-12
            lower_bound = lower - padding
            upper_bound = lower + padding
        repaired[1] = lower
        repaired[2] = False
        repaired[4] = lower_bound
        repaired[5] = upper_bound
        if repaired_bounds is not None:
            repaired_bounds.append(str(pstate[0]))
        return tuple(repaired)

    @staticmethod
    def _deserialize_params(
        state: list[tuple[typing.Any, ...]] | None,
        *,
        repaired_bounds: list[str] | None = None,
    ) -> lmfit.Parameters | None:
        if state is None:
            return None
        params = lmfit.Parameters()

        param_list = []
        for pstate in state:
            param = lmfit.Parameter(name="")
            try:
                param.__setstate__(pstate)
            except ValueError as exc:
                if "min == max" not in str(exc):
                    raise
                repaired_state = Fit1DTool._repair_equal_bound_param_state(
                    pstate, repaired_bounds
                )
                if repaired_state is None:
                    raise
                param.__setstate__(repaired_state)
            param_list.append(param)
        params.add_many(*param_list)
        return params

    @staticmethod
    def _param_basename(param_name: str, model: lmfit.Model) -> str:
        """Get the basename of a parameter, stripping prefix if present."""
        prefix = getattr(model, "_prefix", "")
        if prefix and param_name.startswith(prefix):
            return param_name[len(prefix) :]
        return param_name

    @staticmethod
    def _param_expr_is_from_hint(param_name: str, model: lmfit.Model) -> bool:
        """Check if the parameter has an expression defined in the model's hints."""
        hints = getattr(model, "param_hints", {})
        if not hints:
            return False
        basename = Fit1DTool._param_basename(param_name, model)
        for key in (param_name, basename):
            hint = hints.get(key)
            if isinstance(hint, dict) and hint.get("expr"):
                return True
        return False

    @staticmethod
    def _param_is_model_func_arg(param_name: str, model: lmfit.Model) -> bool:
        """Check if the parameter is a function argument of the model."""
        func_args = getattr(model, "_func_allargs", None)
        if not func_args:
            return False
        basename = Fit1DTool._param_basename(param_name, model)
        return basename in func_args and basename not in getattr(
            model, "independent_vars", []
        )

    @staticmethod
    def _is_valid_param(param: lmfit.Parameter, model: lmfit.Model) -> bool:
        """Check if a parameter is valid (editable/transferable) for the given model.

        A parameter is valid if:
        - It is part of the model's parameters
        - It is NOT a derived parameter with a model-defined expression constraint
          (i.e., has an expression from param_hints and is not a function argument)
        """
        param_name = str(param.name)
        if param_name not in model.param_names:
            return False
        # A parameter is invalid if it has an expression from hints AND is not a
        # function argument (meaning it's a derived/constrained parameter)
        return not (
            Fit1DTool._param_expr_is_from_hint(param_name, model)
            and not Fit1DTool._param_is_model_func_arg(param_name, model)
        )

    @staticmethod
    def _can_evaluate_expr(expr: str, params: lmfit.Parameters) -> bool:
        """Check if an expression can be evaluated with the given parameters."""
        if not expr:
            return False
        try:
            # Create a temporary parameter to test expression evaluation
            test_params = params.copy()
            test_param = lmfit.Parameter(name="__test__", expr=expr)
            test_params.add(test_param)
            # Force evaluation by accessing the value
            _ = test_params["__test__"].value
        except Exception:
            return False
        else:
            return True

    @staticmethod
    def _merge_params(
        old_params: lmfit.Parameters,
        new_params: lmfit.Parameters,
        old_model: lmfit.Model,
        new_model: lmfit.Model,
    ) -> None:
        """Merge old parameters into new parameters based on validity.

        Parameters are considered "valid" if they are not fixed by the model
        (i.e., not derived parameters with model-defined expression constraints).

        For parameters valid in both old and new models:
        - Copy value, min, max, vary from old to new
        - Copy expression only if it can be evaluated in the new params context

        Parameters valid only in new model keep their defaults.
        Parameters valid only in old model are ignored.
        """
        for name in new_params:
            if name not in old_params:
                continue

            old_param: lmfit.Parameter = old_params[name]
            new_param: lmfit.Parameter = new_params[name]

            # Check validity for both old and new models
            old_valid = Fit1DTool._is_valid_param(old_param, old_model)
            new_valid = Fit1DTool._is_valid_param(new_param, new_model)

            # Only merge if valid in both models
            if not (old_valid and new_valid):
                continue

            # Skip if the new parameter has a model-defined expression
            if new_param.expr:
                continue

            # Handle expression transfer
            if old_param.expr:
                # Only copy expression if it can be evaluated in new context
                if Fit1DTool._can_evaluate_expr(old_param.expr, new_params):
                    new_param.set(expr=old_param.expr)
                # If expression can't be evaluated, copy the value instead
                else:
                    new_param.set(
                        value=old_param.value,
                        min=old_param.min,
                        max=old_param.max,
                        vary=old_param.vary,
                    )
            else:
                # No expression, copy value and bounds
                new_param.set(
                    value=old_param.value,
                    min=old_param.min,
                    max=old_param.max,
                    vary=old_param.vary,
                )

    def _auto_segmented(self, convolve: bool) -> bool:
        if not convolve:
            return False
        xvals = self._x_values()
        if xvals.size < 3:
            return False
        diffs = np.diff(xvals)
        return not np.allclose(
            diffs, diffs[0]
        ) and self._x_values_support_segmented_convolution(xvals)

    @staticmethod
    def _x_values_support_segmented_convolution(xvals: np.ndarray) -> bool:
        if xvals.size < 3 or not np.all(np.isfinite(xvals)):
            return False
        from erlab.utils._array_jit import _split_uniform_segments

        try:
            segments = _split_uniform_segments(
                np.ascontiguousarray(xvals, dtype=np.float64)
            )
        except Exception:
            return False
        return sum(segment.size for segment in segments) == xvals.size

    def _sanitize_model_convolution_for_x(
        self, model: lmfit.Model | None = None
    ) -> None:
        func = getattr(self._model if model is None else model, "func", None)
        if (
            isinstance(func, erlab.analysis.fit.functions.dynamic.MultiPeakFunction)
            and func.convolve
            and func.segmented
            and not self._x_values_support_segmented_convolution(self._x_values())
        ):
            func.segmented = False

    def _update_component_curves(self, xvals: np.ndarray) -> None:
        if (
            xvals.size == 0
            or not self.components_check.isChecked()
            or not hasattr(self._model, "eval_components")
        ):
            for curve in self.component_curves.values():
                curve.hide()
            self._remove_component_legend(self.component_curves.keys())
            return
        try:
            comps = self._evaluate_model(
                self._model.eval_components,
                params=self._params,
                **{self._independent_var(): xvals},
            )
        except Exception:  # pragma: no cover - GUI feedback
            return
        pens = [
            pg.intColor(i, hues=max(len(comps), 1), sat=128) for i in range(len(comps))
        ]
        for idx, (name, values) in enumerate(comps.items()):
            if name not in self.component_curves:
                curve = self.main_plot.plot(pen=pg.mkPen(pens[idx], width=1), name=name)
                self.component_curves[name] = curve
            curve = self.component_curves[name]
            curve.setData(xvals, values)
            curve.show()
            if not self._legend_has_name(name):
                self.legend.addItem(curve, name)
        for name, curve in list(self.component_curves.items()):
            if name not in comps:
                curve.hide()
        self._remove_component_legend(
            name for name in self.component_curves if name not in comps
        )

    def _clear_peak_lines(self) -> None:
        if not hasattr(self, "main_plot"):
            self._peak_lines.clear()
            return
        for line in self._peak_lines:
            self.main_plot.removeItem(line)
        self._peak_lines.clear()

    def _update_peak_lines(self, xvals: np.ndarray) -> None:
        if (
            not isinstance(self._model, erlab.analysis.fit.models.MultiPeakModel)
            or not self.components_check.isChecked()
        ):
            self._clear_peak_lines()
            return
        if not hasattr(self, "main_plot"):
            return

        if xvals.size == 0:
            xvals = self._x_values()
        x_min = float(np.nanmin(xvals)) if xvals.size else 0.0
        x_max = float(np.nanmax(xvals)) if xvals.size else 0.0
        npeaks = self._model.func.npeaks

        while len(self._peak_lines) > npeaks:
            line = self._peak_lines.pop()
            self.main_plot.removeItem(line)

        for i in range(npeaks):
            key = getattr(self._model, "_prefix", "")
            if len(key) < 1:
                key = getattr(self._model, "_name", "")
            comp_name = f"{key}_p{i}"
            curve = self.component_curves.get(comp_name)
            comp_pen = curve.opts.get("pen") if curve is not None else None
            comp_color = (
                comp_pen.color()
                if isinstance(comp_pen, QtGui.QPen)
                else pg.intColor(i, hues=max(len(self.component_curves), 1), sat=128)
            )
            if i >= len(self._peak_lines):
                line = _PeakPositionLine(self, i, angle=90, movable=True)
                self.main_plot.addItem(line)
                self._peak_lines.append(line)
            line = self._peak_lines[i]
            line.setPen(pg.mkPen(comp_color, width=1))
            line.setHoverPen(pg.mkPen(comp_color, width=2))
            line.setBounds((x_min, x_max))
            line.refresh_pos()

    def _residuals_from_result(self, xvals: np.ndarray) -> np.ndarray:
        data_values = self._normalized_data_values()
        if (
            self._fit_is_current
            and self._last_result_ds is not None
            and self._params is not None
            and self._params_match_result(self._last_result_ds, self._params)
        ):
            best_fit = getattr(
                self._last_result_ds.modelfit_results.compute().item(), "best_fit", None
            )
            if best_fit is not None and np.shape(best_fit) == data_values.shape:
                residuals = data_values - best_fit
            else:
                residuals = data_values - self._model_eval_values(xvals)
        else:
            residuals = data_values - self._model_eval_values(xvals)
        if self.normalize_residuals_check.isChecked():
            direct_weights = self._normalized_direct_weights_values()
            if direct_weights is not None:
                residuals = residuals * direct_weights
            else:
                uncertainty = self._normalized_uncertainty_values()
                if uncertainty is not None:
                    residuals = residuals / uncertainty
        return residuals

    @staticmethod
    def _params_match_result(ds: xr.Dataset, params: lmfit.Parameters) -> bool:
        result: lmfit.model.ModelResult = ds.modelfit_results.compute().item()
        for name, param in params.items():
            if name not in result.params:
                return False
            if not np.isclose(param.value, result.params[name].value, rtol=0, atol=0):
                return False
        return True

    def _legend_has_name(self, name: str) -> bool:
        return any(item[1].text == name for item in self.legend.items)

    def _remove_component_legend(self, names: Iterable[str]) -> None:
        for name in names:
            if self._legend_has_name(name):
                self.legend.removeItem(name)

    def _fit_step_paint_widgets(self) -> tuple[QtWidgets.QWidget, ...]:
        widgets: list[QtWidgets.QWidget] = []
        for candidate in (
            self.plot_widget.viewport(),
            self.param_view.viewport(),
            self.elapsed_value,
            self.nfev_out_value,
            self.redchi_value,
            self.rsq_value,
            self.aic_value,
            self.bic_value,
            self.fit_multi_button,
        ):
            widget: object = candidate
            if (
                isinstance(widget, QtWidgets.QWidget)
                and erlab.interactive.utils.qt_is_valid(widget)
                and not any(widget is existing for existing in widgets)
            ):
                widgets.append(widget)
        return tuple(widgets)

    def _request_fit_step_paint(self) -> None:
        for widget in self._fit_step_paint_widgets():
            if widget.isVisible():
                widget.repaint()

    def _fit_multi_sequence_active(self) -> bool:
        return self._fit_multi_total is not None

    def _fit_multi_live_refresh_due(self) -> bool:
        now = time.monotonic()
        if (
            self._fit_multi_last_live_refresh <= 0.0
            or now - self._fit_multi_last_live_refresh
            >= _FIT_MULTI_LIVE_REFRESH_INTERVAL_S
        ):
            self._fit_multi_last_live_refresh = now
            return True
        return False

    def _begin_fit_multi_history(self) -> None:
        if self._fit_multi_sequence_write_history is not None:
            return
        self._fit_multi_sequence_write_history = self._write_history
        self._write_history = False

    def _finish_fit_multi_history(self) -> None:
        write_history = self._fit_multi_sequence_write_history
        self._fit_multi_sequence_write_history = None
        if write_history is None:
            return
        self._write_history = write_history
        if write_history:
            self._replace_last_state()

    def _store_multi_fit_result(
        self, result_ds: xr.Dataset, t0: float
    ) -> lmfit.Parameters:
        self._invalidate_fit_result_payload()
        self._last_result_ds = result_ds.copy()
        selection = self.figure_fit_selection()
        self._figure_fit_restored_indices.discard(
            0 if selection is None else selection["index"]
        )
        result = self._last_result_ds.modelfit_results.compute().item()
        self._replace_current_params(result.params.copy())
        self._capture_figure_fit_metadata(self._last_result_ds)
        self._fit_is_current = True
        self._fit_multi_last_elapsed = time.perf_counter() - t0
        self._fit_multi_live_refresh_pending = True
        self._fit_multi_refresh_pending = True
        self.sigFitFinished.emit(self._params.copy())
        return self._params

    def _sync_multi_fit_view(self, *, full: bool = False) -> None:
        if self._last_result_ds is None:
            return
        if full:
            if not self._fit_multi_refresh_pending:
                return
            self._fit_multi_refresh_pending = False
            self._fit_multi_live_refresh_pending = False
        elif not self._fit_multi_live_refresh_pending:
            return
        else:
            self._fit_multi_live_refresh_pending = False

        result = self._last_result_ds.modelfit_results.compute().item()
        self.param_model.set_params(
            self._params, self._params_from_coord, emit_changed=False
        )
        self._update_fit_curve()
        self._refresh_slider_from_model()
        self._set_fit_stats(
            result,
            elapsed=self._fit_multi_last_elapsed,
            emit_info=full,
        )
        self._sync_fit_result_state(notify=full)
        self._mark_fit_fresh(emit_info=full)
        if self._source_refresh_deferred:
            self.finalize_source_refresh()

        viewport = self.param_view.viewport()
        if viewport:  # pragma: no branch
            viewport.update()

    def _defer_next_fit_step(self, callback: Callable[[], None]) -> None:
        if self._fit_multi_sequence_active():
            if self._fit_multi_live_refresh_due():
                self._sync_multi_fit_view()
                self._request_fit_step_paint()
        else:
            self._request_fit_step_paint()
        erlab.interactive.utils.single_shot(self, 0, callback)

    def _sync_fit_result_state(self, *, notify: bool = True) -> None:
        pass

    def _set_fit_ds(self, result_ds: xr.Dataset, t0: float) -> lmfit.Parameters:
        with self._standalone_calculation():
            self._invalidate_fit_result_payload()
            self._last_result_ds = result_ds.copy()
            selection = self.figure_fit_selection()
            self._figure_fit_restored_indices.discard(
                0 if selection is None else selection["index"]
            )
            result = self._last_result_ds.modelfit_results.compute().item()
            self._replace_current_params(result.params.copy())
            self._capture_figure_fit_metadata(self._last_result_ds)
            self.param_model.set_params(
                self._params, self._params_from_coord, emit_changed=False
            )
            self._update_fit_curve()
            self._refresh_slider_from_model()
            elapsed = time.perf_counter() - t0
            self._set_fit_stats(result, elapsed=elapsed, emit_info=False)
            self._sync_fit_result_state(notify=False)
            if self._serialized_fit_result_blob is None:
                self._cache_fit_result_payload()
            self._mark_fit_fresh(emit_info=False)
        self.sigFitFinished.emit(self._params.copy())

        viewport = self.param_view.viewport()
        if viewport:  # pragma: no branch
            viewport.update()
        return self._params

    @staticmethod
    def _extract_fit_data(fit_ds: xr.Dataset) -> xr.DataArray:
        if "modelfit_data" not in fit_ds.data_vars:
            raise ValueError(
                "Fit dataset is missing the 'modelfit_data' variable containing the "
                "data used for fitting."
            )
        return fit_ds["modelfit_data"]

    @staticmethod
    def _extract_fit_result(fit_ds: xr.Dataset) -> lmfit.model.ModelResult:
        if "modelfit_results" not in fit_ds.data_vars:
            raise ValueError(
                "Fit dataset is missing the 'modelfit_results' variable containing "
                "the serialized fit results."
            )
        results = fit_ds["modelfit_results"]
        if results.size != 1:
            raise ValueError(
                "Fit dataset contains multiple results. Use the 2D fit tool to open "
                "multi-slice fits."
            )
        result = results.compute().item()
        if not isinstance(result, lmfit.model.ModelResult):
            raise TypeError(
                "Fit dataset does not contain deserialized lmfit ModelResult objects. "
                "Load it with xarray_lmfit.load_fit before opening."
            )
        return result

    def _parse_fit_dataset_for_restore(
        self, fit_ds: xr.Dataset, *, model: lmfit.Model | None = None
    ) -> _FitRestoreState:
        fit_data = self._extract_fit_data(fit_ds)
        result = self._extract_fit_result(fit_ds)
        if model is None:
            model = getattr(result, "model", None)
            if model is None:
                raise ValueError(
                    "Fit dataset does not include a serialized model. Provide a "
                    "compatible lmfit model when opening."
                )
            inferred = self._infer_model_choice(model)
            if inferred is not None:
                model.__class__ = self.MODEL_CHOICES[inferred]
        params = result.params.copy()
        return _FitRestoreState(
            data=fit_data,
            model=model,
            params=params,
            result=result,
        )

    @_rebuild_ui(mark_fresh=True, restore_fit_result=True)
    def _restore_from_fit_dataset(
        self, fit_ds: xr.Dataset, *, model: lmfit.Model | None = None
    ) -> None:
        fit_ds = self._unpack_figure_fit_metadata(fit_ds)
        restore = self._parse_fit_dataset_for_restore(fit_ds, model=model)
        if restore.data.ndim != 1:
            raise ValueError(
                "Fit dataset contains 2D data. Use the 2D fit tool to open this file."
            )
        self._reset_fit_state(
            restore.data,
            restore.model,
            restore.params,
            uncertainty=self._uncertainty,
            data_name=self._data_name,
            model_name=self._model_name,
        )
        self._last_result_ds = fit_ds.copy()
        self._figure_fit_restore_configuration = self._figure_fit_configuration()
        self._figure_fit_restored_indices = {0}
        self._cache_fit_result_payload()
        self._set_fit_stats(restore.result)

    _fit_result_code_trust_entry = staticmethod(recorded_fit.fit_code_entry)

    def _code_trust_payload_entries(self):
        blob = self._fit_result_blob_for_persistence()
        if blob is None:
            return ()
        entry = self._fit_result_code_trust_entry(blob)
        return () if entry is None else (entry,)

    @classmethod
    def _code_trust_payload_entries_from_saved_dataset(cls, ds: xr.Dataset):
        if cls._PERSISTED_FIT_RESULT_VAR not in ds:
            return ()
        blob = np.asarray(ds[cls._PERSISTED_FIT_RESULT_VAR].values, dtype=np.uint8)
        entry = cls._fit_result_code_trust_entry(blob)
        return () if entry is None else (entry,)

    def _fit_result_dataset_for_persistence(self) -> xr.Dataset | None:
        """Return the current fit-result dataset before opaque serialization."""
        return self._last_result_ds

    def _cache_fit_result_payload(self) -> None:
        """Cache the current result payload for save and deferred restore."""
        self._serialized_fit_result_blob = None
        self._pending_persisted_fit_is_current = None
        result = self._fit_result_dataset_for_persistence()
        self._serialized_fit_result_blob = (
            None if result is None else fit_serialization.serialize_dataset(result)
        )

    def _invalidate_fit_result_payload(self) -> None:
        """Discard all saved and deferred state for replaced fit results."""
        self._serialized_fit_result_blob = None
        self._pending_persisted_fit_is_current = None
        self._discard_restore_work(key=self._PERSISTED_FIT_RESULT_VAR)

    def _fit_result_blob_for_persistence(self) -> np.ndarray | None:
        report = self._recorded_report()
        return None if report is None else report[self._PERSISTED_FIT_RESULT_VAR].values

    def _initial_calculation(self):
        if self._fit_running() or self._fit_running_multi:
            raise ValueError("Cannot register the tool while a fit is running")
        from erlab._provenance._graph import ImportedResult

        self._flush_restore_work()
        if (completed := self._completed_fits()) is not None:
            return completed
        if self._last_result_ds is None:
            return ()
        return ImportedResult(
            self._last_result_ds.modelfit_best_fit, self._calculation_report()
        )

    def _calculation_report(self) -> xr.Dataset | None:
        if self._serialized_fit_result_blob is None:
            self._cache_fit_result_payload()
        blob = self._serialized_fit_result_blob
        if blob is None:
            return None
        if self._calculation_node is None:
            blob = blob.copy()
        return xr.Dataset(
            {self._PERSISTED_FIT_RESULT_VAR: (self._PERSISTED_FIT_RESULT_DIM, blob)}
        )

    def _append_persistence_payload(self, ds: xr.Dataset) -> xr.Dataset:
        ds = super()._append_persistence_payload(ds)
        if self._PERSISTED_FIT_RESULT_VAR not in ds:
            return ds
        pending = self._pending_input_transaction
        if pending is not None and pending.previous is not None:
            current = pending.previous.current
        elif self._pending_persisted_fit_is_current is not None:
            current = self._pending_persisted_fit_is_current
        else:
            current = self._fit_is_current
        ds.attrs[self._PERSISTED_FIT_CURRENT_ATTR] = bool(current)
        return ds

    def _calculation_inputs(self) -> Mapping[str, xr.DataArray]:
        # Weights supplied to ftool need a fixed operand even when only the
        # measured spectrum has a window in the Manager.
        if (weights := self._direct_weights_for_persistence()) is not None:
            return {"data": self.tool_data, "weights": weights}
        if (uncertainty := self.uncertainty) is not None:
            return {"data": self.tool_data, "uncertainty": uncertainty}
        return {"data": self.tool_data}

    def _persistence_data_items(self) -> Mapping[str, xr.DataArray]:
        items = dict(super()._persistence_data_items())
        direct_weights = self._direct_weights_for_persistence()
        if direct_weights is not None:
            key = self._persistence_input_item_keys().get(
                "weights", _PERSISTED_WEIGHTS_VAR
            )
            items[key] = direct_weights
        elif (uncertainty := self.uncertainty) is not None:
            key = self._persistence_input_item_keys().get(
                "uncertainty", _PERSISTED_UNCERTAINTY_VAR
            )
            items[key] = uncertainty
        return items

    def _restore_persistence_data_items(
        self, data_items: Mapping[str, xr.DataArray], ds: xr.Dataset
    ) -> None:
        del ds
        weights = data_items.get("weights", data_items.get(_PERSISTED_WEIGHTS_VAR))
        if weights is not None:
            self._set_direct_weights(weights)
        else:
            self._set_uncertainty(
                data_items.get(
                    "uncertainty", data_items.get(_PERSISTED_UNCERTAINTY_VAR)
                )
            )
            self._refresh_weighting_ui()

    def _apply_restored_fit_result(
        self, result_ds: xr.Dataset, *, fit_is_current: bool
    ) -> None:
        """Attach one authorized decoded result payload."""
        self._last_result_ds = result_ds
        result = result_ds.modelfit_results.compute().item()
        self._set_fit_stats(result)
        self._update_fit_curve()
        if fit_is_current:
            self._mark_fit_fresh()
        else:
            self._mark_fit_stale()

    def _restore_pending_fit_result(self) -> None:
        """Materialize the one owned result blob when it is still pending."""
        blob = self._serialized_fit_result_blob
        fit_is_current = self._pending_persisted_fit_is_current
        if blob is None or fit_is_current is None:
            return
        self._restore_persisted_fit_result_blob(blob, fit_is_current=fit_is_current)

    @staticmethod
    def _read_fit_blob(blob, *, isolated):
        from erlab.extensions._routine import run_stored_python

        # lmfit evaluates the model again while decoding a saved result.
        return _load_lmfit_for_ftool_restore(
            lambda: (
                run_stored_python(
                    ExecutionSettings.capture(),
                    fit_serialization.deserialize_dataset,
                    blob,
                )
                if isolated
                else fit_serialization.deserialize_dataset(blob)
            )
        )

    def _restore_persisted_fit_result_blob(
        self, blob: np.ndarray, *, fit_is_current: bool
    ) -> None:
        self._serialized_fit_result_blob = np.array(blob, copy=True)
        self._pending_persisted_fit_is_current = fit_is_current
        entry = self._fit_result_code_trust_entry(blob)
        if entry is not None and not self._authorize_code_execution((entry,)):
            return
        result_ds = self._read_fit_blob(blob, isolated=entry is not None)
        normalized_blob = fit_serialization.normalize_dataset(blob)
        normalized_entry = self._fit_result_code_trust_entry(normalized_blob)

        def apply_restored_result() -> None:
            attached = self._calculation_node
            if attached is not None and not np.array_equal(normalized_blob, blob):
                attached.graph.reencode_tool_report(
                    attached.uid,
                    self._PERSISTED_FIT_RESULT_VAR,
                    blob.tobytes(),
                    xr.DataArray(normalized_blob, dims=self._PERSISTED_FIT_RESULT_DIM),
                )
            self._serialized_fit_result_blob = normalized_blob
            self._pending_persisted_fit_is_current = None
            self._apply_restored_fit_result(result_ds, fit_is_current=fit_is_current)

        if normalized_entry == entry:
            apply_restored_result()
        else:
            normalized_entries = () if normalized_entry is None else (normalized_entry,)
            self._apply_local_code_inventory_change(
                () if entry is None else (entry,),
                normalized_entries,
                normalized_entries,
                apply_restored_result,
            )

    def _restore_persistence_payload(self, ds: xr.Dataset) -> None:
        if self._PERSISTED_FIT_RESULT_VAR not in ds:
            return
        blob = np.array(
            ds[self._PERSISTED_FIT_RESULT_VAR].values,
            copy=True,
        )
        fit_is_current = bool(ds.attrs.get(self._PERSISTED_FIT_CURRENT_ATTR, False))
        self._serialized_fit_result_blob = blob
        self._pending_persisted_fit_is_current = fit_is_current
        self._run_or_defer_restore_work(
            self._restore_pending_fit_result,
            key=self._PERSISTED_FIT_RESULT_VAR,
            run_on_show=True,
        )

    def _flush_restore_work_for_save(self) -> None:
        if self._pending_persisted_fit_is_current is None:
            super()._flush_restore_work_for_save()
            return
        self._flush_restore_work(skip=(self._PERSISTED_FIT_RESULT_VAR,))

    def _fit_running(self) -> bool:
        if self._input_owner is not None:
            return self._source_refresh_deferred
        # The thread is registered before it starts and released after delivery.
        return self._fit_thread is not None

    def _fit_job(self) -> _FitJob:
        """Return the immutable identity for a new worker."""
        self._require_standalone()
        return _FitJob(
            self._fit_config_revision,
            None,
            standalone_inputs=self.active_script_inputs,
        )

    def _fit_job_is_current(self, job: _FitJob) -> bool:
        return (
            self._calculation_node is None
            and job.revision == self._fit_config_revision
            and job.standalone_inputs == self.active_script_inputs
        )

    def _fit_timed_out(self, start_time: float) -> None:
        elapsed = time.perf_counter() - start_time
        self._show_error(
            "Fit timed out",
            f"Fit timed out in {elapsed:.2f} s.",
        )
        self._set_fit_stats(None)
        self._set_elapsed_status(elapsed, timed_out=True)
        self._mark_fit_stale()
        if self._source_refresh_deferred:
            self.abort_source_refresh()

    def _fit_errored(self, detailed_text: str | None = None) -> None:
        self._show_error(
            "Fit failed", "Fit failed to complete.", detailed_text=detailed_text
        )
        self._set_fit_stats(None)
        self._mark_fit_stale()
        if self._source_refresh_deferred:
            self.abort_source_refresh()

    def _fit_start_errored(self, *, multi: bool) -> None:
        self._fit_thread = None
        self._fit_cancel_requested = False
        self._fit_running_multi = False
        self._fit_start_time = None
        self._fit_errored(
            erlab.interactive.utils._format_traceback(traceback.format_exc())
        )
        self._set_fit_running(False, multi=multi)

    def _start_fit_worker(
        self,
        params: lmfit.Parameters,
        *,
        multi: bool,
        step: int = 0,
        total: int = 0,
        on_success: Callable[[xr.Dataset], None],
        on_timeout: Callable[[], None],
        on_error: Callable[[str], None],
    ) -> bool:
        if self._fit_thread is not None:
            self._show_warning("Fit running", "A fit is already running.")
            return False
        if not self._current_fit_execution_allowed(focus_on_block=True):
            return False

        try:
            job = self._fit_multi_job or self._fit_job()
            figure_metadata = xr.Dataset()
            self._capture_figure_fit_metadata(figure_metadata)
            job = dataclasses.replace(job, figure_metadata=figure_metadata)
            scale_covar = self._fit_scale_covar
            if scale_covar is None:
                scale_covar = self.scale_covar_check.isChecked()
                self._fit_scale_covar = scale_covar
            inputs = self._calculation_inputs()
            index = job.target_index or 0
            row = self._fit_row(index, params, (), 1).model_copy(
                update={"scale_covar": scale_covar}
            )
            axis = next(
                (dim for dim in inputs["data"].dims if dim != self._coord_name), None
            )
            operation = FitRowsOperation(
                row_dim=axis, rows=(row,), weighting=self._fit_weighting()
            )
            thread = _FitWorker(
                operation,
                operation.curve_inputs(inputs, index),
                self._fit_execution_capability,
                completion_callback=self._fit_worker_registry.sigWorkerFinished.emit,
            )
        except Exception:
            self._fit_start_errored(multi=multi)
            return False

        self._fit_worker_callbacks[thread] = _FitWorkerCallbacks(
            on_success=on_success,
            on_timeout=on_timeout,
            on_error=on_error,
            job=job,
        )

        was_running_multi = multi and self._fit_running_multi
        self._fit_start_time = time.perf_counter()
        self._fit_running_multi = multi
        self._fit_cancel_requested = False
        self._set_fit_running(
            True,
            multi=multi,
            step=step,
            total=total,
            emit_info=not was_running_multi,
        )
        self._fit_thread = thread
        try:
            _register_running_fit_worker(thread, self)
            thread.start()
        except Exception:
            if thread.is_alive():  # pragma: no cover - Thread.start() is atomic
                self._fit_worker_registry.detach(thread)
            else:
                thread.release_payload()
                _release_running_fit_worker(thread)
            self._fit_worker_callbacks.pop(thread, None)
            self._fit_thread = None
            self._fit_start_errored(multi=multi)
            return False
        return True

    def _fit_worker_completion_action(self, thread: _FitWorker) -> Callable[[], None]:
        callbacks = self._fit_worker_callbacks.get(thread)
        if callbacks is None:
            raise RuntimeError("Fit worker callbacks are unavailable.")
        if not self._fit_job_is_current(callbacks.job):
            return self._fit_cancelled

        outcome = thread._outcome
        if outcome.kind == "success":
            if outcome.result is None:
                raise RuntimeError("Fit worker returned no result.")
            if outcome.curve is not None:
                self._standalone_fits[callbacks.job.target_index or 0] = outcome.curve
            result_ds = self._fit_result_for_job(outcome.result, callbacks.job)
            return functools.partial(callbacks.on_success, result_ds)
        if outcome.kind == "timed_out":
            return callbacks.on_timeout
        if outcome.kind == "error":
            if outcome.error is None:
                raise RuntimeError("Fit worker returned no error details.")
            return functools.partial(
                callbacks.on_error,
                erlab.interactive.utils._format_traceback(outcome.error),
            )
        if outcome.kind == "cancelled":
            return self._fit_cancelled
        raise RuntimeError("Fit worker stopped without a terminal outcome.")

    def _fit_result_for_job(self, result_ds: xr.Dataset, job: _FitJob) -> xr.Dataset:
        """Attach immutable job context to a completed fit result."""
        if job.figure_metadata is not None:
            result_ds = result_ds.copy()
            result_ds.attrs.update(job.figure_metadata.attrs)
        return result_ds

    def _finalize_fit_thread(self, thread: _FitWorker) -> None:
        try:
            if self._fit_thread is not thread:
                return
            self._fit_thread = None
            cancel_requested = self._fit_cancel_requested
            self._fit_cancel_requested = False
            try:
                outcome = thread._outcome
                if cancel_requested and self._calculation_node is not None:
                    self._fit_cancelled()
                    return
                action = self._fit_worker_completion_action(thread)
                action()
                if cancel_requested and (
                    outcome.kind == "success" and self._fit_running_multi
                ):
                    self._fit_cancelled()
            except Exception:
                try:
                    self._fit_errored(
                        erlab.interactive.utils._format_traceback(
                            traceback.format_exc()
                        )
                    )
                finally:
                    self._fit_cancelled()
        finally:
            self._fit_worker_callbacks.pop(thread, None)
            thread.release_payload()
            _release_running_fit_worker(thread)

    def _fit_cancelled(self) -> None:
        if self._fit_multi_total is not None:
            self._finish_multi_fit()
        else:
            self._set_fit_running(False, multi=self._fit_running_multi)
        if self._source_refresh_deferred:
            self.abort_source_refresh()

    def _fit_weighting(self):
        if self._direct_weights is not None:
            return "weights"
        return "uncertainty" if self._uncertainty is not None else None

    def _fit_row(self, index, params, seeds, iterations):
        from erlab._provenance._operations import (
            FitRow,
            ModelFitOperation,
            _ModelFitParameterSpec,
        )

        parameters = {}
        model = fit_serialization._builtin_name(self._model)
        if model in ModelFitOperation.supported_models:
            kwargs = fit_serialization.builtin_model_kwargs(model, self._model.func)
        else:
            model = self._serialized_model_state
            kwargs = {}
        for name, param in params.items():
            if param.expr is not None:
                if self._param_expr_is_from_hint(name, self._model):
                    continue
                parameters[name] = _ModelFitParameterSpec(expr=param.expr)
                continue
            parameters[name] = _ModelFitParameterSpec(
                value=param.value,
                minimum=param.min if np.isfinite(param.min) else None,
                maximum=param.max if np.isfinite(param.max) else None,
                vary=param.vary,
            )
        row = FitRow(
            fit_dim=self._coord_name,
            model=model,
            model_kwargs=kwargs or {},
            parameters=parameters,
            method=self.method_combo.currentText(),
            max_nfev=self.nfev_spin.value() or None,
            normalize=self.normalize_check.isChecked(),
            scale_covar=self.scale_covar_check.isChecked(),
            iterations=iterations,
            index=index,
            seeds=seeds,
            domain=self._fit_domain(),
            timeout=self.timeout_spin.value(),
        )
        if row.code_entries("operation"):
            row = row.model_copy(
                update={"execution_options": ExecutionSettings.capture().as_dict()}
            )
        return row

    def _submit_fit(self, count):
        if (owner := self._input_owner) is None:
            raise ValueError("No managed fit")
        owner.graph.apply_tool(
            owner.uid,
            FitRowsOperation(
                rows=(self._fit_row(0, self._params, (), count),),
                weighting=self._fit_weighting(),
            ),
        )

    def _run_fit(self) -> bool:
        if self._input_owner is not None:
            self._submit_fit(1)
            return True

        def _on_success(result_ds: xr.Dataset) -> None:
            if self._fit_start_time is None:
                return
            self._set_fit_ds(result_ds, self._fit_start_time)
            self._set_fit_running(False, multi=False)

        def _on_timeout() -> None:
            if self._fit_start_time is None:
                return
            self._fit_timed_out(self._fit_start_time)
            self._set_fit_running(False, multi=False)

        def _on_error(message) -> None:
            self._fit_errored(message)
            self._set_fit_running(False, multi=False)

        return self._start_fit_worker(
            self._params,
            multi=False,
            on_success=_on_success,
            on_timeout=_on_timeout,
            on_error=_on_error,
        )

    def _run_fit_multiple(self, count: int) -> None:
        if self._input_owner is not None:
            self._submit_fit(count)
            return
        if self._fit_running():
            self._show_warning("Fit running", "A fit is already running.")
            return

        self._fit_multi_total = count
        self._fit_multi_step = 0
        self._fit_multi_params = self._params
        self._fit_multi_job = self._fit_job()
        self._fit_sequence_generation += 1
        generation = self._fit_sequence_generation
        self._fit_multi_generation = generation
        self._fit_multi_last_live_refresh = time.monotonic()
        self._fit_multi_live_refresh_pending = False
        self._fit_multi_refresh_pending = False
        self._fit_multi_last_elapsed = None
        self._begin_fit_multi_history()
        self._start_next_multi_fit(generation)

    def _start_next_multi_fit(self, generation: int) -> None:
        if generation != self._fit_multi_generation:
            return
        job = self._fit_multi_job
        if job is None or not self._fit_job_is_current(job):
            self._finish_multi_fit()
            return
        if self._fit_cancel_requested:
            self._fit_cancel_requested = False
            self._finish_multi_fit()
            return
        if self._fit_multi_total is None or self._fit_multi_params is None:
            return
        if self._fit_multi_step >= self._fit_multi_total:
            self._finish_multi_fit()
            return

        self._fit_multi_step += 1

        def _on_success(result_ds: xr.Dataset) -> None:
            if self._fit_start_time is None:
                return
            last = self._fit_multi_step >= (self._fit_multi_total or 0)
            self._fit_multi_params = self._store_multi_fit_result(
                result_ds, self._fit_start_time
            )
            if last:
                self._finish_multi_fit()
            else:
                self._defer_next_fit_step(
                    functools.partial(self._start_next_multi_fit, generation)
                )

        def _on_timeout() -> None:
            if self._fit_start_time is None:
                return
            self._fit_timed_out(self._fit_start_time)
            self._finish_multi_fit()

        def _on_error(message) -> None:
            self._fit_errored(message)
            self._finish_multi_fit()

        started = self._start_fit_worker(
            self._fit_multi_params,
            multi=True,
            step=self._fit_multi_step,
            total=self._fit_multi_total,
            on_success=_on_success,
            on_timeout=_on_timeout,
            on_error=_on_error,
        )
        if not started:
            self._finish_multi_fit()

    def _finish_multi_fit(self) -> None:
        try:
            try:
                self._sync_multi_fit_view(full=True)
                if self._serialized_fit_result_blob is None:
                    self._cache_fit_result_payload()
            finally:
                self._fit_running_multi = False
                self._fit_multi_total = None
                self._fit_multi_step = 0
                self._fit_multi_params = None
                self._fit_multi_job = None
                self._fit_multi_generation = None
                self._fit_multi_live_refresh_pending = False
                self._fit_multi_refresh_pending = False
                self._fit_multi_last_elapsed = None
                self._set_fit_running(False, multi=True)
        except Exception:
            self._fit_errored(
                erlab.interactive.utils._format_traceback(traceback.format_exc())
            )
        finally:
            self._finish_fit_multi_history()

    def _show_graph_progress(self, active: bool) -> None:
        self._set_fit_running(active, multi=False, emit_info=False)

    def _set_fit_running(
        self,
        running: bool,
        *,
        multi: bool,
        step: int = 0,
        total: int = 0,
        emit_info: bool = True,
    ) -> None:
        scale_covar_changed = (
            not running
            and self._fit_scale_covar is not None
            and self.scale_covar_check.isChecked() != self._fit_scale_covar
        )
        if running:
            self.fit_button.setEnabled(False)
            self.fit_multi_button.setEnabled(False)
            self.fit_button.setText("Fitting...")
            if multi and total > 0:
                self.fit_multi_button.setText(f"Fit {step}/{total}")
            else:
                self.fit_multi_button.setText("Fit ×20")
            self.cancel_fit_button.setEnabled(True)
            self.cancel_fit_button.setText("Cancel")
        else:
            self.fit_button.setEnabled(True)
            self.fit_multi_button.setEnabled(True)
            self.fit_button.setText("Fit")
            self.fit_multi_button.setText("Fit ×20")
            self.cancel_fit_button.setEnabled(False)
            self.cancel_fit_button.setText("Cancel")
            self._fit_scale_covar = None
        self._setup_tab.setDisabled(running)
        self.fit_options_group.setDisabled(running)
        self.parameters_group.setDisabled(running)
        self.current_param_group.setDisabled(running)
        self.domain_min_line.setMovable(not running)
        self.domain_max_line.setMovable(not running)
        if scale_covar_changed:
            self._mark_fit_stale(emit_info=False)
        self.add_to_figure_action.setEnabled(
            not running and self.has_figure_fit_source()
        )
        if emit_info:
            self._emit_info_changed()

    def _make_model_code(self, data_name: str) -> tuple[str, str, list[str]]:
        lines: list[str] = []

        data_name = str(data_name)
        if not erlab.utils.misc._is_valid_identifier(data_name):
            lines.append(f"input_data = {data_name}")
            data_name = "input_data"
        model_name = str(self._model_name)
        if not erlab.utils.misc._is_valid_identifier(model_name):
            model_name = "model"

        model_choice = self._infer_model_choice(self._model)
        if model_choice:
            model_cls = self.MODEL_CHOICES.get(model_choice, None)
            if model_cls is not None:
                registry = self._model_option_registry()
                if model_choice in registry:
                    model_kwargs = registry[model_choice]["kwargs"]()
                else:
                    model_kwargs = {}

                lines.append(
                    erlab.interactive.utils.generate_code(
                        model_cls,
                        args=[],
                        kwargs=model_kwargs,
                        module=model_cls.__module__.replace("erlab.analysis", "era"),
                        assign=model_name,
                    )
                )
        elif self._model_load_path:
            lines.append(
                erlab.interactive.utils.generate_code(
                    lmfit.model.load_model,
                    args=[self._model_load_path],
                    kwargs={},
                    module="lmfit.model",
                    assign=model_name,
                )
            )

        return data_name, model_name, lines

    def _copy_fit_source_name(
        self,
        source_name: str,
        *,
        lines: list[str] | None = None,
    ) -> str:
        fit_domain = self._fit_domain()
        if fit_domain is not None:
            sel_kw = erlab.interactive.utils.format_kwargs(
                {self._coord_name: slice(*fit_domain)}
            )
            if lines is not None:
                lines.append(f"{source_name}_crop = {source_name}.sel({sel_kw})")
            source_name = f"{source_name}_crop"

        return source_name

    def _copy_fit_data_name(
        self,
        data_name: str,
        *,
        lines: list[str] | None = None,
    ) -> str:
        data_name = self._copy_fit_source_name(data_name, lines=lines)

        if self._fit_normalization_factor() is not None:
            if lines is not None:
                lines.append(f"{data_name}_norm = {data_name} / {data_name}.mean()")
            data_name = f"{data_name}_norm"

        return data_name

    def _copy_weighting_name(self, data_name: str, model_name: str) -> str:
        """Return a generated name that does not shadow an input."""
        reserved = set(
            re.findall(
                r"\b[A-Za-z_]\w*\b",
                f"{data_name} {model_name} {self._weighting_input_name}",
            )
        )
        base = (
            "fit_weights"
            if self._direct_weights_for_persistence() is not None
            else "fit_uncertainty"
        )
        generated_name = base
        suffix = 2
        while any(
            name == generated_name or name.startswith(f"{generated_name}_")
            for name in reserved
        ):
            generated_name = f"{base}_{suffix}"
            suffix += 1
        return generated_name

    def _copy_fit_uncertainty_name(
        self,
        data_name: str,
        model_name: str,
        *,
        lines: list[str] | None = None,
    ) -> str | None:
        if self._uncertainty is None or self._direct_weights is not None:
            return None
        uncertainty_name = self._copy_weighting_name(data_name, model_name)
        if lines is not None:
            lines.append(
                f"{uncertainty_name} = "
                f"({self._weighting_input_name}).broadcast_like({data_name})"
            )
        uncertainty_name = self._copy_fit_source_name(uncertainty_name, lines=lines)
        if self._fit_normalization_factor() is not None:
            raw_data_name = self._copy_fit_source_name(data_name)
            if lines is not None:
                lines.append(
                    f"{uncertainty_name}_norm = {uncertainty_name} "
                    f"/ abs({raw_data_name}.mean())"
                )
            uncertainty_name = f"{uncertainty_name}_norm"
        return uncertainty_name

    def _copy_fit_direct_weights_name(
        self,
        data_name: str,
        model_name: str,
        *,
        lines: list[str] | None = None,
    ) -> str | None:
        if self._direct_weights is None:
            return None
        weights_name = self._copy_weighting_name(data_name, model_name)
        if lines is not None:
            lines.append(f"{weights_name} = {self._weighting_input_name}")
        if self._coord_name in self._direct_weights.dims:
            weights_name = self._copy_fit_source_name(weights_name, lines=lines)
        if self._fit_normalization_factor() is not None:
            raw_data_name = self._copy_fit_source_name(data_name)
            if lines is not None:
                lines.append(
                    f"{weights_name}_norm = {weights_name} "
                    f"* abs({raw_data_name}.mean())"
                )
            weights_name = f"{weights_name}_norm"
        return weights_name

    def _copy_fit_weights_name(
        self,
        data_name: str,
        model_name: str,
        *,
        lines: list[str] | None = None,
    ) -> str | None:
        direct_weights_name = self._copy_fit_direct_weights_name(
            data_name, model_name, lines=lines
        )
        if direct_weights_name is not None:
            return direct_weights_name
        uncertainty_name = self._copy_fit_uncertainty_name(
            data_name, model_name, lines=lines
        )
        return None if uncertainty_name is None else f"1 / {uncertainty_name}"

    def _copy_prelude(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        data_name, model_name, lines = self._make_model_code(
            primary_input or self._data_name
        )

        self._copy_fit_data_name(data_name, lines=lines)
        self._copy_fit_weights_name(data_name, model_name, lines=lines)

        param_entries: list[str] = []
        param_kwargs: dict[str, typing.Any] = {}
        needs_dict = False
        for name, param in self._params.items():
            entry_kwargs: dict[str, typing.Any] = {}
            if param.expr:
                if self._param_expr_from_hint(param) and not self._param_is_func_arg(
                    param
                ):
                    continue
                entry_kwargs["expr"] = param.expr
                can_be_float: bool = False
            else:
                if np.isfinite(param.min):
                    entry_kwargs["min"] = param.min
                if np.isfinite(param.max):
                    entry_kwargs["max"] = param.max
                if not param.vary:
                    entry_kwargs["vary"] = False
                can_be_float = not bool(entry_kwargs)

                entry_kwargs["value"] = param.value

            entry_value: float | dict[str, float] = (
                param.value if can_be_float else entry_kwargs
            )
            param_kwargs[name] = entry_value
            if not erlab.utils.misc._is_valid_identifier(name) or needs_dict:
                needs_dict = True
                continue
            param_entries.append(f"{name}={entry_value!r}")

        if needs_dict:
            lines.append(f"params = {model_name}.make_params(**{param_kwargs!r})")
        else:
            joined = ",\n    ".join(param_entries)
            if joined:
                lines.append(f"params = {model_name}.make_params(\n    {joined},\n)")
            else:
                lines.append(f"params = {model_name}.make_params()")

        return "\n".join(lines)

    def _fit_expression(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        data_name, model_name, _ = self._make_model_code(
            primary_input or self._data_name
        )
        input_data_name = data_name
        data_name = self._copy_fit_data_name(input_data_name)
        weights_name = self._copy_fit_weights_name(
            input_data_name,
            model_name,
        )
        fit_kwargs: dict[str, typing.Any] = {
            "model": f"|{model_name}|",
            "params": "|params|",
            "method": self.method_combo.currentText(),
            "scale_covar": self.scale_covar_check.isChecked(),
        }
        if self.nfev_spin.value() > 0:
            fit_kwargs["max_nfev"] = self.nfev_spin.value()
        if weights_name is not None:
            fit_kwargs["weights"] = f"|{weights_name}|"
        return erlab.interactive.utils.generate_code(
            self._data.xlm.modelfit,
            args=[self._coord_name],
            kwargs=fit_kwargs,
            name="modelfit",
            module=f"{data_name}.xlm",
        )

    def _figure_fit_provenance(self) -> ToolProvenanceSpec | None:
        return self._build_script_provenance(
            Fit1DTool.COPY_PROVENANCE,
            data=None,
            primary_input=self.primary_input,
        )

    def _capture_figure_fit_metadata(self, result_ds: xr.Dataset) -> None:
        """Keep the submitted options with the fit sent to a figure."""
        if result_ds.attrs.get("__figure_fit_captured__"):
            return
        result_ds.attrs["__figure_fit_captured__"] = 1
        result_ds.attrs["__figure_fit_configuration__"] = (
            self._figure_fit_configuration()
        )
        provenance = self._figure_fit_provenance()
        if provenance is not None:
            result_ds.attrs["__figure_fit_provenance__"] = (
                erlab.interactive.utils._model_dump_json(provenance)
            )

    def figure_fit_selection(self) -> dict[str, typing.Any] | None:
        return None

    def figure_source_providers(self) -> tuple[FigureSourceProvider, ...]:
        from erlab.interactive._figurecomposer._providers import (
            FitParameterSourceProvider,
            FitSourceProvider,
        )

        return (FitSourceProvider(self), FitParameterSourceProvider(self))

    def figure_parameter_source_name(self) -> str:
        return f"{self.figure_fit_source_name()}_parameters"

    def has_figure_parameter_source(self) -> bool:
        return self.has_figure_fit_source()

    def figure_parameter_source_snapshot(self) -> FigureFitParameterSourceSnapshot:
        from erlab.interactive._figurecomposer._fit_sources import (
            FigureFitParameterSourceSnapshot,
        )

        self._flush_restore_work()
        if not self.has_figure_parameter_source():
            raise ValueError("A completed fit is required to plot fit parameters")
        result_ds = self._unpack_figure_fit_metadata(
            typing.cast("xr.Dataset", self._last_result_ds)
        )
        return FigureFitParameterSourceSnapshot.from_dataset(
            result_ds, provenance_spec=self._figure_fit_recipe(result_ds)
        )

    def _figure_fit_configuration(self) -> str:
        weighting = self._figure_fit_weighting_data()
        weighting_token = recorded_fit.weighting_token(weighting)
        return json.dumps(
            {
                "model": self._serialized_model_state,
                "coordinate": str(self._coord_name),
                "domain": self._fit_domain(),
                "normalize_mean": self.normalize_check.isChecked(),
                "method": self.method_combo.currentText(),
                "scale_covar": self.scale_covar_check.isChecked(),
                "max_nfev": self.nfev_spin.value(),
                "timeout": self.timeout_spin.value(),
                "weighting": "weights"
                if self._direct_weights is not None
                else "uncertainty"
                if self._uncertainty is not None
                else None,
                "weighting_values": weighting_token,
            }
        )

    def _figure_fit_weighting_data(self) -> xr.DataArray | None:
        return (
            self._direct_weights
            if self._direct_weights is not None
            else self._uncertainty
        )

    def figure_fit_source_name(self) -> str:
        from erlab.interactive._figurecomposer._model._sources import (
            _source_alias_candidate,
        )

        candidate = self.primary_input or self._data_name
        name = _source_alias_candidate(self._data.rename(candidate))
        return f"{name or 'spectrum'}_fit"

    def has_figure_fit_source(
        self, selection: dict[str, typing.Any] | None = None
    ) -> bool:
        return (
            selection is None
            and not self._fit_running()
            and not self._fit_multi_sequence_active()
            and self._last_result_ds is not None
            and self._figure_fit_params_match(
                self._last_result_ds,
                self._params,
                use_restore_configuration=0 in self._figure_fit_restored_indices,
            )
        )

    def _figure_fit_params_match(
        self,
        result_ds: xr.Dataset,
        params: lmfit.Parameters,
        *,
        check_configuration: bool = True,
        use_restore_configuration: bool = False,
    ) -> bool:
        data = result_ds.get("modelfit_data")
        best_fit = result_ds.get("modelfit_best_fit")
        if (
            data is None
            or best_fit is None
            or not np.any(
                np.isfinite(data.values)
                & np.isfinite(best_fit.values)
                & np.isfinite(data[self._coord_name].values)
            )
        ):
            return False
        result = self._extract_fit_result(result_ds)
        captured = result_ds.attrs.get("__figure_fit_configuration__")
        if use_restore_configuration:
            captured = self._figure_fit_restore_configuration
        if captured is not None:
            current = self._figure_fit_configuration()
            if check_configuration:
                if json.loads(captured) != json.loads(current):
                    return False
            else:
                recorded_configuration = json.loads(captured)
                current_configuration = json.loads(current)
                if any(
                    recorded_configuration.get(key) != current_configuration.get(key)
                    for key in ("model", "weighting", "weighting_values")
                ):
                    return False
        if (
            captured is None
            and result.model is not self._model
            and self._serialize_model_state(result.model)
            != self._serialized_model_state
        ):
            return False
        return params.keys() == result.params.keys() and all(
            self._parameter_value(param) == self._parameter_value(result.params[name])
            and param.vary == result.params[name].vary
            and param.min == result.params[name].min
            and param.max == result.params[name].max
            and param.expr == result.params[name].expr
            for name, param in params.items()
        )

    def figure_fit_source_snapshot(
        self, selection: dict[str, typing.Any] | None = None
    ) -> FigureFitSourceSnapshot:
        self._flush_restore_work()
        if not self.has_figure_fit_source(selection):
            raise ValueError(
                "A completed fit with a finite curve and unchanged parameters "
                "is required"
            )
        result_ds = typing.cast("xr.Dataset", self._last_result_ds)
        return self._figure_fit_snapshot_from_dataset(result_ds)

    @staticmethod
    def _unpack_figure_fit_metadata(result_ds: xr.Dataset) -> xr.Dataset:
        if "__figure_fit_metadata__" not in result_ds:
            return result_ds
        metadata = json.loads(result_ds["__figure_fit_metadata__"].item())
        result_ds = result_ds.drop_vars("__figure_fit_metadata__")
        result_ds.attrs.update(metadata)
        return result_ds

    def _figure_fit_recipe(self, result_ds: xr.Dataset) -> dict[str, typing.Any] | None:
        """Bind the fitted row to this branch only when exporting a figure."""
        from erlab._provenance._model import parse_tool_provenance_spec

        raw = result_ds.attrs.get("__figure_fit_provenance__")
        if raw is None:
            return None
        payload = json.loads(raw)
        if inputs := self.script_inputs:
            spec = parse_tool_provenance_spec(payload)
            if spec is not None and spec.kind == "script":
                return spec.with_replay_inputs(inputs).model_dump(mode="json")
        return payload

    def _figure_fit_snapshot_from_dataset(
        self,
        result_ds: xr.Dataset,
        index: int = 0,
    ) -> FigureFitSourceSnapshot:
        from erlab.interactive._figurecomposer._fit_sources import (
            FigureFitSourceSnapshot,
        )

        if (node := self._input_owner) is None:
            result_ds = Fit1DTool._unpack_figure_fit_metadata(result_ds)
            return FigureFitSourceSnapshot.from_dataset(
                result_ds, provenance_spec=self._figure_fit_recipe(result_ds)
            )
        from erlab._provenance._document import tool_input_descriptions
        from erlab._provenance._graph import tool_operands
        from erlab._provenance._model import script
        from erlab._provenance._operations import FitRowsOperation, ScriptCodeOperation

        graph = node.graph
        revision = graph.current_revision(node.uid)
        applied = graph.tool_application(node.uid)
        report = graph.tool_report(node.uid)
        if (
            report is None
            or applied is None
            or not isinstance(applied.operation, FitRowsOperation)
        ):
            raise ValueError("A recorded fit is required")
        operands = graph.tracked_inputs(node.uid)
        blob = report[self._PERSISTED_FIT_RESULT_VAR].values
        entry = self._fit_result_code_trust_entry(blob)
        if entry is not None and not self._authorize_code_execution((entry,)):
            raise PermissionError("Approval is required to read the recorded fit")
        accepted = self._read_fit_blob(blob, isolated=entry is not None)
        accepted = applied.operation.figure_curve(accepted, index)
        if graph.current_revision(node.uid) != revision:
            raise ValueError("The fit changed during export")
        # Only Figure Composer's export format needs a text version of the row.
        inputs, primary = tool_input_descriptions(operands)
        slots = tool_operands(operands, applied.operation.input_slots())
        code = applied.operation.figure_code(
            index, {k: v.name for k, v in slots.items()}
        )
        spec = script(
            ScriptCodeOperation(
                label="Fit a curve", code=code, uses_implicit_framework_imports=True
            ),
            start_label="Fit a curve",
            script_inputs=inputs,
            primary_input=primary,
            active_name="result",
        )
        return FigureFitSourceSnapshot.from_dataset(
            self._unpack_figure_fit_metadata(accepted),
            provenance_spec=spec.model_dump(mode="json"),
        )

    @QtCore.Slot()
    def _add_fit_to_figure(self) -> None:
        self._flush_restore_work()
        if not self.has_figure_fit_source():
            return
        if (node := self._managed_node) is not None:
            node.manager._figure_workflows.add_fit_to_figure(self)
            return
        from erlab.interactive._figurecomposer import (
            FigureComposerTool,
            FigureSourceState,
        )

        snapshot = self.figure_fit_source_snapshot()
        source = FigureSourceState(
            name=self.figure_fit_source_name(),
            kind="fit",
            label=self.windowTitle(),
            provenance_spec=snapshot.provenance_spec,
            provider_id="fit",
            provider_selection=self.figure_fit_selection() or {},
        )
        tool = FigureComposerTool.from_fit_sources(
            {source.name: snapshot}, sources=(source,)
        )
        application = typing.cast(
            "QtWidgets.QApplication", QtWidgets.QApplication.instance()
        )
        _StandaloneFigureOwner(tool, application)
        tool.show()

    @QtCore.Slot()
    def _save_fit(self) -> None:
        self._flush_restore_work()
        if self._last_result_ds is None:
            self._show_warning("No fit result", "There is no fit result to save.")
            return
        erlab.interactive.utils.save_fit_ui(self._last_result_ds, parent=self)

    def _on_param_selected(
        self, current: QtCore.QModelIndex, previous: QtCore.QModelIndex
    ) -> None:
        if not current.isValid():
            self._current_row = None
            self.current_param_group.setTitle("Parameter")
            self._show_slider_message("")
            return
        self._current_row = current.row()
        self._refresh_slider_from_model()

    def _set_slider_enabled(self, enabled: bool) -> None:
        for widget in (
            self.slider_width_spin,
            self.param_value_spin,
            self.param_value_slider,
        ):
            widget.setEnabled(enabled)

    @QtCore.Slot()
    def _reset_slider_widths(self) -> None:
        self._slider_widths = {}
        self._refresh_slider_from_model()

    def _set_slider_widget_visibility(self, visible: bool) -> None:
        self.slider_width_label.setVisible(visible)
        self.slider_width_spin.setVisible(visible)
        self.param_value_label.setVisible(visible)
        self.param_value_spin.setVisible(visible)
        self.param_value_slider.setVisible(visible)
        self.param_mode_label.setVisible(visible)
        self.param_mode_combo.setVisible(visible)
        self.expr_label.setVisible(not visible)

    def _show_slider_message(self, message: str) -> None:
        self.expr_label.setText(message)
        self._set_slider_enabled(False)
        self._set_slider_widget_visibility(False)

    def _get_current_param(self) -> lmfit.Parameter:
        return self.param_model.param_at(typing.cast("int", self._current_row))

    def _show_param_menu(self, pos: QtCore.QPoint) -> None:
        index = self.param_view.indexAt(pos)
        if not index.isValid():
            return
        row = index.row()
        param = self.param_model.param_at(row)
        menu = QtWidgets.QMenu(self)
        set_action = typing.cast("QtGui.QAction", menu.addAction("Set expression…"))
        clear_action = typing.cast("QtGui.QAction", menu.addAction("Clear expression"))
        can_edit = self._can_edit_expr(param)
        set_action.setEnabled(can_edit)
        clear_action.setEnabled(can_edit and bool(param.expr))
        set_action.triggered.connect(lambda: self._prompt_param_expr(row))
        clear_action.triggered.connect(lambda: self._clear_param_expr(row))
        self.param_view.selectRow(row)
        menu.exec(
            typing.cast("QtWidgets.QWidget", self.param_view.viewport()).mapToGlobal(
                pos
            )
        )

    def _can_edit_expr(self, param: lmfit.Parameter) -> bool:
        """Check if a parameter's expression can be edited by the user."""
        return self._is_valid_param(param, self._model)

    def _param_is_func_arg(self, param: lmfit.Parameter) -> bool:
        """Check if a parameter is a function argument of the current model."""
        return self._param_is_model_func_arg(str(param.name), self._model)

    def _param_expr_from_hint(self, param: lmfit.Parameter) -> bool:
        """Check if a parameter has an expression from the current model's hints."""
        return self._param_expr_is_from_hint(str(param.name), self._model)

    def _prompt_param_expr(self, row: int) -> None:
        param = self.param_model.param_at(row)
        if not self._can_edit_expr(param):
            if self._param_expr_from_hint(param) and not self._param_is_func_arg(param):
                self._show_warning(
                    "Expression Locked",
                    "This expression is defined by the model and cannot be edited.",
                )
            return
        text, ok = QtWidgets.QInputDialog.getText(
            self,
            "Set Expression",
            f"Expression for {param.name}:",
            text=param.expr or "",
        )
        if not ok:
            return
        expr = text.strip()
        if not expr:
            self._clear_param_expr(row)
            return
        self._set_param_expr(row, expr)

    def _clear_param_expr(self, row: int) -> None:
        param = self.param_model.param_at(row)
        if not self._can_edit_expr(param) or not param.expr:
            return
        execution_entries = self._build_fit_code_entries(
            parameter_expression=(str(param.name), None)
        )
        edited_entries = self._new_fit_code_entries(
            self._fit_code_entries, execution_entries
        )
        with self._local_code_edit(
            execution_entries,
            edited_entries=edited_entries,
            focus_on_block=True,
        ) as capability:
            if not execution_capability_allows(capability, execution_entries):
                return
            param.set(expr="")
            self._refresh_fit_code_entries()
            self._notify_param_change(row)
            if self._fit_code_entries == execution_entries:
                self._fit_execution_capability = capability

    def _set_param_expr(self, row: int, expr: str) -> None:
        param = self.param_model.param_at(row)
        if not self._can_edit_expr(param):
            return
        execution_entries = self._build_fit_code_entries(
            parameter_expression=(str(param.name), expr)
        )
        edited_entries = self._new_fit_code_entries(
            self._fit_code_entries, execution_entries
        )
        try:
            with self._local_code_edit(
                execution_entries,
                edited_entries=edited_entries,
                focus_on_block=True,
            ) as capability:
                if not execution_capability_allows(capability, execution_entries):
                    return
                is_valid, error = self._validate_param_expr(param, expr)
                if not is_valid:
                    _reject_fit_code_edit(error)
                if str(param.name) in self._params_from_coord:
                    del self._params_from_coord[str(param.name)]
                param.set(expr=expr)
                param.vary = False
                self._refresh_fit_code_entries()
                self._notify_param_change(row)
                if self._fit_code_entries == execution_entries:
                    self._fit_execution_capability = capability
        except _FitCodeEditRejected as exc:
            error = str(exc)
            details = f" due to the following reason:\n\n{error}" if error else "."
            self._show_warning(
                "Invalid Expression",
                f"Expression could not be parsed or evaluated{details}",
            )

    def _validate_param_expr(
        self, param: lmfit.Parameter, expr: str
    ) -> tuple[bool, str]:
        expr_eval = getattr(param, "_expr_eval", None)
        if expr_eval is None:
            expr_eval = getattr(self._params, "_asteval", None)
        if expr_eval is None:
            return True, ""
        expr_eval.error = []
        expr_eval.error_msg = None
        try:
            expr_eval.parse(expr)
            lmfit.parameter.check_ast_errors(expr_eval)
            expr_eval.eval(expr)
            lmfit.parameter.check_ast_errors(expr_eval)
        except Exception as exc:
            return False, str(exc)
        return True, ""

    def _notify_param_change(self, row: int) -> None:
        top_left = self.param_model.index(row, 0)
        bottom_right = self.param_model.index(row, self.param_model.columnCount() - 1)
        self.param_model.dataChanged.emit(
            top_left,
            bottom_right,
            [
                QtCore.Qt.ItemDataRole.DisplayRole,
                QtCore.Qt.ItemDataRole.EditRole,
                QtCore.Qt.ItemDataRole.CheckStateRole,
            ],
        )
        self.param_model.sigParamsChanged.emit()

    def _param_row(self, name: str) -> int | None:
        for row in range(self.param_model.rowCount()):
            if self.param_model.param_name(row) == name:
                return row
        return None

    def _set_param_value_by_name(self, name: str, value: float) -> bool:
        row = self._param_row(name)
        if row is None:
            return False
        index = self.param_model.index(row, 1)
        return self.param_model.setData(index, value, QtCore.Qt.ItemDataRole.EditRole)

    def _param_is_editable(self, name: str) -> bool:
        if name not in self._params:
            return False
        param = self._params[name]
        if param.expr:
            return False
        return str(param.name) not in self._params_from_coord

    def _peak_param_name(self, peak_index: int, suffix: str) -> str:
        prefix = getattr(self._model, "prefix", "")
        if self.peak_shape_combo.currentText().casefold() == "voigt":
            if suffix == "width":
                suffix = "gamma"
            elif suffix == "height":
                suffix = "amplitude"
        return f"{prefix}p{peak_index}_{suffix}"

    def _get_peak_param_value(self, peak_index: int, suffix: str) -> float | None:
        name = self._peak_param_name(peak_index, suffix)
        if name not in self._params:
            return None
        value = self._parameter_value(self._params[name])
        if value is None:
            return None
        return float(value)

    def _set_peak_param_value(self, peak_index: int, suffix: str, value: float) -> bool:
        name = self._peak_param_name(peak_index, suffix)
        if not self._param_is_editable(name):
            return False
        return self._set_param_value_by_name(name, value)

    def _refresh_slider_from_model(self) -> None:
        if (
            self._current_row is None
            or self._current_row < 0
            or self._current_row >= self.param_model.rowCount()
        ):
            self.current_param_group.setTitle("Parameter")
            self._show_slider_message("")
            return
        param = self._get_current_param()
        value = self._parameter_value(param)
        if self._slider_dragging and not param.expr:
            self._slider_updating = True
            with (
                QtCore.QSignalBlocker(self.param_value_spin),
                QtCore.QSignalBlocker(self.param_value_slider),
            ):
                self.param_value_spin.setValue(value)
                if self._slider_drag_range is None:
                    slider_min, slider_max, _ = self._slider_range(value, param)
                    self._slider_drag_range = (slider_min, slider_max)
                else:
                    slider_min, slider_max = self._slider_drag_range
                self._set_slider_position(value, slider_min, slider_max)
            self._slider_updating = False
            return

        self.current_param_group.setTitle(f"Parameter: {param.name}")

        is_from_coord: bool = str(param.name) in self._params_from_coord

        if param.expr:
            self._show_slider_message(f"expr: {param.expr}")
            self._set_slider_values(value, None, None, None)
            return
        if not np.isfinite(value):
            self._show_slider_message(
                f"value: {_ParameterTableModel._format_value(value)}"
            )
            return

        self.expr_label.setText("")
        self._set_slider_enabled(not is_from_coord)
        self._set_slider_widget_visibility(True)

        slider_min, slider_max, width = self._slider_range(value, param)
        self._set_slider_values(value, width, slider_min, slider_max)
        self.param_value_spin.setReadOnly(is_from_coord)

        with QtCore.QSignalBlocker(self.param_mode_combo):
            if is_from_coord:
                k = self._params_from_coord[str(param.name)]
                self.param_mode_combo.setCurrentText(f"Take from '{k}'")
            else:
                self.param_mode_combo.setCurrentText("Manual")

    def _slider_range(
        self, value: float, param: lmfit.Parameter
    ) -> tuple[float, float, float]:
        width = self._slider_widths.get(param.name)
        if width is None or not np.isfinite(width) or width <= 0:
            if np.isfinite(param.min) and np.isfinite(param.max):
                width = float(param.max - param.min)
            else:
                width = float(self._default_slider_width(value))
            self._slider_widths[param.name] = width
        half_span = width / 2.0
        vmin = float(value - half_span)
        vmax = float(value + half_span)
        if np.isfinite(param.min):
            vmin = max(vmin, float(param.min))
        if np.isfinite(param.max):
            vmax = min(vmax, float(param.max))
        if vmin > vmax:
            vmin, vmax = vmax, vmin
        return vmin, vmax, width

    def _default_slider_width(self, value: float) -> float:
        y_std = float(np.nanstd(self._fit_data().values))
        x_std = float(np.nanstd(self._x_values()))
        base = max(y_std, x_std, 1.0)
        if np.isfinite(value):
            base = max(base, abs(value) * 0.5, 1.0)
        return base * 0.05

    def _set_slider_values(
        self,
        value: float,
        width: float | None,
        slider_min: float | None,
        slider_max: float | None,
    ) -> None:
        if not np.isfinite(value):
            return
        self._slider_updating = True
        try:
            if width is not None and np.isfinite(width):
                self.slider_width_spin.setValue(width)
            if slider_min is not None and slider_max is not None:
                if slider_min > slider_max:
                    slider_min, slider_max = slider_max, slider_min
                self._set_slider_position(value, slider_min, slider_max)
            self.param_value_spin.setValue(value)
        finally:
            self._slider_updating = False

    def _set_slider_position(self, value: float, vmin: float, vmax: float) -> None:
        if not np.isfinite(vmin) or not np.isfinite(vmax) or not np.isfinite(value):
            self.param_value_slider.setEnabled(False)
            return
        if vmax <= vmin:
            self.param_value_slider.setEnabled(False)
            return
        self.param_value_slider.setEnabled(
            not self.param_model._is_param_from_coord(self._get_current_param())
        )
        clamped = min(max(value, vmin), vmax)
        ratio = (clamped - vmin) / (vmax - vmin)
        self.param_value_slider.setValue(round(ratio * self._slider_steps))

    def _on_slider_moved(self, slider_value: int) -> None:
        if self._slider_updating or self._current_row is None:
            return
        param = self._get_current_param()
        if self._slider_dragging and self._slider_drag_range is not None:
            vmin, vmax = self._slider_drag_range
        else:
            vmin, vmax, _ = self._slider_range(self.param_value_spin.value(), param)
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            return
        if vmax <= vmin:
            return
        value = vmin + (vmax - vmin) * (slider_value / self._slider_steps)
        self._slider_updating = True
        with QtCore.QSignalBlocker(self.param_value_spin):
            self.param_value_spin.setValue(value)
        self._slider_updating = False
        self._update_param_value(value)

    def _on_slider_value_changed(self, value: float) -> None:
        if self._slider_updating or self._current_row is None:
            return
        if not np.isfinite(value):
            self.param_value_slider.setEnabled(False)
            return
        param = self._get_current_param()
        vmin, vmax, _ = self._slider_range(value, param)
        self._slider_updating = True
        with (
            QtCore.QSignalBlocker(self.param_value_spin),
            QtCore.QSignalBlocker(self.param_value_slider),
        ):
            self._set_slider_position(value, vmin, vmax)
        self._slider_updating = False
        self._update_param_value(value)

    def _on_slider_width_changed(self) -> None:
        if self._slider_updating or self._current_row is None:
            return
        param = self._get_current_param()
        width = self.slider_width_spin.value()
        if not np.isfinite(width) or width <= 0:
            return
        self._slider_widths[param.name] = width
        vmin, vmax, _ = self._slider_range(self.param_value_spin.value(), param)
        with (
            QtCore.QSignalBlocker(self.param_value_spin),
            QtCore.QSignalBlocker(self.param_value_slider),
        ):
            self._set_slider_position(self.param_value_spin.value(), vmin, vmax)
        self._slider_updating = False

    @QtCore.Slot()
    def _on_param_mode_changed(self) -> None:
        if self._current_row is None:
            return
        param = self._get_current_param()
        current_name = str(param.name)
        param_coord = typing.cast(
            "Hashable",
            self.param_mode_combo.currentData(role=QtCore.Qt.ItemDataRole.UserRole),
        )
        if param_coord == "__fixed":
            if current_name in self._params_from_coord:
                del self._params_from_coord[current_name]
            self._update_param_value(self._parameter_value(param))
        else:
            self._params_from_coord[current_name] = str(param_coord)
            self._update_param_value(float(self._data[param_coord].values))
            self._update_param_vary(False)

    def _update_param_value(self, value: float) -> None:
        if self._current_row is None:
            return
        index = self.param_model.index(self._current_row, 1)
        self.param_model.setData(index, value, QtCore.Qt.ItemDataRole.EditRole)

    def _update_param_vary(self, vary: bool) -> None:
        if self._current_row is None:
            return
        index = self.param_model.index(self._current_row, 5)
        self.param_model.setData(index, vary, QtCore.Qt.ItemDataRole.EditRole)

    def _on_slider_pressed(self) -> None:
        self._slider_dragging = True
        if self._current_row is None:
            self._slider_drag_range = None
            return
        param = self._get_current_param()
        vmin, vmax, _ = self._slider_range(self.param_value_spin.value(), param)
        self._slider_drag_range = (vmin, vmax)

    def _on_slider_released(self) -> None:
        self._slider_dragging = False
        self._slider_drag_range = None
        self._refresh_slider_from_model()

    def _set_fit_stats(
        self,
        result: lmfit.model.ModelResult | None,
        *,
        elapsed: float | None = None,
        emit_info: bool = True,
    ) -> None:
        if result is None:
            self.elapsed_value.setText("—")
            self._set_elapsed_status(None, timed_out=False)
            self.nfev_out_value.setText("—")
            self.redchi_value.setText("—")
            self.rsq_value.setText("—")
            self.aic_value.setText("—")
            self.bic_value.setText("—")
            if emit_info:
                self._emit_info_changed()
            return
        if elapsed is None:
            elapsed = float("nan")
        self._set_elapsed_status(elapsed, timed_out=False)
        nfev_text = str(result.nfev)
        if self.nfev_spin.value() > 0 and result.nfev >= self.nfev_spin.value():
            nfev_text = (
                f'<span style="color:{self.HIGHLIGHT_COLOR}; font-weight:600;">'
                f"{nfev_text}</span>"
            )
            self.nfev_out_label.setText(
                f'<span style="color:{self.HIGHLIGHT_COLOR}; font-weight:600;">'
                "nfev</span>"
            )
        else:
            self.nfev_out_label.setText("nfev")
        self.nfev_out_value.setText(nfev_text)
        self.redchi_value.setText(f"{result.redchi:.4g}")
        r_squared = result.rsquared if result.rsquared is not None else float("nan")
        self.rsq_value.setText(f"{r_squared:.4g}")
        self.aic_value.setText(f"{result.aic:.4g}")
        self.bic_value.setText(f"{result.bic:.4g}")
        if emit_info:
            self._emit_info_changed()

    def _set_elapsed_status(self, elapsed: float | None, timed_out: bool) -> None:
        if elapsed is None or not np.isfinite(elapsed):
            self.elapsed_value.setText("—")
        else:
            self.elapsed_value.setText(f"{elapsed:.2f} s")
        if timed_out:
            self.elapsed_label.setText(
                f'<span style="color:{self.HIGHLIGHT_COLOR}; font-weight:600;">'
                "Elapsed</span>"
            )
            self.elapsed_value.setText(
                f'<span style="color:{self.HIGHLIGHT_COLOR}; font-weight:600;">'
                f"{elapsed:.2f} s</span>"
            )
        else:
            self.elapsed_label.setText("Elapsed")

    def _has_non_finite_params(self) -> bool:
        return any(
            not np.isfinite(self._parameter_value(param))
            for param in self._params.values()
        )

    def _mark_fit_stale(self, *, emit_info: bool = True) -> None:
        self._fit_is_current = False
        self.save_button.setEnabled(False)
        self.copy_button.setEnabled(False)
        self.add_to_figure_action.setEnabled(self.has_figure_fit_source())
        if emit_info:
            self._emit_info_changed()

    def _fit_configuration_changed(self, *_args: typing.Any) -> None:
        """Invalidate outcomes submitted for an older fit configuration."""
        self._fit_config_revision += 1
        thread = getattr(self, "_fit_thread", None)
        if thread is not None:
            thread.cancel()

    def _mark_fit_fresh(self, *, emit_info: bool = True) -> None:
        self._fit_is_current = True
        self.save_button.setEnabled(True)
        self.copy_button.setEnabled(True)
        self.add_to_figure_action.setEnabled(self.has_figure_fit_source())
        if emit_info:
            self._emit_info_changed()

    def validate_update_inputs(
        self, inputs: Mapping[str, xr.DataArray]
    ) -> Mapping[str, xr.DataArray]:
        data = erlab.interactive.utils.parse_data(inputs["data"])
        if data.ndim != 1:
            raise ValueError("`data` must be a 1D DataArray")
        return self._validate_weighting(data, inputs)

    def _validate_weighting(
        self, data: xr.DataArray, inputs: Mapping[str, xr.DataArray]
    ) -> Mapping[str, xr.DataArray]:
        if "weights" in inputs and "uncertainty" in inputs:
            raise ValueError("Choose either weights or uncertainty")
        if "uncertainty" in inputs:
            _validate_uncertainty_input(data, inputs["uncertainty"])
            return {"data": data, "uncertainty": inputs["uncertainty"]}
        if "weights" in inputs:
            _validate_weights_input(data, inputs["weights"])
            return {"data": data, "weights": inputs["weights"]}
        if (weights := self._direct_weights_for_persistence()) is not None:
            _validate_weights_input(data, weights)
        else:
            _validate_uncertainty_input(data, self.uncertainty)
        return {"data": data}

    def _cancel_background_work(self, *, timeout_ms: int) -> bool:
        if self._fit_thread is not None:
            self._fit_configuration_changed()
        return self._cancel_fit(wait=True, timeout_ms=timeout_ms)

    def _bind_calculation_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._data = inputs["data"]
        if "weights" in inputs:
            self._direct_weights = inputs["weights"]
            self._uncertainty = _uncertainty_from_weights(self._direct_weights)
        elif "uncertainty" in inputs:
            self._uncertainty = inputs["uncertainty"]

    def _restore_before_fit_change(self, status, geom):
        prior = self._data, self._uncertainty, self._direct_weights
        result, blob, fresh = (
            self._last_result_ds,
            self._serialized_fit_result_blob,
            self._fit_is_current,
        )

        def restore() -> None:
            self._install_fit_data(status, geom, *prior)
            self._serialized_fit_result_blob = blob
            if result is not None:
                self._apply_restored_fit_result(result, fit_is_current=fresh)

        return restore

    @classmethod
    def _refitted_parameters(cls, state, result, displayed=()):
        """Move controls that still show the previous fit. Preserve edited rows."""
        if result is None or result.fit is None:
            return
        rows = state.state2d
        indices = [0] if rows is None else result.fit[recorded_fit.ROW_INDEX].values
        for index, before, after in zip(
            indices,
            result.previous_params,
            result.fit.modelfit_results.values.flat,
            strict=True,
        ):
            if before is None:
                continue
            current = rows is None or index == rows.current_idx
            controls = state.params if current else rows.params_full[index]
            # Compare values, constraints and bounds, ignoring estimated errors.
            if controls is not None:
                values = [p[:7] for p in controls]
                if values != [p[:7] for p in cls._serialize_params(before)]:
                    if index >= len(displayed) or (prior := displayed[index]) is None:
                        continue
                    old = prior.modelfit_results.item().params
                    if values != [p[:7] for p in cls._serialize_params(old)]:
                        continue
            yield int(index), after.params

    @classmethod
    def _refitted_status(cls, state, updates):
        rows = state.state2d
        for index, fitted in updates:
            params = cls._serialize_params(fitted)
            if rows is None or index == rows.current_idx:
                state.params = params
            if rows is not None:
                rows.params_full[index] = params
        return state

    @classmethod
    def _updated_calculation_attrs(cls, attrs, calculation) -> None:
        super()._updated_calculation_attrs(attrs, calculation)
        status = cls.StateModel.model_validate_json(attrs["tool_state"])
        attrs["tool_state"] = cls._tool_state_json(
            cls._refitted_status(
                status, cls._refitted_parameters(status, calculation.result)
            ),
            set(cls._GRAPH_STATE_FIELDS),
        )

    def _use_graph_inputs(self, *, restored: bool) -> None:
        super()._use_graph_inputs(restored=restored)
        self._standalone_fits.clear()

    def _completed_fits(self) -> CompletedFits | None:
        curves = []
        for index, ds in enumerate(self._displayed_fits()):
            if ds is not None:
                curve = self._standalone_fits.get(index)
                if curve is None or not curve.matches(ds):
                    return None
                curves.append(curve)
        return CompletedFits(tuple(curves)) if curves else None

    def _displayed_fits(self):
        return (self._last_result_ds,)

    def _install_fit_parameters(self, updates) -> None:
        for _, fitted in updates:
            self._replace_current_params(fitted.copy())
            self.param_model.set_params(
                self._params, self._params_from_coord, emit_changed=False
            )
            self._refresh_slider_from_model()

    def _prepare_graph_view(self, calculation):
        result = calculation.result
        status = self._saved_tool_status()
        updates = tuple(
            self._refitted_parameters(status, result, self._displayed_fits())
        )
        if calculation.inputs_changed:
            status = self._refitted_status(status.model_copy(deep=True), updates)
            geom = self.saveGeometry()
        inputs = calculation.inputs
        blob = (
            None
            if result is None
            else calculation.report[self._PERSISTED_FIT_RESULT_VAR].values
        )

        def draw():
            if calculation.inputs_changed:
                self._install_fit_data(
                    status,
                    geom,
                    inputs["data"],
                    inputs.get("uncertainty"),
                    inputs.get("weights"),
                )
            elif result is not None:
                self._install_fit_parameters(updates)
            if result is None:
                self._clear_previous_fit()
            else:
                self._serialized_fit_result_blob = blob
                self._apply_restored_fit_result(result.fit, fit_is_current=False)
                if self._last_result_ds is not None and self._figure_fit_params_match(
                    self._last_result_ds, self._params
                ):
                    self._mark_fit_fresh()
                if self._last_result_ds is not None:
                    params = self._extract_fit_result(
                        self._last_result_ds
                    ).params.copy()
                    return functools.partial(self.sigFitFinished.emit, params)
            return None

        return draw

    def _install_fit_data(self, status, old_geom, data, uncertainty, weights) -> None:
        old_cw = self.centralWidget()
        if old_cw is not None:
            old_cw.setParent(None)
            old_cw.deleteLater()
        self._invalidate_fit_result_payload()
        self._reset_fit_state(
            data,
            self._model,
            self._params.copy(),
            uncertainty=uncertainty if weights is None else None,
            direct_weights=weights,
            data_name=self._data_name,
            model_name=self._model_name,
        )
        self._build_ui()
        with self._history_suppressed():
            self.tool_status = status
        self._write_history = True
        self._reset_history_stack()
        self.restoreGeometry(old_geom)

    def _clear_previous_fit(self) -> None:
        self._invalidate_fit_result_payload()
        self._last_result_ds = None
        self._set_fit_stats(None)
        self._update_fit_curve()
        self._mark_fit_stale()

    def _update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
        if self._fit_running():
            self._cancel_fit_for_state_change()
        refit = self._last_result_ds is not None and self._can_recalculate()
        status = self._saved_tool_status()
        old_geom = self.saveGeometry()
        if self._source_refreshing:
            self._retain_before_input_change(
                status,
                self._restore_before_fit_change(status, old_geom),
                current=self._fit_is_current,
            )
        self._install_fit_data(
            status,
            old_geom,
            inputs["data"],
            inputs.get("uncertainty", self._uncertainty),
            None
            if "uncertainty" in inputs
            else inputs.get("weights", self._direct_weights),
        )
        self._clear_previous_fit()
        self._notify_data_changed()

        if refit:
            if not self._run_fit():
                return not self._source_refreshing
            if self._source_refreshing:
                self._defer_source_refresh()
            return False
        return True

    def _show_warning(self, title: str, text: str) -> None:
        QtWidgets.QMessageBox.warning(self, title, text)

    def _show_invalid_parameter_bounds_warning(self, param_name: str) -> None:
        self._show_warning(
            "Invalid parameter bounds",
            f"Parameter '{param_name}' requires a lower bound below its upper bound.",
        )

    def _show_repaired_parameter_bounds_warning(self, param_names: list[str]) -> None:
        if not param_names:
            return
        unique_names = ", ".join(dict.fromkeys(param_names))
        self._show_warning(
            "Parameter bounds repaired",
            "Saved parameters with equal lower and upper bounds were restored as "
            f"fixed parameters: {unique_names}.",
        )

    def _show_error(
        self, title: str, text: str, detailed_text: str | None = None
    ) -> None:
        erlab.interactive.utils.MessageDialog.critical(
            self, title, text, detailed_text=detailed_text
        )

    def closeEvent(self, event: QtGui.QCloseEvent | None) -> None:
        if not self._cancel_fit(wait=True):
            logger.warning(
                "Fit worker did not stop within timeout; discarding its result"
            )
            thread = self._fit_thread
            if thread is not None:
                self._detach_fit_worker(thread)
        super().closeEvent(event)

    def _detach_fit_worker(self, thread: _FitWorker) -> None:
        """Discard callbacks while the application retains the worker payload."""
        if self._fit_thread is not thread:
            return
        self._forget_fit_worker(thread)
        self._fit_worker_registry.detach(thread)

    def _forget_fit_worker(self, thread: _FitWorker) -> None:
        """Remove one worker from this window without releasing its payload."""
        if self._fit_thread is not thread:
            return
        self._fit_thread = None
        self._fit_cancel_requested = False
        self._fit_worker_callbacks.pop(thread, None)

    def _cancel_fit_for_state_change(self) -> None:
        """Cancel an old-state fit and prevent its result from reaching new state."""
        thread = self._fit_thread
        if thread is not None:
            thread.cancel()
            self._detach_fit_worker(thread)
        self._fit_cancelled()

    def _cancel_fit(self, *, wait: bool = False, timeout_ms: int | None = 5000) -> bool:
        if self._input_owner is not None and self._source_refresh_deferred:
            self.abort_source_refresh()
            return True
        thread = self._fit_thread
        if thread is None:
            self._fit_cancel_requested = True
            self._fit_cancelled()
            self._fit_cancel_requested = False
            return True
        thread.cancel()
        self._fit_cancel_requested = True
        self.cancel_fit_button.setEnabled(False)
        self.cancel_fit_button.setText("Canceling...")
        if wait:
            timeout = None if timeout_ms is None else timeout_ms / 1000
            thread.join(timeout)
            finished = not thread.is_alive()
            if finished:
                self._finalize_fit_thread(thread)
            return finished
        return True
