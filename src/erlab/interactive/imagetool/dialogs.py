"""Dialogs for data manipulation found in the menu bar."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import math
import operator
import traceback
import typing
import weakref
from collections.abc import Callable, Mapping

import numpy as np
import numpy.typing as npt
import pyqtgraph as pg
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
from erlab._provenance import Follow, _kspace_memory
from erlab._provenance._code import (
    _REPLAY_FRAMEWORK_IMPORTS,
    _CodeAnalyzer,
    _provenance_value_code,
)
from erlab._provenance._model import (
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    compose_full_provenance,
    operations_expression_code,
    public_data,
    require_live_source_spec,
)
from erlab._provenance._operations import (
    SHIFT_MODES,
    AffineCoordOperation,
    AssignAttrsOperation,
    AssignCoord1DOperation,
    AssignCoordsOperation,
    AssignScalarCoordOperation,
    BoxcarFilterOperation,
    CoarsenOperation,
    CorrectWithEdgeOperation,
    DenoiseOperation,
    DivideByCoordOperation,
    DropScalarCoordsOperation,
    GaussianFilterOperation,
    ImageDerivativeOperation,
    InterpolationFromInputOperation,
    InterpolationOperation,
    IselOperation,
    KspaceConfigurationOperation,
    KspaceConvertOperation,
    KspaceInnerPotentialOperation,
    KspaceSetNormalOperation,
    KspaceWorkFunctionOperation,
    LeadingEdgeOperation,
    MaskWithPolygonOperation,
    NormalizeOperation,
    QSelAggregationOperation,
    QSelOperation,
    RemoveMeshOperation,
    RenameDimsCoordsOperation,
    RotateOperation,
    SelOperation,
    ShiftFromInputOperation,
    ShiftMode,
    ShiftOperation,
    SliceAlongPathOperation,
    SortByOperation,
    SqueezeOperation,
    SwapDimsOperation,
    SymmetrizeNfoldOperation,
    SymmetrizeOperation,
    ThinOperation,
    UniformInterpolationOperation,
)
from erlab.interactive.imagetool import _kspace_conversion
from erlab.interactive.imagetool._dialog_widgets import (
    CoordinateEditorWidget,
    CoordinateGridWidget,
    KspaceInputCoordinatesControl,
    prompt_kspace_input_coordinates,
)
from erlab.interactive.imagetool._provenance._trust import (
    provenance_operation_requires_code_trust,
)
from erlab.interactive.imagetool.viewer_state import _child_colormap_kwargs

__all__ = [
    "AggregateDialog",
    "AssignAttrsDialog",
    "AssignCoordsDialog",
    "CoarsenDialog",
    "CropDialog",
    "CropToViewDialog",
    "DataFilterDialog",
    "DataTransformDialog",
    "DivideByCoordDialog",
    "EdgeCorrectionDialog",
    "GaussianFilterDialog",
    "InterpolationDialog",
    "KspaceConversionDialog",
    "LeadingEdgeDialog",
    "NormalizeDialog",
    "ROIMaskDialog",
    "ROIPathDialog",
    "RenameDimsCoordsDialog",
    "RotationDialog",
    "SelectionDialog",
    "ShiftDialog",
    "SortByDialog",
    "SqueezeDialog",
    "SwapDimsDialog",
    "SymmetrizeDialog",
    "SymmetrizeNfoldDialog",
    "ThinDialog",
]

if typing.TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Sequence

    from erlab._provenance._graph import DisplayFilter
    from erlab.interactive.imagetool.manager import ImageToolManager
    from erlab.interactive.imagetool.manager._wrapper import _ManagedWindowNode
    from erlab.interactive.imagetool.plot_items import ItoolPolyLineROI
    from erlab.interactive.imagetool.slicer import ArraySlicer
    from erlab.interactive.imagetool.viewer import ImageSlicerArea

_GAUSSIAN_FWHM_FACTOR: float = 2 * math.sqrt(2 * math.log(2))


def _show_warning_with_traceback(
    parent: QtWidgets.QWidget,
    title: str,
    text: str,
) -> None:
    erlab.interactive.utils.MessageDialog(
        parent,
        title=title,
        text=text,
        detailed_text=erlab.interactive.utils._format_traceback(traceback.format_exc()),
        buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
        icon_pixmap=QtWidgets.QStyle.StandardPixmap.SP_MessageBoxWarning,
    ).exec()


def _set_combo_data(combo: QtWidgets.QComboBox, value: typing.Any) -> bool:
    index = combo.findData(value, QtCore.Qt.ItemDataRole.UserRole)
    if index < 0:
        return False
    combo.setCurrentIndex(index)
    return True


def _set_combo_text(combo: QtWidgets.QComboBox, value: str) -> bool:
    index = combo.findText(value)
    if index < 0:
        return False
    combo.setCurrentIndex(index)
    return True


def _set_spin_value(
    spin: (
        QtWidgets.QSpinBox
        | QtWidgets.QDoubleSpinBox
        | erlab.interactive.utils.BetterSpinBox
    ),
    value: float,
    *,
    label: str,
) -> None:
    """Restore a spin value without silently clamping the operation model."""
    if not spin.minimum() <= value <= spin.maximum():
        raise ValueError(f"{label} {value!r} is outside the editor range")
    if isinstance(spin, QtWidgets.QSpinBox):
        spin.setValue(int(value))
    else:
        spin.setValue(float(value))


_AGGREGATION_REDUCERS: dict[str, str] = {
    "mean": "Mean",
    "min": "Minimum",
    "max": "Maximum",
    "sum": "Sum",
}


def _populate_reducer_combo(combo: QtWidgets.QComboBox) -> None:
    for reducer, label in _AGGREGATION_REDUCERS.items():
        combo.addItem(label, userData=reducer)


def _current_reducer(
    combo: QtWidgets.QComboBox,
) -> typing.Literal["mean", "min", "max", "sum"]:
    return typing.cast(
        "typing.Literal['mean', 'min', 'max', 'sum']",
        combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
    )


class _ScalarSelectionControls:
    """Reusable widgets for selecting one scalar value along a dimension."""

    def __init__(
        self,
        data: xr.DataArray,
        dim: Hashable,
        axis: int,
        *,
        object_name_prefix: str,
        current_index: int | None = None,
        bin_value: float | None = None,
        is_binned: bool = False,
        include_width: bool = True,
        default_method: typing.Literal["qsel", "sel", "isel"] = "qsel",
    ) -> None:
        self.dim = dim
        self.axis = axis
        self._include_width = include_width

        dim_size = data.sizes[dim]
        index_minimum = -dim_size if dim_size > 0 else 0
        coord = np.asarray(data[dim].values)
        try:
            coord_float = np.asarray(coord, dtype=float)
        except (TypeError, ValueError):
            coord_float = np.arange(dim_size, dtype=float)
            self._has_numeric_coord = False
        else:
            self._has_numeric_coord = True
        if coord_float.size == 0:
            coord_float = np.array([0.0])

        self.coord = coord_float
        self.coord_ascending = bool(coord_float[0] <= coord_float[-1])
        if current_index is None:
            current_index = dim_size // 2
        current_index = max(0, min(int(current_index), max(dim_size - 1, 0)))
        current_value = float(coord_float[current_index])

        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.setObjectName(f"{object_name_prefix}_method_{axis}")
        self.method_combo.setToolTip(
            "Choose how this dimension is selected: qsel selects the nearest "
            "coordinate value, sel uses coordinate labels, and isel uses "
            "integer indices."
        )
        if self._has_numeric_coord:
            for method in ("qsel", "sel", "isel"):
                self.method_combo.addItem(method, method)
        else:
            self.method_combo.addItem("isel", "isel")
            self.method_combo.setToolTip(
                "This coordinate is not numeric, so scalar selection uses integer "
                "indices."
            )
        _set_combo_data(self.method_combo, default_method)

        self.index_spin = erlab.interactive.utils.BetterSpinBox(
            integer=True,
            compact=False,
            minimum=index_minimum,
            maximum=max(dim_size - 1, 0),
            value=current_index,
        )
        self.index_spin.setObjectName(f"{object_name_prefix}_index_{axis}")

        self.value_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False,
            decimals=6,
            exact_float=True,
            significant=True,
            minimum=float(np.nanmin(coord_float)),
            maximum=float(np.nanmax(coord_float)),
            value=current_value,
        )
        self.value_spin.setObjectName(f"{object_name_prefix}_value_{axis}")

        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self.value_spin)
        self.stack.addWidget(self.index_spin)

        self.width_widget = QtWidgets.QWidget()
        self.width_widget.setToolTip(
            "For point qsel selections, include nearby coordinate values within "
            "this width."
        )
        width_layout = QtWidgets.QHBoxLayout(self.width_widget)
        width_layout.setContentsMargins(0, 0, 0, 0)
        width_layout.setSpacing(3)
        self.width_check = QtWidgets.QCheckBox()
        self.width_check.setObjectName(f"{object_name_prefix}_width_enabled_{axis}")
        self.width_check.setToolTip(self.width_widget.toolTip())
        self.width_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False,
            decimals=6,
            exact_float=True,
            significant=True,
            minimum=0.0,
            value=0.0 if bin_value is None else float(bin_value),
        )
        self.width_spin.setObjectName(f"{object_name_prefix}_width_{axis}")
        self.width_spin.setToolTip(self.width_widget.toolTip())
        self.width_check.setChecked(is_binned and bin_value is not None)
        width_layout.addWidget(self.width_check)
        width_layout.addWidget(self.width_spin)
        self.width_widget.setVisible(include_width)

        self.method_combo.currentIndexChanged.connect(self.sync_widgets)
        self.width_check.toggled.connect(self.sync_widgets)
        self.sync_widgets()

    @property
    def method(self) -> typing.Literal["qsel", "sel", "isel"]:
        return typing.cast(
            "typing.Literal['qsel', 'sel', 'isel']",
            self.method_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    def connect_changed(self, slot: Callable[..., object]) -> None:
        self.method_combo.currentIndexChanged.connect(slot)
        self.index_spin.valueChanged.connect(slot)
        self.value_spin.valueChanged.connect(slot)
        self.width_check.toggled.connect(slot)
        self.width_spin.valueChanged.connect(slot)

    def sync_widgets(self) -> None:
        is_index = self.method == "isel"
        is_qsel = self.method == "qsel"
        self.stack.setCurrentIndex(1 if is_index else 0)
        self.width_widget.setEnabled(self._include_width and is_qsel)
        self.width_spin.setEnabled(
            self._include_width and is_qsel and self.width_check.isChecked()
        )

    def indexer(self) -> tuple[Hashable, typing.Any]:
        if self.method == "isel":
            return self.dim, int(self.index_spin.value())
        return self.dim, float(self.value_spin.value())

    def qsel_width_indexer(self) -> tuple[str, float] | None:
        if (
            not self._include_width
            or self.method != "qsel"
            or not self.width_check.isChecked()
        ):
            return None
        width = float(self.width_spin.value())
        if not np.isfinite(width) or width <= 0.0:
            return None
        return f"{self.dim}_width", width


class _DataManipulationDialog(QtWidgets.QDialog):
    """Parent class for a dialog that manipulates data.

    In practice, use child classes `DataTransformDialog` and `DataFilterDialog`.
    """

    whatsthis: str | None = None
    """The whatsthis text for the dialog window."""

    title: str | None = None
    """The title of the dialog window."""

    enable_copy: bool = False
    """Whether to show a button to copy the code to the clipboard.

    If True, the button will be shown in the dialog box. The `make_code` method must be
    overridden to provide the code to be copied.
    """

    operation_types: typing.ClassVar[
        tuple[
            type[ToolProvenanceOperation],
            ...,
        ]
    ] = ()
    """Operation classes this dialog owns for provenance editor registration."""

    batch_operation_types: typing.ClassVar[
        tuple[
            type[ToolProvenanceOperation],
            ...,
        ]
        | None
    ] = None
    """Operation classes accepted from this dialog during batch processing."""

    _sigCodeCopied = QtCore.Signal(str)

    def __init__(
        self,
        slicer_area: ImageSlicerArea | None,
        *,
        batch_manager: ImageToolManager | None = None,
        provenance_edit_mode: bool = False,
        dialog_parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(slicer_area if dialog_parent is None else dialog_parent)
        if self.title is not None:
            self.setWindowTitle(self.title)

        self._slicer_area: Callable[[], ImageSlicerArea | None]
        self.slicer_area = slicer_area
        self._provenance_edit_mode = provenance_edit_mode
        self._batch_manager = (
            None if batch_manager is None else weakref.ref(batch_manager)
        )

        self._layout = QtWidgets.QFormLayout()
        self.setLayout(self._layout)

        if self.whatsthis is not None:
            self.setWhatsThis(self.whatsthis)
            self.setWindowFlags(
                self.windowFlags() | QtCore.Qt.WindowType.WindowContextHelpButtonHint
            )

        self.buttonBox = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        if self.enable_copy:
            self.copy_button = QtWidgets.QPushButton("Copy Code")
            self.copy_button.clicked.connect(self._copy)
            self.buttonBox.addButton(
                self.copy_button, QtWidgets.QDialogButtonBox.ButtonRole.ActionRole
            )

        self.setup_widgets()

        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        self.layout_.addRow(self.buttonBox)

    @property
    def layout_(self) -> QtWidgets.QFormLayout:
        return self._layout

    @property
    def slicer_area(self) -> ImageSlicerArea:
        slicer_area = self._slicer_area()
        if slicer_area:
            return slicer_area
        raise LookupError("Parent was destroyed")

    @slicer_area.setter
    def slicer_area(self, value: ImageSlicerArea | None) -> None:
        if value is None:
            self._slicer_area = lambda: None
            return
        self._slicer_area = weakref.ref(value)

    @property
    def data(self) -> xr.DataArray:
        return self.slicer_area.displayed_data

    @property
    def array_slicer(self) -> ArraySlicer:
        return self.slicer_area.array_slicer

    @property
    def batch_manager(self) -> ImageToolManager | None:
        if self._batch_manager is None:
            return None
        return self._batch_manager()

    @property
    def is_batch_mode(self) -> bool:
        return self.batch_manager is not None

    @property
    def is_provenance_edit_mode(self) -> bool:
        return self._provenance_edit_mode

    def provenance_edit_operations(
        self,
    ) -> list[ToolProvenanceOperation]:
        raise NotImplementedError

    @QtCore.Slot()
    def _accept_provenance_edit(self) -> None:
        try:
            if not self.provenance_edit_operations():
                QtWidgets.QMessageBox.warning(
                    self,
                    "No Operation",
                    "Select at least one operation before applying.",
                )
                return
        except Exception:
            erlab.interactive.utils.MessageDialog.critical(
                self, "Error", "An error occurred while editing provenance."
            )
            return
        super().accept()

    @QtCore.Slot()
    def accept(self) -> None:
        if self.is_provenance_edit_mode:
            self._accept_provenance_edit()
            return
        super().accept()

    @QtCore.Slot()
    def _copy(self) -> None:
        code = self.make_code()
        if code:
            self._sigCodeCopied.emit(erlab.interactive.utils.copy_to_clipboard(code))
        else:
            QtWidgets.QMessageBox.warning(
                self, "Nothing to Copy", "Generated code is empty."
            )

    def _validate(self) -> QtWidgets.QDialog.DialogCode:
        """Run checks before opening the dialog.

        Reimplement this method in subclasses to perform checks before showing the
        dialog.

        Returns
        -------
        QDialog.DialogCode
            Anything other than `QDialog.DialogCode.Accepted` will prevent the dialog
            from showing.
        """
        return QtWidgets.QDialog.DialogCode.Accepted

    def show(self) -> None:
        """Run checks and (asynchronously) open the dialog if they pass.

        If checks fail, the dialog is never shown; reject() is scheduled so that
        finished(Rejected) still fires (allowing uniform handling).
        """
        code = self._validate()
        if code != QtWidgets.QDialog.DialogCode.Accepted:
            erlab.interactive.utils.single_shot(self, 0, self.reject)
            return
        super().show()

    def setup_widgets(self) -> None:
        # Overridden by subclasses
        pass

    def process_data(self, data: xr.DataArray) -> xr.DataArray:
        # Overridden by subclasses
        return data

    def make_code(self) -> str:
        # Overridden by subclasses
        return ""

    def _copy_data_name(self) -> str:
        slicer_area = self._slicer_area()
        if slicer_area is None:
            return "data"
        return slicer_area.watched_data_name or "data"


class DataTransformDialog(_DataManipulationDialog):
    """Parent class for implementing data changes that affect both shape and values.

    These changes are destructive and cannot be undone. The user can choose to open the
    transformed data in a new window or replace the current data.

    - Override method `setup_widgets` to add widgets to the dialog.

    - Override method `process_data` to implement the data transformation.

    - Override `source_transform_operation` or `source_operations` to generate
      operation-backed copy code, or override `make_code` only for non-operation code.

    - Override attribute `title` to set the title of the dialog window.

    - Override attribute `enable_copy` to show or hide the copy button.

    - Override attribute `keep_colors` and `keep_color_limits` to control which
      color-related settings are migrated when opening in a new window.

    """

    keep_colors: bool = True
    """Whether to keep the color settings when opening in a new window.

    If True, the same colormap and normalization is used in the new window.
    """

    keep_color_limits: bool = True
    """Whether to also keep manual color limits when opening in a new window."""

    copy_output_suffix: typing.ClassVar[str] = "_transformed"
    """Suffix for copied-code output variables when operations require statements."""

    _LAUNCH_MODES: typing.ClassVar[tuple[tuple[str, str, str], ...]] = (
        (
            "replace",
            "Replace Current",
            "Replace the data in this ImageTool and keep working in the same window.",
        ),
        (
            "detach",
            "Open Top-Level Window",
            "Create a separate top-level ImageTool.",
        ),
        (
            "nest",
            "Open Child Window",
            "Create a child ImageTool under this node and keep its derivation for "
            "later refreshes.",
        ),
    )

    _BATCH_LAUNCH_MODES: typing.ClassVar[tuple[tuple[str, str, str], ...]] = (
        (
            "replace",
            "Replace Selected",
            "Replace the data in each selected ImageTool.",
        ),
        (
            "nest",
            "Open Child Window Under Each",
            "Create one child ImageTool under each selected ImageTool.",
        ),
        (
            "detach",
            "Open Top-Level Copies",
            "Create one detached top-level ImageTool for each selected ImageTool.",
        ),
    )

    def __init__(
        self,
        slicer_area: ImageSlicerArea | None,
        *,
        batch_manager: ImageToolManager | None = None,
        provenance_edit_mode: bool = False,
        dialog_parent: QtWidgets.QWidget | None = None,
        provenance_edit_manager_target: (
            tuple[ImageToolManager, int | str] | None
        ) = None,
    ) -> None:
        self._provenance_edit_manager_target = provenance_edit_manager_target
        super().__init__(
            slicer_area,
            batch_manager=batch_manager,
            provenance_edit_mode=provenance_edit_mode,
            dialog_parent=dialog_parent,
        )
        if self.is_provenance_edit_mode:
            return
        self.launch_mode_combo = QtWidgets.QComboBox()
        for value, label, tooltip in self._available_launch_modes():
            self.launch_mode_combo.addItem(label, userData=value)
            idx = self.launch_mode_combo.count() - 1
            self.launch_mode_combo.setItemData(
                idx, tooltip, QtCore.Qt.ItemDataRole.ToolTipRole
            )
        self.launch_mode_combo.setCurrentIndex(
            self.launch_mode_combo.findData(
                self._default_launch_mode(), QtCore.Qt.ItemDataRole.UserRole
            )
        )
        self.launch_mode_combo.currentIndexChanged.connect(
            self._sync_launch_mode_tooltip
        )
        self._sync_launch_mode_tooltip()
        self.layout_.insertRow(-1, "Result Placement", self.launch_mode_combo)

    @property
    def launch_mode(self) -> typing.Literal["replace", "detach", "nest"]:
        return typing.cast(
            "typing.Literal['replace', 'detach', 'nest']",
            self.launch_mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    def _available_launch_modes(self) -> tuple[tuple[str, str, str], ...]:
        if self.is_batch_mode:
            return self._BATCH_LAUNCH_MODES
        if self._manager_target()[1] is not None:
            return self._LAUNCH_MODES
        return tuple(mode for mode in self._LAUNCH_MODES if mode[0] != "nest")

    def _default_launch_mode(self) -> typing.Literal["replace", "detach", "nest"]:
        if self.is_batch_mode:
            return "replace"
        if any(mode[0] == "nest" for mode in self._available_launch_modes()):
            return "replace"
        return "detach"

    @QtCore.Slot()
    @QtCore.Slot(int)
    def _sync_launch_mode_tooltip(self, index: int | None = None) -> None:
        if index is None:
            index = self.launch_mode_combo.currentIndex()
        self.launch_mode_combo.setToolTip(
            str(
                self.launch_mode_combo.itemData(
                    index, QtCore.Qt.ItemDataRole.ToolTipRole
                )
                or ""
            )
        )

    def source_operations(
        self,
    ) -> list[ToolProvenanceOperation]:
        operation = self.source_transform_operation()
        return [] if operation is None else [operation]

    def provenance_edit_operations(
        self,
    ) -> list[ToolProvenanceOperation]:
        return self.source_operations()

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation | None:
        return None

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        """Restore widgets from a transform operation when supported."""
        del operation

    grouped_operation_only: typing.ClassVar[bool] = False
    """Whether this dialog only edits matched operation groups."""

    operation_group_kind: typing.ClassVar[str | None] = None
    """Optional operation-group kind this dialog edits as one unit."""

    @classmethod
    def operation_group_for_edit(
        cls,
        operations: Sequence[ToolProvenanceOperation],
        operation_index: int,
    ) -> tuple[int, int] | None:
        """Return the operation range edited together with ``operation_index``."""
        del operations, operation_index
        return None

    def restore_transform_operations(
        self,
        operations: Sequence[ToolProvenanceOperation],
    ) -> None:
        """Restore widgets from one or more transform operations."""
        if len(operations) != 1:
            raise ValueError("This dialog can only restore one provenance operation")
        self.restore_transform_operation(operations[0])

    def focus_operation_group_control(self, focus: str | None) -> None:
        """Focus a control associated with a grouped operation row."""
        del focus

    def source_spec_for_data(
        self,
        data: xr.DataArray,
    ) -> ToolProvenanceSpec:
        del data
        return public_data(*self.source_operations())

    def source_spec(self) -> ToolProvenanceSpec:
        return self.source_spec_for_data(self.data)

    def _detached_provenance_spec(
        self,
        parent_provenance: ToolProvenanceSpec | None,
        source_spec: ToolProvenanceSpec,
    ) -> ToolProvenanceSpec:
        return self._compose_transform_provenance(
            parent_provenance,
            source_spec,
        )

    @staticmethod
    def _compose_transform_provenance(
        base_spec: ToolProvenanceSpec | None,
        source_spec: ToolProvenanceSpec,
    ) -> ToolProvenanceSpec:
        if base_spec is None:
            return source_spec
        with contextlib.suppress(TypeError):
            live_parent = require_live_source_spec(base_spec)
            if live_parent is not None:
                return live_parent.append_replacement_operations(
                    *source_spec.operations
                )
        composed = compose_full_provenance(
            base_spec,
            source_spec,
        )
        if composed is None:
            raise RuntimeError("Could not compose ImageTool transform provenance.")
        return composed

    def _compose_replace_source_spec(
        self,
        existing_spec: ToolProvenanceSpec,
    ) -> ToolProvenanceSpec:
        return self._compose_transform_provenance(
            existing_spec,
            self.source_spec(),
        )

    def _rewrite_target_provenance(
        self,
        target: int | str,
        fallback_spec: ToolProvenanceSpec | None,
    ) -> bool:
        manager, _ = self._manager_target()
        if manager is None:
            return False
        node = manager._node_for_target(target)
        source_spec = node.displayed_source_spec
        if source_spec is not None:
            node.set_source_binding(
                self._compose_replace_source_spec(source_spec),
                auto_update=node.source_auto_update,
                state=node.source_state,
            )
            return True
        displayed_provenance = node.displayed_provenance_spec
        replay_source_data = node.resolved_replay_source_data()
        if displayed_provenance is not None:
            node.set_detached_provenance(
                node.normalize_detached_transform_provenance(
                    self._compose_replace_source_spec(displayed_provenance)
                ),
                replay_source_data=replay_source_data,
            )
            return True
        if fallback_spec is not None:
            node.set_detached_provenance(
                node.normalize_detached_transform_provenance(fallback_spec),
                replay_source_data=replay_source_data,
            )
            return True
        return False

    def _set_current_tool_provenance(
        self,
        provenance_spec: ToolProvenanceSpec | None,
    ) -> None:
        window = self.slicer_area.window()
        if hasattr(window, "set_provenance_spec"):
            typing.cast("typing.Any", window).set_provenance_spec(provenance_spec)

    def process_data(self, data: xr.DataArray) -> xr.DataArray:
        for operation in self.source_operations():
            data = operation.apply(data)
        return data

    def preflight_data(self, data: xr.DataArray) -> None:
        """Validate a target before processing it."""
        del data

    def _handle_process_error(self, exc: BaseException) -> bool:
        """Handle a transform error before the generic error dialog is shown."""
        del exc
        return False

    def _copy_code_for_operations(
        self,
        operations: Sequence[ToolProvenanceOperation],
        input_name: str,
    ) -> str:
        if not any(operation.statement_mutates_input for operation in operations):
            try:
                return operations_expression_code(
                    operations,
                    input_name,
                )
            except NotImplementedError:
                if len(operations) != 1:
                    raise
                operation = operations[0]
                output_name = (
                    operation.preferred_replay_output_name()
                    or f"{input_name}{self.copy_output_suffix}"
                )
                return operation.replay_code(
                    input_name,
                    output_name=output_name,
                )

        if (
            input_name in _REPLAY_FRAMEWORK_IMPORTS
            or not erlab.utils.misc._is_valid_identifier(input_name)
        ):
            input_name = "data"
        output_name = f"{input_name}{self.copy_output_suffix}"
        current_name = input_name
        lines: list[str] = []
        for operation in operations:
            if operation.statement_mutates_input:
                lines.append(
                    operation.replay_code(current_name, output_name=current_name)
                )
                continue
            lines.append(
                operation.replay_code(
                    current_name,
                    output_name=output_name,
                )
            )
            current_name = output_name
        code = "\n".join(lines)
        if len(operations) == 1:
            return code
        # A conversion can include coordinate assignments before a metadata edit.
        required = _CodeAnalyzer()(code).incoming_reads
        imports = [
            line for name, line in _REPLAY_FRAMEWORK_IMPORTS.items() if name in required
        ]
        return "\n".join([*imports, code])

    def make_code(self) -> str:
        try:
            return self._copy_code_for_operations(
                self.source_operations(),
                self._copy_data_name(),
            )
        except Exception:
            return ""

    def _itool_kwargs(
        self,
        processed,
        slicer_area: ImageSlicerArea | None = None,
    ) -> dict[str, typing.Any]:
        itool_kw: dict[str, typing.Any] = {
            "data": processed,
            "execute": False,
        }

        if slicer_area is None:
            slicer_area = self.slicer_area
        itool_kw["options_model"] = getattr(slicer_area, "_options_model", None)

        if self.keep_colors:
            itool_kw.update(
                _child_colormap_kwargs(
                    slicer_area.colormap_properties, keep_limits=self.keep_color_limits
                )
            )
        return itool_kw

    def _manager_target(
        self,
    ) -> tuple[
        erlab.interactive.imagetool.manager.ImageToolManager | None,
        int | str | None,
    ]:
        if self._provenance_edit_manager_target is not None:
            return self._provenance_edit_manager_target
        manager = self.slicer_area._manager_instance
        if manager is None:
            return None, None
        return manager, manager.target_from_slicer_area(self.slicer_area)

    def _manager_target_for_nest(
        self,
    ) -> tuple[erlab.interactive.imagetool.manager.ImageToolManager, int | str]:
        manager, target = self._manager_target()
        if manager is None or target is None:
            raise RuntimeError(
                "Open Child Window is only available for manager-backed ImageTools"
            )
        return manager, target

    # A dialog that combines steps can name the whole result, e.g. Crop.
    _graph_output_name: typing.ClassVar[str | None] = None

    @property
    def graph_output_name(self) -> str | None:
        """Name the result selected for this submission."""
        if self._graph_output_name is None and len(self.operation_types) == 1:
            return self.operation_types[0].history_output_name
        return self._graph_output_name

    def _make_transform_window(
        self,
        result: xr.DataArray,
        *,
        slicer_area: ImageSlicerArea | None = None,
    ) -> erlab.interactive.imagetool.ImageTool:
        tool = erlab.interactive.itool(
            manager=False,
            _in_manager=True,
            _defer_initial_update=False,
            auto_compute=False,
            **self._itool_kwargs(result, slicer_area),
        )
        if tool is None:
            raise RuntimeError("Could not create the transformed ImageTool.")
        return typing.cast("erlab.interactive.imagetool.ImageTool", tool)

    def _submit_transform(
        self,
        manager: ImageToolManager,
        operation: ToolProvenanceOperation,
        *following: ToolProvenanceOperation,
        data: Follow,
        output_name: str,
        **inputs: Follow,
    ) -> None:
        manager._operations.submit(
            operation,
            {"data": data, **inputs},
            then=following,
            placement=self.launch_mode,
            destination=None if self.launch_mode == "detach" else data.entry_id,
            make_window=self._make_transform_window,
            output_name=output_name,
        )

    @QtCore.Slot()
    def accept(self) -> None:
        if self.is_provenance_edit_mode:
            super().accept()
            return

        manager = self.batch_manager
        if manager is not None:
            try:
                if not manager.apply_batch_transform_dialog(self, self.launch_mode):
                    return
            except Exception:
                erlab.interactive.utils.MessageDialog.critical(
                    self, "Error", "An error occurred while processing data."
                )
                return
            super().accept()
            return

        try:
            input_data = self.data
            self.preflight_data(input_data)
            manager, target = self._manager_target()
            source_spec = None
            if manager is not None and target is not None:
                node = manager._node_for_target(target)
                replacing = self.launch_mode == "replace"
                # Replacing a legacy live child must extend its parent binding.
                # The graph currently sees only a checkpoint for that child.
                output_name = self.graph_output_name
                if output_name is not None and not (
                    replacing and node.has_source_binding
                ):
                    self._submit_transform(
                        manager,
                        *self.source_spec_for_data(input_data).operations,
                        data=Follow(node.uid, "displayed"),
                        output_name=output_name,
                    )
                    if replacing:
                        self.slicer_area.sigDataEdited.emit()
                    super().accept()
                    return

                if replacing and manager._operations.graph.has_recipe(node.uid):
                    source_spec = self.source_spec_for_data(input_data)
                    operations = source_spec.operations
                    if (
                        source_spec.kind == "public_data"
                        and operations
                        and all(
                            op.live_applicable
                            and not op.input_slots()
                            and not provenance_operation_requires_code_trust(op)
                            for op in operations
                        )
                    ):
                        manager._operations.graph.append_operations(
                            node.uid, operations, input_role="displayed"
                        )
                        self.slicer_area.sigDataEdited.emit()
                        super().accept()
                        return

            processed = self.process_data(input_data)
            if self.graph_output_name is None:
                processed = processed.rename(input_data.name)
            if source_spec is None:
                source_spec = self.source_spec()
            parent_provenance = self.slicer_area.displayed_provenance_spec()
            if manager is not None and target is not None:
                with contextlib.suppress(Exception):
                    parent_provenance = manager._node_for_target(
                        target
                    ).displayed_provenance_spec
            nested_provenance_spec = compose_full_provenance(
                parent_provenance,
                source_spec,
            )
            detached_provenance_spec = self._detached_provenance_spec(
                parent_provenance,
                source_spec,
            )

            if self.launch_mode == "replace":
                if (
                    manager is not None
                    and target is not None
                    and manager._is_imagetool_target(target)
                ):
                    manager._node_for_target(target).revision_id_for_role("source")
                    self._rewrite_target_provenance(
                        target,
                        detached_provenance_spec,
                    )
                else:
                    self._set_current_tool_provenance(detached_provenance_spec)
                self.slicer_area.replace_source_data(processed, emit_edited=True)
                if (
                    manager is not None
                    and target is not None
                    and manager._is_imagetool_target(target)
                ):
                    manager._node_for_target(target).revision_id_for_role("source")
            else:
                itool_kw = self._itool_kwargs(processed)
                if self.launch_mode == "nest":
                    manager, target = self._manager_target_for_nest()
                    tool = typing.cast(
                        "QtWidgets.QWidget | None",
                        erlab.interactive.itool(manager=False, **itool_kw),
                    )
                    if tool is not None:  # pragma: no branch
                        typing.cast(
                            "erlab.interactive.imagetool.ImageTool", tool
                        ).set_provenance_spec(nested_provenance_spec)
                        manager.add_imagetool_child(
                            typing.cast("erlab.interactive.imagetool.ImageTool", tool),
                            target,
                            source_spec=source_spec,
                        )
                else:
                    if manager is not None and self.slicer_area._in_manager:
                        tool = typing.cast(
                            "erlab.interactive.imagetool.ImageTool | None",
                            erlab.interactive.itool(manager=False, **itool_kw),
                        )
                        if tool is not None:  # pragma: no branch
                            if target is not None:
                                detached_provenance_spec = manager._node_for_target(
                                    target
                                ).normalize_detached_transform_provenance(
                                    detached_provenance_spec
                                )
                            tool.set_provenance_spec(detached_provenance_spec)
                            replay_source_data = self.data
                            if target is not None:
                                replay_source_data = manager._node_for_target(
                                    target
                                ).resolved_replay_source_data()
                            manager.add_imagetool(
                                tool,
                                activate=True,
                                provenance_spec=detached_provenance_spec,
                                replay_source_data=replay_source_data,
                            )
                    else:
                        tool = typing.cast(
                            "erlab.interactive.imagetool.ImageTool | None",
                            erlab.interactive.itool(**itool_kw),
                        )
                        if tool is not None:
                            tool.set_provenance_spec(
                                detached_provenance_spec,
                                _code_trust=typing.cast(
                                    "erlab.interactive.imagetool.ImageTool",
                                    self.slicer_area.window(),
                                )._provenance_code_trust_for_copy(),
                            )

            del processed

        except Exception as exc:
            if self._handle_process_error(exc):
                return
            erlab.interactive.utils.MessageDialog.critical(
                self, "Error", "An error occurred while processing data."
            )
            return

        super().accept()


class DataFilterDialog(_DataManipulationDialog):
    """Parent class for implementing data changes that only affects the appearance.

    These changes are not destructive and can be undone from the menu bar. Only one kind
    of filter can be applied at a time, and applying a new kind of filter will replace
    the previous one.

    - Override method `setup_widgets` to add widgets to the dialog.

    - Override `filter_operation` to generate operation-backed copy code and provenance
      for the displayed filtered data. Accepted filters must be operation-backed.

    - Override attribute `title` to set the title of the dialog window.

    - Override attribute `enable_copy` to show or hide the copy button.

    - Override attributes `enable_preview` to show or hide the preview button.

    """

    enable_preview: bool = True
    """Whether to show a preview button."""

    def __init__(
        self,
        slicer_area: ImageSlicerArea,
        *,
        batch_manager: ImageToolManager | None = None,
        provenance_edit_mode: bool = False,
        dialog_parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(
            slicer_area,
            batch_manager=batch_manager,
            provenance_edit_mode=provenance_edit_mode,
            dialog_parent=dialog_parent,
        )
        self._previewed: bool = False
        self._editing_filter: DisplayFilter | None = None
        self._starting_filter_revision = slicer_area.accepted_filter_revision
        self._starting_applied_func = slicer_area._applied_func

        if (
            self.enable_preview
            and not self.is_batch_mode
            and not self.is_provenance_edit_mode
        ):
            self.preview_button = QtWidgets.QPushButton("Preview")
            self.preview_button.clicked.connect(self._preview)
            self.buttonBox.addButton(
                self.preview_button, QtWidgets.QDialogButtonBox.ButtonRole.ActionRole
            )
        self._restore_current_filter_operation()

    def _restore_current_filter_operation(self) -> None:
        operation = self.slicer_area._accepted_filter_provenance_operation
        if operation is not None:
            self.restore_filter_operation(operation)

    def _restore_display_filter(self, view: DisplayFilter) -> None:
        """Edit an accepted view in its original calculation order."""
        self._editing_filter = view
        self.restore_filter_operation(view.operation)

    def restore_filter_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        """Restore widgets from an active filter operation when supported."""
        del operation

    def process_data(self, data: xr.DataArray) -> xr.DataArray:
        operation = self.filter_operation()
        return data if operation is None else operation.apply(data)

    def _apply_current_filter(self, *, preview: bool = False) -> None:
        if (
            type(self).filter_operation is DataFilterDialog.filter_operation
            and type(self).process_data is not DataFilterDialog.process_data
        ):
            raise NotImplementedError(
                "DataFilterDialog subclasses must implement filter_operation() "
                "to apply accepted filters."
            )
        operation = self.filter_operation()
        view = (
            dataclasses.replace(self._editing_filter, operation=operation)
            if self._editing_filter is not None and operation is not None
            else None
        )
        if preview:
            if view is None:
                self.slicer_area.apply_filter_operation(operation, preview=True)
            else:
                self.slicer_area._apply_recorded_filter(
                    view, update=True, emit_edited=False, preview=True
                )
            self._previewed = True
        else:
            self.slicer_area._accept_display_filter(
                view if view is not None else operation, reuse_preview=self._previewed
            )

    @QtCore.Slot()
    def _preview(self) -> None:
        try:
            self._apply_current_filter(preview=True)
        except Exception:
            erlab.interactive.utils.MessageDialog.critical(
                self, "Error", "Could not preview the display filter."
            )

    @QtCore.Slot()
    def reject(self) -> None:
        if self._previewed:
            area = self.slicer_area
            view = area._recorded_filter
            accepted = area._accepted_filter_data
            if view is not None and accepted is not None:
                area._apply_filter_result(accepted, view.apply, view=view)
            else:
                # A reset while the dialog was open supersedes the original view.
                area.apply_func(
                    self._starting_applied_func
                    if area.accepted_filter_revision == self._starting_filter_revision
                    else None,
                    preview=True,
                )
        super().reject()

    @QtCore.Slot()
    def accept(self) -> None:
        if self.is_provenance_edit_mode:
            super().accept()
            return

        manager = self.batch_manager
        if manager is not None:
            try:
                if not manager.apply_batch_filter_dialog(self):
                    return
            except Exception:
                erlab.interactive.utils.MessageDialog.critical(
                    self, "Error", "An error occurred while processing data."
                )
                return
            super().accept()
            return

        try:
            self._apply_current_filter()
        except Exception:
            erlab.interactive.utils.MessageDialog.critical(
                self, "Error", "An error occurred while processing data."
            )
            return
        super().accept()

    def filter_operation(
        self,
    ) -> ToolProvenanceOperation | None:
        return None

    def filter_operations(
        self,
    ) -> list[ToolProvenanceOperation]:
        operation = self.filter_operation()
        return [] if operation is None else [operation]

    def provenance_edit_operations(
        self,
    ) -> list[ToolProvenanceOperation]:
        return self.filter_operations()

    def make_code(self) -> str:
        try:
            return operations_expression_code(
                self.filter_operations(),
                self._copy_data_name(),
            )
        except Exception:
            return ""


class KspaceConversionDialog(DataTransformDialog):
    title = "Convert to kspace"
    _graph_output_name = "converted"
    enable_copy = True
    grouped_operation_only = True
    operation_group_kind = _kspace_conversion.KSPACE_CONVERSION_GROUP_KIND
    copy_output_suffix = "_kconv"
    operation_types = (
        KspaceConfigurationOperation,
        KspaceWorkFunctionOperation,
        KspaceInnerPotentialOperation,
        KspaceSetNormalOperation,
        KspaceConvertOperation,
    )
    batch_operation_types = (
        *operation_types,
        AssignAttrsOperation,
        AssignScalarCoordOperation,
    )

    _OFFSET_LABELS: typing.ClassVar[dict[str, str]] = {"V0": "V₀", "wf": "𝜙"}
    _OFFSET_UNITS: typing.ClassVar[dict[str, str]] = {"V0": " eV", "wf": " eV"}
    _NORMAL_EMISSION_LABELS: typing.ClassVar[dict[str, str]] = {
        "alpha": "𝛼",
        "beta": "𝛽",
    }

    @classmethod
    def operation_group_for_edit(
        cls,
        operations: Sequence[ToolProvenanceOperation],
        operation_index: int,
    ) -> tuple[int, int] | None:
        return _kspace_conversion.is_kspace_conversion_group(
            operations,
            operation_index,
        )

    def setup_widgets(self) -> None:
        self.setObjectName("kspaceConversionDialog")
        self._source_data = self.data
        self._compatible = bool(self._source_data.kspace._interactive_compatible)
        self._coordinate_preflight_cancelled = False
        self._input_coordinates_signal_connected = False
        self._control_data = self._source_data
        self._normal_delta: float | None = None
        self._fixed_angle_scales: tuple[float | None, float | None] = (None, None)
        self._source_configuration_missing = (
            _kspace_conversion.kspace_configuration(self._source_data) is None
        )

        if not self._compatible:
            self.layout_.addRow(
                QtWidgets.QLabel("Momentum conversion is not available for this data.")
            )
            return

        source_configuration = _kspace_conversion.kspace_configuration(
            self._source_data
        )
        if source_configuration is None:
            source_configuration = erlab.constants.AxesConfiguration.Type1
        self._source_configuration = int(source_configuration)
        self._source_configured_data = (
            _kspace_conversion.assign_kspace_configuration(
                self._source_data,
                source_configuration,
            )
            if self._source_configuration_missing
            else self._source_data
        )
        self.configuration_combo = QtWidgets.QComboBox()
        for configuration in erlab.constants.AxesConfiguration:
            self.configuration_combo.addItem(
                _kspace_conversion.configuration_text(configuration),
                int(configuration),
            )
        self.configuration_combo.currentIndexChanged.connect(
            self._handle_configuration_changed
        )
        self.layout_.addRow(self.configuration_combo)

        self._input_coordinates_widget = KspaceInputCoordinatesControl(
            self._source_configured_data,
            object_name_prefix="kspaceConversionInput",
            button_text="Edit coordinates…",
        )
        self.layout_.addRow(self._input_coordinates_widget)

        self.parameters_group = QtWidgets.QGroupBox("Parameters")
        self.parameters_group.setLayout(QtWidgets.QFormLayout())
        self.layout_.addRow(self.parameters_group)

        self.normal_emission_group = QtWidgets.QGroupBox("Normal Emission")
        self.normal_emission_group.setLayout(QtWidgets.QFormLayout())
        self.layout_.addRow(self.normal_emission_group)

        self.jacobian_check = QtWidgets.QCheckBox("Jacobian correction")
        self.jacobian_check.setObjectName("jacobian_check")
        self.jacobian_check.setToolTip(_kspace_conversion.JACOBIAN_CORRECTION_TOOLTIP)
        self.jacobian_check.toggled.connect(self._update_memory_estimate)
        self.layout_.addRow(self.jacobian_check)

        self.bounds_supergroup = QtWidgets.QGroupBox("Bounds")
        self.bounds_supergroup.setCheckable(True)
        self.bounds_supergroup.setChecked(False)
        self.bounds_supergroup.setLayout(QtWidgets.QFormLayout())
        self.bounds_supergroup.toggled.connect(self._update_memory_estimate)
        self.bounds_group = self.bounds_supergroup
        self.layout_.addRow(self.bounds_supergroup)

        self.resolution_supergroup = QtWidgets.QGroupBox("Resolution")
        self.resolution_supergroup.setCheckable(True)
        self.resolution_supergroup.setChecked(False)
        self.resolution_supergroup.setLayout(QtWidgets.QFormLayout())
        self.resolution_supergroup.toggled.connect(self._update_memory_estimate)
        self.resolution_group = self.resolution_supergroup
        self.layout_.addRow(self.resolution_supergroup)

        if self.is_provenance_edit_mode and (
            self._source_configuration_missing
            or not self._input_coordinates_widget.is_complete
        ):
            return
        preflight = prompt_kspace_input_coordinates(
            self._source_data,
            object_name_prefix="kspaceConversionInput",
            parent=self,
        )
        if preflight is None:
            self._coordinate_preflight_cancelled = True
            return
        source_configuration, input_values, edited_names = preflight
        self._source_configuration = int(source_configuration)
        if self._source_configuration_missing:
            self._source_configured_data = (
                _kspace_conversion.assign_kspace_configuration(
                    self._source_data,
                    source_configuration,
                )
            )
        self._input_coordinates_widget.set_data(
            self._source_configured_data,
            values=input_values,
            edited_names=edited_names,
        )
        self._input_coordinates_widget.valuesChanged.connect(
            self._input_coordinates_changed
        )
        self._input_coordinates_signal_connected = True

        self._set_control_configuration(
            self._source_configuration,
            input_values=input_values,
            edited_names=edited_names,
        )
        self._rebuild_kspace_controls()
        if not self._seed_from_newest_ktool():
            self._seed_from_current_view()

    @staticmethod
    def _clear_layout(layout: QtWidgets.QLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _set_configuration_combo(self, configuration: int) -> None:
        index = self.configuration_combo.findData(configuration)
        if index < 0:
            raise ValueError(f"Invalid kspace configuration: {configuration!r}")
        with QtCore.QSignalBlocker(self.configuration_combo):
            self.configuration_combo.setCurrentIndex(index)

    @property
    def current_configuration(self) -> erlab.constants.AxesConfiguration:
        value = self.configuration_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
        if value is None:
            return self._control_data.kspace.configuration
        return erlab.constants.AxesConfiguration(int(value))

    def _source_data_for_configuration(
        self,
        configuration: erlab.constants.AxesConfiguration | int,
    ) -> xr.DataArray:
        if int(configuration) == self._source_configuration:
            return self._source_configured_data
        return self._source_configured_data.kspace.as_configuration(configuration)

    def _set_control_configuration(
        self,
        configuration: int,
        *,
        input_values: Mapping[str, float | None] | None = None,
        edited_names: Iterable[str] = (),
    ) -> bool:
        previous_data = getattr(
            self,
            "_control_base_data",
            self._source_configured_data,
        )
        previous_values = self._input_coordinates_widget.values
        previous_edited_names = self._input_coordinates_widget.edited_names
        control_base_data = self._source_data_for_configuration(configuration)
        self._input_coordinates_widget.set_data(
            control_base_data,
            values=input_values,
            edited_names=edited_names,
        )
        if not self._input_coordinates_widget.is_complete:
            with QtCore.QSignalBlocker(self._input_coordinates_widget):
                accepted = self._input_coordinates_widget.edit_coordinates()
            if not accepted:
                self._input_coordinates_widget.set_data(
                    previous_data,
                    values=previous_values,
                    edited_names=previous_edited_names,
                )
                return False
        self._control_base_data = control_base_data
        self._control_data = _kspace_conversion.assign_kspace_input_coordinates(
            self._control_base_data,
            self._input_coordinates_widget.resolved_values,
        )
        self._set_configuration_combo(configuration)
        return True

    @QtCore.Slot(int)
    def _handle_configuration_changed(self, _index: int = -1) -> None:
        if not self._compatible:
            return
        normal = (
            self.normal_emission if hasattr(self, "_normal_emission_spins") else None
        )
        delta = self._normal_delta
        mapped_control_data = self._control_data.kspace.as_configuration(
            self.current_configuration
        )
        mapped_input_values = _kspace_conversion.kspace_input_coordinate_values(
            mapped_control_data
        )
        target_base_values = _kspace_conversion.kspace_input_coordinate_values(
            self._source_data_for_configuration(self.current_configuration)
        )
        edited_names = {
            name
            for name, value in mapped_input_values.items()
            if name in self._input_coordinates_widget.edited_names
            or (
                value is not None
                and (
                    (base_value := target_base_values[name]) is None
                    or not np.isclose(value, base_value)
                )
            )
        }
        if not self._set_control_configuration(
            int(self.current_configuration),
            input_values=mapped_input_values,
            edited_names=edited_names,
        ):
            self._set_configuration_combo(int(self._control_data.kspace.configuration))
            return
        self._rebuild_kspace_controls(
            initial_normal_emission=normal,
            initial_delta=delta,
        )

    @QtCore.Slot()
    def _input_coordinates_changed(self) -> None:
        self._control_data = _kspace_conversion.assign_kspace_input_coordinates(
            self._control_base_data,
            self._input_coordinates_widget.resolved_values,
        )
        self._update_memory_estimate()

    def _rebuild_kspace_controls(
        self,
        *,
        initial_normal_emission: tuple[float, float] | None = None,
        initial_delta: float | None = None,
    ) -> None:
        parameters_layout = typing.cast(
            "QtWidgets.QFormLayout", self.parameters_group.layout()
        )
        normal_emission_layout = typing.cast(
            "QtWidgets.QFormLayout", self.normal_emission_group.layout()
        )
        bounds_layout = typing.cast("QtWidgets.QFormLayout", self.bounds_group.layout())
        resolution_layout = typing.cast(
            "QtWidgets.QFormLayout", self.resolution_group.layout()
        )
        self._clear_layout(parameters_layout)
        self._clear_layout(normal_emission_layout)
        self._clear_layout(bounds_layout)
        self._clear_layout(resolution_layout)

        self.bounds_btn = QtWidgets.QPushButton("Calculate")
        self.bounds_btn.clicked.connect(self.calculate_bounds)
        self.res_btn = QtWidgets.QPushButton("Calculate")
        self.res_btn.clicked.connect(self.calculate_resolution)
        self.res_npts_check = QtWidgets.QCheckBox("From number of points")
        self.res_npts_check.toggled.connect(self.calculate_resolution)
        self.res_npts_check.toggled.connect(self._update_memory_estimate)

        self._offset_spins: dict[str, QtWidgets.QDoubleSpinBox] = {}
        if self._control_data.kspace._has_hv:
            v0_spin = QtWidgets.QDoubleSpinBox()
            v0_spin.setRange(0, 100)
            v0_spin.setSingleStep(1)
            v0_spin.setDecimals(1)
            v0_spin.setSuffix(self._OFFSET_UNITS["V0"])
            v0_spin.setToolTip("Inner potential of the sample.")
            v0_spin.setValue(
                _kspace_conversion.kspace_inner_potential(self._control_data)
            )
            v0_spin.valueChanged.connect(self._update_memory_estimate)
            self._offset_spins["V0"] = v0_spin
            parameters_layout.addRow(self._OFFSET_LABELS["V0"], v0_spin)

        wf_spin = QtWidgets.QDoubleSpinBox()
        wf_spin.setRange(0.0, 9.999)
        wf_spin.setSingleStep(0.01)
        wf_spin.setDecimals(4)
        wf_spin.setSuffix(self._OFFSET_UNITS["wf"])
        wf_spin.setToolTip("Analyzer work function in eV.")
        wf_spin.setValue(_kspace_conversion.kspace_work_function(self._control_data))
        wf_spin.valueChanged.connect(self._update_memory_estimate)
        self._offset_spins["wf"] = wf_spin
        parameters_layout.addRow(self._OFFSET_LABELS["wf"], wf_spin)

        self._normal_emission_spins: dict[str, QtWidgets.QDoubleSpinBox] = {}
        for axis, label in self._NORMAL_EMISSION_LABELS.items():
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(-360, 360)
            spin.setSingleStep(0.01)
            spin.setDecimals(3)
            spin.setSuffix("°")
            spin.setKeyboardTracking(False)
            spin.setToolTip("Angle corresponding to sample normal emission.")
            spin.valueChanged.connect(self._update_memory_estimate)
            self._normal_emission_spins[axis] = spin
            normal_emission_layout.addRow(label, spin)

        if initial_normal_emission is None:
            initial_normal_emission = self._normal_emission_from_data(
                self._control_data
            )
        if initial_delta is None:
            initial_delta = float(self._control_data.kspace.offsets["delta"])
        self._normal_delta = initial_delta
        self._set_normal_emission_spins(initial_normal_emission)

        self._bound_spins: dict[str, QtWidgets.QDoubleSpinBox] = {}
        self._resolution_spins: dict[str, QtWidgets.QDoubleSpinBox] = {}
        for axis in self._control_data.kspace.momentum_axes:
            for index in range(2):
                name = f"{axis}{index}"
                spin = QtWidgets.QDoubleSpinBox()
                if axis == "kz":
                    spin.setRange(0, 100)
                else:
                    spin.setRange(-10, 10)
                spin.setSingleStep(0.01)
                spin.setDecimals(4)
                spin.setSuffix(" Å⁻¹")
                spin.valueChanged.connect(self._update_memory_estimate)
                self._bound_spins[name] = spin
                bounds_layout.addRow(name, spin)

            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(0.0001, 10)
            spin.setSingleStep(0.001)
            spin.setDecimals(5)
            spin.setSuffix(" Å⁻¹")
            spin.valueChanged.connect(self._update_memory_estimate)
            self._resolution_spins[axis] = spin
            resolution_layout.addRow(axis, spin)

        bounds_layout.addRow(self.bounds_btn)
        resolution_layout.addRow(self.res_npts_check)
        resolution_layout.addRow(self.res_btn)
        self._memory_estimate_label = QtWidgets.QLabel()
        self._memory_estimate_label.setObjectName("kspaceConversionMemoryEstimate")
        self._memory_estimate_label.setMinimumWidth(0)
        self._memory_estimate_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Minimum,
        )
        self._memory_estimate_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop
        )
        self._memory_estimate_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._memory_estimate_label.setWordWrap(True)
        self._memory_estimate_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        resolution_layout.addRow(self._memory_estimate_label)
        self.calculate_bounds()
        self.calculate_resolution()
        self._update_memory_estimate()

    def _normal_emission_from_data(self, data: xr.DataArray) -> tuple[float, float]:
        return _kspace_conversion.normal_emission_angles(data, data.kspace.offsets)

    def _set_normal_emission_spins(self, values: tuple[float, float]) -> None:
        for axis, value in {"alpha": values[0], "beta": values[1]}.items():
            spin = self._normal_emission_spins[axis]
            with QtCore.QSignalBlocker(spin):
                spin.setValue(value)

    def _seed_from_current_view(self) -> None:
        initial_normal_emission, initial_delta = (
            _kspace_conversion.initial_normal_emission_from_slicer_area(
                self.slicer_area,
                configuration=self._control_data.kspace.configuration,
            )
        )
        if initial_normal_emission is not None:
            if initial_delta is None:
                initial_delta = float(self._control_data.kspace.offsets["delta"])
            self._normal_delta = initial_delta
            self._set_normal_emission_spins(initial_normal_emission)
            self.calculate_bounds()
            self.calculate_resolution()

    def _seed_from_newest_ktool(self) -> bool:
        ktool = self._newest_child_ktool()
        if ktool is None:
            return False
        configuration = int(ktool.current_configuration)
        self._set_control_configuration(
            configuration,
            input_values=ktool.input_coordinates,
            edited_names=ktool._input_coordinates_widget.edited_names,
        )
        self._control_data.kspace.angle_scales = ktool.data.kspace.angle_scales
        self._fixed_angle_scales = (
            ktool.data.kspace.alpha_scale,
            ktool.data.kspace.beta_scale,
        )
        self._rebuild_kspace_controls(
            initial_normal_emission=ktool._current_normal_emission_angles(),
            initial_delta=ktool.offset_dict["delta"],
        )

        self._offset_spins["wf"].setValue(ktool._work_function)
        if "V0" in self._offset_spins and ktool.data.kspace._has_hv:
            self._offset_spins["V0"].setValue(ktool._inner_potential)

        self.bounds_supergroup.setChecked(ktool.bounds_supergroup.isChecked())
        if ktool.bounds is not None:
            for axis, values in ktool.bounds.items():
                for index, value in enumerate(values):
                    name = f"{axis}{index}"
                    if name in self._bound_spins:
                        self._bound_spins[name].setValue(value)

        self.resolution_supergroup.setChecked(ktool.resolution_supergroup.isChecked())
        self.jacobian_check.setChecked(ktool.jacobian_check.isChecked())
        if ktool.resolution is not None:
            for axis, value in ktool.resolution.items():
                if axis in self._resolution_spins:
                    self._resolution_spins[axis].setValue(value)
        with QtCore.QSignalBlocker(self.res_npts_check):
            self.res_npts_check.setChecked(ktool.res_npts_check.isChecked())
        return True

    def _newest_child_ktool(self) -> typing.Any | None:
        from erlab.interactive.kspace import KspaceTool

        manager = self.slicer_area._manager_instance
        if manager is not None:
            target = manager.target_from_slicer_area(self.slicer_area)
            if target is not None:
                node = manager._node_for_target(target)
                for uid in reversed(node._childtool_indices):
                    with contextlib.suppress(Exception):
                        child = manager.get_childtool(uid)
                        if isinstance(child, KspaceTool):
                            return child

        for child in reversed(self.slicer_area._associated_tools_list):
            if isinstance(child, KspaceTool):
                return child
        return None

    @property
    def _work_function(self) -> float:
        return _kspace_conversion.rounded_spin_value(self._offset_spins["wf"])

    @property
    def _inner_potential(self) -> float | None:
        if "V0" not in self._offset_spins:
            return None
        return _kspace_conversion.rounded_spin_value(self._offset_spins["V0"])

    @property
    def normal_emission(self) -> tuple[float, float]:
        return (
            _kspace_conversion.rounded_spin_value(self._normal_emission_spins["alpha"]),
            _kspace_conversion.rounded_spin_value(self._normal_emission_spins["beta"]),
        )

    @property
    def bounds(self) -> dict[str, tuple[float, float]] | None:
        if self.bounds_supergroup.isChecked():
            return {
                axis: (
                    float(np.round(self._bound_spins[f"{axis}0"].value(), 5)),
                    float(np.round(self._bound_spins[f"{axis}1"].value(), 5)),
                )
                for axis in self._control_data.kspace.momentum_axes
            }
        return None

    @property
    def resolution(self) -> dict[str, float] | None:
        if self.resolution_supergroup.isChecked():
            return {
                axis: float(np.round(self._resolution_spins[axis].value(), 5))
                for axis in self._control_data.kspace.momentum_axes
            }
        return None

    def _parameterized_data(
        self,
        data: xr.DataArray,
        *,
        source_data: xr.DataArray | None = None,
    ) -> xr.DataArray:
        return _kspace_conversion.apply_kspace_parameters(
            data,
            source_data=self._control_data if source_data is None else source_data,
            work_function=self._work_function,
            inner_potential=self._inner_potential,
            force_work_function=True,
            force_inner_potential=True,
            normal_emission=self.normal_emission,
            delta=self._normal_delta,
            alpha_scale=self._control_data.kspace.alpha_scale,
            beta_scale=self._control_data.kspace.beta_scale,
        )

    def _input_coordinates_for_data(
        self,
        data: xr.DataArray,
    ) -> dict[str, float]:
        source_data = data
        if _kspace_conversion.kspace_configuration(source_data) is None:
            source_data = _kspace_conversion.assign_kspace_configuration(
                source_data,
                self._source_configuration,
            )
        if int(source_data.kspace.configuration) != int(self.current_configuration):
            source_data = source_data.kspace.as_configuration(
                self.current_configuration
            )
        values = _kspace_conversion.kspace_input_coordinate_values(source_data)
        edited_values = self._input_coordinates_widget.resolved_values
        for name in self._input_coordinates_widget.edited_names:
            if name in values:
                values[name] = edited_values[name]
        unresolved = [name for name, value in values.items() if value is None]
        if unresolved:
            raise ValueError(
                "Momentum-conversion input coordinates must be assigned: "
                + ", ".join(unresolved)
            )
        return typing.cast("dict[str, float]", values)

    def conversion_estimate_for_data(
        self,
        data: xr.DataArray,
    ) -> _kspace_memory.KspaceConversionEstimate:
        # Estimate the grid after the same setup steps that Refresh will run.
        *setup, conversion = self._operations_for_data(data)
        conversion = typing.cast("KspaceConvertOperation", conversion)
        for operation in setup:
            data = operation.apply(data)
        return _kspace_memory.estimate_kspace_conversion(
            data,
            bounds=conversion.bounds,
            resolution=conversion.resolution,
            jacobian=conversion.jacobian,
        )

    def _set_memory_estimate(
        self,
        estimate: _kspace_memory.KspaceConversionEstimate,
    ) -> None:
        if not hasattr(self, "_memory_estimate_label"):
            return
        self._memory_estimate_label.setText(
            _kspace_conversion.kspace_conversion_estimate_text(estimate)
        )
        self._memory_estimate_label.updateGeometry()
        self._memory_estimate_label.setProperty(
            "kspaceMemoryUnsafe",
            not estimate.is_safe,
        )
        style = self._memory_estimate_label.style()
        if style is not None:
            style.unpolish(self._memory_estimate_label)
            style.polish(self._memory_estimate_label)

    @QtCore.Slot()
    @QtCore.Slot(int)
    @QtCore.Slot(bool)
    @QtCore.Slot(float)
    def _update_memory_estimate(self, *args: object) -> None:
        del args
        if not self._compatible or not hasattr(self, "_memory_estimate_label"):
            return
        try:
            estimate = self.conversion_estimate_for_data(self._source_data)
        except Exception as exc:
            self._memory_estimate_label.setText(str(exc))
            self._memory_estimate_label.setProperty("kspaceMemoryUnsafe", True)
            return
        self._set_memory_estimate(estimate)

    def preflight_data(self, data: xr.DataArray) -> None:
        estimate = self.conversion_estimate_for_data(data)
        self._set_memory_estimate(estimate)
        if not estimate.is_safe:
            raise _kspace_memory.KspaceConversionMemoryError(estimate)

    def _handle_process_error(self, exc: BaseException) -> bool:
        if not isinstance(exc, _kspace_memory.KspaceConversionMemoryError):
            return False
        erlab.interactive.utils.MessageDialog.critical(
            self,
            _kspace_conversion.kspace_conversion_memory_dialog_title(),
            _kspace_conversion.kspace_conversion_memory_dialog_text(),
            informative_text=_kspace_conversion.kspace_conversion_memory_dialog_info(
                exc.estimate
            ),
            detailed_text=_kspace_conversion.kspace_conversion_memory_dialog_details(
                exc.estimate
            ),
            buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
        )
        return True

    @QtCore.Slot()
    def calculate_bounds(self) -> None:
        data = self._parameterized_data(self._control_data.copy(deep=False))
        data.kspace._check_kinetic_energy(
            context="estimating momentum bounds in kspace conversion dialog"
        )
        bounds = data.kspace.estimate_bounds()
        for axis in data.kspace.momentum_axes:
            for index, value in enumerate(bounds[axis]):
                spin = self._bound_spins[f"{axis}{index}"]
                with QtCore.QSignalBlocker(spin):
                    spin.setValue(value)
        self._update_memory_estimate()

    @QtCore.Slot()
    def calculate_resolution(self) -> None:
        data = self._parameterized_data(self._control_data.copy(deep=False))
        data.kspace._check_kinetic_energy(
            context="estimating momentum resolution in kspace conversion dialog"
        )
        for axis, spin in self._resolution_spins.items():
            with QtCore.QSignalBlocker(spin):
                spin.setValue(
                    data.kspace.estimate_resolution(
                        axis,
                        from_numpoints=self.res_npts_check.isChecked(),
                    )
                )
        self._update_memory_estimate()

    def _operations_for_data(
        self,
        data: xr.DataArray,
    ) -> tuple[ToolProvenanceOperation, ...]:
        source_data = data
        source_configuration = _kspace_conversion.kspace_configuration(source_data)
        if source_configuration is None:
            source_configuration = erlab.constants.AxesConfiguration(
                self._source_configuration
            )
        return _kspace_conversion.kspace_conversion_operations(
            source_data,
            target_configuration=self.current_configuration,
            source_configuration=source_configuration,
            work_function=self._work_function,
            inner_potential=self._inner_potential,
            normal_emission=self.normal_emission,
            delta=self._normal_delta,
            alpha_scale=self._fixed_angle_scales[0],
            beta_scale=self._fixed_angle_scales[1],
            bounds=self.bounds,
            resolution=self.resolution,
            force_scalars=True,
            input_coordinates=self._input_coordinates_for_data(source_data),
            edited_coordinates=self._input_coordinates_widget.edited_names,
            jacobian=self.jacobian_check.isChecked(),
        )

    def source_operations(
        self,
    ) -> list[ToolProvenanceOperation]:
        return list(self._operations_for_data(self.data))

    def source_spec_for_data(
        self,
        data: xr.DataArray,
    ) -> ToolProvenanceSpec:
        return public_data(*self._operations_for_data(data))

    def process_data(self, data: xr.DataArray) -> xr.DataArray:
        return self.source_spec_for_data(data).apply(data)

    def focus_operation_group_control(self, focus: str | None) -> None:
        match focus:
            case "input_coordinates":
                self._input_coordinates_widget.focus_first_control()
            case "configuration":
                self.configuration_combo.setFocus(
                    QtCore.Qt.FocusReason.OtherFocusReason
                )
            case "work_function":
                self._offset_spins["wf"].setFocus(
                    QtCore.Qt.FocusReason.OtherFocusReason
                )
                self._offset_spins["wf"].selectAll()
            case "inner_potential":
                spin = self._offset_spins.get("V0")
                if spin is not None:
                    spin.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
                    spin.selectAll()
            case "normal_emission":
                self._normal_emission_spins["alpha"].setFocus(
                    QtCore.Qt.FocusReason.OtherFocusReason
                )
                self._normal_emission_spins["alpha"].selectAll()
            case "bounds_resolution":
                self.bounds_supergroup.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)

    def restore_transform_operations(
        self,
        operations: Sequence[ToolProvenanceOperation],
    ) -> None:
        group = _kspace_conversion.is_kspace_conversion_group(operations, 0)
        if group != (0, len(operations)):
            raise ValueError("Expected a complete kspace conversion operation group")

        normal: tuple[float, float] | None = None
        delta: float | None = None
        bounds: dict[str, tuple[float, float]] | None = None
        resolution: dict[str, float] | None = None
        restored_angle_scales = False
        source_configuration = self._source_configuration
        configuration = int(self.current_configuration)
        input_coordinates: dict[str, float] = {}
        for operation in operations:
            if isinstance(operation, AssignAttrsOperation):
                assigned_configuration = operation.attrs.get("configuration")
                if assigned_configuration is not None:
                    source_configuration = int(assigned_configuration)
                    configuration = source_configuration
            elif isinstance(
                operation,
                KspaceConfigurationOperation,
            ):
                configuration = operation.configuration
            elif isinstance(operation, AssignScalarCoordOperation):
                input_coordinates[str(operation.coord_name)] = float(
                    operation.decoded_value
                )
        if source_configuration != self._source_configuration:
            self._source_configuration = source_configuration
            self._source_configured_data = (
                _kspace_conversion.assign_kspace_configuration(
                    self._source_data,
                    source_configuration,
                )
            )
        if (
            configuration != int(self.current_configuration)
            or input_coordinates
            or self._source_configuration_missing
        ):
            self._set_control_configuration(
                configuration,
                input_values=input_coordinates,
                edited_names=input_coordinates,
            )
            self._rebuild_kspace_controls()
        if not self._input_coordinates_signal_connected:
            self._input_coordinates_widget.valuesChanged.connect(
                self._input_coordinates_changed
            )
            self._input_coordinates_signal_connected = True
        for operation in operations:
            if isinstance(
                operation,
                KspaceWorkFunctionOperation,
            ):
                self._offset_spins["wf"].setValue(operation.work_function)
            elif isinstance(
                operation,
                KspaceInnerPotentialOperation,
            ):
                if "V0" in self._offset_spins:
                    self._offset_spins["V0"].setValue(operation.inner_potential)
            elif isinstance(
                operation,
                KspaceSetNormalOperation,
            ):
                normal = (operation.alpha, operation.beta)
                self._fixed_angle_scales = (operation.alpha_scale, operation.beta_scale)
                delta = operation.delta
                if operation.alpha_scale is not None:
                    self._control_data.kspace.alpha_scale = operation.alpha_scale
                    restored_angle_scales = True
                if operation.beta_scale is not None:
                    self._control_data.kspace.beta_scale = operation.beta_scale
                    restored_angle_scales = True
            elif isinstance(
                operation,
                KspaceConvertOperation,
            ):
                bounds = operation.bounds
                resolution = operation.resolution
                self.jacobian_check.setChecked(operation.jacobian)

        if normal is not None:
            self._normal_delta = delta
            self._set_normal_emission_spins(normal)
        if restored_angle_scales:
            self.calculate_bounds()
            self.calculate_resolution()
        self.bounds_supergroup.setChecked(bounds is not None)
        if bounds is not None:
            for axis, values in bounds.items():
                for index, value in enumerate(values):
                    name = f"{axis}{index}"
                    if name in self._bound_spins:
                        self._bound_spins[name].setValue(value)
        self.resolution_supergroup.setChecked(resolution is not None)
        if resolution is not None:
            for axis, value in resolution.items():
                if axis in self._resolution_spins:
                    self._resolution_spins[axis].setValue(value)

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        self.restore_transform_operations((operation,))

    def _validate(self) -> QtWidgets.QDialog.DialogCode:
        if self._coordinate_preflight_cancelled:
            return QtWidgets.QDialog.DialogCode.Rejected
        if self._compatible:
            return QtWidgets.QDialog.DialogCode.Accepted
        QtWidgets.QMessageBox.warning(
            self,
            "Momentum Conversion Unavailable",
            "Momentum conversion is not available for this data.",
        )
        return QtWidgets.QDialog.DialogCode.Rejected


class RotationDialog(DataTransformDialog):
    enable_copy = True
    operation_types = (RotateOperation,)

    @property
    def _rotate_params(self) -> dict[str, typing.Any]:
        return {
            "angle": float(
                np.round(self.angle_spin.value(), self.angle_spin.decimals())
            ),
            "axes": typing.cast(
                "tuple[str, str]", tuple(self.slicer_area.main_image.axis_dims)
            ),
            "center": typing.cast(
                "tuple[float, float]", tuple(spin.value() for spin in self.center_spins)
            ),
            "reshape": self.reshape_check.isChecked(),
            "order": self.order_spin.value(),
        }

    def setup_widgets(self) -> None:
        main_image = self.slicer_area.main_image
        self.angle_spin = QtWidgets.QDoubleSpinBox()
        self.angle_spin.setRange(-360, 360)
        self.angle_spin.setSingleStep(1)
        self.angle_spin.setValue(0)
        self.angle_spin.setDecimals(2)
        self.angle_spin.setSuffix("°")
        self.layout_.addRow("Angle", self.angle_spin)

        self.center_spins = (
            pg.SpinBox(dec=True, compactHeight=False),
            pg.SpinBox(dec=True, compactHeight=False),
        )
        for i in range(2):
            axis: int = main_image.display_axis[i]
            dim: str = str(main_image.axis_dims[i])
            self.center_spins[i].setDecimals(
                self.array_slicer.get_significant(axis, uniform=False)
            )
            self.center_spins[i].setSingleStep(float(abs(self.array_slicer.incs[axis])))
            self.center_spins[i].setValue(0.0)

            self.layout_.addRow(f"Center {dim}", self.center_spins[i])

        self.order_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.order_spin.setRange(0, 5)
        self.order_spin.setValue(1)
        self.layout_.addRow("Spline Order", self.order_spin)

        self.reshape_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("Reshape")
        self.reshape_check.setChecked(True)
        self.layout_.addRow(self.reshape_check)

        if main_image.is_guidelines_visible and not any(
            axis in self.array_slicer._nonuniform_axes
            for axis in main_image.display_axis
        ):
            # Fill values from guideline
            self.angle_spin.setValue(-main_image._guideline_angle)
            for spin, val in zip(
                self.center_spins, main_image._guideline_offset, strict=True
            ):
                spin.setValue(val)

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        return RotateOperation(**self._rotate_params)

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            RotateOperation,
        ):
            return
        if tuple(operation.axes) != tuple(self.slicer_area.main_image.axis_dims):
            raise ValueError("Rotation axes are not currently visible")
        self.angle_spin.setValue(float(operation.angle))
        for spin, value in zip(self.center_spins, operation.center, strict=True):
            spin.setValue(float(value))
        self.reshape_check.setChecked(operation.reshape)
        self.order_spin.setValue(int(operation.order))


class AggregateDialog(DataTransformDialog):
    title = "Aggregate Over Dimensions"
    enable_copy = True
    operation_types = (QSelAggregationOperation,)

    def setup_widgets(self) -> None:
        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_layout = QtWidgets.QVBoxLayout()
        dim_group.setLayout(dim_layout)

        self.dim_checks: dict[Hashable, QtWidgets.QCheckBox] = {}
        self._restored_dims: tuple[Hashable, ...] = ()

        for d in self.data.dims:
            self.dim_checks[d] = QtWidgets.QCheckBox(str(d))
            dim_layout.addWidget(self.dim_checks[d])

        self.layout_.addRow(dim_group)

        self.reducer_combo = QtWidgets.QComboBox()
        _populate_reducer_combo(self.reducer_combo)
        self.layout_.addRow("Reducer", self.reducer_combo)

    @property
    def _target_dims(self) -> tuple[Hashable, ...]:
        selected = tuple(
            dim for dim, check in self.dim_checks.items() if check.isChecked()
        )
        # The checkboxes show the input order. A reducer edit must keep the
        # dimension order recorded by a console call or a previous layout.
        if set(selected) == set(self._restored_dims):
            return self._restored_dims
        return selected

    @property
    def _reducer(self) -> typing.Literal["mean", "min", "max", "sum"]:
        return _current_reducer(self.reducer_combo)

    def source_transform_operation(self) -> QSelAggregationOperation:
        dims = self._target_dims
        if not dims:
            raise ValueError("No dimensions selected")
        return QSelAggregationOperation(dims=dims, func=self._reducer)

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(operation, QSelAggregationOperation):
            return
        for check in self.dim_checks.values():
            check.setChecked(False)
        for dim in operation.dims:
            if dim not in self.dim_checks:
                raise ValueError(f"Dimension {dim!r} is not available")
            self.dim_checks[dim].setChecked(True)
        if not _set_combo_data(self.reducer_combo, operation.func):
            raise ValueError(f"Reducer {operation.func!r} is not available")
        self._restored_dims = operation.dims

    def preflight_data(self, data: xr.DataArray) -> None:
        dims = self._target_dims
        missing = [dim for dim in dims if dim not in data.dims]
        if missing:
            raise ValueError(
                f"Missing dimensions {missing!r}. "
                "Select dimensions available in all inputs."
            )
        if data.ndim <= len(dims):
            raise ValueError("Leave at least one dimension to display the result.")

    @QtCore.Slot()
    def accept(self) -> None:
        if not self._target_dims:
            QtWidgets.QMessageBox.warning(
                self,
                "No Dimensions Selected",
                "You need to select at least one dimension.",
            )
            return

        if self.batch_manager is None:
            try:
                self.preflight_data(self.data)
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid Dimensions", str(exc))
                return

        super().accept()


AverageDialog = AggregateDialog


class _SelectionRow:
    def __init__(
        self,
        dialog: SelectionDialog,
        axis: int,
        dim: Hashable,
        row: int,
        *,
        active: bool,
    ) -> None:
        self.dialog = dialog
        self.axis = axis
        self.dim = dim

        data = dialog.public_data
        current_index = dialog._current_selection_index(axis)
        bin_values = dialog._selection_bin_values()
        binned = dialog._selection_binned()
        scalar_controls = _ScalarSelectionControls(
            data,
            dim,
            axis,
            object_name_prefix="selection",
            current_index=current_index,
            bin_value=bin_values[axis],
            is_binned=binned[axis],
        )
        self._scalar_controls = scalar_controls
        self._coord_ascending = scalar_controls.coord_ascending
        self._dim_size = data.sizes[dim]
        stop_index = min(current_index + 1, data.sizes[dim] - 1)
        stop_value = float(scalar_controls.coord[stop_index])

        self.use_check = QtWidgets.QCheckBox(str(dim))
        self.use_check.setObjectName(f"selection_use_{axis}")
        self.use_check.setChecked(active)

        self.method_combo = scalar_controls.method_combo

        self.kind_combo = QtWidgets.QComboBox()
        self.kind_combo.setObjectName(f"selection_kind_{axis}")
        self.kind_combo.addItem("Point", "point")
        self.kind_combo.addItem("Range", "range")

        self.index_start_spin = scalar_controls.index_spin
        self.index_stop_spin = erlab.interactive.utils.BetterSpinBox(
            integer=True,
            compact=False,
            minimum=-self._dim_size if self._dim_size > 0 else 0,
            maximum=data.sizes[dim],
            value=min(current_index + 1, data.sizes[dim]),
        )

        self.value_start_spin = scalar_controls.value_spin
        self.value_stop_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False,
            decimals=6,
            exact_float=True,
            significant=True,
            minimum=float(np.nanmin(scalar_controls.coord)),
            maximum=float(np.nanmax(scalar_controls.coord)),
            value=stop_value,
        )

        self.start_stack = scalar_controls.stack

        self.start_widget = QtWidgets.QWidget()
        start_layout = QtWidgets.QHBoxLayout(self.start_widget)
        start_layout.setContentsMargins(0, 0, 0, 0)
        start_layout.setSpacing(3)
        self.start_none_check = QtWidgets.QCheckBox("None")
        self.start_none_check.setObjectName(f"selection_start_none_{axis}")
        self.start_none_check.setToolTip(
            "Leave the range start open, equivalent to slice(None, stop)."
        )
        start_layout.addWidget(self.start_none_check)
        start_layout.addWidget(self.start_stack)

        self.stop_stack = QtWidgets.QStackedWidget()
        self.stop_stack.addWidget(self.value_stop_spin)
        self.stop_stack.addWidget(self.index_stop_spin)

        self.stop_widget = QtWidgets.QWidget()
        stop_layout = QtWidgets.QHBoxLayout(self.stop_widget)
        stop_layout.setContentsMargins(0, 0, 0, 0)
        stop_layout.setSpacing(3)
        self.stop_none_check = QtWidgets.QCheckBox("None")
        self.stop_none_check.setObjectName(f"selection_stop_none_{axis}")
        self.stop_none_check.setToolTip(
            "Leave the range stop open, equivalent to slice(start, None)."
        )
        stop_layout.addWidget(self.stop_none_check)
        stop_layout.addWidget(self.stop_stack)

        self.step_widget = QtWidgets.QWidget()
        self.step_widget.setToolTip(
            "For range selections, include every Nth item in the selected range."
        )
        step_layout = QtWidgets.QHBoxLayout(self.step_widget)
        step_layout.setContentsMargins(0, 0, 0, 0)
        step_layout.setSpacing(3)
        self.step_check = QtWidgets.QCheckBox()
        self.step_check.setObjectName(f"selection_step_enabled_{axis}")
        self.step_check.setToolTip(self.step_widget.toolTip())
        self.step_spin = erlab.interactive.utils.BetterSpinBox(
            integer=True,
            compact=False,
            minimum=1,
            maximum=max(1, data.sizes[dim]),
            value=1,
        )
        self.step_spin.setObjectName(f"selection_step_{axis}")
        self.step_spin.setToolTip(self.step_widget.toolTip())
        step_layout.addWidget(self.step_check)
        step_layout.addWidget(self.step_spin)

        self.width_widget = scalar_controls.width_widget
        self.width_check = scalar_controls.width_check
        self.width_spin = scalar_controls.width_spin

        widgets: tuple[QtWidgets.QWidget, ...] = (
            self.use_check,
            self.method_combo,
            self.kind_combo,
            self.start_widget,
            self.stop_widget,
            self.step_widget,
            self.width_widget,
        )
        for column, widget in enumerate(widgets):
            dialog.grid_layout.addWidget(widget, row, column)

        for widget in (
            self.use_check,
            self.method_combo,
            self.kind_combo,
            self.index_start_spin,
            self.index_stop_spin,
            self.value_start_spin,
            self.value_stop_spin,
            self.start_none_check,
            self.stop_none_check,
            self.step_check,
            self.step_spin,
            self.width_check,
            self.width_spin,
        ):
            if isinstance(widget, QtWidgets.QComboBox):
                widget.currentIndexChanged.connect(dialog.update_preview)
            elif isinstance(widget, QtWidgets.QAbstractButton):
                widget.toggled.connect(dialog.update_preview)
            else:
                widget.valueChanged.connect(dialog.update_preview)

        self.method_combo.currentIndexChanged.connect(self.sync_widgets)
        self.kind_combo.currentIndexChanged.connect(self.sync_widgets)
        self.start_none_check.toggled.connect(self.sync_widgets)
        self.stop_none_check.toggled.connect(self.sync_widgets)
        self.step_check.toggled.connect(self.sync_widgets)
        self.sync_widgets()

    @property
    def method(self) -> typing.Literal["qsel", "sel", "isel"]:
        return typing.cast(
            "typing.Literal['qsel', 'sel', 'isel']",
            self.method_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    @property
    def kind(self) -> typing.Literal["point", "range"]:
        return typing.cast(
            "typing.Literal['point', 'range']",
            self.kind_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    def sync_widgets(self) -> None:
        is_index = self.method == "isel"
        is_range = self.kind == "range"
        is_qsel = self.method == "qsel"
        start_is_open = is_range and self.start_none_check.isChecked()
        stop_is_open = is_range and self.stop_none_check.isChecked()

        self.start_stack.setCurrentIndex(1 if is_index else 0)
        self.stop_stack.setCurrentIndex(1 if is_index else 0)
        self.start_none_check.setVisible(is_range)
        self.stop_none_check.setVisible(is_range)
        self.start_none_check.setEnabled(is_range)
        self.stop_none_check.setEnabled(is_range)
        self.start_stack.setEnabled(not start_is_open)
        self.stop_stack.setEnabled(is_range and not stop_is_open)
        self.step_widget.setEnabled(is_range)
        self.step_spin.setEnabled(is_range and self.step_check.isChecked())
        self.width_widget.setEnabled(is_qsel and not is_range)
        self.width_spin.setEnabled(
            is_qsel and not is_range and self.width_check.isChecked()
        )

    def _step_value(self) -> int | None:
        if self.kind != "range" or not self.step_check.isChecked():
            return None
        return int(self.step_spin.value())

    def _isel_slice(self, start: int, stop: int) -> slice:
        def _normalized_stop(value: int) -> int:
            if value < 0:
                return max(value + self._dim_size, 0)
            return min(value, self._dim_size)

        start_position = _normalized_stop(start)
        stop_position = _normalized_stop(stop)
        if start_position <= stop_position:
            return slice(start, stop, self._step_value())
        return slice(stop, start, self._step_value())

    def indexer(self) -> tuple[Hashable, typing.Any]:
        if self.method == "isel":
            start = int(self.index_start_spin.value())
            if self.kind == "point":
                return self.dim, start
            range_start = None if self.start_none_check.isChecked() else start
            range_stop = (
                None
                if self.stop_none_check.isChecked()
                else int(self.index_stop_spin.value())
            )
            if range_start is None or range_stop is None:
                return self.dim, slice(range_start, range_stop, self._step_value())
            return self.dim, self._isel_slice(range_start, range_stop)

        start = float(self.value_start_spin.value())
        if self.kind == "point":
            return self.dim, start

        range_start = None if self.start_none_check.isChecked() else start
        range_stop = (
            None
            if self.stop_none_check.isChecked()
            else float(self.value_stop_spin.value())
        )
        if range_start is None or range_stop is None:
            return self.dim, slice(range_start, range_stop, self._step_value())
        if self._coord_ascending:
            return self.dim, slice(
                min(range_start, range_stop),
                max(range_start, range_stop),
                self._step_value(),
            )
        return self.dim, slice(
            max(range_start, range_stop),
            min(range_start, range_stop),
            self._step_value(),
        )

    def qsel_width_indexer(self) -> tuple[str, float] | None:
        if (
            self.method != "qsel"
            or self.kind != "point"
            or not self.width_check.isChecked()
        ):
            return None
        return self._scalar_controls.qsel_width_indexer()

    def restore_indexer(
        self,
        *,
        method: typing.Literal["qsel", "sel", "isel"],
        indexer: typing.Any,
        width: float | None = None,
    ) -> None:
        self.use_check.setChecked(True)
        if not _set_combo_data(self.method_combo, method):
            raise ValueError(f"Selection method {method!r} is not available")
        if isinstance(indexer, slice):
            if indexer.step is None:
                self.step_check.setChecked(False)
            else:
                step = self._validate_restored_step(indexer.step)
                self.step_check.setChecked(True)
                self.step_spin.setValue(step)
            _set_combo_data(self.kind_combo, "range")
            self.start_none_check.setChecked(indexer.start is None)
            self.stop_none_check.setChecked(indexer.stop is None)
            if method == "isel":
                if indexer.start is not None:
                    self.index_start_spin.setValue(int(indexer.start))
                if indexer.stop is not None:
                    self.index_stop_spin.setValue(int(indexer.stop))
            else:
                if indexer.start is not None:
                    self.value_start_spin.setValue(float(indexer.start))
                if indexer.stop is not None:
                    self.value_stop_spin.setValue(float(indexer.stop))
        else:
            _set_combo_data(self.kind_combo, "point")
            self.step_check.setChecked(False)
            self.start_none_check.setChecked(False)
            self.stop_none_check.setChecked(False)
            if method == "isel":
                self.index_start_spin.setValue(int(indexer))
            else:
                self.value_start_spin.setValue(float(indexer))

        if method == "qsel" and width is not None:
            self.width_check.setChecked(True)
            self.width_spin.setValue(float(width))
        else:
            self.width_check.setChecked(False)
        self.sync_widgets()

    def _validate_restored_step(self, step: typing.Any) -> int:
        try:
            step_value = operator.index(step)
        except TypeError as exc:
            raise ValueError("Selection slice steps must be integer strides") from exc
        if step_value <= 0:
            raise ValueError(
                "Reverse or zero-step selections cannot be edited in this dialog"
            )
        return step_value


class SelectionDialog(DataTransformDialog):
    title = "Select Data"
    _graph_output_name = IselOperation.history_output_name
    enable_copy = True
    operation_types = (
        IselOperation,
        SelOperation,
        QSelOperation,
    )

    def __init__(
        self,
        slicer_area: ImageSlicerArea | None = None,
        *,
        batch_manager: ImageToolManager | None = None,
        provenance_edit_mode: bool = False,
        dialog_parent: QtWidgets.QWidget | None = None,
        source_data: xr.DataArray | None = None,
    ) -> None:
        if slicer_area is None:
            if source_data is None:
                raise ValueError(
                    "SelectionDialog requires a slicer area or source data"
                )
            if not provenance_edit_mode:
                raise ValueError(
                    "Source-data-only SelectionDialog requires provenance edit mode"
                )
        self._source_data = source_data
        super().__init__(
            slicer_area,
            batch_manager=batch_manager,
            provenance_edit_mode=provenance_edit_mode,
            dialog_parent=dialog_parent,
        )

    def setup_widgets(self) -> None:
        source_data = self._source_data
        if source_data is None:
            source_data = self.data
        self.public_data = source_data

        self.grid_layout = QtWidgets.QGridLayout()
        self.grid_layout.setContentsMargins(0, 0, 0, 0)
        self.grid_layout.setSpacing(3)

        for column, label in enumerate(
            (
                "Use",
                "Method",
                "Selection",
                "Start",
                "Stop",
                "Step",
                "Width",
            )
        ):
            header = QtWidgets.QLabel(label)
            header.setObjectName(f"selection_header_{column}")
            self.grid_layout.addWidget(header, 0, column)

        self.rows: list[_SelectionRow] = []
        default_axis = self.public_data.ndim - 1 if self.public_data.ndim == 4 else None
        for axis, dim in enumerate(self.public_data.dims):
            self.rows.append(
                _SelectionRow(
                    self,
                    axis,
                    dim,
                    axis + 1,
                    active=axis == default_axis,
                )
            )

        self.preview_label = QtWidgets.QLabel()
        self.preview_label.setObjectName("selection_result_preview")
        self.code_preview = erlab.interactive.utils.PythonCodeEditor()
        self.code_preview.setObjectName("selection_code_preview")
        self.code_preview.setReadOnly(True)
        self.code_preview.setLineWrapMode(QtWidgets.QTextEdit.LineWrapMode.NoWrap)
        self.code_preview._text_document().setMaximumBlockCount(4)
        self.code_preview.setMaximumHeight(
            4 * QtGui.QFontMetrics(self.code_preview.font()).height()
        )

        self.layout_.addRow(self.grid_layout)
        self.layout_.addRow("Result", self.preview_label)
        self.layout_.addRow("Code", self.code_preview)
        self.update_preview()

    def _current_selection_index(self, axis: int) -> int:
        dim = self.public_data.dims[axis]
        if self._source_data is None:
            display_dims = self.array_slicer.physical_dims
            if dim in display_dims:
                return self.array_slicer.get_index(
                    self.slicer_area.current_cursor, display_dims.index(dim)
                )
            return 0
        size = self.public_data.sizes[dim]
        return max(0, min(size // 2, size - 1))

    def _selection_bin_values(self) -> tuple[float | None, ...]:
        if self._source_data is None:
            values = dict(
                zip(
                    self.array_slicer.physical_dims,
                    self.array_slicer.get_bin_values(self.slicer_area.current_cursor),
                    strict=True,
                )
            )
            return tuple(values.get(dim, 0.0) for dim in self.public_data.dims)
        return (0.0,) * self.public_data.ndim

    def _selection_binned(self) -> tuple[bool, ...]:
        if self._source_data is None:
            values = dict(
                zip(
                    self.array_slicer.physical_dims,
                    self.array_slicer.get_binned(self.slicer_area.current_cursor),
                    strict=True,
                )
            )
            return tuple(values.get(dim, False) for dim in self.public_data.dims)
        return (False,) * self.public_data.ndim

    def _selection_kwargs(
        self,
    ) -> tuple[
        dict[Hashable, typing.Any],
        dict[Hashable, typing.Any],
        dict[Hashable, typing.Any],
    ]:
        isel_kwargs: dict[Hashable, typing.Any] = {}
        sel_kwargs: dict[Hashable, typing.Any] = {}
        qsel_kwargs: dict[Hashable, typing.Any] = {}

        target: dict[str, dict[Hashable, typing.Any]] = {
            "isel": isel_kwargs,
            "sel": sel_kwargs,
            "qsel": qsel_kwargs,
        }
        for row in self.rows:
            if not row.use_check.isChecked():
                continue
            dim, indexer = row.indexer()
            target[row.method][dim] = indexer
            width_indexer = row.qsel_width_indexer()
            if width_indexer is not None:
                width_dim, width = width_indexer
                qsel_kwargs[width_dim] = width

        return isel_kwargs, sel_kwargs, qsel_kwargs

    def source_operations(
        self,
    ) -> list[ToolProvenanceOperation]:
        isel_kwargs, sel_kwargs, qsel_kwargs = self._selection_kwargs()
        operations: list[ToolProvenanceOperation] = []
        if isel_kwargs:
            operations.append(IselOperation(kwargs=isel_kwargs))
        if sel_kwargs:
            operations.append(SelOperation(kwargs=sel_kwargs))
        if qsel_kwargs:
            operations.append(QSelOperation(kwargs=qsel_kwargs))
        return operations

    def preflight_data(self, data: xr.DataArray) -> None:
        # Point selections remove one dimension each, including a binned point.
        # Check the target's dimensions without averaging its signal a second time.
        remaining = set(data.dims)
        for row in self.rows:
            if not row.use_check.isChecked():
                continue
            if row.dim not in remaining:
                raise ValueError(f"Dimension {row.dim!r} is not available.")
            if row.kind == "point":
                remaining.remove(row.dim)
        if not 2 <= len(remaining) <= 4:
            raise ValueError("Select a range or leave 2 to 4 dimensions in the result.")

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if isinstance(operation, IselOperation):
            self._restore_selection_operation("isel", operation.decoded_kwargs)
        elif isinstance(operation, SelOperation):
            self._restore_selection_operation("sel", operation.decoded_kwargs)
        elif isinstance(operation, QSelOperation):
            self._restore_selection_operation("qsel", operation.decoded_kwargs)

    def _restore_selection_operation(
        self,
        method: typing.Literal["qsel", "sel", "isel"],
        kwargs: dict[Hashable, typing.Any],
    ) -> None:
        for row in self.rows:
            row.use_check.setChecked(False)
            row.start_none_check.setChecked(False)
            row.stop_none_check.setChecked(False)
            row.step_check.setChecked(False)
            row.width_check.setChecked(False)

        row_by_dim = {row.dim: row for row in self.rows}
        for dim, indexer in kwargs.items():
            if method == "qsel" and isinstance(dim, str) and dim.endswith("_width"):
                continue
            if dim not in row_by_dim:
                raise ValueError(f"Dimension {dim!r} is not available")
            width = kwargs.get(f"{dim}_width") if method == "qsel" else None
            row_by_dim[dim].restore_indexer(
                method=method,
                indexer=indexer,
                width=None if width is None else float(width),
            )
        self.update_preview()

    @QtCore.Slot()
    @QtCore.Slot(int)
    @QtCore.Slot(bool)
    @QtCore.Slot(object)
    def update_preview(self, *args) -> None:
        self._selection_error = ""
        try:
            selected = self.process_data(self.public_data)
        except Exception as exc:
            self._selection_error = f"Invalid selection: {exc}"
            self.preview_label.setText(self._selection_error)
        else:
            shape = " × ".join(str(size) for size in selected.shape)
            dims = ", ".join(str(dim) for dim in selected.dims)
            description = f"{selected.ndim}D ({shape}) [{dims}]"
            if not any(row.use_check.isChecked() for row in self.rows):
                self._selection_error = "Select at least one dimension before applying."
            elif self.is_provenance_edit_mode and self.public_data.ndim == 1:
                # The history editor also restores crops of one-dimensional profiles.
                if selected.ndim != 1 or not selected.size:
                    self._selection_error = "Select a nonempty range on the profile."
            elif not 2 <= selected.ndim <= 4 or not selected.size:
                self._selection_error = (
                    "Select a nonempty range with 2 to 4 dimensions."
                )
            if self._selection_error:
                description += f"\n{self._selection_error}"
            self.preview_label.setText(description)
        self.code_preview.setPlainText(self.make_code())
        ok_button = self.buttonBox.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setEnabled(not self._selection_error)

    @QtCore.Slot()
    def accept(self) -> None:
        if self._selection_error:
            QtWidgets.QMessageBox.warning(
                self, "Invalid Selection", self._selection_error
            )
            return

        super().accept()


def _source_coordinate_error(coord: npt.NDArray) -> str | None:
    if coord.ndim != 1:
        return "The selected dimension coordinate must be one-dimensional."
    if coord.dtype.kind not in "iuf":
        return "The selected dimension coordinate must contain real numbers."
    numeric = coord.astype(np.float64, copy=False)
    if not np.all(np.isfinite(numeric)):
        return "The selected dimension coordinate must be finite."
    if np.unique(numeric).size != numeric.size:
        return "The selected dimension coordinate values must be unique."
    return None


class InterpolationDialog(DataTransformDialog):
    title = "Interpolate"
    enable_copy = True
    operation_types = (InterpolationOperation, InterpolationFromInputOperation)
    batch_operation_types = (InterpolationOperation,)
    _graph_output_name = InterpolationOperation.history_output_name

    def __init__(
        self,
        slicer_area: ImageSlicerArea | None,
        *,
        batch_manager: ImageToolManager | None = None,
        provenance_edit_mode: bool = False,
        dialog_parent: QtWidgets.QWidget | None = None,
        provenance_edit_manager_target: (
            tuple[ImageToolManager, int | str] | None
        ) = None,
    ) -> None:
        super().__init__(
            slicer_area,
            batch_manager=batch_manager,
            provenance_edit_mode=provenance_edit_mode,
            dialog_parent=dialog_parent,
            provenance_edit_manager_target=provenance_edit_manager_target,
        )
        self._target_tab_changed(self.target_tabs.currentIndex())

    def setup_widgets(self) -> None:
        self._source_data = self.data
        self._custom_grids: dict[Hashable, CoordinateGridWidget] = {}
        self._custom_coord_templates: dict[Hashable, npt.NDArray | xr.DataArray] = {}
        self._target_uid: str | None = None
        self._target_dimensions: tuple[Hashable, ...] | None = None
        self._recorded_target: xr.DataArray | None = None

        self.target_tabs = QtWidgets.QTabWidget()
        custom_page = QtWidgets.QWidget()
        custom_layout = QtWidgets.QFormLayout(custom_page)

        self.dim_combo = QtWidgets.QComboBox()
        for dim in self._source_data.dims:
            self.dim_combo.addItem(str(dim), userData=dim)
        self.dim_combo.currentIndexChanged.connect(self._dimension_changed)
        custom_layout.addRow("Dimension", self.dim_combo)
        self.custom_summary = QtWidgets.QLabel()
        self.custom_summary.setWordWrap(True)
        self.custom_summary.hide()
        custom_layout.addRow(self.custom_summary)

        self._grid_stack = QtWidgets.QStackedWidget()
        self._grid_widget = self._new_grid()
        self._grid_stack.addWidget(self._grid_widget)
        custom_layout.addRow(self._grid_stack)
        self.target_tabs.addTab(custom_page, "Custom Grid")

        target_page = QtWidgets.QWidget()
        target_layout = QtWidgets.QVBoxLayout(target_page)
        from erlab.interactive.imagetool.manager._source_selector import (
            ManagerSourceSelector,
            _DeferredSourceEligibility,
        )

        manager, target = self._manager_target()
        target_layout.addWidget(QtWidgets.QLabel("ImageTool"))
        self.target_tool_selector = ManagerSourceSelector(
            manager,
            eligibility=_DeferredSourceEligibility(self._target_eligibility),
            parent=self,
        )
        target_layout.addWidget(self.target_tool_selector)
        self.all_coords_check = QtWidgets.QCheckBox("All matching coordinates")
        self.all_coords_check.setTristate(True)
        self.all_coords_check.clicked.connect(self._toggle_all_coordinates)
        target_layout.addWidget(self.all_coords_check)
        self.target_coords_table = QtWidgets.QTableWidget(0, 3)
        self.target_coords_table.setHorizontalHeaderLabels(
            ["Coordinate", "Points", "Target Range"]
        )
        typing.cast(
            "QtWidgets.QHeaderView", self.target_coords_table.verticalHeader()
        ).hide()
        self.target_coords_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.target_coords_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.NoSelection
        )
        header = typing.cast(
            "QtWidgets.QHeaderView", self.target_coords_table.horizontalHeader()
        )
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        self.target_coords_table.itemChanged.connect(self._coordinate_checked)
        target_layout.addWidget(self.target_coords_table)
        self.target_status = QtWidgets.QLabel()
        self.target_status.setWordWrap(True)
        target_layout.addWidget(self.target_status)
        target_layout.addStretch()
        self._manager_targets_available = (
            manager is not None and target is not None and not self.is_batch_mode
        )
        self.target_tool_selector.setEnabled(self._manager_targets_available)
        self.target_tabs.addTab(target_page, "From ImageTool")
        if self.is_batch_mode:
            self.target_tabs.setTabEnabled(1, False)
            self.target_tabs.setTabToolTip(
                1, "Open Interpolate from one ImageTool to use another scan's grid."
            )
        self.target_tool_selector.selectionChanged.connect(self._refresh_target)
        self.target_tool_selector.refreshed.connect(self._refresh_target)
        self.target_tabs.currentChanged.connect(self._target_tab_changed)

        self.layout_.addRow(self.target_tabs)

        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.addItems(["linear", "nearest"])
        self.layout_.addRow("Method", self.method_combo)
        self._dimension_changed()
        self._refresh_target()

    @staticmethod
    def _new_grid() -> CoordinateGridWidget:
        return CoordinateGridWidget(
            np.array([0.0, 1.0]),
            editable_count=True,
            preserve_shape=False,
            require_complete=True,
            numeric_reference=True,
            disable_singleton_controls=False,
            reset_table_to_reference=False,
            update_table_on_mode_changed=True,
        )

    @property
    def coord_widget(self) -> CoordinateGridWidget:
        return typing.cast("CoordinateGridWidget", self._grid_stack.currentWidget())

    @property
    def uses_manager_target(self) -> bool:
        return self.target_tabs.currentIndex() == 1

    @property
    def _selected_target_dimensions(self) -> tuple[Hashable, ...] | None:
        return self._target_dimensions

    @property
    def _selected_dim(self) -> Hashable | None:
        if self.dim_combo.currentIndex() < 0:
            return None
        return typing.cast(
            "Hashable",
            self.dim_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    def _source_coord_values(self, dim: Hashable) -> npt.NDArray:
        if dim not in self._source_data.coords:
            return np.arange(self._source_data.sizes[dim], dtype=np.float64)
        return np.asarray(self._source_data.coords[dim].values)

    def _source_coord_error(self, dim: Hashable) -> str | None:
        if self.is_batch_mode:
            # The Manager checks all selected scans and identifies the invalid row.
            return None
        return _source_coordinate_error(self._source_coord_values(dim))

    @QtCore.Slot()
    @QtCore.Slot(int)
    def _dimension_changed(self, _index: int | None = None) -> None:
        dim = self._selected_dim
        if dim is None:
            return
        if self._custom_grids:
            self._grid_stack.setCurrentWidget(self._custom_grids[dim])
            return
        template = self._custom_coord_templates.get(dim)
        if isinstance(template, xr.DataArray):
            self.coord_widget.set_reference_coord(template.values)
            self._restore_grid_values(self.coord_widget, template)
            return
        self.coord_widget.count_spin.setEnabled(True)
        self.coord_widget.count_spin.setToolTip("")
        self.coord_widget._reset_table_to_reference = False
        coord = self._source_coord_values(dim)
        if (
            coord.ndim != 1
            or not np.issubdtype(coord.dtype, np.number)
            or np.issubdtype(coord.dtype, np.complexfloating)
        ):
            coord = np.arange(self._source_data.sizes[dim], dtype=np.float64)
        self.coord_widget.set_reference_coord(coord)

    @staticmethod
    def _current_target_node(manager: ImageToolManager, uid: str) -> _ManagedWindowNode:
        node = manager._tool_graph.nodes.get(uid)
        if node is None or not node.is_imagetool:
            raise ValueError("The selected target ImageTool is no longer available.")
        if node.source_state != "fresh" or manager.dependency_status_for_uid(uid) in {
            "changed",
            "missing",
        }:
            raise ValueError("The selected target ImageTool is not current.")
        return node

    def _target_coordinates_error(
        self, source_data: xr.DataArray, target_data: xr.DataArray
    ) -> str | None:
        matching = self._matching_dimensions(source_data, target_data)
        if not matching:
            return "The ImageTools have no matching dimension coordinates."
        if all(
            self._coordinate_error(source_data, target_data, dim) is not None
            for dim in matching
        ):
            return "The ImageTools have no usable matching coordinates."
        return None

    def _candidate_data(
        self,
        manager: ImageToolManager,
        uid: str,
        source_data: xr.DataArray,
    ) -> xr.DataArray:
        node = self._current_target_node(manager, uid)
        target_data = node.data_for_role("displayed", owner_node=node)
        error = self._target_coordinates_error(source_data, target_data)
        if error is not None:
            raise ValueError(error)
        return target_data

    @staticmethod
    def _matching_dimensions(
        data: xr.DataArray, target: xr.DataArray
    ) -> tuple[Hashable, ...]:
        return InterpolationFromInputOperation().target_dimensions(data, target)

    @staticmethod
    def _coordinate_error(
        data: xr.DataArray, target: xr.DataArray, dim: Hashable
    ) -> str | None:
        try:
            InterpolationFromInputOperation(dimensions=(dim,)).validate_inputs(
                data, target
            )
        except (TypeError, ValueError) as exc:
            return str(exc)
        return None

    def _target_eligibility(self) -> Callable[[_ManagedWindowNode], str | None]:
        manager, target = self._manager_target()
        if manager is None or target is None or self.is_batch_mode:
            return lambda _node: (
                "Select a target from an individual ImageTool in Manager."
            )
        try:
            source_uid = manager._node_for_target(target).uid
        except LookupError as exc:
            message = str(exc)
            return lambda _node: message
        coordinate_error = functools.partial(
            self._target_coordinates_error, self._source_data
        )
        check_pending = (
            manager._workspace_controller.loading.pending._pending_coordinate_check(
                coordinate_error
            )
        )

        def check(node: _ManagedWindowNode) -> str | None:
            try:
                if node.uid == source_uid:
                    return "Select another ImageTool as the interpolation target."
                self._current_target_node(manager, node.uid)
                if node.pending_workspace_memory_payload is not None:
                    return check_pending(node)
                return coordinate_error(
                    node.data_for_role("displayed", owner_node=node)
                )
            except (LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
                return str(exc)

        return check

    def _target_data(self) -> xr.DataArray:
        uid = self.target_tool_selector.current_uid
        if self._recorded_target is not None:
            return self._recorded_target
        if uid is None:
            raise ValueError("Select a target ImageTool.")
        manager, _target = self._manager_target()
        if manager is None:
            raise ValueError("The target ImageTool Manager is no longer available.")
        return self._candidate_data(manager, uid, self._source_data)

    @QtCore.Slot()
    def _refresh_target(self) -> None:
        uid = self.target_tool_selector.current_uid
        if uid != self._target_uid:
            self._target_dimensions = None
            self._target_uid = uid
            if uid is not None:
                self._recorded_target = None
        dimensions: tuple[Hashable, ...] = ()
        target_data = None
        error = ""
        try:
            target_data = self._target_data()
            dimensions = self._matching_dimensions(self._source_data, target_data)
        except (LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
            error = str(exc)
        selected = self._target_dimensions
        # Keep missing selected names visible until the user excludes them.
        if selected is not None:
            dimensions = tuple(dict.fromkeys((*dimensions, *selected)))
        with QtCore.QSignalBlocker(self.target_coords_table):
            self.target_coords_table.setRowCount(len(dimensions))
            for row, dim in enumerate(dimensions):
                item = QtWidgets.QTableWidgetItem(str(dim))
                item.setData(QtCore.Qt.ItemDataRole.UserRole, dim)
                item.setFlags(
                    QtCore.Qt.ItemFlag.ItemIsEnabled
                    | QtCore.Qt.ItemFlag.ItemIsUserCheckable
                )
                item.setCheckState(
                    QtCore.Qt.CheckState.Checked
                    if selected is None or dim in selected
                    else QtCore.Qt.CheckState.Unchecked
                )
                self.target_coords_table.setItem(row, 0, item)
                reason = (
                    self._coordinate_error(self._source_data, target_data, dim)
                    if target_data is not None
                    else error
                )
                points = ""
                summary = reason or ""
                if target_data is not None and dim in target_data.coords:
                    coord = target_data.coords[dim]
                    points = f"{self._source_data.sizes.get(dim, 0)} → {coord.size}"
                    if reason is None:
                        values = np.asarray(coord.values)
                        unit = str(coord.attrs.get("units", ""))
                        summary = (
                            f"{values.min():.6g} … {values.max():.6g} {unit}".strip()
                        )
                self.target_coords_table.setItem(
                    row, 1, QtWidgets.QTableWidgetItem(points)
                )
                self.target_coords_table.setItem(
                    row, 2, QtWidgets.QTableWidgetItem(summary)
                )
                item.setToolTip(summary)
        self.target_coords_table.resizeRowsToContents()
        height = typing.cast(
            "QtWidgets.QHeaderView", self.target_coords_table.horizontalHeader()
        ).height()
        height += sum(
            self.target_coords_table.rowHeight(row)
            for row in range(min(len(dimensions), 6))
        )
        self.target_coords_table.setFixedHeight(
            height + 2 * self.target_coords_table.frameWidth() + 2
        )
        self.target_coords_table.setVisible(bool(dimensions))
        self.all_coords_check.setVisible(bool(dimensions))
        self._sync_target_controls()

    @QtCore.Slot()
    def _coordinate_checked(self) -> None:
        self._target_dimensions = tuple(
            typing.cast(
                "QtWidgets.QTableWidgetItem", self.target_coords_table.item(row, 0)
            ).data(QtCore.Qt.ItemDataRole.UserRole)
            for row in range(self.target_coords_table.rowCount())
            if typing.cast(
                "QtWidgets.QTableWidgetItem", self.target_coords_table.item(row, 0)
            ).checkState()
            == QtCore.Qt.CheckState.Checked
        )
        if len(self._target_dimensions) == self.target_coords_table.rowCount():
            with contextlib.suppress(
                LookupError, OSError, RuntimeError, TypeError, ValueError
            ):
                matching = self._matching_dimensions(
                    self._source_data, self._target_data()
                )
                if set(self._target_dimensions) == set(matching):
                    self._target_dimensions = None
        self._sync_target_controls()

    @QtCore.Slot()
    def _toggle_all_coordinates(self) -> None:
        # Qt's partial state is a summary; clicks only select all or clear all.
        self._target_dimensions = () if self._target_dimensions is None else None
        self._refresh_target()

    @QtCore.Slot(int)
    def _target_tab_changed(self, index: int) -> None:
        if index == 1 and hasattr(self, "launch_mode_combo"):
            _set_combo_data(self.launch_mode_combo, "nest")
        self._sync_target_controls()

    def _replacement_is_safe(self) -> bool:
        uid = self.target_tool_selector.current_uid
        if not self.uses_manager_target or uid is None:
            return True
        manager, target = self._manager_target()
        if manager is None or target is None:
            return False
        return not manager._dependency_tracker.transitively_depends_on(
            uid, manager._node_for_target(target).uid
        )

    @QtCore.Slot()
    def _sync_target_controls(self) -> None:
        error = ""
        if not self._manager_targets_available and self._recorded_target is None:
            error = "Select a target from an individual ImageTool in Manager."
        elif self._target_dimensions == ():
            error = "Select at least one coordinate."
        else:
            try:
                target = self._target_data()
                InterpolationFromInputOperation(
                    dimensions=self._target_dimensions
                ).validate_inputs(self._source_data, target)
            except (LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
                error = str(exc)
        status = error or (
            "Using recorded target coordinates. "
            "Select another ImageTool to change the target."
            if self._recorded_target is not None
            else ""
        )
        safe = self._replacement_is_safe()
        if self.uses_manager_target and not safe:
            status = (status + "\n" if status else "") + (
                "Replacement would create a dependency cycle. "
                "Select a child or top-level result."
            )
        self.target_status.setText(status)
        self.target_status.setVisible(bool(self.target_status.text()))
        count = self.target_coords_table.rowCount()
        checked = sum(
            typing.cast(
                "QtWidgets.QTableWidgetItem", self.target_coords_table.item(row, 0)
            ).checkState()
            == QtCore.Qt.CheckState.Checked
            for row in range(count)
        )
        with QtCore.QSignalBlocker(self.all_coords_check):
            self.all_coords_check.setCheckState(
                QtCore.Qt.CheckState.Unchecked
                if not checked
                else QtCore.Qt.CheckState.Checked
                if checked == count
                else QtCore.Qt.CheckState.PartiallyChecked
            )
        valid = not self.uses_manager_target or not error
        ok_button = typing.cast(
            "QtWidgets.QPushButton",
            self.buttonBox.button(QtWidgets.QDialogButtonBox.StandardButton.Ok),
        )
        ok_button.setEnabled(valid)
        self.copy_button.setEnabled(valid)
        if hasattr(self, "launch_mode_combo"):
            replace_index = self.launch_mode_combo.findData("replace")
            model = typing.cast(
                "QtGui.QStandardItemModel", self.launch_mode_combo.model()
            )
            typing.cast("QtGui.QStandardItem", model.item(replace_index)).setEnabled(
                safe
            )
            if self.launch_mode == "replace" and not safe:
                _set_combo_data(self.launch_mode_combo, "nest")

    def _target_values(self) -> npt.NDArray:
        values = np.asarray(self.coord_widget.new_coord, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError("Target coordinates must be one-dimensional.")
        if not np.all(np.isfinite(values)):
            raise ValueError("Target coordinates must be finite.")
        return values

    def _custom_indexer(
        self, dim: Hashable, values: npt.NDArray
    ) -> npt.NDArray | xr.DataArray:
        template = self._custom_coord_templates.get(dim)
        # Editing the method alone must not change the precision of a saved grid.
        if template is not None and np.array_equal(values, np.asarray(template)):
            return template
        return (
            template.copy(data=values) if isinstance(template, xr.DataArray) else values
        )

    def source_transform_operation(
        self,
    ) -> InterpolationOperation | InterpolationFromInputOperation:
        method = typing.cast(
            "typing.Literal['linear', 'nearest']", self.method_combo.currentText()
        )
        if self.uses_manager_target:
            if self._target_dimensions == ():
                raise ValueError("Select at least one coordinate.")
            operation = InterpolationFromInputOperation(
                dimensions=self._target_dimensions, method=method
            )
            operation.validate_inputs(self._source_data, self._target_data())
            return operation
        if self._custom_grids:
            for dim in self._custom_grids:
                source_error = self._source_coord_error(dim)
                if source_error is not None:
                    raise ValueError(source_error)
            return InterpolationOperation(
                coords={
                    dim: self._custom_indexer(dim, grid.new_coord)
                    for dim, grid in self._custom_grids.items()
                },
                method=method,
            )
        dim = self._selected_dim
        if dim is None:
            raise ValueError("No dimension selected")
        source_error = self._source_coord_error(dim)
        if source_error is not None:
            raise ValueError(source_error)
        return InterpolationOperation(
            coords={dim: self._custom_indexer(dim, self._target_values())},
            method=method,
        )

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if isinstance(operation, InterpolationFromInputOperation):
            self.target_tabs.setCurrentIndex(1)
            self._target_dimensions = operation.dimensions
            _set_combo_text(self.method_combo, operation.method)
            self._refresh_target()
            return
        if not isinstance(operation, InterpolationOperation):
            return
        self.target_tabs.setCurrentIndex(0)
        for grid in self._custom_grids.values():
            self._grid_stack.removeWidget(grid)
            grid.deleteLater()
        self._custom_grids.clear()
        self._grid_stack.setCurrentWidget(self._grid_widget)
        with QtCore.QSignalBlocker(self.dim_combo):
            self.dim_combo.clear()
            for dim in self._source_data.dims:
                self.dim_combo.addItem(str(dim), userData=dim)
        self.custom_summary.hide()
        coords = operation.decoded_coords
        self._custom_coord_templates = coords
        if len(coords) > 1:
            with QtCore.QSignalBlocker(self.dim_combo):
                self.dim_combo.clear()
                for dim, values in coords.items():
                    if dim not in self._source_data.dims:
                        raise ValueError(f"Dimension {dim!r} is not available")
                    grid = self._new_grid()
                    grid.set_reference_coord(
                        np.asarray(values)
                        if isinstance(values, xr.DataArray)
                        else self._source_coord_values(dim)
                    )
                    self._restore_grid_values(grid, values)
                    self._custom_grids[dim] = grid
                    self._grid_stack.addWidget(grid)
                    self.dim_combo.addItem(str(dim), userData=dim)
            self.custom_summary.setText(
                "Interpolating coordinates: " + ", ".join(str(dim) for dim in coords)
            )
            self.custom_summary.show()
            self._dimension_changed()
        else:
            ((dim, values),) = coords.items()
            if not _set_combo_data(self.dim_combo, dim):
                raise ValueError(f"Dimension {dim!r} is not available")
            self._dimension_changed()
            self._restore_grid_values(self.coord_widget, values)
        if not _set_combo_text(self.method_combo, operation.method):
            raise ValueError(
                f"Interpolation method {operation.method!r} is not available"
            )

    @staticmethod
    def _restore_grid_values(
        grid: CoordinateGridWidget, values: npt.NDArray | xr.DataArray
    ) -> None:
        labeled = isinstance(values, xr.DataArray)
        grid._reset_table_to_reference = labeled
        grid.count_spin.setDisabled(labeled)
        grid.count_spin.setToolTip(
            "The count is fixed to preserve the labeled target coordinates."
            if labeled
            else ""
        )
        values = np.asarray(values)
        with (
            QtCore.QSignalBlocker(grid.spin0),
            QtCore.QSignalBlocker(grid.spin1),
            QtCore.QSignalBlocker(grid.count_spin),
        ):
            grid.count_spin.setValue(int(values.size))
            grid.spin0.setValue(float(values[0]))
            if grid.mode_combo.currentText() == "Delta":
                grid.spin1.setValue(
                    float(values[1] - values[0]) if values.size > 1 else 1.0
                )
            else:
                grid.spin1.setValue(float(values[-1]))
        grid._set_table_values(values.astype(np.float64, copy=False))

    def restore_manager_target(
        self,
        operation: InterpolationFromInputOperation,
        uid: str | None,
        *,
        recorded_data: xr.DataArray | None = None,
    ) -> None:
        self.target_tool_selector.set_current_uid(uid)
        self._recorded_target = recorded_data
        self.restore_transform_operation(operation)

    def _copy_code_for_operations(
        self,
        operations: Sequence[ToolProvenanceOperation],
        input_name: str,
    ) -> str:
        if not self.uses_manager_target:
            return super()._copy_code_for_operations(operations, input_name)
        target_name = "target" if input_name != "target" else "reference"
        manager, _target = self._manager_target()
        uid = self.target_tool_selector.current_uid
        if manager is not None and uid is not None:
            node = manager._tool_graph.nodes[uid]
            if node.imagetool is not None:
                candidate = node.slicer_area.watched_data_name
                if (
                    candidate
                    and candidate != input_name
                    and erlab.utils.misc._is_valid_identifier(candidate)
                ):
                    target_name = candidate
        return self.source_transform_operation().expression_code_with_inputs(
            input_name, {"target": target_name}
        )

    def _accept_manager_target(self) -> None:
        manager, target = self._manager_target()
        if manager is None or target is None:
            raise ValueError("Select a target from an individual ImageTool in Manager.")
        current_node = manager._node_for_target(target)
        uid = self.target_tool_selector.current_uid
        if uid is None:
            raise ValueError("Select a target ImageTool.")
        operation = self.source_transform_operation()
        if self.launch_mode == "replace" and not self._replacement_is_safe():
            raise ValueError(
                "Replacement would create a dependency cycle. Select a child or "
                "top-level result."
            )

        self._submit_transform(
            manager,
            operation,
            data=Follow(current_node.uid, "displayed"),
            target=Follow(uid, "displayed"),
            output_name="interpolated",
        )

    @QtCore.Slot()
    def accept(self) -> None:
        if self.uses_manager_target:
            try:
                self.source_transform_operation()
                if self.is_provenance_edit_mode:
                    super().accept()
                    return
                self._accept_manager_target()
            except (LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
                QtWidgets.QMessageBox.warning(self, "Cannot Interpolate", str(exc))
                return
            QtWidgets.QDialog.accept(self)
            return
        dim = self._selected_dim
        if dim is None:
            QtWidgets.QMessageBox.warning(
                self, "No Dimension Selected", "Choose a dimension to interpolate."
            )
            return

        source_error = self._source_coord_error(dim)
        if source_error is not None:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Source Coordinate",
                source_error,
            )
            return

        try:
            self._target_values()
        except Exception as exc:
            _show_warning_with_traceback(
                self,
                "Invalid Target Coordinates",
                str(exc),
            )
            return

        super().accept()


class _UniformInterpolationDialog(DataTransformDialog):
    """Set the point count for each selected dimension of the current grid."""

    title = "Interpolate Uniform Grid"
    enable_copy = True
    operation_types = (UniformInterpolationOperation,)

    def setup_widgets(self) -> None:
        self._source_data = self.data
        self.dim_checks: dict[Hashable, QtWidgets.QCheckBox] = {}
        self.size_spins: dict[Hashable, QtWidgets.QSpinBox] = {}

        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_layout = QtWidgets.QGridLayout(dim_group)
        dim_layout.addWidget(QtWidgets.QLabel("Dimension"), 0, 0)
        dim_layout.addWidget(QtWidgets.QLabel("Point Count"), 0, 1)
        for row, dim in enumerate(self._source_data.dims, start=1):
            check = QtWidgets.QCheckBox(str(dim))
            size_spin = QtWidgets.QSpinBox()
            size_spin.setRange(1, 10_000_000)
            size_spin.setValue(self._source_data.sizes[dim])
            size_spin.setEnabled(False)
            check.toggled.connect(size_spin.setEnabled)
            self.dim_checks[dim] = check
            self.size_spins[dim] = size_spin
            dim_layout.addWidget(check, row, 0)
            dim_layout.addWidget(size_spin, row, 1)
        self.layout_.addRow(dim_group)

        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.addItems(["linear", "nearest"])
        self.layout_.addRow("Method", self.method_combo)

    @property
    def _sizes(self) -> dict[Hashable, int]:
        return {
            dim: self.size_spins[dim].value()
            for dim, check in self.dim_checks.items()
            if check.isChecked()
        }

    def source_transform_operation(self) -> UniformInterpolationOperation:
        if not (sizes := self._sizes):
            raise ValueError("No dimensions selected")
        return UniformInterpolationOperation(
            sizes=sizes,
            method=typing.cast(
                "typing.Literal['linear', 'nearest']",
                self.method_combo.currentText(),
            ),
        )

    @QtCore.Slot()
    def accept(self) -> None:
        sizes = self._sizes
        if not sizes:
            QtWidgets.QMessageBox.warning(
                self,
                "No Dimensions Selected",
                "Choose at least one dimension to interpolate.",
            )
            return
        if not self.is_batch_mode:
            for dim in sizes:
                error = _source_coordinate_error(
                    np.asarray(self._source_data[dim].values)
                )
                if error is not None:
                    QtWidgets.QMessageBox.warning(
                        self,
                        "Invalid Source Coordinate",
                        f"{error} Check the coordinate for {dim!r}.",
                    )
                    return
        super().accept()

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(operation, UniformInterpolationOperation):
            return
        for check in self.dim_checks.values():
            check.setChecked(False)
        for dim, size in operation.sizes.items():
            if dim not in self.dim_checks:
                raise ValueError(f"Dimension {dim!r} is not available")
            self.dim_checks[dim].setChecked(True)
            _set_spin_value(
                self.size_spins[dim],
                size,
                label=f"Interpolation size for {dim!r}",
            )
        if not _set_combo_text(self.method_combo, operation.method):
            raise ValueError(
                f"Interpolation method {operation.method!r} is not available"
            )


class _ImageTransformDialog(DataTransformDialog):
    """Check a single image with the same rules as each scan in a batch."""

    def preflight_data(self, data: xr.DataArray) -> None:
        if not self.is_batch_mode:
            for operation in self.source_operations():
                operation.validate_batch_input(data)

    def _handle_process_error(self, exc: BaseException) -> bool:
        if not isinstance(exc, (TypeError, ValueError, FileNotFoundError, ImportError)):
            return False
        QtWidgets.QMessageBox.warning(self, f"Cannot Apply {self.title}", str(exc))
        return True


class _ImageDerivativeDialog(_ImageTransformDialog):
    """Apply an image derivative with the selected method and dimensions."""

    title = "Image Derivative"
    enable_copy = True
    operation_types = (ImageDerivativeOperation,)
    _METHODS: typing.ClassVar[tuple[tuple[str, str], ...]] = (
        ("diffn", "Derivative"),
        ("scaled_laplace", "Scaled Laplace"),
        ("curvature1d", "1D Curvature"),
        ("curvature", "2D Curvature"),
        ("minimum_gradient", "Minimum Gradient"),
    )

    def setup_widgets(self) -> None:
        self._source_data = self.data
        self.method_combo = QtWidgets.QComboBox()
        for method, label in self._METHODS:
            self.method_combo.addItem(label, userData=method)
        self.method_combo.currentIndexChanged.connect(self._sync_method_controls)
        self.layout_.addRow("Method", self.method_combo)

        self.dimension_label = QtWidgets.QLabel("Dimension")
        self.dimension_combo = QtWidgets.QComboBox()
        for dim in self._source_data.dims:
            self.dimension_combo.addItem(str(dim), userData=dim)
        self.layout_.addRow(self.dimension_label, self.dimension_combo)

        self.order_label = QtWidgets.QLabel("Order")
        self.order_spin = QtWidgets.QSpinBox()
        self.order_spin.setRange(1, 9)
        self.order_spin.setValue(2)
        self.layout_.addRow(self.order_label, self.order_spin)

        self.a0_label = QtWidgets.QLabel("a₀")
        self.a0_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False,
            exact_float=True,
        )
        self.a0_spin.setRange(1e-12, 1e12)
        self.a0_spin.setDecimals(8)
        self.a0_spin.setValue(1.0)
        self.layout_.addRow(self.a0_label, self.a0_spin)

        self.factor_label = QtWidgets.QLabel("Factor")
        self.factor_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False,
            exact_float=True,
        )
        self.factor_spin.setRange(-1e12, 1e12)
        self.factor_spin.setDecimals(8)
        self.factor_spin.setValue(1.0)
        self.layout_.addRow(self.factor_label, self.factor_spin)
        self._sync_method_controls()

    @property
    def _method(self) -> str:
        return str(self.method_combo.currentData(QtCore.Qt.ItemDataRole.UserRole))

    @property
    def _dimension(self) -> Hashable:
        if self.dimension_combo.currentIndex() < 0:
            raise ValueError("Derivative input has no dimensions")
        return typing.cast(
            "Hashable",
            self.dimension_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    @QtCore.Slot()
    @QtCore.Slot(int)
    def _sync_method_controls(self, _index: int | None = None) -> None:
        method = self._method
        uses_dimension = method in {"diffn", "curvature1d"}
        uses_order = method == "diffn"
        uses_a0 = method in {"curvature1d", "curvature"}
        uses_factor = method in {"scaled_laplace", "curvature"}
        self.dimension_label.setVisible(uses_dimension)
        self.dimension_combo.setVisible(uses_dimension)
        self.order_label.setVisible(uses_order)
        self.order_spin.setVisible(uses_order)
        self.a0_label.setVisible(uses_a0)
        self.a0_spin.setVisible(uses_a0)
        self.factor_label.setVisible(uses_factor)
        self.factor_spin.setVisible(uses_factor)

    def source_transform_operation(self) -> ImageDerivativeOperation:
        method = self._method
        kwargs: dict[str, typing.Any]
        if method == "diffn":
            kwargs = {"coord": self._dimension, "order": self.order_spin.value()}
        elif method == "scaled_laplace":
            kwargs = {"factor": self.factor_spin.value()}
        elif method == "curvature1d":
            kwargs = {"along": self._dimension, "a0": self.a0_spin.value()}
        elif method == "curvature":
            kwargs = {
                "a0": self.a0_spin.value(),
                "factor": self.factor_spin.value(),
            }
        else:
            kwargs = {}
        return ImageDerivativeOperation(
            method=typing.cast(
                "typing.Literal['diffn', 'scaled_laplace', 'curvature1d', "
                "'curvature', 'minimum_gradient']",
                method,
            ),
            kwargs=typing.cast("dict[Hashable, typing.Any]", kwargs),
        )

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(operation, ImageDerivativeOperation):
            return
        if not _set_combo_data(self.method_combo, operation.method):
            raise ValueError(f"Derivative method {operation.method!r} is not available")
        kwargs = typing.cast("dict[str, typing.Any]", dict(operation.kwargs))
        dimension = kwargs.get("coord", kwargs.get("along"))
        if dimension is not None and not _set_combo_data(
            self.dimension_combo, dimension
        ):
            raise ValueError(f"Dimension {dimension!r} is not available")
        if "order" in kwargs:
            _set_spin_value(
                self.order_spin,
                int(kwargs["order"]),
                label="Derivative order",
            )
        if "a0" in kwargs:
            _set_spin_value(
                self.a0_spin,
                float(kwargs["a0"]),
                label="Derivative a0",
            )
        if "factor" in kwargs:
            _set_spin_value(
                self.factor_spin,
                float(kwargs["factor"]),
                label="Derivative factor",
            )
        self._sync_method_controls()


class _DenoiseDialog(_ImageTransformDialog):
    """Denoise the energy and angle planes of an image."""

    title = "Denoise"
    enable_copy = True
    operation_types = (DenoiseOperation,)

    def setup_widgets(self) -> None:
        self.along_combo = QtWidgets.QComboBox()
        for dim in self.data.dims:
            if isinstance(dim, str) and dim != "eV":
                self.along_combo.addItem(dim, userData=dim)
        _set_combo_data(self.along_combo, "alpha")
        self.layout_.addRow("Angle dimension", self.along_combo)

        self.energy_spin = QtWidgets.QSpinBox()
        self.angle_spin = QtWidgets.QSpinBox()
        for spin in (self.energy_spin, self.angle_spin):
            spin.setRange(1, 10000)
            spin.setValue(300)
        self.layout_.addRow("Energy pixels", self.energy_spin)
        self.layout_.addRow("Angle pixels", self.angle_spin)

        self.tta_check = QtWidgets.QCheckBox("Average over 8 orientations")
        self.scale_check = QtWidgets.QCheckBox("Restore intensity scale")
        self.size_check = QtWidgets.QCheckBox("Restore original grid")
        for check in (self.tta_check, self.scale_check, self.size_check):
            check.setChecked(True)
            self.layout_.addRow(check)
        self.threads_spin = QtWidgets.QSpinBox()
        self.threads_spin.setRange(0, 1024)
        self.threads_spin.setSpecialValueText("Automatic")
        self.threads_spin.setToolTip(
            "ONNX Runtime CPU threads. Automatic also allows up to four concurrent "
            "orientations with the bundled model."
        )
        self.layout_.addRow("# of threads", self.threads_spin)

        self.provider_combo = QtWidgets.QComboBox()
        for label, provider in (
            ("Automatic", "auto"),
            ("CPU", "cpu"),
            ("CUDA", "cuda"),
            ("CoreML", "coreml"),
        ):
            self.provider_combo.addItem(label, userData=provider)
        self.provider_combo.setToolTip(
            "Automatic uses CUDA, then CoreML, then CPU, when available."
        )
        self.layout_.addRow("Execution provider", self.provider_combo)

        self._model_path: str | None = None
        self.model_label = QtWidgets.QLabel()
        self.model_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.layout_.addRow("Model", self.model_label)
        model_buttons = QtWidgets.QHBoxLayout()
        self.choose_model_btn = QtWidgets.QPushButton("Choose model…")
        self.use_bundled_model_btn = QtWidgets.QPushButton("Use bundled model")
        model_buttons.addWidget(self.choose_model_btn)
        model_buttons.addWidget(self.use_bundled_model_btn)
        self.layout_.addRow(model_buttons)
        self.choose_model_btn.clicked.connect(self._choose_model)
        self.use_bundled_model_btn.clicked.connect(self._use_bundled_model)
        self._update_model_label()

    def _update_model_label(self) -> None:
        self.model_label.setText(
            "Bundled model"
            if self._model_path is None
            else QtCore.QFileInfo(self._model_path).fileName()
        )
        self.model_label.setToolTip(
            "Use the model included with ERLabPy."
            if self._model_path is None
            else QtCore.QDir.toNativeSeparators(self._model_path)
        )
        self.use_bundled_model_btn.setVisible(self._model_path is not None)

    @QtCore.Slot()
    def _choose_model(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Choose ONNX model",
            self._model_path or "",
            "ONNX models (*.onnx);;All files (*)",
        )
        if path:
            self._model_path = path
            self._update_model_label()

    @QtCore.Slot()
    def _use_bundled_model(self) -> None:
        self._model_path = None
        self._update_model_label()

    def source_transform_operation(self) -> DenoiseOperation:
        along = self.along_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
        if not isinstance(along, str) or (
            not self.is_batch_mode and "eV" not in self.data.dims
        ):
            raise ValueError(
                "Denoising requires energy and angle dimensions. "
                "Choose a scan with 'eV' and a named angle dimension."
            )
        return DenoiseOperation(
            along=along,
            resize=(self.energy_spin.value(), self.angle_spin.value()),
            model_path=self._model_path,
            tta=self.tta_check.isChecked(),
            restore_scale=self.scale_check.isChecked(),
            restore_size=self.size_check.isChecked(),
            num_threads=self.threads_spin.value(),
            provider=self.provider_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    def restore_transform_operation(self, operation: ToolProvenanceOperation) -> None:
        if not isinstance(operation, DenoiseOperation):
            return
        if not _set_combo_data(self.along_combo, operation.along):
            raise ValueError(f"Dimension {operation.along!r} is not available")
        resize = (
            (operation.resize, operation.resize)
            if isinstance(operation.resize, int)
            else operation.resize
        )
        _set_spin_value(self.energy_spin, resize[0], label="Energy pixels")
        _set_spin_value(self.angle_spin, resize[1], label="Angle pixels")
        _set_spin_value(
            self.threads_spin, operation.num_threads, label="Number of threads"
        )
        _set_combo_data(self.provider_combo, operation.provider)
        self._model_path = operation.model_path
        self._update_model_label()
        self.tta_check.setChecked(operation.tta)
        self.scale_check.setChecked(operation.restore_scale)
        self.size_check.setChecked(operation.restore_size)


class _RemoveMeshDialog(_ImageTransformDialog):
    """Remove a mesh pattern or extract the mesh."""

    title = "Remove Mesh"
    enable_copy = True
    operation_types = (RemoveMeshOperation,)

    def setup_widgets(self) -> None:
        self._source_data = self.data

        self.output_combo = QtWidgets.QComboBox()
        self.output_combo.addItem("Corrected Data", userData="corrected")
        self.output_combo.addItem("Extracted Mesh", userData="mesh")
        self.layout_.addRow("Output", self.output_combo)

        self.peak_spins: list[tuple[QtWidgets.QSpinBox, QtWidgets.QSpinBox]] = []
        peak_group = QtWidgets.QGroupBox("First-order Peaks")
        peak_layout = QtWidgets.QGridLayout(peak_group)
        peak_layout.addWidget(QtWidgets.QLabel("Point"), 0, 0)
        peak_layout.addWidget(QtWidgets.QLabel("alpha index"), 0, 1)
        peak_layout.addWidget(QtWidgets.QLabel("eV index"), 0, 2)
        alpha_max = max(0, self._source_data.sizes.get("alpha", 1) - 1)
        energy_max = max(0, self._source_data.sizes.get("eV", 1) - 1)
        hint = QtWidgets.QLabel(
            "Enter two distinct peaks in the unpadded Fourier image. "
            "Indices start at zero."
        )
        hint.setWordWrap(True)
        peak_layout.addWidget(hint, 4, 0, 1, 3)
        for row, label in enumerate(("Center", "Peak 1", "Peak 2"), start=1):
            alpha_spin = QtWidgets.QSpinBox()
            energy_spin = QtWidgets.QSpinBox()
            alpha_spin.setRange(0, alpha_max)
            energy_spin.setRange(0, energy_max)
            alpha_spin.setValue((alpha_max + 1) // 2)
            energy_spin.setValue((energy_max + 1) // 2)
            self.peak_spins.append((alpha_spin, energy_spin))
            peak_layout.addWidget(QtWidgets.QLabel(label), row, 0)
            peak_layout.addWidget(alpha_spin, row, 1)
            peak_layout.addWidget(energy_spin, row, 2)
        self.layout_.addRow(peak_group)

        self.method_combo = QtWidgets.QComboBox()
        for method in ("constant", "gaussian", "circular"):
            self.method_combo.addItem(method.title(), userData=method)
        self.layout_.addRow("Mask Method", self.method_combo)

        self.order_spin = QtWidgets.QSpinBox()
        self.order_spin.setRange(0, 9)
        self.order_spin.setValue(3)
        self.layout_.addRow("Order", self.order_spin)

        self.n_pad_spin = QtWidgets.QSpinBox()
        self.n_pad_spin.setRange(0, 9999)
        self.n_pad_spin.setValue(90)
        self.layout_.addRow("Padding", self.n_pad_spin)

        self.roi_hw_spin = QtWidgets.QSpinBox()
        self.roi_hw_spin.setRange(0, 9999)
        self.roi_hw_spin.setValue(25)
        self.layout_.addRow("ROI Half-width", self.roi_hw_spin)

        self.k_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False,
            exact_float=True,
        )
        self.k_spin.setRange(-1e12, 1e12)
        self.k_spin.setDecimals(8)
        self.k_spin.setValue(0.5)
        self.layout_.addRow("Threshold k", self.k_spin)

        self.feather_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False,
            exact_float=True,
        )
        self.feather_spin.setRange(0.0, 1e12)
        self.feather_spin.setDecimals(8)
        self.feather_spin.setValue(3.0)
        self.layout_.addRow("Feather", self.feather_spin)

        self.undo_edge_check = QtWidgets.QCheckBox()
        self.layout_.addRow("Undo Edge Correction", self.undo_edge_check)

    @property
    def _first_order_peaks(
        self,
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        values = tuple(
            (alpha_spin.value(), energy_spin.value())
            for alpha_spin, energy_spin in self.peak_spins
        )
        return typing.cast(
            "tuple[tuple[int, int], tuple[int, int], tuple[int, int]]",
            values,
        )

    @property
    def graph_output_name(self) -> str:
        return str(self.output_combo.currentData())

    def source_transform_operation(self) -> RemoveMeshOperation:
        return RemoveMeshOperation(
            first_order_peaks=self._first_order_peaks,
            order=self.order_spin.value(),
            n_pad=self.n_pad_spin.value(),
            roi_hw=self.roi_hw_spin.value(),
            k=self.k_spin.value(),
            feather=self.feather_spin.value(),
            undo_edge_correction=self.undo_edge_check.isChecked(),
            method=typing.cast(
                "typing.Literal['constant', 'gaussian', 'circular']",
                self.method_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            ),
            output=typing.cast(
                "typing.Literal['corrected', 'mesh']",
                self.output_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            ),
        )

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(operation, RemoveMeshOperation):
            return
        if not _set_combo_data(self.output_combo, operation.output):
            raise ValueError(f"Mesh output {operation.output!r} is not available")
        if not _set_combo_data(self.method_combo, operation.method):
            raise ValueError(f"Mesh method {operation.method!r} is not available")
        for spins, peak in zip(
            self.peak_spins, operation.first_order_peaks, strict=True
        ):
            for spin, value in zip(spins, peak, strict=True):
                if not spin.minimum() <= value <= spin.maximum():
                    raise ValueError(
                        f"Mesh peak index {value} is outside the input data"
                    )
                spin.setValue(value)
        _set_spin_value(self.order_spin, operation.order, label="Mesh order")
        _set_spin_value(self.n_pad_spin, operation.n_pad, label="Mesh padding")
        _set_spin_value(
            self.roi_hw_spin,
            operation.roi_hw,
            label="Mesh ROI half-width",
        )
        _set_spin_value(self.k_spin, operation.k, label="Mesh threshold k")
        _set_spin_value(
            self.feather_spin,
            operation.feather,
            label="Mesh feather",
        )
        self.undo_edge_check.setChecked(operation.undo_edge_correction)


class SortByDialog(DataTransformDialog):
    title = "Sort By"
    enable_copy = True
    operation_types = (SortByOperation,)

    def setup_widgets(self) -> None:
        source_data = self.data

        sort_keys: list[Hashable] = list(source_data.dims)
        for name, coord in source_data.coords.items():
            if name in sort_keys:
                continue
            if (
                coord.ndim == 1
                and len(coord.dims) == 1
                and coord.dims[0] in source_data.dims
            ):
                sort_keys.append(name)

        key_group = QtWidgets.QGroupBox("Sort Keys")
        key_layout = QtWidgets.QVBoxLayout()
        key_group.setLayout(key_layout)

        self.key_table = QtWidgets.QTableWidget()
        self.key_table.setObjectName("sortby_key_table")
        self.key_table.setColumnCount(1)
        self.key_table.setHorizontalHeaderLabels(["Coordinate"])
        self.key_table.setRowCount(len(sort_keys))
        self.key_table.setAlternatingRowColors(True)
        self.key_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.key_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.key_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )

        item_flags = (
            QtCore.Qt.ItemFlag.ItemIsUserCheckable
            | QtCore.Qt.ItemFlag.ItemIsSelectable
            | QtCore.Qt.ItemFlag.ItemIsEnabled
        )
        for row, key in enumerate(sort_keys):
            item = QtWidgets.QTableWidgetItem(str(key))
            item.setFlags(item_flags)
            item.setCheckState(QtCore.Qt.CheckState.Unchecked)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, key)
            self.key_table.setItem(row, 0, item)
        # ImageTool data always contributes at least one dimension-backed sort key.
        if self.key_table.rowCount() != 0:  # pragma: no branch
            self.key_table.selectRow(0)

        header = typing.cast("QtWidgets.QHeaderView", self.key_table.horizontalHeader())
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.key_table.resizeRowsToContents()

        move_layout = QtWidgets.QHBoxLayout()
        self.move_up_button = QtWidgets.QPushButton("Move Up")
        self.move_up_button.setObjectName("sortby_move_up_button")
        self.move_down_button = QtWidgets.QPushButton("Move Down")
        self.move_down_button.setObjectName("sortby_move_down_button")
        self.move_up_button.clicked.connect(lambda: self._move_selected_row(-1))
        self.move_down_button.clicked.connect(lambda: self._move_selected_row(1))
        move_layout.addWidget(self.move_up_button)
        move_layout.addWidget(self.move_down_button)

        key_layout.addWidget(self.key_table)
        key_layout.addLayout(move_layout)

        self.ascending_combo = QtWidgets.QComboBox()
        self.ascending_combo.setObjectName("sortby_direction_combo")
        self.ascending_combo.addItem("Ascending", userData=True)
        self.ascending_combo.addItem("Descending", userData=False)

        self.layout_.addRow(key_group)
        self.layout_.addRow("Direction", self.ascending_combo)

    @property
    def _sort_keys(self) -> tuple[Hashable, ...]:
        keys: list[Hashable] = []
        for row in range(self.key_table.rowCount()):
            item = self.key_table.item(row, 0)
            if item is None:
                continue
            if item.checkState() == QtCore.Qt.CheckState.Checked:
                keys.append(
                    typing.cast(
                        "Hashable",
                        item.data(QtCore.Qt.ItemDataRole.UserRole),
                    )
                )
        return tuple(keys)

    @QtCore.Slot()
    def _move_selected_row(self, offset: int) -> None:
        row = self.key_table.currentRow()
        target_row = row + offset
        if row < 0 or target_row < 0 or target_row >= self.key_table.rowCount():
            return
        item = self.key_table.takeItem(row, 0)
        target_item = self.key_table.takeItem(target_row, 0)
        if item is None or target_item is None:
            return
        self.key_table.setItem(row, 0, target_item)
        self.key_table.setItem(target_row, 0, item)
        self.key_table.selectRow(target_row)

    def source_transform_operation(
        self,
    ) -> SortByOperation:
        sort_keys = self._sort_keys
        if not sort_keys:
            raise ValueError("No sort keys selected")
        return SortByOperation(
            variables=sort_keys,
            ascending=bool(
                self.ascending_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
            ),
        )

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            SortByOperation,
        ):
            return
        row_items: list[tuple[Hashable, QtWidgets.QTableWidgetItem]] = []
        for row in range(self.key_table.rowCount()):
            item = self.key_table.item(row, 0)
            if item is None:
                continue
            key = item.data(QtCore.Qt.ItemDataRole.UserRole)
            row_items.append((key, item))

        item_by_key = dict(row_items)
        missing = [key for key in operation.variables if key not in item_by_key]
        if missing:
            raise ValueError(f"Sort keys {missing!r} are not available")

        selected_keys = set(operation.variables)
        ordered_keys = [
            *operation.variables,
            *(key for key, _item in row_items if key not in selected_keys),
        ]
        for row in range(self.key_table.rowCount()):
            self.key_table.takeItem(row, 0)
        for row, key in enumerate(ordered_keys):
            item = item_by_key[key]
            item.setCheckState(
                QtCore.Qt.CheckState.Checked
                if key in selected_keys
                else QtCore.Qt.CheckState.Unchecked
            )
            self.key_table.setItem(row, 0, item)
        if ordered_keys:
            self.key_table.selectRow(0)
        if not _set_combo_data(self.ascending_combo, operation.ascending):
            raise ValueError("Sort direction is not available")

    @QtCore.Slot()
    def accept(self) -> None:
        if not self._sort_keys:
            QtWidgets.QMessageBox.warning(
                self,
                "No Sort Keys Selected",
                "Choose at least one coordinate to sort by.",
            )
            return
        super().accept()


class LeadingEdgeDialog(DataTransformDialog):
    title = "Leading Edge"
    enable_copy = True
    operation_types = (LeadingEdgeOperation,)

    def setup_widgets(self) -> None:
        self.dim_combo = QtWidgets.QComboBox()
        for dim in self.data.dims:
            self.dim_combo.addItem(str(dim), userData=dim)
        ev_index = self.dim_combo.findData("eV", QtCore.Qt.ItemDataRole.UserRole)
        if ev_index >= 0:
            self.dim_combo.setCurrentIndex(ev_index)
        self.layout_.addRow("Dimension", self.dim_combo)

        self.fraction_spin = QtWidgets.QDoubleSpinBox()
        self.fraction_spin.setDecimals(6)
        self.fraction_spin.setRange(0.000001, 1.0)
        self.fraction_spin.setSingleStep(0.05)
        self.fraction_spin.setValue(0.5)
        self.layout_.addRow("Fraction", self.fraction_spin)

        self.direction_combo = QtWidgets.QComboBox()
        self.direction_combo.addItem("Positive", userData="positive")
        self.direction_combo.addItem("Negative", userData="negative")
        self.layout_.addRow("Direction", self.direction_combo)

    @property
    def _selected_dim(self) -> Hashable:
        if self.dim_combo.currentIndex() < 0:
            raise ValueError("No dimension selected. Choose a dimension to process.")
        return typing.cast(
            "Hashable",
            self.dim_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    @property
    def _direction(self) -> typing.Literal["positive", "negative"]:
        return typing.cast(
            "typing.Literal['positive', 'negative']",
            self.direction_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    def _validate_input(self, data: xr.DataArray) -> None:
        dim = self._selected_dim
        if dim not in data.dims:
            raise ValueError(
                f"Dimension {dim!r} is not available. "
                "Choose a dimension present in all inputs."
            )
        if data.ndim < 2:
            raise ValueError(
                "Leading Edge removes one dimension. "
                "Choose data with at least two dimensions."
            )
        error = _source_coordinate_error(np.asarray(data[dim].values))
        if error is not None:
            raise ValueError(f"{error} Check the coordinate for {dim!r}.")

    def preflight_data(self, data: xr.DataArray) -> None:
        # Batch settings are shared. Check the coordinate on each selected row.
        if self.is_batch_mode:
            self._validate_input(data)

    def source_transform_operation(self) -> LeadingEdgeOperation:
        if not self.is_batch_mode:
            self._validate_input(self.data)
        return LeadingEdgeOperation(
            fraction=float(self.fraction_spin.value()),
            dim=self._selected_dim,
            direction=self._direction,
        )

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(operation, LeadingEdgeOperation):
            return
        if not _set_combo_data(self.dim_combo, operation.dim):
            raise ValueError(f"Dimension {operation.dim!r} is not available")
        self.fraction_spin.setValue(float(operation.fraction))
        if not _set_combo_data(self.direction_combo, operation.direction):
            raise ValueError(f"Direction {operation.direction!r} is not available")

    @QtCore.Slot()
    def accept(self) -> None:
        if not self.is_batch_mode:
            try:
                self._validate_input(self.data)
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(
                    self, "Invalid Source Coordinate", str(exc)
                )
                return
        super().accept()


class CoarsenDialog(DataTransformDialog):
    title = "Coarsen"
    enable_copy = True
    operation_types = (CoarsenOperation,)

    def setup_widgets(self) -> None:
        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_layout = QtWidgets.QGridLayout()
        dim_group.setLayout(dim_layout)

        dim_layout.addWidget(QtWidgets.QLabel("Dimension"), 0, 0)
        dim_layout.addWidget(QtWidgets.QLabel("Window Size"), 0, 1)

        self.dim_checks: dict[Hashable, QtWidgets.QCheckBox] = {}
        self.window_spins: dict[Hashable, QtWidgets.QSpinBox] = {}

        for row, dim in enumerate(self.data.dims, start=1):
            check = QtWidgets.QCheckBox(str(dim))
            spin = QtWidgets.QSpinBox()
            spin.setRange(1, 2_147_483_647)
            spin.setValue(3)
            spin.setEnabled(False)
            check.toggled.connect(spin.setEnabled)

            self.dim_checks[dim] = check
            self.window_spins[dim] = spin

            dim_layout.addWidget(check, row, 0)
            dim_layout.addWidget(spin, row, 1)

        options_group = QtWidgets.QGroupBox("Options")
        options_layout = QtWidgets.QFormLayout()
        options_group.setLayout(options_layout)

        self.boundary_combo = QtWidgets.QComboBox()
        self.boundary_combo.addItems(["exact", "trim", "pad"])
        self.boundary_combo.setCurrentText("trim")
        options_layout.addRow("Boundary", self.boundary_combo)

        self.side_combo = QtWidgets.QComboBox()
        self.side_combo.addItems(["left", "right"])
        options_layout.addRow("Side", self.side_combo)

        self.coord_func_combo = QtWidgets.QComboBox()
        self.coord_func_combo.addItems(
            ["mean", "median", "min", "max", "first", "last"]
        )
        self.coord_func_combo.setCurrentText("mean")
        options_layout.addRow("Coordinate Function", self.coord_func_combo)

        self.reducer_combo = QtWidgets.QComboBox()
        self.reducer_combo.addItems(list(CoarsenOperation.reducers))
        self.reducer_combo.setCurrentText("mean")
        options_layout.addRow("Reducer", self.reducer_combo)

        self.layout_.addRow(dim_group)
        self.layout_.addRow(options_group)

    @property
    def _selected_windows(self) -> dict[Hashable, int]:
        return {
            dim: self.window_spins[dim].value()
            for dim, check in self.dim_checks.items()
            if check.isChecked()
        }

    @property
    def _coord_func(self) -> str:
        return self.coord_func_combo.currentText().strip()

    @property
    def _reducer(self) -> str:
        return self.reducer_combo.currentText()

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        if not self._selected_windows:
            raise ValueError("No dimensions selected")
        return CoarsenOperation(
            dim=self._selected_windows,
            boundary=self.boundary_combo.currentText(),
            side=self.side_combo.currentText(),
            coord_func=self._coord_func,
            reducer=self._reducer,
        )

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            CoarsenOperation,
        ):
            return
        for check in self.dim_checks.values():
            check.setChecked(False)
        for dim, window in operation.dim.items():
            if dim not in self.dim_checks:
                raise ValueError(f"Dimension {dim!r} is not available")
            self.dim_checks[dim].setChecked(True)
            self.window_spins[dim].setValue(int(window))
        for combo, value in (
            (self.boundary_combo, operation.boundary),
            (self.side_combo, operation.side),
            (self.coord_func_combo, operation.coord_func),
            (self.reducer_combo, operation.reducer),
        ):
            if not _set_combo_text(combo, value):
                raise ValueError(f"Option {value!r} is not available")

    def _window_error(self, data: xr.DataArray) -> tuple[str, str] | None:
        windows = self._selected_windows
        missing = [dim for dim in windows if dim not in data.dims]
        if missing:
            return (
                "Missing Dimensions",
                f"Missing dimensions {missing!r}. "
                "Select dimensions available in all inputs.",
            )
        if self.boundary_combo.currentText() == "exact":
            invalid = [
                str(dim) for dim, size in windows.items() if data.sizes[dim] % size
            ]
            if invalid:
                return (
                    "Incompatible Window Size",
                    "Window sizes must evenly divide the selected dimensions when "
                    "boundary is exact: "
                    f"{', '.join(invalid)}. Try trim or pad instead.",
                )
        if self.boundary_combo.currentText() == "trim":
            empty = [
                str(dim) for dim, size in windows.items() if data.sizes[dim] < size
            ]
            if empty:
                return (
                    "No Output Blocks",
                    f"Trim boundary would remove all data along: {', '.join(empty)}.",
                )
        return None

    def preflight_data(self, data: xr.DataArray) -> None:
        if self.is_batch_mode and (error := self._window_error(data)) is not None:
            raise ValueError(error[1])

    @QtCore.Slot()
    def accept(self) -> None:
        if not self._selected_windows:
            QtWidgets.QMessageBox.warning(
                self,
                "No Dimensions Selected",
                "You need to select at least one dimension.",
            )
            return

        if (
            not self.is_batch_mode
            and (error := self._window_error(self.data)) is not None
        ):
            QtWidgets.QMessageBox.warning(self, *error)
            return
        super().accept()


class ThinDialog(DataTransformDialog):
    title = "Thin Data"
    enable_copy = True
    operation_types = (ThinOperation,)

    def setup_widgets(self) -> None:
        self._source_data = self.data

        mode_group = QtWidgets.QGroupBox("Mode")
        mode_layout = QtWidgets.QVBoxLayout()
        mode_group.setLayout(mode_layout)

        self.per_dim_radio = QtWidgets.QRadioButton("Thin selected dimensions")
        self.global_radio = QtWidgets.QRadioButton("Thin all dimensions equally")
        self.per_dim_radio.setChecked(True)

        mode_layout.addWidget(self.per_dim_radio)
        mode_layout.addWidget(self.global_radio)

        self._mode_group = QtWidgets.QButtonGroup(self)
        self._mode_group.addButton(self.per_dim_radio)
        self._mode_group.addButton(self.global_radio)

        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_layout = QtWidgets.QGridLayout()
        dim_group.setLayout(dim_layout)

        dim_layout.addWidget(QtWidgets.QLabel("Dimension"), 0, 0)
        dim_layout.addWidget(QtWidgets.QLabel("Factor"), 0, 1)

        self.dim_group = dim_group
        self.dim_checks: dict[Hashable, QtWidgets.QCheckBox] = {}
        self.factor_spins: dict[Hashable, QtWidgets.QSpinBox] = {}

        for row, dim in enumerate(self._source_data.dims, start=1):
            check = QtWidgets.QCheckBox(str(dim))
            spin = QtWidgets.QSpinBox()
            spin.setRange(1, 2_147_483_647)
            spin.setValue(2)
            spin.setEnabled(False)
            check.toggled.connect(spin.setEnabled)

            self.dim_checks[dim] = check
            self.factor_spins[dim] = spin

            dim_layout.addWidget(check, row, 0)
            dim_layout.addWidget(spin, row, 1)

        global_group = QtWidgets.QGroupBox("Global Factor")
        global_layout = QtWidgets.QFormLayout()
        global_group.setLayout(global_layout)

        self.global_group = global_group
        self.global_spin = QtWidgets.QSpinBox()
        self.global_spin.setRange(1, 2_147_483_647)
        self.global_spin.setValue(2)
        global_layout.addRow("Factor", self.global_spin)

        self.per_dim_radio.toggled.connect(self._update_mode)
        self.global_radio.toggled.connect(self._update_mode)

        self.layout_.addRow(mode_group)
        self.layout_.addRow(dim_group)
        self.layout_.addRow(global_group)
        self._update_mode()

    @property
    def _use_global_mode(self) -> bool:
        return self.global_radio.isChecked()

    @property
    def _selected_factors(self) -> dict[Hashable, int]:
        return {
            dim: self.factor_spins[dim].value()
            for dim, check in self.dim_checks.items()
            if check.isChecked()
        }

    @property
    def _effective_factors(self) -> dict[Hashable, int]:
        if self._use_global_mode:
            return {
                dim: self.global_spin.value()
                for dim in self._source_data.dims
                if self.global_spin.value() > 1
            }
        return {
            dim: factor for dim, factor in self._selected_factors.items() if factor > 1
        }

    @QtCore.Slot()
    def _update_mode(self) -> None:
        self.dim_group.setEnabled(not self._use_global_mode)
        self.global_group.setEnabled(self._use_global_mode)

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        if self._use_global_mode:
            if self.global_spin.value() <= 1:
                raise ValueError("No thinning requested")
            return ThinOperation(mode="global", factor=self.global_spin.value())
        if not self._effective_factors:
            raise ValueError("No thinning requested")
        return ThinOperation(mode="per_dim", factors=self._effective_factors)

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(operation, ThinOperation):
            return
        for check in self.dim_checks.values():
            check.setChecked(False)
        if operation.mode == "global":
            self.global_radio.setChecked(True)
            self.global_spin.setValue(int(typing.cast("int", operation.factor)))
        else:
            self.per_dim_radio.setChecked(True)
            for dim, factor in operation.factors.items():
                if dim not in self.dim_checks:
                    raise ValueError(f"Dimension {dim!r} is not available")
                self.dim_checks[dim].setChecked(True)
                self.factor_spins[dim].setValue(int(factor))
        self._update_mode()

    @QtCore.Slot()
    def accept(self) -> None:
        if not self._use_global_mode and not self._selected_factors:
            QtWidgets.QMessageBox.warning(
                self,
                "No Dimensions Selected",
                "You need to select at least one dimension.",
            )
            return

        if not self._effective_factors:
            QtWidgets.QMessageBox.warning(
                self,
                "No Thinning Requested",
                "Choose at least one thinning factor greater than 1.",
            )
            return

        super().accept()


class SqueezeDialog(DataTransformDialog):
    title = "Squeeze Dimensions"
    enable_copy = True
    operation_types = (SqueezeOperation,)

    def setup_widgets(self) -> None:
        self._source_data = self.data

        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_group.setObjectName("squeezeDimensionsGroup")
        dim_layout = QtWidgets.QGridLayout()
        dim_group.setLayout(dim_layout)

        self.dim_checks: dict[Hashable, QtWidgets.QCheckBox] = {}
        singleton_dims = [
            dim for dim in self._source_data.dims if self._source_data.sizes[dim] == 1
        ]
        if singleton_dims:
            dim_layout.addWidget(QtWidgets.QLabel("Dimension"), 0, 0)
            dim_layout.addWidget(QtWidgets.QLabel("Size"), 0, 1)
            for row, dim in enumerate(singleton_dims, start=1):
                check = QtWidgets.QCheckBox(str(dim))
                check.setObjectName(f"squeezeDimCheck{row}")
                check.setChecked(True)
                self.dim_checks[dim] = check
                dim_layout.addWidget(check, row, 0)
                dim_layout.addWidget(QtWidgets.QLabel("1"), row, 1)
        else:
            dim_layout.addWidget(QtWidgets.QLabel("No singleton dimensions"), 0, 0)

        self.drop_check = QtWidgets.QCheckBox("Drop squeezed coordinates")
        self.drop_check.setObjectName("squeezeDropCheck")

        self.layout_.addRow(dim_group)
        self.layout_.addRow("Coordinates", self.drop_check)

    @property
    def _selected_dims(self) -> tuple[Hashable, ...]:
        return tuple(dim for dim, check in self.dim_checks.items() if check.isChecked())

    def _validate(self) -> QtWidgets.QDialog.DialogCode:
        if not self.dim_checks:
            QtWidgets.QMessageBox.warning(
                self,
                "Nothing to Squeeze",
                "The data has no dimensions of size 1.",
            )
            return QtWidgets.QDialog.DialogCode.Rejected
        return super()._validate()

    @QtCore.Slot()
    def accept(self) -> None:
        if not self._selected_dims:
            QtWidgets.QMessageBox.warning(
                self,
                "No Dimensions Selected",
                "Choose at least one dimension to squeeze.",
            )
            return
        if (
            not self.is_batch_mode
            and len(self._selected_dims) >= self._source_data.ndim
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "No Displayable Dimensions",
                "Squeezing all dimensions would leave no axes to display.",
            )
            return
        super().accept()

    def preflight_data(self, data: xr.DataArray) -> None:
        selected_dims = self._selected_dims
        missing_dims = [dim for dim in selected_dims if dim not in data.dims]
        if missing_dims:
            raise ValueError(f"Dimensions are not available: {missing_dims!r}")
        nonsingleton_dims = [dim for dim in selected_dims if data.sizes[dim] != 1]
        if nonsingleton_dims:
            raise ValueError(f"Dimensions are not size 1: {nonsingleton_dims!r}")
        if data.ndim - len(selected_dims) < 1:
            raise ValueError("Squeeze would remove all dimensions")

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        if not self._selected_dims:
            raise ValueError("No dimensions selected")
        return SqueezeOperation(
            dims=self._selected_dims,
            drop=self.drop_check.isChecked(),
        )

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            SqueezeOperation,
        ):
            return
        for check in self.dim_checks.values():
            check.setChecked(False)
        dims = (
            tuple(self.dim_checks) if operation.dims is None else tuple(operation.dims)
        )
        for dim in dims:
            if dim not in self.dim_checks:
                raise ValueError(f"Dimension {dim!r} is not available")
            self.dim_checks[dim].setChecked(True)
        self.drop_check.setChecked(operation.drop)


class SymmetrizeDialog(DataTransformDialog):
    title = "Symmetrize"
    enable_copy = True
    operation_types = (SymmetrizeOperation,)

    def setup_widgets(self) -> None:
        dim_group = QtWidgets.QGroupBox("Mirror plane")
        dim_layout = QtWidgets.QHBoxLayout()
        dim_group.setLayout(dim_layout)

        self._dim_combo = QtWidgets.QComboBox()
        self._dim_combo.addItems([str(d) for d in self.data.dims])
        dim_layout.addWidget(self._dim_combo)

        self._center_spin = QtWidgets.QDoubleSpinBox()
        dim_layout.addWidget(self._center_spin)
        self._dim_combo.currentIndexChanged.connect(self._update_spin)
        self._update_spin()

        option_group = QtWidgets.QGroupBox("Options")
        option_group_layout = QtWidgets.QVBoxLayout()
        option_group.setLayout(option_group_layout)

        self.subtract_check = QtWidgets.QCheckBox("Subtract")
        self.subtract_check.setChecked(False)
        self.subtract_check.setToolTip(
            "Subtract the reflected part from the data instead of adding it."
        )
        option_group_layout.addWidget(self.subtract_check)

        self.average_check = QtWidgets.QCheckBox("Average overlap")
        self.average_check.setChecked(False)
        self.average_check.setToolTip(
            "Divide the summed or subtracted intensity by 2 where the original and "
            "reflected coordinate ranges overlap."
        )
        option_group_layout.addWidget(self.average_check)

        option_mode = QtWidgets.QWidget()
        option_group_layout.addWidget(option_mode)
        option_mode_layout = QtWidgets.QHBoxLayout()
        option_mode_layout.setContentsMargins(0, 0, 0, 0)
        option_mode.setLayout(option_mode_layout)
        option_mode_layout.addWidget(QtWidgets.QLabel("Mode:"))
        self.opt_mode: list[QtWidgets.QRadioButton] = []
        self.opt_mode.append(QtWidgets.QRadioButton("full"))
        self.opt_mode.append(QtWidgets.QRadioButton("valid"))
        self.opt_mode[0].setChecked(True)
        for opt in self.opt_mode:
            option_mode_layout.addWidget(opt)

        option_part = QtWidgets.QWidget()
        option_group_layout.addWidget(option_part)
        option_part_layout = QtWidgets.QHBoxLayout()
        option_part_layout.setContentsMargins(0, 0, 0, 0)
        option_part.setLayout(option_part_layout)
        option_part_layout.addWidget(QtWidgets.QLabel("Part to Keep:"))
        self.opt_part: list[QtWidgets.QRadioButton] = []
        self.opt_part.append(QtWidgets.QRadioButton("both"))
        self.opt_part.append(QtWidgets.QRadioButton("below"))
        self.opt_part.append(QtWidgets.QRadioButton("above"))
        self.opt_part[0].setChecked(True)
        for opt in self.opt_part:
            option_part_layout.addWidget(opt)

        self.layout_.addRow(dim_group)
        self.layout_.addRow(option_group)

    @QtCore.Slot()
    def _update_spin(self) -> None:
        dim = self._dim_combo.currentText()
        coord = np.asarray(self.data[dim].values, dtype=np.float64)
        self._center_spin.setRange(float(coord.min()), float(coord.max()))
        if dim in self.array_slicer.physical_dims:
            axis = self.array_slicer.physical_dims.index(dim)
            self._center_spin.setSingleStep(float(abs(self.array_slicer.incs[axis])))
            self._center_spin.setDecimals(self.array_slicer.get_significant(axis))
            self._center_spin.setValue(self.slicer_area.current_values[axis])
        else:
            self._center_spin.setSingleStep(1.0)
            self._center_spin.setDecimals(3)
            self._center_spin.setValue(float(coord[0]))

    @property
    def _params(self) -> dict[str, typing.Any]:
        return {
            "dim": self._dim_combo.currentText(),
            "center": float(
                np.round(self._center_spin.value(), self._center_spin.decimals())
            ),
            "subtract": self.subtract_check.isChecked(),
            "average": self.average_check.isChecked(),
            "mode": ("full", "valid")[
                next(i for i, opt in enumerate(self.opt_mode) if opt.isChecked())
            ],
            "part": ("both", "below", "above")[
                next(i for i, opt in enumerate(self.opt_part) if opt.isChecked())
            ],
        }

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        return SymmetrizeOperation(**self._params)

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            SymmetrizeOperation,
        ):
            return
        if not _set_combo_text(self._dim_combo, str(operation.dim)):
            raise ValueError(f"Dimension {operation.dim!r} is not available")
        self._center_spin.setValue(float(operation.center))
        self.subtract_check.setChecked(operation.subtract)
        self.average_check.setChecked(operation.average)
        self.opt_mode[0 if operation.mode == "full" else 1].setChecked(True)
        part_index = {"both": 0, "below": 1, "above": 2}[operation.part]
        self.opt_part[part_index].setChecked(True)


class SymmetrizeNfoldDialog(DataTransformDialog):
    title = "Rotational Symmetrize"
    enable_copy = True
    operation_types = (SymmetrizeNfoldOperation,)

    @property
    def _params(self) -> dict[str, typing.Any]:
        return {
            "fold": self.fold_spin.value(),
            "axes": self._axes,
            "center": {
                dim: float(np.round(spin.value(), spin.decimals()))
                for dim, spin in zip(self._axes, self.center_spins, strict=True)
            },
            "reshape": self.reshape_check.isChecked(),
            "order": self.order_spin.value(),
        }

    def setup_widgets(self) -> None:
        main_image = self.slicer_area.main_image

        self._axes: tuple[str, str] = (
            str(main_image.axis_dims[0]),
            str(main_image.axis_dims[1]),
        )

        plane_group = QtWidgets.QGroupBox("Rotation plane")
        plane_layout = QtWidgets.QHBoxLayout()
        plane_group.setLayout(plane_layout)
        plane_dims = ", ".join(self._axes)
        plane_label = QtWidgets.QLabel(plane_dims)
        plane_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        plane_layout.addWidget(plane_label)
        self.layout_.addRow(plane_group)

        self.fold_spin = QtWidgets.QSpinBox()
        self.fold_spin.setRange(2, 99)
        self.fold_spin.setValue(4)
        self.layout_.addRow("Fold", self.fold_spin)

        self.center_spins = (
            erlab.interactive.utils.BetterSpinBox(compact=False),
            erlab.interactive.utils.BetterSpinBox(compact=False),
        )
        for i in range(2):
            axis = main_image.display_axis[i]
            dim = str(main_image.axis_dims[i])
            self.center_spins[i].setDecimals(
                self.array_slicer.get_significant(axis, uniform=False)
            )
            self.center_spins[i].setSingleStep(float(abs(self.array_slicer.incs[axis])))
            self.center_spins[i].setValue(self.slicer_area.current_values[axis])
            self.layout_.addRow(f"Center {dim}", self.center_spins[i])

        self.order_spin = QtWidgets.QSpinBox()
        self.order_spin.setRange(0, 5)
        self.order_spin.setValue(1)
        self.layout_.addRow("Spline Order", self.order_spin)

        self.reshape_check = QtWidgets.QCheckBox("Reshape")
        self.reshape_check.setChecked(True)
        self.layout_.addRow(self.reshape_check)

        if main_image.is_guidelines_visible and not any(
            axis in self.array_slicer._nonuniform_axes
            for axis in main_image.display_axis
        ):
            for spin, val in zip(
                self.center_spins, main_image._guideline_offset, strict=True
            ):
                spin.setValue(val)
            self.fold_spin.setValue(2 * (len(main_image._guidelines_items) - 1))

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        return SymmetrizeNfoldOperation(**self._params)

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            SymmetrizeNfoldOperation,
        ):
            return
        if tuple(operation.axes) != self._axes:
            raise ValueError("Rotational symmetrize axes are not currently visible")
        self.fold_spin.setValue(int(operation.fold))
        self.reshape_check.setChecked(operation.reshape)
        self.order_spin.setValue(int(operation.order))
        center = operation.center
        if isinstance(center, Mapping):
            values = [center[dim] for dim in self._axes]
        else:
            values = center
        for spin, value in zip(self.center_spins, values, strict=True):
            spin.setValue(float(value))


class EdgeCorrectionDialog(DataTransformDialog):
    title = "Edge Correction"
    enable_copy = False

    def setup_widgets(self) -> None:
        self._recorded_fit: CorrectWithEdgeOperation | None = None
        self.shift_coord_check = QtWidgets.QCheckBox("Shift Coordinates")
        self.shift_coord_check.setChecked(True)

        self.layout_.addRow(self.shift_coord_check)

    def source_transform_operation(self) -> CorrectWithEdgeOperation:
        if getattr(self, "_edge_fit", None) is None:
            raise RuntimeError("Edge correction fit data has not been loaded.")
        if self._recorded_fit is None:
            self._recorded_fit = CorrectWithEdgeOperation.from_fit(
                self._edge_fit, shift_coords=True
            )
        return self._recorded_fit.model_copy(
            update={"shift_coords": self.shift_coord_check.isChecked()}
        )

    @property
    def graph_output_name(self) -> str | None:
        return self.source_transform_operation()._recorded_output_name()

    def process_data(self, data: xr.DataArray) -> xr.DataArray:
        operation = self.source_transform_operation()
        if operation.serialized_result:
            # File review covered the loaded object only. Do not deserialize it again.
            return operation.correction_call(self._edge_fit).evaluate({"data": data})
        return operation.apply(data)

    def _validate(self) -> QtWidgets.QDialog.DialogCode:
        if "eV" not in self.data.dims:
            QtWidgets.QMessageBox.warning(
                self,
                "No Energy Dimension",
                "Edge correction requires an energy dimension (eV) in the data.",
            )
            return QtWidgets.QDialog.DialogCode.Rejected

        fit = erlab.interactive.utils.load_fit_ui(parent=self)
        if fit is None:
            # User canceled the fit dialog
            return QtWidgets.QDialog.DialogCode.Rejected
        self._edge_fit = fit
        self._recorded_fit = None
        return super()._validate()


class ShiftDialog(DataTransformDialog):
    """Shift data by a scalar or a compatible managed ImageTool."""

    title = "Shift"
    enable_copy = True
    operation_types = (ShiftOperation,)

    _SOURCE_SCALAR = "scalar"
    _SOURCE_MANAGER = "manager"
    _SOURCE_RECORDED = "recorded"
    _CONSTANT_MODES = frozenset(("constant", "grid-constant"))
    _BOUNDARY_MODES = SHIFT_MODES

    def __init__(
        self,
        slicer_area: ImageSlicerArea | None,
        *,
        batch_manager: ImageToolManager | None = None,
        provenance_edit_mode: bool = False,
        dialog_parent: QtWidgets.QWidget | None = None,
        provenance_edit_manager_target: (
            tuple[ImageToolManager, int | str] | None
        ) = None,
    ) -> None:
        super().__init__(
            slicer_area,
            batch_manager=batch_manager,
            provenance_edit_mode=provenance_edit_mode,
            dialog_parent=dialog_parent,
            provenance_edit_manager_target=provenance_edit_manager_target,
        )
        self._sync_shift_controls()

    def setup_widgets(self) -> None:
        source_data = self.data

        self.along_combo = QtWidgets.QComboBox()
        self.along_combo.setObjectName("shift_along_combo")
        for dim in source_data.dims:
            self.along_combo.addItem(str(dim), userData=dim)
        preferred_along = self.along_combo.findData(
            "eV", QtCore.Qt.ItemDataRole.UserRole
        )
        if preferred_along < 0:
            preferred_along = self.along_combo.count() - 1
        self.along_combo.setCurrentIndex(preferred_along)
        self.layout_.addRow("Dimension", self.along_combo)

        self.shift_source_combo = QtWidgets.QComboBox()
        self.shift_source_combo.setObjectName("shift_source_combo")
        self.shift_source_combo.addItem("Scalar", userData=self._SOURCE_SCALAR)
        manager, target = self._manager_target()
        if manager is not None and target is not None:
            self.shift_source_combo.addItem(
                "Existing ImageTool", userData=self._SOURCE_MANAGER
            )
        self.layout_.addRow("Shift Source", self.shift_source_combo)

        self.shift_value_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False,
            exact_float=True,
            value=0.0,
        )
        self.shift_value_spin.setObjectName("shift_scalar_value")
        self.layout_.addRow("Shift Value", self.shift_value_spin)

        self.negate_check = QtWidgets.QCheckBox("Negate shift")
        self.negate_check.setObjectName("shift_negate_check")
        self.negate_check.setChecked(True)
        self.layout_.addRow(self.negate_check)

        self.shift_coords_check = QtWidgets.QCheckBox("Shift coordinates")
        self.shift_coords_check.setObjectName("shift_coords_check")
        self.shift_coords_check.setChecked(False)
        self.layout_.addRow(self.shift_coords_check)

        self.keep_dim_order_check = QtWidgets.QCheckBox("Keep dimension order")
        self.keep_dim_order_check.setObjectName("shift_keep_dim_order_check")
        self.keep_dim_order_check.setChecked(True)
        self.layout_.addRow(self.keep_dim_order_check)

        self.assume_sorted_check = QtWidgets.QCheckBox("Assume sorted")
        self.assume_sorted_check.setObjectName("shift_assume_sorted_check")
        self.assume_sorted_check.setChecked(False)
        self.layout_.addRow(self.assume_sorted_check)

        self.order_spin = QtWidgets.QSpinBox()
        self.order_spin.setObjectName("shift_order_spin")
        self.order_spin.setRange(0, 5)
        self.order_spin.setValue(1)
        self.layout_.addRow("Spline Order", self.order_spin)

        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.setObjectName("shift_mode_combo")
        for mode in self._BOUNDARY_MODES:
            self.mode_combo.addItem(mode, userData=mode)
        _set_combo_data(self.mode_combo, "constant")
        self.layout_.addRow("Boundary Mode", self.mode_combo)

        self.cval_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False,
            exact_float=True,
            value=np.nan,
        )
        self.cval_spin.setObjectName("shift_cval_spin")
        self.layout_.addRow("Constant Value", self.cval_spin)

        self.prefilter_check = QtWidgets.QCheckBox("Prefilter")
        self.prefilter_check.setObjectName("shift_prefilter_check")
        self.prefilter_check.setChecked(False)
        self.layout_.addRow(self.prefilter_check)

        from erlab.interactive.imagetool.manager._source_selector import (
            ManagerSourceSelector,
        )

        self.shift_tool_selector = ManagerSourceSelector(
            manager, eligibility=self._shift_candidate_error, parent=self
        )
        self.shift_tool_selector.setObjectName("shift_imagetool_selector")
        self.layout_.insertRow(3, "Shift ImageTool", self.shift_tool_selector)

        self.shift_source_combo.currentIndexChanged.connect(
            self._handle_shift_source_changed
        )
        self.shift_tool_selector.selectionChanged.connect(
            self._sync_replacement_availability
        )
        self.shift_tool_selector.candidatesChanged.connect(
            self._sync_shift_candidate_availability
        )
        self.along_combo.currentIndexChanged.connect(self._populate_shift_candidates)
        self.assume_sorted_check.toggled.connect(self._populate_shift_candidates)
        self.mode_combo.currentIndexChanged.connect(self._sync_shift_controls)
        self._populate_shift_candidates()

    @property
    def along(self) -> Hashable:
        return typing.cast(
            "Hashable",
            self.along_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    @property
    def boundary_mode(self) -> ShiftMode:
        return typing.cast(
            "ShiftMode",
            self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    @property
    def uses_manager_shift(self) -> bool:
        return (
            self.shift_source_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
            == self._SOURCE_MANAGER
        )

    @property
    def uses_recorded_shift(self) -> bool:
        return self.shift_source_combo.currentData() == self._SOURCE_RECORDED

    def use_recorded_shift(self) -> None:
        if self.shift_source_combo.findData(self._SOURCE_RECORDED) < 0:
            self.shift_source_combo.addItem(
                "Recorded offset", userData=self._SOURCE_RECORDED
            )
        _set_combo_data(self.shift_source_combo, self._SOURCE_RECORDED)

    def source_transform_operation(self) -> ShiftOperation:
        return ShiftOperation(
            shift=float(self.shift_value_spin.value()),
            negate=self.negate_check.isChecked(),
            along=self.along,
            shift_coords=self.shift_coords_check.isChecked(),
            keep_dim_order=self.keep_dim_order_check.isChecked(),
            assume_sorted=self.assume_sorted_check.isChecked(),
            order=self.order_spin.value(),
            mode=self.boundary_mode,
            cval=float(self.cval_spin.value()),
            prefilter=self.prefilter_check.isChecked(),
        )

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(operation, ShiftOperation):
            return
        _set_combo_data(self.shift_source_combo, self._SOURCE_SCALAR)
        _set_combo_data(self.along_combo, operation.along)
        self.shift_value_spin.setValue(operation.shift)
        self.negate_check.setChecked(operation.negate)
        self.shift_coords_check.setChecked(operation.shift_coords)
        self.keep_dim_order_check.setChecked(operation.keep_dim_order)
        self.assume_sorted_check.setChecked(operation.assume_sorted)
        self.order_spin.setValue(operation.order)
        _set_combo_data(self.mode_combo, operation.mode)
        self.cval_spin.setValue(operation.cval)
        self.prefilter_check.setChecked(operation.prefilter)

    @QtCore.Slot()
    @QtCore.Slot(int)
    def _handle_shift_source_changed(self, *_args: object) -> None:
        if self.uses_manager_shift and hasattr(self, "launch_mode_combo"):
            _set_combo_data(self.launch_mode_combo, "nest")
        self._sync_shift_controls()

    @QtCore.Slot()
    @QtCore.Slot(int)
    def _sync_shift_controls(self, *_args: object) -> None:
        manager_shift = self.uses_manager_shift
        self.shift_value_spin.setEnabled(
            not (manager_shift or self.uses_recorded_shift)
        )
        self.shift_tool_selector.setEnabled(manager_shift)
        self.cval_spin.setEnabled(self.boundary_mode in self._CONSTANT_MODES)
        self._sync_replacement_availability()

    def _current_manager_context(
        self,
    ) -> tuple[ImageToolManager, _ManagedWindowNode]:
        manager, target = self._manager_target()
        if manager is None or target is None:
            raise RuntimeError(
                "An existing ImageTool shift requires a manager-backed ImageTool."
            )
        return manager, manager._node_for_target(target)

    def _candidate_data(
        self,
        manager: ImageToolManager,
        uid: str,
        source_data: xr.DataArray,
    ) -> xr.DataArray:
        node = manager._tool_graph.nodes.get(uid)
        if node is None:
            raise ValueError("The selected shift ImageTool is no longer available.")
        if not node.is_imagetool:
            raise ValueError("The selected shift source is not an ImageTool.")
        if node.source_state != "fresh" or manager.dependency_status_for_uid(uid) in {
            "changed",
            "missing",
        }:
            raise ValueError("The selected shift ImageTool is not current.")
        try:
            shift_data = node.data_for_role("source", owner_node=node)
        except (OSError, RuntimeError) as exc:
            raise ValueError(
                "The selected shift ImageTool data is unavailable."
            ) from exc
        erlab.analysis.transform._validate_shift_inputs(
            source_data,
            shift_data,
            typing.cast("str", self.along),
            assume_sorted=self.assume_sorted_check.isChecked(),
        )
        return shift_data

    @QtCore.Slot()
    @QtCore.Slot(int)
    @QtCore.Slot(bool)
    def _populate_shift_candidates(self, *_args: object) -> None:
        self.shift_tool_selector.refresh()
        self._sync_shift_candidate_availability()

    def _shift_candidate_error(self, node: _ManagedWindowNode) -> str | None:
        manager, target = self._manager_target()
        if manager is None or target is None:
            return "A manager-backed ImageTool is required."
        try:
            current_node = manager._node_for_target(target)
            if node.uid == current_node.uid:
                return "Select another ImageTool as the shift source."
            if not node.is_imagetool:
                return "This source is not an ImageTool."
            source_data = (
                self.data
                if self.is_provenance_edit_mode
                else current_node.data_for_role("source", owner_node=current_node)
            )
            self._candidate_data(manager, node.uid, source_data)
        except (LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
            return str(exc)
        return None

    @QtCore.Slot()
    def _sync_shift_candidate_availability(self) -> None:
        index = self.shift_source_combo.findData(
            self._SOURCE_MANAGER, QtCore.Qt.ItemDataRole.UserRole
        )
        if index >= 0:
            model = typing.cast(
                "QtGui.QStandardItemModel", self.shift_source_combo.model()
            )
            typing.cast("QtGui.QStandardItem", model.item(index)).setEnabled(
                bool(self.shift_tool_selector.candidate_uids)
            )
        self._sync_replacement_availability()

    def _replacement_is_safe(self) -> bool:
        if not self.uses_manager_shift:
            return True
        selected_uid = self.shift_tool_selector.current_uid
        if selected_uid is None:
            return False
        try:
            manager, current_node = self._current_manager_context()
        except RuntimeError:
            return False
        return not manager._dependency_tracker.transitively_depends_on(
            selected_uid, current_node.uid
        )

    @QtCore.Slot()
    @QtCore.Slot(int)
    def _sync_replacement_availability(self, *_args: object) -> None:
        valid = (
            not self.uses_manager_shift
            or self.shift_tool_selector.current_uid is not None
        )
        ok_button = self.buttonBox.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setEnabled(valid)
        self.copy_button.setEnabled(valid)
        if not hasattr(self, "launch_mode_combo"):
            return
        replace_index = self.launch_mode_combo.findData(
            "replace", QtCore.Qt.ItemDataRole.UserRole
        )
        model = typing.cast("QtGui.QStandardItemModel", self.launch_mode_combo.model())
        item = typing.cast("QtGui.QStandardItem", model.item(replace_index))
        safe = self._replacement_is_safe()
        item.setEnabled(safe)
        if not safe and self.launch_mode == "replace":
            _set_combo_data(self.launch_mode_combo, "nest")

    def _copy_code_for_operations(
        self,
        operations: Sequence[ToolProvenanceOperation],
        input_name: str,
    ) -> str:
        if not (self.uses_manager_shift or self.uses_recorded_shift):
            return super()._copy_code_for_operations(operations, input_name)
        return self._bound_shift_operation().replay_code(
            "data", output_name="shifted", bound_inputs={"shift": "shift"}
        )

    def _bound_shift_operation(self) -> ShiftFromInputOperation:
        settings = self.source_transform_operation()
        return ShiftFromInputOperation(negate=settings.negate, **settings.kwargs)

    @QtCore.Slot()
    def accept(self) -> None:
        if (
            self.is_provenance_edit_mode
            or self.is_batch_mode
            or not self.uses_manager_shift
        ):
            super().accept()
            return

        try:
            manager, current_node = self._current_manager_context()
            selected_uid = self.shift_tool_selector.current_uid
            if selected_uid is None:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Cannot Shift",
                    "Select a compatible shift ImageTool.",
                )
                return
            data = current_node.data_for_role("source", owner_node=current_node)
            self._candidate_data(manager, selected_uid, data)
            if self.launch_mode == "replace" and not self._replacement_is_safe():
                QtWidgets.QMessageBox.warning(
                    self,
                    "Cannot Replace",
                    "Replacement would create a dependency cycle. Select a child or "
                    "top-level result.",
                )
                return

            self._submit_transform(
                manager,
                self._bound_shift_operation(),
                data=Follow(current_node.uid, "source"),
                shift=Follow(selected_uid, "source"),
                output_name="shifted",
            )
        except (KeyError, TypeError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot Shift", str(exc))
            return
        except Exception:
            erlab.interactive.utils.MessageDialog.critical(
                self,
                "Error",
                "An error occurred while shifting data.",
            )
            return
        QtWidgets.QDialog.accept(self)


class _BaseCropDialog(DataTransformDialog):
    enable_copy = True
    _graph_output_name = "cropped"
    operation_types = (
        SelOperation,
        IselOperation,
    )

    @property
    def _slice_kwargs(self) -> dict[Hashable, slice]:
        raise NotImplementedError

    def source_operations(
        self,
    ) -> list[ToolProvenanceOperation]:
        return list(self.array_slicer.crop_selection(self._slice_kwargs))


class CropToViewDialog(_BaseCropDialog):
    title = "Crop to View"
    whatsthis = "Crop the data to the currently visible area."

    def setup_widgets(self) -> None:
        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_layout = QtWidgets.QVBoxLayout()
        dim_group.setLayout(dim_layout)

        self.dim_checks: dict[Hashable, QtWidgets.QCheckBox] = {}

        for i, (display_dim, dim) in enumerate(
            zip(
                self.slicer_area.data.dims, self.array_slicer.physical_dims, strict=True
            )
        ):
            if dim not in self.data.dims:
                continue
            self.dim_checks[dim] = QtWidgets.QCheckBox(str(dim))
            dim_layout.addWidget(self.dim_checks[dim])
            self.dim_checks[dim].setChecked(i < 2)
            if display_dim not in self.slicer_area.manual_limits:
                self.dim_checks[dim].setChecked(False)
                self.dim_checks[dim].setDisabled(True)

        self.layout_.addRow(dim_group)

    @property
    def _slice_kwargs(self) -> dict[Hashable, slice]:
        limits = self.slicer_area.make_slice_dict()
        indexers: dict[Hashable, slice] = {}
        for physical_dim, check in self.dim_checks.items():
            if check.isChecked():
                axis = self.array_slicer.physical_dims.index(physical_dim)
                display_dim = self.slicer_area.data.dims[axis]
                indexers[display_dim] = limits[display_dim]
        return indexers

    @QtCore.Slot()
    def accept(self) -> None:
        if self._slice_kwargs == {}:
            QtWidgets.QMessageBox.warning(
                self,
                "No Dimensions Selected",
                "You need to select at least one dimension with manual limits.",
            )
            return
        super().accept()

    def _validate(self) -> QtWidgets.QDialog.DialogCode:
        if len(self.slicer_area.manual_limits) == 0:
            QtWidgets.QMessageBox.warning(
                self, "Nothing to Crop", "Manually zoom in to define the crop area."
            )
            return QtWidgets.QDialog.DialogCode.Rejected
        return super()._validate()


class CropDialog(_BaseCropDialog):
    title = "Crop Between Cursors"

    @property
    def _enabled_dims(self) -> list[Hashable]:
        return [k for k, v in self.dim_checks.items() if v.isChecked()]

    @property
    def _cursor_indices(self) -> tuple[int, int]:
        return typing.cast(
            "tuple[int, int]",
            tuple(combo.currentIndex() for combo in self.cursor_combos),
        )

    @property
    def _slice_kwargs(self) -> dict[Hashable, slice]:
        c0, c1 = self._cursor_indices

        slice_dict: dict[Hashable, slice] = {}

        for dim in self._enabled_dims:
            ax_idx = self.array_slicer.physical_dims.index(dim)
            k = self.slicer_area.data.dims[ax_idx]
            start = self.array_slicer.get_value(cursor=c0, axis=ax_idx, uniform=True)
            end = self.array_slicer.get_value(cursor=c1, axis=ax_idx, uniform=True)

            if start > end:
                start, end = end, start

            slice_dict[k] = slice(start, end)

        return slice_dict

    def _validate(self) -> QtWidgets.QDialog.DialogCode:
        if self.slicer_area.n_cursors == 1:
            QtWidgets.QMessageBox.warning(
                self, "Only 1 Cursor", "You need at least 2 cursors to crop the data."
            )
            return QtWidgets.QDialog.DialogCode.Rejected
        return super()._validate()

    @QtCore.Slot()
    def accept(self) -> None:
        if self._slice_kwargs == {}:
            QtWidgets.QMessageBox.warning(
                self,
                "No Dimensions Selected",
                "You need to select at least one dimension.",
            )
            return
        super().accept()

    def setup_widgets(self) -> None:
        if self.slicer_area.n_cursors == 1:
            return

        self._cursors_group = erlab.interactive.utils.ExclusiveComboGroup(self)

        self.cursor_combos: list[QtWidgets.QComboBox] = []

        cursor_group = QtWidgets.QGroupBox("Between")
        cursor_layout = QtWidgets.QHBoxLayout()
        cursor_group.setLayout(cursor_layout)

        for i in range(2):
            combo = QtWidgets.QComboBox()
            for cursor_idx in range(self.slicer_area.n_cursors):
                combo.addItem(
                    self.slicer_area._cursor_icon(cursor_idx),
                    self.slicer_area._cursor_name(cursor_idx),
                )
            combo.setCurrentIndex(i)
            combo.setMaximumHeight(QtGui.QFontMetrics(combo.font()).height() + 3)
            combo.setIconSize(QtCore.QSize(10, 10))
            cursor_layout.addWidget(combo)
            self._cursors_group.addCombo(combo)
            self.cursor_combos.append(combo)

        self.layout_.addRow(cursor_group)

        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_layout = QtWidgets.QVBoxLayout()
        dim_group.setLayout(dim_layout)

        self.dim_checks: dict[Hashable, QtWidgets.QCheckBox] = {}

        for d in self.array_slicer.physical_dims:
            if d not in self.data.dims:
                continue
            self.dim_checks[d] = QtWidgets.QCheckBox(str(d))
            dim_layout.addWidget(self.dim_checks[d])

        self.layout_.addRow(dim_group)


class NormalizeDialog(DataFilterDialog):
    title = "Normalize"
    enable_copy = True
    operation_types = (NormalizeOperation,)
    denominator_rtol: float = 1e-12
    _MODES: typing.ClassVar[
        tuple[typing.Literal["area", "minmax", "min", "min_area"], ...]
    ] = ("area", "minmax", "min", "min_area")

    def setup_widgets(self) -> None:
        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_layout = QtWidgets.QVBoxLayout()
        dim_group.setLayout(dim_layout)

        self.dim_checks: dict[Hashable, QtWidgets.QCheckBox] = {}

        for d in self.data.dims:
            self.dim_checks[d] = QtWidgets.QCheckBox(str(d))
            dim_layout.addWidget(self.dim_checks[d])

        option_group = QtWidgets.QGroupBox("Options")
        option_layout = QtWidgets.QVBoxLayout()
        option_group.setLayout(option_layout)

        self.opts: list[QtWidgets.QRadioButton] = []
        self.opts.append(QtWidgets.QRadioButton("Data/Area"))
        self.opts.append(QtWidgets.QRadioButton("(Data−m)/(M−m)"))
        self.opts.append(QtWidgets.QRadioButton("Data−m"))
        self.opts.append(QtWidgets.QRadioButton("(Data−m)/Area"))

        self.opts[0].setChecked(True)
        for opt in self.opts:
            option_layout.addWidget(opt)

        self.layout_.addRow(dim_group)
        self.layout_.addRow(option_group)

    @property
    def _norm_dims(self) -> tuple[Hashable, ...]:
        return tuple(k for k, v in self.dim_checks.items() if v.isChecked())

    @property
    def _mode(self) -> typing.Literal["area", "minmax", "min", "min_area"]:
        return self._MODES[
            next(i for i, opt in enumerate(self.opts) if opt.isChecked())
        ]

    def filter_operation(
        self,
    ) -> ToolProvenanceOperation | None:
        norm_dims = self._norm_dims
        if not norm_dims:
            return None
        return NormalizeOperation(
            dims=norm_dims,
            mode=self._mode,
            denominator_rtol=self.denominator_rtol,
        )

    def restore_filter_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            NormalizeOperation,
        ):
            return
        for check in self.dim_checks.values():
            check.setChecked(False)
        for dim in operation.dims:
            if dim in self.dim_checks:
                self.dim_checks[dim].setChecked(True)
        self.opts[self._MODES.index(operation.mode)].setChecked(True)
        self.denominator_rtol = operation.denominator_rtol


class DivideByCoordDialog(DataTransformDialog):
    title = "Divide by Coordinate"
    enable_copy = True
    operation_types = (DivideByCoordOperation,)

    def setup_widgets(self) -> None:
        self._source_data = self.data
        self.coord_combo = QtWidgets.QComboBox()
        self.coord_dims_label = QtWidgets.QLabel()

        for name, coord in self._source_data.coords.items():
            if coord.dtype.kind in "iuf":
                self.coord_combo.addItem(str(name), userData=name)

        self.coord_combo.currentIndexChanged.connect(self._update_coord_dims_label)
        self.layout_.addRow("Coordinate", self.coord_combo)
        self.layout_.addRow("Coordinate Dims", self.coord_dims_label)
        self._update_coord_dims_label()

    @property
    def _selected_coord_name(self) -> Hashable | None:
        if self.coord_combo.currentIndex() < 0:
            return None
        return typing.cast(
            "Hashable",
            self.coord_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )

    @QtCore.Slot()
    @QtCore.Slot(int)
    def _update_coord_dims_label(self, index: int | None = None) -> None:
        coord_name = self._selected_coord_name
        if coord_name is None:
            self.coord_dims_label.setText("")
            return
        coord_dims = self._source_data.coords[coord_name].dims
        self.coord_dims_label.setText(
            "scalar" if not coord_dims else ", ".join(str(dim) for dim in coord_dims)
        )

    def _validate(self) -> QtWidgets.QDialog.DialogCode:
        if self.coord_combo.count() == 0:
            QtWidgets.QMessageBox.warning(
                self,
                "No Coordinates",
                "No numeric coordinates that can be broadcast to the data were found.",
            )
            return QtWidgets.QDialog.DialogCode.Rejected
        return super()._validate()

    @QtCore.Slot()
    def accept(self) -> None:
        coord_name = self._selected_coord_name
        if coord_name is None:
            QtWidgets.QMessageBox.warning(
                self,
                "No Coordinate Selected",
                "Choose a coordinate to divide by.",
            )
            return
        if not self.is_batch_mode:
            try:
                erlab.analysis.transform._division_coord(self.data, coord_name)
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(
                    self, "Invalid Divisor", f"{exc} Choose a different coordinate."
                )
                return
        super().accept()

    def preflight_data(self, data: xr.DataArray) -> None:
        if self.is_batch_mode:
            erlab.analysis.transform._division_coord(data, self._selected_coord_name)

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        coord_name = self._selected_coord_name
        if coord_name is None:
            raise ValueError("No coordinate selected")
        return DivideByCoordOperation(coord_name=coord_name)

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            DivideByCoordOperation,
        ):
            return
        if not _set_combo_data(self.coord_combo, operation.coord_name):
            raise ValueError(f"Coordinate {operation.coord_name!r} is not available")


class GaussianFilterDialog(DataFilterDialog):
    title = "Gaussian Filter"
    enable_copy = True
    operation_types = (GaussianFilterOperation,)

    def setup_widgets(self) -> None:
        self._source_data = self.slicer_area._data
        self.dim_checks: dict[Hashable, QtWidgets.QCheckBox] = {}
        self.sigma_spins: dict[Hashable, erlab.interactive.utils.BetterSpinBox] = {}
        self.fwhm_spins: dict[Hashable, erlab.interactive.utils.BetterSpinBox] = {}

        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_layout = QtWidgets.QGridLayout()
        dim_group.setLayout(dim_layout)

        dim_layout.addWidget(QtWidgets.QLabel("Dimension"), 0, 0)
        dim_layout.addWidget(QtWidgets.QLabel("Sigma"), 0, 1)
        dim_layout.addWidget(QtWidgets.QLabel("FWHM"), 0, 2)

        for row, dim in enumerate(self._source_data.dims, start=1):
            check = QtWidgets.QCheckBox(str(dim))
            sigma_spin = erlab.interactive.utils.BetterSpinBox(
                compact=False, exact_float=True
            )
            fwhm_spin = erlab.interactive.utils.BetterSpinBox(
                compact=False, exact_float=True
            )

            sigma_spin.setMinimum(0.0)
            fwhm_spin.setMinimum(0.0)

            support_reason = self._unsupported_reason(dim)
            if support_reason is None:
                step = self._coord_step(dim)
                sigma_spin.setSingleStep(step)
                fwhm_spin.setSingleStep(step * _GAUSSIAN_FWHM_FACTOR)

                sigma_spin.setDecimals(self._sigma_decimals(dim))
                fwhm_spin.setDecimals(self._fwhm_decimals(dim, step))

                sigma_spin.setValue(step)
                fwhm_spin.setValue(step * _GAUSSIAN_FWHM_FACTOR)

                sigma_spin.setEnabled(False)
                fwhm_spin.setEnabled(False)

                check.toggled.connect(sigma_spin.setEnabled)
                check.toggled.connect(fwhm_spin.setEnabled)
                sigma_spin.valueChanged.connect(
                    lambda _value, dim=dim: self._sync_from_sigma(dim)
                )
                fwhm_spin.valueChanged.connect(
                    lambda _value, dim=dim: self._sync_from_fwhm(dim)
                )
            else:
                for widget in (check, sigma_spin, fwhm_spin):
                    widget.setToolTip(support_reason)
                    widget.setEnabled(False)

            self.dim_checks[dim] = check
            self.sigma_spins[dim] = sigma_spin
            self.fwhm_spins[dim] = fwhm_spin

            dim_layout.addWidget(check, row, 0)
            dim_layout.addWidget(sigma_spin, row, 1)
            dim_layout.addWidget(fwhm_spin, row, 2)

        self.layout_.addRow(dim_group)

    def _unsupported_reason(self, dim: Hashable) -> str | None:
        coord = np.asarray(self._source_data[dim].values, dtype=np.float64)
        if coord.size < 2:
            return "Gaussian filtering requires at least two coordinate values."
        if np.allclose(np.diff(coord), 0.0):
            return "Gaussian filtering does not support constant coordinates."
        if not erlab.utils.array.is_uniform_spaced(coord):
            return "Gaussian filtering requires uniformly spaced coordinates."
        return None

    def _coord_step(self, dim: Hashable) -> float:
        coord = np.asarray(self._source_data[dim].values, dtype=np.float64)
        return float(np.abs(coord[1] - coord[0]))

    def _sigma_decimals(self, dim: Hashable) -> int:
        return erlab.utils.array.effective_decimals(
            np.asarray(self._source_data[dim].values, dtype=np.float64)
        )

    def _fwhm_decimals(self, dim: Hashable, sigma: float) -> int:
        sigma_decimals = self._sigma_decimals(dim)
        fwhm_decimals = max(
            sigma_decimals,
            erlab.utils.array.effective_decimals(sigma * _GAUSSIAN_FWHM_FACTOR),
        )

        sigma_literal = self._format_literal(sigma, sigma_decimals)
        while (
            fwhm_decimals < 15
            and self._roundtrip_sigma_literal(
                sigma_literal, sigma_decimals, fwhm_decimals
            )
            != sigma_literal
        ):
            fwhm_decimals += 1
        return fwhm_decimals

    def _format_literal(self, value: float, decimals: int) -> str:
        return np.format_float_positional(
            value, precision=decimals, unique=False, fractional=True, trim="k"
        )

    def _roundtrip_sigma_literal(
        self, sigma_literal: str, sigma_decimals: int, fwhm_decimals: int
    ) -> str:
        fwhm_literal = self._format_literal(
            float(sigma_literal) * _GAUSSIAN_FWHM_FACTOR, fwhm_decimals
        )
        return self._format_literal(
            float(fwhm_literal) / _GAUSSIAN_FWHM_FACTOR, sigma_decimals
        )

    def _spin_literal(self, spin: erlab.interactive.utils.BetterSpinBox) -> str:
        return spin.text().removeprefix(spin.prefix())

    def _spin_value(self, spin: erlab.interactive.utils.BetterSpinBox) -> float:
        return float(self._spin_literal(spin))

    def _set_synced_exact_value(
        self, spin: erlab.interactive.utils.BetterSpinBox, value: float
    ) -> None:
        with QtCore.QSignalBlocker(spin):
            spin.setValue(value)
            line = spin.lineEdit()
            if line is None:
                return
            line.setText(str(float(value)))
            spin.editingFinishedEvent()
            line.setModified(False)

    def _commit_numeric_inputs(self) -> None:
        for spin in (*self.sigma_spins.values(), *self.fwhm_spins.values()):
            line = spin.lineEdit()
            if line is None or not line.isModified():
                continue
            spin.editingFinishedEvent()
            line.setModified(False)

    @QtCore.Slot()
    def _sync_from_sigma(self, dim: Hashable) -> None:
        value = self._spin_value(self.sigma_spins[dim]) * _GAUSSIAN_FWHM_FACTOR
        with QtCore.QSignalBlocker(self.fwhm_spins[dim]):
            self.fwhm_spins[dim].setValue(value)

    @QtCore.Slot()
    def _sync_from_fwhm(self, dim: Hashable) -> None:
        value = self._spin_value(self.fwhm_spins[dim]) / _GAUSSIAN_FWHM_FACTOR
        self._set_synced_exact_value(self.sigma_spins[dim], value)

    def filter_operation(self) -> ToolProvenanceOperation | None:
        self._commit_numeric_inputs()
        sigma_values = {
            dim: float(self._spin_literal(self.sigma_spins[dim]))
            for dim, check in self.dim_checks.items()
            if check.isChecked()
        }
        if not sigma_values:
            return None
        return GaussianFilterOperation(sigma=sigma_values)

    def restore_filter_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            GaussianFilterOperation,
        ):
            return
        for check in self.dim_checks.values():
            check.setChecked(False)
        for dim, sigma in operation.sigma.items():
            if dim not in self.dim_checks or not self.dim_checks[dim].isEnabled():
                continue
            self.dim_checks[dim].setChecked(True)
            self._set_synced_exact_value(self.sigma_spins[dim], float(sigma))
            self._sync_from_sigma(dim)


class _BoxcarFilterDialog(DataFilterDialog):
    """Average samples along the selected dimensions."""

    title = "Boxcar Filter"
    enable_copy = True
    operation_types = (BoxcarFilterOperation,)

    def setup_widgets(self) -> None:
        self._source_data = self.data
        self.dim_checks: dict[Hashable, QtWidgets.QCheckBox] = {}
        self.size_spins: dict[Hashable, QtWidgets.QSpinBox] = {}

        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_layout = QtWidgets.QGridLayout(dim_group)
        dim_layout.addWidget(QtWidgets.QLabel("Dimension"), 0, 0)
        dim_layout.addWidget(QtWidgets.QLabel("Window Size"), 0, 1)
        for row, dim in enumerate(self._source_data.dims, start=1):
            check = QtWidgets.QCheckBox(str(dim))
            size_spin = QtWidgets.QSpinBox()
            size_spin.setRange(1, 9999)
            size_spin.setValue(3)
            size_spin.setEnabled(False)
            check.toggled.connect(size_spin.setEnabled)
            self.dim_checks[dim] = check
            self.size_spins[dim] = size_spin
            dim_layout.addWidget(check, row, 0)
            dim_layout.addWidget(size_spin, row, 1)
        self.layout_.addRow(dim_group)

        self.mode_combo = QtWidgets.QComboBox()
        for mode in ("nearest", "reflect", "constant", "mirror", "wrap"):
            self.mode_combo.addItem(mode.title(), userData=mode)
        self.layout_.addRow("Boundary Mode", self.mode_combo)

        self.cval_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False,
            exact_float=True,
        )
        self.cval_spin.setRange(-1e12, 1e12)
        self.cval_spin.setDecimals(8)
        self.layout_.addRow("Constant Value", self.cval_spin)
        self.mode_combo.currentIndexChanged.connect(self._update_constant_value)
        self._update_constant_value()

    @QtCore.Slot()
    def _update_constant_value(self) -> None:
        self.cval_spin.setEnabled(self.mode_combo.currentData() == "constant")
        self.cval_spin.setToolTip(
            "Select Constant as the boundary mode to set this value."
        )

    @property
    def _sizes(self) -> dict[Hashable, int]:
        return {
            dim: self.size_spins[dim].value()
            for dim, check in self.dim_checks.items()
            if check.isChecked()
        }

    def filter_operation(self) -> ToolProvenanceOperation | None:
        if not (sizes := self._sizes):
            return None
        return BoxcarFilterOperation(
            size=sizes,
            mode=typing.cast(
                "typing.Literal['reflect', 'constant', 'nearest', 'mirror', 'wrap']",
                self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            ),
            cval=self.cval_spin.value(),
        )

    def restore_filter_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(operation, BoxcarFilterOperation):
            return
        for check in self.dim_checks.values():
            check.setChecked(False)
        for dim, size in operation.size.items():
            if dim not in self.dim_checks:
                raise ValueError(f"Dimension {dim!r} is not available")
            self.dim_checks[dim].setChecked(True)
            _set_spin_value(
                self.size_spins[dim],
                size,
                label=f"Boxcar size for {dim!r}",
            )
        if not _set_combo_data(self.mode_combo, operation.mode):
            raise ValueError(f"Boxcar mode {operation.mode!r} is not available")
        _set_spin_value(
            self.cval_spin,
            operation.cval,
            label="Boxcar constant value",
        )


class SwapDimsDialog(DataTransformDialog):
    title = "Swap Dimensions"
    enable_copy = True
    operation_types = (SwapDimsOperation,)

    def setup_widgets(self) -> None:
        self._source_data = self.data

        dim_group = QtWidgets.QGroupBox("Dimensions")
        dim_layout = QtWidgets.QGridLayout()
        dim_group.setLayout(dim_layout)

        dim_layout.addWidget(QtWidgets.QLabel("Dimension"), 0, 0)
        dim_layout.addWidget(QtWidgets.QLabel("Target"), 0, 1)

        self.source_labels: dict[Hashable, QtWidgets.QLabel] = {}
        self.target_combos: dict[Hashable, QtWidgets.QComboBox] = {}
        self.target_options: dict[Hashable, tuple[Hashable, ...]] = {}

        for row, dim in enumerate(self._source_data.dims, start=1):
            label = QtWidgets.QLabel(str(dim))
            combo = QtWidgets.QComboBox()

            targets = [dim]
            targets.extend(
                name
                for name, coord in self._source_data.coords.items()
                if name != dim and coord.ndim == 1 and coord.dims == (dim,)
            )
            self.target_options[dim] = tuple(targets)

            for target in self.target_options[dim]:
                combo.addItem(str(target), userData=target)

            if len(self.target_options[dim]) == 1:
                tooltip = (
                    "No compatible 1D coordinates are available for this dimension."
                )
                label.setToolTip(tooltip)
                combo.setToolTip(tooltip)
                combo.setEnabled(False)

            self.source_labels[dim] = label
            self.target_combos[dim] = combo

            dim_layout.addWidget(label, row, 0)
            dim_layout.addWidget(combo, row, 1)

        self.layout_.addRow(dim_group)

    @property
    def _swap_mapping(self) -> dict[Hashable, Hashable]:
        mapping: dict[Hashable, Hashable] = {}
        for dim, combo in self.target_combos.items():
            if not combo.isEnabled():
                continue
            target = typing.cast(
                "Hashable | None",
                combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            )
            if target is not None and target != dim:
                mapping[dim] = target
        return mapping

    def _validate(self) -> QtWidgets.QDialog.DialogCode:
        if not any(combo.isEnabled() for combo in self.target_combos.values()):
            QtWidgets.QMessageBox.warning(
                self,
                "Nothing to Swap",
                "No compatible 1D coordinates are available for any dimension.",
            )
            return QtWidgets.QDialog.DialogCode.Rejected
        return super()._validate()

    @QtCore.Slot()
    def accept(self) -> None:
        if not self._swap_mapping:
            QtWidgets.QMessageBox.warning(
                self,
                "No Dimensions Changed",
                "Choose at least one dimension to swap.",
            )
            return
        super().accept()

    def preflight_data(self, data: xr.DataArray) -> None:
        if self.is_batch_mode:
            erlab.analysis.transform._validate_swap_coords(data, self._swap_mapping)

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        if not self._swap_mapping:
            raise ValueError("No dimensions changed")
        return SwapDimsOperation(mapping=self._swap_mapping, require_coords=True)

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            SwapDimsOperation,
        ):
            return
        remaining = set(operation.mapping)
        for dim, combo in self.target_combos.items():
            target = operation.mapping.get(dim, dim)
            if not _set_combo_data(combo, target):
                raise ValueError(f"Target {target!r} is not available for {dim!r}")
            remaining.discard(dim)
        if remaining:
            unavailable = sorted(str(dim) for dim in remaining)
            raise ValueError(f"Dimensions {unavailable!r} are not available")


class RenameDimsCoordsDialog(DataTransformDialog):
    title = "Rename Coordinates and Dimensions"
    enable_copy = True
    operation_types = (RenameDimsCoordsOperation,)

    def setup_widgets(self) -> None:
        data = self.data
        self._rename_sources = list(dict.fromkeys((*data.dims, *data.coords)))

        self.table = QtWidgets.QTableWidget()
        self.table.setColumnCount(2)
        self.table.setHorizontalHeaderLabels(["Current", "New Name"])
        self.table.setRowCount(len(self._rename_sources))
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSortingEnabled(False)

        readonly_flags = (
            QtCore.Qt.ItemFlag.ItemIsSelectable | QtCore.Qt.ItemFlag.ItemIsEnabled
        )
        for row, name in enumerate(self._rename_sources):
            current_item = QtWidgets.QTableWidgetItem(str(name))
            current_item.setFlags(readonly_flags)
            current_item.setData(QtCore.Qt.ItemDataRole.UserRole, name)

            new_item = QtWidgets.QTableWidgetItem(str(name))

            self.table.setItem(row, 0, current_item)
            self.table.setItem(row, 1, new_item)

        header = typing.cast("QtWidgets.QHeaderView", self.table.horizontalHeader())
        header.setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.resizeRowsToContents()
        self.layout_.addRow(self.table)

    def _new_name_for_row(self, row: int) -> str:
        item = self.table.item(row, 1)
        if item is None:
            return ""
        return item.text().strip()

    @property
    def _rename_mapping(self) -> dict[Hashable, str]:
        mapping: dict[Hashable, str] = {}
        for row, name in enumerate(self._rename_sources):
            new_name = self._new_name_for_row(row)
            if new_name != str(name):
                mapping[name] = new_name
        return mapping

    def _name_error(self, data: xr.DataArray) -> str | None:
        mapping = self._rename_mapping
        sources = dict.fromkeys((*data.dims, *data.coords))
        missing = [name for name in mapping if name not in sources]
        if missing:
            return (
                f"Names {missing!r} are missing. Select names available in all inputs."
            )
        seen: set[Hashable] = set()
        duplicates: list[Hashable] = []
        for source in sources:
            name = mapping.get(source, source)
            if name in seen and name not in duplicates:
                duplicates.append(name)
            seen.add(name)
        if duplicates:
            duplicate_text = ", ".join(str(name) for name in duplicates)
            return f"Names must be unique after renaming: {duplicate_text}."
        return None

    def preflight_data(self, data: xr.DataArray) -> None:
        if self.is_batch_mode and (error := self._name_error(data)) is not None:
            raise ValueError(error)

    @QtCore.Slot()
    def accept(self) -> None:
        mapping = self._rename_mapping
        if not mapping:
            QtWidgets.QMessageBox.warning(
                self,
                "No Names Changed",
                "Edit at least one coordinate or dimension name.",
            )
            return

        if "" in mapping.values():
            QtWidgets.QMessageBox.warning(
                self,
                "Empty Name",
                "Names cannot be empty.",
            )
            return

        if (
            not self.is_batch_mode
            and (error := self._name_error(self.data)) is not None
        ):
            QtWidgets.QMessageBox.warning(self, "Duplicate Names", error)
            return

        super().accept()

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        if not self._rename_mapping:
            raise ValueError("No names changed")
        return RenameDimsCoordsOperation(
            mapping=typing.cast("dict[Hashable, Hashable]", self._rename_mapping)
        )

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            RenameDimsCoordsOperation,
        ):
            return
        remaining = set(operation.mapping)
        for row, name in enumerate(self._rename_sources):
            item = self.table.item(row, 1)
            if item is not None:
                item.setText(str(operation.mapping.get(name, name)))
            remaining.discard(name)
        if remaining:
            unavailable = sorted(str(name) for name in remaining)
            raise ValueError(f"Names {unavailable!r} are not available")


class AssignCoordsDialog(DataTransformDialog):
    title = "Coordinate Editor"
    _graph_output_name = AffineCoordOperation.history_output_name
    operation_types = (
        AffineCoordOperation,
        AssignCoordsOperation,
        AssignScalarCoordOperation,
        AssignCoord1DOperation,
        DropScalarCoordsOperation,
    )

    def setup_widgets(self) -> None:
        apply_button = self.buttonBox.button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
        )
        if apply_button is not None:  # pragma: no branch
            apply_button.setObjectName("coordinateEditorApplyButton")
            self._default_apply_text = apply_button.text()
        self._mode_tabs = QtWidgets.QTabWidget(self)
        self._mode_tabs.setObjectName("coordinateEditorModeTabs")
        self._mode_tabs.setUsesScrollButtons(False)
        self._mode_tabs.setElideMode(QtCore.Qt.TextElideMode.ElideNone)
        self.layout_.addRow(self._mode_tabs)

        scalar_coords: dict[str, float] = {}
        for name, coord in self.data.coords.items():
            values = np.asarray(coord.values)
            if (
                values.ndim == 0
                and values.dtype.kind in "iuf"
                and np.isfinite(values).item()
            ):
                scalar_coords[str(name)] = float(values)

        existing_widget = QtWidgets.QWidget(self)
        existing_layout = QtWidgets.QVBoxLayout(existing_widget)

        existing_coord_names: list[str] = [str(d) for d in self.data.dims]
        existing_coord_names.extend(
            str(k) for k in self.data.coords if k not in self.data.dims
        )
        self._coord_combo = QtWidgets.QComboBox()
        self._coord_combo.setObjectName("coordinateEditorCoordinateSelector")
        self._coord_combo.addItems(existing_coord_names)
        existing_layout.addWidget(self._coord_combo)

        self._coord_combo.currentTextChanged.connect(self._coord_selection_changed)

        self.coord_widget = CoordinateEditorWidget(
            np.array([0, 1]),
            scalar_coords=scalar_coords,
        )
        values_page = self.coord_widget.edit_mode_tabs.widget(0)
        if values_page is not None:  # pragma: no branch
            values_page.setObjectName("coordinateEditorValuesPage")
        scale_offset_page = self.coord_widget.edit_mode_tabs.widget(1)
        if scale_offset_page is not None:  # pragma: no branch
            scale_offset_page.setObjectName("coordinateEditorScaleOffsetPage")
        if self.coord_widget.offset_label is not None:  # pragma: no branch
            self.coord_widget.offset_label.setObjectName("coordinateEditorOffsetLabel")
        self._coord_selection_changed()
        existing_layout.addWidget(self.coord_widget)
        self._mode_tabs.addTab(existing_widget, "Edit Existing")

        add_widget = QtWidgets.QWidget(self)
        add_layout = QtWidgets.QFormLayout(add_widget)
        add_widget.setLayout(add_layout)

        self._add_name_edit = QtWidgets.QLineEdit()
        add_layout.addRow("Name", self._add_name_edit)

        self._add_kind_combo = QtWidgets.QComboBox()
        self._add_kind_combo.addItems(["Scalar", "1D Along Coordinate"])
        self._add_kind_combo.currentTextChanged.connect(self._sync_add_widgets)
        add_layout.addRow("Kind", self._add_kind_combo)

        self._add_ref_combo = QtWidgets.QComboBox()
        self._populate_add_reference_combo()
        self._add_ref_combo.currentIndexChanged.connect(self._add_reference_changed)
        add_layout.addRow("Reference", self._add_ref_combo)

        self._add_value_mode_combo = QtWidgets.QComboBox()
        self._add_value_mode_combo.addItems(["Numeric Values", "Python Literal"])
        self._add_value_mode_combo.currentTextChanged.connect(self._sync_add_widgets)
        add_layout.addRow("Value Mode", self._add_value_mode_combo)

        self._add_value_stack = QtWidgets.QStackedWidget()
        self._add_coord_widget = CoordinateEditorWidget(np.array([0.0, 1.0]))
        self._add_value_stack.addWidget(self._add_coord_widget)

        literal_widget = QtWidgets.QWidget(self)
        literal_layout = QtWidgets.QFormLayout(literal_widget)
        literal_widget.setLayout(literal_layout)
        self._add_literal_edit = QtWidgets.QLineEdit("0.0")
        literal_layout.addRow("Value", self._add_literal_edit)
        self._add_value_stack.addWidget(literal_widget)
        add_layout.addRow(self._add_value_stack)

        self._mode_tabs.addTab(add_widget, "Add Coordinate")
        self._add_reference_changed()
        self._sync_add_widgets()

        remove_widget = QtWidgets.QWidget(self)
        remove_layout = QtWidgets.QVBoxLayout(remove_widget)
        remove_layout.addWidget(
            QtWidgets.QLabel("Select scalar coordinates to remove.")
        )

        self._remove_coord_table = QtWidgets.QTableWidget(0, 3)
        self._remove_coord_table.setObjectName("coordinateEditorRemoveTable")
        self._remove_coord_table.setHorizontalHeaderLabels(["Remove", "Name", "Value"])
        self._remove_coord_table.setAlternatingRowColors(True)
        self._remove_coord_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._remove_coord_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._remove_coord_items: dict[Hashable, QtWidgets.QTableWidgetItem] = {}
        for name, coord in self.data.coords.items():
            if coord.ndim != 0:
                continue
            row = self._remove_coord_table.rowCount()
            self._remove_coord_table.insertRow(row)
            check_item = QtWidgets.QTableWidgetItem()
            check_item.setFlags(
                QtCore.Qt.ItemFlag.ItemIsUserCheckable
                | QtCore.Qt.ItemFlag.ItemIsSelectable
                | QtCore.Qt.ItemFlag.ItemIsEnabled
            )
            check_item.setCheckState(QtCore.Qt.CheckState.Unchecked)
            self._remove_coord_table.setItem(row, 0, check_item)
            self._remove_coord_items[name] = check_item
            self._remove_coord_table.setItem(
                row, 1, QtWidgets.QTableWidgetItem(str(name))
            )
            value_text = str(coord.values)
            value_item = QtWidgets.QTableWidgetItem(value_text)
            value_item.setToolTip(value_text)
            self._remove_coord_table.setItem(row, 2, value_item)

        header = typing.cast(
            "QtWidgets.QHeaderView", self._remove_coord_table.horizontalHeader()
        )
        for column in (0, 1):
            header.setSectionResizeMode(
                column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
            )
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        typing.cast(
            "QtWidgets.QHeaderView", self._remove_coord_table.verticalHeader()
        ).hide()
        self._remove_coord_table.resizeRowsToContents()
        self._remove_coord_table.setVisible(bool(self._remove_coord_items))
        remove_layout.addWidget(self._remove_coord_table)

        self._remove_selection_label = QtWidgets.QLabel()
        remove_layout.addWidget(self._remove_selection_label)
        self._mode_tabs.addTab(remove_widget, "Remove Coordinates")
        self._remove_coord_table.itemChanged.connect(self._sync_remove_widgets)
        self._mode_tabs.currentChanged.connect(self._sync_remove_widgets)
        self._sync_remove_widgets()

    @property
    def _selected_remove_coords(self) -> tuple[Hashable, ...]:
        return tuple(
            name
            for name, item in self._remove_coord_items.items()
            if item.checkState() == QtCore.Qt.CheckState.Checked
        )

    @QtCore.Slot()
    def _sync_remove_widgets(self) -> None:
        count = len(self._selected_remove_coords)
        if self._remove_coord_items:
            noun = "coordinate" if count == 1 else "coordinates"
            self._remove_selection_label.setText(f"{count} {noun} selected")
        else:
            self._remove_selection_label.setText("No scalar coordinates to remove.")
        apply_button = self.buttonBox.button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
        )
        if apply_button is not None:  # pragma: no branch
            removing = self._mode_tabs.currentIndex() == 2
            apply_button.setText(
                "Remove Selected" if removing else self._default_apply_text
            )
            apply_button.setEnabled(not removing or count > 0)

    @property
    def current_coord_name(self) -> str:
        """Get the name of the currently selected coordinate."""
        return self._coord_combo.currentText()

    @QtCore.Slot()
    def _coord_selection_changed(self) -> None:
        self.coord_widget.set_old_coord(self.data[self.current_coord_name].values)

    def _populate_add_reference_combo(self) -> None:
        self._add_ref_combo.clear()
        added_dims: set[Hashable] = set()
        for dim in self.data.dims:
            if dim in self.data.coords:
                coord = self.data.coords[dim]
                if coord.ndim == 1:
                    self._add_ref_combo.addItem(f"{dim} (dimension)", userData=dim)
                    added_dims.add(dim)
        for coord_name, coord in self.data.coords.items():
            if coord_name in self.data.dims or coord.ndim != 1:
                continue
            dim = coord.dims[0]
            if dim in self.data.dims:
                self._add_ref_combo.addItem(
                    f"{coord_name} ({dim})",
                    userData=dim,
                )
                added_dims.add(dim)
        for dim in self.data.dims:
            if dim not in added_dims:
                self._add_ref_combo.addItem(str(dim), userData=dim)

    @QtCore.Slot()
    @QtCore.Slot(str)
    def _sync_add_widgets(self, _text: str | None = None) -> None:
        is_scalar = self._add_kind_combo.currentText() == "Scalar"
        self._add_ref_combo.setEnabled(not is_scalar)
        self._add_value_mode_combo.setEnabled(not is_scalar)
        use_literal = (
            is_scalar or self._add_value_mode_combo.currentText() == "Python Literal"
        )
        self._add_value_stack.setCurrentIndex(1 if use_literal else 0)

    @QtCore.Slot()
    @QtCore.Slot(int)
    def _add_reference_changed(self, _index: int | None = None) -> None:
        if self._add_ref_combo.count() == 0:
            return
        dim = typing.cast(
            "Hashable",
            self._add_ref_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )
        label = self._add_ref_combo.currentText()
        coord_name = label.split(" (", 1)[0]
        if coord_name in self.data.coords:
            values = self.data.coords[coord_name].values
        else:
            values = np.arange(self.data.sizes[dim], dtype=float)
        self._add_coord_widget.set_old_coord(values)

    def _add_coord_values(self) -> tuple[typing.Any, Hashable | None]:
        if self._add_kind_combo.currentText() == "Scalar":
            value = ast.literal_eval(self._add_literal_edit.text().strip())
            if isinstance(value, (list, tuple, dict)):
                raise ValueError("Scalar coordinates must use a scalar value.")
            return value, None

        dim = typing.cast(
            "Hashable",
            self._add_ref_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )
        if self._add_value_mode_combo.currentText() == "Numeric Values":
            values = (
                self._add_coord_widget.affine_coord
                if self._add_coord_widget.use_affine_transform
                else self._add_coord_widget.new_coord
            )
        else:
            values = np.asarray(ast.literal_eval(self._add_literal_edit.text().strip()))

        values = np.asarray(values)
        if values.ndim != 1:
            raise ValueError("1D coordinates must use a one-dimensional value.")
        if values.size != self.data.sizes[dim]:
            raise ValueError(
                f"Coordinate length {values.size} does not match dimension "
                f"{dim!r} length {self.data.sizes[dim]}."
            )
        return values, dim

    @QtCore.Slot()
    def accept(self) -> None:
        if self._mode_tabs.currentIndex() == 2 and not self._selected_remove_coords:
            QtWidgets.QMessageBox.warning(
                self,
                "No Coordinates Selected",
                "Choose at least one scalar coordinate to remove.",
            )
            return
        if self._mode_tabs.currentIndex() != 1:
            super().accept()
            return

        name = self._add_name_edit.text().strip()
        if not name:
            QtWidgets.QMessageBox.warning(
                self,
                "Empty Name",
                "Coordinate names cannot be empty.",
            )
            return

        if name in self.data.dims or name in self.data.coords:
            QtWidgets.QMessageBox.warning(
                self,
                "Duplicate Name",
                f"A coordinate or dimension named {name!r} already exists.",
            )
            return

        try:
            self._add_coord_values()
        except Exception as exc:
            _show_warning_with_traceback(
                self,
                "Invalid Coordinate Value",
                str(exc),
            )
            return

        super().accept()

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        if self._mode_tabs.currentIndex() == 2:
            return DropScalarCoordsOperation(names=self._selected_remove_coords)
        if self._mode_tabs.currentIndex() == 1:
            values, dim = self._add_coord_values()
            name = self._add_name_edit.text().strip()
            if dim is None:
                return AssignScalarCoordOperation(
                    coord_name=name,
                    value=values,
                    add_only=True,
                )
            return AssignCoord1DOperation(
                coord_name=name,
                dim=dim,
                values=values,
                add_only=True,
            )
        if self.coord_widget.use_affine_transform:
            return AffineCoordOperation(
                coord_name=self.current_coord_name,
                scale=self.coord_widget.affine_scale,
                offset=self.coord_widget.affine_offset,
                offset_coord=self.coord_widget.affine_offset_coord,
                offset_coord_sign=self.coord_widget.affine_offset_coord_sign,
            )
        return AssignCoordsOperation(
            coord_name=self.current_coord_name,
            values=self.coord_widget.new_coord,
        )

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if isinstance(operation, DropScalarCoordsOperation):
            for name in operation.names:
                if name not in self._remove_coord_items:
                    raise ValueError(f"Scalar coordinate {name!r} is not available")
            for name, item in self._remove_coord_items.items():
                item.setCheckState(
                    QtCore.Qt.CheckState.Checked
                    if name in operation.names
                    else QtCore.Qt.CheckState.Unchecked
                )
            self._mode_tabs.setCurrentIndex(2)
            return
        if isinstance(
            operation,
            AffineCoordOperation,
        ):
            if not _set_combo_text(self._coord_combo, operation.coord_name):
                raise ValueError(
                    f"Coordinate {operation.coord_name!r} is not available"
                )
            self._mode_tabs.setCurrentIndex(0)
            self.coord_widget.edit_mode_tabs.setCurrentIndex(1)
            self.coord_widget.scale_spin.setValue(float(operation.scale))
            self.coord_widget.offset_spin.setValue(float(operation.offset))
            if operation.offset_coord is not None:
                if not _set_combo_data(
                    self.coord_widget.offset_coord_combo,
                    operation.offset_coord,
                ):
                    raise ValueError(
                        f"Scalar coordinate {operation.offset_coord!r} is not available"
                    )
                _set_combo_data(
                    self.coord_widget.offset_coord_sign_combo,
                    operation.offset_coord_sign,
                )
            self.coord_widget.update_affine_preview()
            return
        if isinstance(
            operation,
            AssignCoordsOperation,
        ):
            if not _set_combo_text(self._coord_combo, operation.coord_name):
                raise ValueError(
                    f"Coordinate {operation.coord_name!r} is not available"
                )
            self._mode_tabs.setCurrentIndex(0)
            self.coord_widget.edit_mode_tabs.setCurrentIndex(0)
            self.coord_widget._set_table_values(operation.decoded_values)
            return
        if isinstance(
            operation,
            AssignScalarCoordOperation,
        ):
            self._mode_tabs.setCurrentIndex(1)
            self._add_name_edit.setText(str(operation.coord_name))
            self._add_kind_combo.setCurrentText("Scalar")
            self._add_literal_edit.setText(
                _provenance_value_code(operation.decoded_value)
            )
            self._sync_add_widgets()
            return
        if isinstance(
            operation,
            AssignCoord1DOperation,
        ):
            self._mode_tabs.setCurrentIndex(1)
            self._add_name_edit.setText(str(operation.coord_name))
            self._add_kind_combo.setCurrentText("1D Along Coordinate")
            if not _set_combo_data(self._add_ref_combo, operation.dim):
                raise ValueError(f"Dimension {operation.dim!r} is not available")
            values = operation.decoded_values
            if values.dtype.kind == "f":
                self._add_value_mode_combo.setCurrentText("Numeric Values")
                self._add_reference_changed()
                self._add_coord_widget._set_table_values(values)
            else:
                self._add_value_mode_combo.setCurrentText("Python Literal")
                self._add_literal_edit.setText(repr(values.tolist()))
            self._sync_add_widgets()


_ATTR_TYPE_NAMES: tuple[str, ...] = (
    "String",
    "Int",
    "Float",
    "Bool",
    "Python literal",
)


def _attr_display_value(value: typing.Any) -> tuple[str, str]:
    value = erlab.utils.misc._convert_to_native(value)
    text = (
        value
        if isinstance(value, str)
        else erlab.interactive.utils._parse_single_arg(value)
    )
    if isinstance(value, bool):
        return "Bool", text
    if isinstance(value, int):
        return "Int", text
    if isinstance(value, float):
        return "Float", text
    if isinstance(value, str):
        return "String", text
    return "Python literal", text


def _parse_attr_value(type_name: str, text: str) -> typing.Any:
    stripped = text.strip()
    match type_name:
        case "String":
            return text
        case "Int":
            return int(stripped)
        case "Float":
            return float(stripped)
        case "Bool":
            lowered = stripped.casefold()
            if lowered in {"true", "1", "yes"}:
                return True
            if lowered in {"false", "0", "no"}:
                return False
            raise ValueError("Bool attributes must be True or False.")
        case "Python literal":
            return ast.literal_eval(stripped)
        case _:
            raise ValueError(f"Unknown attribute type: {type_name}.")


def _attr_values_equal(left: typing.Any, right: typing.Any) -> bool:
    try:
        equal = left == right
    except Exception:
        return False
    if isinstance(equal, np.ndarray):
        return bool(np.all(equal))
    return bool(equal)


class AssignAttrsDialog(DataTransformDialog):
    title = "Attribute Editor"
    operation_types = (AssignAttrsOperation,)

    def setup_widgets(self) -> None:
        self._original_attrs = dict(self.data.attrs)
        self.table = QtWidgets.QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Name", "Type", "Value"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSortingEnabled(False)
        self.layout_.addRow(self.table)

        self.add_attr_button = QtWidgets.QPushButton("Add Attribute")
        self.add_attr_button.clicked.connect(self._add_empty_row)
        self.layout_.addRow(self.add_attr_button)

        for key, value in self._original_attrs.items():
            self._add_attr_row(key, value, editable_name=False)

        header = typing.cast("QtWidgets.QHeaderView", self.table.horizontalHeader())
        header.setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.resizeRowsToContents()

    def _add_attr_row(
        self,
        key: Hashable | str,
        value: typing.Any,
        *,
        editable_name: bool,
    ) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)

        key_item = QtWidgets.QTableWidgetItem("" if editable_name else str(key))
        key_item.setData(QtCore.Qt.ItemDataRole.UserRole, key)
        if not editable_name:
            key_item.setFlags(
                QtCore.Qt.ItemFlag.ItemIsSelectable | QtCore.Qt.ItemFlag.ItemIsEnabled
            )
        self.table.setItem(row, 0, key_item)

        type_name, value_text = _attr_display_value(value)
        type_combo = QtWidgets.QComboBox()
        type_combo.addItems(_ATTR_TYPE_NAMES)
        type_combo.setCurrentText(type_name)
        self.table.setCellWidget(row, 1, type_combo)
        self.table.setItem(row, 2, QtWidgets.QTableWidgetItem(value_text))

    @QtCore.Slot()
    def _add_empty_row(self) -> None:
        self._add_attr_row("", "", editable_name=True)

    def _row_key(self, row: int) -> Hashable:
        item = self.table.item(row, 0)
        if item is None:
            return ""
        original = item.data(QtCore.Qt.ItemDataRole.UserRole)
        if original in self._original_attrs:
            return typing.cast("Hashable", original)
        return item.text().strip()

    def _row_type(self, row: int) -> str:
        combo = typing.cast("QtWidgets.QComboBox", self.table.cellWidget(row, 1))
        return combo.currentText()

    def _row_text(self, row: int) -> str:
        item = self.table.item(row, 2)
        return "" if item is None else item.text()

    def _attrs_from_table(self) -> dict[Hashable, typing.Any]:
        attrs: dict[Hashable, typing.Any] = {}
        for row in range(self.table.rowCount()):
            key = self._row_key(row)
            if key == "":
                raise ValueError("Attribute names cannot be empty.")
            attrs[key] = _parse_attr_value(self._row_type(row), self._row_text(row))
        return attrs

    @property
    def _changed_attrs(self) -> dict[Hashable, typing.Any]:
        attrs = self._attrs_from_table()
        return {
            key: value
            for key, value in attrs.items()
            if key not in self._original_attrs
            or not _attr_values_equal(value, self._original_attrs[key])
        }

    def _duplicate_names(self) -> list[Hashable]:
        seen: set[Hashable] = set()
        duplicates: list[Hashable] = []
        for row in range(self.table.rowCount()):
            key = self._row_key(row)
            if key in seen and key not in duplicates:
                duplicates.append(key)
            seen.add(key)
        return duplicates

    @QtCore.Slot()
    def accept(self) -> None:
        try:
            self._attrs_from_table()
        except Exception as exc:
            _show_warning_with_traceback(
                self,
                "Invalid Attribute Value",
                str(exc),
            )
            return

        duplicates = self._duplicate_names()
        if duplicates:
            duplicate_text = ", ".join(str(name) for name in duplicates)
            QtWidgets.QMessageBox.warning(
                self,
                "Duplicate Names",
                f"Attribute names must be unique: {duplicate_text}.",
            )
            return

        if not self._changed_attrs:
            QtWidgets.QMessageBox.warning(
                self,
                "No Attributes Changed",
                "Edit at least one attribute or add a new one.",
            )
            return

        super().accept()

    def source_transform_operation(
        self,
    ) -> ToolProvenanceOperation:
        return AssignAttrsOperation(attrs=self._changed_attrs)

    def restore_transform_operation(
        self,
        operation: ToolProvenanceOperation,
    ) -> None:
        if not isinstance(
            operation,
            AssignAttrsOperation,
        ):
            return
        row_by_key = {self._row_key(row): row for row in range(self.table.rowCount())}
        for key, value in operation.attrs.items():
            row = row_by_key.get(key)
            if row is None:
                self._add_attr_row(key, value, editable_name=True)
                row = self.table.rowCount() - 1
                key_item = self.table.item(row, 0)
                if key_item is not None:
                    key_item.setText(str(key))
            type_name, value_text = _attr_display_value(value)
            type_combo = typing.cast(
                "QtWidgets.QComboBox", self.table.cellWidget(row, 1)
            )
            if not _set_combo_text(type_combo, type_name):
                raise ValueError(f"Attribute type {type_name!r} is not available")
            value_item = self.table.item(row, 2)
            if value_item is not None:
                value_item.setText(value_text)


class _ROIDialog(DataTransformDialog):
    """Use physical vertices from the plot or from an earlier calculation."""

    enable_copy = True

    def __init__(
        self,
        roi: ItoolPolyLineROI | ImageSlicerArea,
        *,
        provenance_edit_mode: bool = False,
        dialog_parent: QtWidgets.QWidget | None = None,
    ) -> None:
        if isinstance(roi, erlab.interactive.imagetool.viewer.ImageSlicerArea):
            # History provides the recorded input, even if the ROI no longer exists.
            self.roi = None
            area = roi
        else:
            self.roi = roi
            area = roi.slicer_area
            self._plot_vertices = roi._get_vertices()
            self._required_coords = tuple(
                dim for dim in self._plot_vertices if dim in area.displayed_data.coords
            )
        self._vertex_table: QtWidgets.QTableWidget | None = None
        super().__init__(
            area,
            provenance_edit_mode=provenance_edit_mode,
            dialog_parent=dialog_parent,
        )

    def _restore_vertices(
        self,
        dims: tuple[Hashable, ...],
        points: npt.NDArray,
        required_coords: tuple[Hashable, ...],
    ) -> None:
        # On a nonuniform axis the plot editor uses display indices. History
        # already has physical coordinates and must never map them a second time.
        self._dims = dims
        self._required_coords = required_coords
        if self._vertex_table is None:
            self._vertex_table = QtWidgets.QTableWidget()
            self.layout_.insertRow(
                0, "Vertices in axis coordinates", self._vertex_table
            )
        self._vertex_table.setRowCount(len(points))
        self._vertex_table.setColumnCount(len(dims))
        self._vertex_table.setHorizontalHeaderLabels([str(dim) for dim in dims])
        for i, point in enumerate(points):
            for j, value in enumerate(point):
                self._vertex_table.setItem(
                    i, j, QtWidgets.QTableWidgetItem(str(float(value)))
                )

    def _vertices(self) -> dict[Hashable, list[float]]:
        if self._vertex_table is None:
            if self.roi is None:
                raise ValueError("Select an ROI operation to edit.")
            return {dim: list(points) for dim, points in self._plot_vertices.items()}

        vertices: dict[Hashable, list[float]] = {dim: [] for dim in self._dims}
        for i in range(self._vertex_table.rowCount()):
            for j, dim in enumerate(self._dims):
                item = self._vertex_table.item(i, j)
                try:
                    vertices[dim].append(float(item.text() if item else ""))
                except ValueError:
                    raise ValueError(
                        f"Enter a number for {dim} at vertex {i + 1}."
                    ) from None
        return vertices

    def _valid_roi(self) -> bool:
        try:
            self.source_transform_operation()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid ROI", str(exc))
            return False
        return True

    @QtCore.Slot()
    def accept(self) -> None:
        if self._valid_roi():
            super().accept()

    @QtCore.Slot()
    def _copy(self) -> None:
        if self._valid_roi():
            super()._copy()


class ROIPathDialog(_ROIDialog):
    title = "Slice Along ROI Path"
    operation_types = (SliceAlongPathOperation,)

    def setup_widgets(self) -> None:
        self._step_spin = erlab.interactive.utils.BetterSpinBox(
            compact=False, exact_float=True
        )
        self._closed_check = QtWidgets.QCheckBox("Close Path")
        if self.roi is not None:
            axes = self.roi.plot_item.display_axis
            decimals = max(self.array_slicer.get_significant(ax) for ax in axes)
            default_step = min(abs(self.array_slicer.incs[ax]) for ax in axes)
            self._step_spin.setSingleStep(10 ** (-decimals))
            self._step_spin.setValue(round(default_step, decimals))
            self._closed_check.setChecked(self.roi.closed)
        self._dim_name_line = QtWidgets.QLineEdit("path")
        self.layout_.addRow("Step Size", self._step_spin)
        self.layout_.addRow("New Dim Name", self._dim_name_line)
        self.layout_.addRow(self._closed_check)

    def source_transform_operation(self) -> SliceAlongPathOperation:
        vertices = self._vertices()
        if self._closed_check.isChecked():
            for values in vertices.values():
                if values:
                    values.append(values[0])
        operation = SliceAlongPathOperation(
            vertices=vertices,
            required_coords=self._required_coords,
            step_size=self._step_spin.value(),
            dim_name=self._dim_name_line.text().strip(),
        )
        operation.validate_input(self.data)
        # A segment with no samples loses a vertex in the interpolated path.
        counts = erlab.analysis.interpolate._path_segment_counts(
            np.column_stack(tuple(vertices.values())), operation.step_size
        )
        if min(counts) < 1:
            raise ValueError(
                "The step size skips a path vertex. Reduce Step Size or move "
                "the vertices farther apart."
            )
        return operation

    def restore_transform_operation(self, operation: ToolProvenanceOperation) -> None:
        if not isinstance(operation, SliceAlongPathOperation):
            return
        operation.validate_input(self.data)
        points = np.column_stack(tuple(operation.vertices.values()))
        closed = np.array_equal(points[0], points[-1])
        self._restore_vertices(
            tuple(operation.vertices),
            points[:-1] if closed else points,
            operation.required_coords,
        )
        self._closed_check.setChecked(closed)
        self._step_spin.setValue(operation.step_size)
        self._dim_name_line.setText(operation.dim_name)


class ROIMaskDialog(_ROIDialog):
    title = "Mask with ROI"
    operation_types = (MaskWithPolygonOperation,)

    def setup_widgets(self) -> None:
        self._invert_check = QtWidgets.QCheckBox("Invert Mask")
        self.layout_.addRow(self._invert_check)
        self._drop_check = QtWidgets.QCheckBox("Drop Masked Values")
        self.layout_.addRow(self._drop_check)

    def source_transform_operation(self) -> MaskWithPolygonOperation:
        vertices = self._vertices()
        x, y = vertices
        points = list(zip(vertices[x], vertices[y], strict=True))
        if self._vertex_table is None and len(set(points)) < 3:
            raise ValueError(
                "A polygon needs three distinct vertices. Click a segment to add a "
                "vertex or move a handle."
            )
        operation = MaskWithPolygonOperation(
            vertices=points,
            dims=(x, y),
            required_coords=self._required_coords,
            invert=self._invert_check.isChecked(),
            drop=self._drop_check.isChecked(),
        )
        operation.validate_input(self.data)
        return operation

    def restore_transform_operation(self, operation: ToolProvenanceOperation) -> None:
        if not isinstance(operation, MaskWithPolygonOperation):
            return
        self._restore_vertices(
            operation.dims, np.asarray(operation.vertices), operation.required_coords
        )
        self._invert_check.setChecked(operation.invert)
        self._drop_check.setChecked(operation.drop)
