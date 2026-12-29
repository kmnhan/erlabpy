"""Discover and restore editors for provenance operations."""

from __future__ import annotations

import ast
import dataclasses
import typing

from qtpy import QtCore, QtWidgets

import erlab
import erlab.interactive.utils
from erlab._provenance._operations import (
    BoxcarFilterOperation,
    ConcatOperation,
    DivideByCoordOperation,
    GaussianFilterOperation,
    NormalizeOperation,
    PythonOperation,
    ScriptCodeOperation,
    SortByOperation,
)
from erlab.interactive.imagetool import _kspace_ui, dialogs
from erlab.interactive.imagetool.manager._dialogs import _ConcatDialog

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

    from erlab._provenance._model import (
        ToolProvenanceOperation,
        ToolProvenanceSpec,
        _ProvenanceStepRef,
    )
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager


@dataclasses.dataclass(frozen=True)
class _OperationDialogMatch:
    dialog_cls: type[dialogs._DataManipulationDialog]
    start: int
    stop: int
    focus: str | None = None


@dataclasses.dataclass(frozen=True)
class _OperationEditorContractState:
    dialog_cls: type[dialogs._DataManipulationDialog]
    operation_types: tuple[type[ToolProvenanceOperation], ...]
    kind: typing.Literal["transform", "filter"]
    supports_restore: bool
    grouped: bool
    overrides_group_matcher: bool
    group_kind: str | None = None


_NATIVE_TERMINAL_CURRENT_DATA_EDITORS: tuple[
    tuple[
        type[dialogs._DataManipulationDialog],
        type[ToolProvenanceOperation],
    ],
    ...,
] = (
    (
        dialogs.NormalizeDialog,
        NormalizeOperation,
    ),
    (
        dialogs.GaussianFilterDialog,
        GaussianFilterOperation,
    ),
    (
        dialogs._BoxcarFilterDialog,
        BoxcarFilterOperation,
    ),
    (
        dialogs.DivideByCoordDialog,
        DivideByCoordOperation,
    ),
    (
        dialogs.SortByDialog,
        SortByOperation,
    ),
)


def _step_code(operation: ToolProvenanceOperation) -> str:
    """Use the step's own public names, independent of tree order or placement."""
    if isinstance(operation, PythonOperation):
        return operation.code
    slots = {slot: slot for slot in operation.input_slots()}
    try:
        return operation.replay_code("data", output_name=None, bound_inputs=slots)
    except NotImplementedError:
        return operation.replay_code("data", output_name="result", bound_inputs=slots)


def _edited_step_operation(
    operation: ToolProvenanceOperation, code: str
) -> ToolProvenanceOperation:
    from erlab._provenance._model import operation_from_expression

    body = ast.parse(code).body
    slots = operation.input_slots()
    match body:
        case [ast.Expr(value=value)] | [
            ast.Assign(targets=[ast.Name(id="result")], value=value)
        ]:
            native = operation_from_expression(value, slots=slots)
        case _:
            native = None
    if native is not None and native.input_slots() == slots:
        return native
    return PythonOperation(code=code, slots=slots)


class _ScriptCodeEditDialog(QtWidgets.QDialog):
    def __init__(
        self,
        operation: ToolProvenanceOperation,
        parent: QtWidgets.QWidget,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("managerProvenanceScriptCodeEditDialog")
        self.setWindowTitle("Edit Python Code")
        self.setModal(True)
        layout = QtWidgets.QVBoxLayout(self)

        if isinstance(operation, ScriptCodeOperation):
            code = operation.code or ""
        else:
            code = _step_code(operation)
            names = ", ".join(("data", *operation.input_slots()))
            label = QtWidgets.QLabel(
                f"Use {names} as input. Enter an expression or assign the "
                "output to result.",
                self,
            )
            label.setWordWrap(True)
            layout.addWidget(label)
        self.code_edit = erlab.interactive.utils.PythonCodeEditor(self)
        self.code_edit.setObjectName("managerProvenanceScriptCodeEditor")
        self.code_edit.setPlainText(code)
        self.original = self.code_edit.toPlainText()
        self.code_edit.setPlaceholderText("# Write Python code here")
        self.code_edit.setMinimumHeight(260)
        self.code_edit.setLineWrapMode(QtWidgets.QTextEdit.LineWrapMode.NoWrap)
        self.code_edit.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.code_edit.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.code_edit.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        layout.addWidget(self.code_edit)

        self.button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.button_box.setObjectName("managerProvenanceScriptCodeEditButtonBox")
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)

    def code(self) -> str:
        return self.code_edit.toPlainText()

    @QtCore.Slot()
    def accept(self) -> None:
        try:
            ast.parse(self.code(), mode="exec")
        except SyntaxError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Python Code",
                f"Python code is not valid: {exc}",
            )
            return
        super().accept()


class _ConcatOperationEditDialog(_ConcatDialog):
    def __init__(
        self,
        operation: ConcatOperation,
        parent: ImageToolManager,
    ) -> None:
        super().__init__(parent)
        self._operation = operation
        self.setObjectName("managerProvenanceConcatEditDialog")
        self.setWindowTitle("Edit Concatenate")
        self._dim_line.setText(operation.dim)
        kwargs = operation.kwargs
        for name, combo in self._concat_options.items():
            if name in kwargs:
                combo.setCurrentText(kwargs[name])
            else:
                combo.setPlaceholderText("xarray default")
                combo.setCurrentIndex(-1)
        for widget in (
            self._result_combo,
            self._replace_target_combo,
            self._sources_combo,
        ):
            self._option_layout.setRowVisible(widget, False)

    def operation(self) -> ConcatOperation:
        return ConcatOperation(
            input_count=self._operation.input_count,
            group=self._operation.group,
            **self.concat_kwargs(),
        )

    def open(self) -> None:
        QtWidgets.QDialog.open(self)

    @QtCore.Slot()
    def accept(self) -> None:
        try:
            self.operation()
        except (TypeError, ValueError):
            reason = (
                "Enter a dimension name."
                if not self._dim_line.text()
                else "coords='different' cannot be used with compat='override'."
            )
            QtWidgets.QMessageBox.warning(self, "Invalid Concatenate Options", reason)
            return
        QtWidgets.QDialog.accept(self)


def _iter_dialog_classes(
    cls: type[dialogs._DataManipulationDialog],
) -> Iterator[type[dialogs._DataManipulationDialog]]:
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _iter_dialog_classes(subclass)


def _iter_imagetool_dialog_classes(
    cls: type[dialogs._DataManipulationDialog],
) -> Iterator[type[dialogs._DataManipulationDialog]]:
    for dialog_cls in _iter_dialog_classes(cls):
        if dialog_cls.__module__ == dialogs.__name__:
            yield dialog_cls


def _dialog_declares_operation_type(
    dialog_cls: type[dialogs._DataManipulationDialog],
    operation_type: type[ToolProvenanceOperation],
) -> bool:
    return any(
        issubclass(operation_type, declared_type)
        for declared_type in dialog_cls.operation_types
    )


def _dialog_supports_transform_restore(
    dialog_cls: type[dialogs.DataTransformDialog],
) -> bool:
    return (
        dialog_cls.restore_transform_operation
        is not dialogs.DataTransformDialog.restore_transform_operation
        or dialog_cls.restore_transform_operations
        is not dialogs.DataTransformDialog.restore_transform_operations
    )


def _dialog_supports_filter_restore(
    dialog_cls: type[dialogs.DataFilterDialog],
) -> bool:
    return (
        dialog_cls.restore_filter_operation
        is not dialogs.DataFilterDialog.restore_filter_operation
    )


def _dialog_is_group_editor(dialog_cls: type[dialogs.DataTransformDialog]) -> bool:
    return bool(dialog_cls.grouped_operation_only or dialog_cls.operation_group_kind)


def _dialog_overrides_operation_group_for_edit(
    dialog_cls: type[dialogs.DataTransformDialog],
) -> bool:
    return (
        typing.cast("typing.Any", dialog_cls.operation_group_for_edit).__func__
        is not typing.cast(
            "typing.Any", dialogs.DataTransformDialog.operation_group_for_edit
        ).__func__
    )


def _standalone_editor_dialog_classes_for_operation_type(
    operation_type: type[ToolProvenanceOperation],
) -> tuple[type[dialogs._DataManipulationDialog], ...]:
    matches: list[type[dialogs._DataManipulationDialog]] = []
    for dialog_base_cls in _iter_imagetool_dialog_classes(dialogs.DataTransformDialog):
        dialog_cls = typing.cast("type[dialogs.DataTransformDialog]", dialog_base_cls)
        if not _dialog_declares_operation_type(dialog_cls, operation_type):
            continue
        if not _dialog_supports_transform_restore(dialog_cls):
            continue
        if _dialog_is_group_editor(dialog_cls):
            continue
        matches.append(dialog_cls)
    for dialog_base_cls in _iter_imagetool_dialog_classes(dialogs.DataFilterDialog):
        dialog_cls = typing.cast("type[dialogs.DataFilterDialog]", dialog_base_cls)
        if not _dialog_declares_operation_type(dialog_cls, operation_type):
            continue
        if not _dialog_supports_filter_restore(dialog_cls):
            continue
        matches.append(dialog_cls)
    return tuple(matches)


def _standalone_editor_dialog_class_for_operation_type(
    operation_type: type[ToolProvenanceOperation],
) -> type[dialogs._DataManipulationDialog] | None:
    matches = _standalone_editor_dialog_classes_for_operation_type(operation_type)
    if len(matches) > 1:
        names = ", ".join(dialog_cls.__name__ for dialog_cls in matches)
        raise RuntimeError(
            f"Multiple standalone provenance editors handle "
            f"{operation_type.__name__}: {names}"
        )
    return matches[0] if matches else None


def _operation_editor_contract_states() -> tuple[_OperationEditorContractState, ...]:
    states: list[_OperationEditorContractState] = []
    for dialog_base_cls in _iter_imagetool_dialog_classes(dialogs.DataTransformDialog):
        dialog_cls = typing.cast("type[dialogs.DataTransformDialog]", dialog_base_cls)
        states.append(
            _OperationEditorContractState(
                dialog_cls=dialog_cls,
                operation_types=tuple(dialog_cls.operation_types),
                kind="transform",
                supports_restore=_dialog_supports_transform_restore(dialog_cls),
                grouped=_dialog_is_group_editor(dialog_cls),
                group_kind=dialog_cls.operation_group_kind,
                overrides_group_matcher=(
                    _dialog_overrides_operation_group_for_edit(dialog_cls)
                ),
            )
        )
    for dialog_base_cls in _iter_imagetool_dialog_classes(dialogs.DataFilterDialog):
        dialog_cls = typing.cast("type[dialogs.DataFilterDialog]", dialog_base_cls)
        states.append(
            _OperationEditorContractState(
                dialog_cls=dialog_cls,
                operation_types=tuple(dialog_cls.operation_types),
                kind="filter",
                supports_restore=_dialog_supports_filter_restore(dialog_cls),
                grouped=False,
                overrides_group_matcher=False,
            )
        )
    return tuple(states)


def _operation_editor_contract_errors() -> list[str]:
    """Check both published calculations and registered dialogs outside the UI path."""
    from erlab._provenance._model import (
        _OPERATION_TYPES,
        ToolProvenanceOperation,
        _ensure_operation_catalog_loaded,
    )

    _ensure_operation_catalog_loaded()
    states = _operation_editor_contract_states()
    declared = {kind for state in states for kind in state.operation_types}
    published = {
        kind
        for kind in _OPERATION_TYPES.values()
        if kind.history_output_name is not None
    }
    operation_types = published | declared

    errors: list[str] = []
    group_editors: dict[str, str] = {}
    for state in states:
        if state.group_kind is None or not state.supports_restore:
            continue
        name = state.dialog_cls.__name__
        if state.group_kind in group_editors:
            errors.append(
                f"Multiple editors for group {state.group_kind!r}: "
                f"{group_editors[state.group_kind]}, {name}"
            )
        group_editors[state.group_kind] = name
    for operation_type in sorted(operation_types, key=lambda cls: cls.__name__):
        matching = [
            state
            for state in states
            if any(
                issubclass(operation_type, declared_type)
                for declared_type in state.operation_types
            )
            and state.supports_restore
        ]
        standalone = tuple(state.dialog_cls for state in matching if not state.grouped)
        grouped = tuple(
            state.dialog_cls
            for state in matching
            if state.grouped and state.overrides_group_matcher
        )
        broken_grouped = tuple(
            state.dialog_cls
            for state in matching
            if state.kind == "transform"
            and state.grouped
            and not state.overrides_group_matcher
        )
        if len(standalone) > 1:
            names = ", ".join(dialog_cls.__name__ for dialog_cls in standalone)
            errors.append(
                f"{operation_type.__name__} has multiple standalone editors: {names}"
            )
        if len(grouped) > 1:
            names = ", ".join(dialog_cls.__name__ for dialog_cls in grouped)
            errors.append(
                f"{operation_type.__name__} has multiple grouped editors: {names}"
            )
        if standalone and grouped:
            standalone_names = ", ".join(
                dialog_cls.__name__ for dialog_cls in standalone
            )
            grouped_names = ", ".join(dialog_cls.__name__ for dialog_cls in grouped)
            errors.append(
                f"{operation_type.__name__} has both standalone and grouped editors: "
                f"{standalone_names}; {grouped_names}"
            )
        errors.extend(
            f"{dialog_cls.__name__} declares {operation_type.__name__} as a "
            "grouped editor but does not override operation_group_for_edit"
            for dialog_cls in broken_grouped
        )
        if standalone or grouped or broken_grouped:
            continue
        # Fail an incomplete dialog declaration even when the calculation
        # could use the general code editor instead.
        if operation_type in declared or not any(
            getattr(operation_type, method)
            is not getattr(ToolProvenanceOperation, method)
            for method in (
                "expression_code",
                "expression_code_with_inputs",
                "statement_code",
                "statement_code_with_inputs",
                "_statement_replay_code_with_inputs",
            )
        ):
            errors.append(f"{operation_type.__name__} has no provenance editor")
    return errors


def _validate_operation_editor_contract() -> None:
    errors = _operation_editor_contract_errors()
    if errors:
        raise RuntimeError(
            "Invalid ImageTool provenance editor contract:\n- " + "\n- ".join(errors)
        )


def _dialog_class_for_operation(
    operation: ToolProvenanceOperation,
) -> type[dialogs._DataManipulationDialog] | None:
    return _standalone_editor_dialog_class_for_operation_type(type(operation))


def _dialog_match_for_operation_ref(
    spec: ToolProvenanceSpec,
    ref: _ProvenanceStepRef,
) -> _OperationDialogMatch | None:
    operation = spec._operation_for_ref(ref)
    if operation is None or ref.operation_index is None:
        return None
    marker = operation.group
    if marker is None:
        standalone = _dialog_class_for_operation(operation)
        if standalone is None:
            return None
        return _OperationDialogMatch(
            standalone, ref.operation_index, ref.operation_index + 1
        )

    # An assignment can also belong to a conversion. Give the group editor
    # only the ordered members of this block. It can reject the calculation,
    # but cannot extend it to adjacent steps or select a subset.
    block = spec._operation_block_ref(ref)
    if block is None:
        return None
    members = spec.operations[block.start : block.stop]
    for dialog_base_cls in _iter_imagetool_dialog_classes(dialogs.DataTransformDialog):
        dialog_cls = typing.cast("type[dialogs.DataTransformDialog]", dialog_base_cls)
        if (
            dialog_cls.operation_group_kind != marker.kind
            or not _dialog_supports_transform_restore(dialog_cls)
        ):
            continue
        accepted = dialog_cls.operation_group_for_edit(
            members, ref.operation_index - block.start
        )
        if accepted == (0, len(members)):
            return _OperationDialogMatch(
                dialog_cls, block.start, block.stop, marker.focus
            )
    return None


def _uneditable_operation_reason(
    operation: ToolProvenanceOperation,
) -> str | None:
    return _kspace_ui.incomplete_kspace_conversion_edit_reason(operation)
