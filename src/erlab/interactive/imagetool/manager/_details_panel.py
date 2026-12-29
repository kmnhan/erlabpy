from __future__ import annotations

import contextlib
import dataclasses
import html
import itertools
import json
import logging
import traceback
import typing
from dataclasses import replace

from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive.imagetool.slicer
import erlab.interactive.utils
from erlab._provenance import Application, FileLoad, FileSource, Follow, Pin
from erlab._provenance._document import SelectedSteps
from erlab._provenance._model import (
    DerivationEntry,
    ReplayStep,
    ScriptInput,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _direct_replay_source_name,
    _ProvenanceDisplayRow,
    _ProvenanceStepRef,
    parse_script_inputs,
    parse_tool_provenance_spec,
    strip_partial_operation_groups,
)
from erlab._provenance._operations import (
    ArithmeticOperation,
    ClipOperation,
    DenoiseOperation,
    FillNaOperation,
    GaussianFilterOperation,
    ImageDerivativeOperation,
    PythonOperation,
    ScriptCodeOperation,
)
from erlab._provenance._recorded_code import _emit_recorded_lineage, _notebook_name
from erlab._provenance._replay import (
    ReplayGraphError,
    SelectedProvenanceScope,
    compile_replay_graph,
    emit_replay_code,
    script_inputs_code,
    selected_provenance_code,
    selected_steps_spec,
)
from erlab.interactive._widgets import _CenteredIconToolButton
from erlab.interactive.imagetool.manager._source_labels import (
    script_input_source_label,
    window_source_label,
)
from erlab.interactive.imagetool.manager._widgets import (
    _METADATA_DERIVATION_ACTIVATABLE_ROLE,
    _METADATA_DERIVATION_INPUT_ROLE,
    _METADATA_DERIVATION_NUMBER_ROLE,
    _METADATA_DERIVATION_ROW_ROLE,
    _METADATA_DERIVATION_SETTINGS_ROLE,
    _METADATA_DERIVATION_TARGET_ROWS_ROLE,
    _ElidedValueLabel,
    _LoadSourceDetailsDialog,
)
from erlab.interactive.imagetool.manager._wrapper import (
    _axis_label,
    _ImageToolWrapper,
    _ManagedWindowNode,
    _MetadataField,
    _preview_curve_from_imagetool,
)

if typing.TYPE_CHECKING:
    import pathlib
    from collections.abc import Iterable

    from erlab._provenance._files import _LoadSourceDetails
    from erlab._provenance._records import DataRevision
    from erlab.interactive.explorer._tabbed_explorer import _TabbedExplorer
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager

logger = logging.getLogger(__name__)

_TOOL_PREVIEW_UPDATE_DELAY_MS = 250
_PROVENANCE_STEPS_CLIPBOARD_MIME = "application/x-erlab-imagetool-provenance-steps+json"
_PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE = "erlab.imagetool.provenance.steps"
_PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_VERSION = 4
_MAXIMUM_WRAPPED_METADATA_LINES = 4
_MAXIMUM_DERIVATION_TOOLTIP_WIDTH = 720
_MULTI_PROVENANCE_DIFFERENCE_LABEL = "Steps differ across selected ImageTools"
_MULTI_PROVENANCE_DIFFERENCE_ROW = _ProvenanceDisplayRow(
    DerivationEntry(_MULTI_PROVENANCE_DIFFERENCE_LABEL, None, False)
)


@dataclasses.dataclass(frozen=True)
class _ProvenanceStepsClipboardPayload:
    spec: ToolProvenanceSpec | SelectedSteps
    source_manager_id: str | None = None

    @property
    def steps(self) -> tuple[ReplayStep, ...]:
        if isinstance(self.spec, SelectedSteps):
            raise TypeError("A graph selection contains applications.")
        primary = next(
            (
                item
                for item in self.spec.replay_inputs
                if item.name == self.spec.replay_primary_input
            ),
            None,
        )
        nested = None if primary is None else primary.resolved_provenance_spec()
        return (
            () if nested is None else _ProvenanceStepsClipboardPayload(nested).steps
        ) + self.spec.steps

    @property
    def operations(self) -> tuple[ToolProvenanceOperation, ...]:
        if isinstance(self.spec, SelectedSteps):
            return tuple(
                row.producer.operation
                for row in self.spec.lineage()
                if isinstance(row.producer, Application)
            )
        return tuple(step.operation for step in self.steps)


def _step_summary(row: _ProvenanceDisplayRow) -> tuple[str, str]:
    """Keep exact parameters in the tooltip and the editor."""
    op = row.operation
    if isinstance(op, ArithmeticOperation):
        if op.unary and op.symbol == "-":
            return "Negate", "−data"
        return "Arithmetic", op.derivation_label()
    if isinstance(op, ClipOperation):
        return "Clip", " · ".join(
            f"{name} {value:g}"
            for name, value in (("Minimum", op.min), ("Maximum", op.max))
            if value is not None
        )
    if isinstance(op, FillNaOperation):
        return "Fill missing values", f"Fill value {op.value:g}"
    if isinstance(op, DenoiseOperation):
        size = (op.resize, op.resize) if isinstance(op.resize, int) else op.resize
        detail = f"{size[0]} × {size[1]}"
        if op.tta:
            detail += " · Average over 8 directions"
        return "Denoise", detail
    if isinstance(op, GaussianFilterOperation):
        return "Gaussian filter", " · ".join(
            f"\N{GREEK SMALL LETTER SIGMA}(E) = {float(value) * 1000:.4g} meV"
            if dim == "eV"
            else f"\N{GREEK SMALL LETTER SIGMA}({_axis_label(dim)}) = {value:.4g}"
            for dim, value in op.sigma.items()
        )
    if isinstance(op, ImageDerivativeOperation) and op.method == "curvature1d":
        return (
            "1D curvature",
            f"Along {_axis_label(op.kwargs['along'])} · a₀ = {op.kwargs['a0']:g}",
        )
    if isinstance(op, PythonOperation | ScriptCodeOperation) and op.code:
        return "Python", op.code.strip().splitlines()[0]
    if row.recorded_input is not None and row.entry.label != "Missing":
        label = row.entry.label.partition(" from ")[2]
        if not label or label == "Saved":
            return "Saved input", ""
        return ("Steps from " if row.has_children else "Input from ") + label, ""
    if op is not None:
        name, _, settings = row.entry.label.partition("(")
        if settings.endswith(")"):
            return name, settings[:-1]
    return row.entry.label, ""


def _provenance_step_clipboard_payload(
    mime_data: QtCore.QMimeData | None,
) -> _ProvenanceStepsClipboardPayload | None:
    if mime_data is None:
        return None
    payload_text: str | None = None
    if mime_data.hasFormat(_PROVENANCE_STEPS_CLIPBOARD_MIME):
        try:
            payload_text = (
                mime_data.data(_PROVENANCE_STEPS_CLIPBOARD_MIME).data().decode("utf-8")
            )
        except UnicodeDecodeError:
            return None
    elif mime_data.hasText():
        text = mime_data.text().strip()
        if text.startswith("{"):
            payload_text = text
    if payload_text is None:
        return None
    try:
        payload = json.loads(payload_text)
        if not isinstance(payload, dict):
            return None
        if payload.get("type") != _PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE:
            return None
        version = payload.get("version")
        if version not in {1, 2, 3, _PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_VERSION}:
            return None
        if version in {3, _PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_VERSION}:
            source_manager_id = payload.get("source_manager_id")
            if source_manager_id is not None and not isinstance(source_manager_id, str):
                return None
            if (
                version == _PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_VERSION
                and "selection" in payload
            ):
                selection = SelectedSteps.model_validate(payload["selection"])
                selection.lineage()
                return _ProvenanceStepsClipboardPayload(selection, source_manager_id)
            spec = parse_tool_provenance_spec(payload.get("provenance_spec"))
            if spec is None or spec.kind != "script":
                return None
            result = _ProvenanceStepsClipboardPayload(spec, source_manager_id)
            return result if result.steps else None
        if version == 1:
            operations_payload = payload.get("operations")
            if not isinstance(operations_payload, list):
                return None
            raw_steps = [{"operation": operation} for operation in operations_payload]
            primary_input = None
            script_inputs = ()
            source_manager_id = None
        else:
            raw_steps = payload.get("steps")
            raw_inputs = payload.get("script_inputs", [])
            if not isinstance(raw_steps, list) or not isinstance(raw_inputs, list):
                return None
            primary_input = payload.get("primary_input")
            if primary_input is not None and not isinstance(primary_input, str):
                return None
            if primary_input is not None:
                ScriptInput(name=primary_input)
            script_inputs = parse_script_inputs(raw_inputs)
            names = {item.name for item in script_inputs}
            if len(names) != len(script_inputs) or primary_input in names:
                return None
            source_manager_id = payload.get("source_manager_id")
            if source_manager_id is not None and not isinstance(source_manager_id, str):
                return None
        active_name = payload.get("active_name")
        if not isinstance(active_name, str) or not active_name:
            active_name = "derived"
        spec = parse_tool_provenance_spec(
            {
                "kind": "script",
                "start_label": "Apply selected provenance steps",
                "active_name": active_name,
                "primary_input": primary_input,
                "script_inputs": (
                    *((ScriptInput(name=primary_input),) if primary_input else ()),
                    *script_inputs,
                ),
                "steps": raw_steps,
            }
        )
        if spec is None or not spec.steps:
            return None
        if version == 1:
            operations = strip_partial_operation_groups(spec.operations)
            spec = spec.model_copy(
                update={
                    "steps": tuple(
                        ReplayStep(operation=operation) for operation in operations
                    )
                }
            )
        else:
            available_names = names | ({primary_input} if primary_input else set())
            if any(
                name not in available_names
                for step in spec.steps
                for name in step.input_bindings.values()
            ):
                return None
        return _ProvenanceStepsClipboardPayload(spec, source_manager_id)
    except (
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ):
        return None


class _DetailsPanelController:
    def __init__(self, manager: ImageToolManager) -> None:
        self._manager = manager
        self._note_editor_dirty = False
        self._metadata_fields_cache: tuple[_MetadataField, ...] = ()
        self._metadata_derivation_key: tuple[object, ...] | None = None
        self._metadata_multi_node_uids: tuple[str, ...] = ()
        self._info_content_cache: tuple[str, str] | None = None
        self._tool_preview_update_uid: str | None = None
        self._tool_preview_update_timer: QtCore.QTimer | None = None

    def _node_info_html(self, node: _ImageToolWrapper | _ManagedWindowNode) -> str:
        return node.info_text

    def _selected_note_node(self) -> _ImageToolWrapper | _ManagedWindowNode | None:
        targets: list[int | str] = []
        targets.extend(self._manager._selected_imagetool_targets())
        targets.extend(self._manager._selected_tool_uids())
        if len(targets) != 1:
            return None
        return self._manager._node_for_target(targets[0])

    def _current_note_node(self) -> _ImageToolWrapper | _ManagedWindowNode | None:
        uid = self._manager._notes_node_uid
        if uid is None:
            return None
        return self._manager._tool_graph.nodes.get(uid)

    def _selected_or_current_note_node(
        self,
    ) -> _ImageToolWrapper | _ManagedWindowNode | None:
        return self._selected_note_node() or self._current_note_node()

    def _note_kind_text(self, node: _ImageToolWrapper | _ManagedWindowNode) -> str:
        if self._manager._is_figure_uid(node.uid):
            return "Figure Composer"
        if node.is_imagetool:
            return "ImageTool"
        return node.type_badge_text or "Analysis Tool"

    def _set_notes_node(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode | None,
    ) -> None:
        if node is None:
            self._manager._commit_note_editor()
            self._manager._notes_node_uid = None
            self._manager._updating_note_editor = True
            try:
                self._manager.notes_title_label.setText("")
                self._manager.notes_kind_label.clear()
                self._manager.notes_editor.clear()
            finally:
                self._manager._updating_note_editor = False
            self._manager.notes_editor.setEnabled(False)
            self._update_note_actions()
            return

        target_changed = self._manager._notes_node_uid != node.uid
        if target_changed:
            self._manager._commit_note_editor()
        self._manager._notes_node_uid = node.uid
        self._manager.notes_title_label.setText(node.display_text)
        self._manager.notes_kind_label.setText(self._note_kind_text(node))
        if target_changed or not self._note_editor_dirty:
            self._manager._updating_note_editor = True
            try:
                if self._manager.notes_editor.toPlainText() != node.note:
                    self._manager.notes_editor.setPlainText(node.note)
            finally:
                self._manager._updating_note_editor = False
            self._note_editor_dirty = False
        self._manager.notes_editor.setEnabled(True)
        self._update_note_actions()

    def _update_note_actions(self) -> None:
        node = self._selected_or_current_note_node()
        can_edit = node is not None
        has_note = bool(node is not None and node.has_note)
        self._manager.edit_note_action.setEnabled(can_edit)
        self._manager.copy_note_action.setEnabled(has_note)
        self._manager.clear_note_action.setEnabled(has_note)

    def _schedule_note_commit(self) -> None:
        if self._manager._updating_note_editor:
            return
        self._note_editor_dirty = True
        self._manager._note_commit_timer.start()

    def _commit_note_editor(self) -> None:
        self._manager._note_commit_timer.stop()
        if self._manager._updating_note_editor:
            return
        node = self._current_note_node()
        if node is None:
            self._note_editor_dirty = False
            return
        note = self._manager.notes_editor.toPlainText()
        if node.note == note:
            self._note_editor_dirty = False
            self._update_note_actions()
            return
        node.note = note
        self._note_editor_dirty = False
        self._manager._mark_node_state_dirty(node.uid)
        self._update_note_actions()

    def _edit_selected_note(self) -> None:
        node = self._selected_note_node()
        if node is None:
            return
        self._set_notes_node(node)
        self._manager.inspector_tabs.setCurrentWidget(self._manager.notes_page)
        self._manager.notes_editor.setFocus(QtCore.Qt.FocusReason.ShortcutFocusReason)

    def _copy_selected_note(self) -> None:
        self._commit_note_editor()
        node = self._selected_or_current_note_node()
        if node is None or not node.note:
            return
        erlab.interactive.utils.copy_to_clipboard(node.note)

    def _clear_selected_note(self) -> None:
        self._commit_note_editor()
        node = self._selected_or_current_note_node()
        if node is None:
            return
        self._set_notes_node(node)
        self._manager.notes_editor.clear()
        self._commit_note_editor()

    def _set_graph_auto(self, enabled: bool) -> None:
        uid = self._manager._metadata_node_uid
        if uid is not None:
            self._manager._node_for_target(uid)._set_source_auto_update(enabled)

    def _update_result(self) -> None:
        uid = self._manager._metadata_node_uid
        if uid is not None:
            self._manager._lineage_controller._refresh_source_chain_to_uid(uid)

    def _reveal_source(self, uid: str) -> None:
        if uid in {"inputs:recorded", "inputs:update"}:
            selected = self._manager._metadata_node_uid
            if selected is None:
                return
            operations = self._manager._operations
            inputs = (
                operations.graph.recorded_inputs(selected)
                if uid == "inputs:recorded"
                else operations.graph.update_inputs(selected)
            )
            changed = operations.graph.changed_inputs(selected)
            label = self._manager.metadata_provenance_page.sources
            menu = QtWidgets.QMenu(label)
            for slot, binding in inputs:
                text = f"{slot} · {operations.input_label(binding)}"
                if isinstance(binding, Follow) and binding in changed:
                    text += " (changed)"
                action = QtGui.QAction(text.replace("&", "&&"), menu)
                menu.addAction(action)
                if (
                    isinstance(binding, Follow)
                    and binding.entry_id in self._manager._tool_graph.nodes
                ):
                    action.setData(binding.entry_id)
                else:
                    action.setEnabled(False)
            choice = menu.exec(label.mapToGlobal(label.rect().bottomLeft()))
            menu.deleteLater()
            if choice is None or not choice.data():
                return
            uid = choice.data()
        self._manager.reveal_nodes((uid,))

    def _source_links(
        self,
        inputs: tuple[tuple[str, Follow | FileSource | Pin], ...],
        *,
        changed: set[Follow] | None = None,
        recorded: bool = True,
    ) -> str:
        operations = self._manager._operations
        if len(inputs) > 3:
            target = "recorded" if recorded else "update"
            text = f'<a href="inputs:{target}">{len(inputs)} sources</a>'
            if changed:
                names = [
                    slot
                    for slot, source in inputs
                    if isinstance(source, Follow) and source in changed
                ]
                if names:
                    label = (
                        html.escape(names[0]) if len(names) == 1 else str(len(names))
                    )
                    text += f" · {label} changed"
            return text
        links = []
        for slot, binding in inputs:
            text = html.escape(operations.input_label(binding))
            if (
                isinstance(binding, Follow)
                and (node := self._manager._tool_graph.nodes.get(binding.entry_id))
                is not None
            ):
                if node.is_imagetool and node.name:
                    text = (
                        text.removeprefix("ImageTool ") + " · " + html.escape(node.name)
                    )
                text = f'<a href="{html.escape(node.uid)}">{text}</a>'
            if len(inputs) > 1:
                text = f"{html.escape(slot)} · {text}"
                if isinstance(binding, Follow) and changed and binding in changed:
                    text += " (changed)"
            links.append(text)
        if links and recorded:
            links[0] = ("Source  " if len(inputs) == 1 else "Sources  ") + links[0]
        return "<br>".join(links)

    def _show_result(self, node: _ManagedWindowNode) -> None:
        uid = node.uid
        operations = self._manager._operations
        graph = operations.graph
        page = self._manager.metadata_provenance_page
        page.summary.show()
        page.title.set_full_text(node.display_text.replace(": ", " · ", 1))
        sources = tuple(graph.update_inputs(uid))
        state = graph.source_state(uid)
        pending = state != "fresh"
        used = tuple(graph.recorded_inputs(uid))
        text = self._source_links(
            used,
            changed=graph.changed_inputs(uid) if pending and len(used) > 1 else None,
        )
        if sources != used and sources:
            if text:
                text += "<br>"
            text += "On update  " + self._source_links(sources, recorded=False)
        page.sources.setText(text)
        page.sources.setVisible(bool(text))

        status = graph.dependency_status(uid)
        live = [
            source
            for _, source in sources
            if isinstance(source, Follow)
            and source.entry_id in self._manager._tool_graph.nodes
        ]
        label = operations.input_label(live[0]) if len(live) == 1 else ""
        if state == "unavailable":
            message = "Update unavailable"
        elif status == "changed" and label:
            message = f"{label} changed"
        elif pending:
            message = "Update available"
        elif status == "missing":
            message = "Input closed"
        else:
            message = "Up to date" if sources else ""
        page.set_status(message, pending or status == "missing")
        page.update_button.setVisible(pending and state != "unavailable")
        page.auto_check.setVisible(bool(live))
        page.auto_check.setText(
            f"Update when {label} changes" if label else "Update when inputs change"
        )
        with QtCore.QSignalBlocker(page.auto_check):
            page.auto_check.setChecked(graph.auto_enabled(uid))

    def _clear_metadata(self) -> None:
        self._manager.metadata_provenance_page.clear_summary()
        self._manager._metadata_copy_full_action.setVisible(False)
        self._manager._metadata_node_uid = None
        self._metadata_fields_cache = ()
        self._metadata_derivation_key = None
        self._metadata_multi_node_uids = ()
        self._set_notes_node(None)
        with QtCore.QSignalBlocker(self._manager.metadata_derivation_list):
            self._manager.metadata_derivation_list._clear_contents_safely()
        self._manager._set_metadata_fields([])
        self._manager._update_metadata_pane()

    def _set_metadata_node(self, node: _ImageToolWrapper | _ManagedWindowNode) -> None:
        self._show_result(node)
        same_node = self._manager._metadata_node_uid == node.uid
        self._metadata_multi_node_uids = ()
        self._set_notes_node(node)
        operations = self._manager._operations
        self._manager._metadata_copy_full_action.setVisible(
            node.tool_window is not None
            or operations.graph.has_recorded_derivation(node.uid)
            or operations.history_spec(node) is not None
        )
        self._manager._metadata_node_uid = node.uid
        fields = tuple(node.metadata_fields)
        fields_changed = not same_node or fields != self._metadata_fields_cache
        if fields_changed:
            self._metadata_fields_cache = fields
            self._manager._set_metadata_fields(list(fields))

        derivation_key = (
            node.uid,
            node.derivation_display_rows_cache_key,
            self._script_input_labels_cache_key(node),
        )
        derivation_changed = derivation_key != self._metadata_derivation_key
        if derivation_changed:
            selected_rows: frozenset[_ProvenanceDisplayRow] = frozenset()
            expanded_rows: frozenset[_ProvenanceDisplayRow] = frozenset()
            if same_node:
                selected_rows, expanded_rows = self._metadata_derivation_view_state()
            self._metadata_derivation_key = derivation_key
            self._manager.metadata_derivation_list.set_item_children_populator(
                self._populate_metadata_derivation_item_children
            )

            with QtCore.QSignalBlocker(self._manager.metadata_derivation_list):
                self._manager.metadata_derivation_list._clear_contents_safely()
                number = 0
                for row in self._current_derivation_display_rows(node):
                    item = self._metadata_derivation_item(row)
                    if row.operation is not None:
                        number += 1
                        item.setData(0, _METADATA_DERIVATION_NUMBER_ROLE, number)
                    self._manager.metadata_derivation_list.addTopLevelItem(item)
                    self._restore_metadata_derivation_item_state(
                        item,
                        row,
                        selected_rows=selected_rows,
                        expanded_rows=expanded_rows,
                    )
            for index in range(
                self._manager.metadata_derivation_list.topLevelItemCount()
            ):
                item = self._manager.metadata_derivation_list.topLevelItem(index)
                if item is not None and item.isExpanded():
                    self._populate_metadata_derivation_item_children(item)
        if fields_changed or derivation_changed:
            self._manager._update_metadata_pane()

    def _provenance_row_comparison_key(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
    ) -> tuple[object, ...]:
        ref = row.replay_ref
        if ref is not None and ref.kind == "operation":
            spec = self._manager._provenance_edit_controller._display_spec_for_row(
                node,
                row,
                passive=True,
            )
            operation = None if spec is None else spec._operation_for_ref(ref)
            if spec is not None and operation is not None:
                edit_controller = self._manager._provenance_edit_controller
                block_key = edit_controller._operation_block_comparison_key(
                    spec,
                    ref,
                )
                return (
                    row.scope,
                    row.script_input_path,
                    ref.kind,
                    block_key
                    if block_key is not None
                    else edit_controller._operation_comparison_key(operation),
                )
        return (
            row.scope,
            row.script_input_path,
            row.edit_ref,
            row.replay_ref,
            row.entry,
        )

    def _multi_provenance_rows(
        self,
        rows_by_node: tuple[
            tuple[
                _ImageToolWrapper | _ManagedWindowNode,
                tuple[_ProvenanceDisplayRow, ...],
            ],
            ...,
        ],
    ) -> list[
        tuple[
            _ProvenanceDisplayRow,
            tuple[tuple[str, _ProvenanceDisplayRow], ...],
        ]
    ]:
        row_lists = tuple(rows for _node, rows in rows_by_node)
        limit = min(len(rows) for rows in row_lists)
        prefix = 0
        while prefix < limit:
            first_key = self._provenance_row_comparison_key(
                rows_by_node[0][0],
                row_lists[0][prefix],
            )
            if not all(
                self._provenance_row_comparison_key(node, rows[prefix]) == first_key
                for node, rows in rows_by_node[1:]
            ):
                break
            prefix += 1

        suffix = 0
        remaining_limit = limit - prefix
        while suffix < remaining_limit:
            first_row = row_lists[0][len(row_lists[0]) - suffix - 1]
            first_key = self._provenance_row_comparison_key(
                rows_by_node[0][0], first_row
            )
            if not all(
                self._provenance_row_comparison_key(
                    node,
                    rows[len(rows) - suffix - 1],
                )
                == first_key
                for node, rows in rows_by_node[1:]
            ):
                break
            suffix += 1

        projected: list[
            tuple[
                _ProvenanceDisplayRow,
                tuple[tuple[str, _ProvenanceDisplayRow], ...],
            ]
        ] = []

        def append_shared(indices: tuple[int, ...]) -> None:
            target_rows = tuple(
                (node.uid, rows[index])
                for (node, rows), index in zip(
                    rows_by_node,
                    indices,
                    strict=True,
                )
            )
            projected.append((target_rows[0][1], target_rows))

        for index in range(prefix):
            append_shared((index,) * len(rows_by_node))
        if any(len(rows) > prefix + suffix for rows in row_lists):
            projected.append((_MULTI_PROVENANCE_DIFFERENCE_ROW, ()))
        for offset in range(suffix, 0, -1):
            append_shared(tuple(len(rows) - offset for rows in row_lists))
        return projected

    def _set_metadata_nodes(
        self,
        nodes: list[_ImageToolWrapper | _ManagedWindowNode],
    ) -> None:
        self._manager.metadata_provenance_page.clear_summary()
        node_uids = tuple(node.uid for node in nodes)
        same_selection = self._metadata_multi_node_uids == node_uids
        self._manager._metadata_copy_full_action.setVisible(False)
        self._manager._metadata_node_uid = None
        self._metadata_multi_node_uids = node_uids
        self._set_notes_node(None)
        fields_changed = bool(self._metadata_fields_cache)
        if fields_changed:
            self._metadata_fields_cache = ()
            self._manager._set_metadata_fields([])

        derivation_key = (
            "multi",
            tuple(
                (
                    node.uid,
                    node.derivation_display_rows_cache_key,
                    self._script_input_labels_cache_key(node),
                )
                for node in nodes
            ),
        )
        derivation_changed = derivation_key != self._metadata_derivation_key
        if derivation_changed:
            selected_rows: frozenset[_ProvenanceDisplayRow] = frozenset()
            expanded_rows: frozenset[_ProvenanceDisplayRow] = frozenset()
            if same_selection:
                selected_rows, expanded_rows = self._metadata_derivation_view_state()
            self._metadata_derivation_key = derivation_key
            self._manager.metadata_derivation_list.set_item_children_populator(
                self._populate_metadata_derivation_item_children
            )
            rows_by_node = tuple(
                (node, tuple(self._current_derivation_display_rows(node)))
                for node in nodes
            )
            with QtCore.QSignalBlocker(self._manager.metadata_derivation_list):
                self._manager.metadata_derivation_list._clear_contents_safely()
                for row, target_rows in self._multi_provenance_rows(rows_by_node):
                    item = self._metadata_derivation_item(
                        row,
                        target_rows=target_rows,
                    )
                    self._manager.metadata_derivation_list.addTopLevelItem(item)
                    self._restore_metadata_derivation_item_state(
                        item,
                        row,
                        selected_rows=selected_rows,
                        expanded_rows=expanded_rows,
                    )
        if fields_changed or derivation_changed:
            self._manager._update_metadata_pane()

    def _set_info_content(self, mode: str, content: str) -> None:
        cache_key = (mode, content)
        if self._info_content_cache == cache_key:
            return
        self._info_content_cache = cache_key
        if mode == "plain":
            self._manager.text_box.setPlainText(content)
        else:
            self._manager.text_box.setHtml(content)

    def _script_input_labels_cache_key(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
    ) -> tuple[tuple[str, str | None, str | None], ...]:
        graph = self._manager._tool_graph
        keys: list[tuple[str, str | None, str | None]] = []
        for uid in self._manager._operations.graph.live_sources(node.uid):
            source = graph.nodes.get(uid)
            keys.append(
                (
                    uid,
                    None
                    if source is None
                    else window_source_label(self._manager, source),
                    None if source is None else source.snapshot_token,
                )
            )
        return tuple(keys)

    def _script_input_row_label(
        self,
        script_input: ScriptInput,
    ) -> str:
        label = script_input_source_label(
            self._manager,
            script_input,
            retained_input_resolver=(
                self._manager._lineage_controller._has_recorded_script_input
            ),
        )
        return (
            "Missing" if label == "Missing" else f"Use {script_input.name} from {label}"
        )

    def _current_derivation_display_rows(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> list[_ProvenanceDisplayRow]:
        return self._visible_steps(node.derivation_display_rows)

    def _visible_steps(
        self, rows: tuple[_ProvenanceDisplayRow, ...]
    ) -> list[_ProvenanceDisplayRow]:
        visible = []
        for row in rows:
            if row.is_layout:
                continue
            if (
                row.replay_ref is not None
                and row.replay_ref.kind == "start"
                and row.entry.code is None
                and (len(rows) > 1 or row.scope == "source")
            ):
                continue
            if (item := row.recorded_input) is not None:
                if not self._has_input_steps(item):
                    # The header already links to a current, unprocessed input.
                    # Keep a saved version available after its source changes.
                    editor = self._manager._provenance_edit_controller
                    if editor.current_input_owner(row) is not None:
                        continue
                    row = replace(row, _children_factory=None)
                label = self._script_input_row_label(item)
                if label != row.entry.label:
                    row = replace(row, entry=replace(row.entry, label=label))
            visible.append(row)
        return visible

    def _has_input_steps(self, item: ScriptInput) -> bool:
        store = self._manager._provenance_revisions
        if item.source_spec is not None or (
            item.revision_id is not None and store.has_native_producer(item.revision_id)
        ):
            return True
        program = store.input_producer(item)
        return program is not None and bool(
            program.operations
            or program.file_load_source
            or program.replay_inputs
            or (program.seed_code and not _direct_replay_source_name(program))
        )

    @staticmethod
    def _flatten_derivation_rows(
        rows: Iterable[_ProvenanceDisplayRow],
    ) -> list[_ProvenanceDisplayRow]:
        flattened: list[_ProvenanceDisplayRow] = []
        for row in rows:
            flattened.append(row)
            flattened.extend(
                _DetailsPanelController._flatten_derivation_rows(
                    row.materialized_children()
                )
            )
        return flattened

    def _metadata_derivation_item(
        self,
        row: _ProvenanceDisplayRow,
        *,
        target_rows: tuple[tuple[str, _ProvenanceDisplayRow], ...] = (),
    ) -> QtWidgets.QTreeWidgetItem:
        entry = row.entry
        title, settings = _step_summary(row)
        item = QtWidgets.QTreeWidgetItem([title])
        item.setData(0, _METADATA_DERIVATION_INPUT_ROLE, row.recorded_input is not None)
        item.setData(0, _METADATA_DERIVATION_SETTINGS_ROLE, settings)
        item.setData(0, QtCore.Qt.ItemDataRole.AccessibleDescriptionRole, settings)
        if target_rows:
            can_activate, activation_reason = (
                self._manager._provenance_edit_controller.can_edit_rows(target_rows)
            )
        else:
            can_activate, activation_reason = (
                self._manager._provenance_edit_controller.can_edit_row(row)
            )
        tooltip_lines = [
            self._manager.metadata_derivation_list.fontMetrics().elidedText(
                entry.label,
                QtCore.Qt.TextElideMode.ElideMiddle,
                _MAXIMUM_DERIVATION_TOOLTIP_WIDTH,
            )
        ]
        if can_activate:
            code = self._manager._provenance_edit_controller.uses_code_editor(row)
            item.setData(
                1,
                QtCore.Qt.ItemDataRole.AccessibleTextRole,
                "Edit code…" if code else "Edit…",
            )
        elif row.recorded_input is not None:
            if row.has_children:
                tooltip_lines.append(
                    "Expand to see the steps that produced this input."
                )
            if not target_rows:
                editor = self._manager._provenance_edit_controller
                if editor.current_input_owner(row) is not None:
                    action = "Show source"
                elif editor.can_open_input_row(row)[0]:
                    action = "Open copy"
                else:
                    action = ""
                if action:
                    item.setData(1, QtCore.Qt.ItemDataRole.AccessibleTextRole, action)
                    can_activate = True
        elif activation_reason and row.edit_ref is not None:
            tooltip_lines.extend(("", activation_reason))
        item.setToolTip(0, "\n".join(tooltip_lines))
        item.setData(0, _METADATA_DERIVATION_ROW_ROLE, row)
        item.setData(0, _METADATA_DERIVATION_ACTIVATABLE_ROLE, can_activate)
        item.setData(0, _METADATA_DERIVATION_TARGET_ROWS_ROLE, target_rows)
        if row is _MULTI_PROVENANCE_DIFFERENCE_ROW:
            item.setDisabled(True)
        if row.has_children or any(
            target_row.has_children for _uid, target_row in target_rows
        ):
            item.setChildIndicatorPolicy(
                QtWidgets.QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator
            )
        return item

    def _metadata_derivation_view_state(
        self,
    ) -> tuple[
        frozenset[_ProvenanceDisplayRow],
        frozenset[_ProvenanceDisplayRow],
    ]:
        selected: set[_ProvenanceDisplayRow] = set()
        expanded: set[_ProvenanceDisplayRow] = set()

        def collect(item: QtWidgets.QTreeWidgetItem) -> None:
            row = typing.cast(
                "_ProvenanceDisplayRow", item.data(0, _METADATA_DERIVATION_ROW_ROLE)
            )
            if item.isSelected():
                selected.add(row)
            if item.isExpanded():
                expanded.add(row)
            for index in range(item.childCount()):
                collect(typing.cast("QtWidgets.QTreeWidgetItem", item.child(index)))

        tree = self._manager.metadata_derivation_list
        for index in range(tree.topLevelItemCount()):
            collect(typing.cast("QtWidgets.QTreeWidgetItem", tree.topLevelItem(index)))
        return frozenset(selected), frozenset(expanded)

    def _restore_metadata_derivation_item_state(
        self,
        item: QtWidgets.QTreeWidgetItem,
        row: _ProvenanceDisplayRow,
        *,
        selected_rows: frozenset[_ProvenanceDisplayRow],
        expanded_rows: frozenset[_ProvenanceDisplayRow],
    ) -> None:
        if row in selected_rows:
            item.setSelected(True)
        if row in expanded_rows:
            self._populate_metadata_derivation_item_children(
                item,
                selected_rows=selected_rows,
                expanded_rows=expanded_rows,
            )
            item.setExpanded(True)

    def _populate_metadata_derivation_item_children(
        self,
        item: QtWidgets.QTreeWidgetItem,
        *,
        selected_rows: frozenset[_ProvenanceDisplayRow] = frozenset(),
        expanded_rows: frozenset[_ProvenanceDisplayRow] = frozenset(),
    ) -> None:
        if item.childCount() != 0:
            return
        row = typing.cast(
            "_ProvenanceDisplayRow", item.data(0, _METADATA_DERIVATION_ROW_ROLE)
        )
        target_rows = typing.cast(
            "tuple[tuple[str, _ProvenanceDisplayRow], ...]",
            item.data(0, _METADATA_DERIVATION_TARGET_ROWS_ROLE),
        )
        if len(target_rows) >= 2:
            rows_by_node: list[
                tuple[
                    _ImageToolWrapper | _ManagedWindowNode,
                    tuple[_ProvenanceDisplayRow, ...],
                ]
            ] = []
            for uid, target_row in target_rows:
                node = self._manager._tool_graph.nodes.get(uid)
                if node is None:
                    return
                current_rows = tuple(
                    self._visible_steps(target_row.materialized_children())
                )
                rows_by_node.append((node, current_rows))
            for current_row, current_targets in self._multi_provenance_rows(
                tuple(rows_by_node)
            ):
                child_item = self._metadata_derivation_item(
                    current_row,
                    target_rows=current_targets,
                )
                item.addChild(child_item)
                self._restore_metadata_derivation_item_state(
                    child_item,
                    current_row,
                    selected_rows=selected_rows,
                    expanded_rows=expanded_rows,
                )
            return
        for current_row in self._visible_steps(row.materialized_children()):
            child_item = self._metadata_derivation_item(current_row)
            item.addChild(child_item)
            self._restore_metadata_derivation_item_state(
                child_item,
                current_row,
                selected_rows=selected_rows,
                expanded_rows=expanded_rows,
            )

    def _set_metadata_fields(self, fields: list[_MetadataField]) -> None:
        layout = self._manager.metadata_details_layout
        for row in range(layout.rowCount()):
            layout.setRowMinimumHeight(row, 0)
            layout.setRowStretch(row, 0)
        while layout.count():
            item = layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._manager._metadata_detail_labels.clear()

        for row, field in enumerate(fields):
            row_vertical_alignment = (
                QtCore.Qt.AlignmentFlag.AlignTop
                if field.wrap
                else QtCore.Qt.AlignmentFlag.AlignVCenter
            )
            key_label = QtWidgets.QLabel(
                field.label, self._manager.metadata_details_widget
            )
            key_label.setForegroundRole(QtGui.QPalette.ColorRole.Text)
            key_label.setEnabled(False)
            key_label.setAlignment(
                QtCore.Qt.AlignmentFlag.AlignLeft | row_vertical_alignment
            )
            value_label: QtWidgets.QLabel
            value_widget: QtWidgets.QWidget
            details_button: QtWidgets.QToolButton | None = None
            if field.details is not None:
                value_label = _ElidedValueLabel(
                    field.value,
                    self._manager.metadata_details_widget,
                    elide_mode=QtCore.Qt.TextElideMode.ElideMiddle,
                )
                node_uid = self._manager._metadata_node_uid
                details_button = _CenteredIconToolButton(
                    self._manager.metadata_details_widget
                )
                details_button.setObjectName("manager_metadata_file_details_button")
                details_button.setAutoRaise(True)
                details_button.setToolTip("Show data source details")
                details_button.setAccessibleName("Show data source details")
                icon = QtGui.QIcon.fromTheme("dialog-information")
                if icon.isNull():
                    style = details_button.style() or QtWidgets.QApplication.style()
                    if style is not None:
                        icon = style.standardIcon(
                            QtWidgets.QStyle.StandardPixmap.SP_MessageBoxInformation
                        )
                details_button.setIcon(icon)
                details_button.clicked.connect(
                    lambda _checked=False, d=field.details, uid=node_uid: (
                        self._manager._show_load_source_details(d, node_uid=uid)
                    )
                )
            elif field.wrap:
                lines = field.value.splitlines()
                value = field.value
                if len(lines) > _MAXIMUM_WRAPPED_METADATA_LINES:
                    value = "\n".join(
                        (
                            *lines[: _MAXIMUM_WRAPPED_METADATA_LINES - 1],
                            "…",
                        )
                    )
                value_label = QtWidgets.QLabel(
                    value, self._manager.metadata_details_widget
                )
                value_label.setTextInteractionFlags(
                    QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
                )
                value_label.setWordWrap(True)
                value_label.setToolTip(field.value)
                value_label.setAccessibleName(field.value)
                value_label.setMinimumWidth(0)
                size_policy = QtWidgets.QSizePolicy(
                    QtWidgets.QSizePolicy.Policy.Expanding,
                    QtWidgets.QSizePolicy.Policy.Preferred,
                )
                size_policy.setHeightForWidth(True)
                value_label.setSizePolicy(size_policy)
            else:
                value_label = _ElidedValueLabel(
                    field.value,
                    self._manager.metadata_details_widget,
                    elide_mode=QtCore.Qt.TextElideMode.ElideRight,
                )
            if not field.wrap:
                value_label.setSizePolicy(
                    QtWidgets.QSizePolicy.Policy.Ignored,
                    QtWidgets.QSizePolicy.Policy.Preferred,
                )
            if field.monospace:
                value_label.setFont(self._manager._metadata_monospace_font)
            value_label.setAlignment(
                QtCore.Qt.AlignmentFlag.AlignLeft | row_vertical_alignment
            )
            if details_button is not None:
                style = details_button.style() or QtWidgets.QApplication.style()
                small_icon_size = (
                    style.pixelMetric(
                        QtWidgets.QStyle.PixelMetric.PM_SmallIconSize,
                        None,
                        details_button,
                    )
                    if style is not None
                    else value_label.fontMetrics().height()
                )
                row_height = max(
                    key_label.sizeHint().height(),
                    value_label.sizeHint().height(),
                    small_icon_size,
                )
                details_button.setIconSize(
                    QtCore.QSize(small_icon_size, small_icon_size)
                )
                details_button.setFixedSize(QtCore.QSize(row_height, row_height))
                spacing = layout.horizontalSpacing()
                if spacing < 0:
                    spacing = (
                        style.pixelMetric(
                            QtWidgets.QStyle.PixelMetric.PM_LayoutHorizontalSpacing,
                            None,
                            details_button,
                        )
                        if style is not None
                        else 0
                    )
                value_widget = QtWidgets.QWidget(self._manager.metadata_details_widget)
                value_widget.setMinimumWidth(0)
                value_layout = QtWidgets.QHBoxLayout(value_widget)
                value_layout.setContentsMargins(0, 0, 0, 0)
                value_layout.setSpacing(max(0, spacing))
                value_layout.addWidget(value_label, 1)
                value_layout.addWidget(
                    details_button,
                    0,
                    alignment=QtCore.Qt.AlignmentFlag.AlignVCenter,
                )
                if spacing > 0:
                    value_layout.addSpacing(spacing)
            else:
                value_widget = value_label
            layout.addWidget(key_label, row, 0)
            layout.addWidget(value_widget, row, 1)
            self._manager._metadata_detail_labels[field.label] = value_label

    def _show_load_source_details(
        self,
        details: _LoadSourceDetails,
        *,
        node_uid: str | None = None,
    ) -> None:
        if node_uid is None:
            node_uid = self._manager._metadata_node_uid
        node = (
            None if node_uid is None else self._manager._tool_graph.nodes.get(node_uid)
        )
        can_edit_file_load = False
        edit_file_load_tooltip = (
            "This source was not recorded as an editable file-load step."
        )
        if node is not None:
            can_edit_file_load, edit_file_load_tooltip = (
                self._manager._provenance_edit_controller.can_edit_file_load_source(
                    node,
                    details.path,
                )
            )
        dialog = _LoadSourceDetailsDialog(
            details,
            self._manager,
            show_in_data_explorer=self._show_load_source_in_data_explorer,
            can_edit_file_load=can_edit_file_load,
            edit_file_load_tooltip=edit_file_load_tooltip,
        )
        dialog.exec()
        if not dialog.edit_file_load_requested or node_uid is None:
            return
        node = self._manager._tool_graph.nodes.get(node_uid)
        if node is None:
            return
        self._manager._provenance_edit_controller.edit_file_load_source(
            node,
            details.path,
        )

    def _show_load_source_in_data_explorer(self, path: pathlib.Path) -> None:
        explorer = typing.cast(
            "_TabbedExplorer", self._manager._show_standalone_app("explorer")
        )
        explorer.show_path(path)

    def _load_source_for_replay(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> tuple[str, str] | None:
        current = node
        while True:
            source_name = current.default_load_source_name()
            if source_name is not None:
                load_code = current.load_source_code(assign=source_name)
                if load_code is not None:
                    return source_name, load_code
            if current.image_source_uid is None:
                return None
            if current.provenance_spec is None:
                return None
            current = current.image_source()

    def _prompt_replay_input_name(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> str | None:
        data = node._metadata_data()
        candidate = None if data is None else data.name
        if not erlab.utils.misc._is_valid_identifier(candidate) or candidate in {
            "data",
            "derived",
            "result",
        }:
            candidate = "source_data"

        dialog = QtWidgets.QInputDialog(self._manager)
        dialog.setWindowTitle("Copy Full Code")
        dialog.setLabelText("Source variable name:")
        dialog.setTextValue(typing.cast("str", candidate))
        dialog.setInputMode(QtWidgets.QInputDialog.InputMode.TextInput)
        line_edit = dialog.findChild(QtWidgets.QLineEdit)
        if line_edit is not None:
            line_edit.setValidator(erlab.interactive.utils.IdentifierValidator())
            line_edit.selectAll()

        if dialog.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return None
        source_name = dialog.textValue().strip()
        if not erlab.utils.misc._is_valid_identifier(source_name):
            return None
        return source_name

    def _update_metadata_pane(self) -> None:
        has_details = bool(self._manager._metadata_detail_labels)
        derivation_count = self._manager.metadata_derivation_list.topLevelItemCount()
        has_note_target = self._manager._notes_node_uid is not None
        has_history = (
            derivation_count > 0
            or not self._manager.metadata_provenance_page.summary.isHidden()
        )
        has_metadata = has_details or has_history or has_note_target

        self._manager.metadata_group.setVisible(has_metadata)
        self._manager.metadata_details_widget.setVisible(has_details)
        self._manager.metadata_derivation_list.setVisible(derivation_count > 0)
        details_index = self._manager.inspector_tabs.indexOf(
            self._manager.metadata_details_page
        )
        provenance_index = self._manager.inspector_tabs.indexOf(
            self._manager.metadata_provenance_page
        )
        notes_index = self._manager.inspector_tabs.indexOf(self._manager.notes_page)
        current_widget = self._manager.inspector_tabs.currentWidget()
        self._manager.inspector_tabs.setTabEnabled(
            details_index, has_details or not has_metadata
        )
        self._manager.inspector_tabs.setTabEnabled(provenance_index, has_history)
        self._manager.inspector_tabs.setTabEnabled(notes_index, has_note_target)
        if current_widget is self._manager.metadata_details_page and not has_details:
            if derivation_count > 0:
                self._manager.inspector_tabs.setCurrentWidget(
                    self._manager.metadata_provenance_page
                )
            elif has_note_target:
                self._manager.inspector_tabs.setCurrentWidget(self._manager.notes_page)
        elif (
            current_widget is self._manager.metadata_provenance_page and not has_history
        ):
            if has_details:
                self._manager.inspector_tabs.setCurrentWidget(
                    self._manager.metadata_details_page
                )
            elif has_note_target:
                self._manager.inspector_tabs.setCurrentWidget(self._manager.notes_page)
        elif current_widget is self._manager.notes_page and not has_note_target:
            if has_details:
                self._manager.inspector_tabs.setCurrentWidget(
                    self._manager.metadata_details_page
                )
            elif derivation_count > 0:
                self._manager.inspector_tabs.setCurrentWidget(
                    self._manager.metadata_provenance_page
                )

        self._fit_provenance_page()
        self._manager.metadata_details_widget.updateGeometry()
        self._manager.metadata_derivation_list.updateGeometry()
        self._manager.metadata_details_widget.sync_height_for_width()
        self._manager.metadata_group.updateGeometry()

    def _fit_provenance_page(self) -> None:
        """Keep local steps visible when a workspace restores a small inspector."""
        page = self._manager.metadata_provenance_page
        tabs = self._manager.inspector_tabs
        if tabs.currentWidget() is not page:
            return
        splitter = self._manager.right_splitter
        sizes = splitter.sizes()
        if len(sizes) != 3 or not sizes[2]:
            return
        tree = page.steps
        metrics = tree.fontMetrics()
        height = sum(
            metrics.height()
            * (2 if item.data(0, _METADATA_DERIVATION_SETTINGS_ROLE) else 1)
            + (10 if item.data(0, _METADATA_DERIVATION_INPUT_ROLE) else 23)
            for i in range(min(5, tree.topLevelItemCount()))
            if (item := tree.topLevelItem(i)) is not None
        )
        bar = tabs.tabBar()
        height += (
            bar.sizeHint().height() if bar is not None else 0
        ) + page.summary.sizeHint().height()
        height += page.auto_check.sizeHint().height() + 60
        total = sum(sizes)
        needed = min(height, total * 3 // 5)
        if needed > sizes[2]:
            remaining = total - needed
            first = remaining * sizes[0] // max(1, sizes[0] + sizes[1])
            splitter.setSizes([first, remaining - first, needed])

    def _selected_derivation_items(self) -> list[QtWidgets.QTreeWidgetItem]:
        tree = self._manager.metadata_derivation_list
        items = tree.selectedItems()
        if len(items) < 2:
            return items
        # Qt walks the materialized items in tree order, including selected
        # children of collapsed rows. Unopened branches stay unloaded.
        iterator = QtWidgets.QTreeWidgetItemIterator(
            tree, QtWidgets.QTreeWidgetItemIterator.IteratorFlag.Selected
        )
        ordered = []
        while (item := iterator.value()) is not None:
            ordered.append(item)
            iterator += 1
        return ordered

    def _selected_operation_rows(self):
        root_order: list[QtWidgets.QTreeWidgetItem] = []

        def input_first_order(
            item: QtWidgets.QTreeWidgetItem,
        ) -> tuple[int | float, ...]:
            path: list[int] = []
            current = item
            while (parent := current.parent()) is not None:
                path.append(parent.indexOfChild(current))
                current = parent
            if current not in root_order:
                root_order.append(current)
            root_index = root_order.index(current)
            # Inputs appear below their consumer in the tree, but execute first.
            return (root_index, *reversed(path), float("inf"))

        for item in sorted(
            self._manager._selected_derivation_items(), key=input_first_order
        ):
            row = typing.cast(
                "_ProvenanceDisplayRow", item.data(0, _METADATA_DERIVATION_ROW_ROLE)
            )
            uid = self._manager._metadata_node_uid
            targets = item.data(0, _METADATA_DERIVATION_TARGET_ROWS_ROLE)
            if targets:
                uid, row = targets[0]
            ref = row.replay_ref
            if ref is None or ref.kind != "operation":
                continue  # Source and file headings are not calculations.
            yield uid, row

    def _selected_derivation_scopes(
        self,
        *,
        portable: bool = False,
    ) -> SelectedSteps | list[SelectedProvenanceScope]:
        selected_rows = list(self._selected_operation_rows())
        if selected_rows and all(
            row.block_revision is not None for _, row in selected_rows
        ):
            revisions = self._manager._provenance_revisions
            try:
                return SelectedSteps.capture(
                    self._manager._operations.graph,
                    (
                        (row.block_revision, row.replay_ref.operation_index)
                        for _, row in selected_rows
                    ),
                    output_name=revisions.output_name,
                    input_names=lambda key: {
                        slot: label.name for slot, label in revisions.input_labels(key)
                    },
                    portable=revisions.recorded_history if portable else None,
                )
            except (ValueError, KeyError) as exc:
                raise ReplayGraphError(str(exc)) from exc
        groups = [
            tuple(group)
            for _key, group in itertools.groupby(
                self._selected_derivation_steps(),
                key=lambda entry: (
                    entry[0],
                    entry[2].scope,
                    entry[2].script_input_path,
                    entry[2].block_revision,
                ),
            )
        ]
        selected: list[SelectedProvenanceScope] = []
        for group_index, rows in enumerate(groups):
            spec = rows[0][1]
            if any(entry[1] != spec for entry in rows[1:]):
                raise ReplayGraphError(
                    "Selected rows refer to different provenance scopes"
                )
            prefix = spec._prefix_before_ref(
                typing.cast("_ProvenanceStepRef", rows[0][2].replay_ref)
            )
            source_name = (
                _direct_replay_source_name(prefix) if not prefix.operations else None
            )
            input_name = source_name or prefix.active_name or "data"
            output_name = (
                spec._prefix_through_ref(
                    typing.cast("_ProvenanceStepRef", rows[-1][2].replay_ref)
                ).active_name
                or "derived"
            )
            operations = strip_partial_operation_groups(
                tuple(step.operation for _uid, _spec, _row, step in rows)
            )
            selected_spec = selected_steps_spec(
                tuple(
                    entry[3].model_copy(update={"operation": operation})
                    for entry, operation in zip(rows, operations, strict=True)
                ),
                input_name=input_name,
                output_name=output_name,
                input_alias=prefix.active_name if source_name is not None else None,
                script_inputs=spec.replay_inputs,
            )

            uid, _original, row, _step = rows[0]
            input_scopes: dict[str, int] = {}
            for index in range(group_index - 1, -1, -1):
                previous_uid, _previous_spec, previous_row, _previous_step = groups[
                    index
                ][0]
                if previous_uid != uid or previous_row.scope != row.scope:
                    continue
                path = previous_row.script_input_path
                if path[: len(row.script_input_path)] != row.script_input_path:
                    continue
                relative_path = path[len(row.script_input_path) :]
                input_name = selected_spec.replay_primary_input
                current: ToolProvenanceSpec | None = spec
                primary_chain = True
                for depth, input_index in enumerate(relative_path):
                    if current is None or input_index >= len(current.replay_inputs):
                        primary_chain = False
                        break
                    item = current.replay_inputs[input_index]
                    if depth == 0:
                        input_name = item.name
                    else:
                        primary_input = (
                            current.replay_primary_input
                            or _direct_replay_source_name(current)
                        )
                        if item.name != primary_input:
                            primary_chain = False
                            break
                    if depth + 1 < len(relative_path):
                        current = self._manager._provenance_revisions.input_history(
                            item
                        )
                if (
                    primary_chain
                    and input_name is not None
                    and input_name not in input_scopes
                    and any(
                        item.name == input_name for item in selected_spec.replay_inputs
                    )
                ):
                    input_scopes[input_name] = index
                    if len(input_scopes) == len(selected_spec.replay_inputs):
                        break
            # Paste replaces the primary input. Code still needs its recorded
            # identity when several selected branches call their input "data".
            primary_revision = next(
                (
                    item.resolved_revision_id or item.revision_id
                    for item in prefix.replay_inputs
                    if item.name == selected_spec.replay_primary_input
                ),
                None,
            )
            selected.append(
                SelectedProvenanceScope(selected_spec, input_scopes, primary_revision)
            )
        return selected

    def _selected_derivation_code(self) -> str | None:
        try:
            scopes = self._selected_derivation_scopes()
            if not scopes:
                return None
            if isinstance(scopes, SelectedSteps):
                return scopes.code()
            return (
                selected_provenance_code(
                    scopes,
                    input_store=self._manager._provenance_revisions,
                )
                or None
            )
        except ReplayGraphError:
            return None

    def _selected_derivation_steps(
        self,
    ) -> list[tuple[str, ToolProvenanceSpec, _ProvenanceDisplayRow, ReplayStep]]:
        selected: list[
            tuple[str, ToolProvenanceSpec, _ProvenanceDisplayRow, ReplayStep]
        ] = []
        selected_refs: dict[
            tuple[
                str, str, tuple[int, ...], _ProvenanceStepRef, str | None, str | None
            ],
            ToolProvenanceSpec,
        ] = {}
        for uid, row in self._selected_operation_rows():
            ref = typing.cast("_ProvenanceStepRef", row.replay_ref)
            if (
                uid is None
                or (node := self._manager._tool_graph.nodes.get(uid)) is None
            ):
                raise ReplayGraphError("The source window is no longer available.")
            spec = self._manager._provenance_edit_controller._display_spec_for_row(
                node, row
            )
            if spec is None or (operation := spec._operation_for_ref(ref)) is None:
                raise ReplayGraphError(
                    "The selected step has changed. Select it again."
                )
            entry = operation.derivation_entry()
            if not entry.copyable or not entry.code:
                raise ReplayGraphError(
                    f"Cannot copy the selected step {entry.label!r}."
                )
            identity = (
                uid,
                row.scope,
                row.script_input_path,
                ref,
                row.revision_id,
                row.block_revision,
            )
            if identity in selected_refs:
                if selected_refs[identity] != spec:
                    raise ReplayGraphError(
                        "Selected rows refer to different provenance scopes"
                    )
                continue
            selected_refs[identity] = spec
            if selected and selected[-1][0] == uid and row.block_revision is not None:
                # Keep a hidden layout only when it connects two selected steps.
                previous = selected[-1][2]
                first = previous.block_revision or previous.revision_id
                if first is not None and first != row.block_revision:
                    operations = self._manager._operations
                    layouts = operations.graph.layouts_between(
                        first, row.block_revision
                    )
                    for depth, key in enumerate(layouts):
                        layout = operations.revisions.recorded_spec(key)
                        if layout is None:
                            raise ReplayGraphError(
                                "The recorded layout is unavailable."
                            )
                        link = replace(
                            row,
                            block_revision=key,
                            revision_id=key,
                            script_input_path=(
                                *row.script_input_path,
                                *((0,) * (len(layouts) - depth)),
                            ),
                            replay_ref=replace(ref, operation_index=0),
                        )
                        selected.append((uid, layout, link, layout.steps[0]))
            if row.is_display_filter:
                # Replay both axis changes with the filter.
                for index, step in enumerate(spec.steps):
                    replay = replace(
                        row, replay_ref=replace(ref, operation_index=index)
                    )
                    selected.append((uid, spec, replay, step))
                continue
            step = (
                spec.steps[typing.cast("int", ref.operation_index)]
                if spec.kind in {"script", "file"}
                else ReplayStep(operation=operation)
            )
            selected.append((uid, spec, row, step))
        return selected

    def _selected_derivation_step_payload(
        self,
        scopes: SelectedSteps | list[SelectedProvenanceScope] | None = None,
    ) -> _ProvenanceStepsClipboardPayload | None:
        if scopes is None:
            try:
                scopes = self._selected_derivation_scopes()
            except ReplayGraphError:
                return None
        if isinstance(scopes, SelectedSteps):
            return _ProvenanceStepsClipboardPayload(
                scopes, self._manager._manager_record.internal_id
            )
        if not scopes or any(
            scope.input_scopes != {scope.spec.replay_primary_input: index - 1}
            for index, scope in enumerate(scopes)
            if index
        ):
            return None
        spec = scopes[0].spec
        for scope in scopes[1:]:
            local = scope.spec
            spec = local.with_replay_inputs(
                tuple(
                    item.model_copy(
                        update={
                            "node_uid": None,
                            "node_snapshot_token": None,
                            "revision_id": None,
                            "resolved_revision_id": None,
                            "source_spec": None,
                            "provenance_spec": spec.model_dump(mode="json"),
                        }
                    )
                    if item.name == local.replay_primary_input
                    else item
                    for item in local.replay_inputs
                )
            )
        payload = _ProvenanceStepsClipboardPayload(
            spec, self._manager._manager_record.internal_id
        )
        if any(
            not step.operation.live_applicable
            and not isinstance(step.operation, ScriptCodeOperation)
            and not step.input_bindings
            for step in payload.steps
        ):
            return None
        return payload

    def _selected_derivation_row(
        self,
    ) -> _ProvenanceDisplayRow | None:
        items = self._manager._selected_derivation_items()
        if len(items) != 1:
            return None
        return typing.cast(
            "_ProvenanceDisplayRow", items[0].data(0, _METADATA_DERIVATION_ROW_ROLE)
        )

    def _selected_derivation_target_rows(
        self,
    ) -> tuple[tuple[str, _ProvenanceDisplayRow], ...]:
        items = self._manager._selected_derivation_items()
        if len(items) != 1:
            return ()
        target_rows = typing.cast(
            "tuple[tuple[str, _ProvenanceDisplayRow], ...]",
            items[0].data(0, _METADATA_DERIVATION_TARGET_ROWS_ROLE),
        )
        if target_rows:
            return target_rows
        row = typing.cast(
            "_ProvenanceDisplayRow", items[0].data(0, _METADATA_DERIVATION_ROW_ROLE)
        )
        uid = self._manager._metadata_node_uid
        return () if uid is None else ((uid, row),)

    def _build_metadata_derivation_menu(
        self, *, include_row_actions: bool = True
    ) -> QtWidgets.QMenu | None:
        if self._manager.metadata_derivation_list.topLevelItemCount() == 0:
            return None

        menu = QtWidgets.QMenu(self._manager.metadata_derivation_list)
        target_rows = (
            self._manager._selected_derivation_target_rows()
            if include_row_actions
            else ()
        )
        open_input_action = None
        if len(target_rows) == 1:
            row = target_rows[0][1]
            ref = row.replay_ref
            if ref is not None and ref.kind == "script_input":
                enabled, reason = (
                    self._manager._provenance_edit_controller.can_open_input_row(row)
                )
                open_input_action = QtGui.QAction("Open Input", menu)
                open_input_action.setData("open_input")
                open_input_action.setEnabled(enabled)
                open_input_action.setToolTip(reason)
                open_input_action.triggered.connect(
                    lambda _checked=False, selected_row=row: (
                        self._manager._provenance_edit_controller.open_input_row(
                            selected_row
                        )
                    )
                )
                menu.addAction(open_input_action)
                if enabled:
                    menu.setDefaultAction(open_input_action)
                menu.addSeparator()
        edit_enabled, edit_reason = (
            self._manager._provenance_edit_controller.can_edit_rows(target_rows)
        )
        revert_enabled, revert_reason = (
            self._manager._provenance_edit_controller.can_revert_rows(target_rows)
        )
        delete_enabled, delete_reason = (
            self._manager._provenance_edit_controller.can_delete_rows(target_rows)
        )
        reorder_enabled, reorder_reason = (
            self._manager._provenance_edit_controller.can_reorder_steps()
        )
        self._manager._metadata_edit_step_action.setEnabled(edit_enabled)
        self._manager._metadata_edit_step_action.setToolTip(edit_reason)
        self._manager._metadata_reorder_steps_action.setEnabled(reorder_enabled)
        self._manager._metadata_reorder_steps_action.setToolTip(reorder_reason)
        self._manager._metadata_revert_step_action.setEnabled(revert_enabled)
        self._manager._metadata_revert_step_action.setToolTip(revert_reason)
        self._manager._metadata_delete_step_action.setEnabled(delete_enabled)
        self._manager._metadata_delete_step_action.setToolTip(delete_reason)
        menu.addAction(self._manager._metadata_edit_step_action)
        if edit_enabled and (
            open_input_action is None or not open_input_action.isEnabled()
        ):
            menu.setDefaultAction(self._manager._metadata_edit_step_action)
        menu.addAction(self._manager._metadata_reorder_steps_action)
        menu.addAction(self._manager._metadata_revert_step_action)
        menu.addSeparator()

        selected_code = (
            self._manager._selected_derivation_code() if include_row_actions else None
        )
        self._manager._metadata_copy_selected_action.setEnabled(bool(selected_code))
        menu.addAction(self._manager._metadata_copy_selected_action)
        clipboard = QtWidgets.QApplication.clipboard()
        paste_payload = _provenance_step_clipboard_payload(
            None if clipboard is None else clipboard.mimeData()
        )
        paste_enabled, paste_reason = (
            self._manager._provenance_edit_controller.can_paste_steps(
                None if paste_payload is None else paste_payload.spec
            )
        )
        self._manager._metadata_paste_steps_action.setEnabled(paste_enabled)
        self._manager._metadata_paste_steps_action.setToolTip(paste_reason)
        menu.addAction(self._manager._metadata_paste_steps_action)
        if self._manager._metadata_copy_full_action.isVisible():
            menu.addAction(self._manager._metadata_copy_full_action)
        menu.addSeparator()
        menu.addAction(self._manager._metadata_delete_step_action)
        return menu

    def _show_metadata_derivation_menu(self, pos: QtCore.QPoint) -> None:
        item = self._manager.metadata_derivation_list.itemAt(pos)
        menu = self._manager._build_metadata_derivation_menu(
            include_row_actions=item is not None
        )
        if menu is None:
            return
        viewport = self._manager.metadata_derivation_list.viewport()
        if viewport is None:
            return
        menu.exec(viewport.mapToGlobal(pos))

    def _copy_selected_derivation_code(self) -> None:
        revisions = self._manager._provenance_revisions
        try:
            scopes = self._selected_derivation_scopes(portable=True)
            if not scopes:
                return
            code = (
                scopes.code()
                if isinstance(scopes, SelectedSteps)
                else selected_provenance_code(scopes, input_store=revisions)
            )
            payload = self._selected_derivation_step_payload(scopes)
        except ReplayGraphError as exc:
            self._manager._provenance_edit_controller._show_unavailable(str(exc))
            return
        if not code:
            self._manager._provenance_edit_controller._show_unavailable(
                "Cannot copy all the selected calculations."
            )
            return
        if payload is None:
            erlab.interactive.utils.copy_to_clipboard(code)
            return
        if isinstance(payload.spec, SelectedSteps):
            contents = {"selection": payload.spec.model_dump(mode="json")}
        else:
            contents = {
                "provenance_spec": revisions.portable_spec(payload.spec).model_dump(
                    mode="json"
                )
            }
        payload_text = json.dumps(
            {
                "type": _PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_TYPE,
                "version": _PROVENANCE_STEPS_CLIPBOARD_PAYLOAD_VERSION,
                **contents,
                "source_manager_id": payload.source_manager_id,
            },
            separators=(",", ":"),
        )
        mime_data = QtCore.QMimeData()
        mime_data.setData(
            _PROVENANCE_STEPS_CLIPBOARD_MIME, payload_text.encode("utf-8")
        )
        mime_data.setText(code)
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is None:
            return
        clipboard.setMimeData(mime_data)

    def _paste_provenance_steps_from_clipboard(self) -> None:
        clipboard = QtWidgets.QApplication.clipboard()
        payload = _provenance_step_clipboard_payload(
            None if clipboard is None else clipboard.mimeData()
        )
        if payload is None:
            self._manager._provenance_edit_controller._show_unavailable(
                "The clipboard does not contain copied ImageTool provenance steps."
            )
            return
        self._manager._provenance_edit_controller.paste_steps(
            payload.spec,
            source_manager_id=payload.source_manager_id,
        )

    def _unavailable_replay_code_details(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> str:
        unavailable_labels: list[str] = []
        replayable_input_labels = self._replayable_script_input_labels(
            node.displayed_provenance_spec
        )
        rows = self._flatten_derivation_rows(
            self._current_derivation_display_rows(node)
        )
        for row in rows:
            entry = row.entry
            if entry.code is not None or (
                row.replay_ref and row.replay_ref.kind == "start"
            ):
                continue
            label = " ".join(entry.label.split())
            if label in replayable_input_labels:
                continue
            if label and label not in unavailable_labels:
                unavailable_labels.append(label)

        if unavailable_labels:
            return "\n".join(
                (
                    "The following recorded inputs or steps are not available as "
                    "replayable code:",
                    *(f"- {label}" for label in unavailable_labels),
                )
            )
        return "The replay graph could not be emitted as Python code."

    def _replayable_script_input_labels(
        self,
        spec: ToolProvenanceSpec | None,
    ) -> set[str]:
        if spec is None or spec.kind != "script":
            return set()
        replayable_labels: set[str] = set()
        for script_input in spec.replay_inputs:
            try:
                script_inputs_code(
                    (script_input,),
                    display=True,
                    input_store=self._manager._provenance_revisions,
                )
            except ReplayGraphError:
                continue
            replayable_labels.add(
                " ".join(
                    self._script_input_row_label(
                        script_input,
                    ).split()
                )
            )
        return replayable_labels

    def _unavailable_replay_code_traceback(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> str | None:
        spec = node.displayed_provenance_spec
        if spec is None or spec.kind != "script" or not spec.operations:
            return None
        try:
            graph = compile_replay_graph(spec, display=True)
            emit_replay_code(
                graph,
                output_name=typing.cast("str", spec.active_name),
            )
        except ReplayGraphError as exc:
            return "".join(traceback.TracebackException.from_exception(exc).format())
        return None

    def _unavailable_replay_code_dialog_details(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> str:
        details = "<br>".join(
            html.escape(line)
            for line in self._unavailable_replay_code_details(node).splitlines()
        )
        exc_text = self._unavailable_replay_code_traceback(node)
        if exc_text is None:
            return details
        traceback_html = erlab.interactive.utils._format_traceback(exc_text)
        return f"{details}<hr>{traceback_html}"

    def _show_unavailable_replay_code_dialog(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> None:
        dialog = erlab.interactive.utils.MessageDialog(
            self._manager,
            title="Replay Code Unavailable",
            text="Replay code cannot be copied for the selected result.",
            informative_text=(
                "The result has provenance, but at least one recorded input or step "
                "cannot be converted to replayable Python, so nothing was copied."
            ),
            detailed_text=self._unavailable_replay_code_dialog_details(node),
            buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
            default_button=QtWidgets.QDialogButtonBox.StandardButton.Ok,
            icon_pixmap=QtWidgets.QStyle.StandardPixmap.SP_MessageBoxWarning,
        )
        dialog.exec()

    def _checkpoint_origin(
        self, key: str
    ) -> tuple[_ManagedWindowNode | None, ToolProvenanceSpec | None]:
        record = self._manager._provenance_revisions.get(key)
        if record is None or record.source_owner_uid is None:
            return None, None
        owner = self._manager._tool_graph.nodes.get(record.source_owner_uid)
        return owner, record.provenance_spec

    def _checkpoint_name(self, key: str, reserved: set[str]) -> str | None:
        source, _ = self._checkpoint_origin(key)

        def available_name(value: str) -> str | None:
            try:
                normalized = _notebook_name(value)
            except (ValueError, ReplayGraphError):
                return None
            return normalized if normalized not in reserved else None

        suggested = available_name(source.name) if source is not None else None
        if isinstance(source, _ImageToolWrapper) and source.watched:
            suggested = None
        if suggested is None:
            suggested = "source"
            suffix = 1
            while suggested in reserved:
                suffix += 1
                suggested = f"source_{suffix}"
        if self._manager._provenance_revisions.can_resolve(key):
            hint = "Use the variable that holds the recorded input in your notebook."
        else:
            hint = (
                "The standalone result did not include this input. "
                "Supply the original array in your notebook."
            )
        label = source.display_text if source is not None else "the recorded input"
        while True:
            name, accepted = QtWidgets.QInputDialog.getText(
                self._manager,
                "Copy Full Code",
                f"Notebook variable for {label}. {hint}",
                text=suggested,
            )
            if not accepted:
                return None
            if (normalized := available_name(name)) is not None:
                return normalized
            QtWidgets.QMessageBox.warning(
                self._manager,
                "Variable Name",
                "Choose a distinct Python variable name.",
            )

    def _recorded_input_name(self, row: DataRevision, reserved: set[str]) -> str | None:
        """Offer the original file input only if its data survive independently."""
        key = row.revision_id
        graph = self._manager._operations.graph
        if row.backing is not None and not (
            graph.has_revision(key)
            and graph.revision(key).backing == row.backing
            and graph.has_independent_checkpoint(key)
        ):
            QtWidgets.QMessageBox.warning(
                self._manager,
                "Copy Full Code",
                f"Input {row.backing.path!r} has changed or is unavailable. "
                "Restore the original file, or reload its source from disk "
                "and update this result.",
            )
            return None
        return self._checkpoint_name(key, reserved)

    def _copy_full_derivation_code(self) -> None:
        node = (
            None
            if self._manager._metadata_node_uid is None
            else self._manager._tool_graph.nodes.get(self._manager._metadata_node_uid)
        )
        if node is None or not self._manager._metadata_copy_full_action.isVisible():
            return
        native = self._manager._operations.graph
        # A tool may export more than the preview shared by its outputs.
        tool = node.tool_window
        if (
            tool is None or tool._COPY_GRAPH_PREVIEW
        ) and native.has_recorded_derivation(node.uid):
            key = native.current_revision(node.uid)
            output_name = self._manager._operations.output_name(node.uid)
            with native.retain(key):
                store = self._manager._provenance_revisions
                history = store.recorded_history({key: output_name})
                lineage = history.lineage()
                names = {}
                watched_sources = {}
                reserved = {output_name, "era", "xr", "np"}
                for revision in lineage:
                    if isinstance(revision.producer, Application):
                        continue
                    if isinstance(revision.producer, FileLoad) and revision.backing:
                        with contextlib.suppress(OSError):
                            revision.backing.verify()
                            continue
                    if revision.producer is None:
                        watched = store.watched_input(revision.revision_id)
                        if watched is not None and watched.variable not in reserved:
                            watched_sources[revision.revision_id] = watched
                            reserved.add(watched.variable)
                            continue
                        if history.has_recorded_script_inputs(revision.revision_id):
                            continue
                    checkpoint_name = self._recorded_input_name(revision, reserved)
                    if checkpoint_name is None:
                        return
                    names[revision.revision_id] = checkpoint_name
                    reserved.add(checkpoint_name)
                # A prompt for another input can process a watch update.
                if names and any(
                    store.watched_input(revision_id) != binding
                    for revision_id, binding in watched_sources.items()
                ):
                    QtWidgets.QMessageBox.warning(
                        self._manager,
                        "Copy Full Code",
                        "The watched data changed. Copy Full Code again to "
                        "select the recorded input.",
                    )
                    return
                try:
                    code = _emit_recorded_lineage(
                        lineage,
                        output_name=output_name,
                        source_names=names,
                        scripts=history.scripts,
                        watched_sources=watched_sources,
                    )
                except ReplayGraphError as exc:
                    QtWidgets.QMessageBox.warning(
                        self._manager, "Copy Full Code", str(exc)
                    )
                    return
            if code:
                erlab.interactive.utils.copy_to_clipboard(code)
            return
        compiled = node._derivation_replay_graph()
        if compiled is None:
            self._show_unavailable_replay_code_dialog(node)
            return
        graph, output_name = compiled
        source_input_keys = graph.required_input_keys("data")
        if len(source_input_keys) > 1:
            self._show_unavailable_replay_code_dialog(node)
            return
        input_name_overrides: dict[str, str] = {}
        load_code: str | None = None
        if source_input_keys:
            source_input_key = source_input_keys[0]
            source_input_node = next(
                graph_node
                for graph_node in graph.nodes
                if graph_node.key == source_input_key
            )
            source_name: str | None = None
            if source_input_node.kind == "caller_input":
                input_name = typing.cast("str", source_input_node.payload["name"])
                current = node
                while True:
                    if (
                        isinstance(current, _ImageToolWrapper)
                        and current.watched
                        and current._watched_varname == input_name
                    ):
                        source_name = input_name
                        break
                    if (
                        current.image_source_uid is None
                        or current.provenance_spec is None
                    ):
                        break
                    current = current.image_source()
            if source_name is None:
                load_source = self._manager._load_source_for_replay(node)
                if load_source is None:
                    source_name = self._manager._prompt_replay_input_name(node)
                    if source_name is None:
                        return
                else:
                    source_name, load_code = load_source
            input_name_overrides[source_input_key] = source_name
        reserved = {
            output_name,
            "era",
            "xr",
            "np",
            *graph.reserved_names,
            *input_name_overrides.values(),
        }
        for step in graph.nodes:
            if (row := step.payload.get("checkpoint")) is None:
                continue
            name = self._recorded_input_name(row, reserved)
            if name is None:
                return
            input_name_overrides[step.key] = name
            reserved.add(name)
        try:
            code = emit_replay_code(
                graph,
                output_name=output_name,
                input_name_overrides=input_name_overrides,
            )
        except ReplayGraphError:
            self._show_unavailable_replay_code_dialog(node)
            return
        if load_code is not None:
            code = "\n\n".join(part for part in (load_code, code) if part)
        if code:
            erlab.interactive.utils.copy_to_clipboard(code)

    def _edit_selected_derivation_step(self) -> None:
        self._manager._provenance_edit_controller.edit_rows(
            self._manager._selected_derivation_target_rows()
        )

    def _activate_selected_derivation_step(self) -> None:
        target_rows = self._manager._selected_derivation_target_rows()
        editor = self._manager._provenance_edit_controller
        if len(target_rows) == 1:
            row = target_rows[0][1]
            if not row.on_primary_chain or row.recorded_input is not None:
                item = self._manager.metadata_derivation_list.currentItem()
                while item is not None:
                    source = item.data(0, _METADATA_DERIVATION_ROW_ROLE)
                    if source.recorded_input is not None:
                        if (uid := editor.current_input_owner(source)) is not None:
                            self._manager.reveal_nodes((uid,))
                        elif editor.can_open_input_row(source)[0]:
                            editor.open_input_row(source)
                        return
                    item = item.parent()
        if editor.can_edit_rows(target_rows)[0]:
            self._manager._edit_selected_derivation_step()

    def _revert_selected_derivation_step(self) -> None:
        self._manager._provenance_edit_controller.revert_rows(
            self._manager._selected_derivation_target_rows()
        )

    def _delete_selected_derivation_step(self) -> None:
        self._manager._provenance_edit_controller.delete_rows(
            self._manager._selected_derivation_target_rows()
        )

    def _update_info(self, *, uid: str | None = None) -> None:
        """Update the information text box.

        If a string ``uid`` is provided, the function will update the info box only if
        the given ``uid`` is the only selected node.
        """
        selected_imagetools = self._manager._selected_imagetool_targets()
        selected_childtools = self._manager._selected_tool_uids()

        n_itool: int = len(selected_imagetools)
        n_total: int = n_itool + len(selected_childtools)

        selected_node_uids = list(selected_childtools)
        if uid is not None and n_itool == 1:
            with contextlib.suppress(KeyError):
                selected_node_uids.append(
                    self._manager._node_for_target(selected_imagetools[0]).uid
                )

        if (uid is not None) and ((n_total != 1) or (uid not in selected_node_uids)):
            return

        match n_total:
            case 0:
                self._set_info_content(
                    "plain", "Select a window to view its information."
                )
                self._manager._clear_metadata()
                self._manager.preview_widget.setVisible(False)

            case 1:
                selected_target: int | str
                if n_itool > 0:
                    selected_target = selected_imagetools[0]
                else:
                    selected_target = selected_childtools[0]

                node = self._manager._node_for_target(selected_target)
                self._set_info_content("html", self._manager._node_info_html(node))
                self._manager._set_metadata_node(node)

                if node.is_imagetool:
                    if node.pending_workspace_memory_payload is not None:
                        pending_curve = node.pending_workspace_preview_curve()
                        if pending_curve is not None:
                            self._manager.preview_widget.setCurve(*pending_curve)
                        elif (
                            pending_preview := node.pending_workspace_preview_image()
                        ) is None:
                            self._manager.preview_widget.setLoadPrompt()
                        else:
                            self._manager.preview_widget.setPixmap(pending_preview[1])
                        self._manager.preview_widget.setVisible(True)
                        return
                    if (
                        curve := _preview_curve_from_imagetool(node.imagetool)
                    ) is not None:
                        self._manager.preview_widget.setCurve(*curve)
                        self._manager.preview_widget.setVisible(True)
                        return
                    self._manager.preview_widget.setPixmap(node._preview_image[1])
                    self._manager.preview_widget.setVisible(True)
                    return

                tool_window = node.tool_window
                if (
                    tool_window is None
                    and node.pending_workspace_tool_payload is not None
                ):
                    pending_preview = node.pending_workspace_tool_preview_image()
                    if pending_preview is None:
                        self._manager.preview_widget.setLoadPrompt()
                    else:
                        self._manager.preview_widget.setPixmap(
                            pending_preview[1],
                            aspect_ratio_mode=QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                        )
                    self._manager.preview_widget.setVisible(True)
                    return
                preview_pixmap = (
                    None if tool_window is None else tool_window.preview_pixmap
                )
                if tool_window is not None and getattr(
                    tool_window, "preview_pixmap_stale", False
                ):
                    self._schedule_tool_preview_update(node.uid)
                if preview_pixmap is not None and not preview_pixmap.isNull():
                    if self._is_figure_composer_tool(tool_window):
                        self._manager.preview_widget.setPixmap(
                            preview_pixmap,
                            aspect_ratio_mode=QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                        )
                    else:
                        self._manager.preview_widget.setPixmap(preview_pixmap)
                    self._manager.preview_widget.setVisible(True)
                    return

                image_item = (
                    None if tool_window is None else tool_window.preview_imageitem
                )
                if image_item is None or not erlab.interactive.utils.qt_is_valid(
                    image_item
                ):
                    self._manager.preview_widget.setVisible(False)
                    return

                try:
                    pixmap = image_item.getPixmap()
                except RuntimeError:
                    pixmap = None
                if pixmap is None or pixmap.isNull():
                    self._manager.preview_widget.setVisible(False)
                    return

                self._manager.preview_widget.setPixmap(
                    pixmap.transformed(QtGui.QTransform().scale(1.0, -1.0))
                )
                self._manager.preview_widget.setVisible(True)

            case _:
                self._set_info_content(
                    "html",
                    "<p><b>Selected ImageTool windows</b></p>"
                    + "<br>".join(
                        self._manager._node_for_target(i).display_text
                        for i in selected_imagetools
                    ),
                )
                if n_itool == n_total:
                    self._set_metadata_nodes(
                        [
                            self._manager._node_for_target(target)
                            for target in selected_imagetools
                        ]
                    )
                else:
                    self._manager._clear_metadata()
                self._manager.preview_widget.setVisible(False)

    def _schedule_debounced_details_refresh(self, uid: str) -> None:
        """Refresh selected details after bursty node changes settle."""
        if not self._details_refresh_relevant(uid):
            return
        self._manager._details_refresh_queue.schedule(uid)

    def _details_refresh_relevant(self, uid: str) -> bool:
        selected_imagetools = self._manager._selected_imagetool_targets()
        selected_childtools = self._manager._selected_tool_uids()
        if len(selected_imagetools) + len(selected_childtools) != 1:
            return False
        return uid in selected_childtools or uid in selected_imagetools

    def _schedule_tool_preview_update(self, uid: str) -> None:
        self._tool_preview_update_uid = uid
        self._ensure_tool_preview_update_timer().start()

    def _ensure_tool_preview_update_timer(self) -> QtCore.QTimer:
        timer = self._tool_preview_update_timer
        if timer is None:
            timer = QtCore.QTimer(self._manager)
            timer.setSingleShot(True)
            timer.setInterval(_TOOL_PREVIEW_UPDATE_DELAY_MS)
            timer.timeout.connect(self._run_scheduled_tool_preview_update)
            self._tool_preview_update_timer = timer
        return timer

    def _run_scheduled_tool_preview_update(self) -> None:
        uid = self._tool_preview_update_uid
        self._tool_preview_update_uid = None
        if uid is None:
            return
        if self._manager._selected_tool_uids() != [uid]:
            return
        try:
            node = self._manager._child_node(uid)
        except KeyError:
            return
        tool_window = node.tool_window
        request = (
            None
            if tool_window is None
            else getattr(tool_window, "request_preview_pixmap_update", None)
        )
        if callable(request):
            request(delay_ms=0)

    @staticmethod
    def _is_figure_composer_tool(tool_window: object | None) -> bool:
        from erlab.interactive._figurecomposer import FigureComposerTool

        return isinstance(tool_window, FigureComposerTool)

    def _flush_debounced_details_refreshes(self, pending: set[str]) -> None:
        uid = self._manager._metadata_node_uid
        if uid is not None and uid in pending:
            self._manager._update_info(uid=uid)

    @QtCore.Slot()
    def _load_selected_preview_data(self) -> None:
        selected_imagetools = self._manager._selected_imagetool_targets()
        selected_tools = self._manager._selected_tool_uids()
        if len(selected_imagetools) == 1 and not selected_tools:
            node = self._manager._node_for_target(selected_imagetools[0])
            if node.pending_workspace_memory_payload is None:
                return
            if node.materialize_pending_workspace_payload():
                self._manager._update_info(uid=node.uid)
            return
        if selected_imagetools or len(selected_tools) != 1:
            return
        node = self._manager._child_node(selected_tools[0])
        if node.pending_workspace_tool_payload is None:
            return
        if node.materialize_pending_workspace_payload():
            self._manager._update_info(uid=node.uid)

    def _update_actions(self) -> None:
        """Update the state of the actions based on the current selection."""
        selection_children = self._manager._selected_tool_uids()
        imagetool_targets = self._manager._selected_imagetool_targets()
        promotable_child_uid = self._manager._selected_promotable_child_imagetool_uid()
        source_update_uid = self._manager._selected_source_update_uid()

        selection_watched: list[int] = []
        selection_offloadable: list[int | str] = []

        for target in imagetool_targets:
            node = self._manager._node_for_target(target)
            if isinstance(node, _ImageToolWrapper) and node.watched:
                selection_watched.append(node.index)
            if (
                node.imagetool is not None
                and node.is_imagetool
                and not node.slicer_area.data_chunked
            ):
                selection_offloadable.append(target)

        something_selected = bool(imagetool_targets or selection_children)
        total_selected = len(imagetool_targets) + len(selection_children)
        single_selected = total_selected == 1
        multiple_imagetools_selected = (
            len(imagetool_targets) > 1 and len(imagetool_targets) == total_selected
        )
        multiple_selected = len(imagetool_targets) > 1

        self._manager.show_action.setEnabled(something_selected)
        self._manager.hide_action.setEnabled(something_selected)
        self._manager.arrange_windows_action.setEnabled(total_selected >= 2)
        self._manager.remove_action.setEnabled(something_selected)
        self._manager.rename_action.setEnabled(
            single_selected or multiple_imagetools_selected
        )
        self._manager.duplicate_action.setEnabled(something_selected)
        self._manager.promote_action.setEnabled(promotable_child_uid is not None)
        self._manager.offload_action.setEnabled(
            bool(imagetool_targets)
            and len(selection_children) == 0
            and len(selection_offloadable) == len(imagetool_targets)
            and not self._manager._workspace_state.save_in_progress
        )
        self._manager.concat_action.setEnabled(
            multiple_selected and len(selection_children) == 0
        )
        self._manager.weighted_ftool_action.setEnabled(
            len(imagetool_targets) == 2 and not selection_children
        )
        self._manager.batch_action.setEnabled(self._manager.batch_target_count() >= 2)
        self._manager.metadata_editor_action.setEnabled(bool(imagetool_targets))
        self._manager.create_figure_action.setEnabled(
            bool(self._manager._selected_figure_source_targets())
        )
        self._manager.store_action.setEnabled(bool(imagetool_targets))

        targets = (*imagetool_targets, *selection_children)
        reload_action = self._manager.reload_action
        paths = (
            [
                next(
                    self._manager._operations.reload_paths(
                        self._manager._node_for_target(target).uid
                    ),
                    None,
                )
                for target in targets
            ]
            if not self._manager._selected_figure_uids()
            else []
        )
        reload_relevant = bool(paths) and all(paths)
        reload_action.setVisible(reload_relevant)
        reload_action.setEnabled(reload_relevant)
        if reload_relevant:
            tooltip = "Reread the source files and update the selected results"
            if len(paths) == 1:
                tooltip += f"\n{paths[0]}"
            reload_action.setToolTip(tooltip)
        self._manager.unwatch_action.setVisible(
            bool(imagetool_targets)
            and len(selection_watched) == len(imagetool_targets)
            and len(selection_children) == 0
            and all(
                isinstance(self._manager._node_for_target(s), _ImageToolWrapper)
                for s in imagetool_targets
            )
        )
        self._manager.source_update_action.setText(
            "Update…"
            if source_update_uid is not None
            and self._manager._operations.graph.source_state(source_update_uid)
            != "fresh"
            else "Automatic Updates…"
        )
        self._manager.source_update_action.setVisible(source_update_uid is not None)
        self._manager.source_update_action.setEnabled(source_update_uid is not None)
        self._update_note_actions()

        if not imagetool_targets or selection_children:
            self._manager.link_action.setDisabled(True)
            self._manager.unlink_action.setDisabled(True)
            return

        nodes = []
        for index in imagetool_targets:
            node = self._manager._node_for_target(index)
            if node.is_imagetool:
                nodes.append(node)
        self._manager.link_action.setDisabled(len(nodes) <= 1)
        is_linked = [node.workspace_linked for node in nodes]
        self._manager.unlink_action.setEnabled(any(is_linked))

        if len(nodes) > 1 and all(is_linked):
            link_keys = [node.workspace_link_key for node in nodes]
            proxies = [
                node.slicer_area._linking_proxy
                for node in nodes
                if node.imagetool is not None
            ]
            if (
                link_keys[0] is not None
                and all(key == link_keys[0] for key in link_keys)
            ) or (
                proxies
                and len(proxies) == len(nodes)
                and all(proxy == proxies[0] for proxy in proxies)
            ):
                self._manager.link_action.setEnabled(False)
