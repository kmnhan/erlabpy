"""Coordinate provenance edits in ImageTool Manager."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import pathlib
import traceback
import typing
import warnings

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive.imagetool.slicer
import erlab.interactive.utils
from erlab._provenance import Application, FileLoad, Follow, HistoryChange
from erlab._provenance._checkpoint import FileReads
from erlab._provenance._document import detached_script_input
from erlab._provenance._files import _describe_file_load
from erlab._provenance._graph import DisplayFilter, Installation, notify_after_commit
from erlab._provenance._model import (
    DerivationEntry,
    ReplayStep,
    ScriptInput,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _ProvenanceDisplayRow,
    _ProvenanceOperationBlockRef,
    _ProvenanceReorderSection,
    _ProvenanceStepRef,
    compose_full_provenance,
    failure_message,
    full_data,
    operation_context,
    require_live_source_spec,
    restamp_operation_groups,
    script,
)
from erlab._provenance._operations import (
    AffineCoordOperation,
    BoxcarFilterOperation,
    ConcatOperation,
    DivideByCoordOperation,
    ExtensionRoutineOperation,
    GaussianFilterOperation,
    InterpolationFromInputOperation,
    InterpolationOperation,
    NormalizeOperation,
    PythonOperation,
    ScriptCodeOperation,
    ShiftFromInputOperation,
    SortByOperation,
)
from erlab._provenance._records import DeclaredInput, script_input_declarations
from erlab._provenance._replay import ResolvedReplayInput
from erlab._provenance._trust import (
    provenance_code_trust_entries,
    provenance_operation_requires_code_trust,
    script_replay_source_input_names,
)
from erlab.interactive._code_trust import _ui as trust_ui
from erlab.interactive._code_trust import (
    create_manifest,
    issue_complete_execution_capability,
)
from erlab.interactive.imagetool import dialogs
from erlab.interactive.imagetool._provenance._execution import (
    file_load_source_status,
    replay_file_provenance,
    replay_script_provenance,
    script_provenance_replayable,
)
from erlab.interactive.imagetool.manager._extensions._dialogs import (
    _ExtensionParameterDialog,
)
from erlab.interactive.imagetool.manager._operation_graph import (
    _file_loaders_for_selection,
)
from erlab.interactive.imagetool.manager._provenance_edit._editors import (
    _NATIVE_TERMINAL_CURRENT_DATA_EDITORS,
    _ConcatOperationEditDialog,
    _dialog_class_for_operation,
    _dialog_match_for_operation_ref,
    _edited_step_operation,
    _OperationDialogMatch,
    _ScriptCodeEditDialog,
    _uneditable_operation_reason,
)
from erlab.interactive.imagetool.manager._provenance_edit._files import (
    _file_load_edit_active_name,
    _file_not_found_path_from_exception,
    _FileLoadBatchPeer,
    _FileLoadEditDialog,
    _FileLoaderUnavailableError,
    _iter_exception_chain,
    _loader_summary,
    _missing_source_file_error_from_exception,
    _MissingProvenanceSourceFileError,
    _normalized_path,
    _replace_file_load_fields,
    _same_replay_loader,
)
from erlab.interactive.imagetool.manager._provenance_edit._reorder import (
    _ProvenanceReorderDialog,
)
from erlab.interactive.imagetool.manager._revisions import _same_bound_provenance
from erlab.interactive.imagetool.manager._widgets import (
    _ProvenanceReplayResult,
    _TrustedProvenanceReplayCancelled,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import xarray as xr

    from erlab._code_trust import CodeTrustEntry
    from erlab._provenance import DataRevision
    from erlab.extensions import RoutineDescriptor
    from erlab.interactive.imagetool.manager._extensions._execution import (
        _ReplaySourceCapture,
    )
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._revisions import _BoundProvenanceRevision
    from erlab.interactive.imagetool.manager._wrapper import (
        _ImageToolWrapper,
        _ManagedWindowNode,
    )


@dataclasses.dataclass(frozen=True)
class _ValidatedProvenanceEdit:
    node: _ImageToolWrapper | _ManagedWindowNode
    scope: typing.Literal["display", "source"]
    data: xr.DataArray
    spec: ToolProvenanceSpec
    filter_operation: ToolProvenanceOperation | None
    files: FileReads = dataclasses.field(default_factory=FileReads)
    replace_filter: bool = False
    recorded_revision: _BoundProvenanceRevision | None = None
    replay_result: _ProvenanceReplayResult | None = None
    replay_source_data: xr.DataArray | None = None
    metadata_operations: tuple[ToolProvenanceOperation, ...] = ()


@dataclasses.dataclass(frozen=True)
class _ProvenanceReorderSession:
    node_uid: str
    scope: typing.Literal["display", "source", "graph"]
    spec: ToolProvenanceSpec
    sections: tuple[_ProvenanceReorderSection, ...]
    node_snapshot_token: str
    parent_snapshot_token: str | None
    dependency_snapshot_tokens: tuple[
        tuple[
            str,
            typing.Literal["source", "displayed"],
            str | None,
        ],
        ...,
    ]


@dataclasses.dataclass(frozen=True)
class _ProvenanceRowSession:
    node: _ImageToolWrapper | _ManagedWindowNode
    row: _ProvenanceDisplayRow
    root_spec: ToolProvenanceSpec
    provenance_revision: int
    node_snapshot_token: str
    parent_snapshot_token: str | None
    dependency_snapshot_tokens: tuple[
        tuple[
            str,
            typing.Literal["source", "displayed"],
            str | None,
        ],
        ...,
    ]


@dataclasses.dataclass(frozen=True)
class _ProvenanceCandidate:
    node: _ImageToolWrapper | _ManagedWindowNode
    scope: typing.Literal["display", "source"]
    spec: ToolProvenanceSpec
    active_filter_ref: _ProvenanceStepRef | None = None
    recorded_revision: _BoundProvenanceRevision | None = None
    restored_input_revision: _BoundProvenanceRevision | None = None
    retain_active_filter: bool = True


class _ProvenanceReplayFailure(RuntimeError):
    def __init__(self, where: str, cause: Exception) -> None:
        super().__init__(f"{where}: {cause}")
        self.where = where
        self.cause = cause
        self.__cause__ = cause

    @property
    def missing_source_file(self) -> _MissingProvenanceSourceFileError | None:
        return _missing_source_file_error_from_exception(self.cause)


def _spreadsheet_metadata_error_from_exception(
    exc: BaseException,
) -> erlab.io.metadata.SpreadsheetMetadataError | None:
    for error in _iter_exception_chain(exc):
        if isinstance(error, erlab.io.metadata.SpreadsheetMetadataError):
            return error
    return None


class _ProvenanceEditController:
    def __init__(self, manager: ImageToolManager) -> None:
        self._manager = manager

    def _input_owning_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
    ) -> ScriptInput | None:
        if not row.script_input_path:
            return None
        root = self._root_display_spec_for_row(node, row, passive=True)
        if root is None:
            return None
        parent = root
        follow_source = True
        for depth, index in enumerate(row.script_input_path):
            if not 0 <= index < len(parent.replay_inputs):
                return None
            owner = parent.replay_inputs[index]
            follow_source = follow_source and owner.follow_source
            if depth == len(row.script_input_path) - 1:
                return owner.model_copy(update={"follow_source": follow_source})
            nested = self._manager._provenance_revisions.input_history(owner)
            if nested is None:
                return None
            parent = nested
        return None  # pragma: no cover - an empty path returns above.

    def _checkpoint_revert_candidate(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        recorded: _BoundProvenanceRevision,
    ) -> _ProvenanceCandidate:
        spec = recorded.provenance_spec
        owner = self._input_owning_row(node, row)
        store = self._manager._provenance_revisions
        pinned_recipe = (
            spec is not None
            and spec.kind == "script"
            and spec.seed_code is None
            and spec.file_load_source is None
            and bool(spec.replay_inputs)
            and all(
                not item.follow_source
                and item.revision_id is not None
                and store.has_data(item.revision_id)
                and (
                    item.source_spec is None
                    or (
                        item.resolved_revision_id is not None
                        and store.has_data(item.resolved_revision_id)
                    )
                )
                for item in spec.replay_inputs
            )
        )
        if owner is not None and not owner.follow_source and not pinned_recipe:
            spec = script(
                start_label="Use saved input",
                active_name=owner.name,
                root_input=owner.model_copy(
                    update={
                        "revision_id": recorded.revision_id,
                        "resolved_revision_id": None,
                        "source_spec": None,
                        "fallback_role": "raw",
                        "provenance_spec": None,
                    }
                ),
            )
        return _ProvenanceCandidate(
            node=node,
            scope=row.scope,
            spec=spec or full_data(),
            recorded_revision=recorded,
        )

    def _recorded_revision_for_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
    ) -> _BoundProvenanceRevision | None:
        if not row.on_primary_chain or row.replay_ref is None:
            return None
        store = self._manager._provenance_revisions
        spec = self._display_spec_for_row(node, row, passive=True)
        if spec is None:
            return None
        try:
            if row.replay_ref.kind == "script_input":
                index = row.replay_ref.script_input_index
                if index is None:
                    return None
                candidate = self._manager._provenance_revisions.input_history(
                    spec.replay_inputs[index]
                )
            else:
                candidate = spec._prefix_through_ref(row.replay_ref)
            if row.revision_id is not None and store.has_data(row.revision_id):
                return store.bind(row.revision_id, candidate)
        except (IndexError, ValueError):
            return None
        if candidate is None or row.replay_ref.kind == "script_input":
            return None
        owner = self._input_owning_row(node, row)
        pending = [node.current_revision_id]
        if owner is not None:
            pending.extend((owner.revision_id, owner.resolved_revision_id))
        visited: set[str] = set()
        while pending:
            revision_id = pending.pop()
            if revision_id is None or revision_id in visited:
                continue
            visited.add(revision_id)
            record = store.get(revision_id)
            if record is None:
                continue
            if store.has_data(revision_id):
                bound_spec: ToolProvenanceSpec | None = candidate
                if (
                    record.provenance_spec is None
                    and candidate.kind in {"full_data", "public_data", "selection"}
                    and not candidate.operations
                ):
                    bound_spec = None
                try:
                    return store.bind(revision_id, bound_spec)
                except ValueError:
                    pass
            pending.append(record.primary_revision_id)
        return None

    def _revert_candidate(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        candidate: ToolProvenanceSpec,
    ) -> _ProvenanceCandidate:
        if not row.on_primary_chain:
            return _ProvenanceCandidate(
                node=node,
                scope=row.scope,
                spec=self._root_candidate_for_row(node, row, candidate),
            )
        unchanged = _ProvenanceCandidate(node=node, scope=row.scope, spec=candidate)
        owner = self._input_owning_row(node, row)
        if owner is None or owner.revision_id is None:
            return unchanged
        store = self._manager._provenance_revisions
        source = owner.parsed_source_spec()
        graph = self._manager._operations.graph
        if source is None or not (
            store.has_data(owner.revision_id)
            or (
                graph.has_revision(owner.revision_id)
                and graph.has_independent_checkpoint(owner.revision_id)
            )
        ):
            return unchanged
        raw_input = owner.model_copy(
            update={
                "source_spec": None,
                "resolved_revision_id": None,
                "fallback_role": "raw",
                "provenance_spec": None,
            }
        )
        # Compare the selection with the history shown in the editor. A native
        # scan has no second program in the checkpoint store.
        raw = (
            owner.parsed_provenance_spec()
            if owner.fallback_role == "raw" and owner.provenance_spec is not None
            else store.input_history(raw_input)
        )
        for end in range(1, len(source.operations) + 1):
            relative = source.model_copy(
                update={"source_operations": source.operations[:end]}
            )
            # The referenced checkpoint owns its program. Only the relative
            # selection belongs to this window.
            restored = script(
                start_label=candidate.start_label or "Restore saved input",
                active_name=candidate.active_name or "derived",
                root_input=raw_input,
                steps=ReplayStep.from_source_spec(relative),
            )
            if not (
                _same_bound_provenance(
                    compose_full_provenance(raw, relative), candidate
                )
                or _same_bound_provenance(restored, candidate)
            ):
                continue
            return _ProvenanceCandidate(
                node=node,
                scope=row.scope,
                spec=restored,
                restored_input_revision=store.bind(
                    owner.revision_id,
                    None if store.has_native_producer(owner.revision_id) else raw,
                ),
            )
        return unchanged

    def current_input_owner(self, row: _ProvenanceDisplayRow) -> str | None:
        """Only navigate to a live source if its accepted input still matches."""
        item = row.recorded_input
        if item is None or not item.follow_source or item.node_uid is None:
            return None
        if item.node_uid not in self._manager._tool_graph.nodes:
            return None
        version = DeclaredInput(
            Follow(item.node_uid, item.data_role),
            item.revision_id,
            item.node_snapshot_token,
        )
        return (
            item.node_uid
            if self._manager._operations.graph.current_input(version)
            else None
        )

    def _row_input(self, row: _ProvenanceDisplayRow | None) -> ScriptInput | None:
        if row is None or self._metadata_node() is None:
            return None
        return row.recorded_input

    def can_open_input_row(self, row: _ProvenanceDisplayRow | None) -> tuple[bool, str]:
        if (item := self._row_input(row)) is None:
            return False, "Select one provenance input."
        if not self._manager._lineage_controller._has_recorded_script_input(item):
            return False, "This input has no saved data."
        return True, ""

    def open_input_row(self, row: _ProvenanceDisplayRow | None) -> None:
        item = self._row_input(row)
        if item is None:
            self._show_unavailable("Select one provenance input.")
            return
        operations = self._manager._operations
        key = item.resolved_revision_id
        if key is None and item.source_spec is None:
            key = item.revision_id
        try:
            if key is not None and operations.graph.has_producer(key):
                uid = operations.open_recorded(key)
                self._manager.reveal_nodes((uid,))
                return
            resolved = self._manager._lineage_controller._resolve_recorded_script_input(
                item
            )
            if resolved is None:
                self._show_unavailable("This input has no saved data.")
                return
            data, _input = resolved
            tool = erlab.interactive.itool(data, manager=False, execute=False)
            if not isinstance(tool, erlab.interactive.imagetool.ImageTool):
                return
            self._manager.add_imagetool(
                tool,
                provenance_spec=operations.revisions.input_history(item),
                show=True,
                activate=True,
            )
        except _TrustedProvenanceReplayCancelled:
            return
        except Exception as exc:
            self._show_failed(
                "Open Input", exc, text="Could not open the recorded input."
            )

    def _reorder_target(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
    ) -> tuple[
        typing.Literal["display", "source", "graph"],
        ToolProvenanceSpec | None,
    ]:
        operations = self._manager._operations
        if operations.current_history(node) is not None and operations.graph.has_recipe(
            node.uid
        ):
            # Only the labels and atomic block boundaries are needed for the
            # dialog. The graph applies the permutation to the original calls.
            keys = operations.graph.reorderable_steps(node.uid)
            if len(keys) < 2:
                return "graph", None
            return "graph", full_data(
                *(
                    typing.cast(
                        "Application", operations.graph.revision(key).producer
                    ).operation
                    for key in keys
                )
            )
        if node.source_spec is not None and node.image_source_uid is not None:
            return "source", node.displayed_source_spec
        return "display", node.displayed_provenance_spec

    def _dependency_snapshot_tokens(
        self,
        spec: ToolProvenanceSpec,
    ) -> tuple[
        tuple[
            str,
            typing.Literal["source", "displayed"],
            str | None,
        ],
        ...,
    ]:
        tokens: list[
            tuple[
                str,
                typing.Literal["source", "displayed"],
                str | None,
            ]
        ] = []
        seen: set[tuple[str, typing.Literal["source", "displayed"]]] = set()
        inputs = script_input_declarations(
            spec.replay_inputs,
            resolved_input=self._manager._lineage_controller._has_recorded_script_input,
            input_provenance_resolver=self._manager._provenance_revisions.input_producer,
        )
        for ref in self._manager._operations.graph.resolve_inputs(inputs):
            key = (ref.source.entry_id, ref.source.role)
            if key in seen:
                continue
            seen.add(key)
            dependency = self._manager._tool_graph.nodes.get(ref.source.entry_id)
            token = (
                None
                if dependency is None
                else dependency.snapshot_token_for_role(ref.source.role)
            )
            tokens.append((ref.source.entry_id, ref.source.role, token))
        return tuple(tokens)

    def _reorder_sections(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
        scope: typing.Literal["display", "source", "graph"],
    ) -> tuple[_ProvenanceReorderSection, ...]:
        if scope == "graph":
            return spec._reorder_sections()
        active_filter_ref = self._active_filter_ref(node, spec)
        return spec._reorder_sections(
            fixed_refs=(() if active_filter_ref is None else (active_filter_ref,))
        )

    def _reorder_replay_unavailable_reason(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        spec: ToolProvenanceSpec,
    ) -> str | None:
        extension_reason = self._manager._extensions.unavailable_reason_for_node(
            node.uid
        )
        if extension_reason is not None:
            return extension_reason
        source_status = file_load_source_status(
            spec,
            extension_status_resolver=self._manager._extensions.capability_status,
        )
        if source_status not in {"no-file-load-source", "loadable"}:
            return {
                "missing-file": "The recorded source file is not available.",
                "no-replay-call": (
                    "The recorded source does not include replay loader information."
                ),
                "missing-loader": "The recorded source loader is not available.",
                "extension-disabled": "The registered script is disabled.",
                "extension-approval-required": ("The required script needs approval."),
                "extension-missing-source": ("The required script is not registered."),
                "extension-missing-capability": (
                    "The registered script does not provide this loader."
                ),
                "extension-hash-mismatch": (
                    "The registered script does not match the recorded source hash."
                ),
                "extension-unsupported-api": (
                    "The registered script uses an unsupported extension API version."
                ),
                "extension-validation-failed": (
                    "The registered script loader could not be validated."
                ),
            }[source_status]

        if spec.kind == "file":
            if source_status != "loadable":
                return "This file provenance does not have a replayable source."
            return None

        if spec.kind == "script":
            return self._script_replay_unavailable_reason(node, spec)

        # Live children only accept operations that apply to the parent.
        # Detached Python with a saved input is a script by this point.
        if not spec.is_live_source:
            return (
                "These steps need a saved input. Open the original data and run "
                "the steps again."
            )

        if scope == "source":
            if node.image_source_uid is None:
                return "The parent ImageTool source is no longer available."
            return None
        if not node.has_replay_source:
            return "This live provenance no longer has its parent source data."
        return None

    def _script_replay_unavailable_reason(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
    ) -> str | None:
        external_input_names = set(script_replay_source_input_names(spec))
        if external_input_names and not node.has_replay_source:
            return "The original replay source is no longer available."

        def resolve_recorded(script_input: ScriptInput) -> ResolvedReplayInput | None:
            if (
                script_input.revision_id is not None
                and self._manager._provenance_revisions.can_resolve(
                    script_input.revision_id
                )
            ):
                return ResolvedReplayInput(
                    typing.cast("xr.DataArray", None), script_input
                )
            return None

        if not script_provenance_replayable(
            spec,
            external_input_names=external_input_names or None,
            allow_code=True,
            live_input_resolver=resolve_recorded,
        ):
            return "This provenance contains recorded code that cannot be replayed."
        return self._manager._lineage_controller._input_resolution_plan(
            spec.replay_inputs,
            target_node_uid=node.uid,
            mode="recorded",
        ).unavailable_reason

    def can_reorder_steps(self) -> tuple[bool, str]:
        node = self._metadata_node()
        if not self._node_editable(node):
            return False, "Select an available ImageTool row to reorder provenance."
        node = typing.cast("_ImageToolWrapper | _ManagedWindowNode", node)
        scope, spec = self._reorder_target(node)
        if spec is None:
            if scope == "graph":
                return (
                    False,
                    "Select a window with at least two movable steps of its own.",
                )
            return False, "This ImageTool does not have replayable provenance."
        if not self._reorder_sections(node, spec, scope):
            return (
                False,
                "There are no two movable steps inside the same provenance section.",
            )
        if scope == "graph":
            return True, ""
        if reason := self._reorder_replay_unavailable_reason(node, scope, spec):
            return False, reason
        return True, ""

    def open_reorder_dialog(self) -> None:
        available, reason = self.can_reorder_steps()
        if not available:
            self._show_unavailable(reason)
            return
        node = typing.cast(
            "_ImageToolWrapper | _ManagedWindowNode",
            self._metadata_node(),
        )
        if not node.materialize_pending_workspace_payload():
            return
        available, reason = self.can_reorder_steps()
        if not available:
            self._show_unavailable(reason)
            return
        scope, spec = self._reorder_target(node)
        if spec is None:  # pragma: no cover - guarded by can_reorder_steps.
            self._show_unavailable("No provenance spec is available.")
            return
        sections = self._reorder_sections(node, spec, scope)
        parent_snapshot_token = None
        if scope == "source":
            parent_snapshot_token = node.image_source().snapshot_token
        session = _ProvenanceReorderSession(
            node_uid=node.uid,
            scope=scope,
            spec=spec,
            sections=sections,
            node_snapshot_token=node.snapshot_token,
            parent_snapshot_token=parent_snapshot_token,
            dependency_snapshot_tokens=self._dependency_snapshot_tokens(spec),
        )
        dialog = _ProvenanceReorderDialog(
            sections=sections,
            parent=self._manager,
        )
        dialog.apply_requested.connect(
            lambda: self._apply_reorder_dialog(dialog, session)
        )
        dialog.exec()

    def _reorder_session_current(
        self,
        session: _ProvenanceReorderSession,
    ) -> tuple[_ImageToolWrapper | _ManagedWindowNode | None, str]:
        node = self._manager._tool_graph.nodes.get(session.node_uid)
        if not self._node_editable(node):
            return None, "The selected ImageTool is no longer available."
        node = typing.cast("_ImageToolWrapper | _ManagedWindowNode", node)
        scope, spec = self._reorder_target(node)
        if scope != session.scope or spec != session.spec:
            return None, "The provenance changed while the reorder dialog was open."
        if node.snapshot_token != session.node_snapshot_token:
            return None, "The ImageTool data changed while the dialog was open."
        if session.scope == "source":
            parent = node.image_source()
            if parent.snapshot_token != session.parent_snapshot_token:
                return (
                    None,
                    "The parent ImageTool data changed while the dialog was open.",
                )
        if self._dependency_snapshot_tokens(spec) != session.dependency_snapshot_tokens:
            return None, "A provenance input changed while the dialog was open."
        if self._reorder_sections(node, spec, scope) != session.sections:
            return (
                None,
                "The available provenance steps changed while the dialog was open.",
            )
        return node, ""

    def _apply_reorder_dialog(
        self,
        dialog: _ProvenanceReorderDialog,
        session: _ProvenanceReorderSession,
    ) -> None:
        node, stale_reason = self._reorder_session_current(session)
        if node is None:
            QtWidgets.QMessageBox.information(
                dialog,
                "Provenance Changed",
                f"{stale_reason}\n\nClose this dialog and reopen it to reorder the "
                "current provenance.",
            )
            return

        dialog.set_busy(True)
        try:
            plan = dialog.reorder_plan()
            if session.scope == "graph":
                graph = self._manager._operations.graph
                steps = graph.reorderable_steps(node.uid)
                indices = session.spec._reorder_indices(session.sections, plan)
                graph.change_history(
                    (
                        HistoryChange(
                            node.uid,
                            graph.source_revision(node.uid),
                            "reorder",
                            order=tuple(steps[index] for index in indices),
                        ),
                    )
                )
            else:
                candidate = session.spec._reorder_operation_blocks(
                    session.sections, plan
                )
                self._validate_and_replace(
                    node,
                    session.scope,
                    candidate,
                    where="validating the reordered provenance",
                )
        except _TrustedProvenanceReplayCancelled:
            dialog.set_busy(False)
            return
        except Exception as exc:
            dialog.set_busy(False)
            self._show_failed(
                "Could Not Apply Reordered Provenance",
                exc,
                text="The reordered provenance could not be applied.",
                unchanged_reason=(
                    "The complete reordered recipe could not be replayed, so the "
                    "ImageTool data and recorded provenance were left unchanged. "
                    "Adjust the order or cancel the dialog."
                ),
            )
            return
        dialog.finish_success()

    def can_paste_steps(
        self,
        spec: ToolProvenanceSpec | None,
    ) -> tuple[bool, str]:
        if spec is None:
            return False, "The clipboard does not contain copied ImageTool steps."
        if not self._paste_target_nodes():
            return False, "Select an available ImageTool row to paste provenance."
        return True, ""

    def paste_steps(
        self,
        spec: ToolProvenanceSpec,
        *,
        source_manager_id: str | None = None,
    ) -> None:
        paste_enabled, paste_reason = self.can_paste_steps(spec)
        if not paste_enabled:
            self._show_unavailable(paste_reason)
            return
        targets = self._paste_target_nodes()
        # A Manager ID can resolve live inputs, but it cannot authenticate
        # clipboard contents. Review the exact program once for all targets.
        entries = provenance_code_trust_entries(spec, location_prefix="clipboard")
        if entries and not trust_ui.confirm_code_trust(
            self._manager,
            create_manifest("erlab.clipboard", 1, entries),
            document_name="Selection",
            object_name="manager_paste_code_review_dialog",
            window_title="Review Pasted Code",
        ):
            return
        failures: list[tuple[_ImageToolWrapper | _ManagedWindowNode, Exception]] = []
        pasted_count = 0
        for node in targets:
            try:
                self._paste_steps_into_node(
                    node,
                    spec,
                    source_manager_id=source_manager_id,
                    reviewed_entries=entries,
                )
            except _TrustedProvenanceReplayCancelled:
                return
            except Exception as exc:
                failures.append((node, exc))
            else:
                pasted_count += 1

        if pasted_count > 0:
            if failures:
                self._show_partial_paste_failures(pasted_count, failures)
            return

        if failures:
            self._show_failed(
                "Could Not Paste Provenance Steps",
                failures[0][1],
                text="The copied provenance steps could not be applied.",
                unchanged_reason=(
                    "The copied steps could not be replayed on the selected "
                    "ImageTool's current data, so nothing was changed. Check that "
                    "the destination data has the dimensions, coordinates, and "
                    "inputs expected by the copied steps."
                ),
            )

    def _rebind_pasted_workflow(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
        *,
        portable_inputs: bool,
        recorded: Mapping[str, str] | None = None,
    ) -> ToolProvenanceSpec:
        """Bind selected primary scopes to the destination's captured data."""
        if spec.recorded_inputs is not None:
            recorded = {key: key for key in spec.recorded_inputs.roots}
        inputs: list[ScriptInput] = []
        for item in spec.replay_inputs:
            if item.name != spec.replay_primary_input:
                inputs.append(
                    detached_script_input(item, recorded) if portable_inputs else item
                )
                continue
            nested = item.parsed_provenance_spec()
            if nested is None:
                inputs.append(
                    self._manager._lineage_controller._script_input_for_node(
                        node,
                        name=item.name,
                        detached_input_uid=node.uid,
                        data_role=item.data_role
                        if self._is_bound_transform(spec)
                        else "source",
                        source_spec=item.parsed_source_spec(),
                    )
                )
                continue
            rebound = self._rebind_pasted_workflow(
                node, nested, portable_inputs=portable_inputs, recorded=recorded
            )
            inputs.append(
                item.model_copy(
                    update={
                        "node_uid": None,
                        "node_snapshot_token": None,
                        "revision_id": None,
                        "resolved_revision_id": None,
                        "provenance_spec": rebound.model_dump(mode="json"),
                    }
                )
            )
        operations = restamp_operation_groups(
            tuple(step.operation for step in spec.steps)
        )
        return spec.with_replay_inputs(inputs).model_copy(
            update={
                "recorded_inputs": spec.recorded_inputs if portable_inputs else None,
                "steps": tuple(
                    step.model_copy(update={"operation": operation})
                    for step, operation in zip(spec.steps, operations, strict=True)
                ),
            }
        )

    @staticmethod
    def _live_workflow_steps(spec: ToolProvenanceSpec) -> tuple[ReplayStep, ...] | None:
        if (
            spec.replay_primary_input is None
            or len(spec.replay_inputs) != 1
            or spec.replay_inputs[0].name != spec.replay_primary_input
            or spec.seed_code is not None
            or any(
                not step.operation.live_applicable
                or step.input_bindings
                or step.input_policy is not None
                or step.legacy_context is not None
                for step in spec.steps
            )
        ):
            return None
        nested = spec.replay_inputs[0].resolved_provenance_spec()
        if nested is None:
            return spec.steps
        previous = _ProvenanceEditController._live_workflow_steps(nested)
        return None if previous is None else (*previous, *spec.steps)

    @staticmethod
    def _is_bound_transform(spec: ToolProvenanceSpec) -> bool:
        return (
            len(spec.steps) == 1
            and spec.seed_code is None
            and spec.steps[0].input_policy is None
            and spec.steps[0].legacy_context is None
            and isinstance(
                spec.steps[0].operation,
                (
                    ConcatOperation,
                    InterpolationFromInputOperation,
                    ShiftFromInputOperation,
                ),
            )
        )

    def _paste_bound_transform(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
    ) -> bool:
        """Keep the destination's own inputs when pasting a live multi-input step."""
        if not self._is_bound_transform(spec):
            return False
        step = spec.steps[0]
        operation = step.operation
        inputs = {item.name: item for item in spec.replay_inputs}
        primary = inputs.get(spec.replay_primary_input or "")
        if (
            primary is None
            or primary.source_spec is not None
            or primary.provenance_spec is not None
        ):
            return False
        bindings = {"data": Follow(node.uid, primary.data_role)}
        for slot in operation.input_slots():
            other = inputs.get(step.input_bindings.get(slot, ""))
            if (
                other is None
                or not other.follow_source
                or other.source_spec is not None
            ):
                return False
            source = self._manager._lineage_controller._live_script_input_node(
                other, target_node_uid=node.uid
            )
            if source is None or not source.is_imagetool:
                raise ValueError(
                    "Open and update the other ImageTool, then copy the step again."
                )
            if self._manager._operations.graph.depends_on(source.uid, node.uid):
                raise ValueError(
                    "This step would create a cycle. Choose another ImageTool."
                )
            bindings[slot] = Follow(source.uid, other.data_role)
        self._manager._operations.submit(
            operation,
            bindings,
            placement="replace",
            destination=node.uid,
            output_name=spec.active_name or "derived",
            input_names={"data": primary.name, **step.input_bindings},
        )
        return True

    def _paste_steps_into_node(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
        *,
        source_manager_id: str | None = None,
        reviewed_entries: tuple[CodeTrustEntry, ...] = (),
    ) -> None:
        live_steps = self._live_workflow_steps(spec)
        if live_steps is None and spec.replay_primary_input is not None:
            if (
                source_manager_id == self._manager._manager_record.internal_id
                and (node.has_source_binding or self._can_paste_native(node))
                and self._paste_bound_transform(node, spec)
            ):
                return
            local = self._rebind_pasted_workflow(
                node,
                spec,
                portable_inputs=(
                    source_manager_id != self._manager._manager_record.internal_id
                ),
            )
            self._paste_detached_steps(
                node,
                local,
                where="validating the pasted provenance workflow",
            )
            return

        # Live operations keep the destination's existing source binding.
        replay_steps = spec.steps if live_steps is None else live_steps
        operations = restamp_operation_groups(
            tuple(step.operation for step in replay_steps)
        )
        if any(not operation.live_applicable for operation in operations) or any(
            step.input_policy is not None or step.legacy_context is not None
            for step in replay_steps
        ):
            self._paste_detached_steps(
                node,
                script(
                    start_label="Start from current ImageTool data",
                    active_name=spec.active_name or "derived",
                    steps=tuple(
                        step.model_copy(update={"operation": operation})
                        for step, operation in zip(
                            replay_steps, operations, strict=True
                        )
                    ),
                ),
                where="validating the pasted script provenance steps",
            )
            return
        self._paste_structured_steps(
            node,
            operations,
            output_name=spec.active_name if live_steps is not None else None,
            reviewed_entries=reviewed_entries,
        )

    def _can_paste_native(self, node: _ManagedWindowNode) -> bool:
        """Keep an existing recipe or take the plain window as a new origin."""
        if self._manager._operations.graph.has_recipe(node.uid):
            return True
        if self._manager._operations.graph.declared_selection(node.uid) is not None:
            return self._manager._operations.parent_selection(node) is not None
        spec = node.passive_displayed_provenance_spec
        return (
            spec is None
            or (spec.kind == "full_data" and not spec.operations)
            or (spec.kind == "script" and bool(spec.replay_inputs))
        )

    def _paste_structured_steps(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        operations: tuple[ToolProvenanceOperation, ...],
        *,
        output_name: str | None = None,
        reviewed_entries: tuple[CodeTrustEntry, ...] = (),
    ) -> None:
        if self._can_paste_native(node) and all(
            isinstance(operation, PythonOperation)
            or (
                not isinstance(operation, ExtensionRoutineOperation)
                and not provenance_operation_requires_code_trust(operation)
            )
            for operation in operations
        ):
            self._manager._operations.append_operations(
                node.uid,
                operations,
                input_role="displayed",
                output_name=output_name,
                reviewed_entries=reviewed_entries,
            )
            return
        if node.image_source_uid is not None and node.displayed_source_spec is not None:
            candidate = node.displayed_source_spec.append_replacement_operations(
                *operations
            )
            self._validate_and_replace(
                node,
                "source",
                candidate,
                where="validating the pasted provenance steps",
                retain_active_filter=False,
            )
            return

        self._paste_detached_steps(
            node,
            full_data(*operations),
            where="validating the pasted provenance steps",
        )

    def _paste_detached_steps(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        local: ToolProvenanceSpec,
        *,
        where: str,
    ) -> None:
        with (
            self._manager._extensions.execution.capture_replay_sources()
        ) as publication:
            current_data = node.current_public_data()
            replay_source_data = node.resolved_replay_source_data()
            script_context_names = ("data", "derived")
            current_output_name = getattr(
                node.displayed_provenance_spec,
                "active_name",
                None,
            )
            current_output_names = (
                (current_output_name,) if isinstance(current_output_name, str) else ()
            )
            if local.kind == "script" and local.replay_primary_input is not None:
                spec = local
            else:
                spec = typing.cast(
                    "ToolProvenanceSpec",
                    compose_full_provenance(
                        node.displayed_provenance_spec,
                        local,
                        script_context_names=script_context_names,
                    ),
                )
            current_entries = self._provenance_code_entries(
                node.displayed_provenance_spec,
                node=node,
                scope="display",
            )
            entries = self._provenance_code_entries(
                spec,
                node=node,
                scope="display",
                resolve_inputs=(
                    local.kind == "script" and local.replay_primary_input is not None
                ),
            )
            current_identities = {
                entry.document_identity() for entry in current_entries
            }
            edited_entries = tuple(
                entry
                for entry in entries
                if entry.document_identity() not in current_identities
            )
            with contextlib.ExitStack() as approval:
                authorization = approval.enter_context(
                    self._manager._workspace_controller.local_code_edit(
                        entries, edited_entries=edited_entries, focus_on_block=True
                    )
                )
                if entries and authorization is None:
                    raise _TrustedProvenanceReplayCancelled
                rebuilt = None
                files = FileReads()
                try:
                    if (
                        local.kind == "script"
                        and local.replay_primary_input is not None
                    ):
                        lineage = self._manager._lineage_controller
                        rebuilt = lineage._rebuild_script_provenance(
                            local,
                            target_node_uid=node.uid,
                            authorization=authorization,
                            files=files,
                        )
                        data = rebuilt.data
                        spec = rebuilt.provenance_spec
                    elif local.kind == "script":
                        input_names = tuple(
                            dict.fromkeys(
                                (
                                    *script_context_names,
                                    *current_output_names,
                                    *script_replay_source_input_names(local),
                                )
                            )
                        )
                        data = replay_script_provenance(
                            local,
                            dict.fromkeys(input_names, current_data),
                            files=files,
                            routine_source=(
                                self._manager._extensions.execution.routine_source
                            ),
                            extension_loader_executor=(
                                self._manager._extensions.replay_loader
                            ),
                            authorize=self._capability_authorizer(authorization),
                        )
                    else:
                        data = self._manager._lineage_controller._apply_provenance(
                            local,
                            current_data,
                            reason="paste these provenance steps",
                            authorization=authorization,
                        )
                    erlab.interactive.imagetool.slicer.ArraySlicer.preflight_array(data)
                except _TrustedProvenanceReplayCancelled:
                    raise
                except Exception as exc:
                    raise _ProvenanceReplayFailure(where, exc) from exc

                edit = _ValidatedProvenanceEdit(
                    node=node,
                    scope="display",
                    data=data,
                    spec=spec,
                    filter_operation=None,
                    files=files,
                    replay_result=rebuilt,
                    replay_source_data=replay_source_data,
                )
                self._publish_history((), (edit,), publication, approval)

    def can_delete_row(
        self,
        row: _ProvenanceDisplayRow | None,
    ) -> tuple[bool, str]:
        return self._can_delete_row(self._metadata_node(), row)

    def _can_delete_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode | None,
        row: _ProvenanceDisplayRow | None,
        *,
        passive: bool = False,
    ) -> tuple[bool, str]:
        if row is None or row.replay_ref is None:
            return False, "This row cannot be deleted."
        if row.replay_ref.kind != "operation":
            return False, "Only operation rows can be deleted."
        if not self._node_editable(node):
            return False, "Select an available ImageTool row to delete provenance."
        node = typing.cast("_ImageToolWrapper | _ManagedWindowNode", node)
        if self._source_child_parent_row(node, row):
            return False, "Delete the parent ImageTool row directly."
        if row.application_id is not None:
            return True, ""
        spec = self._display_spec_for_row(node, row, passive=passive)
        if spec is None:
            return False, "This row does not have replayable provenance."
        if spec._operation_for_ref(row.replay_ref) is None:
            return False, "This operation is not available."
        if spec.kind == "script":
            try:
                action_block = self._operation_action_block(
                    spec,
                    row.replay_ref,
                    action="delete",
                )
                if action_block is None:
                    return False, "This script row is not a replayable step."
                block_ref, _dialog_cls = action_block
                candidate = spec._replace_operation_range_ref(
                    row.replay_ref,
                    block_ref.start,
                    block_ref.stop,
                    (),
                )
            except (IndexError, ValueError):
                return False, "This script row is not a replayable step."
            if self._script_replay_unavailable_reason(node, candidate) is not None:
                return False, "Deleting this script step would make replay invalid."
        if spec.kind in {"full_data", "public_data", "selection"}:
            if row.scope == "source" and node.image_source_uid is not None:
                return True, ""
            return False, "This live row needs a parent source to replay."
        return True, ""

    @staticmethod
    def uses_code_editor(row: _ProvenanceDisplayRow) -> bool:
        operation = row.operation
        if isinstance(operation, ScriptCodeOperation):
            return True
        return (
            operation is not None
            and operation.group is None
            and not isinstance(
                operation,
                ShiftFromInputOperation
                | InterpolationOperation
                | InterpolationFromInputOperation
                | ConcatOperation
                | ExtensionRoutineOperation,
            )
            and _dialog_class_for_operation(operation) is None
        )

    def can_edit_row(
        self,
        row: _ProvenanceDisplayRow | None,
    ) -> tuple[bool, str]:
        return self._can_edit_row(self._metadata_node(), row)

    def _can_edit_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode | None,
        row: _ProvenanceDisplayRow | None,
        *,
        passive: bool = False,
    ) -> tuple[bool, str]:
        if row is None or row.edit_ref is None:
            return False, "This row does not support editing."
        if not self._node_editable(node):
            return False, "Select an available ImageTool row to edit provenance."
        node = typing.cast("_ImageToolWrapper | _ManagedWindowNode", node)
        if self._source_child_parent_row(node, row):
            return False, "Edit the parent ImageTool row directly."

        if row.edit_owner_uid is not None:
            owner = self._manager._tool_graph.nodes.get(row.edit_owner_uid)
            if owner is None:
                return False, "The input ImageTool that owns this operation is closed."
            return (
                False,
                f"Edit this operation in its input ImageTool, {owner.display_text}.",
            )

        spec = self._display_spec_for_row(node, row, passive=passive)
        if spec is None:
            return False, "This row does not have replayable provenance."
        if row.edit_ref.kind == "file_load":
            if spec.kind not in {"file", "script"} or spec.file_load_source is None:
                return False, "This row is not a file load step."
            replay_call = spec.file_load_source.replay_call
            if replay_call is None:
                return False, "This file load step cannot be replayed."
            if replay_call.kind == "extension_loader":
                status = self._manager._extensions.capability_status(
                    replay_call.target,
                    typing.cast("str", replay_call.source_hash),
                    "loader",
                    typing.cast("str", replay_call.capability_id),
                )
                if status != "ready":
                    return False, {
                        "disabled": "Enable this extension before you edit this load.",
                        "approval-required": (
                            "Review and enable this extension before you edit this "
                            "load."
                        ),
                        "missing-source": (
                            "Register the exact loader script before you edit this "
                            "load."
                        ),
                        "missing-capability": (
                            "The registered script does not provide this loader."
                        ),
                        "hash-mismatch": (
                            "The registered loader script changed after this load."
                        ),
                        "unsupported-api": (
                            "This loader uses an unsupported extension API version."
                        ),
                        "validation-failed": (
                            "The extension loader did not pass validation."
                        ),
                    }[status]
            return True, ""
        operation = spec._operation_for_ref(row.edit_ref)
        if operation is None:
            return False, "This operation is not available."
        bound_shift = isinstance(operation, ShiftFromInputOperation)
        if bound_shift and row.application_id is None:
            if spec.kind != "script" or row.edit_ref.operation_index is None:
                return False, "This bound shift step is not editable."
            if "shift" not in spec.steps[row.edit_ref.operation_index].input_bindings:
                return False, "This bound shift step has no shift input."
        bound_interpolation = isinstance(operation, InterpolationFromInputOperation)
        if bound_interpolation and row.application_id is None:
            if spec.kind != "script" or row.edit_ref.operation_index is None:
                return False, "This bound interpolation step is not editable."
            if "target" not in spec.steps[row.edit_ref.operation_index].input_bindings:
                return False, "This interpolation step has no target input."
        script_operation = (
            operation
            if isinstance(
                operation,
                ScriptCodeOperation,
            )
            else None
        )
        if script_operation is not None:
            if script_operation.code is None or not script_operation.copyable:
                return False, "This script step does not contain editable code."
            if spec.kind == "script":
                if (
                    self._operation_action_block(spec, row.edit_ref, action="edit")
                    is None
                ):
                    return (
                        False,
                        "No editor is available for this complete operation group.",
                    )
                return True, ""
        active_filter_ref = self._active_filter_ref(node, spec)
        if (
            row.application_id is None
            and spec.kind == "script"
            and (row.script_input_path or active_filter_ref != row.edit_ref)
        ):
            input_spec = spec._prefix_before_ref(row.edit_ref)
            if self._script_replay_unavailable_reason(node, input_spec) is not None:
                return False, "This script step cannot be replayed."
        if (
            spec.kind in {"full_data", "public_data", "selection"}
            and row.scope != "source"
            and active_filter_ref != row.edit_ref
            and not node.has_replay_source
        ):
            return False, "This live row needs a parent source to replay."
        if script_operation is not None:
            if self._operation_action_block(spec, row.edit_ref, action="edit") is None:
                return (
                    False,
                    "No editor is available for this complete operation group.",
                )
            return True, ""
        if isinstance(operation, ExtensionRoutineOperation):
            if self._operation_action_block(spec, row.edit_ref, action="edit") is None:
                return (
                    False,
                    "No editor is available for this complete operation group.",
                )
            descriptor, reason = self._extension_routine_edit_descriptor(operation)
            return descriptor is not None, reason
        if bound_shift or bound_interpolation:
            return True, ""
        if isinstance(operation, ConcatOperation):
            if self._operation_action_block(spec, row.edit_ref, action="edit") is None:
                return (
                    False,
                    "No editor is available for this complete operation group.",
                )
            return True, ""
        dialog_match = _dialog_match_for_operation_ref(spec, row.edit_ref)
        if dialog_match is None:
            if operation.group is None and not row.is_display_filter:
                return True, ""
            reason = _uneditable_operation_reason(operation)
            return False, reason or "No editing dialog is available for this step."
        if self._operation_action_block(spec, row.edit_ref, action="edit") is None:
            return False, "No editor is available for this complete operation group."
        return True, ""

    def _graph_revert_id(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
    ) -> str | None:
        """Route an earlier program through the same history change as Delete."""
        if row.application_id is not None:
            return row.application_id
        if row.revision_id is not None and row.on_primary_chain:
            start = self._manager._operations.graph.primary_history_input(node.uid)
            if start is not None and start.revision_id == row.revision_id:
                return start.revision_id
        return None

    def can_revert_row(
        self,
        row: _ProvenanceDisplayRow | None,
    ) -> tuple[bool, str]:
        return self._can_revert_row(self._metadata_node(), row)

    def _can_revert_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode | None,
        row: _ProvenanceDisplayRow | None,
        *,
        passive: bool = False,
    ) -> tuple[bool, str]:
        if row is None or row.replay_ref is None:
            return False, "This row is not replayable."
        if not self._node_editable(node):
            return False, "Select an available ImageTool row to revert provenance."
        node = typing.cast("_ImageToolWrapper | _ManagedWindowNode", node)
        if not row.on_primary_chain:
            return False, "Open or edit this input to change its history."
        if (revision := self._graph_revert_id(node, row)) is not None:
            # Checking a graph action must not bind its inputs to a legacy owner.
            graph = self._manager._operations.graph
            if revision in (
                graph.current_revision(node.uid),
                graph.display_filter_revision(node.uid),
            ):
                return False, "Already at this provenance step."
            group = graph.operation_group(node.uid, revision)
            if group and group[-1] != revision:
                return (
                    False,
                    "Revert is available from the final row in this operation group.",
                )
            return True, ""
        recorded = self._recorded_revision_for_row(node, row)
        if recorded is not None:
            current = self._root_display_spec_for_row(node, row, passive=True)
            restored = self._checkpoint_revert_candidate(node, row, recorded)
            if (
                recorded.revision_id == node.current_revision_id
                or _same_bound_provenance(restored.spec, current)
            ):
                return False, "Already at this provenance step."
            return True, ""
        if self._source_child_parent_row(node, row):
            return False, "Revert the parent ImageTool row directly."
        if row.replay_ref.kind == "script_input":
            return False, "Dependency input rows are not revert targets."
        spec = self._display_spec_for_row(node, row, passive=passive)
        if spec is None:
            return False, "This row does not have replayable provenance."
        if row.replay_ref.kind == "operation":
            action_block = self._operation_action_block(
                spec,
                row.replay_ref,
                action="revert",
            )
            if action_block is None:
                return False, "This row is not a replayable step."
            block_ref, _dialog_cls = action_block
            if (
                block_ref.stop - block_ref.start > 1
                and row.replay_ref.operation_index != block_ref.stop - 1
            ):
                return (
                    False,
                    "Revert is available from the final row in this operation group.",
                )
        try:
            candidate = spec._prefix_through_ref(row.replay_ref)
        except ValueError:
            if spec.kind == "script":
                return False, "This script row is not a replayable step."
            return False, "This row is not a replayable step."
        if candidate == spec and not row.script_input_path:
            return False, "Already at this provenance step."
        candidate = self._revert_candidate(node, row, candidate).spec
        if candidate.kind == "script":
            reason = self._script_replay_unavailable_reason(node, candidate)
            return reason is None, reason or ""
        if spec.kind in {"full_data", "public_data", "selection"}:
            if row.scope == "source" and node.image_source_uid is not None:
                return True, ""
            return False, "This live row needs a parent source to replay."
        return True, ""

    def _row_targets(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
    ) -> tuple[
        tuple[
            tuple[
                _ImageToolWrapper | _ManagedWindowNode,
                _ProvenanceDisplayRow,
            ],
            ...,
        ],
        str,
    ]:
        if not target_rows:
            return (), "Select one provenance step."
        targets: list[
            tuple[_ImageToolWrapper | _ManagedWindowNode, _ProvenanceDisplayRow]
        ] = []
        seen_uids: set[str] = set()
        for uid, row in target_rows:
            node = self._manager._tool_graph.nodes.get(uid)
            if node is None or uid in seen_uids:
                return (), "The selected ImageTools are no longer available."
            seen_uids.add(uid)
            targets.append((node, row))
        return tuple(targets), ""

    @staticmethod
    def _operation_comparison_key(
        operation: ToolProvenanceOperation,
    ) -> dict[str, object]:
        payload = operation.model_dump(mode="json")
        group = payload.get("group")
        if isinstance(group, dict):
            group = dict(group)
            group.pop("id", None)
            payload["group"] = group
        return payload

    def _operation_block_comparison_key(
        self,
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        block_ref: _ProvenanceOperationBlockRef | None = None,
    ) -> tuple[object, ...] | None:
        """Return one member's position and its complete block value."""
        if ref.operation_index is None:
            return None
        if block_ref is None:
            block_ref = spec._operation_block_ref(ref)
        if block_ref is None:
            return None
        return (
            ref.operation_index - block_ref.start,
            tuple(
                self._operation_comparison_key(operation)
                for operation in spec.operations[block_ref.start : block_ref.stop]
            ),
        )

    @staticmethod
    def _operation_action_block(
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        *,
        action: typing.Literal["edit", "revert", "delete"],
    ) -> tuple[_ProvenanceOperationBlockRef, object | None] | None:
        if ref.kind != "operation" or ref.operation_index is None:
            return None
        block_ref = spec._operation_block_ref(ref)
        if block_ref is None:
            return None
        dialog_cls: object | None = None
        if action == "edit":
            dialog_match = _dialog_match_for_operation_ref(spec, ref)
            if dialog_match is not None:
                dialog_cls = dialog_match.dialog_cls
            elif block_ref.stop - block_ref.start > 1:
                return None
        return block_ref, dialog_cls

    def _matching_operation_rows(
        self,
        targets: Sequence[
            tuple[_ImageToolWrapper | _ManagedWindowNode, _ProvenanceDisplayRow]
        ],
        *,
        action: typing.Literal["edit", "revert", "delete"],
    ) -> bool:
        comparison_keys: list[tuple[object, ...]] = []
        for node, row in targets:
            ref = row.edit_ref if action == "edit" else row.replay_ref
            if ref is None or ref.kind != "operation":
                return False
            spec = self._display_spec_for_row(node, row, passive=True)
            if spec is None or spec._operation_for_ref(ref) is None:
                return False
            action_block = self._operation_action_block(spec, ref, action=action)
            if action_block is None:
                return False
            block_ref, dialog_cls = action_block
            block_key = typing.cast(
                "tuple[object, ...]",
                self._operation_block_comparison_key(spec, ref, block_ref),
            )
            comparison_keys.append(
                (
                    row.scope,
                    row.script_input_path,
                    dialog_cls,
                    block_key,
                )
            )
        return all(key == comparison_keys[0] for key in comparison_keys[1:])

    def can_delete_rows(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
    ) -> tuple[bool, str]:
        return self._can_rows(target_rows, action="delete")

    def can_edit_rows(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
    ) -> tuple[bool, str]:
        return self._can_rows(target_rows, action="edit")

    def can_revert_rows(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
    ) -> tuple[bool, str]:
        return self._can_rows(target_rows, action="revert")

    def _can_rows(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
        *,
        action: typing.Literal["edit", "revert", "delete"],
    ) -> tuple[bool, str]:
        targets, reason = self._row_targets(target_rows)
        if not targets:
            return False, reason
        for node, row in targets:
            if action == "edit":
                available, reason = self._can_edit_row(
                    node, row, passive=len(targets) > 1
                )
            elif action == "revert":
                available, reason = self._can_revert_row(
                    node, row, passive=len(targets) > 1
                )
            else:
                available, reason = self._can_delete_row(
                    node, row, passive=len(targets) > 1
                )
            if not available:
                return False, reason
            if action == "edit" and len(targets) > 1:
                ref = row.edit_ref
                spec = self._display_spec_for_row(node, row, passive=True)
                if (
                    ref is not None
                    and spec is not None
                    and isinstance(
                        spec._operation_for_ref(ref), ShiftFromInputOperation
                    )
                ):
                    return False, "Edit one bound shift step at a time."
                if (
                    ref is not None
                    and spec is not None
                    and isinstance(
                        spec._operation_for_ref(ref),
                        InterpolationFromInputOperation,
                    )
                ):
                    return False, "Edit one bound interpolation step at a time."
        if len(targets) > 1 and not self._matching_operation_rows(
            targets,
            action=action,
        ):
            past_tense = {"edit": "edited", "revert": "reverted", "delete": "deleted"}
            return False, f"Only one shared operation row can be {past_tense[action]}."
        return True, ""

    def edit_row(
        self,
        row: _ProvenanceDisplayRow | None,
    ) -> None:
        editable, reason = self.can_edit_row(row)
        if not editable:
            self._show_unavailable(reason)
            return
        node = typing.cast(
            "_ImageToolWrapper | _ManagedWindowNode",
            self._metadata_node(),
        )
        row = typing.cast("_ProvenanceDisplayRow", row)
        ref = typing.cast(
            "_ProvenanceStepRef",
            row.edit_ref,
        )
        try:
            if ref.kind == "file_load":
                self._edit_file_load_row(node, row)
            else:
                # A lazy result can fail during installation, after the step has
                # returned. The edit is known even if the deferred task is not.
                with operation_context(f"The edit to {row.entry.label}"):
                    self._edit_operation_row(node, row)
        except _TrustedProvenanceReplayCancelled:
            return
        except Exception as exc:
            if self._handle_missing_source_file(
                node,
                row,
                title="Could Not Apply Provenance Edit",
                exc=exc,
            ):
                return
            self._show_failed("Could Not Apply Provenance Edit", exc)

    def edit_rows(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
    ) -> None:
        self._dispatch_rows(target_rows, action="edit")

    def revert_row(
        self,
        row: _ProvenanceDisplayRow | None,
    ) -> None:
        revertible, reason = self.can_revert_row(row)
        if not revertible:
            self._show_unavailable(reason)
            return
        if not self._confirm_revert():
            return

        node = typing.cast(
            "_ImageToolWrapper | _ManagedWindowNode",
            self._metadata_node(),
        )
        row = typing.cast("_ProvenanceDisplayRow", row)
        if (revision := self._graph_revert_id(node, row)) is not None:
            try:
                self._manager._operations.graph.change_history(
                    (HistoryChange(node.uid, revision, "revert"),)
                )
            except Exception as exc:
                self._show_failed("Could Not Revert Provenance Step", exc)
            return
        recorded = self._recorded_revision_for_row(node, row)
        if recorded is not None:
            try:
                sessions = self._row_sessions(((node.uid, row),))
                self._apply_candidates(
                    (self._checkpoint_revert_candidate(node, row, recorded),),
                    where="validating the provenance revert target",
                    sessions=sessions,
                )
            except _TrustedProvenanceReplayCancelled:
                return
            except Exception as exc:
                self._show_failed("Could Not Revert Provenance Step", exc)
            return
        ref = typing.cast(
            "_ProvenanceStepRef",
            row.replay_ref,
        )
        spec = self._display_spec_for_row(node, row)
        if spec is None:
            self._show_failed(
                "Could Not Revert Provenance Step",
                RuntimeError("No provenance spec is available"),
            )
            return
        repair_root_candidate: ToolProvenanceSpec | None = None
        try:
            candidate = self._revert_candidate(node, row, spec._prefix_through_ref(ref))
            repair_root_candidate = candidate.spec
            self._apply_candidates(
                (candidate,),
                where="validating the provenance revert target",
            )
        except _TrustedProvenanceReplayCancelled:
            return
        except Exception as exc:
            if self._handle_missing_source_file(
                node,
                row,
                title="Could Not Revert Provenance Step",
                exc=exc,
                repair_spec=repair_root_candidate,
            ):
                return
            self._show_failed("Could Not Revert Provenance Step", exc)

    def revert_rows(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
    ) -> None:
        self._dispatch_rows(target_rows, action="revert")

    def delete_row(
        self,
        row: _ProvenanceDisplayRow | None,
    ) -> None:
        deletable, reason = self.can_delete_row(row)
        if not deletable:
            self._show_unavailable(reason)
            return
        node = typing.cast(
            "_ImageToolWrapper | _ManagedWindowNode",
            self._metadata_node(),
        )
        row = typing.cast("_ProvenanceDisplayRow", row)
        ref = typing.cast(
            "_ProvenanceStepRef",
            row.replay_ref,
        )
        if row.application_id is not None:
            try:
                self._manager._operations.graph.change_history(
                    (HistoryChange(node.uid, row.application_id, "delete"),)
                )
            except Exception as exc:
                self._show_failed("Could Not Delete Provenance Step", exc)
            return
        spec = self._display_spec_for_row(node, row)
        if spec is None:
            self._show_failed(
                "Could Not Delete Provenance Step",
                RuntimeError("No provenance spec is available"),
            )
            return
        action_block = self._operation_action_block(
            spec,
            ref,
            action="delete",
        )
        if action_block is None:
            self._show_unavailable("The selected operation is not available.")
            return
        block_ref, _dialog_cls = action_block
        repair_root_candidate: ToolProvenanceSpec | None = None
        try:
            candidate = spec._replace_operation_range_ref(
                ref,
                block_ref.start,
                block_ref.stop,
                (),
            )
            repair_root_candidate = self._root_candidate_for_row(node, row, candidate)
            self._validate_and_replace(
                node,
                row.scope,
                repair_root_candidate,
                where="validating the provenance delete target",
            )
        except _TrustedProvenanceReplayCancelled:
            return
        except Exception as exc:
            if self._handle_missing_source_file(
                node,
                row,
                title="Could Not Delete Provenance Step",
                exc=exc,
                repair_spec=repair_root_candidate,
            ):
                return
            self._show_failed("Could Not Delete Provenance Step", exc)

    def delete_rows(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
    ) -> None:
        self._dispatch_rows(target_rows, action="delete")

    def _dispatch_rows(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
        *,
        action: typing.Literal["edit", "revert", "delete"],
    ) -> None:
        if len(target_rows) <= 1:
            row = target_rows[0][1] if target_rows else None
            {
                "edit": self.edit_row,
                "revert": self.revert_row,
                "delete": self.delete_row,
            }[action](row)
            return
        available, reason = self._can_rows(target_rows, action=action)
        if not available:
            self._show_unavailable(reason)
            return
        self._apply_multiple_rows(target_rows, action=action)

    def _row_sessions(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
    ) -> tuple[_ProvenanceRowSession, ...]:
        targets, reason = self._row_targets(target_rows)
        if not targets:
            raise RuntimeError(reason)
        sessions: list[_ProvenanceRowSession] = []
        for node, row in targets:
            root_spec = self._root_display_spec_for_row(node, row, passive=True)
            if root_spec is None:
                raise RuntimeError(
                    f"No provenance spec is available for {node.display_text}."
                )
            parent_snapshot_token = None
            if row.scope == "source":
                if node.image_source_uid is None:
                    raise RuntimeError(
                        f"{node.display_text} does not have a parent ImageTool."
                    )
                parent_snapshot_token = node.image_source().snapshot_token
            sessions.append(
                _ProvenanceRowSession(
                    node=node,
                    row=row,
                    root_spec=root_spec,
                    provenance_revision=node.provenance_revision,
                    node_snapshot_token=node.snapshot_token,
                    parent_snapshot_token=parent_snapshot_token,
                    dependency_snapshot_tokens=self._dependency_snapshot_tokens(
                        root_spec
                    ),
                )
            )
        return tuple(sessions)

    def _selected_imagetool_uids(self) -> tuple[str, ...]:
        try:
            uids = [
                self._manager._node_for_target(target).uid
                for target in self._manager._selected_imagetool_targets()
            ]
        except (KeyError, IndexError):
            return ()
        return tuple(uids)

    def _row_sessions_current(
        self,
        sessions: Sequence[_ProvenanceRowSession],
    ) -> str:
        if len(sessions) == 1:
            selection_changed = self._metadata_node() is not sessions[0].node
        else:
            selected_uids = self._selected_imagetool_uids()
            session_uids = tuple(session.node.uid for session in sessions)
            selection_changed = len(selected_uids) != len(session_uids) or frozenset(
                selected_uids
            ) != frozenset(session_uids)
        if selection_changed:
            return "The ImageTool selection changed while the dialog was open."

        for session in sessions:
            node = session.node
            if self._manager._tool_graph.nodes.get(
                node.uid
            ) is not node or not self._node_editable(node):
                return "A selected ImageTool is no longer available."
            if node.provenance_revision != session.provenance_revision:
                return "Provenance changed while the dialog was open."
            root_spec = self._root_display_spec_for_row(
                node,
                session.row,
                passive=True,
            )
            if root_spec != session.root_spec:
                return "Provenance changed while the dialog was open."
            if node.snapshot_token != session.node_snapshot_token:
                return "ImageTool data changed while the dialog was open."
            if session.row.scope == "source":
                if node.image_source_uid is None:
                    return "A parent ImageTool is no longer available."
                parent = node.image_source()
                if parent.snapshot_token != session.parent_snapshot_token:
                    return "Parent ImageTool data changed while the dialog was open."
            if (
                self._dependency_snapshot_tokens(root_spec)
                != session.dependency_snapshot_tokens
            ):
                return "A provenance input changed while the dialog was open."
            display_spec = self._session_display_spec(session)
            if display_spec is None:
                return "A selected provenance row is no longer available."
            for ref in (session.row.edit_ref, session.row.replay_ref):
                if (
                    ref is not None
                    and ref.kind == "operation"
                    and display_spec._operation_for_ref(ref) is None
                ):
                    return "A selected provenance row is no longer available."
        return ""

    def _session_display_spec(
        self,
        session: _ProvenanceRowSession,
    ) -> ToolProvenanceSpec | None:
        if not session.row.script_input_path:
            return session.root_spec
        return self._script_input_path_spec(
            session.root_spec,
            session.row.script_input_path,
        )

    def _session_root_candidate(
        self,
        session: _ProvenanceRowSession,
        candidate: ToolProvenanceSpec,
    ) -> ToolProvenanceSpec:
        if not session.row.script_input_path:
            return candidate
        return self._replace_script_input_path_spec(
            session.root_spec,
            session.row.script_input_path,
            candidate,
        )

    def _row_candidates(
        self,
        sessions: Sequence[_ProvenanceRowSession],
        *,
        action: typing.Literal["edit", "revert", "delete"],
        replacements: Sequence[ToolProvenanceOperation] = (),
    ) -> list[_ProvenanceCandidate]:
        candidates: list[_ProvenanceCandidate] = []
        for session in sessions:
            node = session.node
            if (
                action == "revert"
                and (record := self._recorded_revision_for_row(node, session.row))
                is not None
            ):
                candidates.append(
                    self._checkpoint_revert_candidate(node, session.row, record)
                )
                continue
            spec = typing.cast(
                "ToolProvenanceSpec", self._session_display_spec(session)
            )
            ref = typing.cast(
                "_ProvenanceStepRef",
                session.row.edit_ref if action == "edit" else session.row.replay_ref,
            )
            active_filter_ref = None
            if action == "revert":
                candidates.append(
                    self._revert_candidate(
                        node, session.row, spec._prefix_through_ref(ref)
                    )
                )
                continue
            if action == "delete":
                block_ref, _dialog_cls = typing.cast(
                    "tuple[_ProvenanceOperationBlockRef, object | None]",
                    self._operation_action_block(spec, ref, action=action),
                )
                candidate = spec._replace_operation_range_ref(
                    ref,
                    block_ref.start,
                    block_ref.stop,
                    (),
                )
            else:
                block_ref, _dialog_cls = typing.cast(
                    "tuple[_ProvenanceOperationBlockRef, object | None]",
                    self._operation_action_block(spec, ref, action=action),
                )
                target_replacements = restamp_operation_groups(replacements)
                candidate = spec._for_operation_edit(ref)._replace_operation_range_ref(
                    ref,
                    block_ref.start,
                    block_ref.stop,
                    target_replacements,
                )
                if (
                    not session.row.script_input_path
                    and self._active_filter_ref(node, spec) == ref
                ):
                    active_filter_ref = ref
            candidates.append(
                _ProvenanceCandidate(
                    node=node,
                    scope=session.row.scope,
                    spec=self._session_root_candidate(session, candidate),
                    active_filter_ref=active_filter_ref,
                )
            )
        return candidates

    def _apply_multiple_rows(
        self,
        target_rows: Sequence[tuple[str, _ProvenanceDisplayRow]],
        *,
        action: typing.Literal["edit", "revert", "delete"],
    ) -> None:
        title = (
            "Could Not Apply Provenance Edit"
            if action == "edit"
            else f"Could Not {action.title()} Provenance Step"
        )
        try:
            sessions = self._row_sessions(target_rows)
            replacements: Sequence[ToolProvenanceOperation] = ()
            if action == "edit":
                edited = self._edited_multiple_row_operations(
                    sessions[0].node,
                    sessions[0].row,
                )
                if edited is None:
                    return
                replacements = edited
            elif not (
                self._confirm_revert()
                if action == "revert"
                else self._confirm_delete_multiple()
            ):
                return
            stale_reason = self._row_sessions_current(sessions)
            if stale_reason:
                self._show_unavailable(stale_reason)
                return
            native_changes = []
            legacy = []
            for session in sessions:
                revision = (
                    self._graph_revert_id(session.node, session.row)
                    if action == "revert"
                    else session.row.application_id
                )
                if revision is None:
                    legacy.append(session)
                elif action == "edit":
                    change = self._manager._operations.graph.operation_change(
                        session.node.uid,
                        revision,
                        restamp_operation_groups(replacements),
                    )
                    if change is None:
                        legacy.append(session)
                    else:
                        native_changes.append(change)
                else:
                    native_changes.append(
                        HistoryChange(session.node.uid, revision, action)
                    )
            candidates = self._row_candidates(
                legacy,
                action=action,
                replacements=replacements,
            )
            self._apply_candidates(
                candidates,
                where=(
                    "validating the edited provenance step"
                    if action == "edit"
                    else f"validating the provenance {action} target"
                ),
                sessions=sessions,
                native_changes=native_changes,
            )
        except _TrustedProvenanceReplayCancelled:
            return
        except Exception as exc:
            self._show_failed(title, exc)

    def _apply_candidates(
        self,
        candidates: Sequence[_ProvenanceCandidate],
        *,
        where: str,
        sessions: Sequence[_ProvenanceRowSession] = (),
        native_changes: Sequence[HistoryChange] = (),
    ) -> None:
        with (
            self._manager._extensions.execution.capture_replay_sources()
        ) as publication:
            entry_groups = tuple(
                (
                    self._provenance_code_entries(
                        candidate.spec,
                        node=candidate.node,
                        scope=candidate.scope,
                        resolve_inputs=True,
                        prefer_recorded_revisions=True,
                    ),
                    (),
                )
                if candidate.restored_input_revision is not None
                else self._provenance_local_edit_entries(
                    candidate.node, candidate.scope, candidate.spec
                )
                for candidate in candidates
                if candidate.recorded_revision is None
            )
            restored_entries = self._approved_recorded_revision_entries(candidates)
            entries = (
                *(entry for group, _edited in entry_groups for entry in group),
                *restored_entries,
            )
            edited_entries = (
                tuple(entry for _group, edited in entry_groups for entry in edited)
                + restored_entries
            )
            with contextlib.ExitStack() as approval:
                authorization = approval.enter_context(
                    self._manager._workspace_controller.local_code_edit(
                        entries, edited_entries=edited_entries, focus_on_block=True
                    )
                )
                if entries and authorization is None:
                    raise _TrustedProvenanceReplayCancelled
                edits = []
                for candidate in candidates:
                    record = candidate.recorded_revision
                    if record is not None:
                        data = self._manager._provenance_revisions.resolve_data(
                            record.revision_id
                        )
                        erlab.interactive.imagetool.slicer.ArraySlicer.preflight_array(
                            data
                        )
                        edits.append(
                            _ValidatedProvenanceEdit(
                                node=candidate.node,
                                scope=candidate.scope,
                                data=data,
                                spec=candidate.spec,
                                filter_operation=None,
                                recorded_revision=record,
                            )
                        )
                        continue
                    edits.append(
                        self._validated_edit(
                            candidate.node,
                            candidate.scope,
                            candidate.spec,
                            where=(
                                f"{where} for {candidate.node.display_text}"
                                if len(candidates) > 1
                                else where
                            ),
                            authorization=authorization,
                            retain_active_filter=candidate.retain_active_filter,
                            active_filter_ref=candidate.active_filter_ref,
                        )
                    )
                if sessions and (stale_reason := self._row_sessions_current(sessions)):
                    self._show_unavailable(stale_reason)
                    raise _TrustedProvenanceReplayCancelled
                self._publish_history(native_changes, edits, publication, approval)
        if sessions:
            self._manager._sigDataReplaced.emit()

    def _publish_history(
        self,
        changes: Sequence[HistoryChange],
        edits: Sequence[_ValidatedProvenanceEdit],
        publication: _ReplaySourceCapture,
        approval: contextlib.ExitStack,
    ) -> None:
        publication.require_current_for_publication()
        files = FileReads()
        for edit in edits:
            files.include(edit.files)
        with (
            self._manager._workspace_controller.defer_saves(),
            self._manager._workspace_ui_refresh_context(),
            contextlib.ExitStack() as observations,
        ):
            operations = self._manager._operations
            for edit in edits:
                bindings = script_input_declarations(
                    edit.spec.replay_inputs,
                    input_provenance_resolver=operations.revisions.input_producer,
                )
                operations.observe_inputs(
                    operations.graph.resolve_inputs(bindings), observations
                )
            operations.edit_steps(
                changes,
                files=files,
                install_peers=self._install_history_peers(edits, approval, publication),
            )
            observations.pop_all()
            publication.publish()

    @contextlib.contextmanager
    def _install_history_peers(
        self,
        edits: Sequence[_ValidatedProvenanceEdit],
        approval: contextlib.ExitStack,
        publication: _ReplaySourceCapture,
    ) -> typing.Iterator[Installation]:
        """Keep every window reversible through workspace and extension review."""
        installed: dict[str, str] = {}
        checkpoints = []
        bindings: list[Callable[[], None]] = []
        views: list[Callable[[], None]] = []
        operations = self._manager._operations
        workspace = self._manager._workspace_controller

        def review() -> None:
            publication.require_current_for_publication()
            # Finalizing the manifest can outlast a file version. Keep approval
            # reversible until the graph has checked all reads again.
            rollback.callback(
                workspace._set_workspace_code_trust,
                self._manager._workspace_state.code_trust,
            )
            approval.close()

        def bind_peers() -> None:
            for bind in bindings:
                bind()
            for uid in installed:
                notify_after_commit(self._manager._mark_node_data_dirty, uid)

        def publish() -> None:
            for deliver in views:
                notify_after_commit(deliver)
            for edit in edits:
                node = edit.node
                if node.snapshot_token != installed[node.uid]:
                    continue
                notify_after_commit(node._publish_snapshot_token, defer_refresh=True)
                notify_after_commit(self._manager._update_info, uid=node.uid)

        with (
            operations.installing_entries(edit.node.uid for edit in edits),
            contextlib.ExitStack() as signals,
            contextlib.ExitStack() as rollback,
        ):
            revisions = rollback.enter_context(contextlib.ExitStack())
            for edit in edits:
                if (
                    not edit.node.materialize_pending_workspace_payload()
                    or edit.node.imagetool is None
                ):
                    raise RuntimeError(
                        "Could not read this ImageTool from the workspace."
                    )
                views.append(
                    signals.enter_context(edit.node._stage_data_installation(rollback))
                )
                selected = self._apply_validated_edit(edit, installation=revisions)
                checkpoint, bind = operations.history_checkpoint(
                    edit.node, revisions, selected
                )
                checkpoints.append(checkpoint)
                bindings.append(bind)
                installed[edit.node.uid] = edit.node.snapshot_token
            yield Installation(tuple(checkpoints), review, bind_peers, publish)
            rollback.pop_all()

    def _approved_recorded_revision_entries(
        self, candidates: Sequence[_ProvenanceCandidate]
    ) -> tuple[CodeTrustEntry, ...]:
        """Carry prior approval from a checkpoint to its owning recipe location."""
        entries: list[CodeTrustEntry] = []
        for candidate in candidates:
            bound = candidate.recorded_revision or candidate.restored_input_revision
            if bound is None:
                continue
            previous = self._manager._workspace_state.code_trust
            approved = set()
            owner = self._manager._provenance_revisions.program_owner(bound.revision_id)
            for entry in provenance_code_trust_entries(
                bound.revision.provenance_spec,
                location_prefix=f"revisions/{owner}/provenance",
            ):
                _trust, capability = issue_complete_execution_capability(
                    previous, (entry,)
                )
                if capability is not None:
                    approved.add(entry.execution_identity())
            entries.extend(
                entry
                for entry in self._provenance_code_entries(
                    candidate.spec,
                    node=candidate.node,
                    scope=candidate.scope,
                )
                if entry.execution_identity() in approved
            )
            if candidate.restored_input_revision is not None:
                runtime = self._provenance_code_entries(
                    candidate.spec,
                    node=candidate.node,
                    scope=candidate.scope,
                    resolve_inputs=True,
                    prefer_recorded_revisions=True,
                )
                current = (
                    candidate.node.displayed_source_spec
                    if candidate.scope == "source"
                    else candidate.node.displayed_provenance_spec
                )
                approved_runtime = set()
                for entry in self._provenance_code_entries(
                    current, node=candidate.node, scope=candidate.scope
                ):
                    _trust, capability = issue_complete_execution_capability(
                        previous, (entry,)
                    )
                    if capability is not None:
                        approved_runtime.add(entry.execution_identity())
                entries.extend(
                    entry
                    for entry in runtime
                    if entry.execution_identity() in approved_runtime
                )
        return tuple(entries)

    def _confirm_delete_multiple(self) -> bool:
        msg_box = QtWidgets.QMessageBox(self._manager)
        msg_box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        msg_box.setWindowTitle("Delete Provenance")
        msg_box.setText("Delete this provenance step from the selected ImageTools?")
        msg_box.setInformativeText(
            "The selected operation or operation group will be removed from every "
            "selected ImageTool."
        )
        msg_box.setStandardButtons(
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.Cancel
        )
        msg_box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        return msg_box.exec() == QtWidgets.QMessageBox.StandardButton.Yes

    def _metadata_node(self) -> _ImageToolWrapper | _ManagedWindowNode | None:
        uid = self._manager._metadata_node_uid
        if uid is None:
            return None
        return self._manager._tool_graph.nodes.get(uid)

    def _paste_target_nodes(self) -> list[_ImageToolWrapper | _ManagedWindowNode]:
        selected_targets = self._manager._selected_imagetool_targets()
        if selected_targets:
            nodes: list[_ImageToolWrapper | _ManagedWindowNode] = []
            seen_uids: set[str] = set()
            for target in selected_targets:
                try:
                    node = self._manager._node_for_target(target)
                except (KeyError, IndexError):
                    continue
                if node.uid in seen_uids or not self._node_editable(node):
                    continue
                seen_uids.add(node.uid)
                nodes.append(node)
            return nodes

        node = self._metadata_node()
        if not self._node_editable(node):
            return []
        return [typing.cast("_ImageToolWrapper | _ManagedWindowNode", node)]

    @staticmethod
    def _node_editable(
        node: _ImageToolWrapper | _ManagedWindowNode | None,
    ) -> bool:
        return (
            node is not None
            and node.is_imagetool
            and (
                node.imagetool is not None
                or node.pending_workspace_memory_payload is not None
            )
        )

    @staticmethod
    def _source_child_parent_row(
        node: _ImageToolWrapper | _ManagedWindowNode | None,
        row: _ProvenanceDisplayRow,
    ) -> bool:
        return (
            node is not None
            and node.source_spec is not None
            and node.image_source_uid is not None
            and row.scope == "display"
        )

    def _root_display_spec_for_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        *,
        passive: bool = False,
    ) -> ToolProvenanceSpec | None:
        if row.scope == "source":
            return node.displayed_source_spec
        return self._manager._operations.history_spec(node, passive=passive)

    def _display_spec_for_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        *,
        passive: bool = False,
    ) -> ToolProvenanceSpec | None:
        operations = self._manager._operations
        if (
            row.block_revision is not None
            and operations.current_history(node) is not None
        ):
            return operations.revisions.recorded_spec(row.block_revision)
        spec = self._root_display_spec_for_row(node, row, passive=passive)
        if spec is None or not row.script_input_path:
            return spec
        return self._script_input_path_spec(spec, row.script_input_path)

    def _script_input_path_spec(
        self,
        spec: ToolProvenanceSpec,
        path: tuple[int, ...],
        *,
        input_history: (
            Callable[[ScriptInput], ToolProvenanceSpec | None] | None
        ) = None,
    ) -> ToolProvenanceSpec | None:
        if input_history is None:
            input_history = self._manager._provenance_revisions.input_history
        current = spec
        for index in path:
            if index < 0 or index >= len(current.replay_inputs):
                return None
            nested = input_history(current.replay_inputs[index])
            if nested is None:
                return None
            current = nested
        return current

    def _root_candidate_for_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        candidate: ToolProvenanceSpec,
    ) -> ToolProvenanceSpec:
        if not row.script_input_path:
            return candidate
        root = self._root_display_spec_for_row(node, row)
        if root is None:
            raise RuntimeError("No root provenance spec is available")
        return self._replace_script_input_path_spec(
            root,
            row.script_input_path,
            candidate,
        )

    def _replace_script_input_path_spec(
        self,
        spec: ToolProvenanceSpec,
        path: tuple[int, ...],
        replacement: ToolProvenanceSpec,
    ) -> ToolProvenanceSpec:
        if not path:
            return replacement
        index = path[0]
        if index < 0 or index >= len(spec.replay_inputs):
            raise IndexError("Script input provenance path is not available")
        script_input = spec.replay_inputs[index]
        nested = self._manager._provenance_revisions.input_history(script_input)
        if nested is None:
            raise RuntimeError("Script input does not have replayable provenance")
        replaced = self._replace_script_input_path_spec(
            nested,
            path[1:],
            replacement,
        )
        script_inputs = list(spec.replay_inputs)
        script_inputs[index] = script_input.model_copy(
            update={
                "node_uid": None,
                "node_snapshot_token": None,
                "revision_id": None,
                "resolved_revision_id": None,
                "source_spec": None,
                "fallback_role": "raw",
                "provenance_spec": replaced.model_dump(mode="json"),
            }
        )
        return spec.with_replay_inputs(script_inputs)

    def _replace_file_load_target_spec(
        self,
        root: ToolProvenanceSpec,
        target: _FileLoadBatchPeer,
        replacement: ToolProvenanceSpec,
    ) -> ToolProvenanceSpec:
        if target.spec.kind == "script" and replacement.kind != "script":
            replacement = _replace_file_load_fields(target.spec, replacement)
        if not target.script_input_path:
            return replacement
        return self._replace_script_input_path_spec(
            root,
            target.script_input_path,
            replacement,
        )

    @staticmethod
    def _recorded_file_load_target(
        node: _ImageToolWrapper | _ManagedWindowNode, revision: DataRevision
    ) -> _FileLoadBatchPeer:
        file = revision.producer
        if not isinstance(file, FileLoad):
            raise TypeError("The recorded revision is not a file load")
        path = pathlib.Path(file.source.path)
        spec = _describe_file_load(file)
        load_source = spec.file_load_source
        if load_source is None:
            raise RuntimeError("The recorded file load is not available")
        return _FileLoadBatchPeer(
            node=node,
            scope="display",
            spec=spec,
            original_path=path,
            loader_summary=_loader_summary(load_source),
            revision_id=revision.revision_id,
        )

    def _file_load_targets(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        spec: ToolProvenanceSpec | None,
    ) -> tuple[_FileLoadBatchPeer, ...]:
        graph = self._manager._operations.graph
        if graph.has_recipe(node.uid):
            return tuple(
                self._recorded_file_load_target(node, revision)
                for revision in graph.owned_file_loads(node.uid)
            )
        targets: list[_FileLoadBatchPeer] = []
        self._append_file_load_targets(
            targets,
            node,
            scope,
            spec,
            script_input_path=(),
            display_label=node.display_text,
        )
        return tuple(targets)

    def _append_file_load_targets(
        self,
        targets: list[_FileLoadBatchPeer],
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        spec: ToolProvenanceSpec | None,
        *,
        script_input_path: tuple[int, ...],
        display_label: str,
    ) -> None:
        if spec is None:
            return
        if spec.kind in {"file", "script"} and spec.file_load_source is not None:
            load_source = spec.file_load_source
            targets.append(
                _FileLoadBatchPeer(
                    node=node,
                    scope=scope,
                    spec=spec,
                    original_path=pathlib.Path(load_source.path).expanduser(),
                    loader_summary=_loader_summary(load_source),
                    script_input_path=script_input_path,
                    display_label=display_label,
                )
            )
            if spec.kind != "script":
                return
        if spec.kind != "script":
            return
        for index, script_input in enumerate(spec.replay_inputs):
            nested = self._manager._provenance_revisions.input_history(script_input)
            self._append_file_load_targets(
                targets,
                node,
                scope,
                nested,
                script_input_path=(*script_input_path, index),
                display_label=f"{display_label}: {script_input.label}",
            )

    def _file_load_target_for_path(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        spec: ToolProvenanceSpec | None,
        path: pathlib.Path,
    ) -> _FileLoadBatchPeer | None:
        target_path = _normalized_path(path)
        matches = [
            target
            for target in self._file_load_targets(node, scope, spec)
            if _normalized_path(target.original_path) == target_path
        ]
        if matches and (matches[0].revision_id is None or len(matches) == 1):
            return matches[0]
        return None

    def _missing_file_load_repair_peers(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        root_spec: ToolProvenanceSpec | None,
        focused: _FileLoadBatchPeer,
    ) -> tuple[_FileLoadBatchPeer, ...]:
        peers: list[_FileLoadBatchPeer] = []
        for target in self._file_load_targets(node, scope, root_spec):
            if target.target_id == focused.target_id or not target.script_input_path:
                continue
            load_source = target.spec.file_load_source
            replay_call = None if load_source is None else load_source.replay_call
            if load_source is None or replay_call is None:
                continue
            if pathlib.Path(load_source.path).expanduser().exists():
                continue
            peers.append(dataclasses.replace(target, preserve_loader=True))
        return tuple(peers)

    @staticmethod
    def _root_spec_for_batch_peer(
        peer: _FileLoadBatchPeer,
    ) -> ToolProvenanceSpec:
        root = (
            peer.node.displayed_source_spec
            if peer.scope == "source"
            else peer.node.displayed_provenance_spec
        )
        if root is None:
            raise RuntimeError("Matching file load has no root provenance")
        return root

    def _native_file_load_source_edit_target(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        path: pathlib.Path,
    ) -> tuple[_FileLoadBatchPeer | None, str]:
        graph = self._manager._operations.graph
        used = {
            revision.revision_id
            for revision in graph.recorded_lineage(graph.current_revision(node.uid))
        }
        target_path = _normalized_path(path)
        pending = [node.uid]
        visited = set()
        matched: tuple[_ImageToolWrapper | _ManagedWindowNode, DataRevision] | None = (
            None
        )
        while pending:
            uid = pending.pop()
            if uid in visited or uid not in graph:
                continue
            visited.add(uid)
            pending.extend(graph.followed_entries(uid))
            owner = self._manager._tool_graph.nodes.get(uid)
            if owner is None or not self._node_editable(owner):
                continue
            for revision in graph.owned_file_loads(uid):
                file = revision.producer
                if (
                    not isinstance(file, FileLoad)
                    or revision.revision_id not in used
                    or _normalized_path(pathlib.Path(file.source.path)) != target_path
                ):
                    continue
                if matched is not None:
                    return None, "Select an individual file load in History."
                matched = owner, revision
        if matched is None:
            return None, "This source was not recorded as an editable file-load step."
        return (
            self._recorded_file_load_target(*matched),
            "Select the current source file and update the recorded file-load step.",
        )

    def _file_load_source_edit_target(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        path: pathlib.Path,
    ) -> tuple[
        _ImageToolWrapper | _ManagedWindowNode | None,
        typing.Literal["display", "source"] | None,
        _FileLoadBatchPeer | None,
        str,
    ]:
        if self._manager._operations.graph.has_recipe(node.uid):
            target, reason = self._native_file_load_source_edit_target(node, path)
            if target is not None:
                return target.node, target.scope, target, reason
            return None, None, None, reason
        source_bound = (
            node.source_spec is not None and node.image_source_uid is not None
        )
        candidates: tuple[
            tuple[
                typing.Literal["display", "source"],
                ToolProvenanceSpec | None,
            ],
            ...,
        ] = (
            (("source", node.displayed_source_spec),)
            if source_bound
            else (("display", node.displayed_provenance_spec),)
        )

        for scope, spec in candidates:
            target = self._file_load_target_for_path(node, scope, spec, path)
            if target is None:
                continue
            load_source = target.spec.file_load_source
            if load_source is None:
                continue
            if load_source.replay_call is None:
                return None, None, None, "This file load step cannot be replayed."
            return (
                node,
                target.scope,
                target,
                "Select the current source file and update the recorded "
                "file-load step.",
            )
        if source_bound:
            parent = node.image_source()
            parent_node, parent_scope, parent_spec, parent_reason = (
                self._file_load_source_edit_target(parent, path)
            )
            if parent_node is not None and parent_scope is not None:
                return parent_node, parent_scope, parent_spec, parent_reason
            return None, None, None, parent_reason
        return (
            None,
            None,
            None,
            "This source was not recorded as an editable file-load step.",
        )

    def can_edit_file_load_source(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        path: pathlib.Path,
    ) -> tuple[bool, str]:
        if not self._node_editable(node):
            return False, "This ImageTool is not available for editing."
        _node, _scope, target, reason = self._file_load_source_edit_target(node, path)
        return target is not None, reason

    def edit_file_load_source(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        path: pathlib.Path,
    ) -> None:
        if not self._node_editable(node):
            self._show_unavailable("This ImageTool is not available for editing.")
            return
        edit_node, scope, target, reason = self._file_load_source_edit_target(
            node, path
        )
        if edit_node is None or scope is None or target is None:
            self._show_unavailable(reason)
            return
        row = (
            None
            if not target.script_input_path
            else _ProvenanceDisplayRow(
                DerivationEntry("File load", None),
                scope=scope,
                script_input_path=target.script_input_path,
            )
        )
        try:
            self._edit_file_load_spec(
                edit_node,
                scope,
                target.spec,
                where="validating the edited file-load provenance",
                row=row,
                file_revision=target.revision_id,
                batch_peers=self._file_load_batch_peers(
                    edit_node, target.spec, row=row
                ),
            )
        except Exception as exc:
            if isinstance(exc, _ProvenanceReplayFailure):
                missing = exc.missing_source_file
            else:
                missing = (
                    exc if isinstance(exc, _MissingProvenanceSourceFileError) else None
                )
            if missing is not None:
                self._show_missing_source_file(
                    "Could Not Update Source File",
                    exc,
                    missing,
                    can_edit=False,
                )
                return
            self._show_failed("Could Not Update Source File", exc)

    def _edit_file_load_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
    ) -> None:
        file_revision = row.application_id
        if file_revision is None:
            spec = self._display_spec_for_row(node, row)
        else:
            graph = self._manager._operations.graph
            file = graph.revision(file_revision).producer
            if not isinstance(file, FileLoad):
                raise RuntimeError("Selected row is not a recorded file load step")
            spec = _describe_file_load(file)
        if (
            spec is None
            or spec.kind not in {"file", "script"}
            or spec.file_load_source is None
        ):
            raise RuntimeError("Selected row is not a file load step")
        self._edit_file_load_spec(
            node,
            row.scope,
            spec,
            where="validating the edited file-load provenance",
            row=row,
            file_revision=file_revision,
            batch_peers=(
                self._file_load_batch_peers(node, spec, row=row)
                if file_revision is None and row.script_input_path
                else self._file_load_batch_peers(node, spec)
            ),
        )

    def _file_load_change(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        revision_id: str,
        candidate: ToolProvenanceSpec,
    ) -> HistoryChange | None:
        source = candidate.file_load_source
        if source is None or source.replay_call is None:
            raise RuntimeError("Selected loader cannot be replayed")
        call = source.replay_call
        target = call.target.replace(":", ".")
        if call.kind != "callable" or target not in _file_loaders_for_selection(
            call.selection
        ):
            raise ValueError("The selected loader cannot replay this file selection.")
        return self._manager._operations.graph.file_load_change(
            node.uid, revision_id, source.path, call
        )

    def _edit_file_load_spec(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        spec: ToolProvenanceSpec,
        *,
        where: str,
        row: _ProvenanceDisplayRow | None = None,
        file_revision: str | None = None,
        batch_peers: Sequence[_FileLoadBatchPeer] = (),
        batch_apply_default: bool = False,
        checked_batch_peer_ids: frozenset[str] | None = None,
        root_spec: ToolProvenanceSpec | None = None,
    ) -> None:
        if spec.kind not in {"file", "script"} or spec.file_load_source is None:
            raise RuntimeError("Selected provenance does not have a file load step")
        graph = self._manager._operations.graph
        native_displays = {
            peer.node.uid: graph.current_revision(peer.node.uid)
            for peer in batch_peers
            if peer.revision_id is not None
        }
        if file_revision is not None:
            native_displays[node.uid] = graph.current_revision(node.uid)
        try:
            dialog = _FileLoadEditDialog(
                spec.file_load_source,
                self._manager,
                graph_load=file_revision is not None,
                batch_peers=batch_peers,
                batch_apply_default=batch_apply_default,
                checked_batch_peer_ids=checked_batch_peer_ids,
                # Graph edits never use extension loaders. Do not read extension
                # scripts while the user types a replacement path.
                file_loaders=(
                    None
                    if file_revision is not None
                    else self._manager._available_file_loaders
                ),
            )
        except _FileLoaderUnavailableError as exc:
            self._show_unavailable(str(exc))
            return
        if dialog.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        while True:
            with (
                self._manager._extensions.execution.capture_replay_sources()
            ) as publication:
                candidate = dialog.provenance_spec(
                    active_name=_file_load_edit_active_name(spec),
                    replay_steps=() if spec.kind == "script" else spec.steps,
                )
                if spec.kind == "script":
                    candidate = _replace_file_load_fields(spec, candidate)
                native_changes: list[HistoryChange] = []
                if file_revision is not None:
                    if (
                        change := self._file_load_change(node, file_revision, candidate)
                    ) is not None:
                        native_changes.append(change)
                    edit_candidate = None
                elif row is None:
                    edit_candidate = candidate
                elif root_spec is None:
                    edit_candidate = self._root_candidate_for_row(node, row, candidate)
                else:
                    edit_candidate = self._replace_script_input_path_spec(
                        root_spec,
                        row.script_input_path,
                        candidate,
                    )

                focused_change_count = len(native_changes)
                peer_edits = [
                    (peer, dialog.peer_provenance_spec(peer))
                    for peer in dialog.selected_batch_peers()
                ]
                deferred_peer_edits: list[
                    tuple[
                        _FileLoadBatchPeer,
                        ToolProvenanceSpec,
                    ]
                ] = []
                for peer, peer_candidate in peer_edits:
                    if peer.revision_id is not None:
                        if (
                            change := self._file_load_change(
                                peer.node, peer.revision_id, peer_candidate
                            )
                        ) is not None:
                            native_changes.append(change)
                    elif (
                        edit_candidate is not None
                        and peer.node.uid == node.uid
                        and peer.scope == scope
                    ):
                        edit_candidate = self._replace_file_load_target_spec(
                            edit_candidate,
                            peer,
                            peer_candidate,
                        )
                    else:
                        deferred_peer_edits.append((peer, peer_candidate))

                try:
                    validated_edits = (
                        []
                        if edit_candidate is None
                        else [
                            self._validated_edit(
                                node, scope, edit_candidate, where=where
                            )
                        ]
                    )
                except Exception as exc:
                    spreadsheet_error = _spreadsheet_metadata_error_from_exception(exc)
                    if spreadsheet_error is None:
                        raise
                    source = dialog.loader_options.spreadsheet_metadata_source()
                    if source is None:
                        raise
                    action = self._prompt_spreadsheet_metadata_recovery(
                        source, spreadsheet_error
                    )
                    if action == "retry":
                        continue
                    if action == "configure" and (
                        dialog.loader_options.configure_spreadsheet_metadata(
                            load_on_open=False
                        )
                    ):
                        continue
                    return

                focused_edit_count = len(validated_edits)
                failures: list[tuple[_FileLoadBatchPeer, Exception]] = []
                for peer, peer_candidate in deferred_peer_edits:
                    try:
                        peer_where = (
                            "validating the edited file-load provenance for "
                            f"{peer.node.display_text}"
                        )
                        if peer.script_input_path:
                            peer_candidate = self._replace_file_load_target_spec(
                                self._root_spec_for_batch_peer(peer),
                                peer,
                                peer_candidate,
                            )
                        validated_edits.append(
                            self._validated_edit(
                                peer.node,
                                peer.scope,
                                peer_candidate,
                                where=peer_where,
                            )
                        )
                    except Exception as exc:
                        failures.append((peer, exc))
                if failures and not self._confirm_apply_valid_batch(
                    valid_peer_count=len(validated_edits)
                    - focused_edit_count
                    + len(native_changes)
                    - focused_change_count,
                    failures=failures,
                ):
                    return
                if not native_changes and not validated_edits:
                    return
                if graph is not self._manager._operations.graph or any(
                    change.entry_id not in graph
                    or graph.current_revision(change.entry_id)
                    != native_displays[change.entry_id]
                    for change in native_changes
                ):
                    raise RuntimeError(
                        "An ImageTool changed while the file load editor was open. "
                        "Reopen the editor to apply your change."
                    )
                with contextlib.ExitStack() as approval:
                    approval.enter_context(
                        self._manager._workspace_controller.local_provenance_change()
                    )
                    self._publish_history(
                        native_changes, validated_edits, publication, approval
                    )
            return

    def _edited_multiple_row_operations(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
    ) -> tuple[ToolProvenanceOperation, ...] | None:
        ref = typing.cast("_ProvenanceStepRef", row.edit_ref)
        spec = self._display_spec_for_row(node, row)
        if spec is None:
            raise RuntimeError("No provenance spec is available")
        spec = spec._for_operation_edit(ref)
        operation = spec._operation_for_ref(ref)
        if operation is None:
            raise RuntimeError("Selected operation is not available")
        if isinstance(operation, ScriptCodeOperation):
            replacement = self._edited_script_code_operation(operation)
            if replacement is None:
                return None
            return (replacement,)
        if isinstance(operation, ConcatOperation):
            replacement = self._edited_concat_operation(operation)
            if replacement is None:
                return None
            return (replacement,)
        if isinstance(operation, ExtensionRoutineOperation):
            replacement = self._edited_extension_routine_operation(operation)
            if replacement is None:
                return None
            return (replacement,)
        dialog_match = _dialog_match_for_operation_ref(spec, ref)
        if dialog_match is None:
            replacement = self._edited_bound_operation(operation)
            return None if replacement is None else (replacement,)
        replacements = self._edited_native_operations(
            node,
            row,
            spec,
            ref,
            dialog_match,
        )
        if replacements is None:
            return None
        return tuple(replacements)

    def _edit_operation_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
    ) -> None:
        ref = typing.cast(
            "_ProvenanceStepRef",
            row.edit_ref,
        )
        spec = self._display_spec_for_row(node, row)
        if spec is None:
            raise RuntimeError("No provenance spec is available")
        if row.application_id is not None:
            graph = self._manager._operations.graph
            application = typing.cast(
                "Application", graph.revision(row.application_id).producer
            )
            operation = application.operation
        else:
            spec = spec._for_operation_edit(ref)
            operation = spec._operation_for_ref(ref)
        if operation is None:
            raise RuntimeError("Selected operation is not available")
        if isinstance(
            operation,
            ScriptCodeOperation,
        ):
            self._edit_script_code_operation_row(node, row, spec, ref, operation)
            return
        if isinstance(operation, ShiftFromInputOperation):
            self._edit_bound_shift_operation_row(node, row, spec, ref, operation)
            return
        if isinstance(
            operation, InterpolationOperation | InterpolationFromInputOperation
        ):
            self._edit_interpolation_operation_row(node, row, spec, ref, operation)
            return
        if isinstance(operation, ConcatOperation):
            replacement = self._edited_concat_operation(operation)
            if replacement is None:
                return
            if row.application_id is not None:
                graph.edit_application(node.uid, row.application_id, replacement)
                return
            candidate = spec._replace_operation_ref(ref, (replacement,))
            root_candidate = self._root_candidate_for_row(node, row, candidate)
            self._validate_and_replace(
                node,
                row.scope,
                root_candidate,
                where="validating the edited concatenate options",
            )
            return
        if isinstance(operation, ExtensionRoutineOperation):
            self._edit_extension_routine_operation_row(
                node,
                row,
                spec,
                ref,
                operation,
            )
            return
        dialog_match = _dialog_match_for_operation_ref(spec, ref)
        if dialog_match is None:
            replacement = self._edited_bound_operation(operation)
            if replacement is None:
                return
            if row.application_id is not None:
                self._manager._operations.edit_steps(
                    (HistoryChange(node.uid, row.application_id, "edit", replacement),)
                )
            else:
                candidate = spec._replace_operation_ref(ref, (replacement,))
                self._validate_and_replace(
                    node,
                    row.scope,
                    self._root_candidate_for_row(node, row, candidate),
                    where="validating the edited calculation",
                )
            return
        active: DisplayFilter | ToolProvenanceOperation | None = None
        if row.application_id is not None:
            active = graph.display_filter_for_edit(node.uid, row.application_id)
        elif not row.script_input_path and self._active_filter_ref(node, spec) == ref:
            active = operation
        if active is not None:
            self._edit_active_filter(node, active, dialog_match.dialog_cls)
            return

        replacements = self._edited_native_operations(
            node,
            row,
            spec,
            ref,
            dialog_match,
        )
        if replacements is None:
            return
        if row.application_id is not None:
            graph = self._manager._operations.graph
            change = graph.operation_change(node.uid, row.application_id, replacements)
            if change is not None:
                graph.change_history((change,))
                return
        candidate = spec._replace_operation_range_ref(
            ref,
            dialog_match.start,
            dialog_match.stop,
            replacements,
        )
        root_candidate = self._root_candidate_for_row(node, row, candidate)
        self._validate_and_replace(
            node,
            row.scope,
            root_candidate,
            where="validating the edited provenance step",
        )

    def _edit_script_code_operation_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        operation: ScriptCodeOperation,
    ) -> None:
        replacement = self._edited_script_code_operation(operation)
        if replacement is None:
            return
        candidate = spec._replace_operation_ref(ref, (replacement,))
        root_candidate = self._root_candidate_for_row(node, row, candidate)
        self._validate_and_replace(
            node,
            row.scope,
            root_candidate,
            where="validating the edited Python code",
        )

    def _edit_interpolation_operation_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        operation: InterpolationOperation | InterpolationFromInputOperation,
    ) -> None:
        revision = row.application_id
        if ref.operation_index is None or (revision is None and node.imagetool is None):
            raise RuntimeError("The interpolation target is not available")
        graph = self._manager._operations.graph
        target_name = None
        current_input = None
        if revision is None:
            if isinstance(operation, InterpolationFromInputOperation):
                target_name = spec.steps[ref.operation_index].input_bindings.get(
                    "target"
                )
                current_input = next(
                    (item for item in spec.replay_inputs if item.name == target_name),
                    None,
                )
                if current_input is None:
                    raise RuntimeError("The interpolation step has no target input")
            prefix_data = self._replay_candidate_result(
                node, row.scope, spec._prefix_before_ref(ref)
            ).data
        else:
            applied = graph.revision(revision).producer
            if not isinstance(applied, Application):
                raise RuntimeError("The recorded interpolation step is not available")
            prefix_data = graph.data(dict(applied.inputs)["data"])
        temp_tool = erlab.interactive.imagetool.ImageTool(prefix_data)
        temp_tool.hide()
        dialog: dialogs.InterpolationDialog | None = None
        selected_uid: str | None = None
        try:
            dialog = dialogs.InterpolationDialog(
                temp_tool.slicer_area,
                provenance_edit_mode=True,
                dialog_parent=self._manager,
                provenance_edit_manager_target=(self._manager, node.uid),
            )
            if isinstance(operation, InterpolationFromInputOperation):
                if revision is not None:
                    # Selecting the same window again must use its current grid.
                    # Start with only the coordinates from this calculation.
                    recorded_data = graph.data(dict(applied.inputs)["target"])
                else:
                    bound_input = typing.cast("ScriptInput", current_input)
                    lineage = self._manager._lineage_controller
                    recorded_data = lineage._rebuild_script_provenance(
                        script(
                            start_label="Use recorded interpolation target",
                            active_name=bound_input.name,
                            root_input=bound_input,
                        ),
                        target_node_uid=node.uid,
                        prefer_recorded_revisions=True,
                    ).data
                dialog.restore_manager_target(
                    operation,
                    None if current_input is None else current_input.node_uid,
                    recorded_data=recorded_data,
                )
            else:
                dialog.restore_transform_operation(operation)
            if dialog.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
                return
            replacement = dialog.source_transform_operation().model_copy(
                update={"group": operation.group}
            )
            if isinstance(replacement, InterpolationFromInputOperation):
                selected_uid = dialog.target_tool_selector.current_uid
                if selected_uid is None:
                    if not isinstance(operation, InterpolationFromInputOperation):
                        raise TypeError("Select a compatible target ImageTool")
                else:
                    dialog._candidate_data(self._manager, selected_uid, prefix_data)
                    if self._manager._operations.graph.depends_on(
                        selected_uid, node.uid
                    ):
                        raise RuntimeError(
                            "The selected target ImageTool would create a "
                            "dependency cycle"
                        )
        finally:
            if dialog is not None:
                dialog.close()
                dialog.deleteLater()
            temp_tool.close()
            temp_tool.deleteLater()

        if revision is not None:
            changed = {}
            if selected_uid is not None:
                self._manager._operations.observe(
                    self._manager._node_for_target(selected_uid)
                )
                changed["target"] = Follow(selected_uid)
            graph.edit_application(
                node.uid, revision, replacement, changed_inputs=changed
            )
            return

        if isinstance(replacement, InterpolationFromInputOperation):
            candidate = self._interpolation_named_input_spec(node, row, spec)
            shared_input = target_name is not None and any(
                index != ref.operation_index
                and (
                    target_name in candidate._step_input_names(step)
                    or target_name in step.context_names
                )
                for index, step in enumerate(candidate.steps)
            )
            if target_name is None or shared_input:
                used_names = {item.name for item in candidate.replay_inputs}
                target_name = "target"
                suffix = 1
                while target_name in used_names:
                    target_name = f"target_{suffix}"
                    suffix += 1
            target_input = (
                typing.cast("ScriptInput", current_input).model_copy(
                    update={"name": target_name}
                )
                if selected_uid is None
                else self._manager._lineage_controller._script_input_for_node(
                    self._manager._tool_graph.nodes[selected_uid],
                    name=target_name,
                    data_role="displayed",
                )
            )
            inputs = [
                item for item in candidate.replay_inputs if item.name != target_name
            ]
            inputs.append(target_input)
            steps = list(candidate.steps)
            previous_step = steps[ref.operation_index]
            steps[ref.operation_index] = ReplayStep(
                operation=replacement,
                input_bindings={"target": target_name},
                context_names=previous_step.context_names,
            )
            candidate = candidate.with_replay_inputs(inputs).model_copy(
                update={"steps": tuple(steps)}
            )
        else:
            candidate = spec._replace_operation_ref(ref, (replacement,))
            if (
                target_name is not None
                and target_name != candidate.replay_primary_input
                and not any(
                    target_name in candidate._step_input_names(step)
                    or target_name in step.context_names
                    for step in candidate.steps
                )
            ):
                candidate = candidate.with_replay_inputs(
                    tuple(
                        item
                        for item in candidate.replay_inputs
                        if item.name != target_name
                    )
                )
        root_candidate = self._root_candidate_for_row(node, row, candidate)
        scope = row.scope
        if scope == "source" and not root_candidate.is_live_source:
            scope = "display"
        self._validate_and_replace(
            node,
            scope,
            root_candidate,
            where="validating the edited interpolation",
        )

    def _interpolation_named_input_spec(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        spec: ToolProvenanceSpec,
    ) -> ToolProvenanceSpec:
        if spec.replay_primary_input is not None:
            return spec
        replay = spec.to_replay_spec()
        names = {item.name for item in replay.replay_inputs}
        input_name = "data"
        suffix = 1
        while input_name in names:
            input_name = f"data_{suffix}"
            suffix += 1

        start_ref = _ProvenanceStepRef("operation", operation_index=0)
        seed_spec = spec._prefix_before_ref(start_ref)
        seed_data = self._replay_candidate_result(node, row.scope, seed_spec).data
        seed_replay = seed_spec.to_replay_spec()
        external_names = script_replay_source_input_names(seed_replay)
        if external_names:
            if row.scope == "source" and node.image_source_uid is not None:
                source_node = node.image_source()
                source_inputs = tuple(
                    self._manager._lineage_controller._script_input_for_node(
                        source_node, name=name, data_role="source"
                    )
                    for name in external_names
                )
            else:
                source_data = node.resolved_replay_source_data()
                if source_data is None:
                    raise RuntimeError("The interpolation input source is unavailable")
                revision_id = self._manager._provenance_revisions.add(source_data)
                source_inputs = tuple(
                    ScriptInput(
                        name=name,
                        revision_id=revision_id,
                        follow_source=False,
                        data_role="source",
                    )
                    for name in external_names
                )
            seed_replay = seed_replay.with_replay_inputs(
                (*seed_replay.replay_inputs, *source_inputs)
            )
        revision_id = self._manager._provenance_revisions.add(seed_data, seed_replay)
        primary = ScriptInput(
            name=input_name,
            revision_id=revision_id,
            provenance_spec=seed_replay.model_dump(mode="json"),
        )
        return script(
            start_label=replay.start_label or "Interpolate ImageTool data",
            active_name=replay.active_name or "derived",
            root_input=primary,
            script_inputs=replay.script_inputs,
            steps=replay.steps,
        )

    def _edit_bound_shift_operation_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        operation: ShiftFromInputOperation,
    ) -> None:
        revision = row.application_id
        if ref.operation_index is None or (revision is None and node.imagetool is None):
            raise RuntimeError("The bound shift target is not available")
        graph = self._manager._operations.graph
        if revision is None:
            step = spec.steps[ref.operation_index]
            shift_name = step.input_bindings.get("shift")
            if shift_name is None:
                raise RuntimeError("The bound shift step has no shift input")
            current_input = next(
                (item for item in spec.replay_inputs if item.name == shift_name), None
            )
            if current_input is None:
                raise RuntimeError("The bound shift input is not available")
            prefix_data = self._replay_candidate_result(
                node, row.scope, spec._prefix_before_ref(ref)
            ).data
        else:
            applied = graph.revision(revision).producer
            if not isinstance(applied, Application):
                raise RuntimeError("The recorded shift step is not available")
            prefix_data = graph.data(dict(applied.inputs)["data"])

        temp_tool = erlab.interactive.imagetool.ImageTool(prefix_data)
        temp_tool.hide()
        dialog: dialogs.ShiftDialog | None = None
        selected_uid: str | None = None
        try:
            dialog = dialogs.ShiftDialog(
                temp_tool.slicer_area,
                provenance_edit_mode=True,
                dialog_parent=self._manager,
                provenance_edit_manager_target=(self._manager, node.uid),
            )
            self._restore_bound_shift_dialog(
                dialog, operation, current_input.node_uid if revision is None else None
            )
            if revision is not None:
                dialog.use_recorded_shift()
            if dialog.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
                return
            if revision is None or not dialog.uses_recorded_shift:
                if not dialog.uses_manager_shift:
                    raise TypeError("A bound shift step requires an ImageTool input")
                selected_uid = dialog.shift_tool_selector.current_uid
                if selected_uid is None:
                    raise TypeError("Select a compatible shift ImageTool")
                dialog._candidate_data(self._manager, selected_uid, prefix_data)
                if self._manager._operations.graph.depends_on(selected_uid, node.uid):
                    raise RuntimeError(
                        "The selected shift ImageTool would create a dependency cycle"
                    )
            replacement = dialog._bound_shift_operation()
        finally:
            if dialog is not None:
                dialog.close()
                dialog.deleteLater()
            temp_tool.close()
            temp_tool.deleteLater()
        if revision is not None:
            changed = {}
            if selected_uid is not None:
                self._manager._operations.observe(
                    self._manager._node_for_target(selected_uid)
                )
                changed["shift"] = Follow(selected_uid, role="source")
            graph.edit_application(
                node.uid, revision, replacement, changed_inputs=changed
            )
            return
        if selected_uid is None:
            raise RuntimeError("The selected shift ImageTool is not available")
        inputs = tuple(
            self._manager._lineage_controller._script_input_for_node(
                self._manager._tool_graph.nodes[selected_uid],
                name=shift_name,
                data_role=current_input.data_role,
            )
            if item.name == shift_name
            else item
            for item in spec.replay_inputs
        )
        steps = list(spec.steps)
        steps[ref.operation_index] = step.model_copy(update={"operation": replacement})
        candidate = spec.with_replay_inputs(inputs).model_copy(
            update={"steps": tuple(steps)}
        )
        root_candidate = self._root_candidate_for_row(node, row, candidate)
        self._validate_and_replace(
            node,
            row.scope,
            root_candidate,
            where="validating the edited bound shift",
        )

    @staticmethod
    def _restore_bound_shift_dialog(
        dialog: dialogs.ShiftDialog,
        operation: ShiftFromInputOperation,
        shift_uid: str | None,
    ) -> None:
        def select(combo: QtWidgets.QComboBox, value: object) -> None:
            index = combo.findData(value, QtCore.Qt.ItemDataRole.UserRole)
            if index >= 0:
                combo.setCurrentIndex(index)

        scalar_index = dialog.shift_source_combo.findData(
            dialog._SOURCE_SCALAR,
            QtCore.Qt.ItemDataRole.UserRole,
        )
        scalar_item = typing.cast(
            "QtGui.QStandardItem",
            typing.cast(
                "QtGui.QStandardItemModel", dialog.shift_source_combo.model()
            ).item(scalar_index),
        )
        scalar_item.setEnabled(False)
        select(dialog.shift_source_combo, dialog._SOURCE_MANAGER)
        select(dialog.along_combo, operation.along)
        dialog.negate_check.setChecked(operation.negate)
        dialog.shift_coords_check.setChecked(operation.shift_coords)
        dialog.keep_dim_order_check.setChecked(operation.keep_dim_order)
        dialog.assume_sorted_check.setChecked(operation.assume_sorted)
        dialog.order_spin.setValue(operation.order)
        select(dialog.mode_combo, operation.mode)
        dialog.cval_spin.setValue(operation.cval)
        dialog.prefilter_check.setChecked(operation.prefilter)
        dialog._populate_shift_candidates()
        if shift_uid is not None:
            dialog.shift_tool_selector.set_current_uid(shift_uid)

    def _edited_code(self, operation: ToolProvenanceOperation) -> str | None:
        dialog = _ScriptCodeEditDialog(operation, self._manager)
        try:
            if dialog.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
                return None
            code = dialog.code()
            return code if code != dialog.original else None
        finally:
            dialog.deleteLater()

    def _edited_bound_operation(
        self, operation: ToolProvenanceOperation
    ) -> ToolProvenanceOperation | None:
        code = self._edited_code(operation)
        return None if code is None else _edited_step_operation(operation, code)

    def _edited_script_code_operation(
        self, operation: ScriptCodeOperation
    ) -> ScriptCodeOperation | None:
        code = self._edited_code(operation)
        return None if code is None else operation.model_copy(update={"code": code})

    def _edited_concat_operation(
        self,
        operation: ConcatOperation,
    ) -> ConcatOperation | None:
        dialog = _ConcatOperationEditDialog(operation, self._manager)
        try:
            if dialog.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
                return None
            return dialog.operation()
        finally:
            dialog.close()
            dialog.deleteLater()

    def _extension_routine_edit_descriptor(
        self,
        operation: ExtensionRoutineOperation,
    ) -> tuple[RoutineDescriptor | None, str]:
        status = self._manager._extensions.capability_status(
            operation.script_name,
            operation.source_hash,
            "routine",
            operation.routine_id,
        )
        if status != "ready":
            reason = {
                "disabled": "Enable this extension before you edit this step.",
                "approval-required": (
                    "Review and enable this extension before you edit this step."
                ),
                "missing-source": (
                    "Register the exact script used by this step before you edit it."
                ),
                "missing-capability": (
                    "The registered script does not provide this routine."
                ),
                "hash-mismatch": (
                    "The registered script changed after this step was recorded."
                ),
                "unsupported-api": (
                    "This routine uses an unsupported extension API version."
                ),
                "validation-failed": ("The extension source did not pass validation."),
            }[status]
            return None, reason
        descriptor = self._manager._extensions.routine_descriptor(
            operation.script_name,
            operation.source_hash,
            operation.routine_id,
        )
        if descriptor is None:
            return None, "The routine descriptor is not available."
        if not descriptor.parameters:
            return None, "This routine does not have editable parameters."
        return descriptor, ""

    def _edit_extension_routine_operation_row(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        operation: ExtensionRoutineOperation,
    ) -> None:
        replacement = self._edited_extension_routine_operation(operation)
        if replacement is None:
            return
        candidate = spec._replace_operation_ref(ref, (replacement,))
        root_candidate = self._root_candidate_for_row(node, row, candidate)
        self._validate_and_replace(
            node,
            row.scope,
            root_candidate,
            where="validating the edited extension routine",
        )

    def _edited_extension_routine_operation(
        self,
        operation: ExtensionRoutineOperation,
    ) -> ExtensionRoutineOperation | None:
        descriptor, reason = self._extension_routine_edit_descriptor(operation)
        if descriptor is None:
            raise RuntimeError(reason)
        dialog = _ExtensionParameterDialog(
            descriptor,
            self._manager,
            values=operation.parameters,
        )
        if dialog.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return None
        return operation.model_copy(update={"parameters": dialog.parameters})

    def _edited_native_operations(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        dialog_match: _OperationDialogMatch,
    ) -> list[ToolProvenanceOperation] | None:
        if row.application_id is not None:
            graph = self._manager._operations.graph
            applications = graph.editable_applications(node.uid, row.application_id)
            operations = tuple(application.operation for application in applications)
            prefix_data = graph.data(applications[0].inputs[0][1])
        else:
            operations = spec.operations[dialog_match.start : dialog_match.stop]
            if not operations:
                raise ValueError("No provenance operations were provided for editing")
            prefix_data = self._native_edit_seed_data_without_replay(
                node, spec, ref, dialog_match, operations
            )
        if prefix_data is None:
            start_ref = _ProvenanceStepRef(
                "operation", operation_index=dialog_match.start
            )
            try:
                prefix_data = self._replay_candidate_result(
                    node,
                    row.scope,
                    spec._prefix_before_ref(start_ref),
                ).data
            except _TrustedProvenanceReplayCancelled:
                raise
            except Exception as exc:
                raise _ProvenanceReplayFailure(
                    "opening the provenance editor: replaying the input to this step",
                    exc,
                ) from exc

        temp_tool = None
        try:
            if issubclass(dialog_match.dialog_cls, dialogs.SelectionDialog):
                selection_dialog_cls = dialog_match.dialog_cls
                dialog = selection_dialog_cls(
                    provenance_edit_mode=True,
                    dialog_parent=self._manager,
                    source_data=prefix_data,
                )
            else:
                temp_tool = erlab.interactive.imagetool.ImageTool(prefix_data)
                temp_tool.hide()
                dialog = dialog_match.dialog_cls(
                    temp_tool.slicer_area,
                    provenance_edit_mode=True,
                    dialog_parent=self._manager,
                )
            self._restore_native_edit_dialog(dialog, operations, dialog_match.focus)
            if dialog.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
                return None
            return dialog.provenance_edit_operations()
        finally:
            if temp_tool is not None:
                temp_tool.close()
                temp_tool.deleteLater()

    def _native_edit_seed_data_without_replay(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        dialog_match: _OperationDialogMatch,
        operations: Sequence[ToolProvenanceOperation],
    ) -> xr.DataArray | None:
        for seed_builder in (
            self._terminal_current_data_edit_seed,
            self._terminal_affine_coord_edit_seed,
        ):
            seed_data = seed_builder(node, spec, ref, dialog_match, operations)
            if seed_data is not None:
                return seed_data
        return None

    def _terminal_current_data_edit_seed(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        dialog_match: _OperationDialogMatch,
        operations: Sequence[ToolProvenanceOperation],
    ) -> xr.DataArray | None:
        if len(operations) != 1:
            return None
        if dialog_match.stop != len(spec.operations):
            return None
        operation = operations[0]
        if not any(
            issubclass(dialog_match.dialog_cls, dialog_cls)
            and isinstance(operation, operation_cls)
            for dialog_cls, operation_cls in _NATIVE_TERMINAL_CURRENT_DATA_EDITORS
        ):
            return None
        try:
            data = node.current_source_data().copy(deep=False)
        except Exception:
            return None
        if isinstance(
            operation,
            NormalizeOperation,
        ) and not set(operation.dims).issubset(data.dims):
            return None
        if isinstance(operation, BoxcarFilterOperation) and not set(
            operation.size
        ).issubset(data.dims):
            return None
        if isinstance(
            operation,
            GaussianFilterOperation,
        ):
            if not set(operation.sigma).issubset(data.dims):
                return None
            try:
                for dim in operation.sigma:
                    coord = np.asarray(data[dim].values, dtype=np.float64)
                    if (
                        coord.size < 2
                        or np.allclose(np.diff(coord), 0.0)
                        or not erlab.utils.array.is_uniform_spaced(coord)
                    ):
                        return None
            except Exception:
                return None
        if isinstance(
            operation,
            DivideByCoordOperation,
        ):
            if operation.coord_name not in data.coords:
                return None
            coord = data.coords[operation.coord_name]
            if (
                not set(coord.dims).issubset(data.dims)
                or not np.issubdtype(coord.dtype, np.number)
                or np.issubdtype(coord.dtype, np.complexfloating)
            ):
                return None
        if isinstance(
            operation,
            SortByOperation,
        ):
            sort_keys = set(data.dims)
            for name, coord in data.coords.items():
                if (
                    coord.ndim == 1
                    and len(coord.dims) == 1
                    and coord.dims[0] in data.dims
                ):
                    sort_keys.add(name)
            if not all(key in sort_keys for key in operation.variables):
                return None
        return data

    def _terminal_affine_coord_edit_seed(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        dialog_match: _OperationDialogMatch,
        operations: Sequence[ToolProvenanceOperation],
    ) -> xr.DataArray | None:
        if not issubclass(dialog_match.dialog_cls, dialogs.AssignCoordsDialog):
            return None
        if len(operations) != 1:
            return None
        operation = operations[0]
        if not isinstance(
            operation,
            AffineCoordOperation,
        ):
            return None
        if operation.scale == 0.0:
            return None
        if operation.offset_coord == operation.coord_name:
            return None

        if dialog_match.stop != len(spec.operations):
            return None

        try:
            data = node.current_source_data().copy(deep=False)
            coord = data.coords[operation.coord_name]
            coord_values = np.asarray(coord.values)
            if not np.issubdtype(coord_values.dtype, np.number) or np.issubdtype(
                coord_values.dtype,
                np.complexfloating,
            ):
                return None
            old_coord_values = (
                coord_values
                - erlab.analysis.transform._coordinate_offset(
                    data,
                    operation.offset,
                    operation.offset_coord,
                    operation.offset_coord_sign,
                )
            ) / operation.scale
            if not np.all(np.isfinite(old_coord_values)):
                return None
            return data.assign_coords(
                {operation.coord_name: coord.copy(data=old_coord_values)}
            )
        except Exception:
            return None

    @staticmethod
    def _restore_native_edit_dialog(
        dialog: dialogs._DataManipulationDialog,
        operations: Sequence[ToolProvenanceOperation],
        focus: str | None,
    ) -> None:
        if isinstance(dialog, dialogs.DataTransformDialog):
            dialog.restore_transform_operations(operations)
            dialog.focus_operation_group_control(focus)
            return
        if isinstance(dialog, dialogs.DataFilterDialog):
            if len(operations) != 1:
                raise ValueError("Filter edit dialogs can only restore one operation")
            dialog.restore_filter_operation(operations[0])
            return
        raise TypeError("Provenance edits require a transform or filter dialog")

    def _edit_active_filter(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        operation: ToolProvenanceOperation | DisplayFilter,
        dialog_cls: type[dialogs._DataManipulationDialog],
    ) -> None:
        if not node.materialize_pending_workspace_payload():
            raise RuntimeError(
                "Could not read this ImageTool's saved data from the workspace file."
            )
        if node.imagetool is None or not issubclass(
            dialog_cls,
            dialogs.DataFilterDialog,
        ):
            raise RuntimeError("Active display filter is not editable")
        dialog = dialog_cls(node.slicer_area)
        if isinstance(operation, DisplayFilter):
            dialog._restore_display_filter(operation)
        else:
            dialog.restore_filter_operation(operation)
        if dialog.exec() == int(QtWidgets.QDialog.DialogCode.Accepted):
            self._manager._update_info(uid=node.uid)

    def _validate_and_replace(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        candidate: ToolProvenanceSpec,
        *,
        where: str = "validating the provenance change",
        retain_active_filter: bool = True,
    ) -> None:
        self._apply_candidates(
            (
                _ProvenanceCandidate(
                    node=node,
                    scope=scope,
                    spec=candidate,
                    retain_active_filter=retain_active_filter,
                ),
            ),
            where=where,
        )

    def _provenance_local_edit_entries(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        candidate: ToolProvenanceSpec,
    ) -> tuple[tuple[typing.Any, ...], tuple[typing.Any, ...]]:
        entries = self._provenance_code_entries(candidate, node=node, scope=scope)
        if not entries:
            return (), ()
        current = (
            node.displayed_source_spec
            if scope == "source"
            else node.displayed_provenance_spec
        )
        current_identities = {
            entry.document_identity()
            for entry in self._provenance_code_entries(
                current,
                node=node,
                scope=scope,
            )
        }
        edited_entries = tuple(
            entry
            for entry in entries
            if entry.document_identity() not in current_identities
        )
        if edited_entries and scope == "source" and node.image_source_uid is not None:
            parent = node.image_source()
            displayed_candidate = parent.derive_provenance(
                candidate, parent.current_source_data()
            )
            current_display_entries = self._provenance_code_entries(
                node.displayed_provenance_spec,
                node=node,
                scope="display",
            )
            current_display_identities = {
                entry.document_identity() for entry in current_display_entries
            }
            edited_execution_identities = {
                entry.execution_identity() for entry in edited_entries
            }
            edited_entries = (
                *edited_entries,
                *(
                    entry
                    for entry in self._provenance_code_entries(
                        displayed_candidate,
                        node=node,
                        scope="display",
                    )
                    if entry.document_identity() not in current_display_identities
                    and entry.execution_identity() in edited_execution_identities
                ),
            )
        return entries, edited_entries

    def _provenance_code_entries(
        self,
        spec: ToolProvenanceSpec | None,
        *,
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        resolve_inputs: bool = False,
        prefer_recorded_revisions: bool = False,
    ) -> tuple[typing.Any, ...]:
        from erlab.interactive.imagetool.manager._workspace._trust import (
            node_location,
            provenance_location,
        )

        return provenance_code_trust_entries(
            spec,
            location_prefix=(
                f"{node_location(node.uid)}/source/provenance"
                if scope == "source"
                else provenance_location(self._manager, node.uid)
            ),
            live_input_resolver=(
                self._manager._lineage_controller._live_input_resolver(
                    target_node_uid=node.uid,
                    prefer_recorded_revisions=prefer_recorded_revisions,
                )
                if resolve_inputs
                else None
            ),
        )

    @staticmethod
    def _capability_authorizer(authorization: object | None):
        def authorize(_entries: tuple[typing.Any, ...]) -> object | None:
            return authorization

        return authorize

    def _validated_edit(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        candidate: ToolProvenanceSpec,
        *,
        where: str,
        authorization: object | None = None,
        retain_active_filter: bool = True,
        active_filter_ref: _ProvenanceStepRef | None = None,
        filter_operation: ToolProvenanceOperation | None = None,
    ) -> _ValidatedProvenanceEdit:
        base_candidate = candidate
        if retain_active_filter and filter_operation is None:
            base_candidate, filter_operation = self._split_active_filter(
                node,
                candidate,
                active_filter_ref=active_filter_ref,
            )
        try:
            files = FileReads()
            replay_result = self._replay_candidate_result(
                node,
                scope,
                base_candidate,
                authorization=authorization,
                files=files,
            )
            source_data = replay_result.data
            base_candidate = replay_result.provenance_spec
        except _TrustedProvenanceReplayCancelled:
            raise
        except Exception as exc:
            raise _ProvenanceReplayFailure(where, exc) from exc
        try:
            erlab.interactive.imagetool.slicer.ArraySlicer.preflight_array(source_data)
        except Exception as exc:
            raise _ProvenanceReplayFailure(
                f"{where}: validating the replayed ImageTool data",
                exc,
            ) from exc
        if filter_operation is not None:
            self._validate_filter_operation(
                node,
                source_data,
                filter_operation,
                where=where,
            )
        return _ValidatedProvenanceEdit(
            node=node,
            scope=scope,
            data=source_data,
            spec=base_candidate,
            replay_result=replay_result,
            files=files,
            replay_source_data=(
                node.resolved_replay_source_data() if scope == "display" else None
            ),
            filter_operation=filter_operation,
            replace_filter=(
                active_filter_ref is not None and filter_operation is not None
            ),
        )

    @staticmethod
    def _validate_filter_operation(
        node: _ImageToolWrapper | _ManagedWindowNode,
        data: xr.DataArray,
        operation: ToolProvenanceOperation,
        *,
        where: str,
    ) -> None:
        try:
            with operation_context(operation):
                node.slicer_area._filter_operation_result_for_replacement(
                    data, operation
                )
        except Exception as exc:
            raise _ProvenanceReplayFailure(
                f"{where}: validating the active display filter",
                exc,
            ) from exc

    def _apply_validated_edit(
        self,
        edit: _ValidatedProvenanceEdit,
        *,
        installation: contextlib.ExitStack,
    ) -> DeclaredInput | None:
        if edit.recorded_revision is not None:
            original_spec = edit.recorded_revision.provenance_spec
            unchanged_recipe = _same_bound_provenance(
                edit.spec, original_spec or full_data()
            )
            restored = None
            if unchanged_recipe:
                restored = edit.recorded_revision.revision_id
                # A duplicate can still use the exact checkpoint. Only a
                # different binding needs a new record for the same array.
                if (
                    original_spec is not None
                    and original_spec != edit.recorded_revision.revision.provenance_spec
                ):
                    store = self._manager._provenance_revisions
                    restored = store.checkpoint_for_owner(
                        restored, owner=edit.node.uid, provenance_spec=original_spec
                    )
                    installation.callback(store.discard_unpublished, restored)
            edit.node.replace_with_detached_data(
                edit.data,
                original_spec if unchanged_recipe else edit.spec,
                replay_source_data=None,
                restored_revision_id=restored,
                installation=installation,
            )
            return None
        replacement_filter = (
            edit.node.slicer_area._replacement_filter(
                typing.cast("ToolProvenanceOperation", edit.filter_operation), edit.data
            )
            if edit.replace_filter
            else None
        )

        node = edit.node
        preserve_filter = edit.filter_operation is not None and not edit.replace_filter
        replay = edit.replay_result
        if replay is not None and replay.revisions is not None:
            store = self._manager._provenance_revisions
            replay.commit_revisions(store)
            for key in replay.revisions.revision_ids:
                installation.callback(store.discard_unpublished, key)
        selected = None
        if edit.scope == "source":
            live_spec = require_live_source_spec(edit.spec)
            if live_spec is None or replay is None or replay.selection is None:
                raise RuntimeError("Source-bound edits need live source provenance")
            selected, parent_data = replay.selection
            displayed = node.image_source().derive_provenance(live_spec, parent_data)
            node.revision_id_for_role("source", rollback=installation)
            with node._suspend_snapshot_updates():
                node.set_source_binding(
                    live_spec,
                    auto_update=node.source_auto_update,
                    state=None,
                    provenance_spec=displayed,
                )
            node._replace_imagetool_data(
                edit.data,
                displayed,
                propagate_descendants=True,
                preserve_filter=preserve_filter,
                metadata_operations=edit.metadata_operations,
                installation=installation,
            )
        else:
            node.replace_with_detached_data(
                edit.data,
                edit.spec,
                preserve_filter=preserve_filter,
                replay_source_data=edit.replay_source_data,
                metadata_operations=edit.metadata_operations,
                installation=installation,
            )
        if replacement_filter is not None:
            with (
                edit.node._suspend_descendant_propagation(),
                edit.node._suspend_snapshot_updates(),
            ):
                edit.node.slicer_area._apply_recorded_filter(
                    replacement_filter, update=True, emit_edited=True, preview=False
                )
        return selected

    def _file_load_batch_peers(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
        *,
        row: _ProvenanceDisplayRow | None = None,
    ) -> tuple[_FileLoadBatchPeer, ...]:
        load_source = spec.file_load_source
        replay_call = None if load_source is None else load_source.replay_call
        if load_source is None or replay_call is None:
            return ()
        source_folder = _normalized_path(pathlib.Path(load_source.path).parent)
        peers: list[_FileLoadBatchPeer] = []
        if row is not None and row.script_input_path:
            root = self._root_display_spec_for_row(node, row)
            for target in self._file_load_targets(node, row.scope, root):
                if target.script_input_path == row.script_input_path:
                    continue
                peer_load_source = target.spec.file_load_source
                peer_replay_call = (
                    None if peer_load_source is None else peer_load_source.replay_call
                )
                if peer_load_source is None or peer_replay_call is None:
                    continue
                if (
                    _normalized_path(pathlib.Path(peer_load_source.path).parent)
                    != source_folder
                ):
                    continue
                if not _same_replay_loader(replay_call, peer_replay_call):
                    continue
                peers.append(target)

        for peer_node in self._manager._tool_graph.nodes.values():
            if (
                peer_node.uid == node.uid
                or not self._node_editable(peer_node)
                or (
                    peer_node.source_spec is not None
                    and peer_node.image_source_uid is not None
                )
            ):
                continue
            compatible = []
            for target in self._file_load_targets(
                peer_node, "display", peer_node.displayed_provenance_spec
            ):
                if target.revision_id is None and target.script_input_path:
                    continue
                target_source = target.spec.file_load_source
                target_call = (
                    None if target_source is None else target_source.replay_call
                )
                if (
                    target_call is not None
                    and _normalized_path(target.original_path.parent) == source_folder
                    and _same_replay_loader(replay_call, target_call)
                ):
                    compatible.append(target)
            if len(compatible) == 1:
                peers.append(compatible[0])
        return tuple(peers)

    def _replay_candidate_result(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        scope: typing.Literal["display", "source"],
        spec: ToolProvenanceSpec,
        *,
        authorization: object | None = None,
        files: FileReads | None = None,
    ) -> _ProvenanceReplayResult:
        if spec.kind == "file":
            return _ProvenanceReplayResult(
                self._replay_file_candidate(spec, files=files), spec
            )
        if spec.is_live_source:
            selection = None
            if scope == "source" and (parent := node.image_source_uid) is not None:
                parent_data = node.image_source().current_source_data()
                graph = self._manager._operations.graph
                selection = (
                    graph.selection_input(Follow(parent)).with_selection(spec),
                    parent_data,
                )
            else:
                parent_data = node.resolved_replay_source_data()
            if parent_data is None:
                raise RuntimeError("Live provenance needs a parent source to replay")
            return _ProvenanceReplayResult(
                self._manager._lineage_controller._apply_provenance(
                    spec,
                    parent_data,
                    reason="apply this provenance order",
                    authorization=authorization,
                ),
                spec,
                selection=selection,
            )
        if spec.kind == "script":
            external_input_names = script_replay_source_input_names(spec)
            if external_input_names:
                source_data = node.resolved_replay_source_data()
                if source_data is None:
                    raise RuntimeError("Script provenance needs its replay source")
                replay_inputs = dict.fromkeys(external_input_names, source_data)
                return _ProvenanceReplayResult(
                    replay_script_provenance(
                        spec,
                        replay_inputs,
                        files=files,
                        routine_source=(
                            self._manager._extensions.execution.routine_source
                        ),
                        extension_loader_executor=(
                            self._manager._extensions.replay_loader
                        ),
                        authorize=(
                            functools.partial(
                                self._manager._lineage_controller._authorize_provenance_execution,
                                reason="apply this provenance order",
                            )
                            if authorization is None
                            else self._capability_authorizer(authorization)
                        ),
                    ),
                    spec,
                )
            return self._manager._lineage_controller._rebuild_script_provenance(
                spec,
                target_node_uid=node.uid,
                authorization=authorization,
                prefer_recorded_revisions=True,
                files=files,
            )
        raise RuntimeError("Unsupported provenance kind")

    def _replay_file_candidate(
        self,
        spec: ToolProvenanceSpec,
        *,
        files: FileReads | None = None,
    ) -> xr.DataArray:
        load_source = spec.file_load_source
        if load_source is not None:
            source_path = pathlib.Path(load_source.path)
            if not source_path.exists():
                raise _MissingProvenanceSourceFileError(source_path)
        with warnings.catch_warnings(record=True) as replay_warnings:
            warnings.simplefilter("always")
            try:
                return replay_file_provenance(
                    spec,
                    files=files,
                    routine_source=(self._manager._extensions.execution.routine_source),
                    extension_loader_executor=(self._manager._extensions.replay_loader),
                    authorize=functools.partial(
                        self._manager._lineage_controller._authorize_provenance_execution,
                        reason="reload this file provenance",
                    ),
                )
            except Exception as exc:
                if warning_details := _replay_warning_details(replay_warnings):
                    exc.add_note(
                        "Warnings emitted while replaying provenance:\n"
                        f"{warning_details}"
                    )
                raise

    def _active_filter_ref(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
    ) -> _ProvenanceStepRef | None:
        if node.imagetool is None:
            return None
        steps = node.slicer_area._display_filter_steps()
        if steps:
            operations = spec.operations
            for start in range(len(operations) - len(steps), -1, -1):
                if operations[start : start + len(steps)] == steps:
                    # A filter is either the sole step or lies between two transposes.
                    return _ProvenanceStepRef(
                        "operation", operation_index=start + len(steps) // 2
                    )
        return None

    def _split_active_filter(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        spec: ToolProvenanceSpec,
        *,
        active_filter_ref: _ProvenanceStepRef | None = None,
    ) -> tuple[
        ToolProvenanceSpec,
        ToolProvenanceOperation | None,
    ]:
        active_ref = active_filter_ref or self._active_filter_ref(node, spec)
        if active_ref is None:
            return spec, None
        active_operation = spec._operation_for_ref(active_ref)
        if active_operation is None:
            return spec, None
        index = typing.cast("int", active_ref.operation_index)
        start, stop = index, index + 1
        steps = node.slicer_area._display_filter_steps()
        operations = spec.operations
        # Remove the layout transposes with the filter, including when its
        # parameters changed in the candidate spec.
        if (
            len(steps) == 3
            and index > 0
            and stop < len(operations)
            and operations[index - 1] == steps[0]
            and operations[stop] == steps[2]
        ):
            start -= 1
            stop += 1
        base_spec = spec._replace_operation_range_ref(active_ref, start, stop, ())
        return base_spec, active_operation

    def _confirm_revert(self) -> bool:
        msg_box = QtWidgets.QMessageBox(self._manager)
        msg_box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        msg_box.setWindowTitle("Revert Provenance")
        msg_box.setText("Revert to the selected provenance step?")
        msg_box.setInformativeText(
            "Later provenance steps for this ImageTool will be dropped."
        )
        msg_box.setStandardButtons(
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.Cancel
        )
        msg_box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        return msg_box.exec() == QtWidgets.QMessageBox.StandardButton.Yes

    def _show_unavailable(self, reason: str) -> None:
        QtWidgets.QMessageBox.information(
            self._manager,
            "Provenance Step Unavailable",
            reason,
        )

    def _show_partial_paste_failures(
        self,
        pasted_count: int,
        failures: Sequence[tuple[_ImageToolWrapper | _ManagedWindowNode, Exception]],
    ) -> None:
        failed_labels = "\n".join(
            f"- {node.display_text}: {exc}" for node, exc in failures
        )
        dialog = erlab.interactive.utils.MessageDialog(
            self._manager,
            title="Some Provenance Steps Could Not Be Pasted",
            text=(
                f"Pasted provenance steps into {pasted_count} selected ImageTool "
                f"{'row' if pasted_count == 1 else 'rows'}."
            ),
            informative_text=(
                f"{len(failures)} selected ImageTool "
                f"{'row was' if len(failures) == 1 else 'rows were'} left unchanged."
            ),
            detailed_text=failed_labels,
            buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
            icon_pixmap=QtWidgets.QStyle.StandardPixmap.SP_MessageBoxWarning,
        )
        dialog.exec()

    def _prompt_spreadsheet_metadata_recovery(
        self,
        source: erlab.io.metadata.SpreadsheetMetadataSource,
        error: erlab.io.metadata.SpreadsheetMetadataError,
    ) -> typing.Literal["retry", "configure", "cancel"]:
        msg_box = QtWidgets.QMessageBox(self._manager)
        msg_box.setObjectName("managerSpreadsheetMetadataRecoveryDialog")
        msg_box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        msg_box.setWindowTitle("Spreadsheet Metadata Unavailable")
        msg_box.setText("Spreadsheet metadata could not be read.")
        msg_box.setInformativeText(
            f"{source.source_name}\n\n"
            "Retry if the failure may be temporary, or configure a replacement "
            "spreadsheet. The current ImageTool and its saved provenance have not "
            "been changed."
        )
        msg_box.setDetailedText(f"{type(error).__name__}: {error}")
        retry_button = msg_box.addButton(QtWidgets.QMessageBox.StandardButton.Retry)
        configure_button = typing.cast(
            "QtWidgets.QPushButton",
            msg_box.addButton(
                "Change Metadata Source…",
                QtWidgets.QMessageBox.ButtonRole.ActionRole,
            ),
        )
        configure_button.setObjectName(
            "managerSpreadsheetMetadataRecoveryConfigureButton"
        )
        cancel_button = msg_box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        msg_box.setDefaultButton(typing.cast("QtWidgets.QPushButton", retry_button))
        msg_box.exec()
        clicked = msg_box.clickedButton()
        if clicked is retry_button:
            return "retry"
        if clicked is configure_button:
            return "configure"
        if clicked is cancel_button:
            return "cancel"
        return "cancel"

    def _show_failed(
        self,
        title: str,
        exc: Exception,
        *,
        text: str = "The provenance change could not be applied.",
        unchanged_reason: str | None = None,
    ) -> None:
        exc_text = "".join(traceback.TracebackException.from_exception(exc).format())
        reason = (
            failure_message(exc.cause, where=exc.where)
            if isinstance(exc, _ProvenanceReplayFailure)
            else failure_message(exc)
        )
        if unchanged_reason is None:
            unchanged_reason = "The ImageTool data is unchanged."
        dialog = erlab.interactive.utils.MessageDialog(
            self._manager,
            title=title,
            text=text,
            informative_text=f"{reason}\n\n{unchanged_reason}",
            detailed_text=erlab.interactive.utils._format_traceback(exc_text),
            buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
            icon_pixmap=QtWidgets.QStyle.StandardPixmap.SP_MessageBoxWarning,
        )
        dialog.exec()

    def _handle_missing_source_file(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        row: _ProvenanceDisplayRow,
        *,
        title: str,
        exc: Exception,
        repair_spec: ToolProvenanceSpec | None = None,
    ) -> bool:
        root_spec = repair_spec
        if (
            root_spec is not None
            and row.script_input_path
            and self._script_input_path_spec(root_spec, row.script_input_path) is None
        ):
            root_spec = self._root_candidate_for_row(node, row, root_spec)
        if root_spec is None:
            root_spec = self._root_display_spec_for_row(node, row)

        missing = _missing_source_file_error_from_exception(exc)
        if missing is None:
            missing_path = _file_not_found_path_from_exception(exc)
            if missing_path is None:
                return False
            missing_target = self._file_load_target_for_path(
                node,
                row.scope,
                root_spec,
                missing_path,
            )
            if missing_target is None:
                return False
            missing = _MissingProvenanceSourceFileError(missing_target.original_path)

        target = self._file_load_target_for_path(
            node,
            row.scope,
            root_spec,
            missing.source_path,
        )
        if target is None:
            self._show_missing_source_file(title, exc, missing, can_edit=False)
            return True
        repair_target = target
        prompt_title = title
        while self._show_missing_source_file(
            prompt_title,
            exc,
            missing,
            can_edit=True,
        ):
            try:
                target = (
                    self._file_load_target_for_path(
                        node,
                        row.scope,
                        root_spec,
                        missing.source_path,
                    )
                    or repair_target
                )
                repair_target = target
                repair_row = (
                    None
                    if not target.script_input_path
                    else _ProvenanceDisplayRow(
                        DerivationEntry("File load", None),
                        scope=row.scope,
                        script_input_path=target.script_input_path,
                    )
                )
                matching_peers = self._file_load_batch_peers(
                    node,
                    target.spec,
                    row=repair_row,
                )
                required_repair_peers = self._missing_file_load_repair_peers(
                    node,
                    row.scope,
                    root_spec,
                    target,
                )
                batch_peer_by_id = {
                    peer.target_id: peer for peer in required_repair_peers
                }
                for peer in matching_peers:
                    batch_peer_by_id.setdefault(peer.target_id, peer)
                checked_batch_peer_ids = frozenset(
                    peer.target_id for peer in required_repair_peers
                )
                self._edit_file_load_spec(
                    node,
                    row.scope,
                    target.spec,
                    where=(
                        "validating provenance after selecting a replacement "
                        "source file"
                    ),
                    row=repair_row,
                    file_revision=target.revision_id,
                    batch_peers=tuple(batch_peer_by_id.values()),
                    batch_apply_default=bool(checked_batch_peer_ids),
                    checked_batch_peer_ids=checked_batch_peer_ids,
                    root_spec=root_spec,
                )
                break
            except Exception as repair_exc:
                if isinstance(repair_exc, _ProvenanceReplayFailure):
                    repair_missing = repair_exc.missing_source_file
                else:
                    repair_missing = (
                        repair_exc
                        if isinstance(
                            repair_exc,
                            _MissingProvenanceSourceFileError,
                        )
                        else None
                    )
                if repair_missing is None:
                    self._show_failed("Could Not Update Source File", repair_exc)
                    break
                prompt_title = "Could Not Update Source File"
                exc = repair_exc
                missing = repair_missing
        return True

    def _show_missing_source_file(
        self,
        title: str,
        exc: Exception,
        missing: _MissingProvenanceSourceFileError,
        *,
        can_edit: bool,
    ) -> bool:
        where = (
            exc.where
            if isinstance(exc, _ProvenanceReplayFailure)
            else "replaying the requested provenance"
        )
        exc_text = "".join(traceback.TracebackException.from_exception(exc).format())
        buttons = QtWidgets.QDialogButtonBox.StandardButton.Ok
        if can_edit:
            buttons = (
                QtWidgets.QDialogButtonBox.StandardButton.Yes
                | QtWidgets.QDialogButtonBox.StandardButton.Cancel
            )
        dialog = erlab.interactive.utils.MessageDialog(
            self._manager,
            title=title,
            text="The recorded source file is no longer accessible.",
            informative_text=(
                f"Failed while: {where}\n\n"
                f"Missing file: {missing.source_path}\n\n"
                "Update the file load step and try again."
            ),
            detailed_text=erlab.interactive.utils._format_traceback(exc_text),
            buttons=buttons,
            default_button=(
                QtWidgets.QDialogButtonBox.StandardButton.Yes
                if can_edit
                else QtWidgets.QDialogButtonBox.StandardButton.Ok
            ),
            icon_pixmap=QtWidgets.QStyle.StandardPixmap.SP_MessageBoxWarning,
        )
        if can_edit:
            edit_button = dialog._button_box.button(
                QtWidgets.QDialogButtonBox.StandardButton.Yes
            )
            if edit_button is not None:
                edit_button.setText("Edit File Load…")
        result = dialog.exec()
        return can_edit and result == int(QtWidgets.QDialog.DialogCode.Accepted)

    def _confirm_apply_valid_batch(
        self,
        *,
        valid_peer_count: int,
        failures: Sequence[tuple[_FileLoadBatchPeer, Exception]],
    ) -> bool:
        details: list[str] = []
        for peer, exc in failures:
            details.append(f"{peer.node.display_text}\n{peer.original_path}")
            details.append(
                "".join(traceback.TracebackException.from_exception(exc).format())
            )
        valid_peer_text = (
            f" and {valid_peer_count} matching ImageTool(s)" if valid_peer_count else ""
        )
        dialog = erlab.interactive.utils.MessageDialog(
            self._manager,
            title="Some File Load Edits Failed",
            text="Some matching ImageTools could not be updated.",
            informative_text=(
                f"The current ImageTool{valid_peer_text} "
                "can be updated. Failed ImageTools will be left unchanged."
            ),
            detailed_text=erlab.interactive.utils._format_traceback(
                "\n\n".join(details)
            ),
            buttons=(
                QtWidgets.QDialogButtonBox.StandardButton.Yes
                | QtWidgets.QDialogButtonBox.StandardButton.Cancel
            ),
            default_button=QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            icon_pixmap=QtWidgets.QStyle.StandardPixmap.SP_MessageBoxWarning,
        )
        apply_button = dialog._button_box.button(
            QtWidgets.QDialogButtonBox.StandardButton.Yes
        )
        if apply_button is not None:
            apply_button.setText("Apply Valid Tools")
        return dialog.exec() == int(QtWidgets.QDialog.DialogCode.Accepted)


def _replay_warning_details(
    replay_warnings: list[warnings.WarningMessage],
) -> str:
    lines: list[str] = []
    for warning in replay_warnings:
        category_name = warning.category.__name__
        message = str(warning.message).strip()
        if not message:
            continue
        indented_message = "\n  ".join(message.splitlines())
        lines.append(f"- {category_name}: {indented_message}")
    return "\n".join(lines)
