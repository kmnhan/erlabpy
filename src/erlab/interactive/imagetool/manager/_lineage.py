from __future__ import annotations

import contextlib
import functools
import itertools
import json
import logging
import pathlib
import typing
import uuid
from graphlib import CycleError

import numpy as np
from qtpy import QtCore, QtWidgets

import erlab
import erlab.interactive._figurecomposer._source_storage as figure_source_storage
import erlab.interactive.imagetool.slicer
from erlab._provenance import EarlierStep, Follow
from erlab._provenance._checkpoint import FileReads, editable_data
from erlab._provenance._model import (
    ScriptInput,
    ScriptInputDataRole,
    ScriptInputDependencyRef,
    ToolProvenanceSpec,
    failure_message,
    has_file_load_source,
    rebase_script_input_node_uids,
    rebase_script_inputs_node_uids,
    script_input_dependency_refs,
    to_replay_provenance_spec,
)
from erlab._provenance._replay import (
    LiveInputResolver,
    ReplayGraphError,
    ResolvedReplayInput,
)
from erlab._provenance._trust import provenance_code_trust_entries
from erlab.interactive import _persistence_constants
from erlab.interactive._code_trust import execution_capability_allows
from erlab.interactive.imagetool._mainwindow import ImageTool
from erlab.interactive.imagetool._provenance._execution import (
    _memoized_live_input_resolver,
    _script_replay_validation,
    can_reload_without_trust,
    file_load_source_status,
    rebuild_script_inputs,
    rebuild_script_provenance,
    replay_file_provenance,
)
from erlab.interactive.imagetool.manager._dependency import _combine_source_states
from erlab.interactive.imagetool.manager._node_change import _ManagedNodeChange
from erlab.interactive.imagetool.manager._revisions import (
    _remap_provenance_revision_ids,
)
from erlab.interactive.imagetool.manager._source_labels import script_input_source_label
from erlab.interactive.imagetool.manager._widgets import (
    _DEPENDENCY_STATUS_BADGES,
    _DEPENDENCY_STATUS_LABELS,
    _DEPENDENCY_STATUS_TOOLTIPS,
    _ProvenanceReplayResult,
    _TrustedProvenanceReplayCancelled,
)
from erlab.interactive.imagetool.manager._wrapper import (
    _ImageToolWrapper,
    _ManagedWindowNode,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    import xarray as xr

    from erlab._provenance._document import GraphDocument
    from erlab._provenance._graph import CheckpointProgram
    from erlab._provenance._records import Binding
    from erlab.interactive.imagetool._provenance._execution import ExecutionAuthorizer
    from erlab.interactive.imagetool.manager._dependency import _DependencyStatus
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._revisions import (
        _ProvenanceRevision,
        _ProvenanceRevisionStore,
    )


logger = logging.getLogger(__name__)

_InputResolutionAction = tuple[typing.Literal["reload", "refresh", "apply"], str]


class _InputResolutionPlan(typing.NamedTuple):
    target_uid: str | None
    script_inputs: tuple[ScriptInput, ...]
    actions: tuple[_InputResolutionAction, ...]
    live_uids: frozenset[str]
    unavailable_reason: str | None


class _LineageController:
    def __init__(self, manager: ImageToolManager) -> None:
        self._manager = manager
        self._tool_input_refresh_uids: set[str] = set()
        self._remove_confirmation_dialog: QtWidgets.QMessageBox | None = None
        self._remove_confirmation_finished_callback: Callable[[int], None] | None = None

    def _authorize_provenance_execution(
        self,
        entries: tuple[typing.Any, ...],
        *,
        reason: str,
        raise_on_block: bool = True,
    ) -> object | None:
        capability = (
            self._manager._workspace_controller.issue_code_execution_capability(
                entries,
                focus_on_block=True,
                allow_partial=True,
            )
        )
        if capability is not None:
            return capability
        logger.info("Blocked untrusted recorded Python code needed to %s", reason)
        if raise_on_block:
            raise _TrustedProvenanceReplayCancelled
        return None

    def _provenance_execution_authorizer(
        self,
        *,
        reason: str,
        raise_on_block: bool = True,
    ):
        return functools.partial(
            self._authorize_provenance_execution,
            reason=reason,
            raise_on_block=raise_on_block,
        )

    def _apply_provenance(
        self,
        spec: ToolProvenanceSpec,
        data: xr.DataArray,
        *,
        reason: str,
        authorization: object | None = None,
    ) -> xr.DataArray:
        """Apply structured provenance under the workspace trust decision."""
        entries = functools.partial(
            provenance_code_trust_entries,
            spec,
            location_prefix="workspace/provenance",
        )
        capability = authorization
        if capability is None:
            capability = (
                self._manager._workspace_controller.issue_code_execution_capability(
                    entries,
                    focus_on_block=True,
                    allow_partial=True,
                )
            )
        if capability is None:
            logger.info("Blocked untrusted recorded Python code needed to %s", reason)
            raise _TrustedProvenanceReplayCancelled
        return spec.apply(
            data,
            routine_source=self._manager._extensions.execution.routine_source,
            authorization=capability,
        )

    def _dependency_refs_for_uid(
        self, uid: str
    ) -> tuple[ScriptInputDependencyRef, ...]:
        return self._manager._dependency_tracker.refs_for_uid(uid)

    def dependency_status_for_uid(self, uid: str) -> _DependencyStatus | None:
        return self._manager._dependency_tracker.status_for_uid(uid)

    def dependency_status_label_for_uid(self, uid: str) -> str | None:
        status = self._manager.dependency_status_for_uid(uid)
        if status is None:
            return None
        return _DEPENDENCY_STATUS_LABELS[status]

    def dependency_status_badge_for_uid(self, uid: str) -> str | None:
        status = self._manager.dependency_status_for_uid(uid)
        if status is None:
            return None
        return _DEPENDENCY_STATUS_BADGES.get(status)

    def dependency_status_tooltip_for_uid(self, uid: str) -> str | None:
        status = self._manager.dependency_status_for_uid(uid)
        if status is None:
            return None
        tooltip = _DEPENDENCY_STATUS_TOOLTIPS[status]
        node = self._manager._tool_graph.nodes.get(uid)
        problem = None if node is None else self._dependency_reload_problem(node)
        if node is not None and problem is None:
            tooltip += " Click for Reload Data options."
        graph = self._manager._operations.graph
        if graph.owns_inputs(uid):
            if status == "missing":
                if graph.is_stale(uid):
                    tooltip += " The result also needs an update."
                tooltip += " Refresh uses the last values from closed windows."
            if problem:
                tooltip += f" {problem}"
        elif status == "missing" and self._missing_dependencies_have_recorded_file(uid):
            tooltip += " Recorded source files found for at least one missing input."
        return tooltip

    def dependency_input_summary_for_uid(self, uid: str) -> str | None:
        operations = self._manager._operations
        if operations.graph.owns_inputs(uid):
            return "\n".join(operations.input_labels(uid, summary=True)) or None
        node = self._manager._tool_graph.nodes.get(uid)
        if node is None:
            return None
        script_inputs = node.dependency_inputs
        source_label = functools.partial(
            script_input_source_label,
            self._manager,
            retained_input_resolver=self._has_recorded_script_input,
        )
        return (
            "\n".join(f"{item.name}: {source_label(item)}" for item in script_inputs)
            or None
        )

    def _dependency_reload_problem(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> str | None:
        operations = self._manager._operations
        if operations.graph.owns_inputs(node.uid):
            return operations.reload_problem(node.uid)
        if not self._node_can_reload_script_inputs(node):
            return "The recorded provenance is not complete enough to replay."
        return None

    def _show_dependency_reload_dialog(self, target: int | str) -> None:
        node = self._manager._node_for_target(target)
        status = self._manager.dependency_status_for_uid(node.uid)
        if status is None:
            return

        details = self._manager.dependency_input_summary_for_uid(node.uid)
        msg_box = QtWidgets.QMessageBox(self._manager)
        msg_box.setWindowTitle("Reload Data")
        if details:
            msg_box.setDetailedText(details)

        if (problem := self._dependency_reload_problem(node)) is not None:
            msg_box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
            msg_box.setText("This result cannot be reloaded from its recorded inputs.")
            msg_box.setInformativeText(problem)
            msg_box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Close)
            msg_box.exec()
            return

        msg_box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        if status == "changed":
            msg_box.setText("Reload this result from the current inputs?")
        else:
            msg_box.setText("Reload this result from its recorded inputs?")
        msg_box.setInformativeText(
            "The current ImageTool data will be replaced only if reload succeeds."
        )
        reload_button = msg_box.addButton(
            "Reload Data", QtWidgets.QMessageBox.ButtonRole.AcceptRole
        )
        msg_box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        msg_box.setDefaultButton(typing.cast("QtWidgets.QPushButton", reload_button))
        msg_box.exec()
        if msg_box.clickedButton() is reload_button:
            self._reload_target_with_continuations(target, ())

    def _file_load_source_unavailable_reason(
        self,
        spec: ToolProvenanceSpec,
        label: str,
    ) -> str | None:
        source_status = file_load_source_status(
            spec,
            extension_status_resolver=self._manager._extensions.capability_status,
        )
        load_source = spec.file_load_source
        if source_status == "no-file-load-source" or load_source is None:
            return f"{label} has no recorded source file."
        file_path = pathlib.Path(load_source.path)
        if source_status == "missing-file":
            return f"The source file for {label} is not available:\n{file_path}"
        replay_call = load_source.replay_call
        if source_status == "no-replay-call" or replay_call is None:
            return f"{label} does not have recorded loader information."
        if source_status == "missing-loader":
            return (
                f"The saved loader {replay_call.target!r} for {label} is unavailable."
            )
        if source_status == "extension-disabled":
            return (
                f"The registered script {replay_call.target!r} for {label} is "
                "disabled. Enable it in Manage Extensions, then try again."
            )
        if source_status == "extension-approval-required":
            return (
                f"The required script {replay_call.target!r} for {label} is not "
                "approved. Review it in Workspace Requirements, then try again."
            )
        if source_status == "extension-missing-source":
            return (
                f"The required script {replay_call.target!r} for {label} is not "
                "registered. Restore it from Workspace Requirements, then try again."
            )
        if source_status == "extension-missing-capability":
            return (
                f"The registered script {replay_call.target!r} for {label} does not "
                f"provide loader {replay_call.capability_id!r}."
            )
        if source_status == "extension-hash-mismatch":
            return (
                f"The registered script {replay_call.target!r} for {label} does not "
                "match the recorded source hash. Restore matching contents, then "
                "try again."
            )
        if source_status == "extension-unsupported-api":
            return (
                f"The loader from registered script {replay_call.target!r} for "
                f"{label} uses an unsupported extension API version."
            )
        if source_status == "extension-validation-failed":
            return (
                f"The loader from registered script {replay_call.target!r} for "
                f"{label} could not be validated. Open Manage Extensions for details."
            )
        return None

    def _missing_dependencies_have_recorded_file(self, uid: str) -> bool:
        missing = {
            (ref.name, ref.node_uid, ref.node_snapshot_token, ref.data_role)
            for ref in self._dependency_refs_for_uid(uid)
            if ref.node_uid not in self._manager._tool_graph.nodes
        }
        if not missing:
            return False
        inputs = self._manager._tool_graph.nodes[uid].dependency_inputs
        revisions = self._manager._provenance_revisions
        matching_inputs = (
            item
            for item in revisions.script_inputs(inputs)
            if (item.name, item.node_uid, item.node_snapshot_token, item.data_role)
            in missing
        )
        return any(
            pathlib.Path(path).exists()
            for path in revisions.file_paths(matching_inputs)
        )

    def _refresh_dependency_dependents(self, uid: str) -> None:
        graph = self._manager._operations.graph
        refresh_figures = False
        tree_uids: list[str] = []
        for dependent_uid in self._manager._dependency_tracker.dependent_uids(uid):
            dependent = self._manager._tool_graph.nodes.get(dependent_uid)
            if dependent is not None and dependent.is_imagetool:
                self._manager._operations.sync_checkpoint_state(dependent)
            elif (
                dependent is not None
                and not graph.owns_inputs(dependent_uid)
                and dependent.tool_script_inputs
            ):
                state = self._tool_input_source_state(dependent)
                status = self._manager._dependency_tracker.status_for_uid(dependent_uid)
                tool = dependent.tool_window
                if state == "unavailable":
                    self._propagate_source_state_from_uid(
                        dependent.uid,
                        "unavailable",
                    )
                elif (
                    state == "fresh"
                    and status == "changed"
                    and dependent.source_auto_update
                ):
                    if tool is not None and tool._source_refresh_deferred:
                        self._manager._dependency_tracker.queue_source_refresh(
                            dependent_uid,
                            dependent_uid,
                            automatic=True,
                        )
                    elif not dependent.materialize_pending_workspace_payload():
                        self._propagate_source_state_from_uid(
                            dependent_uid, "unavailable"
                        )
                    elif not graph.owns_inputs(dependent_uid):
                        # Adopting a released calculation already scheduled its
                        # native Auto run. Only callbacks still need a request.
                        self._refresh_tool_inputs(
                            dependent_uid,
                            allow_recorded=False,
                        )
                elif state == "stale" or status == "changed":
                    self._propagate_source_state_from_uid(dependent_uid, "stale")
            self._manager._schedule_details_refresh(dependent_uid)
            if self._manager._is_figure_uid(dependent_uid):
                refresh_figures = True
            else:
                tree_uids.append(dependent_uid)
        self._manager.tree_view.refresh_many(tree_uids)
        if refresh_figures:
            self._manager._figure_collection.sync()

    def _tool_input_source_state(
        self,
        node: _ManagedWindowNode,
        *,
        state_overrides: Mapping[str, _ManagedWindowNode._source_state_type]
        | None = None,
    ) -> _ManagedWindowNode._source_state_type:
        """Return the aggregate availability state of all live ToolWindow inputs.

        Snapshot changes are separate. A fresh input with a changed snapshot can be
        refreshed automatically, while a stale input cannot.
        """
        overrides = {} if state_overrides is None else state_overrides
        source_states: list[_ManagedWindowNode._source_state_type] = []
        for uid in self._manager._dependency_tracker.source_uids(node.uid):
            source = self._manager._tool_graph.nodes.get(uid)
            if source is None:
                return "unavailable"
            source_states.append(overrides.get(uid, source.source_state))
        return _combine_source_states(source_states)

    def _script_input_name_for_node(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> str:
        if isinstance(node, _ImageToolWrapper):
            return f"data_{node.index}"
        suffix = "".join(
            character if character.isalnum() or character == "_" else "_"
            for character in node.uid
        )
        if not suffix or suffix[0].isdigit():
            suffix = f"_{suffix}"
        return f"data_{suffix}"

    @staticmethod
    def _input_label_for_node(node: _ManagedWindowNode) -> str:
        if isinstance(node, _ImageToolWrapper):
            label = f"ImageTool {node.index}"
        else:
            fallback_label = (
                "ImageTool child"
                if node.is_imagetool
                else node.type_badge_text or "Tool"
            )
            label = node.display_text or fallback_label
        if isinstance(node, _ImageToolWrapper) and node.name:
            label += f": {node.name}"
        return label

    def _script_input_for_node(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        *,
        name: str | None = None,
        source_spec: ToolProvenanceSpec | None = None,
        fallback_provenance_spec: dict[str, typing.Any] | None = None,
        detached_input_uid: str | None = None,
        data_role: ScriptInputDataRole = "displayed",
    ) -> ScriptInput:
        revision_id = node.revision_id_for_role(data_role)
        store = self._manager._provenance_revisions
        provenance_spec = None
        if not store.has_native_producer(revision_id):
            # Only an authored program or an external source needs a fallback.
            bound = store.bind(revision_id, node.provenance_for_role(data_role))
            producer = to_replay_provenance_spec(bound.provenance_spec)
            provenance_spec = (
                producer.model_dump(mode="json")
                if producer is not None
                else fallback_provenance_spec
            )
        source_payload = (
            None if source_spec is None else source_spec.model_dump(mode="json")
        )
        input_name = self._script_input_name_for_node(node) if name is None else name
        label = self._input_label_for_node(node)
        detached = node.uid == detached_input_uid
        return ScriptInput(
            name=input_name,
            label=label,
            node_uid=None if detached else node.uid,
            node_snapshot_token=None
            if detached
            else node.snapshot_token_for_role(data_role),
            follow_source=not detached,
            revision_id=revision_id,
            resolved_revision_id=revision_id if source_spec is None else None,
            data_role=data_role,
            source_spec=source_payload,
            provenance_spec=provenance_spec,
        )

    def _live_script_input_node(
        self,
        script_input: ScriptInput,
        target_node_uid: str | None = None,
    ) -> _ImageToolWrapper | _ManagedWindowNode | None:
        uid = script_input.node_uid
        node = self._manager._tool_graph.nodes.get(uid or "")
        if (
            uid == target_node_uid
            or node is None
            or node.source_state != "fresh"
            or (
                not self._manager._operations.graph.has_recipe(node.uid)
                and self.dependency_status_for_uid(node.uid) in {"changed", "missing"}
            )
        ):
            return None
        return node

    def _resolve_live_script_input_for_reload(
        self,
        script_input: ScriptInput,
        *,
        target_node_uid: str | None = None,
        prefer_recorded_revision: bool = False,
    ) -> ResolvedReplayInput | None:
        store = self._manager._provenance_revisions
        if prefer_recorded_revision or not script_input.follow_source:
            resolved_id = script_input.resolved_revision_id
            if resolved_id is not None and store.can_resolve(resolved_id):
                return ResolvedReplayInput(
                    store.resolve_data(resolved_id), script_input, "resolved"
                )
            raw_id = script_input.revision_id
            if raw_id is not None and store.can_resolve(raw_id):
                raw = script_input
                if raw.fallback_role == "resolved":
                    record = store.get(raw_id)
                    producer = None if record is None else record.provenance_spec
                    raw = raw.model_copy(
                        update={
                            "fallback_role": "raw",
                            "provenance_spec": None
                            if producer is None
                            else producer.model_dump(mode="json"),
                        }
                    )
                return ResolvedReplayInput(store.resolve_data(raw_id), raw, "raw")
            if not script_input.follow_source:
                return None
        node = self._live_script_input_node(
            script_input, target_node_uid=target_node_uid
        )
        if node is None:
            if not self._manager._provenance_revisions.has_input_producer(script_input):
                raw_id = script_input.revision_id
                if raw_id is not None and store.can_resolve(raw_id):
                    return ResolvedReplayInput(
                        store.resolve_data(raw_id), script_input, "raw"
                    )
            return None
        owner_node = self._manager._tool_graph.nodes.get(target_node_uid or "")
        data = node.data_for_role(script_input.data_role, owner_node=owner_node)
        refreshed = self._script_input_for_node(
            node,
            name=script_input.name,
            source_spec=script_input.parsed_source_spec(),
            data_role=script_input.data_role,
        )
        return ResolvedReplayInput(data, refreshed, "raw")

    def _resolve_recorded_script_input(
        self, script_input: ScriptInput
    ) -> tuple[xr.DataArray, ScriptInput] | None:
        store = self._manager._provenance_revisions
        resolved_id = script_input.resolved_revision_id
        if resolved_id is not None and store.can_resolve(resolved_id):
            return store.resolve_data(resolved_id), script_input
        revision_id = script_input.revision_id
        if revision_id is None or not store.can_resolve(revision_id):
            return None
        data = store.resolve_data(revision_id)
        source_spec = script_input.parsed_source_spec()
        if source_spec is not None:
            data = self._apply_provenance(
                source_spec, data, reason="resolve this recorded input"
            )
        return data, script_input

    def _has_recorded_script_input(
        self,
        script_input: ScriptInput,
    ) -> bool:
        return any(
            revision_id is not None
            and self._manager._provenance_revisions.can_resolve(revision_id)
            for revision_id in (
                script_input.resolved_revision_id,
                script_input.revision_id,
            )
        )

    def _can_use_checkpoint(self, item: ScriptInput, prefer_recorded: bool) -> bool:
        store = self._manager._provenance_revisions
        return (
            item.revision_id is not None
            and store.can_resolve(item.revision_id)
            and (
                prefer_recorded
                or not item.follow_source
                or not store.has_input_producer(item)
            )
        )

    def _live_input_resolver(
        self,
        *,
        target_node_uid: str | None = None,
        live_uids: frozenset[str] | None = None,
        prefer_recorded_revisions: bool = False,
    ) -> LiveInputResolver:
        resolver = _memoized_live_input_resolver(
            lambda item: (
                self._resolve_live_script_input_for_reload(
                    item,
                    target_node_uid=target_node_uid,
                    prefer_recorded_revision=prefer_recorded_revisions,
                )
                if (
                    live_uids is None
                    or item.node_uid in live_uids
                    or self._can_use_checkpoint(item, prefer_recorded_revisions)
                )
                else None
            )
        )
        return typing.cast("LiveInputResolver", resolver)

    def _input_resolution_plan(
        self,
        script_inputs: Sequence[ScriptInput],
        *,
        target_node_uid: str | None = None,
        allow_recorded: bool = True,
        force_live_reload: bool = False,
        reload_files: bool = False,
        reload_node: _ImageToolWrapper | _ManagedWindowNode | None = None,
        prefer_recorded_revisions: bool = False,
    ) -> _InputResolutionPlan:
        root_inputs = tuple(script_inputs)
        actions: list[_InputResolutionAction] = []
        live_uids: set[str] = set()

        def add_action(
            kind: typing.Literal["reload", "refresh", "apply"], uid: str
        ) -> None:
            if (action := (kind, uid)) not in actions:
                actions.append(action)

        def provenance_runnable(
            spec: ToolProvenanceSpec,
            target_uid: str | None,
        ) -> bool:

            def resolve(item: ScriptInput):
                if (
                    self._can_use_checkpoint(item, prefer_recorded_revisions)
                    or (
                        item.follow_source
                        and self._live_script_input_node(
                            item, target_node_uid=target_uid
                        )
                        is not None
                    )
                    or item.node_uid in live_uids
                ):
                    return ResolvedReplayInput(typing.cast("xr.DataArray", None), item)
                return None

            validation = _script_replay_validation(
                spec,
                live_input_resolver=resolve,
                input_store=self._manager._provenance_revisions,
            )
            return validation.permissive_replayable

        def plan_inputs(
            inputs: Sequence[ScriptInput],
            target_uid: str | None,
            force: bool,
            visiting: frozenset[str],
        ) -> str | None:
            for script_input in inputs:
                reason = plan_input(
                    script_input,
                    target_uid,
                    force,
                    visiting,
                )
                if reason is not None:
                    return reason
            return None

        def plan_node(
            node: _ImageToolWrapper | _ManagedWindowNode,
            force: bool,
            visiting: frozenset[str],
        ) -> str | None:
            if not node.is_imagetool and node.tool_window is None:
                return "This tool cannot be reloaded directly."
            if node.uid in visiting:
                return "The named inputs contain a dependency cycle."
            visiting = visiting | {node.uid}

            extension_reason = self._manager._extensions.unavailable_reason_for_node(
                node.uid
            )
            if extension_reason is not None:
                return extension_reason

            operations = self._manager._operations
            if operations.graph.owns_inputs(node.uid):
                if force or node is reload_node:
                    if problem := operations.reload_problem(node.uid):
                        return problem
                    add_action("reload", node.uid)
                else:
                    add_action("refresh", node.uid)
                return None

            tool = node.tool_window
            if tool is not None:
                inputs = tool.script_inputs
                if not inputs:
                    return "This tool does not have recorded source inputs."
                if reason := plan_inputs(
                    inputs,
                    node.uid,
                    force,
                    visiting,
                ):
                    return reason
                add_action("apply", node.uid)
                return None

            if node.imagetool is None:
                if node.pending_workspace_memory_payload is None:
                    return "This ImageTool window is not open."
                spec = node.provenance_spec
                script_inputs = (
                    spec.replay_inputs
                    if spec is not None and spec.kind == "script"
                    else ()
                )
                if script_inputs and (
                    reason := plan_inputs(
                        script_inputs,
                        node.uid,
                        False,
                        visiting,
                    )
                ):
                    return reason
                reason = self._pending_imagetool_reload_unavailable_reason(
                    node,
                    resolved_live_uids=(
                        frozenset(live_uids) if script_inputs else None
                    ),
                )
                if reason is None:
                    add_action("reload", node.uid)
                return reason
            spec = node.provenance_spec
            if node.slicer_area._direct_reloadable():
                add_action("reload", node.uid)
                return None
            if spec is not None and spec.kind == "script" and spec.replay_inputs:
                if reason := plan_inputs(
                    spec.replay_inputs,
                    node.uid,
                    False,
                    visiting,
                ):
                    return reason
                if not provenance_runnable(spec, node.uid):
                    return "This result contains code that cannot be replayed."
                add_action("reload", node.uid)
                return None
            if node.slicer_area._provenance_reloadable():
                add_action("reload", node.uid)
                return None
            if (
                spec is not None
                and (spec.kind == "file" or has_file_load_source(spec))
                and (
                    reason := self._file_load_source_unavailable_reason(
                        spec, "This result"
                    )
                )
            ):
                return reason
            if spec is not None and spec.kind == "script" and not spec.replay_inputs:
                return "This result has no recorded inputs."
            return node.slicer_area._local_reload_unavailable_reason()

        def plan_input(
            script_input: ScriptInput,
            target_uid: str | None,
            force: bool,
            visiting: frozenset[str],
        ) -> str | None:
            if (
                script_input.revision_id is not None
                and self._manager._provenance_revisions.can_resolve(
                    script_input.revision_id
                )
                and (
                    prefer_recorded_revisions
                    or not script_input.follow_source
                    or (
                        not self._manager._provenance_revisions.has_input_producer(
                            script_input
                        )
                        and self._manager._tool_graph.nodes.get(
                            script_input.node_uid or ""
                        )
                        is None
                    )
                )
            ):
                return None
            source_uid = script_input.node_uid if script_input.follow_source else None
            if source_uid is not None and source_uid == target_uid:
                return "The named inputs contain a dependency cycle."
            if reload_files and source_uid is not None:
                # A live window can still show an older version of a file.
                # Share its Reload with other branches of this command.
                force |= any(self._manager._operations.reload_paths(source_uid))
            if (
                source_uid is not None
                and self._live_script_input_node(
                    script_input, target_node_uid=target_uid
                )
                is not None
                and not force
            ):
                live_uids.add(typing.cast("str", script_input.node_uid))
                return None
            if not allow_recorded:
                return f"{script_input.label} is not available in this Manager."

            source = (
                None
                if source_uid is None
                else self._manager._tool_graph.nodes.get(source_uid)
            )
            if source is not None:
                boundary = source
                if not source.tool_script_inputs and not isinstance(
                    source, _ImageToolWrapper
                ):
                    boundary = None
                    if source.is_imagetool:
                        boundary = self._reload_boundary_for_child(source.uid) or source
                if boundary is not None:
                    action_count = len(actions)
                    previous_live_uids = set(live_uids)
                    reason = plan_node(boundary, force, visiting)
                    if reason is None:
                        if boundary.uid != source.uid:
                            add_action("refresh", source.uid)
                        live_uids.add(source.uid)
                        return None
                    if force:
                        return reason
                    del actions[action_count:]
                    live_uids.intersection_update(previous_live_uids)
                elif force:
                    return f"{script_input.label} is not connected to a reload source."

            store = self._manager._provenance_revisions
            key = script_input.producer_revision_id
            if key is not None and store.has_native_producer(key):
                for path in store.file_paths(key):
                    if not pathlib.Path(path).exists():
                        return (
                            f"The source file for {script_input.label} "
                            f"is not available:\n{path}"
                        )
                return None
            spec = store.input_producer(script_input)
            if spec is None:
                return f"{script_input.label} has no recorded reload source."
            if spec.kind == "file" or has_file_load_source(spec):
                if reason := self._file_load_source_unavailable_reason(
                    spec, script_input.label
                ):
                    return reason
                if spec.kind == "file":
                    return None
            if spec.kind != "script":
                return f"{script_input.label} has no replayable recorded provenance."
            reason = plan_inputs(
                spec.replay_inputs,
                target_uid,
                False,
                visiting,
            )
            if reason is not None:
                return reason
            if not provenance_runnable(spec, target_uid):
                return f"{script_input.label} contains code that cannot be replayed."
            return None

        unavailable_reason = (
            plan_inputs(
                root_inputs,
                target_node_uid,
                force_live_reload,
                frozenset(),
            )
            if reload_node is None
            else plan_node(reload_node, force_live_reload, frozenset())
        )
        return _InputResolutionPlan(
            target_node_uid,
            root_inputs,
            tuple(actions),
            frozenset(live_uids),
            unavailable_reason,
        )

    def _validate_detached_replacement(
        self,
        node: _ManagedWindowNode,
        provenance_spec: ToolProvenanceSpec | None,
    ) -> None:
        if provenance_spec is None or provenance_spec.kind != "script":
            return
        if self._manager._dependency_tracker.would_create_script_input_cycle(
            node.uid,
            provenance_spec.replay_inputs,
        ):
            raise ValueError(
                "Cannot replace this ImageTool because its named inputs would create "
                "a dependency cycle."
            )

    def _execute_input_resolution_plan(
        self,
        plan: _InputResolutionPlan,
        *,
        allow_recorded: bool = True,
        reloaded_uids: set[str],
    ) -> _InputResolutionPlan | typing.Literal["deferred", "failed"]:
        if plan.unavailable_reason is not None:
            return "failed"
        deferred = False
        target_uid = plan.target_uid
        if target_uid is None:
            return "failed"
        tracker = self._manager._dependency_tracker
        for kind, uid in plan.actions:
            node = self._manager._tool_graph.nodes.get(uid)
            if node is None:
                return "failed"
            if kind != "refresh" and uid in reloaded_uids:
                continue
            if (
                kind == "apply"
                and node.source_state == "fresh"
                and self.dependency_status_for_uid(uid) == "current"
                and any(
                    item.node_uid in plan.live_uids for item in node.tool_script_inputs
                )
            ):
                reloaded_uids.add(uid)
                continue
            if kind == "reload":
                if self._manager._operations.graph.owns_inputs(uid):
                    self._manager._operations.update(
                        uid, reload=True, reloaded_uids=reloaded_uids
                    )
                elif self._node_can_reload_script_inputs(node):
                    self._reload_script_derived_target(
                        uid,
                        continuation_uids=() if target_uid == uid else (target_uid,),
                        reloaded_uids=reloaded_uids,
                    )
                elif node.reload_source_data():
                    reloaded_uids.add(uid)
                updated = uid in reloaded_uids
            elif kind == "refresh":
                updated = self._refresh_source_chain_to_uid(uid)
            else:
                updated = self._refresh_tool_inputs(
                    uid,
                    allow_recorded=True,
                    continuation_uids=() if target_uid == uid else (target_uid,),
                    reloaded_uids=reloaded_uids,
                )
            if updated:
                continue

            tool = node.tool_window
            blocker = (
                node if tool is not None and tool._source_refresh_deferred else None
            )
            if blocker is None and not isinstance(node, _ImageToolWrapper):
                boundary = self._reload_boundary_for_child(uid)
                boundary_tool = None if boundary is None else boundary.tool_window
                if boundary_tool is not None and boundary_tool._source_refresh_deferred:
                    blocker = boundary
            if blocker is None:
                if tracker.source_refresh_queued(uid, target_uid):
                    deferred = True
                    continue
                return "failed"
            if blocker.uid != uid:
                tracker.queue_source_refresh(blocker.uid, uid)
            tracker.queue_source_refresh(uid, target_uid)
            deferred = True
        if deferred:
            return "deferred"
        plan = self._input_resolution_plan(
            plan.script_inputs,
            target_node_uid=target_uid,
            allow_recorded=allow_recorded,
        )
        return (
            plan if plan.unavailable_reason is None and not plan.actions else "failed"
        )

    def _rebuild_tool_inputs(
        self,
        inputs: Sequence[ScriptInput],
        uid: str,
        resolve_live: LiveInputResolver,
        *,
        allow_recorded: bool,
        files: FileReads | None = None,
    ) -> tuple[
        dict[str, xr.DataArray], tuple[ScriptInput, ...], _ProvenanceRevisionStore
    ]:
        store = self._manager._provenance_revisions
        revisions = store.stage()
        values, refreshed = rebuild_script_inputs(
            inputs,
            input_store=store,
            live_input_resolver=resolve_live,
            files=files,
            routine_source=self._manager._extensions.execution.routine_source,
            extension_loader_executor=self._manager._extensions.replay_loader,
            authorize=self._provenance_execution_authorizer(
                reason="reload this tool input"
            ),
            allow_recorded=allow_recorded,
            _capture_input_revision=functools.partial(
                store.capture_rebuilt_input, revisions, source_owner_uid=uid
            ),
        )
        return values, refreshed, revisions

    def _refresh_tool_inputs(
        self,
        target_uid: str,
        *,
        allow_recorded: bool,
        continuation_uids: Sequence[str] = (),
        force_live_reload: bool = False,
        reloaded_uids: set[str] | None = None,
    ) -> bool:
        reloaded_uids = set() if reloaded_uids is None else reloaded_uids
        if target_uid in reloaded_uids:
            return True
        if self._manager._operations.graph.owns_inputs(target_uid):
            return self._manager._operations.update(
                target_uid, reload=force_live_reload, reloaded_uids=reloaded_uids
            )
        if target_uid in self._tool_input_refresh_uids:
            return False
        self._tool_input_refresh_uids.add(target_uid)
        try:
            node = self._manager._child_node(target_uid)
            tool = node.tool_window
            inputs = () if tool is None else tool.script_inputs
            if tool is None or not inputs:
                self._manager._dependency_tracker.discard_source_refresh_chain(
                    target_uid
                )
                return False

            def fail_refresh() -> bool:
                self._manager._dependency_tracker.discard_source_refresh_chain(
                    target_uid
                )
                return False

            def defer_refresh() -> bool:
                for continuation_uid in continuation_uids:
                    self._manager._dependency_tracker.queue_source_refresh(
                        target_uid,
                        continuation_uid,
                    )
                return False

            if tool._source_refresh_deferred:
                return defer_refresh()

            plan = self._input_resolution_plan(
                inputs,
                target_node_uid=target_uid,
                allow_recorded=allow_recorded,
                force_live_reload=force_live_reload,
            )
            plan = self._execute_input_resolution_plan(
                plan,
                allow_recorded=allow_recorded,
                reloaded_uids=reloaded_uids,
            )
            if plan == "deferred":
                return defer_refresh()
            if plan == "failed":
                return fail_refresh()
            try:
                resolved, refreshed_inputs, revisions = self._rebuild_tool_inputs(
                    plan.script_inputs,
                    target_uid,
                    self._live_input_resolver(
                        target_node_uid=plan.target_uid,
                        live_uids=plan.live_uids,
                    ),
                    allow_recorded=allow_recorded,
                )
                with node._suspend_descendant_propagation():
                    updated = tool._apply_inputs(
                        resolved,
                        refreshed_inputs,
                        on_commit=lambda: self._manager._provenance_revisions.merge(
                            revisions
                        ),
                        publication_context=(
                            self._manager._workspace_controller.local_provenance_change
                        ),
                    )
            except _TrustedProvenanceReplayCancelled:
                return fail_refresh()
            except Exception as exc:
                if not isinstance(exc, ReplayGraphError):
                    logger.exception(
                        "Failed to update %s from named Manager inputs", tool.tool_name
                    )
                self._propagate_source_state_from_uid(node.uid, "unavailable")
                return fail_refresh()

            node._sync_input_readers()
            if updated:
                self._propagate_source_change_from_uid(target_uid)
                self._resume_pending_source_refreshes(target_uid)
            elif tool.source_state != "fresh":
                self._propagate_source_state_from_uid(target_uid, tool.source_state)
                if tool._source_refresh_deferred:
                    defer_refresh()
                else:
                    fail_refresh()
            node._notify_change(_ManagedNodeChange.ROW)
            if updated:
                reloaded_uids.add(target_uid)
            return updated
        finally:
            self._tool_input_refresh_uids.discard(target_uid)

    def _script_input_unavailable_reason(
        self,
        script_input: ScriptInput,
        *,
        target_node_uid: str | None = None,
        prefer_recorded_revisions: bool = False,
    ) -> str | None:
        return self._input_resolution_plan(
            (script_input,),
            target_node_uid=target_node_uid,
            prefer_recorded_revisions=prefer_recorded_revisions,
        ).unavailable_reason

    def _rebuild_script_provenance(
        self,
        spec: ToolProvenanceSpec,
        *,
        target_node_uid: str | None = None,
        program_id: str | None = None,
        authorization: object | None = None,
        authorize: ExecutionAuthorizer | None = None,
        prefer_recorded_revisions: bool = False,
        files: FileReads | None = None,
        staged_resolver: LiveInputResolver | None = None,
    ) -> _ProvenanceReplayResult:
        resolve_live = staged_resolver or self._live_input_resolver(
            target_node_uid=target_node_uid,
            prefer_recorded_revisions=prefer_recorded_revisions,
        )

        def authorize_program(entries):
            if authorization is None:
                located_entries = entries
                if target_node_uid is not None or program_id is not None:
                    from erlab.interactive.imagetool.manager._workspace._trust import (
                        _revision_location,
                        locate_replay_code_entries,
                        provenance_location,
                    )

                    if program_id is not None:
                        location = _revision_location(program_id)
                    else:
                        node = self._manager._tool_graph.nodes.get(
                            target_node_uid or ""
                        )
                        if node is None:
                            raise _TrustedProvenanceReplayCancelled
                        location = provenance_location(self._manager, node.uid)

                    located_entries = locate_replay_code_entries(
                        self._manager._provenance_revisions,
                        spec,
                        entries,
                        location_prefix=location,
                        skip_producer=lambda item: resolve_live(item) is not None,
                    )
                capability = (
                    self._authorize_provenance_execution(
                        located_entries, reason="reload this result"
                    )
                    if authorize is None
                    else authorize(located_entries)
                )
                if not execution_capability_allows(capability, entries):
                    raise _TrustedProvenanceReplayCancelled
                return capability
            return authorization

        revisions = self._manager._provenance_revisions.stage()
        data, rebuilt_spec = rebuild_script_provenance(
            spec,
            input_store=self._manager._provenance_revisions,
            live_input_resolver=resolve_live,
            routine_source=self._manager._extensions.execution.routine_source,
            extension_loader_executor=self._manager._extensions.replay_loader,
            authorize=authorize_program,
            files=files,
            _capture_input_revision=functools.partial(
                self._manager._provenance_revisions.capture_rebuilt_input,
                revisions,
                source_owner_uid=target_node_uid,
            ),
        )
        return _ProvenanceReplayResult(
            data=data,
            provenance_spec=rebuilt_spec,
            revisions=revisions,
        )

    def _node_can_reload_script_inputs(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> bool:
        spec = node.provenance_spec
        return (
            node.is_imagetool
            and self._manager._extensions.unavailable_reason_for_node(node.uid) is None
            and spec is not None
            and spec.kind == "script"
            and bool(spec.replay_inputs)
            and self._node_reload_unavailable_reason(node) is None
        )

    def _node_reload_unavailable_reason(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> str | None:
        if not node.is_imagetool:
            return "This tool cannot be reloaded directly."
        return self._input_resolution_plan(
            (),
            target_node_uid=node.uid,
            reload_node=node,
        ).unavailable_reason

    def _pending_imagetool_reload_unavailable_reason(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        *,
        resolved_live_uids: frozenset[str] | None = None,
    ) -> str | None:
        spec = node.provenance_spec
        extension_reason = self._manager._extensions.unavailable_reason_for_node(
            node.uid
        )
        if extension_reason is not None:
            return extension_reason
        if spec is not None:
            if can_reload_without_trust(
                spec,
                extension_status_resolver=self._manager._extensions.capability_status,
            ):
                return None
            if spec.kind == "file" or has_file_load_source(spec):
                reason = self._file_load_source_unavailable_reason(spec, "This result")
                if reason is not None:
                    return reason
        if spec is not None and spec.kind == "script":
            if spec.replay_inputs and resolved_live_uids is None:
                plan = self._input_resolution_plan(
                    spec.replay_inputs,
                    target_node_uid=node.uid,
                )
                if plan.unavailable_reason is not None:
                    return plan.unavailable_reason
                resolved_live_uids = plan.live_uids

            store = self._manager._provenance_revisions

            def resolve_live(item: ScriptInput):
                if (
                    item.node_uid in (resolved_live_uids or ())
                    or (
                        self._has_recorded_script_input(item)
                        and (
                            not item.follow_source or not store.has_input_producer(item)
                        )
                    )
                    or (
                        resolved_live_uids is None
                        and self._live_script_input_node(
                            item,
                            target_node_uid=node.uid,
                        )
                        is not None
                    )
                ):
                    return ResolvedReplayInput(typing.cast("xr.DataArray", None), item)
                return None

            validation = _script_replay_validation(
                spec,
                live_input_resolver=resolve_live,
                input_store=self._manager._provenance_revisions,
            )
            if validation.permissive_replayable:
                return None
            return "The recorded script steps cannot be reloaded."
        details = node._load_source_details()
        if details is None:
            return "This data does not have a reloadable source."
        if not details.path.exists():
            return f"The source file is not available:\n{details.path}"
        if details.load_code is None:
            return "The source file does not have loader information."
        return None

    def _script_reload_from_slicer_area(
        self,
        slicer_area: erlab.interactive.imagetool.viewer.ImageSlicerArea,
        *,
        execute: bool,
    ) -> bool:
        target = self._manager.target_from_slicer_area(slicer_area)
        if target is None:
            return False
        if not self._node_can_reload_script_inputs(
            self._manager._node_for_target(target)
        ):
            return False
        return not execute or self._reload_script_derived_target(target)

    def _provenance_source_uids(self, nodes: Iterable[_ManagedWindowNode]) -> set[str]:
        """Find source windows, including closed windows in a recorded input."""
        pending: list[ScriptInput] = []
        sources: set[str] = set()
        graph = self._manager._operations.graph
        for node in nodes:
            if graph.owns_inputs(node.uid):
                sources.update(graph.followed_entries(node.uid))
            # A figure can still refresh an embedded snapshot even when its
            # source is absent from the graph and the tool data references.
            if node.tool_window is not None:
                sources.update(node.tool_window._persistence_reference_node_uids())
            elif node.pending_workspace_payload_kind == "tool":
                recipe = figure_source_storage.workspace_figure_recipe(
                    node.pending_workspace_payload_attrs or {}
                )
                if recipe is not None:
                    sources.update(recipe._source_node_uids())
            pending.extend(node.dependency_inputs)
        for item in self._manager._provenance_revisions.script_inputs(pending):
            if item.node_uid is not None:
                sources.add(item.node_uid)
        return sources

    def _rebase_loaded_workspace_dependency_refs(
        self,
        loaded_targets_by_uid: Mapping[str, int | str],
        *,
        replace: bool = False,
        fork_revisions: Mapping[str, _ProvenanceRevision] | None = None,
        document: GraphDocument | None = None,
    ) -> tuple[dict[str, str], Mapping[str, str]]:
        uid_map: dict[str, str] = {}
        nodes = []
        for saved_uid, target in loaded_targets_by_uid.items():
            try:
                node = self._manager._node_for_target(target)
            except KeyError:
                continue
            nodes.append(node)
            if node.uid != saved_uid:
                uid_map[saved_uid] = node.uid
        closed = self._provenance_source_uids(nodes) - loaded_targets_by_uid.keys()
        if document is not None:
            # An unselected window can still supply a recorded input. Give the
            # graph and its history the same ID for each closed source.
            closed.update(document.entries.keys() - loaded_targets_by_uid.keys())
            closed.update(document.closed)
            # After a rebind, only the accepted calculation may still refer to
            # a closed window. No live recipe follows that input anymore.
            closed.update(
                uid
                for record in document.revisions.values()
                for _, _, uid in record.origins
                if uid is not None and uid not in loaded_targets_by_uid
            )
        for uid in closed:
            if replace and uid not in self._manager._tool_graph.nodes:
                # Preserve signed revision locations when reopening the same document.
                self._manager._tool_graph.consume_uid(uid)
                uid_map[uid] = uid
            else:
                uid_map[uid] = uuid.uuid4().hex
        if not fork_revisions and all(old == new for old, new in uid_map.items()):
            return uid_map, {}
        revision_ids = self._rebase_node_dependency_refs(
            loaded_targets_by_uid.values(),
            uid_map,
            fork_revisions=fork_revisions,
            graph_revisions=() if document is None else document.revisions.keys(),
        )
        return uid_map, revision_ids

    @staticmethod
    def _rebase_tool_data_reference_node_uids(
        references: Mapping[str, Mapping[str, typing.Any]],
        uid_map: Mapping[str, str],
    ) -> dict[str, dict[str, typing.Any]]:
        rebased = {name: dict(reference) for name, reference in references.items()}
        for reference in rebased.values():
            if reference.get("kind") != "manager_node":
                continue
            node_uid = reference.get("node_uid")
            if isinstance(node_uid, str) and node_uid in uid_map:
                reference["node_uid"] = uid_map[node_uid]
        return rebased

    def _rebase_node_dependency_refs(
        self,
        targets: Iterable[int | str],
        uid_map: Mapping[str, str],
        *,
        fork_revisions: Mapping[str, _ProvenanceRevision] | None = None,
        graph_revisions: Collection[str] = (),
    ) -> Mapping[str, str]:
        """Rebase all framework and tool-owned references for selected nodes."""
        if not uid_map and not fork_revisions:
            return {}

        nodes = []
        store = self._manager._provenance_revisions
        compact_roots: set[str] = set(fork_revisions or ())
        for target in targets:
            try:
                node = self._manager._node_for_target(target)
            except KeyError:
                continue
            nodes.append(node)
            compact_roots.update(
                item.producer_revision_id
                for item in store.script_inputs(
                    node.dependency_inputs,
                    inline_only=True,
                )
                if item.producer_revision_id is not None
                and store.has_input_producer(item)
            )
            compact_roots.update(node.active_revision_ids())

        if not compact_roots and not graph_revisions:
            self._rebase_owned_node_uids(nodes, uid_map)
            return {}

        applied = []
        with store.normalize_provenance_revisions(
            lambda spec: rebase_script_input_node_uids(spec, uid_map),
            roots=compact_roots,
            source_owner_uids=uid_map,
            fork_revisions=fork_revisions,
            graph_revisions=graph_revisions,
        ) as revision_ids:
            try:
                for node in nodes:
                    snapshot, changed = node.remap_provenance_owners(
                        lambda spec: _remap_provenance_revision_ids(spec, revision_ids),
                        revision_ids=revision_ids,
                    )
                    if changed:
                        applied.append((node, snapshot))
                self._rebase_owned_node_uids(nodes, uid_map)
                for node, _snapshot in applied:
                    node.commit_provenance_owner_remap()
            except Exception:
                for node, snapshot in reversed(applied):
                    node.restore_provenance_owners(snapshot)
                raise
        return revision_ids

    def _rebase_owned_node_uids(
        self,
        nodes: Iterable[_ImageToolWrapper | _ManagedWindowNode],
        uid_map: Mapping[str, str],
    ) -> None:
        for node in nodes:
            if node.tool_window is not None:
                tool = node.tool_window
                rebased_inputs = rebase_script_inputs_node_uids(
                    tool.script_inputs,
                    uid_map,
                )
                if rebased_inputs != tool.script_inputs:
                    tool.set_script_inputs(
                        rebased_inputs,
                        primary_input=tool.primary_input,
                        auto_update=tool.source_auto_update,
                        state=tool.source_state,
                    )
                tool.rebase_source_node_uids(uid_map)
                references = node._workspace_tool_data_references
                rebased_references = self._rebase_tool_data_reference_node_uids(
                    references, uid_map
                )
                if rebased_references != references:
                    node._set_workspace_tool_data_references(rebased_references)
            elif node.pending_workspace_payload_kind == "tool":
                self._rebase_pending_tool(node, uid_map)
            elif (spec := node.persistence_provenance_spec) is not None:
                rebased = rebase_script_input_node_uids(spec, uid_map)
                if rebased != spec:
                    node.set_displayed_provenance(rebased, advance_snapshot=False)

    def _rebase_pending_tool(
        self, node: _ManagedWindowNode, uid_map: Mapping[str, str]
    ) -> None:
        """Remap both the saved snapshot and the inputs for the next Refresh."""
        attrs = node.pending_workspace_payload_attrs
        if attrs is None or not uid_map:
            return
        tool_cls = erlab.interactive.utils.ToolWindow
        updates: dict[str, typing.Any] = {}
        inputs, primary = tool_cls._saved_script_input_metadata(attrs)
        rebased = rebase_script_inputs_node_uids(inputs, uid_map)
        if rebased != inputs:
            updates.update(tool_cls._saved_script_input_attrs(rebased, primary))

        references = tool_cls._saved_tool_data_references_from_metadata(attrs)
        remapped = self._rebase_tool_data_reference_node_uids(references, uid_map)
        if remapped != references:
            # Refresh follows the imported window. The saved data still use
            # the original IDs until the tool gets a new backing file.
            node.pending_workspace_source_uids = {
                remapped[name]["node_uid"]: reference["node_uid"]
                for name, reference in references.items()
                if remapped[name] != reference
            }
            updates[_persistence_constants.TOOL_DATA_REFERENCES_ATTR] = json.dumps(
                remapped
            )

        recipe = figure_source_storage.workspace_figure_recipe(attrs)
        if recipe is not None:
            updated_recipe = recipe._rebase_sources(uid_map)
            if updated_recipe is not recipe:
                updates["tool_state"] = erlab.interactive.utils._model_dump_json(
                    updated_recipe
                )
        if updates:
            attrs.update(updates)
            node.update_pending_workspace_payload_attrs(attrs)

    def _selected_reload_candidates(
        self,
    ) -> tuple[list[int | str], dict[int | str, list[str]], str | None] | None:
        selected_roots = self._manager.tree_view.selected_imagetool_indices
        selected_children = self._manager.tree_view.selected_childtool_uids
        if not selected_roots and not selected_children:
            return None

        reload_targets: list[int | str] = []
        seen_targets: set[int | str] = set()
        child_targets: dict[int | str, list[str]] = {}

        def _add_reload_target(target: int | str) -> None:
            if target in seen_targets:
                return
            seen_targets.add(target)
            reload_targets.append(target)

        for index in selected_roots:
            unavailable_reason = self._reload_unavailable_reason_for_target(index)
            if unavailable_reason is not None:
                return [], {}, unavailable_reason
            _add_reload_target(index)

        for uid in selected_children:
            reload_target = self._reload_target_for_child(uid)
            if reload_target is None:
                return [], {}, self._reload_unavailable_reason_for_child(uid)
            if problem := self._graph_reload_problem(reload_target):
                return [], {}, problem
            _add_reload_target(reload_target)
            if reload_target != uid:
                child_targets.setdefault(reload_target, []).append(uid)

        return reload_targets, child_targets, None

    def _reload_boundary_for_child(
        self, uid: str
    ) -> _ImageToolWrapper | _ManagedWindowNode | None:
        try:
            current: _ImageToolWrapper | _ManagedWindowNode = self._manager._child_node(
                uid
            )
        except KeyError:
            return None
        if not current.has_source_binding:
            return None

        reload_boundary: _ImageToolWrapper | _ManagedWindowNode | None = None
        while True:
            if (
                self._manager._operations.graph.owns_inputs(current.uid)
                or current.tool_script_inputs
            ):
                return current
            if (
                current.is_imagetool
                and self._node_reload_unavailable_reason(current) is None
            ):
                reload_boundary = current
            if isinstance(current, _ImageToolWrapper):
                break
            try:
                current = self._manager._parent_node(current)
            except KeyError:
                break
        return reload_boundary

    def _reload_target_for_child(self, uid: str) -> int | str | None:
        if self._manager._operations.graph.owns_inputs(uid):
            return uid
        boundary = self._reload_boundary_for_child(uid)
        if boundary is None:
            return None
        if boundary.tool_script_inputs and not boundary.can_reload_source_data():
            return None
        if isinstance(boundary, _ImageToolWrapper):
            return boundary.index
        return boundary.uid

    def _reload_unavailable_reason_for_child(self, uid: str) -> str:
        try:
            current = self._manager._child_node(uid)
        except KeyError:
            return "The selected tool is no longer available. Select an open item."
        if not current.has_source_binding:
            return (
                "This tool does not have a recorded source input. Reopen or "
                "recreate it from reloadable ImageTool data to enable reload."
            )
        boundary = self._reload_boundary_for_child(uid)
        if boundary is not None and boundary.tool_script_inputs:
            return boundary.reload_unavailable_reason() or (
                "One or more named inputs cannot be reloaded. Restore or reopen "
                "the missing inputs, then try again."
            )
        return (
            "This tool cannot reload because its source chain has no reloadable "
            "ImageTool. Restore or reopen the source data, then try again."
        )

    def _graph_reload_problem(self, target: int | str) -> str | None:
        operations = self._manager._operations
        uid = self._manager._node_for_target(target).uid
        return (
            operations.reload_problem(uid)
            if operations.graph.owns_inputs(uid)
            else None
        )

    def _reload_unavailable_reason_for_target(self, target: int | str) -> str | None:
        try:
            node = self._manager._node_for_target(target)
        except KeyError:
            return "The selected item is no longer available. Select an open item."
        if self._manager._operations.graph.owns_inputs(node.uid):
            return self._manager._operations.reload_problem(node.uid)
        if isinstance(target, str):
            if (boundary := self._reload_target_for_child(target)) is not None:
                return self._graph_reload_problem(boundary)
            return self._reload_unavailable_reason_for_child(target)
        return self._node_reload_unavailable_reason(node)

    def _reload_source_chain_for_child(self, uid: str) -> bool:
        reload_target = self._reload_target_for_child(uid)
        if reload_target is None:
            return False
        return self._reload_target_with_continuations(
            reload_target,
            () if reload_target == uid else (uid,),
        )

    def _script_uses_graph(self, node: _ManagedWindowNode) -> bool:
        """Stage named inputs together, including the first update of a saved script."""
        if not node.is_imagetool or node.has_source_binding:
            return False
        spec = node.provenance_spec
        return spec is not None and spec.kind == "script" and bool(spec.replay_inputs)

    def _stageable_selection(self, uid: str, roots: Collection[str]) -> bool:
        """Keep a selected chain of older slices in the source transaction."""
        node = self._manager._node_for_target(uid)
        while node.uid not in roots:
            if (
                not node.is_imagetool
                or not node.has_source_binding
                or node.output_id is not None
            ):
                return False
            node = self._manager._parent_node(node)
        return True

    def _reload_target_with_continuations(
        self,
        target: int | str,
        target_uids: Sequence[str],
        *,
        reloaded_uids: set[str] | None = None,
        additional: Sequence[str] = (),
        also_open: Sequence[str] = (),
    ) -> bool:
        node = self._manager._node_for_target(target)
        reloaded_uids = set() if reloaded_uids is None else reloaded_uids
        if node.uid in reloaded_uids:
            reloaded = True
        elif self._manager._operations.graph.owns_inputs(
            node.uid
        ) or self._script_uses_graph(node):
            roots = {node.uid, *additional}
            selections = [
                uid for uid in target_uids if self._stageable_selection(uid, roots)
            ]
            reloaded = self._manager._operations.update(
                node.uid,
                reload=True,
                reloaded_uids=reloaded_uids,
                additional=(*additional, *selections),
                also_open=also_open,
            )
        elif node.tool_script_inputs:
            reloaded = self._refresh_tool_inputs(
                node.uid,
                allow_recorded=True,
                continuation_uids=target_uids,
                force_live_reload=True,
                reloaded_uids=reloaded_uids,
            )
        elif self._node_can_reload_script_inputs(node):
            reloaded = self._reload_script_derived_target(
                target,
                continuation_uids=target_uids,
                reloaded_uids=reloaded_uids,
                reload_files=True,
            )
        else:
            reloaded = node.reload_source_data()
            if reloaded:
                reloaded_uids.add(node.uid)
        if not reloaded:
            tool = node.tool_window
            if (
                tool is not None
                and tool.source_state == "stale"
                and tool._source_refresh_deferred
            ):
                for target_uid in target_uids:
                    self._manager._dependency_tracker.queue_source_refresh(
                        node.uid,
                        target_uid,
                    )
            return False
        if node.uid not in reloaded_uids:
            # A successful fork did not update the source for these continuations.
            return not target_uids
        refreshed = True
        for target_uid in target_uids:
            if target_uid not in reloaded_uids:
                refreshed &= self._refresh_source_chain_to_uid(target_uid)
        return refreshed

    def show_selected_source_updates(self) -> None:
        """Show automatic update controls for the selected child window."""
        uid = self._manager._selected_source_update_child_uid()
        if uid is None:
            return
        self._manager._child_node(uid).show_source_update_dialog(parent=self._manager)

    def _checkpoint_sources(self, uid: str) -> tuple[str, ...]:
        """Return explicit live inputs for a Manager calculation outside the graph."""
        node = self._manager._tool_graph.nodes.get(uid)
        if node is None:
            return ()
        if (
            node.is_imagetool
            and node.has_source_binding
            and node.parent_uid is not None
        ):
            return (node.parent_uid,)
        return self._manager._dependency_tracker.source_uids(uid)

    def _evaluate_checkpoint(
        self,
        node: _ManagedWindowNode | None,
        program: CheckpointProgram,
        inputs: Mapping[Binding, tuple[str, xr.DataArray]],
        files: FileReads,
        authorize: ExecutionAuthorizer,
    ) -> _ProvenanceReplayResult:
        """Replay an older ImageTool against the graph's proposed input revisions."""
        if node is not None and node.has_source_binding:
            parent = self._manager._parent_node(node)
            _, raw = inputs[Follow(parent.uid)]
            data = parent._finalize_script_input_data(editable_data(raw))
            source = node.source_spec
            if source is None and node.source_binding is not None:
                source = node.source_binding.materialize(data)
            if source is None:
                raise ValueError(
                    "Update this tool output before refreshing its dependents."
                )
            from erlab.interactive.imagetool.manager._workspace._trust import (
                node_location,
            )

            path = node_location(node.uid)
            entries = provenance_code_trust_entries(
                source, location_prefix=f"{path}/source/provenance"
            )
            resolved = source.apply(
                data,
                routine_source=self._manager._extensions.execution.routine_source,
                authorization=authorize(entries),
            )
            # Compose the history only once the parent has its new revision.
            return _ProvenanceReplayResult(resolved, source)

        if node is None:
            record = self._manager._provenance_revisions.get(program.revision_id)
            if record is None:
                raise ValueError("The recorded calculation is no longer available.")
            uid = record.source_owner_uid
            spec = record.provenance_spec
        else:
            uid = node.uid
            spec = node.provenance_spec
        if spec is None:
            raise ValueError("The recorded calculation is no longer available.")
        if spec.kind == "file":
            data = replay_file_provenance(
                spec,
                files=files,
                routine_source=self._manager._extensions.execution.routine_source,
                extension_loader_executor=self._manager._extensions.replay_loader,
                authorize=authorize,
            )
            return _ProvenanceReplayResult(data, spec)

        return self._rebuild_script_provenance(
            spec,
            target_node_uid=uid,
            program_id=program.producer_id,
            files=files,
            authorize=authorize,
            staged_resolver=self._checkpoint_resolver(uid, inputs, program),
        )

    def _checkpoint_resolver(
        self,
        target_uid: str | None,
        inputs: Mapping[Binding, tuple[str, xr.DataArray]],
        program: CheckpointProgram,
    ) -> LiveInputResolver:
        # Nested programs can reuse the same local input name.
        planned = {source: selected for _, source, selected in program.inputs}
        store = self._manager._provenance_revisions

        def resolve(item: ScriptInput) -> ResolvedReplayInput | None:
            source: Binding | None = None
            if item.follow_source:
                if item.node_uid is not None:
                    source = Follow(item.node_uid, item.data_role)
                elif item.producer_revision_id is not None:
                    recorded = EarlierStep(item.producer_revision_id)
                    if recorded in inputs:
                        source = recorded
            if source is None:
                # Refresh can reuse a saved scan, but must still run a nested
                # calculation with live inputs from this update.
                producer = (
                    store.input_producer(item)
                    if item.follow_source and not program.reload
                    else None
                )
                resolved = self._resolve_live_script_input_for_reload(
                    item,
                    target_node_uid=target_uid,
                    prefer_recorded_revision=not program.reload
                    and not script_input_dependency_refs(
                        producer, input_provenance_resolver=store.input_producer
                    ),
                )
                if resolved is None and has_file_load_source(producer):
                    raise ValueError(
                        f"No saved scan for {item.name!r}. "
                        "Use Reload Data to read the file."
                    )
                return resolved
            binding = planned.get(source, source)
            uid = binding.entry_id if isinstance(binding, Follow) else None
            owner = self._manager._tool_graph.nodes.get(uid or "")
            if binding not in inputs:
                if owner is None:
                    return self._resolve_live_script_input_for_reload(
                        item,
                        target_node_uid=target_uid,
                        prefer_recorded_revision=not program.reload,
                    )
                raise ValueError("A named input changed. Try the update again.")
            key, values = inputs[binding]
            # A followed window can close after its last change. The graph
            # still supplies that revision, even if the recorded one is older.
            raw = editable_data(values)
            token = None
            if owner is not None:
                raw = owner._finalize_script_input_data(raw)
                token = owner.snapshot_token_for_role(item.data_role)
            return ResolvedReplayInput(
                raw,
                item.model_copy(
                    update={
                        # Nested producers retain this binding in their checkpoint.
                        "node_uid": uid,
                        "node_snapshot_token": token,
                        "revision_id": key,
                        "resolved_revision_id": None,
                        "provenance_spec": None,
                        "fallback_role": "raw",
                    }
                ),
            )

        return typing.cast("LiveInputResolver", _memoized_live_input_resolver(resolve))

    def _checkpoint_provenance(
        self, node: _ManagedWindowNode | None, spec: ToolProvenanceSpec
    ) -> ToolProvenanceSpec | None:
        """Bind the description to the inputs installed in this command."""
        if node is not None and node.has_source_binding:
            parent = self._manager._parent_node(node)
            data = parent.current_source_data()
            if node.source_binding is not None:
                node._materialized_source_spec(data)
            return parent.derive_provenance(spec, data)
        if spec.kind != "script":
            return spec
        return spec.with_replay_inputs(
            [self._installed_input(item) for item in spec.replay_inputs]
        )

    def _installed_input(self, item: ScriptInput) -> ScriptInput:
        source = self._manager._tool_graph.nodes.get(item.node_uid or "")
        if source is None or not item.follow_source:
            return item
        return item.model_copy(
            update={
                "node_snapshot_token": source.snapshot_token_for_role(item.data_role),
            }
        )

    def _refresh_source_chain_to_uid(self, uid: str) -> bool:
        if self._manager._operations.graph.owns_inputs(uid):
            return self._manager._operations.update(uid)
        node = self._manager._tool_graph.nodes.get(uid)
        if (
            node is not None
            and not node.has_source_binding
            and self._node_can_reload_script_inputs(node)
        ):
            if (
                node.source_state == "fresh"
                and self.dependency_status_for_uid(uid) == "current"
            ):
                return True
            return self._reload_script_derived_target(uid)
        try:
            node = self._manager._child_node(uid)
        except KeyError:
            return False

        refresh_chain = [node]
        graph = self._manager._operations.graph
        while node.has_source_binding and node.parent_uid is not None:
            try:
                parent = self._manager._parent_node(node)
            except KeyError:
                return False
            if graph.has_recipe(parent.uid):
                if graph.is_stale(parent.uid) and not self._manager._operations.update(
                    parent.uid
                ):
                    return False
                break
            if isinstance(parent, _ImageToolWrapper):
                break
            refresh_chain.append(parent)
            node = parent

        refresh_chain.reverse()
        for index, node in enumerate(refresh_chain):
            current_uid = node.uid

            if not node.has_source_binding or node.source_state == "fresh":
                continue
            updated = node._update_from_parent_source()
            if updated and node.source_state == "fresh":
                self._resume_pending_source_refreshes(current_uid)
                continue
            tool = node.tool_window
            if (
                tool is not None
                and tool.source_state == "stale"
                and tool._source_refresh_deferred
            ):
                for blocker, target in itertools.pairwise(refresh_chain[index:]):
                    self._manager._dependency_tracker.queue_source_refresh(
                        blocker.uid,
                        target.uid,
                    )
                return False
            if node.source_state != "fresh":
                self._propagate_source_state_from_uid(current_uid, node.source_state)
            self._manager._dependency_tracker.pop_source_refreshes(current_uid)
            return False

        try:
            return self._manager._child_node(uid).source_state == "fresh"
        except KeyError:
            return False

    def _resume_pending_source_refreshes(
        self,
        uid: str,
        *,
        require_self_refresh: bool = False,
    ) -> bool:
        target_intents = self._manager._dependency_tracker.pop_source_refresh_intents(
            uid
        )
        # Undo can restore the accepted inputs while an Auto job is running.
        # Only that automatic rerun is obsolete. Keep manual requests.
        graph = self._manager._operations.graph
        if (
            target_intents.get(uid)
            and graph.owns_inputs(uid)
            and not graph.is_stale(uid)
        ):
            del target_intents[uid]
        target_uids = set(target_intents)
        if require_self_refresh and uid not in target_uids:
            self._manager._dependency_tracker.discard_source_refreshes(target_uids)
            return False
        self_refresh = uid in target_uids
        if self_refresh:
            target_uids.remove(uid)
            source = self._manager._tool_graph.nodes.get(uid)
            if (
                target_intents[uid]
                and all(target_intents.values())
                and source is not None
                and source.tool_window is not None
                and not source.tool_window.source_auto_update
            ):
                source._set_source_state("stale")
                return False
            refreshed = bool(
                source is not None
                and source.tool_script_inputs
                and self._refresh_tool_inputs(uid, allow_recorded=True)
            )
            if not refreshed:
                if (
                    source is not None
                    and source.tool_window is not None
                    and source.tool_window._source_refresh_deferred
                ):
                    for target_uid in target_uids:
                        self._manager._dependency_tracker.queue_source_refresh(
                            uid,
                            target_uid,
                        )
                    return True
                self._manager._dependency_tracker.discard_source_refreshes(target_uids)
                return False
        for target_uid in list(target_uids):
            target = self._manager._tool_graph.nodes.get(target_uid)
            if target is None:
                continue
            if target.tool_script_inputs:
                if target.source_state == "fresh" and self.dependency_status_for_uid(
                    target_uid
                ) not in {"changed", "missing"}:
                    continue
                self._refresh_tool_inputs(
                    target_uid,
                    allow_recorded=True,
                )
            else:
                self._refresh_source_chain_to_uid(target_uid)
        return self_refresh

    def _parent_source_data_for_uid(self, uid: str) -> xr.DataArray:
        node = self._manager._child_node(uid)
        parent = self._manager._parent_node(node)
        return parent.current_source_data()

    def _propagate_source_state_from_uid(
        self,
        uid: str,
        state: _ManagedWindowNode._source_state_type,
    ) -> None:
        graph = self._manager._operations.graph
        if state == "fresh" and (not graph.owns_inputs(uid) or graph.is_stale(uid)):
            raise ValueError("A fresh source needs a current calculation")
        source = self._manager._tool_graph.nodes.get(uid)
        if source is not None:
            source._set_source_state(state)
            if state == "fresh" and source.tool_window is not None:
                self._resume_pending_source_refreshes(uid)
        pending = [uid]
        seen = {uid}
        propagated_states = {uid: state}
        while pending:
            source_uid = pending.pop()
            source = self._manager._tool_graph.nodes.get(source_uid)
            if source is None:
                continue

            target_uids: list[str] = []
            for child_uid in source._childtool_indices:
                child = self._manager._tool_graph.nodes.get(child_uid)
                if (
                    child is not None
                    and child.is_imagetool
                    and not graph.has_recipe(child_uid)
                    and child.has_source_binding
                ):
                    target_uids.append(child_uid)
            for dependent_uid in self._manager._dependency_tracker.dependent_uids(
                source_uid
            ):
                dependent = self._manager._tool_graph.nodes.get(dependent_uid)
                if (
                    dependent is not None
                    and not graph.owns_inputs(dependent_uid)
                    and dependent.tool_script_inputs
                ):
                    target_uids.append(dependent_uid)
                elif dependent is not None and dependent.is_imagetool:
                    # A stale calculation has not advanced its snapshot yet.
                    self._manager._operations.sync_checkpoint_state(dependent)

            for target_uid in target_uids:
                if target_uid in seen:
                    continue
                seen.add(target_uid)
                target = self._manager._tool_graph.nodes.get(target_uid)
                if target is None:
                    continue
                target_state = propagated_states[source_uid]
                if target.tool_script_inputs:
                    target_state = self._tool_input_source_state(
                        target,
                        state_overrides=propagated_states,
                    )
                if target_state == "fresh" and (
                    state != "fresh"
                    or target.source_state != "stale"
                    or self._manager._dependency_tracker.status_for_uid(target_uid)
                    != "current"
                ):
                    # A reverted graph edit unblocks only readers of that same
                    # snapshot. Other inputs can still need an actual refresh.
                    continue
                target._set_source_state(target_state)
                propagated_states[target_uid] = target_state
                pending.append(target_uid)

    def _propagate_source_change_from_uid(
        self,
        uid: str,
        parent_data: xr.DataArray | None = None,
        *,
        updated_uids: Collection[str] = (),
        output_id: str | None = None,
    ) -> None:
        graph = self._manager._operations.graph
        if graph.owns_inputs(uid) and graph.is_stale(uid):
            self._propagate_source_state_from_uid(uid, "stale")
            return
        parent = self._manager._node_for_target(uid)
        if parent.is_imagetool and uid in updated_uids:
            # A published script can unblock a manual update queued before
            # the graph first observed the window.
            self._resume_pending_source_refreshes(uid)
        for child_uid in list(parent._childtool_indices):
            if child_uid in updated_uids:
                continue
            try:
                child = self._manager._child_node(child_uid)
            except KeyError:
                continue
            if not child.is_imagetool or (
                output_id is not None and child.legacy_output_id != output_id
            ):
                continue
            if graph.has_recipe(child_uid):
                # The graph signals the first stale transition. A legacy child
                # can have joined the branch since that notification.
                if (
                    child._childtool_indices
                    and graph.is_stale(child_uid)
                    and uid in graph.live_sources(child_uid)
                ):
                    self._propagate_source_state_from_uid(child_uid, child.source_state)
                continue
            if not child.has_source_binding:
                continue
            if (
                parent_data is None
                and child.imagetool is not None
                and child.output_id is None
            ):
                # A hidden parent can still be a deferred workspace payload.
                try:
                    parent_data = parent.current_source_data()
                except Exception:
                    self._propagate_source_state_from_uid(uid, "unavailable")
                    return
            previous_state = child.source_state
            updated = child.handle_parent_source_replaced(parent_data)
            if updated or child.source_state != previous_state:
                self._manager.tree_view.refresh(child_uid)
            if updated:
                self._propagate_source_change_from_uid(
                    child_uid, updated_uids=updated_uids
                )
            elif child.source_state != "fresh":
                self._propagate_source_state_from_uid(child_uid, child.source_state)

    def show_selected(self) -> None:
        """Show selected windows."""
        index_list = self._manager._selected_imagetool_targets()
        for index in index_list:
            self._manager._node_for_target(index).show()

        uid_list = self._manager._selected_tool_uids()

        for uid in uid_list:
            self._manager.show_childtool(uid)

    def hide_selected(self) -> None:
        """Hide selected windows."""
        for index in self._manager._selected_imagetool_targets():
            self._manager._node_for_target(index).hide()
        for uid in self._manager._selected_tool_uids():
            self._manager.get_childtool(uid).hide()

    def hide_all(self) -> None:
        """Hide all windows."""
        for node in self._manager._tool_graph.nodes.values():
            node.hide()

    def reload_selected(self) -> None:
        selected_reload_candidates = self._selected_reload_candidates()
        if selected_reload_candidates is None:
            return

        reload_targets, child_targets, unavailable_reason = selected_reload_candidates
        if unavailable_reason is not None:
            erlab.interactive.utils._show_reload_unavailable_dialog(
                self._manager,
                unavailable_reason,
            )
            return

        selected = {
            self._manager._node_for_target(target).uid: target
            for target in reload_targets
        }
        graph = self._manager._operations.graph
        scripts = {
            uid
            for uid in selected
            if not graph.owns_inputs(uid)
            and self._script_uses_graph(self._manager._node_for_target(uid))
        }
        try:
            groups = graph.plan_reloads(selected, scripts=scripts)
        except CycleError:
            erlab.interactive.utils._show_reload_unavailable_dialog(
                self._manager,
                "The selected items have a dependency cycle. Change their inputs "
                "before reloading.",
            )
            return

        reloaded_uids: set[str] = set()
        unchanged: set[str] = set()
        skipped = False
        for group in groups:
            if not unchanged.isdisjoint(group.prerequisites):
                unchanged.update(group.entries)
                skipped = True
                continue
            uid = group.entries[0]
            children = [
                child
                for key in group.entries
                for child in child_targets.get(selected[key], ())
            ]
            self._reload_target_with_continuations(
                selected[uid],
                children,
                reloaded_uids=reloaded_uids,
                additional=group.entries[1:],
                also_open=group.also_open,
            )
            if uid not in reloaded_uids:
                unchanged.update(group.entries)
                skipped |= bool(children)
        if skipped:
            self._manager._status_bar.showMessage(
                "Some selected results still use their previous data. "
                "Reload their original inputs to update them.",
                5000,
            )

    @staticmethod
    def _reload_incompatibility_details(
        current: xr.DataArray, rebuilt: xr.DataArray
    ) -> str:
        current, rebuilt = (
            erlab.interactive.imagetool.slicer._cursor_compatibility_pair(
                current, rebuilt
            )
        )
        lines = [
            f"Current dims: {tuple(current.dims)} shape {tuple(current.shape)}",
            f"Reloaded dims: {tuple(rebuilt.dims)} shape {tuple(rebuilt.shape)}",
        ]
        current_dims = set(current.dims)
        rebuilt_dims = set(rebuilt.dims)
        missing_dims = tuple(dim for dim in current.dims if dim not in rebuilt_dims)
        new_dims = tuple(dim for dim in rebuilt.dims if dim not in current_dims)
        if missing_dims:
            lines.append(f"Missing reloaded dimensions: {missing_dims}")
        if new_dims:
            lines.append(f"New reloaded dimensions: {new_dims}")
        for dim in current.dims:
            if dim not in rebuilt_dims:
                continue
            if current.sizes[dim] != rebuilt.sizes[dim]:
                lines.append(
                    f"{dim}: size changed from {current.sizes[dim]} to "
                    f"{rebuilt.sizes[dim]}"
                )
            old_coord = current.coords.get(dim)
            new_coord = rebuilt.coords.get(dim)
            if old_coord is None or new_coord is None:
                continue
            old_values = old_coord.values
            new_values = new_coord.values
            missing_count = int(
                np.count_nonzero(~np.isin(old_values, new_values, assume_unique=True))
            )
            if missing_count:
                lines.append(
                    f"{dim}: {missing_count} current coordinate value"
                    f"{'' if missing_count == 1 else 's'} not found in reloaded data"
                )
        return "\n".join(lines)

    def _choose_reload_commit(self, updates: Mapping[str, xr.DataArray]) -> str:
        resets = []
        for uid, rebuilt in updates.items():
            node = self._manager._node_for_target(uid)
            if not node.is_imagetool:
                continue
            current = node.data_for_role("displayed")
            if not erlab.interactive.imagetool.slicer.check_cursors_compatible(
                current, rebuilt
            ):
                details = self._reload_incompatibility_details(current, rebuilt)
                resets.append((node.display_text, details))
        return self._prompt_incompatible_reload_commit(resets) if resets else "replace"

    def _prompt_incompatible_reload_commit(
        self, resets: Sequence[tuple[str, str]]
    ) -> str:
        msg_box = QtWidgets.QMessageBox(self._manager)
        msg_box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        msg_box.setWindowTitle("Reload Data")
        msg_box.setText("The reloaded data has different coordinates.")
        views = "\n".join(label for label, _ in resets)
        msg_box.setInformativeText(
            "Replacing the data resets cursor positions in the following views. "
            "Open as New keeps all current views.\n\n" + views
        )
        msg_box.setDetailedText(
            "\n\n".join(f"{label}\n{details}" for label, details in resets)
        )
        replace_button = msg_box.addButton(
            "Replace and Reset View", QtWidgets.QMessageBox.ButtonRole.AcceptRole
        )
        new_button = msg_box.addButton(
            "Open as New", QtWidgets.QMessageBox.ButtonRole.ActionRole
        )
        cancel_button = msg_box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        msg_box.setDefaultButton(typing.cast("QtWidgets.QPushButton", new_button))
        msg_box.exec()
        clicked = msg_box.clickedButton()
        if clicked is replace_button:
            return "replace"
        if clicked is new_button:
            return "new"
        if clicked is cancel_button:
            return "cancel"
        return "cancel"

    def _replace_script_reload_target(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        result: _ProvenanceReplayResult,
    ) -> None:
        node.replace_with_detached_data(
            result.data,
            result.provenance_spec,
            propagate_descendants=True,
            preserve_filter=True,
            replay_source_data=node.replay_source_data,
            primary_checkpoint_required=False,
            on_commit=functools.partial(
                result.commit_revisions, self._manager._provenance_revisions
            ),
        )
        self._manager.tree_view.refresh(node.uid)
        self._resume_pending_source_refreshes(node.uid)

    def _reload_script_derived_target(
        self,
        target: int | str,
        *,
        continuation_uids: Sequence[str] = (),
        reloaded_uids: set[str] | None = None,
        reload_files: bool = False,
    ) -> bool:
        node = self._manager._node_for_target(target)
        if node.imagetool is None and not node.materialize_pending_workspace_payload():
            return False
        spec = node.provenance_spec
        if spec is None:
            return False
        if self._script_uses_graph(node) and (
            reload_files
            or node.source_state != "fresh"
            or self.dependency_status_for_uid(node.uid) == "changed"
        ):
            updated = self._manager._operations.update(
                node.uid, reload=reload_files, reloaded_uids=reloaded_uids
            )
            if updated and reloaded_uids is not None:
                reloaded_uids.add(node.uid)
            return updated
        reloaded_uids = set() if reloaded_uids is None else reloaded_uids
        plan = self._input_resolution_plan(
            spec.replay_inputs,
            target_node_uid=node.uid,
            reload_files=reload_files,
        )
        plan = self._execute_input_resolution_plan(
            plan,
            reloaded_uids=reloaded_uids,
        )
        if isinstance(plan, str):
            if plan == "deferred":
                for continuation_uid in continuation_uids:
                    self._manager._dependency_tracker.queue_source_refresh(
                        node.uid,
                        continuation_uid,
                    )
            return False
        created_uids: list[str] = []
        with (
            self._manager._workspace_controller.local_provenance_change(
                source_owners=lambda: dict.fromkeys(created_uids, (node.uid,))
            ),
            self._manager._extensions.execution.capture_replay_sources() as publication,
        ):
            try:
                result = self._rebuild_script_provenance(
                    spec,
                    target_node_uid=node.uid,
                )
            except _TrustedProvenanceReplayCancelled:
                return False
            except Exception as exc:
                erlab.interactive.utils.MessageDialog.critical(
                    self._manager,
                    "Could Not Reload Data",
                    failure_message(exc),
                )
                return False

            choice = self._choose_reload_commit({node.uid: result.data})
            match choice:
                case "replace":
                    publication.require_current_for_publication()
                    self._replace_script_reload_target(node, result)
                    self._manager._status_bar.showMessage(
                        "Reloaded data from inputs", 5000
                    )
                    publication.publish()
                    reloaded_uids.add(node.uid)
                    return True
                case "new":
                    tool = erlab.interactive.itool(
                        result.data, manager=False, execute=False
                    )
                    if not isinstance(tool, ImageTool):
                        erlab.interactive.utils.MessageDialog.critical(
                            self._manager,
                            "Error",
                            "An error occurred while opening reloaded data.",
                            detailed_text="",
                        )
                        return False
                    publication.require_current_for_publication()
                    created = self._manager.add_imagetool(
                        tool,
                        show=True,
                        activate=True,
                        provenance_spec=result.provenance_spec,
                        _on_commit=functools.partial(
                            result.commit_revisions,
                            self._manager._provenance_revisions,
                        ),
                    )
                    created_uid = self._manager._node_for_target(created).uid
                    created_uids.append(created_uid)
                    self._manager._status_bar.showMessage(
                        "Opened reloaded data as a new tool", 5000
                    )
                    publication.publish()
                    reloaded_uids.add(created_uid)
                    return True
                case _:
                    return False

    def remove_selected(self) -> None:
        """Discard selected ImageTool windows."""
        current_dialog = self._remove_confirmation_dialog
        if current_dialog is not None:
            if erlab.interactive.utils.qt_is_valid(current_dialog):
                erlab.interactive.utils.activate_window(current_dialog, show=False)
                return
            self._remove_confirmation_dialog = None
            self._remove_confirmation_finished_callback = None

        indices = list(self._manager._selected_imagetool_targets())
        child_uids = list(self._manager._selected_tool_uids())

        msg_box = QtWidgets.QMessageBox(self._manager)
        msg_box.setObjectName("managerRemoveSelectedConfirmationDialog")
        msg_box.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        msg_box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        msg_box.setText("Remove selected windows?")

        count: int = len(indices)
        num_selected_children: int = len(child_uids)
        num_implicit_children: int = 0
        for i in indices:
            for uid in self._manager._node_for_target(i)._childtool_indices:
                if uid not in child_uids:  # pragma: no branch
                    num_implicit_children += 1

        text = f"{count} selected ImageTool window{'' if count == 1 else 's'}"
        if num_implicit_children > 0:
            text += (
                f", along with {num_implicit_children} associated child tool"
                f"{'' if num_implicit_children == 1 else 's'}"
            )
        if num_selected_children > 0:
            text += (
                f" and {num_selected_children} selected child tool"
                f"{'' if num_selected_children == 1 else 's'}"
            )
        text += " will be removed."

        msg_box.setInformativeText(text)
        msg_box.setStandardButtons(
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.Cancel
        )
        msg_box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Yes)

        def _finished(result: int) -> None:
            if self._remove_confirmation_dialog is not msg_box:
                return

            callback = self._remove_confirmation_finished_callback
            if erlab.interactive.utils.qt_is_valid(msg_box) and callback is not None:
                with contextlib.suppress(TypeError, RuntimeError):
                    msg_box.finished.disconnect(callback)
            self._remove_confirmation_dialog = None
            self._remove_confirmation_finished_callback = None
            if erlab.interactive.utils.qt_is_valid(msg_box):
                msg_box.deleteLater()

            manager = self._manager
            if (
                result != QtWidgets.QMessageBox.StandardButton.Yes.value
                or not erlab.interactive.utils.qt_is_valid(manager)
            ):
                return

            def _remove() -> None:
                if erlab.interactive.utils.qt_is_valid(manager):
                    manager._remove_imagetools(indices, child_uids=child_uids)

            erlab.interactive.utils.single_shot(manager, 0, _remove)

        def _destroyed(_object: object | None = None) -> None:
            if self._remove_confirmation_dialog is msg_box:
                self._remove_confirmation_dialog = None
                self._remove_confirmation_finished_callback = None

        self._remove_confirmation_dialog = msg_box
        self._remove_confirmation_finished_callback = _finished
        msg_box.finished.connect(_finished)
        msg_box.destroyed.connect(_destroyed)
        msg_box.open()
