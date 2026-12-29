"""Connect managed operation submissions to data revisions and ImageTool windows."""

from __future__ import annotations

import copy
import functools
import logging
import pathlib
import typing
import uuid
import weakref
from concurrent.futures import CancelledError
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace

import xarray as xr
from qtpy import QtCore

import erlab
from erlab._provenance import (
    Application,
    CapturedCalculation,
    CapturedInput,
    EarlierStep,
    EvaluatedEntry,
    FileLoad,
    FileSource,
    FileVersion,
    Follow,
    HistoryChange,
    Pin,
    ProvenanceGraph,
    Recipe,
)
from erlab._provenance._checkpoint import (
    FileReads,
    checkpoint_data,
    protected_data,
    same_input,
)
from erlab._provenance._document import detached_script
from erlab._provenance._duplicate import EntryBranch
from erlab._provenance._files import (
    _SUPPORTED_CALLABLE_LOADERS,
    _capture_loader_file,
    _file_loader,
    _legacy_dataarray_selection,
    _load_file_source_data,
    _load_provenance_from_file_details,
    _needs_float64_cast,
    _resolve_load_func,
)
from erlab._provenance._graph import (
    BatchCalculationError,
    CapturedCheckpoint,
    CheckpointProgram,
    CheckpointStep,
    Installation,
    SourceLayout,
    notify_after_commit,
    recorded_group,
)
from erlab._provenance._model import (
    FileDataSelection,
    FileLoadSource,
    FileReplayCall,
    ReplayStep,
    ToolProvenanceSpec,
    failure_message,
)
from erlab._provenance._operations import (
    ChunkOperation,
    ComputeOperation,
    ExtensionRoutineOperation,
    PythonOperation,
    RenameOperation,
    TransposeOperation,
)
from erlab._provenance._records import (
    Binding,
    DeclaredInput,
    PendingRecipe,
    ToolInput,
    WatchedInput,
    script_input_declarations,
)
from erlab._provenance._trust import (
    calculation_code_trust_entries,
    code_owner_id,
    provenance_code_trust_entries,
    provenance_operation_requires_code_trust,
    selection_code_trust_entries,
)
from erlab.interactive.imagetool.manager._revision_history import (
    _InputLabel,
    _InputLabels,
)
from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevisionStore
from erlab.interactive.imagetool.manager._source_labels import window_source_label
from erlab.interactive.imagetool.manager._widgets import (
    _TrustedProvenanceReplayCancelled,
)

if typing.TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )
    from contextlib import AbstractContextManager

    from erlab._code_trust import CodeTrustEntry
    from erlab._provenance import DataRevision
    from erlab._provenance._document import GraphDocument, RecordedHistory
    from erlab._provenance._graph import (
        DisplayFilter,
        EvaluatedCalculation,
        FilterPreview,
        ToolRequest,
    )
    from erlab._provenance._model import (
        ScriptInput,
        ScriptInputDataRole,
        ToolProvenanceOperation,
    )
    from erlab.interactive._code_trust._api import _DocumentTrust
    from erlab.interactive.imagetool import ImageTool
    from erlab.interactive.imagetool.manager._extensions._catalog import _PinnedScript
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._wrapper import _ManagedWindowNode
    from erlab.interactive.imagetool.viewer_state import _PreparedInputData


def _layout_input(revision: DataRevision) -> str | None:
    """Return the unchanged source values behind a chunk or compute step."""
    producer = revision.producer
    if isinstance(producer, Application) and isinstance(
        producer.operation, (ChunkOperation, ComputeOperation)
    ):
        return producer.inputs[0][1]
    return None


# A File Load edit keeps the recorded array or named variable selection.
_FILE_LOADERS_BY_SELECTION = {
    kind: {
        target: loader
        for target, loader in _SUPPORTED_CALLABLE_LOADERS.items()
        if target.endswith(suffix)
    }
    for kind, suffix in (
        ("dataarray", "_dataarray"),
        ("dataset_variable", "_dataset"),
        ("datatree_variable", "_datatree"),
    )
}


def _file_loaders_for_selection(
    selection: FileDataSelection,
) -> Mapping[str, Callable[..., typing.Any]]:
    """Return the graph readers that can keep this selection unchanged."""
    return _FILE_LOADERS_BY_SELECTION.get(selection.kind, {})


def _read_file(
    source: FileSource, call: FileReplayCall
) -> xr.DataArray | tuple[xr.DataArray, FileVersion]:
    loader, kwargs, _selection = _file_loader(call)
    backing = _capture_loader_file(source.path, loader, kwargs)
    record = FileLoadSource(
        path=source.path,
        replay_call=call,
        loader_text=call.target,
        loader_label="Loader",
        kwargs_text="",
    )
    data = _load_file_source_data(record, backing=backing)
    return data if backing is None else (data, backing)


@dataclass(frozen=True)
class OperationTarget:
    """Inputs and destination for one result in a Manager command."""

    operations: Sequence[ToolProvenanceOperation]
    inputs: Mapping[str, Follow | Pin]
    destination: str | None
    window_options: Mapping[str, typing.Any] | None = None
    input_names: Mapping[str, str] | None = None
    reviewed_entries: tuple[CodeTrustEntry, ...] = ()


@dataclass(frozen=True)
class _Placement:
    parent: str | None
    window_options: Mapping[str, typing.Any] | None
    output_name: str | None
    batch_label: str | None = None
    input_names: Mapping[str, str] | None = None
    layout: AbstractContextManager[None] | None = None
    editor: _ManagedWindowNode | None = None
    reviewed_entries: tuple[CodeTrustEntry, ...] = ()


@dataclass
class _InputReview:
    """Keep code with its current owner until the first graph use commits."""

    manager: ImageToolManager
    stack: ExitStack = field(default_factory=ExitStack)
    owners: dict[str, str] = field(default_factory=dict)
    required: bool = False
    decision: _DocumentTrust | None = None
    previous: _DocumentTrust | None = None

    def reviewed(self, trust: _DocumentTrust) -> None:
        self.previous = self.manager._workspace_state.code_trust
        self.decision = trust

    def locate(self, entry: CodeTrustEntry) -> CodeTrustEntry:
        from erlab.interactive.imagetool.manager._workspace._trust import node_location

        # Replay and its final check still need the original window's grant.
        match entry.location.split("/", 3):
            case ["revisions", key, "provenance", suffix] if key in self.owners:
                path = node_location(self.owners[key])
                return replace(entry, location=f"{path}/provenance/{suffix}")
        return entry


@contextmanager
def batch_target(label: str | None) -> Iterator[None]:
    """Identify the selected window even if its new result has no row yet."""
    try:
        yield
    except Exception as exc:
        if label is None:
            raise
        raise ValueError(f"Target: {label}\n{exc}") from exc


class _ManagedOperations(QtCore.QObject):
    _completed = QtCore.Signal(object)

    def __init__(
        self,
        manager: ImageToolManager,
        revisions: _ProvenanceRevisionStore | None = None,
    ) -> None:
        super().__init__()
        self._completed.connect(
            self._finish_work, QtCore.Qt.ConnectionType.QueuedConnection
        )
        self.manager = manager
        self._pool = QtCore.QThreadPool(self)
        self._pool.setStackSize(erlab.interactive.utils._python_thread_stack_size())
        self.revisions = (
            revisions if revisions is not None else _ProvenanceRevisionStore()
        )
        self._deferred_updates: list[Callable[[], None]] = []
        self.graph = ProvenanceGraph(
            read_file=_read_file,
            install=self._install,
            release_checkpoint=self.revisions.release_checkpoint,
            checkpoint_inputs=self.revisions.checkpoint_inputs,
            schedule_update=self._schedule_update,
            schedule_tool=self._schedule_tool,
            update_failed=self._update_failed,
            authorize=self._authorize,
            routine_source=lambda name, digest, routine_id: (
                self.manager._extensions.execution.routine_source(
                    name, digest, routine_id
                )
            ),
            plan_checkpoint=self._plan_checkpoint,
            refresh_declared=self._refresh_declared,
            snapshot_token=self._snapshot_token,
            connected_watch=self._connected_watch,
            source_state_changed=self._source_state_changed,
        )
        self.revisions.bind_graph(self.graph)
        self._input_review: _InputReview | None = None
        self._tokens: dict[str, str] = {}
        self._placements: dict[str, _Placement] = {}
        self._installing: frozenset[str] = frozenset()
        self._pending_checkpoints: dict[
            str,
            Callable[
                [ExitStack, str, ExitStack, EvaluatedEntry | None],
                ToolProvenanceSpec | None,
            ],
        ] = {}

    def _reviewed_entries(
        self, requested: tuple[CodeTrustEntry, ...] = ()
    ) -> tuple[CodeTrustEntry, ...]:
        reviewed: list[CodeTrustEntry] = []
        for placement in self._placements.values():
            # The standalone editor owns its code until publication. Check it
            # before execution and again when transferring the selection.
            entries = requested or placement.reviewed_entries
            if placement.editor is not None and entries:
                tool = placement.editor.tool_window
                if (
                    tool is None
                    or tool._issue_code_execution_capability(entries) is None
                ):
                    raise CancelledError("The tool requires approval")
            reviewed.extend(placement.reviewed_entries)
        return tuple(reviewed)

    def _authorize(self, entries: tuple[CodeTrustEntry, ...]) -> object | None:
        if (review := self._input_review) is not None and review.owners:
            entries = tuple(review.locate(entry) for entry in entries)
        return self.manager._workspace_controller.issue_code_execution_capability(
            entries,
            focus_on_block=True,
            reviewed_entries=self._reviewed_entries(entries),
        )

    def _source_state_changed(self, uid: str) -> None:
        """Show the graph's decision after the whole publication is visible."""

        def notify() -> None:
            if (
                self.manager._operations is self
                and not self.manager._workspace_state.loading_depth
                and (node := self.manager._tool_graph.nodes.get(uid)) is not None
            ):
                node.refresh_source_status()
                if (
                    node.is_imagetool
                    and self.graph.has_pending_refreshes
                    and node.source_state == "fresh"
                ):
                    self.manager._lineage_controller._resume_pending_source_refreshes(
                        uid
                    )

        self.graph.dispatch(notify)

    def _refresh_declared(self, uid: str) -> None:
        """Supply a deferred editor or checkpoint when the graph schedules Auto."""
        node = self.manager._node_for_target(uid)
        node._update_from_parent_source(automatic=True)

    def _schedule_update(self, callback: Callable[[], None]) -> None:
        def run() -> None:
            if self.manager._operations is self:
                callback()
            else:
                self._deferred_updates.append(callback)

        # The graph already coalesces pending entries. Wait for an ongoing
        # gesture to end before evaluating them, including edits in a spin box.
        self.manager._queue_idle_work(("graph-update", id(self), id(callback)), run)

    @contextmanager
    def replace_workspace(self, revisions: _ProvenanceRevisionStore) -> Iterator[None]:
        """Activate a separate graph and checkpoint store for the incoming document."""
        incoming = _ManagedOperations(self.manager, revisions)
        self.manager._operations = incoming
        try:
            yield
        except BaseException:
            self.manager._operations = self
            # Rollback can rebuild visible editors while the rejected workspace
            # is still active. Only the retained graph owns their calculations.
            with self.manager._workspace_load_context():
                for node in self.manager._tool_graph.nodes.values():
                    if node.tool_window is not None and self.graph.has_calculation(
                        node.uid
                    ):
                        self._bind_graph_entry(node)
                    node._sync_input_readers()
            incoming.discard_workspace()
            for callback in self._deferred_updates:
                self._schedule_update(callback)
            self._deferred_updates.clear()
            raise
        else:
            self.discard_workspace()

    def discard_workspace(self) -> None:
        # Releasing rows also releases their graph-owned checkpoint projections.
        self._deferred_updates.clear()
        self.graph.clear_entries()
        self._tokens.clear()
        self.revisions.discard_unreachable(())

    def importing_entries(
        self, document: GraphDocument, reserved_uids: Mapping[str, str]
    ) -> AbstractContextManager[None]:
        """Let the incoming graph bind its own windows after ID remapping."""
        return self.installing_entries(
            uid for old, uid in reserved_uids.items() if old in document.entries
        )

    @contextmanager
    def installing_entries(self, uids: Iterable[str]) -> Iterator[None]:
        """Keep each editor on its original inputs until the graph binds the result."""
        previous = self._installing
        with self.manager._workspace_controller.defer_saves():
            self._installing = previous.union(uids)
            try:
                yield
            finally:
                self._installing = previous

    def restore_document(
        self,
        document: GraphDocument,
        nodes: Mapping[str, _ManagedWindowNode],
        entry_ids: Mapping[str, str],
        revision_ids: Mapping[str, str],
        *,
        checkpoint_ids: Iterable[str],
        independent: bool = False,
        reports: Mapping[str, xr.Dataset | Callable[[], xr.Dataset]] | None = None,
    ) -> None:
        open_entries = {old: node.uid for old, node in nodes.items()}
        for call in document.file_calls():
            _file_loader(call)
        document.restore(
            self.graph,
            open_entries=open_entries,
            entry_ids=entry_ids,
            revision_ids=revision_ids,
            independent=independent,
            checkpoint_ids=frozenset(
                revision_ids.get(key, key) for key in checkpoint_ids
            ),
            checkpoint=self.revisions._captured_data,
            reports=reports,
            window_inputs=lambda old: (
                self._window_inputs(nodes[old]),
                nodes[old].source_auto_update,
            ),
            readers={
                node: node.input_revision_ids()
                for old, node in nodes.items()
                if old not in document.entries
                or not document.entries[old].tracked_inputs
            },
        )
        self._register_revisions(
            revision_ids.get(key, key) for key in document.revisions
        )
        for old in document.entries.keys() & nodes.keys():
            self._bind_graph_entry(nodes[old])

    def _register_revisions(self, keys: Iterable[str]) -> None:
        for key in keys:
            if self.graph.has_revision(key) and key in self.revisions:
                self._retain_host_revision(key, self.revisions.owner(key))

    def _bind_graph_entry(self, node: _ManagedWindowNode) -> None:
        uid = node.uid
        if node.is_imagetool:
            node.bind_graph_source(self.graph.source_revision(uid))
            node.bind_displayed_revision(self.graph.current_revision(uid))
            self._tokens[uid] = node.snapshot_token
        elif (tool := node.tool_window) is not None:
            tool._use_graph_inputs(restored=True)
            if tool.isVisible():
                tool._flush_restore_work(run_on_show_only=True)

    def _connected_watch(self, uid: str) -> tuple[str, str] | None:
        from erlab.interactive.imagetool.manager._wrapper import _ImageToolWrapper

        node = self.manager._tool_graph.nodes.get(uid)
        if (
            isinstance(node, _ImageToolWrapper)
            and node._watched_connected
            and node._watched_varname is not None
            and node._watched_uid is not None
        ):
            return node._watched_varname, node._watched_uid
        return None

    def _snapshot_token(self, uid: str, role: ScriptInputDataRole) -> str | None:
        node = self.manager._tool_graph.nodes.get(uid)
        return None if node is None else node.snapshot_token_for_role(role)

    def prepare_image_inputs(
        self, uid: str, tool: ImageTool, supplied: ToolProvenanceSpec | None
    ) -> bool:
        """Check a new image and report whether its code came from outside."""
        spec = tool.provenance_spec if supplied is None else supplied
        if spec is None:
            return False
        self.check_inputs(uid, spec.replay_inputs)
        if supplied is not None:
            return False
        self.manager._workspace_controller.adopt_external_code(
            provenance_code_trust_entries(
                spec, location_prefix="imported-imagetool/provenance"
            )
        )
        return True

    def check_inputs(self, uid: str, inputs: Sequence[ScriptInput]) -> None:
        """Reject a cycle before modifying a window or its approved code."""
        if (
            not inputs
            or self.manager._workspace_state.loading_depth
            or self.installing(uid)
        ):
            return
        bindings = script_input_declarations(
            inputs, input_provenance_resolver=self.revisions.input_producer
        )
        self.graph.check_sources(
            uid,
            tuple(item.source.entry_id for item in self.graph.resolve_inputs(bindings)),
        )

    def register_inputs(
        self, node: _ManagedWindowNode, *, restoring: bool = False
    ) -> None:
        """Declare a window's bindings without loading its arrays or executing code."""
        if self.manager._tool_graph.nodes.get(node.uid) is not node:
            return  # Registration follows construction.
        if self.graph.has_calculation(node.uid) or (
            not restoring
            and (
                self.manager._workspace_state.loading_depth or self.installing(node.uid)
            )
        ):
            return
        self.graph.declare_inputs(
            node.uid, self._window_inputs(node), auto=node.source_auto_update
        )

    def _window_inputs(
        self, node: _ManagedWindowNode
    ) -> tuple[DeclaredInput | EarlierStep, ...]:
        # Read only the incoming selection. The graph still holds the previous
        # output until this change commits, including when a window detaches.
        if (
            node.is_imagetool
            and node.parent_uid is not None
            and (
                node.source_spec is not None
                or node.source_binding is not None
                or node.legacy_output_id is not None
            )
        ):
            source = Follow(node.parent_uid, output_id=node.legacy_output_id)
            selected = self.graph.declared_selection(node.uid)
            if selected is None or selected.source != source:
                selected = self.graph.selection_input(source)
            return (selected.with_selection(node.source_spec),)
        return script_input_declarations(
            node.dependency_inputs,
            requires_live=not node.is_imagetool,
            input_provenance_resolver=self.revisions.input_producer,
        )

    def observe_source(
        self, node: _ManagedWindowNode, *, capture_delayed: bool = False
    ) -> None:
        """Adopt a file, detached calculation or accepted filter once."""
        if (
            self.manager._workspace_state.loading_depth
            or node.uid in self._installing
            or node.uid in self.graph
        ):
            return  # The incoming workspace supplies its own records.
        if node.imagetool is not None:
            area = node.slicer_area
            origin = area._file_input
            spec = node.imagetool._provenance_spec
            if (
                (origin is not None and origin.call is not None)
                or (spec is not None and spec._recording is not None)
                or (capture_delayed and area._uncaptured_layout())
                # Attaching a window must not trigger an acquisition. The first
                # reader captures the source and filter from a single frame.
                or (
                    area._recorded_filter is not None
                    and (capture_delayed or not area._has_delayed_acquisition)
                )
            ):
                self.observe(node)

    def promote(self, node: _ManagedWindowNode) -> None:
        """Bind the new root wrapper to the same calculation."""
        self._bind_graph_entry(node)

    def duplicate_branch(self, entry_ids: Mapping[str, str]) -> None:
        """Keep the exact calculation while rebinding inputs inside the copy."""
        nodes = self.manager._tool_graph.nodes
        branch = EntryBranch(
            self.graph,
            entry_ids,
            readers={nodes[old]: nodes[new] for old, new in entry_ids.items()},
        )
        revision_ids = self.manager._lineage_controller._rebase_node_dependency_refs(
            entry_ids.values(),
            entry_ids,
            fork_revisions=self.revisions.fork_sources(branch.rebound_revisions),
        )
        branch.attach(revision_ids)
        self._register_revisions(revision_ids.values())
        for entry in branch.entries:
            self._bind_graph_entry(nodes[entry_ids[entry.entry_id]])

    def _legacy_file_load(self, node: _ManagedWindowNode) -> FileLoad | None:
        """Use a plain file record for Reload without claiming a verified version."""
        spec = node.provenance_spec
        if spec is None or spec.kind != "file" or spec.steps or node.has_source_binding:
            return None
        return self.legacy_file_origin(spec)

    def legacy_file_origin(self, spec: ToolProvenanceSpec) -> FileLoad | None:
        """Use only a structured, unambiguous single-array selection."""
        source = spec.file_load_source
        if source is None or not source.path or (call := source.replay_call) is None:
            return None
        return self._file_origin(source.path, call)

    def _file_origin(self, path: str, call: FileReplayCall) -> FileLoad | None:
        target = call.target.replace(":", ".")
        if call.kind != "callable":
            return None
        if call.selection.kind == "parsed_index":
            selection = _legacy_dataarray_selection(
                _SUPPORTED_CALLABLE_LOADERS.get(target), call.selection
            )
            if selection is None:
                return None
            call = call.model_copy(update={"selection": selection})
        if target not in _file_loaders_for_selection(call.selection):
            return None
        return FileLoad(self.graph.file_source(path), call)

    def attach_tool(
        self,
        node: _ManagedWindowNode,
        operands: tuple[ToolInput, ...] | None = None,
    ) -> None:
        """Use graph operands for native tools and import released bindings once."""
        tool = node.tool_window
        if tool is None or not tool._uses_graph() or node.uid in self._installing:
            return
        restored = node.uid in self.graph
        if not restored:
            auto = tool.source_auto_update
            recalculate = tool._can_recalculate()
            with ExitStack() as rollback:
                if operands is None:
                    operands = self.prepare_tool_inputs(node.uid, tool, None, rollback)
                initial = tool._initial_calculation()
                captured = {
                    item.revision_id: self.revisions._captured_data(item.revision_id)
                    for item in operands
                    if not self.graph.has_revision(item.revision_id)
                }
                if tool._calculation_node is None:
                    self._placements[node.uid] = _Placement(
                        node.parent_uid,
                        None,
                        None,
                        editor=node,
                        reviewed_entries=tuple(
                            entry
                            for item in operands
                            for entry in selection_code_trust_entries(item)
                        ),
                    )
                try:
                    steps, source = (
                        (initial, None) if isinstance(initial, tuple) else ((), initial)
                    )
                    state = tool.source_state if tool._managed_node is None else "fresh"
                    self.graph.register_tool(
                        node.uid,
                        operands,
                        captured,
                        *steps,
                        source=source,
                        recalculate=recalculate,
                        auto=auto,
                        request=state if state != "fresh" else None,
                    )
                finally:
                    self._placements.pop(node.uid, None)
                for key in captured:
                    if self.revisions.is_graph_owned(key):
                        self._retain_host_revision(key, node.uid)
                rollback.pop_all()
        if restored:
            tool._use_graph_inputs(restored=True)
        if self.graph.pending_request(node.uid) is not None:
            tool._show_graph_progress(True)

    @staticmethod
    def _declared_operand(
        item: ScriptInput,
        source: Binding,
        key: str,
        *,
        primary: bool,
        views: tuple[tuple[str, str], ...],
        label: str,
    ) -> ToolInput:
        transform = item.parsed_source_spec()
        kind = None if transform is None else transform.kind
        if kind == "script" or kind == "file":
            raise ValueError("A tool input requires a live selection")
        return ToolInput(
            item.name,
            source,
            key,
            () if transform is None else transform.operations,
            primary=primary,
            views=views,
            fixed_role=item.data_role
            if not isinstance(source, Follow)
            else "displayed",
            label=label,
            source_kind=kind,
        )

    def _released_operand_source(
        self, item: ScriptInput, key: str, rollback: ExitStack
    ) -> Binding:
        """Recover a live source or a closed file from a released declaration."""
        if item.follow_source and item.node_uid is not None:
            parent = self.manager._tool_graph.nodes.get(item.node_uid)
            if parent is not None and item.node_uid not in self.graph:
                self.observe(parent, rollback)
            if self.graph.has_source(item.node_uid):
                return Follow(item.node_uid, item.data_role)
            record = self.revisions.get(key)
            spec = None if record is None else record.provenance_spec
            if (
                spec is not None
                and spec.kind == "file"
                and not spec.steps
                and (load := self.legacy_file_origin(spec)) is not None
            ):
                return EarlierStep(key, PendingRecipe(load))
        return Pin(key)

    @contextmanager
    def displayed_operand(
        self, node: _ManagedWindowNode, token: str
    ) -> Iterator[xr.DataArray]:
        """Use one frame for the editor constructor and its graph inputs."""
        if (
            self.manager._tool_graph.nodes.get(node.uid) is not node
            or node.snapshot_token != token
        ):
            raise ValueError("The scan changed while opening the tool. Try again.")
        with self.prepare_inputs() as rollback:
            self.observe(node, rollback)
            yield protected_data(
                self.graph.checkpoint_snapshot(self.graph.current_revision(node.uid))
            )
            rollback.pop_all()

    def prepare_tool_inputs(
        self,
        uid: str,
        tool: erlab.interactive.utils.ToolWindow,
        input_nodes: Mapping[str, _ManagedWindowNode] | None,
        rollback: ExitStack,
    ) -> tuple[ToolInput, ...]:
        """Declare the operands. The graph will resolve them during admission."""
        views: dict[str, list[tuple[str, str]]] = {}
        for view in tool._image_output_definitions():
            for slot, name in tool._graph_output_inputs(view).items():
                views.setdefault(name, []).append((view, slot))
        arrays = dict(tool._calculation_inputs())
        declared = {item.name: item for item in tool.script_inputs}
        if not declared.keys() <= arrays.keys() or not views.keys() <= arrays.keys():
            raise ValueError("Missing calculation input")
        tracked = []
        for name, value in arrays.items():
            item = declared.get(name)
            primary = name == tool.primary_input
            slots = tuple(views.get(name, ()))
            source: Binding
            if input_nodes is not None and item is not None:
                parent = input_nodes[name]
                if parent.uid not in self.graph:
                    self.observe(parent, rollback)
                key = (
                    self.graph.source_revision(parent.uid)
                    if item.data_role == "source"
                    else self.graph.current_revision(parent.uid)
                )
                source = (
                    Follow(parent.uid, item.data_role)
                    if item.follow_source
                    else Pin(key)
                )
                label = self.manager._lineage_controller._input_label_for_node(parent)
            elif (
                item is not None
                and (key := item.revision_id) is not None
                and (self.graph.has_revision(key) or self.revisions.has_data(key))
            ):
                source = self._released_operand_source(item, key, rollback)
                label = item.label
            else:
                # An additional constructor argument or a released array without
                # a recoverable source is a fixed operand, including fit weights.
                key = self.revisions.add(value, source_owner_uid=uid, graph_owned=True)
                rollback.callback(self.revisions.discard_unpublished, key)
                tracked.append(
                    ToolInput(
                        name,
                        Pin(key),
                        key,
                        primary=primary,
                        views=slots,
                        fixed_role="displayed" if item is None else item.data_role,
                        label=name if item is None else item.label,
                    )
                )
                continue
            operand = self._declared_operand(
                item, source, key, primary=primary, views=slots, label=label
            )
            tracked.append(operand)
        return tuple(tracked)

    @staticmethod
    def _bind_new_inputs(
        tool: erlab.interactive.utils.ToolWindow,
        resolved: Mapping[str, xr.DataArray],
        rollback: ExitStack,
    ) -> None:
        """Bind the same values to the standalone editor before admitting it."""
        arrays = dict(tool._calculation_inputs())
        if any(data.dims != arrays[name].dims for name, data in resolved.items()):
            resolved = tool.validate_update_inputs(resolved)
        for name, expected in resolved.items():
            if not same_input(expected, arrays[name]):
                raise ValueError(f"Tool input {name!r} differs from the selected data")
        rollback.callback(tool._bind_calculation_inputs, arrays)
        tool._bind_calculation_inputs(
            {key: protected_data(value) for key, value in resolved.items()}
        )

    def preview_snapshot(
        self, node: _ManagedWindowNode
    ) -> tuple[xr.DataArray, ToolProvenanceSpec | None]:
        """Detach the accepted preview and its inputs for use outside the graph."""
        if node.uid not in self.graph or self.graph.entry(node.uid).preview_unavailable:
            raise ValueError("This tool has no accepted result to capture.")
        key = self.graph.current_revision(node.uid)
        record = self.revisions.get(key)
        if record is None:
            raise ValueError("The accepted result is no longer available.")
        if (history := self.portable_history(node)) is not None:
            return self.graph.data(key), history.as_spec()
        spec = record.provenance_spec
        return self.revisions.resolve_data(key), (
            None if spec is None else self.revisions.portable_spec(spec)
        )

    def open_recorded(self, revision_id: str) -> str:
        """Open a separate window on an accepted input without reloading its files."""
        uid = self.manager._next_node_uid()
        self._placements[uid] = _Placement(
            None, {}, self.revisions.output_name(revision_id)
        )
        try:
            with self.prepare_inputs() as rollback:
                self.observe_inputs(
                    self.graph.resolve_inputs((EarlierStep(revision_id),)), rollback
                )
                self.graph.open_recorded(uid, revision_id)
                rollback.pop_all()
        finally:
            self._placements.pop(uid)
        return uid

    def portable_history(self, node: _ManagedWindowNode) -> RecordedHistory | None:
        """Detach the source. The window saves its display filter separately."""
        if self.current_history(node) is None:
            return None
        return self.revisions.portable_recording(self.graph.source_revision(node.uid))

    def _adopt_recording(
        self,
        node: _ManagedWindowNode,
        source_key: str,
        display: ToolProvenanceOperation | DisplayFilter | None,
        observation: ExitStack | None,
    ) -> bool:
        tool = node.imagetool
        if tool is None or node.source_spec is not None:
            return False
        spec = tool._provenance_spec
        if spec is None or (history := spec._recording) is None:
            return False
        (root,) = history.roots
        if root in history.scripts:
            return False
        lineage = history.lineage(root)
        for row in lineage:
            producer = row.producer
            if isinstance(producer, FileLoad):
                call = producer.call
                if (
                    call.kind != "callable"
                    or call.target not in _file_loaders_for_selection(call.selection)
                ):
                    return False
            elif isinstance(producer, Application) and (
                isinstance(producer.operation, ExtensionRoutineOperation)
                or provenance_operation_requires_code_trust(producer.operation)
            ):
                return False
        keys = {
            row.revision_id: source_key if row.revision_id == root else uuid.uuid4().hex
            for row in lineage
        }
        with ExitStack() as rollback:
            for old, program in history.scripts.items():
                if old not in keys:
                    continue
                try:
                    rebound = detached_script(program, keys)
                except ValueError:
                    # Keep the saved checkpoint if an input has no recorded source.
                    return False
                self.revisions.add(
                    spec=rebound,
                    revision_id=keys[old],
                    source_owner_uid=node.uid,
                    graph_owned=True,
                )
                rollback.callback(self.revisions.discard_unpublished, keys[old])
            self.graph.adopt_recorded(
                node.uid,
                self.revisions._captured_data(source_key),
                lineage,
                revision_ids=keys,
                display=display,
                rollback=observation,
            )
            if observation is None:
                rollback.pop_all()
            else:
                observation.enter_context(rollback.pop_all())
        for old, labels in history.input_names.items():
            if labels and old in keys:
                key = keys[old]
                self.revisions.set_input_labels(
                    key,
                    tuple(
                        (slot, _InputLabel(name, name, None))
                        for slot, name in labels.items()
                    ),
                    owner=node.uid,
                )
        for old in (history.input_names.keys() | history.scripts.keys()) - {root}:
            if old in keys and keys[old] in self.revisions:
                self._retain_host_revision(keys[old], node.uid)
        return True

    def _checkpoint_source(
        self,
        node: _ManagedWindowNode,
        displayed_data: xr.DataArray | None = None,
        rollback: ExitStack | None = None,
    ) -> tuple[str, ToolProvenanceOperation | DisplayFilter | None]:
        view = node.recorded_display_filter
        source = node.revision_id_for_role(
            "displayed" if view is None else "source",
            owner="graph",
            displayed_data=displayed_data,
            rollback=rollback,
        )
        return source, view

    def _bind_observed(
        self, node: _ManagedWindowNode, rollback: ExitStack | None = None
    ) -> None:
        uid = node.uid
        source = self.graph.source_revision(uid)
        if node.imagetool is not None:
            node.bind_graph_source(source)
        self._retain_host_revision(source, uid)
        key = self.graph.current_revision(uid)
        if key != source:
            values = self.graph.checkpoint_snapshot(key)
            if rollback is not None and key not in self.revisions:
                rollback.callback(self.revisions.discard_unpublished, key)
            self.revisions.adopt_result(key, values, None, uid)
            self._retain_host_revision(key, uid)
            node.bind_displayed_revision(key)
            if node.imagetool is not None:
                node.slicer_area._adopt_source_checkpoint(
                    self.revisions._captured_data(source), displayed=values
                )
        self._tokens[uid] = node.snapshot_token

    @staticmethod
    def _watch(node: _ManagedWindowNode) -> WatchedInput | None:
        from erlab.interactive.imagetool.manager._wrapper import _ImageToolWrapper

        if isinstance(node, _ImageToolWrapper) and node._watched_connected:
            return node._watched_input()
        return None

    def history_checkpoint(
        self,
        node: _ManagedWindowNode,
        key: str,
        spec: ToolProvenanceSpec | None,
        filter_operation: ToolProvenanceOperation | None,
        selection: DeclaredInput | None,
        rollback: ExitStack,
    ) -> CapturedCheckpoint:
        """Supply an imported value and its operands before installing any window."""
        data = self.revisions._captured_data(key)
        inputs = ()
        load = None
        if selection is None and spec is not None:
            if spec.kind == "file" and not spec.steps:
                load = self.legacy_file_origin(spec)
            inputs = self.graph.resolve_inputs(
                script_input_declarations(
                    spec.replay_inputs,
                    input_provenance_resolver=self.revisions.input_producer,
                )
            )
            self.observe_inputs(inputs, rollback)
        return CapturedCheckpoint(
            node.uid,
            key,
            data,
            file_load=load,
            display=None
            if filter_operation is None
            else node.slicer_area._replacement_filter(filter_operation, data),
            selection=selection,
            watch=self._watch(node),
            auto=node.source_auto_update if selection is not None else False,
            inputs=inputs,
        )

    def observe_inputs(
        self, refs: tuple[DeclaredInput, ...], rollback: ExitStack
    ) -> None:
        """Bind the live sources of a recorded calculation before installing it."""
        for key in self.graph.unbound_inputs(ref.source.entry_id for ref in refs):
            if (parent := self.manager._tool_graph.nodes.get(key)) is not None:
                self.observe(parent, rollback)

    def observe(
        self,
        node: _ManagedWindowNode,
        rollback: ExitStack | None = None,
        *,
        displayed_data: xr.DataArray | None = None,
        file_data: xr.DataArray | None = None,
    ) -> None:
        """Bind a legacy displayed value once to its captured revision."""
        uid = node.uid
        if uid in self._installing or self._tokens.get(uid) == node.snapshot_token:
            return
        if (tool := node.tool_window) is not None and tool._uses_graph():
            # Only attachment and accepted runs can supply an editor revision.
            return
        if uid in self.graph:
            self._adopt_observed(node, displayed_data, None)
            return

        token = node.snapshot_token
        previous = node.snapshot_revision_bindings()
        undo_read = self.graph.prepare_observation_rollback(uid)
        observation = ExitStack()
        observation.callback(self.graph.restore_inputs_on_failure(node))

        def restore() -> None:
            if node.snapshot_token == token and undo_read():
                node.restore_revision_bindings(previous)
                # Each observation owns its own rollback. Earlier inputs
                # can still belong to a command that already committed.
                self._tokens.pop(node.uid, None)
                observation.close()

        review = self._input_review
        workspace = self.manager._workspace_controller
        recorded = node.persistence_provenance_spec is not None
        with ExitStack() as pending:
            (pending if rollback is None else rollback).callback(restore)
            # A console read accepts the input itself. A command accepts
            # its inputs only together with the proposed result.
            if recorded and review is not None and not review.required:
                review.required = review.stack.enter_context(
                    workspace.local_provenance_change(publish_trust=review.reviewed)
                )
            with (
                workspace.local_provenance_change()
                if recorded and review is None
                else nullcontext()
            ):
                self._adopt_observed(
                    node, displayed_data, observation, file_data=file_data
                )
            if review is not None and review.required and uid in self.graph:
                key = self.graph.source_revision(uid)
                if not self.graph.has_producer(key):
                    review.owners[key] = uid
            pending.pop_all()

    def _adopt_observed(
        self,
        node: _ManagedWindowNode,
        displayed_data: xr.DataArray | None,
        observation: ExitStack | None,
        *,
        file_data: xr.DataArray | None = None,
    ) -> None:
        uid = node.uid
        source_key, display = self._checkpoint_source(node, displayed_data, observation)
        area = node.slicer_area if node.imagetool is not None else None
        origin = area._file_input if area is not None else None
        file = None
        if origin is not None and origin.call is not None:
            file = FileLoad(self.graph.file_source(origin.backing.path), origin.call)
        elif file_data is not None and node.imagetool is not None:
            spec = node.imagetool._provenance_spec
            if spec is not None and spec.kind == "file":
                file = self.legacy_file_origin(spec)
        if area is not None and (
            file is not None
            or (
                area._uncaptured_layout()
                and not node.has_source_binding
                and node.provenance_spec is None
            )
        ):
            accepted = self.revisions._captured_data(source_key)
            self.graph.adopt_view(
                uid,
                area._source_input_layout,
                file_load=file,
                backing=None if origin is None else origin.backing,
                preparation=area._load_preparation_operations,
                file_data=file_data,
                source=(source_key, accepted),
                display=display,
                rollback=observation,
            )
        elif not self._adopt_recording(node, source_key, display, observation):
            with ExitStack() as rollback:
                if node.is_imagetool and self.graph.declared_selection(uid) is None:
                    self.observe_inputs(self.graph.declared_inputs(uid), rollback)
                self.graph.adopt_checkpoint(
                    uid,
                    source_key,
                    self.revisions.graph_checkpoint(source_key),
                    file_load=self._legacy_file_load(node),
                    watch=self._watch(node),
                    auto=node.source_auto_update,
                    display=display,
                    rollback=observation,
                )
                if observation is None:
                    rollback.pop_all()
                else:
                    observation.enter_context(rollback.pop_all())
        self._bind_observed(node, observation)

    def _schedule_tool(
        self, request: ToolRequest, calculate: Callable[[], None]
    ) -> Callable[[], None]:
        """Run graph work away from the GUI and return a progress cleanup callback."""
        node = self.manager._node_for_target(request.entry_id)
        signal = self._completed

        def progress(active: bool) -> None:
            # A saved editor may first open while the calculation is running.
            tool = node.tool_window
            if tool is not None and erlab.interactive.utils.qt_is_valid(tool):
                tool._show_graph_progress(active)

        def run() -> None:
            calculate()
            signal.emit(request)

        progress(True)
        try:
            self._pool.start(run)
        except Exception:
            progress(False)
            raise
        return functools.partial(progress, False)

    @QtCore.Slot(object)
    def _finish_work(self, request: ToolRequest) -> None:
        if (
            self.manager._operations is not self
            or not erlab.interactive.utils.qt_is_valid(self.manager)
        ):
            self.graph.abort_tool(request, resume_pending=False)
            return
        self.graph.finish_worker(request)

    def _update_failed(self, exc: Exception) -> None:
        if not isinstance(exc, _TrustedProvenanceReplayCancelled):
            erlab.interactive.utils.MessageDialog.critical(
                self.manager,
                "Could not update the ImageTool",
                failure_message(exc),
            )

    def _window_checkpoint_inputs(
        self,
        node: _ManagedWindowNode,
        spec: ToolProvenanceSpec | None,
        bindings: tuple[tuple[str | None, Binding], ...],
        *,
        reload: bool,
    ) -> tuple[tuple[str | None, Binding], ...] | None:
        """Find the inputs of a window that has no native calculation."""
        from erlab.interactive.imagetool.manager._wrapper import _ImageToolWrapper

        if not node.is_imagetool or node.output_id is not None:
            return None
        if (parent := self.graph.declared_selection(node.uid)) is not None:
            return ((None, parent.source),)
        if spec is None:
            return None
        if spec.kind == "script" and spec.replay_inputs:
            if (
                isinstance(node, _ImageToolWrapper)
                and node.watched
                and not bindings
                and spec.file_load_source is None
            ):
                # Only the notebook supplies a new scan.
                return None
            return bindings
        return () if reload and spec.file_load_source is not None else None

    def submit_callback_output(
        self,
        node: _ManagedWindowNode,
        data: xr.DataArray,
        spec: ToolProvenanceSpec | None,
    ) -> None:
        """Publish the output supplied by the extension for an existing window."""
        with self.prepare_inputs() as rollback, ExitStack() as resources:
            self.observe(node, rollback)
            step = self._callback_step(node, resources, (data, spec))
            self.graph.refresh(node.uid, checkpoint=step)
            rollback.pop_all()

    def _callback_step(
        self,
        node: _ManagedWindowNode,
        resources: ExitStack,
        supplied: tuple[xr.DataArray, ToolProvenanceSpec | None] | None = None,
    ) -> CheckpointStep:
        """Read an extension result once and retain its editor's exact snapshot."""
        source = self.graph.image_input(node.uid)
        if source is None or source.output_id is None:
            raise ValueError("This result is no longer linked to its tool.")
        snapshot = self.graph.selection_input(source)
        execution = self.manager._extensions.execution
        validate_sources: Callable[[], None] | None = None

        def check_current() -> None:
            if (
                self.graph.selection_input(source) != snapshot
                or self.graph.image_input(node.uid) != source
            ):
                raise ValueError(
                    "The tool changed while reading its output. Try again."
                )
            if validate_sources is not None:
                validate_sources()

        def evaluate(
            key: str,
            inputs: Mapping[Binding, tuple[str, xr.DataArray]],
            files: FileReads,
            authorize: Callable[[tuple[CodeTrustEntry, ...]], object | None],
        ) -> xr.DataArray:
            nonlocal validate_sources
            with execution.capture_replay_sources() as capture:
                result = supplied or node._resolved_output_payload()
                if result is None:
                    raise ValueError(
                        "Run the calculation in the tool before opening its result."
                    )
                data, spec = result
                data = checkpoint_data(data)
            validate_sources = capture.require_current_for_publication

            def install(
                undo: ExitStack,
                owner: str,
                publication: ExitStack,
                update: EvaluatedEntry | None,
            ) -> ToolProvenanceSpec | None:
                publication.enter_context(
                    execution.capture_replay_sources(capture)
                ).publish()
                if update is None or key != update.revision.revision_id:
                    self.revisions.add(
                        spec=spec,
                        revision_id=key,
                        source_owner_uid=owner,
                        graph_owned=True,
                    )
                    self.revisions.attach_checkpoint(key, data)
                return spec

            self._pending_checkpoints[key] = install
            resources.callback(self._pending_checkpoints.pop, key)
            return data

        return CheckpointStep((), evaluate, check_current, snapshot=snapshot)

    def _plan_checkpoint(
        self, program: CheckpointProgram, resources: ExitStack | None
    ) -> CheckpointStep | Recipe | None:
        """Include legacy ImageTool calculations in the requesting graph update."""
        bindings: tuple[tuple[str | None, Binding], ...] = tuple(
            (name, selected)
            for name, _, selected in program.inputs
            if not isinstance(selected, Follow)
            or self.graph.has_source(selected.entry_id)
            or selected.entry_id in self.manager._tool_graph.nodes
        )
        if program.entry_id is None:
            node = None
            # Preview inspects the graph links without copying a stored program.
            spec = None
            if resources is not None:
                record = self.revisions.get(program.revision_id)
                if record is None:
                    raise ValueError("The recorded calculation is no longer available.")
                spec = record.provenance_spec
        else:
            node = self.manager._tool_graph.nodes.get(program.entry_id)
            if node is None:
                raise ValueError("An input window closed. Try the update again.")
            operand = self.graph.declared_selection(node.uid)
            if operand is not None and operand.source.output_id is not None:
                parent = self.manager._node_for_target(operand.source.entry_id)
                if (
                    resources is None
                    or not parent.materialize_pending_workspace_payload()
                ):
                    return None
                tool = parent.tool_window
                if tool is None:
                    return None
                if not tool._uses_graph():
                    return self._callback_step(node, resources)
                output_id = operand.source.output_id
                return self.graph.plan_tool_output(
                    node.uid,
                    self.graph.tool_output(parent.uid, output_id),
                    tool._graph_output_operations(output_id)
                    or (tool._graph_output_step(output_id),),
                    resources,
                )
            spec = node.provenance_spec if node.is_imagetool else None
            selected = self._window_checkpoint_inputs(
                node, spec, bindings, reload=program.reload
            )
            if selected is None:
                return None
            bindings = selected
            revision = node.provenance_revision

        # Older workspaces can name an input that no graph result has used yet.
        observed = (
            resources.enter_context(ExitStack()) if resources is not None else None
        )
        for _, binding in bindings:
            if isinstance(binding, Follow) and not self.graph.has_source(
                binding.entry_id
            ):
                if observed is None:
                    # Leave this boundary visible to the file preflight.
                    return None
                self.observe(self.manager._node_for_target(binding.entry_id), observed)

        validate_sources: Callable[[], None] | None = None

        def check_current() -> None:
            if node is not None and (
                self.manager._tool_graph.nodes.get(node.uid) is not node
                or node.provenance_revision != revision
            ):
                raise ValueError(
                    "An input changed during evaluation. Try the update again."
                )
            if validate_sources is not None:
                validate_sources()

        def evaluate(
            key: str,
            inputs: Mapping[Binding, tuple[str, xr.DataArray]],
            files: FileReads,
            authorize: Callable[[tuple[CodeTrustEntry, ...]], object | None],
        ) -> xr.DataArray:
            nonlocal validate_sources
            if resources is None or observed is None:
                raise RuntimeError("A preview plan cannot install a checkpoint")
            check_current()
            lineage = self.manager._lineage_controller
            execution = self.manager._extensions.execution
            try:
                with execution.capture_replay_sources() as capture:
                    result = lineage._evaluate_checkpoint(
                        node, program, spec, inputs, files, authorize
                    )
                    # A stored program publishes a checkpoint. Resolve its
                    # deferred reads before accepting the program or its inputs.
                    data = checkpoint_data(result.data)
                validate_sources = capture.require_current_for_publication
            except _TrustedProvenanceReplayCancelled as exc:
                raise CancelledError(
                    "The recorded operation was not approved."
                ) from exc

            def install(
                undo: ExitStack,
                owner: str,
                publication: ExitStack,
                update: EvaluatedEntry | None,
            ) -> ToolProvenanceSpec | None:
                # Only a rejected publication should undo the new input bindings.
                undo.enter_context(observed.pop_all())
                if result.revisions is not None:
                    result.commit_revisions(self.revisions)
                    for revision in result.revisions.revision_ids:
                        undo.callback(self.revisions.discard_unpublished, revision)
                publication.enter_context(
                    execution.capture_replay_sources(capture)
                ).publish()
                if update is not None and update.forked_from is not None:
                    recorded = self._fork_script(
                        result.provenance_spec, inputs, owner, undo
                    )
                else:
                    recorded = lineage._checkpoint_provenance(
                        node, result.provenance_spec, inputs
                    )
                if update is None or key != update.revision.revision_id:
                    self.revisions.add(
                        spec=recorded,
                        revision_id=key,
                        source_owner_uid=owner,
                        graph_owned=True,
                    )
                    self.revisions.attach_checkpoint(key, data)
                return recorded

            self._pending_checkpoints[key] = install
            resources.callback(self._pending_checkpoints.pop, key)
            return data

        file = (
            spec.file_load_source if spec is not None and spec.kind == "file" else None
        )
        return CheckpointStep(
            bindings,
            evaluate,
            check_current,
            file_path=file.path
            if file is not None
            and file.replay_call is not None
            and file.replay_call.kind != "extension_loader"
            else None,
        )

    def read_retained_inputs(
        self,
        uid: str,
        operands: Collection[Pin | EarlierStep],
        files: FileReads,
        *,
        reloaded_uids: set[str] | None,
    ) -> tuple[dict[Binding, tuple[str, xr.DataArray]], Callable[[], None] | None]:
        """Keep the proposed input history private until the tool accepts it."""
        if not operands:
            return {}, None
        with ExitStack() as resources:
            values, previous, publish = self.graph.read_retained_inputs(
                operands, files, resources, reloaded_uids=reloaded_uids
            )
            if publish is None:
                return values, None
            checkpoints = {
                key: self._pending_checkpoints[key]
                for key in previous
                if key in self._pending_checkpoints
            }

        def commit() -> None:
            if self.manager._operations is not self:
                raise ValueError("The workspace changed during the update.")
            with ExitStack() as rollback, ExitStack() as publication:
                for key, old in previous.items():
                    rollback.callback(self.revisions.discard_unpublished, key)
                    if key in checkpoints:
                        checkpoints[key](rollback, uid, publication, None)
                    else:
                        self.revisions.add(
                            revision_id=key,
                            source_owner_uid=uid,
                            output_alias=self.revisions.output_name(old),
                            input_labels=self.revisions.input_labels(old),
                            graph_owned=True,
                        )
                publish()
                rollback.pop_all()
            for key in previous:
                self._retain_host_revision(key, uid)

        return values, commit

    def _fork_script(
        self,
        spec: ToolProvenanceSpec,
        inputs: Mapping[Binding, tuple[str, xr.DataArray]],
        owner: str,
        undo: ExitStack,
    ) -> ToolProvenanceSpec:
        # A new branch owns its file inputs and can reload them independently.
        detached = []
        for item in spec.replay_inputs:
            if item.follow_source and item.node_uid is not None:
                value = inputs.get(Follow(item.node_uid, item.data_role))
                if value is not None:
                    key, data = value
                    if key not in self.revisions:
                        undo.callback(self.revisions.discard_unpublished, key)
                        self.revisions.adopt_result(key, data, None, owner)
                    item = item.model_copy(
                        update={
                            "node_uid": None,
                            "node_snapshot_token": None,
                            "revision_id": key,
                        }
                    )
            detached.append(item)
        return spec.with_replay_inputs(detached)

    def _stage_revision(
        self,
        node: _ManagedWindowNode,
        undo: ExitStack,
        calculation: EvaluatedCalculation | None = None,
    ) -> None:
        """Change the revision without replacing the ImageTool pixels."""
        snapshot = node.snapshot_token
        raw = node.snapshot_token_for_role("source")
        bindings = node.snapshot_revision_bindings()

        def restore() -> None:
            node._snapshot_token = snapshot
            node._source_snapshot_token = raw
            node.restore_revision_bindings(bindings)

        undo.callback(restore)
        if node.tool_window is None and calculation is not None:
            self._stage_pending_calculation(node, calculation, undo)
        node._stage_snapshot_token()

    @staticmethod
    def _stage_pending_calculation(node, calculation, undo: ExitStack) -> None:
        from erlab.interactive import _saved_tools

        prior = node.pending_workspace_payload_attrs
        if prior is None:
            raise ValueError("Missing tool window settings")
        attrs = dict(prior)
        cls = typing.cast(
            "type[erlab.interactive.utils.ToolWindow]",
            _saved_tools.resolve_saved_tool_class(attrs["tool_cls_qualname"]),
        )
        cls._updated_calculation_attrs(attrs, calculation)
        undo.callback(node.update_pending_workspace_payload_attrs, prior)
        node.update_pending_workspace_payload_attrs(attrs)

    def _retain_host_revision(self, revision: str, uid: str | None) -> None:
        """Keep the host projection until the graph and its current row release it."""
        if not self.revisions.is_graph_owned(revision) and not self.graph.has_producer(
            revision
        ):
            # An existing checkpoint can still be part of another window's
            # history. Only the workspace knows all its independent readers.
            return
        self.revisions.use_graph_history(revision)
        self.graph.on_release(
            revision,
            functools.partial(
                self._release_input, self.revisions, weakref.ref(self.manager), uid
            ),
        )

    @staticmethod
    def _release_input(
        store: _ProvenanceRevisionStore,
        manager_ref: weakref.ReferenceType[ImageToolManager],
        uid: str | None,
        revision: str,
    ) -> None:
        manager = manager_ref()
        node = (
            None
            if manager is None
            or uid is None
            or manager._provenance_revisions is not store
            else manager._tool_graph.nodes.get(uid)
        )
        if node is not None and revision in node.active_revision_ids():
            return
        store.release_graph_result(revision)

    def current_history(self, node: _ManagedWindowNode) -> str | None:
        """Only a live ImageTool display can change independently of its graph row."""
        uid = node.uid
        if (
            self.graph.has_recorded_derivation(uid)
            and uid not in self._installing
            and (not node.is_imagetool or self._tokens.get(uid) == node.snapshot_token)
        ):
            return self.graph.current_revision(uid)
        return None

    def history_spec(
        self, node: _ManagedWindowNode, *, passive: bool = True
    ) -> ToolProvenanceSpec | None:
        """Read history without opening a hidden window or changing saved metadata."""
        key = self.current_history(node)
        if key is not None and (spec := self.revisions.recorded_spec(key)) is not None:
            return spec
        if passive:
            return node.passive_displayed_provenance_spec
        return node.displayed_provenance_spec

    def output_name(self, uid: str, *, output_id: str | None = None) -> str:
        """Get the recorded producer name, including when a display filter is active."""
        key = (
            self.graph.source_revision(uid)
            if output_id is None
            else dict(self.graph.entry(uid).outputs)[output_id]
        )
        return self.revisions.output_name(key)

    def installing(self, uid: str) -> bool:
        return uid in self._installing

    def _opened_file(
        self,
        uid: str,
        path: pathlib.Path,
        prepared: _PreparedInputData,
        pending: ExitStack,
    ) -> tuple[FileLoad | None, ToolProvenanceSpec | None]:
        """Keep a built-in array selection as a native file load."""
        loader = prepared.load_func
        load = None
        if all(op.frame_action() == "storage" for op in prepared.operations):
            resolved = _resolve_load_func(
                loader, source_input_dtype=prepared.source_dtype
            )
            if resolved is not None:
                load = self._file_origin(str(path), resolved.replay_call())
                if load is not None and not prepared.operations:
                    return load, None

        # The displayed data can have a storage operation after its file load.
        # Custom loaders and reductions keep their replay steps on the checkpoint.
        spec = None
        if load is None:
            spec = _load_provenance_from_file_details(
                path,
                loader,
                source_input_dtype=prepared.source_dtype,
                replay_steps=tuple(
                    ReplayStep(operation=op, input_policy="current")
                    for op in prepared.operations
                ),
            )
        self._placements[uid] = _Placement(
            None,
            {
                "file_path": path,
                "load_func": loader,
                "_file_backing": prepared.file_backing,
                "preparation_operations": prepared.operations,
            },
            "derived",
        )
        pending.callback(self._placements.pop, uid)
        return load, spec

    def replace_frames(
        self,
        incoming: Mapping[_ManagedWindowNode, _PreparedInputData],
        *,
        mode: typing.Literal["override", "replace", "independent"] = "override",
        watch: tuple[str, str] | None = None,
        commit_watch: Callable[[], None] | None = None,
    ) -> None:
        """Give an observed source one protected frame, including its display cast."""
        from erlab.interactive.imagetool._colorlevels import image_display_dtype
        from erlab.interactive.imagetool.manager._wrapper import (
            _ImageToolWrapper,
            _normalize_dataarray_name,
        )

        frames: list[CapturedCheckpoint] = []
        unobserved = {}

        def commit() -> None:
            if commit_watch is not None:
                commit_watch()
            for node, prepared in incoming.items():
                if isinstance(node, _ImageToolWrapper):
                    node.set_source_input_ndim(prepared.source_ndim)
                    node.set_source_input_dtype(prepared.source_dtype)
            for frame in frames:
                self.graph.on_release(
                    frame.revision_id, self.revisions.release_graph_result
                )

        with (
            self.manager._workspace_controller.defer_saves(),
            ExitStack() as pending,
            ExitStack() as rollback,
        ):
            for node, prepared in incoming.items():
                uid = node.uid
                data = prepared.data
                if commit_watch is not None:
                    data = data.rename(_normalize_dataarray_name(node.name)).compute()
                if mode != "independent" and not self.graph.needs_capture(uid):
                    # No calculation has read this scan. Preserve lazy acquisition.
                    self.manager.get_imagetool(uid)
                    unobserved[uid] = data
                    continue
                data = data.astype(image_display_dtype(data.dtype), copy=False)
                if mode != "independent":
                    self.observe(node, rollback)
                    data = self.graph.prepare_frame(uid, data)
                load = spec = None
                if prepared.file_path is not None:
                    load, spec = self._opened_file(
                        uid, prepared.file_path, prepared, pending
                    )
                key = self.revisions.add(
                    data,
                    spec,
                    source_owner_uid=uid,
                    graph_owned=True,
                    backing=prepared.file_backing,
                )
                rollback.callback(self.revisions.discard_unpublished, key)
                frames.append(
                    CapturedCheckpoint(
                        uid,
                        key,
                        self.revisions._captured_data(key),
                        file_load=load,
                        backing=prepared.file_backing,
                        preparation=prepared.operations if load is not None else (),
                        watch=WatchedInput(
                            *watch,
                            typing.cast("str | None", data.name),
                            _needs_float64_cast(prepared.source_dtype),
                        )
                        if watch is not None
                        else None,
                        display=self.graph.display_filter(uid)
                        if commit_watch is not None
                        else None,
                    )
                )
            self.graph.replace_frames(
                frames,
                mode=mode,
                on_commit=commit,
                snapshots=tuple(unobserved),
                install_peers=self._install_snapshots(
                    unobserved, keep_history=mode == "replace"
                )
                if unobserved
                else None,
            )
            rollback.pop_all()

    @contextmanager
    def _install_snapshots(
        self,
        changes: Mapping[
            str, AbstractContextManager[None] | xr.DataArray | RenameOperation
        ],
        *,
        keep_history: bool = False,
    ) -> Iterator[Installation]:
        """Stage untouched windows in the same transaction as calculated results."""
        views: list[tuple[_ManagedWindowNode, Callable[[], None]]] = []

        def publish() -> None:
            for node, deliver in views:
                node.release_inactive_graph_bindings()
                notify_after_commit(deliver)
                if isinstance(changes[node.uid], xr.DataArray):
                    notify_after_commit(self.manager._mark_node_data_dirty, node.uid)

        with ExitStack() as restore, ExitStack() as stages:
            for uid, change in changes.items():
                node = self.manager._node_for_target(uid)
                if isinstance(change, RenameOperation):
                    self._stage_revision(node, restore)
                    views.append((node, node._stage_rename(restore, change.name)))
                    continue
                deliver = stages.enter_context(
                    node._stage_data_installation(
                        restore, keep_history=not isinstance(change, xr.DataArray)
                    )
                )
                views.append((node, deliver))
                with node.slicer_area.link_sync_suppressed():
                    if isinstance(change, xr.DataArray):
                        area = node.slicer_area
                        layout = area._uncaptured_layout()
                        area._install_data(
                            self.graph.prepare_snapshot(change, layout),
                            auto_compute=False,
                            source_replaced=True,
                            _keep_layout=False,
                        )
                        area._source_input_layout = SourceLayout(
                            change.name, change.dims
                        )
                        node.set_displayed_provenance(None, advance_snapshot=False)
                        node._stage_snapshot_token()
                        if keep_history and node.tracks_source_history:
                            node.revision_id_for_role("source", rollback=restore)
                        else:
                            node._legacy_source_history_id = None
                    else:
                        # The viewer can change axes without reading a whole scan.
                        with change:
                            node._stage_snapshot_token()
            yield Installation(after_commit=publish)
            stages.close()
            restore.pop_all()

    def apply_layout(
        self,
        edits: Sequence[
            tuple[
                _ManagedWindowNode,
                RenameOperation | TransposeOperation,
                AbstractContextManager[None],
            ]
        ],
    ) -> None:
        """Keep the windows and their undo transactions together until publication."""
        snapshots: dict[str, AbstractContextManager[None] | RenameOperation] = {}

        with (
            self.manager._workspace_controller.defer_saves(),
            self.prepare_inputs() as rollback,
            ExitStack() as placements,
        ):
            operations = {}
            for node, operation, layout in edits:
                uid = node.uid
                if self.manager._tool_graph.nodes.get(uid) is not node:
                    raise RuntimeError("The destination window closed before the edit")
                if uid in operations or uid in snapshots:
                    raise ValueError("Select each window only once.")
                if not self.graph.needs_capture(uid) and (
                    node.imagetool is None or node.slicer_area._has_delayed_acquisition
                ):
                    snapshots[uid] = (
                        operation if isinstance(operation, RenameOperation) else layout
                    )
                    continue
                self.observe(node, rollback)
                operations[uid] = operation
                self._placements[uid] = _Placement(None, None, None, layout=layout)
                placements.callback(self._placements.pop, uid)
            self.graph.apply_layout(
                operations,
                read_layout=self.revisions.checkpoint_layout,
                snapshots=tuple(snapshots),
                install_peers=self._install_snapshots(snapshots) if snapshots else None,
            )
            rollback.pop_all()

    @contextmanager
    def prepare_inputs(self) -> Iterator[ExitStack]:
        """Keep the first observation in the same review as the proposed result."""
        if self._input_review is not None:
            # The constructor already captured the editor's operand.
            with ExitStack() as rollback:
                yield rollback
            return
        review = self._input_review = _InputReview(self.manager)
        try:
            with review.stack, ExitStack() as rollback:
                yield rollback
        finally:
            self._input_review = None

    def _publish_input_review(self, review: _InputReview) -> None:
        # A listener can queue a command before prepare_inputs returns.
        # Its inputs need a new review, even if they run the same code.
        self._input_review = None
        if (
            review.decision is not None
            and review.previous is self.manager._workspace_state.code_trust
        ):
            self.manager._workspace_controller._set_workspace_code_trust(
                review.decision
            )

    def change_calculation_layout(
        self, node: _ManagedWindowNode, operation: ChunkOperation | ComputeOperation
    ) -> None:
        """Change the accepted source without accepting pending inputs."""
        with self.prepare_inputs() as rollback:
            self.observe(node, rollback)
            self.graph.change_history(
                (
                    HistoryChange(
                        node.uid,
                        self.graph.source_revision(node.uid),
                        "amend",
                        append=(operation,),
                    ),
                )
            )
            rollback.pop_all()

    def layout_origin(self, key: str) -> str:
        """Trace a source back through changes that keep all values and axes."""
        while self.graph.has_revision(key):
            previous = _layout_input(self.graph.revision(key))
            if previous is None:
                break
            key = previous
        return key

    def filter_checkpoint(
        self, uid: str, document: GraphDocument | None = None
    ) -> tuple[DisplayFilter, xr.DataArray] | None:
        """Open or duplicate the accepted display without running the filter again."""
        if document is not None:
            # Visible windows can open before their graph has been installed.
            view = document.display_filter(uid)
            if view is None:
                return None
            return view, self.revisions._captured_data(document.entries[uid].displayed)
        view = self.graph.display_filter(uid)
        if view is None:
            return None
        return view, self.graph.checkpoint_snapshot(self.graph.current_revision(uid))

    def preview_filter(
        self, node: _ManagedWindowNode, view: DisplayFilter
    ) -> FilterPreview | None:
        # A preview must not capture a live frame or change accepted history.
        if (
            node.uid in self._installing
            or self._tokens.get(node.uid) != node.snapshot_token
        ):
            return None
        return self.graph.preview_filter(node.uid, view)

    def submit_filters(
        self,
        changes: Mapping[str, DisplayFilter | None],
        *,
        update: bool = True,
        emit_edited: bool = True,
    ) -> None:
        """Submit the selection together, also when a result listener edits it."""
        captured = copy.deepcopy(dict(changes))
        self.graph.dispatch(
            lambda: self.apply_filters(captured, update=update, emit_edited=emit_edited)
        )

    def apply_filters(
        self,
        changes: Mapping[str, DisplayFilter | None],
        *,
        update: bool,
        emit_edited: bool,
    ) -> None:
        """Calculate and install a selection within the current command."""
        targets: dict[str, _ManagedWindowNode] = {}
        displays: list[Callable[[], None]] = []

        def stage(uid: str, key: str, data: xr.DataArray | None) -> None:
            node = targets[uid]
            area = node.slicer_area
            view = changes[uid]
            if data is not None:
                rollback.callback(self.revisions.discard_unpublished, key)
                self.revisions.adopt_result(key, data, None, uid)
                data = area._normalize_filter_result_for_dims(
                    data, tuple(area._rendered_data.dims)
                )
            displays.append(
                renders.enter_context(
                    area._stage_display_filter(view, data, update=update)
                )
            )
            node.stage_displayed_revision(key, rollback)
            rollback.callback(self._tokens.__setitem__, uid, self._tokens[uid])
            self._tokens[uid] = node.snapshot_token

        with (
            self.manager._workspace_controller.defer_saves(),
            ExitStack() as renders,
            self.prepare_inputs() as rollback,
        ):
            for uid, view in changes.items():
                node = self.manager._node_for_target(uid)
                if view is None and not node.slicer_area.has_active_filter:
                    continue
                self.observe(node, rollback)
                renders.enter_context(
                    self.graph.retain(self.graph.current_revision(uid))
                )
                targets[uid] = node
            # Filters do not add executable content. Finish reviewing the
            # observed programs before any display is accepted.
            approval = self._input_review
            if approval is not None:
                approval.stack.close()
            keys = self.graph.set_display_operations(
                {uid: changes[uid] for uid in targets}, stage=stage
            )
            rollback.pop_all()
            if approval is not None:
                self._publish_input_review(approval)
            for uid, key in keys.items():
                if changes[uid] is not None:
                    self._retain_host_revision(key, uid)

        with self.manager._workspace_controller.defer_saves(), self.graph.deliver():
            for uid in keys:
                notify_after_commit(self.manager._mark_node_data_dirty, uid)
            # An observer of one window must not suppress another window's signal.
            for publish in displays:
                notify_after_commit(publish)
            for node in targets.values():
                notify_after_commit(
                    node._schedule_snapshot_token_refresh, defer_refresh=True
                )
                with (
                    node._suspend_snapshot_updates(),
                    node._suspend_descendant_propagation(),
                ):
                    notify_after_commit(
                        node.slicer_area._notify_filter_change,
                        accepted=True,
                        edited=emit_edited,
                    )

    def changed(
        self, node: _ManagedWindowNode, *, displayed_data: xr.DataArray | None = None
    ) -> None:
        uid = node.uid
        if uid in self._installing or (
            (tool := node.tool_window) is not None and tool._uses_graph()
        ):
            return
        if uid not in self.graph:
            node.release_inactive_graph_bindings()
            self.observe_source(node)
            self.graph.source_changed(uid)
            return
        source = self.graph.source_revision(uid)
        # Only a display publication on the same source can keep its recipe.
        if (
            displayed_data is not None
            and node.imagetool is not None
            and node.current_revision_id == source
        ):
            operation = node.slicer_area._recorded_filter
            if operation is not None or self.graph.current_revision(uid) != source:
                key = self.graph.set_display_operation(uid, operation)
                if operation is not None:
                    self.revisions.adopt_result(
                        key, self.graph.checkpoint_snapshot(key), None, uid
                    )
                    self._retain_host_revision(key, uid)
                node.bind_displayed_revision(key)
                self._tokens[uid] = node.snapshot_token
                return
        self.observe(node, displayed_data=displayed_data)

    def _release_unused_inputs(self, uids: set[str]) -> None:
        for uid in uids:
            # An open tool still owns its accepted arrays, including results
            # with no recorded producer and no remaining output windows.
            node = self.manager._tool_graph.nodes.get(uid)
            if (node is None or node.is_imagetool) and self.graph.release_unused_array(
                uid
            ):
                self._tokens.pop(uid, None)

    def removed(self, uid: str) -> None:
        self._tokens.pop(uid, None)
        sources = self.graph.followed_entries(uid)
        self.graph.remove_entry(uid)
        self._release_unused_inputs(sources)

    def submit_tool_output(
        self,
        parent: str,
        output_id: str,
        existing: str | None,
    ) -> str:
        """Follow the tool's accepted preview, including when the input is stale."""
        node = self.manager._node_for_target(parent)
        tool = node.tool_window
        if (
            tool is None
            or parent not in self.graph
            or self.graph.entry(parent).preview_unavailable
        ):
            raise ValueError(
                "Run the calculation in the tool before opening its result."
            )
        primary = self.graph.tool_output(parent, output_id)
        auto = False
        if existing is not None:
            if self.graph.has_recipe(existing) and primary == self.graph.image_input(
                existing
            ):
                self.graph.reapply(existing)
                return existing
            # Only a released callback still needs its initial graph binding.
            previous = self.manager._node_for_target(existing)
            previous.require_callback_output(parent, output_id)
            auto = previous.source_auto_update
        steps = tool._graph_output_operations(output_id) or (
            tool._graph_output_step(output_id),
        )
        uid = existing or self.manager._next_node_uid()
        with self.prepare_inputs() as rollback:
            if existing is not None:
                self.observe(self.manager._node_for_target(existing), rollback)
            self._placements[uid] = _Placement(
                parent if existing is None else None,
                {} if existing is None else None,
                tool._graph_output_name(output_id)
                or self.output_name(parent, output_id=primary.output_id),
            )
            try:
                self.graph.submit_tool_output(
                    uid,
                    primary,
                    steps,
                    replace_existing=existing is not None,
                    auto=auto,
                )
                rollback.pop_all()
            finally:
                self._placements.pop(uid, None)
        return uid

    def edit_steps(
        self,
        changes: Sequence[HistoryChange],
        *,
        files: FileReads | None = None,
        checkpoints: Sequence[CapturedCheckpoint] = (),
        review: Callable[[], None] | None = None,
    ) -> None:
        """Scope approval to the exact Python entered for each edited calculation."""
        edits = []
        with ExitStack() as pending:
            for change in changes:
                if isinstance(change.operation, PythonOperation):
                    owner = code_owner_id(change.operation)
                    uid = change.entry_id
                    self._placements[uid] = _Placement(
                        None,
                        None,
                        None,
                        reviewed_entries=calculation_code_trust_entries(
                            change.operation, owner
                        ),
                    )
                    pending.callback(self._placements.pop, uid)
                    change = replace(change, code_owner=owner)
                edits.append(change)

            def bind() -> None:
                for item in checkpoints:
                    self._retain_host_revision(item.revision_id, item.entry_id)

            self.graph.change_history(
                edits,
                files=files,
                checkpoints=checkpoints,
                install_peers=nullcontext(Installation(review=review, bind=bind))
                if checkpoints or review is not None
                else None,
            )

    def capture_displayed(self, node: _ManagedWindowNode) -> CapturedInput:
        """Read a displayed revision and its label together before running a command."""
        self.observe(node)
        return self.graph.capture(
            node.uid,
            presentation=(node.display_text.strip(), node.snapshot_token),
        )

    def publish_calculation(
        self,
        calculation: CapturedCalculation,
        *,
        destination: str | None = None,
        window_options: Mapping[str, typing.Any] | None = None,
        output_name: str = "derived",
        input_names: Mapping[str, str] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """Install an already calculated result through the usual graph transaction."""
        uid = destination if destination is not None else self.manager._next_node_uid()
        # A window can lose its last published follower while a console variable
        # still holds its earlier revision. Restore observation before binding it.
        sources = calculation.entry_ids
        if destination is not None:
            if (
                destination in sources
                and (selected := self.graph.replacement_selection(destination))
                is not None
            ):
                sources |= {selected.source.entry_id}
            sources |= {destination}
        with self.prepare_inputs() as rollback:
            for source in sources:
                node = self.manager._tool_graph.nodes.get(source)
                if node is not None and source not in self.graph:
                    self.observe(node, rollback)
            self._placements[uid] = _Placement(
                None,
                (window_options or {}) if destination is None else None,
                output_name,
                input_names=input_names,
            )
            try:
                self.graph.publish_calculation(
                    uid,
                    calculation,
                    replace_existing=destination is not None,
                    is_cancelled=is_cancelled,
                )
                rollback.pop_all()
            finally:
                self._placements.pop(uid, None)

    def append_operations(
        self,
        uid: str,
        operations: tuple[ToolProvenanceOperation, ...],
        *,
        input_role: ScriptInputDataRole,
        output_name: str | None = None,
        reviewed_entries: tuple[CodeTrustEntry, ...] = (),
    ) -> None:
        """Apply a pasted workflow or change layout under the accepted filter."""
        if not operations:
            return
        self.submit_many(
            [
                OperationTarget(
                    operations,
                    {"data": Follow(uid, input_role)},
                    uid,
                    reviewed_entries=reviewed_entries,
                )
            ],
            placement="replace",
            output_name=output_name,
            preserve_display=input_role == "source",
        )

    def submit(
        self,
        operation: ToolProvenanceOperation,
        inputs: Mapping[str, Follow],
        *,
        then: Sequence[ToolProvenanceOperation] = (),
        placement: typing.Literal["nest", "detach", "replace"],
        destination: str | None = None,
        window_options: Mapping[str, typing.Any] | None = None,
        output_name: str,
        input_names: Mapping[str, str] | None = None,
        reviewed_entries: tuple[CodeTrustEntry, ...] = (),
    ) -> str:
        """Resolve the explicitly selected entries and publish one calculation."""
        (uid,) = self.submit_many(
            [
                OperationTarget(
                    (operation, *then),
                    inputs,
                    destination,
                    window_options,
                    input_names=input_names,
                    reviewed_entries=reviewed_entries,
                )
            ],
            placement=placement,
            output_name=output_name,
        )
        if placement == "replace":
            self.manager._sigDataReplaced.emit()
        return uid

    def submit_many(
        self,
        targets: Sequence[OperationTarget],
        *,
        placement: typing.Literal["nest", "detach", "replace"],
        output_name: str | None,
        preserve_display: bool = False,
    ) -> tuple[str, ...]:
        """Prepare all inputs and window placements for a single publication."""
        following = {}
        sources: set[str] = set()
        recipes = {}
        placements = {}
        reviewed = {}
        batch = len(targets) > 1
        for target in targets:
            inputs = {
                binding.entry_id
                for binding in target.inputs.values()
                if isinstance(binding, Follow)
            }
            sources.update(inputs)
            destination = target.destination
            if placement == "detach":
                if destination is not None:
                    raise ValueError("A top-level result has no destination window.")
            elif destination is None:
                raise ValueError("A child or replacement needs a destination window.")
            elif placement == "replace":
                sources.add(destination)
                if (
                    destination in inputs
                    and (selected := self.graph.replacement_selection(destination))
                    is not None
                ):
                    sources.add(selected.source.entry_id)
            else:
                # A placement alone must not capture an unrelated window.
                self.manager._node_for_target(destination)
            uid = (
                typing.cast("str", destination)
                if placement == "replace"
                else self.manager._next_node_uid()
            )
            if uid in recipes:
                raise ValueError("Select each replacement window only once.")
            operation, *steps = target.operations
            recipes[uid] = Recipe.bind(operation, **target.inputs)
            if steps:
                following[uid] = steps
            label = None
            if batch:
                source_binding = target.inputs["data"]
                if not isinstance(source_binding, Follow):
                    raise ValueError("A batch calculation needs a source window.")
                label = self.manager._node_for_target(
                    source_binding.entry_id
                ).display_text
            placements[uid] = _Placement(
                destination if placement == "nest" else None,
                None if placement == "replace" else target.window_options or {},
                output_name,
                label,
                target.input_names,
            )
            if target.reviewed_entries:
                reviewed[uid] = {
                    entry.execution_identity() for entry in target.reviewed_entries
                }

        def bind_code(uid: str, entries: tuple[CodeTrustEntry, ...]) -> None:
            # Only a new step in this submission can acquire the approval.
            # Existing inputs keep their own owners even for identical code.
            if not entries or uid not in reviewed:
                return
            if any(
                entry.execution_identity() not in reviewed[uid] for entry in entries
            ):
                raise CancelledError("The reviewed code changed.")
            placement = self._placements[uid]
            self._placements[uid] = replace(
                placement, reviewed_entries=placement.reviewed_entries + entries
            )

        try:
            with self.prepare_inputs() as rollback:
                for source in sources:
                    self.observe(self.manager._node_for_target(source), rollback)
                self._placements.update(placements)
                self.graph.submit(
                    recipes,
                    then=following,
                    bind_code=bind_code if reviewed else None,
                    replace_existing=placement == "replace",
                    preserve_display=preserve_display,
                )
                rollback.pop_all()
        except BatchCalculationError as exc:
            label = placements[exc.entry_id].batch_label
            raise ValueError(f"Target: {label}\n{exc}") from exc
        finally:
            for uid in placements:
                self._placements.pop(uid, None)
        self._release_unused_inputs(sources)
        return tuple(recipes)

    def _record_inputs(
        self,
        applications: tuple[Application, ...],
        revision_id: str,
        update: EvaluatedEntry,
    ) -> _InputLabels:
        """Keep the original labels while an edit uses the same operands."""
        previous = update.previous.get(revision_id)
        old = dict(self.revisions.input_labels(previous)) if previous else {}
        unchanged = (
            set(self.graph.history_inputs(previous)) if previous and old else set()
        )
        placement = self._placements.get(update.entry_id)
        names = (
            placement.input_names
            if placement is not None and revision_id == update.revision.revision_id
            else None
        )
        # Console expressions can outlive their windows. A group reads its
        # external operands in the first application.
        first = applications[1].inputs[0][1] if len(applications) > 1 else revision_id
        labels = {}
        for origin, key in applications[0].recorded_inputs():
            slot = origin.slot
            captured = update.captured.get((first, slot))
            if captured is not None:
                text, token = captured
                labels[slot] = _InputLabel(
                    slot, text or slot, token if origin.entry_id is not None else None
                )
                continue
            label = old.get(slot)
            if label is not None and (origin, key) in unchanged:
                labels[slot] = label
                continue
            name = label.name if label is not None else slot
            if names is not None:
                name = names.get(slot, name)
            uid = origin.entry_id
            node = self.manager._tool_graph.nodes.get(uid) if uid is not None else None
            if node is not None:
                labels[slot] = _InputLabel(
                    name,
                    node.display_text.strip() or name,
                    node.snapshot_token_for_role(origin.role),
                )
            elif name != slot:
                labels[slot] = _InputLabel(name, name, None)
        return tuple(labels.items())

    def _presentation(
        self,
        revision: DataRevision,
        output_name: str,
        earlier: Mapping[str, DataRevision],
        update: EvaluatedEntry,
    ) -> tuple[str | None, _InputLabels]:
        """Only names and labels belong to the Manager."""
        producer = revision.producer
        if not isinstance(producer, Application):
            return None, ()
        applications = recorded_group(producer, earlier.get) or (producer,)
        name = producer.operation.preferred_replay_output_name() or output_name
        alias = name if name != revision.history_output_name else None
        return alias, self._record_inputs(applications, revision.revision_id, update)

    def _draw_accepted(
        self,
        node: _ManagedWindowNode,
        draw: Callable[[], Callable[[], None] | None],
        notifications: list[Callable[[], None]],
    ) -> None:
        """Disable a failed view until it displays the current calculation."""
        tool = node.tool_window
        if tool is None:
            return

        def refresh():
            notify = draw()
            if tool._disabled_for_draw:
                tool._disabled_for_draw = False
                tool.setEnabled(True)
            return notify

        try:
            if (notify := refresh()) is not None:
                notifications.append(notify)
        except Exception:
            logging.getLogger(__name__).exception(
                "Could not draw the accepted calculation"
            )
            if tool.isEnabled():
                tool._disabled_for_draw = True
                tool.setEnabled(False)
            # Clearing a result keeps its revision for existing views. A later
            # editor command can replace the view without changing that ID.
            token = node.snapshot_token

            def retry() -> None:
                if (
                    self.manager._operations is not self
                    or node.tool_window is not tool
                    or not erlab.interactive.utils.qt_is_valid(tool)
                    or node.uid not in self.graph
                    or node.snapshot_token != token
                ):
                    return
                with (
                    self.manager._workspace_controller.defer_saves(),
                    self.graph.deliver(),
                ):
                    with (
                        node._suspend_descendant_propagation(),
                        node._suspend_snapshot_updates(),
                        QtCore.QSignalBlocker(tool),
                    ):
                        completed = refresh()
                    if completed is not None:
                        completed()

            QtCore.QTimer.singleShot(0, functools.partial(notify_after_commit, retry))

    @contextmanager
    def _install(self, updates: tuple[EvaluatedEntry, ...]) -> Iterator[Installation]:
        """Keep every affected view reversible until all installers succeed."""
        for update in updates:
            placement = self._placements.get(update.entry_id)
            if placement is not None and placement.batch_label is not None:
                with batch_target(placement.batch_label):
                    erlab.interactive.imagetool.slicer.ArraySlicer.preflight_array(
                        update.data
                    )

        previews: list[
            tuple[
                _ManagedWindowNode, Callable[[], Callable[[], None] | None] | None, bool
            ]
        ] = []
        attachments: dict[_ManagedWindowNode, Callable[[], None]] = {}
        views: list[Callable[[], None]] = []
        added: dict[str, None] = {}
        review_editor = False
        approval = self._input_review or _InputReview(self.manager)

        def bind() -> None:
            for update in updates:
                # The graph retains the accepted operands. A window can now
                # release its references to the previous calculation.
                node = self.manager._node_for_target(update.entry_id)
                self.graph.retain_inputs(node, ())

        @self.manager._workspace_controller.defer_saves()
        def after_commit() -> None:
            for node in attachments:
                node._claim_tool_window()
            for script in scripts:
                self.manager._workspace_state.extension_scripts.remember_verified_source(
                    script.record.script_name,
                    script.record.source_hash,
                    script.source_bytes,
                )
            for key in published:
                self.graph.on_release(key, self.revisions.release_graph_result)
            with (
                self.manager._workspace_ui_refresh_context()
                if approval.decision is not None
                else nullcontext()
            ):
                self._publish_input_review(approval)
                for update in updates:
                    uid = update.entry_id
                    if uid in added:
                        notify_after_commit(self.manager._mark_node_added, uid)
                    elif (
                        update.source_changed and update.rename is None
                    ) or update.calculation is not None:
                        notify_after_commit(self.manager._mark_node_data_dirty, uid)
                    else:
                        notify_after_commit(self.manager._mark_node_state_dirty, uid)
            # A child QObject can signal even if its editor is blocked. Never
            # change any live controls while an update can still be rejected.
            completed: list[Callable[[], None]] = []
            for node, draw, _ in previews:
                tool = node.tool_window
                if tool is not None and node in attachments:
                    # Approval can update the fit and emit child control signals.
                    notify_after_commit(attachments[node])
                    notify_after_commit(tool._use_graph_inputs, restored=False)
                    notify_after_commit(tool._finish_manager_binding)
                if draw is not None and tool is not None:
                    with (
                        node._suspend_descendant_propagation(),
                        node._suspend_snapshot_updates(),
                        QtCore.QSignalBlocker(tool),
                    ):
                        notify_after_commit(self._draw_accepted, node, draw, completed)
            for uid in added:
                notify_after_commit(self.manager._insert_imagetool_row, uid)
            for uid in added:
                # A previous observer can close another result.
                window = self.manager._tool_graph.nodes.get(uid)
                if window is not None and window.is_imagetool:
                    notify_after_commit(window.show)
            for publish in views:
                notify_after_commit(publish)
            for notify in completed:
                notify_after_commit(notify)
            for node, _, changed in previews:
                notify_after_commit(self.manager.tree_view.refresh, node.uid)
                if not changed:
                    continue
                tool = node.tool_window
                if tool is None:
                    continue
                notify_after_commit(
                    node._schedule_snapshot_token_refresh, defer_refresh=True
                )
                notify_after_commit(tool._refresh_source_status_widget)
                notify_after_commit(tool._notify_provenance_changed)
                notify_after_commit(tool.sigDataChanged.emit)
                notify_after_commit(tool.sigInfoChanged.emit)
            notify_after_commit(
                self.manager._schedule_selected_details_refresh,
                changed_uids={update.entry_id for update in updates},
            )

        published: set[str] = set()
        workspace = self.manager._workspace_controller
        with (
            self.installing_entries(update.entry_id for update in updates),
            ExitStack() as blockers,
            ExitStack() as rollback,
        ):
            # Restore the windows before discarding the revisions they may still use.
            revisions = rollback.enter_context(ExitStack())

            def track_revision(key: str) -> None:
                published.add(key)
                revisions.callback(self.revisions.discard_unpublished, key)

            for update in updates:
                uid = update.entry_id
                node = self.manager._tool_graph.nodes.get(uid)
                if update.revision.revision_id not in self.revisions:
                    track_revision(update.revision.revision_id)
                if update.display is not None:
                    track_revision(update.display.revision.revision_id)
                placement = self._placements.get(uid)
                if placement is not None and placement.editor is not None:
                    node = placement.editor
                    if update.calculation is None or node.tool_window is None:
                        raise ValueError("The editor is no longer available")
                    self._bind_new_inputs(
                        node.tool_window, update.calculation.inputs, rollback
                    )
                    attachments[node] = node._prepare_tool_window(
                        node.tool_window, rollback
                    )
                    added[uid] = None
                    rollback.callback(self.manager._unregister_node_view, uid)
                    self.manager._register_child_node(node)
                    application = update.calculation.application
                    if application is None or application.is_source_view:
                        # The window already displays this input and its calibration.
                        previews.append((node, None, update.source_changed))
                        continue
                if node is not None:
                    if update.calculation is not None:
                        if (
                            node.tool_window is None
                            and node.pending_workspace_tool_payload is None
                        ):
                            raise ValueError("The calculation is no longer available")
                        tool = node.tool_window
                        # A data update of an existing code-free editor cannot
                        # introduce a new owner. Selections also belong to the graph.
                        calculation = update.calculation
                        review_editor |= (
                            placement is not None
                            or tool is None
                            or tool._CODE_TRUST_DOMAIN is not None
                            or not calculation.inputs_changed
                            or (
                                calculation.application is not None
                                and calculation.application.code_owner is not None
                            )
                            or any(
                                any(item.code_owners)
                                for item in calculation.entry.tracked_inputs
                            )
                        )
                        draw = (
                            None
                            if tool is None
                            else tool._prepare_editor_change(update.calculation)
                        )
                        previews.append((node, draw, update.source_changed))
                else:
                    added[uid] = None
            with ExitStack() as notifications, approval.stack.pop_all() as review:
                try:
                    # Check the proposed graph while all the windows are reversible.
                    edits = self._reviewed_entries()
                    if (
                        edits
                        or attachments
                        or review_editor
                        or self._pending_checkpoints
                    ):
                        approval.required = review.enter_context(
                            workspace.local_provenance_change(
                                edited_entries=edits,
                                execution_entries=edits,
                                source_owners={
                                    update.entry_id: (update.forked_from,)
                                    for update in updates
                                    if update.forked_from is not None
                                },
                                publish_trust=approval.reviewed,
                            )
                        )
                    for update in updates:
                        uid = update.entry_id
                        placement = self._placements.get(uid)
                        layout = placement.layout if placement else None
                        if uid in added and update.calculation is None:
                            rollback.callback(self._remove_uncommitted_window, uid)
                        elif update.calculation is None:
                            node = self.manager._node_for_target(uid)
                            if update.rename is not None:
                                self._stage_revision(node, rollback)
                                views.append(
                                    node._stage_rename(
                                        rollback,
                                        update.rename.name,
                                    )
                                )
                            elif node.is_imagetool:
                                if node.imagetool is None:
                                    self.manager.get_imagetool(uid)
                                keep_history = layout is not None or (
                                    placement is None
                                    and node.slicer_area._can_keep_axis_history(
                                        update.data
                                    )
                                )
                                views.append(
                                    blockers.enter_context(
                                        node._stage_data_installation(
                                            rollback,
                                            keep_history=keep_history,
                                        )
                                    )
                                )
                                if layout is not None:
                                    # The graph has resolved all peers. Refreshing
                                    # one window must not issue a second command.
                                    blockers.enter_context(
                                        node.slicer_area.link_sync_suppressed()
                                    )
                        with (
                            batch_target(placement.batch_label if placement else None),
                            layout if layout is not None else nullcontext(),
                        ):
                            self._install_row(
                                update,
                                placement,
                                track_revision,
                                revisions,
                                notifications,
                            )
                    for update in updates:
                        key = update.revision.revision_id
                        if (
                            update.calculation is None
                            and key in self.revisions
                            and not self.revisions.has_data(key)
                            and update.payload is not None
                        ):
                            # Revert can make an intermediate result the source again.
                            self.revisions.attach_checkpoint(key, update.data)
                            rollback.callback(self.revisions.release_checkpoint, key)
                    # Constructing a view can run Qt callbacks.
                    scripts = self._check_routines(updates)
                    yield Installation(
                        review=review.close if approval.required else None,
                        bind=bind,
                        after_commit=after_commit,
                    )
                except BaseException:
                    rollback.close()
                    for update in updates:
                        uid = update.entry_id
                        node = self.manager._tool_graph.nodes.get(uid)
                        if node is None or not node.is_imagetool:
                            self._tokens.pop(uid, None)
                        else:
                            self._tokens[uid] = node.snapshot_token
                    raise
                rollback.pop_all()

    def _check_routines(
        self, updates: tuple[EvaluatedEntry, ...]
    ) -> tuple[_PinnedScript, ...]:
        """Recheck each new routine once, including steps without a window."""
        scripts = {}
        for update in updates:
            for revision in (update.revision, *update.earlier):
                step = revision.producer
                if not isinstance(step, Application) or not isinstance(
                    step.operation, ExtensionRoutineOperation
                ):
                    continue
                op = step.operation
                key = op.script_name, op.source_hash, op.routine_id
                if key not in scripts and not self.graph.has_revision(
                    revision.revision_id
                ):
                    scripts[key] = (
                        self.manager._extensions.execution._require_current_capability(
                            op.script_name, op.source_hash, "routine", op.routine_id
                        )
                    )
        return tuple(scripts.values())

    def _remove_uncommitted_window(self, uid: str) -> None:
        node = self.manager._tool_graph.nodes.get(uid)
        if node is not None:
            from erlab.interactive.imagetool.manager._wrapper import _ImageToolWrapper

            if isinstance(node, _ImageToolWrapper):
                # Rollback still owns this hidden window during document close.
                self.manager._remove_imagetool(
                    node.index, update_view=False, preflight=False
                )
            else:
                self.manager._remove_uid_target(uid, update_view=False, preflight=False)

    def _install_row(
        self,
        update: EvaluatedEntry,
        destination: _Placement | None,
        track_revision: Callable[[str], None],
        rollback: ExitStack,
        publication: ExitStack,
    ) -> None:
        uid = update.entry_id
        node = self.manager._tool_graph.nodes.get(uid)
        if update.forked_from is not None:
            destination = _Placement(None, {}, self.output_name(update.forked_from))
        if destination is not None and destination.output_name is not None:
            name = destination.output_name
        elif update.calculation is not None:
            name = update.revision.history_output_name or "result"
        elif update.revision.revision_id in self.revisions:
            name = self.revisions.output_name(update.revision.revision_id)
        else:
            name = self.output_name(uid)
        # An edited or refreshed step can have no window of its own. Its row
        # needs the recorded inputs while the graph owns the calculated array.
        earlier = {rev.revision_id: rev for rev in update.earlier}
        for revision in earlier.values():
            key = revision.revision_id
            if key in self.revisions:
                continue
            alias, labels = self._presentation(
                revision,
                revision.history_output_name or name,
                earlier,
                update,
            )
            track_revision(key)
            checkpoint = self._pending_checkpoints.get(key)
            if checkpoint is not None:
                checkpoint(rollback, uid, publication, update)
                continue
            self.revisions.add(
                revision_id=key,
                output_alias=alias,
                source_owner_uid=uid,
                graph_owned=True,
                input_labels=labels,
            )
        alias, labels = self._presentation(update.revision, name, earlier, update)
        checkpoint = self._pending_checkpoints.get(update.revision.revision_id)
        if update.calculation is not None and node is not None:
            if update.source_changed:
                self._stage_revision(node, rollback, update.calculation)
            if update.revision.revision_id in self.revisions:
                return
            self.revisions.add(
                revision_id=update.revision.revision_id,
                source_owner_uid=uid,
                graph_owned=True,
                output_alias=alias,
                input_labels=labels,
            )
            return
        spec = None
        if checkpoint is not None:
            spec = checkpoint(rollback, uid, publication, update)
        elif update.revision.producer is None and (
            update.source_changed or node is None
        ):
            spec = self.revisions.copy_provenance(update.revision.revision_id)

        selected = update.selection
        if (
            selected is not None
            and selected.source_kind is not None
            and node is not None
        ):
            source = ToolProvenanceSpec(
                kind=selected.source_kind, source_operations=selected.selection
            )
            if node.source_spec != source:
                with node._suspend_snapshot_updates():
                    node.set_source_binding(
                        source, auto_update=node.source_auto_update, state=None
                    )

        if update.rename is not None:
            if node is None:
                raise RuntimeError("The window closed before the rename")
        elif node is not None and (
            checkpoint is not None
            or (destination is not None and destination.layout is not None)
            or selected is not None
        ):
            node._install_graph_source(protected_data(update.data), spec, detach=False)
        elif not update.source_changed and node is not None:
            spec = node.provenance_spec if update.revision.producer is None else None
        else:
            options = dict(destination.window_options or {}) if destination else {}
            load = update.revision.producer
            if isinstance(load, FileLoad):
                options.update(
                    file_path=pathlib.Path(load.source.path),
                    load_func=_file_loader(load.call),
                    _file_backing=update.revision.backing,
                )
                if node is not None:
                    options["_restore_file_checkpoint"] = self.graph.has_revision(
                        update.revision.revision_id
                    )
            if node is None:
                if destination is None or destination.window_options is None:
                    raise RuntimeError("The destination window is no longer available.")
                tool = self._result_window(update, options)
                try:
                    if destination.parent is None:
                        self.manager.add_imagetool(
                            tool, uid=uid, _defer_view=True, provenance_spec=spec
                        )
                    else:
                        self.manager.add_imagetool_child(
                            tool,
                            destination.parent,
                            uid=uid,
                            _defer_view=True,
                            provenance_spec=spec,
                        )
                except Exception:
                    # The installer can only roll back rows registered with the Manager.
                    if uid not in self.manager._tool_graph.nodes:
                        tool.close()
                        tool.deleteLater()
                    raise
                node = self.manager._node_for_target(uid)
            elif (
                (layout_input := _layout_input(update.revision)) is not None
                and uid in self.graph
                and layout_input == self.graph.source_revision(uid)
            ):
                # Only the backing changed. Figures can keep their snapshot
                # references. A recalculated filter gets its own display token below.
                with (
                    node._suspend_descendant_propagation(),
                    node._suspend_snapshot_updates(),
                ):
                    node.slicer_area._install_calculation_layout(
                        update.data, restore_filter=False
                    )
                    node.set_displayed_provenance(spec, advance_snapshot=False)
            else:
                node._install_graph_source(
                    protected_data(update.data),
                    spec,
                    detach=True,
                    file_options=options,
                )
            if isinstance(load, FileLoad):
                origin = node.slicer_area._file_input
                if origin is not None:
                    node.slicer_area._file_input = replace(origin, call=load.call)
        if update.revision.revision_id not in self.revisions:
            self.revisions.adopt_result(
                update.revision.revision_id,
                update.payload,
                spec,
                uid,
                output_alias=alias,
                input_labels=labels,
            )
        if update.source_changed:
            node.restore_current_revision_id(update.revision.revision_id)
        if update.rename is not None or (
            update.display is None and update.source_changed
        ):
            self._bind_display(node, update)
        else:
            self._install_display(node, update)
        self._tokens[uid] = node.snapshot_token

    def _install_display(
        self,
        node: _ManagedWindowNode,
        update: EvaluatedEntry,
    ) -> None:
        area = node.slicer_area
        displayed = update.display
        with (
            node._suspend_descendant_propagation(),
            node._suspend_snapshot_updates(),
        ):
            if displayed is None:
                area._apply_filter_func(None, accept=True)
            else:
                area._apply_filter_result(
                    displayed.data,
                    displayed.filter.apply,
                    view=displayed.filter,
                    accept=True,
                )
        node._stage_displayed_snapshot_token(filtered=displayed is not None)
        self._bind_display(node, update)

    def _bind_display(self, node: _ManagedWindowNode, update: EvaluatedEntry) -> None:
        displayed = update.display
        if displayed is None:
            key = update.revision.revision_id
        else:
            key = displayed.revision.revision_id
            self.revisions.adopt_result(key, displayed.payload, None, node.uid)
        node.bind_displayed_revision(key)

    def input_label(self, binding: Follow | Pin | FileSource) -> str:
        """Name the visible source, including a retained input of a closed window."""
        if isinstance(binding, FileSource):
            return pathlib.Path(binding.path).name
        if isinstance(binding, Pin):
            return "Saved input"
        source = self.manager._tool_graph.nodes.get(binding.entry_id)
        if source is None:
            recorded = self.graph.retained_input(binding, reload=False)
            if recorded is None:
                return "Missing input"
            paths = self.revisions.file_paths(recorded.revision_id, primary_only=True)
            if path := next(paths, None):
                return f"{pathlib.Path(path).name} · closed"
            return "Closed window · saved input"
        label = window_source_label(self.manager, source)
        if binding.selector != "displayed":
            label += f" ({binding.selector})"
        return label

    def reload_scope(self, uid: str) -> Iterator[Follow | str]:
        """Resolve file names for imported programs in the graph's reload plan."""
        graph = self.graph

        def skip_recorded(item: ScriptInput) -> bool:
            # A fixed input keeps its saved value. A live one uses the graph.
            return not item.follow_source or (
                item.node_uid is not None
                and (
                    graph.has_source(item.node_uid)
                    or item.node_uid in self.manager._tool_graph.nodes
                )
            )

        for source in graph.reload_sources(uid):
            if isinstance(source, FileSource):
                yield source.path
            elif isinstance(source, EarlierStep):
                yield from self.revisions.file_paths(
                    source.revision_id, skip_producer=skip_recorded
                )
            else:
                yield source
                if graph.has_recipe(source.entry_id):
                    continue
                node = self.manager._tool_graph.nodes.get(source.entry_id)
                if (
                    node is not None
                    and node.is_imagetool
                    and not node.has_source_binding
                ):
                    yield from self.revisions.file_paths(
                        node.persistence_provenance_spec, skip_producer=skip_recorded
                    )

    def reload_paths(self, uid: str) -> Iterator[str]:
        return (item for item in self.reload_scope(uid) if isinstance(item, str))

    def has_reload_file(self, uid: str) -> bool:
        return next(self.reload_paths(uid), None) is not None

    def reload_problem(self, uid: str) -> str | None:
        has_file = False
        for path in self.reload_paths(uid):
            has_file = True
            if not pathlib.Path(path).is_file():
                return f"Restore the missing file {path!r}, then reload."
        if not has_file and self.graph.tracked_inputs(uid):
            return "This tool has no reloadable source. Reopen the source data."
        return None

    @staticmethod
    def _result_window(
        update: EvaluatedEntry, options: Mapping[str, typing.Any]
    ) -> ImageTool:
        """Construct a hidden result. Only the accepted graph can show it."""
        kwargs = {
            "_in_manager": True,
            "_defer_initial_update": False,
            "auto_compute": False,
            **options,
        }
        return erlab.interactive.imagetool.ImageTool(
            protected_data(update.data), **kwargs
        )

    def _reload(
        self,
        uid: str,
        reloaded_uids: set[str] | None,
        additional: Sequence[str],
        also_open: Sequence[str],
    ) -> bool:

        def choose_destination(
            updates: Mapping[str, xr.DataArray], targets: tuple[str, ...]
        ) -> typing.Literal["replace"] | dict[str, str] | None:
            match self.manager._lineage_controller._choose_reload_commit(updates):
                case "replace":
                    return "replace"
                case "new":
                    return {key: self.manager._next_node_uid() for key in targets}
                case _:
                    return None

        return (
            self.graph.reload(
                uid,
                choose_destination=choose_destination,
                reloaded_uids=reloaded_uids,
                additional=additional,
                also_open=also_open,
            )
            is not None
        )

    def update(
        self,
        uid: str,
        *,
        reload: bool = False,
        reloaded_uids: set[str] | None = None,
        additional: Sequence[str] = (),
        also_open: Sequence[str] = (),
        automatic: bool = False,
    ) -> bool:
        try:
            with self.prepare_inputs() as observations:
                for target in (uid, *additional):
                    if target not in self.graph:
                        self.observe(
                            self.manager._node_for_target(target), observations
                        )
                if reload:
                    problem = self.reload_problem(uid)
                    if problem is not None:
                        erlab.interactive.utils._show_reload_unavailable_dialog(
                            self.manager, problem
                        )
                        return False
                    if not self._reload(uid, reloaded_uids, additional, also_open):
                        return False
                else:
                    if self.graph.refresh(uid, automatic=automatic) is None:
                        return False
        except (CancelledError, _TrustedProvenanceReplayCancelled):
            return False
        except Exception as exc:
            if automatic:
                raise
            self._update_failed(exc)
            return False
        self.manager._schedule_selected_details_refresh(changed_uids={uid})
        return True
