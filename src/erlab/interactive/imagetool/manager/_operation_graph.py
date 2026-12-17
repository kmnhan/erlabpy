"""Connect managed operation submissions to data revisions and ImageTool windows."""

from __future__ import annotations

import functools
import pathlib
import typing
import weakref
from concurrent.futures import CancelledError
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace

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
    Pin,
    ProvenanceGraph,
    Recipe,
)
from erlab._provenance._checkpoint import protected_data
from erlab._provenance._duplicate import EntryBranch
from erlab._provenance._files import (
    _SUPPORTED_CALLABLE_LOADERS,
    _capture_loader_file,
    _deserialize_loader_kwargs,
    _legacy_dataarray_selection,
    _load_file_source_data,
    _load_provenance_from_file_details,
)
from erlab._provenance._graph import (
    BatchCalculationError,
    CheckpointStep,
    EvaluatedPreview,
    PreviewInput,
    recorded_group,
)
from erlab._provenance._model import FileDataSelection, FileLoadSource, FileReplayCall
from erlab._provenance._operations import (
    ChunkOperation,
    ComputeOperation,
    ExtensionRoutineOperation,
    RenameOperation,
    TransposeOperation,
)
from erlab.interactive.imagetool._provenance._trust import (
    provenance_operation_requires_code_trust,
)
from erlab.interactive.imagetool.manager._revision_history import (
    _InputLabel,
    _InputLabels,
)
from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevisionStore
from erlab.interactive.imagetool.manager._widgets import (
    _TrustedProvenanceReplayCancelled,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager

    import xarray as xr

    from erlab._provenance import DataRevision
    from erlab._provenance._document import GraphDocument, RecordedHistory
    from erlab._provenance._files import _LoadFunc
    from erlab._provenance._graph import DisplayFilter
    from erlab._provenance._model import (
        ScriptInput,
        ScriptInputDataRole,
        ToolProvenanceOperation,
        ToolProvenanceSpec,
    )
    from erlab._provenance._records import HistoryStep
    from erlab._provenance._settings import ExecutionSettings
    from erlab.interactive.imagetool import ImageTool
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._wrapper import _ManagedWindowNode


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


def _file_loader(call: FileReplayCall) -> _LoadFunc:
    """Only a built-in single-file loader can supply a verified native origin."""
    loader = _SUPPORTED_CALLABLE_LOADERS.get(call.target.replace(":", "."))
    if call.kind != "callable" or loader is None:
        raise ValueError(f"Cannot reload file with loader {call.target!r}")
    return loader, _deserialize_loader_kwargs(call.kwargs), call.selection


def _describe_file_load(
    path: pathlib.Path, call: FileReplayCall
) -> tuple[_LoadFunc, ToolProvenanceSpec]:
    loader = _file_loader(call)
    spec = _load_provenance_from_file_details(
        path, loader, cast_float64=call.cast_float64
    )
    if spec is None:
        raise ValueError(f"Cannot describe the recorded load from {path!s}")
    return loader, spec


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
    make_window: Callable[[xr.DataArray], ImageTool]
    output_id: str | None = None
    execution: ExecutionSettings | None = None
    input_names: Mapping[str, str] | None = None

    def create(self, update: EvaluatedEntry) -> ImageTool:
        return self.make_window(protected_data(update.data))


@dataclass(frozen=True)
class _Placement:
    parent: str | None
    make_window: Callable[[EvaluatedEntry], ImageTool] | None
    output_name: str
    batch_label: str | None = None
    output_id: str | None = None
    input_names: Mapping[str, str] | None = None


@contextmanager
def batch_target(label: str | None) -> Iterator[None]:
    """Identify the selected window even if its new result has no row yet."""
    try:
        yield
    except Exception as exc:
        if label is None:
            raise
        raise ValueError(f"Target: {label}\n{exc}") from exc


class _ManagedOperations:
    def __init__(
        self,
        manager: ImageToolManager,
        revisions: _ProvenanceRevisionStore | None = None,
    ) -> None:
        self.manager = manager
        self.revisions = (
            revisions if revisions is not None else _ProvenanceRevisionStore()
        )
        self._deferred_auto: Callable[[], None] | None = None
        self.graph = ProvenanceGraph(
            read_file=_read_file,
            install=self._install,
            release_display=self.revisions.release_display,
            schedule_auto=self._schedule_auto,
            plan_checkpoint=self._plan_checkpoint,
            checkpoint_sources=lambda uid: (
                self.manager._lineage_controller._checkpoint_sources(uid)
            ),
            source_became_stale=lambda uid: (
                self.manager._lineage_controller._propagate_source_state_from_uid(
                    uid, "stale"
                )
            ),
        )
        self.revisions.bind_graph(self.graph)
        self._tokens: dict[str, str] = {}
        self._placements: dict[str, _Placement] = {}
        self._installing: set[str] = set()
        self._pending_checkpoints: dict[
            str, Callable[[ExitStack, str], ToolProvenanceSpec | None]
        ] = {}

    def _schedule_auto(self, callback: Callable[[], None]) -> None:
        def run() -> None:
            if self.manager._operations is self:
                callback()
            else:
                self._deferred_auto = callback

        erlab.interactive.utils.single_shot(self.manager, 0, run)

    @contextmanager
    def replace_workspace(self, revisions: _ProvenanceRevisionStore) -> Iterator[None]:
        """Activate a separate graph and checkpoint store for the incoming document."""
        incoming = _ManagedOperations(self.manager, revisions)
        self.manager._operations = incoming
        try:
            yield
        except BaseException:
            self.manager._operations = self
            incoming.discard_workspace()
            if self._deferred_auto is not None:
                callback, self._deferred_auto = self._deferred_auto, None
                self._schedule_auto(callback)
            raise
        else:
            self.discard_workspace()

    def discard_workspace(self) -> None:
        # Releasing rows also releases their graph-owned checkpoint projections.
        self._deferred_auto = None
        for uid in self.graph.entry_ids:
            self.graph.remove_entry(uid)
        self._tokens.clear()
        self.revisions.discard_unreachable(())

    @contextmanager
    def importing_entries(
        self, document: GraphDocument, reserved_uids: Mapping[str, str]
    ) -> Iterator[None]:
        """Keep imported recipes from claiming the open graph's checkpoints."""
        # Until the import reassigns revision IDs, a second copy of a result
        # can name a virtual filter in the first copy. Its history is a graph
        # projection, so it must not capture that filter as a legacy input.
        pending = {
            uid
            for old, uid in reserved_uids.items()
            if old in document.entries and document.entries[old].recipe is not None
        }
        pending.difference_update(self._installing)
        self._installing.update(pending)
        try:
            yield
        finally:
            self._installing.difference_update(pending)

    def restore_document(
        self,
        document: GraphDocument,
        nodes: Mapping[str, _ManagedWindowNode],
        entry_ids: Mapping[str, str],
        revision_ids: Mapping[str, str],
    ) -> None:
        open_entries = {old: node.uid for old, node in nodes.items()}
        for call in document.file_calls():
            _file_loader(call)
        document.restore(
            self.graph,
            open_entries=open_entries,
            entry_ids=entry_ids,
            revision_ids=revision_ids,
            checkpoint_ids=frozenset(
                key
                for key in self.revisions.revision_ids
                if self.revisions.has_data(key)
            ),
            checkpoint=self.revisions._captured_data,
        )
        self.revisions.share_history(
            revision_ids.get(key, key) for key in document.revisions
        )
        for old in document.entries.keys() & nodes.keys():
            self._bind_graph_entry(nodes[old])

    def _bind_graph_entry(self, node: _ManagedWindowNode) -> None:
        uid = node.uid
        if node.is_imagetool:
            node.bind_graph_source(self.graph.source_revision(uid))
            node.bind_displayed_revision(self.graph.current_revision(uid))
        self._tokens[uid] = node.snapshot_token

    def observe_file(self, node: _ManagedWindowNode) -> None:
        """Record a verified file when it enters the Manager."""
        if self.manager._workspace_state.loading_depth:
            return  # The incoming workspace supplies its own records.
        if node.imagetool is not None:
            origin = node.slicer_area._file_input
            if origin is not None and origin.call is not None:
                self.observe(node)

    def promote(self, node: _ManagedWindowNode) -> None:
        self.graph.promote(node.uid)
        self._bind_graph_entry(node)
        self.graph.set_checkpoint_stale(node.uid, stale=node.source_state != "fresh")

    def duplicate_branch(self, entry_ids: Mapping[str, str]) -> None:
        """Keep the exact calculation while rebinding inputs inside the copy."""
        branch = EntryBranch(self.graph, entry_ids)
        revision_ids = self.manager._lineage_controller._rebase_node_dependency_refs(
            entry_ids.values(), entry_ids, fork_revisions=branch.rebound_revisions
        )
        branch.attach(revision_ids)
        self.revisions.share_history(revision_ids.values())
        for entry in branch.entries:
            self._bind_graph_entry(
                self.manager._node_for_target(entry_ids[entry.entry_id])
            )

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
        return FileLoad(self.graph.file_source(source.path), call)

    def observe_preview(self, node: _ManagedWindowNode) -> bool:
        """Capture an accepted tool result on first use or after a calculation."""
        if self._tokens.get(node.uid) == node.snapshot_token:
            return True
        tool = node.tool_window
        if tool is None:
            return False
        preview = tool._graph_preview()
        if preview is None:
            if node.uid in self.graph and (
                self.graph.has_recorded_derivation(node.uid)
                or self.graph.entry(node.uid).preview_unavailable
                or tool._result_definitions()
            ):
                # Undo may leave an editor with only its raw input. Its output
                # windows must wait for a new result, never follow that input.
                self.graph.clear_tool_preview(node.uid)
                self._tokens[node.uid] = node.snapshot_token
                return True
            return False
        spec = preview.spec
        outputs = {}
        inputs: dict[str, PreviewInput] = {}
        with ExitStack() as rollback:
            if spec is not None:
                *steps, operation = spec.operations
                by_name = {item.name: item for item in spec.script_inputs}
                for slot in ("data", *operation.input_slots()):
                    name = (
                        tool.primary_input
                        if slot == "data"
                        else spec.steps[-1].input_bindings[slot]
                    )
                    item = by_name.get(name) if name is not None else None
                    source_id = None if item is None else item.revision_id
                    selections = ()
                    if (
                        source_id is not None
                        and item is not None
                        and (
                            self.graph.has_revision(source_id)
                            or self.revisions.has_data(source_id)
                        )
                    ):
                        selection = item.parsed_source_spec()
                        if selection is not None:
                            selections = selection.operations
                    elif slot == "data":
                        # An older tool may only have its already selected input.
                        raw = tool._graph_input_data()
                        source_id = self.revisions.add(
                            tool.tool_data if raw is None else raw,
                            source_owner_uid=node.uid,
                            graph_owned=True,
                        )
                        rollback.callback(self.revisions.discard_unpublished, source_id)
                    else:
                        # Never substitute a current live input for a missing
                        # historical one. Only the accepted table is available.
                        spec = None
                        inputs.clear()
                        break
                    inputs[slot] = PreviewInput(
                        source_id,
                        None
                        if self.graph.has_revision(source_id)
                        else self.revisions._captured_data(source_id),
                        (*selections, *steps) if slot == "data" else selections,
                    )
            key = self.revisions.add(
                preview.data, spec, source_owner_uid=node.uid, graph_owned=True
            )
            rollback.callback(self.revisions.discard_unpublished, key)
            data = self.revisions._captured_data(key)
            for name, output in preview.outputs.items():
                # A missing historical input disables replay for the whole run.
                other = output.spec if spec is not None else None
                output_key = self.revisions.add(
                    output.data, other, source_owner_uid=node.uid, graph_owned=True
                )
                rollback.callback(self.revisions.discard_unpublished, output_key)
                outputs[name] = (
                    output_key,
                    self.revisions._captured_data(output_key),
                    None if other is None else other.operations[-1],
                )
            self.graph.adopt_tool_preview(
                node.uid,
                inputs=inputs,
                operation=None if spec is None else operation,
                execution=preview.settings,
                preview=(key, data),
                retain=preview.retain,
                outputs=outputs,
                stale=tool.source_state != "fresh",
            )
            rollback.pop_all()
        for source in inputs.values():
            if source.data is not None and self.revisions.is_graph_owned(
                source.revision_id
            ):
                self._retain_host_revision(source.revision_id, node.uid)
        self._retain_host_revision(key, node.uid)
        for output_key, _, _ in outputs.values():
            self._retain_host_revision(output_key, node.uid)
        self._tokens[node.uid] = node.snapshot_token
        return True

    def preview_snapshot(
        self, node: _ManagedWindowNode
    ) -> tuple[xr.DataArray, ToolProvenanceSpec | None]:
        """Detach the accepted preview and its inputs for use outside the graph."""
        if not self.observe_preview(node):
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

    def portable_history(self, node: _ManagedWindowNode) -> RecordedHistory | None:
        """Detach the source. The window saves its display filter separately."""
        if self.current_history(node) is None:
            return None
        key = self.graph.source_revision(node.uid)
        revision = self.graph.revision(key)
        if revision.producer is None or (
            isinstance(revision.producer, FileLoad) and revision.backing is None
        ):
            return None
        return self.revisions.recorded_history({key: self.revisions.output_name(key)})

    def observe(
        self, node: _ManagedWindowNode, *, displayed_data: xr.DataArray | None = None
    ) -> None:
        """Bind a legacy displayed value once to its captured revision."""
        uid = node.uid
        if uid in self._installing or self._tokens.get(uid) == node.snapshot_token:
            return
        if not node.is_imagetool and self.observe_preview(node):
            return
        revision = node.revision_id_for_role(
            "displayed", graph_owned=True, displayed_data=displayed_data
        )
        store = self.revisions
        shown = store._captured_data(revision)
        area = node.slicer_area if node.imagetool is not None else None
        operation = node.recorded_display_filter
        display = None
        source_key, source_data = revision, shown
        if operation is not None:
            source_key = node.revision_id_for_role("source", graph_owned=True)
            source_data = store._captured_data(source_key)
            display = (revision, operation, shown)
        if (
            area is not None
            and (origin := area._file_input) is not None
            and origin.call is not None
        ):
            source = area._data
            steps: list[ToolProvenanceOperation] = []
            if source.name != origin.name:
                steps.append(
                    RenameOperation(name=typing.cast("str | None", source.name))
                )
            dims = area._public_source_dims_for_current_layout()
            if dims != origin.dims:
                steps.append(TransposeOperation(dims=dims))
            raw = (
                source.rename(origin.name).transpose(*origin.dims)
                if steps
                else source_data
            )
            self.graph.adopt_file_view(
                uid,
                FileLoad(self.graph.file_source(origin.backing.path), origin.call),
                origin.backing,
                raw=raw,
                steps=steps,
                source=(source_key, source_data),
                display=display,
            )
        else:
            self.graph.adopt_checkpoint(
                uid,
                source_key,
                source_data,
                file_load=self._legacy_file_load(node),
                display=display,
            )
            self.sync_checkpoint_state(node)
        if display is not None:
            self._retain_host_revision(source_key, uid)
        if area is not None:
            node.bind_graph_source(source_key)
        self._retain_host_revision(revision, uid)
        self._tokens[uid] = node.snapshot_token

    def sync_checkpoint_state(self, node: _ManagedWindowNode) -> None:
        """Block a graph update until an older named input is current."""
        uid = node.uid
        if uid not in self.graph or self.graph.has_recipe(uid):
            return
        stale = node.source_state != "fresh"
        if node.is_imagetool and not node.has_source_binding:
            stale |= self.manager.dependency_status_for_uid(uid) == "changed"
        self.graph.set_checkpoint_stale(uid, stale=stale)

    @staticmethod
    def _can_stage_preview(tool: erlab.interactive.utils.ToolWindow) -> bool:
        return (
            type(tool)._stage_graph_preview
            is not erlab.interactive.utils.ToolWindow._stage_graph_preview
            and len(tool.script_inputs) == 1
            and not tool._source_refresh_deferred
        )

    def _plan_checkpoint(
        self, uid: str, reload: bool, resources: ExitStack | None
    ) -> CheckpointStep | None:
        """Include legacy ImageTool calculations in the requesting graph update."""
        node = self.manager._tool_graph.nodes.get(uid)
        if node is None:
            raise ValueError("An input window closed. Try the update again.")
        from erlab.interactive.imagetool.manager._wrapper import _ImageToolWrapper

        spec = node.provenance_spec
        tool = node.tool_window
        if not node.is_imagetool:
            if tool is None or not self._can_stage_preview(tool):
                if resources is not None and node.source_state != "fresh":
                    raise ValueError(
                        "Update the analysis tool before refreshing this result."
                    )
                return None
            item = tool.script_inputs[0]
            if (
                not item.follow_source
                or item.node_uid not in self.manager._tool_graph.nodes
            ):
                return None
            bindings = (Follow(item.node_uid, item.data_role),)
        elif node.output_id is not None:
            return None
        elif node.has_source_binding:
            bindings = (Follow(self.manager._parent_node(node).uid),)
        elif spec is not None and spec.kind == "script" and spec.replay_inputs:
            bindings = tuple(
                dict.fromkeys(
                    Follow(ref.node_uid, ref.data_role)
                    for ref in self.manager._dependency_tracker.refs_for_uid(uid)
                    if ref.node_uid in self.manager._tool_graph.nodes
                )
            )
            if (
                isinstance(node, _ImageToolWrapper)
                and node.watched
                and not bindings
                and spec.file_load_source is None
            ):
                # Only the notebook supplies a new scan.
                return None
        elif reload and spec is not None and spec.file_load_source is not None:
            bindings = ()
        else:
            return None

        # Older workspaces can name an input that no graph result has used yet.
        for binding in bindings:
            if binding.entry_id not in self.graph:
                if resources is None:
                    # Leave this boundary visible to the file preflight.
                    return None
                self._observe_source(
                    self.manager._node_for_target(binding.entry_id), resources
                )

        parent, revision = node.parent_uid, node.provenance_revision
        validate_sources: Callable[[], None] | None = None

        def check_current() -> None:
            if (
                self.manager._tool_graph.nodes.get(uid) is not node
                or node.parent_uid != parent
                or node.provenance_revision != revision
            ):
                raise ValueError(
                    "An input changed during evaluation. Try the update again."
                )
            if validate_sources is not None:
                validate_sources()

        def evaluate(
            key: str, inputs: Mapping[Follow, tuple[str, xr.DataArray]]
        ) -> xr.DataArray | EvaluatedPreview:
            nonlocal validate_sources
            if resources is None:
                raise RuntimeError("A preview plan cannot install a checkpoint")
            check_current()
            lineage = self.manager._lineage_controller
            capture = resources.enter_context(
                self.manager._extensions.execution.capture_replay_sources()
            )
            validate_sources = capture.require_current_for_publication
            try:
                if tool is not None:
                    preview, install_preview = self._stage_preview(node, tool, inputs)

                    def install_tool(
                        undo: ExitStack, _owner: str
                    ) -> ToolProvenanceSpec | None:
                        install_preview(undo)
                        capture.publish()
                        return tool.current_provenance_spec()

                    self._pending_checkpoints[key] = install_tool
                    resources.callback(self._pending_checkpoints.pop, key)
                    return preview
                result = lineage._evaluate_checkpoint(node, inputs)
            except _TrustedProvenanceReplayCancelled as exc:
                raise CancelledError(
                    "The recorded operation was not approved."
                ) from exc

            def install(undo: ExitStack, owner: str) -> ToolProvenanceSpec | None:
                if result.revisions is not None:
                    result.commit_revisions(self.revisions)
                    for revision in result.revisions.revision_ids:
                        undo.callback(self.revisions.discard_unpublished, revision)
                capture.publish()
                if owner != uid:
                    # An independently opened script must not follow the old
                    # windows or assume that their pending revisions were installed.
                    return self._fork_script(
                        result.provenance_spec, inputs, owner, undo
                    )
                return lineage._checkpoint_provenance(node, result.provenance_spec)

            self._pending_checkpoints[key] = install
            resources.callback(self._pending_checkpoints.pop, key)
            return result.data

        return CheckpointStep(bindings, evaluate, check_current)

    def _fork_script(
        self,
        spec: ToolProvenanceSpec,
        inputs: Mapping[Follow, tuple[str, xr.DataArray]],
        owner: str,
        undo: ExitStack,
    ) -> ToolProvenanceSpec:
        pinned = []
        for item in spec.replay_inputs:
            if item.follow_source and item.node_uid is not None:
                value = inputs.get(Follow(item.node_uid, item.data_role))
                if value is not None:
                    key, data = value
                    if key not in self.revisions:
                        self.revisions.adopt_result(key, data, None, owner)
                        undo.callback(self.revisions.discard_unpublished, key)
                    item = item.model_copy(
                        update={
                            "node_uid": None,
                            "node_snapshot_token": None,
                            "follow_source": False,
                            "revision_id": key,
                            "provenance_from_revision": self.revisions.has_provenance(
                                key
                            ),
                        }
                    )
            pinned.append(item)
        return spec.with_replay_inputs(pinned)

    def _stage_preview(
        self,
        node: _ManagedWindowNode,
        tool: erlab.interactive.utils.ToolWindow,
        inputs: Mapping[Follow, tuple[str, xr.DataArray]],
    ) -> tuple[EvaluatedPreview, Callable[[ExitStack], None]]:
        """Prepare a synchronous editor result without changing its accepted input."""
        lineage = self.manager._lineage_controller
        (item,) = tool.script_inputs
        resolved = lineage._checkpoint_resolver(node, inputs)(item)
        if resolved is None or resolved.script_input.revision_id is None:
            raise ValueError("The input of the preview is no longer available.")
        item = resolved.script_input
        selection = item.parsed_source_spec()
        data = resolved.data
        if selection is not None:
            data = lineage._apply_provenance(
                selection, data, reason="refresh this tool from its parent"
            )
        preview = tool._stage_graph_preview({item.name: data})
        if preview is None:
            raise ValueError("Update the analysis tool before refreshing this result.")
        *steps, operation = preview.operations
        source = PreviewInput(
            resolved.script_input.revision_id,
            None,
            (*(selection.operations if selection is not None else ()), *steps),
        )

        def install(undo: ExitStack) -> None:
            previous = tool._input_state()
            state = tool.source_state
            snapshot = node.snapshot_token
            raw = node.snapshot_token_for_role("source")
            bindings = node.snapshot_revision_bindings()

            def restore() -> None:
                tool._restore_input_state(previous)
                node._set_source_state(state)
                node._snapshot_token = snapshot
                node._source_snapshot_token = raw
                node.restore_revision_bindings(bindings)

            undo.callback(restore)
            with node._suspend_descendant_propagation():
                tool.set_script_inputs(
                    [lineage._installed_input(item)],
                    primary_input=tool.primary_input,
                    auto_update=tool.source_auto_update,
                )
                preview.install(undo)
                node._set_source_state("fresh")

        return EvaluatedPreview(
            preview.data, source, operation, preview.settings
        ), install

    def _retain_host_revision(self, revision: str, uid: str) -> None:
        """Keep the host projection until the graph and its current row release it."""
        self.revisions.share_history((revision,))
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
        uid: str,
        revision: str,
    ) -> None:
        manager = manager_ref()
        node = (
            None
            if manager is None or manager._provenance_revisions is not store
            else manager._tool_graph.nodes.get(uid)
        )
        if node is not None and revision in node.active_revision_ids():
            return
        store.release_graph_result(revision)

    def displayed_recipe_revision(self, node: _ManagedWindowNode) -> str | None:
        """Return the saved recipe's revision while the window still displays it."""
        uid = node.uid
        if (
            self._tokens.get(uid) != node.snapshot_token
            or uid in self._installing
            or not self.graph.has_recipe(uid)
        ):
            return None
        key = self.graph.current_revision(uid)
        return key if self.revisions.has_provenance(key) else None

    def current_history(self, node: _ManagedWindowNode) -> str | None:
        """Return the displayed revision while the window still matches the graph."""
        uid = node.uid
        if (
            self.graph.has_recorded_derivation(uid)
            and self._tokens.get(uid) == node.snapshot_token
            and uid not in self._installing
        ):
            return self.graph.current_revision(uid)
        return None

    def history_spec(
        self, node: _ManagedWindowNode, *, passive: bool = True
    ) -> ToolProvenanceSpec | None:
        """Read history without opening a hidden window or changing saved metadata."""
        key = self.current_history(node)
        if (
            key is not None
            and node.is_imagetool
            and not self.revisions.has_provenance(key)
            and self.revisions.fixed_selections(key, window=node.provenance_spec)
        ):
            return node.provenance_spec
        if (
            key is not None
            and (spec := self.revisions.application_history(key)) is not None
        ):
            return spec
        if passive:
            return node.passive_displayed_provenance_spec
        return node.displayed_provenance_spec

    def input_history(
        self, item: ScriptInput, *, history: Mapping[str, HistoryStep]
    ) -> ToolProvenanceSpec | None:
        """Resolve a recorded input, including an owned file with no projection."""
        key = item.revision_id
        if (
            key is not None
            and (step := history.get(key)) is not None
            and step.operation_type is None
            and self.graph.has_revision(key)
        ):
            producer = self.graph.revision(key).producer
            if isinstance(producer, FileLoad):
                _, spec = _describe_file_load(
                    pathlib.Path(producer.source.path), producer.call
                )
                return item.resolved_provenance_spec(lambda _: spec.to_replay_spec())
        return self.revisions.input_history(item)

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

    @contextmanager
    def authored_edit(
        self,
        node: _ManagedWindowNode,
        operation: ToolProvenanceOperation | None,
        *,
        input_role: ScriptInputDataRole,
    ) -> Iterator[None]:
        """Publish a recorded edit once the existing Manager command has succeeded."""
        # A legacy child records renames and transposes on its live parent
        # selection. A recipe built on its checkpoint would pin that selection.
        if (
            operation is None
            or node.source_spec is not None
            or (node.uid not in self.graph and node.slicer_area._file_input is None)
        ):
            yield
            return
        self.observe(node)
        self._installing.add(node.uid)
        try:
            yield
            key = node.revision_id_for_role("source", graph_owned=True)
            store = self.revisions
            display = None
            accepted = node.slicer_area._recorded_filter
            if accepted is not None:
                shown = node.revision_id_for_role("displayed", graph_owned=True)
                display = (shown, accepted, store._captured_data(shown))
            self.graph.adopt_application(
                node.uid,
                key,
                store._captured_data(key),
                operation,
                input_role=input_role,
                display=display,
            )
            if display is not None:
                self._retain_host_revision(display[0], node.uid)
            node.bind_displayed_revision(self.graph.current_revision(node.uid))
            self._retain_host_revision(key, node.uid)
            self._tokens[node.uid] = node.snapshot_token
        finally:
            self._installing.remove(node.uid)

    def _observe_source(self, node: _ManagedWindowNode, rollback: ExitStack) -> None:
        if node.uid not in self.graph:
            token = node.snapshot_token
            previous = node.snapshot_revision_bindings()

            def restore() -> None:
                if node.snapshot_token == token and not self.graph.has_followers(
                    node.uid
                ):
                    node.restore_revision_bindings(previous)
                    self.removed(node.uid)

            rollback.callback(restore)
        self.observe(node)

    def _uses_legacy_refresh(self, node: _ManagedWindowNode) -> bool:
        if self.graph.has_recipe(node.uid):
            return False
        if node.has_source_binding:
            return True
        # A watched variable generates a script for export only. A stored
        # script or a loader outside the graph still owns its inputs.
        spec = node._provenance_spec
        if spec is None:
            return False
        return spec.kind == "script" or (
            spec.kind == "file" and self._legacy_file_load(node) is None
        )

    def change_calculation_layout(
        self, node: _ManagedWindowNode, operation: ChunkOperation | ComputeOperation
    ) -> None:
        """Change the source layout before reapplying the accepted display filter."""
        # A checkpoint cannot replace the live binding of a legacy child or
        # the inputs and authorization of a script that still owns Refresh.
        if self._uses_legacy_refresh(node):
            area = node.slicer_area
            spec = node.provenance_spec
            extended = None if spec is None else spec.append_operations(operation)
            data = operation.apply(area._data)
            with ExitStack() as rollback:
                rollback.callback(node._undo_data_installation())
                area._install_calculation_layout(data)
                if node.source_spec is not None:
                    node.set_source_binding(
                        node.source_spec.append_operations(operation),
                        provenance_spec=extended,
                        auto_update=node.source_auto_update,
                        state=node.source_state,
                    )
                elif extended is not None:
                    node.set_displayed_provenance(extended)
                rollback.pop_all()
            return
        with ExitStack() as rollback:
            self._observe_source(node, rollback)
            self.graph.append_operations(node.uid, (operation,), input_role="source")
            rollback.pop_all()

    def layout_origin(self, key: str) -> str:
        """Trace a source back through changes that keep all values and axes."""
        while self.graph.has_revision(key):
            previous = _layout_input(self.graph.revision(key))
            if previous is None:
                break
            key = previous
        return key

    @contextmanager
    def display_filters(
        self,
    ) -> Iterator[
        Callable[[_ManagedWindowNode, DisplayFilter | None, xr.DataArray | None], None]
    ]:
        """Publish one or more rendered filters before notifying any followers."""
        targets: dict[str, _ManagedWindowNode] = {}
        changes: dict[str, tuple[DisplayFilter, str, xr.DataArray] | None] = {}

        def install(
            node: _ManagedWindowNode,
            view: DisplayFilter | None,
            data: xr.DataArray | None,
        ) -> None:
            area = node.slicer_area
            if view is None and not area.has_active_filter:
                return
            if node.uid in targets:
                raise ValueError("Select each filter window only once.")
            source = area._data
            self._observe_source(node, rollback)
            if data is not None and source is not area._data:
                # Only the preview was rebound to the newly captured source.
                data = (
                    area._applied_filter_data if area._applied_filter == view else None
                )
            # Hold the previous projection until this row has the new binding.
            renders.enter_context(
                self.graph.retain(self.graph.current_revision(node.uid))
            )
            renders.enter_context(area._stage_display_filter(view, data))
            targets[node.uid] = node
            if view is None:
                changes[node.uid] = None
                return
            filtered = area._applied_filter_data
            if filtered is None:
                raise RuntimeError("The filter did not produce a display")
            values = node._finalize_script_input_data(
                area._restore_public_source_layout(filtered)
            )
            key = self.revisions.add(
                values,
                area._filter_provenance_spec(node.provenance_spec, view),
                graph_owned=True,
                source_owner_uid=node.uid,
            )
            rollback.callback(self.revisions.discard_unpublished, key)
            changes[node.uid] = (view, key, self.revisions._captured_data(key))

        with ExitStack() as renders, ExitStack() as rollback:
            yield install
            keys = self.graph.set_display_operations(changes)
            rollback.pop_all()
            for uid, node in targets.items():
                node._stage_displayed_snapshot_token()
                node.bind_displayed_revision(keys[uid])
                node._schedule_snapshot_token_refresh(defer_refresh=True)
                if changes[uid] is not None:
                    self._retain_host_revision(keys[uid], uid)
                self._tokens[uid] = node.snapshot_token

        # All selected windows have their filter before a parent signal can
        # refresh a legacy child. Each signal must leave the new binding intact.
        for node in targets.values():
            with node._suspend_snapshot_updates():
                node.slicer_area._notify_filter_change(accepted=True, edited=True)

    def changed(
        self, node: _ManagedWindowNode, *, displayed_data: xr.DataArray | None = None
    ) -> None:
        uid = node.uid
        if uid in self._installing:
            return
        if uid not in self.graph:
            node.release_inactive_graph_bindings()
            self.observe_file(node)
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
                store = self.revisions
                if operation is None:
                    key = self.graph.set_display_operation(uid, None)
                else:
                    key = node.revision_id_for_role(
                        "displayed", graph_owned=True, displayed_data=displayed_data
                    )
                    self.graph.set_display_operation(
                        uid, operation, revision_id=key, data=store._captured_data(key)
                    )
                    self._retain_host_revision(key, uid)
                node.bind_displayed_revision(key)
                self._tokens[uid] = node.snapshot_token
                return
        tool = node.tool_window
        if tool is not None and tool._output_settings_changing:
            self._tokens[uid] = node.snapshot_token
        else:
            self.observe(node, displayed_data=displayed_data)
        if tool is None or self.graph.entry(uid).preview_unavailable:
            return
        for child_uid in node._childtool_indices:
            child = self.manager._node_for_target(child_uid)
            if (
                child.output_id is not None
                and child_uid in self.graph
                and self.graph.followed_entries(child_uid) == {uid}
                and (steps := tool._graph_output_operations(child.output_id))
                is not None
            ):
                with self._tool_output_inputs(
                    node, child.output_id, child_uid
                ) as inputs:
                    self.graph.update_tool_output(child_uid, steps, inputs)

    def _release_unused_inputs(self, uids: set[str]) -> None:
        for uid in uids:
            if (
                uid in self.graph
                and not self.graph.has_followers(uid)
                and not self.graph.has_recipe(uid)
                and not self.graph.has_recorded_derivation(uid)
            ):
                self.graph.remove_entry(uid)
                self._tokens.pop(uid, None)

    def removed(self, uid: str) -> None:
        self._tokens.pop(uid, None)
        if uid in self.graph:
            sources = self.graph.followed_entries(uid)
            self.graph.remove_entry(uid)
            self._release_unused_inputs(sources)

    @contextmanager
    def _tool_output_inputs(
        self,
        node: _ManagedWindowNode,
        output_id: str,
        existing: str | None,
    ) -> Iterator[dict[str, Follow | Pin]]:
        """Follow the accepted result and bind targets from that same editor state."""
        tool = node.tool_window
        if tool is None:
            raise ValueError("Open the editor before using its outputs.")
        entry = self.graph.entry(node.uid)
        name = output_id if output_id in dict(entry.outputs) else None
        inputs: dict[str, Follow | Pin] = {"data": Follow(node.uid, output_id=name)}
        with ExitStack() as stack:
            for slot, target in tool._graph_output_inputs(output_id).items():
                # An output edit (e.g. Shift coords) keeps the input used by
                # the accepted calculation, even after a live source changes.
                if existing is not None and self.graph.has_recipe(existing):
                    previous = self.graph.entry(existing).recipe
                    if isinstance(previous, Recipe):
                        binding = dict(previous.inputs).get(slot)
                        if tool._output_settings_changing and isinstance(binding, Pin):
                            inputs[slot] = binding
                            continue
                primary = target == (tool.primary_input or "data")
                fit = self.graph.revision(entry.revision_id).producer
                if primary and isinstance(fit, Application):
                    inputs[slot] = Pin(dict(fit.inputs)["data"])
                    continue
                item = next((i for i in tool.script_inputs if i.name == target), None)
                key = None if item is None else item.revision_id
                selection = None if item is None else item.parsed_source_spec()
                if key is None:
                    # A standalone tool attached to the Manager may have an
                    # extra target without a live source. Keep its exact array.
                    data = (
                        tool.tool_data
                        if primary
                        else tool._persistence_data_items()[target]
                    )
                    key = self.revisions.add(
                        data, source_owner_uid=node.uid, graph_owned=True
                    )
                    selection = None
                known = self.graph.has_revision(key)
                operand = PreviewInput(
                    key,
                    None if known else self.revisions._captured_data(key),
                    () if selection is None else selection.operations,
                )
                inputs[slot] = stack.enter_context(self.graph.pin_tool_input(operand))
                if not known and self.revisions.is_graph_owned(key):
                    self._retain_host_revision(key, node.uid)
            yield inputs

    def submit_tool_output(
        self,
        parent: str,
        output_id: str,
        existing: str | None,
    ) -> str:
        """Follow the tool's accepted preview, including when the input is stale."""

        def make_window(data: xr.DataArray) -> ImageTool:
            tool = erlab.interactive.itool(data, manager=False, execute=False)
            if not isinstance(tool, erlab.interactive.imagetool.ImageTool):
                raise TypeError("Could not create the ImageTool output.")
            return tool

        node = self.manager._node_for_target(parent)
        tool = node.tool_window
        if tool is None or not self.observe_preview(node):
            raise ValueError(
                "Run the calculation in the tool before opening its result."
            )
        self.graph.set_checkpoint_stale(parent, stale=tool.source_state != "fresh")
        with self._tool_output_inputs(node, output_id, existing) as inputs:
            primary = typing.cast("Follow", inputs["data"])
            steps = tool._graph_output_operations(output_id)
            if (
                existing is not None
                and self.graph.has_recipe(existing)
                and self.graph.followed_entries(existing) == {parent}
                and not self.graph.is_stale(parent)
            ):
                if steps is not None:
                    self.graph.update_tool_output(existing, steps, inputs)
                self.graph.refresh(existing)
                return existing
            (uid,) = self.submit_many(
                [
                    OperationTarget(
                        steps or (tool._graph_output_step(output_id),),
                        inputs,
                        existing or parent,
                        make_window,
                        output_id,
                    )
                ],
                placement="nest" if existing is None else "replace",
                output_name=tool._graph_output_name(output_id)
                or self.output_name(parent, output_id=primary.output_id),
            )
            return uid

    def publish_calculation(
        self,
        calculation: CapturedCalculation,
        data: xr.DataArray,
        *,
        destination: str | None = None,
        make_window: Callable[[xr.DataArray], ImageTool] | None = None,
        output_name: str = "derived",
        input_names: Mapping[str, str] | None = None,
    ) -> None:
        """Install an already calculated result through the usual graph transaction."""
        uid = destination if destination is not None else self.manager._next_node_uid()
        # A window can lose its last published follower while a console variable
        # still holds its earlier revision. Restore observation before binding it.
        sources = calculation.entry_ids
        if destination is not None:
            sources |= {destination}
        with ExitStack() as rollback:
            for source in sources:
                node = self.manager._tool_graph.nodes.get(source)
                if node is not None and source not in self.graph:
                    self._observe_source(node, rollback)
            self._placements[uid] = _Placement(
                None,
                (lambda update: make_window(protected_data(update.data)))
                if make_window is not None
                else None,
                output_name,
                input_names=input_names,
            )
            try:
                self.graph.publish_calculation(
                    uid, calculation, data, replace_existing=destination is not None
                )
                rollback.pop_all()
            finally:
                self._placements.pop(uid, None)

    def paste_operations(
        self,
        uid: str,
        operations: tuple[ToolProvenanceOperation, ...],
        *,
        output_name: str | None,
        executions: tuple[ExecutionSettings, ...] | None,
    ) -> None:
        """Use a copied workflow's name and keep the window name for plain steps."""
        if output_name is not None:
            node = self.manager._node_for_target(uid)
            self._placements[uid] = _Placement(
                None, None, output_name, output_id=node.output_id
            )
        try:
            with ExitStack() as rollback:
                self._observe_source(self.manager._node_for_target(uid), rollback)
                self.graph.append_operations(
                    uid, operations, input_role="displayed", executions=executions
                )
                rollback.pop_all()
        finally:
            if output_name is not None:
                self._placements.pop(uid, None)

    def _replace_parent_bound_child(
        self,
        node: _ManagedWindowNode,
        operation: ToolProvenanceOperation,
        inputs: Mapping[str, Follow],
        output_name: str,
        execution: ExecutionSettings | None,
        input_names: Mapping[str, str] | None,
    ) -> None:
        """Retain an older child's explicit parent selection as earlier steps."""
        area = self.manager.get_imagetool(node.uid).slicer_area
        spec = node.source_spec
        if (
            node.parent_uid is None
            or spec is None
            or any(
                isinstance(step, ExtensionRoutineOperation)
                or provenance_operation_requires_code_trust(step)
                for step in spec.operations
            )
        ):
            raise ValueError(
                "This source cannot be replaced while keeping its live inputs. "
                "Open the result in a new window."
            )
        if node.source_state != "fresh":
            # The old binding does not identify the previous parent revision.
            raise ValueError("Refresh this ImageTool before replacing its data.")

        auto = node.source_auto_update
        sources = {node.parent_uid, *(binding.entry_id for binding in inputs.values())}
        with ExitStack() as rollback:
            tokens = {}
            for uid in sources:
                source = self.manager._node_for_target(uid)
                self._observe_source(source, rollback)
                tokens[uid] = source.snapshot_token
            # A legacy child's parent data is the parent's displayed array.
            selected: CapturedInput | CapturedCalculation = self.graph.capture(
                node.parent_uid
            )
            for step in spec.operations:
                selected = CapturedCalculation(step, (selected,))
            displayed = selected
            view = area._recorded_filter
            if view is not None:
                for step in area._display_filter_steps():
                    displayed = CapturedCalculation(step, (displayed,), view.execution)

            operands = []
            keys = []
            for slot in ("data", *operation.input_slots()):
                binding = inputs[slot]
                captured = self.graph.capture(binding.entry_id, binding.role)
                keys.append((slot, captured.revision_id))
                if binding.entry_id == node.uid:
                    operands.append(
                        displayed if binding.role == "displayed" else selected
                    )
                else:
                    operands.append(captured)
            calculation = CapturedCalculation(
                operation,
                tuple(operands),
                execution,
                source_slots=tuple(
                    slot for slot, b in inputs.items() if b.role == "source"
                ),
            )
            result = Application(operation, tuple(keys), calculation.execution).apply(
                {key: self.revisions._captured_data(key) for _, key in keys}
            )
            if any(
                self.manager._node_for_target(uid).snapshot_token != token
                for uid, token in tokens.items()
            ):
                raise ValueError("An input changed. Try the transform again.")
            self.publish_calculation(
                calculation,
                result,
                destination=node.uid,
                output_name=output_name,
                input_names=input_names,
            )
            rollback.pop_all()
        self.graph.set_auto(node.uid, enabled=auto)

    def submit(
        self,
        operation: ToolProvenanceOperation,
        inputs: Mapping[str, Follow],
        *,
        then: Sequence[ToolProvenanceOperation] = (),
        placement: typing.Literal["nest", "detach", "replace"],
        destination: str | None = None,
        make_window: Callable[[xr.DataArray], ImageTool],
        output_name: str,
        execution: ExecutionSettings | None = None,
        input_names: Mapping[str, str] | None = None,
    ) -> str:
        """Resolve the explicitly selected entries and publish one calculation."""
        if (
            placement == "replace"
            and destination is not None
            and not self.graph.has_recipe(destination)
            and (node := self.manager._node_for_target(destination)).has_source_binding
            and any(binding.entry_id == destination for binding in inputs.values())
        ):
            if then:
                raise ValueError("Open this result in a new window.")
            self._replace_parent_bound_child(
                node, operation, inputs, output_name, execution, input_names
            )
            uid = destination
        else:
            (uid,) = self.submit_many(
                [
                    OperationTarget(
                        (operation, *then),
                        inputs,
                        destination,
                        make_window,
                        execution=execution,
                        input_names=input_names,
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
        output_name: str,
        install_peers: AbstractContextManager[None] | None = None,
    ) -> tuple[str, ...]:
        """Prepare all inputs and window placements for a single publication."""
        following = {}
        sources: set[str] = set()
        recipes = {}
        parents = {}
        placements = {}
        batch = len(targets) > 1 or install_peers is not None
        for target in targets:
            sources.update(
                binding.entry_id
                for binding in target.inputs.values()
                if isinstance(binding, Follow)
            )
            destination = target.destination
            if placement == "detach":
                if destination is not None:
                    raise ValueError("A top-level result has no destination window.")
            elif destination is None:
                raise ValueError("A child or replacement needs a destination window.")
            else:
                sources.add(destination)
            uid = (
                typing.cast("str", destination)
                if placement == "replace"
                else self.manager._next_node_uid()
            )
            if uid in recipes:
                raise ValueError("Select each replacement window only once.")
            if placement == "nest" and destination is not None:
                parents[uid] = destination
            operation, *steps = target.operations
            recipes[uid] = Recipe.bind(
                operation, execution=target.execution, **target.inputs
            )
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
                parents.get(uid),
                target.create,
                output_name,
                label,
                target.output_id,
                target.input_names,
            )

        observed = []
        try:
            for source in sources:
                node = self.manager._node_for_target(source)
                if batch and source not in self.graph:
                    observed.append(
                        (node, node.snapshot_token, node.snapshot_revision_bindings())
                    )
                self.observe(node)
            self._placements.update(placements)
            self.graph.submit(
                recipes,
                then=following,
                replace_existing=placement == "replace",
                parents=parents,
                install_peers=install_peers,
            )
            observed.clear()
        except BatchCalculationError as exc:
            label = placements[exc.entry_id].batch_label
            raise ValueError(f"Target: {label}\n{exc}") from exc
        finally:
            # Release inputs first captured by a failed batch. Preserve any
            # newer data or follower published while the calculation ran.
            for node, token, previous in observed:
                if node.snapshot_token == token and not self.graph.has_followers(
                    node.uid
                ):
                    node.restore_revision_bindings(previous)
            for uid in placements:
                self._placements.pop(uid, None)
            self._release_unused_inputs(sources)
        return tuple(recipes)

    def _previous_selections(self, uid: str, previous: str) -> dict[str, ScriptInput]:
        # A signed inline producer stays on its original row. Only consult
        # that row if it still owns the revision being replaced.
        window = None
        if not self.revisions.has_provenance(previous):
            node = self.manager._tool_graph.nodes.get(uid)
            if (
                node is not None
                and node.is_imagetool
                and self.graph.has_recipe(uid)
                and self.graph.source_revision(uid) == previous
            ):
                window = node.provenance_spec
        return self.revisions.fixed_selections(previous, window=window)

    def _record_inputs(
        self,
        applications: tuple[Application, ...],
        bindings: Recipe,
        revision_id: str,
        update: EvaluatedEntry,
    ) -> tuple[dict[str, _InputLabel], dict[str, ScriptInput]]:
        """Keep names across edits and copy selections only for the same inputs."""
        previous = update.previous.get(revision_id)
        old = dict(self.revisions.input_labels(previous)) if previous else {}
        saved = self._previous_selections(update.entry_id, previous) if previous else {}
        unchanged = (
            set(self.graph.history_inputs(previous))
            if previous and (old or saved)
            else set()
        )
        placement = self._placements.get(update.entry_id)
        names = (
            placement.input_names
            if placement is not None and revision_id == update.revision.revision_id
            else None
        )
        selections = {}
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
            if (origin, key) in unchanged:
                if slot in saved and (slot, Pin(key)) in bindings.inputs:
                    selections[slot] = saved[slot]
                if label is not None:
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
        return labels, selections

    def _legacy_projection(
        self,
        revision: DataRevision,
        bindings: Recipe | FileLoad | None,
        output_name: str,
        earlier: Mapping[str, tuple[DataRevision, Recipe | FileLoad]],
        update: EvaluatedEntry,
    ) -> tuple[ToolProvenanceSpec, _InputLabels]:
        """Describe the evaluated edges for existing workspace and clipboard readers."""
        producer = revision.producer
        if isinstance(producer, FileLoad):
            _, spec = _describe_file_load(
                pathlib.Path(producer.source.path), producer.call
            )
            return spec, ()
        if not isinstance(producer, Application) or not isinstance(bindings, Recipe):
            raise TypeError("The Manager expected an evaluated operation")
        group = recorded_group(producer, bindings, earlier.get)
        applications = tuple(step for step, _ in group) if group else (producer,)
        labels, selections = self._record_inputs(
            applications,
            group[0][1] if group else bindings,
            revision.revision_id,
            update,
        )
        # Editing a tuple selection can change the result from corrected to mesh.
        name = producer.operation.preferred_replay_output_name() or output_name
        spec = self.revisions.describe_applications(
            applications, name, labels, selections=selections
        )
        return spec, tuple(labels.items())

    @contextmanager
    def _install(self, updates: tuple[EvaluatedEntry, ...]) -> Iterator[None]:
        """Restore every affected view if installation or the graph commit fails."""
        for update in updates:
            placement = self._placements.get(update.entry_id)
            if placement is not None and placement.batch_label is not None:
                with batch_target(placement.batch_label):
                    erlab.interactive.imagetool.slicer.ArraySlicer.preflight_array(
                        update.data
                    )
        published: set[str] = set()
        with ExitStack() as rollback:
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
                if node is not None:
                    if node.is_imagetool:
                        if node.imagetool is None:
                            self.manager.get_imagetool(uid)
                        rollback.callback(node._undo_data_installation())
                else:
                    rollback.callback(self._remove_uncommitted_window, uid)
            with ExitStack() as notifications:
                for update in updates:
                    self._installing.add(update.entry_id)
                    notifications.callback(self._installing.discard, update.entry_id)
                try:
                    # Finalizing the workspace manifest can still fail. Finish it
                    # while both the windows and graph can abandon this update.
                    workspace = self.manager._workspace_controller
                    change: AbstractContextManager[None] = nullcontext()
                    if any(
                        item.revision.revision_id in self._pending_checkpoints
                        for item in updates
                    ):
                        change = workspace.local_provenance_change()
                        rollback.callback(
                            workspace._set_workspace_code_trust,
                            self.manager._workspace_state.code_trust,
                        )
                    with change:
                        for update in updates:
                            placement = self._placements.get(update.entry_id)
                            with batch_target(
                                placement.batch_label if placement else None
                            ):
                                self._install_row(
                                    update, placement, track_revision, revisions
                                )
                    yield
                except BaseException:
                    rollback.close()
                    for update in updates:
                        uid = update.entry_id
                        node = self.manager._tool_graph.nodes.get(uid)
                        if node is None:
                            self._tokens.pop(uid, None)
                        else:
                            self._tokens[uid] = node.snapshot_token
                    raise
                rollback.pop_all()
        self.revisions.share_history(published)
        for key in published:
            self.graph.on_release(key, self.revisions.release_graph_result)
        installed = {update.entry_id for update in updates}
        for update in updates:
            uid = update.entry_id
            key = update.revision.revision_id
            if self.graph.can_replay_display(key):
                # Revert can make a previous filter the window's source again.
                self.revisions.attach_checkpoint(key, update.data)
            if update.revision.revision_id in self._pending_checkpoints:
                self.revisions.claim_graph_inputs(
                    self.manager._node_for_target(uid).provenance_spec
                )
            if update.source_changed:
                self.manager._lineage_controller._propagate_source_change_from_uid(
                    uid, updated_uids=installed
                )
            self.manager._schedule_selected_details_refresh(changed_uid=uid)

    def _remove_uncommitted_window(self, uid: str) -> None:
        node = self.manager._tool_graph.nodes.get(uid)
        if node is not None:
            from erlab.interactive.imagetool.manager._wrapper import _ImageToolWrapper

            if isinstance(node, _ImageToolWrapper):
                self.manager.remove_imagetool(node.index)
            else:
                self.manager._remove_uid_target(uid)

    def _install_file(
        self, node: _ManagedWindowNode, update: EvaluatedEntry, load: FileLoad
    ) -> ToolProvenanceSpec:
        call = load.call
        path = pathlib.Path(load.source.path)
        loader, spec = _describe_file_load(path, call)
        with node._suspend_descendant_propagation(), node._suspend_snapshot_updates():
            node.slicer_area._replace_recorded_source(
                protected_data(update.data),
                file_path=path,
                load_func=loader,
                file_backing=update.revision.backing,
                restore_file_checkpoint=self.graph.has_revision(
                    update.revision.revision_id
                ),
            )
            origin = node.slicer_area._file_input
            if origin is not None:
                node.slicer_area._file_input = replace(origin, call=call)
            node.set_displayed_provenance(spec, advance_snapshot=False)
        node._advance_snapshot_token(defer_refresh=True)
        self.manager.tree_view.refresh(node.uid)
        return spec

    def _install_row(
        self,
        update: EvaluatedEntry,
        destination: _Placement | None,
        track_revision: Callable[[str], None],
        rollback: ExitStack,
    ) -> None:
        uid = update.entry_id
        node = self.manager._tool_graph.nodes.get(uid)
        name = (
            destination.output_name
            if destination is not None
            else self.output_name(uid)
        )
        # An edited or refreshed step can have no window of its own. Its row
        # needs the recorded inputs while the graph owns the calculated array.
        earlier = {item[0].revision_id: item for item in update.earlier}
        for revision, bindings in update.earlier:
            key = revision.revision_id
            if key in self.revisions:
                continue
            projection, labels = self._legacy_projection(
                revision,
                bindings,
                revision.history_output_name or name,
                earlier,
                update,
            )
            track_revision(key)
            # An intermediate group member can use the final result name.
            alias = None
            if (
                isinstance(revision.producer, Application)
                and projection.active_name
                != revision.producer.operation._recorded_output_name()
            ):
                alias = projection.active_name
            self.revisions.add(
                revision_id=key,
                spec=projection,
                output_alias=alias,
                source_owner_uid=uid,
                graph_owned=True,
                input_labels=labels,
            )
        labels = ()
        checkpoint = self._pending_checkpoints.get(update.revision.revision_id)
        if checkpoint is not None and node is not None:
            spec = checkpoint(rollback, uid)
            if not node.is_imagetool:
                self.revisions.adopt_result(
                    update.revision.revision_id, update.data, spec, uid
                )
                self._tokens[uid] = node.snapshot_token
                self.manager.tree_view.refresh(uid)
                return
            node._replace_imagetool_data(
                protected_data(update.data),
                spec,
                propagate_descendants=False,
                restored_revision_id=update.revision.revision_id,
                materialize=False,
            )
            self.manager.tree_view.refresh(uid)
        elif not update.source_changed and node is not None:
            spec = node.provenance_spec
        elif node is not None and isinstance(update.revision.producer, FileLoad):
            spec = self._install_file(node, update, update.revision.producer)
        else:
            existing = self.revisions.get(update.revision.revision_id)
            if checkpoint is not None:
                spec = checkpoint(rollback, uid)
            elif existing is not None:
                spec = existing.provenance_spec
            elif update.revision.producer is None:
                spec = None
            else:
                spec, labels = self._legacy_projection(
                    update.revision, update.recipe, name, earlier, update
                )
            if node is None:
                if destination is None or destination.make_window is None:
                    raise RuntimeError("The destination window is no longer available.")
                tool = destination.make_window(update)
                try:
                    if destination.parent is None:
                        self.manager.add_imagetool(
                            tool, uid=uid, activate=True, provenance_spec=spec
                        )
                    else:
                        self.manager.add_imagetool_child(
                            tool,
                            destination.parent,
                            uid=uid,
                            activate=True,
                            provenance_spec=spec,
                            output_id=destination.output_id,
                        )
                except Exception:
                    # The installer can only roll back rows registered with the Manager.
                    if uid not in self.manager._tool_graph.nodes:
                        tool.close()
                        tool.deleteLater()
                    raise
                node = self.manager._node_for_target(uid)
            elif (
                layout_input := _layout_input(update.revision)
            ) is not None and layout_input == self.graph.source_revision(uid):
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
                self.manager.tree_view.refresh(uid)
            elif node.output_id is not None and (
                (destination is not None and destination.output_id == node.output_id)
                or (
                    destination is None
                    and node.parent_uid in self.graph.followed_entries(uid)
                )
            ):
                node._replace_imagetool_data(
                    protected_data(update.data),
                    spec,
                    propagate_descendants=False,
                    restored_revision_id=update.revision.revision_id,
                    materialize=False,
                )
                self.manager.tree_view.refresh(uid)
            else:
                node.replace_with_detached_data(
                    protected_data(update.data),
                    spec,
                    propagate_descendants=False,
                    preserve_filter=False,
                    replay_source_data=None,
                    restored_revision_id=update.revision.revision_id,
                    materialize=False,
                )
                self.manager.tree_view.refresh(uid)
        if update.revision.revision_id not in self.revisions:
            # Crop and Select can use the same operation with different names.
            default = update.revision.history_output_name
            active = spec.active_name if spec is not None else None
            self.revisions.adopt_result(
                update.revision.revision_id,
                update.data,
                spec,
                uid,
                output_alias=active
                if default is not None and active != default
                else None,
                input_labels=labels,
            )
        if update.source_changed:
            node.restore_current_revision_id(update.revision.revision_id)
        if update.display is not None or not update.source_changed:
            self._install_display(node, update, spec)
        else:
            node.bind_displayed_revision(update.revision.revision_id)
        self._tokens[uid] = node.snapshot_token

    def _install_display(
        self,
        node: _ManagedWindowNode,
        update: EvaluatedEntry,
        spec: ToolProvenanceSpec | None,
    ) -> None:
        area = node.slicer_area
        displayed = update.display
        with (
            node._suspend_descendant_propagation(),
            node._suspend_snapshot_updates(),
        ):
            if displayed is None:
                area.apply_filter_operation(None)
            else:
                area._apply_filter_result(
                    displayed.data,
                    displayed.filter.apply,
                    view=displayed.filter,
                    accept=True,
                )
        node._advance_displayed_snapshot_token(defer_refresh=True)
        if displayed is None:
            key = update.revision.revision_id
        else:
            key = displayed.revision.revision_id
            self.revisions.adopt_result(
                key, displayed.data, area.displayed_provenance_spec(spec), node.uid
            )
        node.bind_displayed_revision(key)

    def input_labels(self, uid: str, *, summary: bool = False) -> Iterator[str]:
        """Show the direct inputs for Refresh or the sources behind those steps."""
        graph = self.graph
        for slot, binding, revision in graph.input_bindings(uid, expand=summary):
            if isinstance(binding, FileSource):
                label = pathlib.Path(binding.path).name
            elif isinstance(binding, EarlierStep):
                if summary:
                    continue
                label = f"Rebuild step {binding.revision_id[:8]}"
            elif isinstance(binding, Pin):
                label = f"Fixed revision {binding.revision_id[:8]}"
            elif binding.entry_id not in graph:
                label = f"Closed window · saved {typing.cast('str', revision)[:8]}"
                if graph.can_reload_closed(binding):
                    label += " · Reload reads from disk"
            else:
                source = self.manager._node_for_target(binding.entry_id)
                label = source.display_text
                if (
                    summary
                    and source.is_imagetool
                    and (path := self.manager._tool_graph.node_path(source))
                ):
                    label = "ImageTool " + ".".join(map(str, path))
                if binding.selector != "displayed":
                    label += f" ({binding.selector})"
                if revision is None:
                    label = f"After updating {label}"
                elif not summary:
                    label += f" · {revision[:8]}"
            yield f"{slot}: {label}"

    def reload_paths(self, uid: str) -> Iterator[str]:
        """Find files that Reload reads, including through older named inputs."""
        graph = self.graph
        pending = [uid]
        visited = set()
        while pending:
            target = pending.pop()
            if target in visited:
                continue
            visited.add(target)
            if not graph.has_recipe(target):
                node = self.manager._tool_graph.nodes.get(target)
                spec = None if node is None else node.provenance_spec
                if spec is not None and spec.file_load_source is not None:
                    yield spec.file_load_source.path
                pending.extend(graph.live_sources(target))
                continue
            plan = graph.plan_update(target, command="reload")
            for load in plan.file_loads:
                yield load.source.path
            pending.extend(key for key in plan.entries if not graph.has_recipe(key))
            pending.extend(key for key, _ in plan.current_inputs)

    def reload_problem(self, uid: str) -> str | None:
        for path in self.reload_paths(uid):
            if not pathlib.Path(path).is_file():
                return f"Restore the missing file {path!r}, then reload."
        return None

    def _reload(
        self,
        uid: str,
        reloaded_uids: set[str] | None,
        additional: Sequence[str],
        also_open: Sequence[str],
    ) -> None:

        def make_window(update: EvaluatedEntry) -> ImageTool:
            data = protected_data(update.data)
            load = update.revision.producer
            if not isinstance(load, FileLoad):
                return erlab.interactive.imagetool.ImageTool(data, auto_compute=False)
            tool = erlab.interactive.imagetool.ImageTool(
                data,
                auto_compute=False,
                file_path=pathlib.Path(load.source.path),
                load_func=_file_loader(load.call),
                _file_backing=update.revision.backing,
            )
            origin = tool.slicer_area._file_input
            if origin is not None:
                tool.slicer_area._file_input = replace(origin, call=load.call)
            return tool

        with ExitStack() as placements:

            def choose_destination(
                updates: Mapping[str, xr.DataArray],
            ) -> str | dict[str, str] | None:
                lineage = self.manager._lineage_controller
                match lineage._choose_reload_commit(updates):
                    case "replace":
                        return uid
                    case "new":
                        targets = {}
                        for original in (uid, *also_open):
                            created = self.manager._next_node_uid()
                            self._placements[created] = _Placement(
                                None, make_window, self.output_name(original)
                            )
                            placements.callback(self._placements.pop, created)
                            targets[original] = created
                        return targets
                    case _:
                        return None

            self.graph.reload(
                uid,
                choose_destination=choose_destination,
                reloaded_uids=reloaded_uids,
                additional=additional,
            )

    def update(
        self,
        uid: str,
        *,
        reload: bool = False,
        reloaded_uids: set[str] | None = None,
        additional: Sequence[str] = (),
        also_open: Sequence[str] = (),
    ) -> bool:
        try:
            with ExitStack() as observations:
                for target in (uid, *additional):
                    if target not in self.graph:
                        self._observe_source(
                            self.manager._node_for_target(target), observations
                        )
                if reload:
                    problem = self.reload_problem(uid)
                    if problem is not None:
                        erlab.interactive.utils._show_reload_unavailable_dialog(
                            self.manager, problem
                        )
                        return False
                    self._reload(uid, reloaded_uids, additional, also_open)
                else:
                    # A background calculation owns acceptance of its result.
                    # Only an explicit update of its output can start that job.
                    # Resume the output when the tool accepts the new result.
                    node = self.manager._node_for_target(uid)
                    if (
                        node.output_id is not None
                        and node.parent_uid is not None
                        and self.graph.followed_entries(uid) == {node.parent_uid}
                        and (tool := self.manager._parent_node(node).tool_window)
                        is not None
                        and tool.source_state != "fresh"
                        and not self._can_stage_preview(tool)
                        and not self.manager._lineage_controller._refresh_tool_inputs(
                            node.parent_uid,
                            allow_recorded=True,
                            continuation_uids=(uid,),
                        )
                    ):
                        return False
                    self.graph.refresh(uid)
        except CancelledError:
            return False
        except Exception as exc:
            erlab.interactive.utils.MessageDialog.critical(
                self.manager,
                "Could not update the ImageTool",
                f"{exc}. Check the recorded inputs, then try again.",
            )
            return False
        self.manager._schedule_selected_details_refresh(changed_uid=uid)
        return True
