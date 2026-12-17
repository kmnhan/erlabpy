"""Immutable data and recipe revisions independent of managed windows."""

from __future__ import annotations

import copy
import itertools
import json
import logging
import typing
import uuid
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, replace

import xarray as xr

from erlab._provenance._checkpoint import (
    FileVersion,
    _copy_checkpoint_metadata,
    checkpoint_data,
)
from erlab._provenance._document import RecordedHistory, RecordedSpec
from erlab._provenance._graph import is_unary_group
from erlab._provenance._model import (
    ReplayStep,
    ScriptInput,
    ToolProvenanceSpec,
    _normalize_legacy_script_input,
    operation_group_range,
    parse_tool_provenance_spec,
)
from erlab._provenance._operations import (
    AssignAttrsOperation,
    AssignScalarCoordOperation,
    ScriptCodeOperation,
)
from erlab.interactive.imagetool._provenance._trust import (
    provenance_requires_code_trust,
    remap_script_input_provenance,
    script_replay_source_input_names,
)
from erlab.interactive.imagetool.manager._revision_history import (
    _InputLabel,
    _InputLabels,
    _RecordedDisplay,
    _RecordedRecipe,
    _RevisionHistory,
    describe_applications,
    description,
    project_history,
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

    from erlab._provenance import Application, ProvenanceGraph
    from erlab._provenance._document import GraphDocument
    from erlab._provenance._model import ToolProvenanceOperation


@dataclass(frozen=True)
class _RevisionCheckpointSource:
    file_path: str
    group_path: str
    reader: Callable[[str, str], xr.DataArray]
    ownership: object | None = None
    is_revision_group: bool = True

    def read_data(self) -> xr.DataArray:
        return self.reader(self.file_path, self.group_path)


@dataclass(frozen=True)
class _RevisionCheckpoint:
    source: _RevisionCheckpointSource | None = None


@dataclass(frozen=True)
class _ProvenanceRevision:
    revision_id: str
    _history: _RevisionHistory
    primary_revision_id: str | None = None
    source_owner_uid: str | None = None
    checkpoint: _RevisionCheckpoint | None = None
    primary_checkpoint_required: bool = True
    output_alias: str | None = None
    input_labels: _InputLabels = ()

    @property
    def provenance_spec(self) -> ToolProvenanceSpec | None:
        # A snapshot can outlive the graph. Never expose mutable arguments
        # from a shared application to an editor or a pending workspace save.
        if self._history is None or isinstance(self._history, ToolProvenanceSpec):
            return self._history
        return copy.deepcopy(description(self._history))

    def snapshot(self) -> _ProvenanceRevision:
        """Copy authored history. Shared calculations expand only on request."""
        if isinstance(self._history, ToolProvenanceSpec):
            return replace(self, _history=copy.deepcopy(self._history))
        return self

    def input_ids(self) -> frozenset[str]:
        """Walk the same inputs as the full description without constructing it."""
        history = self._history
        while isinstance(history, _RecordedDisplay):
            history = history.source
        if isinstance(history, _RecordedRecipe):
            return frozenset(key for _, key in history.steps[0].inputs)
        return _spec_revision_ids(history)

    @property
    def checkpoint_object_id(self) -> str:
        return f"revision-{self.revision_id}"


@dataclass(frozen=True)
class _BoundProvenanceRevision:
    """A shared checkpoint with the recipe bound to one owning reference."""

    revision: _ProvenanceRevision
    provenance_spec: ToolProvenanceSpec | None

    @property
    def revision_id(self) -> str:
        return self.revision.revision_id


def _spec_revision_ids(spec: ToolProvenanceSpec | None) -> frozenset[str]:
    if spec is None or (isinstance(spec, RecordedSpec) and spec.recording is not None):
        return frozenset()
    return _script_input_revision_ids(spec.replay_inputs)


def _remap_provenance_revision_ids(
    spec: ToolProvenanceSpec, revision_ids: Mapping[str, str]
) -> ToolProvenanceSpec:
    """Retarget captured inputs without changing their recipes or live bindings."""
    if not revision_ids:
        return spec
    inputs = tuple(
        remap_script_input_provenance(
            item,
            lambda nested: _remap_provenance_revision_ids(nested, revision_ids),
            revision_ids=revision_ids,
        )
        for item in spec.replay_inputs
    )
    return (
        spec
        if all(
            item is previous
            for item, previous in zip(inputs, spec.replay_inputs, strict=True)
        )
        else spec.with_replay_inputs(inputs)
    )


def _same_bound_provenance(
    left: ToolProvenanceSpec | None, right: ToolProvenanceSpec | None
) -> bool:
    """Compare recipes while allowing captured inputs to bind to other nodes."""

    def normalized(spec: ToolProvenanceSpec | None) -> object:
        if spec is None:
            return None
        payload = spec.model_dump(mode="json")
        if payload["kind"] == "recorded":
            return payload
        input_payloads = payload["script_inputs"]
        if spec.root_input is not None:
            input_payloads = [payload["root_input"], *input_payloads]
        for item, item_payload in zip(spec.replay_inputs, input_payloads, strict=True):
            item_payload["node_uid"] = None
            item_payload["provenance_spec"] = normalized(item.parsed_provenance_spec())
            item_payload["source_spec"] = normalized(item.parsed_source_spec())
        return payload

    return json.dumps(normalized(left), sort_keys=True) == json.dumps(
        normalized(right), sort_keys=True
    )


def requires_legacy_replay_source(spec: ToolProvenanceSpec | None) -> bool:
    if spec is None:
        return False
    if spec.kind in {"full_data", "public_data", "selection"}:
        return True
    if spec.kind != "script":
        return False
    if spec.replay_inputs:
        return any(
            item.node_uid is None
            and item.node_snapshot_token is not None
            and item.revision_id is None
            for item in spec.replay_inputs
        )
    return bool(script_replay_source_input_names(spec))


def _script_input_revision_ids(inputs: Iterable[ScriptInput]) -> frozenset[str]:
    ids: set[str] = set()
    pending = list(inputs)
    while pending:
        item = pending.pop()
        if item.revision_id is not None:
            ids.add(item.revision_id)
        if item.resolved_revision_id is not None:
            ids.add(item.resolved_revision_id)
        if item.provenance_spec and item.provenance_spec.get("kind") == "recorded":
            continue
        provenance = item.parsed_provenance_spec()
        if provenance is not None:
            pending.extend(provenance.replay_inputs)
    return frozenset(ids)


def _transform_output_alias(spec: ToolProvenanceSpec | None) -> str | None:
    """Capture the name of a transform recorded outside the graph."""
    if spec is None or spec.active_name is None or not spec.steps:
        return None
    # A layout edit can append a transpose to an existing named result.
    operation = spec.steps[-1].operation
    if operation.group is not None:
        # A released calculation can end in a complete group after a named step.
        operations = spec.operations
        group = operation_group_range(operations, len(operations) - 1)
        if group is None or not is_unary_group(operations[group[0] :]):
            return None
    default = operation._recorded_output_name()
    if default is None or default == spec.active_name:
        return None
    return spec.active_name


def _script_inputs_by_slot(spec: ToolProvenanceSpec) -> dict[str, ScriptInput]:
    """Match the named inputs of one released calculation to its arguments."""
    if not spec.steps or spec.replay_primary_input is None:
        return {}
    names = {"data": spec.replay_primary_input, **spec.steps[0].input_bindings}
    items = {item.name: item for item in spec.replay_inputs}
    slots = ("data", *spec.steps[0].operation.input_slots())
    if (
        set(slots) != names.keys()
        or len(items) != len(slots)
        or set(names.values()) != items.keys()
    ):
        return {}
    return {slot: items[names[slot]] for slot in slots}


def _imported_input_labels(spec: ToolProvenanceSpec | None) -> _InputLabels:
    """Read named slots once when a released script supplies the calculation."""
    if spec is None or not spec.steps or not spec.replay_inputs:
        return ()
    if len(spec.steps) > 1 and not is_unary_group(spec.operations):
        return ()
    if spec.steps[-1].operation._recorded_output_name() is None:
        return ()
    labels = []
    for slot, item in _script_inputs_by_slot(spec).items():
        label = _InputLabel(item.name, item.label, item.node_snapshot_token)
        if label != (slot, slot, None):
            labels.append((slot, label))
    return tuple(labels)


class _ProvenanceRevisionStore:
    def __init__(self) -> None:
        self._records: dict[str, _ProvenanceRevision] = {}
        self._data: dict[str, xr.DataArray] = {}
        self._graph_owned: set[str] = set()
        self._graph: weakref.ReferenceType[ProvenanceGraph] | None = None
        self._retained_roots: dict[object, set[str]] = {}
        self._deferred_graph_releases: dict[
            str, typing.Literal["display", "record"]
        ] = {}

    def __contains__(self, revision_id: object) -> bool:
        return revision_id in self._records

    def bind_graph(self, graph: ProvenanceGraph) -> None:
        # A pending save or a release callback can outlive the Manager.
        self._graph = weakref.ref(graph)

    def share_history(self, revision_ids: Iterable[str]) -> None:
        """Replace exact duplicates only after the graph has accepted their IDs."""
        graph = self._graph() if self._graph is not None else None
        if graph is None:
            return
        # A filter can share the newly accepted source description as well.
        for key in sorted(revision_ids, key=graph.has_display_filter):
            record = self._records.get(key)
            if record is None or not isinstance(record._history, ToolProvenanceSpec):
                continue
            try:
                projected = project_history(
                    graph._history_applications(key),
                    record,
                    self._records,
                    display=graph.has_display_filter(key),
                )
            except Exception:
                # The graph already published the result. A failed conversion
                # must leave its original description and release callbacks intact.
                logging.getLogger(__name__).debug(
                    "Keeping the original description of revision %s",
                    key,
                    exc_info=True,
                )
                continue
            if projected is not None:
                self._records[key] = replace(record, _history=projected)

    def add(
        self,
        data: xr.DataArray | None = None,
        spec: ToolProvenanceSpec | None = None,
        *,
        primary_revision_id: str | None = None,
        source_owner_uid: str | None = None,
        revision_id: str | None = None,
        source: _RevisionCheckpointSource | None = None,
        primary_checkpoint_required: bool = True,
        backing: FileVersion | None = None,
        graph_owned: bool = False,
        output_alias: str | None = None,
        input_labels: _InputLabels = (),
    ) -> str:
        parsed_spec = parse_tool_provenance_spec(spec)
        parsed_spec = self.normalize_provenance(parsed_spec)
        if revision_id is None:
            # A new checkpoint and a later import must agree on its metadata.
            # Graph applications and restored records already supply their names.
            revision_id = uuid.uuid4().hex
            if output_alias is None:
                output_alias = _transform_output_alias(parsed_spec)
            if not input_labels:
                input_labels = _imported_input_labels(parsed_spec)
        if (
            not revision_id
            or "/" in revision_id
            or "\x00" in revision_id
            or revision_id in {".", ".."}
        ):
            raise ValueError("Invalid provenance revision ID")
        if revision_id in self._records:
            raise ValueError(f"Provenance revision {revision_id!r} already exists")
        if data is not None and source is not None:
            raise ValueError("Supply revision data or a checkpoint source, not both")
        if data is not None and not isinstance(data, xr.DataArray):
            raise TypeError("Revision data must be a DataArray")
        owned_spec = None if parsed_spec is None else parsed_spec.model_copy(deep=True)
        checkpoint = None if source is None else _RevisionCheckpoint(source)
        protected = None
        if data is not None:
            protected = checkpoint_data(data, backing=backing)
            checkpoint = _RevisionCheckpoint()
        record = _ProvenanceRevision(
            revision_id=revision_id,
            _history=owned_spec,
            primary_revision_id=primary_revision_id,
            source_owner_uid=source_owner_uid,
            checkpoint=checkpoint,
            primary_checkpoint_required=primary_checkpoint_required,
            output_alias=output_alias,
            input_labels=input_labels,
        )
        if not graph_owned and self._graph_owned:
            self.claim_graph_inputs(parsed_spec, primary_revision_id)
        self._records[revision_id] = record
        if protected is not None:
            self._data[revision_id] = protected
        if graph_owned:
            self._graph_owned.add(revision_id)
        return revision_id

    def is_graph_owned(self, revision_id: str) -> bool:
        return revision_id in self._graph_owned

    def checkpoint_for_owner(self, revision_id: str, *, owner: str) -> str:
        """Keep the original owner's revision and share its values with other owners."""
        record = self._records[revision_id]
        if record.checkpoint is None:
            raise ValueError("Cannot share a revision without a checkpoint")
        if record.source_owner_uid == owner:
            return revision_id
        key = uuid.uuid4().hex
        self._records[key] = replace(record, revision_id=key, source_owner_uid=owner)
        if revision_id in self._data:
            self._data[key] = self._data[revision_id]
        return key

    def recover_display_ownership(
        self, displays: Iterable[str], other_roots: Iterable[str]
    ) -> None:
        """Leave a restored checkpoint intact if another reader can reach it."""
        candidates = self._records.keys() & set(displays)
        self._graph_owned.update(candidates - self._reachable_ids(other_roots))

    def claim_graph_inputs(
        self, spec: ToolProvenanceSpec | None, primary: str | None = None
    ) -> None:
        """Transfer revisions used by a legacy owner to its regular retention rules."""
        if not self._graph_owned:
            return
        roots = set(_spec_revision_ids(spec))
        if primary is not None:
            roots.add(primary)
        # An existing legacy owner already claimed its inputs. Restored graph
        # results can still lead to an earlier filter through their projection.
        graph = self._graph() if self._graph is not None else None
        if self._graph_owned.isdisjoint(roots) and (
            graph is None or not any(map(graph.has_revision, roots))
        ):
            return
        claimed = self._reachable_ids(roots) & self._graph_owned
        # A legacy reader can outlive the last graph window. Capture a virtual
        # filter only on that handoff. Finish all reads before changing owners.
        if graph is not None:
            captured = {
                key: graph.data(key)
                for key in claimed
                if not self.has_data(key) and graph.can_replay_display(key)
            }
            for key, data in captured.items():
                self.attach_checkpoint(key, data)
        self._graph_owned.difference_update(claimed)

    def release_graph_result(self, revision_id: str) -> None:
        if revision_id not in self._graph_owned:
            return
        if self._retained_roots and revision_id in self.checkpoint_revision_ids(()):
            self._deferred_graph_releases[revision_id] = "record"
        else:
            self.discard_unpublished(revision_id)

    def release_display(self, revision_id: str) -> None:
        """Keep the filter description for history while the graph can replay it."""
        if revision_id not in self._graph_owned:
            return
        if self._retained_roots and revision_id in self.checkpoint_revision_ids(()):
            self._deferred_graph_releases.setdefault(revision_id, "display")
            return
        self._records[revision_id] = replace(
            self._records[revision_id], checkpoint=None
        )
        self._data.pop(revision_id, None)

    def discard_unpublished(self, revision_id: str) -> None:
        """Release a candidate after its installation was cancelled or failed."""
        self._graph_owned.discard(revision_id)
        self._deferred_graph_releases.pop(revision_id, None)
        self._records.pop(revision_id, None)
        self._data.pop(revision_id, None)

    def adopt_result(
        self,
        revision_id: str,
        protected: xr.DataArray,
        spec: ToolProvenanceSpec | None,
        owner: str,
        *,
        output_alias: str | None = None,
        input_labels: _InputLabels = (),
    ) -> None:
        """Share graph-owned data with legacy readers under the same revision ID."""
        # As on import, keep reviewed inline producers at their window location.
        if (
            spec is not None
            and any(item.source_spec is not None for item in spec.replay_inputs)
            and provenance_requires_code_trust(spec)
        ):
            spec = None
        self.add(
            spec=spec,
            revision_id=revision_id,
            source_owner_uid=owner,
            graph_owned=True,
            output_alias=output_alias,
            input_labels=input_labels,
        )
        self.attach_checkpoint(revision_id, protected)

    def attach_checkpoint(self, revision_id: str, protected: xr.DataArray) -> None:
        self._deferred_graph_releases.pop(revision_id, None)
        if self.has_data(revision_id):
            return
        self._records[revision_id] = replace(
            self._records[revision_id], checkpoint=_RevisionCheckpoint()
        )
        self._data[revision_id] = protected

    def add_metadata_edit(
        self,
        source_revision_id: str,
        data: xr.DataArray,
        operations: Sequence[ToolProvenanceOperation],
        spec: ToolProvenanceSpec | None,
        *,
        source_owner_uid: str,
    ) -> str:
        """Capture scalar metadata changes over already protected array values."""
        if not operations or any(
            not isinstance(operation, AssignAttrsOperation | AssignScalarCoordOperation)
            for operation in operations
        ):
            raise ValueError("Metadata checkpoints need scalar metadata operations")
        source = self._captured_data(source_revision_id)
        if source.sizes != data.sizes or source.dtype != data.dtype:
            raise ValueError("Metadata edits must preserve array shape and dtype")
        protected = _copy_checkpoint_metadata(source).transpose(*data.dims)
        for operation in operations:
            protected = operation.apply(protected)
        protected = _copy_checkpoint_metadata(protected.rename(data.name))
        revision_id = self.add(
            spec=spec,
            primary_revision_id=source_revision_id,
            source_owner_uid=source_owner_uid,
        )
        self._records[revision_id] = replace(
            self._records[revision_id], checkpoint=_RevisionCheckpoint()
        )
        self._data[revision_id] = protected
        return revision_id

    @property
    def revision_ids(self) -> frozenset[str]:
        return frozenset(self._records)

    @property
    def retained_roots(self) -> frozenset[str]:
        return frozenset().union(*self._retained_roots.values())

    @contextmanager
    def retain(self, revision_ids: Iterable[str]) -> Iterator[set[str]]:
        token = object()
        roots = set(revision_ids)
        self._retained_roots[token] = roots
        try:
            yield roots
        finally:
            del self._retained_roots[token]
            if self._deferred_graph_releases:
                still_retained = self.checkpoint_revision_ids(())
                for key in self._deferred_graph_releases.keys() - still_retained:
                    action = self._deferred_graph_releases.pop(key)
                    if action == "display":
                        self.release_display(key)
                    elif key in self._graph_owned:
                        self.discard_unpublished(key)

    def get(self, revision_id: str) -> _ProvenanceRevision | None:
        record = self._records.get(revision_id)
        if record is None:
            return None
        return replace(record, _history=self.copy_provenance(revision_id))

    @contextmanager
    def normalize_provenance_revisions(
        self,
        remap: Callable[[ToolProvenanceSpec], ToolProvenanceSpec],
        *,
        roots: Iterable[str],
        source_owner_uids: Mapping[str, str] | None = None,
        fork_revisions: Iterable[str] = (),
        graph_revisions: Collection[str] = (),
    ) -> Iterator[Mapping[str, str]]:
        """Publish normalized revisions and their dependents under new identities."""
        # Imported graph entries are bound only after this remap. Their
        # recorded inputs cannot depend on a window's current revision cache.
        keys = self._reachable_ids(itertools.chain(roots, graph_revisions))
        originals = {key: self._records[key].provenance_spec for key in keys}
        normalized = {
            key: None if spec is None else remap(spec)
            for key, spec in originals.items()
        }
        changed = {key for key in keys if originals[key] != normalized[key]}
        changed.update(keys.intersection(fork_revisions))
        if source_owner_uids:
            for key in keys.intersection(graph_revisions):
                owner = self._records[key].source_owner_uid
                if owner is not None and source_owner_uids.get(owner, owner) != owner:
                    changed.add(key)
        dependents: dict[str, set[str]] = {}
        for revision_id in keys:
            record = self._records[revision_id]
            dependencies = set(_spec_revision_ids(normalized[revision_id]))
            if record.primary_revision_id is not None:
                dependencies.add(record.primary_revision_id)
            for dependency in dependencies:
                dependents.setdefault(dependency, set()).add(revision_id)
        pending = list(changed)
        while pending:
            for revision_id in dependents.get(pending.pop(), ()):
                if revision_id not in changed:
                    changed.add(revision_id)
                    pending.append(revision_id)
        revision_ids = {revision_id: uuid.uuid4().hex for revision_id in changed}
        staged = self.stage()
        for previous_id, revision_id in revision_ids.items():
            previous = self._records[previous_id]
            spec = normalized[previous_id]
            staged._records[revision_id] = replace(
                previous,
                revision_id=revision_id,
                source_owner_uid=(
                    previous.source_owner_uid
                    if source_owner_uids is None or previous.source_owner_uid is None
                    else source_owner_uids.get(
                        previous.source_owner_uid, previous.source_owner_uid
                    )
                ),
                _history=(
                    None
                    if spec is None
                    else _remap_provenance_revision_ids(spec, revision_ids)
                ),
                primary_revision_id=(
                    None
                    if previous.primary_revision_id is None
                    else revision_ids.get(
                        previous.primary_revision_id, previous.primary_revision_id
                    )
                ),
            )
            if previous_id in self._data:
                staged._data[revision_id] = self._data[previous_id]
        with self.retain((*revision_ids, *revision_ids.values())):
            self.merge(staged)
            try:
                yield revision_ids
            except Exception:
                for revision_id in staged.revision_ids:
                    self._records.pop(revision_id, None)
                    self._data.pop(revision_id, None)
                raise

    def bind(
        self, revision_id: str, provenance_spec: ToolProvenanceSpec | None
    ) -> _BoundProvenanceRevision:
        """Resolve a checkpoint without replacing its owner's input bindings."""
        record = self.get(revision_id)
        if record is None:
            raise KeyError(revision_id)
        if not _same_bound_provenance(record.provenance_spec, provenance_spec):
            raise ValueError("The bound recipe does not match the captured revision")
        self.claim_graph_inputs(None, revision_id)
        return _BoundProvenanceRevision(record, copy.deepcopy(provenance_spec))

    def normalize_input(self, item: ScriptInput) -> ScriptInput:
        """Normalize a released input and its nested fallback."""
        item = _normalize_legacy_script_input(item)
        normalized = self.normalize_provenance(item.parsed_provenance_spec())
        return item.model_copy(
            update={
                "provenance_spec": (
                    None if normalized is None else normalized.model_dump(mode="json")
                ),
            },
            deep=True,
        )

    def has_provenance(self, revision_id: str) -> bool:
        record = self._records.get(revision_id)
        return record is not None and record._history is not None

    def copy_provenance(self, revision_id: str) -> ToolProvenanceSpec | None:
        """Copy a recipe for a reader that can edit its parameters."""
        return copy.deepcopy(description(self._records[revision_id]._history))

    def input_ids(self, revision_id: str) -> frozenset[str]:
        """Collect the recorded inputs without expanding the recipe."""
        return self._records[revision_id].input_ids()

    def input_producer(self, item: ScriptInput) -> ToolProvenanceSpec | None:
        """Read the recorded producer from this store or a portable input."""
        key = item.producer_revision_id
        if key is None:
            return item.parsed_provenance_spec()
        record = self.get(key)
        if record is None or record.provenance_spec is None:
            return None
        return record.provenance_spec.to_replay_spec()

    def walk_input_producers(
        self,
        inputs: Iterable[ScriptInput],
        *,
        stop_at_file: bool = False,
        skip_producer: Callable[[ScriptInput], bool] | None = None,
    ) -> Iterator[tuple[ScriptInput, ToolProvenanceSpec | None]]:
        """Yield inputs in depth-first order and expand each shared producer once."""
        visited: set[str] = set()
        for root in inputs:
            pending = [root]
            while pending:
                item = pending.pop()
                if skip_producer is not None and skip_producer(item):
                    yield item, None
                    continue
                revision = item.producer_revision_id
                if revision is not None:
                    if revision in visited:
                        yield item, None
                        continue
                    visited.add(revision)
                producer = self.input_producer(item)
                yield item, producer
                if producer is not None and (
                    not stop_at_file or producer.file_load_source is None
                ):
                    pending.extend(reversed(producer.replay_inputs))

    def resolve_input(self, item: ScriptInput) -> ScriptInput:
        """Look up one reference for a reader of legacy input specifications."""
        if not item.provenance_from_revision:
            return item
        spec = self.input_producer(item)
        return item.model_copy(
            update={
                "provenance_spec": None
                if spec is None
                else spec.model_dump(mode="json"),
                "provenance_from_revision": False,
            }
        )

    def _history_step(
        self, key: str
    ) -> tuple[tuple[Application, ...], str, _InputLabels] | None:
        graph = self._graph() if self._graph is not None else None
        if graph is None or (block := graph.history_block(key)) is None:
            return None
        steps, default = block
        if graph.has_display_filter(key):
            # The saved display description includes the source calculation.
            # Link that source once, keeping its output name and exact revision.
            return steps, self.output_name(steps[0].inputs[0][1]), ()
        record = self._records.get(key)
        if record is None:
            return steps, default, ()
        name = record.output_alias or default
        saved = record._history
        if not isinstance(saved, ToolProvenanceSpec):
            return steps, name, record.input_labels

        # When importing a script, the graph creates intermediate revisions
        # without separate records. Keep the full script for its named inputs
        # and inline sources. A saved description cannot extend a native group.
        _, parent = steps[0].inputs[0]
        if parent not in self._records:
            operations = saved.operations
            if len(operations) > len(steps) and all(
                operation.model_dump_json() == step.operation.model_dump_json()
                for operation, step in zip(
                    operations[-len(steps) :], steps, strict=True
                )
            ):
                return None
        has_selection = any(
            item.source_spec is not None for item in saved.replay_inputs
        )
        if has_selection and self._matching_inputs(steps, saved):
            return None
        return steps, name, record.input_labels

    @staticmethod
    def _matching_inputs(
        steps: tuple[Application, ...], saved: ToolProvenanceSpec
    ) -> dict[str, ScriptInput]:
        """Check a released description against the operations and their operands."""
        if (
            not steps
            or len(saved.steps) != len(steps)
            or any(
                recorded.operation.model_dump_json() != step.operation.model_dump_json()
                for recorded, step in zip(saved.steps, steps, strict=True)
            )
        ):
            return {}
        items = _script_inputs_by_slot(saved)
        if items.keys() != dict(steps[0].inputs).keys():
            return {}
        for origin, parent in steps[0].recorded_inputs():
            item = items[origin.slot]
            if (
                item.data_role != origin.role
                or item.node_uid != origin.entry_id
                or item.resolved_revision_id not in (None, parent)
            ):
                return {}
            if item.source_spec is not None:
                if (
                    item.follow_source
                    or item.node_uid is not None
                    or item.resolved_revision_id != parent
                ):
                    return {}
            elif item.revision_id != parent:
                return {}
        return items

    def record_script_inputs(
        self, document: GraphDocument, result: str, *, owner: str
    ) -> None:
        """Give the first calculation of a released script its named operands."""
        saved = self._records[result]._history
        if not isinstance(saved, ToolProvenanceSpec) or not saved.replay_inputs:
            return
        # A later crop or group has no record of the original inputs. Follow
        # the imported data edges back to the calculation that consumes them.
        key = result
        remaining = len(saved.steps)
        while steps := document.history_applications(key):
            remaining -= len(steps)
            if remaining <= 0:
                break
            key = steps[0].inputs[0][1]
        if remaining or not steps or key in self._records:
            return
        name = steps[-1].operation._recorded_output_name()
        if name is None:
            return
        prefix = saved.model_copy(
            update={"steps": saved.steps[: len(steps)], "active_name": name}
        )
        if not self._matching_inputs(steps, prefix):
            return
        if provenance_requires_code_trust(prefix):
            return
        # Refresh can use this same earlier step many times. It needs the
        # description but no extra copy of the original or selected array.
        self.add(
            revision_id=key,
            spec=prefix,
            source_owner_uid=owner,
            graph_owned=True,
            input_labels=_imported_input_labels(prefix),
        )

    def fixed_selections(
        self, key: str, *, window: ToolProvenanceSpec | None = None
    ) -> dict[str, ScriptInput]:
        """Read selected operands from their revision or the original signed row."""
        record = self._records.get(key)
        if record is None:
            return {}
        saved = record._history if record._history is not None else window
        if not isinstance(saved, ToolProvenanceSpec):
            return {}
        if not any(item.source_spec is not None for item in saved.replay_inputs):
            return {}
        graph = self._graph() if self._graph is not None else None
        if graph is None:
            return {}
        items = self._matching_inputs(graph._history_applications(key), saved)
        return {
            slot: item for slot, item in items.items() if item.source_spec is not None
        }

    def input_labels(self, key: str) -> _InputLabels:
        """Look up the recorded presentation without copying a description."""
        record = self._records.get(key)
        return () if record is None else record.input_labels

    def output_name(self, key: str) -> str:
        """Keep a caller's output name for the same recorded calculation."""
        if (step := self._history_step(key)) is not None:
            return step[1]
        record = self._records.get(key)
        if record is not None and (spec := record.provenance_spec) is not None:
            return spec.active_name or "derived"
        return "derived"

    def application_history(self, key: str) -> ToolProvenanceSpec | None:
        """Describe one step or complete group without expanding its input chain."""
        step = self._history_step(key)
        if step is None:
            return None
        applications, name, labels = step
        return self.describe_applications(applications, name, dict(labels))

    def describe_applications(
        self,
        applications: tuple[Application, ...],
        name: str,
        labels: Mapping[str, _InputLabel],
        *,
        selections: Mapping[str, ScriptInput] | None = None,
    ) -> ToolProvenanceSpec:
        """Use the same recorded edges for the history panel and saved descriptions."""
        graph = self._graph() if self._graph is not None else None

        def has_provenance(key: str) -> bool:
            return self.has_provenance(key) or (
                graph is not None and graph.history_output_name(key) is not None
            )

        return describe_applications(
            applications, name, labels, has_provenance, selections=selections
        )

    def history_producer(self, item: ScriptInput) -> ToolProvenanceSpec | None:
        """Keep portable inputs inline and follow local references by revision ID."""
        key = item.producer_revision_id
        if key is not None and (spec := self.application_history(key)) is not None:
            return spec
        return self.input_producer(item)

    def input_history(self, item: ScriptInput) -> ToolProvenanceSpec | None:
        return item.resolved_provenance_spec(self.history_producer)

    def recorded_history(self, roots: Mapping[str, str]) -> RecordedHistory:
        graph = self._graph() if self._graph is not None else None
        if graph is None:
            raise ValueError("The operation graph is unavailable")
        rows = graph.recorded_revisions(roots)
        names = {}
        for row in rows:
            labels = self.input_labels(row.revision_id)
            if labels:
                names[row.revision_id] = {
                    slot: label.name for slot, label in labels if label.name != slot
                }
        return RecordedHistory.capture(rows, roots, input_names=names)

    def portable_spec(
        self,
        spec: ToolProvenanceSpec,
        *,
        input_provenance_resolver: Callable[[ScriptInput], ToolProvenanceSpec | None]
        | None = None,
        recorded_inputs: dict[str, str] | None = None,
    ) -> ToolProvenanceSpec:
        """Include referenced producers for a consumer outside this revision store."""
        resolve = input_provenance_resolver or self.input_producer
        graph = self._graph() if self._graph is not None else None

        def expand(
            current: ToolProvenanceSpec, path: frozenset[str]
        ) -> ToolProvenanceSpec:
            if isinstance(current, RecordedSpec) and current.recording is not None:
                return current
            inputs = []
            for item in current.replay_inputs:
                revision = item.producer_revision_id
                if revision is not None and revision in path:
                    raise ValueError("Cycle in recorded input provenance")
                if (
                    revision is not None
                    and graph is not None
                    and graph.has_revision(revision)
                    and graph.revision(revision).producer is not None
                ):
                    name = self.output_name(revision)
                    if recorded_inputs is not None:
                        recorded_inputs[revision] = name
                        inputs.append(item)
                        continue
                    producer = self.recorded_history({revision: name}).as_spec()
                else:
                    producer = resolve(item)
                    if producer is not None:
                        producer = expand(
                            producer, path if revision is None else path | {revision}
                        )
                inputs.append(
                    item.model_copy(
                        update={
                            "provenance_from_revision": False,
                            "provenance_spec": None
                            if producer is None
                            else producer.model_dump(mode="json"),
                        }
                    )
                )
            return current.with_replay_inputs(inputs) if inputs else current

        return expand(spec, frozenset())

    def has_data(self, revision_id: str) -> bool:
        record = self._records.get(revision_id)
        return record is not None and record.checkpoint is not None

    def _display_graph(self, revision_id: str) -> ProvenanceGraph | None:
        graph = self._graph() if self._graph is not None else None
        if graph is not None and graph.can_replay_display(revision_id):
            return graph
        return None

    def can_resolve(self, revision_id: str) -> bool:
        return (
            self.has_data(revision_id) or self._display_graph(revision_id) is not None
        )

    def _captured_data(self, revision_id: str) -> xr.DataArray:
        record = self._records[revision_id]
        if record.checkpoint is None:
            raise ValueError(f"Revision {revision_id!r} has no data checkpoint")
        if revision_id not in self._data:
            source = typing.cast("_RevisionCheckpointSource", record.checkpoint.source)
            data = source.read_data()
            self._data[revision_id] = data.copy(deep=True)
        return self._data[revision_id]

    def resolve_data(self, revision_id: str) -> xr.DataArray:
        if not self.has_data(revision_id):
            graph = self._display_graph(revision_id)
            if graph is not None:
                return graph.data(revision_id)
        return self._captured_data(revision_id).copy(deep=True)

    def _checkpoint_data_for_save(self, revision_id: str) -> xr.DataArray:
        """Borrow captured values with private metadata for immutable serialization.

        The returned wrapper owns a reference to the captured arrays, so removing
        or rebinding the revision cannot invalidate a pending save. The save path
        must only read array values. Mutable replay consumers use ``resolve_data``.
        Saved revision groups can be copied directly. A legacy ImageTool group
        needs conversion to the revision format on the first save.
        """
        checkpoint = self._records[revision_id].checkpoint
        if checkpoint is None:
            raise ValueError(f"Revision {revision_id!r} has no data checkpoint")
        if checkpoint.source is not None and checkpoint.source.is_revision_group:
            raise ValueError("File-backed checkpoints must use their saved group")
        return _copy_checkpoint_metadata(self._captured_data(revision_id))

    def _reachable_ids(self, revision_ids: Iterable[str]) -> set[str]:
        pending = list(revision_ids)
        visited: set[str] = set()
        while pending:
            revision_id = pending.pop()
            if revision_id in visited:
                continue
            record = self._records.get(revision_id)
            if record is None:
                # Keep unavailable references in recipes and named input metadata.
                # Their missing checkpoints cannot block retention of known data.
                continue
            visited.add(revision_id)
            if record.primary_revision_id is not None:
                pending.append(record.primary_revision_id)
            pending.extend(record.input_ids())
        return visited

    def reachable(self, revision_ids: Iterable[str]) -> tuple[_ProvenanceRevision, ...]:
        return tuple(
            self._records[revision_id].snapshot()
            for revision_id in sorted(self._reachable_ids(revision_ids))
        )

    def copy(self) -> _ProvenanceRevisionStore:
        result = _ProvenanceRevisionStore()
        result._records = dict(self._records)
        result._data = dict(self._data)
        return result

    def stage(self) -> _ProvenanceRevisionStore:
        return _ProvenanceRevisionStore()

    def merge(self, staged: _ProvenanceRevisionStore) -> None:
        conflicts = self.revision_ids & staged.revision_ids
        if conflicts:
            raise ValueError(
                f"Provenance revisions already exist: {', '.join(sorted(conflicts))}"
            )
        self._records.update(staged._records)
        self._data.update(staged._data)

    def bind_checkpoint_source(
        self,
        revision_id: str,
        source: _RevisionCheckpointSource,
        *,
        restore: bool = False,
    ) -> None:
        record = self._records[revision_id]
        if record.checkpoint is None and not restore:
            raise ValueError("Cannot bind a revision without a data checkpoint")
        self._records[revision_id] = replace(
            record,
            checkpoint=_RevisionCheckpoint(source),
        )
        self._data.pop(revision_id, None)

    def discard_unreachable(self, revision_ids: Iterable[str]) -> None:
        roots = set(revision_ids) | self.retained_roots
        retained = self._reachable_ids(roots)
        checkpoints = self.checkpoint_revision_ids(roots)
        self._records = {
            key: record if key in checkpoints else replace(record, checkpoint=None)
            for key, record in self._records.items()
            if key in retained
        }
        self._data = {
            key: data for key, data in self._data.items() if key in checkpoints
        }

        self._graph_owned.intersection_update(self._records)

    def checkpoint_revision_ids(self, revision_ids: Iterable[str]) -> frozenset[str]:
        """Retain exact replay inputs and operation states, not superseded refreshes.

        A refresh keeps its ancestry metadata. Its previous payload is only needed
        when another owner references it. Operation boundaries still retain the
        prior checkpoint so that restoring an earlier step needs no replay.
        Temporary retention protects the complete history for rollback and import.
        """
        pending = [(revision_id, True) for revision_id in revision_ids]
        pending.extend((key, True) for key in self._reachable_ids(self.retained_roots))
        visited: set[tuple[str, bool]] = set()
        checkpoints: set[str] = set()
        while pending:
            revision_id, required = pending.pop()
            if (revision_id, required) in visited:
                continue
            visited.add((revision_id, required))
            record = self._records.get(revision_id)
            if record is None:
                continue
            if required:
                checkpoints.add(revision_id)
                pending.extend((dependency, True) for dependency in record.input_ids())
            if record.primary_revision_id is not None:
                pending.append(
                    (record.primary_revision_id, record.primary_checkpoint_required)
                )
        return frozenset(checkpoints)

    def normalize_provenance(
        self,
        spec: ToolProvenanceSpec | None,
        *,
        replay_source_revision_id: str | None = None,
    ) -> ToolProvenanceSpec | None:
        if spec is None or (
            isinstance(spec, RecordedSpec) and spec.recording is not None
        ):
            return spec
        inputs = []
        for item in spec.replay_inputs:
            normalized = self.normalize_input(item)
            if item.node_uid is None and item.node_snapshot_token is not None:
                normalized = normalized.model_copy(
                    update={
                        "node_snapshot_token": None,
                        "follow_source": False,
                        "revision_id": normalized.revision_id
                        or replay_source_revision_id,
                    }
                )
            inputs.append(normalized)
        if replay_source_revision_id is not None and spec.kind in {
            "full_data",
            "public_data",
            "selection",
        }:
            if spec.is_live_source:
                steps = ReplayStep.from_source_spec(spec)
            else:
                source_start = ToolProvenanceSpec(kind=spec.kind)
                policy: typing.Literal["current", "restored"] = (
                    "current" if spec.kind == "full_data" else "restored"
                )
                steps = (
                    *ReplayStep.from_source_spec(source_start),
                    *(
                        ReplayStep(
                            operation=operation,
                            input_policy=policy if operation.live_applicable else None,
                            context_names=(
                                ("data", "derived", "parent_data")
                                if isinstance(operation, ScriptCodeOperation)
                                else ()
                            ),
                        )
                        for operation in spec.operations
                    ),
                )
            return ToolProvenanceSpec.model_validate(
                {
                    "kind": "script",
                    "start_label": "Saved",
                    "active_name": "derived" if steps else "data",
                    "root_input": ScriptInput(
                        name="data",
                        label="Saved",
                        revision_id=replay_source_revision_id,
                        follow_source=False,
                    ),
                    "steps": steps,
                }
            )
        if (
            replay_source_revision_id is not None
            and spec.kind == "script"
            and not inputs
        ):
            inputs.extend(
                ScriptInput(
                    name=name,
                    label="Saved",
                    revision_id=replay_source_revision_id,
                    follow_source=False,
                )
                for name in script_replay_source_input_names(spec)
            )
        return spec.with_replay_inputs(inputs)
