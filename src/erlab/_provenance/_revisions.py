"""Immutable data and recipe revisions independent of managed windows."""

from __future__ import annotations

import copy
import itertools
import json
import typing
import uuid
import weakref
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace

import xarray as xr

from erlab._provenance import Application, FileLoad
from erlab._provenance._checkpoint import (
    FileVersion,
    _copy_checkpoint_metadata,
    _with_checkpoint_chunks,
    checkpoint_data,
    has_deferred_variables,
    same_input,
)
from erlab._provenance._document import RecordedHistory, SelectedSteps
from erlab._provenance._files import _describe_file_load
from erlab._provenance._graph import (
    CheckpointInputs,
    CheckpointLink,
    CheckpointReader,
    is_unary_group,
)
from erlab._provenance._model import (
    FileLoadSource,
    ReplayStep,
    ScriptInput,
    ToolProvenanceSpec,
    _direct_replay_source_name,
    _normalize_legacy_script_input,
    compose_full_provenance,
    full_data,
    operation_group_range,
    parse_tool_provenance_spec,
    recipe,
    script,
    strip_partial_operation_groups,
)
from erlab._provenance._operations import (
    AssignAttrsOperation,
    AssignScalarCoordOperation,
    ScriptCodeOperation,
)
from erlab._provenance._records import iter_script_input_bindings
from erlab._provenance._trust import (
    provenance_requires_code_trust,
    remap_script_input_provenance,
    script_replay_source_input_names,
)

if typing.TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Hashable,
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )

    from erlab._provenance import ProvenanceGraph
    from erlab._provenance._model import (
        ToolProvenanceOperation,
        _ProvenanceDisplayRow,
        _ProvenanceStepRef,
    )
    from erlab._provenance._records import WatchedInput
    from erlab._provenance._replay import SelectedProvenanceScope


class _InputLabel(typing.NamedTuple):
    """Presentation of a recorded input. The graph owns its identity and role."""

    name: str
    label: str
    snapshot: str | None


_InputLabels: typing.TypeAlias = tuple[tuple[str, _InputLabel], ...]


def application_inputs(
    application: Application, labels: _InputLabels
) -> tuple[ScriptInput, ...]:
    """Name the ordered operands of this application."""
    names = dict(labels)
    inputs = []
    for origin, parent in application.recorded_inputs():
        slot = origin.slot
        label = names.get(slot) or _InputLabel(slot, slot, None)
        item = ScriptInput(
            name=label.name,
            label=label.label,
            node_uid=origin.entry_id,
            node_snapshot_token=label.snapshot,
            revision_id=parent,
            resolved_revision_id=parent,
            follow_source=origin.entry_id is not None,
            data_role=origin.role,
        )
        inputs.append(item)
    return tuple(inputs)


def describe_applications(
    applications: tuple[Application, ...],
    name: str,
    labels: _InputLabels,
) -> ToolProvenanceSpec:
    """Adapt one recorded block for a public script reader."""
    application = applications[0]
    inputs = application_inputs(application, labels)
    bindings = {
        slot: item.name
        for (slot, _), item in zip(application.inputs[1:], inputs[1:], strict=True)
    }
    return recipe(
        ReplayStep(
            operation=application.operation,
            input_bindings=bindings,
        ),
        *(ReplayStep(operation=member.operation) for member in applications[1:]),
        start_label=applications[-1].operation.derivation_label(),
        active_name=name,
        script_inputs=inputs,
        primary_input=inputs[0].name,
    )


@dataclass(frozen=True)
class _RevisionCheckpointSource:
    file_path: str
    group_path: str
    reader: Callable[[str, str, bool], xr.DataArray]
    ownership: object | None = None
    is_revision_group: bool = True
    # Released checkpoints have no calculation layout. A hard link or
    # Save As preserves the original physical object, including this omission.
    legacy_layout: bool = False
    in_memory: bool = False

    def read_data(self, *, load_data: bool = False) -> xr.DataArray:
        data = self.reader(self.file_path, self.group_path, load_data or self.in_memory)
        if self.in_memory and data.chunks is not None:
            # A hidden memory window can share its checkpoint with a deferred
            # reader. Do not expose the reader's chunks to an operation.
            return data.compute()
        return data


@dataclass(frozen=True)
class _RevisionCheckpoint:
    source: _RevisionCheckpointSource | None = None
    # A migrated checkpoint can reuse this exact immutable ImageTool payload
    # if the save also keeps it. The captured data remain the fallback.
    matching_payload: tuple[str, str] | None = None


@dataclass(frozen=True)
class _ProvenanceRevision:
    revision_id: str
    # Only independently authored programs or unconverted checkpoints carry a spec.
    provenance_spec: ToolProvenanceSpec | None
    primary_revision_id: str | None = None
    source_owner_uid: str | None = None
    checkpoint: _RevisionCheckpoint | None = None
    primary_checkpoint_required: bool = True
    output_alias: str | None = None
    input_labels: _InputLabels = ()
    # Only a recaptured script outside the graph needs to name its original owner.
    program_id: str | None = None

    def without_history(self) -> _ProvenanceRevision:
        """Only the graph names the inputs of a recovered calculation."""
        if (
            self.provenance_spec is None
            and self.primary_revision_id is None
            and self.primary_checkpoint_required
        ):
            return self
        return replace(
            self,
            provenance_spec=None,
            program_id=None,
            primary_revision_id=None,
            primary_checkpoint_required=True,
        )

    def snapshot(self) -> _ProvenanceRevision:
        """Isolate the mutable arguments in a script owned by this checkpoint."""
        if self.provenance_spec is None:
            return self
        return replace(self, provenance_spec=copy.deepcopy(self.provenance_spec))

    def input_ids(self) -> frozenset[str]:
        return _spec_revision_ids(self.provenance_spec)

    @property
    def checkpoint_object_id(self) -> str:
        return f"revision-{self.revision_id}"


@dataclass(frozen=True)
class _BoundProvenanceRevision:
    """A shared checkpoint with the recipe bound to one owning reference."""

    revision: _ProvenanceRevision
    provenance_spec: ToolProvenanceSpec | None
    pinned_input: ScriptInput | None = None

    @property
    def restore_program(self) -> ToolProvenanceSpec:
        if self.pinned_input is None:
            return self.provenance_spec or full_data()
        return script(
            start_label="Use saved input",
            active_name=self.pinned_input.name,
            root_input=ScriptInput(
                name=self.pinned_input.name,
                label=self.pinned_input.label,
                revision_id=self.revision_id,
                follow_source=False,
            ),
        )

    @property
    def revision_id(self) -> str:
        return self.revision.revision_id


def _spec_revision_ids(spec: ToolProvenanceSpec | None) -> frozenset[str]:
    if spec is None or spec._recording is not None:
        return frozenset()
    ids = _script_input_revision_ids(spec.replay_inputs)
    if spec.recorded_inputs is not None:
        return ids.difference(spec.recorded_inputs.roots)
    return ids


def _remap_provenance_revision_ids(
    spec: ToolProvenanceSpec, revision_ids: Mapping[str, str]
) -> ToolProvenanceSpec:
    """Retarget captured inputs without changing their recipes or live bindings."""
    if not revision_ids or not any(
        key in revision_ids for key in _spec_revision_ids(spec)
    ):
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


def _has_inline_inputs(spec: Mapping[str, typing.Any]) -> bool:
    """Read the child links without parsing a file's loader arguments."""
    return bool(spec.get("script_inputs") or spec.get("root_input"))


def _script_input_revision_ids(inputs: Iterable[ScriptInput]) -> frozenset[str]:
    ids: set[str] = set()
    pending = list(inputs)
    while pending:
        item = pending.pop()
        if item.revision_id is not None:
            ids.add(item.revision_id)
        if item.resolved_revision_id is not None:
            ids.add(item.resolved_revision_id)
        nested = item.provenance_spec
        if (
            not nested
            or nested.get("kind") == "recorded"
            or not _has_inline_inputs(nested)
        ):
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
    if default == spec.active_name:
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
    labels = []
    for slot, item in _script_inputs_by_slot(spec).items():
        label = _InputLabel(item.name, item.label, item.node_snapshot_token)
        if label != (slot, slot, None):
            labels.append((slot, label))
    return tuple(labels)


class _ProvenanceRevisionStore:
    def __init__(self) -> None:
        self._records: dict[str, _ProvenanceRevision] = {}
        self.generation = 0
        self._data: dict[str, xr.DataArray] = {}
        self._graph_owned: set[str] = set()
        self._graph: weakref.ReferenceType[ProvenanceGraph] | None = None
        self._retained_roots: dict[object, set[str]] = {}

    def __contains__(self, revision_id: object) -> bool:
        return revision_id in self._records

    def _set_record(self, record: _ProvenanceRevision) -> None:
        """Track record changes independently of reads that populate the data cache."""
        self._records[record.revision_id] = record
        self.generation += 1

    def bind_graph(self, graph: ProvenanceGraph) -> None:
        # A pending save or a release callback can outlive the Manager.
        self._graph = weakref.ref(graph)

    @property
    def graph(self) -> ProvenanceGraph | None:
        return self._graph() if self._graph is not None else None

    def use_graph_history(self, key: str) -> None:
        """Release the original description when the graph accepts an application."""
        record = self._records.get(key)
        if record is None:
            return
        self._graph_owned.add(key)
        graph = self.graph
        if graph is not None and graph.has_producer(key):
            self._set_record(record.without_history())

    def add(
        self,
        data: xr.DataArray | None = None,
        spec: ToolProvenanceSpec | None = None,
        *,
        primary_revision_id: str | None = None,
        source_owner_uid: str | None = None,
        revision_id: str | None = None,
        source: _RevisionCheckpointSource | None = None,
        matching_payload: tuple[str, str] | None = None,
        primary_checkpoint_required: bool = True,
        backing: FileVersion | None = None,
        graph_owned: bool = False,
        output_alias: str | None = None,
        input_labels: _InputLabels = (),
        program_id: str | None = None,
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
        checkpoint = None
        protected = None
        if data is not None:
            protected = checkpoint_data(data, backing=backing)
        if data is not None or source is not None:
            checkpoint = _RevisionCheckpoint(source, matching_payload)
        record = _ProvenanceRevision(
            revision_id=revision_id,
            provenance_spec=owned_spec,
            primary_revision_id=primary_revision_id,
            source_owner_uid=source_owner_uid,
            checkpoint=checkpoint,
            primary_checkpoint_required=primary_checkpoint_required,
            output_alias=output_alias,
            input_labels=input_labels,
            program_id=program_id,
        )
        self._set_record(record)
        if protected is not None:
            self._data[revision_id] = protected
        if graph_owned:
            self._graph_owned.add(revision_id)
        return revision_id

    def owner(self, revision_id: str) -> str | None:
        return self._records[revision_id].source_owner_uid

    def program_owner(self, revision_id: str) -> str:
        """Identify the script independently of the array it last produced."""
        graph = self.graph
        if graph is not None and graph.has_revision(revision_id):
            return graph.producer_id(revision_id)
        return self._records[revision_id].program_id or revision_id

    def is_graph_owned(self, revision_id: str) -> bool:
        return revision_id in self._graph_owned

    def checkpoint_for_owner(
        self,
        revision_id: str,
        *,
        owner: str,
        provenance_spec: ToolProvenanceSpec | None = None,
    ) -> str:
        """Keep the original owner's revision and share its values with other owners."""
        record = self._records[revision_id]
        if record.checkpoint is None:
            raise ValueError("Cannot share a revision without a checkpoint")
        if provenance_spec is not None:
            # Imported copies can bind the same calculation to different scans.
            record = replace(
                record, provenance_spec=provenance_spec.model_copy(deep=True)
            )
        elif record.source_owner_uid == owner:
            return revision_id
        key = uuid.uuid4().hex
        self._set_record(
            replace(record, revision_id=key, source_owner_uid=owner, program_id=None)
        )
        if revision_id in self._data:
            self._data[key] = self._data[revision_id]
        return key

    def checkpoint_inputs(
        self, key: str, graph_revisions: Collection[str]
    ) -> CheckpointInputs:
        """Retain the recorded operands and the checkpoint needed for Revert."""
        record = self._records.get(key)
        if record is None:
            return CheckpointInputs()
        inputs = record.input_ids()
        if (
            record.primary_checkpoint_required
            and record.primary_revision_id is not None
        ):
            inputs = inputs.union((record.primary_revision_id,))
        spec = record.provenance_spec
        if spec is None or (not spec.replay_inputs and spec.file_load_source is None):
            return CheckpointInputs(inputs)

        def producer(item: ScriptInput) -> ToolProvenanceSpec | None:
            # On reopen the graph is still staged. Its calculations remain
            # separate steps even when the store also has their scripts.
            if item.producer_revision_id in graph_revisions:
                return None
            return self.input_producer(item)

        # A pin and a live operand can name the same revision. The set
        # of retained arrays cannot distinguish these two slots.
        links: list[CheckpointLink] = []
        fixed = False
        for item, source in iter_script_input_bindings(
            spec.replay_inputs, input_provenance_resolver=producer
        ):
            if source is None:
                fixed = True
            else:
                links.append(
                    CheckpointLink(
                        item.name,
                        source,
                        item.revision_id,
                        item.node_snapshot_token if item.revision_id is None else None,
                    )
                )
        return CheckpointInputs(
            inputs,
            tuple(links),
            has_unbound_inputs=fixed,
            # A file and its selected variables share a single replay plan.
            # Only a calculation with inputs needs a separate graph binding.
            read=self._captured_data
            if spec.replay_inputs and record.checkpoint is not None
            else None,
            program_id=record.program_id,
        )

    def retain_inputs(self, owner: object, roots: Collection[str]) -> None:
        """Let the graph retain the native values read by this binding."""
        graph = self.graph
        if graph is None:
            return
        graph.retain_inputs(owner, roots)
        for key in roots:
            if (
                key in self._records
                and not self.has_data(key)
                and graph.has_revision(key)
            ):
                self.attach_checkpoint(key, graph.checkpoint_snapshot(key))

    def release_graph_result(self, revision_id: str) -> None:
        if revision_id in self._graph_owned:
            self.discard_unpublished(revision_id)

    def release_checkpoint(self, revision_id: str) -> None:
        """Release replayable values when the last reader stops using them."""
        if self.has_data(revision_id):
            self._set_record(replace(self._records[revision_id], checkpoint=None))
            self._data.pop(revision_id, None)

    def discard_unpublished(self, revision_id: str) -> None:
        """Release a candidate after its installation was cancelled or failed."""
        self.generation += 1
        self._graph_owned.discard(revision_id)
        self._records.pop(revision_id, None)
        self._data.pop(revision_id, None)

    def adopt_result(
        self,
        revision_id: str,
        protected: xr.DataArray | None,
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
        if protected is not None:
            self.attach_checkpoint(revision_id, protected)

    def attach_checkpoint(self, revision_id: str, protected: xr.DataArray) -> None:
        if self.has_data(revision_id):
            return
        self._set_record(
            replace(self._records[revision_id], checkpoint=_RevisionCheckpoint())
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
        self.attach_checkpoint(revision_id, protected)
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
            with ExitStack() as readers:
                graph = self.graph
                if graph is not None:
                    for key in roots:
                        if graph.has_revision(key):
                            readers.enter_context(graph.retain(key, checkpoint=True))
                yield roots
        finally:
            del self._retained_roots[token]

    def get(self, revision_id: str) -> _ProvenanceRevision | None:
        """Return stored checkpoint metadata without describing a graph operation."""
        record = self._records.get(revision_id)
        return None if record is None else record.snapshot()

    def fork_sources(self, keys: Iterable[str]) -> dict[str, _ProvenanceRevision]:
        """Get the metadata to copy. Virtual steps exist only in the graph."""
        return {key: self._records[key] for key in keys if key in self._records}

    @contextmanager
    def normalize_provenance_revisions(
        self,
        remap: Callable[[ToolProvenanceSpec], ToolProvenanceSpec],
        *,
        roots: Iterable[str],
        source_owner_uids: Mapping[str, str] | None = None,
        fork_revisions: Mapping[str, _ProvenanceRevision] | None = None,
        graph_revisions: Collection[str] = (),
    ) -> Iterator[Mapping[str, str]]:
        """Publish normalized revisions and their dependents under new identities."""
        # Imported graph entries are bound only after this remap. Their
        # recorded inputs cannot depend on a window's current revision cache.
        forks = fork_revisions or {}
        keys = self._reachable_ids(itertools.chain(roots, graph_revisions), forks=forks)
        records = {key: forks.get(key, self._records[key]) for key in keys}
        normalized = {
            key: None
            if record.provenance_spec is None
            else remap(record.provenance_spec)
            for key, record in records.items()
        }
        changed = {
            key
            for key, record in records.items()
            if key in forks or record.provenance_spec != normalized[key]
        }
        if source_owner_uids:
            for key in keys.intersection(graph_revisions):
                owner = records[key].source_owner_uid
                if owner is not None and source_owner_uids.get(owner, owner) != owner:
                    changed.add(key)
        dependents: dict[str, set[str]] = {}
        for revision_id, record in records.items():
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
            previous = records[previous_id]
            spec = normalized[previous_id]
            staged._records[revision_id] = replace(
                previous,
                revision_id=revision_id,
                program_id=None,
                source_owner_uid=(
                    previous.source_owner_uid
                    if source_owner_uids is None or previous.source_owner_uid is None
                    else source_owner_uids.get(
                        previous.source_owner_uid, previous.source_owner_uid
                    )
                ),
                provenance_spec=(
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
        return _BoundProvenanceRevision(record, copy.deepcopy(provenance_spec))

    def selected_steps(
        self,
        rows: Sequence[
            tuple[
                tuple[int, ...], str, _ProvenanceDisplayRow, ToolProvenanceSpec | None
            ]
        ],
        *,
        portable: bool,
        choose: Callable[[tuple[str, ...]], str | None] | None = None,
    ) -> SelectedSteps | list[SelectedProvenanceScope]:
        """Cut the recorded graph once for both Python and Paste."""
        from erlab._provenance._replay import ReplayGraphError

        graph = self.graph
        native = [row for _, _, row, _ in rows if row.block_revision is not None]
        programs = [item for item in rows if item[2].block_revision is None]
        if not native:
            return self._program_selection(programs, portable, choose)
        if graph is None:
            raise ReplayGraphError("The recorded calculation is unavailable.")

        # A program can end at any input of the native selection. Attach
        # its selected rows at that use, before walking the recorded edges.
        prefixes = {}
        while programs:
            first = min(programs, key=lambda item: len(item[2].script_input_path))
            path = first[2].script_input_path
            branch = [
                item
                for item in programs
                if item[2].script_input_path[: len(path)] == path
            ]
            programs = [
                item
                for item in programs
                if item[2].script_input_path[: len(path)] != path
            ]
            part = self._program_selection(branch, portable, choose)
            if not part:
                return []
            key = branch[-1][2].revision_id
            if not isinstance(part, SelectedSteps) or key is None:
                raise ReplayGraphError(
                    "Select connected steps that produce one result."
                )
            prefixes[path, key] = part
        try:
            return SelectedSteps.capture(
                graph,
                (
                    (
                        typing.cast("str", row.block_revision),
                        typing.cast("int", ref.operation_index),
                        row.script_input_path,
                    )
                    for row in native
                    if (ref := row.replay_ref) is not None
                ),
                prefixes=prefixes,
                output_name=self.output_name,
                input_names=lambda key: {
                    slot: label.name for slot, label in self.input_labels(key)
                },
                portable=self.recorded_history if portable else None,
            )
        except (ValueError, KeyError) as exc:
            raise ReplayGraphError(str(exc)) from exc

    def _program_selection(
        self,
        rows: Sequence[
            tuple[
                tuple[int, ...], str, _ProvenanceDisplayRow, ToolProvenanceSpec | None
            ]
        ],
        portable: bool,
        choose: Callable[[tuple[str, ...]], str | None] | None,
    ) -> SelectedSteps | list[SelectedProvenanceScope]:
        from erlab._provenance._replay import ReplayGraphError

        selected: list[
            tuple[str, ToolProvenanceSpec, _ProvenanceDisplayRow, ReplayStep]
        ] = []
        selected_refs: dict[
            tuple[str, str, tuple[int, ...], _ProvenanceStepRef, str | None],
            ToolProvenanceSpec,
        ] = {}
        # Fragments of authored code keep their order in the program. Insert
        # each nested input immediately before the step that consumes it.
        for _, uid, row, spec in sorted(
            rows, key=lambda item: (*item[0], float("inf"))
        ):
            ref = typing.cast("_ProvenanceStepRef", row.replay_ref)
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
            )
            if identity in selected_refs:
                if selected_refs[identity] != spec:
                    raise ReplayGraphError(
                        "Selected rows refer to different provenance scopes"
                    )
                continue
            selected_refs[identity] = spec
            step = (
                spec.steps[typing.cast("int", ref.operation_index)]
                if spec.kind in {"script", "file"}
                else ReplayStep(operation=operation)
            )
            selected.append((uid, spec, row, step))
        scopes = self._program_scopes(selected, choose)
        if not scopes:
            return []
        if any(
            scope.input_scopes.get(scope.spec.replay_primary_input or "") != i - 1
            for i, scope in enumerate(scopes)
            if i
        ):
            # Several independent notebook results have no single Paste target.
            return scopes
        try:
            return SelectedSteps.from_scopes(
                tuple(
                    scope._replace(spec=self.portable_spec(scope.spec))
                    if portable
                    else scope
                    for scope in scopes
                )
            )
        except (KeyError, ValueError) as error:
            raise ReplayGraphError(str(error)) from error

    def _program_scopes(
        self,
        program_steps: Sequence[
            tuple[str, ToolProvenanceSpec, _ProvenanceDisplayRow, ReplayStep]
        ],
        choose: Callable[[tuple[str, ...]], str | None] | None,
    ) -> list[SelectedProvenanceScope]:
        """Connect the selected groups of an external or released program."""
        from erlab._provenance._replay import (
            ReplayGraphError,
            SelectedProvenanceScope,
            selected_steps_spec,
        )

        groups = [
            tuple(group)
            for _key, group in itertools.groupby(
                program_steps,
                key=lambda entry: (
                    entry[0],
                    entry[2].scope,
                    entry[2].script_input_path,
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
            if not prefix.operations and not prefix.seed_code and spec.replay_inputs:
                source_name = (
                    spec._released_primary_input()
                    if spec.image_output
                    else spec.replay_primary_input
                )
                if source_name is None:
                    names = tuple(
                        dict.fromkeys(
                            n
                            for _, _, _, step in rows
                            for n in spec._step_input_names(step)
                        )
                    )
                    if len(names) == 1:
                        source_name = names[0]
                    elif names and (
                        choose is None or (source_name := choose(names)) is None
                    ):
                        return []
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
            last = rows[-1][2]
            selected_spec = selected_steps_spec(
                tuple(
                    entry[3].model_copy(update={"operation": operation})
                    for entry, operation in zip(rows, operations, strict=True)
                ),
                input_name=input_name,
                output_name=output_name,
                input_alias=prefix.active_name
                if source_name is not None and prefix.seed_code
                else None,
                script_inputs=spec.replay_inputs,
                image_output=last.revision_id is not None
                or (
                    (spec.image_output or not last.script_input_path)
                    and last.replay_ref is not None
                    and last.replay_ref.operation_index == len(spec.operations) - 1
                ),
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
                        current = self.input_history(item)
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

    def history_owner(
        self, root: ToolProvenanceSpec | None, path: tuple[int, ...]
    ) -> ScriptInput | None:
        """Follow a nested source only when each parent follows it."""
        if root is None or not path:
            return None
        parent = root
        follow_source = True
        for depth, index in enumerate(path):
            if not 0 <= index < len(parent.replay_inputs):
                return None
            owner = parent.replay_inputs[index]
            follow_source = follow_source and owner.follow_source
            if depth == len(path) - 1:
                return owner.model_copy(update={"follow_source": follow_source})
            nested = self.input_history(owner)
            if nested is None:
                return None
            parent = nested
        return None  # pragma: no cover - an empty path returns above.

    def history_at(
        self, root: ToolProvenanceSpec | None, path: tuple[int, ...]
    ) -> ToolProvenanceSpec | None:
        """Read a nested program from its recorded input."""
        if not path:
            return root
        item = self.history_owner(root, path)
        return None if item is None else self.input_history(item)

    def replace_history(
        self,
        spec: ToolProvenanceSpec,
        path: tuple[int, ...],
        replacement: ToolProvenanceSpec,
    ) -> ToolProvenanceSpec:
        """Detach only the edited path. Keep all other recorded inputs intact."""
        parents = []
        for index in path:
            if not 0 <= index < len(spec.replay_inputs):
                raise IndexError("Script input provenance path is not available")
            parents.append((spec, index))
            nested = self.input_history(spec.replay_inputs[index])
            if nested is None:
                raise RuntimeError("Script input does not have replayable provenance")
            spec = nested
        for parent, index in reversed(parents):
            inputs = list(parent.replay_inputs)
            inputs[index] = inputs[index].model_copy(
                update={
                    "node_uid": None,
                    "node_snapshot_token": None,
                    "revision_id": None,
                    "resolved_revision_id": None,
                    "source_spec": None,
                    "fallback_role": "raw",
                    "provenance_spec": replacement.model_dump(mode="json"),
                }
            )
            replacement = parent.with_replay_inputs(inputs)
        return replacement

    def _for_restore(
        self, recorded: _BoundProvenanceRevision, owner: ScriptInput | None
    ) -> _BoundProvenanceRevision:
        spec = recorded.provenance_spec
        pinned_recipe = (
            spec is not None
            and spec.kind == "script"
            and spec.seed_code is None
            and spec.file_load_source is None
            and bool(spec.replay_inputs)
            and all(
                not item.follow_source
                and item.revision_id is not None
                and self.has_data(item.revision_id)
                and (
                    item.source_spec is None
                    or (
                        item.resolved_revision_id is not None
                        and self.has_data(item.resolved_revision_id)
                    )
                )
                for item in spec.replay_inputs
            )
        )
        if owner is not None and not owner.follow_source and not pinned_recipe:
            return replace(recorded, pinned_input=owner)
        return recorded

    def history_revision(
        self,
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        key: str | None,
        current: str | None,
        owner: ScriptInput | None,
    ) -> _BoundProvenanceRevision | None:
        """Match the selected step to a saved value in this input's history."""
        try:
            if ref.kind == "script_input":
                index = ref.script_input_index
                if index is None:
                    return None
                candidate = self.input_history(spec.replay_inputs[index])
            else:
                candidate = spec._prefix_through_ref(ref)
            if key is not None and self.has_data(key):
                return self._for_restore(self.bind(key, candidate), owner)
        except (IndexError, ValueError):
            return None
        if candidate is None or ref.kind == "script_input":
            return None
        pending = [current]
        if owner is not None:
            pending.extend((owner.revision_id, owner.resolved_revision_id))
        visited: set[str] = set()
        while pending:
            revision_id = pending.pop()
            if revision_id is None or revision_id in visited:
                continue
            visited.add(revision_id)
            record = self.get(revision_id)
            if record is None:
                continue
            if self.has_data(revision_id):
                bound_spec: ToolProvenanceSpec | None = candidate
                if (
                    record.provenance_spec is None
                    and candidate.kind in {"full_data", "public_data", "selection"}
                    and not candidate.operations
                ):
                    bound_spec = None
                try:
                    return self._for_restore(self.bind(revision_id, bound_spec), owner)
                except ValueError:
                    pass
            pending.append(record.primary_revision_id)
        return None

    def restore_selection(
        self,
        candidate: ToolProvenanceSpec,
        owner: ScriptInput | None,
    ) -> tuple[ToolProvenanceSpec, _BoundProvenanceRevision | None]:
        """Keep the exact recorded input when reverting inside a selection."""
        if owner is None or owner.revision_id is None:
            return candidate, None
        source = owner.parsed_source_spec()
        graph = self.graph
        if source is None or not (
            self.has_data(owner.revision_id)
            or (
                graph is not None
                and graph.has_revision(owner.revision_id)
                and graph.has_independent_checkpoint(owner.revision_id)
            )
        ):
            return candidate, None
        raw_input = owner.model_copy(
            update={
                "source_spec": None,
                "resolved_revision_id": None,
                "fallback_role": "raw",
                "provenance_spec": None,
            }
        )
        # Compare the selection with the history shown in the editor. A native
        # scan has no second program in the checkpoint self.
        raw = (
            owner.parsed_provenance_spec()
            if owner.fallback_role == "raw" and owner.provenance_spec is not None
            else self.input_history(raw_input)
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
            return restored, self.bind(
                owner.revision_id,
                None if self.has_native_producer(owner.revision_id) else raw,
            )
        return candidate, None

    def normalize_input(self, item: ScriptInput) -> ScriptInput:
        """Normalize a released input and its nested fallback."""
        item = _normalize_legacy_script_input(item)
        normalized = self.normalize_provenance(item.parsed_provenance_spec())
        payload = None if normalized is None else normalized.model_dump(mode="json")
        # Preserve the field order of an already current input. Rewriting each
        # nested file description would invalidate its owner's code inspection.
        if payload == item.provenance_spec:
            return item.model_copy(deep=True)
        return item.model_copy(update={"provenance_spec": payload}, deep=True)

    def watched_input(self, key: str) -> WatchedInput | None:
        """Resolve a notebook reference only for the matching live frame."""
        return self.graph.watched_input(key) if self.graph is not None else None

    def has_native_producer(self, revision_id: str) -> bool:
        graph = self.graph
        return graph is not None and graph.has_producer(revision_id)

    def has_provenance(self, revision_id: str) -> bool:
        if self.has_native_producer(revision_id):
            return True
        record = self._records.get(revision_id)
        return record is not None and record.provenance_spec is not None

    def copy_provenance(self, revision_id: str) -> ToolProvenanceSpec | None:
        """Give a public reader an isolated description of the accepted calculation."""
        graph = self.graph
        if graph is not None and graph.has_producer(revision_id):
            return self.recorded_spec(revision_id)
        record = self._records.get(revision_id)
        return None if record is None else copy.deepcopy(record.provenance_spec)

    def input_ids(self, revision_id: str) -> frozenset[str]:
        graph = self.graph
        if graph is not None and (inputs := graph.history_inputs(revision_id)):
            return frozenset(key for _, key in inputs)
        return self._records[revision_id].input_ids()

    def has_input_value(self, item: ScriptInput) -> bool:
        return any(
            key is not None and self.can_resolve(key)
            for key in (item.resolved_revision_id, item.revision_id)
        )

    def has_input_producer(self, item: ScriptInput) -> bool:
        return item.provenance_spec is not None or (
            item.revision_id is not None and self.has_provenance(item.revision_id)
        )

    def input_producer(self, item: ScriptInput) -> ToolProvenanceSpec | None:
        """Read an authored program. Native inputs use the graph directly."""
        key = item.producer_revision_id
        if key is None:
            return item.parsed_provenance_spec()
        if self.has_native_producer(key):
            return None
        record = self.get(key)
        if record is None or record.provenance_spec is None:
            return None
        return record.provenance_spec.to_replay_spec()

    def walk_history(
        self,
        source: str | ToolProvenanceSpec | Iterable[ScriptInput] | None,
        *,
        primary_only: bool = False,
        skip_producer: Callable[[ScriptInput], bool] | None = None,
    ) -> Iterator[
        tuple[str | None, ScriptInput | ToolProvenanceSpec | Application | FileLoad]
    ]:
        """Visit each step with its Manager revision, if it has one.

        Inline and portable steps belong to their containing document. Live
        inputs can replace a script input, but never a recorded operand.
        """
        if source is None:
            return
        graph = self.graph
        visited: set[tuple[int, str, bool]] = set()
        live = skip_producer is not None
        pending: list[
            tuple[str | ToolProvenanceSpec | ScriptInput, RecordedHistory | None, bool]
        ] = []
        if isinstance(source, str | ToolProvenanceSpec):
            pending.append((source, None, live))
        else:
            pending.extend((edge, None, live) for edge in reversed(tuple(source)))

        while pending:
            item, history, live = pending.pop()
            if isinstance(item, ScriptInput):
                yield None, item
                if live and skip_producer is not None and skip_producer(item):
                    continue
                if key := item.producer_revision_id:
                    pending.append((key, history, live))
                elif nested := item.parsed_provenance_spec():
                    pending.append((nested, history, live))
                continue

            revision = None
            if isinstance(item, str):
                if history is not None and item not in history.revisions:
                    history = None
                identity = id(history), item, live
                if identity in visited:
                    continue
                visited.add(identity)
                if history is not None:
                    producer = history.revision(item).producer
                    owner = history.scripts.get(item)
                else:
                    revision = item
                    producer = (
                        graph.revision(item).producer
                        if graph is not None and graph.has_producer(item)
                        else None
                    )
                    record = self._records.get(item)
                    owner = None if record is None else record.provenance_spec
                if producer is not None:
                    yield revision, producer
                    if isinstance(producer, Application):
                        parents = (
                            producer.inputs[:1] if primary_only else producer.inputs
                        )
                        pending.extend(
                            (key, history, False) for _, key in reversed(parents)
                        )
                    continue
                if owner is None:
                    continue
                item = owner

            if recording := item._recording:
                pending.extend(
                    (key, recording, False) for key in reversed(recording.roots)
                )
                continue
            yield revision, item
            inputs = item.replay_inputs
            for edge in reversed(inputs):
                if (
                    primary_only
                    and len(inputs) > 1
                    and edge.name != item.replay_primary_input
                ):
                    continue
                pending.append((edge, item.recorded_inputs or history, live))

    def script_inputs(
        self, inputs: Iterable[ScriptInput], *, inline_only: bool = False
    ) -> Iterator[ScriptInput]:
        """Visit script bindings up to the next native calculation."""

        def stop(item: ScriptInput) -> bool:
            if (spec := item.provenance_spec) is not None:
                return spec.get("kind") != "recorded" and not _has_inline_inputs(spec)
            key = item.producer_revision_id
            return key is not None and (inline_only or self.has_native_producer(key))

        for _, step in self.walk_history(inputs, skip_producer=stop):
            if isinstance(step, ScriptInput):
                yield step

    def history(
        self,
        source: str | ToolProvenanceSpec | Iterable[ScriptInput] | None,
        *,
        primary_only: bool = False,
    ) -> Iterator[ToolProvenanceOperation | FileLoad | FileLoadSource]:
        """Read each recorded operation once, including the inputs to Python."""
        for _, step in self.walk_history(source, primary_only=primary_only):
            if isinstance(step, ScriptInput):
                if relative := step.parsed_source_spec():
                    yield from relative.operations
            elif isinstance(step, ToolProvenanceSpec):
                if step.file_load_source is not None:
                    yield step.file_load_source
                yield from step.operations
            elif isinstance(step, Application):
                yield step.operation
            else:
                yield step

    def file_paths(
        self,
        source: str | ToolProvenanceSpec | Iterable[ScriptInput] | None,
        *,
        primary_only: bool = False,
        skip_producer: Callable[[ScriptInput], bool] | None = None,
    ) -> Iterator[str]:
        for _, step in self.walk_history(
            source, primary_only=primary_only, skip_producer=skip_producer
        ):
            if isinstance(step, FileLoad):
                yield step.source.path
            elif (
                isinstance(step, ToolProvenanceSpec)
                and step.file_load_source is not None
            ):
                yield step.file_load_source.path

    def set_input_labels(self, key: str, labels: _InputLabels, *, owner: str) -> None:
        """Name the external operands of a calculation imported from a release."""
        if key in self._records:
            self._set_record(replace(self._records[key], input_labels=labels))
        elif labels:
            self.add(
                revision_id=key,
                source_owner_uid=owner,
                graph_owned=True,
                input_labels=labels,
            )

    def input_labels(self, key: str) -> _InputLabels:
        """Look up the recorded presentation without copying a description."""
        record = self._records.get(key)
        return () if record is None else record.input_labels

    def output_name(self, key: str, *, default: str = "derived") -> str:
        """Preserve the name of the source when displaying a filtered view."""
        graph = self.graph
        while graph is not None and graph.has_display_filter(key):
            key = graph.history_inputs(key)[0][1]
        record = self._records.get(key)
        if record is not None and record.output_alias is not None:
            return record.output_alias
        if graph is not None and (name := graph.history_output_name(key)):
            return name
        if record is not None and (spec := record.provenance_spec) is not None:
            return spec.active_name or "derived"
        return default

    def recorded_spec(self, key: str) -> ToolProvenanceSpec | None:
        """Materialize one recorded block only when a public reader needs it."""
        graph = self.graph
        if graph is None:
            return None
        if (load := graph.recorded_load(key)) is not None:
            return _describe_file_load(load)
        if (block := graph.history_block(key)) is None:
            return None
        steps, _ = block
        return describe_applications(
            steps,
            self.output_name(key),
            self.input_labels(key),
        )

    def input_history(self, item: ScriptInput) -> ToolProvenanceSpec | None:
        """Expose one block with its input labels to the public step editor."""
        if (key := item.producer_revision_id) is not None and self.has_native_producer(
            key
        ):
            return item.resolved_provenance_spec(lambda _: self.recorded_spec(key))
        return item.resolved_provenance_spec(self.input_producer)

    def portable_recording(self, key: str) -> RecordedHistory | None:
        """Detach one accepted result without the window's next update bindings."""
        graph = self.graph
        if graph is None or not graph.has_producer(key):
            return None
        revision = graph.revision(key)
        # A supplied array with a reload path has no verified file version.
        if isinstance(revision.producer, FileLoad) and revision.backing is None:
            return None
        return self.recorded_history({key: self.output_name(key)})

    def recorded_history(self, roots: Mapping[str, str]) -> RecordedHistory:
        graph = self.graph
        if graph is None:
            raise ValueError("The operation graph is unavailable")

        def script(key: str) -> ToolProvenanceSpec | None:
            record = self._records.get(key)
            source = None if record is None else record.provenance_spec
            if (
                source is None
                or source.kind not in {"file", "script"}
                or source._recording is not None
            ):
                return None
            return self._expand_scripts(source)

        history = RecordedHistory.from_graph(graph, roots, script=script)
        for key in history.revisions:
            labels = self.input_labels(key)
            if labels:
                history.input_names[key] = {
                    slot: label.name for slot, label in labels if label.name != slot
                }
        return history

    def _expand_scripts(
        self, spec: ToolProvenanceSpec, roots: dict[str, str] | None = None
    ) -> ToolProvenanceSpec:
        """Keep authored fallback code and refer to native calculations by ID."""

        def expand(
            current: ToolProvenanceSpec, path: frozenset[str], recorded: Collection[str]
        ) -> ToolProvenanceSpec:
            if current._recording is not None:
                return current
            if current.recorded_inputs is not None:
                recorded = current.recorded_inputs.roots
            inputs = []
            for item in current.replay_inputs:
                revision = item.producer_revision_id
                if revision is not None and revision in path:
                    raise ValueError("Cycle in recorded input provenance")
                if revision is not None and (
                    revision in recorded or self.has_native_producer(revision)
                ):
                    if roots is not None and revision not in recorded:
                        roots[revision] = self.output_name(revision)
                    inputs.append(item)
                    continue
                producer = self.input_producer(item)
                if producer is not None:
                    producer = expand(
                        producer,
                        path if revision is None else path | {revision},
                        recorded,
                    )
                inputs.append(
                    item.model_copy(
                        update={
                            "provenance_spec": None
                            if producer is None
                            else producer.model_dump(mode="json"),
                        }
                    )
                )
            return current.with_replay_inputs(inputs) if inputs else current

        return expand(spec, frozenset(), ())

    def portable_spec(self, spec: ToolProvenanceSpec) -> ToolProvenanceSpec:
        """Export scripts with a single table of all referenced native results."""
        roots: dict[str, str] = {}
        portable = self._expand_scripts(spec, roots)
        if not roots:
            return portable
        return self.recorded_history(roots).bind_inputs(portable)

    def has_data(self, revision_id: str) -> bool:
        record = self._records.get(revision_id)
        return record is not None and record.checkpoint is not None

    def capture_rebuilt_input(
        self,
        staged: _ProvenanceRevisionStore,
        data: xr.DataArray,
        item: ScriptInput,
        previous: str | None,
        *,
        source_owner_uid: str | None = None,
    ) -> str:
        """Stage only changed inputs. The previous ID is never a new parent."""
        producer = staged.input_producer(item)
        # A new checkpoint must evaluate the input anyway. Compare and store
        # the same read, even for a measurement that changes on each read.
        values = data.compute() if has_deferred_variables(data) else data
        existing = self._matching_input_checkpoint(
            previous, values, producer, parent=item.revision_id, layout=data
        )
        if existing is not None:
            return existing
        key = staged.add(
            values,
            producer,
            primary_revision_id=item.revision_id,
            source_owner_uid=source_owner_uid,
            program_id=(
                self.program_owner(previous)
                if previous is not None
                and producer is not None
                and producer.kind == "script"
                and self.has_provenance(previous)
                else None
            ),
        )
        if values is not data:
            staged._data[key] = _with_checkpoint_chunks(data, staged._data[key])
        return key

    def _matching_input_checkpoint(
        self,
        previous: str | None,
        data: xr.DataArray,
        spec: ToolProvenanceSpec | None,
        *,
        parent: str | None,
        layout: xr.DataArray,
    ) -> str | None:
        """Reuse only the same captured input or the same step of its selection."""
        if previous is None or (parent is not None and parent not in self._records):
            return None
        record = self._records.get(previous)
        # A selection records its final checkpoint. Find the step immediately
        # after the accepted parent without searching unrelated revisions.
        seen: set[str] = set()
        while record is not None and record.primary_revision_id != parent:
            if (
                parent is None
                or record.primary_revision_id is None
                or record.revision_id in seen
            ):
                return None
            seen.add(record.revision_id)
            record = self._records.get(record.primary_revision_id)
        if (
            record is None
            or record.checkpoint is None
            or self.is_graph_owned(record.revision_id)
            or self.has_native_producer(record.revision_id)
            or (record.provenance_spec is None) != (spec is None)
        ):
            return None
        # Workspace metadata sorts keys. Preserve values and their JSON types.
        if (
            spec is not None
            and record.provenance_spec is not None
            and json.dumps(
                record.provenance_spec.model_dump(mode="json"), sort_keys=True
            )
            != json.dumps(spec.model_dump(mode="json"), sort_keys=True)
        ):
            return None
        captured = self._data.get(record.revision_id)
        try:
            if captured is None:
                source = record.checkpoint.source
                if source is None or not source.is_revision_group:
                    return None
                # Read one old input at replay time without retaining every
                # scan from a reopened workspace in the data cache.
                captured = source.read_data(load_data=True)
            if same_input(captured, data, layout=layout):
                return record.revision_id
        except (KeyError, OSError, RuntimeError, ValueError):
            # An unavailable old checkpoint cannot veto a fresh measurement.
            return None
        return None

    def can_resolve(self, revision_id: str) -> bool:
        graph = self.graph
        return self.has_data(revision_id) or (
            graph is not None and graph.can_resolve(revision_id)
        )

    def graph_checkpoint(self, revision_id: str) -> xr.DataArray | CheckpointReader:
        """Keep a saved input without reading the array when its window closes."""
        if revision_id in self._data:
            return self._data[revision_id]
        if not self.has_data(revision_id):
            raise ValueError(f"Revision {revision_id!r} has no data checkpoint")
        return CheckpointReader(revision_id, self._captured_data)

    def checkpoint_layout(
        self,
        key: str,
        read_layout: Callable[[str, str], tuple[Hashable | None, tuple[Hashable, ...]]],
    ) -> tuple[Hashable | None, tuple[Hashable, ...]]:
        """Read the name and axes without restoring calculation chunks."""
        data = self._data.get(key)
        if data is None:
            checkpoint = self._records[key].checkpoint
            if checkpoint is None or checkpoint.source is None:
                raise ValueError("Missing saved array")
            source = checkpoint.source
            if source.is_revision_group:
                return read_layout(source.file_path, source.group_path)
            data = source.reader(source.file_path, source.group_path, False)
        return data.name, data.dims

    def _captured_data(self, revision_id: str) -> xr.DataArray:
        record = self._records[revision_id]
        if record.checkpoint is None:
            raise ValueError(f"Revision {revision_id!r} has no data checkpoint")
        if revision_id not in self._data:
            source = typing.cast("_RevisionCheckpointSource", record.checkpoint.source)
            # Released checkpoints have no recorded chunk layout. Do not pass
            # the storage chunks to numerical operations as calculation chunks.
            data = source.read_data(load_data=source.legacy_layout)
            self._data[revision_id] = data.copy(deep=True)
        return self._data[revision_id]

    def resolve_data(self, revision_id: str) -> xr.DataArray:
        if not self.has_data(revision_id):
            graph = self.graph
            if graph is not None and graph.has_revision(revision_id):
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
        if (source := checkpoint.source) is not None:
            if source.is_revision_group:
                raise ValueError("File-backed checkpoints must use their saved group")
            # A migrated checkpoint can hard-link the existing signal. Borrow
            # its lazy wrapper without turning a metadata save into a data read.
            return _copy_checkpoint_metadata(
                source.reader(source.file_path, source.group_path, False)
            )
        return _copy_checkpoint_metadata(self._captured_data(revision_id))

    def _reachable_ids(
        self,
        revision_ids: Iterable[str],
        *,
        forks: Mapping[str, _ProvenanceRevision] | None = None,
    ) -> set[str]:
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
            if forks and revision_id in forks:
                # A previous import may have moved a released description
                # into the graph. Follow the incoming file's own inputs.
                record = forks[revision_id]
                pending.extend(record.input_ids())
            else:
                pending.extend(self.input_ids(revision_id))
            if record.primary_revision_id is not None:
                pending.append(record.primary_revision_id)
        return visited

    def _reachable_records(
        self, revision_ids: Iterable[str]
    ) -> dict[str, _ProvenanceRevision]:
        """Borrow records in signed order for immediate, read-only serialization."""
        return {
            key: self._records[key] for key in sorted(self._reachable_ids(revision_ids))
        }

    def reachable(self, revision_ids: Iterable[str]) -> tuple[_ProvenanceRevision, ...]:
        return tuple(
            record.snapshot()
            for record in self._reachable_records(revision_ids).values()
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
        if staged._records:
            self.generation += 1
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
        if (
            record.checkpoint is not None
            and (previous := record.checkpoint.source) is not None
            and previous.in_memory != source.in_memory
        ):
            source = replace(source, in_memory=previous.in_memory)
        self._set_record(replace(record, checkpoint=_RevisionCheckpoint(source)))
        self._data.pop(revision_id, None)

    def discard_unreachable(self, revision_ids: Iterable[str]) -> None:
        roots = set(revision_ids) | self.retained_roots
        retained = self._reachable_ids(roots)
        checkpoints = self.checkpoint_revision_ids(roots)
        self.generation += 1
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
        replay_source_data: xr.DataArray | None = None,
    ) -> ToolProvenanceSpec | None:
        if spec is None or spec._recording is not None:
            return spec
        if replay_source_data is not None and requires_legacy_replay_source(spec):
            replay_source_revision_id = self.add(replay_source_data)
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
