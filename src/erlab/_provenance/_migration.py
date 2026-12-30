"""Translate evidenced legacy calculations into a native workspace document."""

from __future__ import annotations

import contextlib
import typing
import uuid
from collections import Counter
from dataclasses import dataclass, replace
from graphlib import CycleError, TopologicalSorter

import pydantic

from erlab._provenance._calls import AssignmentOperation, CallOperation
from erlab._provenance._document import (
    GraphDocument,
    _Bound,
    _Call,
    _Entry,
    _Load,
    _Recipe,
    _Revision,
)
from erlab._provenance._graph import is_unary_group
from erlab._provenance._model import (
    ReplayStep,
    _SourceViewOperation,
    _UnknownOperation,
    parse_tool_provenance_spec,
    script,
)
from erlab._provenance._operations import ExtensionRoutineOperation
from erlab._provenance._records import Follow
from erlab._provenance._revisions import _imported_input_labels
from erlab._provenance._trust import (
    code_owner_id,
    provenance_operation_requires_code_trust,
    provenance_requires_code_trust,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping

    from erlab._provenance._graph import ProvenanceGraph
    from erlab._provenance._model import (
        ScriptInput,
        ScriptInputDataRole,
        ToolProvenanceOperation,
        ToolProvenanceSpec,
    )
    from erlab._provenance._records import FileLoad
    from erlab._provenance._revisions import _ProvenanceRevisionStore


def parse_legacy_history(
    payload: Mapping[str, typing.Any] | None,
) -> ToolProvenanceSpec | None:
    """Keep a label for an unavailable calculation without retaining runnable code."""
    try:
        spec = parse_tool_provenance_spec(payload)
    except pydantic.ValidationError as exc:
        errors = exc.errors(include_input=False)
        error = errors[0].get("ctx", {}).get("error")
        if (
            payload is None
            or len(errors) != 1
            or not isinstance(error, _UnknownOperation)
        ):
            raise
        label = payload.get("start_label") or "Saved data"
        return script(
            start_label=f"{label} (unavailable operation {error.operation!r})"
        )
    if spec is None or spec._recording is not None or not spec.replay_inputs:
        return spec
    # Inline producers are plain mappings until the Manager binds an input.
    inputs = []
    for item in spec.replay_inputs:
        if item.provenance_spec is not None:
            nested = parse_legacy_history(item.provenance_spec)
            if nested is not None:
                item = item.model_copy(
                    update={"provenance_spec": nested.model_dump(mode="json")}
                )
        inputs.append(item)
    spec = spec.with_replay_inputs(inputs)
    if (
        spec.kind == "script"
        and spec.start_label == "Run ImageTool manager console code"
    ):
        # Keep the approved statements and their input bindings intact.
        return spec.model_copy(
            update={
                "image_output": True,
                "primary_input": spec._released_primary_input(),
            }
        )
    return spec


@dataclass(frozen=True)
class LegacyInput:
    """The value a step used and the window it can follow on the next run."""

    revision: str
    follow: str | None = None
    role: ScriptInputDataRole = "displayed"
    source: ToolProvenanceSpec | None = None
    earlier: bool = False
    selected: str | None = None

    @property
    def binding(self) -> _Bound:
        if self.earlier:
            return ("earlier", self.revision, None)
        if self.follow is None:
            return ("pin", self.revision)
        return ("follow", self.follow, self.role)


def _supported(operation: ToolProvenanceOperation) -> bool:
    # Keep signed locations and legacy execution contexts on their original path.
    return (
        isinstance(
            operation, (CallOperation, AssignmentOperation, _SourceViewOperation)
        )
        and not isinstance(operation, ExtensionRoutineOperation)
        and "data" not in operation.input_slots()
        and not provenance_operation_requires_code_trust(operation)
    )


def _file_input(
    store: _ProvenanceRevisionStore, key: str, spec: ToolProvenanceSpec
) -> str | None:
    """Walk only recorded edits. A previous refresh is not an input."""
    while spec.steps:
        current = store.get(key)
        if (
            current is None
            or not current.primary_checkpoint_required
            or current.primary_revision_id is None
        ):
            return None
        key = current.primary_revision_id
        record = store.get(key)
        previous = None if record is None else record.provenance_spec
        if (
            previous is None
            or previous.kind != "file"
            or previous.file_load_source != spec.file_load_source
            or len(previous.steps) >= len(spec.steps)
            or any(
                a.model_dump_json() != b.model_dump_json()
                for a, b in zip(previous.steps, spec.steps, strict=False)
            )
        ):
            return None
        spec = previous
    return key if store.has_data(key) else None


class LegacyGraph:
    """Build a document without evaluating operations or opening checkpoints."""

    def __init__(self, graph: ProvenanceGraph) -> None:
        if graph.checkpoints is None:
            raise ValueError("No revision store for the released workspace")
        self._live = graph
        self._store = graph.checkpoints
        self.document = GraphDocument(
            calculations=[], recipes=[], revisions={}, entries={}, closed={}
        )

    def checkpoint(self, key: str, load: FileLoad | None = None) -> None:
        document = self.document
        if key in document.revisions and load is None:
            return
        calculation = recipe = None
        if load is not None:
            calculation = len(document.calculations)
            document.calculations.append(_Load(source=load.source, call=load.call))
            recipe = len(document.recipes)
            document.recipes.append(_Recipe(calculation=calculation, inputs=()))
        document.revisions[key] = _Revision(
            producer_id=key,
            calculation=calculation,
            operands=(),
            recipe=recipe,
            checkpointed=True,
        )

    def _apply(
        self,
        key: str,
        step: ReplayStep,
        data: LegacyInput,
        named: Mapping[str, LegacyInput],
    ) -> LegacyInput:
        document = self.document
        operands = {"data": data}
        for slot in step.operation.input_slots():
            operands[slot] = named[step.input_bindings[slot]]
        calculation = len(document.calculations)
        document.calculations.append(
            _Call(operation=step.operation, code_owner=code_owner_id(step.operation))
        )
        recipe = len(document.recipes)
        document.recipes.append(
            _Recipe(
                calculation=calculation,
                inputs=tuple(
                    (slot, operand.binding) for slot, operand in operands.items()
                ),
                source_slots=tuple(
                    slot
                    for slot, item in operands.items()
                    if item.role == "source" and item.follow is None
                ),
            )
        )
        document.revisions[key] = _Revision(
            producer_id=key,
            checkpointed=False,
            calculation=calculation,
            operands=tuple(
                (slot, operand.revision) for slot, operand in operands.items()
            ),
            recipe=recipe,
            origins=tuple(
                (slot, item.role, ("pin",) if item.follow is None else item.follow)
                for slot, item in operands.items()
                if not item.earlier
            ),
        )
        return LegacyInput(key, earlier=True)

    def calculation(
        self,
        key: str,
        steps: tuple[ReplayStep, ...],
        primary: str,
        inputs: Mapping[str, LegacyInput],
    ) -> str:
        named = {}
        for name, operand in inputs.items():
            self.checkpoint(operand.revision)
            if operand.source is not None:
                selected, role = operand.selected, operand.role
                selection = ReplayStep.from_source_spec(operand.source)
                for index, step in enumerate(selection):
                    last = selected if index == len(selection) - 1 else None
                    operand = self._apply(last or uuid.uuid4().hex, step, operand, {})
                if selected is not None:
                    # Preserve the pin on the selected values. The edge from
                    # the raw checkpoint explains how to reproduce them.
                    operand = LegacyInput(selected, role=role)
            named[name] = operand
        data = named[primary]
        if not steps:
            steps = (
                ReplayStep(operation=_SourceViewOperation(source_kind="full_data")),
            )
        first = None
        for i, step in enumerate(steps):
            target = key if i == len(steps) - 1 else uuid.uuid4().hex
            data = self._apply(target, step, data, named)
            if first is None:
                first = target
        return first or key

    def entry(self, uid: str, key: str, *, auto: bool) -> None:
        self.document.entries[uid] = _Entry(
            source=key,
            displayed=key,
            recipe=self.document.revisions[key].recipe,
            auto=auto,
            stale=False,
        )

    def _ordered_nodes(
        self,
        nodes: Collection[str],
    ) -> Iterator[tuple[str, set[str]]]:
        """Consider live parents first, including parents with a legacy recipe."""
        sources = {
            uid: {source for source in self._live.live_sources(uid) if source in nodes}
            for uid in nodes
        }
        dependencies = TopologicalSorter(sources)
        # A cycle in old live links leaves unrelated branches available.
        with contextlib.suppress(CycleError):
            dependencies.prepare()
        while dependencies.is_active():
            for uid in dependencies.get_ready():
                yield uid, sources[uid]
                dependencies.done(uid)

    def recover_inputs(
        self,
        readers: Collection[str],
        images: Mapping[str, str | None],
        filtered: Collection[str],
    ) -> dict[str, str]:
        """Match a consumer's saved checkpoint only to the original source frame."""
        recovered: dict[str, str] = {}
        for uid in readers:
            for item in self._live.declared_inputs(uid):
                parent = item.source.entry_id
                key = item.revision_id
                current = recovered.get(parent, images.get(parent))
                if (
                    parent not in images
                    or key is None
                    or key == current
                    or not self._store.has_data(key)
                    or not self._live.current_input(item)
                    or (
                        item.source.role == "displayed"
                        and (
                            parent in filtered
                            or not self._live.current_input(
                                replace(item, source=Follow(parent, "source"))
                            )
                        )
                    )
                ):
                    continue
                if current is None:
                    recovered[parent] = key
                elif (
                    self._store.has_data(current)
                    and self._store.owner(current) == parent
                    and self._store.owner(key) == parent
                ):
                    self.document.unfiltered_views.setdefault(parent, {})[key] = current
        return recovered

    def recover(
        self,
        images: Mapping[str, str | None],
        capture: Callable[[str], str],
    ) -> GraphDocument | None:
        """Translate released declarations with enough evidence to recover a recipe."""
        programs = {}
        for uid in images:
            source = self._live.image_input(uid)
            if source is not None and source.tool_output_id is not None:
                continue
            selection = self._live.declared_selection(uid)
            spec = None if selection is None else selection.selection_spec()
            if spec is None:
                spec = self._live.initial_program(uid)
                # Leave signed programs at the locations originally approved.
                if (
                    spec is not None
                    and spec.kind == "script"
                    and spec.seed_code is not None
                ):
                    continue
            programs[uid] = spec
        self._capture = capture
        self._nodes = programs.keys()
        self._keys = {
            uid: key
            for uid in programs
            if (key := images[uid]) is not None and self._store.has_data(key)
        }
        self._copies: dict[str, str] = {}
        counts = Counter(self._keys.values())
        self._shared = {key for key, count in counts.items() if count > 1}

        participants: set[str] = set()
        for uid, parents in self._ordered_nodes(self._nodes):
            spec = programs[uid]
            if spec is None:
                continue
            if any(
                step.context_names
                or step.legacy_context is not None
                or not _supported(step.operation)
                for step in spec.steps
            ):
                continue
            selected = self._live.declared_selection(uid)
            if selected is not None and selected.source_kind is not None:
                if (
                    len(parents) != 1
                    or self._live.source_state(uid) != "fresh"
                    or not all(map(_supported, selected.selection))
                ):
                    continue
                (parent,) = parents
                inputs = {
                    "data": LegacyInput(
                        self._input(parent), parent, selected.source.role
                    )
                }
                primary = "data"
                steps = ReplayStep.from_source_spec(spec)
            elif spec.kind == "file" and not spec.replay_inputs:
                load = self._live.legacy_file_origin(spec)
                if load is None or (raw := self.file_input(uid, spec)) is None:
                    continue
                self.checkpoint(raw, load)
                participants.add(uid)
                if not spec.steps:
                    continue
                inputs = {"data": LegacyInput(raw, earlier=True)}
                primary = "data"
                steps = spec.steps
            elif (
                spec.kind == "script"
                and spec.seed_code is None
                and spec.replay_primary_input is not None
            ):
                primary = spec.replay_primary_input
                steps = spec.steps
                named = self.script_inputs(spec, primary)
                if named is None:
                    continue
                inputs = named
            else:
                continue
            key = self._input(uid)
            if any(key == operand.revision for operand in inputs.values()):
                continue
            for operand in inputs.values():
                if operand.follow is not None:
                    participants.add(operand.follow)
            result = self.result(uid)
            first = self.calculation(result, steps, primary, inputs)
            if (
                first != result
                and spec.replay_inputs
                and not is_unary_group(spec.operations)
            ):
                labels = _imported_input_labels(
                    spec.model_copy(update={"steps": steps[:1]})
                )
                self._store.set_input_labels(first, labels, owner=uid)
            participants.add(uid)
        if not participants and not self.document.unfiltered_views:
            return None
        for uid in programs:
            if uid in participants:
                key = self._input(uid)
                self.checkpoint(key)
                self.entry(uid, key, auto=self._live.auto_enabled(uid))
        return self.document

    def _input(self, uid: str) -> str:
        if uid in self._copies:
            return self._copies[uid]
        if uid not in self._keys:
            self._keys[uid] = self._capture(uid)
        return self._keys[uid]

    def result(self, uid: str) -> str:
        # Duplicate used to share the child checkpoint across both trees.
        # Each child needs its own recorded operands and live parent.
        key = self._input(uid)
        if key in self._shared:
            key = self._store.checkpoint_for_owner(key, owner=uid)
            self._copies[uid] = key
        return key

    def file_input(self, uid: str, spec: ToolProvenanceSpec) -> str | None:
        # Only an unedited file can use the window itself as its raw input.
        if spec.steps and uid not in self._keys:
            return None
        return _file_input(self._store, self._input(uid), spec)

    def script_inputs(
        self, spec: ToolProvenanceSpec, primary: str
    ) -> dict[str, LegacyInput] | None:
        """Recover a complete set of named inputs or leave the script unchanged."""
        # Approval applies to the complete input description at its original
        # location. Splitting a signed input would change that location.
        if provenance_requires_code_trust(spec):
            return None
        inputs = {}
        for item in spec.replay_inputs:
            operand = self._named_input(item)
            if operand is None or item.name in inputs:
                return None
            inputs[item.name] = operand
        required = {primary}
        for step in spec.steps:
            required.update(step.input_bindings.values())
        return inputs if inputs.keys() == required else None

    def _named_input(self, item: ScriptInput) -> LegacyInput | None:
        follow = item.node_uid if item.follow_source else None
        if item.follow_source and (
            (follow is not None and follow not in self._nodes)
            or (follow is None and self._store.has_input_producer(item))
        ):
            # A missing or unsupported live input must never become a fixed value.
            return None
        resolved = item.resolved_revision_id
        source = item.parsed_source_spec()
        key = item.revision_id
        if (
            not item.follow_source
            and resolved is not None
            and self._store.has_data(resolved)
        ):
            if (
                source is not None
                and source.operations
                and all(map(_supported, source.operations))
                and key is not None
                and key != resolved
                and self._store.has_data(key)
            ):
                return LegacyInput(
                    key, role=item.data_role, source=source, selected=resolved
                )
            return LegacyInput(resolved, role=item.data_role)
        if source is not None and not all(map(_supported, source.operations)):
            return None
        if key is None or not self._store.has_data(key):
            # A resolved checkpoint already includes the saved selection.
            key = resolved
            if (
                key is None
                or not self._store.has_data(key)
                or (source is not None and follow)
            ):
                return None
            source = None
        if follow is not None and key == self._keys.get(follow):
            # Move only reads of this copy. A previous revision stays as recorded.
            key = self._input(follow)
        return LegacyInput(key, follow, item.data_role, source)
