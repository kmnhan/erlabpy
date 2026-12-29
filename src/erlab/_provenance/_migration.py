"""Translate evidenced legacy calculations into a native workspace document."""

from __future__ import annotations

import typing
import uuid
from dataclasses import dataclass

import pydantic

from erlab._provenance._document import (
    GraphDocument,
    _Bound,
    _Call,
    _Entry,
    _Load,
    _Recipe,
    _Revision,
)
from erlab._provenance._model import (
    ReplayStep,
    _SourceViewOperation,
    _UnknownOperation,
    parse_tool_provenance_spec,
    script,
)
from erlab._provenance._records import Follow, InputOrigin
from erlab._provenance._trust import code_owner_id

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from erlab._provenance._model import ScriptInputDataRole, ToolProvenanceSpec
    from erlab._provenance._records import FileLoad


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
    return spec.with_replay_inputs(inputs)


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


class LegacyGraph:
    """Build a document without evaluating operations or opening checkpoints."""

    def __init__(self) -> None:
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
                InputOrigin(
                    slot,
                    item.role
                    if item.follow is None
                    else Follow(item.follow, item.role),
                    pinned=item.follow is None,
                )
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
