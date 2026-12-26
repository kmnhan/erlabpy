"""Duplicate graph entries, sharing their historical data and external inputs."""

from __future__ import annotations

import functools
import typing
import uuid
from dataclasses import replace
from graphlib import TopologicalSorter

from erlab._provenance._graph import (
    _CheckpointReader,
    _Publication,
    _StoredRevision,
    _VisibleRevision,
)
from erlab._provenance._records import (
    Application,
    EarlierStep,
    Follow,
    PendingRecipe,
    Pin,
    Recipe,
)

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from erlab._provenance._graph import ProvenanceGraph, _Payload
    from erlab._provenance._records import Binding, FileLoad


class EntryBranch:
    """The entries being copied and the records reachable from those entries."""

    def __init__(self, graph: ProvenanceGraph, entry_ids: Mapping[str, str]) -> None:
        self.graph = graph
        self.entry_ids = entry_ids
        self.entries = [graph._entries[uid] for uid in entry_ids if uid in graph]
        pending = [
            root.stored if isinstance(root, _VisibleRevision) else root
            for entry in self.entries
            for root in graph._entry_roots[entry.entry_id]
        ]
        order: TopologicalSorter[_StoredRevision] = TopologicalSorter()
        seen: set[_StoredRevision] = set()
        while pending:
            stored = pending.pop()
            if stored not in seen:
                seen.add(stored)
                order.add(stored, *stored.parents)
                pending.extend(stored.parents)
        self.records = tuple(order.static_order())

    @functools.cached_property
    def rebound_revisions(self) -> set[str]:
        """Find the historical recipes and dependents that need new window bindings."""
        changed: set[str] = set()
        for stored in self.records:
            producer = stored.record.producer
            if any(
                isinstance(source, Follow) and source.entry_id in self.entry_ids
                for _, source, _ in stored.links or ()
            ):
                changed.add(stored.record.revision_id)
            if isinstance(producer, Application) and any(
                origin.entry_id in self.entry_ids for origin in producer.origins
            ):
                changed.add(stored.record.revision_id)
            pending = [stored.recipe]
            while pending:
                recipe = pending.pop()
                if isinstance(recipe, Recipe):
                    inputs = recipe._captured.inputs
                    if any(
                        isinstance(b, Follow) and b.entry_id in self.entry_ids
                        for _, b in inputs
                    ):
                        changed.add(stored.record.revision_id)
                        break
                    pending.extend(
                        b.pending.recipe
                        for _, b in inputs
                        if isinstance(b, EarlierStep) and b.pending is not None
                    )
            if any(parent.record.revision_id in changed for parent in stored.parents):
                changed.add(stored.record.revision_id)
        return changed

    def attach(self, revision_ids: Mapping[str, str]) -> None:
        """Bind copied windows to recorded values without executing any operation."""
        if not self.entries:
            return
        graph = self.graph
        graph._write_generation()
        ids = dict(revision_ids)
        for key in self.rebound_revisions - ids.keys():
            ids[key] = uuid.uuid4().hex  # A virtual revision has no host projection.

        recipes: dict[int, Recipe] = {}

        @functools.cache
        def rebind_pending(pending: PendingRecipe) -> PendingRecipe:
            recipe = rebind(pending.recipe)
            return pending if recipe is pending.recipe else PendingRecipe(recipe)

        def binding(value: Binding) -> Binding:
            if isinstance(value, Follow):
                return replace(
                    value, entry_id=self.entry_ids.get(value.entry_id, value.entry_id)
                )
            key = ids.get(value.revision_id, value.revision_id)
            if isinstance(value, Pin):
                return Pin(key)
            return EarlierStep(
                key, None if value.pending is None else rebind_pending(value.pending)
            )

        def rebind(recipe: Recipe | FileLoad) -> Recipe | FileLoad:
            if not isinstance(recipe, Recipe):
                return recipe
            key = id(recipe)
            if key not in recipes:
                inputs = tuple(
                    (slot, binding(b)) for slot, b in recipe._captured.inputs
                )
                recipes[key] = (
                    recipe
                    if inputs == recipe._captured.inputs
                    else recipe._with_inputs(inputs)
                )
            return recipes[key]

        def copy_payload(value: _Payload) -> _Payload:
            # Only an explicitly copied checkpoint has a new storage key.
            if isinstance(value, _CheckpointReader) and value.key in revision_ids:
                return replace(value, key=revision_ids[value.key])
            return value

        copies: dict[_StoredRevision, _StoredRevision] = {}
        revisions: dict[str, _StoredRevision] = {}
        for stored in self.records:
            record = stored.record
            if record.revision_id not in ids:
                if all(copies[parent] is parent for parent in stored.parents):
                    copies[stored] = stored
                    continue
                # A virtual result can depend on a remapped legacy checkpoint.
                ids[record.revision_id] = uuid.uuid4().hex
            producer = record.producer
            if isinstance(producer, Application):
                producer = replace(
                    producer,
                    origins=tuple(
                        replace(item, entry_id=self.entry_ids[item.entry_id])
                        if item.entry_id is not None and item.entry_id in self.entry_ids
                        else item
                        for item in producer.origins
                    ),
                    inputs=tuple(
                        (slot, ids.get(key, key)) for slot, key in producer.inputs
                    ),
                )
            key = ids[record.revision_id]
            copies[stored] = revisions[key] = replace(
                stored,
                record=replace(record, revision_id=key, producer=producer),
                # Rebinding inputs in a local copy preserves the script's code owner.
                producer_id=(
                    stored.producer_id
                    if stored.links is not None
                    else ids.get(stored.producer_id, stored.producer_id)
                ),
                recipe=None if stored.recipe is None else rebind(stored.recipe),
                checkpoint=None
                if stored.checkpoint is None
                else copy_payload(stored.checkpoint),
                parents=tuple(copies[p] for p in stored.parents),
                links=None
                if stored.links is None
                else tuple(
                    (
                        name,
                        binding(source),
                        ids.get(used, used) if used is not None else None,
                    )
                    for name, source, used in stored.links
                ),
            )

        update = _Publication(graph, revisions)
        for original in self.entries:
            uid = self.entry_ids[original.entry_id]
            source, shown = original.source_revision_id, original.revision_id
            entry = replace(
                original,
                entry_id=uid,
                source_revision_id=ids.get(source, source),
                revision_id=ids.get(shown, shown),
                outputs=tuple(
                    (name, ids.get(key, key)) for name, key in original.outputs
                ),
                tracked_inputs=tuple(
                    replace(
                        item,
                        source=binding(item.source),
                        revision_id=ids.get(item.revision_id, item.revision_id),
                    )
                    for item in original.tracked_inputs
                ),
                recipe=None if original.recipe is None else rebind(original.recipe),
            )
            # A replaced scan can leave the tool as the only reader of a
            # virtual result. Bind its accepted value before attaching the tool.
            for item in original.tracked_inputs:
                old = item.revision_id
                if old in ids and (visible := graph._displayed.get(old)) is not None:
                    update._visible(ids[old], copy_payload(visible.payload))
            update.bind(
                entry,
                copy_payload(graph._displayed[source].payload),
                copy_payload(graph._displayed[shown].payload),
                {
                    self.entry_ids.get(parent, parent): roles
                    for parent, roles in graph._entry_sources(original).items()
                },
            )
            if graph.is_stale(original.entry_id):
                update.stale.add(uid)
        for stored in revisions.values():
            if stored.links is not None:
                update.retain_checkpoint(stored)
        update.commit()
        graph._queue_auto(
            self.entry_ids[entry.entry_id]
            for entry in self.entries
            if entry.entry_id in graph._auto_pending
        )
