"""Managed-node change notifications."""

from __future__ import annotations

__all__ = ["_ManagedNodeChange"]

import enum
import typing

if typing.TYPE_CHECKING:
    from collections.abc import Iterable

_SourceState = typing.Literal["fresh", "stale", "unavailable"]


def _combine_source_states(states: Iterable[_SourceState]) -> _SourceState:
    """Return the most severe state from a set of source states."""
    aggregate: _SourceState = "fresh"
    for state in states:
        if state == "unavailable":
            return "unavailable"
        if state == "stale":
            aggregate = "stale"
    return aggregate


class _ManagedNodeChange(enum.Flag):
    """Cross-component state derived from a managed node."""

    NONE = 0
    # Apply a change of live inputs before the next command.
    INPUTS = enum.auto()
    # Refresh the visible provenance status.
    PROVENANCE_DISPLAY = enum.auto()
    # Refresh labels and collection placement derived from the node.
    PRESENTATION = enum.auto()
    # Refresh only the node's manager-tree row. Do not rebuild selected details.
    ROW = enum.auto()
    # Refresh expensive tool information and previews when the manager is idle.
    INFO = enum.auto()
    # Refresh derivation details for this node or a selected descendant.
    DERIVATION = enum.auto()
    # Refresh nodes whose displayed status or labels refer to this node.
    DEPENDENTS = enum.auto()
    PROVENANCE = INPUTS | PROVENANCE_DISPLAY
