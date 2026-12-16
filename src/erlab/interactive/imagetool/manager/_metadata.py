"""Selected-details refresh helpers for ImageTool manager nodes."""

from __future__ import annotations

__all__ = ["_ManagerDetailsRefreshQueue"]

import functools
import typing

from qtpy import QtCore

if typing.TYPE_CHECKING:
    from collections.abc import Callable

_DETAILS_REFRESH_DELAY_MS = 300


class _ManagerDetailsRefreshQueue:
    """Debounce expensive selected-details refreshes for bursty node changes."""

    def __init__(
        self,
        parent: QtCore.QObject,
        flush_callback: Callable[[set[str]], None],
        *,
        idle_scheduler: Callable[[tuple[str, str], Callable[[], None]], None],
    ) -> None:
        self._flush_callback = flush_callback
        self._idle_scheduler = idle_scheduler
        self._pending_uids: set[str] = set()
        self._generation = 0
        self._timer = QtCore.QTimer(parent)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_DETAILS_REFRESH_DELAY_MS)
        self._timer.timeout.connect(self._request_flush)

    def schedule(self, uid: str) -> None:
        self._pending_uids.add(uid)
        self._generation += 1
        self._timer.start()

    def _request_flush(self) -> None:
        self._idle_scheduler(
            ("details-refresh-debounce", "flush"),
            functools.partial(self._flush_generation, self._generation),
        )

    def _flush_generation(self, generation: int) -> None:
        if generation != self._generation:
            return
        pending = self._pending_uids
        self._pending_uids = set()
        if pending:
            self._flush_callback(pending)
