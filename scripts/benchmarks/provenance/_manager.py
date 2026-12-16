"""Use the isolated Manager supplied by the revision under measurement."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from erlab.interactive.imagetool.manager import ImageToolManager


def manager_context() -> AbstractContextManager[ImageToolManager]:
    # Each archive supplies its own registry setup and Qt teardown. Outside
    # pytest, call the factory that the fixture wraps.
    fixture = import_module("tests.conftest").manager_context
    return fixture.__wrapped__()()
