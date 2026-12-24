"""Xarray options that affect a recorded calculation."""

from __future__ import annotations

import textwrap
import typing
from dataclasses import dataclass

import xarray as xr
from packaging.version import Version

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Mapping

_P = typing.ParamSpec("_P")
_T = typing.TypeVar("_T")

# Before xarray 2025.11 the default varied by method.
_PRESERVE_ATTRS_BY_DEFAULT = Version(xr.__version__) >= Version("2025.11")

# Xarray adds options between releases. Record only options supported by the
# installed version, and reject a replay that requires an unavailable option.
_CALCULATION_OPTIONS = (
    "arithmetic_broadcast",
    "arithmetic_compat",
    "arithmetic_join",
    "keep_attrs",
    "use_bottleneck",
    "use_flox",
    "use_new_combine_kwarg_defaults",
    "use_numbagg",
    "use_opt_einsum",
)


@dataclass(frozen=True)
class ExecutionSettings:
    """Effective xarray calculation options in a stable order."""

    options: tuple[tuple[str, bool | str], ...] = ()

    @classmethod
    def from_options(cls, options: Mapping[str, bool | str]) -> typing.Self:
        if unknown := options.keys() - set(_CALCULATION_OPTIONS):
            raise ValueError(f"Unknown calculation options: {sorted(unknown)}")
        return cls(
            tuple((key, options[key]) for key in _CALCULATION_OPTIONS if key in options)
        )

    @classmethod
    def capture(cls) -> typing.Self:
        current = xr.get_options()
        return cls(
            tuple((key, current[key]) for key in _CALCULATION_OPTIONS if key in current)
        )

    def as_dict(self) -> dict[str, bool | str]:
        return dict(self.options)

    @property
    def keep_attrs(self) -> bool | None:
        """Return a common policy only if the recorded option determines it."""
        keep = self.as_dict().get("keep_attrs")
        if keep == "default" and _PRESERVE_ATTRS_BY_DEFAULT:
            return True
        return keep if isinstance(keep, bool) else None

    def wrap_code(self, statement: str) -> str:
        """Use the recorded settings while the notebook evaluates this step."""
        if not self.options:
            return statement
        options = ",\n".join(f"    {name}={value!r}" for name, value in self.options)
        return f"with xr.set_options(\n{options},\n):\n" + textwrap.indent(
            statement, "    "
        )

    def matches_current(self) -> bool:
        """Check the options needed by this step, including partial old records."""
        current = xr.get_options()
        return all(current.get(name) == value for name, value in self.options)

    def check_current(self) -> None:
        """Reject a local result if the caller changed its settings during the run."""
        if not self.matches_current():
            raise RuntimeError("Xarray options changed during the calculation")

    def run_isolated(
        self, function: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> _T:
        """Keep executable model code out of the caller even when options match."""
        from erlab.extensions._routine import run_native

        arguments: dict[str, typing.Any] = dict(kwargs)
        return run_native(self, function, *args, **arguments)

    def run_local(
        self, function: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> _T:
        """Run a call that binds its options or works directly on array buffers.

        Entry and exit checks can detect a lasting change. They cannot detect
        a temporary change during evaluation. Use run_isolated for calls
        that depend on ambient xarray options.
        """
        if not self.options:
            return function(*args, **kwargs)
        if not self.matches_current():
            return self.run_isolated(function, *args, **kwargs)
        result = function(*args, **kwargs)
        self.check_current()
        return result
