"""Xarray options for executing user code in a private interpreter."""

from __future__ import annotations

import io
import tokenize
import typing
from dataclasses import dataclass

import xarray as xr

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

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


def indent_code(code: str) -> str:
    """Indent Python statements without adding spaces inside multiline tokens."""
    continuation = {
        line
        for token in tokenize.generate_tokens(io.StringIO(code).readline)
        for line in range(token.start[0] + 1, token.end[0] + 1)
    }
    return "\n".join(
        f"    {line}" if line.strip() and i not in continuation else line
        for i, line in enumerate(code.split("\n"), 1)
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

    def wrap_code(self, statement: str) -> str:
        """Use the recorded settings while the notebook evaluates this step."""
        if not self.options:
            return statement
        options = ",\n".join(f"    {name}={value!r}" for name, value in self.options)
        return f"with xr.set_options(\n{options},\n):\n{indent_code(statement)}"
