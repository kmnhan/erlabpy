"""Momentum-space and path-based provenance operations."""

from __future__ import annotations

import typing

import numpy as np
import pydantic

import erlab
from erlab._provenance._calls import (
    Call,
    CallOperation,
    InputRef,
    MetadataMethod,
    MetadataSetterOperation,
    SetAttribute,
)
from erlab._provenance._model import (
    ConsoleOperationPattern,
    ProvenanceFloatSequenceMapping,
    ProvenanceHashablePair,
    ProvenanceHashableTuple,
    _format_derivation_value,
)

if typing.TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Mapping

    import xarray as xr

    from erlab._provenance._kspace_conversion import KspaceConversionEdit


class KspaceConfigurationOperation(CallOperation):
    option_independent = True
    op: typing.Literal["kspace_configuration"] = "kspace_configuration"
    history_output_name: typing.ClassVar[str] = "derived"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            accessor_path=("kspace", "as_configuration"),
            fields=("configuration",),
        ),
    )
    configuration: int

    @pydantic.field_validator("configuration")
    @classmethod
    def _validate_configuration(cls, value: int) -> int:
        return int(erlab.constants.AxesConfiguration(int(value)))

    def invocation(self) -> Call:
        return Call.method("kspace.as_configuration", args=(self.configuration,))

    def derivation_label(self) -> str:
        configuration = erlab.constants.AxesConfiguration(self.configuration)
        return f"Set kspace configuration({int(configuration)} {configuration.name})"


class KspaceWorkFunctionOperation(MetadataSetterOperation):
    option_independent = True
    op: typing.Literal["kspace_work_function"] = "kspace_work_function"
    history_output_name: typing.ClassVar[str] = "derived"
    work_function: float

    def derivation_label(self) -> str:
        return f"Set analyzer work function({self.work_function:g} eV)"

    batch_available: typing.ClassVar[bool] = True

    def assignment(self) -> SetAttribute:
        return SetAttribute("kspace", "analyzer_work_function", self.work_function)


class KspaceInnerPotentialOperation(MetadataSetterOperation):
    option_independent = True
    op: typing.Literal["kspace_inner_potential"] = "kspace_inner_potential"
    history_output_name: typing.ClassVar[str] = "derived"
    inner_potential: float

    def derivation_label(self) -> str:
        return f"Set inner potential({self.inner_potential:g} eV)"

    batch_available: typing.ClassVar[bool] = True

    def assignment(self) -> SetAttribute:
        return SetAttribute("kspace", "inner_potential", self.inner_potential)


class KspaceSetNormalOperation(MetadataSetterOperation):
    option_independent = True
    op: typing.Literal["kspace_set_normal"] = "kspace_set_normal"
    history_output_name: typing.ClassVar[str] = "derived"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            accessor_path=("kspace", "set_normal"),
            fields=("alpha", "beta", "alpha_scale", "beta_scale"),
            defaults={"delta": None, "alpha_scale": None, "beta_scale": None},
        ),
    )
    alpha: float
    beta: float
    delta: float | None = None
    alpha_scale: float | None = None
    beta_scale: float | None = None

    @property
    def kwargs(self) -> dict[str, float]:
        kwargs = {"alpha": self.alpha, "beta": self.beta}
        if self.delta is not None:
            kwargs["delta"] = self.delta
        # Omission preserves the source scale. An explicit 1.0 resets it.
        if self.alpha_scale is not None:
            kwargs["alpha_scale"] = self.alpha_scale
        if self.beta_scale is not None:
            kwargs["beta_scale"] = self.beta_scale
        return kwargs

    def derivation_label(self) -> str:
        return f"Set normal emission({_format_derivation_value(self.kwargs)})"

    def assignment(self) -> MetadataMethod:
        return MetadataMethod(Call.method("kspace.set_normal", kwargs=self.kwargs))


class KspaceConvertOperation(CallOperation):
    op: typing.Literal["kspace_convert"] = "kspace_convert"
    history_output_name: typing.ClassVar[str] = "converted"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            accessor_path=("kspace", "convert"),
            fields=("bounds", "resolution"),
            defaults={
                "bounds": None,
                "resolution": None,
                "method": "linear",
                "silent": True,
                "jacobian": False,
            },
        ),
    )
    bounds: dict[str, tuple[float, float]] | None = None
    resolution: dict[str, float] | None = None
    method: str = "linear"
    silent: bool = True
    jacobian: bool = False

    @classmethod
    def tool_edit_type(cls) -> type[KspaceConversionEdit]:
        from erlab._provenance._kspace_conversion import KspaceConversionEdit

        return KspaceConversionEdit

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        kwargs: dict[str, typing.Any] = {}
        if self.bounds is not None:
            kwargs["bounds"] = self.bounds
        if self.resolution is not None:
            kwargs["resolution"] = self.resolution
        if self.method != "linear":
            kwargs["method"] = self.method
        if not self.silent:
            kwargs["silent"] = self.silent
        if self.jacobian:
            kwargs["jacobian"] = True
        return kwargs

    def invocation(self) -> Call:
        return Call.method("kspace.convert", kwargs=self.kwargs)

    def evaluate(self, operands: Mapping[str, xr.DataArray]) -> xr.DataArray:
        from erlab._provenance import _kspace_memory

        # Refresh can change the grid and the memory available since acceptance.
        _kspace_memory.validate_kspace_conversion_memory(
            operands["data"],
            bounds=self.bounds,
            resolution=self.resolution,
            jacobian=self.jacobian,
        )
        return super().evaluate(operands)

    def derivation_label(self) -> str:
        return f"Convert to momentum({_format_derivation_value(self.kwargs)})"


def _validate_roi_dimensions(
    data: xr.DataArray, dims: Iterable[Hashable], required_coords: tuple[Hashable, ...]
) -> None:
    for dim in dims:
        if dim not in data.dims:
            raise ValueError(
                f"ROI dimension {dim!r} is missing. Restore the dimension "
                "or draw a new ROI on the available axes."
            )
    # xarray supplies positional indices when an explicit coordinate disappears.
    # Keep those indices usable for ROIs drawn on axes without labels.
    for dim in required_coords:
        if dim not in data.coords or data.coords[dim].dims != (dim,):
            raise ValueError(
                f"Restore the {dim!r} coordinate before applying this ROI "
                "or draw a new ROI on the current axes."
            )


class SliceAlongPathOperation(CallOperation):
    op: typing.Literal["slice_along_path"] = "slice_along_path"
    history_output_name: typing.ClassVar[str] = "path_slice"
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.interpolate.slice_along_path",
            fields=("vertices", "step_size", "dim_name"),
            defaults={"dim_name": "path"},
            ignored_defaults={"interp_kwargs": None},
        ),
    )
    vertices: ProvenanceFloatSequenceMapping = pydantic.Field(default_factory=dict)
    step_size: float
    dim_name: str
    required_coords: ProvenanceHashableTuple = pydantic.Field(
        default=(), exclude_if=lambda value: not value
    )

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return {
            "vertices": self.vertices,
            "step_size": self.step_size,
            "dim_name": self.dim_name,
        }

    def validate_input(self, data: xr.DataArray) -> None:
        _validate_roi_dimensions(data, self.vertices, self.required_coords)
        if not np.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("Enter a positive, finite step size for the path.")
        if not self.dim_name.strip():
            raise ValueError("Enter a name for the path dimension.")
        if self.dim_name in data.dims or self.dim_name in data.coords:
            raise ValueError(
                f"The name {self.dim_name!r} is already in use. "
                "Choose a new name for the path dimension."
            )
        lengths = {len(values) for values in self.vertices.values()}
        if len(lengths) != 1 or min(lengths) < 2:
            raise ValueError("Specify at least two path vertices on every ROI axis.")
        if not all(np.isfinite(values).all() for values in self.vertices.values()):
            raise ValueError("Use finite coordinates for the path vertices.")

    def evaluate(self, operands: Mapping[str, xr.DataArray]) -> xr.DataArray:
        self.validate_input(operands["data"])
        return super().evaluate(operands)

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.interpolate.slice_along_path,
            args=(InputRef("data"),),
            kwargs=self.kwargs,
        )

    def derivation_label(self) -> str:
        return f"Slice Along ROI Path({_format_derivation_value(self.kwargs)})"


class MaskWithPolygonOperation(CallOperation):
    op: typing.Literal["mask_with_polygon"] = "mask_with_polygon"
    history_output_name: typing.ClassVar[str] = "masked"
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.mask.mask_with_polygon",
            fields=("vertices", "dims"),
            defaults={"invert": False, "drop": False},
        ),
    )
    vertices: list[tuple[float, float]]
    dims: ProvenanceHashablePair
    invert: bool = False
    drop: bool = False
    required_coords: ProvenanceHashableTuple = pydantic.Field(
        default=(), exclude_if=lambda value: not value
    )

    @pydantic.field_validator("vertices", mode="before")
    @classmethod
    def _decode_vertices(cls, value: typing.Any) -> typing.Any:
        # Earlier records can encode the entire polygon or individual pairs as tuples.
        return cls._decode_stored_field(value)

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return {
            "vertices": np.asarray(self.vertices),
            "dims": self.dims,
            "invert": self.invert,
            "drop": self.drop,
        }

    def validate_input(self, data: xr.DataArray) -> None:
        _validate_roi_dimensions(data, self.dims, self.required_coords)
        if self.dims[0] == self.dims[1]:
            raise ValueError("Use two different ROI dimensions for the polygon.")
        # Older ROI dialogs also used two points to select a line.
        if len(set(self.vertices)) < 2:
            raise ValueError("Specify at least two distinct vertices for the mask.")
        if not np.isfinite(self.vertices).all():
            raise ValueError("Use finite coordinates for the polygon vertices.")

    def evaluate(self, operands: Mapping[str, xr.DataArray]) -> xr.DataArray:
        self.validate_input(operands["data"])
        return super().evaluate(operands)

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.mask.mask_with_polygon,
            args=(InputRef("data"),),
            kwargs=self.kwargs,
        )

    def derivation_label(self) -> str:
        return f"Mask with ROI({_format_derivation_value(self.kwargs)})"
