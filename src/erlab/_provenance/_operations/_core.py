"""Script-backed and model-fitting provenance operations."""

from __future__ import annotations

import ast
import keyword
import typing
from dataclasses import dataclass

import numpy as np
import pydantic

import erlab
from erlab._provenance._calls import Call, CallOperation, InputRef
from erlab._provenance._code import (
    _REPLAY_FRAMEWORK_IMPORTS,
    _provenance_value_code,
    _simplify_display_code,
)
from erlab._provenance._model import (
    DerivationEntry,
    NullableProvenanceHashable,
    ProvenanceHashable,
    ProvenanceMapping,
    ReplayStep,
    ToolProvenanceOperation,
)
from erlab._provenance._records import Application
from erlab._provenance._settings import ExecutionSettings, indent_code

if typing.TYPE_CHECKING:
    import types
    from collections.abc import Collection, Hashable, Iterator, Mapping

    import xarray as xr


def _run_python(
    codes: tuple[str | Application, ...],
    name: str,
    inputs: dict[str, xr.DataArray],
    shared: Mapping[str, str],
    trusted: bool,
) -> xr.DataArray:
    from erlab.extensions._routine import run_stored_python

    return run_stored_python(
        ExecutionSettings(), _run_script, codes, name, inputs, shared, trusted
    )


def _run_script(
    codes: tuple[str | Application, ...],
    active_name: str,
    inputs: dict[str, xr.DataArray],
    shared_inputs: Mapping[str, str],
    trusted: bool,
) -> xr.DataArray:
    """Execute approved script blocks in one private namespace without Qt."""
    import builtins
    import importlib

    import xarray as xr

    from erlab._provenance._code import (
        _REPLAY_ALIASES,
        _SCRIPT_REPLAY_ALLOWED_BUILTINS,
        _code_uses_name_any_scope,
        _compile_untrusted_script_replay_code,
        _script_replay_import_names,
    )
    from erlab._provenance._model import operation_context
    from erlab._provenance._replay import ReplayGraphError

    compiled_codes: list[types.CodeType | Application] = []
    for code in codes:
        if isinstance(code, Application):
            compiled_codes.append(code)
        elif trusted:
            compiled_codes.append(
                compile(
                    code, "<ImageTool script provenance>", "exec", dont_inherit=True
                )
            )
        else:
            compiled_codes.append(_compile_untrusted_script_replay_code(code))
    statements = [code for code in codes if isinstance(code, str)]
    replay_builtins = vars(builtins) if trusted else _SCRIPT_REPLAY_ALLOWED_BUILTINS
    namespace: dict[str, typing.Any] = {
        "__builtins__": replay_builtins,
        "erlab": erlab,
        "np": np,
        "numpy": np,
        "xr": xr,
        "xarray": xr,
        "__erlab_replay_import_erlab": erlab,
        "__erlab_replay_import_numpy": np,
        "__erlab_replay_import_xarray": xr,
    }
    if not trusted and any(
        "lmfit" in _script_replay_import_names(code) for code in statements
    ):
        namespace["__erlab_replay_import_lmfit"] = importlib.import_module("lmfit")
    for alias, target in _REPLAY_ALIASES.items():
        if not any(_code_uses_name_any_scope(code, alias) for code in statements):
            continue
        value: typing.Any = erlab
        for attr in target.split(".")[1:]:
            value = getattr(value, attr)
        namespace[alias] = value
    for name, value in inputs.items():
        namespace[name] = (
            namespace[shared_inputs[name]]
            if name in shared_inputs
            else value.copy(deep=True)
        )
    for index, block in enumerate(compiled_codes, start=1):
        if isinstance(block, Application):
            ((_, receiver),) = block.operands
            namespace[receiver] = block.apply(namespace)
            continue
        with operation_context(f"Python block {index} for {active_name}"):
            exec(block, namespace, namespace)  # noqa: S102
    if active_name not in namespace:
        raise ReplayGraphError(
            f"Script provenance did not create active variable {active_name!r}"
        )
    result = namespace[active_name]
    if not isinstance(result, xr.DataArray):
        raise ReplayGraphError(
            f"Script provenance did not produce an xarray.DataArray for {active_name!r}"
        )
    return result


def _inline_python_step(
    code: str, operands: dict[str, str], output: str, reserved: Collection[str]
) -> str | None:
    """Bind a straight-line Python step directly to its notebook inputs."""
    if not all(name.isidentifier() for name in operands.values()):
        return None
    module = ast.parse(_simplify_display_code(code, protected_output="result"))
    if any(
        isinstance(node, ast.Lambda | ast.comprehension | ast.NamedExpr)
        for node in ast.walk(module)
    ):
        return None
    lines = []
    for stmt in module.body:
        if isinstance(stmt, ast.Import):
            source = ast.unparse(stmt)
            name = stmt.names[0].asname or stmt.names[0].name
            if _REPLAY_FRAMEWORK_IMPORTS.get(name) != source or name in operands:
                return None
            lines.append(source)
            continue
        if not isinstance(stmt, ast.Assign | ast.Expr):
            return None
        if isinstance(stmt, ast.Assign) and (
            len(stmt.targets) != 1 or isinstance(stmt.targets[0], ast.Tuple | ast.List)
        ):
            return None
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                node.id = (
                    output if node.id == "result" else operands.get(node.id, node.id)
                )
        if isinstance(stmt, ast.Assign) and isinstance(
            target := stmt.targets[0], ast.Name
        ):
            if target.id == "result":
                if stmt is not module.body[-1] and output in operands.values():
                    return None
                target.id = output
            elif (
                isinstance(stmt.value, ast.Name) and stmt.value.id in operands.values()
            ):
                # A selected step can give the same input several local names.
                operands[target.id] = stmt.value.id
                continue
            elif (
                target.id in reserved
                or target.id in operands.values()
                or target.id == output
            ):
                return None
            else:
                operands.pop(target.id, None)
        lines.append(ast.unparse(stmt))
    return "\n".join(lines)


class PythonOperation(ToolProvenanceOperation):
    """A user expression or block with explicit, ordered graph operands."""

    op: typing.Literal["python"] = "python"
    code: str
    slots: tuple[str, ...] = ()
    # Receiver, native transform and the following statements in this scope.
    continuation: tuple[tuple[str, ReplayStep, str], ...] = pydantic.Field(
        default=(), exclude_if=lambda value: not value
    )
    history_output_name: typing.ClassVar[str] = "derived"

    @pydantic.model_validator(mode="after")
    def _validate_code(self) -> typing.Self:
        from erlab._provenance._replay import _can_interleave

        names = ("data", "result", *self.slots)
        if len(set(names)) != len(names) or any(
            not name.isidentifier() or keyword.iskeyword(name) for name in self.slots
        ):
            raise ValueError("Expected distinct input names")
        try:
            body = ast.parse(self.code).body
            for name, step, source in self.continuation:
                if (
                    not name.isidentifier()
                    or keyword.iskeyword(name)
                    or name in _REPLAY_FRAMEWORK_IMPORTS
                    or not _can_interleave(step)
                ):
                    raise ValueError("Expected a unary transform in this Python step")
                ast.parse(source)
        except SyntaxError as exc:
            raise ValueError(str(exc)) from exc
        if not body:
            raise ValueError("Enter an expression or assign the output to result.")
        return self

    def input_slots(self) -> tuple[str, ...]:
        return self.slots

    def editable_code(self) -> str:
        """Show the complete calculation, including intervening transforms."""
        lines = [self.code]
        for name, step, code in self.continuation:
            lines.append(
                step.operation.replay_code(name, output_name=name, source_name=name)
            )
            if code:
                lines.append(code)
        return "\n".join(lines)

    def _statements(self) -> str:
        body = ast.parse(self.code).body
        if len(body) == 1 and isinstance(body[0], ast.Expr):
            return f"result = ({ast.unparse(body[0].value)})"
        return self.code

    def apply(
        self, data: xr.DataArray, *, authorization: object | None = None
    ) -> xr.DataArray:
        return self.apply_with_inputs(data, {}, authorization=authorization)

    def apply_with_inputs(
        self,
        data: xr.DataArray,
        inputs: Mapping[str, xr.DataArray],
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        from erlab._code_trust import execution_capability_allows
        from erlab._provenance._trust import provenance_operation_code_trust_entries

        if not execution_capability_allows(
            authorization, provenance_operation_code_trust_entries(self)
        ):
            raise PermissionError("This Python step requires approval.")
        if set(inputs) != set(self.slots):
            raise ValueError("The Python step needs its recorded inputs.")
        blocks: list[str | Application] = [
            self.code if self.continuation else self._statements()
        ]
        for name, step, code in self.continuation:
            blocks.append(Application.from_inputs(step.operation, (("data", name),)))
            if code:
                blocks.append(code)
        return _run_python(
            tuple(blocks),
            "result",
            {"data": data, **inputs},
            {},
            True,
        )

    def derivation_label(self) -> str:
        return "Python"

    def derivation_entry(self) -> DerivationEntry:
        return DerivationEntry(
            self.derivation_label(), self.editable_code(), copyable=True
        )

    def _statement_replay_code_with_inputs(
        self,
        input_name: str,
        inputs: Mapping[str, str],
        *,
        output_name: str,
        source_name: str | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        body = self.editable_code() if self.continuation else self._statements()
        operands = {"data": input_name, **{key: inputs[key] for key in self.slots}}
        direct = _inline_python_step(body, operands.copy(), output_name, reserved_names)
        if direct is not None:
            return direct

        # Keep local definitions and conflicting names scoped to this step.
        parameters = ", ".join(operands)
        args = ", ".join(operands.values())
        function = "apply_step"
        while function in (*reserved_names, *operands.values(), output_name):
            function += "_"
        return (
            f"def {function}({parameters}):\n"
            f"{indent_code(body)}\n"
            "    return result\n\n"
            f"{output_name} = {function}({args})"
        )


class ScriptCodeOperation(ToolProvenanceOperation):
    op: typing.Literal["script_code"] = "script_code"
    label: str
    code: str | None
    copyable: bool = True
    visible: bool = True
    # This is a code-generation hint. Serialized values do not establish origin or
    # trust.
    uses_implicit_framework_imports: bool = pydantic.Field(
        default=False,
        exclude_if=lambda value: not value,
    )

    live_applicable: typing.ClassVar[bool] = False

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        raise TypeError(
            "script_code operations do not support live updates from ImageTool data"
        )

    def derivation_entry(self) -> DerivationEntry:
        return DerivationEntry(self.label, self.code, self.copyable)


_MODEL_FIT_MODEL_NAMES = (
    "FermiEdgeModel",
    "MultiPeakModel",
    "PolynomialModel",
    "StepEdgeModel",
    "SymmetrizedGapModel",
    "TLLModel",
)


class _ModelFitParameterSpec(pydantic.BaseModel):
    """Serializable scalar or one-dimensional parameter initialization."""

    value: float | tuple[float, ...] | None = None
    minimum: float | tuple[float, ...] | None = None
    maximum: float | tuple[float, ...] | None = None
    vary: bool = True
    expr: str | None = None

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="after")
    def _validate_parameter(self) -> typing.Self:
        if self.expr is not None:
            if not self.expr.strip():
                raise ValueError("model-fit parameter expressions must not be empty")
            if any(
                value is not None for value in (self.value, self.minimum, self.maximum)
            ):
                raise ValueError("expression parameters cannot define values or bounds")
            if not self.vary:
                raise ValueError("expression parameters cannot define vary=False")
            return self
        if self.value is None:
            raise ValueError("model-fit parameters must define a value or expression")

        sequence_lengths: set[int] = set()
        for field_name in ("value", "minimum", "maximum"):
            field_value = getattr(self, field_name)
            if isinstance(field_value, tuple):
                if not field_value:
                    raise ValueError(
                        f"model-fit parameter {field_name} arrays must not be empty"
                    )
                sequence_lengths.add(len(field_value))
            if field_value is not None and any(
                np.isnan(item)
                for item in (
                    field_value if isinstance(field_value, tuple) else (field_value,)
                )
            ):
                raise ValueError(
                    f"model-fit parameter {field_name} must not contain NaN"
                )
            if (
                field_name == "value"
                and field_value is not None
                and any(
                    not np.isfinite(item)
                    for item in (
                        field_value
                        if isinstance(field_value, tuple)
                        else (field_value,)
                    )
                )
            ):
                raise ValueError("model-fit parameter values must be finite")
        if len(sequence_lengths) > 1:
            raise ValueError("model-fit parameter arrays must have equal lengths")
        return self

    @property
    def has_array_value(self) -> bool:
        return any(
            isinstance(value, tuple)
            for value in (self.value, self.minimum, self.maximum)
        )

    def argument(self) -> typing.Any:
        """Return the xarray-lmfit parameter or its bounds and constraints."""
        if self.expr is not None:
            return {"expr": self.expr}
        if self.minimum is None and self.maximum is None and self.vary:
            return self.value
        fields: dict[str, typing.Any] = {"value": self.value}
        if self.minimum is not None:
            fields["min"] = self.minimum
        if self.maximum is not None:
            fields["max"] = self.maximum
        if not self.vary:
            fields["vary"] = False
        return fields


def _model_fit_value_code(
    value: float | tuple[float, ...],
    *,
    input_name: str,
    broadcast_dim: Hashable | None,
) -> str:
    if not isinstance(value, tuple):
        return _provenance_value_code(value)
    if broadcast_dim is None:  # pragma: no cover - operation validation guard.
        raise ValueError("array-valued parameters require a broadcast dimension")
    broadcast_dim_code = _provenance_value_code(broadcast_dim)
    values_code = _provenance_value_code(list(value))
    return "\n".join(
        (
            "xr.DataArray(",
            f"    {values_code},",
            f"    coords={{{broadcast_dim_code}: "
            f"{input_name}.get_index({broadcast_dim_code})}},",
            f"    dims=({broadcast_dim_code},),",
            ")",
        )
    )


def _model_fit_parameter_entry_code(
    parameter: _ModelFitParameterSpec,
    *,
    input_name: str,
    broadcast_dim: Hashable | None,
) -> list[str]:
    def render(value):
        return _model_fit_value_code(
            value, input_name=input_name, broadcast_dim=broadcast_dim
        )

    argument = parameter.argument()
    if not isinstance(argument, dict):
        return render(argument).splitlines()
    if "expr" in argument:
        return [repr(argument)]
    lines = ["{"]
    for name, field in argument.items():
        value = render(field)
        value_lines = value.splitlines()
        if len(value_lines) == 1:
            lines.append(f"    {name!r}: {value},")
            continue
        lines.append(f"    {name!r}: {value_lines[0]}")
        lines.extend(f"    {line}" for line in value_lines[1:-1])
        lines.append(f"    {value_lines[-1]},")
    lines.append("}")
    return lines


def _model_fit_parameters_code(
    parameters: Mapping[str, _ModelFitParameterSpec],
    *,
    input_name: str,
    broadcast_dim: Hashable | None,
) -> str:
    """Return readable xarray-lmfit parameter mapping code."""
    lines = ["{"]
    for name, parameter in parameters.items():
        entry_lines = _model_fit_parameter_entry_code(
            parameter,
            input_name=input_name,
            broadcast_dim=broadcast_dim,
        )
        if len(entry_lines) == 1:
            lines.append(f"    {name!r}: {entry_lines[0]},")
            continue
        lines.append(f"    {name!r}: {entry_lines[0]}")
        lines.extend(f"    {line}" for line in entry_lines[1:-1])
        lines.append(f"    {entry_lines[-1]},")
    lines.append("}")
    return "\n".join(lines)


class _FitOperation(CallOperation):
    """Check stored fit code at execution, including direct graph evaluation."""

    def _require_approval(self, authorization: object | None, message: str) -> None:
        from erlab._code_trust import execution_capability_allows
        from erlab._provenance._trust import provenance_operation_code_trust_entries

        entries = provenance_operation_code_trust_entries(self)
        if not execution_capability_allows(authorization, entries):
            raise PermissionError(message)

    def invocation(self, *, authorization: object | None = None) -> Call:
        raise NotImplementedError

    def apply(
        self, data: xr.DataArray, *, authorization: object | None = None
    ) -> xr.DataArray:
        return self.apply_with_inputs(data, {}, authorization=authorization)

    def apply_with_inputs(
        self,
        data: xr.DataArray,
        inputs: Mapping[str, xr.DataArray],
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        return self.evaluate({**inputs, "data": data}, authorization=authorization)

    def evaluate(
        self,
        operands: Mapping[str, xr.DataArray],
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        from erlab._provenance._settings import ExecutionSettings
        from erlab._provenance._trust import provenance_operation_requires_code_trust

        # Construct the call in the worker too. Decoding an lmfit result
        # evaluates its model before the correction itself starts.
        if authorization is not None and provenance_operation_requires_code_trust(self):
            from erlab.extensions._routine import run_stored_python

            # A lazy fit evaluates its constraints only when its chunks run.
            return run_stored_python(
                ExecutionSettings.capture(), self._evaluate_fit, operands, authorization
            )
        return self._evaluate_fit(operands, authorization)

    def _evaluate_fit(
        self, operands: Mapping[str, xr.DataArray], authorization: object | None
    ) -> xr.DataArray:
        return self.invocation(authorization=authorization).evaluate(operands)


class FitParameterSelectionOperation(CallOperation):
    """Select a named output from an accepted set of fit results."""

    op: typing.Literal["fit_parameter_selection"] = "fit_parameter_selection"
    parameter: str = pydantic.Field(min_length=1)
    output: typing.Literal["value", "stderr", "value_valid_stderr"] = "value"

    selection: tuple[ProvenanceHashable, int, int] | None = None

    @classmethod
    def tool_edit_type(cls) -> type[FitRangeEdit]:
        return FitRangeEdit

    def invocation(self) -> Call:
        data = InputRef("data")
        if self.selection is not None:
            row, lo, hi = self.selection
            data = InputRef(
                "data", (Call.indexed_method("isel", {row: slice(lo, hi)}),)
            )
        return Call.function(
            erlab.analysis.fit.select_parameter,
            args=(data, self.parameter),
            kwargs={} if self.output == "value" else {"output": self.output},
        )

    def evaluate(self, operands: Mapping[str, xr.DataArray]) -> xr.DataArray:
        result = super().evaluate(operands)
        if self.selection is not None:
            # The full table has the union of the fitted parameter names. Keep
            # an unfitted range blank, but reject a parameter that is available
            # only in rows outside the range. Errors can be missing for valid fits.
            axis, lo, hi = self.selection
            selected = operands["data"].isel({axis: slice(lo, hi)})
            values = selected.isel({selected.dims[-1]: 0})
            column = values.sel({values.dims[-1]: self.parameter})
            if bool(column.isnull().all()) and bool(values.notnull().any()):
                raise ValueError(
                    f"The selected fits have no parameter {self.parameter!r}"
                )
        return result

    def preferred_replay_output_name(self) -> str:
        return "parameter_stderr" if self.output == "stderr" else "parameter_values"

    def _recorded_output_name(self) -> str:
        return self.preferred_replay_output_name()

    def derivation_label(self) -> str:
        label = {
            "value": "values",
            "stderr": "standard errors",
            "value_valid_stderr": "values with valid standard errors",
        }[self.output]
        return f"Select {self.parameter!r} parameter {label}"


@dataclass(frozen=True)
class FitRangeEdit:
    """Change the plotted row range without invalidating any fitted curve."""

    selection: tuple[ProvenanceHashable, int, int] | None

    def history(
        self,
        before: tuple[ToolProvenanceOperation, ...],
        after: tuple[ToolProvenanceOperation, ...],
    ) -> Iterator[tuple[str, FitRangeEdit, FitRangeEdit]]:
        previous = typing.cast("FitParameterSelectionOperation", before[0]).selection
        if previous != self.selection:
            yield "range", FitRangeEdit(previous), self

    def apply(
        self, group: tuple[ToolProvenanceOperation, ...]
    ) -> tuple[FitParameterSelectionOperation]:
        if len(group) != 1 or not isinstance(group[0], FitParameterSelectionOperation):
            raise ValueError("Expected a fitted parameter view")
        return (group[0].model_copy(update={"selection": self.selection}),)


class ModelFitOperation(_FitOperation):
    """Fit a supported model and return the parameter table or a single output."""

    supported_models: typing.ClassVar[frozenset[str]] = frozenset(
        _MODEL_FIT_MODEL_NAMES
    )

    op: typing.Literal["model_fit"] = "model_fit"
    fit_dim: ProvenanceHashable
    model: str
    model_kwargs: ProvenanceMapping = pydantic.Field(default_factory=dict)
    parameters: dict[str, _ModelFitParameterSpec]
    method: str
    max_nfev: int | None = pydantic.Field(default=None, gt=0)
    parameter: str | None
    output: typing.Literal["value", "stderr", "value_valid_stderr"] = "value"
    broadcast_dim: NullableProvenanceHashable = None
    normalize: bool = False
    weighting: typing.Literal["none", "uncertainty"] = "none"
    scale_covar: bool = True
    uncertainty_sel: ProvenanceMapping = pydantic.Field(default_factory=dict)
    uncertainty_isel: ProvenanceMapping = pydantic.Field(default_factory=dict)

    @pydantic.model_validator(mode="after")
    def _validate_model_fit(self) -> typing.Self:
        if self.model not in self.supported_models:
            raise ValueError(f"Unsupported model-fit model {self.model!r}")
        if isinstance(self.fit_dim, str) and not self.fit_dim:
            raise ValueError("model-fit dimension must not be empty")
        if self.broadcast_dim == self.fit_dim:
            raise ValueError("model-fit and broadcast dimensions must differ")
        if not self.method.strip():
            raise ValueError("model-fit method must not be empty")
        if self.parameter == "":
            raise ValueError("model-fit output parameter must not be empty")
        if self.parameter is None and self.output != "value":
            raise ValueError("A specific fit output requires a parameter name")
        if not self.parameters:
            raise ValueError("model-fit parameters must not be empty")
        if any(not name for name in self.parameters):
            raise ValueError("model-fit parameter names must not be empty")
        if any(not isinstance(key, str) for key in self.model_kwargs):
            raise TypeError("model-fit constructor kwargs must use string keys")
        if (
            any(parameter.has_array_value for parameter in self.parameters.values())
            and self.broadcast_dim is None
        ):
            raise ValueError(
                "array-valued model-fit parameters require a broadcast dimension"
            )
        if self.weighting == "none" and (self.uncertainty_sel or self.uncertainty_isel):
            raise ValueError(
                "Unweighted model fits cannot define uncertainty selections"
            )
        return self

    def input_slots(self) -> tuple[str, ...]:
        return ("uncertainty",) if self.weighting == "uncertainty" else ()

    def apply_with_inputs(
        self,
        data: xr.DataArray,
        inputs: Mapping[str, xr.DataArray],
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        if self.weighting == "uncertainty" and "uncertainty" not in inputs:
            raise ValueError("Weighted model fits require a bound uncertainty input")
        return super().apply_with_inputs(data, inputs, authorization=authorization)

    def _model_call(self) -> Call:
        return Call.function(
            getattr(erlab.analysis.fit.models, self.model),
            kwargs=typing.cast("dict[str, typing.Any]", self.model_kwargs),
        )

    def _model(self):
        # The trust inventory compares expressions to the installed defaults.
        return self._model_call().evaluate({})

    @property
    def output_name(self) -> str:
        if self.parameter is None:
            return "fit_parameters"
        suffix = "stderr" if self.output == "stderr" else "values"
        return f"{self.parameter}_{suffix}"

    def preferred_replay_output_name(self) -> str:
        if self.parameter is None:
            return "fit_parameters"
        return "parameter_stderr" if self.output == "stderr" else "parameter_values"

    def preferred_replay_input_name(self) -> str:
        return "fit_data"

    def _fit_call(self) -> Call:
        kwargs: dict[str, typing.Any] = {
            "model": self._model_call(),
            "params": {name: spec.argument() for name, spec in self.parameters.items()},
            "parameter": self.parameter,
            "method": self.method,
        }
        if self.output != "value":
            kwargs["output"] = self.output
        if any(spec.has_array_value for spec in self.parameters.values()):
            kwargs["broadcast_dim"] = self.broadcast_dim
        if self.normalize:
            kwargs["normalize"] = True
        if self.weighting == "uncertainty":
            selections = tuple(
                Call.indexed_method(method, indexers)
                for method, indexers in (
                    ("sel", self.uncertainty_sel),
                    ("isel", self.uncertainty_isel),
                )
                if indexers
            )
            kwargs["uncertainty"] = InputRef("uncertainty", selections)
        if not self.scale_covar or self.weighting == "uncertainty":
            kwargs["scale_covar"] = self.scale_covar
        if self.max_nfev is not None:
            kwargs["max_nfev"] = self.max_nfev
        return Call.function(
            erlab.analysis.fit.fit_parameter,
            args=(InputRef("data"), self.fit_dim),
            kwargs=kwargs,
        )

    def invocation(self, *, authorization: object | None = None) -> Call:
        if any(spec.expr is not None for spec in self.parameters.values()):
            self._require_approval(
                authorization, "Model-fit parameter expressions are not authorized"
            )
        return self._fit_call()

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        return self.expression_code_with_inputs(input_name, {})

    def expression_code_with_inputs(
        self,
        input_name: str,
        inputs: Mapping[str, str],
        *,
        source_name: str | None = None,
    ) -> str:
        if self.weighting == "uncertainty" and "uncertainty" not in inputs:
            raise NotImplementedError
        # Expressions remain strings. Export never builds the model or runs a fit.
        return self._fit_call().expression(
            {**inputs, "data": input_name}, multiline=True
        )

    def derivation_label(self) -> str:
        if self.parameter is None:
            return f"Fit {self.model} and collect parameter values and standard errors"
        if self.output == "stderr":
            output = "standard errors"
        elif self.output == "value_valid_stderr":
            output = "values with valid standard errors"
        else:
            output = "values"
        return f"Fit {self.model} and extract {self.parameter!r} parameter {output}"
