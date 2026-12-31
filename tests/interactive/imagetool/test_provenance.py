import ast
import collections.abc
import copy
import csv
import functools
import itertools
import json
import pathlib
import pickle
import subprocess
import sys
import types
import typing

import numpy as np
import pytest
import xarray as xr
from pandas.errors import InvalidIndexError
from pydantic import ValidationError

import erlab
import erlab._provenance._files as imagetool_load_source
import erlab.extensions._api as extension_api
from erlab._provenance import Application, DataRevision, _code
from erlab._provenance import _model as provenance_model
from erlab._provenance._calculation import ResolutionFit
from erlab._provenance._calls import Call
from erlab._provenance._code import (
    _FIT_DATASET_MARKER,
    _MAPPING_MARKER,
    _SCRIPT_REPLAY_ALLOWED_BUILTINS,
    _TUPLE_MARKER,
    _expression_receiver_code,
    _migrate_legacy_nonuniform_restore_code,
    _provenance_value_code,
    _replace_code_identifiers,
    _simplify_display_code,
    _statement_load_count,
    _statement_store_count,
    _validate_active_name,
    _validate_script_replay_code,
)
from erlab._provenance._execution import (
    _replay,
    can_reload_with_trusted_code,
    can_reload_without_trust,
    file_load_source_status,
    replay_file_provenance,
    replay_script_provenance,
    script_provenance_replayable,
)
from erlab._provenance._files import (
    _load_file_source_data,
    _load_provenance_from_file_details,
    _load_source_details_from_file,
    _load_source_details_from_provenance,
    _register_local_callable_loader,
    _registered_local_callable_loader,
    _select_replay_input,
)
from erlab._provenance._model import (
    _OPERATION_TYPES,
    ConsoleCall,
    ConsoleOperationPattern,
    DerivationEntry,
    FileDataSelection,
    FileLoadSource,
    FileReplayCall,
    OperationGroupMarker,
    ReplayStage,
    ReplayStep,
    ScriptInput,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _as_script_replay_spec,
    _assignment_code,
    _callable_paths,
    _coerce_float_sequence,
    _console_mapping_values,
    _console_values_equal,
    _encode_provenance_hashable,
    _ensure_float_tuple,
    _format_derivation_value,
    _is_whole_array_rename_entry,
    _normalize_provenance_hashable,
    _ProvenanceDisplayContext,
    _ProvenanceOperationBlockRef,
    _ProvenanceStepRef,
    _SourceViewOperation,
    compose_display_provenance,
    compose_full_provenance,
    decode_provenance_value,
    direct_replay_input_name,
    encode_provenance_value,
    file_load,
    full_data,
    has_file_load_source,
    iter_operation_refs,
    mark_promoted_1d_source,
    operation_block_ref,
    operation_block_refs,
    operation_from_console_call,
    operation_group_range,
    operation_reorder_entry,
    operations_expression_code,
    parse_tool_provenance_operation,
    parse_tool_provenance_spec,
    public_data,
    rebase_script_input_node_uids,
    recipe,
    reorder_sections,
    replay_input_name,
    require_live_source_spec,
    restamp_operation_groups,
    script,
    selection,
    stamp_operation_group,
    strip_operation_groups,
    strip_partial_operation_groups,
    to_replay_provenance_spec,
)
from erlab._provenance._operations import (
    AffineCoordOperation,
    ArithmeticOperation,
    AssignAttrsOperation,
    AssignCoord1DOperation,
    AssignCoordFromInputOperation,
    AssignCoordsOperation,
    AssignScalarCoordOperation,
    BoxcarFilterOperation,
    ChunkOperation,
    ClipOperation,
    CoarsenOperation,
    ComputeOperation,
    ConcatOperation,
    CorrectWithEdgeOperation,
    DenoiseOperation,
    DivideByCoordOperation,
    DropScalarCoordsOperation,
    ExtensionRoutineOperation,
    FillNaOperation,
    FitParameterSelectionOperation,
    FitRow,
    FitRowsOperation,
    Float64Operation,
    GaussianFilterOperation,
    GoldFitOperation,
    ImageDerivativeOperation,
    ImageToolSelectionSourceBinding,
    InterpolationFromInputOperation,
    InterpolationOperation,
    IselOperation,
    KspaceConfigurationOperation,
    KspaceConvertOperation,
    KspaceInnerPotentialOperation,
    KspaceSetNormalOperation,
    KspaceWorkFunctionOperation,
    LeadingEdgeOperation,
    MaskWithPolygonOperation,
    ModelFitOperation,
    NormalizeOperation,
    QSelAggregationOperation,
    QSelOperation,
    ReductionOperation,
    RemoveMeshOperation,
    RenameDimsCoordsOperation,
    RenameOperation,
    ResolutionOperation,
    RotateOperation,
    ScriptCodeOperation,
    SelectCoordOperation,
    SelOperation,
    SetItemOperation,
    ShiftFromInputOperation,
    ShiftOperation,
    SliceAlongPathOperation,
    SortByOperation,
    SortCoordOrderOperation,
    SqueezeOperation,
    SwapDimsOperation,
    SymmetrizeNfoldOperation,
    SymmetrizeOperation,
    ThinOperation,
    TransposeOperation,
    UfuncOperation,
    UniformInterpolationOperation,
    _ModelFitParameterSpec,
)
from erlab._provenance._recorded_code import _emit_recorded_lineage
from erlab._provenance._records import DisplayFilter, script_input_declarations
from erlab._provenance._replay import (
    ReplayGraphError,
    ResolvedReplayInput,
    SelectedProvenanceScope,
    compile_replay_graph,
    emit_replay_code,
    selected_provenance_code,
    selected_steps_spec,
)
from erlab._provenance._trust import (
    provenance_code_payload_normalizer,
    provenance_code_trust_entries,
    provenance_operation_code_trust_entries,
    provenance_requires_code_trust,
)
from erlab.analysis.fit import _serialization as fit_serialization
from erlab.interactive._code_trust import (
    create_manifest,
    issue_execution_capability,
    new_document_trust,
)
from erlab.interactive._code_trust._api import _document_trust_after_save


def _authorize_execution(entries: tuple[typing.Any, ...]) -> object:
    _trust, capability = issue_execution_capability(new_document_trust(), entries)
    if capability is None:  # pragma: no cover - local trust always issues one.
        raise RuntimeError("Could not issue test execution capability")
    return capability


def _single_input_script(code: str) -> ToolProvenanceSpec:
    return script(
        ScriptCodeOperation(label="Run code", code=code),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )


def _exec_generated_code(
    code: str, namespace: dict[str, typing.Any]
) -> dict[str, typing.Any]:
    exec_namespace = dict(namespace)
    exec(code, exec_namespace, exec_namespace)  # noqa: S102
    return exec_namespace


def _application_code(application, names, output_name):
    roots = tuple(DataRevision(key, None, True) for key in names)
    return _emit_recorded_lineage(
        (*roots, DataRevision("output", application, False)),
        source_names=names,
        output_name=output_name,
    )


def _generated_call_names(code: str) -> tuple[str, ...]:
    def _call_name(node: ast.AST) -> str | None:
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
            if isinstance(node, ast.Call):
                return ".".join(reversed(parts))
        if not isinstance(node, ast.Name):
            return None
        parts.append(node.id)
        return ".".join(reversed(parts))

    return tuple(
        name
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        for name in [_call_name(node.func)]
        if name is not None
    )


def _assert_no_meaningless_reassignments(code: str) -> None:
    statements = ast.parse(code).body
    for statement in statements:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and isinstance(statement.value, ast.Name)
        ):
            assert statement.targets[0].id != statement.value.id

    for statement, next_statement in itertools.pairwise(statements):
        if (
            not isinstance(statement, ast.Assign)
            or len(statement.targets) != 1
            or not isinstance(statement.targets[0], ast.Name)
            or not isinstance(next_statement, ast.Assign)
            or len(next_statement.targets) != 1
            or not isinstance(next_statement.targets[0], ast.Name)
        ):
            continue
        target = statement.targets[0].id
        assert not (
            next_statement.targets[0].id == target
            and _statement_load_count(next_statement, target) == 1
        )


def _base_data() -> xr.DataArray:
    return xr.DataArray(
        np.arange(24).reshape((3, 4, 2)),
        dims=("x", "y", "z"),
        coords={
            "x": [0.0, 1.0, 2.0],
            "y": [10.0, 11.0, 12.0, 13.0],
            "z": [5.0, 6.0],
            "x_alt": ("x", ["a", "b", "c"]),
        },
        name="data",
    )


def _kspace_data() -> xr.DataArray:
    return xr.DataArray(
        np.arange(27.0).reshape(3, 3, 3),
        dims=("alpha", "beta", "eV"),
        coords={
            "alpha": [-1.0, 0.0, 1.0],
            "beta": [-1.0, 0.0, 1.0],
            "eV": [-0.2, 0.0, 0.2],
            "xi": 0.0,
            "hv": 21.2,
        },
        attrs={
            "configuration": int(erlab.constants.AxesConfiguration.Type1),
            "inner_potential": 10.0,
            "analyzer_work_function": 4.5,
        },
        name="anglemap",
    )


def _hashable_data() -> xr.DataArray:
    data = xr.DataArray(
        np.arange(12).reshape((3, 4)),
        dims=(1, ("beta", 0)),
        name="data",
    )
    return data.assign_coords(
        {"coord_1": xr.DataArray([100.0, 101.0, 102.0], dims=[1])}
    )


def _string_key_data() -> xr.DataArray:
    return xr.DataArray(
        np.arange(12).reshape((3, 4)),
        dims=("k-space", ("beta", 0)),
        coords={"k-space": [0.0, 1.0, 2.0]},
        name="data",
    )


def test_provenance_import_keeps_analysis_targets_lazy() -> None:
    code = (
        "import sys\n"
        "from erlab.interactive.imagetool import provenance\n"
        "assert 'QSelAggregationOperation' not in provenance.__all__\n"
        "assert not hasattr(provenance, 'QSelAggregationOperation')\n"
        "assert 'erlab._provenance._operations' "
        "not in sys.modules\n"
        "loaded = sorted("
        "name for name in sys.modules if name.startswith('erlab.analysis.') "
        "or name.startswith('scipy.interpolate') or name.startswith('scipy.linalg')"
        ")\n"
        "if loaded:\n"
        "    print('\\n'.join(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout == ""


def test_console_operation_lookup_loads_catalog_independently() -> None:
    code = (
        "from erlab._provenance._model import (\n"
        "    ConsoleCall, operation_from_console_call,\n"
        ")\n"
        "operation = operation_from_console_call(ConsoleCall(\n"
        "    dataarray_method='isel',\n"
        "    kwargs={'x': 0},\n"
        "    display_code='data.isel(x=0)',\n"
        "    has_extra_tracked_inputs=False,\n"
        "))\n"
        "assert operation is not None\n"
        "assert operation.op == 'isel'\n"
        "from erlab._provenance._operations import UniformInterpolationOperation\n"
        "assert UniformInterpolationOperation(sizes={'x': 3}).derivation_label()\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_public_provenance_constructors_expose_required_value_models() -> None:
    from erlab.interactive.imagetool import provenance

    selection = provenance.FileDataSelection(kind="dataarray")
    replay_call = provenance.FileReplayCall(
        kind="callable",
        target="xarray.load_dataarray",
        selection=selection,
    )
    load_source = provenance.FileLoadSource(
        path="scan.h5",
        loader_label="Load Function",
        loader_text="xarray.load_dataarray",
        kwargs_text="(none)",
        replay_call=replay_call,
    )
    stage = provenance.ReplayStage.from_source_spec(provenance.full_data())
    spec = provenance.file_load(
        start_label="Load scan",
        seed_code="import xarray\n\nderived = xarray.load_dataarray('scan.h5')",
        file_load_source=load_source,
        replay_stages=(stage,),
    )
    script_input = provenance.ScriptInput(
        name="data_0",
        provenance_spec=spec.model_dump(mode="json"),
    )

    assert script_input.parsed_provenance_spec() == spec
    assert provenance.DerivationEntry("Load scan", None).label == "Load scan"


def test_provenance_model_registers_operations_in_fresh_process() -> None:
    code = (
        "import importlib.util\n"
        "from erlab._provenance._model import (\n"
        "    FileLoadSource, FileReplayCall, ToolProvenanceSpec, file_load,\n"
        "    full_data, parse_tool_provenance_operation,\n"
        "    parse_tool_provenance_spec, script, selection,\n"
        ")\n"
        "assert importlib.util.find_spec("
        "'erlab.interactive.imagetool.provenance_operations') is None\n"
        "assert importlib.util.find_spec("
        "'erlab.interactive.imagetool.provenance_framework') is None\n"
        "payload = {\n"
        "    'schema_version': 2,\n"
        "    'kind': 'full_data',\n"
        "    'operations': [\n"
        "        {'op': 'average', 'dims': ['x']},\n"
        "        {'op': 'rename', 'name': 'avg'},\n"
        "    ],\n"
        "}\n"
        "parsed = parse_tool_provenance_spec(payload)\n"
        "from erlab._provenance._operations import (\n"
        "    QSelAggregationOperation, IselOperation, RenameOperation,\n"
        "    ScriptCodeOperation,\n"
        ")\n"
        "assert isinstance(parsed, ToolProvenanceSpec)\n"
        "assert isinstance(parsed.operations[0], QSelAggregationOperation)\n"
        "assert parsed.operations[-1] == RenameOperation(name='avg')\n"
        "assert isinstance(\n"
        "    parse_tool_provenance_operation("
        "{'op': 'rename', 'name': 'renamed'}),\n"
        "    RenameOperation,\n"
        ")\n"
        "assert selection(IselOperation(kwargs={'x': 0})).kind "
        "== 'selection'\n"
        "assert script(\n"
        "    ScriptCodeOperation(label='Step', code='derived = data'),\n"
        "    start_label='Run script',\n"
        "    active_name='derived',\n"
        ").kind == 'script'\n"
        "source = FileLoadSource(\n"
        "    path='scan.h5',\n"
        "    loader_label='xarray.load_dataarray',\n"
        "    loader_text='xarray.load_dataarray',\n"
        "    kwargs_text='',\n"
        "    replay_call=FileReplayCall(\n"
        "        kind='callable',\n"
        "        target='xarray.load_dataarray',\n"
        "        selected_index=0,\n"
        "    ),\n"
        ")\n"
        "file_spec = file_load(\n"
        "    start_label='Load data',\n"
        "    seed_code='derived = data',\n"
        "    file_load_source=source,\n"
        ")\n"
        "assert file_spec.kind == 'file'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_explicit_input_can_have_a_different_output_name() -> None:
    data = _base_data()
    spec = script(
        start_label="Use the displayed scan",
        root_input=ScriptInput(name="data"),
        active_name="derived",
    )
    result = replay_script_provenance(spec, {"data": data})
    xr.testing.assert_identical(result, data)

    # The first calculation must read data and leave it available to the caller.
    edited = spec.append_operations(AssignAttrsOperation(attrs={"sample": "test"}))
    code = edited.display_code()
    assert code is not None
    values = _exec_generated_code(code, {"data": data})
    xr.testing.assert_identical(values["derived"], data.assign_attrs(sample="test"))
    assert values["data"] is data


def test_script_replay_keeps_unused_aliases_lazy() -> None:
    code = (
        "import sys\n"
        "import numpy as np\n"
        "import xarray as xr\n"
        "from erlab.interactive._code_trust import "
        "issue_execution_capability, new_document_trust\n"
        "from erlab._provenance._execution import "
        "replay_script_provenance\n"
        "from erlab._provenance._model import "
        "ScriptInput, script\n"
        "from erlab._provenance._operations import "
        "ScriptCodeOperation\n"
        "data = xr.DataArray(np.arange(2.0), dims=('x',))\n"
        "spec = script(\n"
        "    ScriptCodeOperation(label='Subtract', "
        "code='derived = data_0 - data_1'),\n"
        "    start_label='Run script',\n"
        "    active_name='derived',\n"
        "    script_inputs=(\n"
        "        ScriptInput(name='data_0', label='A'),\n"
        "        ScriptInput(name='data_1', label='B'),\n"
        "    ),\n"
        ")\n"
        "replay_script_provenance(\n"
        "    spec, {'data_0': data, 'data_1': data},\n"
        "    authorize=lambda entries: issue_execution_capability(\n"
        "        new_document_trust(), entries\n"
        "    )[1],\n"
        ")\n"
        "loaded = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name.startswith('erlab.analysis.')\n"
        "    or name.startswith('erlab.plotting')\n"
        "    or name.startswith('matplotlib')\n"
        ")\n"
        "if loaded:\n"
        "    print('\\n'.join(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout == ""


def _file_replay_source(
    path: typing.Any = "scan.h5",
    *,
    replay_call: typing.Any = None,
) -> typing.Any:
    if replay_call is None:
        _register_local_callable_loader(xr.load_dataarray)
        replay_call = FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            kwargs={},
            selected_index=0,
        )
    return FileLoadSource(
        path=path,
        loader_label="Load Function",
        loader_text="xarray.load_dataarray",
        kwargs_text="(none)",
        replay_call=replay_call,
        load_code=None,
    )


def _file_provenance_spec(path: typing.Any = "scan.h5") -> typing.Any:
    return file_load(
        start_label="Load data from file 'scan.h5'",
        seed_code="import xarray\n\nderived = xarray.load_dataarray('scan.h5')",
        file_load_source=_file_replay_source(path),
    )


def _representative_structured_operations() -> tuple[ToolProvenanceOperation, ...]:
    edge_fit = xr.Dataset({"edge": ("x", [1.0, 2.0, 3.0])})
    vertices = np.array([[0.0, 10.0], [1.0, 11.0], [2.0, 12.0]])
    return (
        ArithmeticOperation(symbol="+", scalar=2),
        ClipOperation(min=0),
        DisplayFilter(
            operation=NormalizeOperation(dims=("x",), mode="min"), input_dims=("x", "y")
        ),
        ReductionOperation(method="std", dim="x"),
        UfuncOperation(name="sin"),
        SetItemOperation(key="temperature", value=4.0),
        ChunkOperation(chunks={"x": 2}),
        ComputeOperation(),
        Float64Operation(),
        QSelOperation(kwargs={"x": 1.0}),
        IselOperation(kwargs={"x": slice(0, 2)}),
        SelOperation(kwargs={"y": slice(10.0, 12.0)}),
        SortCoordOrderOperation(),
        SortByOperation(variables=("x",), ascending=False),
        SelectCoordOperation(coord_name="x"),
        TransposeOperation(dims=("y", "x", "z")),
        SqueezeOperation(),
        RenameOperation(name="renamed"),
        RotateOperation(angle=0.0, axes=("x", "y"), center=(0.0, 10.0)),
        DenoiseOperation(along="x", resize=(32, 48)),
        ShiftOperation(shift=0.5, negate=True, along="x"),
        QSelAggregationOperation(dims=("x",), func="sum"),
        InterpolationOperation(dim="x", values=[0.25, 0.75]),
        UniformInterpolationOperation(sizes={"x": 4}),
        LeadingEdgeOperation(fraction=0.5, dim="x"),
        DivideByCoordOperation(coord_name="x"),
        GaussianFilterOperation(sigma={"x": 0.5}),
        BoxcarFilterOperation(size={"x": 3}),
        FillNaOperation(value=0.0),
        ImageDerivativeOperation(
            method="diffn",
            kwargs={"coord": "x", "order": 2},
        ),
        RemoveMeshOperation(
            first_order_peaks=((5, 5), (5, 7), (5, 3)),
            order=1,
            n_pad=0,
            roi_hw=2,
            output="corrected",
        ),
        NormalizeOperation(dims=("x",), mode="minmax"),
        CoarsenOperation(
            dim={"x": 2},
            boundary="trim",
            side="left",
            coord_func="mean",
            reducer="mean",
        ),
        ThinOperation(mode="per_dim", factors={"x": 2}),
        SymmetrizeOperation(dim="x", center=1.0, average=True),
        SymmetrizeNfoldOperation(
            fold=4,
            axes=("x", "y"),
            center={"x": 1.0, "y": 10.0},
        ),
        CorrectWithEdgeOperation(edge_fit=edge_fit, shift_coords=False),
        GoldFitOperation(mode="poly", angle_range=(-1.0, 1.0), eV_range=(-0.2, 0.2)),
        SwapDimsOperation(mapping={"x": "x_alt"}),
        RenameDimsCoordsOperation(mapping={"x": "energy"}),
        AffineCoordOperation(coord_name="x", scale=2.0, offset=1.0),
        AssignCoordsOperation(coord_name="x", values=[0.0, 1.0, 2.0]),
        AssignScalarCoordOperation(coord_name="temperature", value=20.0),
        DropScalarCoordsOperation(names=("temperature",)),
        AssignCoord1DOperation(
            coord_name="temperature",
            dim="x",
            values=[1.0, 2.0, 3.0],
        ),
        AssignAttrsOperation(attrs={"sample": "test"}),
        ExtensionRoutineOperation(
            script_name="my_lab.py",
            source_hash="a" * 64,
            routine_id="where",
            routine_name="Where",
            parameters={},
        ),
        KspaceConfigurationOperation(configuration=2),
        KspaceWorkFunctionOperation(work_function=4.2),
        KspaceInnerPotentialOperation(inner_potential=12.0),
        KspaceSetNormalOperation(alpha=1.5, beta=-0.5, delta=2.0),
        KspaceConvertOperation(
            bounds={"kx": (-0.02, 0.02), "ky": (-0.02, 0.02)},
            resolution={"kx": 0.02, "ky": 0.02},
        ),
        SliceAlongPathOperation(
            vertices={"x": [0.0, 1.0], "y": [10.0, 11.0]},
            step_size=0.1,
            dim_name="path",
        ),
        MaskWithPolygonOperation(vertices=vertices, dims=("x", "y")),
        FitParameterSelectionOperation(parameter="c1"),
        FitRowsOperation(
            rows=(
                FitRow(
                    index=0,
                    fit_dim="x",
                    domain=(-0.75, 0.75),
                    model="PolynomialModel",
                    model_kwargs={"degree": 1},
                    parameters={
                        "c0": _ModelFitParameterSpec(value=0.0),
                        "c1": _ModelFitParameterSpec(value=1.0),
                    },
                    method="leastsq",
                    timeout=0.0,
                ),
            ),
        ),
        ResolutionOperation(
            signature=ResolutionFit(
                along="alpha",
                y_range=(-9.0, 10.0),
                eV_range=(-0.2, 0.25),
                method="leastsq",
                temp=100.0,
                resolution=0.02,
                center=0.0,
                fix_temp=True,
                fix_center=False,
                fix_resolution=False,
                bkg_slope=True,
                max_nfev=1000,
                timeout=0.0,
            )
        ),
        ModelFitOperation(
            fit_dim="x",
            model="PolynomialModel",
            model_kwargs={"degree": 1},
            parameters={
                "c0": _ModelFitParameterSpec(value=0.0),
                "c1": _ModelFitParameterSpec(value=1.0),
            },
            method="leastsq",
            parameter="c1",
        ),
    )


@pytest.mark.parametrize("resize", [32, (32, 48)])
@pytest.mark.parametrize("provider", ["auto", "cpu", "cuda", "coreml"])
def test_denoise_operation_round_trip_and_public_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    resize: int | tuple[int, int],
    provider: typing.Literal["auto", "cpu", "cuda", "coreml"],
) -> None:
    calls: list[dict[str, typing.Any]] = []

    @functools.wraps(erlab.analysis.image.ml.denoise)
    def fake_denoise(data: xr.DataArray, **kwargs: typing.Any) -> xr.DataArray:
        calls.append(kwargs)
        return data * 2

    monkeypatch.setattr(erlab.analysis.image.ml, "denoise", fake_denoise)
    operation = DenoiseOperation(
        resize=resize,
        along="beta",
        model_path=tmp_path / "model.onnx",
        tta=False,
        restore_scale=False,
        restore_size=False,
        num_threads=3,
        provider=provider,
    )
    restored = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert restored == operation
    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("eV", "beta"))
    expected = operation.apply(data)
    namespace: dict[str, typing.Any] = {"era": erlab.analysis, "data": data}
    exec(f"result = {restored.expression_code('data')}", namespace, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["result"], expected)
    assert calls == [operation.kwargs, operation.kwargs]
    assert operation.derivation_label().startswith("Denoise(")
    assert ("provider" in operation.kwargs) == (provider != "auto")


@pytest.mark.parametrize("provider", ["auto", "cpu", "cuda", "coreml"])
def test_denoise_console_capture(
    provider: typing.Literal["auto", "cpu", "cuda", "coreml"],
) -> None:
    operation = operation_from_console_call(
        ConsoleCall(
            func=erlab.analysis.image.ml.denoise,
            args=((32, 48),),
            kwargs={
                "along": "beta",
                "tta": False,
                "num_threads": 2,
                "provider": provider,
            },
            display_code="era.image.ml.denoise(data, (32, 48), along='beta')",
            has_extra_tracked_inputs=False,
        )
    )
    assert operation == DenoiseOperation(
        resize=(32, 48), along="beta", tta=False, num_threads=2, provider=provider
    )


def test_denoise_legacy_operation_uses_automatic_provider() -> None:
    operation = parse_tool_provenance_operation({"op": "denoise"})
    assert isinstance(operation, DenoiseOperation)
    assert operation.provider == "auto"
    assert "provider" not in operation.kwargs


def test_denoise_checks_model_grid_without_inference() -> None:
    operation = DenoiseOperation(along="beta", resize=(5, 7))
    data = xr.DataArray(
        np.ones((2, 3, 4)),
        dims=("scan", "beta", "eV"),
        coords={"beta": [0.2, 0.0, -0.2]},
    )
    operation.validate_batch_input(data.chunk(scan=1, beta=2, eV=2))
    with pytest.raises(ValueError, match="uniformly spaced"):
        operation.validate_batch_input(data.assign_coords(beta=[0.2, 0.0, -0.1]))
    with pytest.raises(TypeError, match="floating-point"):
        operation.validate_batch_input(data.astype(int))
    with pytest.raises(ValueError, match="beta"):
        operation.validate_batch_input(data.rename(beta="alpha"))


@pytest.mark.parametrize(("fields", "value"), [({}, 0.0), ({"value": -2.5}, -2.5)])
def test_fillna_replays_saved_scalar_on_lazy_input(fields, value) -> None:
    import dask

    operation = parse_tool_provenance_operation({"op": "fillna", **fields})
    assert operation.invocation() == Call.method("fillna", args=(value,))
    scan = xr.DataArray(
        [[np.nan, 3.0], [0.0, np.nan]],
        dims=("angle", "eV"),
        coords={"eV": [-1.0, 0.5]},
        name="scan",
        attrs={"sample": "Au"},
    )
    lazy = scan.chunk({"angle": 1})
    expected = (scan * 2).fillna(value)
    code = operation.replay_code("scan * 2", output_name="filled")
    with dask.callbacks.Callback(pretask=lambda *_: pytest.fail("Computed a chunk")):
        applied = operation.apply(lazy * 2)
        copied = _exec_generated_code(code, {"scan": lazy})["filled"]
    for result in (applied, copied):
        assert result.chunks == lazy.chunks
        xr.testing.assert_identical(result.compute(), expected)
    xr.testing.assert_identical(lazy.compute(), scan)


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("diffn", {"coord": "|eV|", "order": 3}),
        ("curvature1d", {"along": "|eV|", "a0": 0.25}),
        ("curvature", {"a0": 0.25, "factor": -1.5}),
        ("scaled_laplace", {"factor": 0.5}),
        ("minimum_gradient", {}),
    ],
)
def test_image_derivative_replays_public_call_on_each_grid(method, kwargs) -> None:
    operation = parse_tool_provenance_operation(
        {"op": "image_derivative", "method": method, "kwargs": kwargs}
    )
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    code = restored.replay_code("data", output_name="result")
    assert _generated_call_names(code).count(f"era.image.{method}") == 1
    for scale in (1.0, 1.5):
        energy = np.linspace(2.0, -0.5, 6) * scale
        if method in {"diffn", "curvature1d"}:
            energy[1] += 0.1
        data = xr.DataArray(
            np.sin(np.arange(30).reshape(5, 6)),
            dims=("alpha", "|eV|"),
            coords={"|eV|": energy},
            name="scan",
        )
        restored.validate_batch_input(data)
        expected = getattr(erlab.analysis.image, method)(data, **kwargs)
        copied = _exec_generated_code(code, {"era": erlab.analysis, "data": data})
        xr.testing.assert_identical(restored.apply(data), expected)
        xr.testing.assert_identical(copied["result"], expected)


def test_image_derivative_checks_grid_for_selected_method() -> None:
    derivative = ImageDerivativeOperation(
        method="diffn", kwargs={"coord": "x", "order": 3}
    )
    laplace = ImageDerivativeOperation(method="scaled_laplace", kwargs={"factor": 1.0})
    scan = xr.DataArray(np.ones((6, 4)), dims=("x", "y"))
    with pytest.raises(ValueError, match="not available"):
        derivative.validate_batch_input(scan.rename(x="z"))
    with pytest.raises(ValueError, match="at least 6"):
        derivative.validate_batch_input(scan[:5])
    with pytest.raises(ValueError, match="distinct"):
        derivative.validate_batch_input(scan.assign_coords(x=[1, 2, 2, 4, 5, 6]))
    with pytest.raises(ValueError, match="uniformly spaced"):
        laplace.validate_batch_input(scan.assign_coords(y=[0, 1, 3, 4]))
    with pytest.raises(ValueError, match="two-dimensional"):
        laplace.validate_batch_input(scan.expand_dims(z=2))


@pytest.mark.parametrize("output", ["corrected", "mesh"])
def test_remove_mesh_replays_selected_output_after_axis_reorder(output) -> None:
    data = xr.DataArray(
        np.arange(1.0, 287.0).reshape(13, 2, 11),
        dims=("eV", "scan", "alpha"),
        name="scan_data",
    )
    peaks = ((5, 6), (5, 11), (5, 1))
    operation = RemoveMeshOperation(
        first_order_peaks=peaks, order=1, n_pad=0, roi_hw=2, output=output
    )
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    restored.validate_batch_input(data)
    with pytest.raises(ValueError, match="out-of-bounds"):
        restored.validate_batch_input(data.isel(eV=slice(0, 11)))
    with pytest.raises(ValueError, match="alpha"):
        restored.validate_batch_input(data.rename(alpha="beta"))
    corrected, mesh = erlab.analysis.mesh.remove_mesh(
        data, first_order_peaks=peaks, order=1, n_pad=0, roi_hw=2
    )
    code = restored.replay_code("data", output_name=output)
    copied = _exec_generated_code(code, {"era": erlab.analysis, "data": data})
    assert _generated_call_names(code).count("era.mesh.remove_mesh") == 1
    xr.testing.assert_identical(copied["corrected"], corrected)
    xr.testing.assert_identical(copied["mesh"], mesh)
    xr.testing.assert_identical(restored.apply(data), copied[output])


@pytest.mark.parametrize(
    "operation",
    tuple(
        operation
        for operation in _representative_structured_operations()
        if not isinstance(operation, ExtensionRoutineOperation)
    ),
    ids=lambda operation: operation.op,
)
def test_structured_operations_generate_public_code(
    operation: ToolProvenanceOperation,
) -> None:
    try:
        code = f"derived = {operation.expression_code('data')}"
    except NotImplementedError:
        code = operation.statement_code("data", output_name="derived")

    assert "erlab.interactive.imagetool" not in code
    assert "decode_provenance_value" not in code


@pytest.mark.parametrize(
    "operation",
    [
        op
        for op in _representative_structured_operations()
        if isinstance(op, FitRowsOperation | ResolutionOperation)
    ],
    ids=lambda op: op.op,
)
def test_accepted_fit_public_code(operation, gold):
    if isinstance(operation, ResolutionOperation):
        data = gold
    else:
        x = np.linspace(-1, 1, 11)
        data = xr.DataArray(1 + 2 * x + x**2, coords={"x": x})
    restored = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    expected = restored.apply(data)
    code = restored.statement_code("scan", output_name="fitted")
    namespace = _exec_generated_code(
        code, {"scan": data, "erlab": erlab, "era": erlab.analysis, "xr": xr, "np": np}
    )
    xr.testing.assert_identical(namespace["fitted"], expected)


def _polynomial_row(index=0, *, degree=1, **options):
    return FitRow(
        index=index,
        fit_dim="x",
        domain=None,
        timeout=0.0,
        model="PolynomialModel",
        model_kwargs={"degree": degree},
        parameters={f"c{i}": {"value": 1.0} for i in range(degree + 1)},
        method="leastsq",
        **options,
    )


@pytest.mark.parametrize("weighting", ["weights", "uncertainty"])
def test_replay_normalized_fits_with_different_parameter_axes(weighting):
    # The second row uses the first fit as the starting point but drops c2.
    x = np.linspace(-1, 1, 21)
    data = xr.DataArray([2 + x + x**2, 5 - x], coords={"angle": [0, 5], "x": x})
    errors = xr.DataArray(1.5 + x, coords={"x": x})
    weights = errors if weighting == "uncertainty" else 1 / errors
    operation = FitRowsOperation(
        row_dim="angle",
        weighting=weighting,
        rows=(
            _polynomial_row(degree=2, normalize=True),
            _polynomial_row(1, seeds=(0,), iterations=2, normalize=True),
        ),
    )
    result = operation.calculate({"data": data, weighting: weights}, lambda: False)
    names = {"data": "curve", weighting: "scale"}
    values = {
        "curve": data,
        "scale": weights,
        "np": np,
        "xr": xr,
        "erlab": erlab,
        "era": erlab.analysis,
    }
    code = operation.replay_code(
        "curve", output_name="table", bound_inputs={weighting: "scale"}
    )
    copied = _exec_generated_code(code, values)
    xr.testing.assert_allclose(copied["table"], result.data)
    for index, expected in enumerate(([2, 1, 1], [5, -1])):
        curve = operation.figure_curve(result.fit, index)
        np.testing.assert_allclose(
            curve.modelfit_coefficients,
            np.asarray(expected) / float(data.isel(angle=index).mean()),
        )
        plotted = _exec_generated_code(operation.figure_code(index, names), values)
        xr.testing.assert_allclose(
            plotted["result"].modelfit_coefficients, curve.modelfit_coefficients
        )
    with pytest.raises(ValueError, match="not fitted"):
        operation.figure_code(2, names)


def test_repeated_fit_requires_approval_before_calculation():
    row = FitRow(
        index=0,
        fit_dim="x",
        domain=None,
        timeout=0.0,
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={"c0": {"value": 1.0}, "c1": {"expr": "2 * c0"}},
        iterations=2,
        execution_options={"keep_attrs": True},
        method="leastsq",
    )
    op = FitRowsOperation(rows=(row,))
    x = np.linspace(-1.0, 1.0, 21)
    data = xr.DataArray(3.0 + 6.0 * x, coords={"x": x})
    with pytest.raises(PermissionError):
        op.apply(data)
    with pytest.raises(PermissionError):
        row.evaluate({"data": data}, None, {}, lambda: False, None)
    entries = provenance_operation_code_trust_entries(op, location_prefix="operation")
    result = op.apply_with_inputs(data, {}, authorization=_authorize_execution(entries))
    code = op.statement_code("scan", output_name="fitted")
    copied = _exec_generated_code(
        code, {"scan": data, "xr": xr, "erlab": erlab, "era": erlab.analysis}
    )
    np.testing.assert_allclose(result, data, atol=1e-12)
    xr.testing.assert_allclose(copied["fitted"], result)


def test_saved_fit_rejects_inconsistent_rows_and_inputs():
    first = _polynomial_row()
    second = _polynomial_row(1, seeds=(0,))
    with pytest.raises(ValidationError, match="single curve"):
        FitRowsOperation(rows=(first, second))
    with pytest.raises(ValidationError, match="index order"):
        FitRowsOperation(row_dim="y", rows=(second, first))
    with pytest.raises(ValidationError, match="same axes"):
        FitRowsOperation(
            row_dim="y", rows=(first, second.model_copy(update={"fit_dim": "energy"}))
        )
    with pytest.raises(ValidationError, match="starting curve"):
        FitRowsOperation(row_dim="y", rows=(second,))

    op = FitRowsOperation(row_dim="y", rows=(first, second), weighting="weights")
    data = xr.DataArray(np.ones((2, 8)), dims=("y", "x"))
    with pytest.raises(ValueError, match="axes"):
        op.apply(data.rename(x="energy"))
    with pytest.raises(ValueError, match="fitted rows"):
        op.apply(data.isel(y=slice(1)))
    with pytest.raises(ValueError, match="operands"):
        op.apply(data)


def test_completed_fits_require_the_submitted_settings():
    from erlab._provenance._calculation import Calculation
    from erlab._provenance._operations._rows import CompletedFits, FittedCurve

    x = np.linspace(-1.0, 1.0, 11)
    inputs = {"data": xr.DataArray(2 + x, coords={"x": x})}
    row = _polynomial_row()
    op = FitRowsOperation(rows=(row,))
    curve = FittedCurve(op, inputs, lambda: False, None)
    assert CompletedFits((curve,)).bind(Calculation(inputs, (op,))).previous
    other = FitRowsOperation(rows=(_polynomial_row(normalize=True),))
    with pytest.raises(ValueError, match="settings"):
        CompletedFits((curve,)).bind(Calculation(inputs, (other,)))
    with pytest.raises(ValueError, match="different input data"):
        CompletedFits((curve,)).bind(Calculation({"data": inputs["data"] + 1}, (op,)))
    on_grid = FitRowsOperation(row_dim="y", rows=(row,))
    other = FittedCurve(on_grid, inputs, lambda: False, None)
    with pytest.raises(ValueError, match="different inputs"):
        CompletedFits((curve, other))


def test_extension_routine_omits_code_without_a_registered_script() -> None:
    operation = next(
        operation
        for operation in _representative_structured_operations()
        if isinstance(operation, ExtensionRoutineOperation)
    )

    assert operation.derivation_entry().code is None
    with pytest.raises(NotImplementedError):
        operation.statement_code("data", output_name="derived")


@pytest.mark.parametrize(
    "operation_factory",
    [
        lambda: BoxcarFilterOperation(size={}),
        lambda: BoxcarFilterOperation(size={"x": 0}),
        lambda: BoxcarFilterOperation(size={"x": True}),
        lambda: BoxcarFilterOperation(size={"x": 1.5}),
        lambda: BoxcarFilterOperation(size={"x": 3}, cval=np.inf),
        lambda: UniformInterpolationOperation(sizes={}),
        lambda: UniformInterpolationOperation(sizes={"x": 0}),
        lambda: UniformInterpolationOperation(sizes={"x": True}),
        lambda: UniformInterpolationOperation(sizes={"x": 1.5}),
        lambda: FillNaOperation(value=np.nan),
        lambda: ImageDerivativeOperation(
            method="diffn",
            kwargs={"coord": "x"},
        ),
        lambda: ImageDerivativeOperation(
            method="diffn",
            kwargs={"coord": "x", "order": 0},
        ),
        lambda: ImageDerivativeOperation(
            method="curvature",
            kwargs={"a0": 0.0, "factor": 1.0},
        ),
        lambda: ImageDerivativeOperation(
            method="scaled_laplace",
            kwargs={"factor": np.inf},
        ),
        lambda: ImageDerivativeOperation(
            method="scaled_laplace",
            kwargs={"factor": True},
        ),
        lambda: ImageDerivativeOperation(
            method="diffn",
            kwargs={"coord": ["x"], "order": 2},
        ),
        lambda: ImageDerivativeOperation(
            method="minimum_gradient",
            kwargs={1: 2},
        ),
        lambda: RemoveMeshOperation(
            first_order_peaks=((5, 5), (5, 7), (5, 3)),
            k=np.inf,
        ),
        lambda: RemoveMeshOperation(
            first_order_peaks=((5, 5), (5, 7), (5, 3)),
            feather=np.inf,
        ),
        lambda: RemoveMeshOperation(
            first_order_peaks=((-1, 5), (5, 7), (5, 3)),
        ),
        lambda: RemoveMeshOperation(
            first_order_peaks=((5, 5), (5, 7), (5, 3)),
            order=True,
        ),
        lambda: RemoveMeshOperation(
            first_order_peaks=((5, 5), (5, 7), (5, 3)),
            n_pad=1.5,
        ),
        lambda: RemoveMeshOperation(
            first_order_peaks=((5, 5), (5, 7), (5, 3)),
            roi_hw=False,
        ),
        lambda: RemoveMeshOperation(
            first_order_peaks=((5, 5), (5, 7), (True, 3)),
        ),
    ],
)
def test_tool_output_operations_reject_invalid_parameters(operation_factory) -> None:
    with pytest.raises((TypeError, ValidationError)):
        operation_factory()


def test_remove_mesh_operation_defers_data_dependent_peak_validation() -> None:
    operation = RemoveMeshOperation(
        first_order_peaks=((5, 5), (5, 7), (5, 3)),
    )
    payload = operation.model_dump(mode="json")
    payload["first_order_peaks"] = [[5, 5], [5, 5], [5, 3]]

    parsed = parse_tool_provenance_operation(payload)

    assert isinstance(parsed, RemoveMeshOperation)
    with pytest.raises(ValueError, match="distinct"):
        parsed.apply(xr.DataArray(np.ones((11, 11)), dims=("alpha", "eV")))


def test_uniform_interpolation_uses_current_coordinate_bounds() -> None:
    operation = UniformInterpolationOperation(sizes={"x": 5})
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [10.0, 20.0, 40.0], "y": [0.0, 1.0]},
    )
    expected = data.interp(x=np.linspace(10.0, 40.0, 5))

    xr.testing.assert_identical(
        operation.apply(data),
        expected,
    )
    namespace = _exec_generated_code(
        operation.replay_code("data", output_name="derived"),
        {"data": data, "era": erlab.analysis},
    )
    generated = namespace["derived"]
    assert isinstance(generated, xr.DataArray)
    xr.testing.assert_identical(generated, expected)


def test_assignment_code_wraps_generator_calls_without_changing_behavior() -> None:
    output_name = "generated_result_with_a_name_long_enough_to_require_wrapping"
    code = _assignment_code(
        output_name,
        "sum(value for value in range(10))",
    )
    assert "\n" in code
    namespace: dict[str, object] = {}
    exec(code, {"sum": sum, "range": range}, namespace)  # noqa: S102
    assert namespace[output_name] == 45


@pytest.mark.parametrize(
    "expression",
    [
        "(lambda value: value + 1)(2)",
        "(abs if True else float)(-2)",
        "(abs if False else float)(-2)",
        "(abs or float)(-2)",
        "(selected := abs)(-2)",
        "dict(value=(temp := 2))",
        "dict(**(temp := {'value': 2}))",
        "list((temp := range(2)))",
    ],
)
def test_assignment_code_preserves_expression_grouping(expression: str) -> None:
    output_name = "generated_result_with_a_name_long_enough_to_require_wrapping"
    code = _assignment_code(output_name, expression, line_length=40)
    assert "\n" in code
    namespace: dict[str, object] = {}
    exec(code, {}, namespace)  # noqa: S102
    assert namespace[output_name] == eval(expression)  # noqa: S307


@pytest.mark.parametrize("condition", [True, False])
def test_display_code_preserves_conditional_callable_after_temp_renaming(
    condition: bool,
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    active_name = "conditional_result_with_long_name"
    inputs = []
    for name, source_name in (("left", "source_left"), ("right", "source_right")):
        input_spec = script(
            ScriptCodeOperation(
                label="Create array",
                code=(
                    f"{active_name} = (xr.zeros_like if {condition!r} "
                    f"else xr.ones_like)({source_name}, dtype='float64')"
                ),
                copyable=True,
            ),
            start_label="Create array",
            active_name=active_name,
            script_inputs=(ScriptInput(name=source_name),),
        )
        inputs.append(
            ScriptInput(name=name, provenance_spec=input_spec.model_dump(mode="json"))
        )
    spec = script(
        ScriptCodeOperation(
            label="Add arrays", code="result = left + right", copyable=True
        ),
        start_label="Add arrays",
        active_name="result",
        script_inputs=inputs,
    )

    namespace = _exec_generated_code(
        spec.display_code(), {"source_left": data, "source_right": data, "xr": xr}
    )
    expected = 2.0 * (xr.zeros_like(data) if condition else xr.ones_like(data))
    xr.testing.assert_identical(namespace["result"], expected)


def test_operation_group_markers_round_trip_and_strip_partial_groups() -> None:
    operations = stamp_operation_group(
        (
            QSelAggregationOperation(dims=("x",)),
            SqueezeOperation(),
        ),
        kind="demo",
        group_id="group-1",
        focuses=("first", "second"),
    )

    assert operation_group_range(operations, 0, kind="demo") == (0, 2)
    assert operation_group_range(operations, 1, kind="demo") == (0, 2)
    assert operations[0].group is not None
    assert operations[0].group.focus == "first"
    assert "group" not in QSelAggregationOperation(dims=("x",)).model_dump(mode="json")

    parsed = tuple(
        parse_tool_provenance_operation(operation.model_dump(mode="json"))
        for operation in operations
    )
    assert parsed == operations

    assert strip_partial_operation_groups(operations) == operations
    partial = strip_partial_operation_groups(operations[:1])
    assert partial[0].group is None

    scrambled = strip_partial_operation_groups((operations[1], operations[0]))
    assert all(operation.group is None for operation in scrambled)

    restamped = restamp_operation_groups(operations)
    assert strip_operation_groups(restamped) == strip_operation_groups(operations)
    assert operation_group_range(restamped, 0, kind="demo") == (0, 2)
    assert restamped[0].group is not None
    assert operations[0].group is not None
    assert restamped[0].group.id != operations[0].group.id

    adjacent = restamp_operation_groups(operations + operations)
    assert operation_group_range(adjacent, 0, kind="demo") == (0, 2)
    assert operation_group_range(adjacent, 2, kind="demo") == (2, 4)
    assert adjacent[0].group is not None
    assert adjacent[2].group is not None
    assert adjacent[0].group.id != adjacent[2].group.id

    grouped_spec = full_data(*operations, QSelAggregationOperation(dims=("y",)))
    assert operation_block_ref(
        grouped_spec.operations, _ProvenanceStepRef("operation", operation_index=0)
    ) == _ProvenanceOperationBlockRef(0, 2)
    assert operation_block_ref(
        grouped_spec.operations, _ProvenanceStepRef("operation", operation_index=1)
    ) == _ProvenanceOperationBlockRef(0, 2)
    assert operation_block_ref(
        grouped_spec.operations, _ProvenanceStepRef("operation", operation_index=2)
    ) == _ProvenanceOperationBlockRef(2, 3)
    assert operation_block_refs(grouped_spec.operations) == (
        _ProvenanceOperationBlockRef(0, 2),
        _ProvenanceOperationBlockRef(2, 3),
    )
    assert (
        operation_block_ref(grouped_spec.operations, _ProvenanceStepRef("start"))
        is None
    )
    assert (
        operation_block_ref(grouped_spec.operations, _ProvenanceStepRef("operation"))
        is None
    )
    assert (
        operation_block_ref(
            grouped_spec.operations, _ProvenanceStepRef("operation", operation_index=3)
        )
        is None
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "", "id": "group", "index": 0, "size": 1},
        {"kind": "demo", "id": "", "index": 0, "size": 1},
        {"kind": "demo", "id": "group", "index": -1, "size": 1},
        {"kind": "demo", "id": "group", "index": 0, "size": 0},
        {"kind": "demo", "id": "group", "index": 1, "size": 1},
    ],
)
def test_operation_group_marker_rejects_invalid_metadata(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        OperationGroupMarker(**kwargs)


def test_operation_group_helpers_reject_broken_ranges() -> None:
    operations = stamp_operation_group(
        (
            QSelAggregationOperation(dims=("x",)),
            SqueezeOperation(),
        ),
        kind="demo",
        group_id="group-1",
    )
    plain = QSelAggregationOperation(dims=("y",))

    assert stamp_operation_group((), kind="demo") == ()
    with pytest.raises(ValueError, match="focuses must match"):
        stamp_operation_group(
            operations,
            kind="demo",
            focuses=("first",),
        )
    assert strip_operation_groups((plain,)) == (plain,)

    assert operation_group_range(operations, -1) is None
    assert operation_group_range(operations, len(operations)) is None
    assert operation_group_range((plain,), 0) is None
    assert operation_group_range(operations, 0, kind="other") is None
    assert operation_group_range((operations[1],), 0) is None

    neighbor = plain.model_copy(update={"group": operations[0].group})
    assert operation_group_range((*operations, neighbor), 0) is None

    restamped = restamp_operation_groups((operations[1],))
    assert restamped[0].group is None


def test_tool_provenance_codec_and_combinators() -> None:
    edge_fit = xr.Dataset({"edge": ("x", [1.0, 2.0, 3.0])})
    encoded = encode_provenance_value(
        {"sel": slice(1.0, 2.0), "data": _base_data(), "edge_fit": edge_fit}
    )
    decoded = decode_provenance_value(encoded)

    assert decoded["sel"] == slice(1.0, 2.0)
    xr.testing.assert_identical(decoded["data"], _base_data())
    xr.testing.assert_identical(decoded["edge_fit"], edge_fit)

    hashable_encoded = encode_provenance_value(
        {1: slice(0.0, 1.0), ("beta", 0): {"nested": [1, 2, 3]}}
    )
    assert _MAPPING_MARKER in hashable_encoded
    mapping_entries = hashable_encoded[_MAPPING_MARKER]
    assert mapping_entries[0][0] == 1
    assert mapping_entries[1][0] == {_TUPLE_MARKER: ["beta", 0]}
    assert decode_provenance_value(hashable_encoded) == {
        1: slice(0.0, 1.0),
        ("beta", 0): {"nested": [1, 2, 3]},
    }

    spec = full_data(QSelAggregationOperation(dims=("y",))).append_final_rename("avg")
    trimmed = spec.drop_trailing_rename()
    replaced = spec.append_replacement_operations(
        ThinOperation(mode="global", factor=2)
    )

    assert [op.op for op in spec.operations] == ["qsel_aggregate", "rename"]
    assert [op.op for op in trimmed.operations] == ["qsel_aggregate"]
    assert [op.op for op in replaced.operations] == ["qsel_aggregate", "thin"]

    with pytest.raises(ValidationError, match="Instance is frozen"):
        spec.kind = "selection"
    with pytest.raises(TypeError, match="ToolProvenanceOperation instances only"):
        full_data({"op": "average", "dims": ["y"]})
    with pytest.raises(TypeError, match="ToolProvenanceOperation instances only"):
        spec.append_replacement_operations(
            {"op": "thin", "mode": "global", "factor": 2}
        )


def test_tool_provenance_parse_final_payload_and_migrate_legacy_schema() -> None:
    payload = {
        "schema_version": 1,
        "kind": "full_data",
        "operations": [
            {"op": "average", "dims": {_TUPLE_MARKER: ["x"]}},
            {"op": "rename", "name": "avg"},
        ],
    }

    spec = parse_tool_provenance_spec(payload)

    assert spec is not None
    assert spec.schema_version == 3
    assert [op.op for op in spec.operations] == ["qsel_aggregate", "rename"]
    assert [op.derivation_entry().label for op in spec.operations] == [
        'Aggregate(dims=("x",), func="mean")',
        "rename('avg')",
    ]
    assert [row.entry.label for row in spec.display_rows()] == [
        "Start from current parent ImageTool data",
        'Aggregate(dims=("x",), func="mean")',
    ]
    display_code = typing.cast("str", spec.display_code())
    assert ".rename(" not in display_code
    namespace = _exec_generated_code(display_code, {"data": _base_data()})
    xr.testing.assert_identical(
        namespace["derived"].rename(None),
        _base_data().qsel.mean("x").rename(None),
    )

    dumped = spec.model_dump(mode="json")
    assert dumped["schema_version"] == 3
    assert "active_name" in dumped
    assert dumped["active_name"] is None
    assert dumped["operations"][0] == {
        "op": "qsel_aggregate",
        "dims": {_TUPLE_MARKER: ["x"]},
        "func": "mean",
    }
    assert dumped["steps"] == []
    assert spec.to_replay_spec().active_name == "derived"

    with pytest.raises(ValueError, match="cannot specify a reducer"):
        parse_tool_provenance_spec(
            {
                "kind": "full_data",
                "operations": [{"op": "average", "dims": ["x"], "func": "sum"}],
            }
        )

    with pytest.raises(ValidationError, match="Unknown provenance operation"):
        parse_tool_provenance_spec(
            {
                "kind": "full_data",
                "operations": [
                    {
                        "op": "transform",
                        "name": "average",
                        "kwargs": {"dims": ["x"]},
                    }
                ],
            }
        )

    with pytest.raises(
        ValidationError, match="script provenance specs must define `active_name`"
    ):
        parse_tool_provenance_spec(
            {
                "kind": "script",
                "start_label": "Start from current parent ImageTool data",
                "seed_code": "derived = data",
                "operations": [],
            }
        )

    with pytest.raises(
        TypeError, match="Serialized provenance operations must be a sequence"
    ):
        parse_tool_provenance_spec({"kind": "full_data", "operations": 1})

    with pytest.raises(
        TypeError, match="Serialized provenance operations must be a sequence"
    ):
        parse_tool_provenance_spec(
            {"kind": "full_data", "operations": {"op": "average", "dims": ["x"]}}
        )


@pytest.mark.parametrize(
    "helper_path",
    [
        "erlab.interactive.imagetool.slicer.restore_nonuniform_dims",
        "erlab.utils.array._restore_nonuniform_dims",
    ],
)
def test_tool_provenance_migrates_legacy_nonuniform_restore_code(helper_path) -> None:
    public = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 0.2, 1.0], "y": [0.0, 1.0]},
    )
    legacy_call = f"{helper_path}(data)"
    payload = {
        "schema_version": 2,
        "kind": "script",
        "start_label": "Restore legacy ImageTool data",
        "active_name": "derived",
        "operations": [
            {
                "op": "script_code",
                "label": "Restore nonuniform dimensions",
                "code": f"derived = {legacy_call}",
            }
        ],
    }

    spec = parse_tool_provenance_spec(payload)

    assert spec is not None
    migrated_code = spec.seed_code
    assert migrated_code is not None
    assert "erlab.interactive.imagetool.slicer.restore_nonuniform_dims" not in (
        migrated_code
    )
    assert "restore_nonuniform_dims" not in migrated_code
    namespace = _exec_generated_code(
        migrated_code,
        {"data": public, "erlab": erlab},
    )
    xr.testing.assert_identical(namespace["derived"], public)

    seed_spec = parse_tool_provenance_spec(
        {
            "schema_version": 2,
            "kind": "script",
            "start_label": "Restore legacy ImageTool data",
            "seed_code": f"derived = {legacy_call}",
            "active_name": "derived",
            "operations": [],
        }
    )
    assert seed_spec is not None
    assert seed_spec.seed_code is not None
    assert "restore_nonuniform_dims" not in seed_spec.seed_code

    file_source = FileLoadSource.model_validate(
        {
            "path": "scan.nc",
            "loader_label": "Load scan.nc",
            "loader_text": "xarray.load_dataarray",
            "kwargs_text": "{}",
            "load_code": f"derived = {legacy_call}",
        }
    )
    assert file_source.load_code is not None
    assert "restore_nonuniform_dims" not in file_source.load_code

    preserved_code = (
        f'# café: keep "{legacy_call}" as documentation\n'
        f"derived  =  {legacy_call}  # keep formatting\n"
    )
    assert _migrate_legacy_nonuniform_restore_code(preserved_code) == (
        f'# café: keep "{legacy_call}" as documentation\n'
        "derived  =  (data)  "
        "# keep formatting\n"
    )


def test_tool_provenance_migrates_legacy_parent_data_script_context() -> None:
    """Keep schema-v2 ScriptCodeOperation payloads replayable without new usage."""
    payload = {
        "schema_version": 2,
        "kind": "script",
        "start_label": "Run saved script",
        "seed_code": "derived = data",
        "active_name": "result",
        "operations": [
            {
                "op": "script_code",
                "label": "Use saved parent context",
                "code": "result = parent_data + derived",
            }
        ],
        "script_context_bindings": [
            {"operation_index": 0, "names": ["parent_data"]},
            {"operation_index": 0, "names": ["derived", "parent_data"]},
        ],
    }

    spec = parse_tool_provenance_spec(payload)

    assert spec is not None
    assert spec.schema_version == 3
    assert spec.steps[0].context_names == ("parent_data", "derived")
    assert "script_context_bindings" not in spec.model_dump(mode="json")
    data = xr.DataArray([1.0, 2.0], dims=("x",))
    xr.testing.assert_identical(
        replay_script_provenance(spec, {"data": data}, authorize=_authorize_execution),
        data + data,
    )


def test_tool_provenance_migrates_legacy_top_level_operation_context() -> None:
    payload = {
        "schema_version": 2,
        "kind": "script",
        "start_label": "Run saved script",
        "seed_code": "derived = data",
        "active_name": "derived",
        "operations": [{"op": "average", "dims": ["x"]}],
    }
    spec = parse_tool_provenance_spec(payload)

    assert spec is not None
    assert spec.steps[0].legacy_context is not None
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with xr.set_options(use_numbagg=False):
        xr.testing.assert_identical(
            replay_script_provenance(spec, {"data": data}),
            data.mean("x"),
        )


def test_tool_provenance_replays_external_schema_v2_operation_contract() -> None:
    class LegacyPluginOperation(ToolProvenanceOperation):
        op: typing.Literal["test_legacy_plugin_parent_data"] = (
            "test_legacy_plugin_parent_data"
        )

        def apply(  # type: ignore[override]
            self,
            data: xr.DataArray,
            *,
            parent_data: xr.DataArray,
        ) -> xr.DataArray:
            return data + parent_data

    _OPERATION_TYPES["test_legacy_plugin_parent_data"] = LegacyPluginOperation
    try:
        spec = parse_tool_provenance_spec(
            {
                "schema_version": 2,
                "kind": "script",
                "start_label": "Run saved plugin operation",
                "seed_code": "derived = data",
                "active_name": "derived",
                "operations": [{"op": "test_legacy_plugin_parent_data"}],
            }
        )

        assert spec is not None
        assert spec.steps[0].legacy_context is not None
        data = xr.DataArray([1.0, 2.0], dims=("x",))
        xr.testing.assert_identical(
            replay_script_provenance(spec, {"data": data}),
            data + data,
        )
    finally:
        _OPERATION_TYPES.pop("test_legacy_plugin_parent_data", None)


def test_tool_provenance_discards_saved_cosmetic_coordinate_sorting() -> None:
    spec = parse_tool_provenance_spec(
        {
            "schema_version": 2,
            "kind": "script",
            "start_label": "Run saved script",
            "seed_code": "derived = data",
            "active_name": "derived",
            "replay_stages": [
                {
                    "source_kind": "selection",
                    "operations": [
                        {"op": "isel", "kwargs": {"x": 0}},
                        {"op": "sort_coord_order"},
                    ],
                }
            ],
            "operations": [{"op": "sort_coord_order"}],
        }
    )

    assert spec is not None
    assert [operation.op for operation in spec.operations] == ["isel"]
    assert all(step.operation.op != "sort_coord_order" for step in spec.steps)
    assert "sort_coord_order" not in str(spec.model_dump(mode="json"))


@pytest.mark.parametrize("label", ["Double", "Sort coordinates to parent order"])
def test_saved_script_discards_only_the_released_coordinate_cleanup(label) -> None:
    double = "derived = derived * 2"
    offset = "derived = derived + 1"
    sort = "derived = erlab.utils.array.sort_coord_order(derived, data.coords.keys())"
    spec = parse_tool_provenance_spec(
        {
            "schema_version": 3,
            "kind": "script",
            "start_label": "Run saved script",
            "seed_code": "derived = data",
            "active_name": "derived",
            "steps": [
                {"operation": {"op": "script_code", "label": step_label, "code": code}}
                for step_label, code in (
                    (label, double),
                    ("Sort coordinates to parent order", sort),
                    ("Offset", offset),
                    ("Custom order", sort),
                )
            ],
        }
    )
    assert spec is not None
    entries = provenance_code_trust_entries(spec, location_prefix="provenance")
    assert [entry.code for entry in entries] == [double, offset, sort]

    data = xr.DataArray([1, 2], dims="x")
    code = spec.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {"data": data, "erlab": erlab})
    xr.testing.assert_identical(namespace["derived"], xr.DataArray([3, 5], dims="x"))


@pytest.mark.parametrize(
    "value",
    [
        np.datetime64("2026-03-03T10:00", "m"),
        np.array([1, 2], dtype="timedelta64[ns]"),
        np.float32(-0.0),
        np.array([np.inf, -np.inf, np.nan]),
        complex(-np.inf, np.nan),
        np.array([np.nextafter(np.longdouble(1), np.longdouble(2))]),
        np.longdouble("1.125"),
        np.clongdouble(1.125 + 2.5j),
        np.empty((2, 0, 3), dtype="uint16"),
        np.array([(3, 1.25)], dtype=[("detector", "i4"), ("gain", "f8")]),
    ],
)
def test_copied_call_preserves_calibration_literal_type_shape_and_value(value):
    data = xr.DataArray([2.0, 5.0], dims="energy")
    call = Call.method("assign_attrs", kwargs={"detector calibration": value})
    calculated = call.evaluate({"data": data})
    notebook = {"np": np, "counts": data.copy(deep=True)}
    exec("result = " + call.expression({"data": "counts"}), notebook)  # noqa: S102
    for output in (calculated, notebook["result"]):
        restored = output.attrs["detector calibration"]
        assert type(restored) is type(value)
        assert np.asarray(restored).dtype == np.asarray(value).dtype
        np.testing.assert_array_equal(restored, value)
    if isinstance(value, np.ndarray | np.datetime64):
        saved = json.loads(json.dumps(encode_provenance_value(value)))
        decoded = decode_provenance_value(saved)
        assert type(decoded) is type(value)
        assert decoded.dtype == value.dtype
        np.testing.assert_array_equal(decoded, value)
    assert not data.attrs


def test_copied_call_preserves_stride_on_a_nonidentifier_dimension():
    data = xr.DataArray(np.arange(9), dims="time of flight")
    call = Call.method("isel", kwargs={"time of flight": slice(1, -1, 2)})
    expected = xr.DataArray([1, 3, 5, 7], dims="time of flight")
    notebook = {"scan": data}
    exec("selected = " + call.expression({"data": "scan"}), notebook)  # noqa: S102
    xr.testing.assert_identical(call.evaluate({"data": data}), expected)
    xr.testing.assert_identical(notebook["selected"], expected)


def test_call_rejects_notebook_literals_and_functions_without_public_names():
    call = Call.method("assign_attrs", kwargs={"calibration": object()})
    with pytest.raises(TypeError, match="Cannot emit a Python literal"):
        call.expression({"data": "image"})

    def local_only(data):
        return data

    call = Call.function(local_only)
    with pytest.raises(ValueError, match="has no public export"):
        call.expression({})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("bias", -0.125),
        ("calibration", ("y", [2.0, 4.0], {"units": "eV", "tags": ["sample"]})),
        ((1, slice(None)), [-7, -9]),
        ({"x": [0, 2], "y": 0}, [1, 2]),
        (slice(1, None, 2), float("nan")),
    ],
)
def test_typed_literal_item_assignment_roundtrips_and_keeps_its_input(key, value):
    import copy

    source = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [0, 1, 2], "y": [2, 4]},
        name="scan",
        attrs={"origin": ["original"]},
    )
    source.coords["x"].attrs["units"] = "m"
    expected = source.copy(deep=True)
    expected[copy.deepcopy(key)] = copy.deepcopy(value)
    operation = SetItemOperation.from_literals(key, value)
    assert operation is not None
    restored = SetItemOperation.model_validate_json(operation.model_dump_json())
    if isinstance(key, dict):
        key["x"].clear()
    if isinstance(value, list):
        value.clear()
    if isinstance(value, tuple):
        value[1].clear()
        value[2]["tags"].clear()
    for captured in (operation, restored):
        xr.testing.assert_identical(captured.apply(source), expected)
        for output_name in ("edited", "source"):
            notebook = {"source": source}
            code = captured.replay_code("source", output_name=output_name)
            exec(code, notebook)  # noqa: S102
            edited = notebook[output_name]
            xr.testing.assert_identical(edited, expected)
            edited.values[:] = -100
            edited.attrs["origin"].append("edited")
            np.testing.assert_equal(source.values, np.arange(6.0).reshape(3, 2))
            assert source.attrs["origin"] == ["original"]


@pytest.mark.parametrize("key", [(slice(None), 0), "time"])
def test_bound_item_assignment_replays_an_independent_result(key):
    source = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [0, 1, 2], "y": [2, 4]},
        name="scan",
        attrs={"origin": ["original"]},
    )
    column = (source + 10)[:, 1]
    column.attrs = {"units": "s"}
    expected = source.copy(deep=True)
    expected[key] = column
    operation = SetItemOperation.from_input(key)
    assert operation is not None
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    assert restored.input_slots() == ("value",)
    application = Application.from_inputs(
        restored, (("data", "scan"), ("value", "slice"))
    )
    arrays = {"scan": source, "slice": column}
    originals = {name: array.copy(deep=True) for name, array in arrays.items()}
    xr.testing.assert_identical(application.apply(arrays), expected)
    for output_name in ("edited", "replacement", "column"):
        code = _application_code(
            application, {"scan": "replacement", "slice": "column"}, output_name
        )
        copied = _exec_generated_code(
            code, {"xr": xr, "replacement": source, "column": column}
        )
        xr.testing.assert_identical(copied[output_name], expected)
        copied[output_name].values[:] = -1
        copied[output_name].attrs["origin"].append("edited")
    for name, array in arrays.items():
        xr.testing.assert_identical(array, originals[name])


def test_item_assignment_distinguishes_a_null_literal_from_an_input():
    literal = SetItemOperation.from_literals("time", None)
    assert literal is not None
    assert not literal.input_slots()
    assert json.loads(literal.model_dump_json()) == {
        "op": "set_item",
        "key": "time",
        "value": None,
    }
    assert SetItemOperation.from_input(np.array([True])) is None
    with pytest.raises(ValidationError, match="literal value"):
        SetItemOperation.model_validate(
            {"key": "time", "value": 2, "value_from_input": True}
        )


def test_typed_literal_item_assignment_declines_external_values_and_keys():
    assert SetItemOperation.from_literals("temperature", np.float32(3)) is None
    assert SetItemOperation.from_literals("counts", xr.DataArray([1])) is None
    assert SetItemOperation.from_literals(np.array([True]), 5) is None
    assert SetItemOperation.from_literals(object(), 2) is None
    assert SetItemOperation.from_literals((1, "invalid index"), 3) is None
    assert SetItemOperation.from_literals({"x": slice(None, None, object())}, 3) is None
    recursive = []
    recursive.append(recursive)
    assert SetItemOperation.from_literals("loop", recursive) is None
    with pytest.raises(ValueError, match="Invalid literal assignment key"):
        SetItemOperation.model_validate({"key": 2.5, "value": 3})


@pytest.mark.parametrize(
    ("symbol", "scalar", "reflected"),
    [
        ("**", -2, True),
        ("-", 0.25, True),
        ("*", 1 + 2j, False),
        (">=", -np.inf, False),
        ("&", True, False),
        ("+", np.float32(2.5), False),
        ("+", np.uint64(5), True),
    ],
)
def test_arithmetic_scalar_round_trip(symbol, scalar, reflected):
    values = xr.DataArray(np.array([0, 1, 2], dtype=np.int16), dims="x")
    operation = ArithmeticOperation.from_scalar(symbol, scalar, reflected=reflected)
    assert operation is not None
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    assert not restored.input_slots()
    operands = {"scalar": scalar, "values": values}
    left, right = ("scalar", "values") if reflected else ("values", "scalar")
    expected = _exec_generated_code(f"result = {left} {symbol} {right}", operands)[
        "result"
    ]
    code = restored.replay_code("values", output_name="result")
    copied = _exec_generated_code(code, {"values": values, "np": np})["result"]
    for result in (restored.apply(values), copied):
        assert result.dtype == expected.dtype
        xr.testing.assert_identical(result, expected)


@pytest.mark.parametrize("symbol", ["+", "-", "~", "abs"])
def test_arithmetic_unary_expression_groups_input(symbol):
    values = xr.DataArray([-2, 0, 2])
    operation = ArithmeticOperation(symbol=symbol, unary=True)
    expression = operation.expression_code("values - 1")
    copied = _exec_generated_code(f"result = {expression}", {"values": values})
    xr.testing.assert_identical(copied["result"], operation.apply(values - 1))


@pytest.mark.parametrize("ufunc", [False, True])
def test_replay_aligns_operands_at_execution(ufunc):
    left = xr.DataArray([1, 2], coords={"x": [0, 1]})
    right = xr.DataArray([3, 4], coords={"x": [1, 2]})
    operation = (
        UfuncOperation(name="subtract") if ufunc else ArithmeticOperation(symbol="-")
    )
    spec = recipe(
        ReplayStep(operation=operation, input_bindings={"other": "right"}),
        start_label="Subtract",
        active_name="difference",
        script_inputs=(ScriptInput(name="left"), ScriptInput(name="right")),
        primary_input="left",
    )
    with xr.set_options(arithmetic_join="inner"):
        actual = replay_script_provenance(spec, {"left": left, "right": right})
    xr.testing.assert_identical(actual, xr.DataArray([-1], coords={"x": [1]}))


@pytest.mark.parametrize("repeat", [False, True])
def test_arithmetic_ordered_revisions_and_options(repeat):
    signal = xr.DataArray([2, 4], coords={"x": [0, 1]}, attrs={"units": "counts"})
    reference = xr.DataArray([3, 5], coords={"x": [1, 2]})
    arrays = {"signal": signal, "reference": reference}
    other = "signal" if repeat else "reference"
    with xr.set_options(keep_attrs=True, arithmetic_join="outer"):
        application = Application.from_inputs(
            ArithmeticOperation(symbol="-"), (("data", "signal"), ("other", other))
        )
    with xr.set_options(keep_attrs=False, arithmetic_join="inner"):
        expected = signal - arrays[other]
        calculated = application.apply(arrays)
        code = _application_code(application, {name: name for name in arrays}, "result")
        copied = _exec_generated_code(code, {"xr": xr, **arrays})
    xr.testing.assert_identical(calculated, expected)
    xr.testing.assert_identical(copied["result"], expected)


@pytest.mark.parametrize(
    ("method", "args", "kwargs"),
    [
        ("clip", (1,), {"max": 3}),
        ("mean", ("x",), {"skipna": False}),
        ("sum", (), {"dim": ["x", "y"], "min_count": 3}),
        ("std", (), {"dim": "y", "ddof": 1, "keep_attrs": True}),
        ("max", (), {"keepdims": True}),
        ("count", (), {}),
    ],
)
def test_console_array_methods_replay(method, args, kwargs):
    data = xr.DataArray(
        [[0.0, 1.0], [np.nan, 4.0]], dims=("x", "y"), attrs={"units": "eV"}
    )
    operation = operation_from_console_call(
        ConsoleCall(
            dataarray_method=method,
            args=args,
            kwargs=kwargs,
            display_code="",
            has_extra_tracked_inputs=False,
        )
    )
    assert isinstance(operation, ClipOperation | ReductionOperation)
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    expected = getattr(data, method)(*args, **kwargs)
    code = restored.replay_code("data", output_name="result")
    copied = _exec_generated_code(code, {"data": data})
    xr.testing.assert_identical(restored.apply(data), expected)
    xr.testing.assert_identical(copied["result"], expected)


def test_float64_display_conversion_preserves_the_boolean_input():
    mask = xr.DataArray([True, False], coords={"x": [1, 2]}, attrs={"threshold": 0.5})
    operation = Float64Operation()
    expected = mask.astype("float64")
    code = operation.replay_code("mask", output_name="displayed")
    copied = _exec_generated_code(code, {"mask": mask})
    for result in (operation.apply(mask), copied["displayed"]):
        assert result.dtype == np.float64
        xr.testing.assert_identical(result, expected)
    assert mask.dtype == np.bool_


def test_console_ufunc_identity_and_replay():
    data = xr.DataArray([0.0, 1.5])
    operation = UfuncOperation.from_ufunc(np.sin)
    assert operation is not None
    expected = np.sin(data)
    code = operation.replay_code("data", output_name="result")
    copied = _exec_generated_code(code, {"np": np, "data": data})
    xr.testing.assert_identical(operation.apply(data), expected)
    xr.testing.assert_identical(copied["result"], expected)
    assert UfuncOperation.from_ufunc(np.modf) is None
    assert UfuncOperation.from_ufunc(np.frompyfunc(lambda x: x, 1, 1)) is None


def test_console_binary_ufunc_preserves_attributes_and_order():
    signal = xr.DataArray([3.0, 4.0], attrs={"name": "signal"})
    background = xr.DataArray([1.0, 2.0], attrs={"other": "background"})
    operation = UfuncOperation.from_ufunc(np.subtract)
    assert operation is not None
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    with xr.set_options(keep_attrs=True):
        expected = np.subtract(signal, background)
        calculated = restored.apply_with_inputs(signal, {"other": background})
        code = restored.replay_code(
            "signal", bound_inputs={"other": "background"}, output_name="result"
        )
        copied = _exec_generated_code(
            code, {"np": np, "signal": signal, "background": background}
        )
    xr.testing.assert_identical(calculated, expected)
    xr.testing.assert_identical(copied["result"], expected)

    reflected = UfuncOperation.from_scalar(np.divide, 2, reflected=True)
    assert reflected is not None
    code = reflected.replay_code("signal", output_name="result")
    copied = _exec_generated_code(code, {"np": np, "signal": signal})
    xr.testing.assert_identical(reflected.apply(signal), np.divide(2, signal))
    xr.testing.assert_identical(copied["result"], np.divide(2, signal))


def test_console_operations_reject_unrecordable_inputs_and_unknown_operators():
    assert ArithmeticOperation.from_scalar("+", np.array([1, 2])) is None
    assert ArithmeticOperation.from_scalar("+", object()) is None
    duplicate_min = ConsoleCall(
        dataarray_method="clip",
        args=(1,),
        kwargs={"min": 2},
        display_code="data.clip(1, min=2)",
        has_extra_tracked_inputs=False,
    )
    assert operation_from_console_call(duplicate_min) is None
    for method, kwargs in (
        ("clip", {"min": xr.DataArray([0.0])}),
        ("mean", {"dtype": np.float32}),
        ("sum", {"ddof": 2}),
        ("sum", {"ddof": None}),
        ("var", {"ddof": None}),
        ("count", {"dim": iter(["x"])}),
    ):
        call = ConsoleCall(
            dataarray_method=method,
            kwargs=kwargs,
            display_code="",
            has_extra_tracked_inputs=False,
        )
        assert operation_from_console_call(call) is None
    for payload in (
        {"op": "arithmetic", "symbol": "or"},
        {"op": "arithmetic", "symbol": "==", "unary": True},
        {"op": "arithmetic", "symbol": "-", "reflected": True},
        {"op": "arithmetic", "symbol": "-", "scalar": 1, "unary": True},
        {"op": "arithmetic", "symbol": "+", "scalar": 1, "scalar_dtype": "object"},
        {"op": "arithmetic", "symbol": "+", "scalar": 1, "scalar_dtype": "unknown"},
        {"op": "ufunc", "name": "load"},
        {"op": "reduction", "method": "to_netcdf"},
    ):
        with pytest.raises(ValidationError):
            parse_tool_provenance_operation(payload)


def test_porting_routes_cover_the_registered_operations() -> None:
    inventory = pathlib.Path(__file__).with_name("provenance_ports.csv")
    with inventory.open(encoding="utf-8", newline="") as file:
        routes = list(csv.DictReader(file))

    provenance_model._ensure_operation_catalog_loaded()
    assert all(row["porting route"].strip() for row in routes)
    assert sorted(row["operation"] for row in routes) == sorted(_OPERATION_TYPES)


def test_registered_provenance_define_operation_code_api() -> None:

    structured_operation_types = [
        operation_type
        for op, operation_type in _OPERATION_TYPES.items()
        if op not in {"script_code", "python"}
    ]
    assert [
        operation_type
        for operation_type in structured_operation_types
        if operation_type.derivation_label is ToolProvenanceOperation.derivation_label
    ] == []
    generic_code_operation_types = [
        operation_type
        for operation_type in structured_operation_types
        if operation_type is not ExtensionRoutineOperation
    ]
    assert [
        operation_type
        for operation_type in generic_code_operation_types
        if (
            operation_type.expression_code is ToolProvenanceOperation.expression_code
            and operation_type.statement_code is ToolProvenanceOperation.statement_code
            and operation_type.expression_code_with_inputs
            is ToolProvenanceOperation.expression_code_with_inputs
            and operation_type.statement_code_with_inputs
            is ToolProvenanceOperation.statement_code_with_inputs
        )
    ] == []
    assert "_bound_script_statement_code" in ExtensionRoutineOperation.__dict__

    # A second operand needs both execution and notebook support. A unary
    # expression alone is insufficient even if it renders a valid preview.
    base = ToolProvenanceOperation
    for operation in _OPERATION_TYPES.values():
        if operation.input_slots is base.input_slots:
            continue
        assert operation.dialog_input_role in {"displayed", "source"}
        assert operation.apply_with_inputs is not base.apply_with_inputs, operation
        assert any(
            getattr(operation, method) is not getattr(base, method)
            for method in (
                "expression_code_with_inputs",
                "statement_code_with_inputs",
                "_statement_replay_code_with_inputs",
            )
        ), operation


@pytest.mark.parametrize(
    "operation",
    [
        IselOperation(kwargs={"x": slice(0, 2)}),
        SelOperation(kwargs={"y": 11.0}),
        DivideByCoordOperation(coord_name="scale"),
        GaussianFilterOperation(sigma={"x": 0.5}),
        NormalizeOperation(
            dims=("x",),
            mode="minmax",
        ),
        CoarsenOperation(
            dim={"x": 2},
            boundary="trim",
            side="left",
            coord_func="mean",
            reducer="mean",
        ),
        ThinOperation(
            mode="per_dim",
            factors={"y": 2},
        ),
    ],
)
def test_operation_replay_code_uses_requested_names(
    operation: ToolProvenanceOperation,
) -> None:
    data = _base_data().drop_vars("x_alt").assign_coords(scale=("x", [1.0, 2.0, 3.0]))

    code = operation.replay_code("data", output_name="result", source_name="source")
    assert "derived" not in code

    namespace = _exec_generated_code(
        code,
        {
            "data": data.copy(deep=True),
            "era": erlab.analysis,
            "source": data.copy(deep=True),
        },
    )
    xr.testing.assert_identical(namespace["result"], operation.apply(data))


def test_operation_replay_code_passes_source_context() -> None:
    parent = _base_data()
    child = parent.transpose("z", "x", "y")
    operation = SortCoordOrderOperation()

    code = operation.replay_code("child", output_name="result", source_name="parent")
    assert "parent.coords.keys()" in code
    assert "derived" not in code

    namespace = _exec_generated_code(
        code,
        {
            "child": child.copy(deep=True),
            "erlab": erlab,
            "parent": parent.copy(deep=True),
        },
    )
    xr.testing.assert_identical(
        namespace["result"],
        erlab.utils.array.sort_coord_order(child, parent.coords.keys()),
    )


def test_external_input_bypasses_trust_required_recorded_fallback() -> None:
    data = xr.DataArray([1.0, 2.0], dims="x")
    fallback = script(
        ScriptCodeOperation(
            label="Trusted fallback",
            code="import os\nright = xr.DataArray([0.0], dims='x')",
        ),
        start_label="Build fallback",
        active_name="right",
    )
    spec = script(
        ScriptCodeOperation(label="Use input", code="result = right"),
        start_label="Use external input",
        active_name="result",
        script_inputs=(ScriptInput(name="right", provenance_spec=fallback),),
    )

    assert script_provenance_replayable(spec, external_input_names={"right"})
    xr.testing.assert_identical(
        replay_script_provenance(
            spec,
            {"right": data},
            authorize=_authorize_execution,
        ),
        data,
    )


@pytest.mark.parametrize(
    "operation",
    [
        TransposeOperation(dims=("y", "x")),
        NormalizeOperation(dims=("y",), mode="minmax"),
        SelectCoordOperation(coord_name="x"),
    ],
)
def test_operation_replay_code_preserves_input_expression_grouping(
    operation: ToolProvenanceOperation,
) -> None:
    left = xr.DataArray(
        np.arange(1.0, 7.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [0, 1], "y": [0, 1, 2]},
    )
    right = left * 2.0
    namespace = _exec_generated_code(
        operation.replay_code("left - right", output_name="result"),
        {"left": left, "right": right, "era": erlab.analysis},
    )
    xr.testing.assert_identical(namespace["result"], operation.apply(left - right))


def test_operation_statement_replay_preserves_input_expression_grouping() -> None:
    left = _base_data()
    right = left * 2.0
    original = left.copy(deep=True)
    operation = KspaceWorkFunctionOperation(work_function=4.2)
    namespace = _exec_generated_code(
        operation.replay_code("left if use_left else right", output_name="result"),
        {"left": left, "right": right, "use_left": True},
    )
    xr.testing.assert_identical(namespace["result"], operation.apply(original))
    xr.testing.assert_identical(left, original)


@pytest.mark.parametrize("chained", [False, True])
def test_operation_code_preserves_source_expression_grouping(chained: bool) -> None:
    data = _base_data()
    operation = SortCoordOrderOperation()
    if chained:
        expression = operations_expression_code(
            (operation,), "data", source_name="-data"
        )
        code = f"result = {expression}"
    else:
        code = operation.replay_code("data", output_name="result", source_name="-data")
    namespace = _exec_generated_code(code, {"data": data, "erlab": erlab})
    xr.testing.assert_identical(
        namespace["result"],
        erlab.utils.array.sort_coord_order(data, data.coords.keys()),
    )


@pytest.mark.parametrize("negate", [False, True])
def test_operation_replay_code_preserves_bound_expression_grouping(negate) -> None:
    data = _base_data().astype(float).chunk({"x": 1})
    shift = xr.DataArray([0.0, 0.1, 0.2], dims="x", coords={"x": data.x})
    operation = ShiftFromInputOperation(along="y", negate=negate)
    offset = shift + 0.1
    expected = erlab.analysis.transform.shift(
        data, -offset if negate else offset, along="y"
    )
    actual = operation.apply_with_inputs(data, {"shift": offset})
    assert actual.chunks is not None
    xr.testing.assert_identical(actual, expected)
    namespace = _exec_generated_code(
        operation.replay_code(
            "data",
            output_name="result",
            bound_inputs={"shift": "shift + 0.1"},
        ),
        {"data": data, "shift": shift, "era": erlab.analysis},
    )
    xr.testing.assert_identical(namespace["result"], expected)


@pytest.mark.parametrize("dim", ["x", 'sample "temperature"'])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"join": "inner", "combine_attrs": "drop"},
        {"coords": "all", "compat": "equals"},
        {"coords": "different", "compat": "no_conflicts"},
    ],
)
def test_concat_operation_round_trip_replay_and_generated_code(dim, options) -> None:
    arrays = {
        name: xr.DataArray(
            np.arange(6.0).reshape(2, 3) + offset,
            dims=("x", "y"),
            coords={"x": [0, 1], "y": np.arange(3) + index},
            name="spectrum",
            attrs={"sample": "test", "scan": index},
        )
        for index, (name, offset) in enumerate(
            (("first_scan", 0), ("last_scan", 20), ("middle_scan", 10))
        )
    }
    originals = {name: array.copy(deep=True) for name, array in arrays.items()}
    operation = ConcatOperation(input_count=3, dim=dim, **options)
    # The slot sequence defines the order, independent of mapping insertion order.
    bindings = {"other_1": "middle_scan", "other_0": "last_scan"}
    expected = xr.concat(
        [arrays["first_scan"], arrays["last_scan"], arrays["middle_scan"]],
        dim=dim,
        **options,
    )
    xr.testing.assert_identical(
        operation.apply_with_inputs(
            arrays["first_scan"],
            {slot: arrays[name] for slot, name in bindings.items()},
        ),
        expected,
    )
    spec = recipe(
        ReplayStep(operation=operation, input_bindings=bindings),
        start_label="Concatenate scans",
        active_name="joined",
        script_inputs=tuple(ScriptInput(name=name) for name in arrays),
        primary_input="first_scan",
    )
    restored = parse_tool_provenance_spec(json.loads(spec.model_dump_json()))
    assert restored == spec
    assert operation.input_slots() == ("other_0", "other_1")
    assert provenance_code_trust_entries(restored, location_prefix="concat") == ()
    assert script_provenance_replayable(restored, external_input_names=set(arrays))
    xr.testing.assert_identical(replay_script_provenance(restored, arrays), expected)
    code = spec.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {**arrays, "xr": xr})
    xr.testing.assert_identical(namespace["joined"], expected)
    for name, original in originals.items():
        xr.testing.assert_identical(arrays[name], original)


def test_assign_coord_from_input_round_trip() -> None:
    signal = _base_data()
    time = xr.DataArray(np.arange(signal.sizes["x"]), dims="x", attrs={"units": "s"})
    expected = signal.assign_coords(time=time)
    operation = AssignCoordFromInputOperation(coord_name="time")
    spec = recipe(
        ReplayStep(operation=operation, input_bindings={"coord": "elapsed"}),
        start_label="Assign time coordinate",
        active_name="timed",
        script_inputs=(ScriptInput(name="signal"), ScriptInput(name="elapsed")),
        primary_input="signal",
    )
    restored = parse_tool_provenance_spec(json.loads(spec.model_dump_json()))
    assert restored == spec
    assert provenance_code_trust_entries(restored, location_prefix="coord") == ()
    arrays = {"signal": signal, "elapsed": time}
    xr.testing.assert_identical(replay_script_provenance(restored, arrays), expected)
    code = restored.display_code()
    assert code is not None
    xr.testing.assert_identical(_exec_generated_code(code, arrays)["timed"], expected)
    assert "time" not in signal.coords


def test_concat_operation_generated_code_preserves_input_expressions() -> None:
    data = _base_data()
    operation = ConcatOperation(input_count=2, dim="scan")
    code = operation.replay_code(
        "data + 1",
        output_name="joined",
        bound_inputs={"other_0": "data * 2 if use_scaled else data - 1"},
    )
    namespace = _exec_generated_code(code, {"data": data, "use_scaled": True, "xr": xr})
    xr.testing.assert_identical(
        namespace["joined"],
        xr.concat([data + 1, data * 2], dim="scan"),
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"input_count": 1},
        {"input_count": True},
        {"input_count": 2.0},
        {"input_count": "2"},
        {"dim": ""},
        {"dim": 1},
        {"dim": None},
        {"coords": ["x"]},
        {"coords": "unknown"},
        {"coords": "different", "compat": "override"},
        {"compat": "unknown"},
        {"join": "unknown"},
        {"combine_attrs": lambda attrs, context: attrs[0]},
        {"combine_attrs": "unknown"},
        {"data_vars": "all"},
    ],
)
def test_concat_operation_rejects_invalid_fields(fields) -> None:
    with pytest.raises(ValidationError):
        ConcatOperation(**{"input_count": 2, "dim": "scan", **fields})


@pytest.mark.parametrize(
    "bindings",
    [{}, {"other_0": "second"}, {"other_0": "second", "unknown": "third"}],
)
def test_concat_operation_requires_all_ordered_input_bindings(bindings) -> None:
    with pytest.raises(ValueError, match="must match the operation input slots"):
        ReplayStep(
            operation=ConcatOperation(input_count=3, dim="scan"),
            input_bindings=bindings,
        )


def test_operation_code_base_edges() -> None:
    replay_reserved_names: list[set[str]] = []

    class ExternalStatementOperation(ToolProvenanceOperation):
        def apply(self, data: xr.DataArray) -> xr.DataArray:
            return data + 1

        def derivation_label(self) -> str:
            return "External statement operation"

        def expression_code(
            self, input_name: str, *, source_name: str | None = None
        ) -> str:
            raise NotImplementedError

        def statement_code(
            self,
            input_name: str,
            *,
            output_name: str,
            source_name: str | None = None,
        ) -> str:
            return f"{output_name} = {input_name} + 1"

        def _statement_replay_code(
            self,
            input_name: str,
            *,
            output_name: str,
            source_name: str | None = None,
            reserved_names: collections.abc.Collection[str] = (),
        ) -> str:
            replay_reserved_names.append(set(reserved_names))
            return super()._statement_replay_code(
                input_name,
                output_name=output_name,
                source_name=source_name,
                reserved_names=reserved_names,
            )

    class BoundStatementOperation(ExternalStatementOperation):
        def input_slots(self) -> tuple[str, ...]:
            return ("other",)

        def statement_code_with_inputs(
            self,
            input_name: str,
            inputs: collections.abc.Mapping[str, str],
            *,
            output_name: str,
            source_name: str | None = None,
        ) -> str:
            del source_name
            return f"{output_name} = {input_name} + {inputs['other']}"

    data = xr.DataArray(np.arange(4.0), dims=("x",))

    with pytest.raises(NotImplementedError):
        ToolProvenanceOperation().expression_code("data")
    with pytest.raises(NotImplementedError):
        ToolProvenanceOperation().statement_code(
            "data",
            output_name="derived",
        )
    with pytest.raises(NotImplementedError):
        ToolProvenanceOperation().apply_with_inputs(data, {})
    with pytest.raises(NotImplementedError):
        ToolProvenanceOperation().statement_code_with_inputs(
            "data",
            {"other": "other"},
            output_name="derived",
        )
    with pytest.raises(NotImplementedError):
        ToolProvenanceOperation().statement_code_with_inputs(
            "data",
            {},
            output_name="derived",
        )
    with pytest.raises(NotImplementedError):
        KspaceWorkFunctionOperation(work_function=4.2).replay_code(
            "data",
            output_name=None,
        )
    assert (
        ExternalStatementOperation().replay_code(
            "data",
            output_name="result",
            reserved_names={"external_helper"},
        )
        == "result = data + 1"
    )
    assert replay_reserved_names == [{"external_helper"}]
    assert (
        BoundStatementOperation().replay_code(
            "data",
            output_name="result",
            bound_inputs={"other": "other"},
        )
        == "result = data + other"
    )

    assert (
        IselOperation(kwargs={"x": 0}).replay_code("data", output_name=None)
        == "data.isel(x=0)"
    )
    assert _expression_receiver_code("data +") == "(data +)"
    assert (
        _simplify_display_code(
            "derived = data\nfor item in []:\n    pass",
            inline_targets={"derived"},
        )
        == "for item in []:\n    pass"
    )
    xr.testing.assert_identical(
        NormalizeOperation(dims=()).apply(data),
        data,
    )


@pytest.mark.parametrize(
    ("mode", "expected_values"),
    [
        ("area", [0.5, 1.5]),
        ("minmax", [0.0, 1.0]),
        ("min", [0.0, 2.0]),
        ("min_area", [0.0, 1.0]),
    ],
)
def test_normalize_operation_expression_modes(mode, expected_values) -> None:
    operation = NormalizeOperation(dims=("x",), mode=mode)
    data = xr.DataArray([1.0, 3.0], dims="x")
    code = operation.replay_code("data", output_name="normalized")
    result = _exec_generated_code(code, {"era": erlab.analysis, "data": data})
    xr.testing.assert_identical(
        result["normalized"], xr.DataArray(expected_values, dims="x")
    )


@pytest.mark.parametrize("mode", ["area", "minmax", "min", "min_area"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("use_dask", [False, True])
def test_normalize_avoids_full_size_temporaries(
    mode, dtype, use_dask, monkeypatch
) -> None:
    values = np.arange(36, dtype=dtype).reshape(3, 6, 2) + 1
    values[:, 1, :] = 0.0
    values[:, 2, :] = [[1.0, -1.0], [2.0, -2.0], [3.0, -3.0]]
    values[0, 3, 0] = np.nan
    values[:, 4, :] = np.inf
    values[:, 5, :] = 1e15
    data = xr.DataArray(
        values,
        dims=("x", "y", "z"),
        coords={"y": np.arange(6), "sample": "test"},
        name="intensity",
        attrs={"units": "counts"},
    )
    if use_dask:
        data = data.chunk({"x": 2, "y": 3})
    before = data.copy(deep=True)
    operation = NormalizeOperation(dims=("x", "z"), mode=mode)
    with np.errstate(invalid="ignore", divide="ignore"):
        minimum = data.min(operation.dims)
        if mode == "min":
            expected = data - minimum
        else:
            if mode == "minmax":
                maximum = data.max(operation.dims)
                denominator = maximum - minimum
                scale = xr.where(
                    abs(minimum) > abs(maximum), abs(minimum), abs(maximum)
                )
            else:
                denominator = data.mean(operation.dims)
                scale = (
                    abs(data).where(np.isfinite(data)).max(operation.dims, skipna=True)
                )
            denominator = erlab.analysis.transform._safe_denominator(
                denominator, scale, operation.denominator_rtol
            )
            expected = (data if mode == "area" else data - minimum) / denominator
        expected = expected.compute()

    original_abs = xr.DataArray.__abs__
    original_divide = xr.DataArray.__truediv__

    def _check_abs(array):
        if not use_dask:
            assert array.shape != data.shape
        return original_abs(array)

    def _check_divide(array, other):
        if not use_dask and mode in {"minmax", "min_area"}:
            assert array.shape != data.shape
        return original_divide(array, other)

    monkeypatch.setattr(xr.DataArray, "__abs__", _check_abs)
    monkeypatch.setattr(xr.DataArray, "__truediv__", _check_divide)
    with np.errstate(invalid="ignore", divide="ignore"):
        actual = operation.apply(data).compute()

    xr.testing.assert_identical(actual, expected)
    assert actual.dtype == expected.dtype
    xr.testing.assert_identical(data.compute(), before.compute())


@pytest.mark.parametrize("mode", ["area", "minmax", "min", "min_area"])
@pytest.mark.parametrize("dtype", [np.int16, np.complex128])
def test_normalize_preserves_other_dtypes(mode, dtype) -> None:
    data = xr.DataArray(
        np.array([[-32768, 1, 0], [32767, 4, 0]], dtype=dtype),
        dims=("x", "y"),
    )
    before = data.copy(deep=True)
    operation = NormalizeOperation(dims=("x",), mode=mode)
    reference = data.astype(np.float64) if dtype == np.int16 else data
    minimum = reference.min("x")
    if mode == "min":
        expected = reference - minimum
    else:
        maximum = reference.max("x")
        scale = (
            xr.where(abs(minimum) > abs(maximum), abs(minimum), abs(maximum))
            if mode == "minmax"
            else abs(reference).where(np.isfinite(reference)).max("x", skipna=True)
        )
        denominator = erlab.analysis.transform._safe_denominator(
            maximum - minimum if mode == "minmax" else reference.mean("x"),
            scale,
            operation.denominator_rtol,
        )
        expected = (reference if mode == "area" else reference - minimum) / denominator

    actual = operation.apply(data)

    xr.testing.assert_identical(actual, expected)
    xr.testing.assert_identical(data, before)


def test_roi_operation_derivation_labels() -> None:
    vertices = np.array([[0.0, 0.0], [1.0, 1.0]])

    path_operation = SliceAlongPathOperation(
        vertices={"x": [0.0, 1.0], "y": [0.0, 1.0]},
        step_size=0.1,
        dim_name="s",
    )
    mask_operation = MaskWithPolygonOperation(
        vertices=vertices,
        dims=("x", "y"),
    )

    assert path_operation.derivation_label().startswith("Slice Along ROI Path(")
    assert mask_operation.derivation_label().startswith("Mask with ROI(")


@pytest.mark.filterwarnings(
    "ignore:Dimension.*not uniform, falling back to scipy:RuntimeWarning"
)
@pytest.mark.parametrize("action", ["path", "mask"])
@pytest.mark.parametrize("lazy", [False, True])
def test_roi_calls_preserve_physical_vertices_on_new_axes(action, lazy) -> None:
    data = xr.DataArray(
        np.arange(60.0).reshape(2, 5, 6),
        dims=("scan", "angle", "|eV|"),
        coords={"angle": [-1.5, -0.3, 0.1, 1.3, 2.0], "|eV|": [5, 4, 3, 2, 1, 0]},
        name="spectrum",
    )
    if lazy:
        data = data.chunk({"scan": 1})
    # Column order follows the displayed axes. The first vertex lies just above 1.
    vertices = np.array(
        [[np.nextafter(1.0, 2.0), -1.5], [4.0, -1.5], [4.0, 2.0], [1.0, 2.0]]
    )
    dims = ("|eV|", "angle")
    if action == "path":
        function = erlab.analysis.interpolate.slice_along_path
        params = {
            "vertices": dict(zip(dims, vertices.T.tolist(), strict=True)),
            "step_size": 0.3,
            "dim_name": "distance",
        }
    else:
        function = erlab.analysis.mask.mask_with_polygon
        params = {"vertices": vertices, "dims": dims, "invert": True, "drop": True}
    operation = operation_from_console_call(
        ConsoleCall(
            func=function,
            kwargs=params,
            display_code=f"{function.__name__}(data, **params)",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    assert operation is not None
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    code = restored.replay_code("data", output_name="result")
    for scan in (data, data.transpose().assign_coords(angle=data.angle * 1.2)):
        expected = function(scan, **params)
        copied = _exec_generated_code(
            code, {"era": erlab.analysis, "np": np, "data": scan}
        )
        xr.testing.assert_identical(restored.apply(scan), expected)
        xr.testing.assert_identical(copied["result"], expected)


@pytest.mark.parametrize(
    "operation",
    [
        SliceAlongPathOperation(
            vertices={"x": [0, 2], "y": [0, 2]},
            step_size=0.25,
            dim_name="distance",
            required_coords=("x",),
        ),
        MaskWithPolygonOperation(
            vertices=[(0, 0), (2, 0), (0, 2)], dims=("x", "y"), required_coords=("x",)
        ),
    ],
)
def test_roi_requires_only_original_dimension_coordinates(operation) -> None:
    data = _base_data().drop_vars("y")
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    copied = _exec_generated_code(
        restored.replay_code("data", output_name="result"),
        {"era": erlab.analysis, "np": np, "data": data},
    )
    xr.testing.assert_identical(restored.apply(data), copied["result"])
    with pytest.raises(ValueError, match="'x' coordinate"):
        restored.apply(data.drop_vars("x"))
    # The old dimension remains as an auxiliary coordinate after a swap.
    with pytest.raises(ValueError, match="dimension 'x'"):
        restored.apply(data.swap_dims({"x": "x_alt"}))


@pytest.mark.parametrize("container", [tuple, list])
def test_roi_legacy_mask_replays_encoded_vertex_pairs(container) -> None:
    data = _base_data().drop_vars(["x", "y"])
    points = container([(0.0, 0.0), (2.0, 2.0)])
    operation = parse_tool_provenance_operation(
        {
            "op": "mask_with_polygon",
            "vertices": encode_provenance_value(points),
            "dims": encode_provenance_value(("x", "y")),
        }
    )
    expected = erlab.analysis.mask.mask_with_polygon(
        data, np.asarray(points), dims=("x", "y")
    )
    xr.testing.assert_identical(operation.apply(data), expected)


@pytest.mark.parametrize("name", [" ", "x", "z", "x_alt"])
def test_roi_path_requires_a_new_dimension_name(name) -> None:
    operation = SliceAlongPathOperation(
        vertices={"x": [0, 2], "y": [10, 12]}, step_size=0.25, dim_name=name
    )
    with pytest.raises(ValueError, match="path dimension"):
        operation.apply(_base_data())


@pytest.mark.parametrize("step", [np.nan, np.inf, 0.0, -0.25])
def test_roi_path_requires_a_positive_finite_step(step) -> None:
    operation = SliceAlongPathOperation(
        vertices={"x": [0, 2], "y": [10, 12]}, step_size=step, dim_name="s"
    )
    with pytest.raises(ValueError, match="step size"):
        operation.apply(_base_data())


def test_roi_rejects_invalid_vertices() -> None:
    data = _base_data()
    for vertices in ({}, {"x": [0]}, {"x": [0, 1], "y": [0]}, {"x": [0, np.inf]}):
        operation = SliceAlongPathOperation(
            vertices=vertices, step_size=0.25, dim_name="s"
        )
        with pytest.raises(ValueError, match="vertices"):
            operation.apply(data)
    for pairs in ([], [(0, 0), (0, 0)], [(0, 0), (1, np.nan)]):
        with pytest.raises(ValueError, match="vertices"):
            MaskWithPolygonOperation(vertices=pairs, dims=("x", "y")).apply(data)
    with pytest.raises(ValidationError):
        MaskWithPolygonOperation(vertices=[(0, 0), (1,)], dims=("x", "y"))
    with pytest.raises(ValueError, match="different"):
        MaskWithPolygonOperation(vertices=[(0, 0), (1, 1)], dims=("x", "x")).apply(data)


def test_operations_expression_code_chains_without_relay_assignments() -> None:
    data = _base_data().assign_coords(scale=("x", [1.0, 2.0, 3.0]))
    operations = (
        DivideByCoordOperation(coord_name="scale"),
        IselOperation(kwargs={"x": slice(0, 2)}),
    )

    code = operations_expression_code(operations, "data")
    assert "era.transform.divide_by_coord" in _generated_call_names(code)
    assert ".isel(" in code
    assert "derived" not in code

    namespace = _exec_generated_code(
        f"result = {code}",
        {"data": data.copy(deep=True), "era": erlab.analysis},
    )
    expected = (data / data.scale).rename(data.name).isel(x=slice(0, 2))
    xr.testing.assert_identical(namespace["result"], expected)


def test_generated_provenance_code_elides_meaningless_reassignments() -> None:
    data = _base_data()
    parent = script(
        ScriptCodeOperation(
            label="Compute intermediate result",
            code="result = data + 1",
        ),
        start_label="Start from current tool input data",
        active_name="result",
    )
    structured = compose_full_provenance(
        parent,
        full_data(QSelAggregationOperation(dims=("x",))),
    )
    scripted = compose_full_provenance(
        parent,
        script(
            ScriptCodeOperation(label="Mean", code="result = derived.mean()"),
            start_label="Use parent result",
            active_name="derived",
        ),
    )
    assert structured is not None
    assert scripted is not None

    cases = (
        (
            full_data(QSelAggregationOperation(dims=("x",))),
            "derived",
            data.qsel.mean("x"),
        ),
        (structured, "derived", (data + 1).qsel.mean("x")),
        (scripted, "result", (data + 1).mean()),
    )
    for spec, output_name, expected in cases:
        code = spec.display_code()
        assert code is not None
        _assert_no_meaningless_reassignments(code)
        assert "erlab.interactive.imagetool" not in code
        namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
        xr.testing.assert_identical(namespace[output_name], expected)


def test_generated_provenance_code_preserves_effect_order_across_aliases() -> None:
    spec = script(
        ScriptCodeOperation(
            label="Read NumPy error state",
            code=("derived = xr.DataArray([numpy.geterr()['divide'] == 'warn'])"),
        ),
        ScriptCodeOperation(
            label="Change NumPy error state",
            code="np.seterr(divide='ignore')",
        ),
        ScriptCodeOperation(
            label="Copy result",
            code="derived = derived.copy()",
        ),
        start_label="Run script",
        seed_code=("import numpy\nimport numpy as np\nimport xarray as xr"),
        active_name="derived",
    )
    previous_error_state = np.seterr(divide="warn")
    try:
        expected = replay_script_provenance(spec, {}, authorize=_authorize_execution)
        code = spec.display_code()
        assert code is not None
        np.seterr(divide="warn")
        namespace = _exec_generated_code(
            code,
            {},
        )
        xr.testing.assert_identical(namespace["derived"], expected)
        assert code.index("numpy.geterr") < code.index("np.seterr")
    finally:
        np.seterr(**previous_error_state)


def test_generated_provenance_code_preserves_seed_load_before_effectful_call() -> None:
    original = xr.DataArray([1.0], dims=("x",))
    replacement = xr.DataArray([2.0], dims=("x",))
    spec = script(
        ScriptCodeOperation(
            label="Run effectful callable",
            code="derived = replace_data()(derived)",
        ),
        start_label="Start from input data",
        seed_code="derived = data",
        active_name="derived",
    )

    def execute(code: str) -> dict[str, typing.Any]:
        namespace: dict[str, typing.Any] = {"data": original}

        def replace_data() -> collections.abc.Callable[[xr.DataArray], xr.DataArray]:
            namespace["data"] = replacement
            return lambda value: value

        namespace["replace_data"] = replace_data
        exec(code, namespace, namespace)  # noqa: S102
        return namespace

    code = spec.display_code()
    assert code is not None
    namespace = execute(code)

    xr.testing.assert_identical(namespace["derived"], original)
    xr.testing.assert_identical(namespace["data"], replacement)


def test_statement_operation_replay_code_mutates_working_copy() -> None:
    data = _kspace_data()
    operation = KspaceWorkFunctionOperation(work_function=4.2)

    code = operation.replay_code("data", output_name="result", source_name="data")

    assert "result = data.copy(deep=False)" in code
    assert "result.kspace.analyzer_work_function = 4.2" in code
    assert "sample_workfunction" not in code
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True), "np": np})
    assert namespace["result"].kspace.analyzer_work_function == pytest.approx(4.2)
    assert namespace["data"].kspace.analyzer_work_function == pytest.approx(4.5)


def test_statement_operation_derivation_entry_omits_same_name_noop() -> None:
    operation = KspaceSetNormalOperation(alpha=1.5, beta=-0.5, delta=2.0)

    code = operation.derivation_entry().code

    assert code == "derived.kspace.set_normal(alpha=1.5, beta=-0.5, delta=2.0)"


def test_tool_provenance_mixed_statement_and_expression_display_code() -> None:
    data = _kspace_data()
    operations = (
        KspaceWorkFunctionOperation(work_function=4.2),
        KspaceSetNormalOperation(alpha=1.5, beta=-0.5, delta=2.0),
        KspaceConvertOperation(
            bounds={"kx": (-0.02, 0.02), "ky": (-0.02, 0.02)},
            resolution={"kx": 0.02, "ky": 0.02},
        ),
    )
    spec = full_data(*operations).to_replay_spec()

    code = typing.cast("str", spec.display_code())

    assert ".copy(deep=False)" not in code
    assert "data.kspace.analyzer_work_function = 4.2" in code
    assert "data.kspace.set_normal(" in code
    assert "derived = data.kspace.convert(" in code
    working_data = data.copy(deep=True)
    namespace = _exec_generated_code(code, {"data": working_data})
    expected = working_data
    expected.kspace.analyzer_work_function = 4.2
    expected.kspace.set_normal(alpha=1.5, beta=-0.5, delta=2.0)
    expected = expected.kspace.convert(
        bounds={"kx": (-0.02, 0.02), "ky": (-0.02, 0.02)},
        resolution={"kx": 0.02, "ky": 0.02},
        silent=True,
    )
    xr.testing.assert_allclose(namespace["derived"], expected)
    assert namespace["data"].kspace.analyzer_work_function == pytest.approx(4.2)
    assert data.kspace.analyzer_work_function == pytest.approx(4.5)

    replay_source = data.copy(deep=True)
    replayed = replay_script_provenance(spec, {"data": replay_source})
    xr.testing.assert_allclose(replayed, expected)
    assert replay_source.kspace.analyzer_work_function == pytest.approx(4.5)


def test_tool_provenance_parse_legacy_file_script_metadata(
    tmp_path: pathlib.Path,
) -> None:
    data = xr.DataArray([1.0, 2.0, 3.0], dims="x")
    path = tmp_path / "scan.h5"
    data.to_netcdf(path, engine="h5netcdf")
    payload = {
        "schema_version": 1,
        "kind": "script",
        "start_label": "Load data from file 'scan.h5'",
        "seed_code": f"import xarray\n\nderived = xarray.load_dataarray({str(path)!r})",
        "active_name": "derived",
        "file_load_source": {
            "path": str(path),
            "loader_label": "Load Function",
            "loader_text": "xarray.load_dataarray",
            "kwargs_text": "(none)",
            "load_code": (
                f"import xarray\n\ndata = xarray.load_dataarray({str(path)!r})"
            ),
        },
        "operations": [
            {
                "op": "script_code",
                "label": 'Average(dims=("x",))',
                "code": 'derived = derived.qsel.average("x")',
                "copyable": True,
            }
        ],
    }

    spec = parse_tool_provenance_spec(payload)

    assert spec is not None
    assert spec.schema_version == 3
    assert spec.kind == "script"
    assert spec.file_load_source is not None
    assert spec.file_load_source.path == str(path)
    assert spec.file_load_source.replay_call is None
    assert [operation.op for operation in spec.operations] == ["qsel_aggregate"]
    assert spec.display_rows()[1].edit_ref == _ProvenanceStepRef(
        "operation",
        operation_index=0,
    )
    code = spec.display_code()
    assert code is not None
    assert ".qsel.mean(" in code
    assert "_itool_replay_" not in code
    namespace = _exec_generated_code(code, {})
    xr.testing.assert_identical(namespace["derived"], data.qsel.mean("x"))


def test_tool_provenance_apply_selection_and_xarray_operations() -> None:
    data = _base_data()
    unsorted = erlab.utils.array.sort_coord_order(
        data,
        tuple(reversed(tuple(data.coords))),
        dims_first=False,
    )
    assert tuple(selection().apply(unsorted).coords) == (
        *unsorted.dims,
        *(coord for coord in unsorted.coords if coord not in unsorted.dims),
    )

    nonuniform_public = xr.DataArray(
        np.arange(24).reshape((4, 3, 2)),
        dims=("alpha", "eV", "beta"),
        coords={
            "alpha": [0.0, 0.6, 1.7, 3.0],
            "eV": [-0.2, 0.0, 0.2],
            "beta": [1.0, 2.0],
        },
        name="data",
    )
    selection_spec = selection(
        QSelOperation(kwargs={"beta": 2.0}),
        IselOperation(kwargs={"alpha": slice(1, 3)}),
        SortCoordOrderOperation(),
    )
    assert [operation.op for operation in selection_spec.operations] == ["qsel", "isel"]
    xr.testing.assert_identical(
        selection_spec.apply(nonuniform_public),
        nonuniform_public.qsel(beta=2.0).isel({"alpha": slice(1, 3)}),
    )

    transformed = full_data(
        IselOperation(kwargs={"z": 0}),
        SelOperation(kwargs={"y": slice(11.0, 12.0)}),
        TransposeOperation(dims=("y", "x")),
        SqueezeOperation(),
        RenameOperation(name="done"),
    )
    xr.testing.assert_identical(
        transformed.apply(data),
        data.isel({"z": 0})
        .sel({"y": slice(11.0, 12.0)})
        .transpose("y", "x")
        .squeeze()
        .rename("done"),
    )

    xr.testing.assert_identical(
        full_data(QSelAggregationOperation(dims=("y",))).apply(data),
        data.qsel.mean("y"),
    )
    xr.testing.assert_identical(
        full_data(
            QSelAggregationOperation(
                dims=("y",),
                func="sum",
            )
        ).apply(data),
        data.qsel.sum("y"),
    )
    xr.testing.assert_identical(
        full_data(
            CoarsenOperation(
                dim={"y": 2},
                boundary="trim",
                side="left",
                coord_func="mean",
                reducer="mean",
            )
        ).apply(data),
        data.coarsen(y=2, boundary="trim", side="left", coord_func="mean").mean(),
    )
    xr.testing.assert_identical(
        full_data(ThinOperation(mode="global", factor=2)).apply(data),
        data.thin(2),
    )
    xr.testing.assert_identical(
        full_data(ThinOperation(mode="per_dim", factors={"x": 2})).apply(data),
        data.thin({"x": 2}),
    )
    xr.testing.assert_identical(
        full_data(SwapDimsOperation(mapping={"x": "x_alt"})).apply(data),
        data.swap_dims({"x": "x_alt"}),
    )
    xr.testing.assert_identical(
        full_data(
            RenameDimsCoordsOperation(mapping={"x": "kx", "x_alt": "label"})
        ).apply(data),
        data.rename({"x": "kx", "x_alt": "label"}),
    )

    assigned = full_data(
        AssignCoordsOperation(
            coord_name="y", values=np.array([100.0, 101.0, 102.0, 103.0])
        )
    ).apply(data)
    expected_assigned = erlab.utils.array.sort_coord_order(
        data.assign_coords(
            {"y": data["y"].copy(data=np.array([100.0, 101.0, 102.0, 103.0]))}
        ),
        keys=data.coords.keys(),
        dims_first=False,
    )
    xr.testing.assert_identical(assigned, expected_assigned)


def test_tool_provenance_rename_dims_coords_round_trip_and_code() -> None:
    data = _string_key_data().assign_coords(
        {"coord-1": xr.DataArray([100.0, 101.0, 102.0], dims=["k-space"])}
    )
    operation = RenameDimsCoordsOperation(
        mapping={"k-space": "kx", "coord-1": "temperature"}
    )
    expected = data.rename({"k-space": "kx", "coord-1": "temperature"})

    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation
    xr.testing.assert_identical(operation.apply(data), expected)

    entry = operation.derivation_entry()
    assert entry.copyable is True
    assert entry.code is not None
    namespace = _exec_generated_code(entry.code, {"derived": data.copy(deep=True)})
    xr.testing.assert_identical(namespace["derived"], expected)

    spec = full_data(operation).to_replay_spec()
    code = spec.display_code(parent_data=data)
    assert code is not None
    assert ".rename(" in code
    namespace = _exec_generated_code(
        code,
        {"data": data.copy(deep=True), "np": np},
    )
    xr.testing.assert_identical(namespace["derived"], expected)


@pytest.mark.parametrize("kind", ["custom", "uniform", "target", "target_all"])
@pytest.mark.parametrize("order", ["ascending", "descending", "unsorted", "mixed"])
@pytest.mark.parametrize("method", ["linear", "nearest"])
def test_interpolation_operations_skip_sorted_input_copy(
    kind, order, method, monkeypatch
) -> None:
    data = _base_data().astype(float)
    data.values[0, 0, 0] = np.nan
    if order == "descending":
        data = data.isel(x=slice(None, None, -1), y=slice(None, None, -1))
    elif order == "unsorted":
        data = data.isel(x=[1, 0, 2], y=[2, 0, 3, 1])
    elif order == "mixed":
        data = data.isel(x=slice(None, None, -1), y=[2, 0, 3, 1])
    before = data.copy(deep=True)
    coords = {"x": [0.25, 1.75], "y": [10.5, 12.5]}
    target = xr.DataArray(np.zeros((2, 2)), coords=coords, dims=("x", "y"))
    if kind == "custom":
        operation = InterpolationOperation(coords=coords, method=method)
    elif kind == "uniform":
        operation = UniformInterpolationOperation(sizes={"x": 5, "y": 6}, method=method)
        coords = {
            dim: np.linspace(data[dim].values[0], data[dim].values[-1], size)
            for dim, size in operation.sizes.items()
        }
    else:
        operation = InterpolationFromInputOperation(
            dimensions=("x", "y") if kind == "target" else None,
            method=method,
        )
    expected = data.interp(coords, method=method)
    original_interp = xr.Dataset.interp
    interpolated_inputs: list[xr.Dataset] = []

    def _check_interp(dataset, *args, **kwargs):
        interpolated_inputs.append(dataset)
        assert kwargs["assume_sorted"]
        if order not in {"unsorted", "mixed"}:
            assert any(
                np.shares_memory(variable.data, data.data)
                for variable in dataset.data_vars.values()
            )
        return original_interp(dataset, *args, **kwargs)

    def _unexpected_sort(*args, **kwargs):
        pytest.fail("Interpolation must not use the copying xarray sort path")

    monkeypatch.setattr(xr.Dataset, "interp", _check_interp)
    monkeypatch.setattr(xr.Dataset, "sortby", _unexpected_sort)

    actual = (
        operation.apply_with_inputs(data, {"target": target})
        if isinstance(operation, InterpolationFromInputOperation)
        else operation.apply(data)
    )

    assert len(interpolated_inputs) == 1
    xr.testing.assert_identical(actual, expected)
    xr.testing.assert_identical(data, before)


@pytest.mark.parametrize(
    ("source_coord", "error"),
    [
        ([0.0, 0.0, 1.0], InvalidIndexError),
        ([0.0, np.nan, 1.0], ValueError),
        (["a", "b", "c"], TypeError),
    ],
)
def test_interpolation_preserves_invalid_source_errors(source_coord, error) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": source_coord},
    )
    coords = {"x": [0.25, 0.75]}
    with pytest.raises(error) as native_error:
        data.interp(coords)

    with pytest.raises(type(native_error.value)):
        InterpolationOperation(coords=coords).apply(data)


def test_tool_provenance_interpolation_operation_round_trip_and_code() -> None:
    data = xr.DataArray(
        np.arange(6).reshape((3, 2)).astype(float),
        dims=("k-space", "y"),
        coords={"k-space": [0.0, 1.0, 2.0], "y": [10.0, 20.0]},
        name="data",
    )
    values = np.linspace(0.0, 2.0, 5)
    operation = InterpolationOperation(dim="k-space", values=values, method="linear")
    expected = data.interp({"k-space": values}, method="linear")

    xr.testing.assert_identical(operation.apply(data), expected)
    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation
    xr.testing.assert_identical(parsed.apply(data), expected)

    entry = operation.derivation_entry()
    assert entry.copyable is True
    assert entry.code is not None
    assert "Interpolate" in entry.label
    assert "np.linspace" in _generated_call_names(entry.code)
    namespace = _exec_generated_code(
        entry.code,
        {"derived": data.copy(deep=True), "np": np, "era": erlab.analysis},
    )
    xr.testing.assert_identical(namespace["derived"], expected)

    code = full_data(operation).to_replay_spec().display_code(parent_data=data)
    assert code is not None
    assert any(call.endswith(".interp") for call in _generated_call_names(code))
    namespace = _exec_generated_code(
        code,
        {"data": data.copy(deep=True), "np": np, "era": erlab.analysis},
    )
    xr.testing.assert_identical(namespace["derived"], expected)


@pytest.mark.parametrize(
    "dim",
    [
        "eV",
        "method",
        "coords",
        "assume_sorted",
        "kwargs",
        "class",
        "k-space",
        "real",
        "_hidden",
    ],
)
def test_interpolation_coordinates_round_trip_and_safe_code(dim) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=[dim, "y"],
        coords={dim: ([dim], [0.0, 1.0, 2.0]), "y": [0.0, 1.0, 2.0, 3.0]},
        name="spectrum",
    )
    coords = {dim: [0.25, 1.75], "y": [0.5, 1.5, 2.5]}
    operation = InterpolationOperation(coords=coords, method="nearest")
    expected = data.interp(coords, method="nearest")
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    assert restored == operation
    assert set(operation.decoded_coords) == set(coords)
    xr.testing.assert_identical(restored.apply(data), expected)
    code = operation.replay_code("data", output_name="result")
    namespace = _exec_generated_code(
        code, {"era": erlab.analysis, "data": data, "np": np}
    )
    xr.testing.assert_identical(namespace["result"], expected)
    if dim == "eV":
        assert "np.linspace" in _generated_call_names(code)
    with pytest.raises(ValueError, match="more than one"):
        _ = operation.dim


@pytest.mark.parametrize("method", ["linear", "nearest"])
@pytest.mark.parametrize("indexers", ["single", "paired", "mixed"])
def test_interpolation_preserves_dataarray_indexer_metadata(method, indexers) -> None:
    data = xr.DataArray(
        np.arange(24.0).reshape(3, 4, 2),
        dims=("x", "y", "z"),
        coords={"x": [0.0, 1.0, 2.0], "y": [10.0, 20.0, 30.0, 40.0], "z": [-1, 1]},
        name="spectrum",
        attrs={"sample": "scan"},
    )
    path_coords = {
        "path": xr.DataArray(["A", "B"], dims="path", attrs={"long_name": "Cut point"}),
        "distance": xr.DataArray(
            [0.0, 1.0], dims="path", attrs={"units": "1/angstrom"}
        ),
        "hv": xr.DataArray(21.2, attrs={"units": "eV"}),
    }
    x_indexer = xr.DataArray(
        [0.25, 1.75],
        dims="path",
        coords=path_coords,
        name="x_path",
        attrs={"units": "1/angstrom", "metadata": {"labels": ["first", "last"]}},
    )
    y_indexer = xr.DataArray(
        [15.0, 35.0],
        dims="path",
        coords=path_coords,
        name="y_path",
        attrs={"units": "1/angstrom"},
    )
    coords = {"x": x_indexer}
    if indexers == "paired":
        coords["y"] = y_indexer
    elif indexers == "mixed":
        coords["y"] = np.array([15.0, 35.0])
    expected = data.interp(coords, method=method).copy(deep=True)
    operation = operation_from_console_call(
        ConsoleCall(
            dataarray_method="interp",
            kwargs={**coords, "method": method},
            display_code="data.interp(**coords, method=method)",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    assert isinstance(operation, InterpolationOperation)
    xr.testing.assert_identical(operation.apply(data), expected)
    # Earlier workspaces stored each labeled indexer as an xarray dictionary.
    legacy = encode_provenance_value(
        {dim: encode_provenance_value(target) for dim, target in coords.items()}
    )
    assert (
        parse_tool_provenance_operation(
            {"op": "interpolate", "coords": legacy, "method": method}
        )
        == operation
    )
    if indexers == "paired":
        assert operation.apply(data).dims == ("path", "z")
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    assert restored == operation
    assert isinstance(restored, InterpolationOperation)
    xr.testing.assert_identical(restored.apply(data), expected)
    for dim, original in coords.items():
        decoded = restored.decoded_coords[dim]
        if isinstance(original, xr.DataArray):
            xr.testing.assert_identical(decoded, original)
        else:
            np.testing.assert_array_equal(decoded, original)
    namespace = _exec_generated_code(
        restored.replay_code("data", output_name="result"),
        {"era": erlab.analysis, "data": data, "np": np, "xr": xr},
    )
    xr.testing.assert_identical(namespace["result"], expected)
    spec = recipe(
        ReplayStep(operation=restored),
        start_label="Interpolate labeled coordinates",
        active_name="derived",
        script_inputs=(ScriptInput(name="data"),),
        primary_input="data",
    )
    spec = parse_tool_provenance_spec(json.loads(spec.model_dump_json()))
    xr.testing.assert_identical(
        replay_script_provenance(spec, {"data": data}), expected
    )
    code = full_data(restored).to_replay_spec().display_code(parent_data=data)
    assert code is not None
    namespace = _exec_generated_code(
        code, {"era": erlab.analysis, "data": data, "np": np, "xr": xr}
    )
    xr.testing.assert_identical(namespace["derived"], expected)

    # Indexer values and nested attrs are snapshots, including decoded accessors.
    x_indexer.values[0] = 0.0
    x_indexer.attrs["metadata"]["labels"][0] = "changed"
    decoded_x = operation.decoded_coords["x"]
    decoded_x.values[0] = 0.0
    decoded_x.attrs["metadata"]["labels"][0] = "changed again"
    xr.testing.assert_identical(operation.apply(data), expected)
    assert operation.decoded_coords["x"].attrs["metadata"]["labels"][0] == "first"


@pytest.mark.parametrize("target", ["uniform", "custom", "sequence", "labeled"])
def test_interpolation_console_calls_preserve_grid_precision(target) -> None:
    data = xr.DataArray(
        [3.0, 5.0, 10.0],
        dims="|eV|",
        coords={"|eV|": np.array([2.1, 1.0, 0.1], dtype=np.float32)},
    )
    values = np.array([1.8, 0.25], dtype=np.float32)
    if target == "sequence":
        values = list(values)
    if target == "labeled":
        values = xr.DataArray(
            values,
            dims="path",
            coords={
                "path": np.array([10, 20], dtype="datetime64[s]"),
                "scan": ("path", np.array([1, 2], dtype=np.int16)),
            },
        )
    if target == "uniform":
        function = erlab.analysis.interpolate.interp_uniform
        settings = {"|eV|": 6}
        expected = data.interp(
            {"|eV|": np.linspace(*data["|eV|"].values[[0, -1]].astype(float), 6)},
            method="nearest",
        )
    else:
        function = erlab.analysis.interpolate.interp
        settings = {"|eV|": values}
        expected = data.interp(settings, method="nearest")
    operation = operation_from_console_call(
        ConsoleCall(
            func=function,
            args=(settings,),
            kwargs={"method": "nearest"},
            display_code=f"{function.__name__}(data, grid, method='nearest')",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    assert isinstance(
        operation,
        UniformInterpolationOperation
        if target == "uniform"
        else InterpolationOperation,
    )
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    assert restored == operation
    code = restored.replay_code("data", output_name="interpolated")
    copied = _exec_generated_code(
        code, {"data": data, "era": erlab.analysis, "np": np, "xr": xr}
    )
    for result in (
        function(data, settings, method="nearest"),
        restored.apply(data),
        copied["interpolated"],
    ):
        xr.testing.assert_identical(result, expected)
        for name, coord in expected.coords.items():
            assert result[name].dtype == coord.dtype


def test_interpolation_legacy_single_coordinate_payload() -> None:
    legacy = {
        "op": "interpolate",
        "dim": "eV",
        "values": [0.25, 0.75],
        "method": "nearest",
    }
    operation = parse_tool_provenance_operation(legacy)
    assert isinstance(operation, InterpolationOperation)
    assert operation.dim == "eV"
    assert operation.values == [0.25, 0.75]
    np.testing.assert_array_equal(operation.decoded_values, [0.25, 0.75])
    dumped = operation.model_dump(mode="json")
    assert set(dumped) == {"op", "coords", "method"}
    assert decode_provenance_value(dumped["coords"]) == {"eV": [0.25, 0.75]}


@pytest.mark.parametrize("dim", [7, ("energy", 1)])
def test_interpolation_nonstring_dimension_serialization(dim) -> None:
    operation = InterpolationOperation(coords={dim: [0.25, 0.75]})
    assert (
        parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
        == operation
    )
    legacy = {
        "op": "interpolate",
        "dim": encode_provenance_value(dim),
        "values": [0.25, 0.75],
    }
    assert parse_tool_provenance_operation(legacy) == operation
    bound = InterpolationFromInputOperation(dimensions=(dim,))
    assert parse_tool_provenance_operation(json.loads(bound.model_dump_json())) == bound
    call = ast.parse(
        bound.expression_code_with_inputs("data", {"target": "target"}), mode="eval"
    ).body
    assert isinstance(call, ast.Call)
    dims = next(arg.value for arg in call.keywords if arg.arg == "dimensions")
    assert ast.literal_eval(dims) == (dim,)


@pytest.mark.parametrize(
    "fields",
    [
        {"coords": {}},
        {"coords": {"eV": []}},
        {"coords": {"eV": [[0.0, 1.0]]}},
        {"coords": {"eV": [np.nan]}},
        {"coords": {"eV": [np.inf]}},
        {"coords": {"eV": [1 + 1j]}},
        {"coords": {"eV": ["a"]}},
        {"dim": "eV"},
        {"values": [0.0]},
        {"coords": {"eV": [0.0]}, "dim": "eV", "values": [0.0]},
    ],
)
def test_interpolation_rejects_invalid_coordinates(fields) -> None:
    with pytest.raises((TypeError, ValueError, ValidationError)):
        InterpolationOperation(**fields)


@pytest.mark.parametrize("dimensions", [None, ("eV",), ("eV", "alpha")])
def test_interpolation_from_input_replay_and_code(dimensions) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("eV", "alpha"),
        coords={"eV": [0.0, 1.0, 2.0], "alpha": [0.0, 1.0, 2.0, 3.0]},
        name="spectrum",
    )
    target = xr.DataArray(
        np.zeros((2, 3)),
        dims=("eV", "alpha"),
        coords={"eV": [0.25, 1.75], "alpha": [0.5, 1.5, 2.5], "hv": 21.2},
    )
    operation = InterpolationFromInputOperation(dimensions=dimensions, method="nearest")
    expected = (
        data.interp_like(target, method="nearest")
        if dimensions is None
        else data.interp(
            {dim: target.coords[dim] for dim in dimensions}, method="nearest"
        )
    )
    assert operation.target_dimensions(data, target) == (dimensions or ("eV", "alpha"))
    spec = recipe(
        ReplayStep(operation=operation, input_bindings={"target": "target"}),
        start_label="Interpolate to another ImageTool",
        active_name="interpolated",
        script_inputs=(ScriptInput(name="data"), ScriptInput(name="target")),
        primary_input="data",
    )
    restored = parse_tool_provenance_spec(json.loads(spec.model_dump_json()))
    assert restored == spec
    inputs = {"data": data, "target": target}
    xr.testing.assert_identical(replay_script_provenance(restored, inputs), expected)
    assert script_provenance_replayable(restored, external_input_names=set(inputs))
    assert provenance_code_trust_entries(restored, location_prefix="interpolate") == ()
    code = spec.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {**inputs, "era": erlab.analysis})
    xr.testing.assert_identical(namespace["interpolated"], expected)
    if dimensions == ("eV",):
        assert "hv" in namespace["interpolated"].coords
    elif dimensions is None:
        assert "hv" not in namespace["interpolated"].coords


@pytest.mark.parametrize(
    "dim",
    [
        "class",
        "k-space",
        "real",
        "_hidden",
        "method",
        "coords",
        "assume_sorted",
        "kwargs",
    ],
)
def test_interpolation_from_input_safe_coordinate_code(dim) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=[dim, "y"],
        coords={dim: ([dim], [0.0, 1.0, 2.0]), "y": [0.0, 1.0]},
    )
    target = xr.DataArray([0.0, 0.0], dims=[dim], coords={dim: ([dim], [0.25, 1.75])})
    operation = InterpolationFromInputOperation(dimensions=(dim,))
    code = operation.replay_code(
        "data + 1", output_name="result", bound_inputs={"target": "target + 2"}
    )
    namespace = _exec_generated_code(
        code, {"era": erlab.analysis, "data": data, "target": target}
    )
    expected = operation.apply_with_inputs(data + 1, {"target": target + 2})
    xr.testing.assert_identical(namespace["result"], expected)


@pytest.mark.parametrize("dimensions", [(), ("eV", "eV"), "eV"])
def test_interpolation_from_input_rejects_invalid_dimensions(dimensions) -> None:
    with pytest.raises((TypeError, ValueError, ValidationError)):
        InterpolationFromInputOperation(dimensions=dimensions)


def test_interpolation_from_input_validates_changed_coordinates() -> None:
    data = xr.DataArray([0.0, 1.0, 2.0], dims="eV", coords={"eV": [0.0, 1.0, 2.0]})
    target = xr.DataArray([0.0, 0.0], dims="eV", coords={"eV": [0.25, 1.75]})
    operation = InterpolationFromInputOperation(dimensions=("eV",))
    for invalid in (
        target.rename({"eV": "alpha"}),
        target.assign_coords(eV=[0.0, np.nan]),
        target.assign_coords(eV=[0.0, np.inf]),
        target.assign_coords(eV=[0.0, 1.0j]),
        target.assign_coords(eV=["a", "b"]),
        target.isel(eV=slice(0, 0)),
    ):
        with pytest.raises((TypeError, ValueError)):
            operation.apply_with_inputs(data, {"target": invalid})
    with pytest.raises(ValueError, match="unique"):
        operation.validate_inputs(data.assign_coords(eV=[0.0, 0.0, 1.0]), target)
    with pytest.raises(ValueError, match="source dimension"):
        operation.validate_inputs(data.rename({"eV": "alpha"}), target)
    with pytest.raises(ValueError, match="no matching"):
        InterpolationFromInputOperation().validate_inputs(
            data, target.rename({"eV": "alpha"})
        )


@pytest.mark.parametrize(
    "malformed_input", ["source", "target", "missing_target_coord"]
)
def test_interpolation_from_input_rejects_invalid_dimension_coordinates(
    malformed_input,
) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=("eV", "alpha"),
        coords={"eV": [0.0, 1.0, 2.0], "alpha": [-1.0, 1.0]},
    )
    target = data.copy(deep=True)
    if malformed_input == "source":
        data = data.assign_coords(eV=(("eV", "alpha"), data.values))
        expected_error = "source coordinate 'eV' must be one-dimensional"
    elif malformed_input == "target":
        target = target.assign_coords(eV=(("eV", "alpha"), target.values))
        expected_error = "target coordinate 'eV' must be one-dimensional"
    else:
        target = target.drop_vars("eV")
        assert "eV" in target.dims
        assert "eV" not in target.coords
        expected_error = "target dimension coordinate 'eV' is not available"

    operation = InterpolationFromInputOperation(dimensions=("eV",))
    with pytest.raises(ValueError, match=expected_error):
        operation.apply_with_inputs(data, {"target": target})


@pytest.mark.parametrize("dimensions", [None, ("eV",)])
def test_interpolation_expression_preserves_input_grouping(dimensions) -> None:
    data = xr.DataArray([0.0, 1.0, 2.0], dims="eV", coords={"eV": [0.0, 1.0, 2.0]})
    target = xr.DataArray([0.0, 0.0], dims="eV", coords={"eV": [0.25, 1.75]})
    operation = InterpolationFromInputOperation(dimensions=dimensions)
    expression = operation.expression_code_with_inputs(
        "data + 1", {"target": "target + 2"}
    )
    namespace = _exec_generated_code(
        f"result = {expression}",
        {"era": erlab.analysis, "data": data, "target": target},
    )
    xr.testing.assert_identical(
        namespace["result"],
        operation.apply_with_inputs(data + 1, {"target": target + 2}),
    )
    custom = InterpolationOperation(coords={"eV": [0.25, 1.75]})
    namespace = _exec_generated_code(
        f"result = {custom.expression_code('data + 1')}",
        {"data": data, "np": np, "era": erlab.analysis},
    )
    xr.testing.assert_identical(namespace["result"], custom.apply(data + 1))


@pytest.mark.parametrize(
    ("kwargs", "chunks"),
    [
        ({}, None),
        (
            {"fraction": 0.25, "dim": "binding energy", "direction": "negative"},
            {"x": 1},
        ),
    ],
    ids=["defaults", "negative-dask"],
)
def test_tool_provenance_leading_edge_operation_round_trip_and_code(
    kwargs, chunks
) -> None:
    dim = kwargs.get("dim", "eV")
    energy = np.linspace(-2.0, 2.0, 5)
    profile = 4.0 - energy**2
    data = xr.DataArray(
        np.vstack([profile, profile + 0.5, profile + 1.0]),
        dims=("x", dim),
        coords={"x": np.arange(3), dim: energy},
        name="data",
    )
    expected = erlab.analysis.interpolate.leading_edge(data, **kwargs)
    if chunks is not None:
        data = data.transpose().chunk(chunks)
    operation = LeadingEdgeOperation(**kwargs)
    assert operation.invocation().target is erlab.analysis.interpolate.leading_edge
    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation

    payload = full_data(operation).model_dump(mode="json")
    json.dumps(payload)
    reparsed_spec = parse_tool_provenance_spec(payload)
    assert reparsed_spec is not None

    entry = operation.derivation_entry()
    assert entry.copyable is True
    assert entry.code is not None
    code = reparsed_spec.to_replay_spec().display_code(parent_data=data)
    assert code is not None
    for source in (entry.code, code):
        assert _generated_call_names(source).count("era.interpolate.leading_edge") == 1
    step = _exec_generated_code(
        entry.code, {"derived": data.copy(deep=True), "era": erlab.analysis}
    )
    replay = _exec_generated_code(
        code, {"data": data.copy(deep=True), "era": erlab.analysis}
    )
    for result in (
        operation.apply(data),
        parsed.apply(data),
        reparsed_spec.apply(data),
        step["derived"],
        replay["derived"],
    ):
        if chunks is not None:
            assert result.chunks == (data.chunksizes["x"],)
        xr.testing.assert_identical(result.compute(), expected)


@pytest.mark.parametrize(
    ("values", "expected_call"),
    [
        (np.arange(100, 104), "np.arange"),
        (np.array([100.0, 101.0, 102.0, 103.0]), "np.linspace"),
        (np.linspace(0.25, 1.0, 4), "np.linspace"),
        (np.ones(4), "np.linspace"),
        (np.array([1.0, 2.0, 3.0 + 1e-13, 4.0]), "np.array"),
        (np.array([0.0, 0.5, 2.0, 3.0]), "np.array"),
    ],
)
def test_tool_provenance_assign_coords_replay_display_code(
    values: np.ndarray, expected_call: str
) -> None:
    data = _base_data()
    data.y.attrs["units"] = "eV"
    original = data.copy(deep=True)
    operation = AssignCoordsOperation(coord_name="y", values=values)
    spec = full_data(operation).to_replay_spec()

    code = spec.display_code(parent_data=data)
    assert code is not None
    call_names = _generated_call_names(code)
    assert "era.transform.replace_coord" in call_names
    assert expected_call in call_names

    namespace = _exec_generated_code(
        code, {"data": data, "np": np, "era": erlab.analysis}
    )
    expected = data.assign_coords(y=data.y.copy(data=values))
    for result in (operation.apply(data), namespace["derived"]):
        xr.testing.assert_identical(result, expected)
        assert tuple(result.coords) == tuple(original.coords)
        assert result.y.dtype == values.dtype
    xr.testing.assert_identical(data, original)


def test_tool_provenance_assign_coords_single_value_uses_linspace() -> None:
    data = xr.DataArray(
        np.arange(1),
        dims=("x",),
        coords={"x": np.array([0.0])},
        name="data",
    )
    values = np.array([5.0])

    spec = full_data(
        AssignCoordsOperation(coord_name="x", values=values)
    ).to_replay_spec()

    code = spec.display_code(parent_data=data)
    assert code is not None
    call_names = _generated_call_names(code)
    assert "np.linspace" in call_names
    namespace = _exec_generated_code(
        code, {"data": data.copy(deep=True), "np": np, "era": erlab.analysis}
    )
    xr.testing.assert_identical(
        namespace["derived"],
        data.assign_coords({"x": data["x"].copy(data=values)}),
    )


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("x", np.array([10, 12, 14], dtype="int16")),
        ("hv", np.array(21.2, dtype="float32")),
    ],
)
def test_coordinate_replacement_keeps_recorded_dtype_and_shape(name, values) -> None:
    data = _base_data().assign_coords(hv=25.0)
    data.coords[name].attrs["units"] = "eV"
    operation = AssignCoordsOperation(coord_name=name, values=values)
    parsed = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    code = parsed.replay_code("data", output_name="result")
    namespace = _exec_generated_code(
        code, {"data": data, "era": erlab.analysis, "np": np}
    )
    expected = data.assign_coords({name: data.coords[name].copy(data=values)})
    for result in (parsed.apply(data), namespace["result"]):
        xr.testing.assert_identical(result, expected)
        assert result.coords[name].dtype == values.dtype
        assert tuple(result.coords) == tuple(data.coords)


def test_tool_provenance_assign_scalar_coord_operation() -> None:
    data = _base_data()
    operation = AssignScalarCoordOperation(
        coord_name="temperature", value=21.5, add_only=True
    )
    expected = data.assign_coords(temperature=21.5)

    xr.testing.assert_identical(operation.apply(data), expected)
    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation

    code = full_data(operation).to_replay_spec().display_code(parent_data=data)
    assert code is not None
    namespace = _exec_generated_code(
        code, {"data": data.copy(deep=True), "era": erlab.analysis}
    )
    xr.testing.assert_identical(namespace["derived"], expected)


@pytest.mark.parametrize(
    "names",
    [
        ("temperature",),
        ("temperature", "label", "invalid", "when"),
        (7, ("metadata", "run"), "|label|"),
    ],
)
def test_tool_provenance_drop_scalar_coords_operation(names) -> None:
    data = _base_data().assign_coords(
        {
            "temperature": 21.5,
            "label": "scan",
            "invalid": np.nan,
            "when": np.datetime64("2026-10-13", "ns"),
            "varying": ("x", np.arange(3)),
            7: 42,
            ("metadata", "run"): "reference",
            "|label|": "test",
        }
    )
    original = data.copy(deep=True)
    expected = data.reset_coords(list(names), drop=True)
    operation = DropScalarCoordsOperation(names=names)

    xr.testing.assert_identical(operation.apply(data), expected)
    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation
    xr.testing.assert_identical(parsed.apply(data), expected)

    spec = full_data(operation)
    parsed_spec = parse_tool_provenance_spec(json.loads(spec.model_dump_json()))
    assert parsed_spec is not None
    xr.testing.assert_identical(parsed_spec.apply(data), expected)

    entry = operation.derivation_entry()
    assert entry.copyable
    assert entry.code is not None
    namespace = _exec_generated_code(
        entry.code, {"derived": data, "era": erlab.analysis}
    )
    xr.testing.assert_identical(namespace["derived"], expected)

    code = spec.to_replay_spec().display_code(parent_data=data)
    assert code is not None
    namespace = _exec_generated_code(code, {"data": data, "era": erlab.analysis})
    xr.testing.assert_identical(namespace["derived"], expected)
    xr.testing.assert_identical(data, original)


@pytest.mark.parametrize("name", ["missing", "x", "varying"])
def test_tool_provenance_drop_scalar_coords_rejects_invalid_coordinates(name) -> None:
    data = _base_data().assign_coords(
        temperature=21.5,
        varying=("x", np.arange(3)),
    )
    original = data.copy(deep=True)
    operation = DropScalarCoordsOperation(names=("temperature", name))

    with pytest.raises(ValueError, match=r"not present|must be scalar"):
        operation.apply(data)
    code = operation.replay_code("data", output_name="result")
    with pytest.raises(ValueError, match=r"not present|must be scalar"):
        _exec_generated_code(code, {"data": data, "era": erlab.analysis})
    xr.testing.assert_identical(data, original)


def test_tool_provenance_drop_scalar_coords_requires_names() -> None:
    with pytest.raises(ValidationError):
        DropScalarCoordsOperation(names=())


def test_tool_provenance_nonfinite_coord_and_attr_code() -> None:
    data = _base_data()

    scalar_spec = full_data(
        AssignScalarCoordOperation(coord_name="temperature", value=np.nan)
    )
    scalar_code = typing.cast("str", scalar_spec.display_code())
    scalar_namespace = _exec_generated_code(
        scalar_code,
        {"data": data.copy(deep=True), "np": np, "era": erlab.analysis},
    )
    assert np.isnan(scalar_namespace["derived"].coords["temperature"].item())

    attrs_spec = full_data(
        AssignAttrsOperation(
            attrs={
                "offset": np.inf,
                "bad": np.nan,
                "complex": complex(float("nan"), float("inf")),
            }
        )
    )
    attrs_code = typing.cast("str", attrs_spec.display_code())
    attrs_namespace = _exec_generated_code(attrs_code, {"data": data.copy(deep=True)})
    assert np.isposinf(attrs_namespace["derived"].attrs["offset"])
    assert np.isnan(attrs_namespace["derived"].attrs["bad"])
    assert np.isnan(attrs_namespace["derived"].attrs["complex"].real)
    assert np.isposinf(attrs_namespace["derived"].attrs["complex"].imag)

    coord_spec = full_data(
        AssignCoord1DOperation(
            coord_name="temperature",
            dim="x",
            values=np.array([np.nan, np.inf, -np.inf]),
        )
    )
    coord_code = typing.cast("str", coord_spec.display_code())
    coord_namespace = _exec_generated_code(
        coord_code,
        {"data": data.copy(deep=True), "np": np, "era": erlab.analysis},
    )
    np.testing.assert_equal(
        coord_namespace["derived"].coords["temperature"].values,
        np.array([np.nan, np.inf, -np.inf]),
    )


def test_tool_provenance_assign_1d_coord_operation() -> None:
    data = _base_data()
    values = np.array(["low", "mid", "high"])
    operation = AssignCoord1DOperation(
        coord_name="label",
        dim="x",
        values=values,
        add_only=True,
    )
    expected = data.assign_coords(label=("x", values))

    xr.testing.assert_identical(operation.apply(data), expected)
    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation

    code = full_data(operation).to_replay_spec().display_code(parent_data=data)
    assert code is not None
    namespace = _exec_generated_code(
        code, {"data": data.copy(deep=True), "np": np, "era": erlab.analysis}
    )
    xr.testing.assert_identical(namespace["derived"], expected)


@pytest.mark.parametrize(
    ("payload", "coordinate"),
    [
        ({"op": "assign_scalar_coord", "value": 15.0}, 15.0),
        ({"op": "assign_coord_1d", "dim": "x", "values": [1, 2, 3]}, ("x", [1, 2, 3])),
    ],
)
def test_add_coordinate_checks_for_collisions_only_when_recorded(
    payload, coordinate
) -> None:
    data = _base_data().assign_coords(temperature=10.0)
    original = data.copy(deep=True)
    record = {**payload, "coord_name": "temperature"}
    legacy = parse_tool_provenance_operation(record)
    expected = data.assign_coords(temperature=coordinate)
    code = legacy.replay_code("data", output_name="result")
    namespace = _exec_generated_code(
        code, {"data": data, "era": erlab.analysis, "np": np}
    )
    for result in (legacy.apply(data), namespace["result"]):
        xr.testing.assert_identical(result, expected)
        assert tuple(result.coords) == tuple(data.coords)

    add = parse_tool_provenance_operation({**record, "add_only": True})
    code = add.replay_code("data", output_name="result")
    with pytest.raises(ValueError, match="temperature"):
        add.apply(data)
    with pytest.raises(ValueError, match="temperature"):
        _exec_generated_code(code, {"data": data, "era": erlab.analysis, "np": np})
    xr.testing.assert_identical(data, original)


@pytest.mark.parametrize(
    "operation",
    [
        AssignCoordsOperation(coord_name="missing", values=[1, 2, 3]),
        AssignCoordsOperation(coord_name="x", values=[1, 2]),
        AssignCoord1DOperation(coord_name="angle", dim="missing", values=[1, 2, 3]),
        AssignCoord1DOperation(coord_name="angle", dim="x", values=[1, 2]),
    ],
)
def test_coordinate_edit_replay_rejects_incompatible_scan(operation) -> None:
    data = _base_data()
    code = operation.replay_code("data", output_name="result")
    axis = getattr(operation, "dim", operation.coord_name)
    with pytest.raises(ValueError, match=axis) as original:
        operation.apply(data)
    with pytest.raises(ValueError, match=axis) as copied:
        _exec_generated_code(code, {"data": data, "era": erlab.analysis, "np": np})
    assert str(copied.value) == str(original.value)


@pytest.mark.parametrize(
    ("operation_type", "function", "args", "kwargs"),
    [
        (AssignCoordsOperation, "replace_coord", ("x", [1, 2, 3]), {}),
        (
            AffineCoordOperation,
            "affine_coord",
            ("x",),
            {
                "scale": 2.0,
                "offset": 0.5,
                "offset_coord": "hv",
                "offset_coord_sign": -1,
            },
        ),
        (
            AssignScalarCoordOperation,
            "assign_coord",
            ("temperature", 12.5),
            {"add_only": True},
        ),
        (
            AssignCoord1DOperation,
            "assign_coord",
            ("label", ["a", "b", "c"]),
            {"dim": "x", "add_only": True},
        ),
        (DropScalarCoordsOperation, "drop_scalar_coords", (("hv",),), {}),
        (DropScalarCoordsOperation, "drop_scalar_coords", ("hv",), {}),
    ],
)
def test_console_recognizes_coordinate_editor_calls(
    operation_type, function, args, kwargs
) -> None:
    data = _base_data().assign_coords(hv=21.2)
    func = getattr(erlab.analysis.transform, function)
    captured = operation_from_console_call(
        ConsoleCall(
            func=func,
            args=args,
            kwargs=kwargs,
            display_code=f"era.transform.{function}(data, *args, **kwargs)",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    assert isinstance(captured, operation_type)
    assert captured.invocation().target is func
    if "add_only" in kwargs:
        assert captured.add_only
    xr.testing.assert_identical(captured.apply(data), func(data, *args, **kwargs))


@pytest.mark.parametrize(
    ("name", "value", "operation_type"),
    [
        ("temperature", np.float32(10.25), AssignScalarCoordOperation),
        ("temperature", np.array(12, dtype="int16"), AssignScalarCoordOperation),
        ("z", [2.0, 3.0], AssignCoord1DOperation),
        ("z", np.array([2.0, 3.0], dtype="float32"), AssignCoord1DOperation),
    ],
)
def test_console_assign_coords_preserves_xarray_behavior(
    name, value, operation_type
) -> None:
    data = _base_data()
    # Raw xarray replacements may lose attributes and change coordinate order.
    data.z.attrs["units"] = "degrees"
    captured = operation_from_console_call(
        ConsoleCall(
            dataarray_method="assign_coords",
            kwargs={name: value},
            display_code=f"data.assign_coords({name}=value)",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    assert isinstance(captured, operation_type)
    parsed = parse_tool_provenance_operation(json.loads(captured.model_dump_json()))
    code = parsed.replay_code("data", output_name="result")
    namespace = _exec_generated_code(
        code, {"data": data, "era": erlab.analysis, "np": np}
    )
    expected = data.assign_coords({name: value})
    for result in (parsed.apply(data), namespace["result"]):
        xr.testing.assert_identical(result, expected)
        assert tuple(result.coords) == tuple(expected.coords)
        assert result.coords[name].dtype == expected.coords[name].dtype


def test_tool_provenance_dimension_names_matching_method_parameters() -> None:
    data = (
        _base_data()
        .isel(z=slice(0, 1))
        .rename(x="dims_dict", y="new_name_or_name_dict", z="dim")
    )
    spec = full_data(
        SwapDimsOperation(mapping={"dims_dict": "x_alt"}),
        RenameDimsCoordsOperation(mapping={"new_name_or_name_dict": "k-space"}),
        SqueezeOperation(dims=("dim",), drop=True),
    )
    expected = (
        data.swap_dims({"dims_dict": "x_alt"})
        .rename({"new_name_or_name_dict": "k-space"})
        .squeeze(dim="dim", drop=True)
    )
    parsed = parse_tool_provenance_spec(spec.model_dump(mode="json"))
    assert parsed == spec
    xr.testing.assert_identical(parsed.apply(data), expected)
    code = parsed.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    xr.testing.assert_identical(namespace["derived"], expected)


def test_swap_dims_requires_coordinates_only_when_recorded() -> None:
    data = _base_data()
    mapping = {"x": "x_alt"}
    missing = data.drop_vars("x_alt")
    legacy = parse_tool_provenance_operation({"op": "swap_dims", "mapping": mapping})
    expected = missing.swap_dims(mapping)
    xr.testing.assert_identical(legacy.apply(missing), expected)
    legacy_code = legacy.replay_code("data", output_name="result")
    namespace = _exec_generated_code(legacy_code, {"data": missing})
    xr.testing.assert_identical(namespace["result"], expected)

    selected = operation_from_console_call(
        ConsoleCall(
            func=erlab.analysis.transform.swap_to_coords,
            args=(mapping,),
            display_code="era.transform.swap_to_coords(data, {'x': 'x_alt'})",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    assert selected == SwapDimsOperation(mapping=mapping, require_coords=True)
    xr.testing.assert_identical(selected.apply(data), data.swap_dims(mapping))
    code = selected.replay_code("data", output_name="result")
    with pytest.raises(ValueError, match="x_alt"):
        selected.apply(missing)
    with pytest.raises(ValueError, match="x_alt"):
        _exec_generated_code(code, {"data": missing, "era": erlab.analysis})


def test_tool_provenance_assign_attrs_operation() -> None:
    data = _base_data().assign_attrs(source="old", count=1)
    attrs = {"source": "new", "flag": True, "meta": {"scan": 1}, "scan range": (1, 5)}
    operation = AssignAttrsOperation(attrs=attrs)
    expected = data.assign_attrs(attrs)

    xr.testing.assert_identical(operation.apply(data), expected)
    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation
    xr.testing.assert_identical(parsed.apply(data), expected)

    code = full_data(operation).to_replay_spec().display_code(parent_data=data)
    assert code is not None
    assert any(call.endswith(".assign_attrs") for call in _generated_call_names(code))
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    xr.testing.assert_identical(namespace["derived"], expected)


def test_kspace_configuration_operation_round_trip_and_code() -> None:
    data = _kspace_data()
    operation = KspaceConfigurationOperation(
        configuration=erlab.constants.AxesConfiguration.Type2
    )
    expected = data.kspace.as_configuration(erlab.constants.AxesConfiguration.Type2)

    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))

    assert parsed == operation
    xr.testing.assert_identical(operation.apply(data), expected)
    assert operation.derivation_entry().label == "Set kspace configuration(2 Type2)"
    code = operation.replay_code("anglemap", output_name="converted")
    assert code == "converted = anglemap.kspace.as_configuration(2)"
    namespace = _exec_generated_code(code, {"anglemap": data.copy(deep=True)})
    xr.testing.assert_identical(namespace["converted"], expected)


@pytest.mark.parametrize(
    ("operation", "attr_name", "expected"),
    [
        (
            KspaceWorkFunctionOperation(work_function=4.2),
            "analyzer_work_function",
            4.2,
        ),
        (
            KspaceInnerPotentialOperation(inner_potential=12.0),
            "inner_potential",
            12.0,
        ),
    ],
)
def test_kspace_scalar_statement_operations_round_trip_and_code(
    operation: ToolProvenanceOperation,
    attr_name: str,
    expected: float,
) -> None:
    data = _kspace_data()
    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))

    result = parsed.apply(data)

    assert result.attrs[attr_name] == pytest.approx(expected)
    assert data.attrs[attr_name] != pytest.approx(expected)
    code = parsed.replay_code("data", output_name="result")
    assert "result = data.copy(deep=False)" in code
    if attr_name == "analyzer_work_function":
        assert "result.kspace.analyzer_work_function =" in code
        assert "result.attrs" not in code
    else:
        assert "result.kspace.inner_potential =" in code
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    assert namespace["result"].attrs[attr_name] == pytest.approx(expected)
    assert namespace["data"].attrs[attr_name] != pytest.approx(expected)


def test_kspace_set_normal_operation_round_trip_and_code() -> None:
    data = _kspace_data()
    operation = KspaceSetNormalOperation(
        alpha=1.5,
        beta=-0.5,
        delta=2.0,
    )

    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    result = parsed.apply(data)

    assert result.kspace.offsets["delta"] == pytest.approx(2.0)
    assert result.kspace.offsets != data.kspace.offsets
    code = parsed.replay_code("data", output_name="result")
    assert "result = data.copy(deep=False)" in code
    assert "result.kspace.set_normal(alpha=1.5, beta=-0.5, delta=2.0)" in code
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    xr.testing.assert_identical(namespace["result"], result)
    for key, value in data.kspace.offsets.items():
        assert namespace["data"].kspace.offsets[key] == pytest.approx(value)


@pytest.mark.parametrize("jacobian", [False, True])
@pytest.mark.parametrize("photon_energy_scan", [False, True])
def test_kspace_convert_operation_round_trip_and_code(
    jacobian, photon_energy_scan
) -> None:
    data = _kspace_data()
    bounds = {"kx": (-0.02, 0.02), "ky": (-0.02, 0.02)}
    if photon_energy_scan:
        data = data.sel(beta=0.0).drop_vars("hv").expand_dims(hv=[20.0, 22.0, 24.0])
        bounds = {"kx": (-0.02, 0.02), "kz": (2.65, 2.69)}
    resolution = dict.fromkeys(bounds, 0.02)
    operation = KspaceConvertOperation(
        bounds=bounds, resolution=resolution, jacobian=jacobian
    )
    if photon_energy_scan and jacobian:
        radius = erlab.constants.rel_kconv * np.sqrt(data.hv - 4.5 + data.eV)
        angular_density = data / (radius * np.cos(np.deg2rad(data.alpha)) * np.pi / 180)
        expected = angular_density.kspace.convert(
            bounds=bounds, resolution=resolution, silent=True
        )
    else:
        expected = data.kspace.convert(
            bounds=bounds, resolution=resolution, silent=True, jacobian=jacobian
        )

    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))

    assert parsed == operation
    xr.testing.assert_allclose(parsed.apply(data), expected)
    code = parsed.replay_code("data", output_name="result")
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    xr.testing.assert_allclose(namespace["result"], expected)

    legacy = operation.model_dump(mode="json")
    legacy.pop("jacobian")
    assert parse_tool_provenance_operation(legacy).jacobian is False


def test_kspace_jacobian_console_capture():
    data = _kspace_data()
    kwargs = {
        "bounds": {"kx": (-0.02, 0.02), "ky": (-0.02, 0.02)},
        "resolution": {"kx": 0.02, "ky": 0.02},
        "jacobian": True,
    }
    operation = operation_from_console_call(
        ConsoleCall(
            accessor_path=("kspace", "convert"),
            args=(),
            kwargs=kwargs,
            display_code="data.kspace.convert(**kwargs)",
            has_extra_tracked_inputs=False,
        )
    )
    assert isinstance(operation, KspaceConvertOperation)
    assert operation.jacobian
    xr.testing.assert_identical(operation.apply(data), data.kspace.convert(**kwargs))


@pytest.mark.parametrize(
    ("call", "operation"),
    [
        (
            ConsoleCall(
                accessor_path=("kspace", "as_configuration"),
                args=(2,),
                display_code="data.kspace.as_configuration(2)",
                has_extra_tracked_inputs=False,
            ),
            KspaceConfigurationOperation(configuration=2),
        ),
        (
            ConsoleCall(
                accessor_path=("kspace", "set_normal"),
                args=(1.5, -0.5),
                kwargs={"delta": 2.0},
                display_code="data.kspace.set_normal(1.5, -0.5, delta=2.0)",
                has_extra_tracked_inputs=False,
            ),
            KspaceSetNormalOperation(alpha=1.5, beta=-0.5, delta=2.0),
        ),
        (
            ConsoleCall(
                accessor_path=("kspace", "convert"),
                args=(),
                kwargs={
                    "bounds": {"kx": (-0.02, 0.02), "ky": (-0.02, 0.02)},
                    "resolution": {"kx": 0.02, "ky": 0.02},
                },
                display_code=(
                    "data.kspace.convert(bounds=bounds, resolution=resolution)"
                ),
                has_extra_tracked_inputs=False,
            ),
            KspaceConvertOperation(
                bounds={"kx": (-0.02, 0.02), "ky": (-0.02, 0.02)},
                resolution={"kx": 0.02, "ky": 0.02},
            ),
        ),
    ],
)
def test_kspace_operations_match_console_calls(
    call: ConsoleCall,
    operation: ToolProvenanceOperation,
) -> None:
    assert operation_from_console_call(call) == operation


def _expected_affine_coord(
    data: xr.DataArray, coord_name: str, scale: float, offset: float
) -> xr.DataArray:
    coord = data.coords[coord_name]
    return erlab.utils.array.sort_coord_order(
        data.assign_coords(
            {coord_name: coord.copy(data=scale * coord.values + offset)}
        ),
        keys=data.coords.keys(),
        dims_first=False,
    )


@pytest.mark.parametrize(
    ("data", "coord_name", "scale", "offset"),
    [
        (_base_data(), "y", 2.0, -1.0),
        (
            _base_data().assign_coords(temp=("x", [100.0, 200.0, 300.0])),
            "temp",
            0.5,
            1.0,
        ),
        (_base_data().assign_coords(temp=20.0), "temp", 1.5, -2.0),
        (
            _base_data().assign_coords({"beam current": ("x", [1.0, 2.0, 4.0])}),
            "beam current",
            3.0,
            0.25,
        ),
    ],
)
def test_tool_provenance_affine_coord_operation(
    data: xr.DataArray, coord_name: str, scale: float, offset: float
) -> None:
    operation = AffineCoordOperation(
        coord_name=coord_name,
        scale=scale,
        offset=offset,
    )

    expected = _expected_affine_coord(data, coord_name, scale, offset)
    xr.testing.assert_identical(operation.apply(data), expected)

    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation
    xr.testing.assert_identical(parsed.apply(data), expected)

    code = full_data(operation).to_replay_spec().display_code(parent_data=data)
    assert code is not None
    assert "era.transform.affine_coord" in _generated_call_names(code)
    namespace = _exec_generated_code(
        code, {"era": erlab.analysis, "data": data.copy(deep=True)}
    )
    xr.testing.assert_identical(
        namespace["derived"],
        data.assign_coords(
            {
                coord_name: data.coords[coord_name].copy(
                    data=scale * data.coords[coord_name].values + offset
                )
            }
        ),
    )


def test_tool_provenance_affine_coord_uses_scalar_coordinate_offset() -> None:
    data = _base_data().assign_coords(hv=21.2)
    operation = AffineCoordOperation(
        coord_name="y",
        scale=1.0,
        offset=0.5,
        offset_coord="hv",
        offset_coord_sign=-1,
    )

    expected = data.assign_coords(
        {"y": data.y.copy(data=data.y.values + 0.5 - data.hv.item())}
    )
    xr.testing.assert_identical(operation.apply(data), expected)

    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation
    legacy_payload = AffineCoordOperation(
        coord_name="y",
        scale=1.0,
        offset=0.0,
    ).model_dump(mode="json")
    assert not {"offset_coord", "offset_coord_sign"} & legacy_payload.keys()

    code = full_data(operation).to_replay_spec().display_code(parent_data=data)
    assert code is not None
    destination = data.assign_coords(hv=40.0)
    namespace = _exec_generated_code(
        code, {"era": erlab.analysis, "data": destination.copy(deep=True)}
    )
    xr.testing.assert_identical(
        namespace["derived"],
        destination.assign_coords(
            {
                "y": destination.y.copy(
                    data=destination.y.values + 0.5 - destination.hv.item()
                )
            }
        ),
    )


def test_tool_provenance_affine_coord_lazy_scalar_offset_code() -> None:
    import dask.array as da

    data = (
        _base_data()
        .chunk({"x": 2})
        .assign_coords(
            hv=xr.DataArray(da.from_array(np.array(40.0), chunks=())),
            angle=("x", da.from_array([0.0, 4.0, 5.0], chunks=2), {"units": "deg"}),
        )
    )
    operation = AffineCoordOperation(
        coord_name="angle",
        scale=1.5,
        offset=0.5,
        offset_coord="hv",
        offset_coord_sign=-1,
    )

    code = full_data(operation).to_replay_spec().display_code(parent_data=data)
    assert code is not None
    namespace = _exec_generated_code(code, {"era": erlab.analysis, "data": data})
    expected = data.compute().assign_coords(
        angle=("x", [-39.5, -33.5, -32.0], {"units": "deg"})
    )
    for result in (operation.apply(data), namespace["derived"]):
        assert result.chunks == data.chunks
        assert result.angle.chunks == data.angle.chunks
        assert tuple(result.coords) == tuple(data.coords)
        xr.testing.assert_identical(result.compute(), expected)


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (_base_data(), "is not present"),
        (
            _base_data().assign_coords(hv=("x", [20.0, 21.0, 22.0])),
            "must be scalar",
        ),
        (_base_data().assign_coords(hv="21.2"), "must contain a real number"),
        (_base_data().assign_coords(hv=21.2 + 0.0j), "must contain a real number"),
        (
            _base_data().assign_coords(hv=np.timedelta64(1, "s")),
            "must contain a real number",
        ),
        (_base_data().assign_coords(hv=np.nan), "must be finite"),
    ],
)
def test_tool_provenance_affine_coord_rejects_invalid_scalar_coordinate_offset(
    data: xr.DataArray,
    error: str,
) -> None:
    operation = AffineCoordOperation(
        coord_name="y",
        scale=1.0,
        offset=0.0,
        offset_coord="hv",
    )
    with pytest.raises(ValueError, match=error):
        operation.apply(data)
    code = operation.replay_code("data", output_name="result")
    with pytest.raises(ValueError, match=error):
        _exec_generated_code(code, {"data": data, "era": erlab.analysis})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"offset_coord": ""},
        {"offset_coord_sign": -1},
    ],
)
def test_tool_provenance_affine_coord_rejects_invalid_offset_reference(
    kwargs: dict[str, typing.Any],
) -> None:
    with pytest.raises(ValidationError):
        AffineCoordOperation(
            coord_name="y",
            scale=1.0,
            offset=0.0,
            **kwargs,
        )


@pytest.mark.parametrize(
    ("scale", "offset"),
    [
        (np.nan, 0.0),
        (np.inf, 0.0),
        (1.0, np.nan),
        (1.0, -np.inf),
    ],
)
def test_tool_provenance_affine_coord_rejects_nonfinite_values(
    scale: float, offset: float
) -> None:
    with pytest.raises(
        ValidationError, match="affine coordinate scale and offset must be finite"
    ):
        AffineCoordOperation(
            coord_name="y",
            scale=scale,
            offset=offset,
        )


@pytest.mark.parametrize(
    "coord_name", ["mesh_current", "mesh current", "mean", "mesh_map"]
)
def test_tool_provenance_divide_by_coord_operation(coord_name: str) -> None:
    data = _base_data().assign_coords(
        {
            "mesh_current": ("x", [1.0, 2.0, 4.0]),
            "mesh current": ("x", [1.0, 2.0, 4.0]),
            "mesh_map": (
                ("x", "y"),
                np.arange(12, dtype=float).reshape(3, 4) + 1.0,
            ),
            "mean": ("x", [1.0, 2.0, 4.0]),
        }
    )

    spec = full_data(DivideByCoordOperation(coord_name=coord_name))
    expected = (data / data.coords[coord_name]).rename(data.name)
    reparsed = parse_tool_provenance_spec(spec.model_dump(mode="json"))
    assert reparsed == spec
    xr.testing.assert_identical(reparsed.apply(data), expected)
    code = reparsed.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {"data": data, "era": erlab.analysis})
    xr.testing.assert_identical(namespace["derived"], expected)


def test_tool_provenance_divide_by_coord_rejects_zero_values() -> None:
    data = _base_data().assign_coords(mesh_current=("x", [1.0, 0.0, 4.0]))
    spec = full_data(DivideByCoordOperation(coord_name="mesh_current"))

    with pytest.raises(ValueError, match="zero values"):
        spec.apply(data)
    code = spec.display_code()
    assert code is not None
    with pytest.raises(ValueError, match="zero values"):
        _exec_generated_code(code, {"data": data, "era": erlab.analysis})


@pytest.mark.parametrize("boundary", ["exact", "trim", "pad"])
def test_tool_provenance_coarsen_boundary_and_dimension_names(boundary: str) -> None:
    data = _base_data().drop_vars("x_alt").rename(x="boundary", y="sample temp")
    windows = {"boundary": 2, "sample temp": 2}
    operation = CoarsenOperation(
        dim=windows, boundary=boundary, side="right", coord_func="max", reducer="sum"
    )
    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation
    code = parsed.replay_code("data", output_name="result")
    if boundary == "exact":
        with pytest.raises(ValueError, match="exact"):
            parsed.apply(data)
        with pytest.raises(ValueError, match="exact"):
            _exec_generated_code(code, {"data": data})
        data = data.isel(boundary=slice(0, 2))
    expected = data.coarsen(
        dim=windows, boundary=boundary, side="right", coord_func="max"
    ).sum()
    xr.testing.assert_identical(parsed.apply(data), expected)
    namespace = _exec_generated_code(code, {"data": data})
    xr.testing.assert_identical(namespace["result"], expected)


def test_tool_provenance_coarsen_rejects_unknown_reducer() -> None:
    with pytest.raises(ValueError, match="Unsupported coarsen reducer"):
        parse_tool_provenance_operation(
            {
                "op": "coarsen",
                "dim": {"x": 2},
                "boundary": "exact",
                "side": "left",
                "coord_func": "mean",
                "reducer": "unsupported",
            }
        )


def test_tool_provenance_public_data_replays_on_restored_nonuniform_dims() -> None:
    public = xr.DataArray(
        np.arange(20).reshape((5, 4)),
        dims=("x", "y"),
        coords={"x": [0.0, 0.2, 0.8, 1.4, 2.0], "y": np.arange(4)},
        name="data",
    )

    spec = public_data(
        CoarsenOperation(
            dim={"x": 2},
            boundary="trim",
            side="left",
            coord_func="mean",
            reducer="mean",
        )
    )
    reparsed = parse_tool_provenance_spec(spec.model_dump(mode="json"))

    assert reparsed is not None
    assert reparsed.kind == "public_data"
    expected = public.coarsen(
        x=2, boundary="trim", side="left", coord_func="mean"
    ).mean()
    xr.testing.assert_identical(reparsed.apply(public), expected)

    display_code = reparsed.display_code(parent_data=public)
    assert display_code is not None
    assert ".coarsen(" in display_code
    assert "x_idx" not in display_code
    namespace = _exec_generated_code(display_code, {"data": public})
    xr.testing.assert_identical(namespace["derived"], expected)


def test_tool_provenance_preserves_hashable_dims_and_mapping_keys() -> None:
    data = _hashable_data()
    string_key_data = _string_key_data()

    qsel_spec = full_data(QSelOperation(kwargs={"k-space": 1.0, "k-space_width": 1.0}))
    qsel_expected = string_key_data.qsel({"k-space": 1.0, "k-space_width": 1.0})
    xr.testing.assert_identical(qsel_spec.apply(string_key_data), qsel_expected)

    isel_spec = full_data(IselOperation(kwargs={1: slice(1, 3)}))
    isel_expected = data.isel({1: slice(1, 3)})
    xr.testing.assert_identical(isel_spec.apply(data), isel_expected)

    transpose_spec = full_data(TransposeOperation(dims=(("beta", 0), 1)))
    transpose_expected = data.transpose(("beta", 0), 1)
    xr.testing.assert_identical(transpose_spec.apply(data), transpose_expected)

    average_spec = full_data(QSelAggregationOperation(dims=("k-space",)))
    average_expected = string_key_data.qsel.mean("k-space")
    xr.testing.assert_identical(average_spec.apply(string_key_data), average_expected)

    tuple_average_spec = parse_tool_provenance_spec(
        {
            "kind": "full_data",
            "operations": [
                {
                    "op": "average",
                    "dims": {_TUPLE_MARKER: [{_TUPLE_MARKER: ["beta", 0]}]},
                }
            ],
        }
    )
    assert tuple_average_spec is not None
    assert tuple_average_spec == full_data(
        QSelAggregationOperation(dims=(("beta", 0),), func="mean")
    )
    tuple_average_expected = data.qsel.mean((("beta", 0),))
    xr.testing.assert_identical(tuple_average_spec.apply(data), tuple_average_expected)

    aggregate_spec = full_data(QSelAggregationOperation(dims=("k-space",), func="sum"))
    aggregate_expected = string_key_data.qsel.sum("k-space")
    xr.testing.assert_identical(
        aggregate_spec.apply(string_key_data), aggregate_expected
    )

    dumped = aggregate_spec.model_dump(mode="json")
    assert dumped["operations"][0] == {
        "op": "qsel_aggregate",
        "dims": {_TUPLE_MARKER: ["k-space"]},
        "func": "sum",
    }
    reparsed = parse_tool_provenance_spec(dumped)
    assert reparsed.operations[0] == aggregate_spec.operations[0]

    coarsen_spec = full_data(
        CoarsenOperation(
            dim={1: 2},
            boundary="trim",
            side="left",
            coord_func="mean",
            reducer="mean",
        )
    )
    coarsen_expected = data.coarsen(
        dim={1: 2}, boundary="trim", side="left", coord_func="mean"
    ).mean()
    xr.testing.assert_identical(coarsen_spec.apply(data), coarsen_expected)

    thin_spec = full_data(ThinOperation(mode="per_dim", factors={1: 2}))
    thin_expected = data.thin({1: 2})
    xr.testing.assert_identical(thin_spec.apply(data), thin_expected)

    swap_spec = full_data(SwapDimsOperation(mapping={1: "coord_1"}))
    swap_expected = data.swap_dims({1: "coord_1"})
    xr.testing.assert_identical(swap_spec.apply(data), swap_expected)

    for spec, source, expected in (
        (qsel_spec, string_key_data, qsel_expected),
        (isel_spec, data, isel_expected),
        (transpose_spec, data, transpose_expected),
        (average_spec, string_key_data, average_expected),
        (tuple_average_spec, data, tuple_average_expected),
        (aggregate_spec, string_key_data, aggregate_expected),
        (coarsen_spec, data, coarsen_expected),
        (thin_spec, data, thin_expected),
        (swap_spec, data, swap_expected),
    ):
        code = spec.display_code()
        assert code is not None
        namespace = _exec_generated_code(code, {"data": source})
        xr.testing.assert_identical(namespace["derived"], expected)

    dumped = tuple_average_spec.model_dump(mode="json")
    assert dumped["operations"][0]["dims"] == {
        _TUPLE_MARKER: [{_TUPLE_MARKER: ["beta", 0]}]
    }

    coarsen_dump = coarsen_spec.model_dump(mode="json")
    assert coarsen_dump["operations"][0]["dim"] == {_MAPPING_MARKER: [[1, 2]]}


def test_tool_provenance_display_entries_streamline_live_source() -> None:
    data = _base_data()

    hidden_spec = full_data(
        IselOperation(kwargs={}),
        SortCoordOrderOperation(),
        TransposeOperation(dims=data.dims),
        SqueezeOperation(),
    )
    assert [row.entry.label for row in hidden_spec.display_rows(parent_data=data)] == [
        "Start from current parent ImageTool data"
    ]
    assert hidden_spec.display_code(parent_data=data) is None

    squeezed_spec = full_data(
        IselOperation(kwargs={"z": slice(0, 1)}),
        SqueezeOperation(),
    )
    squeezed_rows = squeezed_spec.display_rows(parent_data=data)
    assert squeezed_rows[0].entry.label == "Start from current parent ImageTool data"
    assert squeezed_rows[-1].entry.label == "squeeze()"
    squeezed_code = typing.cast("str", squeezed_spec.display_code(parent_data=data))
    squeezed_namespace = _exec_generated_code(
        squeezed_code,
        {"data": data.copy(deep=True)},
    )
    squeezed = squeezed_namespace["derived"]
    assert isinstance(squeezed, xr.DataArray)
    xr.testing.assert_identical(
        squeezed,
        data.isel(z=slice(0, 1)).squeeze(),
    )

    hidden_dim_spec = full_data(SqueezeOperation(dims=("z",)))
    assert [
        row.entry.label for row in hidden_dim_spec.display_rows(parent_data=data)
    ] == ["Start from current parent ImageTool data"]
    assert hidden_dim_spec.display_code(parent_data=data) is None

    specific_squeezed_spec = full_data(
        IselOperation(kwargs={"z": slice(0, 1)}),
        SqueezeOperation(dims=("z",), drop=True),
    )
    specific_squeezed_rows = specific_squeezed_spec.display_rows(parent_data=data)
    assert specific_squeezed_rows[-1].entry.label == 'squeeze(dim=("z",), drop=True)'
    specific_squeezed_code = typing.cast(
        "str", specific_squeezed_spec.display_code(parent_data=data)
    )
    specific_namespace = _exec_generated_code(
        specific_squeezed_code,
        {"data": data.copy(deep=True)},
    )
    specific_squeezed = specific_namespace["derived"]
    assert isinstance(specific_squeezed, xr.DataArray)
    xr.testing.assert_identical(
        specific_squeezed,
        data.isel(z=slice(0, 1)).squeeze(dim=("z",), drop=True),
    )

    chained_squeeze_data = xr.DataArray(
        np.ones((1, 1)),
        dims=("x", "z"),
        name="scan",
    )
    chained_squeeze_spec = full_data(
        SqueezeOperation(dims=("z",)),
        SqueezeOperation(),
    )
    chained_squeeze_rows = chained_squeeze_spec.display_rows(
        parent_data=chained_squeeze_data
    )
    assert [row.entry.label for row in chained_squeeze_rows] == [
        "Start from current parent ImageTool data",
        'squeeze(dim=("z",))',
        "squeeze()",
    ]
    chained_squeeze_code = typing.cast(
        "str",
        chained_squeeze_spec.display_code(parent_data=chained_squeeze_data),
    )
    chained_namespace = _exec_generated_code(
        chained_squeeze_code,
        {"data": chained_squeeze_data.copy(deep=True)},
    )
    chained_squeezed = chained_namespace["derived"]
    assert isinstance(chained_squeezed, xr.DataArray)
    xr.testing.assert_identical(
        chained_squeezed,
        chained_squeeze_data.squeeze(dim=("z",)).squeeze(),
    )


def test_tool_provenance_display_streamlining_is_metadata_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _base_data()
    calls: list[str] = []

    def record_apply(operation, data, *args, **kwargs):
        calls.append(operation.op)
        return data

    monkeypatch.setattr("erlab._provenance._records.apply_operation", record_apply)
    spec = full_data(
        SymmetrizeNfoldOperation(fold=4, axes=("x", "y")),
        KspaceConvertOperation(),
    )

    rows = spec.display_rows(parent_data=data)
    code = spec.display_code(parent_data=data)

    assert calls == []
    assert any(row.entry.label.startswith("Rotational Symmetrize") for row in rows)
    assert any(row.entry.label.startswith("Convert to momentum") for row in rows)
    assert code is not None
    assert "symmetrize_nfold" in code
    assert ".kspace.convert(" in code

    staged_spec = script(
        start_label="Run script",
        seed_code="derived = data",
        active_name="derived",
        replay_stages=(ReplayStage.from_source_spec(spec),),
    )
    assert staged_spec.display_rows(parent_data=data)
    assert staged_spec.display_code(parent_data=data) is not None
    assert calls == []

    spec.apply(data)
    assert calls == ["symmetrize_nfold", "kspace_convert"]


def test_tool_provenance_unknown_display_context_keeps_noop_candidates() -> None:
    spec = full_data(
        TransposeOperation(dims=("x", "y", "z")),
        SqueezeOperation(),
    )
    assert [row.entry.label for row in spec.display_rows()] == [
        "Start from current parent ImageTool data",
        "transpose(('x', 'y', 'z'))",
        "squeeze()",
    ]
    unknown_code = typing.cast("str", spec.display_code())
    assert ".transpose(" in unknown_code
    assert ".squeeze()" in unknown_code
    assert "_restore_image_tool_dimensions" not in unknown_code
    assert "erlab.utils.array._restore_nonuniform_dims" not in unknown_code

    data = _base_data()
    assert [row.entry.label for row in spec.display_rows(parent_data=data)] == [
        "Start from current parent ImageTool data",
    ]
    assert spec.display_code(parent_data=data) is None


def test_tool_provenance_display_metadata_context_branches() -> None:
    data = _base_data()
    context_cls = _ProvenanceDisplayContext

    context = context_cls.from_source(data)
    assert context.dims == data.dims
    assert context.sizes == dict(data.sizes)
    indexer_size = context_cls._isel_indexer_size
    assert indexer_size(slice(None, None, 2), 5) == (True, 3)
    assert indexer_size(True, 5) == (False, None)
    assert indexer_size(np.bool_(False), 5) == (False, None)
    assert indexer_size(1, 5) == (True, None)
    assert indexer_size(np.int64(1), 5) == (True, None)
    assert indexer_size(xr.DataArray([0], dims=("index",)), 5) == (False, None)
    assert indexer_size(np.array(1), 5) == (True, None)
    assert indexer_size(np.array([0, 2]), 5) == (True, 2)
    assert indexer_size(np.array([[0, 1]]), 5) == (False, None)
    assert indexer_size(np.array([True, False]), 5) == (False, None)
    assert indexer_size(range(0, 5, 2), 5) == (True, 3)
    assert indexer_size([True, False], 5) == (False, None)
    assert indexer_size([0, 2], 5) == (True, 2)
    assert indexer_size(object(), 5) == (False, None)

    assert context.advance(RenameOperation(name="renamed")) == context
    assert context.advance(_SourceViewOperation(source_kind="full_data")) == context
    assert context.advance(_SourceViewOperation(source_kind="public_data")) == context
    assert context.advance(QSelOperation()) == context
    assert context.advance(QSelOperation(kwargs={"x": 1.0})).dims is None
    assert context.advance(SelOperation()) == context
    assert context.advance(SelOperation(kwargs={"x": 1.0})).dims is None
    assert context.advance(IselOperation()) == context
    assert context.advance(IselOperation(kwargs={"missing": 0})).dims is None
    assert (
        context.advance(
            IselOperation(kwargs={"x": xr.DataArray([0], dims=("index",))})
        ).dims
        is None
    )
    assert context.advance(IselOperation(kwargs={"z": 0})).dims == (
        "x",
        "y",
    )
    vector_index_context = context.advance(IselOperation(kwargs={"x": [0, 2]}))
    assert vector_index_context.dims == data.dims
    assert vector_index_context.sizes == {"x": 2, "y": 4, "z": 2}
    assert context.advance(TransposeOperation(dims=("x", "missing", "z"))).dims is None
    assert context.advance(TransposeOperation()).dims == ("z", "y", "x")

    unknown_context = context_cls()
    assert unknown_context.advance(TransposeOperation()).dims is None
    assert unknown_context.advance(SqueezeOperation()).dims is None

    assert context.advance(SqueezeOperation(dims=("missing",))).dims is None
    mixed_squeeze_context = context_cls.from_source(
        xr.DataArray(np.ones((1, 2)), dims=("x", "z"), name="scan")
    )
    assert mixed_squeeze_context.advance(SqueezeOperation(dims=("x", "z"))).dims is None
    assert (
        mixed_squeeze_context.advance(SqueezeOperation(dims=("z",)))
        == mixed_squeeze_context
    )
    assert mixed_squeeze_context.advance(SqueezeOperation(dims=("x",))).dims == ("z",)
    assert mixed_squeeze_context.advance(SqueezeOperation()).dims == ("z",)
    assert context.advance(QSelAggregationOperation(dims=("x",))).dims is None


def test_tool_provenance_display_entries_keep_ambiguous_script_steps() -> None:

    spec = script(
        ScriptCodeOperation(label="isel()", code="derived = derived.isel()"),
        ScriptCodeOperation(
            label="Sort coordinates to parent order",
            code=(
                "derived = erlab.utils.array.sort_coord_order("
                "derived, data.coords.keys())"
            ),
        ),
        ScriptCodeOperation(
            label="Custom coordinate-order step",
            code=(
                "derived = erlab.utils.array.sort_coord_order("
                "derived, data.coords.keys(), dims_first=False)"
            ),
        ),
        ScriptCodeOperation(
            label="transpose(('x', 'y', 'z'))",
            code="derived = derived.transpose(*('x', 'y', 'z'))",
        ),
        ScriptCodeOperation(
            label="squeeze()",
            code="derived = derived.squeeze()",
        ),
        start_label="Start from current analysis-tool input data",
        seed_code="import erlab\nderived = data",
        active_name="derived",
    )

    code = spec.display_code()
    assert code is not None
    call_names = _generated_call_names(code)
    assert not any(call.endswith(".isel") for call in call_names)
    assert call_names.count("erlab.utils.array.sort_coord_order") == 1
    assert any(call.rsplit(".", maxsplit=1)[-1] == "transpose" for call in call_names)
    assert any(call.rsplit(".", maxsplit=1)[-1] == "squeeze" for call in call_names)
    namespace = _exec_generated_code(code, {"data": _base_data().copy(deep=True)})
    derived = namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xr.testing.assert_identical(
        derived,
        _base_data().transpose(*("x", "y", "z")).squeeze(),
    )


def test_tool_provenance_display_keeps_name_rename_before_script_code() -> None:
    data = _base_data().rename("source")
    spec = script(
        RenameOperation(name="renamed"),
        ScriptCodeOperation(
            label="Use DataArray name",
            code="derived = derived.rename(derived.name + '_used')",
        ),
        start_label="Run script",
        seed_code="derived = data",
        active_name="derived",
    )

    code = typing.cast("str", spec.display_code())

    assert ".rename(" in code
    namespace = _exec_generated_code(code, {"data": data})
    xr.testing.assert_identical(namespace["derived"], data.rename("renamed_used"))


def test_imagetool_selection_source_binding_materializes_current_coordinates() -> None:
    original = _base_data()
    shifted = original.assign_coords(y=[20.0, 21.0, 22.0, 23.0])

    binned = ImageToolSelectionSourceBinding(
        selection_indexers={"y": slice(1, 4)},
        selection_binned_dims=("y",),
    )
    old_spec = binned.materialize(original)
    new_spec = binned.materialize(shifted)

    assert old_spec.operations[0].decoded_kwargs == {"y": 12.0, "y_width": 3.0}
    assert new_spec.operations[0].decoded_kwargs == {"y": 22.0, "y_width": 3.0}
    xr.testing.assert_identical(
        new_spec.apply(shifted), shifted.qsel(y=22.0, y_width=3.0)
    )

    unbinned = ImageToolSelectionSourceBinding(selection_indexers={"y": 2})
    unbinned_spec = unbinned.materialize(shifted)
    assert unbinned_spec.operations[0].decoded_kwargs == {"y": 22.0}
    xr.testing.assert_identical(unbinned_spec.apply(shifted), shifted.qsel(y=22.0))

    cropped = ImageToolSelectionSourceBinding(crop_sel_indexers={"y": slice(1, 3)})
    cropped_spec = cropped.materialize(shifted)
    assert cropped_spec.operations[0].decoded_kwargs == {"y": slice(21.0, 22.0)}
    xr.testing.assert_identical(
        cropped_spec.apply(shifted),
        shifted.sel(y=slice(21.0, 22.0)),
    )


def test_imagetool_selection_source_binding_round_trips_and_reuses_operations() -> None:
    data = _base_data()
    binding = ImageToolSelectionSourceBinding(
        selection_mode="isel",
        selection_indexers={"z": 1},
        crop_sel_indexers={"x": slice(0, 3)},
        crop_isel_indexers={"y": slice(1, 3)},
        transpose_dims=("y", "x"),
        squeeze=True,
    )

    reparsed = ImageToolSelectionSourceBinding.model_validate(
        binding.model_dump(mode="json")
    )
    assert reparsed == binding

    spec = reparsed.materialize(data)
    assert [op.op for op in spec.operations] == [
        "isel",
        "sel",
        "isel",
        "transpose",
        "squeeze",
    ]
    xr.testing.assert_identical(
        spec.apply(data),
        erlab.utils.array.sort_coord_order(
            data.isel(z=1).sel(x=slice(0.0, 2.0)).isel(y=slice(1, 3)),
            data.coords.keys(),
        )
        .transpose("y", "x")
        .squeeze(),
    )


def test_imagetool_selection_source_binding_validates_crop_indexers() -> None:
    data = xr.DataArray(
        np.arange(4.0),
        dims=("x",),
        coords={"x": np.arange(4.0)},
    )

    with pytest.raises(ValueError, match="Dimension `missing` not found"):
        ImageToolSelectionSourceBinding(
            crop_sel_indexers={"missing": slice(0, 1)}
        ).materialize(data)

    with pytest.raises(ValueError, match="Selection for dimension `x` is empty"):
        ImageToolSelectionSourceBinding(
            crop_sel_indexers={"x": slice(1, 1)}
        ).materialize(data)

    binding = ImageToolSelectionSourceBinding(
        crop_sel_indexers={"x": typing.cast("typing.Any", 1)}
    )
    spec = binding.materialize(data)
    sel_kwargs = next(op.decoded_kwargs for op in spec.operations if op.op == "sel")

    assert sel_kwargs == {"x": 1.0}


def test_tool_provenance_rejects_unsupported_hashables() -> None:
    class _UnsupportedHashable:
        def __hash__(self) -> int:
            return 0

    with pytest.raises(TypeError, match="provenance hashable fields only support"):
        QSelAggregationOperation(dims=(_UnsupportedHashable(),))


def test_tool_provenance_validation_helpers_and_error_branches() -> None:
    base_operation = ToolProvenanceOperation()

    assert _format_derivation_value([1, 2]) == "(1, 2)"
    assert _simplify_display_code("if") == "if"
    assert _simplify_display_code("") == ""
    assert (
        _simplify_display_code("for item in []:\n    pass")
        == "for item in []:\n    pass"
    )
    assert _simplify_display_code("derived = data\nresult = derived + 1") == (
        "result = data + 1"
    )
    simplified = _simplify_display_code(
        "derived = data\nscale = 2\nresult = derived + scale"
    )
    simplified_namespace = _exec_generated_code(simplified, {"data": 3})
    assert simplified_namespace["result"] == 5
    assert simplified_namespace["derived"] == 3
    assert (
        _simplify_display_code(
            "derived = data\nscale = 2\nleft, right = (data * scale, data + 1)",
            inline_targets={"derived"},
        )
        == "scale = 2\nleft, right = (data * scale, data + 1)"
    )
    assert "record()" in _simplify_display_code(
        "derived = record()\nresult = data",
        inline_targets={"derived"},
    )
    assert (
        _simplify_display_code(
            "left, right = (data - 1, data + 1)\n"
            "derived = left\n"
            "derived = derived.sel(x=0)"
        )
        == "left, right = (data - 1, data + 1)\nderived = left.sel(x=0)"
    )
    invalidated_namespace = _exec_generated_code(
        _simplify_display_code("derived = data + 1\ndata = other\nresult = derived"),
        {"data": 3, "other": 10},
    )
    assert invalidated_namespace["result"] == 4
    replaced_helper_code = _replace_code_identifiers(
        "def normalize(data):\n    return data / data.max()\n\nderived = data",
        {"data": "source_data", "derived": "result"},
    )
    assert "def normalize(data):\n    return data / data.max()" in replaced_helper_code
    assert "result = source_data" in replaced_helper_code
    renamed_import_code = _replace_code_identifiers(
        "import numpy as result\nresult = result.float64(2)",
        {"result": "script_result"},
    )
    assert _exec_generated_code(renamed_import_code, {})["script_result"] == 2

    with pytest.raises(ValueError, match="Expected 2 items"):
        _ensure_float_tuple([1.0], expected_len=2)
    with pytest.raises(TypeError, match="expected an array-like sequence"):
        _coerce_float_sequence("not-a-sequence")
    with pytest.raises(TypeError, match="active_name must be a string"):
        _validate_active_name(1)
    with pytest.raises(ValueError, match="active_name must be a valid"):
        _validate_active_name("for")
    with pytest.raises(TypeError, match="expected a sequence"):
        ToolProvenanceOperation._coerce_hashable_tuple_field("x")
    with pytest.raises(ValueError, match="Expected 2 items"):
        ToolProvenanceOperation._coerce_hashable_tuple_field([1], expected_len=2)
    assert ToolProvenanceOperation._coerce_hashable_mapping_field(None) == {}
    with pytest.raises(TypeError, match="expected a mapping"):
        ToolProvenanceOperation._coerce_hashable_mapping_field([("x", 1)])
    with pytest.raises(NotImplementedError):
        base_operation.apply(_base_data())
    with pytest.raises(NotImplementedError):
        base_operation.derivation_entry()
    with pytest.raises(TypeError, match="must be mappings"):
        parse_tool_provenance_operation(1)
    with pytest.raises(TypeError, match="must include a string `op`"):
        parse_tool_provenance_operation({"op": 1})
    with pytest.raises(TypeError, match="array-like"):
        AssignCoordsOperation(coord_name="x", values=object())
    with pytest.raises(TypeError, match=r"xarray\.Dataset"):
        CorrectWithEdgeOperation(edge_fit=object())

    assert ToolProvenanceSpec(kind="full_data", operations=None).operations == ()
    with pytest.raises(ValidationError, match="must define `start_label`"):
        ToolProvenanceSpec(kind="script", active_name="derived")
    with pytest.raises(ValidationError, match="Only script or file provenance specs"):
        ToolProvenanceSpec(kind="full_data", start_label="bad")
    with pytest.raises(ValidationError, match="live-applicable operations"):
        file_load(
            start_label="Load source",
            seed_code="derived = xr.load_dataarray('scan.h5')",
            file_load_source=_file_replay_source(),
            steps=(
                ReplayStep(
                    operation=ScriptCodeOperation(
                        label="Run script-only step",
                        code="derived = derived + 1",
                    )
                ),
            ),
        )
    with pytest.raises(TypeError, match="Script and file provenance use"):
        script(start_label="Start", active_name="derived")._display_operations()


@pytest.mark.parametrize("sizes", ["auto", {"x": (6, 18), "y": "auto"}, {"x": "auto"}])
@pytest.mark.parametrize("previous", [None, {"x": 7, "y": 8}])
def test_auto_chunk_uses_saved_target_size_and_preserves_input_names(
    sizes, previous
) -> None:
    import dask

    scan = xr.DataArray(
        np.arange(288).reshape(24, 12),
        dims=("x", "y"),
        coords={
            "x": np.arange(24),
            "angle": ("x", np.linspace(0, 24, 24)),
            "detector": (("x", "y"), np.arange(288, dtype=np.uint16).reshape(24, 12)),
        },
        name="scan",
    )
    if previous is not None:
        scan = scan.chunk(previous)
    settings = {"array.chunk-size": "384 B", "array.chunk-size-tolerance": 1.0}
    with dask.config.set(settings):
        operation = ChunkOperation.capture(sizes)
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    assert restored == operation
    assert operation.chunk_size == "384 B"

    current = {"array.chunk-size": "128 MiB", "array.chunk-size-tolerance": 1.8}
    with dask.config.set({**current, "array.chunk-size": "384 B"}):
        expected = (scan + 1).chunk(sizes)
    with dask.config.set(current):
        assert scan.chunk(sizes).chunks != expected.chunks
        # A bare expression would silently use the notebook's Dask settings.
        with pytest.raises(NotImplementedError):
            restored.replay_code("scan")
        code = restored.replay_code(
            "dask + 1", output_name="dask_", reserved_names=("dask__",)
        )
        with dask.callbacks.Callback(
            pretask=lambda *_: pytest.fail("Computed a chunk")
        ):
            actual = restored.apply(scan + 1)
            namespace = _exec_generated_code(code, {"dask": scan, "dask__": "kept"})
        assert namespace["dask"] is scan
        assert namespace["dask__"] == "kept"
        assert {key: dask.config.get(key) for key in current} == current
        for result in (actual, namespace["dask_"]):
            assert result.chunks == expected.chunks
            for name, coord in expected.coords.items():
                assert result.coords[name].chunks == coord.chunks
            xr.testing.assert_identical(result.compute(), expected.compute())


def test_explicit_chunks_and_compute_keep_the_lazy_input() -> None:
    scan = _base_data().rename(x="|detector|").chunk({"y": 2})
    sizes = {"|detector|": (1, 2), "z": -1}
    operation = ChunkOperation.capture(sizes)
    assert operation.chunk_size is None
    assert operation.invocation() == Call.method("chunk", args=(sizes,))
    chunked = operation.apply(scan)
    loaded = ComputeOperation().apply(chunked)
    code = operation.replay_code("scan", output_name="chunked")
    code += "\n" + ComputeOperation().replay_code("chunked", output_name="loaded")
    namespace = _exec_generated_code(code, {"scan": scan})

    assert scan.chunks == ((3,), (2, 2), (2,))
    for result in (chunked, namespace["chunked"]):
        assert result.chunks == ((1, 2), (2, 2), (2,))
    for result in (loaded, namespace["loaded"]):
        assert result.chunks is None
        xr.testing.assert_identical(result, scan.compute())


@pytest.mark.parametrize("sizes", ["auto", {"x": 2, "y": "auto"}])
def test_auto_chunk_requires_a_target_size(sizes) -> None:
    with pytest.raises(ValueError, match="target chunk size"):
        parse_tool_provenance_operation({"op": "chunk", "chunks": sizes})


def test_explicit_chunks_reject_automatic_settings() -> None:
    with pytest.raises(ValueError, match="target chunk size"):
        ChunkOperation(chunks={"x": 2}, chunk_size="32 B")


def test_select_coord_operation_round_trips_and_applies() -> None:
    data = _base_data().assign_coords(temp=("x", [100.0, 200.0, 300.0]))
    operation = SelectCoordOperation(coord_name="temp")

    xr.testing.assert_identical(operation.apply(data), data.coords["temp"])

    entry = operation.derivation_entry()
    assert entry.copyable is True
    assert entry.code is not None
    namespace = _exec_generated_code(
        entry.code, {"derived": data.copy(deep=True), "era": erlab.analysis}
    )
    xr.testing.assert_identical(namespace["derived"], data.coords["temp"])

    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert parsed == operation

    spec = public_data(operation)
    assert require_live_source_spec(spec) == spec
    xr.testing.assert_identical(spec.apply(data), data.coords["temp"])


@pytest.mark.parametrize(
    "name", ["|signal + 1|", "quoted'\\nlabel", 7, ("a", ("b", 1))]
)
def test_select_coord_keeps_literal_names_and_lazy_axes(name) -> None:
    from dask.callbacks import Callback

    scan = _base_data().assign_coords(
        {name: (("x", "y"), np.arange(12.0).reshape(3, 4), {"units": "K"})}
    )
    data = scan.chunk({"x": 1}).transpose("z", "y", "x")
    operation = SelectCoordOperation(coord_name=name, associated_dims=("x", "y"))
    restored = parse_tool_provenance_operation(json.loads(operation.model_dump_json()))
    assert restored == operation
    with Callback(pretask=lambda *_: pytest.fail("Loaded data during selection")):
        result = restored.apply(data)
        code = restored.replay_code("data", output_name="coordinate")
        copied = _exec_generated_code(code, {"data": data, "era": erlab.analysis})[
            "coordinate"
        ]
    for selected in (result, copied):
        assert selected.chunks == data.coords[name].chunks
        xr.testing.assert_identical(selected.compute(), scan.coords[name].transpose())
    result.attrs["units"] = "changed"
    assert data.coords[name].attrs["units"] == "K"


def test_select_coord_checks_axes_only_for_recorded_associated_coordinates() -> None:
    data = _base_data().assign_coords(temp=("x", [1, 2, 3]))
    operation = SelectCoordOperation(coord_name="temp", associated_dims=("x",))
    for updated in (
        data.drop_vars("temp"),
        data.assign_coords(temp=1.0),
        data.assign_coords(temp=("z", [1.0, 2.0])),
        data.assign_coords(temp=("x", ["a", "b", "c"])),
        data.assign_coords(temp=("x", [1j, 2j, 3j])),
    ):
        with pytest.raises(ValueError, match="temp"):
            operation.apply(updated)

    # A nonuniform axis can itself be the plotted coordinate. Once its labels
    # disappear, xarray returns a positional range for the same name.
    operation = SelectCoordOperation(coord_name="x", associated_dims=("x",))
    xr.testing.assert_identical(operation.apply(data), data.coords["x"])
    unlabelled = data.drop_vars("x")
    with pytest.raises(ValueError, match="missing"):
        operation.apply(unlabelled)
    legacy = parse_tool_provenance_operation({"op": "select_coord", "coord_name": "x"})
    xr.testing.assert_identical(legacy.apply(unlabelled), unlabelled.coords["x"])


def test_tool_provenance_remaining_operation_and_display_branches() -> None:
    data = _base_data()

    xr.testing.assert_identical(
        full_data(TransposeOperation()).apply(data),
        data.transpose(*reversed(data.dims)),
    )
    assert TransposeOperation().derivation_entry().code == (
        "derived = derived.transpose()"
    )
    assert SortCoordOrderOperation().derivation_entry().copyable is True
    assert SelOperation(kwargs={"x": 1.0}).derivation_entry().label.startswith("sel(")
    rename_entry = RenameOperation(name="renamed").derivation_entry()
    assert rename_entry.copyable is True
    assert rename_entry.code is not None
    namespace = _exec_generated_code(
        rename_entry.code,
        {"derived": data.copy(deep=True)},
    )
    xr.testing.assert_identical(namespace["derived"], data.rename("renamed"))
    for source_spec in (full_data(), public_data(), selection()):
        assert source_spec.display_code() is None
        assert source_spec.display_code() is None
    assert script(start_label="Start", active_name="derived").display_code() is None
    edge_entry = CorrectWithEdgeOperation(
        edge_fit=xr.Dataset(), shift_coords=True
    ).derivation_entry()
    assert edge_entry.copyable is True
    assert edge_entry.code is not None

    with pytest.raises(TypeError, match="script_code operations"):
        ScriptCodeOperation(label="Step", code="derived = data").apply(data)
    with pytest.raises(ValidationError, match="thin global mode requires factor"):
        ThinOperation(mode="global")
    with pytest.raises(ValidationError, match="thin per_dim mode requires factors"):
        ThinOperation(mode="per_dim")
    assert ThinOperation(mode="global", factor=2).derivation_entry().code == (
        "derived = derived.thin(2)"
    )

    for operation in (
        RotateOperation(angle=45.0, axes=("y", "x"), center=(11.0, 1.0)),
        SymmetrizeOperation(dim="x", center=1.0),
        SymmetrizeNfoldOperation(fold=4, axes=("y", "x"), center={"x": 1.0, "y": 11.0}),
    ):
        code = operation.derivation_entry().code
        assert code is not None
        namespace = _exec_generated_code(code, {"derived": data, "era": erlab.analysis})
        xr.testing.assert_identical(namespace["derived"], operation.apply(data))
    symmetrize_nfold_payload = SymmetrizeNfoldOperation(
        fold=4, axes=("x", "y"), center=(0.0, 0.0)
    ).model_dump(mode="json")
    assert parse_tool_provenance_operation(
        symmetrize_nfold_payload
    ) == SymmetrizeNfoldOperation(fold=4, axes=("x", "y"), center=(0.0, 0.0))

    assign_entry = AssignCoordsOperation(
        coord_name="x", values=np.array([2.0, 1.0, 0.0])
    ).derivation_entry()
    assert assign_entry.copyable is True
    assert assign_entry.code is not None
    namespace = _exec_generated_code(
        assign_entry.code, {"derived": data, "era": erlab.analysis, "np": np}
    )
    xr.testing.assert_identical(
        namespace["derived"], data.assign_coords(x=[2.0, 1.0, 0.0])
    )

    ambiguous = full_data(
        SelOperation(kwargs={"missing": 0}),
        SqueezeOperation(),
    )
    assert [row.entry.label for row in ambiguous.display_rows(parent_data=data)] == [
        "Start from current parent ImageTool data",
        "sel(missing=0)",
        "squeeze()",
    ]

    parent = script(
        start_label="Start from watched variable 'my_1d'",
        seed_code="derived = my_1d",
    )
    promoted = mark_promoted_1d_source(data.copy(deep=False))
    assert (
        compose_display_provenance(
            parent,
            selection(IselOperation(kwargs={"x": 0})),
            parent_data=promoted,
        )
        is not parent
    )
    assert (
        compose_display_provenance(
            parent,
            selection(QSelAggregationOperation(dims=("x",))),
            parent_data=promoted,
        )
        is not parent
    )
    assert (
        direct_replay_input_name(
            script(start_label="Start", seed_code="prepared = data")
        )
        is None
    )
    assert (
        direct_replay_input_name(script(start_label="Start", seed_code="derived = for"))
        is None
    )
    assert compose_full_provenance(parent, None) == parent


def test_append_display_operation_preserves_final_rename_for_live_sources() -> None:
    operation = NormalizeOperation(dims=("x",), mode="min")
    spec = full_data().append_final_rename("filtered")

    displayed = spec.append_display_operation(operation)

    assert [op.op for op in displayed.operations] == [
        "normalize",
        "rename",
    ]
    assert displayed.operations[-1] == RenameOperation(name="filtered")


def test_append_display_operation_rejects_non_live_sources() -> None:
    operation = NormalizeOperation(dims=("x",), mode="min")
    spec = script(
        start_label="Evaluate console expression",
        active_name="derived",
    )

    with pytest.raises(TypeError, match="live sources"):
        spec.append_display_operation(operation)


def test_tool_provenance_apply_analysis_operations(monkeypatch) -> None:
    data = _base_data()
    edge_fit = xr.Dataset({"edge": ("x", [1.0, 2.0, 3.0])})
    calls: list[tuple[str, dict[str, object]]] = []

    def _record(name: str):
        def _inner(data_arg, *args, **kwargs):
            calls.append((name, {"args": args, "kwargs": kwargs}))
            return data_arg.assign_attrs(last_op=name)

        return _inner

    monkeypatch.setattr(erlab.analysis.transform, "rotate", _record("rotate"))
    monkeypatch.setattr(erlab.analysis.transform, "symmetrize", _record("symmetrize"))
    monkeypatch.setattr(
        erlab.analysis.transform, "symmetrize_nfold", _record("symmetrize_nfold")
    )
    monkeypatch.setattr(
        erlab.analysis.gold, "correct_with_edge", _record("correct_with_edge")
    )
    monkeypatch.setattr(
        erlab.analysis.interpolate, "slice_along_path", _record("slice_along_path")
    )
    monkeypatch.setattr(
        erlab.analysis.mask, "mask_with_polygon", _record("mask_with_polygon")
    )

    op = RotateOperation(
        angle=45.0, axes=("x", "y"), center=(0.5, 1.5), reshape=False, order=3
    )
    assert op.apply(data).attrs["last_op"] == "rotate"

    op = SymmetrizeOperation(
        dim="x",
        center=1.0,
        subtract=True,
        average=True,
        mode="valid",
        part="below",
    )
    assert op.apply(data).attrs["last_op"] == "symmetrize"

    op = SymmetrizeNfoldOperation(
        fold=4,
        axes=("x", "y"),
        center={"x": 1.0, "y": 11.0},
        reshape=True,
        order=2,
    )
    assert op.apply(data).attrs["last_op"] == "symmetrize_nfold"

    op = CorrectWithEdgeOperation(edge_fit=edge_fit, shift_coords=False)
    assert op.apply(data).attrs["last_op"] == "correct_with_edge"

    op = SliceAlongPathOperation(
        vertices={"x": [0.0, 1.0], "y": [10.0, 12.0]},
        step_size=0.5,
        dim_name="path",
    )
    assert op.apply(data).attrs["last_op"] == "slice_along_path"

    op = MaskWithPolygonOperation(
        vertices=np.array([[0.0, 10.0], [1.0, 11.0], [2.0, 12.0]]),
        dims=("x", "y"),
        invert=True,
        drop=False,
    )
    assert op.apply(data).attrs["last_op"] == "mask_with_polygon"

    call_names = [name for name, _ in calls]
    assert call_names == [
        "rotate",
        "symmetrize",
        "symmetrize_nfold",
        "correct_with_edge",
        "slice_along_path",
        "mask_with_polygon",
    ]
    assert calls[0][1]["kwargs"] == {
        "angle": 45.0,
        "axes": ("x", "y"),
        "center": (0.5, 1.5),
        "reshape": False,
        "order": 3,
    }


@pytest.mark.parametrize("bound_input", [False, True])
@pytest.mark.parametrize("cval", [np.nan, np.inf, -np.inf, 0.0])
def test_shift_provenance_json_preserves_fill_value(bound_input, cval) -> None:
    operation = (
        ShiftFromInputOperation(along="y", cval=cval)
        if bound_input
        else ShiftOperation(shift=1.0, along="y", cval=cval)
    )
    spec = (
        script(
            start_label="Shift",
            active_name="shifted",
            script_inputs=(ScriptInput(name="data"), ScriptInput(name="shift")),
            primary_input="data",
            steps=(ReplayStep(operation=operation, input_bindings={"shift": "shift"}),),
        )
        if bound_input
        else full_data(operation)
    )
    restored_operation = parse_tool_provenance_operation(
        json.loads(operation.model_dump_json())
    )
    restored_spec = ToolProvenanceSpec.model_validate_json(spec.model_dump_json())
    restored_values = (
        restored_operation.cval,
        restored_spec.steps[0].operation.cval
        if bound_input
        else restored_spec.operations[0].cval,
    )
    for value in restored_values:
        if np.isnan(cval):
            assert np.isnan(value)
        else:
            assert value == cval


@pytest.mark.parametrize("bound_input", [False, True])
def test_shift_operation_recovers_legacy_null_fill_value(bound_input) -> None:
    data = _base_data().astype(float)
    original = (
        ShiftFromInputOperation(along="y")
        if bound_input
        else ShiftOperation(shift=1.0, along="y")
    )
    payload = original.model_dump(mode="json")
    payload["cval"] = None
    restored = parse_tool_provenance_operation(json.loads(json.dumps(payload)))

    assert isinstance(restored, type(original))
    assert np.isnan(restored.cval)
    assert np.isnan(restored.model_dump(mode="json")["cval"])
    if bound_input:
        inputs = {"shift": xr.DataArray(1.0)}
        actual = restored.apply_with_inputs(data, inputs)
        expected = original.apply_with_inputs(data, inputs)
    else:
        actual = restored.apply(data)
        expected = original.apply(data)
    xr.testing.assert_identical(actual, expected)
    assert bool(actual.isnull().any())


def test_shift_operation_round_trip_apply_and_generated_code() -> None:
    data = _base_data().astype(float)
    operation = ShiftOperation(
        shift=0.5,
        negate=True,
        along="y",
        shift_coords=False,
        keep_dim_order=False,
        assume_sorted=True,
        order=3,
        mode="grid-constant",
        cval=np.nan,
        prefilter=True,
    )

    payload = operation.model_dump(mode="json")
    assert parse_tool_provenance_operation(payload) == operation
    assert operation.batch_available is False
    assert operation.shift == 0.5
    assert operation.negate is True

    expected = erlab.analysis.transform.shift(
        data,
        -0.5,
        along="y",
        shift_coords=False,
        keep_dim_order=False,
        assume_sorted=True,
        order=3,
        mode="grid-constant",
        cval=np.nan,
        prefilter=True,
    )
    xr.testing.assert_identical(operation.apply(data), expected)

    code = typing.cast("str", full_data(operation).display_code())
    assert "era.transform.shift(" in code
    assert "-0.5" in code
    assert "negate" not in code
    assert "shift_coords" not in code
    assert "keep_dim_order=False" in code
    assert "assume_sorted=True" in code
    assert "mode=" in code
    assert "cval=" in code
    namespace = _exec_generated_code(
        code,
        {"data": data.copy(deep=True), "era": erlab.analysis, "np": np},
    )
    xr.testing.assert_identical(namespace["derived"], expected)


@pytest.mark.parametrize(
    ("operation", "expected_keywords"),
    [
        (
            ShiftOperation(shift=1.0, along="x"),
            {"along": "x"},
        ),
        (
            ShiftOperation(
                shift=1.0,
                along="x",
                mode="constant",
                cval=-2.0,
            ),
            {"along": "x", "cval": -2.0},
        ),
        (
            ShiftOperation(
                shift=1.0,
                along="x",
                mode="grid-constant",
                cval=0.0,
            ),
            {"along": "x", "mode": "grid-constant"},
        ),
    ],
)
def test_shift_operation_generated_code_omits_runtime_defaults(
    operation: ShiftOperation,
    expected_keywords,
) -> None:
    code = operation.expression_code("data")
    call = ast.parse(code, mode="eval").body
    assert isinstance(call, ast.Call)
    assert {
        kw.arg: ast.literal_eval(kw.value) for kw in call.keywords
    } == expected_keywords
    data = _base_data().astype(float)
    expected = erlab.analysis.transform.shift(data, 1.0, **expected_keywords)
    xr.testing.assert_identical(operation.apply(data), expected)
    result = _exec_generated_code(
        f"result = {code}", {"data": data, "era": erlab.analysis}
    )
    xr.testing.assert_identical(result["result"], expected)


@pytest.mark.parametrize("shift_coords", [False, True])
def test_tool_provenance_roundtrip_correct_with_edge(shift_coords) -> None:
    data = xr.DataArray(
        np.arange(28.0).reshape(4, 7),
        dims=("alpha", "eV"),
        coords={"alpha": [-1.5, -0.5, 0.5, 1.5], "eV": np.arange(7.0)},
        name="gold",
    )
    edge_fit = xr.Dataset(
        {"modelfit_coefficients": ("param", [0.15, -0.6])},
        coords={"param": ["c0", "c1"]},
    )
    expected = erlab.analysis.gold.correct_with_edge(
        data, edge_fit, shift_coords=shift_coords
    )
    spec = full_data(
        CorrectWithEdgeOperation(edge_fit=edge_fit, shift_coords=shift_coords)
    )
    payload = spec.model_dump(mode="json")

    reparsed_operation = parse_tool_provenance_operation(payload["operations"][0])
    assert isinstance(
        reparsed_operation,
        CorrectWithEdgeOperation,
    )
    xr.testing.assert_identical(reparsed_operation._decode_edge_fit(), edge_fit)

    reparsed_spec = parse_tool_provenance_spec(payload)
    assert reparsed_spec is not None
    xr.testing.assert_identical(reparsed_spec.apply(data), expected)
    last = reparsed_spec.display_rows()[-1].entry
    assert last.copyable
    assert last.code is not None
    namespace = _exec_generated_code(
        typing.cast("str", reparsed_spec.display_code()),
        {"data": data.copy(deep=True), "era": erlab.analysis, "xr": xr, "np": np},
    )
    xr.testing.assert_identical(namespace["derived"], expected)


def test_correct_with_edge_code_handles_nonfinite_dataset(monkeypatch) -> None:
    data = _base_data()
    edge_fit = xr.Dataset({"edge": ("x", [np.nan, np.inf, -np.inf])})

    @functools.wraps(erlab.analysis.gold.correct_with_edge)
    def correct_with_edge(data_arg, edge_fit_arg, *, shift_coords=True):
        xr.testing.assert_identical(edge_fit_arg, edge_fit)
        return data_arg.assign_attrs(shift_coords=shift_coords)

    monkeypatch.setattr(erlab.analysis.gold, "correct_with_edge", correct_with_edge)
    spec = full_data(CorrectWithEdgeOperation(edge_fit=edge_fit, shift_coords=False))
    code = typing.cast("str", spec.display_code())

    assert "imagetool" not in code
    assert "xr.Dataset.from_dict" in code
    namespace = _exec_generated_code(
        code,
        {"data": data.copy(deep=True), "era": erlab.analysis, "np": np, "xr": xr},
    )
    assert namespace["derived"].attrs["shift_coords"] is False


def test_edge_correction_records_fermi_edge_model_polynomial():
    model = erlab.analysis.fit.models.FermiEdge2dModel(degree=2)
    result = types.SimpleNamespace(
        model=model, best_values={"c0": 0.05, "c1": -0.03, "c2": 0.01}
    )
    fit = xr.Dataset({"modelfit_results": xr.DataArray(result)})
    operation = CorrectWithEdgeOperation.from_fit(fit, shift_coords=False)
    assert operation._decode_edge_fit() == (0.05, -0.03, 0.01)
    data = xr.DataArray(
        np.arange(28.0).reshape(4, 7),
        coords={"alpha": [-1.5, -0.5, 0.5, 1.5], "eV": np.linspace(-0.2, 0.2, 7)},
        dims=("alpha", "eV"),
    )
    expected = erlab.analysis.gold.correct_with_edge(data, fit, shift_coords=False)
    xr.testing.assert_identical(operation.apply(data), expected)
    code = operation.replay_code("scan", output_name="corrected")
    namespace = _exec_generated_code(code, {"scan": data, "era": erlab.analysis})
    xr.testing.assert_identical(namespace["corrected"], expected)


def test_tool_provenance_roundtrip_correct_with_edge_fit_dataset(
    gold, gold_fit_res
) -> None:
    spec = full_data(
        CorrectWithEdgeOperation(edge_fit=gold_fit_res, shift_coords=False)
    )

    payload = spec.model_dump(mode="json")
    json.dumps(payload)

    reparsed_operation = parse_tool_provenance_operation(payload["operations"][0])
    assert isinstance(reparsed_operation, CorrectWithEdgeOperation)
    entries = provenance_operation_code_trust_entries(
        reparsed_operation,
        location_prefix="operation",
    )
    assert entries == ()
    decoded = reparsed_operation._decode_edge_fit()
    xr.testing.assert_identical(
        decoded.drop_vars("modelfit_results"),
        gold_fit_res.drop_vars("modelfit_results"),
    )
    assert (
        decoded.modelfit_results.item().success
        == gold_fit_res.modelfit_results.item().success
    )

    reparsed_spec = parse_tool_provenance_spec(payload)
    assert reparsed_spec is not None
    assert reparsed_spec.display_code() is None
    xr.testing.assert_allclose(
        reparsed_spec.apply(gold),
        erlab.analysis.gold.correct_with_edge(gold, gold_fit_res, shift_coords=False),
    )


def test_tool_provenance_script_specs_reject_live_source() -> None:

    script_spec = script(
        ScriptCodeOperation(
            label="Fit current tool data",
            code="result = data.mean()",
        ),
        start_label="Start from current analysis-tool input data",
        seed_code="prepared = data.copy()",
        active_name="result",
    )
    reparsed_script = parse_tool_provenance_spec(script_spec.model_dump(mode="json"))

    assert reparsed_script is not None
    assert reparsed_script.display_rows()[0].entry.label == (
        "Start from current analysis-tool input data"
    )
    code = reparsed_script.display_code()
    assert code is not None
    data = _base_data()
    namespace = _exec_generated_code(code, {"data": data})
    xr.testing.assert_identical(namespace["result"], data.mean())
    with pytest.raises(
        TypeError, match="source_spec must be a live ToolProvenanceSpec"
    ):
        require_live_source_spec(reparsed_script)


def test_tool_provenance_parse_restores_legacy_structured_script_steps() -> None:
    payload = {
        "kind": "script",
        "start_label": "Run ImageTool manager action",
        "seed_code": "derived = data",
        "active_name": "derived",
        "operations": [
            {
                "op": "script_code",
                "label": "Concatenate selected ImageTools",
                "code": "derived = left + right",
            },
            {
                "op": "script_code",
                "label": 'Sort By(variables=("x",), ascending=False)',
                "code": 'derived = derived.sortby("x", ascending=False)',
            },
            {
                "op": "script_code",
                "label": "Average(dims=('y',))",
                "code": 'derived = derived.qsel.mean("y")',
            },
        ],
    }

    parsed = parse_tool_provenance_spec(payload)

    assert parsed is not None
    assert [operation.op for operation in parsed.operations] == [
        "script_code",
        "sortby",
        "qsel_aggregate",
    ]
    rows = [
        row
        for row in parsed.display_rows()
        if row.replay_ref is not None and row.replay_ref.kind == "operation"
    ]
    assert [row.edit_ref is not None for row in rows] == [True, True, True]
    data = _base_data()
    replayed = replay_script_provenance(
        parsed,
        {
            "data": data.copy(deep=True),
            "left": data.copy(deep=True),
            "right": data.copy(deep=True),
        },
        authorize=_authorize_execution,
    )
    xr.testing.assert_identical(
        replayed,
        (data + data).sortby("x", ascending=False).qsel.mean("y"),
    )


def test_tool_provenance_parse_keeps_non_active_self_assignments_as_script() -> None:
    data = xr.DataArray(
        [10.0, 20.0, 30.0],
        dims=("x",),
        coords={"x": [2.0, 1.0, 0.0]},
        name="scan",
    )
    payload = {
        "kind": "script",
        "start_label": "Run ImageTool manager action",
        "seed_code": "derived = data",
        "active_name": "derived",
        "operations": [
            {
                "op": "script_code",
                "label": "Prepare temporary data",
                "code": 'temp = derived.sortby("x", ascending=False)',
            },
            {
                "op": "script_code",
                "label": "Sort temporary data",
                "code": 'temp = temp.sortby("x")',
            },
        ],
    }

    parsed = parse_tool_provenance_spec(payload)

    assert parsed is not None
    assert [operation.op for operation in parsed.operations] == [
        "script_code",
        "script_code",
    ]
    replayed = replay_script_provenance(
        parsed, {"data": data}, authorize=_authorize_execution
    )
    xr.testing.assert_identical(replayed, data)


def test_tool_provenance_parse_keeps_script_input_self_assignment_as_script() -> None:
    data = xr.DataArray(
        [10.0, 20.0, 30.0],
        dims=("x",),
        coords={"x": [2.0, 1.0, 0.0]},
        name="scan",
    )
    payload = {
        "kind": "script",
        "start_label": "Run ImageTool manager action",
        "active_name": "derived",
        "script_inputs": [{"name": "data_0", "label": "ImageTool 0"}],
        "operations": [
            {
                "op": "script_code",
                "label": "Copy input",
                "code": "derived = data_0",
            },
            {
                "op": "script_code",
                "label": "Sort input alias",
                "code": 'data_0 = data_0.sortby("x")',
            },
        ],
    }

    parsed = parse_tool_provenance_spec(payload)

    assert parsed is not None
    assert [operation.op for operation in parsed.operations] == [
        "script_code",
        "script_code",
    ]
    replayed = replay_script_provenance(
        parsed, {"data_0": data}, authorize=_authorize_execution
    )
    xr.testing.assert_identical(replayed, data)


def test_tool_provenance_parse_restores_active_alias_structured_steps() -> None:
    data = xr.DataArray(
        [10.0, 20.0, 30.0],
        dims=("x",),
        coords={"x": [2.0, 1.0, 0.0]},
        name="scan",
    )
    payload = {
        "kind": "script",
        "start_label": "Run ImageTool manager action",
        "seed_code": "result = data",
        "active_name": "result",
        "operations": [
            {
                "op": "script_code",
                "label": "Sort active result",
                "code": 'result = result.sortby("x")',
            },
        ],
    }

    parsed = parse_tool_provenance_spec(payload)

    assert parsed is not None
    assert [operation.op for operation in parsed.operations] == ["sortby"]
    replayed = replay_script_provenance(
        parsed, {"data": data}, authorize=_authorize_execution
    )
    xr.testing.assert_identical(replayed, data.sortby("x"))


def test_tool_provenance_parse_legacy_script_call_parser_edges() -> None:
    def parse_codes(
        *codes: str | None,
        seed_code: str | None = "derived = data",
        active_name: str = "derived",
        script_inputs: tuple[dict[str, str], ...] = (),
        copyable: bool = True,
    ) -> ToolProvenanceSpec:
        parsed = parse_tool_provenance_spec(
            {
                "kind": "script",
                "start_label": "Run ImageTool manager action",
                "seed_code": seed_code,
                "active_name": active_name,
                "script_inputs": script_inputs,
                "operations": [
                    {
                        "op": "script_code",
                        "label": "Legacy script step",
                        "code": code,
                        "copyable": copyable,
                    }
                    for code in codes
                ],
            }
        )
        assert parsed is not None
        return parsed

    parsed = parse_codes(
        "derived = derived.isel(x=slice(0, 2))",
        "derived = derived.coarsen(x=2).mean()",
        "derived = derived.qsel(x=1.0)",
    )
    assert [operation.op for operation in parsed.operations] == [
        "isel",
        "coarsen",
        "qsel",
    ]
    assert parsed.operations[0] == IselOperation(kwargs={"x": slice(0, 2)})
    assert parsed.operations[1] == CoarsenOperation(
        dim={"x": 2},
        boundary="exact",
        side="left",
        coord_func="mean",
        reducer="mean",
    )
    assert parsed.operations[2] == QSelOperation(kwargs={"x": 1.0})

    conservative_codes = (
        "derived = derived.isel(x=slice(0, stop))",
        'derived = derived.sortby(np.array(["x"]))',
        "derived = derived.sortby(np.array([unknown]))",
        "derived = derived.sortby(unknown)",
        "derived = derived.isel(**extra)",
        "derived = make_data()",
        'derived = factory().sortby("x")',
        'derived = factory().data.sortby("x")',
        'derived = other.sortby("x")',
        "derived = derived.unknown.accessor()",
        "derived = derived.coarsen(x=step).mean()",
        'derived = derived.sortby("x")\nextra = derived',
        'derived, other = derived.sortby("x"), other',
        "derived = 1",
        'other = derived.sortby("x")',
    )
    parsed = parse_codes(*conservative_codes)
    assert all(
        isinstance(operation, ScriptCodeOperation) for operation in parsed.operations
    )
    assert [operation.code for operation in parsed.operations] == list(
        conservative_codes
    )

    parsed = parse_codes(
        'derived = derived.sortby("x")',
        seed_code="derived =",
        script_inputs=({"name": "derived", "label": "ImageTool"},),
    )
    assert [operation.op for operation in parsed.operations] == ["sortby"]

    parsed = parse_codes('derived = derived.sortby("x")', seed_code=None)
    assert [operation.op for operation in parsed.operations] == ["script_code"]

    parsed = parse_codes('derived = derived.sortby("x")', copyable=False)
    assert [operation.op for operation in parsed.operations] == ["script_code"]

    parsed = parse_codes(None)
    assert [operation.op for operation in parsed.operations] == ["script_code"]

    parsed = parse_codes("derived =")
    assert [operation.op for operation in parsed.operations] == ["script_code"]


def test_tool_provenance_parse_restores_mixed_active_legacy_steps() -> None:
    data = _base_data().assign_coords(x=[2.0, 1.0, 0.0])
    payload = {
        "kind": "script",
        "start_label": "Run ImageTool manager action",
        "seed_code": "result = data",
        "active_name": "result",
        "operations": [
            {
                "op": "script_code",
                "label": "Prepare temporary data",
                "code": "temp = result + 1.0",
            },
            {
                "op": "script_code",
                "label": "Sort active result",
                "code": 'result = result.sortby("x", ascending=False)',
            },
            {
                "op": "script_code",
                "label": "Average active result",
                "code": 'result = result.qsel.mean("y")',
            },
        ],
    }

    parsed = parse_tool_provenance_spec(payload)

    assert parsed is not None
    assert [operation.op for operation in parsed.operations] == [
        "script_code",
        "sortby",
        "qsel_aggregate",
    ]
    replayed = replay_script_provenance(
        parsed, {"data": data}, authorize=_authorize_execution
    )
    xr.testing.assert_identical(
        replayed,
        data.sortby("x", ascending=False).qsel.mean("y"),
    )


def test_current_structured_operations_round_trip_without_script_fallback() -> None:
    operations = _representative_structured_operations()
    assert {operation.op for operation in operations} == set(_OPERATION_TYPES) - {
        "assign_coord_from_input",
        "concat",
        "gold_correction",
        "gold_edge",
        "interpolate_from_input",
        "script_code",
        "python",
        "shift_from_input",
        "source_view",
    }
    assert (
        parse_tool_provenance_operation(
            {"op": "source_view", "source_kind": "selection"}
        ).op
        == "source_view"
    )

    def assert_round_trip_operations(
        spec: ToolProvenanceSpec,
        expected_ops: tuple[str, ...],
    ) -> None:
        parsed = parse_tool_provenance_spec(spec.model_dump(mode="json"))
        assert parsed is not None
        parsed_ops = parsed.operations
        assert tuple(operation.op for operation in parsed_ops) == expected_ops
        assert not any(isinstance(op, ScriptCodeOperation) for op in parsed_ops)

    for operation in operations:
        expected = () if operation.op == "sort_coord_order" else (operation.op,)
        assert_round_trip_operations(full_data(operation), expected)
        assert_round_trip_operations(public_data(operation), expected)
        assert_round_trip_operations(selection(operation), expected)
        assert_round_trip_operations(
            full_data(operation).to_replay_spec(),
            expected,
        )
        assert_round_trip_operations(
            file_load(
                start_label="Load data",
                seed_code="derived = data",
                file_load_source=_file_replay_source(),
                replay_stages=(
                    ReplayStage(
                        source_kind="full_data",
                        operations=(operation,),
                    ),
                ),
            ),
            expected,
        )


def test_tool_replay_provenance_helpers_compose_parent_provenance() -> None:

    parent = selection(IselOperation(kwargs={"x": slice(0, 2)}))
    local = script(
        ScriptCodeOperation(
            label="Compute tool output",
            code="result = derived.mean()",
        ),
        start_label="Start from current tool input data",
    )

    composed = compose_full_provenance(parent, local)

    assert composed is not None
    rows = composed.display_rows()
    assert rows[0].entry.label == ("Start from selected parent ImageTool data")
    assert rows[-1].entry.label == "Compute tool output"
    code = composed.display_code()
    assert code is not None
    assert "_itool_replay_" not in code
    data = xr.DataArray([1.0, 2.0, 3.0], dims="x")
    namespace = _exec_generated_code(code, {"data": data})
    xr.testing.assert_identical(namespace["result"], data.isel(x=slice(0, 2)).mean())

    assert compose_display_provenance(parent, full_data()) == (
        to_replay_provenance_spec(parent)
    )


def test_tool_provenance_compose_full_uses_parent_active_name_for_live_local() -> None:
    data = _base_data()
    parent = script(
        ScriptCodeOperation(
            label="Compute intermediate result",
            code="result = data + 1",
        ),
        start_label="Start from current tool input data",
        active_name="result",
    )
    local = full_data(QSelAggregationOperation(dims=("x",)))

    composed = compose_full_provenance(parent, local)

    assert composed is not None
    code = composed.display_code()
    assert code == "derived = (data + 1).qsel.mean('x')"
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    derived = namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xr.testing.assert_identical(derived, (data + 1).qsel.mean("x"))


def test_tool_provenance_compose_full_preserves_structured_live_steps() -> None:
    data = _base_data()
    parent = script(
        ScriptCodeOperation(
            label="Concatenate selected ImageTools",
            code="derived = data_0 + data_1",
        ),
        start_label="Run ImageTool manager action",
        active_name="derived",
        script_inputs=(
            ScriptInput(name="data_0", label="ImageTool 0: scan"),
            ScriptInput(name="data_1", label="ImageTool 1: scan"),
        ),
    )
    local = full_data(
        SortByOperation(variables=("x",), ascending=False),
        QSelAggregationOperation(dims=("y",)),
    )

    composed = compose_full_provenance(parent, local)

    assert composed is not None
    assert [operation.op for operation in composed.operations] == [
        "script_code",
        "sortby",
        "qsel_aggregate",
    ]
    rows = [
        row
        for row in composed.display_rows()
        if row.replay_ref is not None and row.replay_ref.kind == "operation"
    ]
    assert [row.edit_ref is not None for row in rows] == [True, True, True]
    derived = replay_script_provenance(
        composed,
        {
            "data_0": data.copy(deep=True),
            "data_1": data.copy(deep=True),
        },
        authorize=_authorize_execution,
    )
    xr.testing.assert_identical(
        derived,
        (data + data).sortby("x", ascending=False).qsel.mean("y"),
    )


def _composed_offset_scripts():
    parent = script(
        ScriptCodeOperation(
            label="Compute intermediate result",
            code="result = derived + 1",
        ),
        start_label="Start from current tool input data",
        seed_code="derived = data",
        active_name="result",
    )
    local = script(
        ScriptCodeOperation(
            label="Offset copied result",
            code="result = derived + 2",
        ),
        start_label="Start from current ImageTool data",
        active_name="result",
    )
    composed = compose_full_provenance(
        parent,
        local,
        script_context_names=("data", "derived", "data"),
    )

    assert composed is not None
    return parent, local, composed


def test_tool_provenance_script_context_binding_replays_current_output() -> None:
    data = _base_data()
    parent, local, composed = _composed_offset_scripts()
    assert (
        composed.display_rows()[0].entry.label == "Start from current tool input data"
    )
    assert [
        operation.derivation_entry().label for operation in composed.operations
    ] == [
        "Compute intermediate result",
        "Offset copied result",
    ]
    assert [step.context_names for step in composed.steps] == [(), ("data", "derived")]

    current = replay_script_provenance(
        parent, {"data": data}, authorize=_authorize_execution
    )
    expected = replay_script_provenance(
        local,
        {"data": current, "derived": current},
        authorize=_authorize_execution,
    )
    replayed = replay_script_provenance(
        composed, {"data": data}, authorize=_authorize_execution
    )
    xr.testing.assert_identical(replayed, expected)
    code = typing.cast("str", composed.display_code())
    assert "Start from current ImageTool data" not in code
    assert "derived = derived" not in code
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    result = namespace["result"]
    assert isinstance(result, xr.DataArray)
    xr.testing.assert_identical(result, expected)


@pytest.mark.parametrize("action", ["selected", "paste"])
@pytest.mark.parametrize("first", ["script", "average"])
def test_selected_python_uses_preceding_result(action: str, first: str) -> None:
    from contextlib import ExitStack

    from erlab._provenance import ProvenanceGraph
    from erlab._provenance._document import SelectedSteps
    from erlab._provenance._revisions import _ProvenanceRevisionStore

    target = _base_data() + 100.0
    if first == "script":
        _, _, program = _composed_offset_scripts()
        expected = target + 3
    else:
        program = script(
            QSelAggregationOperation(dims=("z",)),
            ScriptCodeOperation(label="Offset", code="result = data + 1"),
            start_label="Average scan",
            active_name="result",
            primary_input="data",
            script_inputs=(ScriptInput(name="data"),),
        )
        expected = target.mean("z").assign_coords(z=target.z.mean()) + 1

    replayed = replay_script_provenance(
        program, {"data": target}, authorize=_authorize_execution
    )
    xr.testing.assert_identical(replayed, expected)
    rows = [
        ((i,), "source", row, program)
        for i, row in enumerate(program.display_rows())
        if row.replay_ref is not None and row.replay_ref.kind == "operation"
    ]
    steps = _ProvenanceRevisionStore().selected_steps(rows, portable=True)
    assert isinstance(steps, SelectedSteps)
    if action == "selected":
        actual = _exec_generated_code(steps.code(), {"data": target})["result"]
    else:
        graph = ProvenanceGraph(authorize=_authorize_execution)
        graph.add_source("target", target)
        with ExitStack() as undo:
            graph.paste(
                ("target",),
                steps,
                source_graph_id=None,
                undo=undo,
                bind_code=lambda *_: None,
            )
            undo.pop_all()
        actual = graph.data(graph.current_revision("target"))
    xr.testing.assert_identical(actual, expected)


def test_tool_provenance_script_context_binding_validation() -> None:
    operation = ScriptCodeOperation(
        label="Offset copied result",
        code="result = derived + 2",
    )

    spec = ToolProvenanceSpec(
        kind="script",
        start_label="Run script",
        seed_code="derived = data",
        active_name="result",
        steps=(
            ReplayStep(
                operation=operation,
                context_names=("data", "derived", "data"),
            ),
        ),
    )
    assert spec.steps[0].context_names == ("data", "derived")
    assert (
        ToolProvenanceSpec(
            kind="script",
            start_label="Run script",
            active_name="result",
            steps=(ReplayStep(operation=operation),),
        )
        .steps[0]
        .context_names
        == ()
    )

    invalid_payloads: tuple[tuple[typing.Any, type[BaseException], str], ...] = (
        ("data", TypeError, "names must be a sequence"),
        ([None], ValidationError, "must not be None"),
    )
    for context_names, exc_type, message in invalid_payloads:
        with pytest.raises(exc_type, match=message):
            ReplayStep(operation=operation, context_names=context_names)

    with pytest.raises(ValidationError, match="cannot define script context"):
        ToolProvenanceSpec(
            kind="file",
            start_label="Load source",
            seed_code="derived = data",
            active_name="derived",
            file_load_source=_file_replay_source(),
            steps=(ReplayStep(operation=operation, context_names=("data",)),),
        )


def test_tool_provenance_script_context_bindings_follow_operation_edits() -> None:
    first = ScriptCodeOperation(
        label="Compute intermediate result",
        code="result = derived + 1",
    )
    second = ScriptCodeOperation(
        label="Offset copied result",
        code="result = derived + 2",
    )
    average = QSelAggregationOperation(dims=("x",))
    spec = ToolProvenanceSpec(
        kind="script",
        start_label="Run script",
        seed_code="derived = data",
        active_name="result",
        steps=(
            ReplayStep(operation=first),
            ReplayStep(
                operation=second,
                context_names=("data", "derived"),
            ),
            ReplayStep(operation=average, context_names=("data",)),
        ),
    )

    expanded = spec._replace_operation_ref(
        _ProvenanceStepRef("operation", operation_index=0),
        (first, SqueezeOperation()),
    )
    assert [step.context_names for step in expanded.steps] == [
        (),
        (),
        ("data", "derived"),
        ("data",),
    ]

    replaced_at_binding = spec._replace_operation_ref(
        _ProvenanceStepRef("operation", operation_index=1),
        (
            SqueezeOperation(),
            AssignAttrsOperation(attrs={"edited": True}),
        ),
    )
    assert [step.context_names for step in replaced_at_binding.steps] == [
        (),
        ("data", "derived"),
        (),
        ("data",),
    ]

    deleted_last = spec._replace_operation_ref(
        _ProvenanceStepRef("operation", operation_index=2),
        (),
    )
    assert [step.context_names for step in deleted_last.steps] == [
        (),
        ("data", "derived"),
    ]

    through_second = spec._prefix_through_ref(
        _ProvenanceStepRef("operation", operation_index=1)
    )
    assert [step.context_names for step in through_second.steps] == [
        (),
        ("data", "derived"),
    ]
    before_second = spec._prefix_before_ref(
        _ProvenanceStepRef("operation", operation_index=1)
    )
    assert before_second.steps[0].context_names == ()
    start_only = spec._prefix_through_ref(_ProvenanceStepRef("start"))
    assert start_only.operations == ()


def test_legacy_operations_model_copy_preserves_replay_step_metadata() -> None:
    spec = parse_tool_provenance_spec(
        {
            "schema_version": 2,
            "kind": "script",
            "start_label": "Run saved script",
            "seed_code": "derived = data",
            "active_name": "result",
            "replay_stages": [
                {
                    "source_kind": "public_data",
                    "operations": [{"op": "average", "dims": ["x"]}],
                }
            ],
            "operations": [
                {
                    "op": "script_code",
                    "label": "Offset result",
                    "code": "result = parent_data + 1",
                }
            ],
            "script_context_bindings": [
                {"operation_index": 0, "names": ["parent_data"]}
            ],
        }
    )
    assert spec is not None
    average, offset = spec.operations
    original_average_metadata = spec.steps[0].model_dump(
        exclude={"operation"}, mode="python"
    )
    original_offset_metadata = spec.steps[1].model_dump(
        exclude={"operation"}, mode="python"
    )

    appended = spec.model_copy(
        update={"operations": (average, offset, SqueezeOperation())}
    )
    assert appended.steps[0].model_dump(exclude={"operation"}, mode="python") == (
        original_average_metadata
    )
    assert appended.steps[1].model_dump(exclude={"operation"}, mode="python") == (
        original_offset_metadata
    )
    assert appended.steps[2] == ReplayStep(operation=SqueezeOperation())

    reordered = appended.model_copy(
        update={"operations": (offset, SqueezeOperation(), average)}
    )
    assert reordered.steps[0].context_names == ("parent_data",)
    assert reordered.steps[1] == ReplayStep(operation=SqueezeOperation())
    assert reordered.steps[2].legacy_context == spec.steps[0].legacy_context

    replaced_and_appended = spec.model_copy(
        update={
            "operations": (
                IselOperation(kwargs={"x": 0}),
                offset,
                SqueezeOperation(),
            )
        }
    )
    assert replaced_and_appended.steps[0].legacy_context == (
        spec.steps[0].legacy_context
    )
    assert replaced_and_appended.steps[1].context_names == ("parent_data",)
    assert replaced_and_appended.steps[2] == ReplayStep(operation=SqueezeOperation())


def test_legacy_operations_model_copy_rejects_ambiguous_duplicate_metadata() -> None:
    operation = QSelAggregationOperation(dims=("x",))
    spec = script(
        start_label="Run script",
        seed_code="derived = data",
        active_name="derived",
        steps=(
            ReplayStep(operation=operation, input_policy="current"),
            ReplayStep(operation=operation, input_policy="restored"),
        ),
    )

    with pytest.raises(ValueError, match="duplicate operations"):
        spec.model_copy(
            update={
                "operations": (
                    QSelAggregationOperation(dims=("x",)),
                    QSelAggregationOperation(dims=("x",)),
                    SqueezeOperation(),
                )
            }
        )


def test_tool_provenance_script_flat_step_prefix_and_display_rows() -> None:
    stage = ReplayStage(
        source_kind="full_data",
        operations=(
            QSelAggregationOperation(dims=("x",)),
            IselOperation(kwargs={"missing": 0}),
        ),
    )
    spec = script(
        ScriptCodeOperation(label="Offset", code="result = result + 1"),
        start_label="Run script",
        seed_code="result = data",
        active_name="result",
        replay_stages=(stage,),
    )
    stage_ref = _ProvenanceStepRef(
        "operation",
        operation_index=0,
    )

    through_stage = spec._prefix_through_ref(stage_ref)
    assert through_stage.operations == (QSelAggregationOperation(dims=("x",)),)
    assert all(not step.context_names for step in through_stage.steps)
    assert through_stage.active_name == "result"

    before_stage = spec._prefix_before_ref(
        _ProvenanceStepRef(
            "operation",
            operation_index=1,
        )
    )
    assert before_stage.operations == (QSelAggregationOperation(dims=("x",)),)
    assert all(not step.context_names for step in before_stage.steps)
    assert before_stage.active_name == "result"

    data = xr.DataArray(np.arange(3.0), dims=("x",), name="scan")
    rows = spec.display_rows(parent_data=data)
    assert [row.entry.label for row in rows[1:3]] == [
        'Aggregate(dims=("x",), func="mean")',
        "isel(missing=0)",
    ]
    assert rows[3].entry.label == "Offset"

    assert (
        ToolProvenanceSpec(
            kind="script",
            start_label="Run script",
            active_name="result",
        )._script_seed_output_name()
        is None
    )


def test_tool_provenance_script_prefix_tracks_active_output_name() -> None:
    spec = script(
        UniformInterpolationOperation(sizes={"x": 5}),
        GaussianFilterOperation(sigma={"x": 1.0}),
        ImageDerivativeOperation(
            method="diffn",
            kwargs={"coord": "x", "order": 2},
        ),
        TransposeOperation(),
        start_label="Start from current dtool input data",
        seed_code="derived = data",
        active_name="result",
    )

    expected_before = ("derived", "processed_data", "processed_data", "result")
    expected_through = ("processed_data", "processed_data", "result", "result")
    for operation_index in range(len(spec.operations)):
        ref = _ProvenanceStepRef(
            "operation",
            operation_index=operation_index,
        )
        before = spec._prefix_before_ref(ref)
        through = spec._prefix_through_ref(ref)

        assert before.active_name == expected_before[operation_index]
        assert through.active_name == expected_through[operation_index]
        assert script_provenance_replayable(
            before,
            external_input_names={"data"},
        )
        assert script_provenance_replayable(
            through,
            external_input_names={"data"},
        )


def test_tool_provenance_operation_group_replacement_preserves_script_context() -> None:
    grouped = stamp_operation_group(
        (
            ScriptCodeOperation(
                label="Offset copied result",
                code="result = derived + 2",
            ),
            QSelAggregationOperation(dims=("x",)),
        ),
        kind="demo",
        group_id="group-1",
    )
    spec = ToolProvenanceSpec(
        kind="script",
        start_label="Run script",
        seed_code="derived = data",
        active_name="result",
        operations=(
            ScriptCodeOperation(
                label="Compute intermediate result",
                code="result = derived + 1",
            ),
            *grouped,
        ),
        script_context_bindings=[
            {"operation_index": 1, "names": ["data", "derived"]},
        ],
    )

    replaced = spec._replace_operation_range_ref(
        _ProvenanceStepRef("operation", operation_index=2),
        1,
        3,
        (SqueezeOperation(),),
    )

    assert [operation.op for operation in replaced.operations] == [
        "script_code",
        "squeeze",
    ]
    assert [step.context_names for step in replaced.steps] == [(), ("data", "derived")]


def test_tool_provenance_range_ref_helpers_cover_invalid_and_replay_refs() -> None:
    operations = stamp_operation_group(
        (
            QSelAggregationOperation(dims=("x",)),
            SqueezeOperation(),
        ),
        kind="demo",
    )
    spec = full_data(*operations)
    ref = _ProvenanceStepRef("operation", operation_index=0)

    with pytest.raises(ValueError, match="operation provenance row"):
        spec._replace_operation_range_ref(
            _ProvenanceStepRef("start"),
            0,
            1,
            (),
        )
    with pytest.raises(ValueError, match="non-empty operation range"):
        spec._replace_operation_range_ref(ref, 1, 1, ())

    deleted = spec._replace_operation_range_ref(ref, 0, 2, ())
    assert deleted.operations == ()

    file_spec = _file_provenance_spec().append_replay_stage(full_data())
    stage_spec = file_spec.append_replay_stage(full_data(*operations))
    stage_ref = _ProvenanceStepRef(
        "operation",
        operation_index=1,
    )
    replaced = stage_spec._replace_operation_range_ref(
        stage_ref,
        0,
        2,
        (ThinOperation(mode="per_dim", factors={"x": 2}),),
    )
    assert replaced.operations == (ThinOperation(mode="per_dim", factors={"x": 2}),)


def test_tool_provenance_reorder_blocks_replays_generated_code() -> None:
    data = xr.DataArray(
        [[1.0, 2.0], [3.0, 6.0], [10.0, 20.0]],
        dims=("x", "y"),
        name="scan",
    )
    spec = full_data(
        IselOperation(kwargs={"x": slice(0, 2)}),
        NormalizeOperation(dims=("x",), mode="area"),
    )
    sections = reorder_sections(spec.operations)
    assert len(sections) == 1
    section = sections[0]
    reordered = spec._reorder_operation_blocks(
        {section.ref: tuple(reversed(tuple(block.ref for block in section.blocks)))},
    )

    assert [operation.op for operation in reordered.operations] == [
        "normalize",
        "isel",
    ]
    original_result = spec.apply(data)
    reordered_result = reordered.apply(data)
    assert not np.allclose(original_result.values, reordered_result.values)

    code = reordered.display_code(parent_data=data)
    assert code is not None
    namespace = _exec_generated_code(code, {"data": data})
    xr.testing.assert_identical(namespace["derived"], reordered_result)


def test_tool_provenance_reorder_keeps_groups_and_script_bindings_atomic() -> None:
    grouped = stamp_operation_group(
        (
            ScriptCodeOperation(label="Copy result", code="result = derived + 2"),
            QSelAggregationOperation(dims=("x",)),
        ),
        kind="demo",
        group_id="reorder-group",
    )
    spec = ToolProvenanceSpec(
        kind="script",
        start_label="Run script",
        seed_code="derived = data",
        active_name="result",
        operations=(
            ScriptCodeOperation(label="Initial result", code="result = derived + 1"),
            *grouped,
            AssignAttrsOperation(attrs={"reordered": True}),
        ),
        script_context_bindings=[
            {"operation_index": 1, "names": ["data", "derived"]},
        ],
    )
    sections = reorder_sections(spec.operations)
    assert len(sections) == 1
    section = sections[0]
    assert [(block.ref.start, block.ref.stop) for block in section.blocks] == [
        (0, 1),
        (1, 3),
        (3, 4),
    ]

    grouped_block = section.blocks[1].ref
    reordered = spec._reorder_operation_blocks(
        {
            section.ref: (
                grouped_block,
                section.blocks[2].ref,
                section.blocks[0].ref,
            )
        },
    )

    assert [operation.op for operation in reordered.operations] == [
        "script_code",
        "qsel_aggregate",
        "assign_attrs",
        "script_code",
    ]
    assert operation_group_range(reordered.operations, 0, kind="demo") == (0, 2)
    assert [step.context_names for step in reordered.steps] == [
        ("data", "derived"),
        (),
        (),
        (),
    ]


def test_tool_provenance_reorder_sections_respect_hidden_and_fixed_boundaries() -> None:
    hidden_boundary = full_data(
        IselOperation(kwargs={"x": slice(0, 2)}),
        ScriptCodeOperation(
            label="Hidden boundary",
            code="derived = derived.copy(deep=False)",
            visible=False,
        ),
        NormalizeOperation(dims=("x",)),
    )
    assert reorder_sections(hidden_boundary.operations) == ()

    fixed_middle = full_data(
        IselOperation(kwargs={"x": slice(0, 2)}),
        NormalizeOperation(dims=("x",)),
        AssignAttrsOperation(attrs={"done": True}),
    )
    assert (
        reorder_sections(
            fixed_middle.operations,
            fixed_ref=_ProvenanceStepRef("operation", operation_index=1),
        )
        == ()
    )

    staged = (
        _file_provenance_spec()
        .append_replay_stage(
            full_data(
                IselOperation(kwargs={"x": slice(0, 2)}),
                NormalizeOperation(dims=("x",)),
            )
        )
        .append_replay_stage(
            full_data(
                AssignAttrsOperation(attrs={"first": True}),
                AssignAttrsOperation(attrs={"second": True}),
            )
        )
    )
    sections = reorder_sections(staged.operations)
    assert len(sections) == 1
    section = sections[0]
    assert [(block.ref.start, block.ref.stop) for block in section.blocks] == [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
    ]
    orders = {section.ref: tuple(reversed([block.ref for block in section.blocks]))}
    reordered = staged._reorder_operation_blocks(
        orders,
    )
    assert reordered.operations == tuple(reversed(staged.operations))
    assert [step.input_policy for step in reordered.steps] == [
        "current",
        "current",
        "current",
        "current",
    ]

    invalid_orders = dict(orders)
    invalid_orders[section.ref] = (
        section.blocks[0].ref,
        section.blocks[0].ref,
    )
    with pytest.raises(ValueError, match="every block exactly once"):
        staged._reorder_operation_blocks(
            invalid_orders,
        )


def test_tool_provenance_reorder_planning_is_independent_of_display_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = full_data(
        IselOperation(kwargs={"x": slice(0, 2)}),
        NormalizeOperation(dims=("x",)),
    )

    def fail_display_projection(*args, **kwargs):
        raise AssertionError(
            "structural reorder planning must not use display projection"
        )

    monkeypatch.setattr(ToolProvenanceSpec, "display_rows", fail_display_projection)
    monkeypatch.setattr(
        ToolProvenanceSpec,
        "_streamlined_operation_refs",
        fail_display_projection,
    )
    sections = reorder_sections(spec.operations)
    assert len(sections) == 1
    assert [block.ref.start for block in sections[0].blocks] == [0, 1]


def test_tool_provenance_reorder_planning_preserves_structural_boundaries() -> None:
    malformed_group = AssignAttrsOperation(attrs={"malformed": True}).model_copy(
        update={
            "group": OperationGroupMarker(
                kind="test",
                id="incomplete",
                index=0,
                size=2,
            )
        }
    )
    spec = _file_provenance_spec().model_copy(
        update={
            "operations": (
                malformed_group,
                AssignAttrsOperation(attrs={"root_a": True}),
                AssignAttrsOperation(attrs={"root_b": True}),
            )
        }
    )
    hidden_boundary = ScriptCodeOperation(
        label="Internal boundary",
        code="derived = derived.copy(deep=False)",
        visible=False,
    )
    for stage in (
        full_data(RenameOperation(name="initial_boundary")),
        full_data(AssignAttrsOperation(attrs={"stage_0": True})),
        full_data(AssignAttrsOperation(attrs={"stage_1": True})),
        full_data(
            RenameOperation(name="stage_boundary"),
            AssignAttrsOperation(attrs={"stage_2a": True}),
            AssignAttrsOperation(attrs={"stage_2b": True}),
        ),
        full_data(AssignAttrsOperation(attrs={"stage_3": True})),
        full_data(AssignAttrsOperation(attrs={"stage_4": True})),
    ):
        spec = spec.append_replay_stage(stage)

    sections = reorder_sections(spec.operations)
    assert sections

    hidden_operations = (
        hidden_boundary,
        ScriptCodeOperation(label="Empty selection", code="derived = derived.isel()"),
        IselOperation(),
        RenameOperation(name="renamed"),
    )
    assert all(
        operation_reorder_entry(operation) is None for operation in hidden_operations
    )


def test_tool_provenance_reorder_requires_the_current_sections() -> None:
    spec = full_data(
        AssignAttrsOperation(attrs={"a": True}),
        AssignAttrsOperation(attrs={"b": True}),
        AssignAttrsOperation(attrs={"c": True}),
    )
    (section,) = reorder_sections(spec.operations)
    order = {section.ref: tuple(block.ref for block in reversed(section.blocks))}
    # The middle step is now a display filter. A stale request cannot move it.
    with pytest.raises(ValueError, match="does not match its sections"):
        spec._reorder_operation_blocks(
            order, fixed_ref=_ProvenanceStepRef("operation", operation_index=1)
        )


def test_tool_provenance_script_context_names_are_validation_only() -> None:
    parent = script(
        ScriptCodeOperation(
            label="Compute intermediate result",
            code="result = derived + 1",
        ),
        start_label="Start from current tool input data",
        seed_code="derived = data",
        active_name="result",
    )
    local_script = script(
        ScriptCodeOperation(
            label="Offset copied result",
            code="result = derived + 2",
        ),
        start_label="Run pasted script",
        active_name="result",
    )
    local_structured = full_data(QSelAggregationOperation(dims=("x",)))

    with pytest.raises(ValueError, match="script context names"):
        compose_full_provenance(
            parent,
            local_script,
            script_context_names=(typing.cast("str", None),),
        )
    composed = compose_full_provenance(
        parent,
        local_structured,
        script_context_names=("data", "derived"),
    )

    assert composed is not None
    assert all(not step.context_names for step in composed.steps)


def test_file_load_source_replay_call_round_trips() -> None:
    xarray_source = FileLoadSource(
        path="scan.h5",
        loader_label="Load Function",
        loader_text="xarray.load_dataarray",
        kwargs_text='engine="h5netcdf"',
        replay_call=FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            kwargs={"engine": "h5netcdf"},
            selection=FileDataSelection(kind="dataarray"),
            cast_float64=True,
        ),
        load_code='import xarray\n\ndata = xarray.load_dataarray("/tmp/scan.h5")',
    )
    parsed_xarray = FileLoadSource.model_validate(xarray_source.model_dump(mode="json"))
    assert parsed_xarray == xarray_source
    assert parsed_xarray.replay_call.kind == "callable"
    assert parsed_xarray.replay_call.target == "xarray.load_dataarray"
    assert parsed_xarray.replay_call.kwargs == {"engine": "h5netcdf"}
    assert parsed_xarray.replay_call.selection == FileDataSelection(kind="dataarray")
    assert parsed_xarray.replay_call.cast_float64 is True

    legacy_call = FileReplayCall.model_validate(
        {
            "kind": "callable",
            "target": "xarray.load_dataarray",
            "selected_index": 2,
        }
    )
    assert legacy_call.selection == FileDataSelection(kind="parsed_index", value=2)
    assert "selected_index" not in legacy_call.model_dump(mode="json")

    legacy_tree_call = FileReplayCall.model_validate(
        {
            "kind": "callable",
            "target": "xarray.load_datatree",
            "selection": {
                "kind": "datatree_path",
                "value": "/branch/image",
            },
        }
    )
    assert legacy_tree_call.selection == FileDataSelection(
        kind="datatree_variable",
        value=("/branch", "image"),
    )
    assert legacy_tree_call.model_dump(mode="json")["selection"] == {
        "kind": "datatree_variable",
        "value": ["/branch", "image"],
    }

    erlab_source = FileLoadSource(
        path="data_002.h5",
        loader_label="Loader",
        loader_text="example",
        kwargs_text="(none)",
        replay_call=FileReplayCall(
            kind="erlab_loader",
            target="example",
            kwargs={},
            selection=FileDataSelection(kind="dataarray"),
        ),
        load_code="erlab.io.set_loader('example')\ndata = erlab.io.load(2)",
    )
    parsed_erlab = FileLoadSource.model_validate(erlab_source.model_dump(mode="json"))
    assert parsed_erlab == erlab_source
    assert parsed_erlab.replay_call.kind == "erlab_loader"
    assert parsed_erlab.replay_call.target == "example"


def test_extension_load_source_code_uses_current_registration(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_script = tmp_path / "current_loader.py"
    current_script.write_text(
        """from pathlib import Path
import xarray as xr
from erlab.extensions import loader

@loader(id="load_data", name="Current Lab Data")
def read_current(path: Path) -> xr.DataArray:
    return xr.DataArray([2.0 * float(path.read_text())])
"""
    )
    data_path = tmp_path / "value.txt"
    data_path.write_text("3")
    current_descriptor = erlab.extensions.LoaderDescriptor(
        id="load_data",
        name="Current Lab Data",
        category="Lab",
        summary="",
        function_name="read_current",
    )
    monkeypatch.setattr(
        extension_api,
        "_resolve_registered_script_capability",
        lambda *_args: extension_api._RegisteredScriptCapability(
            registered_path=current_script,
            script_name=current_script.name,
            source_hash="b" * 64,
            descriptor=current_descriptor,
            source_bytes=current_script.read_bytes(),
        ),
    )

    class PinnedLoader:
        script_name = "lab_loader.py"
        source_hash = "a" * 64
        loader_id = "load_data"
        source_path = tmp_path / "missing" / "old_loader.py"
        descriptor = erlab.extensions.LoaderDescriptor(
            id="load_data",
            name="Current Lab Data",
            category="Lab",
            summary="",
            function_name="read_old",
        )

        def __call__(self, _path: pathlib.Path) -> xr.DataArray:
            raise RuntimeError("The pinned callable must not generate copied code")

    details = _load_source_details_from_file(
        data_path,
        (
            PinnedLoader(),
            {},
            FileDataSelection(kind="dataarray"),
        ),
    )
    if details.load_code is None:
        raise RuntimeError("The registered loader did not generate code")
    namespace = _exec_generated_code(details.load_code, {})

    assert details.loader_text == "current_loader.py: Current Lab Data"
    assert str(current_script) in details.load_code
    assert "old_loader.py" not in details.load_code
    assert ".read_current(" in details.load_code
    xr.testing.assert_identical(namespace["data"], xr.DataArray([6.0]))

    provenance = _load_provenance_from_file_details(
        data_path,
        (
            PinnedLoader(),
            {},
            FileDataSelection(kind="dataarray"),
        ),
    )
    if provenance is None or provenance.file_load_source is None:
        raise RuntimeError("The extension loader did not create provenance")
    assert provenance.file_load_source.load_code is None


def test_registered_extension_provenance_exposes_current_load_code(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script_path = tmp_path / "local_loader.py"
    script_path.write_text(
        """from pathlib import Path
import xarray as xr
from erlab.extensions import loader

@loader()
def load_data(path: Path) -> xr.DataArray:
    return xr.DataArray([float(path.read_text())])
"""
    )
    data_path = tmp_path / "value.txt"
    data_path.write_text("4")
    monkeypatch.setattr(
        extension_api,
        "_resolve_registered_script_capability",
        lambda *_args: extension_api._RegisteredScriptCapability(
            registered_path=script_path,
            script_name=script_path.name,
            source_hash="a" * 64,
            descriptor=erlab.extensions.LoaderDescriptor(
                id="load_data",
                name="Load data",
                category="Other",
                summary="",
                function_name="load_data",
            ),
            source_bytes=script_path.read_bytes(),
        ),
    )
    load_source = FileLoadSource(
        path=str(data_path),
        loader_label="Extension Loader",
        loader_text="local_loader.py: Load data",
        kwargs_text="(none)",
        replay_call=FileReplayCall(
            kind="extension_loader",
            target="local_loader.py",
            source_hash="a" * 64,
            capability_id="load_data",
            selection=FileDataSelection(kind="dataarray"),
        ),
        load_code="load_script('/sender/local_loader.py').load_data()",
    )

    details = _load_source_details_from_provenance(load_source)
    if details.load_code is None:
        raise RuntimeError("The registered loader did not generate code")
    namespace = _exec_generated_code(details.load_code, {})

    assert str(script_path) in details.load_code
    assert "/sender/local_loader.py" not in details.load_code
    xr.testing.assert_identical(namespace["data"], xr.DataArray([4.0]))


def test_embedded_only_extension_provenance_suppresses_recorded_load_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_reference(*_args: typing.Any) -> typing.NoReturn:
        raise erlab.extensions.ExtensionNotFoundError("not registered")

    monkeypatch.setattr(
        extension_api,
        "_resolve_registered_script_capability",
        missing_reference,
    )
    load_source = FileLoadSource(
        path="scan.txt",
        loader_label="Extension Loader",
        loader_text="embedded_loader.py: Load data",
        kwargs_text="(none)",
        replay_call=FileReplayCall(
            kind="extension_loader",
            target="embedded_loader.py",
            source_hash="a" * 64,
            capability_id="load_data",
            selection=FileDataSelection(kind="dataarray"),
        ),
        load_code="load_script('/sender/embedded_loader.py').load_data()",
    )

    details = _load_source_details_from_provenance(load_source)

    assert details.load_code is None


def test_provenance_file_source_capabilities_cover_script_backed_files(
    tmp_path: pathlib.Path,
) -> None:
    _register_local_callable_loader(xr.load_dataarray)
    path = tmp_path / "scan.h5"
    xr.DataArray(np.arange(3.0), dims=("x",)).to_netcdf(path, engine="h5netcdf")
    replay_call = FileReplayCall(
        kind="callable",
        target="xarray.load_dataarray",
        kwargs={"engine": "h5netcdf"},
        selected_index=0,
    )
    load_source = _file_replay_source(path, replay_call=replay_call)
    seed_code = (
        "import xarray\n\n"
        f"derived = xarray.load_dataarray({str(path)!r}, engine='h5netcdf')"
    )
    file_spec = file_load(
        start_label="Load data",
        seed_code=seed_code,
        file_load_source=load_source,
    ).append_replay_stage(full_data(QSelAggregationOperation(dims=("x",))))
    script_spec = script(
        start_label="Load data",
        seed_code=seed_code,
        active_name="derived",
        file_load_source=load_source,
        steps=file_spec.steps,
    )

    for spec in (file_spec, script_spec):
        assert has_file_load_source(spec)
        assert file_load_source_status(spec) == "loadable"
        operation_refs = tuple(iter_operation_refs(spec))
        assert [ref.operation_index for ref, _op in operation_refs] == [0]
        assert isinstance(operation_refs[0][1], QSelAggregationOperation)
    assert can_reload_without_trust(file_spec)
    assert not provenance_requires_code_trust(file_spec)
    assert not can_reload_without_trust(script_spec)
    assert can_reload_with_trusted_code(script_spec)
    assert provenance_requires_code_trust(script_spec)

    incomplete_file_spec = file_spec.model_copy(update={"file_load_source": None})
    assert file_load_source_status(incomplete_file_spec) == "no-file-load-source"
    assert not can_reload_without_trust(incomplete_file_spec)

    # Approval cannot supply a missing file or loader. Check both a direct
    # load and a script that uses it as an input.
    missing_loader = replay_call.model_copy(
        update={"kind": "erlab_loader", "target": "definitely-missing-erlab-loader"}
    )
    missing_callable = replay_call.model_copy(
        update={"target": "definitely_missing_erlab_callable.load"}
    )
    for changes, status in (
        ({"path": str(tmp_path / "missing.h5")}, "missing-file"),
        ({"replay_call": None}, "no-replay-call"),
        ({"replay_call": missing_loader}, "missing-loader"),
        ({"replay_call": missing_callable}, "missing-loader"),
    ):
        source = load_source.model_copy(update=changes)
        unavailable = script_spec.model_copy(update={"file_load_source": source})
        assert file_load_source_status(unavailable) == status
        assert not can_reload_without_trust(unavailable)
        assert not can_reload_with_trusted_code(unavailable)
        nested = script(
            start_label="Use the saved result",
            active_name="derived",
            root_input=ScriptInput(
                name="scan", provenance_spec=unavailable.model_dump(mode="json")
            ),
        )
        assert not can_reload_with_trusted_code(nested)


def test_script_without_a_file_requires_code_approval():
    plain_script = script(
        ScriptCodeOperation(
            label="Make data",
            code="derived = xr.DataArray([1.0])",
        ),
        start_label="Run script",
        active_name="derived",
    )
    assert not has_file_load_source(plain_script)
    assert file_load_source_status(plain_script) == "no-file-load-source"
    assert not can_reload_without_trust(plain_script)
    assert provenance_requires_code_trust(plain_script)
    assert provenance_code_trust_entries(
        plain_script,
        location_prefix="workspace/provenance",
    )


def test_nested_callable_file_provenance_uses_only_the_script_trust_boundary(
    tmp_path: pathlib.Path,
) -> None:
    _register_local_callable_loader(np.loadtxt)
    path = tmp_path / "source.dat"
    path.write_text("1 2\n3 4\n", encoding="utf-8")
    nested = file_load(
        start_label="Load nested input",
        seed_code="derived = xarray.DataArray(path)",
        file_load_source=FileLoadSource(
            path=str(path),
            loader_label="loadtxt",
            loader_text="numpy.loadtxt",
            kwargs_text="(none)",
            replay_call=FileReplayCall(
                kind="callable",
                target="numpy.loadtxt",
                kwargs={},
                selection=FileDataSelection(kind="dataarray"),
            ),
        ),
    )
    outer = script(
        ScriptCodeOperation(label="Copy", code="derived = source.copy()"),
        start_label="Use nested input",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="source",
                provenance_spec=nested.model_dump(mode="json"),
            ),
        ),
    )

    assert script_provenance_replayable(outer)
    assert provenance_requires_code_trust(outer)
    assert not can_reload_without_trust(outer)
    assert {
        entry.feature
        for entry in provenance_code_trust_entries(
            outer, location_prefix="workspace/provenance"
        )
    } == {
        "erlab.provenance.script-code",
    }
    with pytest.raises(TypeError, match="not trusted"):
        replay_script_provenance(outer, {})
    result = replay_script_provenance(outer, {}, authorize=_authorize_execution)
    xr.testing.assert_identical(result, xr.DataArray([[1.0, 2.0], [3.0, 4.0]]))


def test_file_reload_checks_extension_routine_operations(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "scan.nc"
    xr.DataArray([1.0]).to_netcdf(path)
    spec = file_load(
        start_label="Load data",
        seed_code=f"derived = xr.load_dataarray({str(path)!r})",
        file_load_source=FileLoadSource(
            path=str(path),
            loader_label="Load Function",
            loader_text="xarray.load_dataarray",
            kwargs_text="(none)",
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                selection=FileDataSelection(kind="dataarray"),
            ),
        ),
    ).append_replay_stage(
        full_data(
            ExtensionRoutineOperation(
                script_name="local_routine.py",
                source_hash="a" * 64,
                routine_id="scale",
                routine_name="Scale",
                parameters={},
            )
        )
    )
    calls: list[tuple[str, str, str, str]] = []

    def capability_status(
        script_name: str,
        source_hash: str,
        kind: str,
        capability_id: str,
    ) -> str:
        calls.append((script_name, source_hash, kind, capability_id))
        return "disabled"

    assert not can_reload_without_trust(
        spec,
        extension_status_resolver=typing.cast("typing.Any", capability_status),
    )
    assert calls == [("local_routine.py", "a" * 64, "routine", "scale")]


def test_provenance_replay_stage_source_view_and_empty_refs() -> None:
    data = _base_data()

    selection_view = _SourceViewOperation(source_kind="selection")
    public_view = _SourceViewOperation(source_kind="public_data")
    full_view = _SourceViewOperation(source_kind="full_data")

    xr.testing.assert_identical(
        selection_view.apply(data),
        erlab.utils.array._restore_nonuniform_dims(data),
    )
    assert (
        selection_view.derivation_label() == "Start from selected parent ImageTool data"
    )
    assert (
        public_view.derivation_label()
        == "Start from current parent ImageTool public data"
    )
    assert full_view.derivation_label() == "Start from current parent ImageTool data"
    assert full_view.expression_code("data") == "data.copy(deep=False)"
    assert selection_view.expression_code("data") == "data.copy(deep=False)"
    assert tuple(iter_operation_refs(None)) == ()


def test_file_provenance_validation_rejects_invalid_payloads() -> None:
    replay_stage = ReplayStage(source_kind="full_data")
    file_source = _file_replay_source()

    with pytest.raises(ValidationError, match="file selection index"):
        FileReplayCall(
            kind="callable", target="xarray.load_dataarray", selected_index=-1
        )
    with pytest.raises(ValidationError, match="target"):
        FileReplayCall(kind="callable", target="", selected_index=0)
    with pytest.raises(ValidationError, match="lowercase SHA-256"):
        FileReplayCall(
            kind="extension_loader",
            target="lab_loader.py",
            source_hash="not-a-source",
            capability_id="load_data",
            selection=FileDataSelection(kind="dataarray"),
        )
    with pytest.raises(ValidationError, match="source_hash and capability_id"):
        FileReplayCall(
            kind="extension_loader",
            target="lab_loader.py",
            selection=FileDataSelection(kind="dataarray"),
        )

    bad_kwargs_call = FileReplayCall.model_construct(
        kind="callable",
        target="xarray.load_dataarray",
        kwargs={1: "bad"},
        selection=FileDataSelection(kind="dataarray"),
    )
    with pytest.raises(TypeError, match="string keys"):
        bad_kwargs_call._validate_replay_call()

    assert ReplayStage(source_kind="full_data", operations=None).operations == ()
    with pytest.raises(TypeError, match="replay stage operations"):
        ReplayStage(source_kind="full_data", operations=1)
    with pytest.raises(TypeError, match="script-only operations"):
        ReplayStage(
            source_kind="full_data",
            operations=[
                ScriptCodeOperation(label="Generated", code="derived = derived")
            ],
        )
    with pytest.raises(TypeError, match="source must not be None"):
        ReplayStage.from_source_spec(typing.cast("typing.Any", None))

    assert ToolProvenanceSpec(kind="full_data", replay_stages=None).steps == ()
    with pytest.raises(TypeError, match="Serialized replay stages"):
        ToolProvenanceSpec(kind="full_data", replay_stages=1)
    migrated = ToolProvenanceSpec(
        kind="script",
        start_label="Start",
        active_name="derived",
        replay_stages=[replay_stage],
    )
    assert migrated.steps == ()

    with pytest.raises(ValidationError, match="must define `start_label`"):
        ToolProvenanceSpec(
            kind="file",
            seed_code="derived = data",
            active_name="derived",
            file_load_source=file_source,
        )
    with pytest.raises(ValidationError, match="must define `seed_code`"):
        ToolProvenanceSpec(
            kind="file",
            start_label="Load",
            active_name="derived",
            file_load_source=file_source,
        )
    with pytest.raises(ValidationError, match="must define `active_name`"):
        ToolProvenanceSpec(
            kind="file",
            start_label="Load",
            seed_code="derived = data",
            file_load_source=file_source,
        )
    with pytest.raises(ValidationError, match="must define `file_load_source`"):
        ToolProvenanceSpec(
            kind="file",
            start_label="Load",
            seed_code="derived = data",
            active_name="derived",
        )
    with pytest.raises(ValidationError, match="must define `replay_call`"):
        ToolProvenanceSpec(
            kind="file",
            start_label="Load",
            seed_code="derived = data",
            active_name="derived",
            file_load_source=file_source.model_copy(update={"replay_call": None}),
        )
    with pytest.raises(ValidationError, match="cannot define operations"):
        ToolProvenanceSpec(
            kind="file",
            start_label="Load",
            seed_code="derived = data",
            active_name="derived",
            file_load_source=file_source,
            operations=[QSelAggregationOperation(dims=("x",))],
        )
    with pytest.raises(TypeError, match="Replay steps can only"):
        full_data().append_replay_stage(full_data())


def test_extension_routine_rejects_invalid_source_identity() -> None:
    with pytest.raises(ValidationError, match="lowercase SHA-256"):
        ExtensionRoutineOperation(
            script_name="lab_routines.py",
            source_hash="not-a-source",
            routine_id="normalize",
            routine_name="Normalize",
            parameters={},
        )


@pytest.mark.parametrize(
    "script_name",
    ["lab", ".", "../lab.py", "folder/lab.py", "bad\x00.py"],
)
def test_extension_provenance_rejects_invalid_script_names(
    script_name: str,
) -> None:
    with pytest.raises(ValidationError, match=r"must be a \.py basename"):
        ExtensionRoutineOperation(
            script_name=script_name,
            source_hash="a" * 64,
            routine_id="normalize",
            routine_name="Normalize",
            parameters={},
        )
    with pytest.raises(ValidationError, match=r"must be a \.py basename"):
        FileReplayCall(
            kind="extension_loader",
            target=script_name,
            source_hash="a" * 64,
            capability_id="load_data",
            selection=FileDataSelection(kind="dataarray"),
        )


def test_extension_provenance_preserves_valid_script_name_spelling() -> None:
    operation = ExtensionRoutineOperation(
        script_name="Lab_Routines.PY",
        source_hash="a" * 64,
        routine_id="normalize",
        routine_name="Normalize",
        parameters={},
    )
    replay_call = FileReplayCall(
        kind="extension_loader",
        target="Lab_Loaders.PY",
        source_hash="b" * 64,
        capability_id="load_data",
        selection=FileDataSelection(kind="dataarray"),
    )

    assert operation.script_name == "Lab_Routines.PY"
    assert replay_call.target == "Lab_Loaders.PY"


def test_file_provenance_display_entries_keep_steps_after_stage_failure() -> None:
    spec = (
        _file_provenance_spec()
        .append_replay_stage(full_data(SelOperation(kwargs={"missing": 0})))
        .append_replay_stage(full_data(SqueezeOperation()))
    )

    rows = spec.display_rows(parent_data=_base_data())
    assert [row.entry.label for row in rows] == [
        "Load data from file 'scan.h5'",
        "sel(missing=0)",
        "squeeze()",
    ]
    code = spec.display_code(parent_data=_base_data())
    assert code is not None
    assert ".sel(missing=0)" in code
    assert ".squeeze()" in code


def test_tool_provenance_display_rows_expose_edit_and_replay_refs() -> None:
    file_spec = _file_provenance_spec().append_replay_stage(
        full_data(QSelAggregationOperation(dims=("x",)))
    )
    file_rows = file_spec.display_rows(parent_data=_base_data())

    assert file_rows[0].edit_ref == _ProvenanceStepRef("file_load")
    assert file_rows[0].replay_ref == _ProvenanceStepRef("file_load")
    assert file_rows[1].edit_ref == _ProvenanceStepRef(
        "operation",
        operation_index=0,
    )
    assert file_rows[1].replay_ref == file_rows[1].edit_ref

    live_spec = full_data(
        CoarsenOperation(
            dim={"x": 2},
            boundary="trim",
            side="left",
            coord_func="mean",
            reducer="mean",
        )
    )
    live_rows = live_spec.display_rows(parent_data=_base_data(), scope="source")

    assert live_rows[0].scope == "source"
    assert live_rows[0].edit_ref is None
    assert live_rows[0].replay_ref == _ProvenanceStepRef("start")
    assert live_rows[1].scope == "source"
    assert live_rows[1].edit_ref == _ProvenanceStepRef(
        "operation",
        operation_index=0,
    )

    script_spec = script(
        ScriptCodeOperation(label="Run code", code="derived = data"),
        QSelAggregationOperation(dims=("x",)),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="source", label="Input"),),
    )
    script_rows = script_spec.display_rows()

    assert script_rows[1].edit_ref is None
    assert script_rows[1].replay_ref == _ProvenanceStepRef(
        "script_input",
        script_input_index=0,
    )
    assert script_rows[2].edit_ref == _ProvenanceStepRef(
        "operation",
        operation_index=0,
    )
    assert script_rows[2].replay_ref == _ProvenanceStepRef(
        "operation",
        operation_index=0,
    )
    assert script_rows[3].edit_ref == _ProvenanceStepRef(
        "operation",
        operation_index=1,
    )


def test_file_provenance_compose_fallbacks_and_replay_aliases() -> None:
    file_spec = _file_provenance_spec()

    assert replay_input_name(None) is None
    assert script(start_label="Start", active_name="derived").display_code() is None
    assert (
        script(
            start_label="Start",
            seed_code="derived = data",
            active_name="derived",
        ).display_code()
        is None
    )
    assert compose_full_provenance(None, None) is None
    local_replay = compose_full_provenance(
        None, full_data(QSelAggregationOperation(dims=("x",)))
    )
    assert local_replay is not None
    assert local_replay.kind == "script"

    assert compose_full_provenance(file_spec, full_data()) == file_spec
    assert _as_script_replay_spec(full_data()).kind == "script"

    script_local = script(
        ScriptCodeOperation(label="Offset", code="result = derived + 1"),
        start_label="Run generated code",
        seed_code="derived = data",
        active_name="result",
    )
    file_with_script = compose_full_provenance(file_spec, script_local)
    assert file_with_script is not None
    assert file_with_script.kind == "script"
    assert file_with_script.file_load_source == file_spec.file_load_source
    assert file_with_script.display_code() == (
        "import xarray\nresult = xarray.load_dataarray('scan.h5') + 1"
    )

    file_with_stage = file_spec.append_replay_stage(
        full_data(QSelAggregationOperation(dims=("x",)))
    )
    staged_with_script = compose_full_provenance(
        file_with_stage,
        script_local,
    )
    assert staged_with_script is not None
    assert staged_with_script.kind == "script"
    assert staged_with_script.file_load_source == file_spec.file_load_source
    assert any(
        isinstance(step.operation, QSelAggregationOperation)
        for step in staged_with_script.steps
    )
    assert all(
        not isinstance(step.operation, ScriptCodeOperation)
        for step in staged_with_script.steps[:1]
    )
    staged_rows = staged_with_script.display_rows()
    assert staged_rows[0].edit_ref == _ProvenanceStepRef("file_load")
    assert staged_rows[1].edit_ref == _ProvenanceStepRef(
        "operation",
        operation_index=0,
    )

    script_parent = script(
        ScriptCodeOperation(
            label="Crop",
            code="derived = derived.isel(x=0)",
        ),
        start_label="Run parent script",
        seed_code="derived = data_0",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="Input"),),
    )
    staged_local = script(
        ScriptCodeOperation(label="Offset", code="result = derived + 1"),
        start_label="Run local script",
        active_name="result",
        replay_stages=(
            ReplayStage.from_source_spec(
                selection(QSelAggregationOperation(dims=("x",)))
            ),
        ),
    )
    script_with_ordered_stage = compose_full_provenance(
        script_parent,
        staged_local,
    )
    assert script_with_ordered_stage is not None
    assert script_with_ordered_stage.kind == "script"
    assert [operation.op for operation in script_with_ordered_stage.operations] == [
        "script_code",
        "qsel_aggregate",
        "script_code",
    ]
    ordered_rows = script_with_ordered_stage.display_rows()
    assert all(row.entry.label != staged_local.start_label for row in ordered_rows)
    assert any(
        row.edit_ref
        == _ProvenanceStepRef(
            "operation",
            operation_index=1,
        )
        for row in ordered_rows
    )

    alias_local = script(
        QSelAggregationOperation(dims=("x",)),
        start_label="Start from current ktool input data",
        seed_code="scan_kconv = derived",
        active_name="scan_kconv",
    )
    alias_composed = compose_full_provenance(file_spec, alias_local)
    assert alias_composed is not None
    assert alias_composed.kind == "script"
    assert isinstance(alias_composed.operations[0], ScriptCodeOperation)
    assert alias_composed.operations[0].visible is False
    assert isinstance(alias_composed.operations[1], QSelAggregationOperation)
    assert all(
        row.entry.label != "Start from current ktool input data"
        for row in alias_composed.display_rows()
    )
    assert any(
        isinstance(row.edit_ref, _ProvenanceStepRef)
        and row.edit_ref.operation_index == 1
        for row in alias_composed.display_rows()
    )

    watched_parent = script(
        start_label="Start from watched variable 'watched_data'",
        seed_code="derived = watched_data",
        active_name="derived",
    )
    default_seed_local = script(
        ScriptCodeOperation(label="Mean", code="result = derived.mean()"),
        start_label="Use current parent output",
        seed_code="derived = data",
        active_name="result",
    )
    watched_composed = compose_full_provenance(watched_parent, default_seed_local)
    assert watched_composed is not None
    assert watched_composed.display_code() == "result = watched_data.mean()"
    assert watched_composed.display_code() == "result = watched_data.mean()"

    result_parent = script(
        ScriptCodeOperation(
            label="Compute intermediate result",
            code="result = data + 1",
        ),
        start_label="Start",
        active_name="result",
    )
    no_seed_local = script(
        ScriptCodeOperation(label="Mean", code="result = derived.mean()"),
        start_label="Use parent result",
        active_name="derived",
    )
    result_composed = compose_full_provenance(result_parent, no_seed_local)
    assert result_composed is not None
    assert result_composed.display_code() == "result = (data + 1).mean()"
    assert all(
        row.entry.label != "Use parent result" for row in result_composed.display_rows()
    )

    promoted = mark_promoted_1d_source(_base_data().copy(deep=False))
    assert (
        compose_display_provenance(
            watched_parent,
            selection(IselOperation(), SortCoordOrderOperation()),
            parent_data=promoted,
        )
        is not None
    )
    assert compose_display_provenance(
        watched_parent, None
    ) == to_replay_provenance_spec(watched_parent)


@pytest.mark.parametrize("parent_kind", ["script", "file"])
@pytest.mark.parametrize("source_builder", [public_data, selection])
def test_compose_operation_free_restored_source_preserves_nonuniform_dimensions(
    parent_kind: str,
    source_builder: collections.abc.Callable[[], ToolProvenanceSpec],
    tmp_path: pathlib.Path,
) -> None:
    public = xr.DataArray(
        np.arange(20.0).reshape(5, 4),
        dims=("x", "y"),
        coords={"x": [0.0, 0.2, 0.8, 1.4, 2.0], "y": np.arange(4)},
        name="scan",
    )

    if parent_kind == "file":
        path = tmp_path / "nonuniform.nc"
        public.to_netcdf(path)
        parent = file_load(
            start_label="Load nonuniform data",
            seed_code=(
                f"import xarray\n\nderived = xarray.load_dataarray({str(path)!r})"
            ),
            file_load_source=_file_replay_source(path),
        )
        replay_inputs: dict[str, xr.DataArray] = {}
    else:
        parent = script(
            start_label="Start from data",
            seed_code="derived = data",
            active_name="derived",
        )
        replay_inputs = {"data": public}

    composed = compose_full_provenance(parent, source_builder())

    assert composed is not None
    assert len(composed.steps) == 1
    assert isinstance(composed.steps[0].operation, _SourceViewOperation)
    if composed.kind == "file":
        replayed = replay_file_provenance(composed)
    else:
        replayed = replay_script_provenance(composed, replay_inputs)
    xr.testing.assert_identical(replayed, public)

    code = composed.display_code()
    if composed.kind == "file":
        assert code is not None
        namespace = _exec_generated_code(code, replay_inputs)
        xr.testing.assert_identical(
            namespace[typing.cast("str", composed.active_name)], public
        )
    else:
        assert code is None


def test_script_provenance_supports_named_console_inputs() -> None:
    left = script(
        ScriptCodeOperation(
            label="Offset left input",
            code="data_0 = data_0 + 1.0",
        ),
        start_label="Load left",
        seed_code=(
            "import xarray as xr\n\ndata_0 = xr.DataArray([1.0, 2.0], dims=['x'])"
        ),
        active_name="data_0",
    )
    right = script(
        start_label="Load right",
        seed_code=(
            "import xarray as xr\n\ndata_1 = xr.DataArray([0.5, 1.5], dims=['x'])"
        ),
        active_name="data_1",
    )
    spec = script(
        ScriptCodeOperation(
            label="Subtract console inputs",
            code="derived = data_0 - data_1",
        ),
        start_label="Run ImageTool manager console code",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="data_0",
                label="ImageTool 0",
                node_uid="left",
                provenance_spec=left,
            ),
            ScriptInput(
                name="data_1",
                label="ImageTool 1",
                node_uid="right",
                provenance_spec=right,
            ),
        ),
    )

    reparsed = parse_tool_provenance_spec(spec.model_dump(mode="json"))

    assert reparsed == spec
    assert [row.entry.label for row in spec.display_rows()] == [
        "Run ImageTool manager console code",
        "Use data_0 from ImageTool 0",
        "Use data_1 from ImageTool 1",
        "Subtract console inputs",
    ]
    rows = spec.display_rows()
    assert not rows[1].on_primary_chain
    assert not rows[1].children[0].on_primary_chain
    assert not rows[1].children[1].on_primary_chain
    assert rows[3].on_primary_chain
    assert rows[1].children[0].entry.label == "Load left"
    assert rows[1].children[0].replay_ref == _ProvenanceStepRef("start")
    assert rows[1].children[0].script_input_path == (0,)
    assert rows[1].children[1].entry.label == "Offset left input"
    assert rows[1].children[1].edit_ref == _ProvenanceStepRef(
        "operation", operation_index=0
    )
    assert rows[1].children[1].replay_ref == _ProvenanceStepRef(
        "operation", operation_index=0
    )
    assert rows[1].children[1].script_input_path == (0,)
    assert rows[2].children[0].entry.label == "Load right"
    assert rows[2].children[0].script_input_path == (1,)
    assert rows[3].edit_ref == _ProvenanceStepRef(
        "operation",
        operation_index=0,
    )
    assert rows[3].replay_ref == _ProvenanceStepRef(
        "operation",
        operation_index=0,
    )
    code = typing.cast("str", spec.display_code())
    namespace = _exec_generated_code(code, {})
    xr.testing.assert_identical(
        namespace["derived"],
        xr.DataArray([1.5, 1.5], dims=["x"]),
    )


def test_script_input_code_reuses_shared_file_replay_prefix(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "polarization.nc"
    source = xr.DataArray(
        np.arange(12.0).reshape(2, 2, 3),
        dims=("pol", "energy", "k"),
        coords={"pol": ["LH", "LV"], "energy": [0.0, 1.0], "k": [0, 1, 2]},
    )
    source.to_netcdf(path)
    file_spec = file_load(
        start_label="Load both polarizations",
        seed_code=f"import xarray\n\nderived = xarray.load_dataarray({str(path)!r})",
        file_load_source=FileLoadSource(
            path=str(path),
            loader_label="xarray.load_dataarray",
            loader_text="xarray.load_dataarray",
            kwargs_text="",
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                selected_index=0,
            ),
        ),
    )
    shared_stage = full_data(QSelAggregationOperation(dims=("k",)))
    left_stage = selection(
        SelOperation(kwargs={"pol": "LH"}),
        SqueezeOperation(),
    )
    right_stage = selection(
        SelOperation(kwargs={"pol": "LV"}),
        SqueezeOperation(),
    )
    left_spec = compose_full_provenance(
        compose_full_provenance(file_spec, shared_stage),
        left_stage,
    )
    right_spec = compose_full_provenance(
        compose_full_provenance(file_spec, shared_stage),
        right_stage,
    )
    assert left_spec is not None
    assert right_spec is not None
    spec = script(
        ScriptCodeOperation(
            label="Subtract polarizations",
            code="derived = data_0 - data_1",
        ),
        start_label="Run ImageTool manager console code",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="data_0",
                label="ImageTool 0: LH",
                provenance_spec=left_spec,
            ),
            ScriptInput(
                name="data_1",
                label="ImageTool 1: LV",
                provenance_spec=right_spec,
            ),
        ),
    )

    code = typing.cast("str", spec.display_code())

    assert code.count("xarray.load_dataarray") == 1
    assert code.count(".qsel.mean") == 1
    assert sum(line.startswith("data_0 =") for line in code.splitlines()) == 1
    assert sum(line.startswith("data_1 =") for line in code.splitlines()) == 1
    assert code.count(".copy(deep=True)") == 2
    assert "restore_nonuniform_dims" not in code
    namespace = _exec_generated_code(code, {})
    expected = left_stage.apply(shared_stage.apply(source)) - right_stage.apply(
        shared_stage.apply(source)
    )
    xr.testing.assert_identical(namespace["derived"], expected)


def test_script_input_code_keeps_distinct_structured_replay_nodes() -> None:
    first = file_load(
        start_label="Load first",
        seed_code="import xarray\n\nderived = xarray.load_dataarray('scan.h5')",
        file_load_source=_file_replay_source(
            "scan.h5",
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                selected_index=0,
            ),
        ),
    )
    second = file_load(
        start_label="Load second",
        seed_code="import xarray\n\nderived = xarray.load_dataarray('scan.h5')",
        file_load_source=_file_replay_source(
            "scan.h5",
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                selected_index=1,
            ),
        ),
    )
    spec = script(
        ScriptCodeOperation(
            label="Subtract inputs",
            code="derived = data_0 - data_1",
        ),
        start_label="Run ImageTool manager console code",
        active_name="derived",
        script_inputs=(
            ScriptInput(name="data_0", label="ImageTool 0", provenance_spec=first),
            ScriptInput(
                name="data_1",
                label="ImageTool 1",
                provenance_spec=second,
            ),
        ),
    )

    code = typing.cast("str", spec.display_code())

    assert code.count("xarray.load_dataarray") == 2


def test_lazy_script_input_rows_materialize_children_once(monkeypatch) -> None:
    nested = script(
        start_label="Nested input",
        seed_code="nested = data",
        active_name="nested",
    )
    spec = script(
        start_label="Outer script",
        seed_code="derived = nested",
        active_name="derived",
        script_inputs=(
            ScriptInput(name="nested", label="Nested", provenance_spec=nested),
        ),
    )
    parse_calls = 0
    original_parse = ScriptInput.parsed_provenance_spec

    def _record_parse(script_input):
        nonlocal parse_calls
        parse_calls += 1
        return original_parse(script_input)

    monkeypatch.setattr(ScriptInput, "parsed_provenance_spec", _record_parse)

    input_row = spec.display_rows(_lazy_script_inputs=True)[1]
    assert parse_calls == 0

    children = input_row.materialized_children()
    assert children
    assert input_row.materialized_children() is children
    assert parse_calls == 1


def test_recipe_display_keeps_primary_history_and_lazy_auxiliary(monkeypatch) -> None:
    primary = _file_provenance_spec().append_operations(
        QSelAggregationOperation(dims=("x",))
    )
    auxiliary = script(
        start_label="Load shift",
        seed_code="shift = data",
        active_name="shift",
        script_inputs=(ScriptInput(name="data", label="Old shift label"),),
    )
    spec = recipe(
        ReplayStep(
            operation=ShiftFromInputOperation(along="y"),
            input_bindings={"shift": "shift"},
        ),
        start_label="Shift data",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="primary", provenance_spec=primary, revision_id="primary-r"
            ),
            ScriptInput(name="shift", provenance_spec=auxiliary, revision_id="shift-r"),
        ),
        primary_input="primary",
    )
    parsed_inputs = []
    original_parse = ScriptInput.parsed_provenance_spec

    def record_parse(script_input):
        parsed_inputs.append(script_input.name)
        return original_parse(script_input)

    monkeypatch.setattr(ScriptInput, "parsed_provenance_spec", record_parse)
    rows = spec.display_rows(
        _lazy_script_inputs=True, source_label_resolver=lambda _: "Saved"
    )

    assert parsed_inputs == ["primary"]
    assert len(rows) == 3
    assert rows[0].edit_ref == _ProvenanceStepRef("file_load")
    assert rows[0].script_input_path == (0,)
    assert rows[1].edit_ref == _ProvenanceStepRef("operation", operation_index=0)
    assert rows[1].script_input_path == (0,)
    assert rows[1].revision_id == "primary-r"
    assert all(row.on_primary_chain for row in rows)
    assert rows[2].edit_ref == _ProvenanceStepRef("operation", operation_index=0)
    assert rows[2].script_input_path == ()
    input_row = rows[2].children[0]
    assert input_row.replay_ref == _ProvenanceStepRef(
        "script_input", script_input_index=1
    )
    assert not input_row.on_primary_chain
    assert input_row.revision_id == "shift-r"
    children = input_row.materialized_children()
    assert parsed_inputs == ["primary", "shift"]
    assert all(not row.on_primary_chain for row in children)
    assert all(row.script_input_path == (1,) for row in children)
    assert children[1].entry.label == "Use data from Saved"
    assert input_row.materialized_children() is children


@pytest.mark.parametrize(
    "code",
    [
        "result = data / reference",
        "result = data / globals()['reference']",
        "def normalize():\n    return data / reference\nresult = normalize()",
    ],
)
def test_python_step_display_preserves_its_declared_input_namespace(code) -> None:
    reference_spec = full_data(QSelAggregationOperation(dims=("x",))).to_replay_spec()
    spec = script(
        ScriptCodeOperation(label="Normalize", code=code),
        start_label="Normalize data",
        active_name="result",
        primary_input="data",
        script_inputs=(
            ScriptInput(name="data", revision_id="data-r"),
            ScriptInput(
                name="reference",
                node_uid="reference-tool",
                provenance_spec=reference_spec,
                revision_id="reference-r",
            ),
        ),
    )
    restored = ToolProvenanceSpec.model_validate_json(spec.model_dump_json())
    rows = restored.display_rows(_lazy_script_inputs=True)
    assert len(rows) == 2
    reference_row = rows[1].children[0]
    assert reference_row.replay_ref == _ProvenanceStepRef(
        "script_input", script_input_index=1
    )
    assert reference_row.revision_id == "reference-r"
    assert not reference_row.on_primary_chain
    assert reference_row.children == ()
    nested = reference_row.materialized_children()
    assert nested
    assert all(row.script_input_path == (1,) for row in nested)


def test_primary_history_preserves_inputs_not_bound_to_a_visible_step() -> None:
    spec = script(
        AssignAttrsOperation(attrs={"normalized": True}),
        start_label="Normalize inputs",
        active_name="result",
        primary_input="data",
        script_inputs=(ScriptInput(name="data"), ScriptInput(name="reference")),
    )
    rows = spec.display_rows()
    assert [row.replay_ref for row in rows] == [
        _ProvenanceStepRef("script_input", script_input_index=0),
        _ProvenanceStepRef("script_input", script_input_index=1),
        _ProvenanceStepRef("operation", operation_index=0),
    ]
    assert rows[0].on_primary_chain
    assert not rows[1].on_primary_chain
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    without_step = spec._replace_operation_range_ref(rows[2].replay_ref, 0, 1, ())
    prefix = spec._prefix_before_ref(rows[2].replay_ref)
    for candidate in (without_step, prefix):
        assert [item.name for item in candidate.script_inputs] == ["data"]
        assert candidate.active_name == "data"
        actual = replay_script_provenance(
            candidate,
            {"data": data},
            authorize=_authorize_execution,
        )
        xr.testing.assert_identical(actual, data)


def test_python_input_retention_is_shared_by_prefix_and_step_replacement() -> None:
    spec = script(
        ScriptCodeOperation(label="Normalize", code="result = data / reference"),
        AssignAttrsOperation(attrs={"normalized": True}),
        start_label="Normalize data",
        active_name="result",
        primary_input="data",
        script_inputs=(ScriptInput(name="data"), ScriptInput(name="reference")),
    )
    ref = _ProvenanceStepRef("operation", operation_index=0)
    prefix = spec._prefix_through_ref(ref)
    replaced = spec._replace_operation_range_ref(
        _ProvenanceStepRef("operation", operation_index=1), 1, 2, ()
    )
    assert prefix.script_inputs == replaced.script_inputs == spec.script_inputs
    assert prefix.display_rows()[1].children[0].replay_ref == _ProvenanceStepRef(
        "script_input", script_input_index=1
    )
    no_python = spec._replace_operation_range_ref(ref, 0, 1, ())
    assert [item.name for item in no_python.script_inputs] == ["data"]


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("result = data + 1", ()),
        ("def identity(reference):\n    return reference\nresult = identity(data)", ()),
        (
            "def normalize(value=reference):\n"
            "    return data / value\nresult = normalize()",
            ("reference",),
        ),
        (
            "def normalize():\n    return data / reference\nresult = normalize()",
            ("reference",),
        ),
        ("result = data / globals()['reference']", ("reference", "unused")),
    ],
)
def test_python_history_attaches_inputs_at_the_step_that_reads_them(code, expected):
    spec = script(
        ScriptCodeOperation(label="Compute", code=code),
        start_label="Use data",
        active_name="result",
        primary_input="data",
        script_inputs=tuple(
            ScriptInput(name=name) for name in ("data", "reference", "unused")
        ),
    )
    operation_row = next(row for row in spec.display_rows() if row.edit_ref is not None)
    assert (
        tuple(
            spec.script_inputs[row.replay_ref.script_input_index].name
            for row in operation_row.children
        )
        == expected
    )
    prefix = spec._prefix_through_ref(operation_row.replay_ref)
    assert prefix.script_inputs == spec.script_inputs


def test_history_dependency_refs_skip_resolved_input_subtrees() -> None:
    nested = script(
        start_label="Nested input",
        active_name="raw",
        primary_input="raw",
        script_inputs=(
            ScriptInput(name="raw", node_uid="closed-source", revision_id="saved"),
        ),
    )
    spec = script(
        ScriptCodeOperation(label="Combine", code="result = data + extra"),
        start_label="Combine inputs",
        active_name="result",
        script_inputs=(
            ScriptInput(name="data", node_uid="changed-source", revision_id="saved"),
            ScriptInput(name="extra", provenance_spec=nested),
            ScriptInput(name="live", node_uid="live-source"),
        ),
    )
    assert [
        ref.source.entry_id for ref in script_input_declarations(spec.replay_inputs)
    ] == [
        "changed-source",
        "closed-source",
        "live-source",
    ]
    assert [
        ref.source.entry_id
        for ref in script_input_declarations(
            spec.replay_inputs, resolved_input=lambda item: item.revision_id == "saved"
        )
    ] == ["live-source"]


def test_python_history_keeps_an_input_named_like_the_module_scope() -> None:
    spec = script(
        ScriptCodeOperation(label="Add input", code="result = data + top"),
        start_label="Use inputs",
        active_name="result",
        primary_input="data",
        script_inputs=(ScriptInput(name="data"), ScriptInput(name="top")),
    )
    row = spec.display_rows()[1]
    assert row.children[0].replay_ref == _ProvenanceStepRef(
        "script_input", script_input_index=1
    )
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    xr.testing.assert_identical(
        replay_script_provenance(
            spec, {"data": data, "top": data + 1}, authorize=_authorize_execution
        ),
        data * 2 + 1,
    )


def test_recipe_display_source_rows_and_nested_revision_paths() -> None:
    inner = recipe(
        ReplayStep(operation=QSelAggregationOperation(dims=("x",))),
        start_label="Average data",
        active_name="average",
        script_inputs=(ScriptInput(name="raw", revision_id="raw-r"),),
        primary_input="raw",
    )
    outer = recipe(
        ReplayStep(operation=QSelAggregationOperation(dims=("y",))),
        start_label="Average again",
        active_name="derived",
        script_inputs=(
            ScriptInput(name="average", provenance_spec=inner, revision_id="average-r"),
        ),
        primary_input="average",
    )
    rows = outer.display_rows(source_label_resolver=lambda _: "Missing")

    assert len(rows) == 3
    assert rows[0].entry.label == "Missing"
    assert rows[0].replay_ref == _ProvenanceStepRef(
        "script_input", script_input_index=0
    )
    assert rows[0].script_input_path == (0,)
    assert rows[0].revision_id == "raw-r"
    assert rows[1].script_input_path == (0,)
    assert rows[1].revision_id == "average-r"
    assert rows[2].script_input_path == ()
    assert all(row.on_primary_chain for row in rows)
    source_rows = inner.display_rows(source_label_resolver=lambda _: "ImageTool 7")
    assert source_rows[0].entry.label == "Use raw from ImageTool 7"
    assert source_rows[0].on_primary_chain


def test_display_primary_checkpoint_skips_generic_input_branches() -> None:
    nested = script(
        start_label="Start",
        seed_code="derived = raw",
        active_name="derived",
        script_inputs=(ScriptInput(name="raw"),),
    )
    spec = recipe(
        ReplayStep(operation=QSelAggregationOperation(dims=("x",))),
        start_label="Average",
        active_name="average",
        script_inputs=(
            ScriptInput(name="derived", provenance_spec=nested, revision_id="r"),
        ),
        primary_input="derived",
    )

    rows = spec.display_rows()

    assert rows[0].on_primary_chain
    assert rows[0].revision_id == "r"
    assert not rows[1].on_primary_chain
    assert rows[1].revision_id is None
    assert rows[2].on_primary_chain


def test_recipe_primary_display_keeps_replay_and_copied_code(tmp_path) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(2, 3, 2),
        dims=("y", "x", "z"),
        coords={"y": [0, 1], "x": [0.0, 1.0, 2.0]},
        name="scan",
    )
    shift = xr.DataArray([0.0, 1.0], dims="y", coords={"y": [0, 1]})
    data_path = tmp_path / "data.nc"
    shift_path = tmp_path / "shift.nc"
    data.to_netcdf(data_path)
    shift.to_netcdf(shift_path)
    primary = file_load(
        start_label="Load data",
        seed_code=f"import xarray\nderived = xarray.load_dataarray({str(data_path)!r})",
        file_load_source=_file_replay_source(data_path),
    ).append_operations(QSelAggregationOperation(dims=("z",)))
    auxiliary = file_load(
        start_label="Load shift",
        seed_code=(
            f"import xarray\nderived = xarray.load_dataarray({str(shift_path)!r})"
        ),
        file_load_source=_file_replay_source(shift_path),
    )
    operation = ShiftFromInputOperation(along="x")
    spec = recipe(
        ReplayStep(operation=operation, input_bindings={"shift": "shift"}),
        start_label="Shift data",
        active_name="shifted",
        script_inputs=(
            ScriptInput(name="scan", provenance_spec=primary, revision_id="scan-r"),
            ScriptInput(name="shift", provenance_spec=auxiliary, revision_id="shift-r"),
        ),
        primary_input="scan",
    )
    rows = spec.display_rows(source_label_resolver=lambda _: "Saved")
    code = spec.display_code()
    expected = operation.apply_with_inputs(
        primary.operations[0].apply(data), {"shift": shift}
    )

    assert rows[0].edit_ref == _ProvenanceStepRef("file_load")
    assert rows[1].revision_id == "scan-r"
    assert not rows[2].children[0].children[0].on_primary_chain
    xr.testing.assert_identical(replay_script_provenance(spec, {}), expected)
    assert code is not None
    namespace = _exec_generated_code(code, {})
    xr.testing.assert_identical(namespace["shifted"], expected)


@pytest.mark.parametrize("with_fallback", [False, True])
def test_selected_primary_display_does_not_claim_raw_revision(tmp_path, with_fallback):
    raw = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    source_spec = selection(IselOperation(kwargs={"x": slice(0, 2)}))
    fallback = None
    if with_fallback:
        path = tmp_path / "source.nc"
        raw.to_netcdf(path)
        fallback = file_load(
            start_label="Load data",
            seed_code=f"import xarray\nderived = xarray.load_dataarray({str(path)!r})",
            file_load_source=_file_replay_source(path),
        )
    primary_input = ScriptInput(
        name="data",
        node_uid="owner",
        revision_id="raw-revision",
        source_spec=source_spec,
        provenance_spec=fallback,
    )
    spec = recipe(
        ReplayStep(operation=QSelAggregationOperation(dims=("y",))),
        start_label="Average selection",
        active_name="average",
        script_inputs=(primary_input,),
        primary_input="data",
    )
    rows = spec.display_rows()

    assert all(row.revision_id != "raw-revision" for row in rows)
    assert all(row.on_primary_chain for row in rows)
    result = _replay(
        spec,
        live_input_resolver=(
            None if with_fallback else lambda item: ResolvedReplayInput(raw, item)
        ),
    )
    expected = raw.isel(x=slice(0, 2)).mean("y")
    xr.testing.assert_identical(result, expected)
    assert expected.sizes["x"] != raw.sizes["x"]
    if with_fallback:
        code = spec.display_code()
        assert code is not None
        namespace = _exec_generated_code(code, {})
        xr.testing.assert_identical(namespace["average"], expected)
    for identity_spec in (None, full_data()):
        identity_input = primary_input.model_copy(
            update={
                "source_spec": (
                    None
                    if identity_spec is None
                    else identity_spec.model_dump(mode="json")
                ),
                "provenance_spec": None,
            }
        )
        identity_recipe = spec.model_copy(update={"script_inputs": (identity_input,)})
        assert identity_recipe.display_rows()[0].revision_id == "raw-revision"
    public_input = primary_input.model_copy(
        update={
            "source_spec": public_data().model_dump(mode="json"),
            "provenance_spec": None,
        }
    )
    public_recipe = spec.model_copy(update={"script_inputs": (public_input,)})
    assert public_recipe.display_rows()[0].revision_id is None


def test_display_graph_distinguishes_input_revisions() -> None:
    spec = script(
        ScriptCodeOperation(label="Sum", code="derived = a + b + c"),
        start_label="Start",
        active_name="derived",
        script_inputs=(
            ScriptInput(name="a", node_uid="owner", revision_id="first"),
            ScriptInput(name="b", node_uid="owner", revision_id="first"),
            ScriptInput(name="c", node_uid="owner", revision_id="second"),
        ),
    )

    graph = compile_replay_graph(spec, display=True)

    assert len([node for node in graph.nodes if node.kind == "external_input"]) == 2
    code = spec.display_code()
    assert code is not None
    source = xr.DataArray([1.0, 2.0], dims=("x",))
    other = xr.DataArray([3.0, 4.0], dims=("x",))
    namespace = _exec_generated_code(code, {"a": source, "c": other})
    xr.testing.assert_identical(namespace["derived"], source + source + other)


def test_replay_cache_uses_resolved_input_revision() -> None:
    legacy_snapshot = "legacy-token"
    spec = recipe(
        ReplayStep(operation=QSelAggregationOperation(dims=("x",))),
        start_label="Average input",
        active_name="average",
        script_inputs=(
            ScriptInput(
                name="data", node_uid="owner", node_snapshot_token=legacy_snapshot
            ),
        ),
        primary_input="data",
    )
    replay_cache = {}
    for revision, offset in (("first", 0.0), ("second", 10.0)):
        data = xr.DataArray([[1.0, 2.0], [3.0, 4.0]], dims=("x", "y")) + offset
        resolved_input = spec.script_inputs[0].model_copy(
            update={"revision_id": revision}
        )
        result = _replay(
            spec,
            live_input_resolver=lambda _, data=data, resolved_input=resolved_input: (
                ResolvedReplayInput(data, resolved_input)
            ),
            cache=replay_cache,
        )
        xr.testing.assert_identical(result, data.mean("x"))


def test_script_input_dependency_refs_recurse_and_rebase() -> None:
    left_snapshot_id = "left-snapshot"
    right_snapshot_id = "right-snapshot"
    extra_snapshot_id = "extra-snapshot"
    nested = script(
        ScriptCodeOperation(
            label="Subtract console inputs",
            code="diff = data_0 - data_1",
        ),
        start_label="Run ImageTool manager console code",
        active_name="diff",
        script_inputs=(
            ScriptInput(
                name="data_0",
                label="ImageTool 0",
                node_uid="old-left",
                node_snapshot_token=left_snapshot_id,
                data_role="source",
            ),
            ScriptInput(
                name="data_1",
                label="ImageTool 1",
                node_uid="old-right",
                node_snapshot_token=right_snapshot_id,
            ),
        ),
    )
    spec = script(
        ScriptCodeOperation(
            label="Add nested input",
            code="derived = diff + data_2",
        ),
        start_label="Run ImageTool manager console code",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="diff",
                label="console variable 'diff'",
                node_uid="",
                provenance_spec=nested,
            ),
            ScriptInput(
                name="data_2",
                label="ImageTool 2",
                node_uid="old-extra",
                node_snapshot_token=extra_snapshot_id,
            ),
        ),
    )

    def declarations(program):
        return [
            (ref.name, ref.source.entry_id, ref.snapshot_token, ref.source.role)
            for ref in script_input_declarations(program.replay_inputs)
        ]

    assert declarations(spec) == [
        ("data_0", "old-left", left_snapshot_id, "source"),
        ("data_1", "old-right", right_snapshot_id, "displayed"),
        ("data_2", "old-extra", extra_snapshot_id, "displayed"),
    ]

    rebased = rebase_script_input_node_uids(
        spec,
        {
            "old-left": "new-left",
            "old-right": "new-right",
            "old-extra": "new-extra",
        },
    )

    assert [source.name for source in rebased.script_inputs] == ["diff", "data_2"]
    assert rebased.script_inputs[1].node_uid == "new-extra"
    assert typing.cast("str", rebased.operations[-1].derivation_entry().code) == (
        "derived = diff + data_2"
    )
    assert rebased.script_inputs[1].label == "ImageTool 2"
    assert [
        item.label
        for item in rebased.script_inputs[0].parsed_provenance_spec().script_inputs
    ] == ["ImageTool 0", "ImageTool 1"]
    assert declarations(rebased) == [
        ("data_0", "new-left", left_snapshot_id, "source"),
        ("data_1", "new-right", right_snapshot_id, "displayed"),
        ("data_2", "new-extra", extra_snapshot_id, "displayed"),
    ]
    assert rebase_script_input_node_uids(spec, {}) is spec
    with pytest.raises(TypeError, match="Expected provenance spec"):
        rebase_script_input_node_uids(None, {})


def test_low_level_provenance_replay_helper_branches() -> None:

    assert not _is_whole_array_rename_entry(DerivationEntry("rename", "derived ="))
    assert not _is_whole_array_rename_entry(
        DerivationEntry("rename", "derived = derived.rename('a', 'b')")
    )
    assert not _is_whole_array_rename_entry(
        DerivationEntry("rename", "derived = derived.rename(mapping={'x': 'y'})")
    )
    assert _is_whole_array_rename_entry(
        DerivationEntry(
            "rename",
            "derived = derived.rename(new_name_or_name_dict=None)",
        )
    )

    assert _provenance_value_code({"left": (1,)}) == "{'left': (1,)}"
    with pytest.raises(TypeError, match="Cannot generate replay code"):
        _provenance_value_code(object())
    with pytest.raises(TypeError, match="hashable fields"):
        _normalize_provenance_hashable(object())
    assert _encode_provenance_hashable(("x", 1)) == {_TUPLE_MARKER: ["x", 1]}
    with pytest.raises(ValueError, match="Expected 2 items"):
        _ensure_float_tuple([1], expected_len=2)
    for value in (1, "abc"):
        with pytest.raises(TypeError, match="array-like sequence"):
            _coerce_float_sequence(value)
    assert _validate_active_name(None) is None
    for value, error in ((1, TypeError), ("class", ValueError)):
        with pytest.raises(error):
            _validate_active_name(value)

    code = """
@decorator
def helper(value=data_0, *, scale=data_1) -> data_2:
    return value

async def async_helper(value=data_3):
    return value

lambda_value = lambda value=data_4: value

@class_decorator
class Child(Base, metaclass=data_5):
    pass
"""
    statements = ast.parse(code).body
    assert _statement_load_count(statements[0], "data_0") == 1
    assert _statement_load_count(statements[0], "data_1") == 1
    assert _statement_load_count(statements[0], "data_2") == 1
    assert (
        _statement_store_count(statements[0], "helper", count_definition_names=True)
        == 1
    )
    assert _statement_load_count(statements[1], "data_3") == 1
    assert _statement_load_count(statements[2], "data_4") == 1
    assert _statement_load_count(statements[3], "class_decorator") == 1
    assert _statement_load_count(statements[3], "data_5") == 1
    assert (
        _statement_store_count(statements[3], "Child", count_definition_names=True) == 1
    )
    assert "source_data" in _replace_code_identifiers(
        code,
        {"data_0": "source_data"},
    )
    assert _simplify_display_code("derived =") == "derived ="
    assert _simplify_display_code("") == ""
    assert _simplify_display_code("for item in data:\n    pass") == (
        "for item in data:\n    pass"
    )
    assert _simplify_display_code("left = right = data\nresult = left") == (
        "left = right = data\nresult = left"
    )
    assert _simplify_display_code("tmp = data\nresult = tmp") == "result = data"
    assert (
        _simplify_display_code(
            "tmp = data\nother = 1\nresult = tmp",
            inline_targets={"missing"},
        )
        == "tmp = data\nother = 1\nresult = tmp"
    )

    wrapped = staticmethod(lambda: None)
    assert any(path.endswith(".<lambda>") for path in _callable_paths(wrapped))
    assert _callable_paths(types.SimpleNamespace(__module__=1, __name__=2)) == set()

    with pytest.raises(ValidationError):
        ScriptInput(name=None, label="Input")
    with pytest.raises(ValidationError):
        ScriptInput(name="data_0", label="Input", node_snapshot_token="")
    with pytest.raises(TypeError, match="script input provenance"):
        ScriptInput(name="data_0", label="Input", provenance_spec=object())
    with pytest.raises(TypeError, match="Serialized replay stages"):
        ToolProvenanceSpec(kind="full_data", replay_stages="bad")
    with pytest.raises(TypeError, match="Serialized script inputs"):
        ToolProvenanceSpec(
            kind="script",
            start_label="Run",
            active_name="derived",
            script_inputs="bad",
        )

    assert script(start_label="Run", active_name="derived").display_code() is None
    assert (
        full_data(
            ScriptCodeOperation(label="Opaque", code=None, copyable=False)
        ).display_code()
        is None
    )
    with pytest.raises(ValueError, match="not valid Python"):
        _validate_script_replay_code("derived =")
    _validate_script_replay_code(
        "try:\n    import numpy as np\nexcept ImportError:\n    pass\nderived = data"
    )
    with pytest.raises(TypeError, match="unsupported Import"):
        _validate_script_replay_code(
            "try:\n    import seaborn\nexcept ImportError:\n    pass\nderived = data"
        )
    with pytest.raises(TypeError, match="unsupported Try"):
        _validate_script_replay_code(
            "try:\n"
            "    import seaborn\n"
            "except ImportError as exc:\n"
            "    pass\n"
            "derived = data"
        )
    with pytest.raises(TypeError, match="unsupported Try"):
        _validate_script_replay_code(
            "try:\n"
            "    import seaborn\n"
            "except (ImportError, ModuleNotFoundError):\n"
            "    pass\n"
            "derived = data"
        )
    for code_snippet, message in (
        ("derived = __name__", "dunder names"),
        ("derived = data.__class__", "dunder attributes"),
        ("derived = open('path')", "cannot call"),
    ):
        with pytest.raises(ValueError, match=message):
            _validate_script_replay_code(code_snippet)


def test_script_input_label_is_preserved_and_defaults_to_name() -> None:

    script_input = ScriptInput(
        name="data_0",
        label="  ImageTool 0:\n\n  processed data  ",
    )

    assert script_input.name == "data_0"
    assert script_input.label == "ImageTool 0: processed data"
    assert script_input.model_dump()["label"] == "ImageTool 0: processed data"
    assert ScriptInput(name="data_0").label == "data_0"
    assert ScriptInput(name="data_0", label=None).label == "data_0"
    assert ScriptInput(name="data_0").data_role == "displayed"
    source_input = ScriptInput(name="data_0", data_role="source")
    assert source_input.model_dump(mode="json")["data_role"] == "source"
    assert ScriptInput(name="data_0").revision_id is None
    revision_input = ScriptInput(name="data_0", revision_id="source-revision")
    assert (
        ScriptInput.model_validate_json(revision_input.model_dump_json())
        == revision_input
    )
    with pytest.raises(ValidationError, match="nonempty string"):
        ScriptInput(name="data_0", revision_id=" ")
    with pytest.raises(ValidationError, match="nonempty string"):
        ScriptInput(name="data_0", revision_id=0)

    with pytest.raises(ValidationError):
        ScriptInput(name="data_0", data_role="invalid")

    with pytest.raises(TypeError, match="script input label"):
        ScriptInput(name="data_0", label=1)
    with pytest.raises(ValidationError):
        ScriptInput(name="data_0", label="\n  \t")


def test_script_input_parses_current_ordinary_mapping() -> None:
    nested_input = ScriptInput(
        name="nested",
        provenance_spec=script(
            ScriptCodeOperation(label="Copy", code="derived = data"),
            start_label="Nested",
            active_name="derived",
        ),
    )
    assert nested_input.provenance_spec is not None
    nested_steps = nested_input.provenance_spec["steps"]
    assert type(nested_input.provenance_spec) is dict
    assert type(nested_steps) is list
    assert type(nested_steps[0]) is dict
    assert type(nested_steps[0]["operation"]) is dict

    script_input = ScriptInput(
        name="data_0",
        provenance_spec=full_data(),
    )

    parsed = script_input.parsed_provenance_spec()

    assert parsed is not None
    assert parsed.kind == "full_data"

    updated_input = script_input.model_copy(
        update={"provenance_spec": public_data().model_dump(mode="json")}
    )
    updated = updated_input.parsed_provenance_spec()

    assert updated is not None
    assert updated is not parsed
    assert updated.kind == "public_data"

    assert script_input.provenance_spec is not None
    script_input.provenance_spec["kind"] = "selection"
    reparsed = script_input.parsed_provenance_spec()
    assert reparsed is not None
    assert reparsed.kind == "selection"

    deep_copy = script_input.model_copy(deep=True)
    assert deep_copy.provenance_spec is not script_input.provenance_spec
    assert deep_copy.parsed_provenance_spec() == reparsed


def test_script_input_provenance_mapping_is_pickleable() -> None:
    script_input = ScriptInput(
        name="data_0",
        provenance_spec=script(
            ScriptCodeOperation(label="Copy", code="derived = data"),
            start_label="Input",
            active_name="derived",
        ),
    )
    parsed = script_input.parsed_provenance_spec()

    restored = pickle.loads(pickle.dumps(script_input))

    assert restored == script_input
    assert restored.parsed_provenance_spec() == parsed
    assert restored.provenance_spec is not None
    assert type(restored.provenance_spec) is dict
    assert type(restored.provenance_spec["steps"]) is list


def test_operation_nested_provenance_keeps_public_types_and_deep_copy() -> None:
    operation = KspaceConvertOperation(
        bounds={"kx": (-1.0, 1.0)},
        resolution={"kx": 0.1},
    )
    spec = full_data(operation)
    original_rows = spec.display_rows()
    original_payload = spec.model_dump(mode="json")

    assert operation.bounds is not None
    assert type(operation.bounds) is dict
    assert type(operation.resolution) is dict

    updated = operation.model_copy(
        update={
            "bounds": {"kx": (-2.0, 2.0)},
            "resolution": {"kx": 0.2},
        }
    )

    assert updated.bounds == {"kx": (-2.0, 2.0)}
    assert updated.resolution == {"kx": 0.2}
    assert spec.display_rows() == original_rows
    assert spec.model_dump(mode="json") == original_payload
    typing.cast("dict[str, float]", updated.resolution)["kx"] = 0.3
    assert operation.resolution == {"kx": 0.1}

    restored = pickle.loads(pickle.dumps(operation))
    assert restored == operation
    assert copy.copy(operation.bounds) is not operation.bounds
    assert copy.deepcopy(operation.bounds) is not operation.bounds

    list_operation = AssignCoordsOperation(
        coord_name="x",
        values=np.arange(3.0),
    )
    assert type(list_operation.values) is list
    copied_list_operation = list_operation.model_copy(deep=True)
    copied_list_operation.values.append(3.0)
    assert list_operation.values == [0.0, 1.0, 2.0]
    assert pickle.loads(pickle.dumps(list_operation)) == list_operation

    array_operation = AssignAttrsOperation(
        attrs={"weights": np.arange(3.0)},
    )
    copied_array_operation = array_operation.model_copy(deep=True)
    copied_weights = copied_array_operation.attrs["weights"]
    original_weights = array_operation.attrs["weights"]
    assert isinstance(copied_weights, np.ndarray)
    assert isinstance(original_weights, np.ndarray)
    assert copied_weights is not original_weights
    copied_weights[0] = -1.0
    np.testing.assert_array_equal(original_weights, np.arange(3.0))


def test_replay_script_provenance_uses_resolved_inputs_without_mutating() -> None:
    left = xr.DataArray([1.0, 2.0], dims=("x",), coords={"x": [0, 1]})
    right = xr.DataArray([0.5, 1.5], dims=("x",), coords={"x": [0, 1]})
    spec = script(
        ScriptCodeOperation(
            label="Mutate local input",
            code="data_0[0] = 10.0\nderived = data_0 - data_1",
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(
            ScriptInput(name="data_0", label="ImageTool 0"),
            ScriptInput(name="data_1", label="ImageTool 1"),
        ),
    )

    assert script_provenance_replayable(spec)
    result = replay_script_provenance(
        spec,
        {"data_0": left, "data_1": right},
        authorize=_authorize_execution,
    )

    xr.testing.assert_identical(
        result,
        xr.DataArray([9.5, 0.5], dims=("x",), coords={"x": [0, 1]}),
    )
    xr.testing.assert_identical(
        left,
        xr.DataArray([1.0, 2.0], dims=("x",), coords={"x": [0, 1]}),
    )


def test_provenance_code_trust_entries_capture_unrestricted_graph() -> None:
    unsafe = script(
        ScriptCodeOperation(
            label="Import",
            code="import os\nderived = data_0 + int(os.path.exists('/'))",
        ),
        start_label="Run script",
        seed_code="derived = data_0",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    entries = provenance_code_trust_entries(
        unsafe, location_prefix="nodes/0/provenance"
    )

    assert [entry.feature for entry in entries] == ["erlab.provenance.script-code"]
    assert entries[0].location.endswith("/0")
    assert "import os" in entries[0].code

    safe = _single_input_script("derived = data_0 + 1")
    assert provenance_requires_code_trust(safe)
    assert provenance_code_trust_entries(safe, location_prefix="safe")


def test_provenance_code_trust_can_exclude_inherited_operations() -> None:
    spec = None
    for _ in range(3):
        spec = script(
            ScriptCodeOperation(label="Offset", code="derived = data + 1"),
            start_label="Calculate",
            active_name="derived",
            primary_input="data",
            script_inputs=(
                ScriptInput(
                    name="data",
                    label="Input",
                    provenance_spec=(
                        None if spec is None else spec.model_dump(mode="json")
                    ),
                ),
            ),
        )
    entries = provenance_code_trust_entries(spec, location_prefix="0/provenance")
    own_entries = provenance_code_trust_entries(
        spec,
        location_prefix="0/provenance",
        include_inputs=False,
    )

    assert len(entries) == 3
    assert len({entry.execution_identity() for entry in entries}) == 1
    assert len({entry.location for entry in entries}) == 3
    assert own_entries == (entries[-1],)


def test_provenance_code_trust_omits_compiler_proven_input_relay() -> None:
    relay = script(
        start_label="Use live input",
        seed_code="derived = data_0",
        active_name="derived",
        script_inputs=(
            ScriptInput(name="data_0", label="Open ImageTool", node_uid="u"),
        ),
    )

    assert provenance_code_trust_entries(relay, location_prefix="provenance") == ()

    data = xr.DataArray([1.0, 2.0], dims="x")
    authorizations: list[tuple[typing.Any, ...]] = []

    def authorize(entries: tuple[typing.Any, ...]) -> object:
        authorizations.append(entries)
        return _authorize_execution(entries)

    xr.testing.assert_identical(
        replay_script_provenance(relay, {"data_0": data}, authorize=authorize),
        data,
    )
    assert authorizations == []


def test_provenance_code_trust_entries_capture_live_unrestricted_code() -> None:
    unsafe = full_data(
        ScriptCodeOperation(
            label="Import",
            code="import os\nderived = data + int(os.path.exists('/'))",
        )
    )

    entries = provenance_code_trust_entries(unsafe, location_prefix="nodes/0")

    assert len(entries) == 1
    assert entries == provenance_code_trust_entries(
        unsafe, location_prefix="nodes/0", include_inputs=False
    )
    assert entries[0].feature == "erlab.provenance.script-code"
    assert entries[0].location == "nodes/0/operations/0"
    assert entries[0].context == {
        "active_name": "derived",
        "binding_names": ["data", "derived", "parent_data"],
    }
    assert provenance_code_trust_entries(
        full_data(ScriptCodeOperation(label="Add", code="derived = data + 1")),
        location_prefix="safe",
    )


def test_implicit_framework_imports_do_not_bypass_code_trust() -> None:
    saved = script(
        ScriptCodeOperation(
            label="Add",
            code="derived = data_0 + 1",
            uses_implicit_framework_imports=True,
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    ).model_dump(mode="json")
    restored = parse_tool_provenance_spec(saved)
    assert restored is not None

    entries = provenance_code_trust_entries(
        restored,
        location_prefix="workspace/provenance",
    )

    assert [entry.code for entry in entries] == ["derived = data_0 + 1"]
    data = xr.DataArray([1.0, 2.0], dims="x")
    with pytest.raises(TypeError, match="not trusted"):
        replay_script_provenance(restored, {"data_0": data})
    xr.testing.assert_identical(
        replay_script_provenance(
            restored,
            {"data_0": data},
            authorize=_authorize_execution,
        ),
        data + 1,
    )


@pytest.mark.parametrize("raw_script", [False, True])
@pytest.mark.parametrize("implicit_imports", [False, True])
def test_signed_script_replay_uses_the_exact_graph_inventory(
    raw_script: bool,
    implicit_imports: bool,
) -> None:
    live = full_data(
        ScriptCodeOperation(
            label="Add",
            code="derived = data + 1",
            uses_implicit_framework_imports=implicit_imports,
        )
    )
    replay_spec = script(
        *live.operations,
        start_label="Replay live provenance",
        seed_code="derived = data",
        active_name="derived",
    )
    saved_spec = replay_spec if raw_script else live
    saved_entries = provenance_code_trust_entries(
        saved_spec, location_prefix="workspace/provenance"
    )
    signed = _document_trust_after_save(
        new_document_trust(),
        create_manifest("erlab.workspace", 1, saved_entries),
        saved_trusted_lineage=True,
        signature_stored=True,
    )
    data = xr.DataArray([1.0, 2.0], dims="x")
    runtime_entries: tuple[typing.Any, ...] = ()

    def authorize(entries: tuple[typing.Any, ...]) -> object | None:
        nonlocal runtime_entries, signed
        runtime_entries = entries
        signed, capability = issue_execution_capability(signed, entries)
        return capability

    result = replay_script_provenance(
        replay_spec,
        (
            {"data": data}
            if raw_script
            else {"data": data, "derived": data, "parent_data": data}
        ),
        authorize=authorize,
    )

    xr.testing.assert_identical(result, data + 1)
    assert {entry.execution_identity() for entry in runtime_entries} == {
        entry.execution_identity() for entry in saved_entries
    }


def test_provenance_code_trust_entries_capture_replay_context() -> None:
    unsafe = script(
        ScriptCodeOperation(
            label="Import",
            code="import os\nderived = data_0 + int(os.path.exists('/'))",
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    changed_step = unsafe.steps[0].model_copy(
        update={"context_names": ("selected_data",)}
    )
    changed = unsafe.model_copy(update={"steps": (changed_step,)})

    assert provenance_code_trust_entries(
        unsafe, location_prefix="nodes/0"
    ) != provenance_code_trust_entries(changed, location_prefix="nodes/0")


def test_provenance_code_trust_ignores_file_loader_arguments() -> None:
    provenance = file_load(
        start_label="Load data",
        seed_code="data = custom_loader('scan.h5')",
        file_load_source=FileLoadSource(
            path="scan.h5",
            loader_label="Custom loader",
            loader_text="custom_loader",
            kwargs_text="chunks=('x', 2)",
            replay_call=FileReplayCall(
                kind="callable",
                target="custom_loader.load",
                kwargs={"chunks": ("x", 2)},
                selection=FileDataSelection(kind="dataarray"),
            ),
        ),
    )

    entries = provenance_code_trust_entries(
        provenance,
        location_prefix="nodes/0/provenance",
    )

    assert entries == ()


def test_provenance_code_trust_omits_declarative_operation_state() -> None:
    def entries(values: list[float], *, shift_coords: bool = True):
        return provenance_code_trust_entries(
            full_data(
                ScriptCodeOperation(label="Run", code="derived = data + 1"),
                CorrectWithEdgeOperation(
                    edge_fit=xr.Dataset({"edge": ("x", values)}),
                    shift_coords=shift_coords,
                ),
            ),
            location_prefix="nodes/0/provenance",
        )

    baseline = entries([1.0, 2.0])

    assert baseline == entries([10.0, 20.0])
    assert baseline == entries([1.0, 2.0], shift_coords=False)


def test_opaque_fit_result_provenance_requires_trust() -> None:
    operation = CorrectWithEdgeOperation(
        edge_fit={_FIT_DATASET_MARKER: "serialized-result"}
    )
    provenance = full_data(operation)

    entries = provenance_code_trust_entries(
        provenance,
        location_prefix="nodes/0/provenance",
    )

    assert provenance_requires_code_trust(provenance)
    assert not can_reload_without_trust(provenance)
    assert len(entries) == 1
    assert entries[0].feature == "erlab.provenance.lmfit-result"
    assert entries[0].location == "nodes/0/provenance/operations/0/edge-fit"
    assert len(entries[0].context["payload_sha256"]) == 64

    changed = full_data(
        operation.model_copy(
            update={"edge_fit": {_FIT_DATASET_MARKER: "changed-result"}}
        )
    )
    assert entries != provenance_code_trust_entries(
        changed,
        location_prefix="nodes/0/provenance",
    )


def test_opaque_fit_result_decode_requires_explicit_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoded = xr.Dataset({"edge": xr.DataArray([1.0], dims=("x",))})
    payload = {_FIT_DATASET_MARKER: "serialized-result"}
    calls: list[str] = []

    def decode_fit_dataset(value: typing.Any) -> xr.Dataset:
        calls.append(str(value))
        return decoded

    monkeypatch.setattr(provenance_model, "_decode_fit_dataset", decode_fit_dataset)

    with pytest.raises(ValueError, match="requires code authorization"):
        decode_provenance_value(payload)
    assert calls == []

    operation = CorrectWithEdgeOperation(edge_fit=payload)
    assert calls == []
    assert operation.derivation_entry().code is None
    with pytest.raises(NotImplementedError):
        operation.expression_code("scan")
    with pytest.raises(PermissionError, match="not authorized"):
        operation.evaluate({"data": _base_data()})
    with pytest.raises(PermissionError, match="not authorized"):
        operation.apply_with_inputs(_base_data(), {})
    assert calls == []
    with pytest.raises(PermissionError, match="not authorized"):
        _ = operation._decode_edge_fit()
    entries = provenance_operation_code_trust_entries(
        operation,
        location_prefix="operation",
    )
    xr.testing.assert_identical(
        operation._decode_edge_fit(_authorize_execution(entries)),
        decoded,
    )
    assert calls == ["serialized-result"]
    changed = operation.model_copy(update={"edge_fit": {_FIT_DATASET_MARKER: "other"}})
    with pytest.raises(PermissionError, match="not authorized"):
        changed.invocation(authorization=_authorize_execution(entries))
    assert calls == ["serialized-result"]


def test_fit_provenance_normalization_preserves_unauthorized_and_live_values(
    monkeypatch,
) -> None:
    import base64
    import io

    import xarray_lmfit

    from erlab.analysis.fit.models import PolynomialModel

    x = np.linspace(-1.0, 1.0, 9)
    data = xr.DataArray(0.03 * x + 0.06, dims="alpha", coords={"alpha": x})
    models = (PolynomialModel(1), PolynomialModel(1))
    models[1].set_param_hint("c0", expr="2 * c1")
    operations = []
    results = []
    blobs = []
    for model in models:
        result = data.xlm.modelfit("alpha", model=model)
        buffer = io.BytesIO()
        xarray_lmfit.save_fit(result, buffer, engine="h5netcdf", invalid_netcdf=True)
        blob = buffer.getvalue()
        operations.append(
            CorrectWithEdgeOperation(
                edge_fit={_FIT_DATASET_MARKER: base64.b64encode(blob).decode("ascii")}
            )
        )
        results.append(result)
        blobs.append(blob)
    payloads = [
        full_data(operation).model_dump(mode="json") for operation in operations
    ]
    payloads.append(copy.deepcopy(payloads[0]))
    original = copy.deepcopy(payloads)
    entries = provenance_operation_code_trust_entries(
        operations[0], location_prefix="operation"
    )
    capability = _authorize_execution(entries)
    calls = []
    normalize_blob = fit_serialization.normalize_dataset

    def tracked_normalize(blob):
        raw = np.asarray(blob, dtype=np.uint8).tobytes()
        assert raw == blobs[0], "Unapproved result content must stay opaque"
        calls.append(raw)
        return normalize_blob(blob)

    def unexpected_load(*_args, **_kwargs):
        pytest.fail("Normalization must not decode or evaluate saved fit results")

    with monkeypatch.context() as patch:
        patch.setattr(fit_serialization, "normalize_dataset", tracked_normalize)
        patch.setattr(fit_serialization, "loads_result", unexpected_load)
        normalize = provenance_code_payload_normalizer(authorization=capability)
        normalized = normalize(payloads)
        assert normalize(payloads[0]) == normalized[0]
        assert (
            provenance_code_payload_normalizer(authorization=None)(normalized)
            == normalized
        )
    assert len(calls) == 1
    assert payloads == original
    assert normalized[0] != original[0]
    assert normalized[0] == normalized[2]
    assert normalized[1] == original[1]
    restored = parse_tool_provenance_spec(normalized[0])
    assert provenance_code_trust_entries(restored, location_prefix="fit") == ()
    xr.testing.assert_identical(
        restored.operations[0]._decode_edge_fit().drop_vars("modelfit_results"),
        results[0].drop_vars("modelfit_results"),
    )


def test_live_correction_keeps_custom_edge_fit_in_its_interpreter(tmp_path) -> None:
    import os

    import lmfit

    evaluations = tmp_path / "evaluations"

    def edge(x, slope=0.03):
        import os

        with evaluations.open("a") as log:
            print(os.getpid(), file=log)
        return slope * x

    alpha = np.linspace(-1.0, 1.0, 9)
    positions = xr.DataArray(0.03 * alpha, coords={"alpha": alpha})
    fit = positions.xlm.modelfit("alpha", model=lmfit.Model(edge))
    scan = xr.DataArray(
        np.arange(189.0).reshape(9, 21),
        coords={"alpha": alpha, "eV": np.linspace(-0.1, 0.1, 21)},
    )
    spec = full_data(CorrectWithEdgeOperation(edge_fit=fit, shift_coords=False))
    entries = provenance_code_trust_entries(spec, location_prefix="source")
    evaluations.unlink()
    with pytest.raises(PermissionError):
        spec.apply(scan)
    assert not evaluations.exists()

    corrected = spec.apply(scan, authorization=_authorize_execution(entries))
    xr.testing.assert_allclose(
        corrected,
        erlab.analysis.transform.shift(scan, -positions, "eV", shift_coords=False),
    )
    processes = {int(pid) for pid in evaluations.read_text().splitlines()}
    assert len(processes) == 1
    assert os.getpid() not in processes


def test_approved_custom_fit_provenance_stays_opaque(monkeypatch) -> None:
    import base64
    import io

    import lmfit
    import xarray_lmfit

    x = np.linspace(-1.0, 1.0, 9)
    data = xr.DataArray(0.03 * x + 0.06, dims="alpha", coords={"alpha": x})
    model = lmfit.Model(lambda x, c0=0.06, c1=0.03: c0 + c1 * x)
    result = data.xlm.modelfit("alpha", model=model)
    buffer = io.BytesIO()
    xarray_lmfit.save_fit(result, buffer, engine="h5netcdf", invalid_netcdf=True)
    operation = CorrectWithEdgeOperation(
        edge_fit={
            _FIT_DATASET_MARKER: base64.b64encode(buffer.getvalue()).decode("ascii")
        }
    )
    payload = full_data(operation).model_dump(mode="json")
    entries = provenance_operation_code_trust_entries(
        operation, location_prefix="operation"
    )
    capability = _authorize_execution(entries)

    def unexpected_load(*_args, **_kwargs):
        pytest.fail("Custom fit code must remain opaque during normalization")

    monkeypatch.setattr(fit_serialization, "loads_result", unexpected_load)
    monkeypatch.setattr(lmfit.jsonutils, "decode4js", unexpected_load)
    normalize = provenance_code_payload_normalizer(authorization=capability)
    assert normalize(payload) == payload


def test_approved_unreadable_fit_provenance_stays_opaque() -> None:
    import base64

    operation = CorrectWithEdgeOperation(
        edge_fit={
            _FIT_DATASET_MARKER: base64.b64encode(b"unreadable fit dataset").decode(
                "ascii"
            )
        }
    )
    payload = full_data(operation).model_dump(mode="json")
    entries = provenance_operation_code_trust_entries(
        operation, location_prefix="operation"
    )
    capability = _authorize_execution(entries)
    normalize = provenance_code_payload_normalizer(authorization=capability)
    assert normalize(payload) == payload
    with pytest.raises((OSError, ValueError)):
        operation._decode_edge_fit(capability)


@pytest.mark.parametrize(
    ("code", "offset"),
    [
        ("import numpy as np\nderived = data_0 + np.float64(1.0)", 1.0),
        ("import erlab\nderived = data_0.copy()", 0.0),
        (
            "import lmfit\n"
            "derived = data_0 + lmfit.Parameter('value', value=1.0).value",
            1.0,
        ),
        (
            "try:\n    import xarray as xr\nexcept ImportError:\n    pass\n"
            "derived = data_0 + xr.DataArray(1.0)",
            1.0,
        ),
        (
            "def identity(value):\n    _ = era\n    return value\n"
            "derived = identity(data_0)",
            0.0,
        ),
    ],
    ids=("numpy", "erlab", "lmfit", "optional-xarray", "analysis-alias"),
)
def test_trusted_script_replay_supports_standard_imports(
    code: str, offset: float
) -> None:
    data = xr.DataArray([1.0], dims=("x",))
    spec = _single_input_script(code)

    assert script_provenance_replayable(spec)
    assert provenance_requires_code_trust(spec)
    with pytest.raises(TypeError, match="not trusted"):
        replay_script_provenance(spec, {"data_0": data})
    xr.testing.assert_identical(
        replay_script_provenance(
            spec,
            {"data_0": data},
            authorize=_authorize_execution,
        ),
        data + offset,
    )


@pytest.mark.parametrize(
    ("code", "offset"),
    [
        (
            "try:\n    import seaborn\nexcept ImportError:\n    pass\nderived = data_0",
            0.0,
        ),
        (
            "from numpy import __builtins__ as exposed\n"
            "derived = data_0 + exposed['eval']('40 + 2')",
            42.0,
        ),
        (
            "import numpy.testing._private.utils as exposed\n"
            "derived = data_0 + int(exposed.os.path.exists('/'))",
            1.0,
        ),
        (
            "import erlab._provenance._code as exposed\n"
            "derived = data_0 + exposed.np.float64(1.0)",
            1.0,
        ),
        ("import numpy as __builtins__\nderived = data_0", 0.0),
    ],
    ids=("external", "from-import", "dotted", "internal", "dunder-alias"),
)
def test_explicit_trust_admits_unrestricted_imports(code: str, offset: float) -> None:
    data = xr.DataArray([1.0], dims=("x",))
    spec = _single_input_script(code)

    assert not script_provenance_replayable(spec)
    assert provenance_requires_code_trust(spec)
    with pytest.raises(TypeError, match="not trusted"):
        replay_script_provenance(spec, {"data_0": data})
    xr.testing.assert_identical(
        replay_script_provenance(
            spec,
            {"data_0": data},
            authorize=_authorize_execution,
        ),
        data + offset,
    )


def test_trusted_script_cannot_replace_the_import_policy() -> None:
    data = xr.DataArray([1.0], dims=("x",))
    poison = _single_input_script(
        "framework = erlab._provenance._code\n"
        "framework._SCRIPT_REPLAY_PREBOUND_IMPORTS = {'numpy': framework}\n"
        "import numpy as imported_numpy\n"
        "derived = data_0 + imported_numpy.float64(1.0)"
    )
    safe = _single_input_script(
        "import numpy as np\nderived = data_0 + np.float64(1.0)"
    )

    assert "__import__" not in _SCRIPT_REPLAY_ALLOWED_BUILTINS
    assert not hasattr(_code, "_SCRIPT_REPLAY_PREBOUND_IMPORTS")
    try:
        for spec in (poison, safe):
            xr.testing.assert_identical(
                replay_script_provenance(
                    spec,
                    {"data_0": data},
                    authorize=_authorize_execution,
                ),
                data + 1.0,
            )
    finally:
        if hasattr(_code, "_SCRIPT_REPLAY_PREBOUND_IMPORTS"):
            del _code._SCRIPT_REPLAY_PREBOUND_IMPORTS


def test_replay_script_provenance_rejects_unsupported_or_incomplete_code() -> None:
    data = xr.DataArray([1.0], dims=("x",))
    unsupported = script(
        ScriptCodeOperation(
            label="Unsupported",
            code="import os\nderived = data_0",
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    incomplete = script(
        ScriptCodeOperation(label="Incomplete", code=None),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    missing_seed = script(
        QSelAggregationOperation(dims=("x",)),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    active_input = script(
        QSelAggregationOperation(dims=("x",)),
        start_label="Run script",
        active_name="data_0",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    rename_input = script(
        RenameOperation(name="renamed"),
        start_label="Run script",
        seed_code="derived = data_0",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    external_active_input = script(
        QSelAggregationOperation(dims=("x",)),
        start_label="Run script",
        active_name="data_0",
    )
    function_local_active = script(
        ScriptCodeOperation(
            label="Helper",
            code="def helper(data):\n    derived = data\n",
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    missing_helper = script(
        ScriptCodeOperation(
            label="Missing helper",
            code="derived = helper(data_0)",
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    missing_helper_global = script(
        ScriptCodeOperation(
            label="Missing helper global",
            code=(
                "def helper(data):\n    return data + scale\n\nderived = helper(data_0)"
            ),
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    captured_helper_global = script(
        ScriptCodeOperation(
            label="Captured helper global",
            code=(
                "scale = 2.0\n"
                "\n"
                "def helper(data):\n"
                "    return data + scale\n"
                "\n"
                "derived = helper(data_0)"
            ),
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    late_helper_global = script(
        ScriptCodeOperation(
            label="Late helper global",
            code=(
                "def helper(data):\n"
                "    return data + scale\n"
                "\n"
                "derived = helper(data_0)\n"
                "scale = 2.0"
            ),
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )
    redefined_helper = script(
        ScriptCodeOperation(
            label="Redefined helper",
            code=(
                "def helper(data):\n"
                "    return data + missing\n"
                "\n"
                "def helper(data):\n"
                "    return data\n"
                "\n"
                "derived = helper(data_0)"
            ),
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )

    assert not script_provenance_replayable(unsupported)
    assert not script_provenance_replayable(incomplete)
    assert not script_provenance_replayable(missing_seed)
    assert not script_provenance_replayable(function_local_active)
    assert not script_provenance_replayable(missing_helper)
    assert not script_provenance_replayable(missing_helper_global)
    assert not script_provenance_replayable(late_helper_global)
    assert script_provenance_replayable(active_input)
    assert script_provenance_replayable(rename_input)
    assert script_provenance_replayable(captured_helper_global)
    assert script_provenance_replayable(redefined_helper)
    with pytest.raises(TypeError, match="not trusted"):
        replay_script_provenance(unsupported, {"data_0": data})
    with pytest.raises(ValueError, match="non-replayable"):
        replay_script_provenance(incomplete, {"data_0": data})
    with pytest.raises(TypeError, match="no replay code"):
        replay_script_provenance(missing_seed, {"data_0": data})
    with pytest.raises(TypeError, match="no replay code"):
        replay_script_provenance(function_local_active, {"data_0": data})
    with pytest.raises(TypeError, match="unresolved name 'helper'"):
        replay_script_provenance(missing_helper, {"data_0": data})
    with pytest.raises(TypeError, match="unresolved name 'scale'"):
        replay_script_provenance(missing_helper_global, {"data_0": data})
    with pytest.raises(TypeError, match="unresolved name 'scale'"):
        replay_script_provenance(late_helper_global, {"data_0": data})
    xr.testing.assert_identical(
        replay_script_provenance(
            active_input,
            {"data_0": data},
            authorize=_authorize_execution,
        ),
        data.qsel.average("x"),
    )
    xr.testing.assert_identical(
        replay_script_provenance(
            rename_input,
            {"data_0": data},
            authorize=_authorize_execution,
        ),
        data.rename("renamed"),
    )
    xr.testing.assert_identical(
        replay_script_provenance(
            external_active_input,
            {"data_0": data},
            authorize=_authorize_execution,
        ),
        data.qsel.average("x"),
    )
    xr.testing.assert_identical(
        replay_script_provenance(
            captured_helper_global,
            {"data_0": data},
            authorize=_authorize_execution,
        ),
        data + 2.0,
    )
    xr.testing.assert_identical(
        replay_script_provenance(
            redefined_helper,
            {"data_0": data},
            authorize=_authorize_execution,
        ),
        data,
    )


def test_replay_script_provenance_accepts_console_module_aliases() -> None:
    data = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0], "y": [0.0, 1.0]},
    )
    spec = script(
        ScriptCodeOperation(
            label="Rotate",
            code=(
                "derived = era.transform.rotate("
                "data_0, 0.0, axes=('x', 'y'), reshape=False)"
            ),
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="ImageTool 0"),),
    )

    assert script_provenance_replayable(spec)
    xr.testing.assert_identical(
        replay_script_provenance(
            spec,
            {"data_0": data},
            authorize=_authorize_execution,
        ),
        erlab.analysis.transform.rotate(data, 0.0, axes=("x", "y"), reshape=False),
    )


def test_console_pattern_expands_named_xarray_mapping_arguments() -> None:
    data = xr.DataArray([1.0, 2.0], dims=("x",), coords={"x": [0.0, 1.0]})

    qsel_operation = operation_from_console_call(
        ConsoleCall(
            accessor_path=("qsel",),
            kwargs={"indexers": {"x": 1.0}},
            display_code="data.qsel(indexers={'x': 1.0})",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    isel_operation = operation_from_console_call(
        ConsoleCall(
            dataarray_method="isel",
            kwargs={"indexers": {"x": 1}},
            display_code="data.isel(indexers={'x': 1})",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    sel_operation = operation_from_console_call(
        ConsoleCall(
            dataarray_method="sel",
            kwargs={"indexers": {"x": 1.0}},
            display_code="data.sel(indexers={'x': 1.0})",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    interp_operation = operation_from_console_call(
        ConsoleCall(
            dataarray_method="interp",
            kwargs={"coords": {"x": [0.25, 0.75]}},
            display_code="data.interp(coords={'x': [0.25, 0.75]})",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    rename_operation = operation_from_console_call(
        ConsoleCall(
            dataarray_method="rename",
            kwargs={"new_name_or_name_dict": {"x": "energy"}},
            display_code="data.rename(new_name_or_name_dict={'x': 'energy'})",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    multidim_coord_operation = operation_from_console_call(
        ConsoleCall(
            dataarray_method="assign_coords",
            kwargs={"foo": (("x", "y"), np.ones((2, 2)))},
            display_code="data.assign_coords(foo=(('x', 'y'), values))",
            has_extra_tracked_inputs=False,
            receiver_data=xr.DataArray(np.ones((2, 2)), dims=("x", "y")),
        )
    )

    assert qsel_operation == QSelOperation(kwargs={"x": 1.0})
    assert isel_operation == IselOperation(kwargs={"x": 1})
    assert sel_operation == SelOperation(kwargs={"x": 1.0})
    assert interp_operation == InterpolationOperation(dim="x", values=[0.25, 0.75])
    assert rename_operation == RenameDimsCoordsOperation(mapping={"x": "energy"})
    assert multidim_coord_operation is None
    assert isinstance(qsel_operation, QSelOperation)
    assert isinstance(isel_operation, IselOperation)
    assert isinstance(sel_operation, SelOperation)
    assert isinstance(interp_operation, InterpolationOperation)
    assert isinstance(rename_operation, RenameDimsCoordsOperation)
    xr.testing.assert_identical(
        qsel_operation.apply(data),
        data.qsel(indexers={"x": 1.0}),
    )
    xr.testing.assert_identical(
        isel_operation.apply(data),
        data.isel(indexers={"x": 1}),
    )
    xr.testing.assert_identical(
        sel_operation.apply(data),
        data.sel(indexers={"x": 1.0}),
    )
    xr.testing.assert_identical(
        interp_operation.apply(data),
        data.interp(coords={"x": [0.25, 0.75]}),
    )
    xr.testing.assert_identical(
        rename_operation.apply(data),
        data.rename(new_name_or_name_dict={"x": "energy"}),
    )


def test_console_pattern_matches_public_parameter_aliases() -> None:
    edge_fit = xr.Dataset({"center": ("x", [0.0, 1.0])})

    operation = operation_from_console_call(
        ConsoleCall(
            func=erlab.analysis.gold.correct_with_edge,
            kwargs={"modelresult": edge_fit, "shift_coords": False},
            display_code="era.gold.correct_with_edge(data, modelresult=edge_fit)",
            has_extra_tracked_inputs=False,
        )
    )

    assert isinstance(operation, CorrectWithEdgeOperation)
    assert not operation.shift_coords
    xr.testing.assert_identical(operation._decode_edge_fit(), edge_fit)


def test_console_pattern_matches_new_replayable_operations() -> None:
    data = xr.DataArray(
        np.arange(8.0).reshape(2, 4),
        dims=("x", "eV"),
        coords={"x": [0.0, 1.0], "eV": [0.0, 1.0, 2.0, 3.0]},
    )

    aggregate_operation = operation_from_console_call(
        ConsoleCall(
            accessor_path=("qsel", "sum"),
            args=("x",),
            display_code='data.qsel.sum("x")',
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    divide_operation = operation_from_console_call(
        ConsoleCall(
            func=erlab.analysis.transform.divide_by_coord,
            args=("eV",),
            display_code="era.transform.divide_by_coord(data, 'eV')",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    leading_edge_operation = operation_from_console_call(
        ConsoleCall(
            func=erlab.analysis.interpolate.leading_edge,
            kwargs={"fraction": 0.25, "dim": "eV", "direction": "negative"},
            display_code=(
                "era.interpolate.leading_edge("
                "data, fraction=0.25, dim='eV', direction='negative')"
            ),
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    symmetrize_operation = operation_from_console_call(
        ConsoleCall(
            func=erlab.analysis.transform.symmetrize,
            kwargs={"dim": "eV", "center": 1.5, "average": True},
            display_code=(
                "era.transform.symmetrize(data, dim='eV', center=1.5, average=True)"
            ),
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )

    assert aggregate_operation == QSelAggregationOperation(dims=("x",), func="sum")
    assert divide_operation == DivideByCoordOperation(coord_name="eV")
    assert leading_edge_operation == LeadingEdgeOperation(
        fraction=0.25,
        dim="eV",
        direction="negative",
    )
    assert symmetrize_operation == SymmetrizeOperation(
        dim="eV",
        center=1.5,
        average=True,
    )
    xr.testing.assert_identical(
        aggregate_operation.apply(data),
        data.qsel.sum("x"),
    )
    xr.testing.assert_identical(
        symmetrize_operation.apply(data),
        erlab.analysis.transform.symmetrize(
            data,
            dim="eV",
            center=1.5,
            average=True,
        ),
    )


@pytest.mark.parametrize(
    ("operation_cls", "dim"),
    [
        (IselOperation, "drop"),
        (IselOperation, "missing_dims"),
        (IselOperation, "indexers"),
        (IselOperation, "__debug__"),
        (SelOperation, "method"),
        (SelOperation, "tolerance"),
        (SelOperation, "µ"),
        (SelOperation, "self"),
        (QSelOperation, "func"),
        (QSelOperation, "sample temp"),
        (QSelOperation, "class"),
        (QSelOperation, "x"),
    ],
)
def test_selection_preserves_dimension_names_in_copied_code(operation_cls, dim) -> None:
    data = _base_data().rename(x=dim).chunk({"y": 2})
    operation = operation_cls(kwargs={dim: 1})
    restored = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    expected = (data + 1).isel({dim: 1})
    code = f"selected = {restored.expression_code('data + 1')}"
    copied = _exec_generated_code(code, {"data": data})["selected"]
    for result in (restored.apply(data + 1), copied):
        assert result.chunks == expected.chunks
        xr.testing.assert_identical(result, expected)


def test_selection_preserves_literal_labels_and_hashable_dimensions() -> None:
    data = xr.DataArray(
        np.arange(12).reshape(3, 4),
        dims=("pol", ("beta", 0)),
        coords={"pol": ["|LH|", "LV", "RH"]},
    )
    spec = full_data(
        IselOperation(kwargs={("beta", 0): slice(None, None, -1)}),
        SelOperation(kwargs={"pol": "|LH|"}),
    )
    restored = ToolProvenanceSpec.model_validate_json(spec.model_dump_json())
    expected = data.isel({("beta", 0): slice(None, None, -1)}).sel(pol="|LH|")
    xr.testing.assert_identical(restored.apply(data), expected)
    code = restored.display_code(parent_data=data)
    assert code is not None
    copied = _exec_generated_code(code, {"data": data})["derived"]
    xr.testing.assert_identical(copied, expected)


@pytest.mark.parametrize(
    ("function", "args", "kwargs", "expected"),
    [
        (
            "gaussian_filter",
            ({"|eV|": 0.1234567890123456},),
            {"mode": "nearest", "order": 0},
            GaussianFilterOperation(sigma={"|eV|": 0.1234567890123456}),
        ),
        (
            "boxcar_filter",
            (),
            {"size": {"|eV|": 3}},
            BoxcarFilterOperation(size={"|eV|": 3}),
        ),
        (
            "boxcar_filter",
            ({"|eV|": 4}, "constant", -0.1234567890123456),
            {},
            BoxcarFilterOperation(
                size={"|eV|": 4}, mode="constant", cval=-0.1234567890123456
            ),
        ),
        (
            "normalize",
            (("|eV|",),),
            {"mode": "min_area", "denominator_rtol": 1e-9},
            NormalizeOperation(dims=("|eV|",), mode="min_area", denominator_rtol=1e-9),
        ),
    ],
)
def test_console_filter_preserves_literal_dimension_and_settings(
    function, args, kwargs, expected
) -> None:
    data = (
        _base_data()
        .astype(float)
        .rename(y="|eV|")
        .assign_coords({"|eV|": [0.3, 0.2, 0.1, 0.0]})
    )
    module = (
        erlab.analysis.transform if function == "normalize" else erlab.analysis.image
    )
    target = getattr(module, function)
    captured = operation_from_console_call(
        ConsoleCall(
            func=target,
            args=args,
            kwargs=kwargs,
            display_code=f"{function}(data, *args, **kwargs)",
            has_extra_tracked_inputs=False,
            receiver_data=data,
        )
    )
    assert captured == expected
    restored = parse_tool_provenance_operation(captured.model_dump(mode="json"))
    code = restored.replay_code("scan", output_name="filtered")
    copied = _exec_generated_code(code, {"era": erlab.analysis, "scan": data})
    reference = target(data, *args, **kwargs)
    for actual in (restored.apply(data), copied["filtered"]):
        xr.testing.assert_identical(actual, reference)


@pytest.mark.parametrize(
    ("function", "kwargs"),
    [
        ("gaussian_filter", {"sigma": 1.0}),
        ("gaussian_filter", {"sigma": {"x": 0.75}, "order": 1}),
        (
            "gaussian_filter",
            {"sigma": {"x": 0.75, "y": 1.0}, "order": np.array([0, 1])},
        ),
        ("gaussian_filter", {"sigma": {"x": 0.5}, "radius": 1.5}),
        ("boxcar_filter", {"size": [1, 2, 3]}),
    ],
)
def test_console_filter_declines_unsupported_settings(function, kwargs) -> None:
    call = ConsoleCall(
        func=getattr(erlab.analysis.image, function),
        kwargs=kwargs,
        display_code=f"{function}(data, **kwargs)",
        has_extra_tracked_inputs=False,
        receiver_data=_base_data(),
    )
    assert operation_from_console_call(call) is None


def test_console_qsel_distinguishes_reducer_from_dimension() -> None:
    data = _base_data().rename(y="func")
    indexers = {"func": 11.0, "func_width": 2.0}

    def capture(func: str) -> ToolProvenanceOperation | None:
        return operation_from_console_call(
            ConsoleCall(
                accessor_path=("qsel",),
                args=(indexers,),
                kwargs={"func": func},
                display_code=f"data.qsel({indexers!r}, func={func!r})",
                has_extra_tracked_inputs=False,
                receiver_data=data,
            )
        )

    operation = capture("mean")
    assert operation == QSelOperation(kwargs=indexers)
    expected = data.qsel(indexers, func="mean")
    xr.testing.assert_identical(operation.apply(data), expected)
    code = operation.replay_code("data", output_name="selected")
    copied = _exec_generated_code(code, {"data": data})["selected"]
    xr.testing.assert_identical(copied, expected)
    assert capture("sum") is None


@pytest.mark.parametrize("dim", ["indexers", "self", "µ", "sample temp", "class", "x"])
def test_thin_preserves_dimension_names_in_copied_code(dim) -> None:
    data = _base_data().rename(x=dim).chunk({"y": 2})
    operation = ThinOperation(mode="per_dim", factors={dim: 2})
    restored = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    expected = (data + 1).isel({dim: slice(None, None, 2)})
    code = f"result = {restored.expression_code('data + 1')}"
    copied = _exec_generated_code(code, {"data": data.copy()})["result"]
    for result in (restored.apply(data + 1), copied):
        assert result.chunks == expected.chunks
        xr.testing.assert_identical(result, expected)


def test_sortby_operation_apply_code_and_console_calls() -> None:
    tuple_key = ("beta", 0)
    data = xr.DataArray(
        np.arange(12.0).reshape(4, 3),
        dims=("x", "y"),
        coords={
            "x": [2.0, 1.0, 2.0, 0.0],
            "y": [0.0, 1.0, 2.0],
            "sample temp": ("x", [20.0, 10.0, 15.0, 30.0]),
        },
        name="scan",
    )
    tuple_key_data = xr.DataArray(
        np.arange(4.0),
        dims=("x",),
        coords={
            "x": [0.0, 1.0, 2.0, 3.0],
            tuple_key: ("x", [20.0, 10.0, 15.0, 30.0]),
        },
        name="tuple_coord_scan",
    )

    single = SortByOperation(variables=("x",))
    multi = SortByOperation(
        variables=("x", "sample temp"),
        ascending=False,
    )
    non_identifier = SortByOperation(variables=("sample temp",))
    tuple_key_operation = SortByOperation(variables=(tuple_key,))

    assert SortByOperation(variables="x") == single
    with pytest.raises(TypeError, match="sortby variables must be coordinate names"):
        SortByOperation(variables=lambda darr: darr.x)
    assert multi.derivation_label().startswith("Sort By(")
    for operation in (single, multi, tuple_key_operation):
        assert (
            parse_tool_provenance_operation(operation.model_dump(mode="json"))
            == operation
        )

    xr.testing.assert_identical(single.apply(data), data.sortby("x"))
    xr.testing.assert_identical(
        multi.apply(data),
        data.sortby(["x", "sample temp"], ascending=False),
    )
    xr.testing.assert_identical(
        non_identifier.apply(data),
        data.sortby("sample temp"),
    )
    xr.testing.assert_identical(
        tuple_key_operation.apply(tuple_key_data),
        tuple_key_data.sortby(tuple_key),
    )

    code = f"derived = {multi.expression_code('data')}"
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    xr.testing.assert_identical(
        namespace["derived"],
        data.sortby(["x", "sample temp"], ascending=False),
    )
    code = f"derived = {tuple_key_operation.expression_code('data')}"
    namespace = _exec_generated_code(code, {"data": tuple_key_data.copy(deep=True)})
    xr.testing.assert_identical(namespace["derived"], tuple_key_data.sortby(tuple_key))

    positional = ConsoleCall(
        dataarray_method="sortby",
        args=(["x", "sample temp"], False),
        display_code='data.sortby(["x", "sample temp"], False)',
        has_extra_tracked_inputs=False,
        receiver_data=data,
    )
    assert operation_from_console_call(positional) == multi
    assert (
        operation_from_console_call(
            ConsoleCall(
                dataarray_method="sortby",
                args=("x",),
                display_code='data.sortby("x")',
                has_extra_tracked_inputs=False,
                receiver_data=data,
            )
        )
        == single
    )
    assert (
        operation_from_console_call(
            ConsoleCall(
                dataarray_method="sortby",
                kwargs={"variables": ["x", "sample temp"], "ascending": False},
                display_code=(
                    'data.sortby(variables=["x", "sample temp"], ascending=False)'
                ),
                has_extra_tracked_inputs=False,
                receiver_data=data,
            )
        )
        == multi
    )
    assert (
        operation_from_console_call(
            ConsoleCall(
                dataarray_method="sortby",
                args=(tuple_key,),
                display_code="data.sortby(('beta', 0))",
                has_extra_tracked_inputs=False,
                receiver_data=tuple_key_data,
            )
        )
        == tuple_key_operation
    )

    for args, kwargs in (
        ((), {"variables": "x", "ascending": "false"}),
        (("x",), {"variables": "y"}),
        (("x", False), {"ascending": True}),
        ((), {}),
    ):
        assert (
            SortByOperation.from_console_call(
                ConsoleCall(
                    dataarray_method="sortby",
                    args=args,
                    kwargs=kwargs,
                    display_code="data.sortby(...)",
                    has_extra_tracked_inputs=False,
                    receiver_data=data,
                )
            )
            is None
        )

    for variables in (lambda darr: darr.x, data.x, [lambda darr: darr.x], [data.x], []):
        assert (
            SortByOperation.from_console_call(
                ConsoleCall(
                    dataarray_method="sortby",
                    args=(variables,),
                    display_code="data.sortby(...)",
                    has_extra_tracked_inputs=False,
                    receiver_data=data,
                )
            )
            is None
        )
    assert (
        SortByOperation.from_console_call(
            ConsoleCall(
                dataarray_method="sortby",
                args=("x",),
                display_code='data.sortby("x")',
                has_extra_tracked_inputs=True,
                receiver_data=data,
            )
        )
        is None
    )


def test_console_pattern_rejects_ambiguous_calls_and_expands_defaults() -> None:

    assert _console_values_equal(np.nan, np.nan)
    assert _console_mapping_values(
        (None,), {"coords": None, "x": 1}, mapping_kwargs=("coords",)
    ) == {"x": 1}
    assert _console_mapping_values(
        ({"x": 1},), {"coords": {"y": 2}}, mapping_kwargs=("coords",)
    ) == {"x": 1, "y": 2}
    assert _console_mapping_values((1, 2), {}) is None
    assert _console_mapping_values((1,), {}) is None
    assert (
        _console_mapping_values((), {"coords": 1}, mapping_kwargs=("coords",)) is None
    )

    pattern = ConsoleOperationPattern(
        target="builtins.abs",
        fields=("value",),
        field_aliases={"old_value": "value"},
        defaults={"scale": 1},
        ignored_defaults={"drop": False},
    )

    assert (
        pattern.match(
            ConsoleCall(
                display_code="abs(3)",
                has_extra_tracked_inputs=True,
            )
        )
        is None
    )
    assert (
        pattern.match(
            ConsoleCall(
                display_code="abs(3)",
                has_extra_tracked_inputs=False,
            )
        )
        is None
    )
    assert (
        pattern.match(
            ConsoleCall(
                func=len,
                args=(3,),
                display_code="len(3)",
                has_extra_tracked_inputs=False,
            )
        )
        is None
    )
    assert (
        pattern.match(
            ConsoleCall(
                func=abs,
                kwargs={"old_value": 3, "value": 4},
                display_code="abs(old_value=3, value=4)",
                has_extra_tracked_inputs=False,
            )
        )
        is None
    )
    assert (
        pattern.match(
            ConsoleCall(
                func=abs,
                args=(3,),
                kwargs={"drop": True},
                display_code="abs(3, drop=True)",
                has_extra_tracked_inputs=False,
            )
        )
        is None
    )
    assert pattern.match(
        ConsoleCall(
            func=abs,
            args=(3,),
            kwargs={"scale": 2, "drop": False},
            display_code="abs(3, scale=2, drop=False)",
            has_extra_tracked_inputs=False,
        )
    ) == {"value": 3, "scale": 2}

    assert (
        ConsoleOperationPattern(dataarray_method="isel").match(
            ConsoleCall(
                dataarray_method="sel",
                display_code="data.sel()",
                has_extra_tracked_inputs=False,
            )
        )
        is None
    )
    assert (
        ConsoleOperationPattern().match(
            ConsoleCall(
                dataarray_method="isel",
                display_code="data.isel()",
                has_extra_tracked_inputs=False,
            )
        )
        is None
    )
    assert (
        ConsoleOperationPattern(accessor_path=("qsel",)).match(
            ConsoleCall(
                accessor_path=("qsel", "mean"),
                display_code="data.qsel.mean()",
                has_extra_tracked_inputs=False,
            )
        )
        is None
    )
    assert (
        ConsoleOperationPattern(fields=("required",)).match(
            ConsoleCall(
                display_code="data.call()",
                has_extra_tracked_inputs=False,
            )
        )
        is None
    )
    assert (
        ConsoleOperationPattern().match(
            ConsoleCall(
                kwargs={"unexpected": 1},
                display_code="data.call(unexpected=1)",
                has_extra_tracked_inputs=False,
            )
        )
        is None
    )
    assert (
        ConsoleOperationPattern(kwargs_field="mapping").match(
            ConsoleCall(
                args=(1,),
                display_code="data.call(1)",
                has_extra_tracked_inputs=False,
            )
        )
        is None
    )


def test_console_operations_match_branch_specific_calls() -> None:
    data = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0], "y": [0.0, 1.0]},
    )

    def call(**kwargs: typing.Any) -> typing.Any:
        kwargs.setdefault("display_code", "data.call()")
        kwargs.setdefault("has_extra_tracked_inputs", False)
        kwargs.setdefault("receiver_data", data)
        return ConsoleCall(**kwargs)

    assert TransposeOperation.from_console_call(
        call(
            dataarray_method="transpose",
            args=("y", "x"),
            kwargs={"transpose_coords": True, "missing_dims": "raise"},
        )
    ) == TransposeOperation(dims=("y", "x"))
    assert (
        TransposeOperation.from_console_call(
            call(dataarray_method="transpose", kwargs={"transpose_coords": False})
        )
        is None
    )

    assert (
        SqueezeOperation.from_console_call(
            call(dataarray_method="squeeze", kwargs={"dim": None, "axis": None})
        )
        == SqueezeOperation()
    )
    assert SqueezeOperation.from_console_call(
        call(dataarray_method="squeeze", kwargs={"drop": True})
    ) == SqueezeOperation(drop=True)
    assert SqueezeOperation.from_console_call(
        call(dataarray_method="squeeze", args=("z",), kwargs={"drop": True})
    ) == SqueezeOperation(dims=("z",), drop=True)
    assert SqueezeOperation.from_console_call(
        call(dataarray_method="squeeze", kwargs={"dim": ("z",)})
    ) == SqueezeOperation(dims=("z",))
    assert (
        SqueezeOperation.from_console_call(
            call(dataarray_method="squeeze", args=("z",), kwargs={"dim": "z"})
        )
        is None
    )
    assert (
        SqueezeOperation.from_console_call(
            call(dataarray_method="squeeze", args=("x", "z"), kwargs={})
        )
        is None
    )
    assert (
        SqueezeOperation.from_console_call(
            call(dataarray_method="squeeze", kwargs={"axis": 0})
        )
        is None
    )
    assert (
        SqueezeOperation.from_console_call(
            call(dataarray_method="squeeze", kwargs={"drop": "yes"})
        )
        is None
    )
    assert (
        SqueezeOperation.from_console_call(
            call(dataarray_method="squeeze", kwargs={"unknown": True})
        )
        is None
    )

    assert RenameOperation.from_console_call(
        call(dataarray_method="rename", args=("renamed",))
    ) == RenameOperation(name="renamed")
    assert (
        RenameOperation.from_console_call(
            call(dataarray_method="rename", args=("renamed",), kwargs={"bad": 1})
        )
        is None
    )

    assert operation_from_console_call(
        call(accessor_path=("qsel", "average"), kwargs={"dim": "x"})
    ) == QSelAggregationOperation(dims=("x",), func="mean")
    assert (
        QSelAggregationOperation.from_console_call(
            call(accessor_path=("qsel", "average"), args=("x",), kwargs={"dim": "x"})
        )
        is None
    )

    assert QSelAggregationOperation.from_console_call(
        call(accessor_path=("qsel", "mean"), kwargs={"dim": ("x", "y")})
    ) == QSelAggregationOperation(dims=("x", "y"), func="mean")
    assert (
        QSelAggregationOperation.from_console_call(
            call(accessor_path=("qsel", "median"), kwargs={"dim": "x"})
        )
        is None
    )

    assert InterpolationOperation.from_console_call(
        call(
            dataarray_method="interp",
            args=({"x": [0.25, 0.75]},),
            kwargs={"method": "nearest", "assume_sorted": False, "kwargs": None},
        )
    ) == InterpolationOperation(dim="x", values=[0.25, 0.75], method="nearest")
    assert InterpolationOperation.from_console_call(
        call(dataarray_method="interp", args=({"x": [0.5], "y": [0.5]},))
    ) == InterpolationOperation(coords={"x": [0.5], "y": [0.5]})
    for bad_call in (
        call(dataarray_method="interp", kwargs={"method": "cubic", "x": [0.5]}),
        call(dataarray_method="interp", kwargs={"x": [0.5], "assume_sorted": True}),
        call(dataarray_method="interp", kwargs={"x": [[0.0, 1.0]]}),
    ):
        assert InterpolationOperation.from_console_call(bad_call) is None

    assert CoarsenOperation.from_console_call(
        call(
            dataarray_method="coarsen",
            args=({"x": 2},),
            kwargs={"_reducer": "mean", "boundary": "trim"},
        )
    ) == CoarsenOperation(
        dim={"x": 2},
        boundary="trim",
        side="left",
        coord_func="mean",
        reducer="mean",
    )
    assert CoarsenOperation.from_console_call(
        call(
            dataarray_method="coarsen",
            kwargs={"dim": {"boundary": 2}, "boundary": "pad", "_reducer": "sum"},
        )
    ) == CoarsenOperation(
        dim={"boundary": 2},
        boundary="pad",
        side="left",
        coord_func="mean",
        reducer="sum",
    )
    for bad_call in (
        call(dataarray_method="coarsen", kwargs={"x": 2}),
        call(dataarray_method="coarsen", kwargs={"x": 2, "_reducer": "unsupported"}),
        call(dataarray_method="coarsen", args=(2,), kwargs={"_reducer": "mean"}),
        call(
            dataarray_method="coarsen",
            args=({"x": "bad"},),
            kwargs={"_reducer": "mean"},
        ),
        call(
            dataarray_method="coarsen",
            args=({"x": 2},),
            kwargs={"_reducer": "mean", "extra": object()},
        ),
    ):
        assert CoarsenOperation.from_console_call(bad_call) is None

    assert ThinOperation.from_console_call(
        call(dataarray_method="thin", args=(2,))
    ) == ThinOperation(mode="global", factor=2)
    assert ThinOperation.from_console_call(
        call(dataarray_method="thin", kwargs={"indexers": 2})
    ) == ThinOperation(mode="global", factor=2)
    assert ThinOperation.from_console_call(
        call(dataarray_method="thin", kwargs={"indexers": {"x": 2}})
    ) == ThinOperation(mode="per_dim", factors={"x": 2})
    assert ThinOperation.from_console_call(
        call(dataarray_method="thin", args=(None,), kwargs={"x": 2})
    ) == ThinOperation(mode="per_dim", factors={"x": 2})
    assert ThinOperation.from_console_call(
        call(dataarray_method="thin", args=({"x": 2},), kwargs={"y": 2})
    ) == ThinOperation(mode="per_dim", factors={"x": 2, "y": 2})
    for bad_call in (
        call(dataarray_method="thin", args=(1, 2)),
        call(dataarray_method="thin", args=(1,), kwargs={"x": 2}),
        call(dataarray_method="thin", args=(1,), kwargs={"indexers": 2}),
    ):
        assert ThinOperation.from_console_call(bad_call) is None

    assert RenameDimsCoordsOperation.from_console_call(
        call(dataarray_method="rename", kwargs={"new_name_or_name_dict": {"x": "kx"}})
    ) == RenameDimsCoordsOperation(mapping={"x": "kx"})
    assert (
        RenameDimsCoordsOperation.from_console_call(
            call(dataarray_method="rename", args=(None,))
        )
        is None
    )

    assigned = AssignCoord1DOperation.from_console_call(
        call(dataarray_method="assign_coords", kwargs={"x": np.array([2.0, 3.0])})
    )
    assert isinstance(assigned, AssignCoord1DOperation)
    np.testing.assert_allclose(assigned.decoded_values, [2.0, 3.0])
    assert AssignScalarCoordOperation.from_console_call(
        call(dataarray_method="assign_coords", kwargs={"temperature": 21.5})
    ) == AssignScalarCoordOperation(coord_name="temperature", value=21.5)
    assert AssignCoord1DOperation.from_console_call(
        call(
            dataarray_method="assign_coords",
            kwargs={"temperature": ("x", [100, 101])},
        )
    ) == AssignCoord1DOperation(coord_name="temperature", dim="x", values=[100, 101])
    for bad_call in (
        call(dataarray_method="assign_coords", args=(1, 2)),
        call(dataarray_method="assign_coords", kwargs={"z": np.array([1.0, 2.0])}),
        call(
            dataarray_method="assign_coords",
            kwargs={"temperature": (["x"], [1, 2])},
        ),
        call(
            dataarray_method="assign_coords",
            kwargs={"temperature": ("x", np.ones((2, 2)))},
        ),
    ):
        assert AssignCoordsOperation.from_console_call(bad_call) is None
        assert AssignCoord1DOperation.from_console_call(bad_call) is None
    assert (
        AssignCoordsOperation.from_console_call(
            call(
                dataarray_method="assign_coords",
                kwargs={"x": ("x", [2.0, 3.0])},
            )
        )
        is None
    )


def test_file_replay_closes_the_reader_if_the_file_changes_during_selection(
    tmp_path, monkeypatch
):
    from erlab._provenance._checkpoint import FileVersion

    path = tmp_path / "scan.nc"
    path.write_bytes(b"first")
    version = FileVersion.capture(path)
    closed = []

    def read(_source, *, backing, extension_loader_executor):
        data = xr.DataArray([[1.0, 2.0], [3.0, 4.0]])
        data.set_close(lambda: closed.append(True))
        path.write_bytes(b"second")
        return data

    monkeypatch.setattr(imagetool_load_source, "_load_file_source_object", read)
    with pytest.raises(OSError, match="has changed"):
        _load_file_source_data(_file_replay_source(path), backing=version)
    assert closed == [True]


@pytest.mark.parametrize("container", ["dataset", "tree", "sequence"])
def test_migrated_file_selection_closes_its_reader_and_preserves_the_selected_array(
    tmp_path, monkeypatch, container
):
    image = xr.DataArray(
        np.arange(6, dtype="int16").reshape(2, 3), dims=("x", "y"), name="image"
    )
    path = tmp_path / "scan.nc"
    xr.Dataset({"reference": 0, "first": image + 10, "image": image}).to_netcdf(
        path, engine="h5netcdf"
    )
    expected_selection = {
        "dataset": FileDataSelection(kind="dataset_variable", value="image"),
        "tree": FileDataSelection(
            kind="datatree_variable", value=("/detector", "image")
        ),
        "sequence": FileDataSelection(kind="sequence_index", value=1),
    }[container]
    closed = []

    def open_container(_record, **_kwargs):
        dataset = xr.open_dataset(path, engine="h5netcdf", chunks={})
        if container == "tree":
            result = xr.DataTree.from_dict({"detector": dataset})
            owner = result["detector"]
        elif container == "sequence":
            result = (dataset.first, dataset.image)
            owner = result[0]
        else:
            result = owner = dataset
        backend_close = dataset._close

        def close():
            backend_close()
            closed.append(container)

        owner.set_close(close)
        return result

    monkeypatch.setattr(
        imagetool_load_source, "_load_file_source_object", open_container
    )
    old_selection = FileDataSelection(kind="parsed_index", value=1)
    load = (xr.open_dataset, {}, old_selection)
    assert (
        imagetool_load_source._migrate_legacy_file_data_selection(path, load)
        == expected_selection
    )
    assert closed == [container]

    missing = FileDataSelection(kind="parsed_index", value=2)
    with pytest.raises(IndexError, match="out of range"):
        imagetool_load_source._migrate_legacy_file_data_selection(
            path, (*load[:2], missing)
        )
    assert closed == [container] * 2

    call = FileReplayCall(
        kind="callable",
        target="xarray.open_dataset",
        selection=expected_selection,
        cast_float64=True,
    )
    record = _file_replay_source(path, replay_call=call)
    with _load_file_source_data(record) as restored:
        xr.testing.assert_identical(restored.compute(), image.astype("float64"))
        assert closed == [container] * 2
    assert closed == [container] * 3
    bad_record = _file_replay_source(
        path, replay_call=call.model_copy(update={"selection": missing})
    )
    with pytest.raises(IndexError, match="out of range"):
        _load_file_source_data(bad_record)
    assert closed == [container] * 4


@pytest.mark.parametrize(
    ("container", "selection", "error", "message"),
    [
        (
            [np.arange(3), object()],
            FileDataSelection(kind="parsed_index", value=1),
            TypeError,
            "must be a DataArray",
        ),
        (
            [xr.DataArray(1.0)],
            FileDataSelection(kind="parsed_index", value=0),
            ValueError,
            "not valid for ImageTool",
        ),
        (
            xr.DataArray([1]),
            FileDataSelection(kind="dataset_variable", value="scan"),
            TypeError,
            "return a Dataset",
        ),
        (
            xr.Dataset(),
            FileDataSelection(kind="datatree_variable", value=("/scan", "signal")),
            TypeError,
            "return a DataTree",
        ),
    ],
)
def test_file_replay_rejects_changed_loader_output(
    container, selection, error, message
):
    with pytest.raises(error, match=message):
        imagetool_load_source._select_loaded_file_data(container, selection)


def test_file_replay_parses_supported_inputs_and_errors(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(imagetool_load_source, "_LOCAL_CALLABLE_LOADERS", {})
    image = xr.DataArray(
        np.arange(6).reshape((2, 3)),
        dims=("row", "col"),
        name="image",
    )
    line = xr.DataArray(np.arange(3), dims=("energy",), name="line")
    five_dim = xr.DataArray(
        np.zeros((1, 2, 3, 1, 4)),
        dims=("a", "b", "c", "d", "e"),
        name="five_dim",
    )

    dataset = xr.Dataset(
        {
            "line": line,
            "image": image,
            "five_dim": five_dim,
            "scalar": xr.DataArray(1.0),
        }
    )
    tree = xr.DataTree.from_dict({"leaf": xr.Dataset({"image": image})})
    xr.testing.assert_identical(
        _select_replay_input(
            dataset,
            FileDataSelection(kind="dataset_variable", value="image"),
        ),
        image,
    )
    xr.testing.assert_identical(
        _select_replay_input(
            tree,
            FileDataSelection(kind="datatree_variable", value=("/leaf", "image")),
        ),
        image,
    )
    keyed_tree = xr.DataTree.from_dict({"leaf": xr.Dataset({1: image.rename(1)})})
    keyed_selection = FileDataSelection(
        kind="datatree_variable",
        value=("/leaf", 1),
    )
    xr.testing.assert_identical(
        _select_replay_input(keyed_tree, keyed_selection),
        image.rename(1),
    )
    assert (
        FileDataSelection.model_validate(keyed_selection.model_dump(mode="json"))
        == keyed_selection
    )
    assert _select_replay_input(
        np.arange(6).reshape((2, 3)),
        FileDataSelection(kind="dataarray"),
    ).shape == (2, 3)
    xr.testing.assert_identical(
        _select_replay_input(
            [line, image],
            FileDataSelection(kind="sequence_index", value=1),
        ),
        image,
    )

    for invalid in (None, "image", b"image"):
        with pytest.raises(TypeError, match="Unsupported file loader output"):
            imagetool_load_source._select_loaded_file_data(
                invalid, FileDataSelection(kind="parsed_index", value=0)
            )
    with pytest.raises(KeyError, match="Selected file variable"):
        _select_replay_input(
            dataset,
            FileDataSelection(kind="dataset_variable", value="missing"),
        )
    with pytest.raises(KeyError, match="Selected file DataTree variable"):
        _select_replay_input(
            tree,
            FileDataSelection(kind="datatree_variable", value=("/missing", "image")),
        )
    with pytest.raises(TypeError, match="require the loader to return a sequence"):
        _select_replay_input(
            image,
            FileDataSelection(kind="sequence_index", value=0),
        )
    with pytest.raises(IndexError, match="sequence index 2 is out of range"):
        _select_replay_input(
            [image],
            FileDataSelection(kind="sequence_index", value=2),
        )

    assert (
        _registered_local_callable_loader("xarray.load_dataarray") is xr.load_dataarray
    )
    assert (
        _registered_local_callable_loader("xarray:load_dataarray") is xr.load_dataarray
    )
    assert _registered_local_callable_loader("missing.loader") is None

    source_file = tmp_path / "source.h5"
    image.to_netcdf(source_file, engine="h5netcdf")
    dataset_file = tmp_path / "dataset.h5"
    dataset.to_netcdf(dataset_file, engine="h5netcdf")
    xr.testing.assert_identical(
        _load_file_source_data(
            _file_replay_source(
                dataset_file,
                replay_call=FileReplayCall(
                    kind="callable",
                    target="xarray.load_dataset",
                    kwargs={"engine": "h5netcdf"},
                    selection=FileDataSelection(
                        kind="dataset_variable",
                        value="image",
                    ),
                ),
            )
        ),
        image,
    )
    datatree_file = tmp_path / "tree.h5"
    tree.to_netcdf(datatree_file, engine="h5netcdf")
    with _load_file_source_data(
        _file_replay_source(
            datatree_file,
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.open_datatree",
                kwargs={"engine": "h5netcdf"},
                selection=FileDataSelection(
                    kind="datatree_variable",
                    value=("/leaf", "image"),
                ),
            ),
        )
    ) as restored:
        xr.testing.assert_identical(restored, image)
    with pytest.raises(IndexError, match="out of range"):
        _load_file_source_data(
            _file_replay_source(
                source_file,
                replay_call=FileReplayCall(
                    kind="callable",
                    target="xarray.load_dataarray",
                    kwargs={"engine": "h5netcdf"},
                    selected_index=1,
                ),
            )
        )
    with pytest.raises(ValueError, match="replay metadata"):
        _load_file_source_data(
            FileLoadSource(
                path=source_file,
                loader_label="Load Function",
                loader_text="xarray.load_dataarray",
                kwargs_text="(none)",
            )
        )
    with pytest.raises(TypeError, match="Expected structured file provenance"):
        replay_file_provenance(full_data())
    with pytest.raises(TypeError, match="Expected structured file provenance"):
        replay_file_provenance(typing.cast("typing.Any", None))


def test_unregistered_callable_file_replay_does_not_import_target(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(imagetool_load_source, "_LOCAL_CALLABLE_LOADERS", {})
    module_name = "unregistered_provenance_loader"
    marker = tmp_path / "imported.txt"
    (tmp_path / f"{module_name}.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('imported')\n"
        "def load(path, **kwargs):\n    return path\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    load_source = _file_replay_source(
        tmp_path / "source.dat",
        replay_call=FileReplayCall(
            kind="callable",
            target=f"{module_name}.load",
            selection=FileDataSelection(kind="dataarray"),
        ),
    )
    pathlib.Path(load_source.path).touch()

    spec = file_load(
        start_label="Load source",
        seed_code="derived = unavailable_loader('source.dat')",
        file_load_source=load_source,
    )
    assert file_load_source_status(spec) == "missing-loader"
    with pytest.raises(ValueError, match="not registered locally"):
        _load_file_source_data(load_source)
    assert module_name not in sys.modules
    assert not marker.exists()


@pytest.mark.parametrize(
    ("identifier", "loader"),
    [
        ("xarray.load_dataarray", xr.load_dataarray),
        ("xarray.open_dataarray", xr.open_dataarray),
        ("xarray.load_dataset", xr.load_dataset),
        ("xarray.open_dataset", xr.open_dataset),
        ("xarray.load_datatree", getattr(xr, "load_datatree", None)),
        ("xarray.open_datatree", xr.open_datatree),
    ],
)
def test_supported_callable_loader_resolution_survives_local_registry_reset(
    identifier: str,
    loader: collections.abc.Callable[..., typing.Any] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(imagetool_load_source, "_LOCAL_CALLABLE_LOADERS", {})

    assert _registered_local_callable_loader(identifier) is loader
    assert _registered_local_callable_loader(identifier.replace(".", ":", 1)) is loader


def test_local_callable_loader_cannot_override_supported_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def spoofed_loader(*args: typing.Any, **kwargs: typing.Any) -> None:
        del args, kwargs

    spoofed_loader.__module__ = "xarray"
    spoofed_loader.__qualname__ = "load_dataarray"
    monkeypatch.setattr(imagetool_load_source, "_LOCAL_CALLABLE_LOADERS", {})

    assert _register_local_callable_loader(spoofed_loader) == "xarray.load_dataarray"
    assert (
        _registered_local_callable_loader("xarray.load_dataarray") is xr.load_dataarray
    )


def test_supported_callable_file_loader_restores_after_local_registry_reset(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file = tmp_path / "source.h5"
    data = xr.DataArray([1.0, 2.0], dims=("x",), name="signal")
    data.to_netcdf(source_file, engine="h5netcdf")
    load_source = _file_replay_source(
        source_file,
        replay_call=FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            kwargs={"engine": "h5netcdf"},
            selection=FileDataSelection(kind="dataarray"),
        ),
    )
    serialized = load_source.model_dump(mode="json")

    monkeypatch.setattr(imagetool_load_source, "_LOCAL_CALLABLE_LOADERS", {})
    restored = FileLoadSource.model_validate(serialized)

    spec = file_load(
        start_label="Load source",
        seed_code="derived = xarray.load_dataarray('source.h5')",
        file_load_source=restored,
    )
    assert file_load_source_status(spec) == "loadable"
    xr.testing.assert_identical(_load_file_source_data(restored), data)


def test_file_replay_uses_erlab_loader(example_loader, example_data_dir) -> None:
    del example_loader
    file_path = example_data_dir / "data_002.h5"
    spec = file_load(
        start_label="Load data from file 'data_002.h5'",
        seed_code="import erlab\n\nderived = erlab.io.load(2)",
        file_load_source=_file_replay_source(
            file_path,
            replay_call=FileReplayCall(
                kind="erlab_loader",
                target="example",
                kwargs={},
                selected_index=0,
            ),
        ),
    )

    xr.testing.assert_identical(
        replay_file_provenance(spec),
        erlab.io.loaders["example"].load(file_path),
    )


def test_file_provenance_composes_structured_stages_and_replays_modified_source(
    tmp_path,
) -> None:
    _register_local_callable_loader(xr.load_dataarray)
    path = tmp_path / "source.h5"
    data = xr.DataArray(
        np.arange(12).reshape((3, 4)),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(4)},
        name="scan",
    )
    data.to_netcdf(path, engine="h5netcdf")

    file_spec = file_load(
        start_label=f"Load data from file {path.name!r}",
        seed_code=(
            "import xarray\n\n"
            f"derived = xarray.load_dataarray({str(path)!r}, "
            'engine="h5netcdf").astype("float64")'
        ),
        file_load_source=FileLoadSource(
            path=path,
            loader_label="Load Function",
            loader_text="xarray.load_dataarray",
            kwargs_text='engine="h5netcdf"',
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                kwargs={"engine": "h5netcdf"},
                selected_index=0,
                cast_float64=True,
            ),
            load_code=(
                "import xarray\n\n"
                f"data = xarray.load_dataarray({str(path)!r}, "
                'engine="h5netcdf").astype("float64")'
            ),
        ),
    )
    first_stage = full_data(
        QSelAggregationOperation(dims=("x",)),
        RenameOperation(name="avg"),
    )
    second_stage = selection(
        IselOperation(kwargs={"y": slice(0, 2)}),
        RenameDimsCoordsOperation(mapping={"y": "energy"}),
        AssignCoordsOperation(
            coord_name="energy",
            values=np.array([10.0, 20.0]),
        ),
    )

    composed = compose_full_provenance(file_spec, first_stage)
    composed = compose_full_provenance(composed, second_stage)

    assert composed is not None
    assert composed.kind == "file"
    assert [step.input_policy for step in composed.steps] == [
        "current",
        "current",
        "restored",
        "restored",
        "restored",
    ]
    assert all(
        not isinstance(step.operation, ScriptCodeOperation) for step in composed.steps
    )
    rows = composed.display_rows()
    assert rows[0].entry.label == "Load data from file 'source.h5'"
    assert any("Aggregate" in row.entry.label for row in rows)

    code = composed.display_code()
    assert code is not None
    assert "import xarray" in code
    assert "xarray.load_dataarray" in code
    assert '.rename("avg")' not in code
    namespace = _exec_generated_code(code, {})
    assert isinstance(namespace["derived"], xr.DataArray)
    xr.testing.assert_identical(
        namespace["derived"],
        second_stage.apply(first_stage.apply(data.astype(np.float64))),
    )

    updated = data + 100
    updated.to_netcdf(path, engine="h5netcdf")
    live_expected = second_stage.apply(first_stage.apply(updated.astype(np.float64)))
    xr.testing.assert_identical(replay_file_provenance(composed), live_expected)


def test_tool_provenance_compose_display_provenance_streamlines_live_source() -> None:
    parent = script(
        start_label="Start from watched variable 'my_data_name'",
        seed_code="derived = my_data_name",
    )
    source = selection(
        IselOperation(kwargs={"z": 0}),
        SortCoordOrderOperation(),
        SqueezeOperation(),
    )

    composed = compose_display_provenance(
        parent,
        source,
        parent_data=_base_data(),
    )

    assert composed is not None
    assert [operation.op for operation in composed.operations] == ["isel"]
    code = composed.display_code()
    assert code is not None
    namespace = _exec_generated_code(
        code,
        {"my_data_name": _base_data().copy(deep=True)},
    )
    derived = namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xr.testing.assert_identical(derived, _base_data().isel(z=0))


def test_tool_provenance_display_compose_keeps_default_seed_without_parent() -> None:
    source = selection(
        IselOperation(kwargs={"z": 0}),
        SortCoordOrderOperation(),
        SqueezeOperation(),
    )

    composed = compose_display_provenance(
        None,
        source,
        parent_data=_base_data(),
    )

    assert composed is not None
    code = composed.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {"data": _base_data().copy(deep=True)})
    derived = namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xr.testing.assert_identical(derived, _base_data().isel(z=0))


def test_tool_provenance_direct_replay_input_name_requires_simple_seed() -> None:

    watched = script(
        start_label="Start from watched variable 'my_data'",
        seed_code="derived = my_data",
    )
    assert direct_replay_input_name(watched) == "my_data"
    watched_cast = script(
        start_label="Start from watched variable 'my_data'",
        seed_code="derived = my_data.astype(np.float64)",
    )
    assert direct_replay_input_name(watched_cast) == ("my_data.astype(np.float64)")

    assert (
        direct_replay_input_name(
            script(
                start_label="Start from current parent ImageTool data",
                seed_code="derived = data",
            )
        )
        is None
    )
    assert (
        direct_replay_input_name(
            script(
                start_label="Start from watched variable 'my_data'",
                seed_code="derived = data.sel(x=0)",
            )
        )
        is None
    )


def test_tool_provenance_compose_display_replay_omits_synthetic_1d_squeeze() -> None:
    parent = script(
        start_label="Start from watched variable 'my_1d'",
        seed_code="derived = my_1d",
        active_name="derived",
    )
    source = selection(
        SortCoordOrderOperation(),
        SqueezeOperation(),
    )
    parent_data = xr.DataArray(
        np.arange(5).reshape((5, 1)),
        dims=("x", "stack_dim"),
        coords={"x": np.arange(5), "stack_dim": [0]},
    )
    parent_data = mark_promoted_1d_source(parent_data)

    composed = compose_display_provenance(
        parent,
        source,
        parent_data=parent_data,
    )

    assert composed is not None
    code = composed.display_code()
    assert code is None
    watched_data = xr.DataArray(
        np.arange(5),
        dims=("x",),
        coords={"x": np.arange(5)},
    )

    explicit_source = selection(
        SortCoordOrderOperation(),
        SqueezeOperation(drop=True),
    )
    explicit_composed = compose_display_provenance(
        parent,
        explicit_source,
        parent_data=parent_data,
    )
    assert explicit_composed is not None
    explicit_code = explicit_composed.display_code()
    assert explicit_code is not None
    assert ".squeeze(drop=True)" in explicit_code
    explicit_namespace = _exec_generated_code(
        explicit_code,
        {"my_1d": watched_data.copy(deep=True)},
    )
    explicit_derived = explicit_namespace["derived"]
    assert isinstance(explicit_derived, xr.DataArray)
    xr.testing.assert_identical(explicit_derived, watched_data.squeeze(drop=True))


@pytest.mark.parametrize(
    "operation",
    [
        QSelOperation(kwargs={"stack_dim": 0.0}),
        IselOperation(kwargs={"stack_dim": 0}),
    ],
)
def test_tool_provenance_compose_display_replay_omits_synthetic_1d_selection(
    operation: ToolProvenanceOperation,
) -> None:
    parent = script(
        start_label="Start from watched variable 'my_1d'",
        seed_code="derived = my_1d",
        active_name="derived",
    )
    parent_data = xr.DataArray(
        np.arange(5).reshape((5, 1)),
        dims=("x", "stack_dim"),
        coords={"x": np.arange(5), "stack_dim": [0]},
    )
    parent_data = mark_promoted_1d_source(parent_data)

    composed = compose_display_provenance(
        parent,
        selection(operation),
        parent_data=parent_data,
    )

    assert composed is not None
    code = composed.display_code()
    assert code is None


def test_model_fit_operation_replays_selected_parameter_as_dataarray() -> None:
    x = np.linspace(-1.0, 1.0, 11)
    y = np.array([0, 1])
    data = xr.DataArray(
        np.stack((1.0 + 2.0 * x, 3.0 + 4.0 * x)),
        dims=("y", "x"),
        coords={"y": y, "x": x},
    )
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={
            "c0": _ModelFitParameterSpec(value=(0.5, 2.5)),
            "c1": _ModelFitParameterSpec(
                value=(1.5, 3.5),
                minimum=(-np.inf, 0.0),
                maximum=(3.0, np.inf),
            ),
        },
        method="leastsq",
        parameter="c1",
        broadcast_dim="y",
    )

    expected = operation.apply(data)
    assert expected.name == "c1_values"
    np.testing.assert_allclose(expected.values, [2.0, 4.0])

    code = f"derived = {operation.expression_code('data')}"
    assert "imagetool" not in code
    assert "fit_result" not in code
    assert "float('-inf')" in code
    assert "float('inf')" in code
    namespace = _exec_generated_code(
        code,
        {"data": data, "era": erlab.analysis, "np": np, "xr": xr},
    )
    xr.testing.assert_identical(namespace["derived"], expected)

    parsed = parse_tool_provenance_operation(operation.model_dump(mode="json"))
    assert isinstance(parsed, ModelFitOperation)
    assert parsed == operation

    stderr_operation = operation.model_copy(update={"output": "stderr"})
    stderr = stderr_operation.apply(data)
    assert stderr.name == "c1_stderr"
    assert isinstance(stderr, xr.DataArray)
    assert np.isfinite(stderr.values).all()


@pytest.mark.parametrize("max_nfev", [None, 2])
def test_model_fit_operation_preserves_evaluation_limit(max_nfev) -> None:
    x = np.linspace(-1.0, 1.0, 21)
    data = xr.DataArray(
        1.0 + 2.0 * x + 0.01 * np.sin(4.0 * x),
        dims="x",
        coords={"x": x},
    )
    model = erlab.analysis.fit.models.PolynomialModel(degree=1)
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={
            "c0": _ModelFitParameterSpec(value=0.0),
            "c1": _ModelFitParameterSpec(value=0.0),
        },
        method="leastsq",
        max_nfev=max_nfev,
        parameter="c1",
    )
    expected_fit = data.xlm.modelfit(
        "x",
        model=model,
        params=model.make_params(c0=0.0, c1=0.0),
        method="leastsq",
        max_nfev=max_nfev,
    )
    assert expected_fit.modelfit_results.item().aborted == (max_nfev is not None)
    expected = expected_fit.modelfit_coefficients.sel(param="c1", drop=True).rename(
        "c1_values"
    )
    xr.testing.assert_identical(operation.apply(data), expected)
    code = operation.replay_code("data", output_name="parameter_values")
    assert ("max_nfev=" in code) == (max_nfev is not None)
    namespace = _exec_generated_code(code, {"data": data, "era": erlab.analysis})
    xr.testing.assert_identical(namespace["parameter_values"], expected)

    payload = operation.model_dump(mode="json")
    assert parse_tool_provenance_operation(payload) == operation
    if max_nfev is None:
        del payload["max_nfev"]
        assert parse_tool_provenance_operation(payload) == operation


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("output", ["value", "stderr", "value_valid_stderr"])
def test_model_fit_operation_normalization_skips_unusable_means(weighted, output):
    x = np.arange(-2.0, 3.0)
    shape = 2.0 * x + 0.05 * x**3
    offsets = np.array([0.0, 1e-10, 3.0, -3.0])
    data = xr.DataArray(
        offsets[:, None] + shape,
        dims=("spectrum", "x"),
        coords={"spectrum": np.arange(offsets.size), "x": x},
    )
    uncertainty = xr.full_like(data, 0.2)
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={
            "c0": _ModelFitParameterSpec(value=0.0),
            "c1": _ModelFitParameterSpec(value=1.0),
        },
        method="leastsq",
        parameter="c1",
        broadcast_dim="spectrum",
        normalize=True,
        weighting="uncertainty" if weighted else "none",
        scale_covar=False,
        output=output,
    )
    expected = []
    for index, offset in enumerate(offsets):
        curve = data.isel(spectrum=index, drop=True)
        factor = 1.0 if index < 2 else offset
        weights = (
            abs(factor) / uncertainty.isel(spectrum=index, drop=True)
            if weighted
            else None
        )
        fitted = (curve / factor).xlm.modelfit(
            "x",
            model=erlab.analysis.fit.models.PolynomialModel(degree=1),
            params={"c0": 0.0, "c1": 1.0},
            scale_covar=False,
            weights=weights,
        )
        variable = "modelfit_stderr" if output == "stderr" else "modelfit_coefficients"
        expected.append(fitted[variable].sel(param="c1", drop=True))
    expected = xr.concat(expected, dim=data.spectrum).rename(operation.output_name)
    result = (
        operation.apply_with_inputs(data, {"uncertainty": uncertainty})
        if weighted
        else operation.apply(data)
    )
    xr.testing.assert_allclose(result, expected)
    code = operation.replay_code(
        "fit_data",
        output_name="parameter_values",
        bound_inputs={"uncertainty": "uncertainty"} if weighted else {},
    )
    namespace = _exec_generated_code(
        code,
        {
            "fit_data": data,
            "uncertainty": uncertainty,
            "era": erlab.analysis,
            "np": np,
            "xr": xr,
        },
    )
    xr.testing.assert_identical(namespace["parameter_values"], result)


def test_model_fit_operation_replays_unweighted_valid_values() -> None:
    x = np.linspace(-1.0, 1.0, 21)
    data = xr.DataArray(
        1.0 + 2.0 * x + 0.01 * np.sin(4 * x),
        dims=("x",),
        coords={"x": x},
    )
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={
            "c0": _ModelFitParameterSpec(value=0.5),
            "c1": _ModelFitParameterSpec(value=1.5),
        },
        method="leastsq",
        parameter="c1",
        output="value_valid_stderr",
    )
    reserved_names = {
        "parameter_fit",
        "fit_parameter_values",
        "fit_parameter_stderr",
    }

    expected = operation.apply(data)
    code = operation.replay_code(
        "fit_data",
        output_name="parameter_values",
        reserved_names=reserved_names,
    )
    sentinel = object()
    namespace = _exec_generated_code(
        code,
        {
            "fit_data": data,
            "era": erlab.analysis,
            "xr": xr,
            **dict.fromkeys(reserved_names, sentinel),
        },
    )

    xr.testing.assert_identical(namespace["parameter_values"], expected)
    assert all(namespace[name] is sentinel for name in reserved_names)


@pytest.mark.parametrize("option_names", [False, True])
def test_model_fit_operation_replays_bound_uncertainty_and_valid_values(
    option_names,
) -> None:
    x = np.linspace(-1.0, 1.0, 21)
    y = np.arange(3)
    data = xr.DataArray(
        np.stack(
            tuple(
                1.0 + index + (2.0 + index) * x + 0.01 * np.sin(4 * x + index)
                for index in y
            )
        ),
        dims=("y", "x"),
        coords={"y": y, "x": x},
    )
    uncertainty = xr.DataArray(
        0.1 + 0.01 * np.arange(data.size).reshape(data.shape),
        dims=data.dims,
        coords=data.coords,
    )
    x_slice = slice(-0.8, 0.8)
    y_slice = slice(0, 2)
    fit_data = data.sel(x=x_slice).isel(y=y_slice)
    sel = {"x": x_slice}
    isel = {"y": y_slice}
    if option_names:
        uncertainty = uncertainty.expand_dims(method=[1, 2], drop=[0, 1])
        sel["method"] = 1
        isel["drop"] = 0
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={
            "c0": _ModelFitParameterSpec(value=(0.5, 1.5)),
            "c1": _ModelFitParameterSpec(value=(1.5, 2.5)),
        },
        method="leastsq",
        parameter="c1",
        output="value_valid_stderr",
        broadcast_dim="y",
        weighting="uncertainty",
        scale_covar=False,
        uncertainty_sel=sel,
        uncertainty_isel=isel,
    )

    expected = operation.apply_with_inputs(
        fit_data,
        {"uncertainty": uncertainty},
    )
    with pytest.raises(ValueError, match="require a bound uncertainty input"):
        operation.apply(fit_data)
    with pytest.raises(NotImplementedError):
        operation.expression_code("fit_data")
    assert operation.input_slots() == ("uncertainty",)
    assert expected.name == "c1_values"
    assert np.isfinite(expected.values).all()

    payload = operation.model_dump(mode="json")
    reparsed = parse_tool_provenance_operation(payload)
    assert reparsed == operation

    reserved_names = {
        "parameter_fit",
        "fit_parameter_values",
        "fit_parameter_stderr",
    }
    code = operation.replay_code(
        "fit_data",
        output_name="parameter_values",
        bound_inputs={"uncertainty": "uncertainty"},
        reserved_names=reserved_names,
    )
    sentinel = object()
    namespace = _exec_generated_code(
        code,
        {
            "fit_data": fit_data,
            "uncertainty": uncertainty,
            "era": erlab.analysis,
            "xr": xr,
            **dict.fromkeys(reserved_names, sentinel),
        },
    )
    xr.testing.assert_identical(namespace["parameter_values"], expected)
    assert all(namespace[name] is sentinel for name in reserved_names)


def test_model_fit_operation_omits_only_installed_default_constraints() -> None:
    kwargs = {
        "npeaks": 2,
        "peak_shapes": "voigt voigt",
        "fd": False,
        "background": "none",
        "convolve": False,
    }
    model = erlab.analysis.fit.models.MultiPeakModel(**kwargs)
    parameters = {
        name: _ModelFitParameterSpec(expr=param.expr)
        if param.expr
        else _ModelFitParameterSpec(value=param.value)
        for name, param in model.make_params().items()
    }
    operation = ModelFitOperation(
        fit_dim="x",
        model="MultiPeakModel",
        model_kwargs=kwargs,
        parameters=parameters,
        method="leastsq",
        parameter="p0_sigma",
    )

    assert (
        provenance_operation_code_trust_entries(operation, location_prefix="fit") == ()
    )
    parameters["p1_sigma"] = _ModelFitParameterSpec(expr="2 * p0_sigma")
    edited = operation.model_copy(update={"parameters": parameters})
    entries = provenance_operation_code_trust_entries(edited, location_prefix="fit")

    assert [(entry.location, entry.code) for entry in entries] == [
        ("fit/parameters/p1_sigma", "2 * p0_sigma")
    ]


def test_deferred_fit_runs_approved_constraints_in_the_worker(monkeypatch) -> None:
    import lmfit

    x = np.linspace(-1.0, 1.0, 21)
    curves = xr.DataArray(
        np.array([[1], [3]]) * (1 + 2 * x),
        dims=("row", "x"),
        coords={"x": x},
    ).chunk(row=1)
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={"c0": {"value": 1.0}, "c1": {"expr": "2 * c0"}},
        method="leastsq",
        parameter="c1",
    )
    entries = provenance_operation_code_trust_entries(
        operation, location_prefix="operation"
    )
    slopes = operation.apply(curves, authorization=_authorize_execution(entries))
    assert slopes.chunks is not None

    def local_fit(*_args, **_kwargs):
        pytest.fail("A deferred model with stored expressions ran in the caller")

    monkeypatch.setattr(lmfit.Model, "fit", local_fit)
    np.testing.assert_allclose(slopes.compute(scheduler="synchronous"), [2, 6])


def test_model_fit_operation_replays_fixed_and_expression_parameters() -> None:
    x = np.linspace(-1.0, 1.0, 21)
    data = xr.DataArray(
        1.0 + 4.0 * x + 2.0 * x**2,
        dims=("x",),
        coords={"x": x},
    )
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 2},
        parameters={
            "c0": _ModelFitParameterSpec(value=1.0, vary=False),
            "c1": _ModelFitParameterSpec(expr="2 * c2"),
            "c2": _ModelFitParameterSpec(value=1.0),
        },
        method="leastsq",
        parameter="c2",
    )

    entries = provenance_operation_code_trust_entries(
        operation,
        location_prefix="operation",
    )
    with pytest.raises(PermissionError, match="not authorized"):
        operation.apply(data)
    authorization = _authorize_execution(entries)
    expected = operation.apply(data, authorization=authorization)
    np.testing.assert_allclose(expected, 2.0)
    weighted = operation.model_copy(update={"weighting": "uncertainty"})
    uncertainty = xr.ones_like(data)
    with pytest.raises(PermissionError, match="not authorized"):
        weighted.evaluate({"data": data, "uncertainty": uncertainty})
    with pytest.raises(PermissionError, match="not authorized"):
        weighted.apply_with_inputs(data, {"uncertainty": uncertainty})
    weighted_result = weighted.apply_with_inputs(
        data, {"uncertainty": uncertainty}, authorization=authorization
    )
    xr.testing.assert_identical(weighted_result, expected)
    copied = weighted.replay_code(
        "scan", bound_inputs={"uncertainty": "sigma"}, output_name="fitted"
    )
    namespace = _exec_generated_code(
        copied, {"scan": data, "sigma": uncertainty, "era": erlab.analysis}
    )
    xr.testing.assert_identical(namespace["fitted"], expected)

    spec = full_data(operation)
    entries = provenance_code_trust_entries(
        spec,
        location_prefix="nodes/0/provenance",
    )
    assert provenance_requires_code_trust(spec)
    assert not can_reload_without_trust(spec)
    assert len(entries) == 1
    assert entries[0].feature == ("erlab.provenance.model-fit-parameter-expression")
    assert entries == provenance_code_trust_entries(
        spec,
        location_prefix="nodes/0/provenance",
        include_inputs=False,
    )
    assert entries[0].code == "2 * c2"
    assert entries[0].context["parameter"] == "c1"

    fit = recipe(
        ReplayStep(operation=operation),
        start_label="Fit scan",
        active_name=operation.preferred_replay_output_name(),
        script_inputs=(ScriptInput(name="data"),),
        primary_input="data",
    )
    for trusted in (False, True):
        with pytest.raises(ReplayGraphError, match="not trusted"):
            _replay(fit, external_inputs={"data": data}, trusted_user_code=trusted)

    xr.testing.assert_identical(
        replay_script_provenance(fit, {"data": data}, authorize=_authorize_execution),
        expected,
    )

    code = f"derived = {operation.expression_code('data')}"
    namespace = _exec_generated_code(
        code,
        {"data": data, "era": erlab.analysis},
    )
    xr.testing.assert_identical(namespace["derived"], expected)

    stderr_operation = operation.model_copy(
        update={"parameter": "c0", "output": "stderr"}
    )
    stderr = stderr_operation.apply(data, authorization=authorization)
    assert stderr.name == "c0_stderr"
    assert np.isnan(stderr.item())

    stderr_code = f"derived = {stderr_operation.expression_code('data')}"
    stderr_namespace = _exec_generated_code(
        stderr_code,
        {"data": data, "era": erlab.analysis},
    )
    xr.testing.assert_identical(stderr_namespace["derived"], stderr)


@pytest.mark.parametrize(
    ("parameter", "message"),
    [
        ({"expr": " "}, "expressions must not be empty"),
        ({"value": 1.0, "expr": "c0"}, "cannot define values or bounds"),
        ({"vary": False, "expr": "c0"}, "cannot define vary=False"),
        ({}, "must define a value or expression"),
        ({"value": ()}, "arrays must not be empty"),
        ({"value": np.nan}, "must not contain NaN"),
        ({"value": np.inf}, "values must be finite"),
        (
            {"value": (1.0, 2.0), "minimum": (0.0,)},
            "arrays must have equal lengths",
        ),
    ],
)
def test_model_fit_parameter_spec_rejects_invalid_state(
    parameter: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ModelFitParameterSpec.model_validate(parameter)


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"fit_dim": ""}, ValueError, "dimension must not be empty"),
        ({"broadcast_dim": "x"}, ValueError, "dimensions must differ"),
        ({"method": " "}, ValueError, "method must not be empty"),
        ({"max_nfev": 0}, ValueError, "greater than 0"),
        ({"max_nfev": -1}, ValueError, "greater than 0"),
        ({"parameter": ""}, ValueError, "output parameter must not be empty"),
        ({"parameters": {}}, ValueError, "parameters must not be empty"),
        (
            {"parameters": {"": _ModelFitParameterSpec(value=1.0)}},
            ValueError,
            "parameter names must not be empty",
        ),
        (
            {"model_kwargs": {1: 1}},
            TypeError,
            "constructor kwargs must use string keys",
        ),
        (
            {"uncertainty_sel": {"x": slice(-0.5, 0.5)}},
            ValueError,
            "Unweighted model fits cannot define uncertainty selections",
        ),
    ],
)
def test_model_fit_operation_rejects_invalid_state(
    overrides: dict[str, object], error: type[Exception], message: str
) -> None:
    arguments: dict[str, object] = {
        "fit_dim": "x",
        "model": "PolynomialModel",
        "model_kwargs": {"degree": 1},
        "parameters": {"c1": _ModelFitParameterSpec(value=1.0)},
        "method": "leastsq",
        "parameter": "c1",
    }
    arguments.update(overrides)

    with pytest.raises(error, match=message):
        ModelFitOperation.model_validate(arguments)


def test_model_fit_operation_rejects_ambiguous_parameter_shapes() -> None:
    parameters = {
        "c0": _ModelFitParameterSpec(value=(0.0, 1.0)),
        "c1": _ModelFitParameterSpec(value=1.0),
    }
    with pytest.raises(ValueError, match="broadcast dimension"):
        ModelFitOperation(
            fit_dim="x",
            model="PolynomialModel",
            model_kwargs={"degree": 1},
            parameters=parameters,
            method="leastsq",
            parameter="c1",
        )
    with pytest.raises(ValueError, match="Unsupported model-fit model"):
        ModelFitOperation(
            fit_dim="x",
            model="CustomModel",
            parameters={"c1": _ModelFitParameterSpec(value=1.0)},
            method="leastsq",
            parameter="c1",
        )

    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters=parameters,
        method="leastsq",
        parameter="c1",
        broadcast_dim="y",
    )
    data = xr.DataArray(
        np.ones((3, 5)),
        dims=("y", "x"),
        coords={"y": [0, 1, 2], "x": np.arange(5)},
    )
    with pytest.raises(ValueError, match="does not match dimension"):
        operation.apply(data)

    data_without_broadcast_dim = xr.DataArray(
        np.ones(5),
        dims=("x",),
        coords={"x": np.arange(5)},
    )
    with pytest.raises(ValueError, match="was not found in data"):
        operation.apply(data_without_broadcast_dim)

    data_without_fit_dim = xr.DataArray(
        np.ones(2),
        dims=("y",),
        coords={"y": np.arange(2)},
    )
    with pytest.raises(ValueError, match="was not found in data"):
        operation.apply(data_without_fit_dim)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("future", ["annotations", "barry_as_FLUFL"])
def test_selected_python_modules_reject_incompatible_future_imports(
    reverse, future
) -> None:
    source = xr.DataArray([1.0, 2.0])
    offsets = xr.DataArray([100.0, 200.0])
    annotation = selected_steps_spec(
        (
            ReplayStep(
                operation=ScriptCodeOperation(
                    label="Read the annotation",
                    code=(
                        "def normalize(values: data):\n"
                        "    return values\n"
                        "prepared = normalize.__annotations__['values'] + 1"
                    ),
                )
            ),
        ),
        input_name="data",
        output_name="prepared",
    )
    postponed = selected_steps_spec(
        (
            ReplayStep(
                operation=ScriptCodeOperation(
                    label="Prepare the correction",
                    code=(f"from __future__ import {future}\ncorrection = offsets * 0"),
                )
            ),
        ),
        input_name="offsets",
        output_name="correction",
    )
    scopes = (
        SelectedProvenanceScope(annotation, {}),
        SelectedProvenanceScope(postponed, {}),
    )
    for scope, output_name, expected in zip(
        scopes, ("prepared", "correction"), (source + 1, offsets * 0), strict=True
    ):
        code = selected_provenance_code((scope,))
        namespace = {"data": source, "offsets": offsets}
        exec(compile(code, "<copied module>", "exec", dont_inherit=True), namespace)  # noqa: S102
        xr.testing.assert_identical(namespace[output_name], expected)

    if reverse:
        scopes = tuple(reversed(scopes))
    with pytest.raises(
        ReplayGraphError, match=f"incompatible future imports: {future}"
    ):
        selected_provenance_code(scopes)


@pytest.mark.parametrize("later_code", ["prepared = prepared", "prepared += 1"])
def test_python_module_future_flags_survive_graph_simplification(later_code) -> None:
    spec = script(
        ScriptCodeOperation(label="Continue the calculation", code=later_code),
        start_label="Prepare data",
        seed_code="from __future__ import annotations\nprepared = data + 1",
        active_name="prepared",
        script_inputs=(ScriptInput(name="data"),),
    )
    graph = compile_replay_graph(spec, display=True)

    with pytest.raises(
        ReplayGraphError, match="incompatible future imports: annotations"
    ):
        emit_replay_code(graph, output_name="prepared")


@pytest.mark.parametrize("future", ["annotations", "division"])
def test_compatible_python_modules_compose_with_structured_steps(future) -> None:
    source = xr.DataArray([1.0, 2.0])
    first = selected_steps_spec(
        (
            ReplayStep(
                operation=ScriptCodeOperation(
                    label="Prepare data",
                    code=(
                        f"from __future__ import {future}\n"
                        "def normalize(values: data):\n"
                        "    return values + 1\n"
                        "prepared = normalize(data)"
                    ),
                )
            ),
        ),
        input_name="data",
        output_name="prepared",
    )
    second = selected_steps_spec(
        (
            ReplayStep(
                operation=ScriptCodeOperation(
                    label="Continue the calculation",
                    code=(
                        (
                            "from __future__ import annotations\n"
                            if future == "annotations"
                            else ""
                        )
                        + "continued = prepared * 2"
                    ),
                )
            ),
        ),
        input_name="prepared",
        output_name="continued",
    )
    last = selected_steps_spec(
        (ReplayStep(operation=AssignAttrsOperation(attrs={"complete": True})),),
        input_name="continued",
        output_name="result",
    )
    code = selected_provenance_code(
        (
            SelectedProvenanceScope(first, {}),
            SelectedProvenanceScope(second, {"prepared": 0}),
            SelectedProvenanceScope(last, {"continued": 1}),
        )
    )
    namespace = {"data": source}
    exec(compile(code, "<copied module>", "exec", dont_inherit=True), namespace)  # noqa: S102

    xr.testing.assert_identical(
        namespace["result"], ((source + 1) * 2).assign_attrs(complete=True)
    )
    annotation = namespace["normalize"].__annotations__["values"]
    if future == "annotations":
        assert annotation == "data"
    else:
        xr.testing.assert_identical(annotation, source)


def test_untrusted_compiler_does_not_inherit_framework_future_flags() -> None:
    import __future__

    from erlab._provenance._code import _compile_untrusted_script_replay_code

    source = xr.DataArray([1.0, 2.0])
    compiled = _compile_untrusted_script_replay_code("derived = data + 1")
    namespace = {"data": source}
    exec(compiled, namespace)  # noqa: S102

    assert not compiled.co_flags & __future__.annotations.compiler_flag
    xr.testing.assert_identical(namespace["derived"], source + 1)


@pytest.mark.parametrize("kind", ["full_data", "script", "file"])
@pytest.mark.parametrize("reducer", ["mean", "sum"])
def test_released_display_restore_steps_normalize_to_physical_data(
    kind, reducer, tmp_path
) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 0.2, 1.0], "y": [0.0, 1.0]},
    )
    path = tmp_path / "nonuniform.nc"
    data.to_netcdf(path)
    operation = (
        {"op": "average", "dims": ["x_idx"]}
        if reducer == "mean"
        else {"op": "qsel_aggregate", "dims": ["x_idx"], "func": "sum"}
    )
    restore = {
        "op": "restore_nonuniform_dims",
        "dimension_mapping": {"x_idx": "x"},
    }
    if kind == "full_data":
        payload = {"kind": kind, "operations": [operation, restore]}
    else:
        base = (
            script(
                start_label="Use data",
                seed_code="derived = data",
                active_name="derived",
            )
            if kind == "script"
            else file_load(
                start_label="Load nonuniform data",
                seed_code=f"derived = xr.load_dataarray({str(path)!r})",
                file_load_source=_file_replay_source(path),
            )
        )
        payload = base.model_dump(mode="json")
        payload["steps"] = [{"operation": item} for item in (operation, restore)]
    spec = parse_tool_provenance_spec(payload)
    assert spec is not None
    assert spec.operations == (QSelAggregationOperation(dims=("x",), func=reducer),)
    assert "restore_nonuniform_dims" not in spec.model_dump_json()
    assert "x_idx" not in spec.model_dump_json()
    code = spec.display_code(parent_data=data)
    assert code is not None
    xr.testing.assert_identical(
        _exec_generated_code(code, {"data": data})["derived"],
        data.qsel.mean("x") if reducer == "mean" else data.qsel.sum("x"),
    )


def test_released_display_mapping_does_not_rename_unrelated_user_dimensions() -> None:
    spec = parse_tool_provenance_spec(
        {
            "kind": "full_data",
            "operations": [
                {"op": "qsel_aggregate", "dims": ["user_idx"], "func": "sum"},
                {"op": "restore_nonuniform_dims", "dimension_mapping": {"x_idx": "x"}},
            ],
        }
    )
    assert spec is not None
    assert spec.operations[0].dims == ("user_idx",)


@pytest.mark.parametrize("kind", ["full_data", "script"])
def test_released_display_mapping_stops_at_its_restore_step(kind) -> None:
    operations = [
        {"op": "assign_coords", "coord_name": "x_idx", "values": [0.0, 0.2, 1.0]},
        {"op": "restore_nonuniform_dims", "dimension_mapping": {"x_idx": "x"}},
        {
            "op": "assign_coord_1d",
            "coord_name": "user_index",
            "dim": "y",
            "values": [10, 11],
        },
        {"op": "rename_dims_coords", "mapping": {"y": "x_idx"}},
        {"op": "assign_coords", "coord_name": "x_idx", "values": [4.0, 5.0]},
    ]
    if kind == "full_data":
        payload = {"kind": kind, "operations": operations}
    else:
        payload = {
            "kind": "script",
            "start_label": "Use data",
            "seed_code": "derived = data",
            "active_name": "derived",
            "steps": [{"operation": item} for item in operations],
        }
    spec = parse_tool_provenance_spec(payload)
    assert spec is not None
    data = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 0.5, 2.0], "y": [0.0, 1.0]},
    )
    expected = (
        data.assign_coords(x=[0.0, 0.2, 1.0], user_index=("y", [10, 11]))
        .rename({"y": "x_idx"})
        .assign_coords(x_idx=[4.0, 5.0])
    )
    code = spec.display_code(parent_data=data)
    assert code is not None
    xr.testing.assert_identical(
        _exec_generated_code(code, {"data": data})["derived"], expected
    )


def test_stored_program_repeated_revision_shares_one_isolated_input() -> None:
    source = xr.DataArray([1, 2], attrs={"labels": ["initial"]})
    expected = xr.DataArray([9, 2], attrs={"labels": ["initial", "changed"]})
    program = script(
        ScriptCodeOperation(
            label="Edit input",
            code=(
                "left[0] = 9\n"
                "left.attrs['labels'].append('changed')\n"
                "left = left + 1\n"
                "derived = right"
            ),
        ),
        start_label="Run script",
        active_name="derived",
        script_inputs=tuple(
            ScriptInput(name=name, node_uid="entry", revision_id="revision")
            for name in ("left", "right")
        ),
    )
    restored = ToolProvenanceSpec.model_validate_json(program.model_dump_json())
    actual = replay_script_provenance(
        restored,
        {"left": source, "right": source},
        authorize=_authorize_execution,
    )
    xr.testing.assert_identical(actual, expected)
    graph = compile_replay_graph(restored, display=True)
    (source_key,) = graph.required_input_keys()
    code = emit_replay_code(
        graph,
        output_name="derived",
        input_name_overrides={source_key: "scan"},
    )
    namespace = {"scan": source.copy(deep=True)}
    exec(code, namespace)  # noqa: S102 - execute the exported program
    xr.testing.assert_identical(namespace["derived"], expected)
    original = xr.DataArray([1, 2], attrs={"labels": ["initial"]})
    xr.testing.assert_identical(source, original)
    xr.testing.assert_identical(namespace["scan"], original)

    # An explicit replacement can give each slot an independent caller value.
    second = source.copy(deep=True)
    xr.testing.assert_identical(
        replay_script_provenance(
            restored, {"left": source, "right": second}, authorize=_authorize_execution
        ),
        original,
    )
    independent = restored.model_copy(
        update={
            "script_inputs": (
                restored.script_inputs[0],
                restored.script_inputs[1].model_copy(
                    update={"revision_id": "different"}
                ),
            ),
        }
    )
    xr.testing.assert_identical(
        replay_script_provenance(
            independent,
            {"left": source, "right": source},
            authorize=_authorize_execution,
        ),
        original,
    )
