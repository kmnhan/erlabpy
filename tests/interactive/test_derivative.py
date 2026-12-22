import ast
import json
import tempfile
import typing
from collections.abc import Mapping

import numpy as np
import pyqtgraph as pg
import pytest
import xarray as xr
from pydantic import BaseModel, ValidationError
from qtpy import QtCore, QtWidgets

import erlab
from erlab._provenance._model import (
    ScriptInput,
    decode_provenance_value,
    encode_provenance_value,
    full_data,
    parse_tool_provenance_spec,
    script,
    selection,
)
from erlab._provenance._operations import (
    BoxcarFilterOperation,
    FillNaOperation,
    GaussianFilterOperation,
    ImageDerivativeOperation,
    IselOperation,
    QSelOperation,
    SelOperation,
    SortCoordOrderOperation,
    SqueezeOperation,
    TransposeOperation,
    UniformInterpolationOperation,
)
from erlab._provenance._replay import compile_replay_graph
from erlab.interactive.derivative import DerivativeTool, dtool
from erlab.interactive.imagetool._provenance._execution import (
    execute_replay_graph,
    script_provenance_replayable,
)


def _exec_generated_code(
    code: str, namespace: dict[str, typing.Any]
) -> dict[str, typing.Any]:
    output = dict(namespace)
    exec(code, output, output)  # noqa: S102
    return output


@pytest.mark.parametrize("method_idx", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("interpmode", ["interp", "nointerp"])
@pytest.mark.parametrize(
    ("smoothmode", "nsmooth"),
    [
        ("none", 1),
        ("gaussian", 1),
        ("gaussian", 3),
        ("boxcar", 1),
        ("boxcar", 3),
    ],
)
def test_dtool(qtbot, interpmode, smoothmode, nsmooth, method_idx) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)

    def check_generated_code(w: DerivativeTool) -> None:
        code = w.copy_code()
        namespace = _exec_generated_code(
            code,
            {
                "era": erlab.analysis,
                "data": data.copy(deep=True),
                "result": None,
            },
        )
        result = namespace["result"]
        assert isinstance(result, xr.DataArray)
        xr.testing.assert_identical(w.result, result)
        spec = w.current_provenance_spec()
        assert spec is not None
        assert all(
            operation.op != "script_code" or not getattr(operation, "visible", True)
            for operation in spec.operations
        )
        assert isinstance(spec.operations[-1], ImageDerivativeOperation)
        if interpmode == "interp":
            assert max(map(len, code.splitlines())) <= 88
            assert "processed_data = data\n" not in code
            assert (
                sum(
                    isinstance(operation, UniformInterpolationOperation)
                    for operation in spec.operations
                )
                == 1
            )

    win.interp_group.setChecked(interpmode == "interp")
    win.smooth_group.setChecked(smoothmode != "none")
    win.sn_spin.setValue(nsmooth)

    match smoothmode:
        case "gaussian":
            win.smooth_combo.setCurrentIndex(0)
        case "boxcar":
            win.smooth_combo.setCurrentIndex(1)

    win.tab_widget.setCurrentIndex(method_idx)
    if method_idx == 1:
        win.lapl_factor_spin.setValue(40)
    elif method_idx == 3:
        win.curv_factor_spin.setValue(40)

    check_generated_code(win)
    script_input = ScriptInput(
        name="data",
        source_spec=full_data().model_dump(mode="json"),
        provenance_spec=full_data().to_replay_spec().model_dump(mode="json"),
    )
    win.set_script_inputs(
        (script_input,),
        primary_input="data",
        auto_update=True,
        state="stale",
    )

    # Test save & restore
    with tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/tool_save.h5"
        win.to_file(filename)

        win_restored = erlab.interactive.utils.ToolWindow.from_file(filename)
        qtbot.addWidget(win_restored)
        assert isinstance(win_restored, DerivativeTool)

        assert win.tool_status == win_restored.tool_status
        assert str(win_restored.info_text) == str(win.info_text)
        assert win_restored.script_inputs == win.script_inputs
        assert win_restored.primary_input == "data"
        assert win_restored.source_auto_update is True
        assert win_restored.source_state == "stale"
        check_generated_code(win_restored)


def test_dtool_plot_appearance_roundtrip_and_image_refresh(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape((5, 5)),
        dims=("x", "y"),
        name="data",
    )
    win = DerivativeTool(data)
    qtbot.addWidget(win)

    expected_colormaps: list[tuple[np.ndarray, np.ndarray]] = []
    for index, (name, levels) in enumerate(
        (("plasma", (3.0, 18.0)), ("cividis", (4.0, 20.0)))
    ):
        histogram = win.hists[index]
        histogram.gradient.setColorMap(
            pg.colormap.get(name, source="matplotlib", skipCache=True)
        )
        histogram.gradient.sigGradientChangeFinished.emit(histogram.gradient)
        histogram.region.lines[0].sigDragged.emit(histogram.region.lines[0])
        histogram.setLevels(*levels)
        histogram.sigLevelChangeFinished.emit(histogram)
        expected_colormaps.append(
            histogram.gradient.colorMap().getStops(pg.ColorMap.BYTE)
        )

    restored = erlab.interactive.utils.ToolWindow.from_dataset(win.to_dataset())
    qtbot.addWidget(restored)
    assert isinstance(restored, DerivativeTool)
    for index, expected_levels in enumerate(((3.0, 18.0), (4.0, 20.0))):
        assert restored.hists[index].getLevels() == pytest.approx(expected_levels)
        actual_positions, actual_colors = (
            restored.hists[index].gradient.colorMap().getStops(pg.ColorMap.BYTE)
        )
        expected_positions, expected_colors = expected_colormaps[index]
        np.testing.assert_allclose(actual_positions, expected_positions)
        np.testing.assert_array_equal(actual_colors, expected_colors)

    restored.images[1].setImage(np.arange(100.0, 125.0).reshape(5, 5), autoLevels=True)
    qtbot.wait_until(
        lambda: restored.hists[1].getLevels() == pytest.approx((4.0, 20.0))
    )


@pytest.mark.parametrize(
    ("spin_name", "value"),
    [("hi_spin", 10.0), ("lo_spin", 15.0)],
)
def test_dtool_color_cutoffs_override_manual_result_levels(
    qtbot, spin_name: str, value: float
) -> None:
    y, x = np.mgrid[-2:3:5j, -3:4:7j]
    data = xr.DataArray(x**4 + y**2, dims=("y", "x"), name="data")
    win = DerivativeTool(data)
    qtbot.addWidget(win)

    histogram = win.hists[1]
    histogram.region.lines[0].sigDragged.emit(histogram.region.lines[0])
    histogram.setLevels(2.0, 8.0)
    histogram.sigLevelChangeFinished.emit(histogram)

    getattr(win, spin_name).setValue(value)
    expected = win.get_levels(win.result.values)
    qtbot.wait(10)

    assert histogram.getLevels() == pytest.approx(expected)
    assert win.images[1].getLevels() == pytest.approx(expected)
    view_state = json.loads(win.to_dataset().attrs["tool_view_state"])
    assert view_state["plots"]["result"]["levels"] is None


def test_dtool_smoothing_copy_code_uses_readable_steps(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)
    win.smooth_group.setChecked(True)

    code = win.copy_code()
    assert "\t" not in code
    assert "era.image.gaussian_filter(data" in code
    namespace = _exec_generated_code(
        code, {"era": erlab.analysis, "data": data.copy(deep=True)}
    )
    assert isinstance(namespace["result"], xr.DataArray)
    xr.testing.assert_identical(win.result, namespace["result"])

    win.sn_spin.setValue(2)
    code = win.copy_code()
    assert "\t" not in code
    assert code.count("era.image.gaussian_filter(") == 2
    assert "processed_data_2 = era.image.gaussian_filter(data" in code
    assert "processed_data = processed_data" not in code
    provenance = win.current_provenance_spec()
    assert provenance is not None
    assert (
        sum(
            isinstance(operation, GaussianFilterOperation)
            for operation in provenance.operations
        )
        == 2
    )
    namespace = _exec_generated_code(
        code, {"era": erlab.analysis, "data": data.copy(deep=True)}
    )
    assert isinstance(namespace["result"], xr.DataArray)
    xr.testing.assert_identical(win.result, namespace["result"])

    spec = script(
        *win._copy_provenance(primary_input="data"),
        start_label="Compute derivative output",
        seed_code="derived = data",
        active_name="result",
        script_inputs=(ScriptInput(name="data", label="Input"),),
    )
    assert script_provenance_replayable(spec)
    graph = compile_replay_graph(spec, external_inputs={"data": data.copy(deep=True)})
    result = execute_replay_graph(graph)
    xr.testing.assert_identical(win.result, result)

    win.smooth_combo.setCurrentIndex(1)
    win.sx_spin.setValue(3)
    win.sy_spin.setValue(3)
    provenance = win.current_provenance_spec()
    assert provenance is not None
    assert (
        sum(
            isinstance(operation, BoxcarFilterOperation)
            for operation in provenance.operations
        )
        == 2
    )


def test_dtool_interpolation_and_repeated_smoothing_use_semantic_names(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        name="data",
        coords={"x": np.linspace(0.1, 2.3, 5, dtype=np.float32)},
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)
    win.interp_group.setChecked(True)
    win.ny_spin.setValue(7)
    win.smooth_group.setChecked(True)
    win.sn_spin.setValue(2)

    code = win.copy_code()

    assigned_names = tuple(
        statement.targets[0].id
        for statement in ast.parse(code).body
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
    )
    assert assigned_names == (
        "processed_data",
        "processed_data_2",
        "processed_data_3",
        "result",
    )
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    assert isinstance(namespace["result"], xr.DataArray)
    xr.testing.assert_identical(win.result, namespace["result"])


def test_dtool_nan_input_records_fill_operation(qtbot, monkeypatch) -> None:
    values = np.arange(25, dtype=float).reshape(5, 5)
    values[0, 0] = np.nan
    data = xr.DataArray(
        values,
        dims=("x", "y"),
        name="data",
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.StandardButton.Ok,
    )
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)
    win.smooth_group.setChecked(False)
    xr.testing.assert_identical(win.tool_data, data)
    xr.testing.assert_identical(win.processed_data, data.fillna(0.0))
    assert np.isnan(data.values[0, 0])

    provenance = win.current_provenance_spec()
    assert provenance is not None
    fill_operation = next(
        operation
        for operation in provenance.operations
        if isinstance(operation, FillNaOperation)
    )
    assert fill_operation.derivation_label() == "Fill missing values with 0.0"
    xr.testing.assert_identical(
        fill_operation.apply(data),
        data.fillna(0.0),
    )

    namespace = _exec_generated_code(
        win.copy_code(),
        {"data": data.copy(deep=True)},
    )
    generated = namespace["result"]
    assert isinstance(generated, xr.DataArray)
    xr.testing.assert_identical(generated, win.result)

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *_: pytest.fail("Restoring a tool must not prompt for NaNs again"),
    )
    restored = erlab.interactive.utils.ToolWindow.from_dataset(win.to_dataset())
    qtbot.addWidget(restored)
    assert isinstance(restored, DerivativeTool)
    xr.testing.assert_identical(restored.tool_data, data)
    xr.testing.assert_identical(restored.processed_data, data.fillna(0.0))
    assert restored.data_has_nan is True
    restored_provenance = restored.current_provenance_spec()
    assert restored_provenance is not None
    assert any(
        isinstance(operation, FillNaOperation)
        for operation in restored_provenance.operations
    )
    restored_namespace = _exec_generated_code(
        restored.copy_code(),
        {"data": data.copy(deep=True)},
    )
    restored_result = restored_namespace["result"]
    assert isinstance(restored_result, xr.DataArray)
    xr.testing.assert_identical(restored_result, restored.result)


@pytest.mark.parametrize(("keep_attrs", "name"), [(True, "data"), (False, "xr")])
def test_dtool_minimum_gradient_keeps_preview_options(qtbot, keep_attrs, name):
    data = xr.DataArray(
        np.arange(35.0).reshape(5, 7) ** 2,
        dims=("x", "y"),
        name="counts",
        attrs={"sample": "A"},
    )
    with xr.set_options(keep_attrs=keep_attrs):
        win = DerivativeTool(data, data_name=name)
        qtbot.addWidget(win)
        win.smooth_group.setChecked(False)
        win.tab_widget.setCurrentIndex(4)
        expected = erlab.analysis.image.minimum_gradient(data)
    with xr.set_options(keep_attrs=not keep_attrs):
        preview = win._graph_preview()
        assert preview.settings.as_dict()["keep_attrs"] is keep_attrs
        xr.testing.assert_identical(preview.data, expected)
        code = win.copy_code()
        namespace = _exec_generated_code(code, {name: data})
        assert code.count("import xarray as xr") == 1
        xr.testing.assert_identical(namespace["result"], expected)
        restored = erlab.interactive.utils.ToolWindow.from_dataset(win.to_dataset())
        qtbot.addWidget(restored)
        xr.testing.assert_identical(restored.result, expected)
        assert xr.get_options()["keep_attrs"] is not keep_attrs


def test_dtool_deferred_restore_delays_result_recompute(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(35.0).reshape(5, 7),
        dims=("x", "y"),
        coords={"x": np.arange(5) + 20, "y": np.arange(7) + 55},
        name="data",
    )
    win: DerivativeTool = dtool(data, data_name="derivative_input", execute=False)
    qtbot.addWidget(win)
    win.tab_widget.setCurrentIndex(1)
    expected = win.result.copy(deep=True)
    saved = win.to_dataset()
    calls: list[DerivativeTool] = []
    original = DerivativeTool._update_result_now

    def _tracked_update_result_now(self: DerivativeTool) -> None:
        calls.append(self)
        original(self)

    monkeypatch.setattr(
        DerivativeTool, "_update_result_now", _tracked_update_result_now
    )
    monkeypatch.setattr(
        erlab.interactive.utils.varname,
        "argname",
        lambda *_args, **_kwargs: pytest.fail(
            "deferred dtool restore should not inspect the caller frame"
        ),
    )

    restored = erlab.interactive.utils.ToolWindow.from_dataset(
        saved,
        _defer_restore_work=True,
    )
    qtbot.addWidget(restored)
    assert isinstance(restored, DerivativeTool)
    metadata = restored.current_provenance_spec(flush_deferred_restore=False)
    assert metadata is not None
    assert metadata.operations == win.current_provenance_spec().operations
    assert calls == []
    assert restored.data_name == "derivative_input"

    xr.testing.assert_identical(restored._graph_preview().data, expected)
    xr.testing.assert_identical(restored.result, expected)
    restored.show()
    lower, upper = restored.plots[0].getViewBox().viewRange()[0]
    assert lower <= 55 < 61 <= upper
    assert calls == [restored]


def test_dtool_copy_code_replays_script_input_provenance(qtbot) -> None:
    data = xr.DataArray(
        np.arange(49).reshape((7, 7)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    source = selection(IselOperation(kwargs={"y": slice(1, 6)}))
    source_data = source.apply(data)
    win: DerivativeTool = dtool(source_data, execute=False)
    qtbot.addWidget(win)
    win.set_script_inputs(
        (
            ScriptInput(
                name="data",
                provenance_spec=source.to_replay_spec().model_dump(mode="json"),
            ),
        ),
        primary_input="data",
    )

    code = win.copy_code()

    assert "x=slice" not in code
    assert "y=slice" in code
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    result = namespace["result"]
    assert isinstance(result, xr.DataArray)
    xr.testing.assert_identical(win.result, result)


def test_dtool_update_inputs_preserves_state(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    new_data = xr.DataArray(
        np.arange(25, 50).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)

    win.interp_group.setChecked(True)
    win.nx_spin.setValue(7)
    win.ny_spin.setValue(9)
    win.smooth_group.setChecked(True)
    win.smooth_combo.setCurrentIndex(1)
    win.sx_spin.setValue(2)
    win.sy_spin.setValue(3)
    win.sn_spin.setValue(2)
    win.tab_widget.setCurrentIndex(3)
    win.curv_a0_spin.setValue(1.5)
    win.curv_factor_spin.setValue(12.0)

    status = win.tool_status
    win.update_inputs({"data": new_data})

    assert win.tool_status == status
    xr.testing.assert_identical(win.tool_data, new_data)
    assert win.result.shape == win.processed_data.shape


def test_dtool_updates_fill_and_preserves_derivative_axis(qtbot):
    scan = xr.DataArray(
        np.arange(35.0).reshape(5, 7) ** 2, dims=("y", "x"), name="counts"
    )
    win = DerivativeTool(scan, data_name="scan")
    qtbot.addWidget(win)
    win.smooth_group.setChecked(True)
    win.smooth_combo.setCurrentIndex(1)
    win.sx_spin.setValue(3)
    win.sy_spin.setValue(1)
    win.sn_spin.setValue(2)
    updated = scan.T.copy(deep=True)
    updated[1, 2] = np.nan

    for data in (updated, scan):
        win.update_inputs({"data": data})
        xr.testing.assert_identical(win.tool_data, data)
        assert win.tool_status.mode_kwargs["coord"] == "x"
        assert win.data_has_nan == (data is updated)
        processed = data.fillna(0.0)
        for _ in range(2):
            processed = erlab.analysis.image.boxcar_filter(
                processed, size={data.dims[1]: 3}
            )
        expected = erlab.analysis.image.diffn(processed, coord="x", order=2)
        xr.testing.assert_identical(win.processed_data, processed)
        xr.testing.assert_identical(win.result, expected)
        steps = win._copy_provenance()
        assert sum(isinstance(step, FillNaOperation) for step in steps) == int(
            data is updated
        )
        code = win.copy_code()
        replayed = _exec_generated_code(code, {"scan": data})["result"]
        xr.testing.assert_identical(replayed, expected)
        output = win.output_imagetool_data(win.Output.RESULT)
        xr.testing.assert_identical(output, expected.T)

    cached = win.processed_data
    win.tab_widget.setCurrentIndex(2)
    assert np.shares_memory(win.processed_data.values, cached.values)
    assert win.tool_status.mode_kwargs["along"] == "x"


def test_dtool_failed_derivative_keeps_both_previews(qtbot):
    data = xr.DataArray(np.arange(35.0).reshape(5, 7) ** 2, dims=("y", "x"))
    win = DerivativeTool(data, data_name="data")
    qtbot.addWidget(win)
    win.smooth_group.setChecked(False)
    left, right = win.processed_data, win.result
    code = win.copy_code()
    incomplete = data.isel(x=slice(0, 1))
    with pytest.raises((ValueError, IndexError)):
        win.update_inputs({"data": incomplete})
    xr.testing.assert_identical(win.tool_data, data)
    xr.testing.assert_identical(win.processed_data, left)
    xr.testing.assert_identical(win.result, right)
    assert win.copy_code() == code
    replayed = _exec_generated_code(code, {"data": data, "era": erlab.analysis})
    xr.testing.assert_identical(replayed["result"], right)


def test_dtool_undo_redo_state_change(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)
    initial = win.tool_status

    win.nx_spin.setValue(initial.nx_value + 2)

    assert win._flush_pending_history_write()
    assert win.undoable
    assert win.tool_status.nx_value == initial.nx_value + 2

    win.undo()
    assert win.tool_status == initial
    assert win.redoable

    win.redo()
    assert win.tool_status.nx_value == initial.nx_value + 2


def test_dtool_open_itool_uses_output_launcher(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)

    win.open_itool()
    output = win._itool
    qtbot.addWidget(output)
    assert win._output_imagetool_target(DerivativeTool.Output.RESULT) is output
    xr.testing.assert_identical(output.slicer_area.displayed_data, win.result.T)
    win.tab_widget.setCurrentIndex(1)
    win.open_itool()
    assert win._itool is output
    xr.testing.assert_identical(output.slicer_area.displayed_data, win.result.T)


def test_dtool_output_imagetool_provenance_transposes_result(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)

    xr.testing.assert_identical(
        win.output_imagetool_data(DerivativeTool.Output.RESULT),
        win.result.T,
    )

    spec = win.output_imagetool_provenance(DerivativeTool.Output.RESULT, win.result.T)

    assert spec is not None
    code = spec.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    result = namespace["result"]
    assert isinstance(result, xr.DataArray)
    xr.testing.assert_identical(result, win.result.T)


def test_dtool_input_update_marks_unavailable_for_incompatible_data(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)

    source_spec = selection(TransposeOperation())
    script_input = ScriptInput(
        name="data",
        source_spec=source_spec.model_dump(mode="json"),
    )
    win.set_script_inputs(
        (script_input,),
        primary_input="data",
        auto_update=True,
    )

    parent_data = xr.DataArray(
        np.arange(125).reshape((5, 5, 5)),
        dims=("x", "y", "z"),
        coords={"x": np.arange(5), "y": np.arange(5), "z": np.arange(5)},
        name="data",
    )
    win._set_input_resolver(
        lambda: ({"data": source_spec.apply(parent_data)}, (script_input,))
    )
    win.handle_input_sources_replaced()

    assert win.source_state == "unavailable"
    xr.testing.assert_identical(win.tool_data, data)


def test_dtool_full_data_input_update_marks_unavailable_for_incompatible_data(
    qtbot,
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)

    script_input = ScriptInput(
        name="data",
        source_spec=full_data().model_dump(mode="json"),
    )
    win.set_script_inputs(
        (script_input,),
        primary_input="data",
        auto_update=False,
    )

    parent_data = xr.DataArray(np.arange(5), dims=("x",), name="data")
    win._set_input_resolver(lambda: ({"data": parent_data}, (script_input,)))
    win.handle_input_sources_replaced()

    assert win.source_state == "unavailable"
    xr.testing.assert_identical(win.tool_data, data)


def test_dtool_restored_script_input_without_resolver_stays_stale(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)

    script_input = ScriptInput(
        name="data",
        source_spec=full_data().model_dump(mode="json"),
    )
    win.set_script_inputs(
        (script_input,),
        primary_input="data",
        auto_update=True,
        state="stale",
    )

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/tool_save.h5"
        win.to_file(filename)

        win_restored = erlab.interactive.utils.ToolWindow.from_file(filename)
        qtbot.addWidget(win_restored)
        assert isinstance(win_restored, DerivativeTool)
        assert win_restored.source_state == "stale"

        assert win_restored._update_from_input_source() is False
        assert win_restored.source_state == "stale"


def test_dtool_input_update_recovers_after_resolver_becomes_available(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    updated = xr.DataArray(
        np.arange(25, 50).reshape((5, 5)), dims=["x", "y"], name="data"
    ).astype(np.float64)
    win: DerivativeTool = dtool(data, execute=False)
    qtbot.addWidget(win)

    script_input = ScriptInput(
        name="data",
        source_spec=full_data().model_dump(mode="json"),
    )
    win.set_script_inputs(
        (script_input,),
        primary_input="data",
        auto_update=True,
        state="stale",
    )

    available = False

    def resolver() -> tuple[dict[str, xr.DataArray], tuple[ScriptInput, ...]]:
        if not available:
            raise LookupError("Parent tool is temporarily unavailable")
        return {"data": updated}, (script_input,)

    win._set_input_resolver(resolver)

    assert win._update_from_input_source() is False
    assert win.source_state == "unavailable"

    available = True

    assert win._update_from_input_source() is True
    assert win.source_state == "fresh"
    xr.testing.assert_identical(win.tool_data, updated)


@pytest.mark.parametrize(
    ("state", "update_available"),
    [("fresh", False), ("stale", True), ("unavailable", False)],
)
def test_source_update_dialog_actions(qtbot, state, update_available) -> None:
    dialog = erlab.interactive.utils._ToolSourceUpdateDialog(
        None, state=state, auto_update=True
    )
    qtbot.addWidget(dialog)

    assert isinstance(dialog, erlab.interactive.utils.MessageDialog)
    assert dialog.text()
    assert dialog.informativeText()
    assert dialog.windowTitle() == "Automatic Updates"
    assert dialog.auto_update_check.isEnabled() is True
    assert dialog.save_button.isEnabled() is True
    assert dialog.update_button.isEnabled() is update_available
    assert dialog.update_button.isHidden() is not update_available
    assert dialog.update_requested is False

    dialog.save_button.click()
    assert dialog.result() == int(QtWidgets.QDialog.DialogCode.Accepted)
    assert dialog.update_requested is False


def test_source_update_dialog_update_now_requests_refresh(qtbot) -> None:
    dialog = erlab.interactive.utils._ToolSourceUpdateDialog(
        None, state="stale", auto_update=False
    )
    qtbot.addWidget(dialog)

    dialog.update_button.click()
    assert dialog.result() == int(QtWidgets.QDialog.DialogCode.Accepted)
    assert dialog.update_requested is True


def test_source_update_dialog_cancel_rejects(qtbot) -> None:
    dialog = erlab.interactive.utils._ToolSourceUpdateDialog(
        None, state="fresh", auto_update=False
    )
    qtbot.addWidget(dialog)

    dialog.cancel_button.click()
    assert dialog.result() == int(QtWidgets.QDialog.DialogCode.Rejected)


def test_tool_provenance_roundtrip_and_resolve_selection() -> None:
    encoded = encode_provenance_value(
        {
            "outer": {
                "sel": slice(0.5, 2.5),
                "items": (slice(1, 4, 2), [np.int64(3)], {"beta": np.float64(1.5)}),
            }
        }
    )

    decoded = decode_provenance_value(encoded)
    assert decoded == {
        "outer": {
            "sel": slice(0.5, 2.5),
            "items": (slice(1, 4, 2), [3], {"beta": 1.5}),
        }
    }

    parent = xr.DataArray(
        np.arange(24).reshape((3, 4, 2)),
        dims=("x", "y", "z"),
        coords={"x": [0.0, 1.0, 2.0], "y": [10.0, 11.0, 12.0, 13.0], "z": [5.0, 6.0]},
        name="data",
    )

    resolved_full = full_data().apply(parent)
    xr.testing.assert_identical(resolved_full, parent)

    resolved_qsel = selection(QSelOperation(kwargs={"x": 1.0, "x_width": 1.0}))
    xr.testing.assert_identical(
        resolved_qsel.apply(parent), parent.qsel(x=1.0, x_width=1.0)
    )

    resolved_selection = selection(
        IselOperation(kwargs={"x": slice(1, None), "z": 1}),
        SelOperation(kwargs={"y": slice(11.0, 12.0)}),
        SortCoordOrderOperation(),
        TransposeOperation(dims=("y", "x")),
    )
    xr.testing.assert_identical(
        resolved_selection.apply(parent),
        parent.isel({"x": slice(1, None), "z": 1})
        .sel({"y": slice(11.0, 12.0)})
        .transpose("y", "x"),
    )

    resolved_squeezed = selection(
        IselOperation(kwargs={"z": 0}),
        TransposeOperation(),
        SqueezeOperation(),
    )
    xr.testing.assert_identical(
        resolved_squeezed.apply(parent),
        parent.isel({"z": 0}).transpose("y", "x").squeeze(),
    )

    parent_nonuniform = xr.DataArray(
        np.arange(24).reshape((4, 3, 2)),
        dims=("alpha", "eV", "beta"),
        coords={
            "alpha": [0.0, 0.6, 1.7, 3.0],
            "eV": [-0.2, 0.0, 0.2],
            "beta": [1.0, 2.0],
        },
        name="data",
    )
    resolved_nonuniform = selection(
        QSelOperation(kwargs={"beta": 2.0}),
        IselOperation(kwargs={"alpha": slice(1, 3)}),
        SortCoordOrderOperation(),
    )
    xr.testing.assert_identical(
        resolved_nonuniform.apply(parent_nonuniform),
        parent_nonuniform.qsel(beta=2.0).isel({"alpha": slice(1, 3)}),
    )

    with pytest.raises(
        ValidationError,
        match="full_data', 'public_data', 'selection', 'script' or 'file",
    ):
        parse_tool_provenance_spec({"kind": "invalid"})

    with pytest.raises(ValidationError, match="Unknown provenance operation"):
        parse_tool_provenance_spec(
            {"kind": "selection", "operations": [{"op": "invalid"}]}
        )


def test_tool_window_script_input_helpers_and_failure_paths(qtbot) -> None:
    class _DummyState(BaseModel):
        value: int = 0

    class _DummyTool(erlab.interactive.utils.ToolWindow[_DummyState]):
        StateModel = _DummyState
        tool_name = "dummy"
        COPY_PROVENANCE: typing.ClassVar = (
            erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current dummy-tool input data",
                label="Compute dummy output",
                expression_method="_dummy_expression",
                assign="result",
            )
        )

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data
            self._value = 0
            self.fail_validate = False
            self.fail_update = False
            self.validate_calls = 0

        @property
        def tool_status(self) -> _DummyState:
            return _DummyState(value=self._value)

        @tool_status.setter
        def tool_status(self, status: _DummyState) -> None:
            self._value = status.value

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def validate_update_inputs(
            self, inputs: Mapping[str, xr.DataArray]
        ) -> Mapping[str, xr.DataArray]:
            self.validate_calls += 1
            if self.fail_validate:
                raise ValueError("invalid update")
            return super().validate_update_inputs(inputs)

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            if self.fail_update:
                raise RuntimeError("update failed")
            self._data = inputs["data"]

        def _dummy_expression(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del data
            return f"{primary_input or 'data'}.mean()"

    data = xr.DataArray(np.arange(9).reshape((3, 3)), dims=("x", "y"), name="data")
    updated = xr.DataArray(
        np.arange(9, 18).reshape((3, 3)), dims=("x", "y"), name="data"
    )
    tool = _DummyTool(data)
    qtbot.addWidget(tool)

    original = QtWidgets.QLabel("original")
    replacement = QtWidgets.QLabel("replacement")
    tool.setCentralWidget(original)
    assert tool.centralWidget() is original
    tool.setCentralWidget(tool._tool_root_widget)
    assert tool.centralWidget() is tool._tool_root_widget
    assert tool._tool_content_widget is None
    QtWidgets.QApplication.sendPostedEvents(original, QtCore.QEvent.Type.DeferredDelete)
    assert not erlab.interactive.utils.qt_is_valid(original)
    tool.setCentralWidget(replacement)
    tool.setCentralWidget(replacement)
    assert tool.centralWidget() is replacement

    source_spec = selection(IselOperation(kwargs={"x": slice(0, 2)}))
    script_input = ScriptInput(
        name="data",
        source_spec=source_spec.model_dump(mode="json"),
        provenance_spec=source_spec.to_replay_spec().model_dump(mode="json"),
    )
    tool.set_script_inputs(
        (script_input,),
        primary_input="data",
        auto_update=True,
        state="stale",
    )
    assert tool.script_inputs
    assert tool.source_status_text == "Update Available"
    assert "Automatic updates are enabled." in tool._source_status_button.toolTip()
    copied_input = tool.script_inputs[0]
    with pytest.raises(ValidationError, match="Instance is frozen"):
        copied_input.name = "changed"
    assert tool.script_inputs == (script_input,)
    assert tool.primary_input == "data"

    tool._set_source_state("unavailable")
    assert tool.source_status_text == "Update Unavailable"
    assert "cannot update from the current data" in tool._source_status_button.toolTip()

    tool._set_source_state("fresh")
    assert tool.source_status_text == "Automatic Updates Enabled"
    assert not tool._source_status_bar.isHidden()
    assert "configure automatic updates" in tool._source_status_button.toolTip()

    tool._set_source_auto_update(False)
    assert tool.source_status_text == ""
    assert tool._source_status_bar.isHidden()

    with pytest.raises(ValueError, match="fixed"):
        tool.set_script_inputs((), primary_input=None)

    tool._set_input_resolver(lambda: ({"data": updated}, (script_input,)))
    tool.fail_validate = True
    assert tool._update_from_input_source() is False
    assert tool.source_state == "unavailable"
    tool.fail_validate = False

    tool.fail_update = True
    assert tool._update_from_input_source() is False
    assert tool.source_state == "unavailable"
    tool.fail_update = False

    assert tool._update_from_input_source() is True
    assert tool.source_state == "fresh"
    xr.testing.assert_identical(tool.tool_data, updated)

    tool._set_source_auto_update(False)
    tool._set_input_resolver(lambda: ({"data": updated * 2}, (script_input,)))
    tool.handle_input_sources_replaced()
    assert tool.source_state == "stale"

    tool._set_source_auto_update(True)
    tool._set_input_resolver(lambda: ({"data": updated}, (script_input,)))
    validate_calls = tool.validate_calls
    tool.fail_validate = True
    tool.handle_input_sources_replaced()
    assert tool.validate_calls == validate_calls + 1
    assert tool.source_state == "unavailable"
    tool.fail_validate = False

    tool.fail_update = True
    tool.handle_input_sources_replaced()
    assert tool.source_state == "unavailable"
    tool.fail_update = False

    tool._set_input_resolver(lambda: ({"wrong": updated}, (script_input,)))
    tool.handle_input_sources_replaced()
    assert tool.source_state == "unavailable"


def test_tool_copy_code_uses_current_script_input(qtbot) -> None:
    class _DummyState(BaseModel):
        value: int = 0

    class _DummyTool(erlab.interactive.utils.ToolWindow[_DummyState]):
        StateModel = _DummyState
        tool_name = "dummy"
        COPY_PROVENANCE: typing.ClassVar = (
            erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current dummy-tool input data",
                label="Compute dummy output",
                expression_method="_dummy_expression",
                assign="result",
            )
        )

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data

        @property
        def tool_status(self) -> _DummyState:
            return _DummyState()

        @tool_status.setter
        def tool_status(self, status: _DummyState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def _dummy_expression(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del data
            return f"{primary_input or 'data'}.mean()"

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

    data = xr.DataArray(np.arange(9).reshape((3, 3)), dims=("x", "y"), name="data")
    selected = data.isel(x=slice(0, 2))
    parent = erlab.interactive.itool(selected, execute=False, manager=False)
    assert isinstance(parent, erlab.interactive.imagetool.ImageTool)
    qtbot.addWidget(parent)
    parent.set_provenance_spec(
        selection(IselOperation(kwargs={"x": slice(0, 2)})).to_replay_spec()
    )

    tool = _DummyTool(selected)
    qtbot.addWidget(tool)
    tool.set_script_inputs(
        (ScriptInput(name="data"),),
        primary_input="data",
    )
    parent.slicer_area.add_tool_window(tool, transfer_to_manager=False)

    code = tool.copy_code()
    assert ".isel(" in code
    namespace = _exec_generated_code(
        code,
        {"data": data.copy(deep=True)},
    )
    result = namespace["result"]
    assert isinstance(result, xr.DataArray)
    xr.testing.assert_identical(result, selected.mean())

    multi_input_tool = _DummyTool(data)
    qtbot.addWidget(multi_input_tool)
    multi_input_tool.set_script_inputs(
        (ScriptInput(name="data"), ScriptInput(name="right")),
        primary_input="data",
    )
    with pytest.raises(ValueError, match="must declare one input"):
        parent.slicer_area.add_tool_window(
            multi_input_tool,
            transfer_to_manager=False,
        )
    assert multi_input_tool._input_resolver is None


def test_tool_input_provenance_snapshot_tracks_applied_refreshes(qtbot) -> None:
    class _DummyState(BaseModel):
        value: int = 0

    class _DummyTool(erlab.interactive.utils.ToolWindow[_DummyState]):
        StateModel = _DummyState
        tool_name = "dummy"
        COPY_PROVENANCE: typing.ClassVar = (
            erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current dummy-tool input data",
                label="Compute dummy output",
                expression_method="_dummy_expression",
                assign="result",
            )
        )

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data

        @property
        def tool_status(self) -> _DummyState:
            return _DummyState()

        @tool_status.setter
        def tool_status(self, status: _DummyState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def _dummy_expression(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del data
            return f"{primary_input or 'data'}.mean()"

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

    data = xr.DataArray(np.arange(16).reshape((4, 4)), dims=("x", "y"), name="data")
    parent_provenance = {"spec": selection(IselOperation(kwargs={"x": slice(0, 2)}))}

    tool = _DummyTool(data.isel(x=slice(0, 2)))
    qtbot.addWidget(tool)
    script_input = ScriptInput(
        name="data",
        provenance_spec=parent_provenance["spec"]
        .to_replay_spec()
        .model_dump(mode="json"),
    )
    tool.set_script_inputs((script_input,), primary_input="data")

    initial_code = tool.copy_code()
    assert ".isel(" in initial_code
    initial_namespace = _exec_generated_code(
        initial_code,
        {"data": data.copy(deep=True)},
    )
    initial_result = initial_namespace["result"]
    assert isinstance(initial_result, xr.DataArray)
    xr.testing.assert_identical(initial_result, data.isel(x=slice(0, 2)).mean())

    parent_provenance["spec"] = selection(IselOperation(kwargs={"y": slice(0, 2)}))
    stale_code = tool.copy_code()
    assert "x=slice" in stale_code
    assert "y=slice" not in stale_code
    stale_namespace = _exec_generated_code(
        stale_code,
        {"data": data.copy(deep=True)},
    )
    stale_result = stale_namespace["result"]
    assert isinstance(stale_result, xr.DataArray)
    xr.testing.assert_identical(stale_result, data.isel(x=slice(0, 2)).mean())

    refreshed_input = script_input.model_copy(
        update={
            "provenance_spec": parent_provenance["spec"]
            .to_replay_spec()
            .model_dump(mode="json")
        }
    )
    assert tool._apply_inputs(
        {"data": data.isel(y=slice(0, 2))},
        (refreshed_input,),
    )

    refreshed_code = tool.copy_code()
    assert "x=slice" not in refreshed_code
    assert "y=slice" in refreshed_code
    refreshed_namespace = _exec_generated_code(
        refreshed_code,
        {"data": data.copy(deep=True)},
    )
    refreshed_result = refreshed_namespace["result"]
    assert isinstance(refreshed_result, xr.DataArray)
    xr.testing.assert_identical(refreshed_result, data.isel(y=slice(0, 2)).mean())


def test_tool_input_provenance_resyncs_when_resolver_refreshes_input(qtbot) -> None:
    class _DummyState(BaseModel):
        value: int = 0

    class _DummyTool(erlab.interactive.utils.ToolWindow[_DummyState]):
        StateModel = _DummyState
        tool_name = "dummy"
        COPY_PROVENANCE: typing.ClassVar = (
            erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current dummy-tool input data",
                label="Compute dummy output",
                expression_method="_dummy_expression",
                assign="result",
            )
        )

        def __init__(self, data: xr.DataArray) -> None:
            super().__init__()
            self._data = data

        @property
        def tool_status(self) -> _DummyState:
            return _DummyState()

        @tool_status.setter
        def tool_status(self, status: _DummyState) -> None:
            del status

        @property
        def tool_data(self) -> xr.DataArray:
            return self._data

        def _dummy_expression(
            self,
            *,
            primary_input: str | None = None,
            data: xr.DataArray | None = None,
        ) -> str:
            del data
            return f"{primary_input or 'data'}.mean()"

        def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
            self._data = inputs["data"]

    data = xr.DataArray(np.arange(16).reshape((4, 4)), dims=("x", "y"), name="data")

    tool = _DummyTool(data)
    qtbot.addWidget(tool)
    input_provenance = selection(SqueezeOperation()).to_replay_spec()
    script_input = ScriptInput(
        name="data",
        provenance_spec=input_provenance.model_dump(mode="json"),
    )
    tool.set_script_inputs((script_input,), primary_input="data")

    early_code = tool.copy_code()
    early_namespace = _exec_generated_code(early_code, {"data": data.copy(deep=True)})
    early_result = early_namespace["result"]
    assert isinstance(early_result, xr.DataArray)
    xr.testing.assert_identical(early_result, data.mean())
    assert ".squeeze()" in early_code

    refreshed_input = script_input.model_copy(
        update={"provenance_spec": full_data().to_replay_spec().model_dump(mode="json")}
    )
    tool._set_input_resolver(lambda: ({"data": data}, (refreshed_input,)))
    assert tool._update_from_input_source()

    refreshed_code = tool.copy_code()
    refreshed_namespace = _exec_generated_code(
        refreshed_code,
        {"data": data.copy(deep=True)},
    )
    refreshed_result = refreshed_namespace["result"]
    assert isinstance(refreshed_result, xr.DataArray)
    xr.testing.assert_identical(refreshed_result, data.mean())
    assert ".squeeze()" not in refreshed_code
