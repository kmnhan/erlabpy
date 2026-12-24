import json
import tempfile
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.optimize
import xarray as xr
from qtpy import QtCore, QtGui

import erlab
from erlab._provenance import _kspace_conversion, _kspace_memory
from erlab._provenance._model import (
    ScriptInput,
    full_data,
    operation_group_range,
    script,
    selection,
    stamp_operation_group,
    strip_operation_groups,
)
from erlab._provenance._operations import (
    AssignAttrsOperation,
    AssignScalarCoordOperation,
    IselOperation,
    KspaceConfigurationOperation,
    KspaceConvertOperation,
    KspaceInnerPotentialOperation,
    KspaceSetNormalOperation,
    KspaceWorkFunctionOperation,
    QSelAggregationOperation,
)
from erlab.accessors.kspace import IncompleteDataError, MomentumAccessor
from erlab.constants import AxesConfiguration
from erlab.interactive import _persistence_constants
from erlab.interactive._momentum_overlays._state import PocketState
from erlab.interactive._options.schema import AppOptions
from erlab.interactive.imagetool import _dialog_widgets, _kspace_ui
from erlab.interactive.imagetool import dialogs as imagetool_dialogs
from erlab.interactive.imagetool.dialogs import KspaceConversionDialog
from erlab.interactive.imagetool.manager._provenance_edit import (
    _controller as provenance_edit_controller,
)
from erlab.interactive.kspace import KspaceTool, ktool
from erlab.io.exampledata import generate_hvdep_cuts


def _exec_generated_code(code: str, **namespace_items: object) -> dict[str, object]:
    namespace = dict(namespace_items)
    exec(code, namespace, namespace)  # noqa: S102
    return namespace


_MISSING_KSPACE_PARAMETER_WARNINGS = {
    "Analyzer work function not found in data attributes, assuming 4.5 eV",
    "Inner potential not found in data attributes, assuming 10 eV",
}
_GIB = 1024**3

_NORMAL_EMISSION_CASES = [
    pytest.param(
        AxesConfiguration.Type1,
        {"xi": 7.25},
        {"delta": 12.5, "xi": 2.5, "beta": -3.75},
        [4.75, -3.75],
        id="Type1",
    ),
    pytest.param(
        AxesConfiguration.Type2,
        {"xi": -6.5},
        {"delta": -8.0, "xi": -1.75, "beta": 2.25},
        [-4.75, 2.25],
        id="Type2",
    ),
    pytest.param(
        AxesConfiguration.Type1DA,
        {"xi": 5.25, "chi": 6.5},
        {"delta": 9.0, "chi": 2.0, "xi": 1.75},
        [3.5, -4.5],
        id="Type1DA",
    ),
    pytest.param(
        AxesConfiguration.Type2DA,
        {"xi": 6.75, "chi": -4.0},
        {"delta": -7.5, "chi": 1.25, "xi": 2.5},
        [-5.25, 4.25],
        id="Type2DA",
    ),
]


def _missing_kspace_parameter_warnings(
    caught: list[warnings.WarningMessage],
) -> list[warnings.WarningMessage]:
    return [
        warning
        for warning in caught
        if str(warning.message) in _MISSING_KSPACE_PARAMETER_WARNINGS
    ]


def _make_ktool_data(
    anglemap, configuration: AxesConfiguration, coords: dict[str, float]
) -> xr.DataArray:
    data = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(0, 3)).copy(
        deep=True
    )
    data.attrs["configuration"] = int(configuration)
    return data.assign_coords(**coords)


def _make_da_ktool_data(anglemap) -> xr.DataArray:
    data = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(0, 3)).copy(
        deep=True
    )
    data.attrs["configuration"] = int(AxesConfiguration.Type1DA)
    data.kspace.work_function = 4.5
    return data.assign_coords(xi=0.0, chi=0.0)


def _add_kspace_conversion_dialog(qtbot, slicer_area) -> KspaceConversionDialog:
    dialog = KspaceConversionDialog(slicer_area)
    dialog.setParent(None)
    qtbot.addWidget(dialog)
    return dialog


def _add_hidden_tool(qtbot, widget):
    qtbot.addWidget(widget)
    widget.hide()
    return widget


@pytest.mark.parametrize("legacy_attribute", [False, True])
@pytest.mark.parametrize("legacy_state", [False, True])
def test_ktool_work_function_migration_persistence_and_code(
    qtbot, anglemap, tmp_path, legacy_attribute, legacy_state
):
    data = anglemap.isel(eV=0).copy(deep=True)
    data.attrs.pop("analyzer_work_function", None)
    data.attrs["sample_workfunction"] = 4.1
    if not legacy_attribute:
        data.kspace.analyzer_work_function = 4.7
    data.kspace.sample_work_function = 5.2
    expected_work_function = 4.1 if legacy_attribute else 4.7
    win = _add_hidden_tool(qtbot, ktool(data, execute=False))
    assert win._offset_spins["wf"].value() == pytest.approx(expected_work_function)

    state = win.tool_status.model_dump()
    assert "source_work_function" not in state
    if legacy_state:
        state["source_work_function"] = state.pop("source_analyzer_work_function")
    win.tool_status = win.StateModel.model_validate(state)
    assert (
        win._source_input_data.kspace.analyzer_work_function == expected_work_function
    )
    assert win._source_input_data.kspace.sample_work_function == 5.2

    path = tmp_path / "work-functions.h5"
    win.to_file(path)
    restored = _add_hidden_tool(
        qtbot, erlab.interactive.utils.ToolWindow.from_file(path)
    )
    result = restored._converted_output()
    assert result.attrs["analyzer_work_function"] == expected_work_function
    assert result.attrs["sample_work_function"] == 5.2
    namespace = _exec_generated_code(restored.copy_code(), data=data.copy(deep=True))
    xr.testing.assert_identical(namespace["data_kconv"], result)


@pytest.mark.parametrize("photon_energy_scan", [False, True])
def test_ktool_jacobian_preview_output_history_and_persistence(
    qtbot, anglemap, monkeypatch, tmp_path, photon_energy_scan
):
    data = (
        generate_hvdep_cuts((8, 10, 7), hvrange=(20.0, 30.0), noise=False)
        if photon_energy_scan
        else anglemap.isel(eV=0).copy(deep=True)
    )
    win = ktool(data, execute=False)
    qtbot.addWidget(win)
    win.show()
    assert not win.jacobian_check.isChecked()
    uncorrected = win.get_data()[1]
    preview_key = win._preview_memory_estimate_key(
        win._preview_angle_data(), win.bounds, win.resolution
    )
    output_key = win._output_memory_estimate_key(win.bounds, win.resolution)
    estimate = win._output_conversion_estimate()

    win.jacobian_check.setChecked(True)
    qtbot.wait_until(lambda: win.undoable)
    win.undo()
    assert not win.jacobian_check.isChecked()
    win.redo()
    assert win.jacobian_check.isChecked()
    angular, preview = win.get_data()
    expected = angular.kspace.convert(
        bounds=win.bounds, resolution=win.resolution, jacobian=True
    )
    xr.testing.assert_identical(preview, expected)
    assert not np.allclose(preview, uncorrected, equal_nan=True)
    assert preview_key != win._preview_memory_estimate_key(
        angular, win.bounds, win.resolution
    )
    assert output_key != win._output_memory_estimate_key(win.bounds, win.resolution)
    corrected_estimate = win._output_conversion_estimate()
    assert corrected_estimate.final_bytes == estimate.final_bytes
    assert corrected_estimate.peak_bytes > estimate.peak_bytes

    converted = win._converted_output()
    namespace = _exec_generated_code(win.copy_code(), data=data.copy(deep=True))
    xr.testing.assert_identical(namespace["data_kconv"], converted)
    evaluated = []
    evaluate = KspaceConvertOperation.evaluate

    def record_conversion(operation, operands):
        evaluated.append(operation)
        return evaluate(operation, operands)

    monkeypatch.setattr(KspaceConvertOperation, "evaluate", record_conversion)
    win.show_converted()
    assert len(evaluated) == 1
    assert evaluated[0].jacobian
    xr.testing.assert_identical(win._itool.slicer_area.data, converted)
    win._itool.close()

    saved = tmp_path / "jacobian.h5"
    win.to_file(saved)
    restored = erlab.interactive.utils.ToolWindow.from_file(saved)
    _add_hidden_tool(qtbot, restored)
    assert restored.jacobian_check.isChecked()
    xr.testing.assert_identical(restored._converted_output(), converted)
    legacy = restored.tool_status.model_dump()
    legacy.pop("jacobian")
    restored.tool_status = restored.StateModel.model_validate(legacy)
    assert not restored.jacobian_check.isChecked()


@pytest.mark.parametrize("accept", [False, True])
def test_kspace_conversion_dialog_jacobian_accept_cancel(
    qtbot, anglemap, accept_dialog, accept, monkeypatch
):
    data = anglemap.isel(eV=0).copy(deep=True)
    win = _add_hidden_tool(qtbot, erlab.interactive.itool(data, execute=False))
    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)
    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData("replace")
    )
    dialog.jacobian_check.setChecked(True)
    operations = dialog.source_operations()
    assert isinstance(operations[-1], KspaceConvertOperation)
    assert operations[-1].jacobian
    expected = dialog.process_data(data)
    monkeypatch.setattr(dialog, "_copy_data_name", lambda: "data")
    namespace = _exec_generated_code(dialog.make_code(), data=data.copy(deep=True))
    xr.testing.assert_identical(namespace["data_kconv"], expected)
    accept_dialog(
        dialog.exec, accept_call=(lambda d: d.accept() if accept else d.reject())
    )
    xr.testing.assert_identical(win.slicer_area.data, expected if accept else data)


def test_kspace_conversion_dialog_jacobian_seed_restore_and_batch(qtbot, anglemap):
    data = anglemap.isel(eV=0).copy(deep=True)
    win = _add_hidden_tool(qtbot, erlab.interactive.itool(data, execute=False))
    child = _add_hidden_tool(qtbot, ktool(data, execute=False))
    child.jacobian_check.setChecked(True)
    win.slicer_area.add_tool_window(child)
    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)
    tooltip = child.jacobian_check.toolTip()
    assert dialog.jacobian_check.toolTip() == tooltip
    assert "detector acceptance" in tooltip
    assert "flux" in tooltip
    assert dialog.jacobian_check.isChecked()
    operations = dialog.source_operations()
    dialog.jacobian_check.setChecked(False)
    dialog.restore_transform_operations(operations)
    assert dialog.jacobian_check.isChecked()
    second = data * 2
    xr.testing.assert_identical(
        dialog.source_spec_for_data(second).apply(second),
        dialog.process_data(data) * 2,
    )
    legacy = [
        op.model_copy(update={"jacobian": False})
        if isinstance(op, KspaceConvertOperation)
        else op
        for op in operations
    ]
    dialog.restore_transform_operations(legacy)
    assert not dialog.jacobian_check.isChecked()


def _set_input_coordinates(dialog, values: dict[str, float]) -> None:
    prefix = dialog.objectName().removesuffix("Dialog")
    for name, value in values.items():
        edit = dialog.findChild(
            imagetool_dialogs.QtWidgets.QLineEdit,
            f"{prefix}{name.title()}Coordinate",
        )
        assert edit is not None
        edit.setText(str(value))


def _select_input_configuration(
    dialog,
    configuration: AxesConfiguration,
) -> None:
    combo = dialog.configuration_combo
    assert combo is not None
    index = combo.findData(int(configuration))
    assert index >= 0
    combo.setCurrentIndex(index)


def _restore_ktool_offsets(win: KspaceTool, offsets: dict[str, float]) -> None:
    status = win.tool_status
    win.tool_status = status.model_copy(
        update={"offsets": {**status.offsets, **offsets}}
    )


def _memory_budget(
    *,
    total: int = 64 * _GIB,
    available: int = 48 * _GIB,
) -> _kspace_memory.KspaceMemoryBudget:
    reserve = min(max(2 * _GIB, int(0.2 * total)), int(0.5 * available))
    return _kspace_memory.KspaceMemoryBudget(
        total_bytes=total,
        available_bytes=available,
        reserve_bytes=reserve,
        safe_budget_bytes=max(0, available - reserve),
    )


def _conversion_estimate_stub(
    *,
    safe: bool = True,
    final_bytes: int = 8,
    peak_bytes: int = 8,
) -> _kspace_memory.KspaceConversionEstimate:
    available_bytes = final_bytes if safe else max(0, final_bytes - 1)
    budget = _kspace_memory.KspaceMemoryBudget(
        total_bytes=max(available_bytes, final_bytes),
        available_bytes=available_bytes,
        reserve_bytes=1,
        safe_budget_bytes=max(0, available_bytes - 1),
    )
    return _kspace_memory.KspaceConversionEstimate(
        input_dims=(),
        output_dims=(),
        axis_sizes={},
        output_sizes={},
        bounds={},
        resolution={},
        total_points=1,
        final_bytes=final_bytes,
        peak_bytes=peak_bytes,
        memory=budget,
    )


def _solve_normal_emission_angles(
    configuration: AxesConfiguration,
    coords: dict[str, float],
    offsets: dict[str, float],
    initial_guess: list[float],
) -> tuple[float, float]:
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)

    if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2):
        angle_params = {
            "delta": offsets["delta"],
            "xi": coords["xi"],
            "xi0": offsets["xi"],
            "beta0": offsets["beta"],
        }
    else:
        angle_params = {
            "delta": offsets["delta"],
            "chi": coords["chi"],
            "chi0": offsets["chi"],
            "xi": coords["xi"],
            "xi0": offsets["xi"],
        }

    result = scipy.optimize.root(
        lambda angles: np.array(
            [float(v) for v in forward(angles[0], angles[1], 1.0, **angle_params)]
        ),
        x0=np.asarray(initial_guess, dtype=float),
    )

    assert result.success, result.message
    return float(result.x[0]), float(result.x[1])


def test_ktool_compatible(anglemap) -> None:
    cut = anglemap.qsel(beta=-8.3)
    const_energy = anglemap.qsel(eV=-0.1)
    cut_without_beta = cut.drop_vars("beta")
    cut_with_beta_coord = cut_without_beta.assign_coords(
        beta=("alpha", np.linspace(-1.0, 1.0, cut.sizes["alpha"]))
    )
    cut_without_configuration = cut.copy(deep=True)
    del cut_without_configuration.attrs["configuration"]
    cut_with_invalid_configuration = cut.assign_attrs(configuration=999)
    cut_without_alpha_coord = cut.drop_vars("alpha")
    data_4d = anglemap.expand_dims("x", 2)
    data_3d_without_alpha = data_4d.qsel(alpha=-8.3)
    cut_without_hv = cut.drop_vars("hv")
    const_energy_without_ev = const_energy.drop_vars("eV")
    map_without_ev_dimension_coord = anglemap.drop_vars("eV")

    assert cut.kspace._interactive_compatible
    assert const_energy.kspace._interactive_compatible
    assert cut_without_beta.kspace._interactive_compatible
    assert cut_without_hv.kspace._interactive_compatible
    assert const_energy_without_ev.kspace._interactive_compatible
    assert cut_without_configuration.kspace._interactive_compatible

    for data in (
        cut_with_beta_coord,
        cut_with_invalid_configuration,
        cut_without_alpha_coord,
        data_4d,
        data_3d_without_alpha,
        map_without_ev_dimension_coord,
    ):
        with pytest.raises(
            ValueError, match=r"Data is not compatible with the interactive tool."
        ):
            data.kspace.interactive()


def test_ktool_assigns_missing_scalar_angle_coordinates(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = (
        anglemap.isel(alpha=slice(0, 4), eV=slice(0, 5))
        .qsel(beta=-8.3)
        .drop_vars(("beta", "xi", "hv"))
        .copy(deep=True)
    )

    holder: dict[str, KspaceTool | None] = {}

    def _open_ktool() -> None:
        holder["win"] = ktool(data, data_name="cut", execute=False)

    def _complete_preflight(dialog) -> None:
        assert dialog.values == {"hv": None, "beta": None, "xi": None}
        ok_button = dialog.button_box.button(
            imagetool_dialogs.QtWidgets.QDialogButtonBox.StandardButton.Ok
        )
        assert ok_button is not None
        assert not ok_button.isEnabled()
        _set_input_coordinates(dialog, {"hv": 51.0, "beta": 0.0, "xi": 0.0})
        assert ok_button.isEnabled()

    accept_dialog(_open_ktool, pre_call=_complete_preflight)
    win = holder["win"]
    assert isinstance(win, KspaceTool)
    _add_hidden_tool(qtbot, win)

    assert not win._input_coordinates_widget.missing_names
    assert (
        win.configuration_combo.geometry().bottom()
        < win._input_coordinates_widget.geometry().top()
    )
    assert win.input_coordinates == pytest.approx({"hv": 51.0, "beta": 0.0, "xi": 0.0})
    assert "hv" not in data.coords
    assert "beta" not in data.coords
    assert "xi" not in data.coords

    def _edit_coordinates(dialog) -> None:
        _set_input_coordinates(
            dialog,
            {"beta": -3.25, "xi": 4.5, "hv": 52.0},
        )

    accept_dialog(
        win._input_coordinates_widget.edit_coordinates,
        pre_call=_edit_coordinates,
    )

    expected = win._converted_output()
    code = win.copy_code()
    namespace = _exec_generated_code(code, cut=data.copy(deep=True))

    xr.testing.assert_allclose(namespace["cut_kconv"], expected)
    assert float(win.data.beta) == pytest.approx(-3.25)
    assert float(win.data.xi) == pytest.approx(4.5)
    assert float(win.data.hv) == pytest.approx(52.0)
    assert "beta" not in data.coords
    assert "xi" not in data.coords
    assert "hv" not in data.coords

    accepted_values = win.input_coordinates
    accept_dialog(
        win._input_coordinates_widget.edit_coordinates,
        pre_call=lambda dialog: _set_input_coordinates(dialog, {"hv": 53.0}),
        accept_call=lambda dialog: dialog.reject(),
    )
    assert win.input_coordinates == accepted_values

    cancelled: dict[str, KspaceTool | None] = {}
    accept_dialog(
        lambda: cancelled.update(win=ktool(data, execute=False)),
        pre_call=lambda dialog: _set_input_coordinates(
            dialog,
            {"hv": 51.0, "beta": 0.0, "xi": 0.0},
        ),
        accept_call=lambda dialog: dialog.reject(),
    )
    assert cancelled["win"] is None
    accept_dialog(win._input_coordinates_widget.edit_coordinates)
    assert win.input_coordinates == accepted_values

    with pytest.raises(
        ValueError, match=r"Open the tool with erlab\.interactive\.ktool"
    ):
        KspaceTool(data)


def test_ktool_assigns_missing_configuration(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = anglemap.qsel(beta=-8.3).copy(deep=True)
    del data.attrs["configuration"]
    holder: dict[str, KspaceTool | None] = {}

    def _select_configuration(dialog) -> None:
        assert dialog.configuration is None
        assert dialog.editor.is_complete
        ok_button = dialog.button_box.button(
            imagetool_dialogs.QtWidgets.QDialogButtonBox.StandardButton.Ok
        )
        assert ok_button is not None
        assert not ok_button.isEnabled()
        _select_input_configuration(dialog, AxesConfiguration.Type1)
        assert ok_button.isEnabled()

    accept_dialog(
        lambda: holder.update(
            win=ktool(data, data_name="cut", execute=False),
        ),
        pre_call=_select_configuration,
    )
    win = holder["win"]
    assert isinstance(win, KspaceTool)
    _add_hidden_tool(qtbot, win)

    assert "configuration" not in data.attrs
    assert "configuration" not in win._source_input_data.attrs
    assert win.data.kspace.configuration == AxesConfiguration.Type1
    operations = win._copy_operations()
    assert isinstance(operations[0], AssignAttrsOperation)
    assert operations[0].attrs == {"configuration": int(AxesConfiguration.Type1)}

    namespace = _exec_generated_code(win.copy_code(), cut=data.copy(deep=True))
    xr.testing.assert_allclose(namespace["cut_kconv"], win._converted_output())

    restored = erlab.interactive.utils.ToolWindow.from_dataset(win.to_dataset())
    assert isinstance(restored, KspaceTool)
    _add_hidden_tool(qtbot, restored)
    assert "configuration" not in restored._source_input_data.attrs
    assert isinstance(restored._copy_operations()[0], AssignAttrsOperation)

    with pytest.raises(
        ValueError, match=r"Open the tool with erlab\.interactive\.ktool"
    ):
        KspaceTool(data)


@pytest.mark.parametrize(
    ("configuration", "guideline_derived", "expected_delta"),
    [
        (AxesConfiguration.Type1, True, -12.0),
        (AxesConfiguration.Type2, True, 12.0),
        (AxesConfiguration.Type2, False, -12.0),
    ],
)
def test_ktool_resolves_guideline_delta_after_missing_configuration(
    qtbot,
    anglemap,
    accept_dialog,
    configuration: AxesConfiguration,
    guideline_derived: bool,
    expected_delta: float,
) -> None:
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    del data.attrs["configuration"]
    holder: dict[str, KspaceTool | None] = {}
    normal_emission = (float(data.alpha[4]), float(data.beta[4]))

    accept_dialog(
        lambda: holder.update(
            win=ktool(
                data,
                initial_normal_emission=normal_emission,
                initial_delta=-12.0,
                execute=False,
                _initial_delta_from_guideline=guideline_derived,
            )
        ),
        pre_call=lambda dialog: _select_input_configuration(dialog, configuration),
    )
    win = holder["win"]
    assert isinstance(win, KspaceTool)
    _add_hidden_tool(qtbot, win)

    assert win._offset_spins["delta"].value() == pytest.approx(expected_delta)
    assert "configuration" not in data.attrs


def test_ktool_guideline_delta_missing_configuration_cancel(
    anglemap,
    accept_dialog,
) -> None:
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    del data.attrs["configuration"]
    holder: dict[str, KspaceTool | None] = {}

    accept_dialog(
        lambda: holder.update(
            win=ktool(
                data,
                initial_normal_emission=(float(data.alpha[4]), float(data.beta[4])),
                initial_delta=-12.0,
                execute=False,
                _initial_delta_from_guideline=True,
            )
        ),
        accept_call=lambda dialog: dialog.reject(),
    )

    assert holder["win"] is None
    assert "configuration" not in data.attrs


def test_ktool_missing_coordinate_persistence_preserves_copy_operations(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = (
        anglemap.isel(alpha=slice(0, 4), eV=slice(0, 5))
        .qsel(beta=-8.3)
        .drop_vars("hv")
        .copy(deep=True)
    )
    holder: dict[str, KspaceTool | None] = {}
    accept_dialog(
        lambda: holder.update(win=ktool(data, data_name="scan", execute=False)),
        pre_call=lambda dialog: _set_input_coordinates(dialog, {"hv": 52.0}),
    )
    win = holder["win"]
    assert isinstance(win, KspaceTool)
    _add_hidden_tool(qtbot, win)

    restored = erlab.interactive.utils.ToolWindow.from_dataset(win.to_dataset())
    assert isinstance(restored, KspaceTool)
    _add_hidden_tool(qtbot, restored)

    assert "hv" not in restored._source_input_data.coords
    assert restored._input_coordinates_widget.edited_names == {"hv"}
    assert any(
        isinstance(operation, AssignScalarCoordOperation)
        and operation.coord_name == "hv"
        and float(operation.decoded_value) == pytest.approx(52.0)
        for operation in restored._copy_operations()
    )

    namespace = _exec_generated_code(restored.copy_code(), scan=data.copy(deep=True))
    xr.testing.assert_allclose(namespace["scan_kconv"], restored._converted_output())


def test_kspace_conversion_dialog_assigns_missing_scalar_angle_coordinates(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = (
        anglemap.isel(alpha=slice(0, 4), eV=slice(0, 5))
        .qsel(beta=-8.3)
        .drop_vars(("beta", "xi"))
        .copy(deep=True)
    )
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    holder: dict[str, KspaceConversionDialog] = {}

    def _open_dialog() -> None:
        holder["dialog"] = _add_kspace_conversion_dialog(qtbot, win.slicer_area)

    def _complete_preflight(coordinate_dialog) -> None:
        assert coordinate_dialog.values["beta"] is None
        assert coordinate_dialog.values["xi"] is None
        _set_input_coordinates(
            coordinate_dialog,
            {"beta": 0.0, "xi": 0.0},
        )

    accept_dialog(_open_dialog, pre_call=_complete_preflight)
    dialog = holder["dialog"]

    assert dialog._compatible
    assert not dialog._input_coordinates_widget.missing_names

    source_hv = float(data.hv)
    dialog.focus_operation_group_control("input_coordinates")

    def _edit_coordinates(coordinate_dialog) -> None:
        _set_input_coordinates(
            coordinate_dialog,
            {"beta": -2.0, "xi": 5.0, "hv": source_hv + 2.0},
        )

    accept_dialog(
        dialog._input_coordinates_widget.edit_coordinates,
        pre_call=_edit_coordinates,
    )

    operations = dialog.source_operations()
    coordinate_operations = [
        operation
        for operation in operations
        if isinstance(operation, AssignScalarCoordOperation)
    ]
    assert {
        str(operation.coord_name): float(operation.decoded_value)
        for operation in coordinate_operations
    } == pytest.approx({"hv": source_hv + 2.0, "beta": -2.0, "xi": 5.0})
    for index in range(len(operations)):
        assert KspaceConversionDialog.operation_group_for_edit(
            operations,
            index,
        ) == (0, len(operations))

    restored_holder: dict[str, KspaceConversionDialog] = {}
    accept_dialog(
        lambda: restored_holder.update(
            dialog=_add_kspace_conversion_dialog(qtbot, win.slicer_area)
        ),
        pre_call=_complete_preflight,
    )
    restored = restored_holder["dialog"]
    restored.restore_transform_operations(operations)
    assert restored._input_coordinates_widget.values == pytest.approx(
        {"hv": source_hv + 2.0, "beta": -2.0, "xi": 5.0}
    )

    expected = dialog.process_data(data.copy(deep=True))
    code = dialog.make_code()
    assert code.count("import erlab.analysis as era") == 1
    namespace = _exec_generated_code(code, data=data.copy(deep=True))

    xr.testing.assert_allclose(namespace["data_kconv"], expected)
    assert "beta" not in data.coords
    assert "xi" not in data.coords
    assert float(data.hv) == pytest.approx(source_hv)

    other_configuration = (
        AxesConfiguration.Type2
        if data.kspace.configuration == AxesConfiguration.Type1
        else AxesConfiguration.Type1
    )
    dialog._set_configuration_combo(int(other_configuration))
    assert dialog._input_coordinates_for_data(data) == pytest.approx(
        {"hv": source_hv + 2.0, "beta": -2.0, "xi": 5.0}
    )


def test_kspace_conversion_dialog_assigns_missing_configuration(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = anglemap.qsel(beta=-8.3).copy(deep=True)
    del data.attrs["configuration"]
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    holder: dict[str, KspaceConversionDialog] = {}

    accept_dialog(
        lambda: holder.update(
            dialog=_add_kspace_conversion_dialog(qtbot, win.slicer_area)
        ),
        pre_call=lambda coordinate_dialog: _select_input_configuration(
            coordinate_dialog,
            AxesConfiguration.Type1,
        ),
    )
    dialog = holder["dialog"]

    operations = dialog.source_operations()
    assert isinstance(operations[0], AssignAttrsOperation)
    assert operations[0].attrs == {"configuration": int(AxesConfiguration.Type1)}
    for index in range(len(operations)):
        assert KspaceConversionDialog.operation_group_for_edit(
            operations,
            index,
        ) == (0, len(operations))

    expected = dialog.process_data(data.copy(deep=True))
    namespace = _exec_generated_code(dialog.make_code(), data=data.copy(deep=True))
    xr.testing.assert_allclose(namespace["data_kconv"], expected)
    assert "configuration" not in data.attrs

    restored = KspaceConversionDialog(
        win.slicer_area,
        provenance_edit_mode=True,
    )
    qtbot.addWidget(restored)
    restored.restore_transform_operations(operations)
    assert restored.current_configuration == AxesConfiguration.Type1
    assert restored._input_coordinates_widget.is_complete


def test_kspace_conversion_dialog_resolves_guideline_delta_after_configuration(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    del data.attrs["configuration"]
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    plot_item = win.slicer_area.main_image
    plot_item.set_guidelines(3)
    plot_item._guidelines_items[0].setAngle(60.0)
    holder: dict[str, KspaceConversionDialog] = {}

    accept_dialog(
        lambda: holder.update(
            dialog=_add_kspace_conversion_dialog(qtbot, win.slicer_area)
        ),
        pre_call=lambda coordinate_dialog: _select_input_configuration(
            coordinate_dialog,
            AxesConfiguration.Type2,
        ),
    )

    assert holder["dialog"]._normal_delta == pytest.approx(-30.0)
    assert "configuration" not in data.attrs


def test_kspace_conversion_dialog_missing_hv_preflight_accept_and_cancel(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = anglemap.qsel(beta=-8.3).drop_vars("hv").copy(deep=True)
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    holder: dict[str, KspaceConversionDialog] = {}

    def _open_dialog() -> None:
        holder["dialog"] = _add_kspace_conversion_dialog(qtbot, win.slicer_area)

    def _complete_preflight(coordinate_dialog) -> None:
        assert coordinate_dialog.values["hv"] is None
        assert (
            coordinate_dialog.findChild(
                imagetool_dialogs.QtWidgets.QLabel,
                "kspaceConversionInputHvStatus",
            )
            is None
        )
        _set_input_coordinates(coordinate_dialog, {"hv": 52.0})

    accept_dialog(_open_dialog, pre_call=_complete_preflight)
    dialog = holder["dialog"]
    assert float(dialog._control_data.hv) == pytest.approx(52.0)
    assert {
        str(operation.coord_name): float(operation.decoded_value)
        for operation in dialog.source_operations()
        if isinstance(operation, AssignScalarCoordOperation)
    }["hv"] == pytest.approx(52.0)

    cancelled: dict[str, KspaceConversionDialog] = {}
    accept_dialog(
        lambda: cancelled.update(
            dialog=_add_kspace_conversion_dialog(qtbot, win.slicer_area)
        ),
        accept_call=lambda coordinate_dialog: coordinate_dialog.reject(),
    )
    cancelled_dialog = cancelled["dialog"]
    assert cancelled_dialog._coordinate_preflight_cancelled
    with pytest.raises(ValueError, match="input coordinates are required"):
        _ = cancelled_dialog._input_coordinates_widget.resolved_values
    assert (
        cancelled_dialog._validate()
        == imagetool_dialogs.QtWidgets.QDialog.DialogCode.Rejected
    )


def test_kspace_conversion_provenance_edit_restores_before_coordinate_prompt(
    qtbot,
    anglemap,
    monkeypatch,
) -> None:
    data = anglemap.qsel(beta=-8.3).drop_vars("hv").copy(deep=True)
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    monkeypatch.setattr(
        _dialog_widgets.KspaceInputCoordinatesControl,
        "edit_coordinates",
        lambda _self: pytest.fail(
            "provenance coordinates must restore before prompting"
        ),
    )
    dialog = KspaceConversionDialog(
        win.slicer_area,
        provenance_edit_mode=True,
    )
    qtbot.addWidget(dialog)
    operations = stamp_operation_group(
        (
            AssignScalarCoordOperation(coord_name="hv", value=52.0),
            KspaceSetNormalOperation(alpha=0.0, beta=0.0, delta=0.0),
            KspaceConvertOperation(bounds=None, resolution=None),
        ),
        kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
    )

    provenance_edit_controller._ProvenanceEditController._restore_native_edit_dialog(
        dialog,
        operations,
        "input_coordinates",
    )
    assert dialog._input_coordinates_widget.resolved_values["hv"] == pytest.approx(52.0)
    assert dialog.parameters_group.layout().count() > 0

    dialog.reject()
    assert dialog.result() == int(
        imagetool_dialogs.QtWidgets.QDialog.DialogCode.Rejected
    )


def test_kspace_history_edit_keeps_unedited_parameters(qtbot, anglemap):
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    win = erlab.interactive.itool(data, manager=False, execute=False)
    _add_hidden_tool(qtbot, win)
    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)
    normal = KspaceSetNormalOperation(alpha=1.23456789, beta=0.0, delta=0.0)
    conversion = KspaceConvertOperation(resolution={"kx": 0.0123467}, method="nearest")
    operations = stamp_operation_group(
        (normal, conversion), kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND
    )
    dialog.restore_transform_operations(operations)
    dialog.jacobian_check.setChecked(True)
    edited = strip_operation_groups(dialog.source_operations())
    assert edited == (normal, conversion.model_copy(update={"jacobian": True}))


def test_ktool_assigns_missing_deflector_angle_coordinates(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = _make_da_ktool_data(anglemap).drop_vars(("xi", "chi"))

    holder: dict[str, KspaceTool | None] = {}
    accept_dialog(
        lambda: holder.update(win=ktool(data, execute=False)),
        pre_call=lambda dialog: _set_input_coordinates(
            dialog,
            {"xi": 0.0, "chi": 0.0},
        ),
    )
    win = holder["win"]
    assert isinstance(win, KspaceTool)
    _add_hidden_tool(qtbot, win)

    assert not win._input_coordinates_widget.missing_names
    assert win.input_coordinates == pytest.approx(
        {"hv": float(data.hv), "xi": 0.0, "chi": 0.0}
    )
    coordinate_operations = [
        operation
        for operation in win._copy_operations()
        if isinstance(operation, AssignScalarCoordOperation)
    ]
    assert {str(operation.coord_name) for operation in coordinate_operations} == {
        "xi",
        "chi",
    }


def test_ktool_assigns_missing_scalar_energy_coordinate(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = (
        anglemap.isel(alpha=slice(0, 4), beta=slice(0, 5))
        .qsel(eV=-0.1)
        .drop_vars("eV")
        .copy(deep=True)
    )
    holder: dict[str, KspaceTool | None] = {}

    accept_dialog(
        lambda: holder.update(win=ktool(data, data_name="surface", execute=False)),
        pre_call=lambda dialog: _set_input_coordinates(dialog, {"eV": -0.1}),
    )
    win = holder["win"]
    assert isinstance(win, KspaceTool)
    _add_hidden_tool(qtbot, win)

    assert win.input_coordinates["eV"] == pytest.approx(-0.1)
    assert "eV" not in data.coords
    assert any(
        isinstance(operation, AssignScalarCoordOperation)
        and operation.coord_name == "eV"
        for operation in win._copy_operations()
    )
    assert win._converted_output().size > 0


def test_kspace_conversion_dialog_missing_configuration_cancel(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    del data.attrs["configuration"]

    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    holder: dict[str, KspaceConversionDialog] = {}
    accept_dialog(
        lambda: holder.update(
            dialog=_add_kspace_conversion_dialog(qtbot, win.slicer_area)
        ),
        accept_call=lambda coordinate_dialog: coordinate_dialog.reject(),
    )
    dialog = holder["dialog"]

    assert dialog._compatible
    assert dialog._coordinate_preflight_cancelled
    assert dialog._validate() == imagetool_dialogs.QtWidgets.QDialog.DialogCode.Rejected


def test_kspace_conversion_seed_helpers_cover_nonuniform_guidelines() -> None:
    data = xr.DataArray(
        np.zeros((3, 3)),
        dims=("alpha", "beta"),
        coords={
            "alpha": [-1.0, 0.0, 1.0],
            "beta": [10.0, 20.0, 40.0],
        },
        attrs={"configuration": int(AxesConfiguration.Type1)},
    )
    slicer_area = SimpleNamespace(
        displayed_data=data,
        current_values=(0.0, 20.0),
        main_image=SimpleNamespace(
            display_axis=(0, 1),
            is_guidelines_visible=True,
            _guideline_offset=(0.5, 1.5),
            _guideline_angle=12.0,
        ),
        array_slicer=SimpleNamespace(
            physical_dims=data.dims,
            _nonuniform_axes_set={1},
            coords_uniform={1: np.array([0.0, 1.0, 2.0])},
            coords={1: np.array([10.0, 20.0, 40.0])},
        ),
    )

    normal_emission, delta = _kspace_ui.initial_normal_emission_from_slicer_area(
        slicer_area
    )

    assert normal_emission == pytest.approx((0.5, 30.0))
    assert delta == pytest.approx(-12.0)


@pytest.mark.parametrize(
    ("configuration", "standard_sign"),
    [
        (AxesConfiguration.Type1, -1.0),
        (AxesConfiguration.Type2, 1.0),
        (AxesConfiguration.Type1DA, -1.0),
        (AxesConfiguration.Type2DA, -1.0),
    ],
)
@pytest.mark.parametrize(
    ("dims", "order_sign"),
    [
        (("alpha", "beta"), 1.0),
        (("beta", "alpha"), -1.0),
    ],
)
def test_kspace_conversion_seed_infers_delta_from_configuration_and_axis_order(
    configuration: AxesConfiguration,
    standard_sign: float,
    dims: tuple[str, str],
    order_sign: float,
) -> None:
    data = xr.DataArray(
        np.zeros((3, 3)),
        dims=dims,
        coords={dim: [-1.0, 0.0, 1.0] for dim in dims},
        attrs={"configuration": int(configuration)},
    )
    slicer_area = SimpleNamespace(
        displayed_data=data,
        current_values=(0.0, 0.0),
        main_image=SimpleNamespace(
            display_axis=(0, 1),
            is_guidelines_visible=True,
            _guideline_offset=(0.0, 0.0),
            _guideline_angle=12.0,
        ),
        array_slicer=SimpleNamespace(
            physical_dims=data.dims, _nonuniform_axes_set=set()
        ),
    )

    normal_emission, delta = _kspace_ui.initial_normal_emission_from_slicer_area(
        slicer_area
    )

    assert normal_emission == pytest.approx((0.0, 0.0))
    assert delta == pytest.approx(12.0 * standard_sign * order_sign)


def test_kspace_conversion_seed_uses_base_sign_without_configuration() -> None:
    data = xr.DataArray(
        np.zeros((3, 3)),
        dims=("alpha", "beta"),
        coords={"alpha": [-1.0, 0.0, 1.0], "beta": [-1.0, 0.0, 1.0]},
    )
    slicer_area = SimpleNamespace(
        displayed_data=data,
        current_values=(0.0, 0.0),
        main_image=SimpleNamespace(
            display_axis=(0, 1),
            is_guidelines_visible=True,
            _guideline_offset=(0.0, 0.0),
            _guideline_angle=12.0,
        ),
        array_slicer=SimpleNamespace(
            physical_dims=data.dims, _nonuniform_axes_set=set()
        ),
    )

    normal_emission, delta = _kspace_ui.initial_normal_emission_from_slicer_area(
        slicer_area
    )

    assert normal_emission == pytest.approx((0.0, 0.0))
    assert delta == pytest.approx(-12.0)

    _, delta = _kspace_ui.initial_normal_emission_from_slicer_area(
        slicer_area,
        configuration=AxesConfiguration.Type2,
    )
    assert delta == pytest.approx(12.0)


def test_kspace_conversion_seed_ignores_guidelines_outside_first_two_angle_axes() -> (
    None
):
    data = xr.DataArray(
        np.zeros((3, 3, 3)),
        dims=("eV", "alpha", "beta"),
        coords={
            "eV": [-1.0, 0.0, 1.0],
            "alpha": [-1.0, 0.0, 1.0],
            "beta": [-1.0, 0.0, 1.0],
        },
        attrs={"configuration": int(AxesConfiguration.Type1)},
    )
    slicer_area = SimpleNamespace(
        displayed_data=data,
        current_values=(0.0, 0.0, 0.0),
        main_image=SimpleNamespace(
            display_axis=(0, 1),
            is_guidelines_visible=True,
            _guideline_offset=(0.0, 0.0),
            _guideline_angle=12.0,
        ),
        array_slicer=SimpleNamespace(
            physical_dims=data.dims, _nonuniform_axes_set=set()
        ),
    )

    normal_emission, delta = _kspace_ui.initial_normal_emission_from_slicer_area(
        slicer_area
    )

    assert normal_emission == pytest.approx((0.0, 0.0))
    assert delta is None


def test_kspace_normal_emission_reports_missing_required_coords() -> None:
    offsets = {"delta": 0.0, "xi": 0.0, "beta": 0.0, "chi": 0.0}
    missing_xi = xr.DataArray(
        np.zeros((2, 2)),
        dims=("alpha", "beta"),
        attrs={"configuration": int(AxesConfiguration.Type1)},
    )
    missing_chi = missing_xi.assign_coords(xi=0.0)
    missing_chi.attrs["configuration"] = int(AxesConfiguration.Type1DA)

    with pytest.raises(IncompleteDataError, match="xi"):
        _kspace_conversion.normal_emission_angles(missing_xi, offsets)
    with pytest.raises(IncompleteDataError, match="chi"):
        _kspace_conversion.normal_emission_angles(missing_chi, offsets)


def test_kspace_conversion_operations_default_source_configuration(anglemap) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5

    operations = _kspace_conversion.kspace_conversion_operations(
        data,
        target_configuration=AxesConfiguration.Type1,
        source_configuration=None,
        work_function=4.5,
        inner_potential=None,
        normal_emission=(1.0, 2.0),
        delta=None,
        bounds=None,
        resolution=None,
        force_scalars=False,
    )

    assert [operation.op for operation in operations] == [
        "kspace_set_normal",
        "kspace_convert",
    ]
    assert operations[0].group is not None
    assert operations[0].group.focus == "normal_emission"
    assert operations[1].group is not None
    assert operations[1].group.focus == "bounds_resolution"


def test_kspace_input_coordinate_validation(anglemap) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5
    constant_energy = data.qsel(eV=float(data.eV[0]))
    energy_values = _kspace_conversion.kspace_input_coordinate_values(constant_energy)

    assert energy_values["hv"] == pytest.approx(float(data.hv))
    assert energy_values["eV"] == pytest.approx(float(constant_energy.eV))
    assert float(
        _kspace_conversion.assign_kspace_input_coordinates(
            constant_energy,
            {"eV": -0.25},
        ).eV
    ) == pytest.approx(-0.25)

    with pytest.raises(ValueError, match="must be scalar"):
        _kspace_conversion.kspace_input_coordinate_values(
            data.assign_coords(xi=("alpha", np.zeros(data.sizes["alpha"])))
        )
    assert (
        _kspace_conversion.kspace_input_coordinate_values(
            data.assign_coords(xi=np.nan)
        )["xi"]
        is None
    )
    data_without_hv = data.drop_vars("hv")
    assert (
        _kspace_conversion.kspace_input_coordinate_values(data_without_hv)["hv"] is None
    )
    with pytest.raises(ValueError, match="must be assigned: hv"):
        _kspace_conversion.assign_kspace_input_coordinates(data_without_hv)
    with pytest.raises(ValueError, match="not editable"):
        _kspace_conversion.assign_kspace_input_coordinates(data, {"chi": 0.0})
    with pytest.raises(ValueError, match="must be assigned: xi"):
        _kspace_conversion.assign_kspace_input_coordinates(data, {"xi": np.nan})

    operation_kwargs = {
        "target_configuration": AxesConfiguration.Type1,
        "source_configuration": None,
        "work_function": 4.5,
        "inner_potential": None,
        "normal_emission": (1.0, 2.0),
        "delta": None,
        "bounds": None,
        "resolution": None,
        "force_scalars": False,
    }
    with pytest.raises(ValueError, match="not editable"):
        _kspace_conversion.kspace_conversion_operations(
            data,
            input_coordinates={"chi": 0.0},
            **operation_kwargs,
        )
    with pytest.raises(ValueError, match="must be finite"):
        _kspace_conversion.kspace_conversion_operations(
            data,
            input_coordinates={"xi": np.nan},
            **operation_kwargs,
        )


def test_kspace_input_coordinate_help(qtbot, anglemap, monkeypatch) -> None:
    urls: list[str] = []
    monkeypatch.setattr(
        _dialog_widgets.QtGui.QDesktopServices,
        "openUrl",
        lambda url: urls.append(url.toString()),
    )
    data = anglemap.qsel(beta=-8.3).drop_vars("hv")
    dialog = _dialog_widgets.KspaceInputCoordinatesDialog(
        data,
        values=_kspace_conversion.kspace_input_coordinate_values(data),
        edited_names=(),
        object_name_prefix="kspaceHelpTest",
    )
    qtbot.addWidget(dialog)

    with pytest.raises(ValueError, match="input coordinates are required"):
        _ = dialog.resolved_values
    dialog.accept()
    assert dialog.result() == imagetool_dialogs.QtWidgets.QDialog.DialogCode.Rejected

    help_button = dialog.findChild(
        imagetool_dialogs.QtWidgets.QPushButton,
        "kspaceHelpTestHelpButton",
    )
    assert help_button is not None
    help_button.click()

    assert urls == [
        "https://erlabpy.readthedocs.io/en/stable/"
        "reference/data-conventions.html#nomenclature"
    ]
    assert dialog.result() == imagetool_dialogs.QtWidgets.QDialog.DialogCode.Rejected


def test_kspace_input_coordinate_configuration_selection(qtbot, anglemap) -> None:
    data = anglemap.qsel(beta=-8.3).drop_vars("chi", errors="ignore").copy(deep=True)
    del data.attrs["configuration"]
    dialog = _dialog_widgets.KspaceInputCoordinatesDialog(
        data,
        values=_kspace_conversion.kspace_input_coordinate_values(data),
        edited_names=(),
        object_name_prefix="kspaceConfigurationTest",
    )
    qtbot.addWidget(dialog)
    ok_button = dialog.button_box.button(
        imagetool_dialogs.QtWidgets.QDialogButtonBox.StandardButton.Ok
    )
    assert ok_button is not None

    assert dialog.configuration is None
    assert "chi" not in dialog.values
    assert not ok_button.isEnabled()

    _select_input_configuration(dialog, AxesConfiguration.Type1DA)

    assert dialog.configuration == AxesConfiguration.Type1DA
    assert dialog.values["chi"] is None
    assert not ok_button.isEnabled()
    _set_input_coordinates(dialog, {"chi": 0.0})
    assert ok_button.isEnabled()


def test_configuration_change_cannot_replace_a_scanned_angle_with_a_scalar(
    qtbot, anglemap, monkeypatch
):
    scan = anglemap.isel(eV=0)
    win = erlab.interactive.itool(scan, manager=False, execute=False)
    _add_hidden_tool(qtbot, win)
    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)
    editor = ktool(scan, execute=False)
    _add_hidden_tool(qtbot, editor)
    warnings = []
    monkeypatch.setattr(
        imagetool_dialogs.QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args),
    )
    changes = []
    monkeypatch.setattr(
        editor, "_notify_output_settings_changed", lambda *args: changes.append(args)
    )
    original = editor._copy_operations()
    for control in (editor, dialog):
        combo = control.configuration_combo
        # In configuration 2 the polar angle is xi, which must be scalar.
        combo.setCurrentIndex(combo.findData(int(AxesConfiguration.Type2)))
        assert control.current_configuration == AxesConfiguration.Type1
    assert len(warnings) == 2
    assert not changes
    assert strip_operation_groups(editor._copy_operations()) == strip_operation_groups(
        original
    )
    assert "beta" in editor.data.dims
    assert "beta" in dialog._control_data.dims


def test_ktool_configuration_change_prompts_for_new_coordinate(
    qtbot,
    monkeypatch,
    anglemap,
    accept_dialog,
) -> None:
    data = anglemap.isel(alpha=slice(0, 4), eV=slice(0, 5)).qsel(beta=-8.3)
    win = ktool(data, execute=False)
    assert isinstance(win, KspaceTool)
    _add_hidden_tool(qtbot, win)
    original_values = win.input_coordinates
    events = []
    monkeypatch.setattr(
        win, "_notify_output_settings_changed", lambda *args: events.append("edit")
    )
    win.sigProvenanceChanged.connect(lambda: events.append("provenance"))
    target_index = win.configuration_combo.findData(int(AxesConfiguration.Type1DA))
    assert target_index >= 0

    accept_dialog(
        lambda: win.configuration_combo.setCurrentIndex(target_index),
        pre_call=lambda dialog: _set_input_coordinates(dialog, {"beta": 1.0}),
        accept_call=lambda dialog: dialog.reject(),
    )
    assert win.current_configuration == AxesConfiguration.Type1
    assert win.input_coordinates == original_values
    assert "edit" not in events
    events.clear()

    accept_dialog(
        lambda: win.configuration_combo.setCurrentIndex(target_index),
        pre_call=lambda dialog: _set_input_coordinates(dialog, {"beta": 1.0}),
    )
    assert win.current_configuration == AxesConfiguration.Type1DA
    assert win.input_coordinates["beta"] == pytest.approx(1.0)
    assert events[0] == "edit", events
    assert events.count("edit") == 1


def test_kspace_dialog_configuration_change_cancel_restores_coordinates(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = anglemap.isel(alpha=slice(0, 4), eV=slice(0, 5)).qsel(beta=-8.3)
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)
    original_values = dialog._input_coordinates_widget.values
    target_index = dialog.configuration_combo.findData(int(AxesConfiguration.Type1DA))
    assert target_index >= 0

    accept_dialog(
        lambda: dialog.configuration_combo.setCurrentIndex(target_index),
        pre_call=lambda coordinate_dialog: _set_input_coordinates(
            coordinate_dialog, {"beta": 1.0}
        ),
        accept_call=lambda coordinate_dialog: coordinate_dialog.reject(),
    )

    assert dialog.current_configuration == AxesConfiguration.Type1
    assert dialog._input_coordinates_widget.values == original_values

    accept_dialog(
        lambda: dialog.configuration_combo.setCurrentIndex(target_index),
        pre_call=lambda coordinate_dialog: _set_input_coordinates(
            coordinate_dialog, {"beta": 1.0}
        ),
    )
    assert dialog.current_configuration == AxesConfiguration.Type1DA
    assert dialog._input_coordinates_widget.values["beta"] == pytest.approx(1.0)


def test_kspace_conversion_operations_include_nondefault_angle_scales(
    anglemap,
) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5
    data.kspace.alpha_scale = 1.2
    data.kspace.beta_scale = 0.8

    operations = _kspace_conversion.kspace_conversion_operations(
        data,
        target_configuration=AxesConfiguration.Type1,
        source_configuration=None,
        work_function=4.5,
        inner_potential=None,
        normal_emission=(1.0, 2.0),
        delta=None,
        bounds=None,
        resolution=None,
        force_scalars=False,
    )

    set_normal = operations[0]
    assert isinstance(set_normal, KspaceSetNormalOperation)
    assert set_normal.alpha_scale == pytest.approx(1.2)
    assert set_normal.beta_scale == pytest.approx(0.8)
    code = set_normal.statement_code("data", output_name="data")
    assert "alpha_scale=1.2" in code
    assert "beta_scale=0.8" in code


@pytest.mark.parametrize("kind", ["cut", "map", "hv"])
def test_kspace_conversion_estimate_matches_safe_output(
    monkeypatch,
    anglemap,
    kind: str,
) -> None:
    monkeypatch.setattr(
        _kspace_memory,
        "system_memory_budget",
        lambda: _memory_budget(),
    )
    if kind == "cut":
        data = anglemap.isel(alpha=slice(0, 4), eV=slice(0, 5)).qsel(beta=-8.3)
        data = data.copy(deep=True)
    elif kind == "map":
        data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    else:
        data = generate_hvdep_cuts(
            shape=(3, 3, 3),
            configuration=AxesConfiguration.Type1,
        )
        data.kspace.inner_potential = 10.0
    data.kspace.work_function = 4.5

    estimate = _kspace_memory.estimate_kspace_conversion(data)
    converted = data.kspace.convert()

    assert estimate.output_sizes == dict(converted.sizes)
    assert estimate.total_points == converted.size
    assert estimate.final_bytes == converted.size * 8


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("jacobian", [False, True])
@pytest.mark.parametrize("photon_energies", [[24.0], [22.0, 24.0, 26.0]])
@pytest.mark.filterwarnings("ignore:Dimension.*not uniform:RuntimeWarning")
def test_kspace_conversion_estimate_hv_maps(
    anglemap, configuration, jacobian, photon_energies
):
    data = _make_ktool_data(anglemap, configuration, {"xi": 0.0, "chi": 0.0})
    data = data.drop_vars("hv").expand_dims(hv=photon_energies)
    data.kspace.inner_potential = 10.0
    bounds = {"kx": (-0.1, 0.1), "ky": (-0.1, 0.1)}
    if len(photon_energies) > 1:
        bounds["kz"] = (2.7, 2.9)
    resolution = dict.fromkeys(bounds, 0.1)
    estimate = _kspace_memory.estimate_kspace_conversion(
        data,
        bounds=bounds,
        resolution=resolution,
        jacobian=jacobian,
        memory=_memory_budget(),
    )
    result = data.kspace.convert(bounds, resolution, jacobian=jacobian)
    assert estimate.output_sizes == dict(result.sizes)
    assert estimate.total_points == result.size
    assert estimate.final_bytes == result.size * 8
    assert set(estimate.input_dims) == {"alpha", "beta", "hv", "eV"}


def test_kspace_conversion_memory_budget_uses_available_physical_memory(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        _kspace_memory.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=64 * _GIB, available=10 * _GIB),
    )

    budget = _kspace_memory.system_memory_budget()

    assert budget.reserve_bytes == 5 * _GIB
    assert budget.safe_budget_bytes == 5 * _GIB


def test_kspace_conversion_estimate_blocks_unsafe_final_array(
    monkeypatch,
    anglemap,
) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5
    monkeypatch.setattr(
        _kspace_memory,
        "system_memory_budget",
        lambda: _memory_budget(total=4, available=2),
    )

    with pytest.raises(_kspace_memory.KspaceConversionMemoryError) as exc_info:
        _kspace_memory.validate_kspace_conversion_memory(
            data,
            bounds={"kx": (-1.0, 1.0), "ky": (-1.0, 1.0)},
            resolution={"kx": 0.0001, "ky": 0.0001},
        )

    assert not exc_info.value.estimate.is_safe


def test_kspace_conversion_estimate_validates_bounds_and_resolution(
    monkeypatch,
    anglemap,
) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5
    monkeypatch.setattr(
        _kspace_memory,
        "system_memory_budget",
        lambda: _memory_budget(),
    )

    assert _kspace_memory.validate_kspace_conversion_memory(
        data,
        bounds={"kx": (-1.0, 1.0), "ky": (-1.0, 1.0)},
        resolution={"kx": 1.0, "ky": 1.0},
    ).is_safe
    assert _conversion_estimate_stub(
        safe=True,
        final_bytes=8,
        peak_bytes=48,
    ).is_safe
    estimate_text = _kspace_ui.kspace_conversion_estimate_text(
        _conversion_estimate_stub(final_bytes=8, peak_bytes=48)
    )
    assert estimate_text.startswith("Output: scalar\n")
    assert "Final array:" in estimate_text
    assert "Available memory:" not in estimate_text
    unsafe_estimate_text = _kspace_ui.kspace_conversion_estimate_text(
        _conversion_estimate_stub(safe=False, final_bytes=8, peak_bytes=48),
    )
    assert "Open in ImageTool unavailable." in unsafe_estimate_text
    assert "Final array:" in unsafe_estimate_text
    assert "Available memory:" not in unsafe_estimate_text
    preview_estimate_text = _kspace_ui.kspace_conversion_estimate_text(
        _conversion_estimate_stub(safe=False, final_bytes=8, peak_bytes=48),
        preview=True,
    )
    assert "Preview unavailable." in preview_estimate_text
    assert "Available memory:" not in preview_estimate_text
    with pytest.raises(ValueError, match="finite"):
        _kspace_memory.estimate_kspace_conversion(
            data,
            bounds={"kx": (np.nan, 1.0)},
        )
    with pytest.raises(ValueError, match="increasing"):
        _kspace_memory.estimate_kspace_conversion(
            data,
            bounds={"kx": (1.0, -1.0)},
        )
    with pytest.raises(ValueError, match="positive"):
        _kspace_memory.estimate_kspace_conversion(
            data,
            resolution={"kx": 0.0},
        )


def test_kspace_conversion_estimate_uses_explicit_grid_directly(
    monkeypatch,
    anglemap,
) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5

    def _unexpected_estimate_bounds(self):
        del self
        raise AssertionError("explicit bounds should not estimate transformed bounds")

    def _unexpected_estimate_resolution(self, *args, **kwargs):
        del self, args, kwargs
        raise AssertionError("explicit resolution should not estimate resolution")

    monkeypatch.setattr(
        MomentumAccessor, "estimate_bounds", _unexpected_estimate_bounds
    )
    monkeypatch.setattr(
        MomentumAccessor,
        "estimate_resolution",
        _unexpected_estimate_resolution,
    )

    estimate = _kspace_memory.estimate_kspace_conversion(
        data,
        bounds={"kx": (-1.0, 1.0), "ky": (-2.0, 2.0)},
        resolution={"kx": 1.0, "ky": 2.0},
        memory=_memory_budget(),
    )

    assert estimate.axis_sizes == {"kx": 3, "ky": 3}
    assert estimate.output_sizes == {"eV": 3, "kx": 3, "ky": 3}
    assert estimate.total_points == 27
    assert estimate.final_bytes == 27 * 8


def test_kspace_conversion_console_group_stamping_focuses_rows() -> None:
    operations = (
        AssignScalarCoordOperation(coord_name="sample_temp", value=20.0),
        KspaceConfigurationOperation(configuration=AxesConfiguration.Type2),
        AssignScalarCoordOperation(coord_name="xi", value=0.0),
        KspaceInnerPotentialOperation(inner_potential=12.0),
        KspaceWorkFunctionOperation(work_function=4.2),
        KspaceSetNormalOperation(alpha=1.0, beta=2.0, delta=3.0),
        KspaceConvertOperation(bounds=None, resolution=None),
    )

    stamped = _kspace_conversion.stamp_kspace_conversion_groups(operations)

    assert [
        None if operation.group is None else operation.group.focus
        for operation in stamped
    ] == [
        None,
        "configuration",
        "input_coordinates",
        "inner_potential",
        "work_function",
        "normal_emission",
        "bounds_resolution",
    ]
    assert _kspace_ui.incomplete_kspace_conversion_edit_reason(operations[0]) is None
    assert (
        _kspace_conversion._focus_for_operation(QSelAggregationOperation(dims=("x",)))
        is None
    )
    assert (
        _kspace_conversion.stamp_kspace_conversion_groups(
            (
                KspaceWorkFunctionOperation(work_function=4.2),
                KspaceWorkFunctionOperation(work_function=4.3),
                KspaceSetNormalOperation(alpha=1.0, beta=2.0),
                KspaceConvertOperation(bounds=None, resolution=None),
            )
        )[0].group
        is None
    )
    duplicate_coordinate = stamp_operation_group(
        (
            AssignScalarCoordOperation(coord_name="xi", value=0.0),
            AssignScalarCoordOperation(coord_name="xi", value=1.0),
            KspaceSetNormalOperation(alpha=1.0, beta=2.0),
            KspaceConvertOperation(bounds=None, resolution=None),
        ),
        kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
    )
    assert (
        KspaceConversionDialog.operation_group_for_edit(duplicate_coordinate, 0) is None
    )
    unrelated_attribute = stamp_operation_group(
        (
            AssignAttrsOperation(attrs={"sample_temp": 20.0}),
            KspaceSetNormalOperation(alpha=1.0, beta=2.0),
            KspaceConvertOperation(bounds=None, resolution=None),
        ),
        kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
    )
    assert (
        KspaceConversionDialog.operation_group_for_edit(unrelated_attribute, 0) is None
    )


@pytest.mark.parametrize("wf", ["wf_auto", "wf_manual"])
@pytest.mark.parametrize("kind", ["map", "const_energy"])
@pytest.mark.parametrize("assignment", ["before", "after"])
def test_ktool(qtbot, anglemap, wf, kind, assignment) -> None:
    offset_dict = {"delta": 30.0, "xi": 20.0, "beta": 10.0}

    anglemap = anglemap.copy()

    def assign_attrs():
        anglemap.kspace.offsets = offset_dict
        if wf != "wf_auto":
            anglemap.kspace.work_function = 4.0

    if kind != "map":
        anglemap = anglemap.qsel(eV=-0.1)

    if assignment == "before":
        assign_attrs()

    win = ktool(
        anglemap,
        avec=erlab.lattice.abc2avec(6.97, 6.97, 8.685, 90, 90, 120),
        rotate_bz=30.0,
        cmap="terrain_r",
        execute=False,
    )
    _add_hidden_tool(qtbot, win)
    win.centering_combo.setCurrentText("I")
    if not win.data.kspace._has_hv:
        win.kz_spin.setValue(0.5)

    for k, v in offset_dict.items():
        if assignment == "before":
            assert np.isclose(win.offset_dict[k], v)
    if assignment == "after":
        _restore_ktool_offsets(win, offset_dict)

    if wf != "wf_auto":
        if assignment == "before":
            assert np.isclose(win._offset_spins["wf"].value(), 4.0)
        else:
            win._offset_spins["wf"].setValue(4.0)

    if assignment != "before":
        assign_attrs()
    anglemap_kconv = anglemap.kspace.convert()

    def _check_code_kconv(w: KspaceTool):
        code = w.copy_code()
        assert ".kspace.set_normal(" in code
        assert ".kspace.offsets =" not in code
        assert "psutil" not in code
        assert "KspaceConversionMemory" not in code
        namespace = _exec_generated_code(code, anglemap=anglemap)
        xr.testing.assert_identical(anglemap_kconv, namespace["anglemap_kconv"])

    _check_code_kconv(win)

    # The shared editor updates the pocket state through numeric controls and ROIs.
    roi = win.overlays.add_pocket()
    roi.setGeometry((0.1, 0.1), (0.2, 0.2), 0)
    assert win.overlays.state.pockets[0].center == pytest.approx((0.1, 0.1))
    win.overlays.inputs["pocket_x"].setValue(0.0)
    win.overlays.inputs["pocket_y"].setValue(0.2)
    assert roi.geometry()[0] == pytest.approx((0.0, 0.2))
    roi.sigRemoveRequested.emit(roi)
    assert win.overlays.state.pockets == []

    assert win.preview_symmetry_group.isEnabled()
    win.preview_symmetry_fold_spin.setValue(4)
    win.preview_symmetry_group.setChecked(True)
    win.update()

    # Show imagetool
    win.show_converted()
    win._itool.show()
    xr.testing.assert_identical(win._itool.slicer_area.data, anglemap_kconv)
    win._itool.close()

    # Test save & restore
    with tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/tool_save.h5"
        win.to_file(filename)

        win_restored = erlab.interactive.utils.ToolWindow.from_file(filename)
        _add_hidden_tool(qtbot, win_restored)
        assert isinstance(win_restored, KspaceTool)

        assert win.tool_status == win_restored.tool_status
        assert str(win_restored.info_text) == str(win.info_text)


def test_ktool_angle_energy_cut(qtbot, anglemap) -> None:
    cut = (
        anglemap.isel(alpha=slice(0, 4), eV=slice(0, 5)).qsel(beta=-8.3).copy(deep=True)
    )
    win = cut.kspace.interactive(data_name="cut", execute=False)
    _add_hidden_tool(qtbot, win)

    assert isinstance(win, KspaceTool)
    assert win.energy_group.isEnabled() is False
    assert win.bz_group.isEnabled() is False
    assert win.bz_group.isChecked() is False
    assert win.preview_symmetry_group.isEnabled() is False
    assert win.preview_symmetry_group.isChecked() is False

    assert win.images[0].data_array is not None
    assert win.images[0].data_array.dims == ("eV", "alpha")
    assert win.images[1].data_array is not None
    assert win.images[1].data_array.dims == ("eV", cut.kspace.slit_axis)

    expected = win._converted_output()

    win.show_converted()
    win._itool.show()
    xr.testing.assert_identical(win._itool.slicer_area.data, expected)
    win._itool.close()

    code = win.copy_code()
    namespace = _exec_generated_code(code, cut=cut.copy(deep=True))
    xr.testing.assert_identical(namespace["cut_kconv"], expected)

    updated = cut.copy(deep=True)
    updated.data = np.asarray(updated.data) + 1.0
    win.update_inputs({"data": updated})
    assert win.energy_group.isEnabled() is False
    assert win.bz_group.isEnabled() is False
    assert win.images[1].data_array is not None
    assert win.images[1].data_array.dims == ("eV", cut.kspace.slit_axis)


def test_ktool_unsafe_preview_clears_kspace_image(
    qtbot,
    monkeypatch,
    anglemap,
) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    assert win.images[1].data_array is not None

    estimate = _conversion_estimate_stub(safe=False, peak_bytes=16)
    estimate_calls = 0
    convert_calls = 0

    def _unsafe_estimate(*args, **kwargs):
        del args, kwargs
        nonlocal estimate_calls
        estimate_calls += 1
        return estimate

    def _unexpected_convert(*args, **kwargs):
        del args, kwargs
        nonlocal convert_calls
        convert_calls += 1
        raise AssertionError("unsafe preview conversion should not run")

    monkeypatch.setattr(
        _kspace_memory,
        "estimate_kspace_conversion",
        _unsafe_estimate,
    )
    monkeypatch.setattr(
        _kspace_memory,
        "system_memory_budget",
        lambda: estimate.memory,
    )
    monkeypatch.setattr(MomentumAccessor, "convert", _unexpected_convert)
    win.resolution_supergroup.setChecked(True)
    for spin in win._resolution_spins.values():
        spin.setValue(0.0001)

    win.update()

    qtbot.wait_until(lambda: win.images[1].data_array is None, timeout=2000)
    assert win.images[0].data_array is not None
    assert not win.preview_symmetry_group.isEnabled()
    assert not win.bz_group.isEnabled()
    assert estimate_calls == 1
    win._output_memory_estimate_timer.stop()
    win._flush_output_memory_estimate()
    assert win._memory_estimate_label.property("kspaceMemoryUnsafe") is True
    assert estimate_calls == 2
    assert convert_calls == 0


def test_ktool_preview_memory_estimate_uses_preview_data_synchronously(
    qtbot,
    monkeypatch,
    anglemap,
) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    win.resolution_supergroup.setChecked(True)

    preview_data = win._preview_angle_data()
    output_data, _ = win._prepare_output_conversion()
    large_budget = _memory_budget()
    preview_estimate = _kspace_memory.estimate_kspace_conversion(
        preview_data,
        bounds=win.bounds,
        resolution=win.resolution,
        memory=large_budget,
    )
    output_estimate = _kspace_memory.estimate_kspace_conversion(
        output_data,
        bounds=win.bounds,
        resolution=win.resolution,
        memory=large_budget,
    )
    assert output_estimate.total_points > preview_estimate.total_points

    monkeypatch.setattr(
        _kspace_memory,
        "system_memory_budget",
        lambda: large_budget,
    )
    estimated_dims: list[tuple[str, ...]] = []
    original_estimate = _kspace_memory.estimate_kspace_conversion

    def _record_estimate(data, **kwargs):
        estimated_dims.append(tuple(data.dims))
        return original_estimate(data, **kwargs)

    monkeypatch.setattr(
        _kspace_memory,
        "estimate_kspace_conversion",
        _record_estimate,
    )

    win.update()

    assert estimated_dims == [tuple(preview_data.dims)]
    assert estimated_dims[0] != tuple(output_data.dims)
    assert "eV" not in estimated_dims[0]
    win._output_memory_estimate_timer.stop()
    win._flush_output_memory_estimate()
    assert estimated_dims[:2] == [tuple(preview_data.dims), tuple(output_data.dims)]
    assert win._memory_estimate_label.property("kspaceMemoryUnsafe") is False


def test_ktool_preview_memory_estimate_runs_before_preview_conversion(
    qtbot,
    monkeypatch,
    anglemap,
) -> None:
    win = ktool(anglemap, execute=False)
    _add_hidden_tool(qtbot, win)
    win._invalidate_preview_memory_estimate()
    events: list[str] = []

    def _estimate(*args, **kwargs):
        del args, kwargs
        events.append("estimate")
        return _conversion_estimate_stub(safe=True)

    original_convert = MomentumAccessor.convert

    def _record_convert(self, *args, **kwargs):
        events.append("convert")
        return original_convert(self, *args, **kwargs)

    monkeypatch.setattr(
        _kspace_memory,
        "estimate_kspace_conversion",
        _estimate,
    )
    monkeypatch.setattr(MomentumAccessor, "convert", _record_convert)

    win.update()

    assert events[:2] == ["estimate", "convert"]


def test_ktool_preview_memory_estimate_cached_for_identical_state(
    qtbot,
    monkeypatch,
    anglemap,
) -> None:
    win = ktool(anglemap, execute=False)
    _add_hidden_tool(qtbot, win)
    win._invalidate_preview_memory_estimate()
    win._output_memory_estimate_timer.stop()
    monkeypatch.setattr(win, "_queue_output_memory_estimate", lambda **kwargs: None)

    estimate_calls = 0
    budget_calls = 0

    def _estimate(*args, **kwargs):
        del args, kwargs
        nonlocal estimate_calls
        estimate_calls += 1
        return _conversion_estimate_stub(safe=True, peak_bytes=32)

    def _budget():
        nonlocal budget_calls
        budget_calls += 1
        return _memory_budget()

    monkeypatch.setattr(
        _kspace_memory,
        "estimate_kspace_conversion",
        _estimate,
    )
    monkeypatch.setattr(
        _kspace_memory,
        "system_memory_budget",
        _budget,
    )

    win.update()
    win.update()
    win.update()

    assert estimate_calls == 1
    assert budget_calls == 2

    win._preview_memory_estimate = None
    win.update()
    assert estimate_calls == 2
    assert budget_calls == 2

    win.resolution_supergroup.setChecked(True)
    win.update()
    assert estimate_calls == 3


def test_ktool_full_output_unsafe_does_not_block_safe_preview(
    qtbot,
    monkeypatch,
    anglemap,
) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    win._invalidate_preview_memory_estimate()
    messages: list[tuple[tuple, dict]] = []

    def _estimate(data, **kwargs):
        del kwargs
        if "eV" in data.dims:
            return _conversion_estimate_stub(safe=False, peak_bytes=64)
        return _conversion_estimate_stub(safe=True, peak_bytes=16)

    monkeypatch.setattr(
        _kspace_memory,
        "estimate_kspace_conversion",
        _estimate,
    )
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        staticmethod(lambda *args, **kwargs: messages.append((args, kwargs)) or 0),
    )

    win.update()

    assert win.images[1].data_array is not None
    qtbot.wait_until(
        lambda: win._memory_estimate_label.property("kspaceMemoryUnsafe") is True,
        timeout=2000,
    )

    win.show_converted()

    assert messages
    assert win.images[1].data_array is not None
    assert getattr(win, "_itool", None) is None


def test_ktool_memory_label_uses_full_output_estimate(
    qtbot,
    monkeypatch,
    anglemap,
) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    preview_data = win._preview_angle_data()
    output_data = win._assign_params(win.data.copy(deep=False))
    large_budget = _memory_budget()
    preview_estimate = _kspace_memory.estimate_kspace_conversion(
        preview_data,
        bounds=win.bounds,
        resolution=win.resolution,
        memory=large_budget,
    )
    output_estimate = _kspace_memory.estimate_kspace_conversion(
        output_data,
        bounds=win.bounds,
        resolution=win.resolution,
        memory=large_budget,
    )
    assert output_estimate.final_bytes > preview_estimate.final_bytes

    monkeypatch.setattr(
        _kspace_memory,
        "system_memory_budget",
        lambda: large_budget,
    )

    win.update()

    assert win.images[1].data_array is not None
    assert win._output_memory_estimate is None
    qtbot.wait_until(lambda: win._output_memory_estimate is not None, timeout=2000)
    assert win._output_memory_estimate is not None
    assert win._output_memory_estimate.final_bytes == output_estimate.final_bytes
    assert win._output_memory_estimate.final_bytes != preview_estimate.final_bytes


def test_ktool_clear_memory_refusal_preview_without_angle_data(qtbot, anglemap) -> None:
    win = ktool(anglemap, execute=False)
    _add_hidden_tool(qtbot, win)

    win._clear_kspace_preview_for_memory_refusal()

    assert win.images[0].data_array is not None
    assert win.images[1].data_array is None
    assert not win.preview_symmetry_group.isEnabled()
    assert not win.bz_group.isEnabled()


def test_ktool_angle_slice_reflects_in_place_data_changes(qtbot, anglemap) -> None:
    win = ktool(anglemap, execute=False)
    _add_hidden_tool(qtbot, win)
    with QtCore.QSignalBlocker(win.width_spin):
        win.width_spin.setValue(3)

    first = win._angle_data().copy(deep=True)
    win.tool_data.values[...] += 1.0
    second = win._angle_data()

    xr.testing.assert_allclose(second, first + 1.0)


def test_ktool_preview_memory_estimate_recomputed_for_slice_change(
    qtbot,
    monkeypatch,
    anglemap,
) -> None:
    win = ktool(anglemap, execute=False)
    _add_hidden_tool(qtbot, win)
    win._invalidate_preview_memory_estimate()
    win._output_memory_estimate_timer.stop()
    monkeypatch.setattr(win, "_queue_output_memory_estimate", lambda **kwargs: None)
    estimated_dims: list[tuple[str, ...]] = []

    def _estimate(data, **kwargs):
        del kwargs
        estimated_dims.append(tuple(data.dims))
        return _conversion_estimate_stub(safe=True)

    monkeypatch.setattr(
        _kspace_memory,
        "estimate_kspace_conversion",
        _estimate,
    )

    win.update()
    win.update()
    assert estimated_dims == [("alpha", "beta")]

    win.width_spin.setValue(win.width_spin.value() + 1)
    win.update()

    assert len(estimated_dims) == 2
    assert estimated_dims[-1] == ("alpha", "beta")


def test_kspace_memory_estimate_labels_wrap(qtbot, anglemap) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    dialog_host = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, dialog_host)
    dialog = _add_kspace_conversion_dialog(qtbot, dialog_host.slicer_area)

    for label in (win._memory_estimate_label, dialog._memory_estimate_label):
        assert label.wordWrap()
        assert label.textFormat() == imagetool_dialogs.QtCore.Qt.TextFormat.PlainText
        assert label.alignment() & imagetool_dialogs.QtCore.Qt.AlignmentFlag.AlignTop
        assert label.minimumWidth() == 0
        assert (
            label.sizePolicy().horizontalPolicy()
            == imagetool_dialogs.QtWidgets.QSizePolicy.Policy.Expanding
        )


def test_ktool_unsafe_output_shows_blocking_error(
    qtbot,
    monkeypatch,
    anglemap,
) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    data.kspace.work_function = 4.5
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    messages: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        staticmethod(lambda *args, **kwargs: messages.append((args, kwargs)) or 0),
    )
    monkeypatch.setattr(
        _kspace_memory,
        "system_memory_budget",
        lambda: _memory_budget(total=4, available=2),
    )

    win.resolution_supergroup.setChecked(True)
    for spin in win._resolution_spins.values():
        spin.setValue(0.0001)

    win.show_converted()

    assert messages
    assert (
        messages[-1][1]["buttons"]
        == imagetool_dialogs.QtWidgets.QDialogButtonBox.StandardButton.Ok
    )
    assert getattr(win, "_itool", None) is None


@pytest.mark.parametrize("photon_energy_scan", [False, True])
def test_ktool_preview_supports_bz(qtbot, anglemap, photon_energy_scan) -> None:
    data = (
        generate_hvdep_cuts((8, 10, 7), hvrange=(20.0, 30.0), noise=False)
        if photon_energy_scan
        else anglemap.isel(eV=0)
    )
    tool = _add_hidden_tool(qtbot, ktool(data, execute=False))
    plane = np.zeros((2, 3))
    assert (
        tool._preview_supports_bz(xr.DataArray(plane, dims=("ky", "kx")))
        is not photon_energy_scan
    )
    assert (
        tool._preview_supports_bz(xr.DataArray(plane, dims=("kz", "kx")))
        is photon_energy_scan
    )
    assert not tool._preview_supports_bz(xr.DataArray(plane, dims=("eV", "kx")))
    assert not tool._preview_supports_bz(
        xr.DataArray(np.zeros((2, 3, 4)), dims=("eV", "ky", "kx"))
    )


@pytest.mark.parametrize(
    ("configuration", "coords", "reference_offsets", "initial_guess"),
    _NORMAL_EMISSION_CASES,
)
def test_ktool_normal_emission_updates_offsets(
    qtbot,
    anglemap,
    configuration: AxesConfiguration,
    coords: dict[str, float],
    reference_offsets: dict[str, float],
    initial_guess: list[float],
) -> None:
    data = _make_ktool_data(anglemap, configuration, coords)
    alpha_normal, beta_normal = _solve_normal_emission_angles(
        configuration, coords, reference_offsets, initial_guess
    )

    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    assert win.normal_emission_group.title() == "Normal Emission"

    win._offset_spins["delta"].setValue(reference_offsets["delta"])
    win._normal_emission_spins["alpha"].setValue(alpha_normal)
    win._normal_emission_spins["beta"].setValue(beta_normal)

    for key, expected in reference_offsets.items():
        assert np.isclose(win.offset_dict[key], expected)

    for key in set(reference_offsets) - {"delta"}:
        label = win._normal_emission_offset_labels[key]
        assert isinstance(label, imagetool_dialogs.QtWidgets.QLabel)
        assert label.objectName() == f"ktool{key.title()}OffsetValue"
        assert label.textInteractionFlags() & (
            imagetool_dialogs.QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )


@pytest.mark.parametrize(
    ("configuration", "coords", "reference_offsets", "initial_guess"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            {"xi": 7.25},
            {"delta": 12.5, "xi": 2.5, "beta": -3.75},
            [4.75, -3.75],
            id="Type1",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            {"xi": 6.75, "chi": -4.0},
            {"delta": -7.5, "chi": 1.25, "xi": 2.5},
            [-5.25, 4.25],
            id="Type2DA",
        ),
    ],
)
def test_ktool_normal_emission_spins_follow_restored_offsets(
    qtbot,
    anglemap,
    configuration: AxesConfiguration,
    coords: dict[str, float],
    reference_offsets: dict[str, float],
    initial_guess: list[float],
) -> None:
    data = _make_ktool_data(anglemap, configuration, coords)
    alpha_normal, beta_normal = _solve_normal_emission_angles(
        configuration, coords, reference_offsets, initial_guess
    )

    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    _restore_ktool_offsets(win, reference_offsets)

    assert win._normal_emission_spins["alpha"].value() == pytest.approx(
        alpha_normal, abs=1e-3
    )
    assert win._normal_emission_spins["beta"].value() == pytest.approx(
        beta_normal, abs=1e-3
    )


def test_ktool_normal_emission_zero_offsets_are_finite_for_da(qtbot, anglemap) -> None:
    data = _make_ktool_data(
        anglemap,
        AxesConfiguration.Type2DA,
        {"xi": 0.0, "chi": 0.0},
    )

    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    assert np.isfinite(win._normal_emission_spins["alpha"].value())
    assert np.isfinite(win._normal_emission_spins["beta"].value())
    assert win._normal_emission_spins["alpha"].value() == pytest.approx(0.0)
    assert win._normal_emission_spins["beta"].value() == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("configuration", "coords", "reference_offsets", "initial_guess"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            {"xi": 7.25},
            {"delta": 12.5, "xi": 2.5, "beta": -3.75},
            [4.75, -3.75],
            id="Type1",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            {"xi": 6.75, "chi": -4.0},
            {"delta": -7.5, "chi": 1.25, "xi": 2.5},
            [-5.25, 4.25],
            id="Type2DA",
        ),
    ],
)
def test_ktool_initial_normal_emission_seed(
    qtbot,
    anglemap,
    configuration: AxesConfiguration,
    coords: dict[str, float],
    reference_offsets: dict[str, float],
    initial_guess: list[float],
) -> None:
    data = _make_ktool_data(anglemap, configuration, coords)
    alpha_normal, beta_normal = _solve_normal_emission_angles(
        configuration, coords, reference_offsets, initial_guess
    )
    expected = data.copy(deep=True)
    expected.kspace.set_normal(alpha_normal, beta_normal)

    win = ktool(
        data,
        execute=False,
        initial_normal_emission=(alpha_normal, beta_normal),
    )
    _add_hidden_tool(qtbot, win)

    assert win._normal_emission_spins["alpha"].value() == pytest.approx(
        alpha_normal, abs=1e-3
    )
    assert win._normal_emission_spins["beta"].value() == pytest.approx(
        beta_normal, abs=1e-3
    )
    for key in expected.kspace._valid_offset_keys:
        assert win.offset_dict[key] == pytest.approx(expected.kspace.offsets[key])


def test_ktool_initial_delta_overrides_delta(qtbot, anglemap) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type2, {"xi": -6.5})
    alpha_normal, beta_normal = _solve_normal_emission_angles(
        AxesConfiguration.Type2,
        {"xi": -6.5},
        {"delta": -8.0, "xi": -1.75, "beta": 2.25},
        [-4.75, 2.25],
    )
    expected = data.copy(deep=True)
    expected.kspace.set_normal(alpha_normal, beta_normal, delta=14.5)

    win = ktool(
        data,
        execute=False,
        initial_normal_emission=(alpha_normal, beta_normal),
        initial_delta=14.5,
    )
    _add_hidden_tool(qtbot, win)

    assert win._offset_spins["delta"].value() == pytest.approx(14.5)
    for key in expected.kspace._valid_offset_keys:
        assert win.offset_dict[key] == pytest.approx(expected.kspace.offsets[key])


@pytest.mark.parametrize("kind", ["cut", "map", "hv"])
def test_kspace_conversion_dialog_code_and_result(qtbot, anglemap, kind) -> None:
    if kind == "cut":
        data = anglemap.qsel(eV=-0.1).copy(deep=True)
    elif kind == "map":
        data = anglemap.isel(alpha=slice(0, 5), beta=slice(0, 5), eV=slice(0, 5)).copy(
            deep=True
        )
    else:
        data = generate_hvdep_cuts((8, 10, 7), hvrange=(20.0, 30.0), noise=False)

    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)

    assert not {"delta", "xi", "beta", "chi"} & set(dialog._offset_spins)
    assert ("V0" in dialog._offset_spins) is data.kspace._has_hv

    operations = dialog.source_operations()
    assert isinstance(operations[-1], KspaceConvertOperation)
    assert any(isinstance(op, KspaceSetNormalOperation) for op in operations)
    assert all(
        operation.group is not None
        and operation.group.kind == _kspace_conversion.KSPACE_CONVERSION_GROUP_KIND
        for operation in operations
    )
    assert {operation.group.id for operation in operations if operation.group} == {
        operations[0].group.id
    }
    for index in range(len(operations)):
        assert operation_group_range(
            operations,
            index,
            kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
        ) == (0, len(operations))
    assert (
        any(isinstance(op, KspaceInnerPotentialOperation) for op in operations)
        is data.kspace._has_hv
    )

    code = dialog.make_code()
    assert ".copy(deep=False)" not in code
    assert "psutil" not in code
    assert "KspaceConversionMemory" not in code
    if not data.kspace._has_hv:
        assert ".kspace.inner_potential =" not in code

    source = data.copy(deep=True)
    namespace = _exec_generated_code(code, data=source)
    xr.testing.assert_allclose(
        dialog.process_data(data.copy(deep=True)),
        namespace["data_kconv"],
    )
    expected_source = data.copy(deep=True)
    for operation in operations[:-1]:
        expected_source = operation.apply(expected_source)
    xr.testing.assert_identical(namespace["data"], expected_source)


def test_kspace_conversion_dialog_unsafe_accept_shows_error(
    qtbot,
    monkeypatch,
    anglemap,
) -> None:
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)
    messages: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        staticmethod(lambda *args, **kwargs: messages.append((args, kwargs)) or 0),
    )
    monkeypatch.setattr(
        _kspace_memory,
        "system_memory_budget",
        lambda: _memory_budget(total=4, available=2),
    )
    dialog.resolution_supergroup.setChecked(True)
    for spin in dialog._resolution_spins.values():
        spin.setValue(0.0001)

    with pytest.raises(_kspace_memory.KspaceConversionMemoryError) as exc_info:
        dialog.preflight_data(data)

    assert dialog._handle_process_error(exc_info.value)

    assert messages
    assert (
        messages[-1][1]["buttons"]
        == imagetool_dialogs.QtWidgets.QDialogButtonBox.StandardButton.Ok
    )
    assert "Available physical memory" not in messages[-1][1]["informative_text"]
    assert "Peak estimate" not in messages[-1][1]["detailed_text"]
    assert "Reserve" not in messages[-1][1]["detailed_text"]
    assert "Swap" not in messages[-1][1]["detailed_text"]
    assert dialog._memory_estimate_label.property("kspaceMemoryUnsafe") is True


def test_kspace_conversion_dialog_estimate_defensive_paths(
    qtbot,
    monkeypatch,
    anglemap,
) -> None:
    data = _make_da_ktool_data(anglemap)
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)
    dialog._set_control_configuration(int(AxesConfiguration.Type2DA))

    estimate = dialog.conversion_estimate_for_data(data)

    assert estimate.is_safe
    with pytest.raises(ValueError, match="must be assigned: hv"):
        dialog._input_coordinates_for_data(data.drop_vars("hv"))
    dialog.preflight_data(data)
    assert not dialog._handle_process_error(RuntimeError("not a memory guard"))

    def _raise_estimate(_data):
        raise RuntimeError("estimate failed")

    monkeypatch.setattr(dialog, "conversion_estimate_for_data", _raise_estimate)
    dialog._update_memory_estimate()

    assert dialog._memory_estimate_label.property("kspaceMemoryUnsafe") is True


def test_kspace_conversion_dialog_seeds_from_newest_ktool(qtbot, anglemap) -> None:
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    first = ktool(data, execute=False)
    second = ktool(data, execute=False)
    _add_hidden_tool(qtbot, first)
    _add_hidden_tool(qtbot, second)
    first._offset_spins["wf"].setValue(3.25)
    second._offset_spins["wf"].setValue(4.75)
    second._offset_spins["delta"].setValue(12.5)
    second._angle_scale_spins["alpha"].setValue(1.2)
    second._angle_scale_spins["beta"].setValue(0.8)
    second._sync_normal_emission_spins()
    second.bounds_supergroup.setChecked(True)
    for value, spin in zip(
        (-0.12345, 0.23456),
        second._bound_spins.values(),
        strict=False,
    ):
        spin.setValue(value)
    second.resolution_supergroup.setChecked(True)
    second.res_npts_check.setChecked(True)
    for value, spin in zip(
        (0.12345, 0.23456),
        second._resolution_spins.values(),
        strict=False,
    ):
        spin.setValue(value)
    win.slicer_area.add_tool_window(first)
    win.slicer_area.add_tool_window(second)

    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)

    assert dialog._offset_spins["wf"].value() == pytest.approx(4.75)
    assert dialog._normal_delta == pytest.approx(12.5)
    assert dialog.normal_emission == pytest.approx(
        second._current_normal_emission_angles()
    )
    assert dialog._control_data.kspace.alpha_scale == pytest.approx(1.2)
    assert dialog._control_data.kspace.beta_scale == pytest.approx(0.8)
    assert dialog.res_npts_check.isChecked() is True
    assert list(dialog._resolution_spins) == list(second._resolution_spins)
    assert dialog.bounds_supergroup.isChecked() is True
    assert [spin.value() for spin in dialog._bound_spins.values()] == pytest.approx(
        [spin.value() for spin in second._bound_spins.values()]
    )
    assert [
        spin.value() for spin in dialog._resolution_spins.values()
    ] == pytest.approx([spin.value() for spin in second._resolution_spins.values()])
    set_normal = next(
        operation
        for operation in dialog.source_operations()
        if isinstance(operation, KspaceSetNormalOperation)
    )
    assert set_normal.alpha_scale == pytest.approx(1.2)
    assert set_normal.beta_scale == pytest.approx(0.8)


def test_kspace_conversion_dialog_uses_seeded_scales_for_auto_bounds(
    qtbot, anglemap
) -> None:
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    child = ktool(data, execute=False)
    _add_hidden_tool(qtbot, child)
    child._angle_scale_spins["alpha"].setValue(1.7)
    child._angle_scale_spins["beta"].setValue(0.6)
    win.slicer_area.add_tool_window(child)

    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)

    expected_data = dialog._parameterized_data(dialog._control_data.copy(deep=False))
    expected_bounds = expected_data.kspace.estimate_bounds()

    assert [
        dialog._bound_spins[f"{axis}{index}"].value()
        for axis in dialog._control_data.kspace.momentum_axes
        for index in range(2)
    ] == pytest.approx(
        [
            expected_bounds[axis][index]
            for axis in dialog._control_data.kspace.momentum_axes
            for index in range(2)
        ],
        abs=5e-5,
    )


def test_kspace_conversion_dialog_seeds_hv_inner_potential_from_ktool(
    qtbot,
    monkeypatch,
) -> None:
    data = generate_hvdep_cuts((8, 10, 7), hvrange=(20.0, 30.0), noise=False)
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    child = ktool(data, execute=False)
    _add_hidden_tool(qtbot, child)
    child._offset_spins["V0"].setValue(14.0)
    win.slicer_area.add_tool_window(child)

    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)

    assert dialog._offset_spins["V0"].value() == pytest.approx(14.0)

    manager = SimpleNamespace(
        target_from_slicer_area=lambda slicer_area: "target",
        _node_for_target=lambda target: SimpleNamespace(
            _childtool_indices=("missing", "child")
        ),
        get_childtool=lambda uid: (
            child if uid == "child" else (_ for _ in ()).throw(RuntimeError)
        ),
    )
    monkeypatch.setattr(
        erlab.interactive.imagetool.manager, "_manager_instance", manager
    )
    assert dialog._newest_child_ktool() is child
    dialog.focus_operation_group_control("inner_potential")

    operations = stamp_operation_group(
        (
            KspaceInnerPotentialOperation(inner_potential=13.0),
            KspaceSetNormalOperation(
                alpha=1.0,
                beta=2.0,
                delta=3.0,
                alpha_scale=1.1,
                beta_scale=0.9,
            ),
            KspaceConvertOperation(bounds=None, resolution=None),
        ),
        kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
    )
    dialog.restore_transform_operations(operations)
    assert dialog._offset_spins["V0"].value() == pytest.approx(13.0)
    assert dialog._control_data.kspace.alpha_scale == pytest.approx(1.1)
    assert dialog._control_data.kspace.beta_scale == pytest.approx(0.9)
    with pytest.raises(ValueError, match="complete kspace conversion"):
        dialog.restore_transform_operation(operations[0])


def test_kspace_conversion_dialog_restore_scales_recalculates_auto_bounds(
    qtbot, anglemap
) -> None:
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)

    operations = stamp_operation_group(
        (
            KspaceSetNormalOperation(
                alpha=1.0,
                beta=2.0,
                delta=3.0,
                alpha_scale=1.6,
                beta_scale=0.7,
            ),
            KspaceConvertOperation(bounds=None, resolution=None),
        ),
        kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
    )

    dialog.restore_transform_operations(operations)

    expected_data = dialog._parameterized_data(dialog._control_data.copy(deep=False))
    expected_bounds = expected_data.kspace.estimate_bounds()

    assert [
        dialog._bound_spins[f"{axis}{index}"].value()
        for axis in dialog._control_data.kspace.momentum_axes
        for index in range(2)
    ] == pytest.approx(
        [
            expected_bounds[axis][index]
            for axis in dialog._control_data.kspace.momentum_axes
            for index in range(2)
        ],
        abs=5e-5,
    )


def test_kspace_conversion_dialog_restores_unordered_setup_group(
    qtbot, monkeypatch, anglemap
) -> None:
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    win = erlab.interactive.itool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    dialog = _add_kspace_conversion_dialog(qtbot, win.slicer_area)
    axes = tuple(dialog._control_data.kspace.momentum_axes)
    bounds = dict.fromkeys(axes, (-0.03, 0.04))
    resolution = dict.fromkeys(axes, 0.02)
    operations = stamp_operation_group(
        (
            KspaceWorkFunctionOperation(work_function=4.2),
            KspaceSetNormalOperation(alpha=1.0, beta=2.0, delta=3.0),
            KspaceConfigurationOperation(configuration=AxesConfiguration.Type1),
            KspaceConvertOperation(bounds=bounds, resolution=resolution),
        ),
        kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
    )
    unmarked = strip_operation_groups(operations)

    with pytest.raises(ValueError, match="can only restore one"):
        imagetool_dialogs.DataTransformDialog.restore_transform_operations(
            SimpleNamespace(restore_transform_operation=lambda operation: None),
            operations[:2],
        )
    with pytest.raises(ValueError, match="Invalid kspace configuration"):
        dialog._set_configuration_combo(999)
    with imagetool_dialogs.QtCore.QSignalBlocker(dialog.configuration_combo):
        dialog.configuration_combo.setCurrentIndex(-1)
    assert dialog.current_configuration == dialog._control_data.kspace.configuration
    dialog._set_configuration_combo(int(AxesConfiguration.Type1))
    dialog._handle_configuration_changed()
    assert dialog.current_configuration == AxesConfiguration.Type1

    assert KspaceConversionDialog.operation_group_for_edit(unmarked, 0) is None
    duplicate_normal = stamp_operation_group(
        (
            KspaceSetNormalOperation(alpha=1.0, beta=2.0),
            KspaceSetNormalOperation(alpha=3.0, beta=4.0),
            KspaceConvertOperation(bounds=None, resolution=None),
        ),
        kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
    )
    assert KspaceConversionDialog.operation_group_for_edit(duplicate_normal, 0) is None
    extra_convert = stamp_operation_group(
        (
            KspaceSetNormalOperation(alpha=1.0, beta=2.0),
            KspaceConvertOperation(bounds=None, resolution=None),
            KspaceConvertOperation(bounds=None, resolution=None),
        ),
        kind=_kspace_conversion.KSPACE_CONVERSION_GROUP_KIND,
    )
    assert KspaceConversionDialog.operation_group_for_edit(extra_convert, 0) is None

    for index in range(len(operations)):
        assert KspaceConversionDialog.operation_group_for_edit(
            operations,
            index,
        ) == (0, len(operations))

    with pytest.raises(ValueError, match="complete kspace conversion"):
        dialog.restore_transform_operations(unmarked)
    dialog.restore_transform_operations(operations)

    assert dialog.current_configuration == AxesConfiguration.Type1
    assert dialog._offset_spins["wf"].value() == pytest.approx(4.2)
    assert dialog.normal_emission == pytest.approx((1.0, 2.0))
    assert dialog._normal_delta == pytest.approx(3.0)
    assert dialog.bounds is not None
    for axis, values in bounds.items():
        assert dialog.bounds[axis] == pytest.approx(values)
    assert dialog.resolution is not None
    for axis, value in resolution.items():
        assert dialog.resolution[axis] == pytest.approx(value)
    assert dialog._validate() == imagetool_dialogs.QtWidgets.QDialog.DialogCode.Accepted
    for focus in (
        "configuration",
        "work_function",
        "inner_potential",
        "normal_emission",
        "bounds_resolution",
        None,
    ):
        dialog.focus_operation_group_control(focus)

    monkeypatch.setattr(dialog, "_copy_data_name", lambda: "not a valid name")
    source = data.copy(deep=True)
    code = dialog.make_code()
    namespace = _exec_generated_code(code, data=source)
    xr.testing.assert_allclose(
        namespace["data_kconv"],
        dialog.process_data(data.copy(deep=True)),
    )
    expected_source = data.copy(deep=True)
    for operation in operations[:-1]:
        expected_source = operation.apply(expected_source)
    xr.testing.assert_identical(namespace["data"], expected_source)

    spec = full_data(*operations)
    display_code = spec.display_code(parent_data=data)
    assert display_code is not None
    namespace = _exec_generated_code(display_code, data=data.copy(deep=True))
    xr.testing.assert_allclose(
        namespace["derived"],
        spec.apply(data.copy(deep=True)),
    )

    class LayoutReturningNone:
        def __init__(self) -> None:
            self._count = 1

        def count(self) -> int:
            return self._count

        def takeAt(self, _index: int) -> None:
            self._count = 0
            return

    KspaceConversionDialog._clear_layout(LayoutReturningNone())


@pytest.mark.parametrize(
    ("configuration", "coords", "reference_offsets"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            {"xi": 7.25},
            {"delta": 12.5, "xi": 2.5, "beta": -3.75},
            id="Type1",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            {"xi": 6.75, "chi": -4.0},
            {"delta": -7.5, "chi": 1.25, "xi": 2.5},
            id="Type2DA",
        ),
    ],
)
def test_ktool_copy_code_uses_set_normal(
    qtbot,
    anglemap,
    configuration: AxesConfiguration,
    coords: dict[str, float],
    reference_offsets: dict[str, float],
) -> None:
    data = _make_ktool_data(anglemap, configuration, coords)
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    _restore_ktool_offsets(win, reference_offsets)

    code = win.copy_code()
    assert ".kspace.set_normal(" in code
    assert ".kspace.offsets =" not in code

    input_name = str(win._argnames["data"])
    if not erlab.utils.misc._is_valid_identifier(input_name):
        input_name = "data"
    assert ".copy(deep=False)" not in code
    assert f"{input_name}.kspace.set_normal(" in code
    assert f"{input_name}_kconv = {input_name}.kspace.convert(" in code

    source = data.copy(deep=True)
    namespace = _exec_generated_code(code, **{input_name: source})

    expected_setup = win._assign_params(data.copy(deep=True))
    expected = expected_setup.kspace.convert(
        bounds=win.bounds,
        resolution=win.resolution,
    )

    xr.testing.assert_allclose(expected, namespace[f"{input_name}_kconv"])
    xr.testing.assert_allclose(namespace[input_name], expected_setup)
    for key, value in expected_setup.kspace.offsets.items():
        assert namespace[input_name].kspace.offsets[key] == pytest.approx(
            value,
            abs=1e-4,
        )


@pytest.mark.parametrize(
    ("target_configuration", "expected_offsets", "expected_axes"),
    [
        (
            AxesConfiguration.Type2,
            {"delta", "xi", "beta", "wf"},
            {"ky"},
        ),
        (
            AxesConfiguration.Type2DA,
            {"delta", "chi", "xi", "wf"},
            {"kx", "ky"},
        ),
    ],
)
def test_ktool_configuration_combo_rebuilds_controls_and_code(
    qtbot,
    anglemap,
    target_configuration: AxesConfiguration,
    expected_offsets: set[str],
    expected_axes: set[str],
) -> None:
    data = _make_da_ktool_data(anglemap)
    win = ktool(data, data_name="scan", execute=False)
    _add_hidden_tool(qtbot, win)

    assert win.configuration_combo.count() == len(AxesConfiguration)
    index = win.configuration_combo.findData(int(target_configuration))
    assert index >= 0
    win.configuration_combo.setCurrentIndex(index)

    assert win.data.kspace.configuration == target_configuration
    assert set(win.tool_status.offsets) == expected_offsets
    assert set(win._offset_spins) == expected_offsets & {"delta", "V0", "wf"}
    assert set(win._normal_emission_offset_values) == expected_offsets - set(
        win._offset_spins
    )
    assert set(win._resolution_spins) == expected_axes
    assert win.tool_status.configuration == int(target_configuration)

    code = win.copy_code()
    assert f".kspace.as_configuration({int(target_configuration)})" in code
    assert ".copy(deep=False)" not in code
    assert ".kspace.set_normal(" in code
    assert ".kspace.convert(" in code
    assert code.splitlines()[0] == (
        f"processed_data = scan.kspace.as_configuration({int(target_configuration)})"
    )
    namespace = _exec_generated_code(code, scan=data.copy(deep=True))
    xr.testing.assert_allclose(namespace["scan_kconv"], win._converted_output())
    xr.testing.assert_identical(namespace["scan"], data)


def test_ktool_configuration_state_edges(qtbot, anglemap) -> None:
    data = _make_da_ktool_data(anglemap)
    win = ktool(data, data_name="scan", execute=False)
    _add_hidden_tool(qtbot, win)

    with imagetool_dialogs.QtCore.QSignalBlocker(win.configuration_combo):
        win.configuration_combo.setCurrentIndex(-1)
    assert win.current_configuration == win.data.kspace.configuration
    win._set_configuration_combo(win.data.kspace.configuration)
    with pytest.raises(ValueError, match="Invalid kspace configuration"):
        win._set_configuration_combo(999)
    win._handle_configuration_changed()

    status = win.tool_status
    win.tool_status = status.model_copy(
        update={
            "configuration": int(AxesConfiguration.Type2DA),
            "offsets": {**status.offsets, "unused": 1.0},
            "angle_scales": {**status.angle_scales, "unused": 1.0},
            "bounds": {**status.bounds, "unused": 1.0},
            "resolution": {**status.resolution, "unused": 1.0},
        }
    )

    assert win.data.kspace.configuration == AxesConfiguration.Type2DA

    class LayoutReturningNone:
        def __init__(self) -> None:
            self._count = 1

        def count(self) -> int:
            return self._count

        def takeAt(self, _index: int) -> None:
            self._count = 0
            return

    KspaceTool._clear_layout(LayoutReturningNone())


def test_ktool_configuration_state_round_trip_output_provenance_and_update_inputs(
    qtbot, anglemap
) -> None:
    data = _make_da_ktool_data(anglemap)
    win = ktool(data, data_name="scan", execute=False)
    _add_hidden_tool(qtbot, win)
    target_configuration = AxesConfiguration.Type2DA
    win.configuration_combo.setCurrentIndex(
        win.configuration_combo.findData(int(target_configuration))
    )

    converted = win.output_imagetool_data(KspaceTool.Output.CONVERTED)
    assert converted is not None
    spec = win.output_imagetool_provenance(KspaceTool.Output.CONVERTED, converted)
    assert spec is not None
    assert [operation.op for operation in spec.operations] == [
        "kspace_configuration",
        "kspace_set_normal",
        "kspace_convert",
    ]
    code = spec.display_code()
    assert code is not None
    assert ".kspace.as_configuration(4)" in code
    namespace = _exec_generated_code(code, scan=data.copy(deep=True))
    xr.testing.assert_allclose(namespace["scan_kconv"], converted)

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/tool_save.h5"
        win.to_file(filename)
        win_restored = erlab.interactive.utils.ToolWindow.from_file(filename)
        _add_hidden_tool(qtbot, win_restored)
        assert isinstance(win_restored, KspaceTool)
        assert win_restored.data.kspace.configuration == target_configuration
        assert win_restored.tool_status.configuration == int(target_configuration)

    updated = data.copy(deep=True)
    updated.data = np.asarray(updated.data) + 1.0
    win.update_inputs({"data": updated})
    assert win._source_configuration == int(AxesConfiguration.Type1DA)
    assert win.data.kspace.configuration == target_configuration
    xr.testing.assert_allclose(
        win.tool_data,
        updated.kspace.as_configuration(target_configuration),
    )


def test_ktool_output_provenance_uses_converted_output_name(qtbot) -> None:
    data = generate_hvdep_cuts((15, 30, 20), hvrange=(20.0, 30.0), noise=False)
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    converted = win.output_imagetool_data(KspaceTool.Output.CONVERTED)
    assert converted is not None

    spec = win.output_imagetool_provenance(KspaceTool.Output.CONVERTED, converted)
    assert spec is not None

    input_name = str(win._argnames["data"])
    if not erlab.utils.misc._is_valid_identifier(input_name):
        input_name = "data"

    assert spec.active_name == f"{input_name}_kconv"
    code = spec.display_code()
    assert code is not None
    assert f"{input_name}_kconv" in code
    assert ".kspace.set_normal(" in code
    assert "alpha_scale" not in code
    assert "beta_scale" not in code


def test_ktool_conversion_changes_exclude_preview_settings(
    qtbot, anglemap, monkeypatch
):
    win = ktool(anglemap, execute=False)
    _add_hidden_tool(qtbot, win)
    steps = win._copy_operations()
    changes = []
    monkeypatch.setattr(
        win,
        "_notify_output_settings_changed",
        lambda _, edit: changes.append(edit.apply(steps)[-1].jacobian),
    )
    monkeypatch.setattr(
        KspaceConvertOperation, "evaluate", lambda *_: pytest.fail("Full conversion")
    )
    win.width_spin.setValue(3)
    win.preview_symmetry_group.setChecked(True)
    win.overlays.add_pocket()
    win.update()
    assert changes == []

    win.jacobian_check.setChecked(True)
    win.jacobian_check.setChecked(False)
    assert changes == [True, False]


def test_ktool_restores_source_scale_when_conversion_resets_it(qtbot, anglemap):
    data = _make_da_ktool_data(anglemap)
    data.kspace.alpha_scale = 1.25
    source = data.copy(deep=True)
    win = ktool(data, data_name="scan", execute=False)
    _add_hidden_tool(qtbot, win)
    win._angle_scale_spins["alpha"].setValue(1.0)
    data.values[...] += 1.0
    xr.testing.assert_identical(win._calculation_inputs()["data"], source)

    restored = erlab.interactive.utils.ToolWindow.from_dataset(win.to_dataset())
    _add_hidden_tool(qtbot, restored)
    assert restored._calculation_inputs()["data"].kspace.alpha_scale == 1.25
    assert restored.tool_data.kspace.alpha_scale == 1.0
    code = restored.copy_code()
    assert "alpha_scale=1.0" in code
    namespace = _exec_generated_code(code, scan=source)
    xr.testing.assert_identical(namespace["scan_kconv"], restored._converted_output())


def test_ktool_angle_scales_are_set_normal_provenance_kwargs(qtbot, anglemap) -> None:
    data = _make_da_ktool_data(anglemap)
    win = ktool(data, data_name="scan", execute=False)
    _add_hidden_tool(qtbot, win)

    win._angle_scale_spins["alpha"].setValue(1.25)
    win._angle_scale_spins["beta"].setValue(0.75)

    converted = win.output_imagetool_data(KspaceTool.Output.CONVERTED)
    assert converted is not None
    spec = win.output_imagetool_provenance(KspaceTool.Output.CONVERTED, converted)
    assert spec is not None

    set_normal = next(
        operation
        for operation in spec.operations
        if isinstance(operation, KspaceSetNormalOperation)
    )
    assert set_normal.alpha_scale == pytest.approx(1.25)
    assert set_normal.beta_scale == pytest.approx(0.75)

    code = spec.display_code()
    assert code is not None
    assert ".kspace.set_normal(" in code
    assert "alpha_scale=1.25" in code
    assert "beta_scale=0.75" in code
    assert "angle_scales" not in code
    namespace = _exec_generated_code(code, scan=data.copy(deep=True))
    xr.testing.assert_allclose(namespace["scan_kconv"], converted)

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/tool_save.h5"
        win.to_file(filename)
        restored = erlab.interactive.utils.ToolWindow.from_file(filename)
        _add_hidden_tool(qtbot, restored)
        assert isinstance(restored, KspaceTool)
        assert restored.data.kspace.alpha_scale == pytest.approx(1.25)
        assert restored.data.kspace.beta_scale == pytest.approx(0.75)
        assert restored.tool_status.angle_scales["alpha"] == pytest.approx(1.25)
        assert restored.tool_status.angle_scales["beta"] == pytest.approx(0.75)


@pytest.mark.parametrize("show_controls", [False, True])
def test_ktool_angle_scale_control_visibility(
    qtbot, anglemap, show_controls: bool
) -> None:
    options_model = AppOptions(ktool={"show_angle_scale_controls": show_controls})
    win = ktool(anglemap, options_model=options_model, execute=False)
    _add_hidden_tool(qtbot, win)
    layout = win.offsets_group.layout()

    for spin in win._angle_scale_spins.values():
        assert layout.isRowVisible(spin) is show_controls
    assert not layout.isRowVisible(win._angle_scale_summary)


def test_ktool_hidden_angle_scales_restore_and_remain_active(qtbot, anglemap) -> None:
    options_model = AppOptions(ktool={"show_angle_scale_controls": False})
    win = ktool(
        anglemap,
        data_name="scan",
        options_model=options_model,
        execute=False,
    )
    _add_hidden_tool(qtbot, win)
    win._angle_scale_spins["alpha"].setValue(1.25)
    win._angle_scale_spins["beta"].setValue(0.75)
    saved = win.to_dataset()

    restored = erlab.interactive.utils.ToolWindow.from_dataset(
        saved, options_model=options_model
    )
    _add_hidden_tool(qtbot, restored)
    assert isinstance(restored, KspaceTool)
    layout = restored.offsets_group.layout()

    assert all(
        not layout.isRowVisible(spin) for spin in restored._angle_scale_spins.values()
    )
    assert layout.isRowVisible(restored._angle_scale_summary)
    assert restored.data.kspace.alpha_scale == pytest.approx(1.25)
    assert restored.data.kspace.beta_scale == pytest.approx(0.75)
    assert restored.tool_status.angle_scales == pytest.approx(
        {"alpha": 1.25, "beta": 0.75}
    )

    code = restored.copy_code()
    assert "alpha_scale=1.25" in code
    assert "beta_scale=0.75" in code
    namespace = _exec_generated_code(code, scan=anglemap.copy(deep=True))
    xr.testing.assert_allclose(namespace["scan_kconv"], restored._converted_output())


@pytest.mark.parametrize(
    ("source_configuration", "missing_configuration"),
    [
        pytest.param(AxesConfiguration.Type2DA, False, id="same-configuration"),
        pytest.param(AxesConfiguration.Type2DA, True, id="missing-configuration"),
        pytest.param(AxesConfiguration.Type1DA, False, id="changed-configuration"),
    ],
)
def test_ktool_restore_prepares_referenced_data_from_saved_coordinates(
    qtbot,
    anglemap,
    source_configuration: AxesConfiguration,
    missing_configuration: bool,
) -> None:
    source_data = (
        _make_da_ktool_data(anglemap)
        .isel(beta=0)
        .drop_vars(("xi", "chi"))
        .copy(deep=True)
    )
    source_data.attrs["configuration"] = int(source_configuration)
    if missing_configuration:
        source_data.attrs.pop("configuration")
    saved_data = (
        _kspace_conversion.assign_kspace_configuration(
            source_data, source_configuration
        )
        .assign_coords(xi=0.0, chi=0.0)
        .kspace.as_configuration(AxesConfiguration.Type2DA)
    )
    tool = ktool(saved_data, data_name="scan", execute=False)
    _add_hidden_tool(qtbot, tool)

    status = tool.tool_status
    source_input_coordinates = dict(status.source_input_coordinates)
    source_input_coordinates.update({"xi": None, "chi": None})
    tool.tool_status = status.model_copy(
        update={
            "source_configuration": int(source_configuration),
            "source_configuration_missing": missing_configuration,
            "source_input_coordinates": source_input_coordinates,
        }
    )
    tool.set_script_inputs(
        (
            ScriptInput(
                name="data",
                source_spec=full_data().model_dump(mode="json"),
            ),
        ),
        primary_input="data",
        state="fresh",
    )
    expected = tool._converted_output()
    saved = tool.to_dataset()
    saved.attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR] = json.dumps(
        {_persistence_constants.SAVED_TOOL_DATA_NAME: {"kind": "parent_source"}}
    )
    saved_tool_data = saved[_persistence_constants.SAVED_TOOL_DATA_NAME]
    assert saved_tool_data.dims == ("alpha", "eV")
    assert float(saved_tool_data.xi) == pytest.approx(0.0)
    assert float(saved_tool_data.chi) == pytest.approx(0.0)
    assert "xi" not in source_data.coords
    assert "chi" not in source_data.coords

    restored = erlab.interactive.utils.ToolWindow.from_dataset(
        saved,
        _source_parent_data=source_data,
        _materialize_tool_data_references=True,
        _defer_restore_work=True,
    )
    _add_hidden_tool(qtbot, restored)

    assert isinstance(restored, KspaceTool)
    assert restored.data.kspace.configuration == AxesConfiguration.Type2DA
    assert restored._source_configuration == int(source_configuration)
    assert restored.input_coordinates == pytest.approx(
        {
            "hv": float(source_data.hv),
            "beta": float(source_data.beta),
            "xi": 0.0,
            "chi": 0.0,
        }
    )
    assert "xi" not in restored._source_input_data.coords
    assert "chi" not in restored._source_input_data.coords
    assert ("configuration" not in restored._source_input_data.attrs) is (
        missing_configuration
    )
    if not missing_configuration:
        assert restored._source_input_data.kspace.configuration == source_configuration
    assert restored.tool_status.source_input_coordinates == {
        "hv": pytest.approx(float(source_data.hv)),
        "beta": pytest.approx(float(source_data.beta)),
        "xi": None,
        "chi": None,
    }
    assert "xi" not in source_data.coords
    assert "chi" not in source_data.coords
    xr.testing.assert_allclose(restored._converted_output(), expected)


@pytest.mark.parametrize(
    ("missing_input", "error_match"),
    [
        pytest.param(
            "configuration",
            "Missing momentum-conversion configuration",
            id="configuration",
        ),
        pytest.param(
            "coordinates",
            "Missing scalar momentum-conversion input coordinates",
            id="coordinates",
        ),
    ],
)
def test_ktool_restore_rejects_unrecoverable_referenced_data(
    qtbot, anglemap, missing_input: str, error_match: str
) -> None:
    source_data = (
        _make_da_ktool_data(anglemap)
        .isel(beta=0)
        .drop_vars(("xi", "chi"))
        .copy(deep=True)
    )
    source_data.attrs["configuration"] = int(AxesConfiguration.Type2DA)
    saved_data = source_data.assign_coords(xi=0.0, chi=0.0)
    tool = ktool(saved_data, execute=False)
    _add_hidden_tool(qtbot, tool)
    tool.set_script_inputs(
        (
            ScriptInput(
                name="data",
                source_spec=full_data().model_dump(mode="json"),
            ),
        ),
        primary_input="data",
        state="fresh",
    )

    status_update: dict[str, object] = {"input_coordinates": {}}
    if missing_input == "configuration":
        source_data.attrs.pop("configuration")
        status_update = {"source_configuration": None}
    saved = tool.to_dataset()
    saved.attrs["tool_state"] = tool.tool_status.model_copy(
        update=status_update
    ).model_dump_json()
    saved.attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR] = json.dumps(
        {_persistence_constants.SAVED_TOOL_DATA_NAME: {"kind": "parent_source"}}
    )

    with pytest.raises(ValueError, match=error_match):
        erlab.interactive.utils.ToolWindow.from_dataset(
            saved,
            _source_parent_data=source_data,
            _materialize_tool_data_references=True,
            _defer_restore_work=True,
        )


def test_ktool_copy_code_aliases_expression_input_names(qtbot) -> None:
    data = generate_hvdep_cuts((15, 30, 20), hvrange=(20.0, 30.0), noise=False)
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    input_provenance = script(
        start_label="Start from watched variable 'my_data'",
        seed_code="derived = my_data.astype(np.float64)",
        active_name="derived",
    )
    win.set_script_inputs(
        (
            ScriptInput(
                name="input_data",
                provenance_spec=input_provenance.model_dump(mode="json"),
            ),
        ),
        primary_input="input_data",
    )

    code = win.copy_code()

    assert "input_data = my_data.astype(np.float64)" in code
    assert ".copy(deep=False)" not in code
    assert "input_data.kspace.set_normal(" in code
    assert "input_data_kconv = input_data.kspace.convert(" in code
    assert "astype(np.float64)_kconv" not in code
    namespace = _exec_generated_code(
        code,
        my_data=data.copy(deep=True),
        np=np,
    )
    xr.testing.assert_allclose(namespace["input_data_kconv"], win._converted_output())


def test_ktool_copy_code_replays_script_input_provenance(qtbot) -> None:
    data = generate_hvdep_cuts((15, 30, 20), hvrange=(20.0, 30.0), noise=False)
    source = selection(IselOperation(kwargs={"alpha": slice(2, 24)}))
    source_data = source.apply(data)
    win = ktool(source_data, execute=False)
    _add_hidden_tool(qtbot, win)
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

    assert "hv=slice" not in code
    assert "alpha=slice" in code
    namespace = _exec_generated_code(code, data=data.copy(deep=True))
    expected = win._assign_params(source_data.copy(deep=True)).kspace.convert(
        bounds=win.bounds, resolution=win.resolution
    )
    xr.testing.assert_allclose(expected, namespace["data_kconv"])


def test_ktool_update_rate_limited(qtbot, anglemap, monkeypatch) -> None:
    win = ktool(anglemap, execute=False)
    _add_hidden_tool(qtbot, win)

    # Allow any startup-triggered delayed update to finish before counting.
    wait_ms = int(1000 / win._UPDATE_LIMIT_HZ) + 50
    qtbot.wait(wait_ms)

    call_count = 0
    original_get_data = win.get_data

    def _counting_get_data():
        nonlocal call_count
        call_count += 1
        return original_get_data()

    monkeypatch.setattr(win, "get_data", _counting_get_data)

    spin = win._offset_spins["delta"]
    base = spin.value()
    spin.setValue(base + 0.01)
    spin.setValue(base + 0.02)
    spin.setValue(base + 0.03)

    qtbot.wait_until(lambda: call_count == 1, timeout=2000)
    qtbot.wait(wait_ms)
    assert call_count == 1

    win.update()
    assert call_count == 2


def test_ktool_deferred_restore_queues_preview_update(
    qtbot, anglemap, monkeypatch
) -> None:
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    saved = win.to_dataset()
    calls: list[KspaceTool] = []
    original = KspaceTool._update_now

    def _tracked_update_now(self: KspaceTool) -> None:
        calls.append(self)
        original(self)

    monkeypatch.setattr(KspaceTool, "_update_now", _tracked_update_now)

    restored = erlab.interactive.utils.ToolWindow.from_dataset(
        saved,
        _defer_restore_work=True,
    )
    _add_hidden_tool(qtbot, restored)
    assert isinstance(restored, KspaceTool)
    assert calls == []

    restored.show()

    qtbot.wait_until(lambda: calls == [restored], timeout=5000)


def test_ktool_deferred_restore_skips_default_calculations(
    qtbot, anglemap, monkeypatch
) -> None:
    data = _make_da_ktool_data(anglemap)
    win = ktool(data, avec=np.eye(2), data_name="scan", execute=False)
    _add_hidden_tool(qtbot, win)
    status = win.tool_status
    win.tool_status = status.model_copy(
        update={
            "offsets": {
                **status.offsets,
                "delta": status.offsets.get("delta", 0.0) + 0.25,
                "wf": 4.75,
            },
            "angle_scales": {"alpha": 1.25, "beta": 0.75},
            "bounds_enabled": True,
            "bounds": {
                key: -0.35 + 0.1 * index for index, key in enumerate(status.bounds)
            },
            "resolution_enabled": True,
            "resolution": {
                key: 0.031 + 0.002 * index
                for index, key in enumerate(status.resolution)
            },
            "bz_enabled": True,
            "cmap_name": "plasma",
            "cmap_gamma": 1.4,
        }
    )
    expected = win.tool_status
    saved = win.to_dataset()

    def fail_argname(*_args, **_kwargs) -> str:
        pytest.fail("deferred ktool restore should not inspect the caller frame")

    def fail_calculate_bounds(_self: KspaceTool) -> None:
        pytest.fail("deferred ktool restore should not calculate default bounds")

    def fail_calculate_resolution(_self: KspaceTool) -> None:
        pytest.fail("deferred ktool restore should not calculate default resolution")

    monkeypatch.setattr(erlab.interactive.utils.varname, "argname", fail_argname)
    monkeypatch.setattr(KspaceTool, "calculate_bounds", fail_calculate_bounds)
    monkeypatch.setattr(KspaceTool, "calculate_resolution", fail_calculate_resolution)

    restored = erlab.interactive.utils.ToolWindow.from_dataset(
        saved,
        _defer_restore_work=True,
    )
    _add_hidden_tool(qtbot, restored)
    assert isinstance(restored, KspaceTool)

    restored_status = restored.tool_status
    assert restored_status.data_name == "scan"
    assert restored._argnames["data"] == "scan"
    assert restored_status.offsets == pytest.approx(expected.offsets)
    assert restored_status.angle_scales == pytest.approx(expected.angle_scales)
    assert restored_status.bounds_enabled is True
    assert restored_status.bounds == pytest.approx(expected.bounds)
    assert restored_status.resolution_enabled is True
    assert restored_status.resolution == pytest.approx(expected.resolution)
    assert restored_status.bz_enabled is True
    assert restored_status.cmap_name == "plasma"
    assert restored_status.cmap_gamma == pytest.approx(1.4)


def test_ktool_standalone_and_update_inputs_calculate_defaults_eager(
    qtbot, anglemap, monkeypatch
) -> None:
    data = _make_da_ktool_data(anglemap)
    calls: list[tuple[str, KspaceTool]] = []
    original_bounds = KspaceTool.calculate_bounds
    original_resolution = KspaceTool.calculate_resolution

    def record_calculate_bounds(self: KspaceTool, **kwargs) -> None:
        calls.append(("bounds", self))
        original_bounds(self, **kwargs)

    def record_calculate_resolution(self: KspaceTool, **kwargs) -> None:
        calls.append(("resolution", self))
        original_resolution(self, **kwargs)

    monkeypatch.setattr(KspaceTool, "calculate_bounds", record_calculate_bounds)
    monkeypatch.setattr(KspaceTool, "calculate_resolution", record_calculate_resolution)

    win = ktool(data, data_name="scan", execute=False)
    _add_hidden_tool(qtbot, win)
    assert calls == [("bounds", win), ("resolution", win)]

    calls.clear()
    updated = data.copy(deep=True)
    updated.data = np.asarray(updated.data) + 1.0
    win.update_inputs({"data": updated})
    assert calls == [("bounds", win), ("resolution", win)]


def test_ktool_kinetic_energy_axis_preview(qtbot, anglemap) -> None:
    data = anglemap.copy().assign_coords(hv=6.2)
    data = data.assign_coords(eV=data.hv - data.kspace.work_function + data.eV)

    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    min0, max0 = win.center_spin.minimum(), win.center_spin.maximum()
    win._offset_spins["wf"].setValue(win._offset_spins["wf"].value() - 0.2)
    assert np.isclose(win.center_spin.minimum(), min0 - 0.2)
    assert np.isclose(win.center_spin.maximum(), max0 - 0.2)

    win.width_spin.setValue(5)
    energy_axis = data.eV.values - float(data.hv.values) + win._work_function
    center = float(energy_axis[len(energy_axis) // 2])
    win.center_spin.setValue(center)
    center = win.center_spin.value()

    ang, kpreview = win.get_data()

    idx = int(np.argmin(np.abs(energy_axis - center)))
    start = max(0, idx - win.width_spin.value() // 2)
    stop = min(
        energy_axis.size,
        idx + (win.width_spin.value() - 1) // 2 + 1,
    )

    expected_ang = (
        data.copy()
        .assign_coords(eV=energy_axis)
        .isel(eV=slice(start, stop))
        .mean("eV", skipna=True, keep_attrs=True)
        .assign_coords(eV=center)
    )
    expected_ang = win._assign_params(expected_ang)
    expected_k = expected_ang.kspace.convert(
        bounds=win.bounds, resolution=win.resolution, silent=True
    )

    xr.testing.assert_allclose(ang, expected_ang)
    xr.testing.assert_allclose(kpreview, expected_k)


def test_ktool_bounds_estimate_uses_current_inner_potential(qtbot) -> None:
    data = generate_hvdep_cuts((15, 30, 20), hvrange=(20.0, 30.0), noise=False)
    data.kspace.inner_potential = 10.0

    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    initial_kz_bounds = (
        win._bound_spins["kz0"].value(),
        win._bound_spins["kz1"].value(),
    )
    win._offset_spins["V0"].setValue(20.0)
    win.calculate_bounds()

    expected_data = win._assign_params(win.data.copy())
    expected_bounds = expected_data.kspace.estimate_bounds()
    for axis in win.data.kspace.momentum_axes:
        for idx in range(2):
            spin = win._bound_spins[f"{axis}{idx}"]
            assert np.isclose(
                spin.value(),
                np.round(expected_bounds[axis][idx], spin.decimals()),
            )

    assert not np.isclose(win._bound_spins["kz0"].value(), initial_kz_bounds[0])
    assert not np.isclose(win._bound_spins["kz1"].value(), initial_kz_bounds[1])


def test_ktool_resolution_estimate_uses_current_work_function(qtbot, anglemap) -> None:
    data = anglemap.copy().assign_coords(hv=6.0)
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    initial_kx_resolution = win._resolution_spins["kx"].value()
    win._offset_spins["wf"].setValue(3.0)
    win.calculate_resolution()

    expected_data = win._assign_params(win.data.copy())
    for axis in win.data.kspace.momentum_axes:
        spin = win._resolution_spins[axis]
        expected = expected_data.kspace.estimate_resolution(
            axis, from_numpoints=win.res_npts_check.isChecked()
        )
        assert np.isclose(spin.value(), np.round(expected, spin.decimals()))

    assert not np.isclose(win._resolution_spins["kx"].value(), initial_kx_resolution)


def test_ktool_suppresses_missing_kspace_parameter_warnings(qtbot) -> None:
    data = generate_hvdep_cuts((15, 30, 20), hvrange=(20.0, 30.0), noise=False)
    data = data.copy(deep=True)
    data.attrs.pop("sample_workfunction", None)
    data.attrs.pop("analyzer_work_function", None)
    data.attrs.pop("inner_potential", None)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    assert not _missing_kspace_parameter_warnings(caught)
    assert win._offset_spins["wf"].value() == pytest.approx(4.5)
    assert win._offset_spins["V0"].value() == pytest.approx(10.0)
    win.jacobian_check.setChecked(True)
    qtbot.wait_until(lambda: win.undoable)
    win.undo()
    win.redo()
    code = win.copy_code()
    with warnings.catch_warnings(record=True) as copied_warnings:
        warnings.simplefilter("always")
        namespace = _exec_generated_code(code, data=data.copy(deep=True))
    assert not _missing_kspace_parameter_warnings(copied_warnings)
    xr.testing.assert_identical(namespace["data_kconv"], win._converted_output())

    original_attrs = win.data.attrs.copy()
    updated = data.copy(deep=True)
    updated.data = np.asarray(updated.data) * 1.01

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        win.calculate_bounds()
        win.calculate_resolution()
        win.get_data()
        win.copy_code()
        win.update_inputs({"data": updated})

    assert not _missing_kspace_parameter_warnings(caught)
    assert win.data.attrs == original_attrs


def test_ktool_shallow_copy_paths_do_not_mutate_tool_data_attrs(
    qtbot, anglemap
) -> None:
    data = anglemap.copy().assign_coords(hv=21.2)
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    original_attrs = win.data.attrs.copy()

    delta_spin = win._offset_spins["delta"]
    delta_spin.blockSignals(True)
    delta_spin.setValue(delta_spin.value() + 0.7)
    delta_spin.blockSignals(False)

    wf_spin = win._offset_spins["wf"]
    wf_spin.blockSignals(True)
    wf_spin.setValue(wf_spin.value() + 0.15)
    wf_spin.blockSignals(False)

    win.calculate_bounds()
    win.calculate_resolution()
    win.get_data()

    assert win.data.attrs == original_attrs


def test_ktool_angle_scale_controls_apply_to_preview_and_output(
    qtbot, monkeypatch, anglemap
) -> None:
    data = anglemap.isel(alpha=slice(0, 4), beta=slice(0, 4), eV=slice(0, 3)).copy(
        deep=True
    )
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    with (
        imagetool_dialogs.QtCore.QSignalBlocker(win._angle_scale_spins["alpha"]),
        imagetool_dialogs.QtCore.QSignalBlocker(win._angle_scale_spins["beta"]),
    ):
        win._angle_scale_spins["alpha"].setValue(1.25)
        win._angle_scale_spins["beta"].setValue(0.75)
    win._sync_angle_scales()
    win.bounds_supergroup.setChecked(True)
    win.resolution_supergroup.setChecked(True)
    for axis in win.data.kspace.momentum_axes:
        win._bound_spins[f"{axis}0"].setValue(-0.1)
        win._bound_spins[f"{axis}1"].setValue(0.1)
        win._resolution_spins[axis].setValue(0.1)

    preview = win._preview_angle_data()
    np.testing.assert_allclose(preview.alpha.values, data.alpha.values)
    np.testing.assert_allclose(preview.beta.values, data.beta.values)
    assert preview.kspace.alpha_scale == pytest.approx(1.25)
    assert preview.kspace.beta_scale == pytest.approx(0.75)

    manual_preview = preview.assign_coords(
        alpha=preview.alpha * 1.25,
        beta=preview.beta * 0.75,
    )
    manual_preview.attrs.pop("alpha_scale", None)
    manual_preview.attrs.pop("beta_scale", None)
    preview_k = win._preview_kspace_data(preview)
    expected_preview = manual_preview.kspace.convert(
        bounds=win.bounds,
        resolution=win.resolution,
        silent=True,
    )
    xr.testing.assert_allclose(preview_k, expected_preview)

    convert_inputs: list[xr.DataArray] = []
    original_convert = MomentumAccessor.convert

    def _record_convert(accessor, *args, **kwargs):
        convert_inputs.append(accessor._obj)
        return original_convert(accessor, *args, **kwargs)

    monkeypatch.setattr(MomentumAccessor, "convert", _record_convert)

    win._converted_output()

    assert convert_inputs
    output_input = convert_inputs[-1]
    np.testing.assert_allclose(output_input.alpha.values, data.alpha.values)
    np.testing.assert_allclose(output_input.beta.values, data.beta.values)
    assert output_input.kspace.alpha_scale == pytest.approx(1.25)
    assert output_input.kspace.beta_scale == pytest.approx(0.75)


def test_ktool_nonphysical_kinetic_energy_raises_with_tool_context(
    qtbot, anglemap
) -> None:
    data = anglemap.copy().assign_coords(hv=6.0)
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    wf_spin = win._offset_spins["wf"]
    wf_spin.blockSignals(True)
    wf_spin.setValue(9.9)
    wf_spin.blockSignals(False)

    with pytest.raises(
        ValueError,
        match=r"Nonphysical kinetic energy detected while estimating momentum "
        r"resolution in ktool: min\(E_k\)=",
    ):
        win.calculate_resolution()


def test_ktool_descending_energy_axis_preview(qtbot, anglemap) -> None:
    data = anglemap.copy().isel(eV=slice(None, None, -1))
    data = data.assign_coords(eV=data.eV.values[::-1])

    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    assert np.isclose(win.center_spin.minimum(), float(data.eV.min()))
    assert np.isclose(win.center_spin.maximum(), float(data.eV.max()))

    win.width_spin.setValue(5)
    center = float(data.eV.values[len(data.eV) // 2])
    win.center_spin.setValue(center)
    center = win.center_spin.value()

    ang, _ = win.get_data()

    idx = int(np.argmin(np.abs(data.eV.values - center)))
    start = max(0, idx - win.width_spin.value() // 2)
    stop = min(data.eV.size, idx + (win.width_spin.value() - 1) // 2 + 1)
    expected_ang = (
        data.isel(eV=slice(start, stop))
        .mean("eV", skipna=True, keep_attrs=True)
        .assign_coords(eV=center)
    )
    expected_ang = win._assign_params(expected_ang)

    xr.testing.assert_allclose(ang, expected_ang)


@pytest.mark.parametrize(
    ("avec", "expected"),
    [
        pytest.param(erlab.lattice.abc2avec(3.5, 3.5, 5.0, 90.0, 90.0, 120.0), 6),
        pytest.param(erlab.lattice.abc2avec(3.5, 3.5, 5.0, 90.0, 90.0, 90.0), 4),
        pytest.param(erlab.lattice.abc2avec(3.5, 4.2, 5.0, 90.0, 90.0, 110.0), 2),
    ],
)
def test_ktool_preview_symmetry_default_fold(qtbot, anglemap, avec, expected) -> None:
    win = ktool(anglemap.qsel(eV=-0.1), avec=avec, execute=False)
    _add_hidden_tool(qtbot, win)

    assert win.preview_symmetry_fold_spin.value() == expected


def test_ktool_preview_symmetry_is_preview_only(qtbot, anglemap) -> None:
    data = anglemap.qsel(eV=-0.1).copy(deep=True)
    data.values[2, 7] += 500.0

    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    raw_k = win.get_data()[1]
    raw_preview = raw_k.T

    assert win.preview_symmetry_group.isEnabled()
    win.preview_symmetry_group.setChecked(True)
    win.update()

    displayed_preview = win.images[1].data_array
    assert displayed_preview is not None
    assert not np.allclose(displayed_preview.values, raw_preview.values, equal_nan=True)
    xr.testing.assert_allclose(win.get_data()[1], raw_k)

    win.show_converted()
    assert win._itool is not None
    xr.testing.assert_allclose(win._itool.slicer_area.data, raw_k)
    win._itool.close()


def test_ktool_preview_symmetry_rotates_and_averages(
    qtbot, anglemap, monkeypatch
) -> None:
    win = ktool(anglemap, execute=False)
    _add_hidden_tool(qtbot, win)

    dummy_ang = anglemap.qsel(eV=-0.1)
    raw_k = xr.DataArray(
        np.zeros((5, 5), dtype=float),
        dims=("kx", "ky"),
        coords={
            "kx": np.arange(-2.0, 3.0, dtype=float),
            "ky": np.arange(-2.0, 3.0, dtype=float),
        },
    )
    raw_k.loc[{"kx": 1.0, "ky": 0.0}] = 1.0

    expected = xr.DataArray(
        np.zeros((5, 5), dtype=float),
        dims=("ky", "kx"),
        coords={
            "ky": np.arange(-2.0, 3.0, dtype=float),
            "kx": np.arange(-2.0, 3.0, dtype=float),
        },
    )
    for ky, kx in ((0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)):
        expected.loc[{"ky": ky, "kx": kx}] = 0.25

    monkeypatch.setattr(win, "get_data", lambda: (dummy_ang, raw_k))

    win.preview_symmetry_fold_spin.setValue(4)
    win.preview_symmetry_group.setChecked(True)
    win.update()

    displayed_preview = win.images[1].data_array
    assert displayed_preview is not None
    xr.testing.assert_allclose(displayed_preview, expected)


def test_ktool_preview_symmetry_disabled_for_non_in_plane_preview(qtbot) -> None:
    data = generate_hvdep_cuts((15, 30, 20), hvrange=(20.0, 30.0), noise=False)

    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    assert not win.preview_symmetry_group.isEnabled()
    assert not win.preview_symmetry_group.isChecked()

    win.preview_symmetry_group.setChecked(True)
    win.update()

    assert not win.preview_symmetry_group.isChecked()


def test_ktool_exact_hv_bz_overlay_uses_cache(qtbot, monkeypatch) -> None:
    data = generate_hvdep_cuts((15, 30, 20), hvrange=(20.0, 30.0), noise=False)

    call_count = 0
    original = erlab.lattice.get_surface_bz

    def _counting_surface_bz(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(erlab.lattice, "get_surface_bz", _counting_surface_bz)

    win = ktool(
        data,
        avec=erlab.lattice.abc2avec(6.97, 6.97, 8.685, 90, 90, 120),
        rotate_bz=30.0,
        execute=False,
    )
    _add_hidden_tool(qtbot, win)

    converted = win.images[1].data_array
    assert converted is not None
    kp_dim = next(d for d in converted.dims if d != "kz")
    other = "kx" if kp_dim == "ky" else "ky"

    assert converted[other].ndim == 2
    assert call_count >= 1

    call_count_before = call_count
    lines, vertices, midpoints = win.get_bz_lines()
    assert call_count == call_count_before
    assert len(lines) > 0
    assert all(np.isfinite(line).all() for line in lines)
    assert vertices.size == 0 or np.isfinite(vertices).all()
    assert midpoints.shape == (0, 2)

    win.update_bz()
    assert call_count == call_count_before

    win.points_check.setChecked(not win.points_check.isChecked())
    assert call_count == call_count_before


def test_get_bz_lines_returns_empty_without_converted_slice() -> None:
    stub = SimpleNamespace(
        _avec=np.eye(3),
        centering_combo=SimpleNamespace(currentText=lambda: "P"),
        images=[None, SimpleNamespace(data_array=None)],
    )

    lines, vertices, midpoints = KspaceTool.get_bz_lines(stub)

    assert lines == []
    assert vertices.shape == (0, 2)
    assert midpoints.shape == (0, 2)


def test_ktool_in_plane_bz_orientation(qtbot, anglemap) -> None:
    win = ktool(
        anglemap,
        avec=np.diag([4.0, 6.0, 8.0]),
        centering="P",
        rotate_bz=0.0,
        execute=False,
    )
    _add_hidden_tool(qtbot, win)
    win.kz_spin.setValue(0.0)
    for angle, half_widths in (
        (0.0, [np.pi / 4, np.pi / 6]),
        (90.0, [np.pi / 6, np.pi / 4]),
    ):
        win.rot_spin.setValue(angle)
        _, vertices, midpoints = win.get_bz_lines()
        np.testing.assert_allclose(np.abs(vertices), np.tile(half_widths, (4, 1)))
        np.testing.assert_allclose(np.max(np.abs(midpoints), axis=0), half_widths)


@pytest.mark.parametrize(
    "configuration", [AxesConfiguration.Type1, AxesConfiguration.Type2]
)
@pytest.mark.parametrize(("angle", "offset"), [(0.0, 0.0), (15.0, 0.12)])
def test_ktool_hv_bz_scalar_and_sampled_planes(
    qtbot, configuration, angle, offset
) -> None:
    data = generate_hvdep_cuts((8, 10, 7), configuration=configuration, noise=False)
    kp = data.kspace.slit_axis
    other = data.kspace.other_axis

    # Use tilted faces so that a reversal of either display axis is visible.
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    if kp == "kx":
        # At zero rotation the third reciprocal vector is (π/4, 0, π/4).
        # The two visible faces satisfy kx + kz = ±π/4.
        avec = erlab.lattice.abc2avec(2.0, 2.0, 8.0, 90.0, 135.0, 90.0)
    else:
        # Here the first vector is (π/4, π/4, 0), so kx + ky = ±π/4.
        avec = erlab.lattice.abc2avec(8.0, 2.0, 8.0, 90.0, 90.0, 135.0)

    win = ktool(
        data,
        avec=avec,
        centering="P",
        rotate_bz=angle,
        execute=False,
    )
    _add_hidden_tool(qtbot, win)
    preview = xr.DataArray(
        np.zeros((11, 41)),
        dims=("kz", kp),
        coords={"kz": np.linspace(-0.2, 0.2, 11), kp: np.linspace(-1.1, 1.1, 41)},
    )
    for fixed in (offset, xr.full_like(preview, offset)):
        win.images[1].setDataArray(preview.assign_coords({other: fixed}))
        lines, _, _ = win.get_bz_lines()
        ordered = sorted(lines, key=lambda line: line[0, 0])
        for line, face in zip(ordered, (-np.pi / 4, np.pi / 4), strict=True):
            if kp == "kx":
                expected = (face - offset * s - line[:, 1]) / c
            else:
                expected = (face - offset * (c - s)) / (c + s)
            np.testing.assert_allclose(line[:, 0], expected)
            np.testing.assert_allclose(np.sort(line[[0, -1], 1]), [-0.2, 0.2])


def test_ktool_update_inputs_preserves_state(qtbot, anglemap) -> None:
    data = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(0, 5)).copy(
        deep=True
    )
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    win.center_spin.setValue(float(data.eV.values[2]))
    win.width_spin.setValue(3)
    win.bounds_supergroup.setChecked(True)
    win.resolution_supergroup.setChecked(True)
    win.preview_symmetry_group.setChecked(True)
    win.preview_symmetry_fold_spin.setValue(4)
    win._offset_spins["delta"].setValue(5.0)
    win._offset_spins["wf"].setValue(4.6)
    win._angle_scale_spins["alpha"].setValue(1.1)
    win._angle_scale_spins["beta"].setValue(0.9)
    win._normal_emission_spins["beta"].setValue(
        win._normal_emission_spins["beta"].value() - 1.5
    )
    win.overlays.add_pocket().setGeometry((0.1, 0.2), (0.25, 0.25), 0)

    status = win.tool_status
    new_data = data.copy(deep=True)
    new_data.data = np.asarray(new_data.data) * 1.1
    win.update_inputs({"data": new_data})

    assert win.tool_status == status
    assert win.data.kspace.alpha_scale == pytest.approx(1.1)
    assert win.data.kspace.beta_scale == pytest.approx(0.9)
    expected_tool_data = new_data.copy(deep=True)
    expected_tool_data.kspace.alpha_scale = 1.1
    expected_tool_data.kspace.beta_scale = 0.9
    xr.testing.assert_identical(win.tool_data, expected_tool_data)
    assert win.images[0].data_array is not None
    assert win.images[1].data_array is not None


def test_ktool_update_inputs_cancel_keeps_current_data(
    qtbot,
    anglemap,
    accept_dialog,
    monkeypatch,
) -> None:
    data = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(0, 5))
    win = ktool(data, execute=False)
    assert isinstance(win, KspaceTool)
    _add_hidden_tool(qtbot, win)
    original_data = win.data.copy(deep=True)
    old_snapshot = "old"
    old_binding = ScriptInput(name="data", node_snapshot_token=old_snapshot)
    refreshed_binding = old_binding.model_copy(update={"node_snapshot_token": "new"})
    win.set_script_inputs((old_binding,), primary_input="data")
    monkeypatch.setattr(win, "validate_update_inputs", lambda inputs: inputs)
    results: list[bool] = []

    accept_dialog(
        lambda: results.append(
            win._apply_inputs(
                {"data": data.drop_vars("hv")},
                (refreshed_binding,),
            )
        ),
        pre_call=lambda dialog: _set_input_coordinates(dialog, {"hv": 52.0}),
        accept_call=lambda dialog: dialog.reject(),
    )

    assert results == [False]
    xr.testing.assert_identical(win.data, original_data)
    assert win.source_state == "stale"
    assert win.script_inputs == (old_binding,)
    assert win._input_state().pending is None
    assert win._source_refresh_deferred is False


def test_ktool_validate_update_inputs_rejects_unmappable_configuration(
    qtbot,
    anglemap,
    monkeypatch,
) -> None:
    data = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(0, 5))
    win = ktool(data, execute=False)
    assert isinstance(win, KspaceTool)
    _add_hidden_tool(qtbot, win)
    fake_kspace = SimpleNamespace(
        _interactive_compatible=True,
        configuration=int(AxesConfiguration.Type2),
    )
    monkeypatch.setattr(
        erlab.interactive.utils,
        "parse_data",
        lambda _: SimpleNamespace(kspace=fake_kspace),
    )

    with pytest.raises(ValueError, match="incompatible configuration"):
        win.validate_update_inputs({"data": object()})


def test_ktool_update_inputs_assigns_missing_coordinate(
    qtbot,
    anglemap,
    accept_dialog,
) -> None:
    data = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(0, 5))
    win = ktool(data, data_name="scan", execute=False)
    assert isinstance(win, KspaceTool)
    _add_hidden_tool(qtbot, win)
    updated = data.drop_vars("hv")

    accept_dialog(
        lambda: win.update_inputs({"data": updated}),
        pre_call=lambda dialog: _set_input_coordinates(dialog, {"hv": 52.0}),
    )

    assert win.input_coordinates["hv"] == pytest.approx(52.0)
    assert float(win.data.hv) == pytest.approx(52.0)
    assert "hv" not in win._source_input_data.coords
    assert any(
        isinstance(operation, AssignScalarCoordOperation)
        and operation.coord_name == "hv"
        and float(operation.decoded_value) == pytest.approx(52.0)
        for operation in win._copy_operations()
    )


def test_ktool_undo_redo_colormap_state(qtbot, anglemap) -> None:
    win = ktool(anglemap.qsel(eV=-0.1), execute=False)
    _add_hidden_tool(qtbot, win)
    initial = win.tool_status

    win.gamma_widget.setValue(initial.cmap_gamma + 0.1)

    assert win._flush_pending_history_write()
    assert win.undoable
    assert win.tool_status.cmap_gamma == initial.cmap_gamma + 0.1

    win.undo()
    assert win.tool_status == initial
    assert win.redoable

    win.redo()
    assert win.tool_status.cmap_gamma == initial.cmap_gamma + 0.1


def test_ktool_update_inputs_with_single_energy_disables_energy_group(
    qtbot, anglemap
) -> None:
    initial = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(0, 5)).copy(
        deep=True
    )
    data = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(1, 2)).copy(
        deep=True
    )
    win = ktool(initial, execute=False)
    _add_hidden_tool(qtbot, win)

    win.update_inputs({"data": data})
    fixed_energy = float(data.eV.values[0])
    assert win.energy_group.isEnabled() is False
    assert win.center_spin.minimum() == pytest.approx(fixed_energy - 0.1, abs=1e-3)
    assert win.center_spin.maximum() == pytest.approx(fixed_energy + 0.1, abs=1e-3)


def test_ktool_update_inputs_reconnects_energy_controls_after_single_energy(
    qtbot, anglemap, monkeypatch
) -> None:
    data = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(1, 2)).copy(
        deep=True
    )
    updated = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(0, 5)).copy(
        deep=True
    )
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    update_calls: list[None] = []
    original_update = win.update

    def _wrapped_update() -> None:
        update_calls.append(None)
        original_update()

    monkeypatch.setattr(win, "update", _wrapped_update)

    win.update_inputs({"data": updated})
    assert win.energy_group.isEnabled() is True

    update_calls.clear()
    win.center_spin.setValue(float(updated.eV.values[2]))
    qtbot.wait_until(lambda: len(update_calls) > 0, timeout=5000)

    update_calls.clear()
    win.width_spin.setValue(3)
    qtbot.wait_until(lambda: len(update_calls) > 0, timeout=5000)


def test_ktool_validate_update_inputs_rejects_noninteractive_replacement_for_cut(
    qtbot, anglemap
) -> None:
    data = (
        anglemap.isel(alpha=slice(0, 3), eV=slice(0, 5)).qsel(beta=-8.3).copy(deep=True)
    )
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    with pytest.raises(ValueError, match="not compatible with the interactive tool"):
        win.validate_update_inputs({"data": data.isel(eV=0)})


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        (
            "_valid_offset_keys",
            ("delta",),
            "incompatible offset coordinates",
        ),
        ("momentum_axes", ("kx",), "incompatible momentum axes"),
        ("configuration", 999, "incompatible configuration"),
        ("_has_hv", True, "incompatible photon-energy dimensions"),
    ],
)
def test_ktool_validate_update_inputs_rejects_incompatible_metadata(
    qtbot, anglemap, monkeypatch, field, value, match
) -> None:
    data = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(0, 5)).copy(
        deep=True
    )
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)

    fake_kspace = SimpleNamespace(
        _interactive_compatible=True,
        _valid_offset_keys=tuple(win.data.kspace._valid_offset_keys),
        momentum_axes=tuple(win.data.kspace.momentum_axes),
        configuration=int(win.data.kspace.configuration),
        _has_hv=win.data.kspace._has_hv,
    )
    setattr(fake_kspace, field, value)
    monkeypatch.setattr(
        erlab.interactive.utils,
        "parse_data",
        lambda _: SimpleNamespace(kspace=fake_kspace),
    )

    with pytest.raises(ValueError, match=match):
        win.validate_update_inputs({"data": object()})


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("transpose", [False, True])
def test_ktool_overlay_projection(qtbot, anglemap, configuration, transpose):
    data = _make_ktool_data(anglemap, configuration, {"xi": 2.0, "chi": 3.0})
    if transpose:
        data = data.transpose("beta", "alpha", "eV")
    data.kspace.alpha_scale = 1.1
    data.kspace.beta_scale = 0.9
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    win.angle_plot_check.setChecked(True)
    win.overlays.add_pocket(state=PocketState(center=(0.05, 0.04)))
    before = win.overlays.state.model_copy(deep=True)

    for delta in (0.0, 7.0):
        win._offset_spins["delta"].setValue(delta)
        win.update()
        raw = win.images[0].data_array
        assert raw is not None
        assert win.images[1].data_array.dims == ("ky", "kx")
        assert win.overlays.isEnabled()
        x, y = np.meshgrid(raw[raw.dims[1]], raw[raw.dims[0]])
        expected = raw.kspace.convert_coords()
        kx, ky = win.overlays._display_to_momentum(x, y)
        np.testing.assert_allclose(kx, expected.kx.transpose(*raw.dims))
        np.testing.assert_allclose(ky, expected.ky.transpose(*raw.dims))
        actual_x, actual_y = win.overlays._momentum_to_display(kx, ky)
        np.testing.assert_allclose(actual_x, x, atol=1e-8)
        np.testing.assert_allclose(actual_y, y, atol=1e-8)
        assert win.overlays.state == before
        invalid = win.overlays._momentum_to_display(
            np.array([100.0]), np.array([100.0])
        )
        assert all(np.isnan(axis).all() for axis in invalid)


def test_ktool_overlays_do_not_convert_and_survive_bz(qtbot, anglemap, monkeypatch):
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    expected = win._converted_output()
    before = win.images[1].data_array.copy(deep=True)
    with monkeypatch.context() as patch:

        def unexpected_convert(*args, **kwargs):
            pytest.fail("Overlay edits must not convert measured data")

        patch.setattr(MomentumAccessor, "convert", unexpected_convert)
        roi = win.overlays.add_pocket()
        roi.setGeometry((0.1, 0.2), (0.25, 0.1), 30)
        win.overlays.redraw()
        contours = tuple(win.overlays._contours)
        win.bz_group.setChecked(True)
        win.points_check.setChecked(True)
        win.a_spin.setValue(4.2)
        assert win._bz_items
        assert all(item.zValue() > win.images[1].zValue() for item in win._bz_items)
        win.bz_group.setChecked(False)
        assert not win._bz_items
        for primary, projected in contours:
            assert primary in win.plotitems[1].items
            assert projected in win.plotitems[0].items
        assert roi in win.plotitems[1].items
        xr.testing.assert_identical(before, win.images[1].data_array)
    code = win.copy_code()
    namespace = _exec_generated_code(code, data=data)
    xr.testing.assert_identical(namespace["data_kconv"], expected)


@pytest.mark.parametrize("in_plane", [True, False])
def test_ktool_legacy_circles(qtbot, anglemap, in_plane):
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    if not in_plane:
        data = data.isel(beta=0)
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    status = win.tool_status.model_dump()
    status.pop("overlays")
    status["circle_rois"] = [(0.1, 0.2, 0.3)]
    win.tool_status = win.StateModel.model_validate(status)
    assert win.overlays.isEnabled() is in_plane
    assert len(win.overlays.state.pockets) == int(in_plane)
    if in_plane:
        pocket = win.overlays.state.pockets[0]
        assert pocket.center == (0.1, 0.2)
        assert pocket.radii == (0.3, 0.3)
        assert not pocket.symmetry
    assert "circle_rois" not in win.tool_status.model_dump()


@pytest.mark.parametrize("keep_valid", [False, True])
def test_ktool_legacy_circles_skip_unsupported(qtbot, anglemap, keep_valid):
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    existing = PocketState(center=(0.2, -0.1), radii=(0.1, 0.2))
    win.overlays.add_pocket(state=existing)
    win.rot_spin.setValue(17.0)
    expected_status = win.tool_status.model_dump()
    saved = win.to_dataset()
    status = json.loads(saved.attrs["tool_state"])
    invalid_circles = [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -0.1),
        (0.0, 0.0, 1e-6),
        (0.0, 0.0, 101.0),
        (101.0, 0.0, 0.3),
        (0.0, -101.0, 0.3),
        (float("nan"), 0.0, 0.3),
        (0.0, 0.0, float("inf")),
    ]
    valid_circles = [(0.1, 0.2, 0.3), (-0.2, 0.1, 0.4)] if keep_valid else []
    status["circle_rois"] = valid_circles[:1] + invalid_circles + valid_circles[1:]
    saved.attrs["tool_state"] = json.dumps(status)
    with pytest.warns(UserWarning, match="Skipped 8 legacy circle overlays") as caught:
        restored = erlab.interactive.utils.ToolWindow.from_dataset(saved)
    _add_hidden_tool(qtbot, restored)
    assert len(caught) == 1
    pockets = restored.overlays.state.pockets
    assert pockets[0] == existing
    assert len(pockets) == 1 + len(valid_circles)
    for pocket, (x, y, radius) in zip(pockets[1:], valid_circles, strict=True):
        assert pocket.center == (x, y)
        assert pocket.radii == (radius, radius)
        assert not pocket.symmetry
    actual_status = restored.tool_status.model_dump()
    actual_status.pop("overlays")
    expected_status.pop("overlays")
    assert actual_status == expected_status
    assert "circle_rois" not in actual_status
    # The next save contains only valid modern overlays and needs no migration.
    resaved = restored.to_dataset()
    with warnings.catch_warnings(record=True) as caught_again:
        warnings.simplefilter("always")
        reopened = erlab.interactive.utils.ToolWindow.from_dataset(resaved)
    _add_hidden_tool(qtbot, reopened)
    assert not caught_again
    assert reopened.tool_status == restored.tool_status
    xr.testing.assert_identical(reopened.tool_data, restored.tool_data)


def test_ktool_overlay_image_roundtrip(qtbot, anglemap, tmp_path):
    data = _make_ktool_data(
        anglemap, AxesConfiguration.Type1DA, {"xi": 0.0, "chi": 0.0}
    )
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    path = tmp_path / "overlay.png"
    image = QtGui.QImage(12, 8, QtGui.QImage.Format.Format_RGBA8888)
    image.fill(QtGui.QColor("red"))
    assert image.save(str(path))
    win.overlays.load_image(str(path))
    win.overlays.add_pocket(state=PocketState(point_group="6mm", radii=(0.04, 0.02)))
    win.overlays.inputs["image_opacity"].setValue(0.4)
    win.overlays.image_locked.setChecked(True)
    win.overlays.image_invert.setChecked(True)
    win.overlays.image_black_transparent.setChecked(True)
    win.overlays.inputs["image_black_threshold"].setValue(20)
    expected = win.overlays.state.model_copy(deep=True)
    win.overlays.redraw()
    assert win.overlays.momentum_image.zValue() > win.images[1].zValue()
    saved = tmp_path / "ktool.h5"
    win.to_file(saved)
    path.unlink()
    restored = erlab.interactive.utils.ToolWindow.from_file(saved)
    _add_hidden_tool(qtbot, restored)
    assert restored.overlays.state == expected
    assert restored.overlays.image_locked.isChecked()
    assert not restored.overlays._image_roi.isVisible()
    np.testing.assert_array_equal(
        restored.overlays._source_image, win.overlays._source_image
    )
    restored.close()
    assert not restored.overlays._redraw_timer.isActive()
    assert not restored.overlays._refine_timer.isActive()
    restored.show()
    assert restored.overlays._active


def test_ktool_overlay_memory_refusal_hides_items(qtbot, monkeypatch, anglemap):
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    roi = win.overlays.add_pocket()
    win.overlays.redraw()
    win.bz_group.setChecked(True)
    state = win.overlays.state.model_copy(deep=True)
    monkeypatch.setattr(
        win,
        "_preview_conversion_estimate",
        lambda *_: _conversion_estimate_stub(safe=False, peak_bytes=16),
    )
    win.update()
    assert not win.overlays.isEnabled()
    assert not roi.isVisible()
    assert not win._bz_items
    assert win.overlays.state == state


def test_ktool_undo_redo_overlay_edits(qtbot, anglemap, tmp_path):
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    initial = win.tool_status
    win.overlays.add_button.click()
    qtbot.wait_until(lambda: win.undo_action.isEnabled())
    pocket_state = win.tool_status
    win.undo_action.trigger()
    assert win.tool_status == initial
    win.redo_action.trigger()
    assert win.tool_status == pocket_state

    for field, value in (("pocket_x", 0.1), ("pocket_rotation", 35.0)):
        before = win.tool_status
        win.overlays.inputs[field].setValue(value)
        win.undo()
        assert win.tool_status == before
        win.redo()
        assert win.overlays.inputs[field].value() == value

    before = win.tool_status
    win.overlays.delete_button.click()
    win.undo()
    assert win.tool_status == before
    win.redo()
    assert not win.overlays.state.pockets

    for index in range(2):
        path = tmp_path / f"image{index}.png"
        image = QtGui.QImage(4, 4, QtGui.QImage.Format.Format_RGBA8888)
        image.fill(QtGui.QColor("white" if index == 0 else "red"))
        assert image.save(str(path))
        before = win.tool_status
        win.overlays.load_image(str(path))
        after = win.tool_status
        path.unlink()
        win.undo()
        assert win.tool_status == before
        win.redo()
        assert win.tool_status == after

    for field, value in (
        ("image_x", 0.2),
        ("image_width", 0.5),
        ("image_rotation", 40.0),
        ("image_opacity", 0.3),
    ):
        before = win.tool_status
        win.overlays.inputs[field].setValue(value)
        win.undo()
        assert win.tool_status == before
        win.redo()
        assert win.overlays.inputs[field].value() == value
    for name in ("image_visible", "image_invert", "image_black_transparent"):
        before = win.tool_status
        checkbox = getattr(win.overlays, name)
        enabled = not checkbox.isChecked()
        checkbox.setChecked(enabled)
        win.undo()
        assert win.tool_status == before
        win.redo()
        assert checkbox.isChecked() == enabled
    before = win.tool_status
    win.overlays.inputs["image_black_threshold"].setValue(30)
    win.undo()
    assert win.tool_status == before
    win.redo()
    assert win.overlays.state.image.black_threshold == 30
    win.undo()
    win.overlays.inputs["image_width"].setValue(0.6)
    win._flush_pending_history_write()
    assert not win.redoable


@pytest.mark.parametrize("focus_numeric", [True, False])
@pytest.mark.parametrize("commit", [True, False])
def test_ktool_overlay_undo_redo_shortcuts(qtbot, anglemap, focus_numeric, commit):
    from qtpy import QtTest

    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    win = ktool(data, execute=False)
    qtbot.addWidget(win)
    win.tabWidget.setCurrentWidget(win.overlay_tab)
    win.show()
    win.activateWindow()
    qtbot.wait_until(win.isActiveWindow)
    win.overlays.add_button.click()
    win._flush_pending_history_write()
    initial = win.tool_status
    spin = win.overlays.inputs["pocket_x"]
    spin.setFocus()
    spin.selectAll()
    qtbot.keyClicks(spin, "0.2")
    if commit:
        qtbot.keyClick(spin, QtCore.Qt.Key.Key_Return)
        qtbot.wait_until(lambda: len(win._prev_states) == 3)
        assert win.overlays.state.pockets[0].center[0] == 0.2
    focus = spin if focus_numeric else win.overlays.add_button
    # Window activation can change while the pending history timer is processed.
    # QTest sends keys directly, so wait for the shortcut context to be active.
    win.activateWindow()
    focus.setFocus()
    qtbot.wait_until(lambda: win.isActiveWindow() and focus.hasFocus())
    QtTest.QTest.keySequence(focus, win.undo_action.shortcut())
    assert win.tool_status == initial
    win.activateWindow()
    focus.setFocus()
    qtbot.wait_until(lambda: win.isActiveWindow() and focus.hasFocus())
    QtTest.QTest.keySequence(focus, win.redo_action.shortcut())
    assert win.overlays.state.pockets[0].center[0] == 0.2


def test_ktool_history_preserves_pocket_selection(qtbot, anglemap):
    data = _make_ktool_data(anglemap, AxesConfiguration.Type1, {"xi": 0.0})
    win = ktool(data, execute=False)
    _add_hidden_tool(qtbot, win)
    for _ in range(2):
        win.overlays.add_button.click()
        win._flush_pending_history_write()
    win.overlays.pocket_list.setCurrentRow(0)
    uid = win.overlays._selected_pocket
    win.overlays.inputs["pocket_x"].setValue(0.1)
    win._flush_pending_history_write()
    for action, x in ((win.undo_action, 0.0), (win.redo_action, 0.1)):
        action.trigger()
        assert win.overlays._selected_pocket == uid
        assert win.overlays.inputs["pocket_x"].value() == x
    win.undo()
    win.overlays.inputs["pocket_x"].setValue(0.2)
    assert [pocket.center for pocket in win.overlays.state.pockets] == [
        (0.2, 0.0),
        (0.0, 0.0),
    ]
