import collections.abc
import copy
import dataclasses
import gc
import io
import json
import logging
import pathlib
import sys
import tempfile
import tokenize
import types
import typing
import warnings
import weakref

import numpy as np
import pyperclip
import pyqtgraph as pg
import pytest
import xarray as xr
import xarray.testing
import xarray_lmfit
from numpy.testing import assert_almost_equal
from qtpy import QtCore, QtGui, QtTest, QtWidgets

import erlab
import erlab._provenance._execution as provenance_execution
import erlab._provenance._files as imagetool_load_source
import erlab.interactive.imagetool._highdim as imagetool_highdim
import erlab.interactive.imagetool._itool as itool_mod
import erlab.interactive.imagetool._mainwindow as imagetool_mainwindow
import erlab.interactive.imagetool.dialogs as imagetool_dialogs
import erlab.interactive.imagetool.manager._server as imagetool_manager_server
import erlab.interactive.imagetool.viewer as imagetool_viewer
import erlab.interactive.imagetool.viewer_linking as imagetool_viewer_linking
import erlab.interactive.imagetool.viewer_state as imagetool_viewer_state
from erlab._provenance._execution import (
    replay_file_provenance,
    replay_script_provenance,
)
from erlab._provenance._files import _PreparedInputData, _register_local_callable_loader
from erlab._provenance._model import (
    FileDataSelection,
    FileLoadSource,
    FileReplayCall,
    ReplayStage,
    ScriptInput,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    compose_display_provenance,
    file_load,
    full_data,
    parse_tool_provenance_operation,
    script,
    selection,
)
from erlab._provenance._operations import (
    AffineCoordOperation,
    AssignAttrsOperation,
    AssignCoord1DOperation,
    AssignCoordsOperation,
    AssignScalarCoordOperation,
    BoxcarFilterOperation,
    CoarsenOperation,
    DivideByCoordOperation,
    DropScalarCoordsOperation,
    GaussianFilterOperation,
    ImageDerivativeOperation,
    InterpolationOperation,
    IselOperation,
    LeadingEdgeOperation,
    ModelFitOperation,
    NormalizeOperation,
    QSelAggregationOperation,
    QSelOperation,
    RemoveMeshOperation,
    RenameDimsCoordsOperation,
    RotateOperation,
    ScriptCodeOperation,
    SelOperation,
    ShiftOperation,
    SortByOperation,
    SqueezeOperation,
    SwapDimsOperation,
    SymmetrizeNfoldOperation,
    SymmetrizeOperation,
    ThinOperation,
    UniformInterpolationOperation,
    _ModelFitParameterSpec,
)
from erlab.analysis.fit import _serialization as fit_serialization
from erlab.interactive import _persistence_constants
from erlab.interactive._code_trust import (
    issue_complete_execution_capability,
    new_document_trust,
)
from erlab.interactive._figurecomposer import (
    FigureDataSelectionState,
    FigureOperationKind,
    FigureOperationState,
)
from erlab.interactive._figurecomposer._exceptions import (
    FigureComposerPlotSlicesSelectionError,
)
from erlab.interactive._widgets import _Separator
from erlab.interactive.derivative import DerivativeTool, dtool
from erlab.interactive.fermiedge import GoldTool, ResolutionTool
from erlab.interactive.imagetool import ImageTool, itool
from erlab.interactive.imagetool._figurecomposer_adapter import (
    _multicursor_variable_key,
    _norm_updates,
    _operation_updates,
    _plain_value,
    _PlotOperationBuilder,
    build_figure_composer_operation,
)
from erlab.interactive.imagetool._viewer_dialogs import (
    _AssociatedCoordsDialog,
    _CursorColorCoordDialog,
)
from erlab.interactive.imagetool.controls import (
    ItoolBinningControls,
    ItoolColormapControls,
    ItoolCrosshairControls,
)
from erlab.interactive.imagetool.dialogs import (
    AggregateDialog,
    AssignAttrsDialog,
    AssignCoordsDialog,
    CoarsenDialog,
    CropDialog,
    CropToViewDialog,
    DivideByCoordDialog,
    EdgeCorrectionDialog,
    GaussianFilterDialog,
    InterpolationDialog,
    LeadingEdgeDialog,
    NormalizeDialog,
    RenameDimsCoordsDialog,
    ROIMaskDialog,
    ROIPathDialog,
    RotationDialog,
    SelectionDialog,
    ShiftDialog,
    SortByDialog,
    SqueezeDialog,
    SwapDimsDialog,
    SymmetrizeDialog,
    SymmetrizeNfoldDialog,
    ThinDialog,
)
from erlab.interactive.imagetool.plot_items import ItoolViewBox, _PolyROIEditDialog
from erlab.interactive.imagetool.slicer import ArraySlicerState
from erlab.interactive.imagetool.viewer import ImageSlicerArea
from erlab.interactive.imagetool.viewer_state import (
    _parse_input,
    _SelectDataArraysDialog,
)
from erlab.io.dataloader import LoaderBase

logger = logging.getLogger(__name__)


def _record_reload_unavailable_dialog(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    reasons: list[str] = []
    monkeypatch.setattr(
        erlab.interactive.utils,
        "_show_reload_unavailable_dialog",
        lambda _parent, reason: reasons.append(reason),
    )
    return reasons


_TEST_DATA: dict[str, xr.DataArray] = {
    "2D": xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["alpha", "eV"],
        coords={"alpha": np.arange(5), "eV": np.arange(5)},
    ),
    "3D": xr.DataArray(
        np.arange(125).reshape((5, 5, 5)),
        dims=["alpha", "eV", "beta"],
        coords={"alpha": np.arange(5), "eV": np.arange(5), "beta": np.arange(5)},
    ),
    "3D_nonuniform": xr.DataArray(
        np.arange(125).reshape((5, 5, 5)),
        dims=["alpha", "eV", "beta"],
        coords={
            "alpha": np.array([0.1, 0.4, 0.5, 0.55, 0.8]),
            "eV": np.arange(5),
            "beta": np.arange(5),
        },
    ),
    "3D_const_nonuniform": xr.DataArray(
        np.arange(125).reshape((5, 5, 5)),
        dims=["x", "eV", "beta"],
        coords={
            "x": np.array([0.1, 0.1, 0.1, 0.1, 0.1]),
            "eV": np.arange(5),
            "beta": np.arange(5),
        },
    ),
}


def _high_dimensional_data(
    dtype: type[np.generic] | type[float] = float,
) -> xr.DataArray:
    shape = (2, 3, 4, 5, 6)
    return xr.DataArray(
        np.arange(np.prod(shape), dtype=dtype).reshape(shape),
        dims=("scan", "pol", "z", "y", "x"),
        coords={
            dim: np.arange(size, dtype=float)
            for dim, size in zip(("scan", "pol", "z", "y", "x"), shape, strict=True)
        },
        name="high_dimensional",
    )


def _press_alt(monkeypatch):
    """Pretend that the Alt/Option key is currently pressed."""
    monkeypatch.setattr(
        QtWidgets.QApplication,
        "queryKeyboardModifiers",
        lambda *_args: QtCore.Qt.KeyboardModifier.AltModifier,
    )


def _exec_generated_code(
    code: str, namespace: dict[str, typing.Any]
) -> dict[str, typing.Any]:
    exec_namespace = {
        "np": np,
        "xr": xr,
        "erlab": erlab,
        "era": erlab.analysis,
        **namespace,
    }
    exec(code, exec_namespace)  # noqa: S102
    return exec_namespace


def _exec_data_fragment(
    data: xr.DataArray,
    code: str,
    *,
    data_name: str = "data",
) -> xr.DataArray:
    statement = (
        f"result = {data_name}{code}" if code.startswith(".") else f"result = {code}"
    )
    namespace = _exec_generated_code(statement, {data_name: data.copy(deep=True)})
    result = namespace["result"]
    assert isinstance(result, xr.DataArray)
    return result


def _menu_action_by_data(menu: QtWidgets.QMenu, data: object) -> QtGui.QAction:
    matches = [action for action in menu.actions() if action.data() == data]
    assert len(matches) == 1
    return matches[0]


def _set_combo_data(combo: QtWidgets.QComboBox, data: object) -> None:
    index = combo.findData(data, QtCore.Qt.ItemDataRole.UserRole)
    assert index != -1
    combo.setCurrentIndex(index)


def _clear_selection_dialog(dialog: SelectionDialog) -> None:
    for row in dialog.rows:
        row.use_check.setChecked(False)
        row.start_none_check.setChecked(False)
        row.stop_none_check.setChecked(False)
        row.step_check.setChecked(False)
        row.width_check.setChecked(False)


def test_operation_backed_transform_dialogs_use_base_make_code() -> None:
    custom_make_code_dialogs = [
        name
        for name, value in vars(imagetool_dialogs).items()
        if isinstance(value, type)
        and issubclass(value, imagetool_dialogs.DataTransformDialog)
        and value is not imagetool_dialogs.DataTransformDialog
        and "make_code" in value.__dict__
    ]

    assert custom_make_code_dialogs == []
    assert "make_code" not in GaussianFilterDialog.__dict__
    assert "make_code" not in NormalizeDialog.__dict__


def test_operation_backed_dialog_empty_operation_edges(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialogs: list[QtWidgets.QDialog] = []

    try:
        filter_dialog = imagetool_dialogs.DataFilterDialog(win.slicer_area)
        dialogs.append(filter_dialog)
        qtbot.addWidget(filter_dialog)
        assert filter_dialog.filter_operation() is None
        assert filter_dialog.filter_operations() == []

        def _raise_expression_code(*_args, **_kwargs) -> str:
            raise RuntimeError("cannot emit")

        monkeypatch.setattr(
            imagetool_dialogs,
            "operations_expression_code",
            _raise_expression_code,
        )
        assert filter_dialog.make_code() == ""

        aggregate_dialog = AggregateDialog(win.slicer_area)
        dialogs.append(aggregate_dialog)
        qtbot.addWidget(aggregate_dialog)
        for check in aggregate_dialog.dim_checks.values():
            check.setChecked(False)
        with pytest.raises(ValueError, match="No dimensions selected"):
            aggregate_dialog.source_transform_operation()

        coarsen_dialog = CoarsenDialog(win.slicer_area)
        dialogs.append(coarsen_dialog)
        qtbot.addWidget(coarsen_dialog)
        with pytest.raises(ValueError, match="No dimensions selected"):
            coarsen_dialog.source_transform_operation()

        thin_dialog = ThinDialog(win.slicer_area)
        dialogs.append(thin_dialog)
        qtbot.addWidget(thin_dialog)
        thin_dialog.global_radio.setChecked(True)
        thin_dialog.global_spin.setValue(1)
        with pytest.raises(ValueError, match="No thinning requested"):
            thin_dialog.source_transform_operation()
        thin_dialog.per_dim_radio.setChecked(True)
        for spin in thin_dialog.factor_spins.values():
            spin.setValue(1)
        with pytest.raises(ValueError, match="No thinning requested"):
            thin_dialog.source_transform_operation()

        normalize_dialog = NormalizeDialog(win.slicer_area)
        dialogs.append(normalize_dialog)
        qtbot.addWidget(normalize_dialog)
        assert normalize_dialog.filter_operation() is None
        xr.testing.assert_identical(normalize_dialog.process_data(data), data)

        gaussian_dialog = GaussianFilterDialog(win.slicer_area)
        dialogs.append(gaussian_dialog)
        qtbot.addWidget(gaussian_dialog)
        assert gaussian_dialog.filter_operation() is None

        swap_dialog = SwapDimsDialog(win.slicer_area)
        dialogs.append(swap_dialog)
        qtbot.addWidget(swap_dialog)
        with pytest.raises(ValueError, match="No dimensions changed"):
            swap_dialog.source_transform_operation()

        squeeze_dialog = SqueezeDialog(win.slicer_area)
        dialogs.append(squeeze_dialog)
        qtbot.addWidget(squeeze_dialog)
        with pytest.raises(ValueError, match="No dimensions selected"):
            squeeze_dialog.source_transform_operation()

        rename_dialog = RenameDimsCoordsDialog(win.slicer_area)
        dialogs.append(rename_dialog)
        qtbot.addWidget(rename_dialog)
        with pytest.raises(ValueError, match="No names changed"):
            rename_dialog.source_transform_operation()
    finally:
        for dialog in reversed(dialogs):
            if erlab.interactive.utils.qt_is_valid(dialog):
                dialog.close()
                dialog.deleteLater()
        if erlab.interactive.utils.qt_is_valid(win):
            win.close()
            win.deleteLater()
        QtWidgets.QApplication.sendPostedEvents(
            None, int(QtCore.QEvent.Type.DeferredDelete.value)
        )
        QtWidgets.QApplication.processEvents()


def test_tool_output_operation_editors_restore_parameters(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=("x", "y"),
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    derivative_dialog = imagetool_dialogs._ImageDerivativeDialog(
        win.slicer_area,
        provenance_edit_mode=True,
    )
    qtbot.addWidget(derivative_dialog)
    derivative_dialog.restore_transform_operation(NormalizeOperation(dims=("x",)))
    derivative_operations = (
        ImageDerivativeOperation(
            method="diffn",
            kwargs={"coord": "x", "order": 3},
        ),
        ImageDerivativeOperation(
            method="scaled_laplace",
            kwargs={"factor": 0.5},
        ),
        ImageDerivativeOperation(
            method="curvature1d",
            kwargs={"along": "y", "a0": 0.25},
        ),
        ImageDerivativeOperation(
            method="curvature",
            kwargs={"a0": 0.75, "factor": 1.5},
        ),
        ImageDerivativeOperation(method="minimum_gradient", kwargs={}),
    )
    for derivative_operation in derivative_operations:
        derivative_dialog.restore_transform_operation(derivative_operation)
        assert derivative_dialog.source_transform_operation() == derivative_operation

    missing_dimension = ImageDerivativeOperation(
        method="diffn",
        kwargs={"coord": "missing", "order": 2},
    )
    with pytest.raises(ValueError, match="is not available"):
        derivative_dialog.restore_transform_operation(missing_dimension)
    with pytest.raises(ValueError, match="outside the editor range"):
        derivative_dialog.restore_transform_operation(
            ImageDerivativeOperation(
                method="diffn",
                kwargs={"coord": "x", "order": 10},
            )
        )
    _set_combo_data(derivative_dialog.method_combo, "diffn")
    derivative_dialog.dimension_combo.setCurrentIndex(-1)
    with pytest.raises(ValueError, match="has no dimensions"):
        derivative_dialog.source_transform_operation()

    uniform_interpolation = UniformInterpolationOperation(sizes={"x": 7, "y": 9})
    interpolation_dialog = imagetool_dialogs._UniformInterpolationDialog(
        win.slicer_area,
        provenance_edit_mode=True,
    )
    qtbot.addWidget(interpolation_dialog)
    interpolation_dialog.restore_transform_operation(uniform_interpolation)
    assert interpolation_dialog.source_transform_operation() == uniform_interpolation
    with pytest.raises(ValueError, match="outside the editor range"):
        interpolation_dialog.restore_transform_operation(
            UniformInterpolationOperation(sizes={"x": 10_000_001})
        )

    boxcar_operation = BoxcarFilterOperation(
        size={"x": 3, "y": 5},
        mode="constant",
        cval=-1.5,
    )
    boxcar_dialog = imagetool_dialogs._BoxcarFilterDialog(
        win.slicer_area,
        provenance_edit_mode=True,
    )
    qtbot.addWidget(boxcar_dialog)
    assert boxcar_dialog.filter_operation() is None
    xr.testing.assert_identical(boxcar_dialog.process_data(data), data)
    boxcar_dialog.restore_filter_operation(derivative_operations[0])
    boxcar_dialog.restore_filter_operation(boxcar_operation)
    assert boxcar_dialog.filter_operation() == boxcar_operation
    xr.testing.assert_identical(
        boxcar_dialog.process_data(data),
        boxcar_operation.apply(data),
    )

    missing_boxcar_dimension = BoxcarFilterOperation(size={"missing": 3})
    with pytest.raises(ValueError, match="is not available"):
        boxcar_dialog.restore_filter_operation(missing_boxcar_dimension)
    with pytest.raises(ValueError, match="outside the editor range"):
        boxcar_dialog.restore_filter_operation(
            BoxcarFilterOperation(size={"x": 10_000})
        )
    boxcar_dialog.mode_combo.removeItem(
        boxcar_dialog.mode_combo.findData(
            boxcar_operation.mode,
            QtCore.Qt.ItemDataRole.UserRole,
        )
    )
    with pytest.raises(ValueError, match="is not available"):
        boxcar_dialog.restore_filter_operation(boxcar_operation)

    mesh_data = xr.DataArray(
        np.ones((8, 8), dtype=float),
        dims=("alpha", "eV"),
    )
    mesh_win = itool(mesh_data, execute=False)
    qtbot.addWidget(mesh_win)
    mesh_operation = RemoveMeshOperation(
        first_order_peaks=((4, 4), (4, 6), (4, 2)),
        order=1,
        n_pad=0,
        roi_hw=2,
        k=0.25,
        feather=1.5,
        undo_edge_correction=False,
        method="gaussian",
        output="mesh",
    )
    mesh_dialog = imagetool_dialogs._RemoveMeshDialog(
        mesh_win.slicer_area,
        provenance_edit_mode=True,
    )
    qtbot.addWidget(mesh_dialog)
    mesh_dialog.restore_transform_operation(NormalizeOperation(dims=("alpha",)))
    mesh_dialog.restore_transform_operation(mesh_operation)
    assert mesh_dialog.source_transform_operation() == mesh_operation
    mesh_code = mesh_dialog.make_code()
    assert "corrected, mesh = era.mesh.remove_mesh(" in mesh_code
    assert max(map(len, mesh_code.splitlines())) <= 88

    with pytest.raises(ValueError, match="requires 'alpha' and 'eV'"):
        mesh_dialog.preflight_data(data)
    invalid_peak = mesh_operation.model_copy(
        update={"first_order_peaks": ((4, 4), (4, 8), (4, 2))}
    )
    with pytest.raises(ValueError, match="outside the input data"):
        mesh_dialog.restore_transform_operation(invalid_peak)
    with pytest.raises(ValueError, match="outside the editor range"):
        mesh_dialog.restore_transform_operation(
            mesh_operation.model_copy(update={"order": 10})
        )
    mesh_dialog.method_combo.removeItem(
        mesh_dialog.method_combo.findData(
            mesh_operation.method,
            QtCore.Qt.ItemDataRole.UserRole,
        )
    )
    with pytest.raises(ValueError, match="is not available"):
        mesh_dialog.restore_transform_operation(mesh_operation)
    mesh_dialog.output_combo.clear()
    with pytest.raises(ValueError, match="is not available"):
        mesh_dialog.restore_transform_operation(mesh_operation)


def test_uniform_interpolation_editor_uses_public_nonuniform_dimensions(qtbot) -> None:
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 0.4, 1.0], "y": [10.0, 20.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    assert win.slicer_area.data.dims == ("x_idx", "y")

    dialog = imagetool_dialogs._UniformInterpolationDialog(
        win.slicer_area,
        provenance_edit_mode=True,
    )
    qtbot.addWidget(dialog)
    assert set(dialog.dim_checks) == {"x", "y"}

    operation = UniformInterpolationOperation(sizes={"x": 5})
    dialog.restore_transform_operation(operation)
    assert dialog.source_transform_operation() == operation
    public_data = erlab.utils.array._restore_nonuniform_dims(win.slicer_area.data)
    xr.testing.assert_identical(
        dialog.process_data(public_data),
        operation.apply(public_data),
    )


def test_boxcar_editor_uses_public_nonuniform_dimensions(qtbot) -> None:
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 0.4, 1.0], "y": [10.0, 20.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    assert win.slicer_area.data.dims == ("x_idx", "y")

    dialog = imagetool_dialogs._BoxcarFilterDialog(
        win.slicer_area,
        provenance_edit_mode=True,
    )
    qtbot.addWidget(dialog)
    assert set(dialog.dim_checks) == {"x", "y"}

    operation = BoxcarFilterOperation(size={"x": 3})
    dialog.restore_filter_operation(operation)
    assert dialog.filter_operation() == operation
    public_data = erlab.utils.array._restore_nonuniform_dims(win.slicer_area.data)
    xr.testing.assert_identical(
        dialog.process_data(public_data),
        operation.apply(public_data),
    )


def _assert_guideline_state(
    plot_item,
    *,
    count: int,
    angle: float,
    offset: tuple[float, float],
    follow_cursor: bool = True,
) -> None:
    assert plot_item.is_guidelines_visible
    assert len(plot_item._guidelines_items) == count + 1
    assert plot_item._guideline_angle == angle
    assert tuple(plot_item._guideline_offset) == offset
    assert plot_item._serializable_state["guideline_state"] == {
        "count": count,
        "angle": angle,
        "offset": offset,
        "follow_cursor": follow_cursor,
    }


def test_itool_all_nan_image_updates_do_not_warn(qtbot) -> None:
    data = xr.DataArray(np.full((4, 4), np.nan), dims=["x", "y"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        win = itool(data, execute=False)
        qtbot.addWidget(win)

        image = win.slicer_area.main_image.slicer_data_items[0]
        image.quickMinMax()
        image.getHistogram()
        image.updateImage()

        controls = ItoolCrosshairControls(win.slicer_area)
        qtbot.addWidget(controls)
        controls.update_content()

        win.slicer_area.refresh_all()

        image_item = erlab.interactive.utils.xImageItem()
        image_item.setDataArray(data)
        image_item.quickMinMax()
        image_item.getHistogram()

    assert [
        warning
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
        and "All-NaN" in str(warning.message)
    ] == []


@pytest.mark.parametrize(
    "test_data_type", ["2D", "3D", "3D_nonuniform", "3D_const_nonuniform"]
)
@pytest.mark.parametrize("condition", ["unbinned", "binned"])
@pytest.mark.parametrize("use_dask", [True, False], ids=["dask", "no_dask"])
def test_itool_tools(qtbot, test_data_type, condition, use_dask) -> None:
    data = _TEST_DATA[test_data_type].copy()
    if use_dask:
        data = data.chunk()

        old_threshold = erlab.interactive.options["io/dask/compute_threshold"]
        # force compute for dask
        erlab.interactive.options["io/dask/compute_threshold"] = 0

    try:
        win = itool(data, execute=False)
        qtbot.addWidget(win)
        win.show()

        main_image = win.slicer_area.images[0]

        logger.info("Test code generation")
        selection_code = main_image.get_selection_code(placeholder="")
        if data.ndim == 2:
            assert not selection_code
        else:
            xarray.testing.assert_identical(
                _exec_data_fragment(data, selection_code),
                main_image.current_data,
            )

        if condition == "binned":
            logger.info("Set bins")
            win.array_slicer.set_bin(0, axis=0, value=3, update=False)
            win.array_slicer.set_bin(0, axis=1, value=2, update=data.ndim != 3)
            if data.ndim == 3:
                win.array_slicer.set_bin(0, axis=2, value=3, update=True)

        logger.info("Test alt key menu")
        viewbox_menu = main_image.vb.getMenu(None)
        assert viewbox_menu is not None
        viewbox_menu.popup(QtCore.QPoint(0, 0))
        viewbox_menu.eventFilter(
            viewbox_menu,
            QtGui.QKeyEvent(
                QtCore.QEvent.KeyPress, QtCore.Qt.Key_Alt, QtCore.Qt.AltModifier
            ),
        )

        logger.info("Check access to cropped data")
        assert isinstance(main_image._current_data_cropped, xr.DataArray)

        if not test_data_type.endswith("nonuniform"):
            logger.info("Opening goldtool from main image")
            main_image.open_in_goldtool()
            qtbot.wait_until(
                lambda: isinstance(
                    win.slicer_area._associated_tools_list[-1], GoldTool
                ),
                timeout=2000,
            )

            logger.info("Opening restool from main image")
            main_image.open_in_restool()
            qtbot.wait_until(
                lambda: isinstance(
                    win.slicer_area._associated_tools_list[-1], ResolutionTool
                ),
                timeout=2000,
            )

            logger.info("Opening dtool from main image")
            main_image.open_in_dtool()
            qtbot.wait_until(
                lambda: isinstance(
                    win.slicer_area._associated_tools_list[-1], DerivativeTool
                ),
                timeout=2000,
            )

        logger.info("Open main image in new window")
        main_image.open_in_new_window()
        qtbot.wait_until(
            lambda: isinstance(win.slicer_area._associated_tools_list[-1], ImageTool),
            timeout=2000,
        )
    finally:
        for img in win.slicer_area.images:
            # Prevent segfault before shutdown
            img.disconnect_signals()
            img.deleteLater()
        if use_dask:
            erlab.interactive.options["io/dask/compute_threshold"] = old_threshold

    logger.info("Closing ImageTool")
    win.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
    win.close()


def test_itool_file_menu_visibility_updates_compute_action(qtbot) -> None:
    data = _TEST_DATA["2D"].copy().chunk()
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    win.slicer_area._in_manager = True
    win.slicer_area.compute_act.setEnabled(False)
    win.mnb._file_menu_visibility()

    assert win.slicer_area.compute_act.isEnabled() == win.slicer_area.data_loadable


def test_copy_selection_code_includes_crop_with_alt(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]
    win.slicer_area.set_manual_limits({"x": [1.0, 3.0], "y": [0.0, 2.0]})

    _press_alt(monkeypatch)

    copied: list[str] = []

    def fake_copy(content: str | list[str]) -> str:
        copied.append(content if isinstance(content, str) else "\n".join(content))
        return copied[-1]

    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", fake_copy)

    main_image.copy_selection_code()
    assert len(copied) == 1
    xr.testing.assert_identical(
        _exec_data_fragment(data, copied[0]),
        data.sel(x=slice(1.0, 3.0), y=slice(0.0, 2.0)),
    )
    win.close()


def test_copy_selection_code_descending_coords(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(4, -1, -1), "y": np.arange(4, -1, -1)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]
    win.slicer_area.set_manual_limits({"x": [1.0, 3.0], "y": [0.0, 2.0]})

    _press_alt(monkeypatch)

    copied: list[str] = []

    def fake_copy(content: str | list[str]) -> str:
        copied.append(content if isinstance(content, str) else "\n".join(content))
        return copied[-1]

    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", fake_copy)

    main_image.copy_selection_code()
    assert len(copied) == 1
    xr.testing.assert_identical(
        _exec_data_fragment(data, copied[0]),
        data.sel(x=slice(3.0, 1.0), y=slice(2.0, 0.0)),
    )
    win.close()


@pytest.mark.parametrize(
    ("x_values", "expected"),
    [
        ([0.0, 1.0, 2.0, 3.0], ".qsel(x=1.0)"),
        ([0.0, 0.5, 2.0, 5.0], ".isel(x=1)"),
    ],
    ids=("uniform", "nonuniform"),
)
def test_empty_selection_code_placeholder_returns_suffix(
    qtbot, x_values: list[float], expected: str
) -> None:
    data = xr.DataArray(
        np.arange(24.0).reshape(2, 3, 4),
        dims=("z", "y", "x"),
        coords={"z": [0.0, 1.0], "y": [0.0, 1.0, 2.0], "x": x_values},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    selection_code = win.slicer_area.main_image.get_selection_code(placeholder="")

    assert selection_code == expected
    xr.testing.assert_identical(
        _exec_data_fragment(data, selection_code),
        data.isel(x=1),
    )


def test_selection_code_applies_cursor_and_inclusive_crop_on_alt(
    qtbot, monkeypatch
) -> None:
    data = _TEST_DATA["3D_nonuniform"].astype(float)
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    main_image = win.slicer_area.images[0]
    alpha_dim = next(str(d) for d in win.slicer_area.data.dims if "alpha" in str(d))
    e_dim = next(str(d) for d in win.slicer_area.data.dims if "eV" in str(d))
    win.slicer_area.set_manual_limits({alpha_dim: [0.0, 2.0], e_dim: [1.0, 3.0]})

    _press_alt(monkeypatch)

    sel_code = main_image.selection_code_for_cursor(
        main_image.slicer_area.current_cursor
    )
    expected = data.isel(alpha=slice(0, 3), beta=2).sel(eV=slice(1.0, 3.0))
    assert "alpha_idx" not in sel_code
    xr.testing.assert_identical(_exec_data_fragment(data, sel_code), expected)
    xr.testing.assert_identical(main_image.current_data, expected)
    xr.testing.assert_identical(
        main_image.make_tool_source_spec().apply(data), expected
    )
    win.close()


def test_qsel_kwargs_multicursor_with_varying_dim(qtbot) -> None:
    data = _TEST_DATA["3D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]

    win.slicer_area.add_cursor()
    win.slicer_area.set_value(axis=2, value=1.0, cursor=0)
    win.slicer_area.set_value(axis=2, value=3.0, cursor=1)

    kwargs, variable = _PlotOperationBuilder(
        main_image
    ).uniform_qsel_kwargs_multicursor()
    assert kwargs == {"beta": [1.0, 3.0]}
    assert variable == "beta"

    win.close()


def test_qsel_kwargs_multicursor_width_only_error(qtbot) -> None:
    data = _TEST_DATA["3D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]

    win.slicer_area.add_cursor()
    win.slicer_area.set_value(axis=2, value=2.0, cursor=0)
    win.slicer_area.set_value(axis=2, value=2.0, cursor=1)
    win.array_slicer.set_bin(0, axis=2, value=3, update=False)
    win.array_slicer.set_bin(1, axis=2, value=1, update=True)

    with pytest.raises(ValueError, match="Cannot plot when"):
        _PlotOperationBuilder(main_image).uniform_qsel_kwargs_multicursor()

    win.close()


def test_qsel_kwargs_multicursor_rejects_nonuniform_axes(qtbot) -> None:
    data = _TEST_DATA["3D_nonuniform"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    main_image = win.slicer_area.images[0]
    main_image.display_axis = (1, 2)

    with pytest.raises(ValueError, match="indexing along non-uniform axes"):
        _PlotOperationBuilder(main_image).uniform_qsel_kwargs_multicursor()

    win.close()


def test_qsel_kwargs_multicursor_with_width_and_value_changes(qtbot) -> None:
    data = _TEST_DATA["3D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]

    win.slicer_area.add_cursor()
    win.slicer_area.set_value(axis=2, value=1.0, cursor=0)
    win.slicer_area.set_value(axis=2, value=3.0, cursor=1)
    win.array_slicer.set_bin(0, axis=2, value=3, update=False)
    win.array_slicer.set_bin(1, axis=2, value=1, update=True)

    kwargs, variable = _PlotOperationBuilder(
        main_image
    ).uniform_qsel_kwargs_multicursor()
    assert list(kwargs.keys())[:2] == ["beta", "beta_width"]
    assert kwargs["beta"] == [1.0, 3.0]
    assert kwargs["beta_width"] == [3.0, 0.0]
    assert variable == "beta"

    win.close()


def test_qsel_kwargs_multicursor_rejects_multiple_varying_dims(qtbot) -> None:
    data = xr.DataArray(
        np.arange(120).reshape((2, 3, 4, 5)),
        dims=["a", "b", "c", "d"],
        coords={
            "a": np.arange(2),
            "b": np.arange(3),
            "c": np.arange(4),
            "d": np.arange(5),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]

    win.slicer_area.add_cursor()
    win.slicer_area.set_value(axis=2, value=1.0, cursor=0)
    win.slicer_area.set_value(axis=3, value=0.0, cursor=0)
    win.slicer_area.set_value(axis=2, value=2.0, cursor=1)
    win.slicer_area.set_value(axis=3, value=1.0, cursor=1)

    with pytest.raises(
        ValueError,
        match="Cannot plot when more than one dimension has differing values"
        " across cursors",
    ):
        _PlotOperationBuilder(main_image).uniform_qsel_kwargs_multicursor()

    win.close()


def test_multicursor_variable_key_with_width_first(qtbot) -> None:
    data = _TEST_DATA["3D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    assert _multicursor_variable_key(["beta_width", "beta"]) == "beta"

    win.close()


def test_make_cursors_single_color_does_not_recreate_cursor(qtbot, monkeypatch) -> None:
    data = _TEST_DATA["2D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    color = win.slicer_area.cursor_colors[0].name()

    def _unexpected_add_cursor(*args, **kwargs):
        raise AssertionError("add_cursor should not be called for one cursor")

    monkeypatch.setattr(win.slicer_area, "add_cursor", _unexpected_add_cursor)

    win.slicer_area.make_cursors([color], update=False)
    win.slicer_area.make_cursors([color], update=True)
    assert win.slicer_area.n_cursors == 1
    assert win.slicer_area.cursor_colors[0].name() == color

    win.close()


def test_multicursor_restore_updates_cursor_combo(qtbot) -> None:
    win = itool(_TEST_DATA["2D"], execute=False)
    qtbot.addWidget(win)
    win.slicer_area.add_cursor()
    win.slicer_area.add_cursor()
    win.slicer_area.set_bin(0, 3)
    win.slicer_area.set_bin(1, 5)

    restored = ImageTool.from_dataset(win.to_dataset())
    qtbot.addWidget(restored)
    cursor_ctrl = restored.cursor_controls
    bin_ctrl = restored.binning_controls
    assert isinstance(cursor_ctrl, ItoolCrosshairControls)
    assert isinstance(bin_ctrl, ItoolBinningControls)

    assert restored.slicer_area.n_cursors == 3
    assert cursor_ctrl.cb_cursors.count() == restored.slicer_area.n_cursors
    assert cursor_ctrl.cb_cursors.currentIndex() == restored.slicer_area.current_cursor
    assert [spin.value() for spin in bin_ctrl.spins] == [3, 5]

    restored.close()
    win.close()


def test_cursor_combo_update_colors_resyncs_stale_count(qtbot) -> None:
    win = itool(_TEST_DATA["2D"], execute=False)
    qtbot.addWidget(win)
    cursor_ctrl = win.cursor_controls
    assert isinstance(cursor_ctrl, ItoolCrosshairControls)

    win.slicer_area.add_cursor()
    win.slicer_area.add_cursor()
    with QtCore.QSignalBlocker(cursor_ctrl.cb_cursors):
        cursor_ctrl.cb_cursors.clear()
        cursor_ctrl.cb_cursors.addItem("stale")

    cursor_ctrl.update_colors()
    assert cursor_ctrl.cb_cursors.count() == 3
    assert cursor_ctrl.cb_cursors.currentIndex() == win.slicer_area.current_cursor
    assert cursor_ctrl.cb_cursors.isEnabled()
    assert cursor_ctrl.btn_rem.isEnabled()

    win.slicer_area.state = {
        **win.slicer_area.state,
        "cursor_colors": ["#cccccc"],
        "current_cursor": 0,
        "slice": {
            **win.slicer_area.array_slicer.state,
            "bins": [[1, 1]],
            "indices": [[2, 2]],
            "values": [[2, 2]],
        },
    }
    with QtCore.QSignalBlocker(cursor_ctrl.cb_cursors):
        cursor_ctrl.cb_cursors.addItem("stale")

    cursor_ctrl.update_colors()
    assert cursor_ctrl.cb_cursors.count() == 1
    assert cursor_ctrl.cb_cursors.currentIndex() == 0
    assert not cursor_ctrl.cb_cursors.isEnabled()
    assert not cursor_ctrl.btn_rem.isEnabled()

    cursor_ctrl.addCursor()
    assert cursor_ctrl.cb_cursors.count() == 2
    assert cursor_ctrl.cb_cursors.isEnabled()
    assert cursor_ctrl.btn_rem.isEnabled()

    cursor_ctrl.remCursor()
    assert cursor_ctrl.cb_cursors.count() == 1
    assert not cursor_ctrl.cb_cursors.isEnabled()
    assert not cursor_ctrl.btn_rem.isEnabled()

    win.close()


def test_itool_dataset_metadata_fields_roundtrip(qtbot, tmp_path: pathlib.Path) -> None:
    file_path = tmp_path / "scan.h5"
    data = xr.DataArray(
        np.arange(25, dtype=np.float32).reshape((5, 5)),
        dims=["alpha", "eV"],
        coords={
            "alpha": np.arange(5, dtype=float),
            "eV": np.arange(5, dtype=float),
            "temperature": ("alpha", np.linspace(10.0, 50.0, 5)),
        },
        name="scan",
    )
    data.to_netcdf(file_path, engine="h5netcdf")

    operation = NormalizeOperation(dims=("alpha",), mode="min")
    expected_display = operation.apply(data)
    provenance_spec = full_data()
    win = ImageTool(
        data,
        file_path=file_path,
        load_func=(
            xr.load_dataarray,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataarray"),
        ),
    )
    qtbot.addWidget(win)
    win.setWindowTitle("saved scan")
    win.set_provenance_spec(provenance_spec)

    area = win.slicer_area
    area.add_cursor()
    area.add_cursor()
    area.set_current_cursor(2)
    area.set_index(0, 4, cursor=2)
    area.set_index(1, 3, cursor=2)
    area.set_bin(0, 3, cursor=2)
    area.set_bin(1, 5, cursor=2)
    area.array_slicer.snap_to_data = True
    area.array_slicer.twin_coord_names = {"temperature"}
    area.array_slicer._cursor_color_params = (
        ("alpha",),
        "temperature",
        "viridis",
        True,
        0.0,
        1.0,
    )
    area._refresh_cursor_colors(tuple(range(area.n_cursors)), None)
    area.set_manual_limits({"alpha": [1.0, 4.0], "eV": [0.0, 3.0]})
    area.set_axis_inverted("alpha", True)
    area.set_colormap(
        "viridis",
        gamma=1.7,
        reverse=True,
        high_contrast=True,
        zero_centered=True,
        levels_locked=True,
        levels_robust=True,
    )
    area.main_image.set_guidelines(3)
    area.main_image._guidelines_items[0].setAngle(60.0)
    area.main_image.add_roi()
    area.apply_filter_operation(operation)

    ds = win.to_dataset()
    saved_state = json.loads(ds.attrs["itool_state"])
    assert set(ds.attrs) == {
        "itool_state",
        "itool_title",
        "itool_name",
        "itool_window_state",
        "erlab_version",
        "itool_provenance_spec",
        "itool_chunks",
    }
    assert ds.attrs["itool_title"] == "saved scan"
    assert ds.attrs["itool_name"] == "scan"
    assert ds.attrs["erlab_version"] == erlab.__version__
    assert json.loads(ds.attrs["itool_window_state"]) == {"visible": False}
    assert json.loads(ds.attrs["itool_provenance_spec"]) == (
        provenance_spec.model_dump(mode="json")
    )
    assert set(saved_state) == {
        "color",
        "slice",
        "current_cursor",
        "manual_limits",
        "axis_inversions",
        "splitter_sizes",
        "file_path",
        "load_func",
        "cursor_colors",
        "controls_visible",
        "plotitem_states",
        "filter_operation",
        "filter_input_dims",
    }
    assert set(saved_state["color"]) == {
        "cmap",
        "gamma",
        "reverse",
        "high_contrast",
        "zero_centered",
        "levels_locked",
        "levels_robust",
        "levels",
    }
    assert set(saved_state["slice"]) == {
        "dims",
        "bins",
        "indices",
        "values",
        "snap_to_data",
        "twin_coord_names",
        "cursor_color_params",
    }

    saved_color = saved_state["color"]
    assert saved_color["cmap"] == "viridis"
    assert saved_color["gamma"] == 1.7
    assert saved_color["reverse"] is True
    assert saved_color["high_contrast"] is True
    assert saved_color["zero_centered"] is True
    assert saved_color["levels_locked"] is True
    assert saved_color["levels_robust"] is True
    assert all(isinstance(level, float) for level in saved_color["levels"])
    assert saved_state["slice"] == {
        "dims": ["alpha", "eV"],
        "bins": [[1, 1], [1, 1], [3, 5]],
        "indices": [[2, 2], [2, 2], [4, 3]],
        "values": [[2.0, 2.0], [2.0, 2.0], [4.0, 3.0]],
        "snap_to_data": True,
        "twin_coord_names": ["temperature"],
        "cursor_color_params": [
            ["alpha"],
            "temperature",
            "viridis",
            True,
            0.0,
            1.0,
        ],
    }
    assert saved_state["current_cursor"] == 2
    assert saved_state["manual_limits"] == {"alpha": [1.0, 4.0], "eV": [0.0, 3.0]}
    assert saved_state["axis_inversions"] == {"alpha": True}
    assert saved_state["splitter_sizes"] == area.splitter_sizes
    assert saved_state["file_path"] == str(file_path)
    assert saved_state["load_func"][0].endswith(".load_dataarray")
    assert saved_state["load_func"][1:] == [
        {"engine": "h5netcdf"},
        {"kind": "dataarray", "value": None},
    ]
    assert len(saved_state["cursor_colors"]) == 3
    assert len(set(saved_state["cursor_colors"])) > 1
    assert saved_state["controls_visible"] is True
    assert saved_state["filter_operation"] == operation.model_dump(mode="json")
    assert len(saved_state["plotitem_states"]) == len(area.axes)
    for plotitem_state in saved_state["plotitem_states"]:
        assert plotitem_state.keys() >= {
            "vb_aspect_locked",
            "vb_autorange",
            "roi_states",
        }
    assert saved_state["plotitem_states"][0]["guideline_state"] == {
        "count": 3,
        "angle": -30.0,
        "offset": [4.0, 3.0],
        "follow_cursor": True,
    }
    assert saved_state["plotitem_states"][0]["roi_states"]

    restored = ImageTool.from_dataset(ds)
    qtbot.addWidget(restored)
    restored_area = restored.slicer_area
    cursor_ctrl = restored.cursor_controls
    color_ctrl = restored.colormap_controls
    bin_ctrl = restored.binning_controls
    assert isinstance(cursor_ctrl, ItoolCrosshairControls)
    assert isinstance(color_ctrl, ItoolColormapControls)
    assert isinstance(bin_ctrl, ItoolBinningControls)
    color_ctrl.cb_colormap.load_all()

    assert restored.windowTitle() == "saved scan"
    assert restored.provenance_spec is not None
    assert restored.provenance_spec.model_dump(mode="json") == (
        provenance_spec.model_dump(mode="json")
    )
    xarray.testing.assert_identical(restored_area._data, data)
    xarray.testing.assert_identical(restored_area.data, expected_display)
    assert restored_area.n_cursors == 3
    assert restored_area.current_cursor == 2
    assert [color.name() for color in restored_area.cursor_colors] == (
        saved_state["cursor_colors"]
    )
    assert cursor_ctrl.cb_cursors.count() == 3
    assert cursor_ctrl.cb_cursors.currentIndex() == 2
    assert [spin.value() for spin in bin_ctrl.spins] == [3, 5]
    restored_slice = restored_area.array_slicer.state
    assert restored_slice["dims"] == ("alpha", "eV")
    assert restored_slice["bins"] == [[1, 1], [1, 1], [3, 5]]
    assert restored_slice["indices"] == [[2, 2], [2, 2], [4, 3]]
    assert restored_slice["values"] == [[2.0, 2.0], [2.0, 2.0], [4.0, 3.0]]
    assert restored_slice["snap_to_data"] is True
    assert restored_slice["twin_coord_names"] == ("temperature",)
    assert restored_slice["cursor_color_params"] == (
        ("alpha",),
        "temperature",
        "viridis",
        True,
        0.0,
        1.0,
    )
    assert restored_area.manual_limits == {"alpha": [1.0, 4.0], "eV": [0.0, 3.0]}
    _assert_manual_limits_view_ranges(restored_area, restored_area.manual_limits)
    assert restored_area.axis_inversions == {"alpha": True}
    _assert_dimension_inverted(restored_area, "alpha", True)
    assert restored_area.colormap_properties["cmap"] == "viridis"
    assert restored_area.colormap_properties["gamma"] == pytest.approx(1.7)
    assert restored_area.colormap_properties["reverse"] is True
    assert restored_area.colormap_properties["high_contrast"] is True
    assert restored_area.colormap_properties["zero_centered"] is True
    assert restored_area.levels_locked
    assert restored_area.levels == pytest.approx(saved_state["color"]["levels"])
    assert color_ctrl.cb_colormap.currentText() == "viridis"
    assert color_ctrl.gamma_widget.value() == pytest.approx(1.7)
    assert restored_area.reverse_act.isChecked()
    assert restored_area.high_contrast_act.isChecked()
    assert restored_area.zero_centered_act.isChecked()
    assert restored_area.lock_levels_act.isChecked()
    assert restored_area.levels_robust is True
    assert restored_area.robust_levels_act.isChecked()
    assert not restored_area.robust_levels_act.isEnabled()
    assert not restored_area._colorbar.isHidden()
    assert restored_area.controls_visible is True
    restored_splitter_sizes = restored_area.splitter_sizes
    assert len(restored_splitter_sizes) == len(saved_state["splitter_sizes"])
    assert [len(sizes) for sizes in restored_splitter_sizes] == [
        len(sizes) for sizes in saved_state["splitter_sizes"]
    ]
    assert restored_area._file_path == file_path
    assert restored_area._load_func is not None
    loader, kwargs, selection = restored_area._load_func
    assert loader is xr.load_dataarray
    assert kwargs == {"engine": "h5netcdf"}
    assert selection == FileDataSelection(kind="dataarray")
    assert restored_area.reloadable
    assert restored_area._recorded_filter == area._recorded_filter
    assert restored_area.state["filter_operation"] == operation.model_dump(mode="json")
    _assert_guideline_state(
        restored_area.main_image,
        count=3,
        angle=-30.0,
        offset=(4.0, 3.0),
    )
    assert len(restored_area.main_image._roi_list) == 1
    saved_roi_points = [
        tuple(point)
        for point in saved_state["plotitem_states"][0]["roi_states"][0]["points"]
    ]
    restored_roi_points = [
        tuple(point)
        for point in restored_area.main_image._serializable_state["roi_states"][0][
            "points"
        ]
    ]
    assert restored_roi_points == saved_roi_points

    restored.close()
    win.close()


def test_itool_state_schema_guard() -> None:
    assert set(imagetool_viewer_state.ImageSlicerState.__annotations__) == {
        "color",
        "slice",
        "current_cursor",
        "manual_limits",
        "axis_inversions",
        "filter_operation",
        "filter_input_dims",
        "cursor_colors",
        "controls_visible",
        "file_path",
        "load_func",
        "splitter_sizes",
        "plotitem_states",
    }
    assert set(imagetool_viewer_state.ColorMapState.__annotations__) == {
        "cmap",
        "gamma",
        "reverse",
        "high_contrast",
        "zero_centered",
        "levels_locked",
        "levels_robust",
        "levels",
    }
    assert set(ArraySlicerState.__annotations__) == {
        "dims",
        "bins",
        "indices",
        "values",
        "snap_to_data",
        "twin_coord_names",
        "cursor_color_params",
    }
    assert set(imagetool_viewer_state.PlotItemState.__annotations__) == {
        "vb_aspect_locked",
        "vb_x_inverted",
        "vb_y_inverted",
        "vb_autorange",
        "roi_states",
        "guideline_state",
    }


def test_itool_plotitem_viewbox_metadata_roundtrip(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    viewbox = win.slicer_area.main_image.getViewBox()
    viewbox.setAspectLocked(True, ratio=1.5)
    viewbox.enableAutoRange(x=False, y=False)

    ds = win.to_dataset()
    saved_state = json.loads(ds.attrs["itool_state"])
    assert saved_state["plotitem_states"][0]["vb_aspect_locked"] == 1.5
    assert saved_state["plotitem_states"][0]["vb_autorange"] == [False, False]

    restored = ImageTool.from_dataset(ds)
    qtbot.addWidget(restored)
    restored_state = restored.slicer_area.main_image._serializable_state
    assert restored_state["vb_aspect_locked"] == 1.5
    assert restored_state["vb_autorange"] == (False, False)

    restored.close()
    win.close()


def test_itool_state_loader_string_selection_roundtrip_and_reload(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
) -> None:
    loader_name = "_metadata_test_loader"

    class _MetadataTestLoader(LoaderBase):
        name = loader_name
        description = "Metadata test loader"

        def load(self, identifier, **kwargs):
            return xr.load_dataset(identifier, **kwargs)

    file_path = tmp_path / "scan.h5"
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
        name="signal",
    )
    data.to_dataset().to_netcdf(file_path, engine="h5netcdf")
    selection = FileDataSelection(
        kind="dataset_variable",
        value="signal",
    )
    monkeypatch.setitem(erlab.io.loaders._loaders, loader_name, _MetadataTestLoader())
    monkeypatch.setitem(erlab.io.loaders._alias_mapping, loader_name, loader_name)

    win = ImageTool(
        data,
        file_path=file_path,
        load_func=(loader_name, {"engine": "h5netcdf"}, selection),
    )
    qtbot.addWidget(win)
    ds = win.to_dataset()
    saved_state = json.loads(ds.attrs["itool_state"])
    assert saved_state["load_func"] == [
        loader_name,
        {"engine": "h5netcdf"},
        {"kind": "dataset_variable", "value": "signal"},
    ]

    restored = ImageTool.from_dataset(ds)
    qtbot.addWidget(restored)
    assert restored.slicer_area._load_func == (
        loader_name,
        {"engine": "h5netcdf"},
        FileDataSelection(kind="dataset_variable", value="signal"),
    )
    assert restored.slicer_area.reloadable

    updated = (data + 100.0).rename("signal")
    updated.to_dataset().to_netcdf(file_path, engine="h5netcdf")
    with qtbot.wait_signal(restored.slicer_area.sigDataChanged):
        restored.slicer_area.reload()
    xarray.testing.assert_identical(restored.slicer_area.data, updated)

    restored.close()
    win.close()


def test_itool_state_builtin_callable_loader_restores_after_registry_reset(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    file_path = tmp_path / "scan.h5"
    data = xr.DataArray(
        np.arange(4.0).reshape((2, 2)),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(2)},
        name="signal",
    )
    data.to_netcdf(file_path, engine="h5netcdf")
    win = ImageTool(
        data,
        file_path=file_path,
        load_func=(
            xr.load_dataarray,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataarray"),
        ),
    )
    qtbot.addWidget(win)
    serialized = win.to_dataset()

    monkeypatch.setattr(imagetool_load_source, "_LOCAL_CALLABLE_LOADERS", {})
    restored = ImageTool.from_dataset(serialized)
    qtbot.addWidget(restored)

    assert restored.slicer_area._load_func == (
        xr.load_dataarray,
        {"engine": "h5netcdf"},
        FileDataSelection(kind="dataarray"),
    )
    assert restored.slicer_area.reloadable

    updated = data + 10.0
    updated.to_netcdf(file_path, engine="h5netcdf")
    with qtbot.wait_signal(restored.slicer_area.sigDataChanged):
        restored.slicer_area.reload()
    xarray.testing.assert_identical(restored.slicer_area.data, updated)

    restored.close()
    win.close()


def test_itool_state_spreadsheet_metadata_source_roundtrip(
    qtbot,
    tmp_path: pathlib.Path,
    example_loader,
) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        name="signal",
    )
    source = erlab.io.metadata.ExcelMetadataSource(
        tmp_path / "metadata.xlsx",
        sheet_name="Measurements",
        file_name_column="File",
        coordinate_mapping={"Temperature": "sample_temp"},
        row_range=(20, 27),
    )
    win = ImageTool(
        data,
        file_path=tmp_path / "scan_0001.h5",
        load_func=(
            example_loader.name,
            {"metadata": source},
            FileDataSelection(kind="dataarray"),
        ),
    )
    qtbot.addWidget(win)

    serialized = win.to_dataset()
    saved_state = json.loads(serialized.attrs["itool_state"])
    json.dumps(json.loads(serialized.attrs["itool_provenance_spec"]))
    assert saved_state["load_func"][1]["metadata"] == {
        "__erlab_spreadsheet_metadata_source__": {
            "type": "excel",
            "path": str(source.path),
            "sheet_name": "Measurements",
            "file_name_column": "File",
            "coordinate_mapping": {"Temperature": "sample_temp"},
            "attribute_mapping": {},
            "overwrite": False,
            "row_range": [20, 27],
        }
    }

    restored = ImageTool.from_dataset(serialized)
    qtbot.addWidget(restored)
    assert restored.slicer_area._load_func is not None
    restored_source = restored.slicer_area._load_func[1]["metadata"]
    assert isinstance(restored_source, erlab.io.metadata.ExcelMetadataSource)
    assert restored_source.sheet_name == "Measurements"
    assert restored_source.coordinate_mapping == {"Temperature": "sample_temp"}
    assert restored_source.row_range == (20, 27)

    restored.close()
    win.close()


def _assert_file_replay(spec: ToolProvenanceSpec, expected: xr.DataArray) -> None:
    code = spec.display_code()
    assert code is not None
    tokens = tokenize.generate_tokens(io.StringIO(code).readline)
    assert "imagetool" not in {t.string for t in tokens if t.type == tokenize.NAME}
    namespace: dict[str, typing.Any] = {}
    exec(code, namespace)  # noqa: S102
    with namespace[spec.active_name] as reloaded:
        xarray.testing.assert_identical(reloaded, expected)


@pytest.mark.parametrize("loader", [xr.load_dataarray, xr.open_dataarray])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("with_saved_provenance", [False, True])
def test_itool_legacy_file_selection_restore_recovers_provenance(
    qtbot, tmp_path: pathlib.Path, loader, index, with_saved_provenance, monkeypatch
) -> None:
    file_path = tmp_path / "imagetool-selection.h5"
    displayed = xr.DataArray(
        np.arange(6, dtype=float).reshape(2, 3), dims=("x", "y"), name="signal"
    )
    displayed.to_netcdf(file_path, engine="h5netcdf")
    selection = FileDataSelection(kind="dataarray")
    win = ImageTool(
        displayed,
        file_path=file_path,
        load_func=(loader, {"engine": "h5netcdf"}, selection),
    )
    qtbot.addWidget(win)
    serialized = win.to_dataset()
    state = json.loads(serialized.attrs["itool_state"])
    state["load_func"][2] = index
    serialized.attrs["itool_state"] = json.dumps(state)
    if with_saved_provenance:
        provenance_payload = json.loads(serialized.attrs["itool_provenance_spec"])
        provenance_payload["file_load_source"]["replay_call"]["selection"] = {
            "kind": "parsed_index",
            "value": index,
        }
        provenance_payload["seed_code"] = (
            "derived = erlab.interactive.imagetool.viewer_state._parse_input("
            f"{loader.__module__}.{loader.__name__}({str(file_path)!r}))[{index}]"
        )
        provenance_payload["file_load_source"]["load_code"] = provenance_payload[
            "seed_code"
        ].replace("derived = ", "data = ")
        serialized.attrs["itool_provenance_spec"] = json.dumps(provenance_payload)
    else:
        serialized.attrs.pop("itool_provenance_spec")

    restored = ImageTool.from_dataset(serialized)
    qtbot.addWidget(restored)

    area = restored.slicer_area
    assert area._load_func is not None
    expected_selection = (
        FileDataSelection(kind="parsed_index", value=index) if index else selection
    )
    assert area._load_func[2] == expected_selection
    spec = restored.provenance_spec
    if not index or with_saved_provenance:
        assert spec is not None
        assert spec.file_load_source.replay_call.selection == expected_selection
    else:
        assert spec is None

    errors = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *_args: errors.append(sys.exception()),
    )
    changed = displayed + 100
    changed.to_netcdf(file_path, engine="h5netcdf")
    area.reload_act.trigger()
    assert area._load_func[2] == expected_selection
    if index:
        assert len(errors) == 1
        assert isinstance(errors[0], IndexError)
        xarray.testing.assert_identical(area._data, displayed)
        assert restored.provenance_spec == spec
        return

    assert not errors
    xarray.testing.assert_identical(area._data, changed)
    _assert_file_replay(spec, changed)

    restored.close()
    win.close()


@pytest.mark.parametrize("conflict", ["index", "loader", "path", "kwargs"])
def test_itool_restoring_a_position_does_not_replace_a_different_origin(
    qtbot, tmp_path: pathlib.Path, conflict
) -> None:
    data = xr.DataArray(np.zeros((2, 3)), dims=("x", "y"), name="scan")
    window = ImageTool(
        data,
        file_path=tmp_path / "scan.h5",
        load_func=(xr.load_dataarray, {}, FileDataSelection(kind="dataarray")),
    )
    qtbot.addWidget(window)
    serialized = window.to_dataset()
    state = json.loads(serialized.attrs["itool_state"])
    state["load_func"][2] = 0
    serialized.attrs["itool_state"] = json.dumps(state)
    recipe = json.loads(serialized.attrs["itool_provenance_spec"])
    source = recipe["file_load_source"]
    call = source["replay_call"]
    call["selection"] = {"kind": "parsed_index", "value": int(conflict == "index")}
    if conflict == "loader":
        call["target"] = "xarray.load_dataset"
    elif conflict == "path":
        source["path"] = str(tmp_path / "other.h5")
    elif conflict == "kwargs":
        call["kwargs"] = {"group": "other"}
    serialized.attrs["itool_provenance_spec"] = json.dumps(recipe)

    restored = ImageTool.from_dataset(serialized)
    qtbot.addWidget(restored)
    assert restored.slicer_area._load_func[2].kind == "dataarray"
    assert restored.provenance_spec.file_load_source.model_dump(mode="json") == source


@pytest.mark.parametrize("index", [0, 1])
def test_itool_reload_closes_the_reader_if_selection_fails_or_result_closes(
    qtbot, tmp_path: pathlib.Path, index
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"), name="scan")
    path = tmp_path / "reader.h5"
    data.to_netcdf(path, engine="h5netcdf")
    closed = []

    def read(path):
        dataset = xr.open_dataset(path, engine="h5netcdf")
        close = dataset._close

        def record_close():
            close()
            closed.append(path)

        dataset.set_close(record_close)
        return dataset

    position = FileDataSelection(kind="parsed_index", value=index)
    window = ImageTool(data, file_path=path, load_func=(read, {}, position))
    qtbot.addWidget(window)
    area = window.slicer_area
    if index:
        with pytest.raises(IndexError, match="out of range"):
            area._fetch_for_reload()
        assert area._load_func[2] == position
    else:
        with area._fetch_for_reload() as reloaded:
            assert not closed
            xarray.testing.assert_identical(reloaded, data)
            assert area._load_func[2] == FileDataSelection(
                kind="dataset_variable", value="scan"
            )
    assert closed == [path]


def test_itool_restore_does_not_invoke_persisted_legacy_loader(
    qtbot,
    tmp_path: pathlib.Path,
) -> None:
    win = ImageTool(_TEST_DATA["2D"])
    qtbot.addWidget(win)
    serialized = win.to_dataset()
    victim = tmp_path / "must-not-be-removed.txt"
    victim.write_text("preserve me")
    state = json.loads(serialized.attrs["itool_state"])
    state["file_path"] = str(victim)
    state["load_func"] = ["os:remove", {}, 0]
    serialized.attrs["itool_state"] = json.dumps(state)
    serialized.attrs.pop("itool_provenance_spec", None)

    restored = ImageTool.from_dataset(serialized)
    qtbot.addWidget(restored)

    assert victim.read_text() == "preserve me"
    assert restored.slicer_area._load_func is None
    restored.close()
    win.close()


@pytest.mark.parametrize(
    "load_func",
    [
        ["os:remove", 1, None],
        ["os:remove", {}, {"invalid": True}],
    ],
)
def test_itool_rejects_malformed_pending_loader_state(
    qtbot,
    tmp_path: pathlib.Path,
    load_func: list[typing.Any],
) -> None:
    win = ImageTool(_TEST_DATA["2D"])
    qtbot.addWidget(win)
    file_path = tmp_path / "scan.h5"
    file_path.touch()
    win.slicer_area._file_path = file_path

    assert not win.slicer_area._restore_serialized_load_func(load_func)
    assert win.slicer_area._load_func is None
    assert not win.slicer_area._direct_reloadable()


def test_itool_legacy_dataset_selection_migrates_on_explicit_reload(
    qtbot,
    tmp_path: pathlib.Path,
) -> None:
    source = xr.DataArray(
        np.arange(6, dtype=float).reshape(2, 3),
        dims=("x", "y"),
        name="signal",
    )
    file_path = tmp_path / "imagetool-dataset-selection.h5"
    source.to_dataset().to_netcdf(file_path, engine="h5netcdf")
    displayed = source.rename("renamed")
    win = ImageTool(
        displayed,
        file_path=file_path,
        load_func=(
            xr.load_dataset,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataset_variable", value="signal"),
        ),
    )
    qtbot.addWidget(win)
    serialized = win.to_dataset()
    state = json.loads(serialized.attrs["itool_state"])
    state["load_func"][2] = 0
    serialized.attrs["itool_state"] = json.dumps(state)
    serialized.attrs.pop("itool_provenance_spec", None)

    restored = ImageTool.from_dataset(serialized)
    qtbot.addWidget(restored)
    assert restored.slicer_area._load_func is not None
    assert restored.slicer_area._load_func[2] == FileDataSelection(
        kind="parsed_index",
        value=0,
    )

    assert restored.slicer_area._reload()
    assert restored.slicer_area._load_func is not None
    assert restored.slicer_area._load_func[2] == FileDataSelection(
        kind="dataset_variable",
        value="signal",
    )
    expected = xr.load_dataset(file_path, engine="h5netcdf")["signal"]
    assert restored.slicer_area.data.dims == expected.dims
    assert restored.slicer_area.data.name == expected.name
    np.testing.assert_array_equal(restored.slicer_area.data.values, expected.values)
    assert restored.provenance_spec is not None
    _assert_file_replay(restored.provenance_spec, expected)

    restored.close()
    win.close()


def test_legacy_extension_loader_selection_requires_callable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    selection = FileDataSelection(kind="parsed_index", value=0)
    replay_call = FileReplayCall(
        kind="extension_loader",
        target="lab_loader.py",
        source_hash="a" * 64,
        capability_id="load_data",
        selection=selection,
    )
    resolved = types.SimpleNamespace(
        kind="extension_loader",
        selection=selection,
        loader_label="Extension Loader",
        loader_text="lab_loader.py: Loader",
        kwargs_text="(none)",
        replay_call=lambda: replay_call,
    )
    monkeypatch.setattr(
        imagetool_load_source,
        "_resolve_load_func",
        lambda _load_func: resolved,
    )

    with pytest.raises(TypeError, match="requires a callable"):
        imagetool_load_source._migrate_legacy_file_data_selection(
            tmp_path / "source.dat",
            ("lab_loader.py", {}, selection),
        )


def test_legacy_extension_loader_selection_calls_pinned_loader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    selection = FileDataSelection(kind="parsed_index", value=0)
    descriptor = erlab.extensions.LoaderDescriptor(
        id="load_data",
        name="Load Data",
        category="Lab",
        summary="",
        function_name="load_data",
    )

    class _Loader:
        script_name = "lab_loader.py"
        source_hash = "a" * 64
        loader_id = "load_data"

        def __init__(self) -> None:
            self.descriptor = descriptor

        def __call__(self, _path: pathlib.Path) -> xr.Dataset:
            return xr.Dataset({"signal": xr.DataArray([1.0], dims=("x",))})

    monkeypatch.setattr(
        imagetool_load_source,
        "_registered_extension_loader",
        lambda *_args: None,
    )

    assert imagetool_load_source._migrate_legacy_file_data_selection(
        tmp_path / "source.dat",
        (_Loader(), {}, selection),
    ) == FileDataSelection(kind="dataset_variable", value="signal")


def test_extension_loader_load_code_adds_numpy_import(tmp_path: pathlib.Path) -> None:
    resolved = imagetool_load_source._ResolvedLoadFunc(
        kind="extension_loader",
        target="lab_loader.py",
        loader_label="Extension Loader",
        loader_text="Lab Loader",
        loader_expr="script.load_data",
        imports=("import pathlib",),
        setup_lines=(),
        loader_name=None,
        kwargs={"indices": np.array([1, 2])},
        selection=FileDataSelection(kind="dataarray"),
        cast_float64=False,
        extension_source_hash="a" * 64,
        extension_capability_id="load_data",
    )

    code = resolved.load_code(tmp_path / "source.dat", assign="data")

    assert code is not None
    assert "import numpy as np" in code
    namespace = {
        "script": types.SimpleNamespace(
            load_data=lambda _path, **_kwargs: xr.DataArray([1.0])
        )
    }
    exec(code, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["data"], xr.DataArray([1.0]))


def test_extension_loader_load_code_rejects_unmigrated_selection(
    tmp_path: pathlib.Path,
) -> None:
    load_source = FileLoadSource(
        path=str(tmp_path / "source.dat"),
        loader_label="Extension Loader",
        loader_text="lab_loader.py: Load data",
        kwargs_text="",
        replay_call=FileReplayCall(
            kind="extension_loader",
            target="lab_loader.py",
            source_hash="a" * 64,
            capability_id="load_data",
            selection=FileDataSelection(kind="parsed_index", value=0),
        ),
    )

    code = imagetool_load_source._extension_loader_load_code(
        load_source,
        assign="data",
        function_name="load_data",
        module_name="script",
        script_path=pathlib.Path("lab_loader.py"),
    )
    assert code is None


def test_extension_loader_resolution_rejects_missing_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Loader:
        script_name = "lab_loader.py"
        source_hash = "a" * 64
        loader_id = "load_data"

        def __call__(self, _path: pathlib.Path) -> xr.DataArray:
            return xr.DataArray([1.0])

    with pytest.raises(ValueError, match="descriptor is unavailable"):
        imagetool_load_source._resolve_load_func(
            (_Loader(), {}, FileDataSelection(kind="dataarray"))
        )


def test_extension_loader_execution_uses_public_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    selection = FileDataSelection(kind="dataarray")
    source_file = tmp_path / "source.dat"
    source_file.write_text("data")
    replay_call = FileReplayCall(
        kind="extension_loader",
        target="lab_loader.py",
        source_hash="a" * 64,
        capability_id="load_data",
        selection=selection,
    )
    source = FileLoadSource(
        path=str(source_file),
        loader_label="Extension Loader",
        loader_text="Lab Loader",
        kwargs_text="(none)",
        replay_call=replay_call,
        load_code=None,
    )
    calls: list[tuple[pathlib.Path, dict[str, object]]] = []
    monkeypatch.setattr(
        erlab.extensions,
        "run_loader",
        lambda path, **kwargs: calls.append((path, kwargs)) or xr.DataArray([1.0]),
    )

    result = imagetool_load_source._load_file_source_object(source)

    xr.testing.assert_identical(result, xr.DataArray([1.0]))
    assert calls[0][0] == source_file
    assert calls[0][1]["registered_script"] == "lab_loader.py"


@pytest.mark.parametrize(
    ("capability_status", "expected"),
    [
        ("missing-source", "extension-missing-source"),
        ("unsupported-api", "extension-unsupported-api"),
    ],
)
def test_extension_file_status_maps_capability_status(
    tmp_path: pathlib.Path,
    capability_status: str,
    expected: str,
) -> None:
    source_file = tmp_path / "source.dat"
    source_file.write_text("data")
    spec = file_load(
        start_label="Load source",
        seed_code=None,
        file_load_source=FileLoadSource(
            path=str(source_file),
            loader_label="Extension Loader",
            loader_text="Lab Loader",
            kwargs_text="(none)",
            replay_call=FileReplayCall(
                kind="extension_loader",
                target="lab_loader.py",
                source_hash="a" * 64,
                capability_id="load_data",
                selection=FileDataSelection(kind="dataarray"),
            ),
        ),
    )

    assert (
        provenance_execution.file_load_source_status(
            spec,
            extension_status_resolver=lambda *_args: capability_status,
        )
        == expected
    )


def test_itool_state_optional_metadata_fields_restore_defaults(qtbot) -> None:
    win = itool(_TEST_DATA["2D"], execute=False)
    qtbot.addWidget(win)
    ds = win.to_dataset()
    state = json.loads(ds.attrs["itool_state"])
    state["color"].pop("levels_robust")
    for key in (
        "axis_inversions",
        "controls_visible",
        "splitter_sizes",
        "file_path",
        "load_func",
        "plotitem_states",
        "filter_operation",
    ):
        state.pop(key, None)
    ds.attrs["itool_state"] = json.dumps(state)

    restored = ImageTool.from_dataset(ds)
    qtbot.addWidget(restored)
    assert restored.slicer_area.controls_visible is True
    assert restored.slicer_area.axis_inversions == {}
    assert restored.slicer_area._file_path is None
    assert restored.slicer_area._load_func is None
    assert restored.slicer_area.n_cursors == 1
    assert restored.slicer_area.current_cursor == 0
    assert restored.slicer_area.state["plotitem_states"]
    assert restored.slicer_area.levels_robust is False
    assert not restored.slicer_area.robust_levels_act.isChecked()

    restored.slicer_area.set_colormap(levels_robust=True)
    restored.slicer_area.state = state
    assert restored.slicer_area.levels_robust is False
    assert not restored.slicer_area.robust_levels_act.isChecked()

    restored.close()
    win.close()


def test_locked_levels_state_uses_json_scalars(qtbot) -> None:
    data = _TEST_DATA["2D"].astype(np.float32)
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    win.slicer_area.lock_levels(True)
    restored = ImageTool.from_dataset(win.to_dataset())
    qtbot.addWidget(restored)

    assert restored.slicer_area.levels_locked
    assert restored.slicer_area.levels == pytest.approx(win.slicer_area.levels)

    restored.close()
    win.close()


@pytest.mark.parametrize(
    "field", dataclasses.fields(imagetool_viewer_state._ColorMapSettings)
)
def test_colormap_settings_live_and_pending_partial_updates(qtbot, field) -> None:
    from erlab.interactive.imagetool.manager._workspace._pending import (
        _PendingWorkspacePayloads,
    )

    changes = {
        "cmap": "viridis",
        "gamma": 1.7,
        "reverse": True,
        "high_contrast": True,
        "zero_centered": True,
        "levels_locked": False,
        "levels_robust": True,
        "levels": (-2.0, 7.0),
    }
    assert set(changes) == {
        item.name
        for item in dataclasses.fields(imagetool_viewer_state._ColorMapSettings)
    }
    assert set(changes) == set(imagetool_viewer_state.ColorMapState.__annotations__)
    win = ImageTool(_TEST_DATA["2D"], cmap="magma", gamma=0.5)
    qtbot.addWidget(win)
    area = win.slicer_area
    area.set_colormap(levels_locked=True, levels=(-1.0, 5.0))
    pending_state = json.loads(json.dumps({"color": area.colormap_properties}))

    update = {field.name: changes[field.name]}
    area.set_colormap(**update)
    _PendingWorkspacePayloads._update_pending_link_colormap_state(pending_state, update)

    live_color = area.colormap_properties
    pending_color = imagetool_viewer_state._ColorMapSettings.from_state(
        pending_state["color"]
    ).to_state(include_levels=area.levels_locked)
    assert live_color == pending_color
    assert (
        area._color_settings.to_state(include_levels=area.levels_locked) == live_color
    )
    win.close()


def test_colormap_settings_follow_level_span_and_lock_actions(qtbot) -> None:
    win = ImageTool(_TEST_DATA["2D"])
    qtbot.addWidget(win)
    area = win.slicer_area
    area.lock_levels_act.trigger()
    assert area._color_settings.levels_locked
    area._colorbar.cb.setSpanRegion((1.0, 8.0))
    assert area._color_settings.levels == pytest.approx((1.0, 8.0))
    area.levels = (-2.0, 6.0)
    assert area._color_settings.levels == pytest.approx((-2.0, 6.0))
    area.lock_levels_act.trigger()
    assert not area._color_settings.levels_locked
    assert "levels" not in area.colormap_properties
    area.lock_levels_act.trigger()
    assert area._color_settings.levels_locked
    assert area._color_settings.levels == pytest.approx(area.levels)
    assert area.robust_levels_act.isEnabled() is False
    win.close()


def test_levels_preserve_requested_span_with_nonfinite_cached_limits(qtbot) -> None:
    win = itool(_TEST_DATA["2D"], execute=False)
    qtbot.addWidget(win)
    win.slicer_area.array_slicer.__dict__["limits"] = (np.nan, np.nan)

    win.slicer_area.levels = (-1.0, 1.0)

    assert not win.slicer_area.levels_locked
    assert win.slicer_area.levels == pytest.approx((-1.0, 1.0))

    win.close()


def _assert_robust_visible_image_levels(
    area: ImageSlicerArea,
) -> list[tuple[float, float]]:
    limits = []
    for plot in area.images:
        image = plot.slicer_data_items[area.current_cursor]
        assert image.isVisible()
        finite_values = image.image[np.isfinite(image.image)]
        q_dtype = np.result_type(finite_values.dtype.type(0), 0.0)
        expected = np.percentile(finite_values, np.array([2, 98], dtype=q_dtype))
        np.testing.assert_array_equal(image.getLevels(), expected)
        limits.append(tuple(expected))
    return limits


def test_itool_robust_levels_follow_slices_and_cursors(qtbot) -> None:
    values = ((np.arange(12 * 10 * 4) * 37) % 503).astype(np.float32).reshape(12, 10, 4)
    values *= np.arange(1, 5, dtype=np.float32)
    values += np.arange(4, dtype=np.float32) * 1000
    values[0, 0, 0] = np.nan
    values[1, 1, 1] = np.inf
    values[2, 2, 2] = -np.inf
    values[3, 3, 3] = 1.0e6
    data = xr.DataArray(
        values,
        dims=("alpha", "eV", "beta"),
        coords={"alpha": np.arange(12), "eV": np.arange(10), "beta": np.arange(4)},
    )
    original = data.copy(deep=True)
    win = ImageTool(data)
    qtbot.addWidget(win)
    win.show()
    area = win.slicer_area

    assert area.levels_robust is False
    assert area.robust_levels_act.isCheckable()
    assert not area.robust_levels_act.isChecked()
    assert area.robust_levels_act.isEnabled()
    actions = win.mnb.menu_dict["viewMenu"].actions()
    assert actions[actions.index(area.lock_levels_act) + 1] is area.robust_levels_act

    images_before = [plot.slicer_data_items[0].image.copy() for plot in area.images]
    area.main_image.getViewBox().setRange(
        xRange=(2.0, 5.0), yRange=(3.0, 6.0), padding=0.0
    )
    area.robust_levels_act.trigger()
    assert area.levels_robust is True
    initial_limits = _assert_robust_visible_image_levels(area)
    for plot, before in zip(area.images, images_before, strict=True):
        np.testing.assert_array_equal(plot.slicer_data_items[0].image, before)

    area.set_index(2, 0)
    first_cursor_limits = _assert_robust_visible_image_levels(area)
    assert first_cursor_limits[0] != initial_limits[0]

    area.add_cursor()
    area.set_index(2, 3, cursor=1)
    area.set_current_cursor(1)
    second_cursor_limits = _assert_robust_visible_image_levels(area)
    assert second_cursor_limits[0] != first_cursor_limits[0]
    area.set_current_cursor(0)
    assert _assert_robust_visible_image_levels(area) == first_cursor_limits
    area.robust_levels_act.trigger()
    assert area.levels_robust is False
    for plot in area.images:
        image = plot.slicer_data_items[0]
        finite_values = image.image[np.isfinite(image.image)]
        np.testing.assert_array_equal(
            image.getLevels(), (finite_values.min(), finite_values.max())
        )
    xr.testing.assert_identical(data, original)
    xr.testing.assert_identical(area.data, original)
    win.close()


def test_itool_robust_levels_keep_preference_while_locked(qtbot) -> None:
    win = ImageTool(_TEST_DATA["3D"].astype(np.float32))
    qtbot.addWidget(win)
    win.show()
    area = win.slicer_area
    area.set_colormap(levels_robust=True)
    _assert_robust_visible_image_levels(area)

    area.lock_levels(True)
    area.levels = (10.0, 100.0)
    assert area.levels_robust is True
    assert area.robust_levels_act.isChecked()
    assert not area.robust_levels_act.isEnabled()
    assert area.robust_levels_act.toolTip()

    area.set_index(2, 0)
    area.add_cursor()
    area.set_index(1, 0, cursor=1)
    area.set_current_cursor(1)
    for plot in area.images:
        for image in plot.slicer_data_items:
            np.testing.assert_array_equal(image.getLevels(), (10.0, 100.0))

    area.lock_levels(False)
    assert area.levels_robust is True
    assert area.robust_levels_act.isChecked()
    assert area.robust_levels_act.isEnabled()
    _assert_robust_visible_image_levels(area)
    win.close()


def test_figure_composer_multicursor_line_seeds_normalization_and_colors(
    qtbot,
) -> None:
    data = _TEST_DATA["2D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    line_plot = win.slicer_area.get_axes(1)

    win.slicer_area.add_cursor()
    win.slicer_area.set_value(axis=1, value=1.0, cursor=0)
    win.slicer_area.set_value(axis=1, value=3.0, cursor=1)
    win.slicer_area.cursor_colors = [QtGui.QColor("#123456"), QtGui.QColor("#654321")]
    line_plot.set_normalize(True)
    win.slicer_area.set_manual_limits({"alpha": [1.0, 3.0]})

    operation = build_figure_composer_operation(line_plot, source_name="data")
    assert operation.kind == FigureOperationKind.LINE
    assert operation.line_x == "alpha"
    assert operation.line_selection == {"eV": [1.0, 3.0]}
    assert operation.line_iter_dim == "eV"
    assert operation.line_normalize == "mean"
    assert operation.line_colors == ("#123456", "#654321")
    assert operation.xlim == (1.0, 3.0)

    win.close()


def test_figure_composer_multicursor_line_skips_default_colors(qtbot) -> None:
    data = _TEST_DATA["2D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    line_plot = win.slicer_area.get_axes(1)

    win.slicer_area.add_cursor()
    win.slicer_area.set_value(axis=1, value=1.0, cursor=0)
    win.slicer_area.set_value(axis=1, value=3.0, cursor=1)

    operation = build_figure_composer_operation(line_plot, source_name="data")
    assert operation.kind == FigureOperationKind.LINE
    assert operation.line_x == "alpha"
    assert operation.line_selection == {"eV": [1.0, 3.0]}
    assert operation.line_iter_dim == "eV"
    assert operation.line_normalize == "none"
    assert operation.line_colors == ()

    win.close()


def test_figure_composer_line_without_multicursor_variation(qtbot) -> None:
    data = _TEST_DATA["2D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    line_plot = win.slicer_area.get_axes(1)

    operation = build_figure_composer_operation(line_plot, source_name="data")
    assert operation.kind == FigureOperationKind.LINE
    assert operation.line_x == "alpha"
    assert operation.line_selection == {"eV": 2.0}
    assert operation.line_iter_dim is None

    win.close()


def test_figure_composer_multicursor_image_seeds_norm_settings(qtbot) -> None:
    data = _TEST_DATA["3D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]

    win.slicer_area.add_cursor()
    win.slicer_area.set_value(axis=2, value=1.0, cursor=0)
    win.slicer_area.set_value(axis=2, value=2.0, cursor=1)
    win.slicer_area.set_colormap(
        cmap="magma",
        gamma=1.5,
        reverse=True,
        high_contrast=True,
        zero_centered=True,
    )
    win.slicer_area.levels = (1.0, 4.0)
    win.slicer_area.lock_levels(True)
    main_image.getViewBox().setAspectLocked(True)

    operation = build_figure_composer_operation(main_image, source_name="data")
    assert operation.kind == FigureOperationKind.PLOT_SLICES
    assert operation.transpose is True
    assert operation.same_limits is True
    assert operation.axis == "image"
    assert operation.cmap == "magma_r"
    assert operation.norm_name == "CenteredInversePowerNorm"
    assert operation.norm_gamma == pytest.approx(1.5)
    assert operation.vcenter == pytest.approx(62.0)
    assert operation.halfrange == pytest.approx(62.0)
    assert operation.slice_dim == "beta"
    assert operation.slice_values == (1.0, 2.0)

    win.close()


def test_figure_composer_single_cursor_image_seeds_cut_and_width(qtbot) -> None:
    data = _TEST_DATA["3D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]

    win.slicer_area.array_slicer.set_bin(0, 2, 3)

    operation = build_figure_composer_operation(main_image, source_name="data")
    assert operation.kind == FigureOperationKind.PLOT_ARRAY
    assert len(operation.map_selections) == 1
    assert operation.map_selections[0].qsel["beta"] == pytest.approx(2.0)
    assert operation.map_selections[0].qsel["beta_width"] == pytest.approx(3.0)
    assert operation.extra_kwargs == {}

    win.close()


@pytest.mark.parametrize("cursor_count", [1, 2])
@pytest.mark.parametrize(
    ("invert_x", "invert_y", "equal_aspect", "descending", "transpose", "crop"),
    [
        (False, False, False, False, False, False),
        (True, False, False, False, False, False),
        (False, True, True, False, False, True),
        (True, True, True, False, True, True),
        (False, False, True, True, True, True),
        (True, False, True, True, False, True),
        (False, True, False, True, True, False),
        (True, True, False, True, False, False),
    ],
)
def test_figure_composer_image_preserves_axis_direction_and_aspect(
    qtbot, cursor_count, invert_x, invert_y, equal_aspect, descending, transpose, crop
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    from erlab.interactive._figurecomposer import (
        FigureAxesSelectionState,
        FigureComposerTool,
        FigureSourceState,
        FigureSubplotsState,
    )
    from erlab.interactive._figurecomposer._rendering import _render_into_figure

    data = _TEST_DATA["3D"].copy()
    if descending:
        data = data.isel(alpha=slice(None, None, -1), eV=slice(None, None, -1))
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    area = win.slicer_area
    if cursor_count == 2:
        area.add_cursor()
        area.set_value(axis=2, value=1.0, cursor=0)
        area.set_value(axis=2, value=3.0, cursor=1)
    if transpose:
        area.transpose_main_image()
    image_plot = area.main_image
    image_plot.getViewBox().setAspectLocked(equal_aspect)
    if crop:
        image_plot.getViewBox().setRange(
            xRange=(1.0, 3.0), yRange=(1.0, 3.0), padding=0.0
        )
    image_plot.getViewBox().invertX(invert_x)
    image_plot.getViewBox().invertY(invert_y)

    operation = build_figure_composer_operation(image_plot, source_name="data")
    assert operation.invert_x is invert_x
    assert operation.invert_y is invert_y
    assert not operation.crop
    if cursor_count == 1:
        assert operation.aspect == ("equal" if equal_aspect else "auto")
        assert "aspect" not in operation.extra_kwargs
    else:
        assert operation.axis == ("image" if equal_aspect else "auto")
    if crop:
        assert operation.xlim is not None
        assert operation.ylim is not None
    operation = operation.model_copy(
        update={
            "crop": crop,
            "axes": FigureAxesSelectionState(
                axes=tuple((0, col) for col in range(cursor_count))
            ),
        }
    )

    source = area._tool_source_parent_data()
    composer = FigureComposerTool.from_sources(
        {"data": source},
        sources=(FigureSourceState(name="data", label="data"),),
        operations=(operation,),
        setup=FigureSubplotsState(ncols=cursor_count),
        primary_source="data",
    )
    qtbot.addWidget(composer)
    rendered = Figure()
    _render_into_figure(composer, rendered, sync_visible=False)
    assert composer._operation_render_errors == {}
    namespace = {"data": source}
    exec(composer.generated_code(), namespace)  # noqa: S102
    try:
        for figure in (rendered, namespace["fig"]):
            assert len(figure.axes) == cursor_count
            for axis in figure.axes:
                assert axis.xaxis_inverted() == invert_x
                assert axis.yaxis_inverted() == invert_y
                assert axis.get_aspect() == (1.0 if equal_aspect else "auto")
                assert np.asarray(axis.images[0].get_array()).size > 0
    finally:
        plt.close(namespace["fig"])
        composer.close()
        win.close()


@pytest.mark.parametrize("profile_index", [0, 1])
@pytest.mark.parametrize(
    ("invert_x", "invert_y"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_figure_composer_profile_preserves_coordinate_direction(
    qtbot, profile_index, invert_x, invert_y
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    from erlab.interactive._figurecomposer import FigureComposerTool, FigureSourceState
    from erlab.interactive._figurecomposer._rendering import _render_into_figure

    win = itool(_TEST_DATA["2D"].copy(), execute=False)
    qtbot.addWidget(win)
    profile = win.slicer_area.profiles[profile_index]
    profile.getViewBox().invertX(invert_x)
    profile.getViewBox().invertY(invert_y)
    expected_x, expected_y = (
        (invert_y, invert_x) if profile.axis_dims[0] is None else (invert_x, invert_y)
    )
    operation = build_figure_composer_operation(profile, source_name="data")
    assert operation.invert_x is expected_x
    assert operation.invert_y is expected_y
    source = win.slicer_area._tool_source_parent_data()
    composer = FigureComposerTool.from_sources(
        {"data": source},
        sources=(FigureSourceState(name="data", label="data"),),
        operations=(operation,),
        primary_source="data",
    )
    qtbot.addWidget(composer)
    rendered = Figure()
    _render_into_figure(composer, rendered, sync_visible=False)
    assert composer._operation_render_errors == {}
    namespace = {"data": source}
    exec(composer.generated_code(), namespace)  # noqa: S102
    try:
        for figure in (rendered, namespace["fig"]):
            axis = figure.axes[0]
            assert axis.xaxis_inverted() == expected_x
            assert axis.yaxis_inverted() == expected_y
            assert axis.lines[0].get_xdata().size > 0
    finally:
        plt.close(namespace["fig"])
        composer.close()
        win.close()


def test_figure_composer_operation_updates_keep_independent_state() -> None:
    updates = _operation_updates(
        {
            "xlim": (1.0, 3.0),
            "ylim": (0.5, 2.5),
            "cmap": "magma",
            "gamma": 0.3,
            "norm": "|custom.Norm(dynamic_value)|",
            "unsupported": "|not_literal|",
        }
    )

    assert updates["xlim"] == (1.0, 3.0)
    assert updates["ylim"] == (0.5, 2.5)
    assert updates["cmap"] == "magma"
    assert updates["norm_name"] == "PowerNorm"
    assert updates["norm_gamma"] == pytest.approx(0.3)
    assert updates["extra_kwargs"] == {}


def test_figure_composer_seed_helpers_promote_editable_selection_kwargs(
    qtbot,
) -> None:
    data = _TEST_DATA["3D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]

    converted = _plain_value(
        {
            "flag": np.bool_(True),
            "plain_int": 3,
            "count": np.int64(2),
            "scale": np.float64(0.25),
            "items": (np.int64(1), np.float64(2.5)),
        }
    )
    assert converted == {
        "flag": True,
        "plain_int": 3,
        "count": 2,
        "scale": 0.25,
        "items": (1, 2.5),
    }

    assert _operation_updates({}) is None
    assert _norm_updates("not a call") is None
    assert _norm_updates("CenteredPowerNorm(1)") is None
    assert _norm_updates("other.Norm(1)") is None
    assert _norm_updates("eplt.PowerNorm(1)") is None
    assert _norm_updates("eplt.CenteredPowerNorm(**{})") is None
    assert _norm_updates("eplt.CenteredPowerNorm(foo=bar)") is None
    norm_updates = _norm_updates("eplt.CenteredPowerNorm(0.5, halfrange=1.0)")
    assert norm_updates is not None
    assert norm_updates["norm_name"] == "CenteredPowerNorm"
    assert norm_updates["norm_gamma"] == pytest.approx(0.5)
    assert norm_updates["halfrange"] == pytest.approx(1.0)

    builder = _PlotOperationBuilder(main_image)
    operation = builder.plot_slices_operation(
        source_name="data",
        variable_dim=None,
        dim_order_plot=["alpha", "eV"],
        qsel_kwargs={
            "beta": [1.0, 2.0],
            "beta_width": [0.25, 0.25],
            "temperature": "base",
        },
    )
    assert operation.slice_dim == "beta"
    assert operation.slice_values == (1.0, 2.0)
    assert operation.slice_width == pytest.approx(0.25)
    assert operation.slice_kwargs == {"temperature": "base"}

    varying_width_operation = builder.plot_slices_operation(
        source_name="data",
        variable_dim="beta",
        dim_order_plot=["alpha", "eV"],
        qsel_kwargs={"beta": [1.0, 2.0], "beta_width": [0.25, 0.5]},
    )
    assert varying_width_operation.slice_dim == "beta"
    assert varying_width_operation.slice_width is None
    assert varying_width_operation.slice_kwargs == {"beta_width": [0.25, 0.5]}

    scalar_width_operation = builder.plot_slices_operation(
        source_name="data",
        variable_dim="beta",
        dim_order_plot=["alpha", "eV"],
        qsel_kwargs={"beta": 1.0, "beta_width": 0.25},
    )
    assert scalar_width_operation.slice_width == pytest.approx(0.25)
    assert scalar_width_operation.slice_kwargs == {"beta": 1.0}

    unparsed_width_operation = builder.plot_slices_operation(
        source_name="data",
        variable_dim=None,
        dim_order_plot=["alpha", "eV"],
        qsel_kwargs={"beta": [1.0, 2.0], "beta_width": ["wide"]},
    )
    assert unparsed_width_operation.slice_dim == "beta"
    assert unparsed_width_operation.slice_width is None
    assert unparsed_width_operation.slice_kwargs == {"beta_width": ["wide"]}

    win.slicer_area.add_cursor()
    win.slicer_area.set_value(axis=2, value=1.0, cursor=0)
    win.slicer_area.set_value(axis=2, value=2.0, cursor=1)
    map_selections = builder.map_selections(
        source_name="data",
        non_display_axes=(2,),
        variable_dim="beta",
    )
    assert len(map_selections) == 2
    assert [selection.qsel["beta"] for selection in map_selections] == [1.0, 2.0]

    win.close()


def test_slicer_area_colormap_lut_matches_dense_powernorm(qtbot) -> None:
    kwargs = {
        "cmap": "magma",
        "gamma": 0.01,
        "reverse": True,
        "high_contrast": True,
        "zero_centered": True,
    }
    win = itool(_TEST_DATA["2D"].copy(), execute=False)
    qtbot.addWidget(win)

    win.slicer_area.set_colormap(**kwargs)
    dense = erlab.interactive.colors.pg_colormap_powernorm(**kwargs)

    assert np.array_equal(win.slicer_area._imageitems[0].lut, dense.getStops()[1])

    win.close()


def test_selection_expr_for_cursor_multiple_average_dims_with_quotes(qtbot) -> None:
    data = xr.DataArray(
        np.arange(625).reshape((5, 5, 5, 5)),
        dims=['a"b', "eV", "c", "beta"],
        coords={
            'a"b': np.array([0.1, 0.4, 0.5, 0.55, 0.8]),
            "eV": np.arange(5),
            "c": np.array([1.0, 1.2, 1.7, 2.5, 3.0]),
            "beta": np.arange(5),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    image_plot = win.slicer_area.get_axes(7)  # display_axis=(3, 2)

    win.array_slicer.set_bin(0, axis=0, value=3, update=False)
    win.array_slicer.set_bin(0, axis=2, value=3, update=True)

    expr = _PlotOperationBuilder(image_plot).selection_expr_for_cursor(
        "data", 0, (0, 2)
    )
    assert ".qsel.mean((" in expr
    result = _exec_data_fragment(data, expr)
    expected = data.isel({'a"b': slice(1, 4), "c": slice(1, 4)})
    expected = expected.qsel.mean(('a"b', "c"))
    xarray.testing.assert_identical(result, expected)

    win.close()


def test_selection_expr_for_cursor_uniform_axis_only(qtbot) -> None:
    data = _TEST_DATA["3D_nonuniform"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    image_plot = win.slicer_area.get_axes(5)  # display_axis=(2, 1), non-display alpha

    expr = _PlotOperationBuilder(image_plot).selection_expr_for_cursor("data", 0, (1,))
    assert ".isel(" not in expr
    assert ".qsel(" in expr

    win.close()


def test_selection_expr_for_cursor_preserves_nonstring_qsel_dim(qtbot) -> None:
    data = xr.DataArray(
        np.arange(24).reshape((2, 3, 4)),
        dims=["k-space", "y", "z"],
        coords={
            "k-space": np.arange(2, dtype=float),
            "y": np.arange(3),
            "z": np.arange(4),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    expr = _PlotOperationBuilder(win.slicer_area.main_image).selection_expr_for_cursor(
        "data", 0, (0,)
    )
    assert expr == 'data.qsel({"k-space": 0.0})'

    win.close()


def test_plot_with_matplotlib_executes_in_manager(qtbot, monkeypatch) -> None:
    data = _TEST_DATA["3D"].copy()
    win = itool(data, execute=False)
    win.slicer_area._in_manager = True
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]
    created: list[dict[str, object]] = []
    x_range = (1.0, 3.0)
    y_range = (0.5, 2.5)
    win.slicer_area.set_colormap(cmap="magma", gamma=1.5, reverse=True)
    win.slicer_area.levels = (10.0, 20.0)
    win.slicer_area.lock_levels(True)
    main_image.getViewBox().setRange(xRange=x_range, yRange=y_range, padding=0.0)
    win.slicer_area.manual_limits.clear()

    class _Manager:
        def _node_uid_from_window(self, _window):
            return None

        def target_from_slicer_area(self, slicer_area):
            assert slicer_area is win.slicer_area
            return 0

        def _node_for_target(self, target):
            assert target == 0
            return types.SimpleNamespace(uid="n0")

        def _script_input_name_for_node(self, node):
            assert node.uid == "n0"
            return "data_0"

        def create_figure_from_slicer_area(self, slicer_area, **kwargs):
            assert slicer_area is win.slicer_area
            created.append(kwargs)
            return "figure"

    monkeypatch.setattr(
        erlab.interactive.imagetool.manager, "_manager_instance", _Manager()
    )

    main_image.plot_with_matplotlib()
    assert created
    operation = created[0]["operation"]
    from erlab.interactive._figurecomposer import (
        FigureComposerTool,
        FigureOperationKind,
        FigureSourceState,
    )

    assert operation.kind == FigureOperationKind.PLOT_ARRAY
    assert operation.sources == ("data_0",)
    assert isinstance(operation.transpose, bool)
    assert isinstance(operation.crop, bool)
    assert operation.xlim == x_range
    assert operation.ylim == y_range
    assert operation.cmap == "magma_r"
    assert operation.norm_name == "PowerNorm"
    assert operation.norm_gamma == pytest.approx(1.5)
    assert operation.vmin == pytest.approx(0.0)
    assert operation.vmax == pytest.approx(124.0)
    assert operation.same_limits is False
    assert "custom_code" not in created[0]

    composer = FigureComposerTool.from_sources(
        {"data_0": data},
        sources=(FigureSourceState(name="data_0", label="data"),),
        operations=(operation,),
        primary_source="data_0",
    )
    qtbot.addWidget(composer)

    win.close()


def test_plot_with_matplotlib_accepts_spaced_selection_dim(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(125).reshape((5, 5, 5)),
        dims=("alpha", "eV", "Track Shift"),
        coords={
            "alpha": np.arange(5),
            "eV": np.arange(5),
            "Track Shift": np.arange(5),
        },
    )
    win = itool(data, execute=False)
    win.slicer_area._in_manager = True
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]
    created: list[dict[str, object]] = []
    warnings_shown: list[tuple[QtWidgets.QWidget | None, str, str]] = []

    class _Manager:
        def _node_uid_from_window(self, _window):
            return None

        def target_from_slicer_area(self, slicer_area):
            assert slicer_area is win.slicer_area
            return 0

        def _node_for_target(self, target):
            assert target == 0
            return types.SimpleNamespace(uid="n0")

        def _script_input_name_for_node(self, node):
            assert node.uid == "n0"
            return "data_0"

        def create_figure_from_slicer_area(self, slicer_area, **kwargs):
            assert slicer_area is win.slicer_area
            created.append(kwargs)
            return "figure"

    def record_warning(
        parent: QtWidgets.QWidget | None,
        title: str,
        text: str,
    ) -> QtWidgets.QMessageBox.StandardButton:
        warnings_shown.append((parent, title, text))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(
        erlab.interactive.imagetool.manager, "_manager_instance", _Manager()
    )
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", record_warning)

    main_image.plot_with_matplotlib()

    assert len(created) == 1
    assert warnings_shown == []
    operation = created[0]["operation"]
    assert isinstance(operation, FigureOperationState)
    assert operation.kind == FigureOperationKind.PLOT_ARRAY
    assert operation.map_selections == (
        FigureDataSelectionState(source="data_0", qsel={"Track Shift": 2.0}),
    )

    win.close()


def test_figure_composer_operation_reports_uneditable_plot_slices_details(
    monkeypatch,
) -> None:
    class _PlotWithSelectionPlan:
        is_image = True
        display_axis = (0, 1)
        slicer_area = types.SimpleNamespace(
            data=types.SimpleNamespace(ndim=3, dims=("alpha", "beta", "eV")),
            displayed_data=types.SimpleNamespace(dims=("alpha", "beta", "eV")),
            n_cursors=1,
        )
        array_slicer = types.SimpleNamespace(
            _nonuniform_axes=set(), physical_dims=("alpha", "beta", "eV")
        )

    for plan, detail in (
        (
            ({("bad", "key"): 0.0}, None, None),
            "Unsupported qsel selection keys: ('bad', 'key')",
        ),
        (
            ({"beta": 0.0}, ["data.qsel(beta=0.0)"], None),
            "Selection requires per-cursor expressions",
        ),
        (
            (None, None, None),
            "Selection did not produce qsel coordinates",
        ),
    ):
        monkeypatch.setattr(
            _PlotOperationBuilder,
            "multicursor_selection_plan",
            lambda _self, _plan=plan, **_kwargs: _plan,
        )
        with pytest.raises(FigureComposerPlotSlicesSelectionError) as exc_info:
            build_figure_composer_operation(
                _PlotWithSelectionPlan(), source_name="data"
            )
        assert detail in str(exc_info.value)


def test_plot_with_matplotlib_preserves_state_with_editable_selection_dim(
    qtbot, monkeypatch
) -> None:
    data = xr.DataArray(
        np.arange(125).reshape((5, 5, 5)),
        dims=("alpha", "eV", "Track_Shift"),
        coords={
            "alpha": np.arange(5),
            "eV": np.arange(5),
            "Track_Shift": np.arange(5),
        },
    )
    win = itool(data, execute=False)
    win.slicer_area._in_manager = True
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]
    created: list[dict[str, object]] = []
    win.slicer_area.set_colormap(cmap="magma", gamma=0.3)
    win.slicer_area.set_manual_limits({"alpha": [1.0, 3.0], "eV": [0.5, 2.5]})

    class _Manager:
        def _node_uid_from_window(self, _window):
            return None

        def target_from_slicer_area(self, slicer_area):
            assert slicer_area is win.slicer_area
            return 0

        def _node_for_target(self, target):
            assert target == 0
            return types.SimpleNamespace(uid="n0")

        def _script_input_name_for_node(self, node):
            assert node.uid == "n0"
            return "data_0"

        def create_figure_from_slicer_area(self, slicer_area, **kwargs):
            assert slicer_area is win.slicer_area
            created.append(kwargs)
            return "figure"

    monkeypatch.setattr(
        erlab.interactive.imagetool.manager, "_manager_instance", _Manager()
    )

    main_image.plot_with_matplotlib()
    operation = created[0]["operation"]

    assert operation.xlim == (1.0, 3.0)
    assert operation.ylim == (0.5, 2.5)
    assert operation.cmap == "magma"
    assert operation.norm_gamma == pytest.approx(0.3)
    assert operation.kind == FigureOperationKind.PLOT_ARRAY
    assert operation.map_selections == (
        FigureDataSelectionState(source="data_0", qsel={"Track_Shift": 2.0}),
    )

    from erlab.interactive._figurecomposer import FigureComposerTool, FigureSourceState

    composer = FigureComposerTool.from_sources(
        {"data_0": data},
        sources=(FigureSourceState(name="data_0", label="data"),),
        operations=(operation,),
        primary_source="data_0",
    )
    qtbot.addWidget(composer)

    import matplotlib.pyplot as plt

    namespace: dict[str, typing.Any] = {"data_0": data}
    exec(composer.generated_code(), namespace)  # noqa: S102
    assert namespace["fig"].axes
    plt.close(namespace["fig"])

    composer.close()
    win.close()


def test_figure_composer_operation_applies_view_order_to_source(qtbot) -> None:
    data = _TEST_DATA["2D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    main_image = win.slicer_area.images[0]

    win.slicer_area.transpose_main_image()
    win.slicer_area.set_manual_limits({"alpha": [1.0, 3.0], "eV": [0.0, 2.0]})

    operation = build_figure_composer_operation(main_image, source_name="data")

    assert win.slicer_area._tool_source_parent_data().dims == data.dims
    assert operation.transpose is False
    assert operation.xlim == (0.0, 2.0)
    assert operation.ylim == (1.0, 3.0)

    win.close()


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize(
    "profile_index", [None, 0, 1], ids=["image", "profile-x", "profile-y"]
)
def test_figure_composer_crop_uses_physical_nonuniform_bounds(
    qtbot, descending, profile_index
) -> None:
    x = np.array([0.0, 0.2, 1.0, 3.0])
    y = np.array([5.0, 7.0, 11.0, 12.0])
    if descending:
        x, y = x[::-1], y[::-1]
    data = xr.DataArray(
        np.arange(16.0).reshape(4, 4),
        dims=("x", "y"),
        coords={"x": x, "y": y},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.set_manual_limits({"x_idx": [0.5, 2.5], "y_idx": [0.5, 2.5]})
    source = (
        win.slicer_area.main_image
        if profile_index is None
        else win.slicer_area.profiles[profile_index]
    )
    operation = build_figure_composer_operation(source, source_name="data")
    coordinate = (x, y)[source.display_axis[0]]
    expected_xlim = tuple(np.interp([0.5, 2.5], np.arange(4.0), coordinate))
    assert operation.xlim == pytest.approx(expected_xlim)
    if profile_index is None:
        assert operation.ylim == pytest.approx(
            tuple(np.interp([0.5, 2.5], np.arange(4.0), y))
        )

    from matplotlib import pyplot as plt

    from erlab.interactive._figurecomposer import FigureComposerTool, FigureSourceState

    composer = FigureComposerTool.from_sources(
        {"data": data},
        sources=(FigureSourceState(name="data", label="data"),),
        operations=(operation,),
        primary_source="data",
    )
    qtbot.addWidget(composer)
    code = composer.generated_code()
    assert "x_idx" not in code
    namespace = {"data": data}
    exec(code, namespace)  # noqa: S102
    assert namespace["fig"].axes[0].get_xlim() == pytest.approx(expected_xlim)
    plt.close(namespace["fig"])
    composer.close()
    win.close()


def test_cursor_colors_follow_coordinate(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    slicer = win.slicer_area
    slicer.array_slicer._cursor_color_params = (
        ("x",),
        "x",
        "coolwarm",
        False,
        0.0,
        1.0,
    )
    slicer._refresh_cursor_colors(tuple(range(slicer.n_cursors)), None)

    cmap = erlab.interactive.colors.pg_colormap_from_name("coolwarm")
    coords = data.coords["x"].values
    mn, mx = np.min(coords), np.max(coords)
    scale = (1.0 - 0.0) / (mx - mn)
    idx = slicer.array_slicer.get_index(0, 0)
    expected = cmap.map((coords[idx] - mn) * scale, mode=cmap.QCOLOR).name()
    assert slicer.cursor_colors[0].name() == expected

    slicer.set_value(axis=0, value=4.0, cursor=0)
    idx = slicer.array_slicer.get_index(0, 0)
    expected = cmap.map((coords[idx] - mn) * scale, mode=cmap.QCOLOR).name()
    assert slicer.cursor_colors[0].name() == expected

    slicer.set_value(axis=1, value=4.0, cursor=0)
    assert slicer.cursor_colors[0].name() == expected

    for ax in slicer.axes:
        display_ax = ax.display_axis[0]
        assert (
            ax.cursor_lines[0][display_ax].pen.color().name()
            == slicer.cursor_colors[0].name()
        )

    win.close()


@pytest.mark.parametrize("nonuniform", [False, True])
def test_axis_controls_distinguish_nonuniform_display_and_physical_values(
    qtbot, nonuniform
) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(5, 3),
        dims=("energy", "scan_idx"),
        coords={
            "energy": (
                [0.0, 0.2, 0.8, 1.4, 2.0] if nonuniform else np.linspace(0.0, 2.0, 5)
            ),
            "scan_idx": np.arange(3.0),
            "temperature": ("energy", np.arange(5.0) + 20.0),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    area = win.slicer_area
    display_dims = ["energy_idx" if nonuniform else "energy", "scan_idx"]
    win.mnb._populate_invert_axis_menu()
    actions = win.mnb.menu_dict["invertAxisMenu"].actions()
    assert [action.text() for action in actions] == display_dims
    qtbot.waitUntil(
        lambda: (
            [label.text() for label in win.cursor_controls.label_dim] == display_dims
        )
    )
    assert [label.text() for label in win.binning_controls.labels] == display_dims
    area.main_image.refresh_labels()
    assert area.main_image.getAxis("bottom").labelText == display_dims[0]
    assert area.main_image.getAxis("left").labelText == display_dims[1]
    actions[0].trigger()
    assert area.axis_inversions == {display_dims[0]: True}

    associated = _AssociatedCoordsDialog(area)
    qtbot.addWidget(associated)
    assert "energy_idx" not in " ".join(
        label.text() for label in associated.findChildren(QtWidgets.QLabel)
    )
    dialog = _CursorColorCoordDialog(area)
    qtbot.addWidget(dialog)
    names = [dialog.coord_combo.itemText(i) for i in range(dialog.coord_combo.count())]
    assert names == ["energy", "scan_idx", "temperature"]
    dialog.main_group.setChecked(True)
    dialog.choose_coord("energy")
    dialog.cmap_combo.setCurrentText("viridis")
    dialog.start_spin.setValue(0.0)
    dialog.stop_spin.setValue(1.0)
    assert dialog.get_checked_coord_name() == (("energy",), "energy")
    dialog.accept()
    area.set_index(axis=0, value=1)
    _, values, value = area.array_slicer.cursor_color_coord(0, ("energy",), "energy")
    np.testing.assert_array_equal(values, data.energy.values)
    assert value == pytest.approx(float(data.energy[1]))
    assert win.cursor_controls.spin_val[0].value() == pytest.approx(value)
    cmap = erlab.interactive.colors.pg_colormap_from_name("viridis")
    expected = cmap.map(value / 2.0, mode=cmap.QCOLOR).name()
    assert area.cursor_colors[0].name() == expected


def test_cursor_colors_from_associated_coord(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={
            "x": np.arange(5),
            "y": np.arange(5),
            "temp": ("x", np.linspace(-1, 1, 5)),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    slicer = win.slicer_area
    slicer.array_slicer._cursor_color_params = (
        ("x",),
        "temp",
        "viridis",
        True,
        0.2,
        0.8,
    )
    slicer._refresh_cursor_colors(tuple(range(slicer.n_cursors)), None)

    cmap = erlab.interactive.colors.pg_colormap_from_name("viridis")
    coords = data.coords["temp"].values
    mn, mx = np.min(coords), np.max(coords)
    scale = (0.8 - 0.2) / (mx - mn)

    idx = slicer.array_slicer.get_index(0, 0)
    raw = (coords[idx] - mn) * scale + 0.2
    expected = cmap.map(1 - raw, mode=cmap.QCOLOR).name()
    assert slicer.cursor_colors[0].name() == expected

    slicer.set_value(axis=0, value=1.0, cursor=0)
    idx = slicer.array_slicer.get_index(0, 0)
    raw = (coords[idx] - mn) * scale + 0.2
    expected = cmap.map(1 - raw, mode=cmap.QCOLOR).name()
    assert slicer.cursor_colors[0].name() == expected

    win.close()


def test_associated_coord_profile_nd_cursor_and_bins(qtbot) -> None:
    x = np.arange(3, dtype=float)
    y = np.arange(4, dtype=float)
    z = np.arange(5, dtype=float)
    plane = x[:, None] * 10.0 + y[None, :] ** 2
    full = x[:, None, None] * 100.0 + y[None, :, None] * 10.0 + z[None, None, :]
    data = xr.DataArray(
        np.zeros((3, 4, 5), dtype=float),
        dims=["x", "y", "z"],
        coords={
            "x": x,
            "y": y,
            "z": z,
            "temp": ("x", x + 300.0),
            "plane": (("x", "y"), plane),
            "full": (("x", "y", "z"), full),
            "label": ("x", ["a", "b", "c"]),
            "complex": ("x", np.arange(3, dtype=complex)),
            "scalar": 1.0,
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    slicer = win.slicer_area.array_slicer

    assert slicer.associated_coord_dims == {
        "temp": ("x",),
        "plane": ("x", "y"),
        "full": ("x", "y", "z"),
    }

    dialog = _AssociatedCoordsDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    assert set(dialog._checks) == {"temp", "plane", "full"}

    x_profile, full_profile = slicer.associated_coord_profile("full", 0, (0,))
    np.testing.assert_allclose(x_profile, x)
    np.testing.assert_allclose(full_profile, x * 100.0 + 12.0)

    slicer.set_index(0, 1, 2, update=False)
    slicer.set_index(0, 2, 3, update=False)
    _, full_profile = slicer.associated_coord_profile("full", 0, (0,))
    np.testing.assert_allclose(full_profile, x * 100.0 + 23.0)

    slicer.set_index(0, 1, 1, update=False)
    slicer.set_bin(0, 1, 3, update=False)
    _, plane_profile = slicer.associated_coord_profile("plane", 0, (0,))
    np.testing.assert_allclose(plane_profile, x * 10.0 + np.mean([0.0, 1.0, 4.0]))

    assert slicer.associated_coord_profile("plane", 0, (2,)) is None
    assert slicer.associated_coord_profile("plane", 0, (0, 1)) is None
    assert slicer.associated_coord_profile("missing", 0, (0,)) is None
    assert slicer.cursor_color_coord(0, ("y", "x"), "plane") is None
    win.close()


def test_point_value_context_menu_selects_associated_coord(qtbot) -> None:
    temp = np.arange(25, dtype=float).reshape(5, 5) + 100.0
    data = xr.DataArray(
        np.zeros((5, 5), dtype=float),
        dims=["x", "y"],
        coords={
            "x": np.arange(5, dtype=float),
            "y": np.arange(5, dtype=float),
            "temp": (("x", "y"), temp),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    control = win.cursor_controls
    control.update_content()

    win.slicer_area.array_slicer.twin_coord_names = {"temp"}
    menu = control._build_point_value_context_menu()
    action_data = [
        action.data() for action in menu.actions() if not action.isSeparator()
    ]

    assert control._readout_source_indicator.isHidden()
    header_action = _menu_action_by_data(menu, ("display_header", None))
    assert header_action.isSeparator()
    assert action_data == [
        ("copy", None),
        ("select_all", None),
        ("data", None),
        ("coord", "temp"),
    ]
    assert _menu_action_by_data(menu, ("data", None)).isChecked()
    temp_action = _menu_action_by_data(menu, ("coord", "temp"))
    assert not temp_action.icon().isNull()

    temp_action.trigger()
    assert control._readout_source == "temp"
    assert not control._readout_source_indicator.isHidden()
    assert control.spin_dat.value() == temp[2, 2]

    win.slicer_area.set_index(0, 4)
    assert control.spin_dat.value() == temp[4, 2]

    control._set_computed_point_value(-1.0)
    assert control.spin_dat.value() == temp[4, 2]

    win.slicer_area.array_slicer.twin_coord_names = set()
    assert control._readout_source is None
    assert control._readout_source_indicator.isHidden()
    assert control.spin_dat.value() == 0.0
    win.close()


def test_itool_plot_item_viewbox_menu_is_lazy_and_idempotent(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    viewbox = ItoolViewBox(enableMenu=False)
    assert viewbox.getContextMenus(None) == []
    viewbox._populate_itool_menu()

    data = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=("x", "y"))
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    plot = win.slicer_area.main_image
    assert plot.vb.menu is None
    plot.vb.setMenuEnabled(False)
    assert plot._ensure_context_menu() is None
    plot.vb.setMenuEnabled(True)
    colorbar = win.slicer_area._colorbar.cb
    assert colorbar.vb.menu is None

    plot.setup_actions()
    plot.getMenu()
    menu = plot.vb.menu
    assert menu is not None
    first_actions = tuple(menu.actions())

    assert (
        sum(
            action.objectName() == "itool_add_polygon_roi_action"
            for action in first_actions
        )
        == 1
    )

    assert plot.vb.getMenu(None) is menu
    assert plot.vb.getContextMenus(None)
    assert tuple(menu.actions()) == first_actions

    plot.getMenu()
    assert tuple(menu.actions()) == first_actions
    assert plot.getContextMenus(None)

    plot.ensure_manager_figure_actions()
    manager_action_names = {action.objectName() for action in menu.actions()}
    assert "itool_plot_with_matplotlib_action" in manager_action_names
    assert "itool_append_to_figure_action" in manager_action_names
    plot.ensure_manager_figure_actions()
    assert (
        sum(
            action.objectName() == "itool_plot_with_matplotlib_action"
            for action in menu.actions()
        )
        == 1
    )

    aspect_slot = plot._equal_aspect_state_changed_slot
    assert aspect_slot is not None
    with monkeypatch.context() as patch:
        patch.setattr(erlab.interactive.utils, "qt_is_valid", lambda *_: False)
        aspect_slot()
    assert plot._equal_aspect_state_changed_slot is None

    plot.vb.setMenuEnabled(False)
    assert plot.vb.menu is None
    plot.vb.setMenuEnabled(True)
    rebuilt_menu = plot.vb.getMenu(None)
    assert rebuilt_menu is not None
    assert rebuilt_menu is not menu
    assert (
        sum(
            action.objectName() == "itool_add_polygon_roi_action"
            for action in rebuilt_menu.actions()
        )
        == 1
    )

    colorbar_menu = colorbar.vb.getMenu(None)
    assert colorbar_menu is not None
    assert colorbar._ensure_context_menu() is colorbar_menu
    assert (
        sum(
            action.objectName() == "itool_copy_color_limits_action"
            for action in colorbar_menu.actions()
        )
        == 1
    )
    colorbar.vb.setMenuEnabled(False)
    assert colorbar.vb.menu is None
    colorbar.vb.setMenuEnabled(True)
    rebuilt_colorbar_menu = colorbar.vb.getMenu(None)
    assert rebuilt_colorbar_menu is not None
    assert rebuilt_colorbar_menu is not colorbar_menu
    assert (
        sum(
            action.objectName() == "itool_copy_color_limits_action"
            for action in rebuilt_colorbar_menu.actions()
        )
        == 1
    )
    assert colorbar.getContextMenus(None) is None
    win.close()


def test_lazy_secondary_plots_reset_after_dimensionality_change(qtbot) -> None:
    data_2d = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=("x", "y"))
    win = ImageTool(data_2d, _in_manager=True, _defer_secondary_plots=True)
    qtbot.addWidget(win)

    area = win.slicer_area
    assert area._plot_widgets_constructed == 1
    assert [index for index, plot in enumerate(area._plots) if plot is not None] == [0]

    assert len(area.axes) == 3
    assert area._secondary_plots_materialized
    assert area._plot_widgets_constructed == 8
    assert [index for index, plot in enumerate(area._plots) if plot is not None] == [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    ]
    assert {tuple(ax.display_axis) for ax in area.axes} == {
        (0, 1),
        (0,),
        (1,),
    }
    for index in (4, 5, 6, 7):
        assert area._plots[index] is not None
        assert area._plots[index].isHidden()
    assert area._plots[3] is not None
    assert not area._plots[3].isHidden()
    assert not area._plots[3].plotItem.isVisible()

    data_3d = xr.DataArray(np.arange(8.0).reshape(2, 2, 2), dims=("x", "y", "z"))
    area.set_data(data_3d)
    assert area._secondary_plots_materialized
    assert area._plot_widgets_constructed == 8

    axes = area.axes
    assert len(axes) == 6
    assert area._secondary_plots_materialized
    assert area._plot_widgets_constructed == 8
    assert {tuple(ax.display_axis) for ax in axes} == {
        (0, 1),
        (0, 2),
        (2, 1),
        (0,),
        (1,),
        (2,),
    }
    win.close()


@pytest.mark.parametrize("remaining_ndim", [2, 3, 4])
@pytest.mark.parametrize("n_cursors", [1, 2])
def test_set_data_releases_previous_image_buffers(
    qtbot, remaining_ndim: int, n_cursors: int
) -> None:
    values = np.arange(3 * 4 * 5 * 6, dtype=float).reshape(3, 4, 5, 6).copy()
    previous_values = weakref.ref(values)
    source = xr.DataArray(values, dims=("x", "y", "z", "t"))
    win = ImageTool(source)
    qtbot.addWidget(win)
    win.show()
    qtbot.waitExposed(win)
    area = win.slicer_area
    if n_cursors == 2:
        area.add_cursor(color="cyan")
    assert all(image.image is not None for image in area._materialized_imageitems())

    replacement = (
        source.mean(source.dims[remaining_ndim:])
        if remaining_ndim < source.ndim
        else source + 1.0
    )
    del source, values
    area.replace_source_data(replacement)
    gc.collect()

    assert previous_values() is None
    assert area.n_cursors == n_cursors
    win.close()


def test_set_data_restores_cleared_plots_after_dimensionality_change(qtbot) -> None:
    source = xr.DataArray(
        np.arange(3 * 4 * 5 * 6, dtype=float).reshape(3, 4, 5, 6),
        dims=("x", "y", "z", "t"),
    )
    win = ImageTool(source)
    qtbot.addWidget(win)
    win.show()
    qtbot.waitExposed(win)
    area = win.slicer_area
    area.add_cursor(color="cyan")
    area.lock_levels(True)
    plots = tuple(area._plots)
    cursor_colors = [color.name() for color in area.cursor_colors]

    area.replace_source_data(source.mean(("z", "t")))
    for index in (4, 5, 7):
        plot = area._plots[index]
        assert plot is not None
        assert all(image.image is None for image in plot.plotItem.slicer_data_items)

    replacement = source + 10.0
    area.replace_source_data(replacement)
    assert tuple(area._plots) == plots
    assert area._axes_signal_connected_indices == set(range(8))
    assert area.levels_locked
    assert area._colorbar.isVisible()
    assert [color.name() for color in area.cursor_colors] == cursor_colors
    for cursor in range(area.n_cursors):
        area.set_current_cursor(cursor)
        for plot in area._materialized_images():
            image = plot.slicer_data_items[cursor]
            np.testing.assert_array_equal(image.image, image.fetch_new_data()[1])
    win.close()


def test_lazy_secondary_restore_applies_2d_splitter_sizes_after_show(qtbot) -> None:
    data = xr.DataArray(np.arange(30.0).reshape(5, 6), dims=("y", "x"))
    source = ImageTool(data, _in_manager=True)
    qtbot.addWidget(source)
    source.resize(900, 600)
    source.show()
    qtbot.waitExposed(source)

    area = source.slicer_area
    area.splitter_sizes = [
        [372, 88],
        [660, 236],
        [372, 0],
        [0, 372, 0],
        [676, 220],
        [88],
        [0, 220],
    ]
    qtbot.wait(0)
    saved_state = copy.deepcopy(area.state)
    source.close()

    restored = ImageTool(
        data,
        _in_manager=True,
        _defer_secondary_plots=True,
        state=saved_state,
    )
    qtbot.addWidget(restored)
    restored.resize(900, 600)
    restored_area = restored.slicer_area

    assert restored_area._pending_splitter_sizes == saved_state["splitter_sizes"]
    assert restored_area._plot_widgets_constructed == 1

    restored.show()
    qtbot.waitExposed(restored)
    qtbot.wait_until(
        lambda: (
            restored_area._pending_splitter_sizes is None
            and restored_area.splitter_sizes == saved_state["splitter_sizes"]
        ),
        timeout=5000,
    )

    assert restored_area._plot_widgets_constructed == 8
    assert len(restored_area.axes) == 3
    assert restored_area.splitter_sizes == saved_state["splitter_sizes"]
    vertical_profile = restored_area.get_axes(2)
    assert vertical_profile.isVisible()
    assert restored_area._plots[2].width() > 0
    profile_x, profile_y = vertical_profile.slicer_data_items[0].getData()
    assert len(profile_x) > 0
    assert len(profile_y) > 0
    restored.close()


def test_lazy_secondary_restore_repairs_malformed_2d_profile_splitter(qtbot) -> None:
    data = xr.DataArray(np.arange(30.0).reshape(5, 6), dims=("y", "x"))
    source = ImageTool(data, _in_manager=True)
    qtbot.addWidget(source)
    source.resize(900, 600)
    source.show()
    qtbot.waitExposed(source)

    saved_state = copy.deepcopy(source.slicer_area.state)
    source.close()
    saved_state["splitter_sizes"][6] = [0]

    restored = ImageTool(
        data,
        _in_manager=True,
        _defer_secondary_plots=True,
        state=saved_state,
    )
    qtbot.addWidget(restored)
    restored.resize(900, 600)
    restored.show()
    qtbot.waitExposed(restored)

    restored_area = restored.slicer_area
    qtbot.wait_until(
        lambda: (
            restored_area._pending_splitter_sizes is None
            and restored_area._splitters[6].sizes()[-1] > 0
        ),
        timeout=5000,
    )
    vertical_profile = restored_area.get_axes(2)
    assert vertical_profile.isVisible()
    assert restored_area._plots[2].width() > 0
    profile_x, profile_y = vertical_profile.slicer_data_items[0].getData()
    assert len(profile_x) > 0
    assert len(profile_y) > 0
    restored.close()


def test_deferred_materialized_resize_waits_for_pending_splitter_restore(
    qtbot,
) -> None:
    data = xr.DataArray(np.arange(30.0).reshape(5, 6), dims=("y", "x"))
    source = ImageTool(data, _in_manager=True)
    qtbot.addWidget(source)
    saved_state = copy.deepcopy(source.slicer_area.state)
    source.close()
    saved_state["splitter_sizes"].pop()

    restored = ImageTool(
        data,
        _in_manager=True,
        _defer_secondary_plots=True,
        state=saved_state,
    )
    qtbot.addWidget(restored)
    restored_area = restored.slicer_area

    # Materialize while hidden, leaving the malformed saved layout pending until show.
    restored_area.get_axes(2)
    assert restored_area._pending_splitter_sizes == saved_state["splitter_sizes"]

    restored.resize(900, 600)
    restored.show()
    qtbot.waitExposed(restored)
    qtbot.wait_until(
        lambda: restored_area._pending_splitter_sizes is None,
        timeout=5000,
    )

    assert len(restored_area.splitter_sizes) == len(restored_area._splitters)
    restored.close()


def test_initial_four_dimensional_layout_sets_splitter_sizes(qtbot) -> None:
    data = xr.DataArray(
        np.arange(2 * 3 * 4 * 5, dtype=float).reshape((2, 3, 4, 5)),
        dims=("scan", "pol", "y", "x"),
    )

    win = ImageTool(data)
    qtbot.addWidget(win)

    assert all(
        all(size > 0 for size in sizes) for sizes in win.slicer_area.splitter_sizes
    )
    win.close()


def test_initial_three_dimensional_layout_hides_four_dimensional_axes(qtbot) -> None:
    data = xr.DataArray(
        np.arange(2 * 3 * 4, dtype=float).reshape((2, 3, 4)),
        dims=("scan", "y", "x"),
    )

    win = ImageTool(data)
    qtbot.addWidget(win)
    area = win.slicer_area

    assert area._axes_indices() == (0, 4, 5, 1, 2, 3)
    for index in (6, 7):
        plot = area._plots[index]
        assert plot is not None
        assert plot.isHidden()
        assert not plot.plotItem.isVisible()
    win.close()


def test_lazy_secondary_pending_plot_state_cleared_on_dimensionality_change(
    qtbot,
) -> None:
    data_4d = xr.DataArray(
        np.arange(16.0).reshape(2, 2, 2, 2), dims=("x", "y", "z", "t")
    )
    source = ImageTool(data_4d, _in_manager=True)
    qtbot.addWidget(source)
    source.slicer_area.get_axes(4).add_roi()
    state = copy.deepcopy(source.slicer_area.state)
    source.close()

    restored = ImageTool(
        data_4d,
        _in_manager=True,
        _defer_secondary_plots=True,
        state=state,
    )
    qtbot.addWidget(restored)
    area = restored.slicer_area
    assert area._pending_plotitem_states is not None

    data_2d = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=("x", "y"))
    area.set_data(data_2d)

    assert area._pending_plotitem_states is None
    assert area._pending_splitter_sizes is None
    axes = area.axes
    assert len(axes) == 3
    assert all(not ax._roi_list for ax in axes)
    restored.close()


def test_lazy_secondary_plot_fixed_index_access_allows_hidden_invalid_plot(
    qtbot,
) -> None:
    data = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=("x", "y"))
    win = ImageTool(data, _in_manager=True, _defer_secondary_plots=True)
    qtbot.addWidget(win)

    area = win.slicer_area
    plot = area.get_axes(7)
    assert tuple(plot.display_axis) == (3, 2)
    assert not plot.isVisible()
    assert area._plot_widgets_constructed == 8
    assert area._secondary_plots_materialized
    assert [index for index, item in enumerate(area._plots) if item is not None] == [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    ]
    assert 7 not in area._axes_signal_connected_indices

    data_4d = xr.DataArray(
        np.arange(16.0).reshape(2, 2, 2, 2), dims=("x", "y", "z", "t")
    )
    area.set_data(data_4d)
    assert area._secondary_plots_materialized
    assert len(area.axes) == 8
    assert 7 in area._axes_signal_connected_indices
    win.close()


def test_lazy_secondary_plot_helper_edge_paths(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=("x", "y"))
    win = ImageTool(data, _in_manager=True, _defer_secondary_plots=True)
    qtbot.addWidget(win)

    area = win.slicer_area
    assert area._pending_plotitem_state(99) is None
    area._pending_plotitem_states = []
    assert area._pending_plotitem_state(0) is None

    with pytest.raises(IndexError, match="Invalid ImageTool axes index"):
        area._add_axes_widget_to_splitter(99, QtWidgets.QWidget())
    with pytest.raises(IndexError, match="Invalid ImageTool axes index"):
        area.get_axes_widget(99)

    assert area._materialized_slices() == ()
    assert area._materialized_profiles() == ()
    assert area.slices == ()
    assert area.get_axes_widget(0) is area._plots[0]

    original_data = area.array_slicer._obj
    area.array_slicer._obj = xr.DataArray(np.arange(2.0), dims=("x",))
    try:
        with pytest.raises(ValueError, match="Data must have 2 to 4 dimensions"):
            area._slice_axes_indices()
        with pytest.raises(ValueError, match="Data must have 2 to 4 dimensions"):
            area._profile_axes_indices()
    finally:
        area.array_slicer._obj = original_data

    bad_state = copy.deepcopy(area.state)
    bad_state["plotitem_states"] = []
    with pytest.raises(ValueError, match="plot state does not match"):
        area.state = bad_state
    win.close()

    failing = ImageTool(data, _in_manager=True, _defer_secondary_plots=True)
    qtbot.addWidget(failing)

    def _raise_build_error(index: int) -> typing.NoReturn:
        raise RuntimeError(f"cannot build {index}")

    monkeypatch.setattr(
        failing.slicer_area,
        "_build_axes_widget",
        _raise_build_error,
    )
    with pytest.raises(RuntimeError, match="cannot build"):
        failing.slicer_area._ensure_secondary_plots()
    assert not failing.slicer_area._secondary_plots_materialized
    failing.close()


def test_profile_menu_opens_associated_coord_targets(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = np.arange(3, dtype=float)
    y = np.arange(4, dtype=float)
    plane = x[:, None] * 10.0 + y[None, :]
    data = xr.DataArray(
        np.zeros((3, 4, 2), dtype=float),
        dims=["x", "y", "z"],
        coords={
            "x": x,
            "y": y,
            "z": np.arange(2, dtype=float),
            "plane": (("x", "y"), plane),
            "temp": ("x", x + 100.0),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    profile = win.slicer_area.profiles[0]
    win.slicer_area.array_slicer.twin_coord_names = {"plane", "temp"}

    def check_window(expected):
        child = win.slicer_area._associated_tools_list[-1]
        xr.testing.assert_identical(child.slicer_area.displayed_data, expected)
        assert child.provenance_spec is not None
        code = child.provenance_spec.display_code()
        namespace = _exec_generated_code(code, {"data": data})
        xr.testing.assert_identical(namespace["derived"], expected)
        child.close()

    profile._refresh_associated_coord_menu()
    assert profile._associated_coord_menu is not None
    assert profile._associated_coord_menu.menuAction().isVisible()
    plot_menu = profile.vb.getMenu(None)
    assert plot_menu is not None
    plot_actions = plot_menu.actions()
    menu_index = plot_actions.index(profile._associated_coord_menu.menuAction())
    assert plot_actions[menu_index - 1].isSeparator()
    assert plot_actions[menu_index - 1].isVisible()
    assert plot_actions[menu_index + 1].isSeparator()
    assert plot_actions[menu_index + 1].isVisible()

    temp_action = _menu_action_by_data(
        profile._associated_coord_menu, ("associated_coord_open", "temp")
    )
    assert temp_action.menu() is None
    temp_action.trigger()
    check_window(data.coords["temp"])

    coord_menu = _menu_action_by_data(
        profile._associated_coord_menu, ("associated_coord", "plane")
    ).menu()
    assert coord_menu is not None

    _menu_action_by_data(coord_menu, ("associated_coord_full", "plane")).trigger()
    check_window(data.coords["plane"])

    _menu_action_by_data(coord_menu, ("associated_coord_profile", "plane")).trigger()
    check_window(data.isel(y=1, z=0).coords["plane"])

    # The scan can change while the context menu is open.
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2])
    )
    win.slicer_area.replace_source_data(data.drop_vars("plane"))
    for displayed in (False, True):
        profile.open_associated_coord("plane", displayed_profile=displayed)
    assert len(warnings) == 2
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *args: warnings.append(args[2]),
    )
    win.slicer_area.replace_source_data(data.assign_coords(plane=("y", y)))
    profile.open_associated_coord("plane", displayed_profile=True)
    assert "plane" in warnings[-1]
    assert "numeric" in warnings[-1]
    win.close()


def test_profile_associated_coord_menu_does_not_compute_dask_coord(qtbot) -> None:
    da = pytest.importorskip("dask.array")
    from dask.callbacks import Callback

    x = np.arange(3, dtype=float)
    y = np.arange(4, dtype=float)
    plane = da.from_array(x[:, None] * 10.0 + y[None, :], chunks=(1, 4))
    data = xr.DataArray(
        np.zeros((3, 4, 2), dtype=float),
        dims=["x", "y", "z"],
        coords={
            "x": x,
            "y": y,
            "z": np.arange(2, dtype=float),
            "plane": (("x", "y"), plane),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    profile = win.slicer_area.profiles[0]
    win.slicer_area.array_slicer.twin_coord_names = {"plane"}

    computed_keys: list[object] = []
    with Callback(pretask=lambda key, _dsk, _state: computed_keys.append(key)):
        profile._refresh_associated_coord_menu()

    assert computed_keys == []
    assert profile._associated_coord_menu is not None
    assert profile._associated_coord_menu.menuAction().isVisible()
    associated_coord_action = _menu_action_by_data(
        profile._associated_coord_menu, ("associated_coord", "plane")
    )
    assert associated_coord_action.menu() is not None
    win.close()


def test_associated_coord_dialog_empty_warning(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = _AssociatedCoordsDialog(win.slicer_area)
    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    assert dialog.exec() == QtWidgets.QDialog.DialogCode.Rejected
    assert warnings == [
        (
            "No Associated Coordinates",
            "No numeric non-dimension coordinates were found in the data.",
        )
    ]
    win.close()


def test_cursor_colors_from_nd_associated_coord(qtbot) -> None:
    temp = np.arange(25, dtype=float).reshape(5, 5)
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={
            "x": np.arange(5),
            "y": np.arange(5),
            "temp": (("x", "y"), temp),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    slicer = win.slicer_area

    dialog = _CursorColorCoordDialog(slicer)
    qtbot.addWidget(dialog)
    assert "temp" in [
        dialog.coord_combo.itemText(i) for i in range(dialog.coord_combo.count())
    ]
    dialog.main_group.setChecked(True)
    dialog.coord_combo.setCurrentText("temp")
    assert dialog.get_checked_coord_name() == (("x", "y"), "temp")
    dialog.coord_combo.setCurrentText("x")
    assert dialog.get_checked_coord_name() == (("x",), "x")
    dialog.main_group.setChecked(False)
    assert dialog.get_checked_coord_name() is None
    dialog.main_group.setChecked(True)
    dialog.coord_combo.setEditable(True)
    dialog.coord_combo.setCurrentText("missing")
    assert dialog.get_checked_coord_name() is None
    dialog.coord_combo.setCurrentText("temp")

    slicer.array_slicer._cursor_color_params = (
        ("x", "y"),
        "temp",
        "viridis",
        False,
        0.2,
        0.8,
    )
    slicer._refresh_cursor_colors(tuple(range(slicer.n_cursors)), None)

    cmap = erlab.interactive.colors.pg_colormap_from_name("viridis")
    mn, mx = np.min(temp), np.max(temp)
    scale = (0.8 - 0.2) / (mx - mn)
    idx_x, idx_y = slicer.array_slicer.get_indices(0)
    raw = (temp[idx_x, idx_y] - mn) * scale + 0.2
    expected = cmap.map(raw, mode=cmap.QCOLOR).name()
    assert slicer.cursor_colors[0].name() == expected

    slicer.set_value(axis=1, value=4.0, cursor=0)
    idx_x, idx_y = slicer.array_slicer.get_indices(0)
    raw = (temp[idx_x, idx_y] - mn) * scale + 0.2
    expected = cmap.map(raw, mode=cmap.QCOLOR).name()
    assert slicer.cursor_colors[0].name() == expected

    win.close()


def test_cursor_color_invalid_state_is_cleared(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    slicer = win.slicer_area
    slicer.array_slicer._cursor_color_params = (
        ("x",),
        "missing",
        "viridis",
        False,
        0.0,
        1.0,
    )

    slicer._refresh_cursor_colors(tuple(range(slicer.n_cursors)), None)

    assert slicer.array_slicer._cursor_color_params is None
    win.close()


def test_cursor_color_dialog_accept_disabled_clears_params(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={
            "x": np.arange(5),
            "y": np.arange(5),
            "temp": ("x", np.linspace(-1, 1, 5)),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    slicer = win.slicer_area
    slicer.array_slicer._cursor_color_params = (
        ("x",),
        "temp",
        "viridis",
        False,
        0.0,
        1.0,
    )
    dialog = _CursorColorCoordDialog(slicer)
    qtbot.addWidget(dialog)
    dialog.main_group.setChecked(False)

    dialog.accept()

    assert slicer.array_slicer._cursor_color_params is None
    win.close()


def test_cursor_color_state_restores_legacy_dim(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={
            "x": np.arange(5),
            "y": np.arange(5),
            "temp": ("x", np.linspace(-1, 1, 5)),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    state = win.slicer_area.array_slicer.state
    state["cursor_color_params"] = ("x", "temp", "magma", True, 0.1, 0.9)

    win.slicer_area.array_slicer.state = state

    assert win.slicer_area.array_slicer._cursor_color_params == (
        ("x",),
        "temp",
        "magma",
        True,
        0.1,
        0.9,
    )

    state = win.slicer_area.array_slicer.state
    win.slicer_area.array_slicer.state = state
    assert win.slicer_area.array_slicer._cursor_color_params == (
        ("x",),
        "temp",
        "magma",
        True,
        0.1,
        0.9,
    )
    win.close()


def test_manual_cursor_colors_disable_coord_updates(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    slicer = win.slicer_area
    slicer.array_slicer._cursor_color_params = (
        ("x",),
        "x",
        "plasma",
        False,
        0.0,
        1.0,
    )
    slicer._refresh_cursor_colors(tuple(range(slicer.n_cursors)), None)

    slicer.set_value(axis=0, value=4.0, cursor=0)
    dynamic_color = slicer.cursor_colors[0].name()

    slicer.set_cursor_colors(["#123456"])
    assert slicer.array_slicer._cursor_color_params is None

    slicer.set_value(axis=0, value=0.0, cursor=0)
    assert slicer.cursor_colors[0].name() == "#123456"
    assert slicer.cursor_colors[0].name() != dynamic_color

    win.close()


def test_cursor_color_coord_dialog_updates_params(
    qtbot, accept_dialog, monkeypatch
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={
            "x": np.arange(5),
            "y": np.arange(5),
            "temp": ("x", np.linspace(-1, 1, 5)),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    slicer = win.slicer_area
    slicer.array_slicer._cursor_color_params = (
        ("x",),
        "temp",
        "magma",
        True,
        0.1,
        0.9,
    )

    called: dict[str, object] = {}

    def _refresh(cursor, axes):
        called["cursor"] = cursor
        called["axes"] = axes

    monkeypatch.setattr(slicer, "_refresh_cursor_colors", _refresh)

    def prepare(dialog: _CursorColorCoordDialog) -> None:
        assert dialog.coord_combo.currentText() == "temp"
        assert dialog.cmap_combo.currentText() == "magma"
        assert dialog.reverse_check.isChecked()
        assert dialog.start_spin.value() == 0.1
        assert dialog.stop_spin.value() == 0.9

        dialog.main_group.setChecked(True)
        dialog.cmap_combo.setCurrentText("viridis")
        dialog.reverse_check.setChecked(False)
        dialog.start_spin.setValue(0.0)
        dialog.stop_spin.setValue(0.5)
        dialog.coord_combo.setCurrentText("temp")

    accept_dialog(slicer._set_cursor_colors_by_coord, pre_call=prepare)

    assert slicer.array_slicer._cursor_color_params == (
        ("x",),
        "temp",
        "viridis",
        False,
        0.0,
        0.5,
    )
    assert called == {"cursor": tuple(range(slicer.n_cursors)), "axes": None}

    win.close()


def test_itool_edit_cursor_colors(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )

    win = itool(data, execute=False)
    qtbot.addWidget(win)

    win.slicer_area.add_cursor()
    win.slicer_area.add_cursor()
    assert win.slicer_area.n_cursors == 3

    def parse_dialog(dialog: erlab.interactive.colors.ColorCycleDialog):
        dialog.set_from_cmap()

    accept_dialog(win.slicer_area.edit_cursor_colors, pre_call=parse_dialog)

    assert [c.name() for c in win.slicer_area.cursor_colors] == [
        "#5978e3",
        "#dddddd",
        "#d75344",
    ]

    for plot_item in win.slicer_area.profiles:
        for cursor, plot_data_item in enumerate(plot_item.slicer_data_items):
            assert (
                plot_data_item.opts["pen"].color().name()
                == win.slicer_area.cursor_colors[cursor].name()
            )

    win.close()


@pytest.mark.parametrize("coord_dtype", [np.int32, np.int64, np.float32, np.float64])
@pytest.mark.parametrize("val_dtype", [np.int32, np.int64, np.float32, np.float64])
@pytest.mark.parametrize("use_dask", [True, False], ids=["dask", "no_dask"])
def test_itool_dtypes(
    qtbot, move_and_compare_values, val_dtype, coord_dtype, use_dask
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(val_dtype),
        dims=["x", "y"],
        coords={
            "x": np.arange(5, dtype=coord_dtype),
            "y": np.array([1, 3, 2, 7, 8], dtype=coord_dtype),  # non-uniform
        },
    )
    if use_dask:
        data = data.chunk()

        old_threshold = erlab.interactive.options["io/dask/compute_threshold"]
        # force compute for dask
        erlab.interactive.options["io/dask/compute_threshold"] = 0

    win: ImageTool | None = None
    try:
        win = itool(data, execute=False)
        qtbot.addWidget(win)

        move_and_compare_values(qtbot, win, [12.0, 7.0, 6.0, 11.0])

        if use_dask:
            win.slicer_area.compute_act.trigger()
            qtbot.wait_until(lambda: not win.slicer_area.data_chunked, timeout=2000)

    finally:
        if use_dask:
            erlab.interactive.options["io/dask/compute_threshold"] = old_threshold
        if win is not None:
            for img in win.slicer_area.images:
                # Prevent segfault before shutdown
                img.disconnect_signals()
                img.deleteLater()
            win.close()
            QtWidgets.QApplication.sendPostedEvents(None, 0)
            QtWidgets.QApplication.processEvents()


def test_parse_data() -> None:
    with pytest.raises(
        TypeError,
        match=r"Unsupported input type str. Expected DataArray, Dataset, DataTree, "
        r"numpy array, or a list of DataArray or numpy arrays.",
    ):
        erlab.interactive.imagetool.viewer_state._parse_input("string")


def test_prepare_high_dimensional_data_requires_dialog_when_unavailable() -> None:
    data = _high_dimensional_data()

    with pytest.raises(ValueError, match="Reduce it to four or fewer dimensions"):
        imagetool_viewer_state._prepare_input_data(data, allow_dialog=False)


@pytest.mark.parametrize("dialog_result", [True, False])
def test_prepare_high_dimensional_data_dialog_branches(
    qtbot,
    monkeypatch,
    dialog_result: bool,
) -> None:
    data = _high_dimensional_data()
    operation = IselOperation(kwargs={"x": 2})
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)

    class _Dialog:
        def __init__(self, dialog_parent, dialog_data) -> None:
            assert dialog_parent is parent
            assert dialog_data is data

        def exec(self) -> bool:
            return dialog_result

        @property
        def result_data(self) -> xr.DataArray:
            return operation.apply(data)

        def source_operations(self) -> list[ToolProvenanceOperation]:
            return [operation]

    monkeypatch.setattr(
        imagetool_highdim,
        "_HighDimensionalReductionDialog",
        _Dialog,
    )

    prepared = imagetool_viewer_state._prepare_input_data(data, parent)

    if not dialog_result:
        assert prepared is None
        return

    assert prepared is not None
    assert len(prepared) == 1
    assert prepared[0].source_ndim == data.ndim
    assert prepared[0].source_dtype == np.dtype(data.dtype)
    assert prepared[0].operations == (operation,)
    xarray.testing.assert_identical(prepared[0].data, data.isel(x=2))


@pytest.mark.parametrize("dialog_result", [True, False])
def test_itool_high_dimensional_data_dialog_branches(
    qtbot,
    monkeypatch,
    dialog_result: bool,
) -> None:
    data = _high_dimensional_data()
    operation = IselOperation(kwargs={"x": 2})

    class _Dialog:
        def __init__(self, _parent, dialog_data) -> None:
            assert dialog_data is data

        def exec(self) -> bool:
            return dialog_result

        @property
        def result_data(self) -> xr.DataArray:
            return operation.apply(data)

        def source_operations(self) -> list[ToolProvenanceOperation]:
            return [operation]

    monkeypatch.setattr(
        imagetool_highdim,
        "_HighDimensionalReductionDialog",
        _Dialog,
    )

    result = itool(data, execute=False)

    if not dialog_result:
        assert result is None
        return

    assert isinstance(result, ImageTool)
    qtbot.addWidget(result)
    xarray.testing.assert_identical(result.slicer_area.data, data.isel(x=2))
    assert result.slicer_area._load_preparation_operations == (operation,)
    result.close()


@pytest.mark.parametrize("dialog_result", [True, False])
def test_show_in_manager_high_dimensional_data_dialog_branches(
    qtbot,
    monkeypatch,
    dialog_result: bool,
) -> None:
    data = _high_dimensional_data()
    operation = IselOperation(kwargs={"x": 2})
    received: list[tuple[list[xr.DataArray], dict[str, typing.Any]]] = []

    class _Manager(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self._data_ingress = types.SimpleNamespace(receive_data=self._receive_data)

        def _receive_data(self, input_data, kwargs) -> None:
            received.append((input_data, kwargs))

    manager = _Manager()
    qtbot.addWidget(manager)

    class _Dialog:
        def __init__(self, dialog_parent, dialog_data) -> None:
            assert dialog_parent is manager
            assert dialog_data is data

        def exec(self) -> bool:
            return dialog_result

        @property
        def result_data(self) -> xr.DataArray:
            return operation.apply(data)

        def source_operations(self) -> list[ToolProvenanceOperation]:
            return [operation]

    monkeypatch.setattr(
        imagetool_highdim,
        "_HighDimensionalReductionDialog",
        _Dialog,
    )
    monkeypatch.setattr(
        imagetool_manager_server,
        "_direct_manager_for_target",
        lambda _target: manager,
    )

    response = erlab.interactive.imagetool.manager.show_in_manager(data)

    assert response is None
    if not dialog_result:
        assert received == []
        return

    assert len(received) == 1
    input_data, kwargs = received[0]
    xarray.testing.assert_identical(input_data[0], data.isel(x=2))
    assert kwargs["source_input_ndims"] == (data.ndim,)
    assert kwargs["source_input_dtypes"] == (np.dtype(data.dtype),)
    assert kwargs["preparation_operations"] == ((operation,),)


def test_show_in_manager_supplies_semantic_file_load_selections(
    qtbot,
    monkeypatch,
) -> None:
    data = xr.DataArray(np.ones((2, 3)), dims=("x", "y"))
    received: list[tuple[list[xr.DataArray], dict[str, typing.Any]]] = []

    class _Manager(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self._data_ingress = types.SimpleNamespace(receive_data=self._receive_data)

        def _receive_data(self, input_data, kwargs) -> None:
            received.append((input_data, kwargs))

    manager = _Manager()
    qtbot.addWidget(manager)
    monkeypatch.setattr(
        imagetool_manager_server,
        "_direct_manager_for_target",
        lambda _target: manager,
    )

    response = erlab.interactive.imagetool.manager.show_in_manager(
        data,
        load_func=(xr.load_dataarray, {}),
    )

    assert response is None
    assert len(received) == 1
    assert received[0][1]["load_selections"] == (FileDataSelection(kind="dataarray"),)


def test_itool_manager_preserves_semantic_file_load_selections(monkeypatch) -> None:
    dataarray = xr.DataArray(np.ones((2, 3)), dims=("x", "y"), name="signal")
    dataset = dataarray.to_dataset()
    received: list[tuple[list[xr.DataArray], dict[str, typing.Any]]] = []

    monkeypatch.setattr(
        erlab.interactive.imagetool.manager,
        "is_running",
        lambda *, target=None: True,
    )
    monkeypatch.setattr(
        erlab.interactive.imagetool.manager,
        "show_in_manager",
        lambda data, **kwargs: received.append((data, kwargs)),
    )

    assert (
        itool(
            dataarray,
            manager=True,
            load_func=(xr.load_dataarray, {}),
        )
        is None
    )
    assert (
        itool(
            dataset,
            manager=True,
            load_func=(xr.load_dataset, {}),
        )
        is None
    )

    assert [kwargs["load_selections"] for _, kwargs in received] == [
        (FileDataSelection(kind="dataarray"),),
        (FileDataSelection(kind="dataset_variable", value="signal"),),
    ]


def test_itool_load(qtbot, monkeypatch, move_and_compare_values, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )

    win = itool(np.zeros((2, 2)), execute=False)
    qtbot.addWidget(win)

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/data.h5"
        data.to_netcdf(filename, engine="h5netcdf")

        def _go_to_file(dialog: QtWidgets.QFileDialog):
            dialog.setDirectory(tmp_dir_name)
            dialog.selectFile(filename)
            focused = dialog.focusWidget()
            if isinstance(focused, QtWidgets.QLineEdit):
                focused.setText("data.h5")

        accept_dialog(lambda: win._open_file(native=False), pre_call=_go_to_file)
        move_and_compare_values(qtbot, win, [12.0, 7.0, 6.0, 11.0])

        def _replace_average(dialog: AggregateDialog) -> None:
            dialog.dim_checks["x"].setChecked(True)
            dialog.launch_mode_combo.setCurrentText("Replace Current")

        accept_dialog(win.mnb._aggregate, pre_call=_replace_average)

        assert win.provenance_spec is not None
        rows = win.provenance_spec.display_rows()
        assert rows[0].entry.label == "Load data from file 'data.h5'"
        assert any(op.op == "qsel_aggregate" for op in win.provenance_spec.operations)

        display_code = win.provenance_spec.display_code()
        assert display_code is not None
        assert "data =" not in display_code
        namespace = _exec_generated_code(display_code, {})
        derived = namespace["derived"]
        assert isinstance(derived, xr.DataArray)
        xarray.testing.assert_identical(
            derived.rename(None),
            data.astype(np.float64).qsel.mean("x").rename(None),
        )

        assert win.slicer_area._file_path is None
        assert win.slicer_area.reloadable
        updated = data + 100
        updated.to_netcdf(filename, engine="h5netcdf")

        def _fail_display_code(self, *, parent_data=None) -> str | None:
            raise AssertionError("provenance reload must not execute generated code")

        monkeypatch.setattr(
            type(win.provenance_spec),
            "display_code",
            _fail_display_code,
        )

        with qtbot.wait_signal(win.slicer_area.sigDataChanged):
            win.slicer_area.reload()

        assert win.slicer_area._file_path is None
        xarray.testing.assert_identical(
            win.slicer_area._data.rename(None),
            updated.astype(np.float64).qsel.mean("x").rename(None),
        )

    win.close()


def test_itool_file_open_uses_selected_dataset_variable(
    qtbot,
    monkeypatch,
    accept_dialog,
    tmp_path: pathlib.Path,
) -> None:
    first = xr.DataArray(np.zeros((2, 3)), dims=("x", "y"), name="first")
    second = xr.DataArray(
        np.ones((4, 5)),
        dims=("u", "v"),
        coords={"u": np.arange(4), "v": np.arange(5)},
        name="second",
    )
    updated_second = second + 2.0
    selection = FileDataSelection(
        kind="dataset_variable",
        value="second",
    )
    file_path = tmp_path / "multi.h5"
    file_path.touch()
    datasets = {
        "current": xr.Dataset({"first": first, "second": second}),
    }

    def _load_multi(_path: str) -> xr.Dataset:
        return datasets["current"]

    def _select_second(data, parent=None):
        assert parent is not None
        return (
            _PreparedInputData(
                data=data["second"],
                selection=selection,
                source_ndim=data["second"].ndim,
                source_dtype=np.dtype(data["second"].dtype),
            ),
        )

    monkeypatch.setattr(
        erlab.interactive.utils,
        "file_loaders",
        lambda *_args: {"Test xarray (*.h5)": (_load_multi, {})},
    )
    monkeypatch.setattr(
        imagetool_mainwindow, "_select_input_dataarrays", _select_second
    )

    win = itool(np.zeros((2, 2)), execute=False)
    qtbot.addWidget(win)

    def _go_to_file(dialog: QtWidgets.QFileDialog) -> None:
        dialog.setDirectory(str(tmp_path))
        dialog.selectFile(str(file_path))
        dialog.selectNameFilter("Test xarray (*.h5)")
        focused = dialog.focusWidget()
        if isinstance(focused, QtWidgets.QLineEdit):
            focused.setText(file_path.name)

    accept_dialog(lambda: win._open_file(native=False), pre_call=_go_to_file)

    assert isinstance(win, ImageTool)
    xr.testing.assert_identical(win.slicer_area.data, second)
    assert win.slicer_area._load_func is not None
    assert win.slicer_area._load_func[2] == selection

    datasets["current"] = xr.Dataset(
        {
            "inserted": xr.DataArray(np.full((2, 3), 5.0), dims=("x", "y")),
            "second": updated_second,
            "first": first,
        }
    )
    with qtbot.wait_signal(win.slicer_area.sigDataChanged):
        win.slicer_area.reload()
    xr.testing.assert_identical(win.slicer_area.data, updated_second)

    win.close()


def test_itool_file_open_and_reload_keep_native_slice_reads(
    qtbot, monkeypatch, accept_dialog, tmp_path, request
) -> None:
    from xarray.backends.h5netcdf_ import H5NetCDFArrayWrapper

    grid = xr.DataArray(
        np.arange(48.0).reshape(6, 8),
        dims=("x", "y"),
        coords={"x": np.arange(6.0), "y": np.arange(8.0)},
        name="grid",
    )
    path = tmp_path / "grid.h5"
    encoding = {"grid": {"chunksizes": (2, 4)}}
    grid.to_netcdf(path, engine="h5netcdf", encoding=encoding)
    menu_filter = "xarray HDF5 Files Chunked (*.h5)"
    assert erlab.interactive.utils.file_loaders(path)[menu_filter] == (
        xr.open_dataarray,
        {"engine": "h5netcdf", "chunks": "auto"},
    )
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    erlab.interactive.options[option] = 0

    win = itool(np.zeros((2, 2)), manager=False, execute=False)
    qtbot.addWidget(win)

    def choose(dialog: QtWidgets.QFileDialog) -> None:
        dialog.setDirectory(str(tmp_path))
        dialog.selectFile(str(path))
        dialog.selectNameFilter(menu_filter)
        focused = dialog.focusWidget()
        if isinstance(focused, QtWidgets.QLineEdit):
            focused.setText(path.name)

    accept_dialog(lambda: win._open_file(native=False), pre_call=choose)
    sizes = []
    read = H5NetCDFArrayWrapper._getitem

    def track(self, key):
        result = read(self, key)
        if self.variable_name == "grid":
            sizes.append(result.size)
        return result

    monkeypatch.setattr(H5NetCDFArrayWrapper, "_getitem", track)
    selected = win.slicer_area.displayed_data.isel(x=1, y=slice(1, 3))
    xr.testing.assert_identical(selected.compute(), grid.isel(x=1, y=slice(1, 3)))
    assert sizes == [2]

    updated = (grid + 100).rename("grid")
    replacement = tmp_path / "changed.nc"
    updated.to_netcdf(replacement, engine="h5netcdf", encoding=encoding)
    replacement.replace(path)
    sizes.clear()
    with pytest.raises(OSError, match="has changed"):
        selected.compute()
    assert not sizes

    with qtbot.wait_signal(win.slicer_area.sigDataChanged):
        win.slicer_area.reload()
    sizes.clear()
    xr.testing.assert_identical(
        win.slicer_area.displayed_data.isel(x=1, y=slice(1, 3)).compute(),
        updated.isel(x=1, y=slice(1, 3)),
    )
    assert sizes == [2]
    win.close()


@pytest.mark.parametrize("source", ["verified", "unverified", "reduced"])
@pytest.mark.parametrize("chunk", [False, True], ids=["auto", "chunk"])
def test_itool_file_replay_keeps_accepted_storage_until_reload(
    qtbot, tmp_path, request, monkeypatch, source, chunk
) -> None:
    from xarray.backends.h5netcdf_ import H5NetCDFArrayWrapper

    from erlab._provenance._files import _capture_loader_file

    shape, dims = (6, 8), ("x", "y")
    chunks, selection = {"y": 2}, {}
    if source == "reduced":
        # Only the selected plane is below the threshold.
        shape, dims = (8, 2, 2, 64, 64), ("z", "u", "v", "x", "y")
        chunks, selection = {"z": 1}, {"z": 0}
        reads = set()
        read = H5NetCDFArrayWrapper._getitem

        def track(self, key):
            if self.variable_name == "scan":
                indices = range(shape[0])[key[0]]
                reads.update(indices if isinstance(indices, range) else (indices,))
            return read(self, key)

        monkeypatch.setattr(H5NetCDFArrayWrapper, "_getitem", track)
    scan = xr.DataArray(
        np.arange(np.prod(shape), dtype=float).reshape(shape), dims=dims, name="scan"
    )
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    option = "io/dask/compute_threshold"
    previous = erlab.interactive.options[option]
    request.addfinalizer(lambda: erlab.interactive.options.set(option, previous))
    erlab.interactive.options[option] = 1
    options = {"engine": "h5netcdf", "chunks": chunks}
    backing = (
        _capture_loader_file(path, xr.open_dataarray, options)
        if source != "unverified"
        else None
    )
    win = ImageTool(
        xr.open_dataarray(path, **options).isel(selection),
        file_path=path,
        load_func=(xr.open_dataarray, options, FileDataSelection(kind="dataarray")),
        preparation_operations=(IselOperation(kwargs=selection),) if selection else (),
        _file_backing=backing,
    )
    qtbot.addWidget(win)

    def check(expected):
        spec = win.provenance_spec
        assert spec is not None
        code = spec.display_code()
        assert code is not None
        copied = _exec_generated_code(code, {})["derived"]
        for data in (
            win.slicer_area.displayed_data,
            replay_file_provenance(spec),
            copied,
        ):
            assert data.chunks == expected.chunks
            xr.testing.assert_identical(data, expected)
        if source == "reduced":
            assert reads == {0}
            reads.clear()

    erlab.interactive.options[option] = 0
    check(scan.isel(selection))
    if source == "reduced":
        for threshold in (1, 2):
            # Only the selected plane is needed, even when the entire scan fits.
            erlab.interactive.options[option] = threshold
            assert win.slicer_area._reload()
            check(scan.isel(selection))
        erlab.interactive.options[option] = 0
        # Editing the selection needs its lazy input, before the automatic compute.
        spec = win.provenance_spec
        assert spec is not None
        prefix = spec._prefix_before_ref(spec.display_rows()[-1].edit_ref)
        with replay_file_provenance(prefix) as raw:
            assert raw.chunks == scan.chunk(chunks).chunks
        assert not reads
    if chunk:
        # Chunk acts on the accepted in-memory image. Reload starts with file chunks.
        win.slicer_area._set_chunks({"x": 3})
        check(scan.isel(selection).chunk({"x": 3}))
        erlab.interactive.options[option] = 1
    updated = scan + 10
    replacement = tmp_path / "updated.h5"
    updated.to_netcdf(replacement, engine="h5netcdf")
    replacement.replace(path)
    with qtbot.wait_signal(win.slicer_area.sigDataChanged):
        win.slicer_area.reload()
    erlab.interactive.options[option] = 1
    expected = updated.chunk(chunks).isel(selection)
    check(expected.chunk({"x": 3}) if chunk else expected)
    win.close()


def test_itool_file_open_reduces_high_dimensional_data_with_provenance(
    qtbot,
    monkeypatch,
    accept_dialog,
    tmp_path: pathlib.Path,
) -> None:
    data = _high_dimensional_data(np.int64)
    operation = IselOperation(kwargs={"x": 2})
    expected = data.astype(np.float64).isel(x=2)
    file_path = tmp_path / "high_dimensional.h5"
    data.to_netcdf(file_path, engine="h5netcdf")

    class _ReductionDialog:
        def __init__(self, parent, dialog_data) -> None:
            assert parent is win
            xarray.testing.assert_identical(dialog_data, data)
            self._data = dialog_data

        def exec(self) -> bool:
            return True

        @property
        def result_data(self) -> xr.DataArray:
            return operation.apply(self._data)

        def source_operations(self) -> list[ToolProvenanceOperation]:
            return [operation]

    monkeypatch.setattr(
        imagetool_highdim,
        "_HighDimensionalReductionDialog",
        _ReductionDialog,
    )
    monkeypatch.setattr(
        erlab.interactive.utils,
        "file_loaders",
        lambda *_args: {
            "Test xarray (*.h5)": (xr.load_dataarray, {"engine": "h5netcdf"})
        },
    )

    win = itool(np.zeros((2, 2)), execute=False)
    qtbot.addWidget(win)

    def _go_to_file(dialog: QtWidgets.QFileDialog) -> None:
        dialog.setDirectory(str(tmp_path))
        dialog.selectFile(str(file_path))
        dialog.selectNameFilter("Test xarray (*.h5)")
        focused = dialog.focusWidget()
        if isinstance(focused, QtWidgets.QLineEdit):
            focused.setText(file_path.name)

    accept_dialog(lambda: win._open_file(native=False), pre_call=_go_to_file)

    xr.testing.assert_identical(win.slicer_area.data, expected)
    assert win.provenance_spec is not None
    assert list(win.provenance_spec.operations) == [operation]

    replayed = replay_file_provenance(win.provenance_spec)
    xarray.testing.assert_identical(replayed, expected)
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    namespace = _exec_generated_code(display_code, {})
    xarray.testing.assert_identical(namespace["derived"], expected)

    win.close()


@pytest.mark.parametrize("selection", ["all", "cancel"])
def test_itool_file_open_selection_branches(
    qtbot,
    monkeypatch,
    accept_dialog,
    tmp_path: pathlib.Path,
    selection: str,
) -> None:
    first = xr.DataArray(
        np.zeros((2, 3)),
        dims=("x", "y"),
        coords={"x": np.arange(2), "y": np.arange(3)},
        name="first",
    )
    second = xr.DataArray(
        np.ones((4, 5)),
        dims=("u", "v"),
        coords={"u": np.arange(4), "v": np.arange(5)},
        name="second",
    )
    file_path = tmp_path / "multi.h5"
    file_path.touch()

    def _load_multi(_path: str) -> xr.Dataset:
        return xr.Dataset({"first": first, "second": second})

    def _select_data(data, parent=None):
        assert parent is not None
        if selection == "cancel":
            return None
        return (
            _PreparedInputData(
                data=data["first"],
                selection=FileDataSelection(kind="dataset_variable", value="first"),
                source_ndim=data["first"].ndim,
                source_dtype=np.dtype(data["first"].dtype),
            ),
            _PreparedInputData(
                data=data["second"],
                selection=FileDataSelection(kind="dataset_variable", value="second"),
                source_ndim=data["second"].ndim,
                source_dtype=np.dtype(data["second"].dtype),
            ),
        )

    monkeypatch.setattr(
        erlab.interactive.utils,
        "file_loaders",
        lambda *_args: {"Test xarray (*.h5)": (_load_multi, {})},
    )
    monkeypatch.setattr(imagetool_mainwindow, "_select_input_dataarrays", _select_data)

    win = itool(np.full((2, 2), -1.0), execute=False)
    qtbot.addWidget(win)

    def _go_to_file(dialog: QtWidgets.QFileDialog) -> None:
        dialog.setDirectory(str(tmp_path))
        dialog.selectFile(str(file_path))
        dialog.selectNameFilter("Test xarray (*.h5)")
        focused = dialog.focusWidget()
        if isinstance(focused, QtWidgets.QLineEdit):
            focused.setText(file_path.name)

    accept_dialog(lambda: win._open_file(native=False), pre_call=_go_to_file)

    if selection == "cancel":
        np.testing.assert_array_equal(win.slicer_area.data.values, -1.0)
    else:
        xr.testing.assert_identical(win.slicer_area.data, first)
        qtbot.wait_until(
            lambda: len(win.slicer_area._associated_tools) == 1, timeout=5000
        )
        child = next(iter(win.slicer_area._associated_tools.values()))
        assert isinstance(child, ImageTool)
        xr.testing.assert_identical(child.slicer_area.data, second)
        child.close()

    win.close()


def test_itool_provenance_reload_rejects_incomplete_or_invalid_replay(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
) -> None:
    _register_local_callable_loader(xr.load_dataarray)
    win = itool(xr.DataArray(np.arange(4.0), dims=("x",)), execute=False)
    qtbot.addWidget(win)
    unavailable_reasons = _record_reload_unavailable_dialog(monkeypatch)

    with pytest.raises(RuntimeError, match="cannot be reloaded"):
        win.slicer_area._fetch_reload_data()

    def _file_source(path: pathlib.Path) -> FileLoadSource:
        return FileLoadSource(
            path=path,
            loader_label="Loader",
            loader_text="xarray.load_dataarray",
            kwargs_text="(none)",
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                kwargs={},
                selected_index=0,
            ),
            load_code=None,
        )

    missing_file = tmp_path / "missing.h5"
    win.set_provenance_spec(
        file_load(
            start_label="Load missing file",
            seed_code="derived = xr.DataArray([1.0])",
            file_load_source=_file_source(missing_file),
        )
    )
    assert not win.slicer_area.reloadable
    win.slicer_area.reload()
    assert str(missing_file) in unavailable_reasons[-1]
    with pytest.raises(FileNotFoundError):
        win.slicer_area._fetch_reload_data()

    source_file = tmp_path / "source.h5"
    xr.DataArray(np.arange(3.0), dims=("x",)).to_netcdf(
        source_file,
        engine="h5netcdf",
    )
    missing_loader = "definitely-missing-erlab-loader"
    win.set_provenance_spec(
        file_load(
            start_label="Load with missing loader",
            seed_code="derived = erlab.io.load(source_file)",
            file_load_source=_file_source(source_file).model_copy(
                update={
                    "loader_label": "Loader",
                    "loader_text": missing_loader,
                    "replay_call": FileReplayCall(
                        kind="erlab_loader",
                        target=missing_loader,
                        kwargs={},
                        selected_index=0,
                    ),
                }
            ),
        )
    )
    assert not win.slicer_area.reloadable
    unavailable_reasons.clear()
    win.slicer_area.reload()
    assert missing_loader in unavailable_reasons[-1]

    win.set_provenance_spec(
        script(
            start_label="Needs external data",
            seed_code="derived = data",
            active_name="derived",
            file_load_source=_file_source(source_file),
        )
    )
    assert not win.slicer_area.reloadable
    with pytest.raises(RuntimeError, match="provenance"):
        win.slicer_area._fetch_reload_data()

    safe_seed = (
        "import xarray\n\n"
        f"derived = xarray.load_dataarray({str(source_file)!r}, engine='h5netcdf')"
    )
    safe_load_source = _file_source(source_file).model_copy(
        update={
            "kwargs_text": 'engine="h5netcdf"',
            "load_code": safe_seed,
            "replay_call": FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                kwargs={"engine": "h5netcdf"},
                selected_index=0,
            ),
        }
    )
    safe_script_spec = script(
        start_label="Load script-backed file",
        seed_code=safe_seed,
        active_name="derived",
        file_load_source=safe_load_source,
    ).append_replay_stage(full_data(QSelAggregationOperation(dims=("x",))))
    win.set_provenance_spec(safe_script_spec)
    assert win.slicer_area.reloadable
    assert win.slicer_area._provenance_reload_unavailable_reason() is None

    updated = xr.DataArray(np.arange(3.0) + 10.0, dims=("x",))
    updated.to_netcdf(source_file, engine="h5netcdf")
    xarray.testing.assert_identical(
        win.slicer_area._fetch_reload_data()[0],
        updated.mean("x"),
    )

    missing_script_file = tmp_path / "missing-script.h5"
    win.set_provenance_spec(
        safe_script_spec.model_copy(
            update={
                "file_load_source": safe_load_source.model_copy(
                    update={"path": str(missing_script_file)}
                )
            }
        )
    )
    assert not win.slicer_area.reloadable
    unavailable_reasons.clear()
    win.slicer_area.reload()
    assert str(missing_script_file) in unavailable_reasons[-1]
    with pytest.raises(FileNotFoundError):
        win.slicer_area._fetch_reload_data()

    trusted_script_spec = safe_script_spec.append_operations(
        ScriptCodeOperation(
            label="Trusted code",
            code="derived = globals()['derived']",
        )
    )
    win.set_provenance_spec(trusted_script_spec)
    assert not win.slicer_area.reloadable
    reason = win.slicer_area._provenance_reload_unavailable_reason()
    assert reason is not None
    assert "ImageTool Manager" in reason

    win.set_provenance_spec(
        file_load(
            start_label="Bad selected index",
            seed_code="derived = xr.load_dataarray(source_file)",
            file_load_source=_file_source(source_file).model_copy(
                update={
                    "replay_call": FileReplayCall(
                        kind="callable",
                        target="xarray.load_dataarray",
                        kwargs={},
                        selected_index=1,
                    )
                }
            ),
        ).append_replay_stage(full_data())
    )
    assert win.slicer_area.reloadable
    with pytest.raises(IndexError, match="out of range"):
        win.slicer_area._fetch_reload_data()

    with pytest.raises(TypeError, match="script-only operations"):
        file_load(
            start_label="Bad replay operation",
            seed_code="derived = xr.load_dataarray(source_file)",
            file_load_source=_file_source(source_file),
            replay_stages=[
                ReplayStage(
                    source_kind="full_data",
                    operations=[
                        ScriptCodeOperation(
                            label="Generated code",
                            code="derived = derived + 1",
                        )
                    ],
                )
            ],
        )

    win.set_provenance_spec(None)
    with pytest.raises(RuntimeError, match="cannot be reloaded"):
        win.slicer_area._fetch_reload_data()

    win.close()


def test_standalone_reload_never_executes_recorded_code(
    qtbot,
    tmp_path: pathlib.Path,
) -> None:
    _register_local_callable_loader(xr.load_dataarray)
    source_file = tmp_path / "source.h5"
    marker = tmp_path / "executed.txt"
    xr.DataArray(np.arange(3.0), dims=("x",)).to_netcdf(
        source_file,
        engine="h5netcdf",
    )
    seed_code = (
        "import xarray\n\n"
        f"derived = xarray.load_dataarray({str(source_file)!r}, "
        "engine='h5netcdf')"
    )
    provenance = script(
        ScriptCodeOperation(
            label="Write marker",
            code=(
                "import pathlib\n"
                f"pathlib.Path({str(marker)!r}).write_text("
                "'executed', encoding='utf-8')\n"
                "derived = derived"
            ),
        ),
        start_label="Load script-backed file",
        seed_code=seed_code,
        active_name="derived",
        file_load_source=FileLoadSource(
            path=source_file,
            loader_label="Loader",
            loader_text="xarray.load_dataarray",
            kwargs_text='engine="h5netcdf"',
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataarray",
                kwargs={"engine": "h5netcdf"},
                selected_index=0,
            ),
            load_code=seed_code,
        ),
    )
    win = ImageTool(
        xr.DataArray(np.full(3, -1.0), dims=("x",)),
        file_path=source_file,
        load_func=(
            xr.load_dataarray,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataarray"),
        ),
    )
    qtbot.addWidget(win)
    win.set_provenance_spec(provenance)
    assert win.slicer_area._direct_reloadable()
    assert not win.slicer_area.reloadable
    reason = win.slicer_area._reload_unavailable_reason()
    assert reason is not None
    assert "ImageTool Manager" in reason
    assert not win.slicer_area._reload()
    assert not marker.exists()
    np.testing.assert_array_equal(win.slicer_area.data.squeeze(), np.full(3, -1.0))
    with pytest.raises(RuntimeError, match="requires authorization"):
        win.slicer_area._fetch_reload_data()

    win.close()


def test_itool_reload_reports_failure_and_nonreloadable_noop(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
):
    win = itool(xr.DataArray(np.arange(4.0), dims=("x",)), execute=False)
    qtbot.addWidget(win)
    unavailable_reasons = _record_reload_unavailable_dialog(monkeypatch)
    original = win.slicer_area.data.copy()

    assert not win.slicer_area.reloadable
    assert not win.slicer_area._reload()
    menu_bar = typing.cast(
        "erlab.interactive.imagetool._mainwindow.ItoolMenuBar", win.menuBar()
    )
    menu_bar._file_menu_visibility()
    assert win.slicer_area.reload_act.isVisible()
    assert win.slicer_area.reload_act.isEnabled()
    win.slicer_area.reload()
    assert unavailable_reasons
    xr.testing.assert_identical(win.slicer_area.data, original)

    missing_file = tmp_path / "missing.h5"
    win.slicer_area._file_path = missing_file
    win.slicer_area._load_func = (
        xr.load_dataarray,
        {"engine": "h5netcdf"},
        FileDataSelection(kind="dataarray"),
    )
    unavailable_reasons.clear()
    win.slicer_area.reload()
    assert str(missing_file) in unavailable_reasons[-1]

    existing_file = tmp_path / "data.h5"
    win.slicer_area.data.to_netcdf(existing_file, engine="h5netcdf")
    win.slicer_area._file_path = None
    win.slicer_area._load_func = (
        xr.load_dataarray,
        {"engine": "h5netcdf"},
        FileDataSelection(kind="dataarray"),
    )
    assert win.slicer_area._direct_reload_unavailable_reason() is not None

    win.slicer_area._file_path = existing_file
    win.slicer_area._load_func = None
    assert win.slicer_area._direct_reload_unavailable_reason() is not None

    win.slicer_area._load_func = (
        "missing-loader",
        {},
        FileDataSelection(kind="dataarray"),
    )
    unavailable_reasons.clear()
    win.slicer_area.reload()
    assert "missing-loader" in unavailable_reasons[-1]
    win.slicer_area._load_func = (
        xr.load_dataarray,
        {"engine": "h5netcdf"},
        FileDataSelection(kind="dataarray"),
    )
    assert win.slicer_area._direct_reload_unavailable_reason() is None
    assert win.slicer_area._local_reload_unavailable_reason() is None

    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda _parent, title, text: errors.append((title, text)),
    )

    def failed_read(*, authorize):
        raise OSError("Cannot read the scan.")

    monkeypatch.setattr(win.slicer_area, "_fetch_reload_data", failed_read)
    assert not win.slicer_area._reload()
    assert errors == [("Error", "An error occurred while reloading data.")]
    win.close()


@pytest.mark.parametrize("chunk", [False, True])
def test_itool_failed_reload_keeps_image_and_history(
    qtbot, tmp_path, monkeypatch, chunk
):
    path = tmp_path / "scan.nc"
    scan = xr.DataArray(np.arange(20.0).reshape(4, 5), dims=("x", "y"))
    scan.to_netcdf(path, engine="h5netcdf")
    win = ImageTool(
        scan,
        file_path=path,
        load_func=(
            xr.load_dataarray,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataarray"),
        ),
    )
    qtbot.addWidget(win)
    area = win.slicer_area
    if chunk:
        area._set_chunks({"x": 2})
    history = win.provenance_spec
    original = area.displayed_data.copy()
    invalid = scan.astype("int16").assign_coords(x=["LH", "LV", "CR", "CL"])
    invalid.to_netcdf(path, engine="h5netcdf")
    errors = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *_: errors.append(True),
    )
    assert not area._reload()
    assert errors == [True]
    xr.testing.assert_identical(area.displayed_data, original)
    assert win.provenance_spec == history


def test_itool_reload_unavailable_reason_metadata_branches(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
) -> None:
    _register_local_callable_loader(xr.load_dataarray)
    win = itool(xr.DataArray(np.arange(4.0), dims=("x",)), execute=False)
    qtbot.addWidget(win)
    unavailable_reasons = _record_reload_unavailable_dialog(monkeypatch)

    source_file = tmp_path / "source.h5"
    win.slicer_area.data.to_netcdf(source_file, engine="h5netcdf")
    load_source = FileLoadSource(
        path=str(source_file),
        loader_label="xarray.load_dataarray",
        loader_text="xarray.load_dataarray",
        kwargs_text="",
        replay_call=FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            selected_index=0,
        ),
    )

    valid_file_spec = file_load(
        start_label="Load valid file",
        seed_code="derived = xr.load_dataarray(path)",
        file_load_source=load_source,
    )
    win.set_provenance_spec(
        valid_file_spec.model_copy(update={"file_load_source": None})
    )
    win.slicer_area.reload()
    assert unavailable_reasons[-1]

    win.set_provenance_spec(
        valid_file_spec.model_copy(
            update={
                "file_load_source": load_source.model_copy(update={"replay_call": None})
            }
        )
    )
    win.slicer_area.reload()
    assert unavailable_reasons[-1]

    win.set_provenance_spec(valid_file_spec)
    assert win.slicer_area._provenance_reload_unavailable_reason() is None
    win.set_provenance_spec(full_data())
    assert win.slicer_area._provenance_reload_unavailable_reason() is None

    win.set_provenance_spec(
        script(
            ScriptCodeOperation(label="Use input", code="derived = data"),
            start_label="Run script",
            active_name="derived",
            script_inputs=(ScriptInput(name="data"),),
        )
    )
    assert win.slicer_area._provenance_reload_unavailable_reason() is not None

    manager = types.SimpleNamespace(
        target_from_slicer_area=lambda _area: "target",
        _reload_unavailable_reason_for_target=lambda _target: "manager reason",
        _extensions=types.SimpleNamespace(
            capability_status=lambda *_args: "ready",
        ),
    )
    with monkeypatch.context() as patch:
        patch.setattr(win.slicer_area, "_in_manager", True)
        patch.setattr(
            type(win.slicer_area), "_manager_instance", property(lambda _: manager)
        )
        assert win.slicer_area._reload_unavailable_reason() == "manager reason"
        manager.target_from_slicer_area = lambda _area: None
        assert win.slicer_area._reload_unavailable_reason()

    win.close()


def test_itool_direct_extension_loader_status_uses_script_name(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    win = itool(xr.DataArray(np.arange(4.0), dims=("x",)), execute=False)
    qtbot.addWidget(win)
    assert win.slicer_area._direct_extension_loader_status() is None
    source_file = tmp_path / "source.dat"
    source_file.write_text("test\n")

    class LoaderCall:
        script_name = "lab_loader.py"
        source_hash = "a" * 64
        loader_id = "load_data"

        def __call__(self, _path: pathlib.Path) -> xr.DataArray:
            return xr.DataArray([1.0])

    status_calls: list[tuple[str, str, str, str]] = []
    current_status = ["ready"]

    def capability_status(
        script_name: str,
        source_hash: str,
        kind: str,
        capability_id: str,
    ) -> str:
        status_calls.append((script_name, source_hash, kind, capability_id))
        return current_status[0]

    monkeypatch.setattr(
        imagetool_viewer,
        "_registered_script_capability_status",
        capability_status,
    )
    win.slicer_area._file_path = source_file
    win.slicer_area._load_func = (
        LoaderCall(),
        {},
        FileDataSelection(kind="dataarray"),
    )

    assert win.slicer_area._direct_reloadable()
    assert status_calls == [("lab_loader.py", "a" * 64, "loader", "load_data")]
    current_status[0] = "disabled"
    reason = win.slicer_area._direct_reload_unavailable_reason()
    assert reason is not None
    assert "lab_loader.py" in reason
    assert "disabled" in reason

    win.close()


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("extension-disabled", "disabled"),
        ("extension-approval-required", "not approved"),
        ("extension-missing-source", "not available"),
        ("extension-missing-capability", "does not provide loader"),
        ("extension-hash-mismatch", "changed after"),
        ("extension-unsupported-api", "unsupported extension API"),
        ("extension-validation-failed", "could not be validated"),
    ],
)
def test_itool_extension_file_provenance_reports_current_status(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    expected: str,
) -> None:
    win = itool(xr.DataArray(np.arange(4.0), dims=("x",)), execute=False)
    qtbot.addWidget(win)
    win.set_provenance_spec(
        file_load(
            start_label="Load source",
            seed_code=None,
            file_load_source=FileLoadSource(
                path="source.dat",
                loader_label="Extension Loader",
                loader_text="lab_loader.py: Loader",
                kwargs_text="(none)",
                replay_call=FileReplayCall(
                    kind="extension_loader",
                    target="lab_loader.py",
                    source_hash="a" * 64,
                    capability_id="load_data",
                    selected_index=0,
                ),
            ),
        )
    )
    monkeypatch.setattr(
        imagetool_viewer,
        "file_load_source_status",
        lambda *_args, **_kwargs: status,
    )

    reason = win.slicer_area._provenance_reload_unavailable_reason()

    assert reason is not None
    assert expected in reason
    win.close()


def test_itool_save(qtbot, accept_dialog) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/data.h5"

        def _go_to_file(dialog: QtWidgets.QFileDialog):
            dialog.setDirectory(tmp_dir_name)
            dialog.selectFile(filename)
            focused = dialog.focusWidget()
            if isinstance(focused, QtWidgets.QLineEdit):
                focused.setText("data.h5")

        accept_dialog(lambda: win._export_file(native=False), pre_call=_go_to_file)
        xr.testing.assert_equal(data, xr.load_dataarray(filename, engine="h5netcdf"))

    win.close()


def test_itool_save_preserves_filter_state_and_exports_displayed_data(
    qtbot, accept_dialog
) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
        name="scan",
    )
    operation = NormalizeOperation(
        dims=("x",),
        mode="min",
    )
    expected = operation.apply(data)
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(operation)

    ds = win.to_dataset()
    state = json.loads(ds.attrs["itool_state"])
    assert state["filter_operation"] == operation.model_dump(mode="json")
    xarray.testing.assert_identical(
        ds[_persistence_constants.ITOOL_DATA_NAME],
        data.rename(_persistence_constants.ITOOL_DATA_NAME),
    )
    restored = ImageTool.from_dataset(ds)
    qtbot.addWidget(restored)
    xarray.testing.assert_identical(restored.slicer_area.data, expected)
    xarray.testing.assert_identical(restored.slicer_area._data, data)
    live = restored.slicer_area.displayed_live_source_spec(full_data())
    assert live is not None
    xr.testing.assert_identical(live.apply(data), expected)
    display_spec = restored.slicer_area.displayed_provenance_spec(full_data())
    assert display_spec is not None
    code = display_spec.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    xarray.testing.assert_identical(namespace["derived"], expected)

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/filtered.h5"

        def _go_to_file(dialog: QtWidgets.QFileDialog):
            dialog.setDirectory(tmp_dir_name)
            dialog.selectFile(filename)
            focused = dialog.focusWidget()
            if isinstance(focused, QtWidgets.QLineEdit):
                focused.setText("filtered.h5")

        accept_dialog(lambda: win._export_file(native=False), pre_call=_go_to_file)
        xr.testing.assert_equal(
            xr.load_dataarray(filename, engine="h5netcdf"),
            expected,
        )

    restored.close()
    win.close()


@pytest.mark.parametrize("convert_angles", [False, True])
def test_saved_filtered_file_data_reloads_by_reapplying_filter(
    qtbot, tmp_path: pathlib.Path, convert_angles: bool
) -> None:
    file_path = tmp_path / "scan.h5"
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
        name="scan",
    )
    if convert_angles:
        data = data.assign_coords(x=np.deg2rad(data.x))
    updated = data + 100.0
    data.to_netcdf(file_path, engine="h5netcdf")
    operation = GaussianFilterOperation(sigma={"x": 1.0})

    win = ImageTool(
        data,
        file_path=file_path,
        rad2deg=("x",) if convert_angles else False,
        load_func=(
            xr.load_dataarray,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataarray"),
        ),
    )
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(operation)
    restored = ImageTool.from_dataset(win.to_dataset())
    qtbot.addWidget(restored)
    assert restored.slicer_area.reloadable

    updated.to_netcdf(file_path, engine="h5netcdf")
    with qtbot.wait_signal(restored.slicer_area.sigDataChanged):
        restored.slicer_area.reload()

    if convert_angles:
        updated = updated.assign_coords(x=np.rad2deg(updated.x))
    expected = operation.apply(updated)
    xarray.testing.assert_identical(restored.slicer_area.data, expected)

    restored.close()
    win.close()


def test_filter_state_restore_does_not_emit_edit_signals(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"x": 1.0})
    expected = operation.apply(data)
    source = itool(data, execute=False)
    target = itool(data.copy(deep=True), execute=False)
    qtbot.addWidget(source)
    qtbot.addWidget(target)
    source.slicer_area.apply_filter_operation(operation)
    state = copy.deepcopy(source.slicer_area.state)
    source_replaced = []
    data_edited = []
    target.slicer_area.sigSourceDataReplaced.connect(source_replaced.append)
    target.slicer_area.sigDataEdited.connect(lambda: data_edited.append(True))

    target.slicer_area.state = state

    assert source_replaced == []
    assert data_edited == []
    xarray.testing.assert_identical(target.slicer_area.data, expected)
    assert target.slicer_area._accepted_filter_provenance_operation == operation

    target.close()
    source.close()


def test_process_only_filter_dialog_is_rejected(qtbot) -> None:
    class OffsetFilterDialog(imagetool_dialogs.DataFilterDialog):
        def process_data(self, data: xr.DataArray) -> xr.DataArray:
            return data + 1

    data = xr.DataArray(
        np.arange(9, dtype=float).reshape((3, 3)),
        dims=("x", "y"),
        coords={"x": np.arange(3), "y": np.arange(3)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = OffsetFilterDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    with pytest.raises(NotImplementedError, match="filter_operation"):
        dialog._apply_current_filter()
    xarray.testing.assert_identical(win.slicer_area.data, data)
    assert not win.slicer_area.has_active_filter

    win.close()


def test_itool_save_igor_wave(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=np.float32).reshape((5, 5)), dims=["x", "y"], name="wave0"
    )
    expected = data.assign_coords(
        {dim: np.arange(data.sizes[dim], dtype=np.float64) for dim in data.dims}
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/data.ibw"

        def _go_to_file(dialog: QtWidgets.QFileDialog):
            dialog.selectNameFilter("Igor Binary Waves (*.ibw)")
            dialog.setDirectory(tmp_dir_name)
            dialog.selectFile(filename)
            focused = dialog.focusWidget()
            if isinstance(focused, QtWidgets.QLineEdit):
                focused.setText("data.ibw")

        accept_dialog(lambda: win._export_file(native=False), pre_call=_go_to_file)
        loaded = xr.load_dataarray(filename, engine="erlab-igor")
        xr.testing.assert_allclose(loaded, expected, atol=1e-6)

    win.close()


@pytest.mark.parametrize("use_dask", [True, False], ids=["dask", "no_dask"])
def test_itool_general(qtbot, move_and_compare_values, use_dask) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])
    if use_dask:
        data = data.chunk()

    win = itool(data, execute=False, cmap="terrain_r")
    qtbot.addWidget(win)

    # Copy cursor values
    win.mnb._copy_cursor_val()
    assert pyperclip.paste() == "[[2, 2]]"
    win.mnb._copy_cursor_idx()
    assert pyperclip.paste() == "[[2, 2]]"

    move_and_compare_values(qtbot, win, [12.0, 7.0, 6.0, 11.0])

    # Snap
    win.array_slicer.snap_act.setChecked(True)
    assert win.array_slicer.snap_to_data

    # Transpose
    win.slicer_area.transpose_act.trigger()
    assert win.slicer_area.data.dims == ("y", "x")
    move_and_compare_values(qtbot, win, [12.0, 11.0, 6.0, 7.0])

    # Set bin
    win.array_slicer.set_bin(0, 0, 2, update=False)
    win.array_slicer.set_bin(0, 1, 2, update=True)
    move_and_compare_values(qtbot, win, [9.0, 8.0, 3.0, 4.0])

    # Test code generation
    assert win.array_slicer.qsel_code(0, (0,)) == ".qsel(x=1.5, x_width=2.0)"

    # Set colormap and gamma
    win.slicer_area.set_colormap(
        "BuWh", gamma=1.5, reverse=True, high_contrast=True, zero_centered=True
    )

    # Lock levels
    win.slicer_area.lock_levels(True)
    # qtbot.wait_until(lambda: win.slicer_area.levels_locked, timeout=1000)
    win.slicer_area.levels = (1.0, 23.0)
    assert win.slicer_area._colorbar.cb._copy_limits() == str((1.0, 23.0))

    # Test color limits editor
    colorbar_menu = win.slicer_area._colorbar.cb.vb.getMenu(None)
    assert colorbar_menu is not None
    clim_menu = win.slicer_area._colorbar.cb._clim_menu
    assert clim_menu is not None
    clw = clim_menu.actions()[0].defaultWidget()
    assert clw.min_spin.value() == win.slicer_area.levels[0]
    assert clw.max_spin.value() == win.slicer_area.levels[1]
    clw.min_spin.setValue(1.0)
    assert clw.min_spin.value() == 1.0
    clw.max_spin.setValue(2.0)
    assert clw.max_spin.value() == 2.0
    clw.rst_btn.click()
    assert win.slicer_area.levels == (0.0, 24.0)
    clw.center_zero()
    win.slicer_area.levels = (1.0, 23.0)
    win.slicer_area.lock_levels(False)

    # Undo and redo
    win.slicer_area.undo()
    win.slicer_area.redo()

    # Check restoring the state works
    old_state = dict(win.slicer_area.state)
    win.slicer_area.state = old_state

    # Add and remove cursor
    win.slicer_area.add_cursor()
    expected_state = {
        "color": {
            "cmap": "BuWh",
            "gamma": 1.5,
            "reverse": True,
            "high_contrast": True,
            "zero_centered": True,
            "levels_locked": False,
            "levels_robust": False,
        },
        "slice": {
            "dims": ("y", "x"),
            "bins": [[2, 2], [2, 2]],
            "indices": [[2, 2], [2, 2]],
            "values": [[2, 2], [2, 2]],
            "snap_to_data": True,
            "twin_coord_names": (),
            "cursor_color_params": None,
        },
        "current_cursor": 1,
        "manual_limits": {},
        "axis_inversions": {},
        "splitter_sizes": list(old_state["splitter_sizes"]),
        "file_path": None,
        "load_func": None,
        "cursor_colors": ["#cccccc", "#ffff00"],
        "controls_visible": True,
        "plotitem_states": [
            {
                "roi_states": [],
                "vb_aspect_locked": False,
                "vb_autorange": (True, True),
            },
            {
                "roi_states": [],
                "vb_aspect_locked": False,
                "vb_autorange": (True, True),
            },
            {
                "roi_states": [],
                "vb_aspect_locked": False,
                "vb_autorange": (True, True),
            },
        ],
    }
    assert win.slicer_area.state == expected_state
    win.slicer_area.remove_current_cursor()
    assert win.slicer_area.state == old_state

    # See if restoring the state works for the second cursor
    win.slicer_area.state = expected_state
    assert win.slicer_area.state == expected_state

    # Setting data
    win.slicer_area.set_data(data.rename("new_data"))
    assert win.windowTitle() == "new_data"

    # Colormap combobox
    cmap_ctrl = win.colormap_controls
    assert isinstance(cmap_ctrl, ItoolColormapControls)
    cmap_ctrl.cb_colormap.load_all()
    cmap_ctrl.cb_colormap.showPopup()

    # Toggle cursor visibility off
    win.slicer_area.toggle_cursor_act.setChecked(False)
    win.slicer_area.toggle_cursor_visibility()

    for plot_item in win.slicer_area.axes:
        for ax in plot_item.display_axis:
            for line_dict in plot_item.cursor_lines:
                assert not line_dict[ax].isVisible()
            for span_dict in plot_item.cursor_spans:
                assert not span_dict[ax].isVisible()

    # Try setting bins
    win.slicer_area.set_bin_all(axis=0, value=1, update=True)

    # Check again if still hidden
    for plot_item in win.slicer_area.axes:
        for ax in plot_item.display_axis:
            for line_dict in plot_item.cursor_lines:
                assert not line_dict[ax].isVisible()
            for span_dict in plot_item.cursor_spans:
                assert not span_dict[ax].isVisible()

    # Toggle cursor visibility on
    win.slicer_area.toggle_cursor_act.setChecked(True)
    win.slicer_area.toggle_cursor_visibility()

    # Check if cursors are visible again
    for plot_item in win.slicer_area.axes:
        for ax in plot_item.display_axis:
            for line_dict in plot_item.cursor_lines:
                assert line_dict[ax].isVisible()
            for cursor, span_dict in enumerate(plot_item.cursor_spans):
                span_region = win.array_slicer.span_bounds(cursor, ax)
                if span_region[0] == span_region[1]:
                    assert not span_dict[ax].isVisible()
                else:
                    assert span_dict[ax].isVisible()

    win.close()


def test_image_slicer_area_history_and_manual_limits(qtbot):
    data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])
    win = ImageTool(data)
    qtbot.addWidget(win)
    area = win.slicer_area

    # undoable/redoable
    assert not area.undoable
    assert not area.redoable

    # history_suppressed context
    with area.history_suppressed():
        area._write_history = True

    # set_manual_limits/propagate_limit_change
    area.set_manual_limits({"x": [0, 4]})
    area.propagate_limit_change(area.main_image)
    # make_cursors with custom colors and error
    area.make_cursors(["#ff0000", "#00ff00"])

    # create colors with more cursors than COLORS
    for _ in range(10):
        area.color_for_cursor(_)
    # apply_func with None and with a function
    area.apply_func(None)
    area.apply_func(lambda d: d + 1, preview=True)
    area.apply_func(None)

    # reloadable/reload (simulate missing file/loader)
    area._file_path = None
    assert not area.reloadable

    # add_tool_window (no manager)
    w = QtWidgets.QWidget()
    area.add_tool_window(w)
    w.close()
    qtbot.wait_until(lambda: len(area._associated_tools) == 0)

    # state setter with partial state
    s = dict(area.state)
    s.pop("splitter_sizes", None)
    area.state = s
    win.close()


def test_itool_keeps_child_tool_registered_when_close_is_ignored(
    qtbot, monkeypatch
) -> None:
    win = itool(_TEST_DATA["2D"].copy(), execute=False)
    qtbot.addWidget(win)

    child = erlab.interactive.goldtool(_TEST_DATA["2D"].copy(), execute=False)
    stop_succeeds = False

    def stop_server(*, timeout_ms: int | None = None) -> bool:
        assert timeout_ms == child.BACKGROUND_TASK_TIMEOUT_MS
        return stop_succeeds

    monkeypatch.setattr(child, "_stop_server", stop_server)

    win.slicer_area.add_tool_window(child)
    qtbot.wait_until(lambda: len(win.slicer_area._associated_tools) == 1, timeout=5000)

    assert child.close() is False
    assert len(win.slicer_area._associated_tools) == 1
    assert next(iter(win.slicer_area._associated_tools.values())) is child
    assert child.isVisible()

    stop_succeeds = True
    assert child.close() is True
    qtbot.wait_until(lambda: len(win.slicer_area._associated_tools) == 0, timeout=5000)
    win.close()


def test_itool_load_compat(qtbot) -> None:
    original = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )

    win = itool(original.expand_dims(z=2, axis=-1).T, execute=False)
    qtbot.addWidget(win)

    win.slicer_area.add_cursor()
    win.slicer_area.add_cursor()

    # Check if setting compatible data does not change cursor count
    win.slicer_area.set_data(original.expand_dims(z=5, axis=-1))

    assert win.slicer_area.n_cursors == 3

    win.close()


def test_itool_child_tool_source_specs_and_non_source_updates(qtbot) -> None:
    data = _TEST_DATA["2D"]
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    selection_spec = win.slicer_area.images[0].make_tool_source_spec(
        transpose=True, squeeze=True
    )
    assert selection_spec.kind == "selection"
    assert [op.op for op in selection_spec.operations] == ["transpose"]

    win.slicer_area.open_in_meshtool()
    qtbot.wait_until(lambda: len(win.slicer_area._associated_tools) == 1, timeout=5000)
    child = next(iter(win.slicer_area._associated_tools.values()))
    assert child.script_inputs[0].data_role == "displayed"
    assert child.script_inputs[0].parsed_source_spec() == full_data()
    assert child.source_state == "fresh"

    new_data = data.copy(deep=True)
    new_data.data = np.asarray(new_data.data) * 2
    win.slicer_area.set_data(new_data)
    assert child.source_state == "fresh"


def test_standalone_transformed_tool_input_records_raw_fallback(qtbot) -> None:
    data = xr.DataArray(
        np.arange(24.0).reshape((3, 4, 2)),
        dims=("alpha", "eV", "beta"),
        name="source",
    )
    source_spec = selection(IselOperation(kwargs={"beta": 0}))
    resolved = source_spec.apply(data)
    parent = itool(data, manager=False, execute=False)
    assert isinstance(parent, ImageTool)
    qtbot.addWidget(parent)

    def add_child() -> DerivativeTool:
        child = dtool(resolved, execute=False)
        qtbot.addWidget(child)
        child.set_script_inputs(
            (
                ScriptInput(
                    name="data",
                    source_spec=source_spec.model_dump(mode="json"),
                ),
            ),
            primary_input="data",
        )
        parent.slicer_area.add_tool_window(child, transfer_to_manager=False)
        return child

    memory_child = add_child()
    assert memory_child.script_inputs[0].parsed_provenance_spec() is None
    namespace = _exec_generated_code(
        memory_child.copy_code(),
        {"data": data.copy(deep=True)},
    )
    xarray.testing.assert_identical(namespace["result"], memory_child.result)

    parent_provenance = script(
        ScriptCodeOperation(
            label="Create parent input",
            code=(
                "source = xr.DataArray(np.arange(24.0).reshape((3, 4, 2)), "
                "dims=('alpha', 'eV', 'beta'), name='source')"
            ),
        ),
        start_label="Create parent input",
        active_name="source",
    )
    parent.set_provenance_spec(parent_provenance)
    provenance_child = add_child()
    captured = provenance_child.script_inputs[0]
    fallback = captured.parsed_provenance_spec()
    assert fallback == parent_provenance
    assert captured.fallback_role == "raw"

    def authorize(entries):
        return issue_complete_execution_capability(new_document_trust(), entries)[1]

    xarray.testing.assert_identical(
        replay_script_provenance(fallback, {}, authorize=authorize),
        data,
    )
    xarray.testing.assert_identical(
        replay_script_provenance(
            captured.resolved_provenance_spec(), {}, authorize=authorize
        ),
        resolved,
    )
    namespace = _exec_generated_code(provenance_child.copy_code(), {})
    xarray.testing.assert_identical(namespace["result"], provenance_child.result)

    parent.close()


def test_child_tool_from_gaussian_filtered_itool_keeps_display_provenance(
    qtbot,
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["alpha", "eV"],
        coords={"alpha": np.arange(5, dtype=float), "eV": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"alpha": 1.0})
    expected = operation.apply(data)

    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(operation)

    win.slicer_area.open_in_meshtool()
    qtbot.wait_until(lambda: len(win.slicer_area._associated_tools) == 1, timeout=5000)
    child = next(iter(win.slicer_area._associated_tools.values()))

    xarray.testing.assert_identical(child.tool_data, expected)
    input_provenance = child.script_inputs[0].parsed_provenance_spec()
    assert input_provenance is not None
    display_code = input_provenance.display_code()
    assert display_code is not None
    assert "gaussian_filter" in display_code
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    xarray.testing.assert_identical(namespace["derived"], expected)

    win.close()


def test_standalone_child_tool_refreshes_from_displayed_filter(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["alpha", "eV"],
        coords={"alpha": np.arange(5, dtype=float), "eV": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"alpha": 1.0})
    expected = operation.apply(data)

    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.open_in_meshtool()
    qtbot.wait_until(lambda: len(win.slicer_area._associated_tools) == 1, timeout=5000)
    child = next(iter(win.slicer_area._associated_tools.values()))

    win.slicer_area.apply_filter_operation(operation, emit_edited=True)

    assert child.source_state == "stale"
    assert child._update_from_input_source()
    xr.testing.assert_identical(child.tool_data, expected)

    win.close()


@pytest.mark.parametrize("nonuniform", [False, True])
def test_image_child_from_gaussian_filtered_itool_keeps_display_provenance(
    qtbot,
    nonuniform,
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["alpha", "eV"],
        coords={
            "alpha": np.arange(5, dtype=float),
            "eV": [0.0, 0.2, 0.8, 1.5, 3.0]
            if nonuniform
            else np.arange(5, dtype=float),
        },
    )
    operation = GaussianFilterOperation(sigma={"alpha": 1.0})
    expected = operation.apply(data)

    win = itool(data, execute=False)
    qtbot.addWidget(win)
    xarray.testing.assert_identical(win.slicer_area.main_image.current_data, data)
    win.slicer_area.apply_filter_operation(operation)

    win.slicer_area.images[0].open_in_new_window()
    qtbot.wait_until(
        lambda: isinstance(win.slicer_area._associated_tools_list[-1], ImageTool),
        timeout=5000,
    )
    child = typing.cast("ImageTool", win.slicer_area._associated_tools_list[-1])

    xarray.testing.assert_identical(child.slicer_area.displayed_data, expected)
    assert child.provenance_spec is not None
    display_code = child.provenance_spec.display_code()
    assert display_code is not None
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    xarray.testing.assert_identical(namespace["derived"], expected)

    child.close()
    win.close()


def test_image_open_in_new_window_preserves_spaced_qsel_dimension(qtbot) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 2, 2),
        dims=("Track Shift", "kx", "ky"),
        coords={
            "Track Shift": [0.0, 1.0, 2.0],
            "kx": [0.0, 1.0],
            "ky": [0.0, 1.0],
        },
        name="map",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    image = win.slicer_area.images[2]
    win.slicer_area.set_value(axis=0, value=1.0, cursor=0)
    expected = image.current_data
    assert expected.name == "map"
    source_spec = image.make_tool_source_spec()
    xarray.testing.assert_identical(source_spec.apply(data), expected)

    image.open_in_new_window()
    qtbot.wait_until(
        lambda: isinstance(win.slicer_area._associated_tools_list[-1], ImageTool),
        timeout=5000,
    )
    child = typing.cast("ImageTool", win.slicer_area._associated_tools_list[-1])

    xarray.testing.assert_identical(child.slicer_area.data, expected)
    assert child.provenance_spec is not None
    display_code = child.provenance_spec.display_code()
    assert display_code is not None
    assert "qsel({" in display_code
    assert "Track Shift" in display_code
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    xarray.testing.assert_identical(namespace["derived"], expected)

    child.close()
    win.close()


def test_image_open_in_new_window_handles_binned_unindexed_dimension(qtbot) -> None:
    data = xr.DataArray(
        np.arange(60.0).reshape(3, 4, 5),
        dims=("x", "y", "z"),
        name="map",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    image = win.slicer_area.images[0]
    win.slicer_area.set_bin(axis=2, value=3, cursor=0)
    expected = data.isel(z=slice(1, 4)).mean("z")

    source_spec = image.make_tool_source_spec()
    resolved = source_spec.apply(data)
    xr.testing.assert_identical(resolved, expected)
    assert image.current_data.name == expected.name == "map"
    np.testing.assert_allclose(image.current_data.values, expected.values)

    image.open_in_new_window()
    qtbot.wait_until(
        lambda: isinstance(win.slicer_area._associated_tools_list[-1], ImageTool),
        timeout=5000,
    )
    child = typing.cast("ImageTool", win.slicer_area._associated_tools_list[-1])

    assert child.slicer_area.data.name == expected.name == "map"
    np.testing.assert_allclose(child.slicer_area.data.values, expected.values)
    assert child.provenance_spec is not None
    display_code = child.provenance_spec.display_code()
    assert display_code is not None
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    xr.testing.assert_identical(namespace["derived"], expected)

    child.close()
    win.close()


def test_image_open_in_new_window_restores_nonuniform_public_dims(qtbot) -> None:
    data = xr.DataArray(
        np.arange(60.0).reshape(3, 4, 5),
        dims=("sample_temp", "eV", "alpha"),
        coords={
            "sample_temp": [10.0, 20.5, 22.0],
            "eV": np.arange(4.0),
            "alpha": np.arange(5.0),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    image = win.slicer_area.images[0]
    expected = image.make_tool_source_spec().apply(data)

    assert image.current_data.dims == ("sample_temp", "eV")
    assert "sample_temp_idx" not in image.current_data.dims
    xarray.testing.assert_identical(image.current_data, expected)

    image.open_in_new_window()
    qtbot.wait_until(
        lambda: isinstance(win.slicer_area._associated_tools_list[-1], ImageTool),
        timeout=5000,
    )
    child = typing.cast("ImageTool", win.slicer_area._associated_tools_list[-1])

    assert child.slicer_area._data.dims == ("sample_temp", "eV")
    assert child.slicer_area.displayed_data.dims == ("sample_temp", "eV")
    xarray.testing.assert_identical(child.slicer_area.displayed_data, expected)

    child.close()
    win.close()


@pytest.mark.parametrize(
    ("data_name", "expected_filename"),
    [("scan", "scan.h5"), (None, "data.h5"), ("", "data.h5")],
)
@pytest.mark.parametrize("accept", [False, True])
def test_save_current_data_uses_data_name_for_default_filename(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    data_name: str | None,
    expected_filename: str,
    accept: bool,
) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        name=data_name,
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    real_file_dialog = QtWidgets.QFileDialog

    class _FileDialog(real_file_dialog):
        instance: typing.ClassVar[QtWidgets.QFileDialog | None] = None

        def __init__(self) -> None:
            super().__init__()
            type(self).instance = self

        def exec(self) -> int:
            if accept:
                return int(real_file_dialog.DialogCode.Accepted.value)
            return int(real_file_dialog.DialogCode.Rejected.value)

    monkeypatch.setattr(QtWidgets, "QFileDialog", _FileDialog)
    monkeypatch.setattr(pg.PlotItem, "lastFileDir", str(tmp_path))

    win.slicer_area.main_image.save_current_data()

    dialog = _FileDialog.instance
    assert dialog is not None
    assert dialog.directory().absolutePath() == str(tmp_path)
    assert dialog.selectedFiles() == [str(tmp_path / expected_filename)]
    if accept:
        expected_data = win.slicer_area.main_image.current_data
        if expected_data.name == "":
            expected_data = expected_data.rename(None)
        xr.testing.assert_identical(
            xr.load_dataarray(tmp_path / expected_filename, engine="h5netcdf"),
            expected_data,
        )
    else:
        assert not (tmp_path / expected_filename).exists()
    win.close()


def test_child_tool_copy_code_streamlines_noop_source_steps(qtbot) -> None:
    win = itool(_TEST_DATA["2D"].copy(), execute=False)
    qtbot.addWidget(win)

    image = win.slicer_area.images[0]

    derivative = dtool(
        image.current_data.T,
        data_name=image.get_selection_code(),
        execute=False,
    )
    qtbot.addWidget(derivative)
    source_spec = image.make_tool_source_spec(transpose=True)
    input_provenance = compose_display_provenance(
        None,
        source_spec,
        parent_data=win.slicer_area.data,
    )
    assert input_provenance is not None
    derivative.set_script_inputs(
        (
            ScriptInput(
                name="data",
                data_role="source",
                source_spec=source_spec.model_dump(mode="json"),
                provenance_spec=input_provenance.model_dump(mode="json"),
                fallback_role="resolved",
            ),
        ),
        primary_input="data",
    )

    derivative_code = derivative.copy_code()
    assert ".isel()" not in derivative_code
    assert "sort_coord_order" not in derivative_code
    assert ".transpose(" in derivative_code

    squeezed_child = dtool(
        _TEST_DATA["2D"].copy(),
        data_name="data",
        execute=False,
    )
    qtbot.addWidget(squeezed_child)
    source_spec = selection(SqueezeOperation())
    input_provenance = compose_display_provenance(
        None,
        source_spec,
        parent_data=_TEST_DATA["2D"],
    )
    assert input_provenance is not None
    squeezed_child.set_script_inputs(
        (
            ScriptInput(
                name="data",
                data_role="source",
                source_spec=source_spec.model_dump(mode="json"),
                provenance_spec=input_provenance.model_dump(mode="json"),
                fallback_role="resolved",
            ),
        ),
        primary_input="data",
    )

    squeezed_code = squeezed_child.copy_code()
    assert ".isel()" not in squeezed_code
    assert "sort_coord_order" not in squeezed_code
    assert ".squeeze()" not in squeezed_code

    squeezed_child.close()
    derivative.close()
    win.close()


@pytest.mark.parametrize("swap", [False, True])
def test_child_tool_copy_code_keeps_meaningful_parent_selection(qtbot, swap) -> None:
    data = _TEST_DATA["3D"].astype(float)
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    win.slicer_area.set_index(2, 3)
    if swap:
        win.slicer_area.transpose_main_image()
    win.slicer_area.main_image.open_in_dtool()
    child = win.slicer_area._associated_tools_list[-1]
    expected = data.isel(beta=3)
    if not swap:
        expected = expected.T
    xr.testing.assert_identical(child.tool_data, expected)
    xr.testing.assert_identical(_exec_data_fragment(data, child.data_name), expected)

    code = child.copy_code()
    xr.testing.assert_identical(
        _exec_generated_code(code, {"data": data})["result"], child.result
    )
    assert "sort_coord_order" not in code
    assert ".isel()" not in code
    assert ".qsel(" in code
    assert code.count(".transpose(") == int(not swap)

    child.close()
    win.close()


def test_itool_make_tool_source_spec_includes_alt_crop_indexers(
    qtbot, monkeypatch
) -> None:
    win = itool(_TEST_DATA["2D"].copy(), execute=False)
    qtbot.addWidget(win)

    image = win.slicer_area.images[0]
    win.slicer_area.set_manual_limits({"alpha": [1.0, 4.0]})

    monkeypatch.setattr(
        QtWidgets.QApplication,
        "queryKeyboardModifiers",
        staticmethod(lambda: QtCore.Qt.KeyboardModifier.AltModifier),
    )

    spec = image.make_tool_source_spec()
    sel_kwargs = next(op.decoded_kwargs for op in spec.operations if op.op == "sel")

    assert sel_kwargs == {"alpha": slice(1, 4)}
    xr.testing.assert_identical(
        spec.apply(win.slicer_area.displayed_data),
        win.slicer_area.displayed_data.sel(alpha=slice(1, 4)),
    )

    win.close()


def test_itool_make_tool_source_spec_uses_index_crop_for_nonuniform_dim(
    qtbot, monkeypatch
) -> None:
    data = xr.DataArray(
        np.zeros((4, 5), dtype=float),
        dims=("x", "y"),
        coords={"x": [0.0, 0.5, 2.0, 3.0], "y": np.arange(5.0)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    image = win.slicer_area.images[0]
    win.slicer_area.set_manual_limits({"x_idx": [1.0, 2.0]})
    monkeypatch.setattr(
        QtWidgets.QApplication,
        "queryKeyboardModifiers",
        staticmethod(lambda: QtCore.Qt.KeyboardModifier.AltModifier),
    )

    spec = image.make_tool_source_spec()
    crop_isel_kwargs = [
        op.decoded_kwargs
        for op in spec.operations
        if op.op == "isel" and op.decoded_kwargs == {"x": slice(1, 3)}
    ]

    assert crop_isel_kwargs == [{"x": slice(1, 3)}]
    xr.testing.assert_identical(spec.apply(data), data.isel(x=slice(1, 3)))

    win.close()


def test_parse_input() -> None:
    data_1d = xr.DataArray(np.arange(5), dims=["x"])
    parsed = _parse_input(xr.Dataset({"data1d": data_1d, "data0d": 1}))
    assert len(parsed) == 1
    xr.testing.assert_identical(parsed[0], data_1d.rename("data1d"))

    parsed_tree = _parse_input(
        xr.DataTree.from_dict({"dummy": xr.Dataset({"a": data_1d})})
    )
    assert len(parsed_tree) == 1
    xr.testing.assert_identical(parsed_tree[0], data_1d.rename("a"))

    with pytest.raises(ValueError, match="No valid data for ImageTool found"):
        _parse_input([])

    with pytest.raises(ValueError, match="No valid data for ImageTool found"):
        _parse_input(xr.Dataset({"scalar": xr.DataArray(1)}))

    with pytest.raises(ValueError, match="No valid data for ImageTool found"):
        _parse_input(
            xr.DataTree.from_dict({"dummy": xr.Dataset({"scalar": xr.DataArray(1)})})
        )


def test_select_dataarrays_dialog_preserves_tree_source_paths(qtbot) -> None:
    first = xr.DataArray(
        np.zeros((2, 3), dtype=np.float32),
        dims=("alpha", "eV"),
        attrs={"long_name": "first map", "units": "counts"},
    )
    second = xr.DataArray(
        np.ones((4, 5), dtype=np.float64),
        dims=("alpha", "eV"),
        attrs={"description": "second branch"},
    )
    tree = xr.DataTree.from_dict(
        {
            "branch_a": xr.Dataset({"signal": first}),
            "branch_b": xr.Dataset({"signal": second, "scalar": xr.DataArray(1)}),
        }
    )

    dialog = _SelectDataArraysDialog(
        None, imagetool_viewer_state._parse_input_data(tree)
    )
    qtbot.addWidget(dialog)
    assert dialog.sizeHint() == QtCore.QSize(820, 420)
    selected_data = dialog.selected_dataarrays()

    assert [prepared.selection for prepared in selected_data] == [
        FileDataSelection(kind="datatree_variable", value=("/branch_a", "signal")),
        FileDataSelection(kind="datatree_variable", value=("/branch_b", "signal")),
    ]
    assert dialog._tree_widget.topLevelItem(0).text(1) == "branch_a"
    assert dialog._tree_widget.topLevelItem(0).text(2) == "signal"
    assert dialog._tree_widget.topLevelItem(1).text(1) == "branch_b"
    assert dialog._tree_widget.topLevelItem(1).text(2) == "signal"
    xr.testing.assert_identical(
        selected_data[0].data, tree["branch_a"].dataset["signal"]
    )
    xr.testing.assert_identical(
        selected_data[1].data, tree["branch_b"].dataset["signal"]
    )


def test_select_dataarrays_dialog_includes_high_dimensional_variables(qtbot) -> None:
    high = _high_dimensional_data()
    ds = xr.Dataset({"high": high, "scalar": xr.DataArray(1)})

    dialog = _SelectDataArraysDialog(None, imagetool_viewer_state._parse_input_data(ds))
    qtbot.addWidget(dialog)

    assert dialog._tree_widget.topLevelItemCount() == 1
    item = dialog._tree_widget.topLevelItem(0)
    assert item is not None
    assert item.text(1) == "high"
    assert item.text(2) == f"{high.ndim} -> reduce"
    selected_data = dialog.selected_dataarrays()
    assert len(selected_data) == 1
    xr.testing.assert_identical(selected_data[0].data, high.rename("high"))
    assert selected_data[0].selection == FileDataSelection(
        kind="dataset_variable",
        value="high",
    )


def test_select_dataarrays_dialog_formats_selected_dataarray(
    qtbot, monkeypatch
) -> None:
    ds = xr.Dataset(
        {
            "first": xr.DataArray(
                np.zeros((2, 3)),
                dims=("x", "y"),
                attrs={"long_name": "first image"},
            ),
            "second": xr.DataArray(
                np.ones((4, 5)),
                dims=("u", "v"),
                coords={"u": np.arange(4), "v": np.arange(5)},
                attrs={"units": "arb."},
            ),
        }
    )
    formatted: list[tuple[xr.DataArray, bool, bool, tuple[str, ...]]] = []

    def format_darr_html(
        darr: xr.DataArray,
        *,
        show_size: bool = True,
        show_summary: bool = True,
        additional_info: collections.abc.Iterable[str] | None = None,
    ) -> str:
        formatted.append((darr, show_size, show_summary, tuple(additional_info or ())))
        return f"<p>{darr.name}</p>"

    monkeypatch.setattr(erlab.utils.formatting, "format_darr_html", format_darr_html)

    dialog = _SelectDataArraysDialog(None, imagetool_viewer_state._parse_input_data(ds))
    qtbot.addWidget(dialog)

    first_item = dialog._tree_widget.topLevelItem(0)
    second_item = dialog._tree_widget.topLevelItem(1)
    assert first_item is not None
    assert second_item is not None
    assert not dialog._tree_widget.rootIsDecorated()
    assert dialog._tree_widget.indentation() == 0
    assert dialog._path_tree is None
    assert isinstance(dialog._item_checkbox(second_item), QtWidgets.QCheckBox)
    assert dialog._item_checkbox(second_item).isChecked()
    assert second_item.text(1) == "second"
    assert second_item.text(2) == "2"
    second_label = dialog._tree_widget.itemWidget(second_item, 3)
    assert isinstance(second_label, QtWidgets.QLabel)
    assert "second" not in second_label.text()
    assert "<b>u</b>: 4" in second_label.text()
    assert "<b>v</b>: 5" in second_label.text()
    assert "Size " not in second_label.text()
    assert second_item.text(4) == "160 Bytes"

    dialog._item_checkbox(first_item).setChecked(False)
    dialog._tree_widget.setCurrentItem(second_item)

    selected_data = dialog.selected_dataarrays()
    assert [prepared.selection for prepared in selected_data] == [
        FileDataSelection(
            kind="dataset_variable",
            value="second",
        )
    ]
    xr.testing.assert_identical(selected_data[0].data, ds["second"])
    xr.testing.assert_identical(formatted[-1][0], ds["second"])
    assert formatted[-1][1] is False
    assert formatted[-1][2] is False
    assert formatted[-1][3] == ()

    accepted_dialog = _SelectDataArraysDialog(
        None, imagetool_viewer_state._parse_input_data(ds)
    )
    qtbot.addWidget(accepted_dialog)
    accepted_dialog.accept()
    assert accepted_dialog.result() == QtWidgets.QDialog.DialogCode.Accepted

    dialog._update_details(None)
    assert not dialog._details.toPlainText()
    dialog._update_details(QtWidgets.QTreeWidgetItem(["orphan"]))
    assert not dialog._details.toPlainText()

    dialog._item_checkbox(second_item).setChecked(False)
    dialog.accept()

    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected

    tree_dialog = _SelectDataArraysDialog(
        None,
        imagetool_viewer_state._parse_input_data(xr.DataTree.from_dict({"branch": ds})),
    )
    qtbot.addWidget(tree_dialog)

    assert tree_dialog._path_tree is not None
    tree_item = tree_dialog._path_tree.topLevelItem(0)
    assert tree_item is not None
    assert tree_item.data(0, QtCore.Qt.ItemDataRole.UserRole) == "/branch"
    assert tree_item.childCount() == 0
    assert tree_dialog._tree_widget.topLevelItemCount() == 2
    first_tree_child = tree_dialog._tree_widget.topLevelItem(0)
    assert first_tree_child is not None
    assert first_tree_child.text(1) == "branch"
    assert first_tree_child.text(2) == "first"
    tree_label = tree_dialog._tree_widget.itemWidget(first_tree_child, 4)
    assert isinstance(tree_label, QtWidgets.QLabel)
    tree_dialog._tree_widget.setCurrentItem(first_tree_child)
    assert formatted[-1][3] == ()


def test_select_dataarrays_dialog_nests_datatree_paths(qtbot) -> None:
    tree = xr.DataTree.from_dict(
        {
            "/branch_a/sweep_0": xr.Dataset(
                {
                    "signal": xr.DataArray(
                        np.zeros((2, 3)),
                        dims=("alpha", "eV"),
                    )
                }
            ),
            "/branch_a/sweep_1": xr.Dataset(
                {
                    "signal": xr.DataArray(
                        np.ones((4, 5)),
                        dims=("alpha", "eV"),
                    )
                }
            ),
        }
    )

    dialog = _SelectDataArraysDialog(
        None, imagetool_viewer_state._parse_input_data(tree)
    )
    qtbot.addWidget(dialog)

    assert dialog._path_tree is not None
    branch_item = dialog._path_tree.topLevelItem(0)
    assert branch_item is not None
    assert all(not item.isHidden() for item in dialog._items())
    assert dialog._clear_path_filter_button is not None
    assert not dialog._clear_path_filter_button.isEnabled()
    assert branch_item.text(0) == "branch_a"
    assert branch_item.childCount() == 2
    assert branch_item.data(0, QtCore.Qt.ItemDataRole.UserRole) == "/branch_a"

    sweep_item = branch_item.child(1)
    assert sweep_item is not None
    assert sweep_item.text(0) == "sweep_1"
    assert sweep_item.childCount() == 0
    assert sweep_item.data(0, QtCore.Qt.ItemDataRole.UserRole) == "/branch_a/sweep_1"

    dialog._path_tree.setCurrentItem(sweep_item)
    signal_item = next(item for item in dialog._items() if not item.isHidden())
    assert signal_item is not None
    assert signal_item.text(1) == "branch_a/sweep_1"
    assert signal_item.text(2) == "signal"
    assert dialog._item_checkbox(signal_item).isChecked()
    assert dialog._clear_path_filter_button.isEnabled()

    dialog._uncheck_all()
    assert not dialog._item_checkbox(signal_item).isChecked()
    dialog._check_all()
    assert dialog._item_checkbox(signal_item).isChecked()

    dialog._item_checkbox(signal_item).setChecked(False)

    assert [prepared.selection for prepared in dialog.selected_dataarrays()] == [
        FileDataSelection(
            kind="datatree_variable",
            value=("/branch_a/sweep_0", "signal"),
        )
    ]

    empty_item = QtWidgets.QTreeWidgetItem(["missing"])
    empty_item.setData(0, QtCore.Qt.ItemDataRole.UserRole, "/missing")
    dialog._filter_for_path(empty_item)
    assert all(item.isHidden() for item in dialog._items())
    assert not dialog._details.toPlainText()

    dialog._clear_path_filter()
    assert all(not item.isHidden() for item in dialog._items())
    assert not dialog._clear_path_filter_button.isEnabled()


def test_select_dataarrays_dialog_collapses_single_child_datatree_paths(qtbot) -> None:
    tree = xr.DataTree.from_dict(
        {
            "/cut_a": xr.Dataset(
                {"spectrum": xr.DataArray(np.zeros((2, 3)), dims=("alpha", "eV"))}
            ),
            "/nested/cut_b": xr.Dataset(
                {"spectrum": xr.DataArray(np.ones((4, 5)), dims=("beta", "eV"))}
            ),
        }
    )

    dialog = _SelectDataArraysDialog(
        None, imagetool_viewer_state._parse_input_data(tree)
    )
    qtbot.addWidget(dialog)

    assert dialog._path_tree is not None
    path_items = [
        dialog._path_tree.topLevelItem(row)
        for row in range(dialog._path_tree.topLevelItemCount())
    ]
    nested_item = next(item for item in path_items if item.text(0) == "nested/cut_b")

    assert nested_item.childCount() == 0
    assert nested_item.toolTip(0) == "/nested/cut_b"
    dialog._path_tree.setCurrentItem(nested_item)
    visible_items = [item for item in dialog._items() if not item.isHidden()]
    assert len(visible_items) == 1
    assert visible_items[0].text(1) == "nested/cut_b"
    assert visible_items[0].text(2) == "spectrum"
    assert visible_items[0].toolTip(0) == "/nested/cut_b"


@pytest.mark.parametrize("tree", [False, True])
def test_picker_and_replay_use_the_same_positions(qtbot, tree, monkeypatch) -> None:
    first = xr.Dataset(
        {
            "skip": xr.DataArray(0),
            "line": xr.DataArray(np.arange(3.0), dims="x"),
            "image": xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("y", "x")),
            "high": xr.DataArray(
                np.zeros((1, 2, 3, 1, 4)), dims=("u", "y", "x", "v", "z")
            ),
        }
    )
    second = xr.Dataset({"image": first.image + 10})
    source = xr.DataTree.from_dict({"/a": first, "/b": second}) if tree else first
    prepared = imagetool_viewer_state._parse_input_data(source)
    dialog = _SelectDataArraysDialog(None, prepared)
    qtbot.addWidget(dialog)
    selected = dialog.selected_dataarrays()
    expected = [first.line, first.image, first.high]
    if tree:
        expected.append(second.image)
    visited = []
    variables = imagetool_load_source._selectable_file_variables

    def record_variables(data):
        for array, selection in variables(data):
            visited.append(array)
            yield array, selection

    monkeypatch.setattr(
        imagetool_load_source, "_selectable_file_variables", record_variables
    )
    for index, (item, array) in enumerate(zip(selected, expected, strict=True)):
        assert item is prepared[index]
        xr.testing.assert_identical(item.data, array)
        actual, selection = imagetool_load_source._select_loaded_file_data(
            source, FileDataSelection(kind="parsed_index", value=index)
        )
        assert selection == item.selection
        assert actual is visited[-1]
        xr.testing.assert_identical(actual, array)
    with pytest.raises(IndexError, match="out of range"):
        imagetool_load_source._select_loaded_file_data(
            source, FileDataSelection(kind="parsed_index", value=len(expected))
        )


def test_parse_input_data_records_dataset_and_datatree_selectors() -> None:
    image = xr.DataArray(np.ones((2, 3)), dims=("x", "y"), name="image")
    ds = xr.Dataset({"image": image})
    tree = xr.DataTree.from_dict({"diag": xr.Dataset({"image": image})})

    dataset_parsed = imagetool_viewer_state._parse_input_data(ds)
    datatree_parsed = imagetool_viewer_state._parse_input_data(tree)

    assert dataset_parsed[0].selection == FileDataSelection(
        kind="dataset_variable", value="image"
    )
    assert datatree_parsed[0].selection == FileDataSelection(
        kind="datatree_variable", value=("/diag", "image")
    )

    keyed_tree = xr.DataTree.from_dict({"diag": xr.Dataset({1: image.rename(1)})})
    keyed_parsed = imagetool_viewer_state._parse_input_data(keyed_tree)
    assert keyed_parsed[0].selection == FileDataSelection(
        kind="datatree_variable", value=("/diag", 1)
    )


@pytest.mark.parametrize("action", ["select", "cancel", "empty"])
def test_itool_dataset_selection(qtbot, accept_dialog, action) -> None:
    ds = xr.Dataset(
        {
            "first": xr.DataArray(np.zeros((2, 3)), dims=("x", "y")),
            "second": xr.DataArray(
                np.ones((4, 5)),
                dims=("u", "v"),
                coords={"u": np.arange(4), "v": np.arange(5)},
            ),
        }
    )

    def choose(dialog):
        assert isinstance(dialog, _SelectDataArraysDialog)
        if action == "cancel":
            dialog.reject()
            return
        for item in dialog._items():
            dialog._item_checkbox(item).setChecked(
                action == "select" and item.text(1) == "second"
            )
        dialog.accept()

    result = []
    accept_dialog(lambda: result.append(itool(ds, execute=False)), accept_call=choose)
    (win,) = result
    if action != "select":
        assert win is None
        return
    assert isinstance(win, ImageTool)
    qtbot.addWidget(win)
    xr.testing.assert_identical(win.slicer_area.data, ds["second"])


def test_itool_promotes_1d_input(qtbot) -> None:
    data = xr.DataArray(np.arange(5), dims=["x"], coords={"x": np.arange(5)})
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert win.slicer_area.data.dims == ("x", "stack_dim")
    assert win.slicer_area.data.shape == (5, 1)
    xr.testing.assert_identical(
        win.slicer_area.data.squeeze("stack_dim", drop=True), data
    )

    win.close()


def test_profile_open_in_new_window_from_1d_plot(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    profile = win.slicer_area.profiles[0]
    initial_count = len(win.slicer_area._associated_tools_list)
    profile.open_in_new_window()

    qtbot.wait_until(
        lambda: len(win.slicer_area._associated_tools_list) > initial_count,
        timeout=2000,
    )
    new_tool = win.slicer_area._associated_tools_list[-1]
    assert isinstance(new_tool, ImageTool)
    xr.testing.assert_identical(
        new_tool.slicer_area.data.squeeze(drop=True),
        profile.current_data.squeeze(drop=True),
    )

    new_tool.close()
    win.close()


def test_itool_singleton_dimension(qtbot) -> None:
    data = xr.DataArray(
        np.arange(5, dtype=float).reshape((1, 5)),
        dims=["x", "y"],
        coords={"x": [0.0], "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert win.slicer_area.data.shape == (1, 5)
    assert win.slicer_area.data.dims == ("x", "y")
    assert win.array_slicer._obj.shape == (1, 5)
    np.testing.assert_array_equal(win.array_slicer.incs, (1.0, 1.0))
    xr.testing.assert_identical(win.slicer_area.data, data)
    source, selected = win.slicer_area.main_image._tool_selection(squeeze=True)
    xr.testing.assert_identical(selected, data.squeeze())
    xr.testing.assert_identical(source.apply(data), selected)

    win.close()


def test_itool_squeezes_high_dim_input(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 1, 5, 1, 1)),
        dims=["a", "b", "c", "d", "e"],
        coords={
            "a": np.arange(5),
            "b": [0],
            "c": np.arange(5),
            "d": [0],
            "e": [0],
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert win.slicer_area.data.shape == (5, 5)
    assert win.slicer_area.data.dims == ("a", "c")
    np.testing.assert_array_equal(win.slicer_area.data.values, data.squeeze().values)

    win.slicer_area.transpose_main_image()
    expected = data.squeeze().T
    image = win.slicer_area.main_image
    xr.testing.assert_identical(image.make_tool_source_spec().apply(data), expected)
    for code in (
        image.get_selection_code(),
        win.array_slicer.qsel_code(0, (0, 1)),
        win.array_slicer.isel_code(0, (0, 1)),
    ):
        xr.testing.assert_identical(_exec_data_fragment(data, code), expected)

    win.close()


def test_itool_keeps_four_dimensional_singleton_input(qtbot) -> None:
    data = xr.DataArray(
        np.arange(15, dtype=float).reshape((1, 3, 1, 5)),
        dims=("scan", "pol", "delay", "eV"),
        coords={
            "scan": [0.0],
            "pol": np.arange(3, dtype=float),
            "delay": [1.0],
            "eV": np.arange(5, dtype=float),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert win.slicer_area.data.shape == data.shape
    assert win.slicer_area.data.dims == data.dims
    xr.testing.assert_identical(win.slicer_area.data, data)

    win.close()


def test_itool_ds(qtbot, monkeypatch) -> None:
    data = xr.Dataset(
        {
            "data1d": xr.DataArray(np.arange(5), dims=["x"]),
            "a": xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"]),
            "b": xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"]),
        }
    )
    monkeypatch.setattr(
        itool_mod,
        "_select_input_dataarrays",
        lambda _data: tuple(imagetool_viewer_state._parse_input_data(_data)),
    )
    wins = itool(data, execute=False, link=True)
    assert isinstance(wins, list)
    assert len(wins) == 3

    for win in wins:
        qtbot.addWidget(win)

    with qtbot.waitExposed(wins[0]):
        wins[0].show()
    with qtbot.waitExposed(wins[1]):
        wins[1].show()
    with qtbot.waitExposed(wins[2]):
        wins[2].show()

    assert [w.windowTitle() for w in wins] == ["data1d", "a", "b"]

    data1d_out = wins[0].slicer_area.data.squeeze("stack_dim", drop=True)
    assert data1d_out.name == "data1d"
    assert data1d_out.dims == ("x",)
    np.testing.assert_array_equal(data1d_out.values, data.data1d.values)

    # Check if properly linked
    assert (
        wins[0].slicer_area._linking_proxy
        == wins[1].slicer_area._linking_proxy
        == wins[2].slicer_area._linking_proxy
    )
    assert wins[0].slicer_area.linked_slicers == weakref.WeakSet(
        [wins[1].slicer_area, wins[2].slicer_area]
    )

    for win in wins:
        win.slicer_area.unlink()
        win.close()


def _linked_pair(qtbot):
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    wins = itool([data, data], execute=False, link=True)
    assert isinstance(wins, list)
    assert len(wins) == 2
    for win in wins:
        qtbot.addWidget(win)
    return typing.cast("list[ImageTool]", wins)


def _linked_pair_with_different_x_grids(qtbot):
    source = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    target = xr.DataArray(
        np.arange(45).reshape((9, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.linspace(0.0, 4.0, 9), "y": np.arange(5, dtype=float)},
    )
    wins = itool([source, target], execute=False, link=True)
    assert isinstance(wins, list)
    assert len(wins) == 2
    for win in wins:
        qtbot.addWidget(win)
    return typing.cast("list[ImageTool]", wins)


def _splitter_proportions(area) -> list[list[float]]:
    proportions: list[list[float]] = []
    for sizes in area.splitter_sizes:
        total = sum(sizes)
        proportions.append(
            [size / total for size in sizes] if total else [0.0] * len(sizes)
        )
    return proportions


def _realized_splitter_proportions(area) -> list[list[float]]:
    proportions: list[list[float]] = []
    for splitter in area._splitters:
        sizes = splitter.sizes()
        total = sum(sizes)
        proportions.append(
            [size / total for size in sizes] if total else [0.0] * len(sizes)
        )
    return proportions


def _apply_constrained_splitter_geometry(qtbot, area, splitter_index: int = 0) -> None:
    """Force Qt geometry away from the canonical layout without changing it."""
    canonical_proportions = _splitter_proportions(area)[splitter_index]
    constrained_layout = copy.deepcopy(area.splitter_sizes)
    constrained_layout[splitter_index] = (
        [1, 1000] if canonical_proportions[0] >= 0.5 else [1000, 1]
    )
    area._apply_splitter_sizes(constrained_layout)
    qtbot.wait_until(
        lambda: (
            not np.allclose(
                _realized_splitter_proportions(area)[splitter_index],
                _splitter_proportions(area)[splitter_index],
                rtol=0.0,
                atol=0.05,
            )
        )
    )


def test_window_initial_size_is_a_hint(qtbot) -> None:
    class ResizeTrackingImageTool(ImageTool):
        def resize(self, *args: typing.Any) -> None:
            self.resize_calls = (*getattr(self, "resize_calls", ()), args)
            super().resize(*args)

    win = ResizeTrackingImageTool(
        xr.DataArray(np.arange(25).reshape((5, 5)), dims=("x", "y"))
    )
    qtbot.addWidget(win)

    assert getattr(win, "resize_calls", ()) == ()
    assert win.sizeHint() == QtCore.QSize(720, 720)


def test_window_resize_preserves_splitter_layout_without_reapplying_sizes(
    qtbot, monkeypatch
) -> None:
    win = ImageTool(
        xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=("x", "y"))
    )
    qtbot.addWidget(win)
    win.resize(600, 700)
    with qtbot.waitExposed(win):
        win.show()

    area = win.slicer_area
    requested_layout = copy.deepcopy(area.splitter_sizes)
    requested_layout[0] = [300, 100]
    area.splitter_sizes = requested_layout
    initial_proportions = _realized_splitter_proportions(area)
    previous_total = sum(area._splitters[0].sizes())
    apply_calls: list[list[list[int]]] = []
    monkeypatch.setattr(
        area,
        "_apply_splitter_sizes",
        lambda sizes: apply_calls.append(copy.deepcopy(sizes)),
    )

    win.resize(900, 900)
    qtbot.wait_until(lambda: sum(area._splitters[0].sizes()) != previous_total)

    assert apply_calls == []
    for actual, expected in zip(
        _realized_splitter_proportions(area), initial_proportions, strict=True
    ):
        np.testing.assert_allclose(actual, expected, atol=0.03)
    win.close()


@pytest.mark.parametrize("opaque_resize", [True, False])
def test_linked_manual_splitter_move_undo_redo(qtbot, opaque_resize: bool) -> None:
    win0, win1 = _linked_pair(qtbot)
    win0.resize(480, 520)
    win1.resize(760, 650)
    for win in (win0, win1):
        with qtbot.waitExposed(win):
            win.show()
        win.slicer_area.flush_history()

    initial_proportions = [
        _realized_splitter_proportions(win.slicer_area) for win in (win0, win1)
    ]
    splitter = win0.slicer_area._splitters[0]
    splitter.setOpaqueResize(opaque_resize)
    handle = splitter.handle(1)
    center = handle.rect().center()
    QtTest.QTest.mousePress(handle, QtCore.Qt.MouseButton.LeftButton, pos=center)
    for offset in (10, 20, 30, 40):
        QtTest.QTest.mouseMove(handle, center + QtCore.QPoint(0, offset), delay=1)
    QtTest.QTest.mouseRelease(
        handle,
        QtCore.Qt.MouseButton.LeftButton,
        pos=center + QtCore.QPoint(0, 40),
    )
    qtbot.wait_until(lambda: not win0.slicer_area._splitter_move_active)

    for win in (win0, win1):
        assert len(win.slicer_area._prev_states) == 1
        assert all(
            path and path[0] == "splitter_sizes"
            for path in win.slicer_area._prev_states[-1].changed_paths
        )
        assert {path[1] for path in win.slicer_area._prev_states[-1].changed_paths} == {
            0
        }
    assert (
        win0.slicer_area._prev_states[-1].transaction_id
        == win1.slicer_area._prev_states[-1].transaction_id
    )
    moved_proportions = [
        _realized_splitter_proportions(win.slicer_area) for win in (win0, win1)
    ]
    for source, target in zip(moved_proportions[0], moved_proportions[1], strict=True):
        np.testing.assert_allclose(source, target, atol=0.03)

    previous_total = sum(win1.slicer_area._splitters[0].sizes())
    win1.resize(760, 850)
    qtbot.wait_until(
        lambda: sum(win1.slicer_area._splitters[0].sizes()) != previous_total
    )
    for actual, expected in zip(
        _realized_splitter_proportions(win1.slicer_area),
        moved_proportions[1],
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, atol=0.03)

    win0.slicer_area.undo()
    for actual, expected in zip(
        (win0.slicer_area, win1.slicer_area),
        initial_proportions,
        strict=True,
    ):
        for source, target in zip(
            _realized_splitter_proportions(actual), expected, strict=True
        ):
            np.testing.assert_allclose(source, target, atol=0.03)

    win0.slicer_area.redo()
    for actual, expected in zip(
        (win0.slicer_area, win1.slicer_area),
        moved_proportions,
        strict=True,
    ):
        for source, target in zip(
            _realized_splitter_proportions(actual), expected, strict=True
        ):
            np.testing.assert_allclose(source, target, atol=0.03)

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_splitter_history_survives_constrained_peer_geometry(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)
    win0.resize(600, 700)
    win1.resize(900, 900)
    for win in (win0, win1):
        with qtbot.waitExposed(win):
            win.show()
        win.slicer_area.flush_history()

    initial_layouts = [
        copy.deepcopy(win.slicer_area.splitter_sizes) for win in (win0, win1)
    ]
    splitter = win0.slicer_area._splitters[0]
    handle = splitter.handle(1)
    center = handle.rect().center()
    QtTest.QTest.mousePress(handle, QtCore.Qt.MouseButton.LeftButton, pos=center)
    QtTest.QTest.mouseMove(handle, center + QtCore.QPoint(0, 40), delay=1)
    QtTest.QTest.mouseRelease(
        handle,
        QtCore.Qt.MouseButton.LeftButton,
        pos=center + QtCore.QPoint(0, 40),
    )
    qtbot.wait_until(lambda: not win0.slicer_area._splitter_move_active)
    moved_layouts = [
        copy.deepcopy(win.slicer_area.splitter_sizes) for win in (win0, win1)
    ]

    _apply_constrained_splitter_geometry(qtbot, win1.slicer_area)

    win0.slicer_area.undo()

    assert win0.slicer_area.splitter_sizes == initial_layouts[0]
    assert win1.slicer_area.splitter_sizes == initial_layouts[1]
    assert win1.slicer_area.redoable

    qtbot.wait_until(
        lambda: np.allclose(
            _realized_splitter_proportions(win1.slicer_area)[0],
            _splitter_proportions(win1.slicer_area)[0],
            rtol=0.0,
            atol=0.03,
        )
    )

    win0.slicer_area.redo()

    assert win0.slicer_area.splitter_sizes == moved_layouts[0]
    assert win1.slicer_area.splitter_sizes == moved_layouts[1]

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_splitter_fallback_history_preserves_other_rows(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)
    source = win0.slicer_area
    target = win1.slicer_area
    for area in (source, target):
        area.flush_history()

    initial_layout = copy.deepcopy(source.splitter_sizes)
    moved_layout = copy.deepcopy(initial_layout)
    moved_layout[0] = list(reversed(moved_layout[0]))
    source._set_linked_splitter_sizes(moved_layout, source.data.ndim)

    # Simulate a linked workspace peer materialized after the original gesture:
    # its state is synchronized, but it has no matching history transaction.
    target.flush_history()
    target_layout = copy.deepcopy(target.splitter_sizes)
    target_layout[1] = list(reversed(target_layout[1]))
    target.splitter_sizes = target_layout

    source.undo()
    assert target.splitter_sizes[0] == initial_layout[0]
    assert target.splitter_sizes[1] == target_layout[1]

    target._next_states.clear()
    source.redo()
    assert target.splitter_sizes[0] == moved_layout[0]
    assert target.splitter_sizes[1] == target_layout[1]

    source.unlink()
    win0.close()
    win1.close()


def test_splitter_click_does_not_replace_constrained_layout(qtbot) -> None:
    win = ImageTool(
        xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=("x", "y"))
    )
    qtbot.addWidget(win)
    win.resize(900, 900)
    with qtbot.waitExposed(win):
        win.show()

    area = win.slicer_area
    requested_layout = copy.deepcopy(area.splitter_sizes)
    _apply_constrained_splitter_geometry(qtbot, area)
    area.flush_history()

    handle = area._splitters[0].handle(1)
    center = handle.rect().center()
    QtTest.QTest.mousePress(handle, QtCore.Qt.MouseButton.LeftButton, pos=center)
    QtTest.QTest.mouseRelease(handle, QtCore.Qt.MouseButton.LeftButton, pos=center)
    qtbot.wait_until(lambda: not area._splitter_move_active)

    assert area.splitter_sizes == requested_layout
    assert not area.undoable
    win.close()


def test_splitter_mouse_ungrab_finishes_move(qtbot) -> None:
    win = ImageTool(
        xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=("x", "y"))
    )
    qtbot.addWidget(win)
    win.resize(900, 900)
    with qtbot.waitExposed(win):
        win.show()

    area = win.slicer_area
    initial_layout = copy.deepcopy(area.splitter_sizes)
    area.flush_history()
    splitter = area._splitters[0]
    handle = splitter.handle(1)
    center = handle.rect().center()
    start_position = splitter.sizes()[0]

    QtTest.QTest.mousePress(handle, QtCore.Qt.MouseButton.LeftButton, pos=center)
    splitter.moveSplitter(start_position + 40, 1)
    QtWidgets.QApplication.sendEvent(
        handle, QtCore.QEvent(QtCore.QEvent.Type.UngrabMouse)
    )
    qtbot.wait_until(lambda: not area._splitter_move_active)

    assert not area._history_group_active
    assert len(area._prev_states) == 1
    assert all(
        path and path[0] == "splitter_sizes"
        for path in area._prev_states[-1].changed_paths
    )
    moved_layout = copy.deepcopy(area.splitter_sizes)
    assert moved_layout != initial_layout

    area.undo()
    assert area.splitter_sizes == initial_layout
    area.redo()
    assert area.splitter_sizes == moved_layout

    QtTest.QTest.mouseRelease(handle, QtCore.Qt.MouseButton.LeftButton, pos=center)
    win.close()


def test_splitter_no_net_drag_does_not_replace_constrained_layout(qtbot) -> None:
    win = ImageTool(
        xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=("x", "y"))
    )
    qtbot.addWidget(win)
    win.resize(900, 900)
    with qtbot.waitExposed(win):
        win.show()

    area = win.slicer_area
    requested_layout = copy.deepcopy(area.splitter_sizes)
    _apply_constrained_splitter_geometry(qtbot, area)
    area.flush_history()

    splitter = area._splitters[0]
    handle = splitter.handle(1)
    center = handle.rect().center()
    start_position = splitter.sizes()[0]
    QtTest.QTest.mousePress(handle, QtCore.Qt.MouseButton.LeftButton, pos=center)
    splitter.moveSplitter(start_position + 20, 1)
    splitter.moveSplitter(start_position, 1)
    QtTest.QTest.mouseRelease(handle, QtCore.Qt.MouseButton.LeftButton, pos=center)
    qtbot.wait_until(lambda: not area._splitter_move_active)

    assert area.splitter_sizes == requested_layout
    assert not area.undoable
    win.close()


def test_discarded_history_group_cancels_splitter_commit(qtbot) -> None:
    win = ImageTool(
        xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=("x", "y"))
    )
    qtbot.addWidget(win)
    win.resize(900, 900)
    with qtbot.waitExposed(win):
        win.show()

    area = win.slicer_area
    requested_layout = copy.deepcopy(area.splitter_sizes)
    area.flush_history()
    splitter = area._splitters[0]
    handle = splitter.handle(1)
    center = handle.rect().center()
    start_position = splitter.sizes()[0]

    QtTest.QTest.mousePress(handle, QtCore.Qt.MouseButton.LeftButton, pos=center)
    splitter.moveSplitter(start_position + 40, 1)
    QtTest.QTest.mouseRelease(handle, QtCore.Qt.MouseButton.LeftButton, pos=center)
    win.close()
    qtbot.wait_until(lambda: not area._splitter_move_active)

    assert area.splitter_sizes == requested_layout
    assert not area.undoable

    win.resize(760, 760)
    with qtbot.waitExposed(win):
        win.show()
    qtbot.wait_until(
        lambda: np.allclose(
            _realized_splitter_proportions(area)[0],
            _splitter_proportions(area)[0],
            rtol=0.0,
            atol=0.03,
        )
    )
    win.close()


def test_splitter_finish_ignores_stale_release_and_cleans_uninitialized_move(
    qtbot,
) -> None:
    win = ImageTool(
        xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=("x", "y"))
    )
    qtbot.addWidget(win)
    win.resize(900, 900)
    with qtbot.waitExposed(win):
        win.show()

    area = win.slicer_area
    area._finish_splitter_move()
    area._begin_splitter_move(0)
    stale_generation = area._splitter_move_generation
    area._begin_splitter_move(0)

    area._finish_splitter_move(stale_generation)
    assert area._splitter_move_active

    area._finish_splitter_move()
    assert not area._splitter_move_active

    area._splitter_layout = None
    area._pending_splitter_sizes = None
    splitter = area._splitters[0]
    area._begin_splitter_move(0)
    splitter.moveSplitter(splitter.sizes()[0] + 20, 1)
    area._discard_pending_history_entry()

    area._finish_splitter_move()

    assert not area._splitter_move_active
    assert area._splitter_move_indices == ()
    assert area._splitter_move_start_sizes is None
    win.close()


def test_splitter_event_filter_ignores_unrelated_and_non_left_events(qtbot) -> None:
    win = ImageTool(
        xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=("x", "y"))
    )
    qtbot.addWidget(win)
    with qtbot.waitExposed(win):
        win.show()

    area = win.slicer_area
    assert not area.eventFilter(None, None)
    handle = area._splitters[0].handle(1)
    center = handle.rect().center()

    QtTest.QTest.mousePress(handle, QtCore.Qt.MouseButton.RightButton, pos=center)
    assert not area._splitter_move_active
    QtTest.QTest.mouseRelease(handle, QtCore.Qt.MouseButton.RightButton, pos=center)
    win.close()


def test_linked_splitters_skip_incompatible_dimensions(qtbot) -> None:
    data2d = xr.DataArray(np.zeros((5, 5)), dims=("x", "y"))
    data3d = xr.DataArray(np.zeros((5, 5, 5)), dims=("x", "y", "z"))
    wins = itool([data2d, data3d], execute=False, link=True)
    assert isinstance(wins, list)
    win2d, win3d = wins
    for win in wins:
        qtbot.addWidget(win)
        win.slicer_area.flush_history()

    original_sizes = win3d.slicer_area.splitter_sizes
    with win3d.slicer_area.link_sync_suppressed():
        win3d.slicer_area._set_linked_splitter_sizes(
            win2d.slicer_area.splitter_sizes, 2
        )
    win2d.slicer_area._set_linked_splitter_sizes(
        [[300, 100], *win2d.slicer_area.splitter_sizes[1:]], 2
    )

    assert win3d.slicer_area.splitter_sizes == original_sizes
    assert not win3d.slicer_area.undoable

    win2d.slicer_area.undo()
    assert win3d.slicer_area.splitter_sizes == original_sizes

    win2d.slicer_area.unlink()
    win2d.close()
    win3d.close()


def test_splitter_layout_helpers_skip_incompatible_targets(qtbot) -> None:
    win2d = ImageTool(xr.DataArray(np.zeros((5, 5)), dims=("x", "y")))
    win3d = ImageTool(xr.DataArray(np.zeros((5, 5, 5)), dims=("x", "y", "z")))
    for win in (win2d, win3d):
        qtbot.addWidget(win)
        with qtbot.waitExposed(win):
            win.show()
        win.slicer_area.flush_history()

    area2d = win2d.slicer_area
    area3d = win3d.slicer_area
    area2d._pending_splitter_sizes = None
    area2d._splitter_layout = None
    realized_layout = [splitter.sizes() for splitter in area2d._splitters]
    assert area2d.splitter_sizes == realized_layout
    assert area2d._capture_splitter_layout((0,)) == realized_layout

    requested_layout = copy.deepcopy(realized_layout)
    requested_layout[0] = list(reversed(requested_layout[0]))
    incompatible_layout = copy.deepcopy(area3d.splitter_sizes)
    imagetool_viewer_linking.apply_splitter_layout(
        (area2d, area3d),
        requested_layout,
        area2d.data.ndim,
    )

    assert area2d.splitter_sizes == requested_layout
    assert area3d.splitter_sizes == incompatible_layout
    assert not area2d.undoable
    assert not area3d.undoable

    proxy = imagetool_viewer_linking.SlicerLinkProxy(
        area2d,
        align_splitters=False,
    )
    with pytest.raises(ValueError, match="Source is not linked"):
        proxy.align_splitter_sizes(area3d)
    proxy.unlink_all()
    win2d.close()
    win3d.close()


def test_incrementally_linked_splitters_align_to_existing_layout(qtbot) -> None:
    data = xr.DataArray(np.zeros((5, 5)), dims=("x", "y"))
    source = ImageTool(data)
    target = ImageTool(data)
    for win in (source, target):
        qtbot.addWidget(win)

    source_layout = source.slicer_area.splitter_sizes
    source_layout[0] = [300, 100]
    source.slicer_area.splitter_sizes = source_layout
    target_layout = target.slicer_area.splitter_sizes
    target_layout[0] = [100, 300]
    target.slicer_area.splitter_sizes = target_layout
    for win in (source, target):
        win.slicer_area.flush_history()

    proxy = imagetool_viewer_linking.SlicerLinkProxy(source.slicer_area)
    target.slicer_area.link(proxy)

    assert target.slicer_area.splitter_sizes == source.slicer_area.splitter_sizes
    assert not source.slicer_area.undoable
    assert not target.slicer_area.undoable

    proxy.unlink_all()
    source.close()
    target.close()


def test_link_alignment_is_neutral_to_pending_history(qtbot) -> None:
    data = xr.DataArray(np.zeros((5, 5)), dims=("x", "y"))
    source = ImageTool(data)
    target = ImageTool(data)
    for win in (source, target):
        qtbot.addWidget(win)

    source_layout = source.slicer_area.splitter_sizes
    source_layout[0] = [300, 100]
    source.slicer_area.splitter_sizes = source_layout
    target_layout = target.slicer_area.splitter_sizes
    target_layout[0] = [100, 300]
    target.slicer_area.splitter_sizes = target_layout
    for win in (source, target):
        win.slicer_area.flush_history()

    target_area = target.slicer_area
    initial_index = target_area.current_indices[0]
    target_area.begin_history_group(None)
    target_area.set_index(0, initial_index + 1)

    proxy = imagetool_viewer_linking.SlicerLinkProxy(
        source.slicer_area,
        target_area,
    )
    target_area.end_history_group()

    assert target_area.splitter_sizes == source.slicer_area.splitter_sizes
    entry = target_area._prev_states[-1]
    assert entry.changed_paths
    assert all(path[0] != "splitter_sizes" for path in entry.changed_paths)

    target_area.undo()
    assert target_area.current_indices[0] == initial_index
    assert target_area.splitter_sizes == source.slicer_area.splitter_sizes

    proxy.unlink_all()
    source.close()
    target.close()


def test_linked_swap_axes_skips_targets_without_swapped_dimensions(qtbot) -> None:
    data2d = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    data1d = data2d.isel(y=0, drop=True)
    wins = itool([data2d, data1d], execute=False, link=True)
    assert isinstance(wins, list)
    assert len(wins) == 2
    for win in wins:
        qtbot.addWidget(win)
    target_dims = wins[1].slicer_area.data.dims
    target_indices = list(wins[1].slicer_area.array_slicer.get_indices(0))
    refreshed_axes: list[tuple[int, ...] | None] = []
    wins[1].slicer_area.sigIndexChanged.connect(
        lambda _cursor, axes: refreshed_axes.append(axes)
    )

    wins[0].slicer_area.set_index(1, 2)

    assert wins[1].slicer_area.array_slicer.get_indices(0) == target_indices
    wins[0].slicer_area.refresh_current((1,))
    assert refreshed_axes == []
    wins[0].slicer_area.refresh_current((0, 1))
    assert refreshed_axes == [(0,)]

    wins[0].slicer_area.manual_limits = {"x": [0.0, 2.0], "y": [1.0, 3.0]}
    wins[0].slicer_area.propagate_limit_change(wins[0].slicer_area.main_image)

    assert wins[1].slicer_area.manual_limits == {"x": [0.0, 2.0]}
    target_slice = wins[1].slicer_area.make_slice_dict()
    assert set(target_slice) == {"x"}
    assert target_slice["x"].start == 0
    assert target_slice["x"].stop == 2

    wins[0].slicer_area.swap_axes(0, 1)

    assert wins[0].slicer_area.data.dims == ("y", "x")
    assert wins[1].slicer_area.data.dims == target_dims
    assert len(wins[1].slicer_area.array_slicer.get_bins(0)) == len(target_dims)

    for win in wins:
        win.close()


def test_linked_axis_arguments_follow_dimension_names(qtbot) -> None:
    data = xr.DataArray(
        np.arange(60).reshape((3, 4, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={
            "x": np.arange(3, dtype=float),
            "y": np.arange(4, dtype=float),
            "z": np.arange(5, dtype=float),
        },
    )
    wins = itool([data, data.transpose("z", "y", "x")], execute=False, link=True)
    assert isinstance(wins, list)
    assert len(wins) == 2
    for win in wins:
        qtbot.addWidget(win)

    wins[0].slicer_area.set_index(0, 2)

    target_area = wins[1].slicer_area
    target_x_axis = target_area.data.dims.index("x")
    assert target_area.array_slicer.get_indices(0)[target_x_axis] == 2

    wins[0].slicer_area.swap_axes(0, 1)

    assert wins[0].slicer_area.data.dims == ("y", "x", "z")
    assert target_area.data.dims == ("z", "x", "y")

    for win in wins:
        win.close()


def test_linked_bin_widths_follow_target_spacing_and_size(qtbot) -> None:
    data = xr.DataArray(
        np.arange(35.0).reshape(7, 5),
        dims=("x", "y"),
        coords={"x": np.arange(-3.0, 4.0), "y": np.arange(-2.0, 3.0)},
    )
    peer = data.T.assign_coords(x=10 * data.x, y=-0.5 * data.y)
    wins = itool([data, peer], execute=False, link=True, manager=False)
    for win in wins:
        qtbot.addWidget(win)
    source = wins[0].slicer_area
    target = wins[1].slicer_area.array_slicer
    source.add_cursor()

    # Two source samples span four samples on the reversed y axis.
    source.set_bin(axis=1, value=2)
    assert target.get_bins(0) == [1, 1]
    assert target.get_bins(1) == [4, 1]
    assert target.point_value(1) == peer.isel(y=slice(0, 4), x=3).mean().item()

    # The coarse x axis needs at least one sample. The y axis has only five.
    target.set_bin(0, 1, 3)
    source.set_bin_all(axis=0, value=2)
    source.set_bin_all(axis=1, value=3)
    for cursor in range(2):
        assert target.get_bins(cursor) == [5, 1]
        assert target.point_value(cursor) == peer.isel(x=3).mean().item()

    # Cursor steps still have a direction and can round to zero.
    source.step_index(axis=1, value=1)
    source.step_index_all(axis=0, value=1)
    assert target.get_indices(0) == [2, 3]
    assert target.get_indices(1) == [0, 3]

    for win in wins:
        win.close()


def test_manual_limits_ignore_dimensions_missing_from_data(qtbot) -> None:
    data = xr.DataArray(
        np.arange(5).astype(float),
        dims=["x"],
        coords={"x": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    area = win.slicer_area

    area.set_manual_limits({"x": [0.0, 2.0], "missing": [1.0, 3.0]})

    assert area.manual_limits == {"x": [0.0, 2.0]}

    area.manual_limits["missing"] = [1.0, 3.0]
    slice_dict = area.make_slice_dict()

    assert set(slice_dict) == {"x"}

    win.close()


class _SceneDragEvent:
    def __init__(self, scene_pos: QtCore.QPointF, *, finish: bool = False) -> None:
        self._scene_pos = scene_pos
        self._finish = finish

    def scenePos(self) -> QtCore.QPointF:
        return self._scene_pos

    def isFinish(self) -> bool:
        return self._finish


def _cursor_line_values(image, cursor: int) -> tuple[float, ...]:
    return tuple(line.value() for line in image.cursor_lines[cursor].values())


def _plot_axis_inverted(plot_item, axis: int) -> bool:
    key = "xInverted" if axis == 0 else "yInverted"
    return bool(plot_item.getViewBox().state[key])


def _assert_dimension_inverted(area: ImageSlicerArea, dim: str, inverted: bool) -> None:
    matched = False
    for plot_item in area.axes:
        for axis, axis_dim in enumerate(plot_item.axis_dims_uniform):
            if axis_dim == dim:
                matched = True
                assert _plot_axis_inverted(plot_item, axis) is inverted
    assert matched


def _assert_manual_limits_view_ranges(
    area: ImageSlicerArea, expected_limits: dict[str, list[float]]
) -> None:
    matched_dims: set[str] = set()
    for plot_item in area.axes:
        view_ranges = plot_item.getViewBox().viewRange()
        for axis, axis_dim in enumerate(plot_item.axis_dims_uniform):
            if axis_dim in expected_limits:
                matched_dims.add(axis_dim)
                np.testing.assert_allclose(view_ranges[axis], expected_limits[axis_dim])
    assert matched_dims == set(expected_limits)


def test_axis_inversion_viewbox_shared_undo_redo_and_roundtrip(qtbot) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    area = win.slicer_area

    area.main_image.getViewBox().invertX(True)

    assert area.axis_inversions == {"x": True}
    _assert_dimension_inverted(area, "x", True)
    _assert_dimension_inverted(area, "y", False)
    assert area.undoable

    area.undo()
    assert area.axis_inversions == {}
    _assert_dimension_inverted(area, "x", False)

    area.redo()
    assert area.axis_inversions == {"x": True}
    _assert_dimension_inverted(area, "x", True)

    restored = ImageTool.from_dataset(win.to_dataset())
    qtbot.addWidget(restored)
    assert restored.slicer_area.axis_inversions == {"x": True}
    _assert_dimension_inverted(restored.slicer_area, "x", True)

    restored.close()
    win.close()


def test_axis_inversion_transposed_manual_limits_roundtrip(qtbot) -> None:
    data = xr.DataArray(
        np.arange(125).reshape((5, 5, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={"x": np.arange(5.0), "y": np.arange(5.0), "z": np.arange(5.0)},
    )
    expected_limits = {"x": [1.0, 3.0], "y": [0.0, 2.0], "z": [2.0, 4.0]}
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    win.slicer_area.set_manual_limits(expected_limits)
    win.slicer_area.set_axis_inverted("x", True)
    win.slicer_area.transpose_main_image()
    assert win.slicer_area.data.dims == ("y", "x", "z")

    ds = win.to_dataset()
    saved_state = json.loads(ds.attrs["itool_state"])
    assert saved_state["manual_limits"] == expected_limits

    restored = ImageTool.from_dataset(ds)
    qtbot.addWidget(restored)

    assert restored.slicer_area.data.dims == ("y", "x", "z")
    assert restored.slicer_area.manual_limits == expected_limits
    _assert_manual_limits_view_ranges(restored.slicer_area, expected_limits)
    _assert_dimension_inverted(restored.slicer_area, "x", True)

    restored.close()
    win.close()


def test_axis_inversion_view_menu_toggles_shared_state(qtbot) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    menu = win.mnb.menu_dict["invertAxisMenu"]
    win.mnb._populate_invert_axis_menu()
    actions = {action.data(): action for action in menu.actions()}

    y_action = actions["y"]
    assert y_action.objectName() == "itool_invert_axis_1_action"
    assert y_action.isCheckable()

    y_action.trigger()
    assert win.slicer_area.axis_inversions == {"y": True}
    _assert_dimension_inverted(win.slicer_area, "y", True)

    y_action.trigger()
    assert win.slicer_area.axis_inversions == {}
    _assert_dimension_inverted(win.slicer_area, "y", False)

    win.close()


def test_axis_inversion_legacy_plotitem_state_migrates(qtbot) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    ds = win.to_dataset()
    state = json.loads(ds.attrs["itool_state"])
    state.pop("axis_inversions")
    state["plotitem_states"][0]["vb_x_inverted"] = True
    state["plotitem_states"][2]["vb_y_inverted"] = True
    ds.attrs["itool_state"] = json.dumps(state)

    restored = ImageTool.from_dataset(ds)
    qtbot.addWidget(restored)

    assert restored.slicer_area.axis_inversions == {"x": True, "y": True}
    _assert_dimension_inverted(restored.slicer_area, "x", True)
    _assert_dimension_inverted(restored.slicer_area, "y", True)

    restored.close()
    win.close()


def test_linked_command_option_image_drag_refreshes_linked_cursors(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)
    win0.slicer_area.add_cursor()
    assert win0.slicer_area.n_cursors == 2
    assert win1.slicer_area.n_cursors == 2

    with qtbot.waitExposed(win0):
        win0.show()
    with qtbot.waitExposed(win1):
        win1.show()

    source_image = win0.slicer_area.main_image
    target_image = win1.slicer_area.main_image
    assert _cursor_line_values(target_image, 0) == (2.0, 2.0)
    assert _cursor_line_values(target_image, 1) == (2.0, 2.0)

    scene_pos = source_image.getViewBox().mapViewToScene(QtCore.QPointF(3.0, 1.0))
    source_image.process_drag(
        (
            _SceneDragEvent(scene_pos),
            QtCore.Qt.KeyboardModifier.ControlModifier
            | QtCore.Qt.KeyboardModifier.AltModifier,
        )
    )

    for cursor in range(2):
        qtbot.waitUntil(
            lambda cursor=cursor: np.allclose(
                _cursor_line_values(target_image, cursor), (3.0, 1.0)
            )
        )
        assert win0.array_slicer.get_indices(cursor) == [3, 1]
        assert win1.array_slicer.get_indices(cursor) == [3, 1]

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_snap_command_drag_syncs_only_source_updates(qtbot) -> None:
    win0, win1 = _linked_pair_with_different_x_grids(qtbot)
    win0.array_slicer.snap_to_data = True

    with qtbot.waitExposed(win0):
        win0.show()
    with qtbot.waitExposed(win1):
        win1.show()

    source_image = win0.slicer_area.main_image
    target_image = win1.slicer_area.main_image
    target_emissions = []
    win1.slicer_area.sigIndexChanged.connect(
        lambda cursor, axes: target_emissions.append((cursor, axes))
    )

    scene_pos = source_image.getViewBox().mapViewToScene(QtCore.QPointF(2.2, 2.0))
    source_image.process_drag(
        (_SceneDragEvent(scene_pos), QtCore.Qt.KeyboardModifier.ControlModifier)
    )

    assert win0.array_slicer.get_value(0, 0) == pytest.approx(2.0)
    assert win1.array_slicer.get_value(0, 0) == pytest.approx(2.0)
    assert _cursor_line_values(target_image, 0) == (2.0, 2.0)
    assert target_emissions == []

    scene_pos = source_image.getViewBox().mapViewToScene(QtCore.QPointF(2.6, 2.0))
    source_image.process_drag(
        (_SceneDragEvent(scene_pos), QtCore.Qt.KeyboardModifier.ControlModifier)
    )

    qtbot.waitUntil(
        lambda: np.allclose(_cursor_line_values(target_image, 0), (3.0, 2.0))
    )
    assert win0.array_slicer.get_value(0, 0) == pytest.approx(3.0)
    assert win1.array_slicer.get_value(0, 0) == pytest.approx(3.0)

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_dask_command_drag_defers_point_readout_until_finish(
    qtbot, monkeypatch
) -> None:
    da = pytest.importorskip("dask.array")

    values = np.arange(4 * 5 * 6, dtype=np.float32).reshape((4, 5, 6))
    data = xr.DataArray(
        da.from_array(values, chunks=(2, 5, 3)),
        dims=["x", "y", "z"],
        coords={"x": np.arange(4), "y": np.arange(5), "z": np.arange(6)},
    )
    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)

    with qtbot.waitExposed(win):
        win.show()

    area = win.slicer_area
    profile = area.get_axes(3)
    image_item = area.main_image.slicer_data_items[0]
    image_updates = []
    original_update_data = image_item.update_data

    def _record_image_update(*args) -> None:
        image_updates.append(args)
        original_update_data(*args)

    monkeypatch.setattr(image_item, "update_data", _record_image_update)
    emissions: list[float] = []
    area.sigPointValueChanged.connect(emissions.append)

    scene_pos = profile.getViewBox().mapViewToScene(QtCore.QPointF(3.0, 0.0))
    profile.process_drag(
        (_SceneDragEvent(scene_pos), QtCore.Qt.KeyboardModifier.ControlModifier)
    )

    assert emissions == []
    assert image_updates
    assert area.get_current_index(2) == 3

    finish_pos = profile.getViewBox().mapViewToScene(QtCore.QPointF(4.0, 0.0))
    profile.process_drag(
        (
            _SceneDragEvent(finish_pos, finish=True),
            QtCore.Qt.KeyboardModifier.ControlModifier,
        )
    )

    assert emissions == [
        pytest.approx(
            values[
                area.get_current_index(0),
                area.get_current_index(1),
                area.get_current_index(2),
            ]
        )
    ]
    win.close()


def test_dask_command_drag_same_index_skips_data_refresh(qtbot, monkeypatch) -> None:
    da = pytest.importorskip("dask.array")
    from dask.callbacks import Callback

    values = np.arange(4 * 5 * 6, dtype=np.float32).reshape((4, 5, 6))
    data = xr.DataArray(
        da.from_array(values, chunks=(2, 5, 3)),
        dims=["x", "y", "z"],
        coords={"x": np.arange(4), "y": np.arange(5), "z": np.arange(6)},
    )
    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)

    with qtbot.waitExposed(win):
        win.show()

    area = win.slicer_area
    profile = area.get_axes(3)
    image_item = area.main_image.slicer_data_items[0]
    area.array_slicer.set_index(0, 2, 3, update=False)

    image_updates = []
    monkeypatch.setattr(
        image_item,
        "update_data",
        lambda *args: image_updates.append(args),
    )
    computed_keys: list[object] = []

    scene_pos = profile.getViewBox().mapViewToScene(QtCore.QPointF(3.1, 0.0))
    with Callback(pretask=lambda key, _dsk, _state: computed_keys.append(key)):
        profile.process_drag(
            (_SceneDragEvent(scene_pos), QtCore.Qt.KeyboardModifier.ControlModifier)
        )

    assert computed_keys == []
    assert image_updates == []
    assert area.get_current_index(2) == 3
    assert area.array_slicer.get_value(0, 2, uniform=True) == pytest.approx(3.1)
    assert _cursor_line_values(profile, 0) == (pytest.approx(3.1),)
    win.close()


def test_dask_command_drag_same_binned_window_skips_data_refresh(
    qtbot, monkeypatch
) -> None:
    da = pytest.importorskip("dask.array")
    from dask.callbacks import Callback

    values = np.arange(4 * 5 * 6, dtype=np.float32).reshape((4, 5, 6))
    data = xr.DataArray(
        da.from_array(values, chunks=(2, 5, 3)),
        dims=["x", "y", "z"],
        coords={"x": np.arange(4), "y": np.arange(5), "z": np.arange(6)},
    )
    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)

    with qtbot.waitExposed(win):
        win.show()

    area = win.slicer_area
    profile = area.get_axes(3)
    image_item = area.main_image.slicer_data_items[0]
    area.array_slicer.set_bin(0, 2, 5, update=False)
    area.array_slicer.set_index(0, 2, 0, update=False)

    image_updates = []
    original_update_data = image_item.update_data

    def _record_image_update(*args) -> None:
        image_updates.append(args)
        original_update_data(*args)

    monkeypatch.setattr(image_item, "update_data", _record_image_update)

    scene_pos = profile.getViewBox().mapViewToScene(QtCore.QPointF(1.0, 0.0))
    computed_keys: list[object] = []
    with Callback(pretask=lambda key, _dsk, _state: computed_keys.append(key)):
        profile.process_drag(
            (_SceneDragEvent(scene_pos), QtCore.Qt.KeyboardModifier.ControlModifier)
        )

    assert computed_keys == []
    assert image_updates == []
    assert area.get_current_index(2) == 1

    scene_pos = profile.getViewBox().mapViewToScene(QtCore.QPointF(3.0, 0.0))
    computed_keys.clear()
    with Callback(pretask=lambda key, _dsk, _state: computed_keys.append(key)):
        profile.process_drag(
            (_SceneDragEvent(scene_pos), QtCore.Qt.KeyboardModifier.ControlModifier)
        )

    assert computed_keys
    assert image_updates
    assert area.get_current_index(2) == 3
    win.close()


def test_linked_option_cursor_line_drag_refreshes_linked_cursors(
    qtbot, monkeypatch
) -> None:
    win0, win1 = _linked_pair(qtbot)
    win0.slicer_area.add_cursor()

    with qtbot.waitExposed(win0):
        win0.show()
    with qtbot.waitExposed(win1):
        win1.show()

    monkeypatch.setattr(
        QtWidgets.QApplication,
        "keyboardModifiers",
        staticmethod(lambda: QtCore.Qt.KeyboardModifier.AltModifier),
    )

    source_image = win0.slicer_area.main_image
    target_image = win1.slicer_area.main_image
    axis = source_image.display_axis[0]
    line = source_image.cursor_lines[0][axis]

    source_image.line_drag(line, 4.0, axis)

    for cursor in range(2):
        qtbot.waitUntil(
            lambda cursor=cursor: np.allclose(
                _cursor_line_values(target_image, cursor), (4.0, 2.0)
            )
        )
        assert win0.array_slicer.get_indices(cursor) == [4, 2]
        assert win1.array_slicer.get_indices(cursor) == [4, 2]

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_snap_cursor_line_drag_syncs_only_source_updates(
    qtbot, monkeypatch
) -> None:
    win0, win1 = _linked_pair_with_different_x_grids(qtbot)
    win0.array_slicer.snap_to_data = True

    with qtbot.waitExposed(win0):
        win0.show()
    with qtbot.waitExposed(win1):
        win1.show()

    monkeypatch.setattr(
        QtWidgets.QApplication,
        "keyboardModifiers",
        staticmethod(lambda: QtCore.Qt.KeyboardModifier.NoModifier),
    )

    source_image = win0.slicer_area.main_image
    target_image = win1.slicer_area.main_image
    axis = source_image.display_axis[0]
    line = source_image.cursor_lines[0][axis]
    target_emissions = []
    win1.slicer_area.sigIndexChanged.connect(
        lambda cursor, axes: target_emissions.append((cursor, axes))
    )

    source_image.line_drag(line, 2.2, axis)

    assert win0.array_slicer.get_value(0, axis) == pytest.approx(2.0)
    assert win1.array_slicer.get_value(0, axis) == pytest.approx(2.0)
    assert _cursor_line_values(target_image, 0) == (2.0, 2.0)
    assert target_emissions == []

    source_image.line_drag(line, 2.6, axis)

    qtbot.waitUntil(
        lambda: np.allclose(_cursor_line_values(target_image, 0), (3.0, 2.0))
    )
    assert win0.array_slicer.get_value(0, axis) == pytest.approx(3.0)
    assert win1.array_slicer.get_value(0, axis) == pytest.approx(3.0)

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_cursor_undo_redo_propagates(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.set_index(0, 4)
    assert win0.array_slicer.get_indices(0) == [4, 2]
    assert win1.array_slicer.get_indices(0) == [4, 2]

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(0) == [2, 2]

    win0.slicer_area.redo()
    assert win0.array_slicer.get_indices(0) == [4, 2]
    assert win1.array_slicer.get_indices(0) == [4, 2]

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_axis_inversion_undo_redo_propagates(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.set_axis_inverted("x", True)
    assert win0.slicer_area.axis_inversions == {"x": True}
    assert win1.slicer_area.axis_inversions == {"x": True}
    _assert_dimension_inverted(win0.slicer_area, "x", True)
    _assert_dimension_inverted(win1.slicer_area, "x", True)

    win0.slicer_area.undo()
    assert win0.slicer_area.axis_inversions == {}
    assert win1.slicer_area.axis_inversions == {}
    _assert_dimension_inverted(win0.slicer_area, "x", False)
    _assert_dimension_inverted(win1.slicer_area, "x", False)

    win0.slicer_area.redo()
    assert win0.slicer_area.axis_inversions == {"x": True}
    assert win1.slicer_area.axis_inversions == {"x": True}
    _assert_dimension_inverted(win0.slicer_area, "x", True)
    _assert_dimension_inverted(win1.slicer_area, "x", True)

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_cursor_entry_closes_before_unrecorded_linked_state(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)
    for win in (win0, win1):
        win.slicer_area.set_manual_limits({"x": [1.0, 3.0]})
        win.slicer_area.flush_history()

    win0.slicer_area.set_index(0, 4)
    assert win0.slicer_area._pending_history_entry is None
    assert win1.slicer_area._pending_history_entry is None

    win0.slicer_area.view_all()
    assert win0.slicer_area.manual_limits == {}
    assert win1.slicer_area.manual_limits == {}

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(0) == [2, 2]
    assert win0.slicer_area.manual_limits == {}
    assert win1.slicer_area.manual_limits == {}

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_grouped_cursor_undo_propagates(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)
    control = win0.cursor_controls
    control.update_content()

    control.spin_idx[0].stepBy(1)
    control.spin_idx[0].stepBy(1)
    assert win0.array_slicer.get_indices(0) == [4, 2]
    assert win1.array_slicer.get_indices(0) == [4, 2]

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(0) == [2, 2]

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_remove_current_cursor_undo_propagates(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)
    win0.slicer_area.add_cursor()
    win0.slicer_area.flush_history()
    win1.slicer_area.flush_history()

    win0.slicer_area.remove_current_cursor()
    assert win0.slicer_area.n_cursors == 1
    assert win1.slicer_area.n_cursors == 1
    assert (
        win0.slicer_area._prev_states[-1].transaction_id
        == win1.slicer_area._prev_states[-1].transaction_id
    )

    win0.slicer_area.undo()
    assert win0.slicer_area.n_cursors == 2
    assert win1.slicer_area.n_cursors == 2

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_gamma_undo_redo_propagates(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.set_colormap(gamma=1.4)
    assert win0.slicer_area.colormap_properties["gamma"] == pytest.approx(1.4)
    assert win1.slicer_area.colormap_properties["gamma"] == pytest.approx(1.4)

    win0.slicer_area.undo()
    assert win0.slicer_area.colormap_properties["gamma"] == pytest.approx(0.5)
    assert win1.slicer_area.colormap_properties["gamma"] == pytest.approx(0.5)

    win0.slicer_area.redo()
    assert win0.slicer_area.colormap_properties["gamma"] == pytest.approx(1.4)
    assert win1.slicer_area.colormap_properties["gamma"] == pytest.approx(1.4)

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_grouped_gamma_undo_propagates(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)
    control = win0.colormap_controls

    control.gamma_widget.slider.sliderPressed.emit()
    control.gamma_widget.setValue(1.2)
    control.gamma_widget.setValue(1.4)
    assert win0.slicer_area.colormap_properties["gamma"] == pytest.approx(1.4)
    assert win1.slicer_area.colormap_properties["gamma"] == pytest.approx(1.4)

    win0.slicer_area.undo()
    assert win0.slicer_area.colormap_properties["gamma"] == pytest.approx(0.5)
    assert win1.slicer_area.colormap_properties["gamma"] == pytest.approx(0.5)

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_compound_colormap_undo_propagates(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.set_colormap(gamma=1.2, reverse=True)
    for win in (win0, win1):
        assert win.slicer_area.colormap_properties["gamma"] == pytest.approx(1.2)
        assert win.slicer_area.colormap_properties["reverse"] is True
        assert win.slicer_area.reverse_act.isChecked()
        assert len(win.slicer_area._prev_states) == 1
        assert win.slicer_area._prev_states[-1].changed_paths == frozenset(
            {("color", "gamma"), ("color", "reverse")}
        )

    assert (
        win0.slicer_area._prev_states[-1].transaction_id
        == win1.slicer_area._prev_states[-1].transaction_id
    )

    win0.slicer_area.undo()
    for win in (win0, win1):
        assert win.slicer_area.colormap_properties["gamma"] == pytest.approx(0.5)
        assert win.slicer_area.colormap_properties["reverse"] is False
        assert not win.slicer_area.reverse_act.isChecked()

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_colormap_action_undo_propagates(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.reverse_act.trigger()
    assert win0.slicer_area.colormap_properties["reverse"] is True
    assert win1.slicer_area.colormap_properties["reverse"] is True
    assert win1.slicer_area.reverse_act.isChecked()

    win0.slicer_area.undo()
    assert win0.slicer_area.colormap_properties["reverse"] is False
    assert win1.slicer_area.colormap_properties["reverse"] is False
    assert not win0.slicer_area.reverse_act.isChecked()
    assert not win1.slicer_area.reverse_act.isChecked()

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_controls_visibility_undo_redo_stays_local(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.mnb.action_dict["toggleControlsAct"].trigger()
    assert not win0.controls_visible
    assert win1.controls_visible

    win0.slicer_area.undo()
    assert win0.controls_visible
    assert win1.controls_visible
    assert not win1.slicer_area.redoable

    win0.slicer_area.redo()
    assert not win0.controls_visible
    assert win1.controls_visible
    assert not win1.slicer_area.redoable

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_undo_handles_local_entry_before_linked_entry(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.set_index(0, 4)
    win0.mnb.action_dict["toggleControlsAct"].trigger()

    win0.slicer_area.undo()
    assert win0.controls_visible
    assert win1.controls_visible
    assert win0.array_slicer.get_indices(0) == [4, 2]
    assert win1.array_slicer.get_indices(0) == [4, 2]

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(0) == [2, 2]

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_history_group_splits_linked_then_local_action(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.begin_history_group()
    win0.slicer_area.set_index(0, 4)
    win0.mnb.action_dict["toggleControlsAct"].trigger()
    win0.slicer_area.end_history_group()

    assert [entry.transaction_id for entry in win0.slicer_area._prev_states] == [
        win1.slicer_area._prev_states[-1].transaction_id,
        None,
    ]

    win0.slicer_area.undo()
    assert win0.controls_visible
    assert win0.array_slicer.get_indices(0) == [4, 2]
    assert win1.array_slicer.get_indices(0) == [4, 2]

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(0) == [2, 2]

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_history_group_splits_local_then_linked_action(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.begin_history_group()
    win0.mnb.action_dict["toggleControlsAct"].trigger()
    win0.slicer_area.set_index(0, 4)
    win0.slicer_area.end_history_group()

    assert [entry.transaction_id for entry in win0.slicer_area._prev_states] == [
        None,
        win1.slicer_area._prev_states[-1].transaction_id,
    ]

    win0.slicer_area.undo()
    assert not win0.controls_visible
    assert win0.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(0) == [2, 2]

    win0.slicer_area.undo()
    assert win0.controls_visible
    assert win1.controls_visible

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_history_group_resets_transaction_after_local_split(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.begin_history_group()
    win0.slicer_area.set_index(0, 4)
    win0.mnb.action_dict["toggleControlsAct"].trigger()
    win0.slicer_area.set_index(1, 4)
    win0.slicer_area.end_history_group()

    source_transaction_ids = [
        entry.transaction_id for entry in win0.slicer_area._prev_states
    ]
    assert source_transaction_ids[0] is not None
    assert source_transaction_ids[1] is None
    assert source_transaction_ids[2] is not None
    assert source_transaction_ids[2] != source_transaction_ids[0]
    assert [entry.transaction_id for entry in win1.slicer_area._prev_states] == [
        source_transaction_ids[0],
        source_transaction_ids[2],
    ]

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [4, 2]
    assert win1.array_slicer.get_indices(0) == [4, 2]
    assert not win0.controls_visible

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [4, 2]
    assert win1.array_slicer.get_indices(0) == [4, 2]
    assert win0.controls_visible

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(0) == [2, 2]

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_undo_preserves_non_conflicting_peer_local_change(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.set_index(0, 4)
    win1.mnb.action_dict["toggleControlsAct"].trigger()

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(0) == [2, 2]
    assert win1.controls_visible is False

    win0.slicer_area.redo()
    assert win0.array_slicer.get_indices(0) == [4, 2]
    assert win1.array_slicer.get_indices(0) == [4, 2]
    assert win1.controls_visible is False

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_undo_preserves_non_conflicting_peer_cursor_change(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)
    win0.slicer_area.add_cursor()
    win0.slicer_area.flush_history()
    win1.slicer_area.flush_history()

    win0.slicer_area.set_index(0, 4, cursor=0)
    with win1.slicer_area.link_sync_suppressed():
        win1.slicer_area.set_index(1, 4, cursor=1)

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(1) == [2, 4]

    win1.slicer_area.undo()
    assert win1.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(1) == [2, 2]

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_linked_undo_skips_peer_with_conflicting_local_change(qtbot) -> None:
    win0, win1 = _linked_pair(qtbot)

    win0.slicer_area.set_index(0, 4)
    with win1.slicer_area.link_sync_suppressed():
        win1.slicer_area.set_index(0, 3)

    win0.slicer_area.undo()
    assert win0.array_slicer.get_indices(0) == [2, 2]
    assert win1.array_slicer.get_indices(0) == [3, 2]

    win1.slicer_area.undo()
    assert win1.array_slicer.get_indices(0) == [4, 2]

    win0.slicer_area.unlink()
    win0.close()
    win1.close()


def test_itool_multidimensional(qtbot, move_and_compare_values) -> None:
    win = ImageTool(xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"]))
    qtbot.addWidget(win)

    win.slicer_area.set_data(
        xr.DataArray(np.arange(125).reshape((5, 5, 5)), dims=["x", "y", "z"])
    )
    move_and_compare_values(qtbot, win, [62.0, 37.0, 32.0, 57.0])

    win.slicer_area.set_data(
        xr.DataArray(np.arange(625).reshape((5, 5, 5, 5)), dims=["x", "y", "z", "t"])
    )
    move_and_compare_values(qtbot, win, [312.0, 187.0, 162.0, 287.0])
    # Test aspect ratio lock
    for img in win.slicer_area.images:
        img.toggle_aspect_equal()
    for img in win.slicer_area.images:
        img.toggle_aspect_equal()

    win.close()


def test_value_update(qtbot) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])
    new_vals = -data.values.astype(np.float64)

    win = ImageTool(data)
    qtbot.addWidget(win)
    with qtbot.waitExposed(win):
        win.show()
        win.activateWindow()

    win.slicer_area.update_values(new_vals)
    assert_almost_equal(win.array_slicer.point_value(0), -12.0)
    win.close()


def test_apply_func_preserves_source_data(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )

    win = ImageTool(data)
    qtbot.addWidget(win)
    with qtbot.waitExposed(win):
        win.show()
        win.activateWindow()

    win.slicer_area.apply_func(lambda darr: darr + 1, preview=True)
    xarray.testing.assert_identical(win.slicer_area._data, data)
    xarray.testing.assert_identical(win.slicer_area.data, data + 1)

    win.slicer_area.apply_func(None)
    xarray.testing.assert_identical(win.slicer_area.data, data)
    win.close()


def test_apply_func_rejects_operation_backed_filters(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"x": 1.0})

    win = ImageTool(data)
    qtbot.addWidget(win)

    win.slicer_area.apply_filter_operation(operation)
    expected = win.slicer_area.data.copy(deep=True)
    before = win.slicer_area.displayed_provenance_spec()
    assert before is not None

    with pytest.raises(ValueError, match="apply_filter_operation"):
        win.slicer_area.apply_func(
            lambda darr: darr + 1,
            operation=NormalizeOperation(
                dims=("x",),
                mode="area",
            ),
        )
    with pytest.raises(ValueError, match="preview-only"):
        win.slicer_area.apply_func(lambda darr: darr + 1, preview=False)

    xarray.testing.assert_identical(win.slicer_area.data, expected)
    after = win.slicer_area.displayed_provenance_spec()
    assert after is not None
    assert after.display_code() == before.display_code()

    win.close()


def test_apply_func_preserves_dask_backed_preview(qtbot) -> None:
    da = pytest.importorskip("dask.array")
    from dask.callbacks import Callback

    values = np.arange(25, dtype=np.float32).reshape((5, 5))
    data = xr.DataArray(
        da.from_array(values, chunks=(2, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )

    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)

    computed_keys: list[object] = []
    with Callback(pretask=lambda key, _dsk, _state: computed_keys.append(key)):
        win.slicer_area.apply_func(lambda darr: darr + 1, update=False, preview=True)

    assert computed_keys == []
    assert win.slicer_area.data_chunked
    assert win.slicer_area.data.chunks is not None
    assert win.slicer_area._obj_shares_data_values is False
    xarray.testing.assert_identical(
        win.slicer_area.data.compute(), (data + 1).compute()
    )

    win.slicer_area.apply_func(None, update=False)
    assert win.slicer_area.data_chunked
    assert win.slicer_area.data.chunks == data.chunks
    assert win.slicer_area._obj_shares_data_values is True
    win.close()


def test_apply_func_accepts_transposed_dask_preview_and_updates(qtbot) -> None:
    da = pytest.importorskip("dask.array")

    values = np.arange(20, dtype=np.float32).reshape((4, 5))
    data = xr.DataArray(
        da.from_array(values, chunks=(2, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(4), "y": np.arange(5)},
    )
    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)

    win.slicer_area.apply_func(
        lambda darr: (darr + 1).transpose("y", "x"),
        preview=True,
    )

    assert win.slicer_area.data.dims == data.dims
    assert win.slicer_area.data.chunks is not None
    xarray.testing.assert_identical(
        win.slicer_area.data.compute(), (data + 1).compute()
    )
    xarray.testing.assert_identical(
        win.slicer_area.displayed_data.compute(), data.compute()
    )
    win.close()


def test_apply_func_rejects_mismatched_dask_preview(qtbot) -> None:
    da = pytest.importorskip("dask.array")

    values = np.arange(20, dtype=np.float32).reshape((4, 5))
    data = xr.DataArray(
        da.from_array(values, chunks=(2, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(4), "y": np.arange(5)},
    )
    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)

    with pytest.raises(ValueError, match="dimensions do not match"):
        win.slicer_area.apply_func(
            lambda darr: darr.expand_dims("z"), update=False, preview=True
        )
    with pytest.raises(ValueError, match="dimensions do not match"):
        win.slicer_area.apply_func(
            lambda darr: darr.rename({"x": "z"}), update=False, preview=True
        )
    with pytest.raises(ValueError, match="shape does not match"):
        win.slicer_area.apply_func(
            lambda darr: darr.isel(x=slice(1, None)), update=False, preview=True
        )
    win.close()


def test_eager_preview_from_dask_source_updates_readout(qtbot) -> None:
    da = pytest.importorskip("dask.array")

    source_values = np.arange(20, dtype=np.float32).reshape((4, 5))
    preview_values = source_values + 100.0
    data = xr.DataArray(
        da.from_array(source_values, chunks=(2, 5)),
        dims=["x", "y"],
        coords={"x": np.arange(4), "y": np.arange(5)},
    )
    preview = xr.DataArray(preview_values, dims=data.dims, coords=data.coords)

    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)
    control = win.cursor_controls

    win.slicer_area.apply_func(lambda _darr: preview, preview=True)
    assert win.slicer_area.data_chunked
    assert win.slicer_area.data.chunks is None

    control.update_content()
    win.slicer_area.set_index(0, 3)
    assert control.spin_dat.value() == preview_values[3, 2]
    win.close()


@pytest.mark.parametrize("defer_state_refresh", [False, True])
def test_dask_state_refresh_waits_for_delayed_initial_update(
    qtbot, defer_state_refresh: bool
) -> None:
    from dask.callbacks import Callback

    values = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    data = xr.DataArray(values, dims=("x", "y", "z"))
    reference = ImageTool(data)
    qtbot.addWidget(reference)
    expected_area = reference.slicer_area
    expected_area.add_cursor()
    expected_area.array_slicer.set_indices(0, [1, 2, 3])
    expected_area.array_slicer.set_bins(0, [1, 3, 1])
    expected_area.array_slicer.set_indices(1, [2, 3, 4])
    state = expected_area.state

    win = ImageTool(
        data.chunk({"x": 2, "y": 5, "z": 3}),
        auto_compute=False,
        _in_manager=True,
        _defer_state_refresh=defer_state_refresh,
    )
    qtbot.addWidget(win)
    area = win.slicer_area
    computations: list[None] = []
    bin_updates = []
    point_values: list[float] = []
    area.sigBinChanged.connect(lambda *args: bin_updates.append(args))
    area.sigPointValueChanged.connect(point_values.append)

    with Callback(start=lambda _graph: computations.append(None)):
        area.state = state

    assert bin_updates == [(area.current_cursor, (0, 1, 2))]
    if defer_state_refresh:
        assert computations == []
        assert point_values == []
    else:
        assert computations
        assert point_values

    def assert_display_matches_reference() -> None:
        for actual_axis, expected_axis in zip(
            area._materialized_axes(), expected_area._materialized_axes(), strict=True
        ):
            for actual, expected in zip(
                actual_axis.slicer_data_items,
                expected_axis.slicer_data_items,
                strict=True,
            ):
                assert actual.isVisible() == expected.isVisible()
                if not actual.isVisible():
                    continue
                if actual_axis.is_image:
                    np.testing.assert_array_equal(actual.image, expected.image)
                else:
                    for actual_values, expected_values in zip(
                        actual.getData(), expected.getData(), strict=True
                    ):
                        np.testing.assert_array_equal(actual_values, expected_values)
        assert point_values[-1] == pytest.approx(
            expected_area.array_slicer.point_value(
                expected_area.current_cursor, binned=True
            )
        )

    for tool in (reference, win):
        with qtbot.waitExposed(tool):
            tool.show()

    computations.clear()
    with Callback(start=lambda _graph: computations.append(None)):
        area._update_if_delayed()
        area._update_if_delayed()
    assert computations == [None]
    assert_display_matches_reference()

    # Once initialized, cursor and bin changes must refresh immediately.
    for update in (
        lambda target: target.set_index(2, 2),
        lambda target: target.array_slicer.set_bins(target.current_cursor, [3, 1, 1]),
        lambda target: target.set_current_cursor(0),
    ):
        update(expected_area)
        computations.clear()
        with Callback(start=lambda _graph: computations.append(None)):
            update(area)
        assert computations == [None]
        assert_display_matches_reference()

    computations.clear()
    with Callback(start=lambda _graph: computations.append(None)):
        area.state = state
    assert computations
    reference.close()
    win.close()


def test_dask_refresh_defers_only_while_workspace_write_is_active(
    qtbot,
    monkeypatch,
) -> None:
    da = pytest.importorskip("dask.array")
    data = xr.DataArray(
        da.from_array(np.arange(6, dtype=np.float32).reshape(2, 3), chunks=(1, 3)),
        dims=("x", "y"),
    )
    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)
    area = win.slicer_area
    writing = True
    monkeypatch.setattr(
        "erlab.interactive.imagetool.viewer._workspace_write_in_progress",
        lambda _value: writing,
    )

    area._handle_refresh_dask(0, None)

    assert area._workspace_dask_refresh_scheduled
    assert area._workspace_pending_dask_refresh == (0, None)

    writing = False
    refreshes: list[tuple[int | tuple[int, ...], tuple[int, ...] | None]] = []
    monkeypatch.setattr(
        area,
        "_handle_refresh_dask",
        lambda cursor, axes: refreshes.append((cursor, axes)),
    )
    area._retry_workspace_dask_refresh()

    assert refreshes == [(0, None)]
    area._workspace_pending_dask_refresh = None
    win.close()


def test_dask_refresh_skips_deleted_slicer(qtbot, monkeypatch) -> None:
    da = pytest.importorskip("dask.array")
    data = xr.DataArray(
        da.from_array(np.arange(6, dtype=np.float32).reshape(2, 3), chunks=(1, 3)),
        dims=("x", "y"),
    )
    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)
    area = win.slicer_area
    monkeypatch.setattr(
        "erlab.interactive.imagetool.viewer._workspace_write_in_progress",
        lambda _value: True,
    )
    area._handle_refresh_dask(0, None)
    assert area._workspace_dask_refresh_scheduled
    refreshes = []
    monkeypatch.setattr(
        area, "_handle_refresh_dask", lambda *args: refreshes.append(args)
    )

    win.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(
        None, int(QtCore.QEvent.Type.DeferredDelete.value)
    )
    assert not erlab.interactive.utils.qt_is_valid(area)
    qtbot.wait(150)
    assert refreshes == []


def test_imagetool_keeps_repeatable_xarray_resource_closer(qtbot) -> None:
    close_calls: list[None] = []
    dataset = xr.Dataset(
        {"data": (("x", "y"), np.arange(6, dtype=np.float32).reshape(2, 3))}
    )
    dataset.set_close(lambda: close_calls.append(None))
    data = dataset["data"]
    data.set_close(dataset.close)

    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)

    win.slicer_area._close_data_resource_cache()
    win.slicer_area._close_data_resource_cache()

    assert close_calls == [None, None]
    win.close()
    assert close_calls == [None, None, None]


def test_repeatable_xarray_resource_closer_handles_wrapper_cycles() -> None:
    first = xr.DataArray([1.0])
    second = xr.DataArray([2.0])
    first.set_close(second.close)
    second.set_close(first.close)

    assert imagetool_viewer._repeatable_xarray_resource_closer(first) is None

    second.set_close(None)
    assert callable(imagetool_viewer._repeatable_xarray_resource_closer(first))


def test_imagetool_closes_lazy_input_after_auto_compute(qtbot) -> None:
    da = pytest.importorskip("dask.array")
    close_calls: list[None] = []
    dataset = xr.Dataset(
        {
            "data": (
                ("x", "y"),
                da.from_array(
                    np.arange(6, dtype=np.float32).reshape(2, 3), chunks=(1, 3)
                ),
            )
        }
    )
    dataset.set_close(lambda: close_calls.append(None))
    data = dataset["data"]
    data.set_close(dataset.close)

    win = ImageTool(data, auto_compute=True)
    qtbot.addWidget(win)

    assert win.slicer_area._data.chunks is None
    assert close_calls == [None]
    win.close()


def test_imagetool_rejects_canceled_input_preparation(monkeypatch) -> None:
    monkeypatch.setattr(imagetool_viewer, "_prepare_input_data", lambda *_args: None)

    with pytest.raises(ValueError, match="was canceled"):
        ImageTool(xr.DataArray([1.0]))


def test_set_data_rad2deg_converts_angle_coords(qtbot, tmp_path) -> None:
    data = xr.DataArray(
        np.arange(15, dtype=np.float32).reshape((3, 5)),
        dims=("phi", "eV"),
        coords={
            "phi": np.deg2rad(np.array([0.0, 30.0, 60.0], dtype=np.float32)),
            "eV": np.arange(5, dtype=np.float32),
        },
    )

    win = ImageTool(data)
    qtbot.addWidget(win)
    with qtbot.waitExposed(win):
        win.show()
        win.activateWindow()

    path = tmp_path / "angles.h5"
    data.to_netcdf(path, engine="h5netcdf")
    win.slicer_area.set_data(
        data,
        rad2deg=True,
        file_path=path,
        load_func=(
            xr.load_dataarray,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataarray"),
        ),
    )
    np.testing.assert_allclose(win.slicer_area._data["phi"].values, [0.0, 30.0, 60.0])
    win.slicer_area.reload()
    np.testing.assert_allclose(win.slicer_area._data["phi"].values, [0.0, 30.0, 60.0])
    win.close()


def test_value_update_errors(qtbot) -> None:
    win = ImageTool(xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"]))
    qtbot.addWidget(win)
    with qtbot.waitExposed(win):
        win.show()
        win.activateWindow()

    with pytest.raises(ValueError, match="DataArray dimensions do not match"):
        win.slicer_area.update_values(
            xr.DataArray(np.arange(24).reshape((2, 2, 6)), dims=["x", "y", "z"])
        )
    with pytest.raises(ValueError, match="DataArray dimensions do not match"):
        win.slicer_area.update_values(
            xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "z"])
        )
    with pytest.raises(ValueError, match="DataArray shape does not match"):
        win.slicer_area.update_values(
            xr.DataArray(np.arange(24).reshape((4, 6)), dims=["x", "y"])
        )
    with pytest.raises(ValueError, match=r"^Data shape does not match.*"):
        win.slicer_area.update_values(np.arange(24).reshape((4, 6)))

    win.close()


def test_itool_rotate(qtbot, accept_dialog) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    # Test dialog
    def _set_dialog_params(dialog: RotationDialog) -> None:
        dialog.angle_spin.setValue(60.0)
        dialog.reshape_check.setChecked(True)
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._rotate, pre_call=_set_dialog_params)

    # Check if the data is rotated
    xarray.testing.assert_allclose(
        win.slicer_area._data,
        erlab.analysis.transform.rotate(data, angle=60.0, reshape=True),
    )

    # Test guidelines
    win.slicer_area.set_data(data)
    win.slicer_area.main_image.set_guidelines(3)
    assert win.slicer_area.main_image.is_guidelines_visible

    win.slicer_area.main_image._guidelines_items[0].setAngle(90.0 - 30.0)
    win.slicer_area.main_image._guidelines_items[-1].setPos((3.0, 3.1))

    def _set_dialog_params(dialog: RotationDialog) -> None:
        assert dialog.angle_spin.value() == 30.0
        assert dialog.center_spins[0].value() == 3.0
        assert dialog.center_spins[1].value() == 3.1
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.reshape_check.setChecked(True)
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._rotate, pre_call=_set_dialog_params)

    # Check if the data is rotated
    xarray.testing.assert_allclose(
        win.slicer_area._data,
        erlab.analysis.transform.rotate(
            data, angle=30.0, center=(3.0, 3.1), reshape=True
        ),
    )

    # Test copy button
    assert pyperclip.paste().startswith("era.transform.rotate(data")

    # Transpose should remove guidelines
    win.slicer_area.swap_axes(0, 1)
    qtbot.wait_until(
        lambda: not win.slicer_area.main_image.is_guidelines_visible, timeout=1000
    )

    win.close()


@pytest.mark.parametrize(
    ("keep_colors", "keep_color_limits", "locked"),
    [(True, True, False), (True, True, True), (True, False, True), (False, True, True)],
)
def test_rotation_child_keeps_color_preferences(
    qtbot, accept_dialog, monkeypatch, keep_colors, keep_color_limits, locked
) -> None:
    values = np.arange(100, dtype=np.float32).reshape(10, 10)
    values[0, 0] = -1.0e6
    values[-1, -1] = 1.0e6
    data = xr.DataArray(
        values,
        dims=("x", "y"),
        coords={"x": np.arange(10) - 4.5, "y": np.arange(10) - 4.5},
        name="scan",
    )
    original = data.copy(deep=True)
    win = itool(data, execute=False, manager=False)
    qtbot.addWidget(win)
    area = win.slicer_area
    area.set_colormap(
        cmap="viridis",
        gamma=0.7,
        reverse=True,
        high_contrast=True,
        zero_centered=True,
        levels_robust=True,
    )
    if locked:
        area.lock_levels(True)
        area.levels = (10.0, 90.0)
    area.flush_history()
    parent_color = area.colormap_properties
    history_counts = (len(area._prev_states), len(area._next_states))
    children: list[ImageTool] = []

    def _open_child(**kwargs) -> ImageTool:
        child = itool(**kwargs, manager=False)
        qtbot.addWidget(child)
        children.append(child)
        return child

    monkeypatch.setattr(erlab.interactive, "itool", _open_child)

    def _configure(dialog: RotationDialog) -> None:
        dialog.angle_spin.setValue(90.0)
        dialog.order_spin.setValue(0)
        dialog.reshape_check.setChecked(False)
        dialog.keep_colors = keep_colors
        dialog.keep_color_limits = keep_color_limits
        dialog.launch_mode_combo.setCurrentIndex(
            dialog.launch_mode_combo.findData("detach")
        )

    accept_dialog(win.mnb._rotate, pre_call=_configure)

    assert len(children) == 1
    child_area = children[0].slicer_area
    expected = erlab.analysis.transform.rotate(
        original,
        angle=90.0,
        axes=tuple(area.main_image.axis_dims),
        center=(0.0, 0.0),
        reshape=False,
        order=0,
    )
    xr.testing.assert_identical(child_area.data, expected)
    assert child_area.levels_robust is keep_colors
    assert child_area.levels_locked is (keep_colors and keep_color_limits and locked)
    if keep_colors:
        for key in ("cmap", "gamma", "reverse", "high_contrast", "zero_centered"):
            assert child_area.colormap_properties[key] == parent_color[key]
        if child_area.levels_locked:
            np.testing.assert_allclose(
                child_area.main_image.slicer_data_items[0].getLevels(),
                parent_color["levels"],
            )
        else:
            _assert_robust_visible_image_levels(child_area)
    else:
        assert not child_area.reverse_act.isChecked()
        assert not child_area.high_contrast_act.isChecked()
        assert not child_area.zero_centered_act.isChecked()
        image = child_area.main_image.slicer_data_items[0]
        np.testing.assert_array_equal(
            image.getLevels(), (np.nanmin(image.image), np.nanmax(image.image))
        )
    child_area.flush_history()
    assert not child_area.undoable
    area.flush_history()
    assert (len(area._prev_states), len(area._next_states)) == history_counts
    assert area.colormap_properties == parent_color
    xr.testing.assert_identical(area.data, original)
    xr.testing.assert_identical(data, original)
    children[0].close()
    win.close()


@pytest.mark.parametrize("launch_mode", ["nest", "detach"])
@pytest.mark.parametrize("batch", [False, True])
def test_rotation_managed_children_keep_each_source_colors(
    qtbot, accept_dialog, manager_context, launch_mode, batch
) -> None:
    values = np.arange(100, dtype=np.float32).reshape(10, 10)
    values[0, 0] = -1.0e6
    values[-1, -1] = 1.0e6
    data = xr.DataArray(
        values,
        dims=("x", "y"),
        coords={"x": np.arange(10) - 4.5, "y": np.arange(10) - 4.5},
        name="scan",
    )
    with manager_context() as manager:
        parents = []
        for index in range(2 if batch else 1):
            tool = itool(data + index, execute=False, manager=False)
            qtbot.addWidget(tool)
            manager.add_imagetool(tool, show=False)
            area = tool.slicer_area
            area.set_colormap(
                cmap="viridis",
                gamma=0.7 + index,
                reverse=not bool(index),
                levels_robust=not bool(index),
            )
            area.flush_history()
            parents.append(tool)

        if batch:
            selection_model = manager.tree_view.selectionModel()
            selection_model.clearSelection()
            for index in range(len(parents)):
                selection_model.select(
                    manager.tree_view._model._row_index(index),
                    QtCore.QItemSelectionModel.SelectionFlag.Select,
                )

        colors = [tool.slicer_area.colormap_properties for tool in parents]
        history_counts = [len(tool.slicer_area._prev_states) for tool in parents]
        dialog = RotationDialog(
            parents[0].slicer_area, batch_manager=manager if batch else None
        )
        qtbot.addWidget(dialog)

        def _configure(dialog: RotationDialog) -> None:
            dialog.angle_spin.setValue(90.0)
            dialog.order_spin.setValue(0)
            dialog.reshape_check.setChecked(False)
            dialog.launch_mode_combo.setCurrentIndex(
                dialog.launch_mode_combo.findData(launch_mode)
            )

        accept_dialog(dialog.exec, pre_call=_configure)

        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        for index, parent in enumerate(parents):
            if launch_mode == "nest":
                child_ids = manager._tool_graph.root_wrappers[index]._childtool_indices
                assert len(child_ids) == 1
                child = manager.get_imagetool(child_ids[0])
            else:
                child = manager.get_imagetool(index + len(parents))
            area = child.slicer_area
            assert area.colormap_properties == colors[index]
            if area.levels_robust:
                _assert_robust_visible_image_levels(area)
            else:
                image = area.main_image.slicer_data_items[0]
                np.testing.assert_array_equal(
                    image.getLevels(), (np.nanmin(image.image), np.nanmax(image.image))
                )
            area.flush_history()
            assert not area.undoable
            parent.slicer_area.flush_history()
            assert len(parent.slicer_area._prev_states) == history_counts[index]
            xr.testing.assert_identical(parent.slicer_area.data, data + index)


def test_rotation_child_cancel_keeps_source(qtbot, accept_dialog, monkeypatch) -> None:
    win = itool(_TEST_DATA["2D"], execute=False, manager=False)
    qtbot.addWidget(win)
    area = win.slicer_area
    area.set_colormap(levels_robust=True)
    area.flush_history()
    original = area.data.copy(deep=True)
    color = area.colormap_properties
    history_counts = (len(area._prev_states), len(area._next_states))
    launched: list[dict[str, typing.Any]] = []
    monkeypatch.setattr(
        erlab.interactive, "itool", lambda **kwargs: launched.append(kwargs)
    )

    accept_dialog(
        win.mnb._rotate,
        pre_call=lambda dialog: dialog.angle_spin.setValue(90.0),
        accept_call=lambda dialog: dialog.reject(),
    )

    assert not launched
    assert area.colormap_properties == color
    xr.testing.assert_identical(area.data, original)
    area.flush_history()
    assert (len(area._prev_states), len(area._next_states)) == history_counts
    win.close()


def test_child_colormap_kwargs_keep_reversed_custom_colormap(qtbot) -> None:
    cmap = pg.ColorMap(
        [0.0, 0.2, 0.7, 1.0],
        [(0, 0, 0, 255), (128, 32, 16, 255), (16, 64, 128, 255), (255, 255, 255, 255)],
        name="custom",
    )
    original_pos = cmap.pos.copy()
    original_color = cmap.color.copy()
    win = ImageTool(
        _TEST_DATA["2D"],
        cmap=cmap,
        gamma=0.7,
        high_contrast=True,
        zero_centered=True,
        levels_robust=True,
    )
    qtbot.addWidget(win)
    area = win.slicer_area
    area.set_colormap(reverse=True)
    area.flush_history()
    history_count = len(area._prev_states)
    parent_lut = area.main_image.slicer_data_items[0].lut.copy()
    child = ImageTool(
        area.data,
        **imagetool_viewer_state._child_colormap_kwargs(area.colormap_properties),
    )
    qtbot.addWidget(child)
    child_area = child.slicer_area
    np.testing.assert_array_equal(
        child_area.main_image.slicer_data_items[0].lut, parent_lut
    )
    np.testing.assert_array_equal(area.main_image.slicer_data_items[0].lut, parent_lut)
    np.testing.assert_array_equal(cmap.pos, original_pos)
    np.testing.assert_array_equal(cmap.color, original_color)
    assert child_area.colormap is not cmap
    assert child_area.levels_robust
    _assert_robust_visible_image_levels(child_area)
    child_area.flush_history()
    assert not child_area.undoable
    area.flush_history()
    assert len(area._prev_states) == history_count
    child.close()
    win.close()


def test_itool_guidelines_start_at_active_cursor(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    area = win.slicer_area
    plot_item = area.main_image

    area.add_cursor()
    area.set_value(0, 1.0)
    area.set_value(1, 3.0)
    plot_item.set_guidelines(3)

    _assert_guideline_state(plot_item, count=3, angle=0.0, offset=(1.0, 3.0))

    win.close()


def test_itool_guidelines_draw_above_all_cursors(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    area = win.slicer_area
    plot_item = area.main_image

    area.add_cursor()
    plot_item.set_guidelines(2)
    area.add_cursor()

    cursor_z_values = [
        item.zValue()
        for item_dict in (*plot_item.cursor_lines, *plot_item.cursor_spans)
        for item in item_dict.values()
    ]

    assert cursor_z_values
    assert all(
        guideline_item.zValue() > max(cursor_z_values)
        for guideline_item in plot_item._guidelines_items
    )

    win.close()


def test_itool_guidelines_follow_active_cursor(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    area = win.slicer_area
    plot_item = area.main_image
    plot_item.set_guidelines(3)
    plot_item.set_guidelines_follow_cursor(True)

    target = plot_item._guidelines_items[-1]
    assert not target.isVisible()
    assert not target.movable
    _assert_guideline_state(
        plot_item, count=3, angle=0.0, offset=(2.0, 2.0), follow_cursor=True
    )
    assert all(item.pos() == target.pos() for item in plot_item._guidelines_items[:-1])

    area.set_value(0, 4.0)
    area.set_value(1, 1.0)
    _assert_guideline_state(
        plot_item, count=3, angle=0.0, offset=(4.0, 1.0), follow_cursor=True
    )
    assert all(item.pos() == target.pos() for item in plot_item._guidelines_items[:-1])

    area.add_cursor()
    area.set_value(0, 0.0)
    area.set_value(1, 3.0)
    _assert_guideline_state(
        plot_item, count=3, angle=0.0, offset=(0.0, 3.0), follow_cursor=True
    )
    assert all(item.pos() == target.pos() for item in plot_item._guidelines_items[:-1])

    plot_item.set_guidelines_follow_cursor(False)
    assert target.isVisible()
    assert target.movable
    _assert_guideline_state(
        plot_item, count=3, angle=0.0, offset=(0.0, 3.0), follow_cursor=False
    )

    area.set_value(0, 2.0)
    area.set_value(1, 4.0)
    _assert_guideline_state(
        plot_item, count=3, angle=0.0, offset=(0.0, 3.0), follow_cursor=False
    )

    win.close()


def test_itool_guideline_state_roundtrip(qtbot) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    plot_item = win.slicer_area.main_image
    state_without_guidelines = copy.deepcopy(plot_item._serializable_state)

    plot_item.set_guidelines(3)
    plot_item._guidelines_items[0].setAngle(60.0)

    state_with_guidelines = copy.deepcopy(plot_item._serializable_state)
    _assert_guideline_state(
        plot_item, count=3, angle=-30.0, offset=(2.0, 2.0), follow_cursor=True
    )

    plot_item._serializable_state = state_without_guidelines
    assert not plot_item.is_guidelines_visible

    plot_item._serializable_state = state_with_guidelines
    _assert_guideline_state(
        plot_item, count=3, angle=-30.0, offset=(2.0, 2.0), follow_cursor=True
    )

    win.close()


def test_itool_guideline_state_dataset_roundtrip(qtbot) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    plot_item = win.slicer_area.main_image
    plot_item.set_guidelines(3)
    plot_item._guidelines_items[0].setAngle(60.0)

    restored = ImageTool.from_dataset(win.to_dataset())
    qtbot.addWidget(restored)

    _assert_guideline_state(
        restored.slicer_area.main_image,
        count=3,
        angle=-30.0,
        offset=(2.0, 2.0),
        follow_cursor=True,
    )

    restored.close()
    win.close()


def test_itool_controls_visibility_menu_history_and_dataset_roundtrip(qtbot) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    action = win.mnb.action_dict["toggleControlsAct"]
    assert action.isCheckable()
    assert action.isChecked()
    assert win.controls_visible
    assert win.slicer_area.state["controls_visible"] is True

    action.trigger()
    assert not action.isChecked()
    assert not win.controls_visible
    assert win.slicer_area.state["controls_visible"] is False
    assert win.slicer_area.undoable

    win.slicer_area.undo()
    assert action.isChecked()
    assert win.controls_visible
    assert win.slicer_area.state["controls_visible"] is True

    win.slicer_area.redo()
    assert not action.isChecked()
    assert not win.controls_visible
    assert win.slicer_area.state["controls_visible"] is False

    restored = ImageTool.from_dataset(win.to_dataset())
    qtbot.addWidget(restored)

    assert not restored.controls_visible
    assert not restored.mnb.action_dict["toggleControlsAct"].isChecked()
    assert restored.slicer_area.state["controls_visible"] is False

    restored.close()
    win.close()


def test_itool_controls_scroll_and_elide_in_narrow_window(qtbot) -> None:
    first_dim = "a_dimension_name_that_is_much_too_long_for_the_controls"
    second_dim = "another_dimension_name_that_is_much_too_long_for_the_controls"
    data = xr.DataArray(np.zeros((5, 6)), dims=(first_dim, second_dim))
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.show()

    qtbot.waitUntil(lambda: win.cursor_controls.label_dim[0].toolTip() == first_dim)
    bar = win.controls_bar
    scroll_bar = bar.horizontalScrollBar()
    previous_button = bar.findChild(
        QtWidgets.QToolButton, "itoolControlsPreviousButton"
    )
    next_button = bar.findChild(QtWidgets.QToolButton, "itoolControlsNextButton")
    assert previous_button is not None
    assert next_button is not None

    assert win.findChildren(QtWidgets.QDockWidget) == []
    assert bar.findChildren(QtWidgets.QGroupBox) == []
    separators = bar.findChildren(_Separator, "itoolControlsSeparator")
    assert len(separators) == 2
    assert all(
        separator.orientation == QtCore.Qt.Orientation.Vertical and separator.inset == 0
        for separator in separators
    )
    assert bar._layout.contentsMargins() == QtCore.QMargins(6, 6, 6, 6)
    cursor_layout = win.cursor_controls.values_layouts[0]
    binning_layout = win.binning_controls.gridlayout
    assert [
        cursor_layout.getItemPosition(cursor_layout.indexOf(widget))[0]
        for widget in (
            win.cursor_controls.btn_snap,
            win.cursor_controls.cb_cursors,
            win.cursor_controls.spin_dat,
        )
    ] == [0, 2, 4]
    assert [
        binning_layout.getItemPosition(binning_layout.indexOf(widget))[0]
        for widget in (
            win.binning_controls.labels[0],
            win.binning_controls.spins[0],
            win.binning_controls.val_labels[0],
        )
    ] == [0, 2, 4]
    assert all(
        label.alignment()
        == (QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignVCenter)
        for label in win.cursor_controls.label_dim
    )
    assert all(
        label.alignment()
        == (QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        for label in (
            *win.binning_controls.labels,
            *win.binning_controls.val_labels,
        )
    )
    assert [
        (cursor_layout.cellRect(row, 0).y(), cursor_layout.cellRect(row, 0).height())
        for row in (0, 2, 4)
    ] == [
        (binning_layout.cellRect(row, 0).y(), binning_layout.cellRect(row, 0).height())
        for row in (0, 2, 4)
    ]
    for layout in (*win.cursor_controls.values_layouts, binning_layout):
        assert layout.verticalSpacing() == 0
        assert all(
            layout.rowMinimumHeight(row) == 3 and layout.rowStretch(row) == 1
            for row in (1, 3)
        )
        spacer_heights = [layout.cellRect(row, 0).height() for row in (1, 3)]
        assert min(spacer_heights) >= 3
        assert abs(spacer_heights[0] - spacer_heights[1]) <= 1
    assert (
        bar.horizontalScrollBarPolicy() == QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    assert bar.verticalScrollBarPolicy() == QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert not scroll_bar.isVisible()

    for label, dimension in zip(win.cursor_controls.label_dim, data.dims, strict=True):
        assert label.full_text == dimension
        assert label.toolTip() == dimension
        assert label.accessibleName() == dimension
        assert label.sizeHint().width() < label.fontMetrics().horizontalAdvance(
            dimension
        )
    for label, dimension in zip(win.binning_controls.labels, data.dims, strict=True):
        assert label.full_text == dimension
        assert label.toolTip() == dimension

    qtbot.waitUntil(lambda: bar._contents.sizeHint().width() > bar.viewport().width())
    content_width = bar._contents.sizeHint().width()
    win.resize(260, win.height())
    qtbot.waitUntil(lambda: scroll_bar.maximum() > 0)
    assert win.width() == 260
    assert win.minimumSizeHint().width() < content_width
    assert previous_button.isHidden()
    assert next_button.isVisible()
    assert next_button.height() == bar.viewport().height()

    qtbot.mouseClick(next_button, QtCore.Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: scroll_bar.value() > 0)
    assert previous_button.isVisible()
    assert next_button.isVisible()
    assert previous_button.height() == bar.viewport().height()

    scroll_bar.setValue(scroll_bar.maximum())
    assert previous_button.isVisible()
    assert next_button.isHidden()
    previous_value = scroll_bar.value()
    qtbot.mouseClick(previous_button, QtCore.Qt.MouseButton.LeftButton)
    assert scroll_bar.value() < previous_value

    scroll_bar.setValue(0)
    empty_wheel_event = QtGui.QWheelEvent(
        QtCore.QPointF(5, 5),
        QtCore.QPointF(5, 5),
        QtCore.QPoint(),
        QtCore.QPoint(),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    bar.wheelEvent(empty_wheel_event)
    assert scroll_bar.value() == 0

    wheel_event = QtGui.QWheelEvent(
        QtCore.QPointF(5, 5),
        QtCore.QPointF(5, 5),
        QtCore.QPoint(),
        QtCore.QPoint(0, -120),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    bar.wheelEvent(wheel_event)
    assert scroll_bar.value() > 0

    for pixel_delta, angle_delta in (
        (QtCore.QPoint(-10, 0), QtCore.QPoint()),
        (QtCore.QPoint(0, -10), QtCore.QPoint()),
        (QtCore.QPoint(), QtCore.QPoint(-120, 0)),
    ):
        scroll_bar.setValue(0)
        alternate_wheel_event = QtGui.QWheelEvent(
            QtCore.QPointF(5, 5),
            QtCore.QPointF(5, 5),
            pixel_delta,
            angle_delta,
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        bar.wheelEvent(alternate_wheel_event)
        assert scroll_bar.value() > 0

    scroll_bar.setValue(0)
    focusable_children = [
        child
        for child in bar._contents.findChildren(QtWidgets.QWidget)
        if child.focusPolicy() & QtCore.Qt.FocusPolicy.TabFocus
    ]
    first_focusable = min(
        focusable_children,
        key=lambda child: child.mapTo(bar._contents, QtCore.QPoint()).x(),
    )
    first_focusable.setFocus(QtCore.Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(lambda: QtWidgets.QApplication.focusWidget() is first_focusable)
    for _ in range(len(focusable_children)):
        focused = QtWidgets.QApplication.focusWidget()
        assert focused is not None
        qtbot.keyClick(focused, QtCore.Qt.Key.Key_Tab)
        if scroll_bar.value() > 0:
            break
    assert scroll_bar.value() > 0
    focused = QtWidgets.QApplication.focusWidget()
    assert focused is not None
    assert bar._contents.isAncestorOf(focused)

    win.resize(bar._contents.sizeHint().width() + 20, win.height())
    qtbot.waitUntil(lambda: scroll_bar.maximum() == 0)
    assert previous_button.isHidden()
    assert next_button.isHidden()
    wheel_event.setAccepted(False)
    bar.wheelEvent(wheel_event)
    assert scroll_bar.value() == 0
    win.close()


def test_itool_controls_follow_dimensionality_changes(qtbot) -> None:
    data_2d = xr.DataArray(np.zeros((2, 2)), dims=("x", "y"))
    win = itool(data_2d, execute=False)
    qtbot.addWidget(win)
    win.resize(260, win.height())
    win.show()

    bar = win.controls_bar
    scroll_bar = bar.horizontalScrollBar()
    qtbot.waitUntil(lambda: scroll_bar.maximum() > 0)
    width_2d = bar._contents.width()
    maximum_2d = scroll_bar.maximum()

    data_4d = xr.DataArray(
        np.zeros((2, 2, 2, 2)),
        dims=("a", "b", "c", "d"),
    )
    win.slicer_area.set_data(data_4d)
    qtbot.waitUntil(lambda: len(win.cursor_controls.label_dim) == 4)
    qtbot.waitUntil(lambda: bar._contents.width() > width_2d)
    width_4d = bar._contents.width()
    maximum_4d = scroll_bar.maximum()
    assert maximum_4d > maximum_2d

    win.slicer_area.set_data(data_2d)
    qtbot.waitUntil(lambda: len(win.cursor_controls.label_dim) == 2)
    qtbot.waitUntil(lambda: bar._contents.width() < width_4d)
    assert scroll_bar.maximum() < maximum_4d
    win.close()


def test_itool_controls_visibility_legacy_state_defaults_visible(qtbot) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.controls_visible = False

    ds = win.to_dataset()
    state = json.loads(ds.attrs["itool_state"])
    state.pop("controls_visible")
    ds.attrs["itool_state"] = json.dumps(state)

    restored = ImageTool.from_dataset(ds)
    qtbot.addWidget(restored)

    assert restored.controls_visible
    assert restored.mnb.action_dict["toggleControlsAct"].isChecked()
    assert restored.slicer_area.state["controls_visible"] is True

    restored.close()
    win.close()


@pytest.mark.parametrize(
    ("coord_dims", "coord_values"),
    [
        (("x",), np.linspace(10.0, 20.0, 5)),
        (("x", "y"), np.arange(25.0).reshape((5, 5))),
    ],
)
def test_itool_file_roundtrip_preserves_spaced_associated_coord(
    qtbot,
    tmp_path,
    coord_dims: tuple[str, ...],
    coord_values: np.ndarray,
) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape((5, 5)),
        dims=["x", "y"],
        coords={
            "x": np.arange(5.0),
            "y": np.arange(5.0),
            "Fake Motor": (coord_dims, coord_values),
        },
    )
    win = ImageTool(data)
    qtbot.addWidget(win)

    fname = tmp_path / "spaced-coord.h5"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        win.to_file(fname)

    assert not any("space in its name" in str(item.message) for item in caught)
    restored = ImageTool.from_file(fname)
    qtbot.addWidget(restored)

    assert "Fake Motor" in restored.slicer_area._data.coords
    xarray.testing.assert_equal(
        restored.slicer_area._data.coords["Fake Motor"],
        data.coords["Fake Motor"],
    )

    restored.close()
    win.close()


def test_itool_from_file_recovers_legacy_spaced_associated_coord(
    qtbot, tmp_path
) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape((5, 5)),
        dims=["x", "y"],
        coords={
            "x": np.arange(5.0),
            "y": np.arange(5.0),
            "Fake Motor": ("x", np.linspace(10.0, 20.0, 5)),
        },
    )
    win = ImageTool(data)
    qtbot.addWidget(win)
    legacy = win.to_dataset().reset_coords("Fake Motor")

    fname = tmp_path / "legacy-spaced-coord.h5"
    legacy.to_netcdf(fname, engine="h5netcdf", invalid_netcdf=True)
    restored = ImageTool.from_file(fname)
    qtbot.addWidget(restored)

    assert "Fake Motor" in restored.slicer_area._data.coords
    xarray.testing.assert_equal(
        restored.slicer_area._data.coords["Fake Motor"],
        data.coords["Fake Motor"],
    )

    restored.close()
    win.close()


@pytest.mark.parametrize("data_key", ["3D", "3D_nonuniform"])
def test_itool_open_in_ktool_uses_active_cursor_seed(
    qtbot, monkeypatch, data_key
) -> None:
    options_model = erlab.interactive.options.model.model_copy(deep=True)
    options_model.ktool.bz.default_a = 8.1
    data = _TEST_DATA[data_key].copy()
    win = itool(data, execute=False, options_model=options_model)
    qtbot.addWidget(win)

    captured: dict[str, object] = {}
    tool = QtWidgets.QWidget()

    def fake_ktool(data, **kwargs):
        captured["data"] = data
        captured["kwargs"] = kwargs
        return tool

    monkeypatch.setattr(erlab.interactive, "ktool", fake_ktool)

    win.slicer_area.set_index(0, 1)
    win.slicer_area.set_value(2, 4.0)
    win.slicer_area.open_in_ktool()

    xr.testing.assert_identical(captured["data"], win.slicer_area.displayed_data)
    assert captured["kwargs"]["initial_normal_emission"] == (
        float(data.alpha.values[1]),
        4.0,
    )
    assert captured["kwargs"]["initial_delta"] is None
    assert captured["kwargs"]["options_model"] is options_model

    win.close()


def test_itool_open_in_meshtool_receives_physical_filtered_data(
    qtbot, monkeypatch
) -> None:
    data = _TEST_DATA["2D"].astype(float).assign_coords(alpha=[0.0, 0.2, 0.8, 1.4, 2.0])
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    operation = NormalizeOperation(dims=("eV",), mode="min")
    win.slicer_area.apply_filter_operation(operation)
    captured = []
    original = erlab.interactive.meshtool

    def capture(data, **kwargs):
        captured.append(data)
        return original(data, **kwargs)

    monkeypatch.setattr(erlab.interactive, "meshtool", capture)
    win.slicer_area.open_in_meshtool()
    assert len(captured) == 1
    xr.testing.assert_identical(captured[0], operation.apply(data))
    child = win.slicer_area._associated_tools_list[-1]
    xr.testing.assert_identical(child.tool_data, captured[0])


def test_itool_open_in_ktool_uses_scalar_beta_for_angle_energy_cut(
    qtbot, monkeypatch
) -> None:
    win = itool(_TEST_DATA["3D"].isel(beta=3).copy(), execute=False)
    qtbot.addWidget(win)

    captured: dict[str, object] = {}
    tool = QtWidgets.QWidget()

    def fake_ktool(data, **kwargs):
        captured["data"] = data
        captured["kwargs"] = kwargs
        return tool

    monkeypatch.setattr(erlab.interactive, "ktool", fake_ktool)

    assert win.slicer_area.ktool_act.isEnabled()
    win.slicer_area.set_value(0, 2.0)
    win.slicer_area.open_in_ktool()

    xr.testing.assert_identical(captured["data"], win.slicer_area.displayed_data)
    assert captured["kwargs"]["initial_normal_emission"] == (2.0, 3.0)
    assert captured["kwargs"]["initial_delta"] is None

    win.close()


def test_itool_open_in_ktool_ignores_nonscalar_beta_coord(qtbot, monkeypatch) -> None:
    data = _TEST_DATA["3D"].isel(beta=0).drop_vars("beta").copy()
    data = data.assign_coords(beta=("alpha", np.arange(data.sizes["alpha"])))
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    captured: dict[str, object] = {}
    tool = QtWidgets.QWidget()

    def fake_ktool(data, **kwargs):
        captured["data"] = data
        captured["kwargs"] = kwargs
        return tool

    monkeypatch.setattr(erlab.interactive, "ktool", fake_ktool)

    win.slicer_area.set_value(0, 2.0)
    win.slicer_area.open_in_ktool()

    xr.testing.assert_identical(captured["data"], win.slicer_area.displayed_data)
    assert captured["kwargs"]["initial_normal_emission"] is None
    assert captured["kwargs"]["initial_delta"] is None

    win.close()


def test_itool_open_in_ktool_sets_full_data_source_binding(qtbot, monkeypatch) -> None:
    win = itool(_TEST_DATA["3D"].copy(), execute=False)
    qtbot.addWidget(win)

    child = dtool(_TEST_DATA["2D"].copy(), execute=False)
    monkeypatch.setattr(erlab.interactive, "ktool", lambda *args, **kwargs: child)

    win.slicer_area.open_in_ktool()

    assert child.script_inputs[0].parsed_source_spec() == full_data()
    assert child.source_state == "fresh"

    win.close()


def test_itool_open_in_ktool_cancel_does_not_add_tool(qtbot, monkeypatch) -> None:
    win = itool(_TEST_DATA["3D"].copy(), execute=False)
    qtbot.addWidget(win)

    monkeypatch.setattr(erlab.interactive, "ktool", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        win.slicer_area,
        "add_tool_window",
        lambda *args, **kwargs: pytest.fail("cancelled ktool was added"),
    )

    win.slicer_area.open_in_ktool()

    win.close()


def test_itool_open_in_ktool_uses_guideline_seed_on_alpha_beta_plane(
    qtbot, monkeypatch
) -> None:
    win = itool(_TEST_DATA["3D"].qsel(eV=2.0).copy(), execute=False)
    qtbot.addWidget(win)

    captured: dict[str, object] = {}
    tool = QtWidgets.QWidget()

    def fake_ktool(data, **kwargs):
        captured["data"] = data
        captured["kwargs"] = kwargs
        return tool

    monkeypatch.setattr(erlab.interactive, "ktool", fake_ktool)

    plot_item = win.slicer_area.main_image
    plot_item.set_guidelines(3)
    plot_item._guidelines_items[0].setAngle(60.0)
    plot_item._guidelines_items[-1].setPos((1.0, 4.0))
    win.slicer_area.open_in_ktool()

    assert captured["kwargs"]["initial_normal_emission"] == (1.0, 4.0)
    assert captured["kwargs"]["initial_delta"] == pytest.approx(30.0)
    assert captured["kwargs"]["_initial_delta_from_guideline"] is True

    win.close()


def test_itool_open_in_ktool_ignores_non_alpha_beta_guidelines(
    qtbot, monkeypatch
) -> None:
    win = itool(_TEST_DATA["3D"].copy(), execute=False)
    qtbot.addWidget(win)

    captured: dict[str, object] = {}
    tool = QtWidgets.QWidget()

    def fake_ktool(data, **kwargs):
        captured["data"] = data
        captured["kwargs"] = kwargs
        return tool

    monkeypatch.setattr(erlab.interactive, "ktool", fake_ktool)

    win.slicer_area.set_value(0, 4.0)
    win.slicer_area.set_value(2, 1.0)

    plot_item = win.slicer_area.main_image
    plot_item.set_guidelines(3)
    plot_item._guidelines_items[0].setAngle(60.0)
    plot_item._guidelines_items[-1].setPos((0.0, 3.0))

    win.slicer_area.open_in_ktool()

    assert captured["kwargs"]["initial_normal_emission"] == (4.0, 1.0)
    assert captured["kwargs"]["initial_delta"] is None
    assert captured["kwargs"]["_initial_delta_from_guideline"] is False

    win.close()


def test_itool_open_in_ftool_sets_squeezed_source_spec(qtbot, monkeypatch) -> None:
    win = itool(_TEST_DATA["2D"].copy(), execute=False)
    qtbot.addWidget(win)

    child = dtool(_TEST_DATA["2D"].copy(), execute=False)
    monkeypatch.setattr(erlab.interactive, "ftool", lambda *args, **kwargs: child)

    image = win.slicer_area.images[0]
    image.open_in_ftool()

    assert child.script_inputs[0].parsed_source_spec() == image.make_tool_source_spec(
        squeeze=True
    )
    assert child.source_state == "fresh"

    win.close()


def test_profile_open_in_ftool_omits_noop_squeeze_source_binding(
    qtbot, monkeypatch
) -> None:
    win = itool(_TEST_DATA["2D"].copy(), execute=False)
    qtbot.addWidget(win)

    child = dtool(_TEST_DATA["2D"].copy(), execute=False)
    monkeypatch.setattr(erlab.interactive, "ftool", lambda *args, **kwargs: child)

    profile = win.slicer_area.profiles[0]
    profile.open_in_ftool()

    source_spec = child.script_inputs[0].parsed_source_spec()
    assert source_spec is not None
    assert not any(
        isinstance(operation, SqueezeOperation) for operation in source_spec.operations
    )

    child.close()
    win.close()


def test_1d_profile_ftool_copy_code_omits_slicer_only_selection(
    qtbot, monkeypatch
) -> None:
    data = xr.DataArray(np.arange(5), dims=("x",), coords={"x": np.arange(5)})
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    profile = win.slicer_area.profiles[0]

    source_spec = profile.make_tool_source_spec(squeeze=True)
    assert source_spec.operations == ()
    resolved = source_spec.apply(win.slicer_area.displayed_data)
    xr.testing.assert_identical(resolved, data)

    profile.open_in_ftool()
    child = win.slicer_area._associated_tools_list[-1]
    assert isinstance(child, erlab.interactive.utils.ToolWindow)

    copied: list[str] = []
    monkeypatch.setattr(
        erlab.interactive.utils,
        "copy_to_clipboard",
        lambda text: copied.append(text) or text,
    )
    child.copy_code()

    assert copied
    assert "stack_dim" not in copied[-1]
    namespace = _exec_generated_code(copied[-1], {"data": data.copy(deep=True)})
    result = namespace["result"]
    assert isinstance(result, xr.Dataset)
    xr.testing.assert_identical(
        result["modelfit_data"].rename(data.name),
        data.astype(np.float64),
    )

    child.close()
    win.close()


def test_itool_guideline_undo_redo(qtbot) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    area = win.slicer_area
    plot_item = area.main_image

    plot_item.set_guidelines(3)
    plot_item.set_guidelines_follow_cursor(False)
    assert area.undoable

    area.undo()
    _assert_guideline_state(plot_item, count=3, angle=0.0, offset=(2.0, 2.0))

    area.redo()
    initial_offset = tuple(plot_item._guideline_offset)
    _assert_guideline_state(
        plot_item, count=3, angle=0.0, offset=initial_offset, follow_cursor=False
    )

    plot_item._guidelines_items[0]._sigAngleDragStarted.emit()
    plot_item._guidelines_items[0].setAngle(60.0)
    _assert_guideline_state(
        plot_item,
        count=3,
        angle=-30.0,
        offset=initial_offset,
        follow_cursor=False,
    )

    area.undo()
    _assert_guideline_state(
        plot_item, count=3, angle=0.0, offset=initial_offset, follow_cursor=False
    )

    area.redo()
    _assert_guideline_state(
        plot_item,
        count=3,
        angle=-30.0,
        offset=initial_offset,
        follow_cursor=False,
    )

    plot_item._guidelines_items[-1].sigPositionDragStarted.emit()
    plot_item._guidelines_items[-1].setPos((3.0, 3.1))
    _assert_guideline_state(
        plot_item,
        count=3,
        angle=-30.0,
        offset=(3.0, 3.1),
        follow_cursor=False,
    )

    area.undo()
    _assert_guideline_state(
        plot_item,
        count=3,
        angle=-30.0,
        offset=initial_offset,
        follow_cursor=False,
    )

    area.redo()
    _assert_guideline_state(
        plot_item,
        count=3,
        angle=-30.0,
        offset=(3.0, 3.1),
        follow_cursor=False,
    )

    win.close()


def test_itool_guideline_transpose_undo_redo(qtbot) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    plot_item = win.slicer_area.main_image
    plot_item.set_guidelines(3)
    plot_item.set_guidelines_follow_cursor(False)
    plot_item._guidelines_items[0].setAngle(60.0)
    plot_item._guidelines_items[-1].setPos((3.0, 3.1))

    win.slicer_area.swap_axes(0, 1)
    qtbot.wait_until(lambda: not plot_item.is_guidelines_visible, timeout=1000)

    win.slicer_area.undo()
    qtbot.wait_until(lambda: plot_item.is_guidelines_visible, timeout=1000)
    _assert_guideline_state(
        plot_item,
        count=3,
        angle=-30.0,
        offset=(3.0, 3.1),
        follow_cursor=False,
    )

    win.slicer_area.redo()
    qtbot.wait_until(lambda: not plot_item.is_guidelines_visible, timeout=1000)

    win.close()


def test_itool_rotate_center_accepts_out_of_bounds_values(qtbot, accept_dialog) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)).astype(float), dims=["x", "y"])
    center = (-1.5, 9.25)

    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: RotationDialog) -> None:
        dialog.angle_spin.setValue(30.0)
        dialog.center_spins[0].setValue(center[0])
        dialog.center_spins[1].setValue(center[1])
        assert dialog.center_spins[0].value() == center[0]
        assert dialog.center_spins[1].value() == center[1]
        dialog.reshape_check.setChecked(True)
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._rotate, pre_call=_set_dialog_params)

    xarray.testing.assert_allclose(
        win.slicer_area._data,
        erlab.analysis.transform.rotate(data, angle=30.0, center=center, reshape=True),
    )
    win.close()


def set_vb_range(
    vb: pg.ViewBox, x_range: tuple[float, float], y_range: tuple[float, float]
) -> None:
    vb.setRange(xRange=x_range, yRange=y_range)
    vb.sigRangeChangedManually.emit(vb.state["mouseEnabled"][:])


def test_itool_normalize_to_view(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    with qtbot.wait_exposed(win):
        win.show()
        win.activateWindow()

    # Change limits
    set_vb_range(
        win.slicer_area.main_image.getViewBox(), x_range=(1, 4), y_range=(0, 3)
    )
    assert win.slicer_area.manual_limits == {"x": [1.0, 4.0], "y": [0.0, 3.0]}
    slice_dict = {"x": slice(1.0, 4.0), "y": slice(0.0, 3.0)}
    assert win.slicer_area.make_slice_dict() == slice_dict

    # Adjust colors
    win.slicer_area.main_image.normalize_to_current_view()

    cropped = data.sel(**slice_dict)
    xr.testing.assert_identical(
        win.slicer_area.main_image._current_data_cropped, cropped
    )
    assert erlab.utils.array.minmax_darr(cropped) == (5.0, 23.0)

    mn, mx = win.slicer_area.levels
    np.testing.assert_allclose(mn, 5.0)
    np.testing.assert_allclose(mx, 23.0)

    win.close()


def test_itool_crop_view(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    # Change limits
    win.slicer_area.main_image.getViewBox().setRange(xRange=[1, 4], yRange=[0, 3])
    # Trigger manual range propagation
    win.slicer_area.main_image.getViewBox().sigRangeChangedManually.emit(
        win.slicer_area.main_image.getViewBox().state["mouseEnabled"][:]
    )

    # Test 2D crop
    def _set_dialog_params(dialog: CropToViewDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        dialog.dim_checks["y"].setChecked(True)
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._crop_to_view, pre_call=_set_dialog_params)
    xarray.testing.assert_allclose(
        win.slicer_area._data, data.sel(x=slice(1.0, 4.0), y=slice(0.0, 3.0))
    )
    xarray.testing.assert_allclose(
        _exec_data_fragment(data, pyperclip.paste()),
        data.sel(x=slice(1.0, 4.0), y=slice(0.0, 3.0)),
    )

    win.close()


def test_itool_crop(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    win.slicer_area.add_cursor()
    win.slicer_area.add_cursor()

    # Move cursors to define 2D crop region
    win.slicer_area.set_value(axis=0, value=1.0, cursor=0)
    win.slicer_area.set_value(axis=1, value=0.0, cursor=0)
    win.slicer_area.set_value(axis=0, value=3.0, cursor=1)
    win.slicer_area.set_value(axis=1, value=2.0, cursor=1)
    win.slicer_area.set_value(axis=0, value=4.0, cursor=2)
    win.slicer_area.set_value(axis=1, value=3.0, cursor=2)

    # Test 1D plot normalization
    for profile_axis in win.slicer_area.profiles:
        profile_axis.set_normalize(True)
        for data_item in profile_axis.slicer_data_items:
            yvals = (
                data_item.getData()[0]
                if data_item.is_vertical
                else data_item.getData()[1]
            )
            assert_almost_equal(np.nanmean(yvals), 1.0)
        profile_axis.set_normalize(False)

    # Test 2D crop
    def _set_dialog_params(dialog: CropDialog) -> None:
        # activate combo to increase ExclusiveComboGroup coverage
        dialog.cursor_combos[0].activated.emit(0)
        dialog.cursor_combos[0].setCurrentIndex(0)
        dialog.cursor_combos[0].activated.emit(2)
        dialog.cursor_combos[1].setCurrentIndex(2)
        dialog.dim_checks["x"].setChecked(True)
        dialog.dim_checks["y"].setChecked(True)
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._crop, pre_call=_set_dialog_params)
    xarray.testing.assert_allclose(
        win.slicer_area._data, data.sel(x=slice(1.0, 4.0), y=slice(0.0, 3.0))
    )
    xarray.testing.assert_allclose(
        _exec_data_fragment(data, pyperclip.paste()),
        data.sel(x=slice(1.0, 4.0), y=slice(0.0, 3.0)),
    )

    # 1D crop
    win.slicer_area.set_value(axis=0, value=4.0, cursor=1)
    win.slicer_area.set_value(axis=1, value=3.0, cursor=1)

    def _set_dialog_params(dialog: CropDialog) -> None:
        dialog.cursor_combos[0].activated.emit(1)
        dialog.cursor_combos[0].setCurrentIndex(1)
        dialog.cursor_combos[0].activated.emit(2)
        dialog.cursor_combos[1].setCurrentIndex(2)
        dialog.dim_checks["x"].setChecked(True)
        dialog.dim_checks["y"].setChecked(False)
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._crop, pre_call=_set_dialog_params)
    xarray.testing.assert_allclose(
        win.slicer_area._data, data.sel(x=slice(2.0, 4.0), y=slice(0.0, 3.0))
    )
    xarray.testing.assert_allclose(
        _exec_data_fragment(data, pyperclip.paste()),
        data.sel(x=slice(2.0, 4.0)),
    )

    win.close()


def test_crop_to_view_nonuniform_source_spec_uses_public_indices(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": [0.0, 0.2, 0.8, 1.4, 2.0], "y": np.arange(5.0)},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.set_manual_limits({"x_idx": [1.0, 3.0], "y": [0.0, 2.0]})

    dialog = CropToViewDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.dim_checks["x"].setChecked(True)
    dialog.dim_checks["y"].setChecked(True)

    expected = data.isel(x=slice(1, 4)).sel(y=slice(0.0, 2.0))
    public_data = erlab.utils.array._restore_nonuniform_dims(win.slicer_area.data)
    source_spec = dialog.source_spec()
    code = dialog.make_code()

    assert source_spec.kind == "public_data"
    assert "x_idx" not in code
    xarray.testing.assert_identical(
        dialog.process_data(public_data).rename(None), expected.rename(None)
    )
    xarray.testing.assert_identical(
        source_spec.apply(public_data).rename(None), expected.rename(None)
    )
    xarray.testing.assert_identical(
        _exec_data_fragment(data, code).rename(None), expected.rename(None)
    )

    dialog.close()
    win.close()


def test_crop_between_cursors_nonuniform_source_spec_uses_public_indices(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": [0.0, 0.2, 0.8, 1.4, 2.0], "y": np.arange(5.0)},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.add_cursor()
    win.slicer_area.set_index(axis=0, value=1, cursor=0)
    win.slicer_area.set_index(axis=1, value=0, cursor=0)
    win.slicer_area.set_index(axis=0, value=3, cursor=1)
    win.slicer_area.set_index(axis=1, value=2, cursor=1)

    dialog = CropDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.cursor_combos[0].setCurrentIndex(0)
    dialog.cursor_combos[1].setCurrentIndex(1)
    dialog.dim_checks["x"].setChecked(True)
    dialog.dim_checks["y"].setChecked(True)

    expected = data.isel(x=slice(1, 4)).sel(y=slice(0.0, 2.0))
    public_data = erlab.utils.array._restore_nonuniform_dims(win.slicer_area.data)
    source_spec = dialog.source_spec()
    code = dialog.make_code()

    assert source_spec.kind == "public_data"
    assert "x_idx" not in code
    xarray.testing.assert_identical(
        dialog.process_data(public_data).rename(None), expected.rename(None)
    )
    xarray.testing.assert_identical(
        source_spec.apply(public_data).rename(None), expected.rename(None)
    )
    xarray.testing.assert_identical(
        _exec_data_fragment(data, code).rename(None), expected.rename(None)
    )

    dialog.close()
    win.close()


@pytest.mark.parametrize("dialog_type", [CropToViewDialog, CropDialog])
def test_crop_preserves_user_idx_dimension(qtbot, dialog_type) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("sample_idx", "y"),
        coords={
            "sample_idx": np.arange(5.0),
            "sample": ("sample_idx", [10.0, 12.0, 18.0, 30.0, 31.0]),
            "y": np.arange(5.0),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.set_manual_limits({"sample_idx": [1.0, 3.0]})
    win.slicer_area.add_cursor()
    win.slicer_area.set_index(axis=0, value=1, cursor=0)
    win.slicer_area.set_index(axis=0, value=3, cursor=1)
    dialog = dialog_type(win.slicer_area)
    qtbot.addWidget(dialog)
    for check in dialog.dim_checks.values():
        check.setChecked(False)
    dialog.dim_checks["sample_idx"].setChecked(True)
    expected = data.sel(sample_idx=slice(1.0, 3.0))
    xr.testing.assert_identical(dialog.source_spec().apply(data), expected)
    xr.testing.assert_identical(dialog.process_data(data), expected)
    xr.testing.assert_identical(_exec_data_fragment(data, dialog.make_code()), expected)


@pytest.mark.parametrize("nonuniform", [False, True])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("fractional", [False, True])
def test_view_crop_has_one_physical_selection_for_data_code_and_provenance(
    qtbot, monkeypatch, nonuniform, descending, transpose, fractional
) -> None:
    x = np.array([0.0, 0.2, 0.8, 1.4, 2.0]) if nonuniform else np.arange(5.0)
    y = np.arange(5.0)
    if descending:
        x, y = x[::-1], y[::-1]
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("x", "y"),
        coords={"x": x, "y": y},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    area = win.slicer_area
    if transpose:
        area.swap_axes(0, 1)
    x_limits = [1.0, 3.0] if nonuniform else [float(x[1]), float(x[3])]
    y_limits = [float(y[0]), float(y[2])]
    if fractional:
        direction = -1.0 if descending else 1.0
        x_direction = 1.0 if nonuniform else direction
        x_limits = [x_limits[0] + 0.125 * x_direction, x_limits[1] + 0.1 * x_direction]
        y_limits = [y_limits[0] + 0.125 * direction, y_limits[1] + 0.1 * direction]
    area.set_manual_limits(
        {"x_idx" if nonuniform else "x": sorted(x_limits), "y": sorted(y_limits)}
    )
    image = area.main_image
    source = area._tool_source_parent_data()
    expected = data.isel(
        x=slice(2 if fractional else 1, 4),
        y=slice(1 if fractional else 0, 3),
    )
    if transpose:
        expected = expected.T
    xr.testing.assert_identical(image._current_data_cropped, expected)
    image.normalize_to_current_view()
    np.testing.assert_allclose(area.levels, (expected.min(), expected.max()))

    _press_alt(monkeypatch)
    code = image.get_selection_code()
    spec = image.make_tool_source_spec()
    assert "x_idx" not in code
    assert "x_idx" not in spec.model_dump_json()
    xr.testing.assert_identical(image.current_data, expected)
    xr.testing.assert_identical(_exec_data_fragment(source, code), expected)
    xr.testing.assert_identical(spec.apply(source), expected)


@pytest.mark.parametrize("nonuniform", [False, True])
@pytest.mark.parametrize("use_dask", [False, True])
def test_promoted_1d_crop_keeps_only_physical_data_and_selection(
    qtbot, monkeypatch, nonuniform, use_dask
) -> None:
    data = xr.DataArray(
        np.arange(5.0),
        dims="x",
        coords={"x": [0.0, 0.2, 0.8, 1.4, 2.0] if nonuniform else np.arange(5.0)},
    )
    if use_dask:
        data = data.chunk({"x": 3})
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    area = win.slicer_area
    operation = NormalizeOperation(dims=("x",), mode="min")
    area.apply_filter_operation(operation)
    area.set_manual_limits(
        {"x_idx" if nonuniform else "x": [1.0, 3.0], "stack_dim": [-0.5, 0.5]}
    )
    _press_alt(monkeypatch)
    expected = operation.apply(data).isel(x=slice(1, 4))
    for plot in (area.main_image, area.profiles[0]):
        code = plot.get_selection_code()
        spec = plot.make_tool_source_spec()
        assert "stack_dim" not in code
        assert "stack_dim" not in spec.model_dump_json()
        assert "stack_dim" not in plot.current_data.coords
        xr.testing.assert_identical(plot.current_data, expected)
        xr.testing.assert_identical(
            spec.apply(area._tool_source_parent_data()), expected
        )
        xr.testing.assert_identical(
            _exec_data_fragment(area._tool_source_parent_data(), code), expected
        )


def test_itool_roi_lifecycle(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    plot_item = win.slicer_area.main_image
    menu = plot_item.vb.getMenu(None)
    assert menu is not None
    add_roi_action = next(
        act
        for act in menu.actions()
        if act.objectName() == "itool_add_polygon_roi_action"
    )
    add_roi_action.trigger()

    assert len(plot_item._roi_list) == 1
    roi = plot_item._roi_list[0]

    roi_menu = roi.getMenu()
    assert {
        "itool_edit_roi_action",
        "itool_slice_along_roi_path_action",
        "itool_mask_data_with_roi_action",
    }.issubset({act.objectName() for act in roi_menu.actions()})

    state = copy.deepcopy(plot_item._serializable_state)
    assert "roi_states" in state
    saved_points = [
        (float(pt[0]), float(pt[1]))
        for pt in plot_item._roi_list[0].getState()["points"]
    ]
    assert state["roi_states"][0]["points"] == saved_points

    plot_item.clear_rois()
    assert not plot_item._roi_list

    plot_item._serializable_state = state
    assert len(plot_item._roi_list) == 1
    restored_points = [
        (float(pt[0]), float(pt[1]))
        for pt in plot_item._roi_list[0].getState()["points"]
    ]
    assert restored_points == state["roi_states"][0]["points"]

    plot_item.add_roi()
    assert len(plot_item._roi_list) == 2

    win.slicer_area.sigShapeChanged.emit()
    assert not plot_item._roi_list

    plot_item.add_roi()
    assert plot_item._roi_list
    win.slicer_area.adjust_layout()
    assert not plot_item._roi_list

    win.close()


def test_itool_roi_dialogs(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("x", "y"),
        coords={"x": [0.1, 0.4, 0.55, 0.65, 0.95], "y": np.linspace(1.0, 0.6, 5)},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    plot = win.slicer_area.main_image
    plot.add_roi()
    (roi,) = plot._roi_list
    roi.setPoints([(0, 1.0), (2, 0.8), (4, 0.7)], closed=True)

    path = ROIPathDialog(roi)
    qtbot.addWidget(path)
    assert path._step_spin.value() == pytest.approx(0.1)
    path._dim_name_line.setText("trace_dim")
    expected_path = erlab.analysis.interpolate.slice_along_path(
        data,
        vertices={"x": [0.1, 0.55, 0.95, 0.1], "y": [1.0, 0.8, 0.7, 1.0]},
        step_size=0.1,
        dim_name="trace_dim",
    )
    mask = ROIMaskDialog(roi)
    qtbot.addWidget(mask)
    mask._invert_check.setChecked(True)
    mask._drop_check.setChecked(True)
    expected_mask = erlab.analysis.mask.mask_with_polygon(
        data,
        np.array([[0.1, 1.0], [0.55, 0.8], [0.95, 0.7]]),
        dims=("x", "y"),
        invert=True,
        drop=True,
    )
    copied = []
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
    for dialog, expected in ((path, expected_path), (mask, expected_mask)):
        xr.testing.assert_identical(dialog.process_data(data), expected)
        dialog.copy_button.click()
        xr.testing.assert_identical(_exec_data_fragment(data, copied.pop()), expected)
    win.close()


def test_invalid_roi_keeps_data_and_clipboard(qtbot, monkeypatch) -> None:
    data = xr.DataArray(np.arange(25.0).reshape(5, 5), dims=("x", "y"))
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    plot = win.slicer_area.main_image
    plot.add_roi()
    (roi,) = plot._roi_list
    roi.setPoints([(0, 0), (3, 2)], closed=False)
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2])
    )
    copied = []
    monkeypatch.setattr(erlab.interactive.utils, "copy_to_clipboard", copied.append)
    mask = ROIMaskDialog(roi)
    path = ROIPathDialog(roi)
    for dialog in (mask, path):
        qtbot.addWidget(dialog)
        _set_combo_data(dialog.launch_mode_combo, "replace")
    for dialog, name in ((mask, None), (path, ""), (path, "x")):
        if name is not None:
            path._dim_name_line.setText(name)
        dialog.copy_button.click()
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
        assert len(warnings) == 2
        warnings.clear()
        assert not copied
        xr.testing.assert_identical(win.slicer_area.displayed_data, data)
    path._dim_name_line.setText("distance")
    path._step_spin.setValue(3.0)
    path.accept()
    assert path.result() == QtWidgets.QDialog.DialogCode.Rejected
    assert len(warnings) == 1
    path._step_spin.setValue(0.25)
    expected = erlab.analysis.interpolate.slice_along_path(
        data, {"x": [0, 3], "y": [0, 2]}, step_size=0.25, dim_name="distance"
    )
    path.accept()
    assert path.result() == QtWidgets.QDialog.DialogCode.Accepted
    xr.testing.assert_identical(win.slicer_area.displayed_data, expected)
    win.close()


def test_roi_history_edits_exact_physical_vertices(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("x", "y"),
        coords={"x": [0.0, 0.1, 0.3, 0.8, 1.5], "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    plot = win.slicer_area.main_image
    plot.add_roi()
    (roi,) = plot._roi_list
    roi.setPoints([(0, 0), (2, 1), (4, 3)], closed=False)
    path = ROIPathDialog(roi)
    qtbot.addWidget(path)
    path._step_spin.setValue(np.nextafter(0.125, 1.0))
    saved = path.source_transform_operation()
    plot.clear_rois()
    editor = ROIPathDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(editor)
    editor.restore_transform_operation(saved)
    assert editor.source_transform_operation() == saved
    assert not editor._closed_check.isChecked()
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2])
    )
    editor._vertex_table.item(1, 0).setText("invalid")
    editor.accept()
    assert editor.result() == QtWidgets.QDialog.DialogCode.Rejected
    assert len(warnings) == 1
    editor._vertex_table.item(1, 0).setText("0.2")
    editor._closed_check.setChecked(True)
    editor.accept()
    assert editor.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert editor.source_transform_operation().vertices == {
        "x": [0.0, 0.2, 1.5, 0.0],
        "y": [0.0, 1.0, 3.0, 0.0],
    }
    win.close()


def test_roi_history_keeps_legacy_two_point_mask(qtbot) -> None:
    data = _restore_dialog_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    saved = parse_tool_provenance_operation(
        {"op": "mask_with_polygon", "dims": ["y", "x"], "vertices": [[0, 0], [3, 3]]}
    )
    editor = ROIMaskDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(editor)
    editor.restore_transform_operation(saved)
    assert editor.source_transform_operation() == saved
    xr.testing.assert_identical(
        _exec_data_fragment(data, editor.make_code()), saved.apply(data)
    )
    win.close()


def test_itool_roi_edit_dialog_updates_points(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    plot_item = win.slicer_area.main_image
    plot_item.add_roi()
    roi = plot_item._roi_list[0]
    roi.setPoints([(0.0, 0.0), (2.0, 1.0)], closed=False)

    dialog = _PolyROIEditDialog(roi)
    qtbot.addWidget(dialog)
    dialog.show()

    assert dialog.table.rowCount() == 2

    dialog._add_row()
    assert dialog.table.rowCount() == 3

    dialog.table.setCurrentCell(0, 0)
    dialog._delete_row()
    assert dialog.table.rowCount() == 2
    assert not dialog.del_row_btn.isEnabled()

    dialog._add_row()
    dialog._add_row()
    assert dialog.table.rowCount() == 4

    new_points = [(0.5, 1.5), (1.5, 0.5), (2.5, 1.0), (3.5, 1.5)]
    for row, (x_val, y_val) in enumerate(new_points):
        x_item = dialog.table.item(row, 0)
        y_item = dialog.table.item(row, 1)
        assert x_item is not None
        assert y_item is not None
        x_item.setText(np.format_float_positional(x_val))
        y_item.setText(np.format_float_positional(y_val))

    dialog.closed_check.setChecked(True)
    dialog.accept()

    assert roi.closed
    assert [
        (float(pt[0]), float(pt[1])) for pt in roi.getState()["points"]
    ] == new_points

    win.close()


@pytest.mark.parametrize(
    ("x", "y"),
    [
        pytest.param([0.0, 0.2, 1.0, 3.0], [5.0, 7.0, 11.0, 12.0], id="ascending"),
        pytest.param([3.0, 1.0, 0.2, 0.0], [12.0, 11.0, 7.0, 5.0], id="descending"),
        pytest.param([0.0, 1.0, 0.2, 3.0], [5.0, 11.0, 7.0, 12.0], id="nonmonotonic"),
        pytest.param([0.0, 0.2, 0.2, 3.0], [5.0, 7.0, 7.0, 12.0], id="duplicates"),
    ],
)
def test_itool_roi_editor_uses_display_nonuniform_coordinates(qtbot, x, y) -> None:
    x, y = np.asarray(x), np.asarray(y)
    data = xr.DataArray(
        np.arange(16.0).reshape(4, 4), dims=("x", "y"), coords={"x": x, "y": y}
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    plot = win.slicer_area.main_image
    assert plot._get_label_unit(0) == ("x_idx", "")
    assert plot._get_label_unit(1) == ("y_idx", "")
    plot.add_roi()
    roi = plot._roi_list[0]
    original_points = [(-0.5, 1.5), (3.5, 2.0)]
    roi.setPoints(original_points, closed=False)
    dialog = _PolyROIEditDialog(roi)
    qtbot.addWidget(dialog)
    assert [dialog.table.horizontalHeaderItem(i).text() for i in range(2)] == [
        "x_idx",
        "y_idx",
    ]
    np.testing.assert_allclose(
        [[float(dialog.table.item(i, j).text()) for j in range(2)] for i in range(2)],
        original_points,
    )
    dialog.accept()
    np.testing.assert_allclose(
        [[float(point[0]), float(point[1])] for point in roi.getState()["points"]],
        original_points,
    )
    dialog = _PolyROIEditDialog(roi)
    qtbot.addWidget(dialog)
    edited_points = np.array([[-0.75, 3.5], [3.25, -0.5]])
    expected = np.array(
        [
            [x[0] - 0.75 * (x[1] - x[0]), y[3] + 0.5 * (y[3] - y[2])],
            [x[3] + 0.25 * (x[3] - x[2]), y[0] - 0.5 * (y[1] - y[0])],
        ]
    )
    for row in range(2):
        for column in range(2):
            dialog.table.item(row, column).setText(str(edited_points[row, column]))
    dialog.accept()
    np.testing.assert_allclose(
        [[float(point[0]), float(point[1])] for point in roi.getState()["points"]],
        edited_points,
    )
    assert tuple(roi._get_vertices()) == ("x", "y")
    assert tuple(roi._get_vertices(uniform=True)) == ("x_idx", "y_idx")
    np.testing.assert_allclose(
        np.column_stack(tuple(roi._get_vertices().values())), expected
    )
    win.close()


def test_moved_roi_uses_visible_vertices_for_editor_and_analysis(qtbot) -> None:
    data = xr.DataArray(
        np.arange(64.0).reshape(8, 8),
        dims=("x", "y"),
        coords={"x": [0.0, 0.2, 0.8, 1.5, 3.0, 5.0, 8.0, 12.0], "y": np.arange(8.0)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    plot = win.slicer_area.main_image
    plot.add_roi()
    roi = plot._roi_list[0]
    local_points = [(0.5, 0.5), (2.0, 0.5), (2.0, 2.0)]
    roi.setPoints(local_points, closed=True)
    roi.setPos(1.0, 1.0)
    editor = _PolyROIEditDialog(roi)
    qtbot.addWidget(editor)
    np.testing.assert_allclose(
        [[float(editor.table.item(i, j).text()) for j in range(2)] for i in range(3)],
        [[1.5, 1.5], [3.0, 1.5], [3.0, 3.0]],
    )
    editor.accept()
    np.testing.assert_allclose(
        [[point[0], point[1]] for point in roi.getState()["points"]], local_points
    )
    editor = _PolyROIEditDialog(roi)
    qtbot.addWidget(editor)
    editor.table.item(0, 0).setText("2.0")
    editor.accept()
    np.testing.assert_allclose(
        [[point[0], point[1]] for point in roi.getState()["points"]],
        [[1.0, 0.5], [2.0, 0.5], [2.0, 2.0]],
    )
    vertices = np.array([[0.8, 1.5], [1.5, 1.5], [1.5, 3.0]])
    mask = ROIMaskDialog(roi)
    qtbot.addWidget(mask)
    path = ROIPathDialog(roi)
    qtbot.addWidget(path)
    path._step_spin.setValue(0.25)
    expected_mask = erlab.analysis.mask.mask_with_polygon(
        data, vertices, dims=("x", "y")
    )
    expected_path = erlab.analysis.interpolate.slice_along_path(
        data,
        vertices={"x": [0.8, 1.5, 1.5, 0.8], "y": [1.5, 1.5, 3.0, 1.5]},
        step_size=0.25,
        dim_name="path",
    )
    for dialog, expected in ((mask, expected_mask), (path, expected_path)):
        code = dialog.make_code()
        assert "x_idx" not in code
        xr.testing.assert_allclose(_exec_data_fragment(data, code), expected)
        xr.testing.assert_allclose(dialog.source_spec().apply(data), expected)
    win.close()


def test_itool_roi_edit_dialog_invalid_values(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    plot_item = win.slicer_area.main_image
    plot_item.add_roi()
    roi = plot_item._roi_list[0]
    original_points = [(0.0, 0.0), (1.0, 1.0)]
    roi.setPoints(original_points, closed=False)

    dialog = _PolyROIEditDialog(roi)
    qtbot.addWidget(dialog)
    dialog.show()

    dialog.table.item(0, 0).setText("invalid")

    message_calls: dict[str, str] = {}

    def fake_critical(*args, **kwargs):
        message_calls["title"] = args[1] if len(args) > 1 else ""
        message_calls["text"] = args[2] if len(args) > 2 else ""
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", fake_critical)

    dialog.accept()
    assert message_calls
    assert [
        (float(pt[0]), float(pt[1])) for pt in roi.getState()["points"]
    ] == original_points

    dialog.table.item(0, 0).setText("3.0")
    dialog.accept()
    assert [(float(pt[0]), float(pt[1])) for pt in roi.getState()["points"]] == [
        (3.0, 0.0),
        (1.0, 1.0),
    ]

    win.close()


def test_itool_average(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(60).reshape((3, 4, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={
            "x": np.arange(3),
            "y": np.arange(4),
            "z": np.arange(5),
            "t": ("x", np.arange(3)),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    # Test dialog
    def _set_dialog_params(dialog: AggregateDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._aggregate, pre_call=_set_dialog_params)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), data.qsel.mean("x")
    )

    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()),
        data.qsel.mean("x"),
    )
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    display_namespace = _exec_generated_code(
        display_code,
        {"data": data.copy(deep=True)},
    )
    derived = display_namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xarray.testing.assert_identical(derived, data.qsel.mean("x"))
    win.close()


def test_itool_transform_after_filter_uses_displayed_data_and_provenance(
    qtbot, accept_dialog
) -> None:
    data = xr.DataArray(
        np.arange(60).reshape((3, 4, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={"x": np.arange(3), "y": np.arange(4), "z": np.arange(5)},
        name="scan",
    )
    filter_operation = NormalizeOperation(
        dims=("x",),
        mode="min",
    )
    filtered = filter_operation.apply(data)
    expected = filtered.qsel.mean("y")
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(filter_operation)

    def _set_dialog_params(dialog: AggregateDialog) -> None:
        dialog.dim_checks["y"].setChecked(True)
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._aggregate, pre_call=_set_dialog_params)

    assert win.slicer_area._applied_func is None
    xarray.testing.assert_identical(win.slicer_area._data, expected)
    assert win.provenance_spec is not None
    code = win.provenance_spec.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    xarray.testing.assert_identical(
        namespace["derived"].rename(None), expected.rename(None)
    )

    win.close()


def test_itool_aggregate_sum(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(60).reshape((3, 4, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={
            "x": np.arange(3),
            "y": np.arange(4),
            "z": np.arange(5),
            "t": ("x", np.arange(3)),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: AggregateDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        _set_combo_data(dialog.reducer_combo, "sum")
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._aggregate, pre_call=_set_dialog_params)

    expected = data.qsel.sum("x")
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()), expected
    )

    assert win.provenance_spec is not None
    assert [op.op for op in win.provenance_spec.operations] == [
        "qsel_aggregate",
    ]
    aggregate_op = win.provenance_spec.operations[0]
    assert isinstance(
        aggregate_op,
        QSelAggregationOperation,
    )
    assert aggregate_op.func == "sum"

    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    display_namespace = _exec_generated_code(
        display_code,
        {"data": data.copy(deep=True)},
    )
    derived = display_namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xarray.testing.assert_identical(derived, expected)

    win.close()


@pytest.mark.parametrize("reducer", ["mean", "min", "max", "sum"])
@pytest.mark.parametrize("dim", ["x", "y"])
def test_aggregate_uses_physical_nonuniform_dimensions(qtbot, reducer, dim) -> None:
    data = xr.DataArray(
        np.arange(20.0).reshape(5, 4),
        dims=("x", "y"),
        coords={"x": [0.0, 0.2, 0.8, 1.4, 2.0], "y": np.arange(4.0)},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = AggregateDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    assert tuple(dialog.dim_checks) == data.dims
    dialog.dim_checks[dim].setChecked(True)
    _set_combo_data(dialog.reducer_combo, reducer)
    dialog.launch_mode_combo.setCurrentText("Replace Current")

    expected = getattr(data.qsel, reducer)(dim)
    spec = dialog.source_spec()
    assert spec.kind == "public_data"
    assert [op.op for op in spec.operations] == ["qsel_aggregate"]
    xr.testing.assert_identical(spec.apply(data), expected)
    xr.testing.assert_identical(_exec_data_fragment(data, dialog.make_code()), expected)
    code = spec.display_code(parent_data=data)
    assert code is not None
    assert "x_idx" not in code
    assert "swap_dims" not in code
    xr.testing.assert_identical(
        _exec_generated_code(code, {"data": data})["derived"], expected
    )

    dialog.accept()
    xr.testing.assert_identical(win.slicer_area._data, expected)


def test_filter_and_symmetrize_selectors_use_physical_nonuniform_data(qtbot) -> None:
    data = xr.DataArray(
        np.arange(20.0).reshape(5, 4),
        dims=("x", "y"),
        coords={"x": [0.0, 0.2, 0.8, 1.4, 2.0], "y": np.arange(4.0)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.set_index(axis=0, value=2)
    normalize = NormalizeDialog(win.slicer_area)
    qtbot.addWidget(normalize)
    assert tuple(normalize.dim_checks) == data.dims
    normalize.dim_checks["x"].setChecked(True)
    normalize.opts[2].setChecked(True)
    expected = data - data.min("x")
    xr.testing.assert_identical(normalize.process_data(data), expected)
    xr.testing.assert_identical(
        _exec_data_fragment(data, normalize.make_code()), expected
    )
    symmetrize = SymmetrizeDialog(win.slicer_area)
    qtbot.addWidget(symmetrize)
    assert [
        symmetrize._dim_combo.itemText(i) for i in range(symmetrize._dim_combo.count())
    ] == list(data.dims)
    assert symmetrize._center_spin.value() == pytest.approx(0.8)
    code = symmetrize.make_code()
    assert "x_idx" not in code
    with pytest.raises(ValueError, match="uniformly spaced"):
        _exec_data_fragment(data, code)


@pytest.mark.parametrize("dialog_type", [RotationDialog, SymmetrizeNfoldDialog])
def test_rotation_uses_physical_axes_and_rejects_nonuniform_plane(
    qtbot, dialog_type
) -> None:
    data = xr.DataArray(
        np.arange(20.0).reshape(5, 4),
        dims=("x", "y"),
        coords={"x": [0.0, 0.2, 0.8, 1.4, 2.0], "y": np.arange(4.0)},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = dialog_type(win.slicer_area)
    qtbot.addWidget(dialog)
    operation = dialog.source_transform_operation()
    assert set(operation.axes) == set(data.dims)
    code = dialog.make_code()
    assert "x_idx" not in code
    with pytest.raises(ValueError, match="evenly spaced"):
        dialog.process_data(dialog.data)
    with pytest.raises(ValueError, match="evenly spaced"):
        _exec_data_fragment(data, code)
    xr.testing.assert_identical(win.slicer_area._data, data)


def test_itool_average_marks_incompatible_child_tools_unavailable(
    qtbot, accept_dialog
) -> None:
    data = _TEST_DATA["2D"].copy()
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    win.slicer_area.open_in_meshtool()
    qtbot.wait_until(lambda: len(win.slicer_area._associated_tools) == 1, timeout=5000)
    child = next(iter(win.slicer_area._associated_tools.values()))
    assert child.source_state == "fresh"

    def _set_dialog_params(dialog: AggregateDialog) -> None:
        dialog.dim_checks["alpha"].setChecked(True)
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    with qtbot.wait_signal(win.slicer_area.sigSourceDataReplaced):
        accept_dialog(win.mnb._aggregate, pre_call=_set_dialog_params)

    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), data.qsel.mean("alpha")
    )
    qtbot.wait_until(lambda: child.source_state == "unavailable", timeout=5000)

    win.close()


def test_average_dialog_make_code_preserves_nonstring_dim(qtbot) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["k-space", "y"],
        coords={"k-space": np.arange(2), "y": np.arange(3)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = AggregateDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.dim_checks["k-space"].setChecked(True)

    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()),
        data.qsel.mean("k-space"),
    )

    dialog.close()
    win.close()


def _selection_4d_data() -> xr.DataArray:
    return xr.DataArray(
        np.arange(3 * 4 * 5 * 6).reshape((3, 4, 5, 6)).astype(float),
        dims=["alpha", "eV", "beta", "hv"],
        coords={
            "alpha": np.arange(3, dtype=float),
            "eV": np.arange(4, dtype=float),
            "beta": np.arange(5, dtype=float),
            "hv": np.linspace(20.0, 70.0, 6),
        },
        name="scan",
    )


def test_high_dimensional_reduction_dialog_selects_scalar(qtbot) -> None:
    data = _high_dimensional_data()
    dialog = imagetool_highdim._HighDimensionalReductionDialog(None, data)
    qtbot.addWidget(dialog)
    assert dialog.sizeHint().width() == 780
    open_button = dialog.button_box.button(
        QtWidgets.QDialogButtonBox.StandardButton.Open
    )

    assert isinstance(dialog.code_preview, erlab.interactive.utils.PythonCodeEditor)
    assert dialog.code_preview.isReadOnly()
    assert isinstance(
        dialog.code_preview.highlighter, erlab.interactive.utils.PythonHighlighter
    )
    assert not open_button.isEnabled()
    assert all(row.action == "keep" for row in dialog.rows)
    row = dialog.rows[-1]
    assert not row.scalar_controls.width_widget.isEnabled()
    assert row.action_combo.findData(None) == -1
    assert [
        row.action_combo.itemText(index) for index in range(row.action_combo.count())
    ] == ["Keep", "Select", "Aggregate"]
    _set_combo_data(row.action_combo, "select")
    row.scalar_controls.index_spin.setValue(2)

    expected = data.isel(x=2)
    assert open_button.isEnabled()
    assert dialog.source_operations() == [IselOperation(kwargs={"x": 2})]
    with pytest.raises(RuntimeError, match="No reduced data"):
        _ = dialog.result_data
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.copy_button.click()
    assert pyperclip.paste() == dialog.make_code()
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    xarray.testing.assert_identical(dialog.result_data, expected)


def test_high_dimensional_reduction_dialog_qsel_width(qtbot) -> None:
    data = _high_dimensional_data()
    dialog = imagetool_highdim._HighDimensionalReductionDialog(None, data)
    qtbot.addWidget(dialog)
    open_button = dialog.button_box.button(
        QtWidgets.QDialogButtonBox.StandardButton.Open
    )
    row = dialog.rows[-1]

    _set_combo_data(row.action_combo, "select")
    assert row.scalar_controls.method == "isel"
    assert not row.scalar_controls.width_widget.isEnabled()

    _set_combo_data(row.scalar_controls.method_combo, "sel")
    assert not row.scalar_controls.width_widget.isEnabled()

    _set_combo_data(row.scalar_controls.method_combo, "qsel")
    assert row.scalar_controls.width_widget.isEnabled()
    assert not row.scalar_controls.width_spin.isEnabled()
    row.scalar_controls.value_spin.setValue(2.0)
    row.scalar_controls.width_check.setChecked(True)
    assert row.scalar_controls.width_spin.isEnabled()
    row.scalar_controls.width_spin.setValue(2.0)

    operation = QSelOperation(kwargs={"x": 2.0, "x_width": 2.0})
    expected = data.qsel(x=2.0, x_width=2.0)
    assert open_button.isEnabled()
    assert dialog.source_operations() == [operation]
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    xarray.testing.assert_identical(dialog.result_data, expected)


def test_high_dimensional_reduction_dialog_qsel_width_omission(qtbot) -> None:
    data = _high_dimensional_data()
    dialog = imagetool_highdim._HighDimensionalReductionDialog(None, data)
    qtbot.addWidget(dialog)
    row = dialog.rows[-1]

    _set_combo_data(row.action_combo, "select")
    _set_combo_data(row.scalar_controls.method_combo, "qsel")
    row.scalar_controls.value_spin.setValue(2.0)

    assert row.scalar_controls.width_widget.isEnabled()
    assert not row.scalar_controls.width_spin.isEnabled()
    assert dialog.source_operations() == [QSelOperation(kwargs={"x": 2.0})]

    row.scalar_controls.width_check.setChecked(True)
    row.scalar_controls.width_spin.setValue(0.0)
    assert dialog.source_operations() == [QSelOperation(kwargs={"x": 2.0})]

    row.scalar_controls.width_spin.setValue(1.0)
    _set_combo_data(row.scalar_controls.method_combo, "sel")
    assert not row.scalar_controls.width_widget.isEnabled()
    assert not row.scalar_controls.width_spin.isEnabled()
    assert dialog.source_operations() == [SelOperation(kwargs={"x": 2.0})]

    _set_combo_data(row.scalar_controls.method_combo, "qsel")
    _set_combo_data(row.action_combo, "keep")
    assert not row.scalar_controls.width_widget.isEnabled()
    assert not row.scalar_controls.width_spin.isEnabled()
    assert row.qsel_width_indexer() is None
    assert dialog.source_operations() == []

    _set_combo_data(row.action_combo, "aggregate")
    assert not row.scalar_controls.width_widget.isEnabled()
    assert not row.scalar_controls.width_spin.isEnabled()
    assert dialog.source_operations() == [
        QSelAggregationOperation(dims=("x",), func="mean")
    ]


def test_high_dimensional_reduction_dialog_aggregates_dimension(qtbot) -> None:
    data = _high_dimensional_data()
    dialog = imagetool_highdim._HighDimensionalReductionDialog(None, data)
    qtbot.addWidget(dialog)
    open_button = dialog.button_box.button(
        QtWidgets.QDialogButtonBox.StandardButton.Open
    )

    row = dialog.rows[-1]
    _set_combo_data(row.action_combo, "aggregate")
    _set_combo_data(row.reducer_combo, "sum")

    operation = QSelAggregationOperation(dims=("x",), func="sum")
    expected = data.qsel.sum(("x",))
    assert open_button.isEnabled()
    assert dialog.source_operations() == [operation]
    with pytest.raises(RuntimeError, match="No reduced data"):
        _ = dialog.result_data
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    xarray.testing.assert_identical(dialog.result_data, expected)


def test_high_dimensional_reduction_dialog_scalar_methods_and_parent(qtbot) -> None:
    data = _high_dimensional_data()
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = imagetool_highdim._HighDimensionalReductionDialog(parent, data)
    qtbot.addWidget(dialog)

    assert dialog.windowModality() == QtCore.Qt.WindowModality.WindowModal

    scan_row = dialog.rows[0]
    _set_combo_data(scan_row.action_combo, "select")
    _set_combo_data(scan_row.scalar_controls.method_combo, "qsel")
    scan_row.scalar_controls.value_spin.setValue(1.0)

    x_row = dialog.rows[-1]
    _set_combo_data(x_row.action_combo, "select")
    _set_combo_data(x_row.scalar_controls.method_combo, "sel")
    x_row.scalar_controls.value_spin.setValue(2.0)

    expected = data.sel(x=2.0).qsel(scan=1.0)
    assert dialog.source_operations() == [
        SelOperation(kwargs={"x": 2.0}),
        QSelOperation(kwargs={"scan": 1.0}),
    ]
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.accept()

    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    xarray.testing.assert_identical(dialog.result_data, expected)


def test_high_dimensional_reduction_dialog_preview_does_not_apply_operations(
    qtbot,
    monkeypatch,
) -> None:
    data = _high_dimensional_data()
    dialog = imagetool_highdim._HighDimensionalReductionDialog(None, data)
    qtbot.addWidget(dialog)
    open_button = dialog.button_box.button(
        QtWidgets.QDialogButtonBox.StandardButton.Open
    )
    calls: list[QSelAggregationOperation] = []

    def _fail_apply(
        self: QSelAggregationOperation,
        _data: xr.DataArray,
    ) -> xr.DataArray:
        calls.append(self)
        raise AssertionError("preview must not apply aggregation")

    monkeypatch.setattr(QSelAggregationOperation, "apply", _fail_apply)

    row = dialog.rows[-1]
    _set_combo_data(row.action_combo, "aggregate")
    _set_combo_data(row.reducer_combo, "sum")
    _set_combo_data(row.reducer_combo, "mean")

    assert open_button.isEnabled()
    assert calls == []
    with pytest.raises(RuntimeError, match="No reduced data"):
        _ = dialog.result_data


def test_high_dimensional_reduction_dialog_accept_applies_once(
    qtbot,
    monkeypatch,
) -> None:
    data = _high_dimensional_data()
    dialog = imagetool_highdim._HighDimensionalReductionDialog(None, data)
    qtbot.addWidget(dialog)
    calls: list[QSelAggregationOperation] = []
    original_apply = QSelAggregationOperation.apply

    def _count_apply(
        self: QSelAggregationOperation,
        data_array: xr.DataArray,
    ) -> xr.DataArray:
        calls.append(self)
        return original_apply(self, data_array)

    monkeypatch.setattr(QSelAggregationOperation, "apply", _count_apply)
    monkeypatch.setattr(
        QtWidgets.QApplication,
        "setOverrideCursor",
        lambda *_args: pytest.fail("accept should not set a global cursor"),
    )
    monkeypatch.setattr(
        QtWidgets.QApplication,
        "restoreOverrideCursor",
        lambda: pytest.fail("accept should not restore a global cursor"),
    )

    row = dialog.rows[-1]
    _set_combo_data(row.action_combo, "aggregate")
    _set_combo_data(row.reducer_combo, "sum")

    dialog.accept()

    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert len(calls) == 1
    assert calls[0] == QSelAggregationOperation(dims=("x",), func="sum")
    xarray.testing.assert_identical(dialog.result_data, data.qsel.sum(("x",)))


def test_high_dimensional_reduction_dialog_accept_keeps_dialog_open_on_error(
    qtbot,
    monkeypatch,
) -> None:
    data = _high_dimensional_data()
    dialog = imagetool_highdim._HighDimensionalReductionDialog(None, data)
    qtbot.addWidget(dialog)
    open_button = dialog.button_box.button(
        QtWidgets.QDialogButtonBox.StandardButton.Open
    )

    row = dialog.rows[-1]
    _set_combo_data(row.action_combo, "aggregate")
    assert open_button.isEnabled()

    def _raise_process(_data: xr.DataArray) -> xr.DataArray:
        raise ValueError("cannot aggregate")

    monkeypatch.setattr(dialog, "process_data", _raise_process)

    dialog.accept()

    assert dialog.result() != QtWidgets.QDialog.DialogCode.Accepted
    assert not open_button.isEnabled()
    with pytest.raises(RuntimeError, match="No reduced data"):
        _ = dialog.result_data


def test_high_dimensional_reduction_dialog_metadata_and_warning_paths(
    qtbot,
    monkeypatch,
) -> None:
    data = _high_dimensional_data()
    dialog = imagetool_highdim._HighDimensionalReductionDialog(None, data)
    qtbot.addWidget(dialog)
    warnings: list[tuple[object, ...]] = []

    def _record_warning(*args: object) -> QtWidgets.QMessageBox.StandardButton:
        warnings.append(args)
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    assert (
        imagetool_viewer_state._processed_ndim(
            xr.DataArray(np.zeros((1, 2, 1, 3)), dims=("a", "b", "c", "d"))
        )
        == 4
    )
    assert imagetool_viewer_state._processed_ndim(xr.DataArray(np.zeros(5))) == 2
    assert (
        imagetool_viewer_state._processed_ndim(xr.DataArray(np.zeros((2, 1, 3, 1, 4))))
        == 3
    )
    assert dialog._set_preview_from_metadata(("profile",), (5,))

    row = dialog.rows[-1]
    _set_combo_data(row.action_combo, "keep")
    dialog.accept()
    assert len(warnings) == 1
    assert dialog.result() != QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        imagetool_highdim,
        "operations_expression_code",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("no code")),
    )
    assert dialog.make_code() == ""
    dialog.copy_button.click()
    assert len(warnings) == 2

    _set_combo_data(row.action_combo, "aggregate")
    monkeypatch.setattr(dialog, "process_data", lambda _data: data)
    dialog.accept()
    assert len(warnings) == 3
    assert dialog.result() != QtWidgets.QDialog.DialogCode.Accepted
    with pytest.raises(RuntimeError, match="No reduced data"):
        _ = dialog.result_data


def test_high_dimensional_reduction_dialog_rejects_empty_result(qtbot) -> None:
    data = xr.DataArray(
        np.empty((0, 2, 3, 4, 5)),
        dims=("empty", "scan", "pol", "y", "x"),
        coords={
            "empty": np.array([], dtype=float),
            "scan": np.arange(2, dtype=float),
            "pol": np.arange(3, dtype=float),
            "y": np.arange(4, dtype=float),
            "x": np.arange(5, dtype=float),
        },
    )
    dialog = imagetool_highdim._HighDimensionalReductionDialog(None, data)
    qtbot.addWidget(dialog)
    open_button = dialog.button_box.button(
        QtWidgets.QDialogButtonBox.StandardButton.Open
    )

    _set_combo_data(dialog.rows[-1].action_combo, "aggregate")

    assert not open_button.isEnabled()
    with pytest.raises(RuntimeError, match="No reduced data"):
        _ = dialog.result_data


def test_scalar_selection_controls_non_numeric_and_width_branches(qtbot) -> None:
    string_coord_data = xr.DataArray(
        np.arange(3),
        dims=("label",),
        coords={"label": np.array(["a", "b", "c"], dtype=object)},
    )
    string_controls = imagetool_dialogs._ScalarSelectionControls(
        string_coord_data,
        "label",
        0,
        object_name_prefix="test_scalar",
        include_width=False,
    )
    qtbot.addWidget(string_controls.method_combo)
    qtbot.addWidget(string_controls.stack)
    qtbot.addWidget(string_controls.width_widget)

    assert string_controls.method == "isel"
    assert string_controls.indexer() == ("label", 1)
    assert string_controls.qsel_width_indexer() is None

    numeric_data = xr.DataArray(
        np.arange(3),
        dims=("x",),
        coords={"x": np.arange(3, dtype=float)},
    )
    numeric_controls = imagetool_dialogs._ScalarSelectionControls(
        numeric_data,
        "x",
        0,
        object_name_prefix="test_numeric_scalar",
        current_index=None,
    )
    qtbot.addWidget(numeric_controls.method_combo)
    qtbot.addWidget(numeric_controls.stack)
    qtbot.addWidget(numeric_controls.width_widget)

    assert numeric_controls.indexer() == ("x", 1.0)
    numeric_controls.width_check.setChecked(True)
    numeric_controls.width_spin.setValue(0.0)
    assert numeric_controls.qsel_width_indexer() is None


def test_selection_dialog_source_data_only_requires_edit_mode() -> None:
    data = _selection_4d_data()

    with pytest.raises(ValueError, match="requires a slicer area or source data"):
        SelectionDialog(None)

    with pytest.raises(ValueError, match="requires provenance edit mode"):
        SelectionDialog(None, source_data=data)


def test_selection_dialog_seeds_4d_cursor_slice(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.set_index(3, 4)

    dialog = SelectionDialog(win.slicer_area)

    assert isinstance(dialog.code_preview, erlab.interactive.utils.PythonCodeEditor)
    assert dialog.code_preview.isReadOnly()
    assert isinstance(
        dialog.code_preview.highlighter, erlab.interactive.utils.PythonHighlighter
    )
    assert [row.use_check.isChecked() for row in dialog.rows] == [
        False,
        False,
        False,
        True,
    ]
    expected = data.qsel(hv=60.0)
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )
    assert dialog.buttonBox.button(
        QtWidgets.QDialogButtonBox.StandardButton.Ok
    ).isEnabled()

    dialog.close()
    win.close()


def test_selection_dialog_dimension_checkbox_label_toggles_row(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)
    row = dialog.rows[0]
    ok_button = dialog.buttonBox.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)

    assert not row.use_check.isChecked()
    assert dialog.source_operations() == []
    assert not ok_button.isEnabled()

    dialog.show()
    qtbot.waitExposed(dialog)
    option = QtWidgets.QStyleOptionButton()
    row.use_check.initStyleOption(option)
    indicator_rect = row.use_check.style().subElementRect(
        QtWidgets.QStyle.SubElement.SE_CheckBoxIndicator,
        option,
        row.use_check,
    )
    contents_rect = row.use_check.style().subElementRect(
        QtWidgets.QStyle.SubElement.SE_CheckBoxContents,
        option,
        row.use_check,
    )
    click_pos = contents_rect.center()
    assert contents_rect.isValid()
    assert not indicator_rect.contains(click_pos)

    qtbot.mouseClick(
        row.use_check,
        QtCore.Qt.MouseButton.LeftButton,
        pos=click_pos,
    )

    assert row.use_check.isChecked()
    assert dialog.source_operations()
    assert ok_button.isEnabled()

    win.close()


def test_selection_dialog_accept_replaces_current_data(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.set_index(3, 2)

    dialog = SelectionDialog(win.slicer_area)
    dialog.launch_mode_combo.setCurrentText("Replace Current")

    dialog.accept()

    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), data.qsel(hv=40.0).rename(None)
    )
    assert win.provenance_spec is not None
    assert [op.op for op in win.provenance_spec.operations] == ["qsel"]

    win.close()


def test_selection_dialog_isel_range_executes_code(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    row = dialog.rows[0]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "isel")
    _set_combo_data(row.kind_combo, "range")
    row.index_start_spin.setValue(1)
    row.index_stop_spin.setValue(3)

    expected = data.isel(alpha=slice(1, 3))
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.close()
    win.close()


def test_selection_dialog_isel_range_step_executes_code(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    row = dialog.rows[0]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "isel")
    _set_combo_data(row.kind_combo, "range")
    row.index_start_spin.setValue(0)
    row.index_stop_spin.setValue(3)
    row.step_check.setChecked(True)
    row.step_spin.setValue(2)

    expected = data.isel(alpha=slice(0, 3, 2))
    assert dialog.source_operations() == [
        IselOperation(kwargs={"alpha": slice(0, 3, 2)})
    ]
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.close()
    win.close()


def test_selection_dialog_isel_negative_point_executes_code(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    row = dialog.rows[0]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "isel")
    _set_combo_data(row.kind_combo, "point")
    assert row.index_start_spin.minimum() <= -data.sizes["alpha"]
    row.index_start_spin.setValue(-1)

    expected = data.isel(alpha=-1)
    assert dialog.source_operations() == [IselOperation(kwargs={"alpha": -1})]
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.close()
    win.close()


@pytest.mark.parametrize(
    ("start", "stop", "expected_slice"),
    [
        (-4, -1, slice(-4, -1)),
        (-1, 1, slice(1, -1)),
    ],
)
def test_selection_dialog_isel_negative_range_executes_code(
    qtbot, start: int, stop: int, expected_slice: slice
) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    row = dialog.rows[2]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "isel")
    _set_combo_data(row.kind_combo, "range")
    assert row.index_start_spin.minimum() <= -data.sizes["beta"]
    assert row.index_stop_spin.minimum() <= -data.sizes["beta"]
    row.index_start_spin.setValue(start)
    row.index_stop_spin.setValue(stop)

    expected = data.isel(beta=expected_slice)
    assert dialog.source_operations() == [
        IselOperation(kwargs={"beta": expected_slice})
    ]
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.close()
    win.close()


@pytest.mark.parametrize(
    ("start_none", "stop_none", "expected_slice"),
    [
        (True, False, slice(None, 3)),
        (False, True, slice(1, None)),
        (True, True, slice(None, None, 2)),
    ],
)
@pytest.mark.parametrize(
    ("method", "row_index", "dim"),
    [
        ("isel", 0, "alpha"),
        ("sel", 1, "eV"),
        ("qsel", 2, "beta"),
    ],
)
def test_selection_dialog_open_ended_range_executes_code(
    qtbot,
    method: str,
    row_index: int,
    dim: str,
    start_none: bool,
    stop_none: bool,
    expected_slice: slice,
) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    row = dialog.rows[row_index]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, method)
    _set_combo_data(row.kind_combo, "range")
    if method == "isel":
        row.index_start_spin.setValue(1)
        row.index_stop_spin.setValue(3)
    else:
        row.value_start_spin.setValue(1.0)
        row.value_stop_spin.setValue(3.0)
    row.start_none_check.setChecked(start_none)
    row.stop_none_check.setChecked(stop_none)
    if expected_slice.step is not None:
        row.step_check.setChecked(True)
        row.step_spin.setValue(expected_slice.step)

    expected = getattr(data, method)(**{dim: expected_slice})
    assert row.start_stack.isEnabled() == (not start_none)
    assert row.stop_stack.isEnabled() == (not stop_none)
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )
    assert dialog.buttonBox.button(
        QtWidgets.QDialogButtonBox.StandardButton.Ok
    ).isEnabled()

    dialog.close()
    win.close()


def test_selection_dialog_formats_non_identifier_dim_as_mapping(qtbot) -> None:
    data = xr.DataArray(
        np.arange(3 * 4 * 5).reshape((3, 4, 5)).astype(float),
        dims=["Fake Motor", "eV", "beta"],
        coords={
            "Fake Motor": np.arange(3, dtype=float),
            "eV": np.arange(4, dtype=float),
            "beta": np.arange(5, dtype=float),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    row = dialog.rows[0]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "isel")
    row.index_start_spin.setValue(1)

    expected = data.isel({"Fake Motor": 1})
    assert dialog.make_code().startswith("data.isel({")
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.close()
    win.close()


@pytest.mark.parametrize("method", ["sel", "qsel"])
def test_selection_dialog_label_range_step_executes_code(qtbot, method: str) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    row = dialog.rows[1]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, method)
    _set_combo_data(row.kind_combo, "range")
    row.value_start_spin.setValue(0.0)
    row.value_stop_spin.setValue(3.0)
    row.step_check.setChecked(True)
    row.step_spin.setValue(2)

    expected = getattr(data, method)(eV=slice(0.0, 3.0, 2))
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.close()
    win.close()


def test_selection_dialog_sel_range_executes_code(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    row = dialog.rows[1]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "sel")
    _set_combo_data(row.kind_combo, "range")
    row.value_start_spin.setValue(1.0)
    row.value_stop_spin.setValue(3.0)

    expected = data.sel(eV=slice(1.0, 3.0))
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.close()
    win.close()


def test_selection_dialog_restore_stepped_selection_operation(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    operation = IselOperation(kwargs={"alpha": slice(0, 3, 2)})
    dialog.restore_transform_operation(operation)

    row = dialog.rows[0]
    assert row.use_check.isChecked()
    assert row.step_check.isChecked()
    assert row.step_spin.value() == 2
    assert dialog.source_operations() == [operation]
    expected = data.isel(alpha=slice(0, 3, 2))
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)

    dialog.close()
    win.close()


def test_selection_dialog_restore_negative_isel_indexers(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    point_operation = IselOperation(kwargs={"alpha": -1})
    dialog.restore_transform_operation(point_operation)
    alpha_row = dialog.rows[0]
    assert alpha_row.use_check.isChecked()
    assert alpha_row.kind == "point"
    assert alpha_row.index_start_spin.value() == -1
    assert dialog.source_operations() == [point_operation]
    xarray.testing.assert_identical(
        dialog.process_data(dialog.public_data), data.isel(alpha=-1)
    )

    range_operation = IselOperation(kwargs={"beta": slice(-4, -1)})
    dialog.restore_transform_operation(range_operation)
    beta_row = dialog.rows[2]
    assert beta_row.use_check.isChecked()
    assert beta_row.kind == "range"
    assert beta_row.index_start_spin.value() == -4
    assert beta_row.index_stop_spin.value() == -1
    assert dialog.source_operations() == [range_operation]
    xarray.testing.assert_identical(
        dialog.process_data(dialog.public_data), data.isel(beta=slice(-4, -1))
    )

    dialog.close()
    win.close()


def test_selection_dialog_restore_selection_variants_and_rejects_invalid_steps(
    qtbot,
) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    sel_operation = SelOperation(kwargs={"eV": slice(1.0, 3.0)})
    dialog.restore_transform_operation(sel_operation)
    assert dialog.source_operations() == [sel_operation]

    qsel_operation = QSelOperation(kwargs={"beta": 2.0, "beta_width": 1.5})
    dialog.restore_transform_operation(qsel_operation)
    beta_row = next(row for row in dialog.rows if row.dim == "beta")
    assert beta_row.width_check.isChecked()
    assert beta_row.width_spin.value() == 1.5
    assert dialog.source_operations() == [qsel_operation]

    for operation, dim, start_none, stop_none, expected in (
        (
            IselOperation(kwargs={"alpha": slice(None, 3)}),
            "alpha",
            True,
            False,
            data.isel(alpha=slice(None, 3)),
        ),
        (
            SelOperation(kwargs={"eV": slice(1.0, None)}),
            "eV",
            False,
            True,
            data.sel(eV=slice(1.0, None)),
        ),
        (
            QSelOperation(kwargs={"beta": slice(None, None, 2)}),
            "beta",
            True,
            True,
            data.qsel(beta=slice(None, None, 2)),
        ),
    ):
        dialog.restore_transform_operation(operation)
        row = next(row for row in dialog.rows if row.dim == dim)
        assert row.use_check.isChecked()
        assert row.kind == "range"
        assert row.start_none_check.isChecked() is start_none
        assert row.stop_none_check.isChecked() is stop_none
        assert row.start_stack.isEnabled() == (not start_none)
        assert row.stop_stack.isEnabled() == (not stop_none)
        assert dialog.source_operations() == [operation]
        xarray.testing.assert_identical(
            dialog.process_data(dialog.public_data), expected
        )

    with pytest.raises(ValueError, match="integer strides"):
        dialog.restore_transform_operation(
            IselOperation(kwargs={"alpha": slice(0, 3, 1.5)})
        )
    with pytest.raises(ValueError, match="Reverse or zero-step"):
        dialog.restore_transform_operation(
            IselOperation(kwargs={"alpha": slice(0, 3, 0)})
        )
    with pytest.raises(ValueError, match="not available"):
        dialog.restore_transform_operation(SelOperation(kwargs={"missing": 1.0}))

    dialog.close()
    win.close()


def test_selection_dialog_descending_range_step_restore(qtbot) -> None:
    data = xr.DataArray(
        np.arange(5, dtype=float),
        dims=("x",),
        coords={"x": np.arange(5.0, 0.0, -1.0)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)
    row = dialog.rows[0]

    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "sel")
    _set_combo_data(row.kind_combo, "range")
    row.value_start_spin.setValue(2.0)
    row.value_stop_spin.setValue(4.0)
    row.step_check.setChecked(True)
    row.step_spin.setValue(2)

    assert row.indexer() == ("x", slice(4.0, 2.0, 2))

    dialog.close()
    win.close()


def _restore_dialog_data() -> xr.DataArray:
    return xr.DataArray(
        np.arange(20, dtype=float).reshape((4, 5)),
        dims=("x", "y"),
        coords={
            "x": np.arange(4.0),
            "y": np.arange(5.0),
            "kx": ("x", np.linspace(-0.2, 0.2, 4)),
            "ky": ("y", np.linspace(-0.3, 0.3, 5)),
            "temperature": ("x", [20.0, 10.0, 30.0, 15.0]),
        },
        attrs={"note": "old"},
        name="scan",
    )


@pytest.mark.parametrize(
    ("dialog_cls", "operation", "expected"),
    [
        (
            AggregateDialog,
            parse_tool_provenance_operation({"op": "average", "dims": ["x"]}),
            QSelAggregationOperation(dims=("x",), func="mean"),
        ),
        (
            AggregateDialog,
            QSelAggregationOperation(dims=("y",), func="sum"),
            QSelAggregationOperation(dims=("y",), func="sum"),
        ),
        (
            InterpolationDialog,
            InterpolationOperation(
                dim="x",
                values=[0.0, 1.5, 3.0],
                method="linear",
            ),
            InterpolationOperation(
                dim="x",
                values=[0.0, 1.5, 3.0],
                method="linear",
            ),
        ),
        (
            LeadingEdgeDialog,
            LeadingEdgeOperation(
                dim="x",
                fraction=0.4,
                direction="positive",
            ),
            LeadingEdgeOperation(
                dim="x",
                fraction=0.4,
                direction="positive",
            ),
        ),
        (
            CoarsenDialog,
            CoarsenOperation(
                dim={"x": 2},
                boundary="trim",
                side="left",
                coord_func="mean",
                reducer="sum",
            ),
            CoarsenOperation(
                dim={"x": 2},
                boundary="trim",
                side="left",
                coord_func="mean",
                reducer="sum",
            ),
        ),
        (
            ThinDialog,
            ThinOperation(mode="global", factor=2),
            ThinOperation(mode="global", factor=2),
        ),
        (
            ThinDialog,
            ThinOperation(mode="per_dim", factors={"x": 2}),
            ThinOperation(mode="per_dim", factors={"x": 2}),
        ),
        (
            SymmetrizeDialog,
            SymmetrizeOperation(
                dim="x",
                center=1.0,
                part="below",
                mode="full",
                subtract=True,
                average=True,
            ),
            SymmetrizeOperation(
                dim="x",
                center=1.0,
                part="below",
                mode="full",
                subtract=True,
                average=True,
            ),
        ),
        (
            SymmetrizeNfoldDialog,
            SymmetrizeNfoldOperation(
                fold=4,
                axes=("x", "y"),
                center={"x": 1.0, "y": 2.0},
                reshape=False,
                order=2,
            ),
            SymmetrizeNfoldOperation(
                fold=4,
                axes=("x", "y"),
                center={"x": 1.0, "y": 2.0},
                reshape=False,
                order=2,
            ),
        ),
        (
            DivideByCoordDialog,
            DivideByCoordOperation(coord_name="temperature"),
            DivideByCoordOperation(coord_name="temperature"),
        ),
        (
            SwapDimsDialog,
            SwapDimsOperation(mapping={"x": "kx"}),
            SwapDimsOperation(mapping={"x": "kx"}, require_coords=True),
        ),
        (
            RenameDimsCoordsDialog,
            RenameDimsCoordsOperation(mapping={"x": "x_new"}),
            RenameDimsCoordsOperation(mapping={"x": "x_new"}),
        ),
        (
            AssignCoordsDialog,
            AffineCoordOperation(coord_name="x", scale=2.0, offset=1.0),
            AffineCoordOperation(coord_name="x", scale=2.0, offset=1.0),
        ),
        (
            AssignCoordsDialog,
            AssignCoordsOperation(coord_name="x", values=[0.0, 1.0, 2.0, 3.0]),
            AssignCoordsOperation(coord_name="x", values=[0.0, 1.0, 2.0, 3.0]),
        ),
        (
            AssignCoordsDialog,
            AssignScalarCoordOperation(coord_name="sample_temp", value=20.0),
            AssignScalarCoordOperation(
                coord_name="sample_temp", value=20.0, add_only=True
            ),
        ),
        (
            AssignCoordsDialog,
            AssignCoord1DOperation(
                coord_name="kx_new",
                dim="x",
                values=[0.0, 0.1, 0.2, 0.3],
            ),
            AssignCoord1DOperation(
                coord_name="kx_new",
                dim="x",
                values=[0.0, 0.1, 0.2, 0.3],
                add_only=True,
            ),
        ),
        (
            AssignAttrsDialog,
            AssignAttrsOperation(attrs={"note": "edited", "temperature": 20.0}),
            AssignAttrsOperation(attrs={"note": "edited", "temperature": 20.0}),
        ),
    ],
)
def test_transform_dialog_restore_operation_roundtrip(
    qtbot,
    dialog_cls: type[imagetool_dialogs.DataTransformDialog],
    operation: ToolProvenanceOperation,
    expected: ToolProvenanceOperation,
) -> None:
    win = itool(_restore_dialog_data(), execute=False)
    qtbot.addWidget(win)
    dialog = dialog_cls(win.slicer_area)
    qtbot.addWidget(dialog)

    dialog.restore_transform_operation(operation)

    assert dialog.source_transform_operation() == expected

    dialog.close()
    win.close()


def test_coordinate_edit_can_replace_only_its_recorded_coordinate(qtbot, monkeypatch):
    data = _restore_dialog_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = AssignCoordsDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)
    original = AssignCoord1DOperation(
        coord_name="x", dim="x", values=[0.0, 1.0, 3.0, 2.0], preserve_order=False
    )
    dialog.restore_transform_operation(original)
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *_: warnings.append(True)
    )
    dialog._add_name_edit.setText("kx")
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
    assert warnings

    dialog._add_name_edit.setText("x")
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    xr.testing.assert_identical(
        dialog.source_transform_operation().apply(data), original.apply(data)
    )


def test_aggregate_edit_preserves_recorded_dimension_order(qtbot) -> None:
    data = _restore_dialog_data().expand_dims(z=[0.0, 1.0])
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = AggregateDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)
    dialog.restore_transform_operation(
        parse_tool_provenance_operation({"op": "average", "dims": ["y", "x"]})
    )
    _set_combo_data(dialog.reducer_combo, "sum")
    assert dialog.source_transform_operation() == QSelAggregationOperation(
        dims=("y", "x"), func="sum"
    )
    dialog.dim_checks["x"].setChecked(False)
    assert dialog.source_transform_operation() == QSelAggregationOperation(
        dims=("y",), func="sum"
    )


@pytest.mark.parametrize("name", ["hv", "pixels"])
def test_coordinate_editor_keeps_fractional_replacements_on_integer_inputs(
    qtbot, name
) -> None:
    data = _restore_dialog_data().assign_coords(hv=21, pixels=("x", [1, 2, 3, 4]))
    data.coords[name].attrs["units"] = "eV"
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = AssignCoordsDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    values = data.coords[name].values + 0.25
    operation = AssignCoordsOperation(coord_name=name, values=values)
    dialog.restore_transform_operation(operation)
    restored = dialog.source_transform_operation()
    assert restored == operation
    expected = data.assign_coords({name: data.coords[name].copy(data=values)})
    for result in (restored.apply(data), _exec_data_fragment(data, dialog.make_code())):
        xr.testing.assert_identical(result, expected)
        assert tuple(result.coords) == tuple(data.coords)


def test_assign_coords_restore_scalar_offset_requires_coordinate(qtbot) -> None:
    win = itool(_restore_dialog_data(), execute=False)
    qtbot.addWidget(win)
    dialog = AssignCoordsDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    with pytest.raises(ValueError, match="'hv' is not available"):
        dialog.restore_transform_operation(
            AffineCoordOperation(
                coord_name="x",
                scale=1.0,
                offset=0.0,
                offset_coord="hv",
                offset_coord_sign=-1,
            )
        )

    dialog.close()
    win.close()


def test_assign_coords_ignores_scalar_timedelta_offset(qtbot) -> None:
    data = _restore_dialog_data().assign_coords(
        hv=21.2,
        elapsed=np.timedelta64(1, "s"),
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = AssignCoordsDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    assert dialog.coord_widget.offset_coord_combo.findData("hv") >= 0
    assert dialog.coord_widget.offset_coord_combo.findData("elapsed") == -1

    dialog.close()
    win.close()


def test_squeeze_dialog_restore_operation_roundtrip(qtbot) -> None:
    data = xr.DataArray(
        np.arange(15, dtype=float).reshape((1, 3, 1, 5)),
        dims=("scan", "pol", "delay", "eV"),
        coords={
            "scan": [0.0],
            "pol": np.arange(3, dtype=float),
            "delay": [1.0],
            "eV": np.arange(5, dtype=float),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SqueezeDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    dialog.restore_transform_operation(SqueezeOperation(drop=True))
    assert dialog.source_transform_operation() == SqueezeOperation(
        dims=("scan", "delay"),
        drop=True,
    )

    operation = SqueezeOperation(dims=("scan",), drop=True)
    dialog.restore_transform_operation(operation)

    assert dialog.source_transform_operation() == operation
    with pytest.raises(ValueError, match="not available"):
        dialog.restore_transform_operation(SqueezeOperation(dims=("pol",)))

    dialog.close()
    win.close()


def test_squeeze_dialog_validation_branches(qtbot, monkeypatch) -> None:
    warnings: list[tuple[object, ...]] = []

    def _record_warning(*args: object) -> QtWidgets.QMessageBox.StandardButton:
        warnings.append(args)
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    nonsingleton_data = xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)),
        dims=("x", "y"),
    )
    nonsingleton_win = itool(nonsingleton_data, execute=False)
    qtbot.addWidget(nonsingleton_win)
    nonsingleton_dialog = SqueezeDialog(nonsingleton_win.slicer_area)
    assert nonsingleton_dialog._validate() == QtWidgets.QDialog.DialogCode.Rejected
    assert len(warnings) == 1

    data = xr.DataArray(
        np.arange(15, dtype=float).reshape((1, 3, 1, 5)),
        dims=("scan", "pol", "delay", "eV"),
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SqueezeDialog(win.slicer_area)
    for check in dialog.dim_checks.values():
        check.setChecked(False)
    dialog.accept()
    assert len(warnings) == 2

    dialog.dim_checks["scan"].setChecked(True)
    with pytest.raises(ValueError, match="not available"):
        dialog.preflight_data(
            xr.DataArray(np.ones((3, 1, 5)), dims=("pol", "delay", "eV"))
        )
    with pytest.raises(ValueError, match="not size 1"):
        dialog.preflight_data(
            xr.DataArray(np.ones((2, 3, 1, 5)), dims=("scan", "pol", "delay", "eV"))
        )

    all_singleton_data = xr.DataArray(np.ones((1, 1)), dims=("x", "y"))
    all_singleton_win = itool(all_singleton_data, execute=False)
    qtbot.addWidget(all_singleton_win)
    all_singleton_dialog = SqueezeDialog(all_singleton_win.slicer_area)
    all_singleton_dialog.accept()
    assert len(warnings) == 3

    for win_obj in (nonsingleton_win, win, all_singleton_win):
        win_obj.close()


def test_rotation_dialog_restore_operation_roundtrip_and_rejects_wrong_axes(
    qtbot,
) -> None:
    win = itool(_restore_dialog_data(), execute=False)
    qtbot.addWidget(win)
    dialog = RotationDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    axes = tuple(win.slicer_area.main_image.axis_dims_uniform)
    operation = RotateOperation(
        angle=12.5,
        axes=axes,
        center=(1.0, 2.0),
        reshape=False,
        order=2,
    )

    dialog.restore_transform_operation(operation)

    assert dialog.source_transform_operation() == operation
    with pytest.raises(ValueError, match="not currently visible"):
        dialog.restore_transform_operation(
            RotateOperation(angle=0.0, axes=("x", "z"), center=(0.0, 0.0))
        )

    dialog.close()
    win.close()


def test_symmetrize_nfold_restore_accepts_mapping_center(qtbot) -> None:
    win = itool(_restore_dialog_data(), execute=False)
    qtbot.addWidget(win)
    dialog = SymmetrizeNfoldDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    dialog.restore_transform_operation(
        SymmetrizeNfoldOperation(
            fold=3,
            axes=("x", "y"),
            center={"x": 1.0, "y": 2.0},
        )
    )

    assert [spin.value() for spin in dialog.center_spins] == [1.0, 2.0]
    with pytest.raises(ValueError, match="not currently visible"):
        dialog.restore_transform_operation(
            SymmetrizeNfoldOperation(fold=3, axes=("x", "z"))
        )

    dialog.close()
    win.close()


def test_restore_transform_operation_ignores_unrelated_operations(qtbot) -> None:
    win = itool(_restore_dialog_data(), execute=False)
    qtbot.addWidget(win)
    dialogs = [
        imagetool_dialogs.DataTransformDialog(win.slicer_area),
        ROIMaskDialog(win.slicer_area, provenance_edit_mode=True),
        ROIPathDialog(win.slicer_area, provenance_edit_mode=True),
        RotationDialog(win.slicer_area),
        AggregateDialog(win.slicer_area),
        InterpolationDialog(win.slicer_area),
        SortByDialog(win.slicer_area),
        LeadingEdgeDialog(win.slicer_area),
        CoarsenDialog(win.slicer_area),
        ThinDialog(win.slicer_area),
        SqueezeDialog(win.slicer_area),
        SymmetrizeDialog(win.slicer_area),
        SymmetrizeNfoldDialog(win.slicer_area),
        DivideByCoordDialog(win.slicer_area),
        SwapDimsDialog(win.slicer_area),
        RenameDimsCoordsDialog(win.slicer_area),
        AssignCoordsDialog(win.slicer_area),
        AssignAttrsDialog(win.slicer_area),
    ]
    for dialog in dialogs:
        qtbot.addWidget(dialog)

    unrelated = ScriptCodeOperation(label="script", code="derived = data")
    for dialog in dialogs:
        dialog.restore_transform_operation(unrelated)

    for dialog in dialogs:
        dialog.close()
    win.close()


def test_selection_dialog_qsel_range_ignores_cursor_width(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.array_slicer.set_bin(0, axis=2, value=3, update=True)
    dialog = SelectionDialog(win.slicer_area)
    for dialog_row in dialog.rows:
        dialog_row.use_check.setChecked(False)

    row = dialog.rows[2]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "qsel")
    _set_combo_data(row.kind_combo, "range")
    row.value_start_spin.setValue(1.0)
    row.value_stop_spin.setValue(3.0)

    expected = data.qsel(beta=slice(1.0, 3.0))
    assert row.width_check.isChecked()
    assert not row.width_widget.isEnabled()
    assert row.qsel_width_indexer() is None
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )
    assert dialog.buttonBox.button(
        QtWidgets.QDialogButtonBox.StandardButton.Ok
    ).isEnabled()

    dialog.close()
    win.close()


def test_selection_dialog_qsel_width_executes_code(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    row = dialog.rows[2]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "qsel")
    _set_combo_data(row.kind_combo, "point")
    row.value_start_spin.setValue(2.0)
    row.width_check.setChecked(True)
    row.width_spin.setValue(2.0)

    expected = data.qsel(beta=2.0, beta_width=2.0)
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.close()
    win.close()


def test_selection_dialog_qsel_exact_value_and_width(qtbot) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    value_literal = "2.000000000000001"
    width_literal = "2.000000000000001"
    row = dialog.rows[2]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "qsel")
    _set_combo_data(row.kind_combo, "point")
    _set_spinbox_text(row.value_start_spin, value_literal)
    row.width_check.setChecked(True)
    _set_spinbox_text(row.width_spin, width_literal)

    assert row.value_start_spin.text() == value_literal
    assert row.width_spin.text() == width_literal
    _, _, qsel_kwargs = dialog._selection_kwargs()
    assert qsel_kwargs["beta"] == float(value_literal)
    assert qsel_kwargs["beta_width"] == float(width_literal)

    expected = data.qsel(beta=float(value_literal), beta_width=float(width_literal))
    xarray.testing.assert_identical(dialog.process_data(dialog.public_data), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )

    dialog.close()
    win.close()


def test_selection_dialog_uses_public_nonuniform_dimensions(qtbot) -> None:
    data = xr.DataArray(
        np.arange(3 * 4 * 5).reshape((3, 4, 5)).astype(float),
        dims=["alpha", "eV", "beta"],
        coords={
            "alpha": np.array([0.1, 0.4, 0.8]),
            "eV": np.arange(4, dtype=float),
            "beta": np.arange(5, dtype=float),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    assert win.slicer_area.data.dims == ("alpha_idx", "eV", "beta")
    row = dialog.rows[0]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "qsel")
    row.value_start_spin.setValue(0.4)

    expected = data.qsel(alpha=0.4)
    selected = dialog.process_data(dialog.public_data)
    assert selected.dims == ("eV", "beta")
    xarray.testing.assert_identical(selected, expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected
    )
    spec = dialog.source_spec()
    assert spec.kind == "public_data"
    xarray.testing.assert_identical(
        spec.apply(win.slicer_area.displayed_data), expected
    )

    dialog.close()
    win.close()


def test_selection_dialog_menu_action_key(qtbot) -> None:
    win = itool(_TEST_DATA["2D"].copy(), execute=False)
    qtbot.addWidget(win)

    action = win.mnb.action_dict["selectDataAct"]
    assert action.isEnabled()

    win.close()


def test_selection_dialog_rejects_empty_selection(qtbot) -> None:
    win = itool(_TEST_DATA["2D"].copy(), execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    _clear_selection_dialog(dialog)

    assert dialog.source_operations() == []
    assert not dialog.buttonBox.button(
        QtWidgets.QDialogButtonBox.StandardButton.Ok
    ).isEnabled()

    dialog.close()
    win.close()


def test_selection_dialog_recovers_from_invalid_label_without_applying(
    qtbot, monkeypatch
) -> None:
    data = _selection_4d_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SelectionDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    _set_combo_data(dialog.launch_mode_combo, "replace")
    row = dialog.rows[-1]
    row.restore_indexer(method="sel", indexer=37.5)
    ok = dialog.buttonBox.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
    assert not ok.isEnabled()
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *_args: warnings.append(_args[-1])
    )
    dialog.accept()
    assert len(warnings) == 1
    assert warnings[0] in dialog.preview_label.text()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
    xr.testing.assert_identical(win.slicer_area.displayed_data, data)

    row.value_start_spin.setValue(40.0)
    assert ok.isEnabled()
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    xr.testing.assert_identical(win.slicer_area.displayed_data, data.sel(hv=40.0))


def test_average_dialog_rejects_empty_dimension_selection(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(3)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((title, text)),
    )

    dialog = AggregateDialog(win.slicer_area)
    dialog.accept()

    assert warnings == [
        ("No Dimensions Selected", "You need to select at least one dimension.")
    ]
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
    xarray.testing.assert_identical(win.slicer_area._data, data)

    dialog.close()
    win.close()


def test_transform_dialog_restores_filter_after_processing_error(
    qtbot, monkeypatch
) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(3)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    filter_operation = GaussianFilterOperation(sigma={"x": 1.0})
    win.slicer_area.apply_filter_operation(filter_operation)

    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda _parent, title, text, **_kwargs: errors.append((title, text)),
    )

    dialog = AggregateDialog(win.slicer_area)
    dialog.dim_checks["x"].setChecked(True)
    monkeypatch.setattr(
        dialog,
        "process_data",
        lambda _data: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    dialog.accept()

    assert errors == [("Error", "An error occurred while processing data.")]
    assert win.slicer_area._accepted_filter_provenance_operation == filter_operation

    dialog.close()
    win.close()


def test_transform_replace_composes_after_script_active_name(qtbot) -> None:
    source = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(3)},
        name="source",
    )
    displayed = (source + 1).rename("result")
    win = itool(displayed, execute=False)
    qtbot.addWidget(win)

    win.set_provenance_spec(
        script(
            ScriptCodeOperation(
                label="Compute intermediate result",
                code="result = data + 1",
            ),
            start_label="Start from current tool input data",
            active_name="result",
        )
    )

    dialog = AggregateDialog(win.slicer_area)
    dialog.dim_checks["x"].setChecked(True)
    dialog.launch_mode_combo.setCurrentText("Replace Current")
    dialog.accept()

    assert win.provenance_spec is not None
    code = win.provenance_spec.display_code()
    assert code.count("derived =") == 1
    assert "result =" not in code
    namespace = _exec_generated_code(code, {"data": source.copy(deep=True)})
    derived = namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xarray.testing.assert_identical(
        derived.rename(None), displayed.qsel.mean("x").rename(None)
    )

    dialog.close()
    win.close()


def test_average_dialog_launch_modes_for_standalone(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(60).reshape((3, 4, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={"x": np.arange(3), "y": np.arange(4), "z": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = AggregateDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    mode_labels = [
        dialog.launch_mode_combo.itemText(i)
        for i in range(dialog.launch_mode_combo.count())
    ]
    assert mode_labels == ["Replace Current", "Open Top-Level Window"]
    assert dialog.launch_mode == "detach"
    launched: list[xr.DataArray] = []
    monkeypatch.setattr(
        erlab.interactive,
        "itool",
        lambda *args, **kwargs: launched.append(kwargs["data"]) or None,
    )
    dialog.dim_checks["x"].setChecked(True)
    dialog.accept()
    xarray.testing.assert_identical(launched[0].rename(None), data.qsel.mean("x"))

    dialog_replace = AggregateDialog(win.slicer_area)
    qtbot.addWidget(dialog_replace)
    dialog_replace.dim_checks["y"].setChecked(True)
    dialog_replace.launch_mode_combo.setCurrentText("Replace Current")
    dialog_replace.accept()
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), data.qsel.mean("y")
    )

    win.close()


@pytest.mark.parametrize(
    "action", ["imageDerivativeAct", "denoiseAct", "removeMeshAct"]
)
def test_itool_image_transform_menu(qtbot, accept_dialog, monkeypatch, action) -> None:
    data = xr.DataArray(
        np.arange(1.0, 122.0).reshape(11, 11),
        dims=("alpha", "eV"),
        coords={"alpha": np.arange(11.0), "eV": np.arange(11.0) / 2},
        name="scan",
    )
    if action == "denoiseAct":
        from erlab.analysis.image.ml import _denoise

        monkeypatch.setattr(_denoise, "_load_session", lambda *a, **kw: (None, None))
        monkeypatch.setattr(_denoise, "_predict", lambda _s, image, _tta, **kw: image)
        expected = erlab.analysis.image.ml.denoise(data, resize=(7, 8), tta=False)
    elif action == "removeMeshAct":
        peaks = ((5, 5), (5, 7), (3, 5))
        expected = erlab.analysis.mesh.remove_mesh(
            data, first_order_peaks=peaks, order=1, n_pad=0, roi_hw=2
        )[1]
    else:
        expected = erlab.analysis.image.diffn(data, coord="eV", order=1)
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def configure(dialog):
        _set_combo_data(dialog.launch_mode_combo, "replace")
        if action == "denoiseAct":
            dialog.energy_spin.setValue(7)
            dialog.angle_spin.setValue(8)
            dialog.tta_check.setChecked(False)
        elif action == "removeMeshAct":
            assert dialog._first_order_peaks[0] == peaks[0]
            _set_combo_data(dialog.output_combo, "mesh")
            dialog.peak_spins[1][1].setValue(7)
            dialog.peak_spins[2][0].setValue(3)
            dialog.order_spin.setValue(1)
            dialog.n_pad_spin.setValue(0)
            dialog.roi_hw_spin.setValue(2)
            copied = _exec_generated_code(dialog.make_code(), {"data": data})
            xr.testing.assert_identical(copied["mesh"], expected)
            return
        else:
            _set_combo_data(dialog.dimension_combo, "eV")
            dialog.order_spin.setValue(1)
        xr.testing.assert_identical(
            _exec_data_fragment(data, dialog.make_code()), expected
        )

    accept_dialog(win.mnb.action_dict[action].trigger, pre_call=configure)
    xr.testing.assert_identical(win.slicer_area.displayed_data, expected)
    win.close()


@pytest.mark.parametrize(
    "dialog_type",
    [
        imagetool_dialogs._ImageDerivativeDialog,
        imagetool_dialogs._DenoiseDialog,
        imagetool_dialogs._RemoveMeshDialog,
    ],
)
def test_itool_image_transform_rejects_invalid_input(qtbot, monkeypatch, dialog_type):
    # The first axis is too short for the default derivative. Denoising needs
    # an energy axis. Mesh removal requires two peaks distinct from the center.
    energy = "y" if dialog_type is imagetool_dialogs._DenoiseDialog else "eV"
    data = xr.DataArray(np.ones((3, 5)), dims=("alpha", energy))
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = dialog_type(win.slicer_area)
    qtbot.addWidget(dialog)
    _set_combo_data(dialog.launch_mode_combo, "replace")
    messages = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, _title, text: messages.append(text),
    )
    dialog.accept()
    assert len(messages) == 1
    assert messages[0]
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
    assert not dialog._handle_process_error(RuntimeError())
    xr.testing.assert_identical(win.slicer_area.displayed_data, data)
    win.close()


def test_itool_uniform_interpolation_menu(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(4, 3),
        dims=("energy", "y"),
        coords={"energy": np.array([3.1, 2.5, 1.75, 0.2], dtype=np.float32)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    expected = data.interp(
        energy=np.linspace(*data.energy.values[[0, -1]].astype(float), 7)
    )

    def configure(dialog):
        dialog.dim_checks["energy"].setChecked(True)
        dialog.size_spins["energy"].setValue(7)
        dialog.launch_mode_combo.setCurrentIndex(
            dialog.launch_mode_combo.findData("replace")
        )
        xr.testing.assert_identical(
            _exec_data_fragment(data, dialog.make_code()), expected
        )

    accept_dialog(
        win.mnb.action_dict["uniformInterpolateAct"].trigger, pre_call=configure
    )
    xr.testing.assert_identical(win.slicer_area.displayed_data, expected)
    win.close()


def test_interpolation_method_edit_keeps_grid_dtype(qtbot) -> None:
    data = xr.DataArray(np.arange(12.0).reshape(4, 3), dims=("x", "y"))
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = InterpolationDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)
    grid = np.array([0.1, 2.7], dtype=np.float32)
    dialog.restore_transform_operation(InterpolationOperation(coords={"x": grid}))
    dialog.method_combo.setCurrentText("nearest")
    result = dialog.source_transform_operation().apply(data)
    assert result.x.dtype == grid.dtype
    xr.testing.assert_identical(result, data.interp(x=grid, method="nearest"))


def test_itool_interpolate(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((3, 2)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(3, dtype=float), "y": [10.0, 20.0]},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert "interpolateAct" in win.mnb.action_dict

    target = np.linspace(0.0, 2.0, 5)
    copied_code: list[str] = []

    def _set_dialog_params(dialog: InterpolationDialog) -> None:
        dialog.dim_combo.setCurrentText("x")
        dialog.coord_widget.count_spin.setValue(target.size)
        dialog._sigCodeCopied.connect(copied_code.append)
        dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._interpolate, pre_call=_set_dialog_params)
    assert copied_code == [pyperclip.paste()]

    expected = data.interp({"x": target}, method="linear")
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), expected.rename(None)
    )
    assert win.slicer_area._data.name == "scan"

    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()), expected
    )
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    derived = namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xarray.testing.assert_identical(derived.rename(None), expected.rename(None))

    win.close()


def test_itool_interpolate_nearest(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((3, 2)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(3, dtype=float), "y": [10.0, 20.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    target = np.array([0.2, 1.8])

    def _set_dialog_params(dialog: InterpolationDialog) -> None:
        dialog.method_combo.setCurrentText("nearest")
        dialog.coord_widget.count_spin.setValue(target.size)
        for row, value in enumerate(target):
            dialog.coord_widget.table.item(row, 0).setText(str(value))
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._interpolate, pre_call=_set_dialog_params)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None),
        data.interp({"x": target}, method="nearest").rename(None),
    )

    win.close()


def test_interpolation_dialog_restores_multiple_custom_coordinates(qtbot) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "eV"),
        coords={"x": [0.0, 1.0, 2.0], "eV": [-0.3, -0.2, -0.1, 0.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = InterpolationDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)
    operation = imagetool_dialogs.InterpolationOperation(
        coords={"x": [0.2, 0.5, 1.8], "eV": [-0.25, -0.15]}, method="nearest"
    )
    dialog.restore_transform_operation(operation)
    assert dialog.source_transform_operation() == operation
    dialog.dim_combo.setCurrentText("eV")
    assert dialog.coord_widget.spin0.value() == -0.25
    assert dialog.coord_widget.spin1.value() == -0.15
    dialog.coord_widget.table.item(0, 0).setText("-0.22")
    expected_coords = {"x": [0.2, 0.5, 1.8], "eV": [-0.22, -0.15]}
    actual = dialog.source_transform_operation()
    xr.testing.assert_identical(
        actual.apply(data), data.interp(expected_coords, method="nearest")
    )
    dialog.target_tabs.setCurrentIndex(1)
    assert not dialog.copy_button.isEnabled()
    assert not dialog.target_tool_selector.isEnabled()
    dialog.target_tabs.setCurrentIndex(0)
    assert dialog.copy_button.isEnabled()
    assert dialog.source_transform_operation() == actual
    xr.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), actual.apply(data)
    )
    single = imagetool_dialogs.InterpolationOperation(coords={"x": [0.25, 1.75]})
    dialog.restore_transform_operation(single)
    assert dialog.source_transform_operation() == single
    dialog.coord_widget.count_spin.setValue(4)
    np.testing.assert_allclose(
        dialog.coord_widget.new_coord, np.linspace(0.25, 1.75, 4)
    )


@pytest.mark.parametrize("paired", [False, True])
def test_interpolation_dialog_preserves_labeled_custom_indexers(qtbot, paired) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "eV"),
        coords={"x": [0.0, 1.0, 2.0], "eV": [-0.3, -0.2, -0.1, 0.0]},
    )
    indexer_coords = {
        "path": xr.DataArray(
            ["A", "B", "C"], dims="path", attrs={"description": "sample index"}
        ),
        "distance": xr.DataArray([0.0, 0.4, 1.0], dims="path", attrs={"units": "mm"}),
        "temperature": xr.DataArray(25.0, attrs={"units": "K"}),
    }
    energy = xr.DataArray(
        [-0.25, -0.18, -0.05],
        dims="path",
        coords=indexer_coords,
        attrs={"units": "eV", "source": "calibration"},
        name="target_energy",
    )
    targets = {"eV": energy}
    if paired:
        targets = {
            "x": xr.DataArray(
                [0.25, 0.9, 1.75],
                dims="path",
                coords=indexer_coords,
                attrs={"units": "mm", "source": "calibration"},
                name="target_position",
            ),
            **targets,
        }
    operation = InterpolationOperation(coords=targets, method="nearest")
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = InterpolationDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)
    dialog.restore_transform_operation(operation)
    if not paired:
        dialog.dim_combo.setCurrentText("x")
        assert dialog.coord_widget.count_spin.isEnabled()
        dialog.dim_combo.setCurrentText("eV")
    expected_targets = {}
    for dim, target in targets.items():
        dialog.dim_combo.setCurrentText(dim)
        assert dialog.coord_widget.count_spin.value() == target.size
        assert not dialog.coord_widget.count_spin.isEnabled()
        assert dialog.coord_widget.count_spin.toolTip()
        edited_values = target.values.copy()
        edited_values[0] = 0.5 if dim == "x" else -0.22
        dialog.coord_widget.table.item(0, 0).setText(str(edited_values[0]))
        expected_targets[dim] = target.copy(data=edited_values)

    edited = dialog.source_transform_operation()

    for dim, expected in expected_targets.items():
        assert isinstance(edited.decoded_coords[dim], xr.DataArray)
        xr.testing.assert_identical(edited.decoded_coords[dim], expected)
        xr.testing.assert_identical(operation.decoded_coords[dim], targets[dim])
    expected_result = data.interp(expected_targets, method="nearest")
    xr.testing.assert_identical(edited.apply(data), expected_result)
    assert edited.apply(data).dims == (("path",) if paired else ("x", "path"))
    xr.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), expected_result
    )

    dialog.dim_combo.setCurrentText("eV")
    dialog.coord_widget.reset_btn.click()
    assert dialog.coord_widget.count_spin.value() == energy.size
    assert not dialog.coord_widget.count_spin.isEnabled()
    reset = dialog.source_transform_operation()
    xr.testing.assert_identical(reset.decoded_coords["eV"], energy)

    plain = InterpolationOperation(coords={"x": [0.25, 1.75]})
    dialog.restore_transform_operation(plain)
    assert dialog.coord_widget.count_spin.isEnabled()
    assert not dialog.coord_widget.count_spin.toolTip()
    dialog.coord_widget.count_spin.setValue(5)
    restored_plain = dialog.source_transform_operation()
    assert isinstance(restored_plain.decoded_coords["x"], np.ndarray)
    np.testing.assert_allclose(
        restored_plain.decoded_coords["x"], np.linspace(0.25, 1.75, 5)
    )
    dialog.coord_widget.reset_btn.click()
    np.testing.assert_allclose(dialog.coord_widget.new_coord, data.x.values)


def test_interpolation_dialog_restores_recorded_target(qtbot) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "eV"),
        coords={"x": [0.0, 1.0, 2.0], "eV": [-0.3, -0.2, -0.1, 0.0]},
    )
    target = xr.DataArray(
        np.zeros((2, 2)),
        dims=("x", "eV"),
        coords={"x": [0.2, 1.8], "eV": [-0.25, -0.15]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = InterpolationDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)
    operation = imagetool_dialogs.InterpolationFromInputOperation(dimensions=("eV",))
    dialog.restore_manager_target(operation, None, recorded_data=target)
    assert dialog.source_transform_operation() == operation
    assert dialog.target_coords_table.rowCount() == 2
    assert dialog._target_dimensions == ("eV",)
    assert dialog.copy_button.isEnabled()
    namespace = _exec_generated_code(
        "result = " + dialog.make_code(), {"data": data, "target": target}
    )
    xr.testing.assert_identical(
        namespace["result"],
        data.interp(eV=target.eV),
    )
    code = dialog._copy_code_for_operations([operation], "target")
    namespace = _exec_generated_code(
        "result = " + code, {"target": data, "reference": target}
    )
    xr.testing.assert_identical(namespace["result"], data.interp(eV=target.eV))
    dialog.all_coords_check.click()
    assert dialog._target_dimensions is None
    assert dialog.source_transform_operation().dimensions is None
    dialog.all_coords_check.click()
    assert dialog._target_dimensions == ()
    assert not dialog.copy_button.isEnabled()
    with pytest.raises(ValueError, match="Select at least one coordinate"):
        dialog.source_transform_operation()
    dialog.all_coords_check.click()
    assert dialog.copy_button.isEnabled()
    assert dialog._target_dimensions is None


@pytest.mark.parametrize("accept", [False, True])
def test_interpolation_dialog_edits_recorded_target_without_manager(
    qtbot, accept_dialog, accept
) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "eV"),
        coords={"x": [0.0, 1.0, 2.0], "eV": [-0.3, -0.2, -0.1, 0.0]},
    )
    target = data.isel(x=[0, 2], eV=[0, 2])
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = InterpolationDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)
    operation = imagetool_dialogs.InterpolationFromInputOperation(dimensions=("eV",))
    dialog.restore_manager_target(operation, None, recorded_data=target)

    accept_dialog(
        dialog.exec,
        accept_call=(lambda current: current.accept() if accept else current.reject()),
    )

    assert dialog.result() == (
        QtWidgets.QDialog.DialogCode.Accepted
        if accept
        else QtWidgets.QDialog.DialogCode.Rejected
    )
    assert dialog.source_transform_operation() == operation
    xr.testing.assert_identical(win.slicer_area.displayed_data, data)


@pytest.mark.parametrize("values", [[0.25], [0.25, 0.5, 0.75]])
def test_interpolation_dialog_restores_delta_grid(qtbot, values) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0, 2.0], "y": [10.0, 20.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = InterpolationDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)
    dialog.coord_widget.mode_combo.setCurrentText("Delta")
    operation = InterpolationOperation(coords={"x": values})

    dialog.restore_transform_operation(operation)

    assert dialog.coord_widget.count_spin.value() == len(values)
    assert dialog.coord_widget.spin1.value() == pytest.approx(
        values[1] - values[0] if len(values) > 1 else 1.0
    )
    np.testing.assert_array_equal(dialog.coord_widget.new_coord, values)
    xr.testing.assert_identical(
        dialog.source_transform_operation().apply(data), operation.apply(data)
    )
    xr.testing.assert_identical(
        _exec_data_fragment(data, dialog.make_code()), operation.apply(data)
    )


@pytest.mark.parametrize(
    "coords",
    [
        {"unavailable": [0.0, 1.0]},
        {"x": [0.25, 1.75], "unavailable": [0.0, 1.0]},
    ],
)
def test_interpolation_dialog_rejects_unavailable_restored_dimensions(
    qtbot, coords
) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0, 2.0], "y": [10.0, 20.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = InterpolationDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)

    with pytest.raises(ValueError, match="Dimension 'unavailable' is not available"):
        dialog.restore_transform_operation(InterpolationOperation(coords=coords))

    xr.testing.assert_identical(win.slicer_area.displayed_data, data)
    valid = InterpolationOperation(coords={"x": [0.25, 1.75], "y": [12.0, 18.0]})
    dialog.restore_transform_operation(valid)
    assert dialog.source_transform_operation() == valid


def test_interpolation_dialog_rejects_invalid_source_in_multiple_grids(qtbot) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(3, 2),
        dims=("x", "y"),
        coords={"x": [0.0, 0.0, 1.0], "y": [10.0, 20.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = InterpolationDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)
    dialog.restore_transform_operation(
        InterpolationOperation(coords={"x": [0.25, 0.75], "y": [12.0, 18.0]})
    )
    dialog.dim_combo.setCurrentText("y")

    with pytest.raises(ValueError, match="coordinate values must be unique"):
        dialog.source_transform_operation()

    assert not dialog.make_code()
    xr.testing.assert_identical(win.slicer_area.displayed_data, data)


def test_itool_interpolate_exact_generated_coordinates(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((3, 2)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(3, dtype=float), "y": [10.0, 20.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    start_literal = "0.123456789012345"
    step_literal = "0.123456789012345"
    target = np.linspace(
        float(start_literal),
        float(start_literal) + 2 * float(step_literal),
        3,
    )

    def _set_dialog_params(dialog: InterpolationDialog) -> None:
        dialog.coord_widget.mode_combo.setCurrentText("Delta")
        _set_spinbox_text(dialog.coord_widget.spin0, start_literal)
        _set_spinbox_text(dialog.coord_widget.spin1, step_literal)
        assert dialog.coord_widget.spin0.text() == start_literal
        assert dialog.coord_widget.spin1.text() == step_literal
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._interpolate, pre_call=_set_dialog_params)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None),
        data.interp({"x": target}, method="linear").rename(None),
    )

    win.close()


def test_selection_dialog_maps_cursors_to_physical_dims_with_singletons(qtbot) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(1, 4, 3, 1, 1),
        dims=("a", "energy", "x", "b", "c"),
        coords={"energy": [0.0, 0.2, 0.8, 1.4], "x": np.arange(3.0)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.set_index(axis=0, value=2)
    dialog = SelectionDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    assert tuple(row.dim for row in dialog.rows) == data.dims
    assert tuple(
        dialog._current_selection_index(axis) for axis in range(data.ndim)
    ) == (0, 2, 1, 0, 0)
    assert len(dialog._selection_bin_values()) == data.ndim
    assert len(dialog._selection_binned()) == data.ndim
    row = dialog.rows[1]
    row.use_check.setChecked(True)
    _set_combo_data(row.method_combo, "isel")
    expected = data.isel(energy=2)
    xr.testing.assert_identical(dialog.source_spec().apply(data), expected)
    xr.testing.assert_identical(_exec_data_fragment(data, dialog.make_code()), expected)


def test_itool_interpolate_nonuniform_public_dims(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((3, 2)).astype(float),
        dims=["x", "y"],
        coords={"x": np.array([0.0, 0.4, 1.0]), "y": [10.0, 20.0]},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert win.slicer_area.data.dims == ("x_idx", "y")
    target = np.linspace(0.0, 1.0, 4)

    def _set_dialog_params(dialog: InterpolationDialog) -> None:
        assert dialog.dim_combo.currentText() == "x"
        dialog.coord_widget.count_spin.setValue(target.size)
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._interpolate, pre_call=_set_dialog_params)

    expected = data.interp({"x": target}, method="linear")
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), expected.rename(None)
    )
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    assert ".interp(" in display_code
    assert "x_idx" not in display_code
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    derived = namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xarray.testing.assert_identical(derived.rename(None), expected.rename(None))

    win.close()


def test_itool_sortby(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((4, 3)).astype(float),
        dims=("x", "y"),
        coords={
            "x": [2.0, 0.0, 1.0, 3.0],
            "y": [0.0, 1.0, 2.0],
            "temperature": ("x", [20.0, 10.0, 15.0, 5.0]),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _check_key(dialog: SortByDialog, key: str) -> None:
        for row in range(dialog.key_table.rowCount()):
            item = dialog.key_table.item(row, 0)
            if item is not None and item.data(QtCore.Qt.ItemDataRole.UserRole) == key:
                item.setCheckState(QtCore.Qt.CheckState.Checked)
                dialog.key_table.selectRow(row)
                return
        raise AssertionError(f"Missing sort key {key!r}")

    def _set_dialog_params(dialog: SortByDialog) -> None:
        _check_key(dialog, "temperature")
        dialog.ascending_combo.setCurrentIndex(
            dialog.ascending_combo.findData(False, QtCore.Qt.ItemDataRole.UserRole)
        )
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._sort_by, pre_call=_set_dialog_params)

    expected = data.sortby("temperature", ascending=False)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), expected.rename(None)
    )
    assert win.slicer_area._data.name == "scan"
    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()), expected
    )

    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    derived = namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xarray.testing.assert_identical(derived.rename(None), expected.rename(None))

    win.close()


def test_itool_sortby_nonuniform_public_dims(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((4, 3)).astype(float),
        dims=("x", "y"),
        coords={
            "x": np.array([2.0, 0.0, 1.0, 3.0]),
            "y": np.arange(3),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert win.slicer_area.data.dims == ("x_idx", "y")

    def _set_dialog_params(dialog: SortByDialog) -> None:
        keys = [
            dialog.key_table.item(row, 0).data(QtCore.Qt.ItemDataRole.UserRole)
            for row in range(dialog.key_table.rowCount())
            if dialog.key_table.item(row, 0) is not None
        ]
        assert "x" in keys
        assert "x_idx" not in keys
        for row, key in enumerate(keys):
            if key == "x":
                item = dialog.key_table.item(row, 0)
                assert item is not None
                item.setCheckState(QtCore.Qt.CheckState.Checked)
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._sort_by, pre_call=_set_dialog_params)

    expected = data.sortby("x")
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), expected.rename(None)
    )
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    assert ".sortby(" in display_code
    assert "x_idx" not in display_code
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    derived = namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xarray.testing.assert_identical(derived.rename(None), expected.rename(None))

    win.close()


def test_sortby_dialog_public_dim_order_and_coord_filters(qtbot) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((4, 3)).astype(float),
        dims=("x", "y"),
        coords={
            "x": np.array([2.0, 0.0, 1.0, 3.0]),
            "y": np.arange(3),
            "temperature": ("x", [20.0, 10.0, 15.0, 5.0]),
            "sample_id": 1,
            "mesh": (("x", "y"), np.ones((4, 3))),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.swap_axes(0, 1)

    dialog = SortByDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    keys = [
        item.data(QtCore.Qt.ItemDataRole.UserRole)
        for row in range(dialog.key_table.rowCount())
        if (item := dialog.key_table.item(row, 0)) is not None
    ]

    assert keys[:2] == list(data.dims)
    assert "temperature" in keys
    assert "sample_id" not in keys
    assert "mesh" not in keys

    dialog.close()
    win.close()


def test_sortby_dialog_key_table_order_and_empty_items(qtbot) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((4, 3)).astype(float),
        dims=("x", "y"),
        coords={
            "x": [0.0, 1.0, 2.0, 3.0],
            "y": [0.0, 1.0, 2.0],
            "temperature": ("x", [20.0, 10.0, 15.0, 5.0]),
            "pressure": ("x", [3.0, 1.0, 2.0, 4.0]),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SortByDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    def table_keys() -> list[collections.abc.Hashable]:
        return [
            item.data(QtCore.Qt.ItemDataRole.UserRole)
            for row in range(dialog.key_table.rowCount())
            if (item := dialog.key_table.item(row, 0)) is not None
        ]

    initial_keys = table_keys()
    assert initial_keys[:4] == ["x", "y", "temperature", "pressure"]
    with pytest.raises(ValueError, match="No sort keys selected"):
        dialog.source_transform_operation()

    removed_item = dialog.key_table.takeItem(0, 0)
    assert removed_item is not None
    assert dialog._sort_keys == ()
    dialog.key_table.setItem(0, 0, removed_item)

    dialog.key_table.selectRow(0)
    dialog._move_selected_row(-1)
    assert table_keys() == initial_keys

    dialog.key_table.selectRow(initial_keys.index("temperature"))
    dialog._move_selected_row(-1)
    assert table_keys()[:4] == ["x", "temperature", "y", "pressure"]
    dialog._move_selected_row(1)
    assert table_keys() == initial_keys

    dialog.key_table.selectRow(dialog.key_table.rowCount() - 1)
    dialog._move_selected_row(1)
    assert table_keys() == initial_keys

    for key in ("y", "temperature"):
        item = dialog.key_table.item(table_keys().index(key), 0)
        assert item is not None
        item.setCheckState(QtCore.Qt.CheckState.Checked)
    dialog.key_table.selectRow(table_keys().index("temperature"))
    dialog._move_selected_row(-1)
    operation = dialog.source_transform_operation()
    assert operation.variables == ("temperature", "y")

    restored_operation = SortByOperation(
        variables=("pressure", "temperature"),
        ascending=False,
    )
    dialog.restore_transform_operation(restored_operation)
    assert table_keys()[:4] == ["pressure", "temperature", "x", "y"]
    assert dialog.source_transform_operation() == restored_operation

    empty_item_dialog = SortByDialog(win.slicer_area)
    qtbot.addWidget(empty_item_dialog)
    empty_item_dialog.key_table.selectRow(1)
    assert empty_item_dialog.key_table.takeItem(1, 0) is not None
    empty_item_dialog._move_selected_row(-1)

    empty_item_dialog.close()
    dialog.close()
    win.close()


def test_sortby_dialog_accept_requires_key(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0], "y": [0.0, 1.0, 2.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = SortByDialog(win.slicer_area)
    warnings_shown: list[tuple[QtWidgets.QWidget | None, str, str]] = []

    def record_warning(
        parent: QtWidgets.QWidget | None,
        title: str,
        text: str,
    ) -> QtWidgets.QMessageBox.StandardButton:
        warnings_shown.append((parent, title, text))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", record_warning)

    with pytest.raises(ValueError, match="No sort keys selected"):
        dialog.source_transform_operation()
    dialog.accept()

    assert warnings_shown
    assert dialog.result() != QtWidgets.QDialog.DialogCode.Accepted

    dialog.close()
    win.close()


def test_itool_leading_edge(qtbot, accept_dialog) -> None:
    ev = np.linspace(0.0, 4.0, 5)
    data = xr.DataArray(
        np.vstack([4.0 - ev, 8.0 - 2.0 * ev, 2.0 - 0.5 * ev]),
        dims=["x", "eV"],
        coords={"x": np.arange(3), "eV": ev},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert "leadingEdgeAct" in win.mnb.action_dict

    def _set_dialog_params(dialog: LeadingEdgeDialog) -> None:
        assert dialog.dim_combo.currentData(QtCore.Qt.ItemDataRole.UserRole) == "eV"
        dialog.fraction_spin.setValue(0.5)
        dialog.direction_combo.setCurrentIndex(
            dialog.direction_combo.findData("positive", QtCore.Qt.ItemDataRole.UserRole)
        )
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._leading_edge, pre_call=_set_dialog_params)

    expected = erlab.analysis.interpolate.leading_edge(data)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), expected.rename(None)
    )
    assert win.slicer_area._data.name == "scan"
    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()), expected
    )

    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    derived = namespace["derived"]
    assert isinstance(derived, xr.DataArray)
    xarray.testing.assert_identical(derived.rename(None), expected.rename(None))

    win.close()


def test_leading_edge_dialog_rejects_no_dimension(qtbot, monkeypatch) -> None:
    ev = np.linspace(0.0, 4.0, 5)
    data = xr.DataArray(
        np.vstack([4.0 - ev, 8.0 - 2.0 * ev]),
        dims=["x", "eV"],
        coords={"x": np.arange(2), "eV": ev},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = LeadingEdgeDialog(win.slicer_area)
    dialog.launch_mode_combo.setCurrentText("Replace Current")
    dialog.dim_combo.setCurrentIndex(-1)

    warning_calls: list[tuple[object, ...]] = []

    def _record_warning(*args, **kwargs):
        warning_calls.append(args)
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)
    assert dialog.make_code() == ""
    with pytest.raises(ValueError, match="No dimension selected"):
        dialog.source_transform_operation()
    dialog.accept()

    assert len(warning_calls) == 1
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


def test_leading_edge_dialog_defaults_to_first_dimension(qtbot) -> None:
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape((2, 3)),
        dims=["1 axis", "energy"],
        coords={"1 axis": np.arange(2), "energy": np.arange(3)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = LeadingEdgeDialog(win.slicer_area)

    assert dialog.dim_combo.currentData(QtCore.Qt.ItemDataRole.UserRole) == "1 axis"

    dialog.close()
    win.close()


@pytest.mark.parametrize(
    "coord",
    [
        np.zeros((2, 2)),
        np.array(["a", "b"]),
        np.array([1j, 2j]),
        np.array([0.0, np.nan]),
        np.array([0.0, 0.0]),
    ],
)
def test_leading_edge_dialog_source_coord_validation(qtbot, coord) -> None:
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape((2, 3)),
        dims=["x", "eV"],
        coords={"x": np.arange(2), "eV": np.arange(3)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = LeadingEdgeDialog(win.slicer_area)
    invalid = xr.DataArray(
        np.ones((2, 2)),
        dims=("x", "eV"),
        coords={"eV": (("x", "eV"), coord) if coord.ndim == 2 else coord},
    )
    with pytest.raises(ValueError, match="coordinate"):
        dialog._validate_input(invalid)

    dialog.close()
    win.close()


def test_leading_edge_rejects_scalar_result(qtbot, monkeypatch) -> None:
    data = xr.DataArray([1.0, 3.0, 1.0], dims="eV", coords={"eV": [-1.0, 0.0, 1.0]})
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = LeadingEdgeDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    dialog.accept()
    assert "at least two dimensions" in warnings.pop()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
    xr.testing.assert_identical(win.slicer_area.displayed_data, data)


def test_leading_edge_dialog_rejects_invalid_source_coord(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(10, dtype=float).reshape((2, 5)),
        dims=["x", "eV"],
        coords={"x": np.arange(2), "eV": np.array([0.0, 1.0, 1.0, 2.0, 3.0])},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = LeadingEdgeDialog(win.slicer_area)
    dialog.launch_mode_combo.setCurrentText("Replace Current")

    warning_calls: list[tuple[object, ...]] = []

    def _record_warning(*args, **kwargs):
        warning_calls.append(args)
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)
    assert dialog.make_code() == ""
    dialog.accept()

    assert len(warning_calls) == 1
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


def test_leading_edge_dialog_make_code_suppresses_operation_errors(
    qtbot, monkeypatch
) -> None:
    data = xr.DataArray(
        np.arange(10, dtype=float).reshape((2, 5)),
        dims=["x", "eV"],
        coords={"x": np.arange(2), "eV": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = LeadingEdgeDialog(win.slicer_area)

    def _raise_operation_error():
        raise RuntimeError

    monkeypatch.setattr(dialog, "source_transform_operation", _raise_operation_error)
    assert dialog.make_code() == ""

    dialog.close()
    win.close()


def test_interpolation_dialog_rejects_invalid_target_values(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((3, 2)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(3, dtype=float), "y": [10.0, 20.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = InterpolationDialog(win.slicer_area)
    dialog.launch_mode_combo.setCurrentText("Replace Current")
    dialog.coord_widget.table.item(0, 0).setText("bad")

    dialogs: list[typing.Any] = []

    class _RecordingMessageDialog:
        def __init__(self, parent=None, **kwargs) -> None:
            self.parent = parent
            self.kwargs = kwargs
            dialogs.append(self)

        def exec(self) -> int:
            return int(QtWidgets.QDialog.DialogCode.Accepted)

    monkeypatch.setattr(
        erlab.interactive.utils, "MessageDialog", _RecordingMessageDialog
    )
    dialog.accept()

    assert len(dialogs) == 1
    assert dialogs[0].kwargs["title"] == "Invalid Target Coordinates"
    assert dialogs[0].kwargs["text"] == "Invalid value in row 0: bad"
    assert "Traceback" in dialogs[0].kwargs["detailed_text"]
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


def test_interpolation_dialog_edge_validation_paths(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((3, 2)).astype(float),
        dims=["x", "y"],
        coords={"x": np.array([0.0, 0.0, 1.0]), "y": [10.0, 20.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = InterpolationDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.launch_mode_combo.setCurrentText("Replace Current")

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    dialog.dim_combo.setCurrentIndex(-1)
    assert dialog.make_code() == ""
    with pytest.raises(ValueError, match="No dimension selected"):
        dialog.source_transform_operation()
    dialog.accept()

    dialog.dim_combo.setCurrentText("x")
    assert dialog.make_code() == ""
    dialog.accept()

    assert warnings == [
        ("No Dimension Selected", "Choose a dimension to interpolate."),
        (
            "Invalid Source Coordinate",
            "The selected dimension coordinate values must be unique.",
        ),
    ]
    xarray.testing.assert_identical(
        erlab.utils.array._restore_nonuniform_dims(win.slicer_area._data).rename(None),
        data,
    )

    dialog.close()
    win.close()


def test_itool_full_data_child_updates_keep_source_order(qtbot) -> None:
    data = _TEST_DATA["2D"].copy(deep=True)
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    win.slicer_area.transpose_main_image()
    assert win.slicer_area.data.dims == ("eV", "alpha")

    win.slicer_area.open_in_meshtool()
    qtbot.wait_until(lambda: len(win.slicer_area._associated_tools) == 1, timeout=5000)
    child = next(iter(win.slicer_area._associated_tools.values()))
    xarray.testing.assert_identical(child.tool_data, data)

    replaced = data.copy(deep=True)
    replaced.data = np.asarray(replaced.data) * 2

    with qtbot.wait_signal(win.slicer_area.sigSourceDataReplaced):
        win.slicer_area.replace_source_data(replaced)

    qtbot.wait_until(lambda: child.source_state == "stale", timeout=5000)
    assert child._update_from_input_source() is True
    xarray.testing.assert_identical(child.tool_data, replaced)

    child.set_script_inputs(
        child.script_inputs,
        primary_input=child.primary_input,
        auto_update=True,
        state="fresh",
    )
    replaced2 = replaced.copy(deep=True)
    replaced2.data = np.asarray(replaced2.data) + 5

    with qtbot.wait_signal(win.slicer_area.sigSourceDataReplaced):
        win.slicer_area.replace_source_data(replaced2)

    qtbot.wait_until(lambda: child.source_state == "fresh", timeout=5000)
    xarray.testing.assert_identical(child.tool_data, replaced2)


def test_itool_coarsen(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(120).reshape((5, 6, 4)).astype(float),
        dims=["x", "y", "z"],
        coords={"x": np.arange(5), "y": np.arange(6), "z": np.arange(4)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: CoarsenDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        dialog.dim_checks["y"].setChecked(True)
        dialog.window_spins["x"].setValue(2)
        dialog.window_spins["y"].setValue(4)
        dialog.boundary_combo.setCurrentText("trim")
        dialog.side_combo.setCurrentText("right")
        dialog.coord_func_combo.setCurrentText("min")
        dialog.reducer_combo.setCurrentText("sum")
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._coarsen, pre_call=_set_dialog_params)
    expected = data.coarsen(
        x=2, y=4, boundary="trim", side="right", coord_func="min"
    ).sum()
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()), expected
    )
    win.close()


def test_itool_coarsen_nonuniform_public_dims(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(30).reshape((5, 6)).astype(float),
        dims=["x", "y"],
        coords={"x": np.array([0.0, 0.3, 0.9, 1.4, 2.2]), "y": np.arange(6)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert win.slicer_area.data.dims == ("x_idx", "y")

    def _set_dialog_params(dialog: CoarsenDialog) -> None:
        assert "x" in dialog.dim_checks
        assert "x_idx" not in dialog.dim_checks
        dialog.dim_checks["x"].setChecked(True)
        dialog.window_spins["x"].setValue(2)
        assert dialog.boundary_combo.currentText() == "trim"
        assert dialog.coord_func_combo.currentText() == "mean"
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._coarsen, pre_call=_set_dialog_params)
    expected = data.coarsen(x=2, boundary="trim", side="left", coord_func="mean").mean()
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), expected)
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    assert "x_idx" not in display_code
    namespace = _exec_generated_code(display_code, {"data": data})
    xarray.testing.assert_identical(namespace["derived"], expected)

    win.close()


def test_coarsen_dialog_make_code_uses_watched_data_name(qtbot, monkeypatch) -> None:
    data = xr.DataArray(np.arange(12).reshape((3, 4)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = CoarsenDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.dim_checks["x"].setChecked(True)
    dialog.window_spins["x"].setValue(2)

    monkeypatch.setattr(
        type(win.slicer_area),
        "watched_data_name",
        property(lambda _self: "my_data"),
    )

    namespace = _exec_generated_code(
        f"result = {dialog.make_code()}",
        {"my_data": data.copy(deep=True)},
    )
    result = namespace["result"]
    assert isinstance(result, xr.DataArray)
    xarray.testing.assert_identical(
        result,
        data.coarsen(x=2, boundary="trim").mean(),
    )

    dialog.close()
    win.close()


def test_itool_thin(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(120).reshape((5, 6, 4)).astype(float),
        dims=["x", "y", "z"],
        coords={"x": np.arange(5), "y": np.arange(6), "z": np.arange(4)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: ThinDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        dialog.factor_spins["x"].setValue(1)
        dialog.dim_checks["y"].setChecked(True)
        dialog.factor_spins["y"].setValue(3)
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._thin, pre_call=_set_dialog_params)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None),
        data.thin(y=3),
    )

    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()),
        data.thin(y=3),
    )
    win.close()


def test_itool_thin_global_factor(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(120).reshape((5, 6, 4)).astype(float),
        dims=["x", "y", "z"],
        coords={"x": np.arange(5), "y": np.arange(6), "z": np.arange(4)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: ThinDialog) -> None:
        dialog.global_radio.setChecked(True)
        dialog.global_spin.setValue(2)
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._thin, pre_call=_set_dialog_params)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None),
        data.thin(2),
    )

    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()),
        data.thin(2),
    )
    win.close()


def test_itool_thin_nonuniform_public_dims(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(30).reshape((5, 6)).astype(float),
        dims=["x", "y"],
        coords={"x": np.array([0.0, 0.3, 0.9, 1.4, 2.2]), "y": np.arange(6)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert win.slicer_area.data.dims == ("x_idx", "y")

    def _set_dialog_params(dialog: ThinDialog) -> None:
        assert "x" in dialog.dim_checks
        assert "x_idx" not in dialog.dim_checks
        dialog.dim_checks["x"].setChecked(True)
        dialog.factor_spins["x"].setValue(2)
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._thin, pre_call=_set_dialog_params)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None),
        data.thin(x=2),
    )
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    assert "thin(x=2)" in display_code
    assert "x_idx" not in display_code

    win.close()


def test_itool_squeeze_dialog(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(15, dtype=float).reshape((1, 3, 1, 5)),
        dims=("scan", "pol", "delay", "eV"),
        coords={
            "scan": [0.0],
            "pol": np.arange(3, dtype=float),
            "delay": [1.0],
            "eV": np.arange(5, dtype=float),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert "squeezeAct" in win.mnb.action_dict

    def _set_dialog_params(dialog: SqueezeDialog) -> None:
        assert tuple(dialog.dim_checks) == ("scan", "delay")
        dialog.drop_check.setChecked(True)
        assert dialog.source_transform_operation() == SqueezeOperation(
            dims=("scan", "delay"),
            drop=True,
        )
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._squeeze, pre_call=_set_dialog_params)
    expected = data.squeeze(dim=("scan", "delay"), drop=True)
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()), expected
    )
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    result = namespace["derived"]
    assert isinstance(result, xr.DataArray)
    xarray.testing.assert_identical(result, expected)

    win.close()


def test_itool_squeeze_dialog_cancel_keeps_data(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(15, dtype=float).reshape((1, 3, 1, 5)),
        dims=("scan", "pol", "delay", "eV"),
        coords={
            "scan": [0.0],
            "pol": np.arange(3, dtype=float),
            "delay": [1.0],
            "eV": np.arange(5, dtype=float),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    accept_dialog(
        win.mnb._squeeze,
        accept_call=lambda dialog: dialog.reject(),
    )

    xarray.testing.assert_identical(win.slicer_area.data, data)

    win.close()


def test_itool_symmetrize(qtbot, accept_dialog, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(60).reshape((3, 4, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={
            "x": np.arange(3),
            "y": np.arange(4),
            "z": np.arange(5),
            "t": ("x", np.arange(3)),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    monkeypatch.setattr(
        type(win.slicer_area),
        "watched_data_name",
        property(lambda _self: "data"),
    )

    # Test dialog
    def _set_dialog_params(dialog: SymmetrizeDialog) -> None:
        dialog._dim_combo.setCurrentIndex(2)
        dialog._center_spin.setValue(2.0)
        dialog.average_check.setChecked(True)
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._symmetrize, pre_call=_set_dialog_params)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None),
        erlab.analysis.transform.symmetrize(data, "z", center=2, average=True),
    )

    namespace = _exec_generated_code(
        f"result = {pyperclip.paste()}",
        {"data": data.copy(deep=True)},
    )
    result = namespace["result"]
    assert isinstance(result, xr.DataArray)
    xarray.testing.assert_identical(
        result,
        erlab.analysis.transform.symmetrize(data, "z", center=2, average=True),
    )
    win.close()


def test_itool_symmetrize_nfold(qtbot, accept_dialog, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["y", "x"],
        coords={
            "y": np.arange(-2.0, 3.0, dtype=float),
            "x": np.arange(-2.0, 3.0, dtype=float),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    monkeypatch.setattr(
        type(win.slicer_area),
        "watched_data_name",
        property(lambda _self: "data"),
    )

    def _set_dialog_params(dialog: SymmetrizeNfoldDialog) -> None:
        assert dialog._axes == ("y", "x")
        assert dialog.fold_spin.value() == 4
        assert dialog.center_spins[0].value() == 0.0
        assert dialog.center_spins[1].value() == 0.0
        dialog.fold_spin.setValue(6)
        dialog.center_spins[0].setValue(1.0)
        dialog.center_spins[1].setValue(-1.0)
        dialog.reshape_check.setChecked(False)
        dialog.order_spin.setValue(3)
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._symmetrize_nfold, pre_call=_set_dialog_params)
    xarray.testing.assert_allclose(
        win.slicer_area._data.rename(None),
        erlab.analysis.transform.symmetrize_nfold(
            data,
            6,
            axes=("y", "x"),
            center={"y": 1.0, "x": -1.0},
            reshape=False,
            order=3,
        ),
    )

    namespace = _exec_generated_code(
        f"result = {pyperclip.paste()}",
        {"data": data.copy(deep=True)},
    )
    result = namespace["result"]
    assert isinstance(result, xr.DataArray)
    xarray.testing.assert_allclose(
        result,
        erlab.analysis.transform.symmetrize_nfold(
            data,
            6,
            axes=("y", "x"),
            center={"y": 1.0, "x": -1.0},
            reshape=False,
            order=3,
        ),
    )
    win.close()


def test_itool_symmetrize_nfold_guideline_prefill_defaults(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["y", "x"],
        coords={"y": np.arange(5, dtype=float), "x": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = SymmetrizeNfoldDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    assert dialog._axes == ("y", "x")
    assert dialog.fold_spin.value() == 4
    assert dialog.center_spins[0].value() == 2.0
    assert dialog.center_spins[1].value() == 2.0
    assert dialog.reshape_check.isChecked()
    assert dialog.order_spin.value() == 1

    dialog.close()
    win.close()


@pytest.mark.parametrize(
    ("guideline_count", "expected_fold"),
    [(1, 2), (2, 4), (3, 6)],
    ids=["C2", "C4", "C6"],
)
def test_itool_symmetrize_nfold_guideline_prefill(
    qtbot, guideline_count, expected_fold
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["y", "x"],
        coords={"y": np.arange(5, dtype=float), "x": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    plot_item = win.slicer_area.main_image
    plot_item.set_guidelines(guideline_count)
    plot_item._guidelines_items[-1].setPos((1.0, 3.0))

    dialog = SymmetrizeNfoldDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    assert dialog.fold_spin.value() == expected_fold
    assert dialog.center_spins[0].value() == 1.0
    assert dialog.center_spins[1].value() == 3.0

    dialog.close()
    win.close()


def test_itool_assoc_coords(qtbot, accept_dialog) -> None:
    data = data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={
            "x": np.arange(5),
            "y": np.arange(5),
            "z": ("x", [1, 3, 2, 4, 5]),
            "u": ("x", np.arange(5)),
            "t": ("y", np.arange(5)),
            "v": ("y", np.arange(5)),
        },
    )
    win = itool(data, execute=False, cmap="terrain_r")
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: _AssociatedCoordsDialog) -> None:
        for check in dialog._checks.values():
            check.setChecked(True)

    accept_dialog(
        win.slicer_area._choose_associated_coords, pre_call=_set_dialog_params
    )

    # Change limits
    win.slicer_area.main_image.getViewBox().setRange(xRange=[1, 4], yRange=[0, 3])
    # Trigger manual range propagation
    win.slicer_area.main_image.getViewBox().sigRangeChangedManually.emit(
        win.slicer_area.main_image.getViewBox().state["mouseEnabled"][:]
    )

    win.slicer_area.transpose_act.trigger()

    win.close()


@pytest.mark.parametrize("shift_coords", [True, False], ids=["shift", "no_shift"])
def test_itool_edgecorr(
    qtbot, accept_dialog, gold, gold_fit_res, shift_coords, monkeypatch
) -> None:
    monkeypatch.setattr(
        erlab.interactive.utils, "confirm_code_trust", lambda *a, **kw: True
    )
    win = itool(gold, execute=False)
    qtbot.addWidget(win)

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        filename = f"{tmp_dir_name}/fit_res.nc"

        xarray_lmfit.save_fit(gold_fit_res, filename)

        # Test dialog
        def _set_dialog_params(dialog: EdgeCorrectionDialog) -> None:
            dialog.shift_coord_check.setChecked(shift_coords)
            dialog.launch_mode_combo.setCurrentText("Replace Current")

        def _go_to_file(dialog: QtWidgets.QFileDialog):
            dialog.setDirectory(tmp_dir_name)
            dialog.selectFile(filename)
            focused = dialog.focusWidget()
            if isinstance(focused, QtWidgets.QLineEdit):
                focused.setText("fit_res.nc")

        accept_dialog(
            win.mnb._correct_with_edge,
            pre_call=[_go_to_file, _set_dialog_params],
            chained_dialogs=2,
        )
        xarray.testing.assert_identical(
            win.slicer_area._data.rename(None),
            erlab.analysis.gold.correct_with_edge(
                gold, gold_fit_res, shift_coords=shift_coords
            ),
        )


def test_edge_correction_uses_reviewed_custom_fit_once(qtbot, monkeypatch) -> None:
    import lmfit

    x = np.arange(6.0)
    scan = xr.DataArray(
        np.arange(48.0).reshape(6, 8),
        coords={"alpha": x, "eV": np.linspace(-0.2, 0.2, 8)},
        dims=("alpha", "eV"),
    )
    # Coefficient names alone do not identify a polynomial.
    model = lmfit.models.ExpressionModel("c0 + c1 * sin(x)")
    edge = xr.DataArray(0.02 + 0.03 * np.sin(x), coords={"x": x})
    fit = edge.xlm.modelfit("x", model=model, params={"c0": 0.01, "c1": 0.02})
    expected = erlab.analysis.gold.correct_with_edge(scan, fit, shift_coords=False)
    window = itool(scan, manager=False, execute=False)
    qtbot.addWidget(window)
    dialog = EdgeCorrectionDialog(window.slicer_area)
    qtbot.addWidget(dialog)
    monkeypatch.setattr(
        erlab.interactive.utils, "_select_fit_file", lambda **_: (fit, None)
    )
    assert dialog._validate() == QtWidgets.QDialog.DialogCode.Accepted
    monkeypatch.setattr(
        fit_serialization,
        "deserialize_dataset",
        lambda *_: pytest.fail("Decoded the fit twice"),
    )
    dialog.shift_coord_check.setChecked(False)
    operation = dialog.source_transform_operation()
    assert operation.serialized_result
    assert not operation.derivation_entry().copyable
    with pytest.raises(PermissionError, match="not authorized"):
        operation.apply(scan)
    xr.testing.assert_identical(dialog.process_data(scan), expected)


def test_itool_shift_dialog_scalar_and_restore(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(3, 5),
        dims=("x", "eV"),
        coords={"x": np.arange(3), "eV": np.linspace(-0.2, 0.2, 5)},
        name="spectrum",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert "shiftAct" in win.mnb.action_dict
    dialog_classes: list[type[ShiftDialog]] = []
    monkeypatch.setattr(win.mnb, "execute_dialog", dialog_classes.append)
    win.mnb._shift()
    assert dialog_classes == [ShiftDialog]

    dialog = ShiftDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog._handle_shift_source_changed()
    assert dialog.shift_value_spin.isEnabled()
    modes = {
        dialog.mode_combo.itemData(i, QtCore.Qt.ItemDataRole.UserRole)
        for i in range(dialog.mode_combo.count())
    }
    assert modes == set(ShiftDialog._BOUNDARY_MODES)
    assert dialog.negate_check.isChecked()
    assert dialog.cval_spin.isEnabled()
    dialog.mode_combo.setCurrentIndex(
        dialog.mode_combo.findData("mirror", QtCore.Qt.ItemDataRole.UserRole)
    )
    assert not dialog.cval_spin.isEnabled()

    operation = ShiftOperation(
        shift=0.1,
        negate=False,
        along="eV",
        shift_coords=True,
        keep_dim_order=False,
        assume_sorted=True,
        order=3,
        mode="grid-wrap",
        cval=4.5,
        prefilter=True,
    )
    dialog.restore_transform_operation(operation)
    assert dialog.source_transform_operation() == operation
    dialog.restore_transform_operation(
        operation.model_copy(
            update={
                "negate": True,
                "shift_coords": False,
                "keep_dim_order": True,
                "assume_sorted": False,
                "order": 1,
                "mode": "constant",
                "cval": np.nan,
                "prefilter": False,
            }
        )
    )
    dialog.launch_mode_combo.setCurrentIndex(
        dialog.launch_mode_combo.findData("replace", QtCore.Qt.ItemDataRole.UserRole)
    )
    expected = erlab.analysis.transform.shift(data, -0.1, along="eV")
    namespace = {"era": erlab.analysis, "data": data}
    exec(f"shifted = {dialog.make_code()}", namespace, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["shifted"], expected)
    dialog.accept()

    xr.testing.assert_identical(win.slicer_area._data, expected)
    assert win.provenance_spec is not None
    recorded = [
        item
        for item in win.provenance_spec.operations
        if isinstance(item, ShiftOperation)
    ]
    assert recorded == [ShiftOperation(shift=0.1, negate=True, along="eV")]


def test_shift_dialog_fallback_and_stale_manager_context(qtbot) -> None:
    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [0, 1], "y": [0.0, 1.0, 2.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = ShiftDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    assert dialog.along == "y"
    operation = dialog.source_transform_operation()
    dialog.restore_transform_operation(AssignAttrsOperation(attrs={"key": "value"}))
    assert dialog.source_transform_operation() == operation

    with pytest.raises(RuntimeError, match="manager-backed"):
        dialog._current_manager_context()

    assert dialog.shift_tool_selector.current_uid is None
    assert dialog.shift_tool_selector.candidate_uids == ()
    dialog.buttonBox.setStandardButtons(
        QtWidgets.QDialogButtonBox.StandardButton.Cancel
    )
    dialog._sync_replacement_availability()
    assert dialog.copy_button.isEnabled()
    dialog.shift_source_combo.addItem(
        "Existing ImageTool", userData=dialog._SOURCE_MANAGER
    )
    dialog.shift_source_combo.setCurrentIndex(
        dialog.shift_source_combo.findData(
            dialog._SOURCE_MANAGER, QtCore.Qt.ItemDataRole.UserRole
        )
    )
    assert dialog.uses_manager_shift
    assert not dialog._replacement_is_safe()
    assert not dialog.copy_button.isEnabled()

    dialog.reject()
    xr.testing.assert_identical(win.slicer_area._data, data)


def test_transform_dialog_copy_code_rejects_ambiguous_fallback(
    qtbot, monkeypatch
) -> None:
    data = xr.DataArray(np.arange(3.0), dims="eV", coords={"eV": np.arange(3.0)})
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = ShiftDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    def expression_unavailable(*_args: object, **_kwargs: object) -> str:
        raise NotImplementedError

    monkeypatch.setattr(
        imagetool_dialogs,
        "operations_expression_code",
        expression_unavailable,
    )
    operations = (
        ShiftOperation(shift=0.1, along="eV"),
        ShiftOperation(shift=0.2, along="eV"),
    )

    with pytest.raises(NotImplementedError):
        imagetool_dialogs.DataTransformDialog._copy_code_for_operations(
            dialog,
            operations,
            "data",
        )


def normalize(data, norm_dims, option):
    area = data.mean(norm_dims)
    minimum = data.min(norm_dims)
    maximum = data.max(norm_dims)

    match option:
        case 0:
            return data / area
        case 1:
            return (data - minimum) / (maximum - minimum)
        case 2:
            return data - minimum
        case _:
            return (data - minimum) / area


def _set_spinbox_text(spin: erlab.interactive.utils.BetterSpinBox, text: str) -> None:
    line = spin.lineEdit()
    assert line is not None
    line.setText(text)
    spin.editingFinishedEvent()


def test_itool_assign_coords(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(60).reshape((3, 4, 5)).astype(float),
        dims=["x", "y", "z"],
        coords={
            "x": np.arange(3),
            "y": np.arange(4),
            "z": np.arange(5),
            "t": ("x", np.arange(3)),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    # Test dialog
    def _set_dialog_params(dialog: AssignCoordsDialog) -> None:
        dialog._coord_combo.setCurrentText("t")
        dialog.coord_widget.mode_combo.setCurrentIndex(1)  # Set to 'Delta'
        dialog.coord_widget.spin0.setValue(1)
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._assign_coords, pre_call=_set_dialog_params, timeout=10.0)
    np.testing.assert_allclose(win.slicer_area._data.t.values, np.arange(3) + 1.0)


def test_assign_coords_uses_physical_data_for_selectors_and_provenance(
    qtbot, accept_dialog
) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(4, 3),
        dims=("energy", "scan_idx"),
        coords={"energy": [0.0, 0.2, 0.8, 1.4], "scan_idx": np.arange(3.0)},
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    assert win.slicer_area.data.dims == ("energy_idx", "scan_idx")
    expected = data.assign_coords(energy=data.energy * 2.0 + 1.0)

    def configure(dialog: AssignCoordsDialog) -> None:
        assert [
            dialog._coord_combo.itemText(i) for i in range(dialog._coord_combo.count())
        ] == list(data.dims)
        references = {
            dialog._add_ref_combo.itemData(i)
            for i in range(dialog._add_ref_combo.count())
        }
        assert references == set(data.dims)
        dialog._coord_combo.setCurrentText("energy")
        dialog.coord_widget.edit_mode_tabs.setCurrentIndex(1)
        dialog.coord_widget.scale_spin.setValue(2.0)
        dialog.coord_widget.offset_spin.setValue(1.0)
        dialog.launch_mode_combo.setCurrentText("Replace Current")
        xr.testing.assert_identical(
            _exec_data_fragment(data, dialog.make_code()), expected
        )
        assert "energy_idx" not in dialog.make_code()

    accept_dialog(win.mnb._assign_coords, pre_call=configure)
    xr.testing.assert_identical(win.slicer_area._data, expected)
    assert win.provenance_spec is not None
    assert [operation.op for operation in win.provenance_spec.operations] == [
        "affine_coord"
    ]
    code = win.provenance_spec.display_code(parent_data=data)
    assert code is not None
    assert "energy_idx" not in code
    assert "swap_dims" not in code
    xr.testing.assert_identical(
        _exec_generated_code(code, {"data": data})["derived"], expected
    )


def test_itool_assign_coords_affine(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((3, 4)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(3), "y": np.arange(4)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: AssignCoordsDialog) -> None:
        dialog._coord_combo.setCurrentText("y")
        dialog.coord_widget.edit_mode_tabs.setCurrentIndex(1)
        _set_spinbox_text(dialog.coord_widget.scale_spin, "1.0")
        _set_spinbox_text(dialog.coord_widget.offset_spin, "-3.7")
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._assign_coords, pre_call=_set_dialog_params, timeout=10.0)
    np.testing.assert_allclose(
        win.slicer_area._data.y.values,
        np.arange(4) - 3.7,
        rtol=0,
        atol=0,
    )
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code(parent_data=data)
    assert display_code is not None
    namespace = _exec_generated_code(display_code, {"data": data.copy(deep=True)})
    xr.testing.assert_identical(namespace["derived"], win.slicer_area._data)


def test_itool_assign_coords_affine_scalar_coordinate_offset(
    qtbot, accept_dialog
) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((3, 4)).astype(float),
        dims=["x", "eV"],
        coords={
            "x": np.arange(3),
            "eV": np.linspace(20.0, 23.0, 4),
            "hv": 21.2,
            "label": "scan",
            "varying": ("x", np.arange(3)),
            "invalid": np.nan,
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: AssignCoordsDialog) -> None:
        dialog._coord_combo.setCurrentText("eV")
        dialog.coord_widget.edit_mode_tabs.setCurrentIndex(1)
        dialog.coord_widget.offset_coord_combo.setCurrentIndex(
            _combo_index_for_data(dialog.coord_widget.offset_coord_combo, "hv")
        )
        dialog.coord_widget.offset_coord_sign_combo.setCurrentIndex(
            _combo_index_for_data(dialog.coord_widget.offset_coord_sign_combo, -1)
        )
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._assign_coords, pre_call=_set_dialog_params, timeout=10.0)
    np.testing.assert_allclose(
        win.slicer_area._data.eV.values,
        data.eV.values - data.hv.item(),
    )
    assert win.provenance_spec is not None
    operations = [
        operation
        for operation in win.provenance_spec.operations
        if isinstance(operation, AffineCoordOperation)
    ]
    assert operations == [
        AffineCoordOperation(
            coord_name="eV",
            scale=1.0,
            offset=0.0,
            offset_coord="hv",
            offset_coord_sign=-1,
        )
    ]

    display_code = win.provenance_spec.display_code(parent_data=data)
    assert display_code is not None
    destination = data.assign_coords(hv=40.0)
    namespace = _exec_generated_code(
        display_code,
        {"data": destination.copy(deep=True)},
    )
    xr.testing.assert_identical(
        namespace["derived"],
        destination.assign_coords(
            {
                "eV": destination.eV.copy(
                    data=destination.eV.values - destination.hv.item()
                )
            }
        ),
    )


def _combo_index_for_data(combo: QtWidgets.QComboBox, data: object) -> int:
    index = combo.findData(data, QtCore.Qt.ItemDataRole.UserRole)
    assert index >= 0
    return index


def test_itool_assign_coords_add_scalar(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(3)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: AssignCoordsDialog) -> None:
        dialog._mode_tabs.setCurrentIndex(1)
        dialog._add_name_edit.setText("temperature")
        dialog._add_kind_combo.setCurrentText("Scalar")
        dialog._add_literal_edit.setText("21.5")
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._assign_coords, pre_call=_set_dialog_params, timeout=10.0)
    assert win.slicer_area._data.coords["temperature"].dims == ()
    assert float(win.slicer_area._data.temperature) == pytest.approx(21.5)


def test_itool_assign_coords_remove_scalars(qtbot, accept_dialog) -> None:
    data = _restore_dialog_data().assign_coords(
        hv=21.2,
        label="scan",
        invalid=np.nan,
        enabled=True,
        when=np.datetime64("2026-10-13", "ns"),
        elapsed=np.timedelta64(1, "s"),
    )
    original = data.copy(deep=True)
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    names = ("hv", "label", "invalid", "enabled", "when", "elapsed")

    def _set_dialog_params(dialog: AssignCoordsDialog) -> None:
        assert set(dialog._remove_coord_items) == set(names)
        dialog._mode_tabs.setCurrentIndex(2)
        apply_button = dialog.buttonBox.button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
        )
        assert apply_button is not None
        assert not apply_button.isEnabled()
        assert not dialog._selected_remove_coords

        for name in names:
            dialog._remove_coord_items[name].setCheckState(QtCore.Qt.CheckState.Checked)
        assert apply_button.isEnabled()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

        xr.testing.assert_identical(
            _exec_data_fragment(data, dialog.make_code()),
            data.reset_coords(list(names), drop=True),
        )
        xr.testing.assert_identical(win.slicer_area._data, original)

    accept_dialog(win.mnb._assign_coords, pre_call=_set_dialog_params, timeout=10.0)

    expected = data.reset_coords(list(names), drop=True)
    xr.testing.assert_identical(win.slicer_area._data, expected)
    xr.testing.assert_identical(data, original)
    assert win.provenance_spec is not None
    recorded = [
        operation
        for operation in win.provenance_spec.operations
        if isinstance(operation, DropScalarCoordsOperation)
    ]
    assert len(recorded) == 1
    assert set(recorded[0].names) == set(names)
    xr.testing.assert_identical(win.provenance_spec.apply(data), expected)


def test_assign_coords_remove_cancel_and_restore(qtbot) -> None:
    data = _restore_dialog_data().assign_coords(hv=21.2, label="scan")
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = AssignCoordsDialog(win.slicer_area, provenance_edit_mode=True)
    qtbot.addWidget(dialog)

    dialog._mode_tabs.setCurrentIndex(2)
    apply_button = dialog.buttonBox.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
    assert apply_button is not None
    assert not apply_button.isEnabled()
    dialog._remove_coord_items["hv"].setCheckState(QtCore.Qt.CheckState.Checked)
    assert apply_button.isEnabled()
    dialog._remove_coord_items["hv"].setCheckState(QtCore.Qt.CheckState.Unchecked)
    assert not apply_button.isEnabled()
    dialog._mode_tabs.setCurrentIndex(0)
    assert apply_button.isEnabled()
    dialog._mode_tabs.setCurrentIndex(2)
    assert not apply_button.isEnabled()
    dialog._remove_coord_items["hv"].setCheckState(QtCore.Qt.CheckState.Checked)
    operation = DropScalarCoordsOperation(names=("label",))
    dialog.restore_transform_operation(operation)
    assert dialog._mode_tabs.currentIndex() == 2
    assert dialog.source_transform_operation() == operation
    assert (
        dialog._remove_coord_items["hv"].checkState() == QtCore.Qt.CheckState.Unchecked
    )

    for name in ("missing", "temperature", "x"):
        with pytest.raises(ValueError, match="is not available"):
            dialog.restore_transform_operation(DropScalarCoordsOperation(names=(name,)))

    dialog.reject()
    xr.testing.assert_identical(win.slicer_area._data, data)


def test_assign_coords_remove_empty_selection_and_tab_switch(
    qtbot, monkeypatch
) -> None:
    data = _restore_dialog_data()
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = AssignCoordsDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    warnings: list[tuple] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args),
    )

    dialog._mode_tabs.setCurrentIndex(2)
    assert not dialog._remove_coord_items
    assert dialog._remove_coord_table.isHidden()
    apply_button = dialog.buttonBox.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
    assert apply_button is not None
    assert not apply_button.isEnabled()
    dialog.accept()
    assert len(warnings) == 1
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
    xr.testing.assert_identical(win.slicer_area._data, data)

    for index in (0, 1):
        dialog._mode_tabs.setCurrentIndex(index)
        assert apply_button.isEnabled()


def test_itool_assign_coords_add_1d_numeric(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((3, 4)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(3), "y": np.arange(4)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: AssignCoordsDialog) -> None:
        dialog._mode_tabs.setCurrentIndex(1)
        dialog._add_name_edit.setText("delay")
        dialog._add_kind_combo.setCurrentText("1D Along Coordinate")
        dialog._add_ref_combo.setCurrentIndex(
            _combo_index_for_data(dialog._add_ref_combo, "x")
        )
        dialog._add_value_mode_combo.setCurrentText("Numeric Values")
        dialog._add_coord_widget.mode_combo.setCurrentText("Delta")
        dialog._add_coord_widget.spin0.setValue(10.0)
        dialog._add_coord_widget.spin1.setValue(2.0)
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._assign_coords, pre_call=_set_dialog_params, timeout=10.0)
    assert win.slicer_area._data.delay.dims == ("x",)
    np.testing.assert_allclose(win.slicer_area._data.delay.values, [10.0, 12.0, 14.0])


def test_itool_assign_coords_add_1d_literal(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((3, 4)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(3), "y": np.arange(4)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: AssignCoordsDialog) -> None:
        dialog._mode_tabs.setCurrentIndex(1)
        dialog._add_name_edit.setText("label")
        dialog._add_kind_combo.setCurrentText("1D Along Coordinate")
        dialog._add_ref_combo.setCurrentIndex(
            _combo_index_for_data(dialog._add_ref_combo, "x")
        )
        dialog._add_value_mode_combo.setCurrentText("Python Literal")
        dialog._add_literal_edit.setText("['low', 'mid', 'high']")
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._assign_coords, pre_call=_set_dialog_params, timeout=10.0)
    assert win.slicer_area._data.label.dims == ("x",)
    assert win.slicer_area._data.label.values.tolist() == ["low", "mid", "high"]


def test_assign_coords_add_dialog_accept_validates_inputs(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(3)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = AssignCoordsDialog(win.slicer_area)
    dialog._mode_tabs.setCurrentIndex(1)

    warnings: list[tuple[str, str]] = []
    dialogs: list[typing.Any] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    class _RecordingMessageDialog:
        def __init__(self, parent=None, **kwargs) -> None:
            self.parent = parent
            self.kwargs = kwargs
            dialogs.append(self)

        def exec(self) -> int:
            return int(QtWidgets.QDialog.DialogCode.Accepted)

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)
    monkeypatch.setattr(
        erlab.interactive.utils, "MessageDialog", _RecordingMessageDialog
    )

    dialog._add_name_edit.setText("x")
    dialog.accept()
    dialog._add_name_edit.setText("new_coord")
    dialog._add_kind_combo.setCurrentText("Scalar")
    dialog._add_literal_edit.setText("{bad")
    dialog.accept()
    dialog._add_kind_combo.setCurrentText("1D Along Coordinate")
    dialog._add_ref_combo.setCurrentIndex(
        _combo_index_for_data(dialog._add_ref_combo, "x")
    )
    dialog._add_value_mode_combo.setCurrentText("Python Literal")
    dialog._add_literal_edit.setText("[1.0]")
    dialog.accept()

    assert warnings[0] == (
        "Duplicate Name",
        "A coordinate or dimension named 'x' already exists.",
    )
    assert [title for title, _message in warnings[1:]] == []
    assert [dialog.kwargs["title"] for dialog in dialogs] == [
        "Invalid Coordinate Value",
        "Invalid Coordinate Value",
    ]
    assert all("Traceback" in dialog.kwargs["detailed_text"] for dialog in dialogs)
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


def _attr_row(dialog: AssignAttrsDialog, key: object) -> int:
    for row in range(dialog.table.rowCount()):
        if dialog._row_key(row) == key:
            return row
    raise AssertionError(f"Attribute row {key!r} was not found")


def _attr_type_combo(dialog: AssignAttrsDialog, row: int) -> QtWidgets.QComboBox:
    return typing.cast("QtWidgets.QComboBox", dialog.table.cellWidget(row, 1))


def test_itool_assign_attrs_typed_values(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(3)},
        attrs={"source": "old", "count": 1},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: AssignAttrsDialog) -> None:
        source_row = _attr_row(dialog, "source")
        source_type_combo = _attr_type_combo(dialog, source_row)
        type_names = [
            source_type_combo.itemText(index)
            for index in range(source_type_combo.count())
        ]
        assert "Bool" in type_names
        assert "None" not in type_names
        dialog.table.item(source_row, 2).setText("new")
        dialog._add_empty_row()
        new_row = dialog.table.rowCount() - 1
        dialog.table.item(new_row, 0).setText("temperature")
        _attr_type_combo(dialog, new_row).setCurrentText("Float")
        dialog.table.item(new_row, 2).setText("21.5")
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._assign_attrs, pre_call=_set_dialog_params, timeout=10.0)
    assert win.slicer_area._data.attrs == {
        "source": "new",
        "count": 1,
        "temperature": 21.5,
    }


def test_itool_assign_attrs_blank_string_does_not_delete(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(3)},
        attrs={"note": "keep"},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: AssignAttrsDialog) -> None:
        note_row = _attr_row(dialog, "note")
        dialog.table.item(note_row, 2).setText("")
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._assign_attrs, pre_call=_set_dialog_params, timeout=10.0)
    assert "note" in win.slicer_area._data.attrs
    assert win.slicer_area._data.attrs["note"] == ""


def test_itool_assign_attrs_python_literal_none(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(3)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: AssignAttrsDialog) -> None:
        dialog._add_empty_row()
        new_row = dialog.table.rowCount() - 1
        dialog.table.item(new_row, 0).setText("optional_note")
        _attr_type_combo(dialog, new_row).setCurrentText("Python literal")
        dialog.table.item(new_row, 2).setText("None")
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._assign_attrs, pre_call=_set_dialog_params, timeout=10.0)
    assert win.slicer_area._data.attrs == {"optional_note": None}


def test_assign_attrs_dialog_accept_validates_inputs(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(3)},
        attrs={"count": 1},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = AssignAttrsDialog(win.slicer_area)

    warnings: list[tuple[str, str]] = []
    dialogs: list[typing.Any] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    class _RecordingMessageDialog:
        def __init__(self, parent=None, **kwargs) -> None:
            self.parent = parent
            self.kwargs = kwargs
            dialogs.append(self)

        def exec(self) -> int:
            return int(QtWidgets.QDialog.DialogCode.Accepted)

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)
    monkeypatch.setattr(
        erlab.interactive.utils, "MessageDialog", _RecordingMessageDialog
    )

    dialog.accept()
    dialog._add_empty_row()
    dialog.accept()
    new_row = dialog.table.rowCount() - 1
    dialog.table.item(new_row, 0).setText("count")
    dialog.accept()
    dialog.table.item(new_row, 0).setText("bad")
    _attr_type_combo(dialog, new_row).setCurrentText("Python literal")
    dialog.table.item(new_row, 2).setText("{bad")
    dialog.accept()

    assert [title for title, _message in warnings] == [
        "No Attributes Changed",
        "Duplicate Names",
    ]
    assert [dialog.kwargs["title"] for dialog in dialogs] == [
        "Invalid Attribute Value",
        "Invalid Attribute Value",
    ]
    assert all("Traceback" in dialog.kwargs["detailed_text"] for dialog in dialogs)
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


def _set_rename_dialog_name(
    dialog: RenameDimsCoordsDialog, old_name: object, new_name: str
) -> None:
    row = dialog._rename_sources.index(old_name)
    item = dialog.table.item(row, 1)
    assert item is not None
    item.setText(new_name)


def test_itool_rename_dims_coords(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={
            "x": [0.0, 1.0],
            "y": [10.0, 11.0, 12.0],
            "temp": ("x", [100.0, 101.0]),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: RenameDimsCoordsDialog) -> None:
        _set_rename_dialog_name(dialog, "x", "kx")
        _set_rename_dialog_name(dialog, "temp", "temperature")
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._rename_dims_coords, pre_call=_set_dialog_params)

    expected = data.rename({"x": "kx", "temp": "temperature"})
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), expected)

    result = _exec_data_fragment(data, pyperclip.paste())
    xarray.testing.assert_identical(result, expected)

    win.close()


def test_itool_rename_dims_coords_nonuniform_public_dims(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(15).reshape((3, 5)).astype(float),
        dims=["x", "y"],
        coords={
            "x": np.array([0.0, 0.4, 1.0]),
            "y": np.arange(5),
            "temperature": ("x", [100.0, 101.0, 102.0]),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert win.slicer_area.data.dims == ("x_idx", "y")

    def _set_dialog_params(dialog: RenameDimsCoordsDialog) -> None:
        assert "x" in dialog._rename_sources
        assert "x_idx" not in dialog._rename_sources
        _set_rename_dialog_name(dialog, "x", "kx")
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._rename_dims_coords, pre_call=_set_dialog_params)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), data.rename({"x": "kx"})
    )
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    assert "x_idx" not in display_code
    namespace = _exec_generated_code(display_code, {"data": data})
    xarray.testing.assert_identical(namespace["derived"], data.rename({"x": "kx"}))

    win.close()


def test_rename_dims_coords_dialog_accept_validates_inputs(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(6).reshape((2, 3)).astype(float),
        dims=["x", "y"],
        coords={"x": [0.0, 1.0], "y": [10.0, 11.0, 12.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = RenameDimsCoordsDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    dialog.accept()
    _set_rename_dialog_name(dialog, "x", " ")
    dialog.accept()
    _set_rename_dialog_name(dialog, "x", "y")
    dialog.accept()

    assert warnings == [
        ("No Names Changed", "Edit at least one coordinate or dimension name."),
        ("Empty Name", "Names cannot be empty."),
        ("Duplicate Names", "Names must be unique after renaming: y."),
    ]
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


def test_itool_swap_dims(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(24).reshape((2, 3, 4)).astype(float),
        dims=["x", "y", "z"],
        coords={
            "x": np.arange(2),
            "y": np.arange(3),
            "z": np.arange(4),
            "u": ("x", [5.0, 6.0]),
            "v": ("y", [10.0, 11.0, 12.0]),
            "w": ("z", [20.0, 21.0, 22.0, 23.0]),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: SwapDimsDialog) -> None:
        dialog.target_combos["x"].setCurrentText("u")
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._swap_dims, pre_call=_set_dialog_params)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), data.swap_dims({"x": "u"})
    )

    win.close()


def test_itool_swap_dims_multiple_and_code(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(24).reshape((2, 3, 4)).astype(float),
        dims=["x", "y", "z"],
        coords={
            "x": np.arange(2),
            "y": np.arange(3),
            "z": np.arange(4),
            "u": ("x", [5.0, 6.0]),
            "v": ("y", [10.0, 11.0, 12.0]),
            "w": ("z", [20.0, 21.0, 22.0, 23.0]),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: SwapDimsDialog) -> None:
        dialog.target_combos["x"].setCurrentText("u")
        dialog.target_combos["y"].setCurrentText("v")
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._swap_dims, pre_call=_set_dialog_params)
    expected = data.swap_dims({"x": "u", "y": "v"})
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()), expected
    )

    win.close()


def test_itool_swap_dims_nonuniform_public_dims(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(15).reshape((3, 5)).astype(float),
        dims=["x", "y"],
        coords={
            "x": np.array([0.0, 0.4, 1.0]),
            "y": np.arange(5),
            "temperature": ("x", [100.0, 101.0, 102.0]),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    assert win.slicer_area.data.dims == ("x_idx", "y")

    def _set_dialog_params(dialog: SwapDimsDialog) -> None:
        assert "x" in dialog.target_combos
        assert "x_idx" not in dialog.target_combos
        dialog.target_combos["x"].setCurrentText("temperature")
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._swap_dims, pre_call=_set_dialog_params)
    xarray.testing.assert_identical(
        win.slicer_area._data.rename(None), data.swap_dims({"x": "temperature"})
    )
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    assert "x_idx" not in display_code
    namespace = _exec_generated_code(display_code, {"data": data})
    xarray.testing.assert_identical(
        namespace["derived"],
        data.swap_dims({"x": "temperature"}),
    )

    win.close()


def test_swap_dims_dialog_rejects_unswappable_data(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((3, 4)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(3), "y": np.arange(4)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = SwapDimsDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    assert dialog._validate() == QtWidgets.QDialog.DialogCode.Rejected
    assert warnings == [
        (
            "Nothing to Swap",
            "No compatible 1D coordinates are available for any dimension.",
        )
    ]

    dialog.close()
    win.close()


def test_swap_dims_dialog_accept_requires_changes(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(12).reshape((3, 4)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(3), "y": np.arange(4), "u": ("x", [5.0, 6.0, 7.0])},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = SwapDimsDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    dialog.accept()

    assert warnings == [
        ("No Dimensions Changed", "Choose at least one dimension to swap.")
    ]
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


def test_coarsen_dialog_requires_selected_dimension(qtbot, monkeypatch) -> None:
    data = xr.DataArray(np.arange(12).reshape((3, 4)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = CoarsenDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    dialog.accept()

    assert warnings == [
        ("No Dimensions Selected", "You need to select at least one dimension.")
    ]
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


def test_coarsen_dialog_rejects_exact_incompatible_windows(qtbot, monkeypatch) -> None:
    data = xr.DataArray(np.arange(10).reshape((5, 2)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = CoarsenDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.dim_checks["x"].setChecked(True)
    dialog.window_spins["x"].setValue(3)
    dialog.boundary_combo.setCurrentText("exact")

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    dialog.accept()

    assert warnings == [
        (
            "Incompatible Window Size",
            "Window sizes must evenly divide the selected dimensions when boundary "
            "is exact: x. Try trim or pad instead.",
        )
    ]
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


def test_coarsen_dialog_rejects_trim_without_output_blocks(qtbot, monkeypatch) -> None:
    data = xr.DataArray(np.arange(4).reshape((2, 2)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = CoarsenDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.dim_checks["x"].setChecked(True)
    dialog.window_spins["x"].setValue(3)
    dialog.boundary_combo.setCurrentText("trim")

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    dialog.accept()

    assert warnings == [
        ("No Output Blocks", "Trim boundary would remove all data along: x.")
    ]
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


def test_thin_dialog_requires_selected_dimension(qtbot, monkeypatch) -> None:
    data = xr.DataArray(np.arange(12).reshape((3, 4)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = ThinDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    dialog.accept()

    assert warnings == [
        ("No Dimensions Selected", "You need to select at least one dimension.")
    ]
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


@pytest.mark.parametrize("global_mode", [False, True], ids=["per_dim", "global"])
def test_thin_dialog_rejects_noop_factors(qtbot, monkeypatch, global_mode) -> None:
    data = xr.DataArray(np.arange(12).reshape((3, 4)).astype(float), dims=["x", "y"])
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = ThinDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    if global_mode:
        dialog.global_radio.setChecked(True)
        dialog.global_spin.setValue(1)
    else:
        dialog.dim_checks["x"].setChecked(True)
        dialog.factor_spins["x"].setValue(1)

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    dialog.accept()

    assert warnings == [
        (
            "No Thinning Requested",
            "Choose at least one thinning factor greater than 1.",
        )
    ]
    xarray.testing.assert_identical(win.slicer_area._data.rename(None), data)

    dialog.close()
    win.close()


@pytest.mark.parametrize("option", [0, 1, 2, 3])
def test_itool_normalize(qtbot, accept_dialog, option) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    # Test dialog
    def _set_dialog_params(dialog: NormalizeDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        dialog.opts[option].setChecked(True)

        # Preview
        dialog._preview()

    accept_dialog(win.mnb._normalize, pre_call=_set_dialog_params)

    # Check if the data is normalized
    xarray.testing.assert_identical(
        win.slicer_area.data, normalize(data, ("x",), option)
    )

    # Reset normalization
    win.mnb._reset_filters()
    xarray.testing.assert_identical(win.slicer_area.data, data)

    # Check if canceling the dialog does not change the data
    accept_dialog(
        win.mnb._normalize,
        pre_call=_set_dialog_params,
        accept_call=lambda d: d.reject(),
    )
    xarray.testing.assert_identical(win.slicer_area.data, data)

    win.close()


@pytest.mark.parametrize(
    ("option", "expected_valid"),
    [
        (0, [1.0, 1.0]),
        (3, [0.0, 0.0]),
    ],
)
def test_itool_normalize_masks_unsafe_area_denominators(
    qtbot, option, expected_valid
) -> None:
    data = xr.DataArray(
        np.array(
            [
                [1.0, 1.0, np.inf, np.nan, 1e15],
                [-1.0, -1.0 + 1e-14, np.inf, np.nan, 1e15],
            ]
        ),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = NormalizeDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.dim_checks["x"].setChecked(True)
    dialog.opts[option].setChecked(True)

    result = dialog.process_data(data)

    assert np.isnan(result.isel(y=slice(0, 4)).values).all()
    np.testing.assert_allclose(result.isel(y=4).values, expected_valid)

    dialog.close()
    win.close()


def test_itool_normalize_masks_unsafe_range_denominators(qtbot) -> None:
    data = xr.DataArray(
        np.array(
            [
                [2.0, 1.0, np.inf, np.nan, 0.0],
                [2.0, 1.0 + 1e-14, np.inf, np.nan, 1e15],
            ]
        ),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = NormalizeDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.dim_checks["x"].setChecked(True)
    dialog.opts[1].setChecked(True)

    result = dialog.process_data(data)

    assert np.isnan(result.isel(y=slice(0, 4)).values).all()
    np.testing.assert_allclose(result.isel(y=4).values, [0.0, 1.0])

    dialog.close()
    win.close()


def test_itool_masks_unsafe_values_for_display_only(qtbot) -> None:
    data = xr.DataArray(
        np.array([[0.0, 1e15], [np.inf, 1e300]]),
        dims=["x", "y"],
        coords={"x": np.arange(2), "y": np.arange(2)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    displayed = win.slicer_area._imageitems[0].image

    assert displayed is not None
    assert np.nanmax(displayed) == 1e15
    assert np.isnan(displayed).sum() == 2
    assert np.isinf(win.slicer_area.data.values[1, 0])
    assert win.slicer_area.data.values[1, 1] == 1e300

    control = win.cursor_controls
    assert np.isnan(control._readout_value_to_float(np.array([np.inf, 1e300])))

    win.slicer_area.lock_levels(True)
    np.testing.assert_allclose(win.slicer_area.levels, (0.0, 1e15))

    win.close()


def test_itool_normalize_to_view_ignores_unsafe_display_values(qtbot) -> None:
    values = np.arange(25, dtype=float).reshape((5, 5))
    values[2, 1] = 1e300
    values[2, 2] = np.inf
    values[3, 1] = 1e15
    data = xr.DataArray(
        values,
        dims=["x", "y"],
        coords={"x": np.arange(5), "y": np.arange(5)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    with qtbot.wait_exposed(win):
        win.show()
        win.activateWindow()

    set_vb_range(
        win.slicer_area.main_image.getViewBox(), x_range=(1, 4), y_range=(0, 3)
    )
    win.slicer_area.main_image.normalize_to_current_view()

    np.testing.assert_allclose(win.slicer_area.levels, (5.0, 1e15))
    assert win.slicer_area.data.values[2, 1] == 1e300
    assert np.isinf(win.slicer_area.data.values[2, 2])

    win.close()


def test_itool_skips_display_mask_when_global_limits_are_safe(qtbot, monkeypatch):
    data = xr.DataArray(
        np.arange(27, dtype=float).reshape((3, 3, 3)),
        dims=["x", "y", "z"],
        coords={"x": np.arange(3), "y": np.arange(3), "z": np.arange(3)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.lock_levels(True)
    assert win.slicer_area.array_slicer.display_values_known_safe

    calls = []

    def record_display_mask(values, limit=None):
        calls.append(values)
        return values

    monkeypatch.setattr(
        erlab.interactive.imagetool.slicer,
        "_display_safe_values",
        record_display_mask,
    )

    win.slicer_area.refresh_all(only_plots=True)

    assert calls == []

    win.close()


def test_itool_divide_by_coord(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)) + 1.0,
        dims=["x", "y"],
        coords={
            "x": np.arange(3),
            "y": np.arange(4),
            "mesh_current": ("x", [1.0, 2.0, 4.0]),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: DivideByCoordDialog) -> None:
        dialog.coord_combo.setCurrentText("mesh_current")
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._divide_by_coord, pre_call=_set_dialog_params)

    expected = (data / data.mesh_current).rename("scan")
    xarray.testing.assert_identical(win.slicer_area._data, expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()), expected
    )

    win.close()


def test_itool_divide_by_coord_rejects_zero_values(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)) + 1.0,
        dims=["x", "y"],
        coords={
            "x": np.arange(3),
            "y": np.arange(4),
            "mesh_current": ("x", [1.0, 0.0, 4.0]),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = DivideByCoordDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.coord_combo.setCurrentText("mesh_current")
    dialog.launch_mode_combo.setCurrentText("Replace Current")

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    dialog.accept()

    ((_, message),) = warnings
    assert "mesh_current" in message
    assert "zero" in message
    xarray.testing.assert_identical(win.slicer_area._data, data)

    dialog.close()
    win.close()


def test_divide_by_coord_dialog_edge_paths(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)) + 1.0,
        dims=["x", "y"],
        coords={
            "x": np.arange(3),
            "y": np.arange(4),
            "2 current": ("x", [1.0, 2.0, 4.0]),
            "scalar_current": 2.0,
            "label": ("x", ["a", "b", "c"]),
            "complex_current": ("x", [1.0 + 0.0j, 2.0 + 0.0j, 4.0 + 0.0j]),
            "duration": ("x", np.arange(1, 4).astype("timedelta64[s]")),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = DivideByCoordDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    coord_names = {
        dialog.coord_combo.itemData(i, QtCore.Qt.ItemDataRole.UserRole)
        for i in range(dialog.coord_combo.count())
    }
    assert "label" not in coord_names
    assert "complex_current" not in coord_names
    assert "duration" not in coord_names

    dialog.coord_combo.setCurrentText("scalar_current")
    assert dialog.coord_dims_label.text() == "scalar"
    dialog.coord_combo.setCurrentText("2 current")

    warnings: list[tuple[str, str]] = []

    def _record_warning(_parent, title, message, *args, **kwargs):
        warnings.append((title, message))
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _record_warning)

    dialog.coord_combo.setCurrentIndex(-1)
    dialog._update_coord_dims_label()
    assert dialog.coord_dims_label.text() == ""
    assert dialog.make_code() == ""
    with pytest.raises(ValueError, match="No coordinate selected"):
        dialog.source_transform_operation()

    dialog.accept()
    assert warnings == [("No Coordinate Selected", "Choose a coordinate to divide by.")]

    warnings.clear()
    dialog.coord_combo.clear()
    assert dialog._validate() == QtWidgets.QDialog.DialogCode.Rejected
    assert warnings == [
        (
            "No Coordinates",
            "No numeric coordinates that can be broadcast to the data were found.",
        )
    ]

    dialog.close()
    win.close()


def test_itool_divide_by_coord_nonuniform_generated_code(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape((3, 4)) + 1.0,
        dims=["x", "y"],
        coords={
            "x": np.array([0.0, 0.4, 1.0]),
            "y": np.arange(4),
            "mesh_current": ("x", [1.0, 2.0, 4.0]),
        },
        name="scan",
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_dialog_params(dialog: DivideByCoordDialog) -> None:
        assert "x_idx" not in dialog.coord_dims_label.text()
        dialog.coord_combo.setCurrentText("mesh_current")
        dialog.launch_mode_combo.setCurrentText("Replace Current")

    accept_dialog(win.mnb._divide_by_coord, pre_call=_set_dialog_params)

    restored = erlab.utils.array._restore_nonuniform_dims(
        win.slicer_area._data.rename(None)
    )
    xarray.testing.assert_identical(restored, (data / data.mesh_current).rename(None))
    assert win.provenance_spec is not None
    display_code = win.provenance_spec.display_code()
    assert display_code is not None
    assert "x_idx" not in display_code
    namespace = _exec_generated_code(display_code, {"data": data})
    xarray.testing.assert_identical(
        namespace["derived"], (data / data.mesh_current).rename("scan")
    )

    win.close()


def test_boxcar_filter_menu_preview_history_and_copy(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(15.0).reshape(5, 3),
        dims=("x", "y"),
        coords={"x": [0.0, 1.0, 1.5, 2.0, 4.0], "y": [0.0, 1.0, 2.0]},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    area = win.slicer_area
    operation = BoxcarFilterOperation(size={"x": 3}, mode="constant", cval=-1.5)
    expected = operation.apply(data)

    def configure(dialog):
        assert not dialog.cval_spin.isEnabled()
        dialog.dim_checks["x"].setChecked(True)
        dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("constant"))
        assert dialog.cval_spin.isEnabled()
        dialog.cval_spin.setValue(-1.5)
        dialog._preview()
        xr.testing.assert_identical(area.displayed_data, data)
        namespace = _exec_generated_code(
            f"result = {dialog.make_code()}", {"data": data}
        )
        xr.testing.assert_identical(namespace["result"], expected)

    action = win.mnb.action_dict["boxcarFilterAct"]
    accept_dialog(action.trigger, pre_call=configure)
    xr.testing.assert_identical(area.displayed_data, expected)
    assert area._accepted_filter_provenance_operation == operation
    area.undo()
    xr.testing.assert_identical(area.displayed_data, data)
    area.redo()
    xr.testing.assert_identical(area.displayed_data, expected)
    win.close()


def test_itool_gaussian_filter_sigma_path(qtbot, accept_dialog, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.linspace(0.0, 0.04, 5), "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    monkeypatch.setattr(
        type(win.slicer_area),
        "watched_data_name",
        property(lambda _self: "data"),
    )

    def _set_normalize_params(dialog: NormalizeDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)

    accept_dialog(win.mnb._normalize, pre_call=_set_normalize_params)
    xarray.testing.assert_identical(win.slicer_area.data, normalize(data, ("x",), 0))

    sigma_literal = "0.0151234567890123"

    def _set_gaussian_params(dialog: GaussianFilterDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        _set_spinbox_text(dialog.sigma_spins["x"], sigma_literal)
        assert dialog.sigma_spins["x"].text() == sigma_literal
        code = dialog.make_code()
        namespace = _exec_generated_code(
            f"result = {code}",
            {"data": data.copy(deep=True)},
        )
        result = namespace["result"]
        assert isinstance(result, xr.DataArray)
        xarray.testing.assert_identical(
            result,
            erlab.analysis.image.gaussian_filter(
                data, sigma={"x": float(sigma_literal)}
            ),
        )
        dialog._preview()

    accept_dialog(win.mnb._gaussian_filter, pre_call=_set_gaussian_params)

    xarray.testing.assert_identical(
        win.slicer_area.data,
        erlab.analysis.image.gaussian_filter(data, sigma={"x": float(sigma_literal)}),
    )

    win.mnb._reset_filters()
    xarray.testing.assert_identical(win.slicer_area.data, data)

    accept_dialog(
        win.mnb._gaussian_filter,
        pre_call=_set_gaussian_params,
        accept_call=lambda d: d.reject(),
    )
    xarray.testing.assert_identical(win.slicer_area.data, data)

    win.close()


def test_itool_filter_dialog_reopens_with_current_settings(
    qtbot, accept_dialog
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.linspace(0.0, 0.04, 5), "y": np.arange(5, dtype=float)},
    )
    first_sigma = 0.015
    second_sigma = 0.02
    first_operation = GaussianFilterOperation(sigma={"x": first_sigma})
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(first_operation)
    win.mnb._view_menu_visibility()
    assert win.mnb.action_dict["resetAct"].isEnabled()

    def _set_gaussian_params(dialog: GaussianFilterDialog) -> None:
        assert dialog.dim_checks["x"].isChecked()
        np.testing.assert_allclose(dialog.sigma_spins["x"].value(), first_sigma)
        assert not dialog.dim_checks["y"].isChecked()
        _set_spinbox_text(dialog.sigma_spins["x"], str(second_sigma))

    accept_dialog(win.mnb._gaussian_filter, pre_call=_set_gaussian_params)

    expected = erlab.analysis.image.gaussian_filter(data, sigma={"x": second_sigma})
    xarray.testing.assert_identical(win.slicer_area.data, expected)

    win.close()


def test_itool_filter_rejects_model_fit_expression_before_execution(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",), coords={"x": np.arange(4.0)})
    operation = ModelFitOperation(
        fit_dim="x",
        model="PolynomialModel",
        model_kwargs={"degree": 1},
        parameters={
            "c0": _ModelFitParameterSpec(value=0.0),
            "c1": _ModelFitParameterSpec(expr="2 * c0"),
        },
        method="leastsq",
        parameter="c0",
    )
    executions: list[None] = []
    monkeypatch.setattr(
        ModelFitOperation,
        "apply",
        lambda _operation, source: executions.append(None) or source,
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    with pytest.raises(TypeError, match="cannot be used as display filters"):
        win.slicer_area.apply_filter_operation(operation)
    assert executions == []


def test_normalize_filter_dialog_reopens_with_current_settings(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    operation = NormalizeOperation(
        dims=("x",),
        mode="min_area",
        denominator_rtol=1e-9,
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(operation)

    base_dialog = imagetool_dialogs.DataFilterDialog(win.slicer_area)
    qtbot.addWidget(base_dialog)

    dialog = NormalizeDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    assert dialog.dim_checks["x"].isChecked()
    assert not dialog.dim_checks["y"].isChecked()
    assert dialog.opts[3].isChecked()
    assert dialog.denominator_rtol == pytest.approx(1e-9)

    dialog.restore_filter_operation(GaussianFilterOperation(sigma={"x": 1.0}))
    assert dialog.dim_checks["x"].isChecked()
    assert dialog.opts[3].isChecked()

    base_dialog.close()
    dialog.close()
    win.close()


def test_gaussian_filter_restore_skips_unknown_dimensions(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    dialog = GaussianFilterDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    dialog.restore_filter_operation(
        GaussianFilterOperation(sigma={"missing": 1.0, "x": 2.0})
    )

    assert dialog.dim_checks["x"].isChecked()
    assert not dialog.dim_checks["y"].isChecked()
    assert dialog.sigma_spins["x"].value() == pytest.approx(2.0)

    dialog.close()
    win.close()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_filter_result_shares_committed_buffer(qtbot, dtype) -> None:
    data = xr.DataArray(np.arange(20, dtype=dtype).reshape(4, 5), dims=("x", "y"))
    operation = NormalizeOperation(dims=("x",), mode="min")
    expected = operation.apply(data)
    win = ImageTool(data)
    qtbot.addWidget(win)
    area = win.slicer_area
    source = area._data.data

    area.apply_filter_operation(operation)
    assert area._accepted_filter_data is not None
    assert np.shares_memory(area.data.data, area._accepted_filter_data.data)
    assert np.shares_memory(area._data.data, source)
    assert not np.shares_memory(area.data.data, data.data)
    xarray.testing.assert_identical(area._data, data)

    replacement = np.full(data.shape, 3.0, dtype=dtype)
    area.update_values(replacement)
    replacement[:] = -1.0
    np.testing.assert_array_equal(area.data.data, 3.0)
    xarray.testing.assert_identical(area.displayed_data, expected)
    assert not np.shares_memory(area.data.data, area._accepted_filter_data.data)
    win.close()


def test_filter_result_preserves_renderer_dtype(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(20, dtype=np.float32).reshape(4, 5),
        dims=("x", "y"),
        coords={"x": np.arange(4), "y": np.arange(5)},
    )
    expected = data.astype(np.float64) + 0.123456789
    monkeypatch.setattr(GaussianFilterOperation, "apply", lambda _op, _data: expected)
    win = ImageTool(data)
    qtbot.addWidget(win)
    area = win.slicer_area

    area.apply_filter_operation(GaussianFilterOperation(sigma={"x": 1.0}))

    assert area.data.dtype == np.float32
    assert area.displayed_data.dtype == np.float64
    xarray.testing.assert_identical(area.data, expected.astype(np.float32))
    xarray.testing.assert_identical(area.displayed_data, expected)
    win.close()


@pytest.mark.parametrize("preview", [False, True])
def test_update_values_reuses_private_renderer_buffer(qtbot, preview) -> None:
    data = xr.DataArray(np.arange(20.0).reshape(4, 5), dims=("x", "y"))
    win = ImageTool(data)
    qtbot.addWidget(win)
    area = win.slicer_area
    if preview:
        area.apply_func(lambda source: source + 1.0, update=False)
    else:
        area.update_values(np.full(data.shape, 1.0), update=False)
    renderer = area.data.data

    for value in (2.0, 3.0):
        replacement = np.full(data.shape, value)
        area.update_values(replacement, update=False)
        replacement[:] = -1.0
        assert area.data.data is renderer
        np.testing.assert_array_equal(area.data.data, value)
        xarray.testing.assert_identical(area.displayed_data, data)
        assert area._applied_filter_data is None
    win.close()


def test_filter_result_detaches_source_alias(qtbot) -> None:
    data = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        dims=("x", "y"),
        coords={"x": np.arange(4), "y": np.arange(5)},
    )
    expected = data.copy(deep=True)
    win = ImageTool(data)
    qtbot.addWidget(win)

    win.slicer_area.apply_filter_operation(NormalizeOperation())
    data.values[:] = -1.0

    xarray.testing.assert_identical(win.slicer_area.data, expected)
    xarray.testing.assert_identical(win.slicer_area.displayed_data, expected)
    win.close()


def test_update_values_detaches_readonly_preview(qtbot) -> None:
    data = xr.DataArray(np.arange(20.0).reshape(4, 5), dims=("x", "y"))
    win = ImageTool(data)
    qtbot.addWidget(win)
    area = win.slicer_area
    area.apply_func(
        lambda source: source.copy(data=np.broadcast_to(1.0, source.shape)),
        update=False,
    )

    area.update_values(np.full(data.shape, 2.0), update=False)

    assert area.data.data.flags.writeable
    np.testing.assert_array_equal(area.data.data, 2.0)
    xarray.testing.assert_identical(area.displayed_data, data)
    win.close()


@pytest.mark.parametrize("invalidate", [None, "source", "values"])
def test_filter_preview_accept_reuses_result(
    qtbot, monkeypatch, accept_dialog, invalidate
) -> None:
    data = xr.DataArray(np.arange(20.0).reshape(4, 5), dims=("x", "y"))
    operation = GaussianFilterOperation(sigma={"x": 1.0})
    apply = GaussianFilterOperation.apply
    calls: list[None] = []

    def _apply(op, source):
        calls.append(None)
        return apply(op, source)

    monkeypatch.setattr(GaussianFilterOperation, "apply", _apply)
    win = ImageTool(data)
    qtbot.addWidget(win)
    area = win.slicer_area
    preview_renderers: list[np.ndarray] = []

    def _preview(dialog: GaussianFilterDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        dialog.sigma_spins["x"].setValue(1.0)
        dialog._preview()
        preview_renderers.append(area.data.data)
        if invalidate == "source":
            area.replace_source_data(data + 10.0)
        elif invalidate == "values":
            area.update_values(np.zeros(data.shape))

    accept_dialog(win.mnb._gaussian_filter, pre_call=_preview)

    assert len(calls) == (1 if invalidate is None else 2)
    if invalidate is None:
        assert area.data.data is preview_renderers[0]
    expected = apply(operation, data + 10.0 if invalidate == "source" else data)
    xarray.testing.assert_identical(area.displayed_data, expected)
    assert area._accepted_filter_data is not None
    assert np.shares_memory(area.data.data, area._accepted_filter_data.data)
    win.close()


def test_filter_preview_accept_does_not_recast_renderer(
    qtbot, monkeypatch, accept_dialog
) -> None:
    data = xr.DataArray(np.arange(20, dtype=np.float32).reshape(4, 5), dims=("x", "y"))
    expected = data.astype(np.float64) + 0.123456789
    monkeypatch.setattr(GaussianFilterOperation, "apply", lambda _op, _data: expected)
    win = ImageTool(data)
    qtbot.addWidget(win)
    casts: list[None] = []
    astype = xr.DataArray.astype

    def _astype(array, dtype, *args, **kwargs):
        if array.shape == data.shape and np.dtype(dtype) == np.float32:
            casts.append(None)
        return astype(array, dtype, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "astype", _astype)

    def _preview(dialog: GaussianFilterDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        dialog._preview()

    accept_dialog(win.mnb._gaussian_filter, pre_call=_preview)

    assert len(casts) == 1
    assert win.slicer_area.data.dtype == np.float32
    xarray.testing.assert_identical(win.slicer_area.displayed_data, expected)
    win.close()


@pytest.mark.parametrize("replace_source", [False, True])
def test_filter_preview_cancel_reuses_committed_result(
    qtbot, monkeypatch, accept_dialog, replace_source
) -> None:
    data = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        dims=("x", "y"),
        coords={"x": np.arange(4), "y": np.arange(5)},
    )
    first = GaussianFilterOperation(sigma={"x": 1.0})
    apply = GaussianFilterOperation.apply
    expected = apply(first, data)
    win = ImageTool(data)
    qtbot.addWidget(win)
    win.show()
    qtbot.waitExposed(win)
    area = win.slicer_area
    area.add_cursor()
    area.apply_filter_operation(first)
    calls: list[None] = []
    preview_values: list[weakref.ReferenceType] = []

    def _apply(op, source):
        calls.append(None)
        result = apply(op, source)
        preview_values.append(weakref.ref(result.data))
        return result

    monkeypatch.setattr(GaussianFilterOperation, "apply", _apply)

    def _preview(dialog: GaussianFilterDialog) -> None:
        dialog.sigma_spins["x"].setValue(2.0)
        dialog._preview()
        xarray.testing.assert_identical(area.displayed_data, expected)
        if replace_source:
            area.replace_source_data(data + 10.0)

    accept_dialog(
        win.mnb._gaussian_filter,
        pre_call=_preview,
        accept_call=lambda dialog: dialog.reject(),
    )

    gc.collect()
    assert len(calls) == 1
    assert preview_values[0]() is None
    if replace_source:
        # Replacing the source cleared the accepted filter while the dialog
        # was open. Cancel must not bring back an unrecorded filtered view.
        expected = data + 10.0
    xarray.testing.assert_identical(area.data, expected)
    if replace_source:
        xarray.testing.assert_identical(area.displayed_data, data + 10.0)
        assert area._accepted_filter_data is None
    else:
        xarray.testing.assert_identical(area.displayed_data, expected)
        assert area._accepted_filter_data is not None
        assert np.shares_memory(area.data.data, area._accepted_filter_data.data)
    win.close()


def test_itool_filter_preview_reject_restores_active_filter(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.linspace(0.0, 0.04, 5), "y": np.arange(5, dtype=float)},
    )
    first_operation = GaussianFilterOperation(sigma={"x": 0.015})
    second_operation = GaussianFilterOperation(sigma={"x": 0.02})
    first_expected = first_operation.apply(data)
    second_expected = second_operation.apply(data)
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(first_operation)

    dialog = GaussianFilterDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    _set_spinbox_text(dialog.sigma_spins["x"], "0.02")
    dialog._preview()
    xarray.testing.assert_identical(win.slicer_area.data, second_expected)
    xarray.testing.assert_identical(win.slicer_area.displayed_data, first_expected)
    display_spec = win.slicer_area.displayed_provenance_spec()
    assert display_spec is not None
    code = display_spec.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    xarray.testing.assert_identical(namespace["derived"], first_expected)

    dialog.reject()

    xarray.testing.assert_identical(win.slicer_area.data, first_expected)
    xarray.testing.assert_identical(win.slicer_area.displayed_data, first_expected)
    assert win.slicer_area._applied_filter.operation == first_operation
    win.close()


def test_accepted_filter_displayed_data_uses_materialized_filter(qtbot) -> None:
    data = xr.DataArray(
        np.arange(9, dtype=float).reshape((3, 3)),
        dims=["x", "y"],
        coords={"x": np.arange(3, dtype=float), "y": np.arange(3, dtype=float)},
    )
    operation = NormalizeOperation(
        dims=("x",),
        mode="min",
    )
    win = ImageTool(data)
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(operation)
    accepted = win.slicer_area.data.copy(deep=True)

    data.values[:] *= 2.0

    recomputed = operation.apply(data)
    assert float(recomputed.values[1, 0]) != float(accepted.values[1, 0])
    xarray.testing.assert_identical(win.slicer_area.data, accepted)
    xarray.testing.assert_identical(win.slicer_area.displayed_data, accepted)
    xarray.testing.assert_identical(
        win.slicer_area._tool_source_parent_data(), accepted
    )

    win.slicer_area._accepted_filter_data = None
    with pytest.raises(RuntimeError, match="Accepted filter data is missing"):
        _ = win.slicer_area.displayed_data
    win.close()


def test_displayed_data_restores_promoted_1d_source(qtbot) -> None:
    data = xr.DataArray(
        np.arange(5, dtype=float),
        dims=["x"],
        coords={"x": np.arange(5, dtype=float)},
    )
    operation = BoxcarFilterOperation(size={"x": 3})
    win = ImageTool(data)
    qtbot.addWidget(win)

    xarray.testing.assert_identical(win.slicer_area.displayed_data, data)

    win.slicer_area.apply_filter_operation(operation)

    xarray.testing.assert_identical(
        win.slicer_area.displayed_data,
        operation.apply(data),
    )
    win.close()


def test_displayed_data_restores_squeezed_singleton_source_dims(qtbot) -> None:
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape((1, 2, 3, 1, 1)),
        dims=("a", "x", "y", "b", "c"),
        coords={
            "a": [5],
            "x": [1, 2],
            "y": [1, 2, 3],
            "b": [6],
            "c": [7],
            "aux": (("a", "x"), [[10, 11]]),
        },
    )
    operation = NormalizeOperation(dims=("x",), mode="min")
    win = ImageTool(data)
    qtbot.addWidget(win)

    xarray.testing.assert_identical(win.slicer_area.displayed_data, data)

    win.slicer_area.apply_filter_operation(operation)

    xarray.testing.assert_identical(
        win.slicer_area.displayed_data,
        operation.apply(data),
    )
    win.close()


@pytest.mark.parametrize("use_dask", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize("filtered", [False, True], ids=["source", "filtered"])
def test_displayed_data_restores_high_dimensional_nonuniform_source(
    qtbot, use_dask: bool, filtered: bool
) -> None:
    values = np.arange(1 * 4 * 5 * 3 * 1, dtype=float).reshape((1, 4, 5, 3, 1))
    if use_dask:
        da = pytest.importorskip("dask.array")
        values = da.from_array(values, chunks=(1, 2, 3, 2, 1))
    data = xr.DataArray(
        values,
        dims=("a", "alpha", "eV", "sample_temp", "c"),
        coords={
            "a": [0.0],
            "alpha": np.linspace(-2.0, 2.0, 4),
            "eV": np.linspace(-0.5, 0.5, 5),
            "sample_temp": [249.4, 251.2, 253.8],
            "c": [1.0],
        },
    )
    operation = BoxcarFilterOperation(size={"sample_temp": 3})
    expected = operation.apply(data) if filtered else data
    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)

    if filtered:
        win.slicer_area.apply_filter_operation(operation, update=False)
    displayed = win.slicer_area.displayed_data

    assert displayed.dims == data.dims
    if use_dask:
        assert displayed.chunks is not None
    xr.testing.assert_identical(displayed.compute(), expected.compute())
    win.close()


@pytest.mark.parametrize("nonuniform", [False, True])
def test_apply_filter_operation_caches_dask_accepted_filter_lazily(
    qtbot, nonuniform
) -> None:
    da = pytest.importorskip("dask.array")
    from dask.callbacks import Callback

    data = xr.DataArray(
        da.from_array(np.arange(12, dtype=float).reshape((3, 4)), chunks=(2, 2)),
        dims=["x", "y"],
        coords={
            "x": [0.0, 0.2, 1.0] if nonuniform else np.arange(3, dtype=float),
            "y": np.arange(4, dtype=float),
        },
    )
    operation = NormalizeOperation(
        dims=("x",),
        mode="min",
    )
    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)
    source_replaced: list[xr.DataArray] = []
    data_edited: list[bool] = []
    win.slicer_area.sigSourceDataReplaced.connect(source_replaced.append)
    win.slicer_area.sigDataEdited.connect(lambda: data_edited.append(True))

    computed_keys: list[object] = []
    with Callback(pretask=lambda key, _dsk, _state: computed_keys.append(key)):
        win.slicer_area.apply_filter_operation(
            operation,
            update=False,
            emit_edited=True,
        )
        cached = win.slicer_area.displayed_data

    assert len(source_replaced) == 1
    assert data_edited == [True]
    assert computed_keys == []
    assert win.slicer_area.data.chunks is not None
    assert cached.chunks is not None
    xarray.testing.assert_identical(
        cached.compute(),
        operation.apply(data).compute(),
    )
    xarray.testing.assert_identical(
        win.slicer_area.main_image.current_data.compute(),
        operation.apply(data).compute(),
    )
    win.close()


def test_compute_chunked_preserves_accepted_filter(qtbot) -> None:
    da = pytest.importorskip("dask.array")

    data = xr.DataArray(
        da.from_array(np.arange(12, dtype=float).reshape((3, 4)), chunks=(2, 2)),
        dims=["x", "y"],
        coords={"x": np.arange(3, dtype=float), "y": np.arange(4, dtype=float)},
    )
    operation = NormalizeOperation(
        dims=("x",),
        mode="min",
    )
    win = ImageTool(data, auto_compute=False)
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(operation, update=False)

    win.slicer_area._compute_chunked()

    loaded = data.compute()
    expected = operation.apply(loaded)
    assert win.slicer_area._data.chunks is None
    assert win.slicer_area._accepted_filter_provenance_operation == operation
    xarray.testing.assert_identical(win.slicer_area.data, expected)
    xarray.testing.assert_identical(win.slicer_area.displayed_data, expected)
    win.close()


def test_itool_reload_reapplies_accepted_filter(qtbot, tmp_path: pathlib.Path) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.linspace(0.0, 0.04, 5), "y": np.arange(5, dtype=float)},
        name="scan",
    )
    updated = data + 100.0
    current = {"data": data}
    file_path = tmp_path / "scan.h5"
    file_path.touch()

    def _load_current(_path: str) -> xr.DataArray:
        return current["data"]

    operation = GaussianFilterOperation(sigma={"x": 0.015})
    win = ImageTool(
        data,
        file_path=file_path,
        load_func=(_load_current, {}, FileDataSelection(kind="dataarray")),
    )
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(operation)
    source_changed: list[bool] = []
    source_replaced: list[xr.DataArray] = []
    win.slicer_area.sigSourceDataChanged.connect(lambda: source_changed.append(True))
    win.slicer_area.sigSourceDataReplaced.connect(source_replaced.append)

    expected = operation.apply(data)
    xarray.testing.assert_identical(win.slicer_area.data, expected)
    assert win.slicer_area.reloadable

    current["data"] = updated
    with qtbot.wait_signal(win.slicer_area.sigDataChanged):
        win.slicer_area.reload()

    updated_expected = operation.apply(updated)
    xarray.testing.assert_identical(win.slicer_area._data, updated)
    xarray.testing.assert_identical(win.slicer_area.data, updated_expected)
    xarray.testing.assert_identical(win.slicer_area.displayed_data, updated_expected)
    assert win.slicer_area._applied_filter.operation == operation
    assert source_changed == [True]
    assert len(source_replaced) == 1
    xarray.testing.assert_identical(source_replaced[0], updated_expected)

    win.close()


def test_itool_reload_filter_failure_keeps_existing_filtered_data(
    qtbot, tmp_path: pathlib.Path, monkeypatch
) -> None:
    data = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["x", "y"],
        coords={"x": np.linspace(0.0, 0.04, 5), "y": np.arange(5, dtype=float)},
        name="scan",
    )
    bad_reload = xr.DataArray(
        np.arange(25, dtype=float).reshape((5, 5)),
        dims=["u", "y"],
        coords={"u": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
        name="scan",
    )
    current = {"data": data}
    file_path = tmp_path / "scan.h5"
    file_path.touch()

    def _load_current(_path: str) -> xr.DataArray:
        return current["data"]

    operation = GaussianFilterOperation(sigma={"x": 0.015})
    win = ImageTool(
        data,
        file_path=file_path,
        load_func=(_load_current, {}, FileDataSelection(kind="dataarray")),
    )
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(operation)
    expected_source = win.slicer_area._data.copy(deep=True)
    expected_display = win.slicer_area.data.copy(deep=True)
    errors: list[tuple[str, str]] = []

    def _critical(parent, title, text, informative_text="", detailed_text=None):
        del parent, informative_text, detailed_text
        errors.append((title, text))

    monkeypatch.setattr(erlab.interactive.utils.MessageDialog, "critical", _critical)

    current["data"] = bad_reload
    assert not win.slicer_area._reload()

    assert errors == [("Error", "An error occurred while reloading data.")]
    xarray.testing.assert_identical(win.slicer_area._data, expected_source)
    xarray.testing.assert_identical(win.slicer_area.data, expected_display)
    assert win.slicer_area._accepted_filter_provenance_operation == operation

    win.close()


def test_itool_empty_filter_accept_clears_active_filter(qtbot) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.linspace(0.0, 0.04, 5), "y": np.arange(5, dtype=float)},
    )
    operation = GaussianFilterOperation(sigma={"x": 0.015})
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    win.slicer_area.apply_filter_operation(operation)

    dialog = GaussianFilterDialog(win.slicer_area)
    qtbot.addWidget(dialog)
    dialog.dim_checks["x"].setChecked(False)
    dialog.accept()

    assert win.slicer_area._applied_func is None
    assert win.slicer_area._applied_filter is None
    xarray.testing.assert_identical(win.slicer_area.data, data)
    win.close()


def test_itool_filter_accept_and_reset_are_undoable(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.linspace(0.0, 0.04, 5), "y": np.arange(5, dtype=float)},
    )
    sigma = 0.015
    operation = GaussianFilterOperation(sigma={"x": sigma})
    expected = operation.apply(data)
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    def _set_filter(dialog: GaussianFilterDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        _set_spinbox_text(dialog.sigma_spins["x"], str(sigma))

    accept_dialog(win.mnb._gaussian_filter, pre_call=_set_filter)

    xarray.testing.assert_identical(win.slicer_area.data, expected)
    assert win.slicer_area.undoable

    with qtbot.wait_signal(win.slicer_area.sigSourceDataReplaced):
        win.slicer_area.undo()
    xarray.testing.assert_identical(win.slicer_area.data, data)
    assert win.slicer_area._accepted_filter_provenance_operation is None

    with qtbot.wait_signal(win.slicer_area.sigSourceDataReplaced):
        win.slicer_area.redo()
    xarray.testing.assert_identical(win.slicer_area.data, expected)
    assert win.slicer_area._accepted_filter_provenance_operation == operation

    win.mnb._reset_filters()
    xarray.testing.assert_identical(win.slicer_area.data, data)

    with qtbot.wait_signal(win.slicer_area.sigSourceDataReplaced):
        win.slicer_area.undo()
    xarray.testing.assert_identical(win.slicer_area.data, expected)
    assert win.slicer_area._accepted_filter_provenance_operation == operation
    win.close()


def test_itool_normalize_filter_copies_code_and_records_display_provenance(
    qtbot, accept_dialog, monkeypatch
) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(5, dtype=float), "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    monkeypatch.setattr(
        type(win.slicer_area),
        "watched_data_name",
        property(lambda _self: "data"),
    )

    def _set_normalize_params(dialog: NormalizeDialog) -> None:
        dialog.dim_checks["x"].setChecked(True)
        dialog.opts[1].setChecked(True)
        with qtbot.wait_signal(dialog._sigCodeCopied):
            dialog.copy_button.click()

    accept_dialog(win.mnb._normalize, pre_call=_set_normalize_params)

    expected = normalize(data, ("x",), 1)
    xarray.testing.assert_identical(win.slicer_area.data, expected)
    xarray.testing.assert_identical(
        _exec_data_fragment(data, pyperclip.paste()),
        expected,
    )

    display_code = win.slicer_area.displayed_provenance_spec()
    assert display_code is not None
    code = display_code.display_code()
    assert code is not None
    namespace = _exec_generated_code(code, {"data": data.copy(deep=True)})
    xarray.testing.assert_identical(namespace["derived"], expected)

    win.close()


def test_itool_gaussian_filter_fwhm_path_and_code(qtbot, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(25).reshape((5, 5)).astype(float),
        dims=["x", "y"],
        coords={"x": np.linspace(0.0, 0.04, 5), "y": np.arange(5, dtype=float)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)
    monkeypatch.setattr(
        type(win.slicer_area),
        "watched_data_name",
        property(lambda _self: "data"),
    )

    dialog = GaussianFilterDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    fwhm_literal = "0.0351234567890123"
    expected_sigma = float(fwhm_literal) / (2 * np.sqrt(2 * np.log(2)))
    dialog.dim_checks["x"].setChecked(True)
    _set_spinbox_text(dialog.fwhm_spins["x"], fwhm_literal)

    sigma_literal = dialog.sigma_spins["x"].text()
    assert sigma_literal == str(expected_sigma)
    assert dialog.fwhm_spins["x"].text() == fwhm_literal

    code = dialog.make_code()
    namespace = _exec_generated_code(
        f"result = {code}",
        {"data": data.copy(deep=True)},
    )
    result = namespace["result"]
    assert isinstance(result, xr.DataArray)
    xarray.testing.assert_identical(
        result,
        erlab.analysis.image.gaussian_filter(data, sigma={"x": expected_sigma}),
    )

    xarray.testing.assert_identical(
        dialog.process_data(data),
        erlab.analysis.image.gaussian_filter(data, sigma={"x": expected_sigma}),
    )

    dialog.close()
    win.close()


def test_itool_gaussian_filter_disables_unsupported_dimensions(qtbot) -> None:
    data = xr.DataArray(
        np.arange(125).reshape((1, 5, 5, 5)).astype(float),
        dims=["x", "y", "z", "t"],
        coords={
            "x": [0.0],
            "y": np.full(5, 0.5),
            "z": np.array([0.0, 0.2, 0.5, 0.7, 1.0]),
            "t": np.arange(5, dtype=float),
        },
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    dialog = GaussianFilterDialog(win.slicer_area)
    qtbot.addWidget(dialog)

    assert not dialog.dim_checks["x"].isEnabled()
    assert "at least two coordinate values" in dialog.dim_checks["x"].toolTip()
    assert not dialog.dim_checks["y"].isEnabled()
    assert "constant coordinates" in dialog.dim_checks["y"].toolTip()
    assert not dialog.dim_checks["z"].isEnabled()
    assert "uniformly spaced coordinates" in dialog.dim_checks["z"].toolTip()

    assert dialog.dim_checks["t"].isEnabled()
    assert not dialog.sigma_spins["t"].isEnabled()
    assert not dialog.fwhm_spins["t"].isEnabled()

    dialog.close()
    win.close()


@pytest.mark.parametrize("exported", [False, True])
def test_standalone_dask_menu_replays_layout_after_reload(
    qtbot, tmp_path, manager_context, exported
):
    import dask

    from erlab._provenance import FileVersion

    scan = xr.DataArray(np.arange(48.0).reshape(6, 8), dims=("x", "y"), name="scan")
    path = tmp_path / "chunked.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    win = ImageTool(
        scan,
        file_path=path,
        _file_backing=FileVersion.capture(path) if exported else None,
        load_func=(
            xr.load_dataarray,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataarray"),
        ),
    )
    if exported:
        with manager_context() as manager:
            manager.add_imagetool(win, show=False)
            saved = win.to_dataset()
        win = ImageTool.from_dataset(saved)
    qtbot.addWidget(win)
    area = win.slicer_area
    with dask.config.set({"array.chunk-size": "64 B"}):
        expected = scan.chunk("auto")
        area.chunk_auto_act.trigger()
    for action in ("auto", "chunk", "compute"):
        if action == "chunk":
            area._set_chunks({"x": 3})
            expected = expected.chunk({"x": 3})
        elif action == "compute":
            area.compute_act.trigger()
            expected = expected.compute()
        assert area._reload()
        code = win.provenance_spec.display_code()
        copied = _exec_generated_code(code, {})[win.provenance_spec.active_name]
        for actual in (area.displayed_data, copied):
            assert actual.chunks == expected.chunks
            xr.testing.assert_identical(actual, expected)


def test_itool_auto_chunk(qtbot) -> None:
    data = xr.DataArray(
        np.arange(100).reshape((10, 10)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(10), "y": np.arange(10)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    # Auto chunk
    win.slicer_area._auto_chunk()
    assert win.slicer_area._data.chunks is not None


def test_itool_chunk(qtbot, accept_dialog) -> None:
    data = xr.DataArray(
        np.arange(100).reshape((10, 10)).astype(float),
        dims=["x", "y"],
        coords={"x": np.arange(10), "y": np.arange(10)},
    )
    win = itool(data, execute=False)
    qtbot.addWidget(win)

    # Test chunk dialog
    def _set_dialog_params(dialog: erlab.interactive.utils.ChunkEditDialog) -> None:
        dialog.table.item(0, 2).setText("4")
        dialog.table.item(1, 2).setText("5")

    with qtbot.wait_signal(win.slicer_area.sigDataChanged):
        accept_dialog(win.slicer_area._edit_chunks, pre_call=_set_dialog_params)

    # Check if the data is chunked
    assert win.slicer_area._data.chunks is not None
    assert win.slicer_area._data.chunks == ((4, 4, 2), (5, 5))

    win.close()
