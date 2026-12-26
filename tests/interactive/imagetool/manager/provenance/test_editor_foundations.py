import contextlib
import dataclasses
import gc
import pathlib
import types
import typing
import warnings
import weakref
from collections.abc import Sequence

import numpy as np
import pytest
import xarray as xr
from qtpy import QtCore, QtWidgets

import erlab
import erlab.interactive.imagetool.dialogs as imagetool_dialogs
import erlab.interactive.imagetool.manager._details_panel as manager_details_panel
import erlab.interactive.imagetool.manager._dialogs as manager_dialogs
import erlab.interactive.imagetool.manager._extensions._dialogs as extension_dialogs
import erlab.interactive.imagetool.manager._lineage as manager_lineage
import erlab.interactive.imagetool.manager._widgets as manager_widgets
import erlab.interactive.imagetool.manager._wrapper as manager_wrapper
from erlab._provenance._files import (
    _deserialize_loader_kwargs,
    _load_provenance_from_file_details,
    _serialize_loader_kwargs,
)
from erlab._provenance._model import (
    DerivationEntry,
    FileDataSelection,
    FileLoadSource,
    FileReplayCall,
    ScriptInput,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _ProvenanceDisplayRow,
    _ProvenanceStepRef,
    file_load,
    full_data,
    script,
)
from erlab._provenance._operations import (
    AffineCoordOperation,
    AssignAttrsOperation,
    AssignCoord1DOperation,
    AssignCoordsOperation,
    AssignScalarCoordOperation,
    BoxcarFilterOperation,
    CoarsenOperation,
    DenoiseOperation,
    DivideByCoordOperation,
    DropScalarCoordsOperation,
    GaussianFilterOperation,
    ImageDerivativeOperation,
    InterpolationOperation,
    IselOperation,
    KspaceConvertOperation,
    LeadingEdgeOperation,
    NormalizeOperation,
    QSelAggregationOperation,
    QSelOperation,
    RemoveMeshOperation,
    RenameDimsCoordsOperation,
    RotateOperation,
    ScriptCodeOperation,
    SelOperation,
    SortByOperation,
    SwapDimsOperation,
    SymmetrizeNfoldOperation,
    SymmetrizeOperation,
    ThinOperation,
    UniformInterpolationOperation,
)
from erlab._provenance._trust import provenance_code_trust_entries
from erlab.interactive._code_trust import (
    issue_complete_execution_capability,
    new_document_trust,
)
from erlab.interactive.imagetool.dialogs import SelectionDialog
from erlab.interactive.imagetool.manager._provenance_edit import (
    _controller as provenance_edit_controller,
)
from erlab.interactive.imagetool.manager._provenance_edit import (
    _editors as provenance_editors,
)
from erlab.interactive.imagetool.manager._provenance_edit import (
    _files as provenance_edit_files,
)
from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevisionStore
from tests.interactive.imagetool.manager.provenance._common import (
    _fake_edit_controller,
    _fake_edit_node,
    _manager_provenance_file_spec,
    _manager_replay_file_spec,
)


class _LineageKeyNode:
    imagetool = None
    source_spec = object()

    def __init__(
        self,
        manager: typing.Any,
        uid: str,
        parent_uid: str | None,
        generation: int,
    ) -> None:
        self.manager = manager
        self.uid = uid
        self.parent_uid = parent_uid
        self._derivation_display_rows_generation = generation

    @property
    def _derivation_display_rows_lineage_generation(self) -> tuple[int, ...]:
        node_type = manager_wrapper._ManagedWindowNode
        getter = node_type._derivation_display_rows_lineage_generation.fget
        if getter is None:
            raise RuntimeError("lineage generation property has no getter")
        return getter(self)


def test_file_load_edit_dialog_uses_loader_options_widget(qtbot) -> None:
    load_source = FileLoadSource(
        path="scan.h5",
        loader_label="Load Function",
        loader_text="xarray.load_dataarray",
        kwargs_text="engine='h5netcdf'",
        replay_call=FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            kwargs={"engine": "h5netcdf"},
            selected_index=0,
        ),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(load_source, parent)
    qtbot.addWidget(dialog)

    assert isinstance(dialog.loader_options, manager_dialogs._LoaderOptionsWidget)
    assert dialog.kwargs_edit is dialog.loader_options.kwargs_line

    dialog.kwargs_edit.setText("engine='h5netcdf', chunks={'x': 1}")

    assert dialog.loader_options.checked_filter()[2] == {
        "engine": "h5netcdf",
        "chunks": {"x": 1},
    }


@pytest.mark.parametrize(
    "settings", [{}, {"chunks": {}}, {"chunks": "auto"}, {"chunks": {"x": 2}}]
)
def test_file_load_editor_matches_engine_and_keeps_chunk_settings(qtbot, settings):
    kwargs = {"engine": "h5netcdf", **settings}
    spec = _load_provenance_from_file_details(
        pathlib.Path("scan.h5"),
        (xr.open_dataarray, kwargs, FileDataSelection(kind="dataarray")),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    choices = {
        "Other": (xr.open_dataarray, {"engine": "zarr", "chunks": "auto"}),
        "Generic": (xr.open_dataarray, {}),
        "HDF5": (xr.open_dataarray, {"engine": "h5netcdf", "chunks": "auto"}),
    }
    dialog = provenance_edit_files._FileLoadEditDialog(
        spec.file_load_source,
        parent,
        file_loaders=lambda _path: choices,
    )
    qtbot.addWidget(dialog)
    assert dialog.loader_options.checked_filter() == ("HDF5", xr.open_dataarray, kwargs)
    assert choices["HDF5"][1]["chunks"] == "auto"


@pytest.mark.parametrize(
    ("loader", "selection"),
    [
        (xr.open_dataarray, FileDataSelection(kind="dataarray")),
        (xr.open_dataset, FileDataSelection(kind="dataset_variable", value="signal")),
        (
            xr.open_datatree,
            FileDataSelection(kind="datatree_variable", value=("/run", "signal")),
        ),
    ],
)
def test_graph_file_load_keeps_recorded_reader_outside_open_menu(
    qtbot, loader, selection
):
    kwargs = {"chunks": {"x": 2}}
    spec = _load_provenance_from_file_details(
        pathlib.Path("scan.nc"), (loader, kwargs, selection)
    )
    source = spec.file_load_source
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(source, parent, graph_load=True)
    qtbot.addWidget(dialog)
    assert dialog.loader_options.checked_filter()[1:] == (loader, kwargs)
    dialog.path_edit.setText("moved.nc")
    edited = dialog.provenance_spec(active_name="scan", replay_steps=())
    assert edited.file_load_source.replay_call == source.replay_call
    if loader is not xr.open_dataarray:
        assert len(dialog.loader_options._valid_loaders) == 1


def test_graph_file_load_filters_choices_during_path_edits(qtbot, example_loader):
    plugin = example_loader()
    kwargs = {"engine": "h5netcdf", "chunks": {"x": 2}}
    spec = _load_provenance_from_file_details(
        pathlib.Path("scan.h5"),
        (xr.open_dataarray, kwargs, FileDataSelection(kind="dataarray")),
    )

    def file_loaders(path):
        choices = {"Plugin": (plugin.load, {}), "Dataset": (xr.load_dataset, {})}
        if path.suffix == ".h5":
            choices["HDF5"] = (
                xr.open_dataarray,
                {"engine": "h5netcdf", "chunks": "auto"},
            )
        if path.suffix == ".ibw":
            choices["Igor"] = (xr.load_dataarray, {"engine": "erlab-igor"})
        return choices

    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(
        spec.file_load_source,
        parent,
        graph_load=True,
        file_loaders=file_loaders,
    )
    qtbot.addWidget(dialog)
    assert list(dialog.loader_options._valid_loaders) == ["HDF5"]
    dialog.kwargs_edit.setText("engine='h5netcdf', chunks={'x': 3}")
    for name in ("moved", "moved.h5"):
        dialog.path_edit.setText(name)
        assert len(dialog.loader_options._valid_loaders) == 1
        assert dialog.loader_options.checked_filter()[2]["chunks"] == {"x": 3}
    dialog.path_edit.setText("moved.ibw")
    assert list(dialog.loader_options._valid_loaders) == ["Igor"]
    assert dialog.loader_options.checked_filter()[2] == {"engine": "erlab-igor"}


def test_file_load_edit_dialog_falls_back_to_unfiltered_loaders(
    qtbot,
    tmp_path: pathlib.Path,
) -> None:
    calls: list[pathlib.Path | None] = []
    name_filter = "NetCDF (*.nc)"

    def file_loaders(path=None):
        calls.append(path)
        if path is not None:
            return {}
        return {name_filter: (xr.load_dataarray, {})}

    load_source = FileLoadSource(
        path=str(tmp_path / "scan.nc"),
        loader_label="Load Function",
        loader_text="xarray.load_dataarray",
        kwargs_text="(none)",
        replay_call=FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            selection=FileDataSelection(kind="dataarray"),
        ),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(
        load_source,
        parent,
        file_loaders=file_loaders,
    )
    qtbot.addWidget(dialog)

    dialog.path_edit.setText(str(tmp_path / "replacement.nc"))

    assert dialog.loader_options._valid_loaders[name_filter][0] is xr.load_dataarray
    assert calls.count(None) >= 2

    def path_specific_loaders(path=None):
        if path is None:
            return {name_filter: (xr.load_dataarray, {})}
        return {"Dataset (*.nc)": (xr.load_dataset, {})}

    recorded_fallback = provenance_edit_files._FileLoadEditDialog(
        load_source,
        parent,
        file_loaders=path_specific_loaders,
    )
    qtbot.addWidget(recorded_fallback)
    assert (
        recorded_fallback.loader_options._valid_loaders[name_filter][0]
        is xr.load_dataarray
    )


def test_file_load_edit_dialog_edits_extension_loader_parameters(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    from erlab._provenance._settings import ExecutionSettings

    data_path = tmp_path / "scan.txt"
    data_path.write_text("1\n")
    source_hash = "a" * 64
    settings = ExecutionSettings.from_options({"arithmetic_join": "outer"})
    descriptor = erlab.extensions.LoaderDescriptor(
        id="load_lab_data",
        name="Load Lab Data",
        category="Lab",
        summary="Load one lab data file.",
        function_name="load_lab_data",
        extensions=(".txt",),
        parameters=(
            erlab.extensions.ParameterDescriptor(
                id="scale",
                kind=erlab.extensions.ParameterKind.NUMBER,
                required=False,
                default=1.0,
            ),
        ),
    )

    class _LoaderCall:
        script_name = "lab_loader.py"
        loader_id = "load_lab_data"
        __name__ = "load"

        def __init__(self, execution=None) -> None:
            self.source_hash = source_hash
            self.descriptor = descriptor
            self.execution = execution

        def for_submission(self, execution):
            return _LoaderCall(execution)

        def __call__(self, path: pathlib.Path, **kwargs: typing.Any) -> xr.DataArray:
            del path, kwargs
            return xr.DataArray([1.0])

    loader_call = _LoaderCall()
    name_filter = "Load Lab Data (*.txt)"
    load_source = FileLoadSource(
        path=str(data_path),
        loader_label="Extension Loader",
        loader_text="lab_loader.py: load_lab_data",
        kwargs_text="scale=2.0",
        replay_call=FileReplayCall(
            kind="extension_loader",
            target="lab_loader.py",
            source_hash=source_hash,
            capability_id="load_lab_data",
            execution=settings,
            kwargs=_serialize_loader_kwargs({"scale": 2.0}),
            selection=FileDataSelection(kind="dataarray"),
        ),
    )
    observed_values: list[dict[str, typing.Any]] = []
    parameter_dialog_accepted = True

    class _ParameterDialog:
        def __init__(
            self,
            received_descriptor: erlab.extensions.LoaderDescriptor,
            parent: QtWidgets.QWidget,
            values: dict[str, typing.Any],
        ) -> None:
            del parent
            if received_descriptor is not descriptor:
                raise RuntimeError("The editor received the wrong loader descriptor")
            observed_values.append(dict(values))
            self.parameters = {"scale": 3.0}

        def exec(self) -> int:
            return int(
                QtWidgets.QDialog.DialogCode.Accepted
                if parameter_dialog_accepted
                else QtWidgets.QDialog.DialogCode.Rejected
            )

    monkeypatch.setattr(
        extension_dialogs,
        "_ExtensionParameterDialog",
        _ParameterDialog,
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(
        load_source,
        parent,
        file_loaders=lambda _path=None: {name_filter: (loader_call, {"scale": 1.0})},
    )
    qtbot.addWidget(dialog)

    dialog.accept()

    assert dialog.result() == int(QtWidgets.QDialog.DialogCode.Accepted)
    assert observed_values == [{"scale": 2.0}]
    candidate = dialog.provenance_spec(active_name="data", replay_steps=())
    replay_call = candidate.file_load_source.replay_call
    if replay_call is None:
        raise RuntimeError("The edited file load has no replay call")
    assert replay_call.kind == "extension_loader"
    assert replay_call.target == "lab_loader.py"
    assert replay_call.source_hash == source_hash
    assert replay_call.capability_id == "load_lab_data"
    assert replay_call.execution == settings
    assert _deserialize_loader_kwargs(replay_call.kwargs) == {"scale": 3.0}

    parameter_dialog_accepted = False
    canceled_dialog = provenance_edit_files._FileLoadEditDialog(
        load_source,
        parent,
        file_loaders=lambda _path=None: {name_filter: (loader_call, {"scale": 1.0})},
    )
    qtbot.addWidget(canceled_dialog)
    canceled_dialog.accept()
    assert canceled_dialog.result() == int(QtWidgets.QDialog.DialogCode.Rejected)


def test_file_load_edit_dialog_does_not_substitute_for_missing_extension_loader(
    qtbot,
    tmp_path: pathlib.Path,
) -> None:
    data_path = tmp_path / "scan.txt"
    data_path.write_text("1\n")
    load_source = FileLoadSource(
        path=str(data_path),
        loader_label="Extension Loader",
        loader_text="lab_loader.py: load_lab_data",
        kwargs_text="scale=2.0",
        replay_call=FileReplayCall(
            kind="extension_loader",
            target="lab_loader.py",
            source_hash="a" * 64,
            capability_id="load_lab_data",
            kwargs={"scale": 2.0},
            selection=FileDataSelection(kind="dataarray"),
        ),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)

    with pytest.raises(RuntimeError, match="recorded file loader"):
        provenance_edit_files._FileLoadEditDialog(
            load_source,
            parent,
            file_loaders=lambda _path=None: {
                "Unrelated loader (*.txt)": (xr.load_dataarray, {})
            },
        )


def test_unavailable_file_loader_stops_edit_before_replay(qtbot, monkeypatch, tmp_path):
    path = tmp_path / "scan.h5"
    spec = _manager_replay_file_spec(path)
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    qtbot.addWidget(controller._manager)
    reasons = []
    monkeypatch.setattr(controller, "_show_unavailable", reasons.append)
    monkeypatch.setattr(
        controller, "_show_failed", lambda title, exc: pytest.fail(f"{title}: {exc}")
    )
    controller._manager._available_file_loaders = lambda _path: {
        "Other": (xr.load_dataset, {})
    }
    row = next(
        row
        for row in spec.display_rows()
        if row.edit_ref is not None and row.edit_ref.kind == "file_load"
    )
    controller.edit_row(row)
    controller.edit_file_load_source(node, path)
    assert len(reasons) == 2
    assert all("xarray.load_dataarray" in reason for reason in reasons)
    assert node.displayed_provenance_spec == spec


def test_loader_disappears_during_path_edit(qtbot):
    spec = _manager_replay_file_spec(pathlib.Path("scan.h5"))
    choices = {"HDF5": (xr.load_dataarray, {"engine": "h5netcdf"})}
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(
        spec.file_load_source, parent, file_loaders=lambda _path: choices.copy()
    )
    qtbot.addWidget(dialog)
    dialog.kwargs_edit.setText("engine='h5netcdf', mask_and_scale=False")
    ok = dialog.button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
    saved = choices.pop("HDF5")
    dialog.path_edit.setText("moved")
    assert not ok.isEnabled()
    assert not dialog.loader_options.isEnabled()
    choices["Other"] = (xr.load_dataset, {})
    dialog.path_edit.setText("moved.h5")
    assert not ok.isEnabled()
    assert not dialog.batch_note.isHidden()
    choices.clear()
    choices["HDF5"] = saved
    dialog.path_edit.setText("replacement.h5")
    assert ok.isEnabled()
    assert dialog.loader_options.checked_filter()[2]["mask_and_scale"] is False


def test_missing_extension_loader_provenance_is_not_editable(
    tmp_path: pathlib.Path,
) -> None:
    data_path = tmp_path / "scan.txt"
    data_path.write_text("1\n")
    spec = file_load(
        start_label="Load data",
        seed_code=None,
        file_load_source=FileLoadSource(
            path=str(data_path),
            loader_label="Extension Loader",
            loader_text="lab_loader.py: load_lab_data",
            kwargs_text="",
            replay_call=FileReplayCall(
                kind="extension_loader",
                target="lab_loader.py",
                source_hash="a" * 64,
                capability_id="load_lab_data",
                selection=FileDataSelection(kind="dataarray"),
            ),
        ),
    )
    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    controller._manager._extensions.capability_status = lambda *_args: "missing-source"
    row = next(
        row
        for row in spec.display_rows()
        if row.edit_ref is not None and row.edit_ref.kind == "file_load"
    )

    editable, reason = controller.can_edit_row(row)

    assert not editable
    assert reason


def test_file_load_edit_dialog_restores_spreadsheet_metadata_controls(
    qtbot,
    tmp_path: pathlib.Path,
    example_loader,
) -> None:
    source = erlab.io.metadata.ExcelMetadataSource(
        tmp_path / "metadata.xlsx",
        sheet_name="Measurements",
        file_name_column="File",
        coordinate_mapping={"Temperature": "sample_temp"},
        row_range=(20, 27),
    )
    load_source = FileLoadSource(
        path=str(tmp_path / "scan.h5"),
        loader_label="Loader",
        loader_text="example",
        kwargs_text="",
        replay_call=FileReplayCall(
            kind="erlab_loader",
            target="example",
            kwargs=_serialize_loader_kwargs(
                {
                    "single": True,
                    "metadata": source,
                    "loader_extensions": {"additional_coords": {"gui_extra": 7.0}},
                }
            ),
            selected_index=0,
        ),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(load_source, parent)
    qtbot.addWidget(dialog)

    assert provenance_edit_files._parse_loader_kwargs(dialog.kwargs_edit.text()) == {
        "single": True
    }
    assert dialog.loader_options.metadata_clear_button.isEnabled()
    selected_kwargs = dialog.loader_options.checked_filter()[2]
    assert selected_kwargs["loader_extensions"] == {
        "additional_coords": {"gui_extra": 7.0}
    }
    selected_metadata = selected_kwargs["metadata"]
    assert isinstance(selected_metadata, erlab.io.metadata.ExcelMetadataSource)
    assert selected_metadata.sheet_name == "Measurements"
    assert selected_metadata.coordinate_mapping == {"Temperature": "sample_temp"}
    assert selected_metadata.row_range == (20, 27)


def test_file_load_edit_dialog_open_is_metadata_only(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_source = FileLoadSource(
        path="scan.h5",
        loader_label="Load Function",
        loader_text="xarray.load_dataarray",
        kwargs_text="engine='h5netcdf'",
        replay_call=FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            kwargs={"engine": "h5netcdf"},
            selected_index=0,
        ),
    )
    monkeypatch.setattr(
        provenance_edit_files,
        "_load_provenance_from_file_details",
        lambda *_args, **_kwargs: pytest.fail(
            "opening file-load editor must not rebuild load provenance"
        ),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)

    dialog = provenance_edit_files._FileLoadEditDialog(load_source, parent)
    qtbot.addWidget(dialog)

    assert dialog.file_path() == pathlib.Path("scan.h5")


def test_file_load_edit_dialog_allows_loader_change(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    example_loader,
) -> None:
    loader = example_loader()
    monkeypatch.setitem(erlab.io.loaders._loaders, loader.name, loader)
    monkeypatch.setitem(erlab.io.loaders._alias_mapping, loader.name, loader.name)
    file_path = tmp_path / "scan.h5"
    xr.DataArray(
        np.ones((2, 3)),
        dims=("ThetaX", "BindingEnergy"),
    ).to_netcdf(file_path, engine="h5netcdf")
    load_source = FileLoadSource(
        path=str(file_path),
        loader_label="Load Function",
        loader_text="xarray.load_dataarray",
        kwargs_text="engine='h5netcdf'",
        replay_call=FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            kwargs={"engine": "h5netcdf"},
            selected_index=0,
        ),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(load_source, parent)
    qtbot.addWidget(dialog)

    loader_filters = list(dialog.loader_options._valid_loaders)
    example_filter = next(
        name
        for name, (func, _kwargs) in dialog.loader_options._valid_loaders.items()
        if getattr(func, "__self__", None) is loader
    )
    dialog.loader_options._button_group.button(
        loader_filters.index(example_filter)
    ).setChecked(True)
    dialog.kwargs_edit.setText("single=True")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", erlab.io.dataloader.ValidationWarning)
        spec = dialog.provenance_spec(active_name="derived", replay_steps=())

    assert spec.file_load_source is not None
    replay_call = spec.file_load_source.replay_call
    assert replay_call is not None
    assert replay_call.kind == "erlab_loader"
    assert replay_call.target == "example"
    assert replay_call.kwargs == {"single": True}
    assert replay_call.selection == FileDataSelection(kind="dataarray")

    node = _fake_edit_node(spec)
    controller = _fake_edit_controller(node)
    qtbot.addWidget(controller._manager)
    with pytest.raises(ValueError, match="file selection"):
        controller._file_load_change(node, "recorded", spec)


def test_file_load_edit_dialog_updates_loader_options_for_replacement_path(
    qtbot,
    tmp_path: pathlib.Path,
) -> None:
    load_source = FileLoadSource(
        path=str(tmp_path / "scan.h5"),
        loader_label="Load Function",
        loader_text="xarray.load_dataarray",
        kwargs_text="engine='h5netcdf'",
        replay_call=FileReplayCall(
            kind="callable",
            target="xarray.load_dataarray",
            kwargs={"engine": "h5netcdf"},
            selected_index=0,
        ),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(load_source, parent)
    qtbot.addWidget(dialog)

    initial_filter = dialog._checked_filter_name()
    assert initial_filter is not None
    dialog.kwargs_edit.setText("engine='h5netcdf', chunks={'x': 1}")

    same_suffix_path = tmp_path / "replacement.h5"
    dialog.path_edit.setText(str(same_suffix_path))

    assert dialog.loader_options._sample_paths == (same_suffix_path,)
    assert dialog._checked_filter_name() == initial_filter
    assert dialog.kwargs_edit.text() == "engine='h5netcdf', chunks={'x': 1}"

    new_suffix_path = tmp_path / "replacement.nc"
    dialog.path_edit.setText(str(new_suffix_path))

    loader_filters = tuple(dialog.loader_options._valid_loaders)
    assert dialog.loader_options._sample_paths == (new_suffix_path,)
    assert initial_filter not in loader_filters
    assert any("*.nc" in name for name in loader_filters)


def test_file_load_edit_dialog_preserves_edited_metadata_across_filter_rebuild(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    example_loader,
) -> None:
    loader = example_loader()
    pxt_filter = "Example Single File (*.pxt)"
    zip_filter = "Example Data (*.zip)"

    def file_loaders(path=None):
        suffix = pathlib.Path(path).suffix if path is not None else ""
        if suffix == ".pxt":
            return {pxt_filter: (loader.load, {"single": True})}
        if suffix == ".zip":
            return {zip_filter: (loader.load, {})}
        return {
            pxt_filter: (loader.load, {"single": True}),
            zip_filter: (loader.load, {}),
        }

    monkeypatch.setattr(erlab.interactive.utils, "file_loaders", file_loaders)
    original_source = erlab.io.metadata.ExcelMetadataSource(
        tmp_path / "original.xlsx",
        sheet_name="Measurements",
        file_name_column="File",
    )
    replacement_source = erlab.io.metadata.ExcelMetadataSource(
        tmp_path / "replacement.xlsx",
        sheet_name="Measurements",
        file_name_column="File",
    )
    load_source = FileLoadSource(
        path=str(tmp_path / "scan.pxt"),
        loader_label="Loader",
        loader_text="example",
        kwargs_text="",
        replay_call=FileReplayCall(
            kind="erlab_loader",
            target="example",
            kwargs=_serialize_loader_kwargs(
                {
                    "single": True,
                    "metadata": original_source,
                    "loader_extensions": {"coordinate_attrs": ("old",)},
                }
            ),
            selected_index=0,
        ),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(load_source, parent)
    qtbot.addWidget(dialog)

    dialog.loader_options._spreadsheet_metadata_by_filter[pxt_filter] = (
        replacement_source
    )
    dialog.loader_options._update_spreadsheet_metadata_controls()
    dialog.kwargs_edit.setText("single=True, custom='edited'")
    dialog.loader_options.loader_extension_lines["coordinate_attrs"].setText(
        "('edited',)"
    )
    dialog.path_edit.setText(str(tmp_path / "scan.zip"))

    assert dialog._checked_filter_name() == zip_filter
    assert dialog.loader_options.spreadsheet_metadata_source() is replacement_source
    assert dialog.kwargs_edit.text() == "single=True, custom='edited'"
    assert (
        dialog.loader_options.loader_extension_lines["coordinate_attrs"].text()
        == "('edited',)"
    )

    dialog.loader_options._clear_spreadsheet_metadata()
    dialog.path_edit.setText(str(tmp_path / "scan.pxt"))

    assert dialog._checked_filter_name() == pxt_filter
    assert dialog.loader_options.spreadsheet_metadata_source() is None


def test_file_load_edit_dialog_batch_targets_and_path_mapping(
    qtbot,
    tmp_path: pathlib.Path,
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    current_spec = _manager_replay_file_spec(old_dir / "a.h5")
    peer_spec = _manager_replay_file_spec(old_dir / "b.h5")
    multi_suffix_peer_spec = _manager_replay_file_spec(old_dir / "c.scan.h5")
    assert current_spec.file_load_source is not None
    peer_node = types.SimpleNamespace(uid="peer", display_text="Peer")
    multi_suffix_peer_node = types.SimpleNamespace(
        uid="peer-multi", display_text="Peer Multi"
    )
    peer = provenance_edit_files._FileLoadBatchPeer(
        node=typing.cast("typing.Any", peer_node),
        scope="display",
        spec=peer_spec,
        original_path=old_dir / "b.h5",
        loader_summary="xarray.load_dataarray",
    )
    multi_suffix_peer = provenance_edit_files._FileLoadBatchPeer(
        node=typing.cast("typing.Any", multi_suffix_peer_node),
        scope="display",
        spec=multi_suffix_peer_spec,
        original_path=old_dir / "c.scan.h5",
        loader_summary="xarray.load_dataarray",
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(
        current_spec.file_load_source,
        parent,
        batch_peers=(peer, multi_suffix_peer),
    )
    qtbot.addWidget(dialog)

    assert dialog.batch_apply_check.isEnabled()
    assert dialog.batch_peer_tree.isHidden()
    assert dialog.selected_batch_peers() == ()

    dialog.batch_apply_check.setChecked(True)
    item = dialog.batch_peer_tree.topLevelItem(0)
    multi_suffix_item = dialog.batch_peer_tree.topLevelItem(1)
    assert not dialog.batch_peer_tree.isHidden()
    assert item.checkState(0) == QtCore.Qt.CheckState.Checked
    assert multi_suffix_item.checkState(0) == QtCore.Qt.CheckState.Checked
    assert pathlib.Path(item.text(2)) == old_dir / "b.h5"
    assert pathlib.Path(multi_suffix_item.text(2)) == old_dir / "c.scan.h5"
    assert dialog.selected_batch_peers() == (peer, multi_suffix_peer)

    dialog.kwargs_edit.setText("engine='h5netcdf', chunks={'x': 1}")
    assert pathlib.Path(item.text(2)) == old_dir / "b.h5"
    assert pathlib.Path(multi_suffix_item.text(2)) == old_dir / "c.scan.h5"

    dialog.path_edit.setText(str(old_dir / "a.nc"))
    assert pathlib.Path(item.text(2)) == old_dir / "b.h5"
    assert pathlib.Path(multi_suffix_item.text(2)) == old_dir / "c.scan.h5"

    dialog.path_edit.setText(str(new_dir / "a.nc"))
    assert pathlib.Path(item.text(2)) == new_dir / "b.h5"
    assert pathlib.Path(multi_suffix_item.text(2)) == new_dir / "c.scan.h5"

    item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
    multi_suffix_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
    assert dialog.selected_batch_peers() == ()


def test_file_load_batch_limits_only_shared_graph_loaders(qtbot, example_loader):
    spec = _manager_replay_file_spec(pathlib.Path("scan.h5"))
    peer_path = pathlib.Path("peer.h5")
    peer_spec = _load_provenance_from_file_details(
        peer_path,
        (
            xr.load_dataarray,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataarray"),
        ),
    )
    peer = provenance_edit_files._FileLoadBatchPeer(
        node=_fake_edit_node(peer_spec, uid="peer"),
        scope="display",
        spec=peer_spec,
        original_path=peer_path,
        loader_summary="xarray.load_dataarray",
        revision_id="recorded",
    )
    path_only = dataclasses.replace(
        peer, node=_fake_edit_node(peer_spec, uid="other"), preserve_loader=True
    )
    plugin = example_loader()
    choices = {
        "HDF5": (xr.load_dataarray, {"engine": "h5netcdf"}),
        "Plugin": (plugin.load, {}),
        "Dataset": (xr.load_dataset, {}),
    }
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(
        spec.file_load_source,
        parent,
        batch_peers=(peer, path_only),
        file_loaders=lambda _path: choices,
    )
    qtbot.addWidget(dialog)
    group = dialog.loader_options._button_group
    ok = dialog.button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
    dialog.loader_options.check_filter("Plugin")
    assert ok.isEnabled()
    dialog.batch_apply_check.setChecked(True)
    assert [button.isEnabled() for button in group.buttons()] == [True, False, False]
    assert not ok.isEnabled()
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Rejected
    item = dialog.batch_peer_tree.topLevelItem(0)
    item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
    assert dialog.selected_batch_peers() == (path_only,)
    assert ok.isEnabled()
    assert all(button.isEnabled() for button in group.buttons())
    item.setCheckState(0, QtCore.Qt.CheckState.Checked)
    dialog.loader_options.check_filter("HDF5")
    assert ok.isEnabled()
    assert (
        dialog.peer_provenance_spec(peer).file_load_source.replay_call
        == peer_spec.file_load_source.replay_call
    )


def test_file_load_edit_dialog_batch_manual_path_override(
    qtbot,
    tmp_path: pathlib.Path,
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    manual_dir = tmp_path / "manual"
    old_dir.mkdir()
    new_dir.mkdir()
    manual_dir.mkdir()
    current_spec = _manager_replay_file_spec(old_dir / "a.h5")
    peer_spec = _manager_replay_file_spec(old_dir / "b.h5")
    assert current_spec.file_load_source is not None
    peer_node = types.SimpleNamespace(uid="peer", display_text="Peer")
    peer = provenance_edit_files._FileLoadBatchPeer(
        node=typing.cast("typing.Any", peer_node),
        scope="display",
        spec=peer_spec,
        original_path=old_dir / "b.h5",
        loader_summary="xarray.load_dataarray",
        script_input_path=(1,),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(
        current_spec.file_load_source,
        parent,
        batch_peers=(peer,),
        batch_apply_default=True,
    )
    qtbot.addWidget(dialog)

    item = dialog.batch_peer_tree.topLevelItem(0)
    assert not dialog.batch_peer_tree.isHidden()
    assert dialog.selected_batch_peers() == (peer,)

    manual_path = manual_dir / "explicit.h5"
    xr.DataArray(np.ones((2, 3)), dims=("x", "y")).to_netcdf(
        manual_path,
        engine="h5netcdf",
    )
    item.setText(2, str(manual_path))
    dialog.path_edit.setText(str(new_dir / "a.h5"))

    assert pathlib.Path(item.text(2)) == manual_path
    assert dialog.peer_provenance_spec(peer).file_load_source is not None
    assert pathlib.Path(dialog.peer_provenance_spec(peer).file_load_source.path) == (
        manual_path
    )


def test_file_load_edit_dialog_repair_checks_required_and_preserves_peer_loader(
    qtbot,
    tmp_path: pathlib.Path,
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    current_spec = _manager_replay_file_spec(old_dir / "a.h5")
    required_spec = _manager_replay_file_spec(
        old_dir / "b.h5",
        IselOperation(kwargs={"x": 0}),
    )
    optional_spec = _manager_replay_file_spec(old_dir / "c.h5")
    assert current_spec.file_load_source is not None
    assert required_spec.file_load_source is not None
    required_replay_call = required_spec.file_load_source.replay_call
    assert required_replay_call is not None
    required_spec = required_spec.model_copy(
        update={
            "file_load_source": required_spec.file_load_source.model_copy(
                update={
                    "kwargs_text": "engine='scipy'",
                    "replay_call": required_replay_call.model_copy(
                        update={"kwargs": {"engine": "scipy"}},
                    ),
                }
            )
        }
    )
    peer_node = types.SimpleNamespace(uid="peer", display_text="Peer")
    required_peer = provenance_edit_files._FileLoadBatchPeer(
        node=typing.cast("typing.Any", peer_node),
        scope="display",
        spec=required_spec,
        original_path=old_dir / "b.h5",
        loader_summary="xarray.load_dataarray (engine='scipy')",
        script_input_path=(1,),
        preserve_loader=True,
    )
    optional_peer = provenance_edit_files._FileLoadBatchPeer(
        node=typing.cast("typing.Any", peer_node),
        scope="display",
        spec=optional_spec,
        original_path=old_dir / "c.h5",
        loader_summary="xarray.load_dataarray",
        script_input_path=(2,),
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(
        current_spec.file_load_source,
        parent,
        batch_peers=(required_peer, optional_peer),
        batch_apply_default=True,
        checked_batch_peer_ids=frozenset({required_peer.target_id}),
    )
    qtbot.addWidget(dialog)

    required_item = dialog.batch_peer_tree.topLevelItem(0)
    optional_item = dialog.batch_peer_tree.topLevelItem(1)
    assert required_item.checkState(0) == QtCore.Qt.CheckState.Checked
    assert optional_item.checkState(0) == QtCore.Qt.CheckState.Unchecked
    assert dialog.selected_batch_peers() == (required_peer,)

    new_b = new_dir / "manual-b.h5"
    required_item.setText(2, str(new_b))
    relinked = dialog.peer_provenance_spec(required_peer)

    assert relinked.active_name == required_spec.active_name
    assert relinked.steps == required_spec.steps
    assert relinked.file_load_source is not None
    relinked_replay_call = relinked.file_load_source.replay_call
    assert relinked_replay_call is not None
    assert pathlib.Path(relinked.file_load_source.path) == new_b
    assert relinked_replay_call.kwargs == {"engine": "scipy"}
    assert relinked.seed_code is not None
    assert str(new_b) in relinked.seed_code
    assert str(old_dir / "b.h5") not in relinked.seed_code


def test_file_load_edit_dialog_rejects_stale_batch_peer(qtbot) -> None:
    current_spec = _manager_replay_file_spec(pathlib.Path("a.h5"))
    assert current_spec.file_load_source is not None
    stale_spec = current_spec.model_copy(
        update={
            "file_load_source": current_spec.file_load_source.model_copy(
                update={"replay_call": None},
            )
        }
    )
    stale_peer = provenance_edit_files._FileLoadBatchPeer(
        node=typing.cast(
            "typing.Any",
            types.SimpleNamespace(uid="stale", display_text="Stale"),
        ),
        scope="display",
        spec=stale_spec,
        original_path=pathlib.Path("b.h5"),
        loader_summary="xarray.load_dataarray",
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(
        current_spec.file_load_source,
        parent,
        batch_peers=(stale_peer,),
    )
    qtbot.addWidget(dialog)

    with pytest.raises(RuntimeError, match="no longer replayable"):
        dialog.peer_provenance_spec(stale_peer)
    with pytest.raises(RuntimeError, match="no longer replayable"):
        provenance_edit_files._relinked_file_load_spec(
            stale_spec,
            pathlib.Path("current-b.h5"),
        )


def test_file_load_edit_dialog_batch_disabled_without_peers(qtbot) -> None:
    spec = _manager_replay_file_spec(pathlib.Path("a.h5"))
    assert spec.file_load_source is not None
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(
        spec.file_load_source,
        parent,
    )
    qtbot.addWidget(dialog)

    assert not dialog.batch_apply_check.isEnabled()
    assert not dialog.batch_note.isHidden()
    assert dialog.batch_peer_tree.topLevelItemCount() == 0


@pytest.mark.parametrize(
    "operation",
    [
        RotateOperation(
            angle=5.0,
            axes=("x", "y"),
            center=(0.0, 1.0),
        ),
        QSelOperation(kwargs={"x": 1.0}),
        IselOperation(kwargs={"x": 0}),
        SelOperation(kwargs={"x": 1.0}),
        SortByOperation(variables=("x",)),
        QSelAggregationOperation(dims=("x",), func="mean"),
        InterpolationOperation(dim="x", values=[0.0, 1.0]),
        UniformInterpolationOperation(sizes={"x": 3}),
        LeadingEdgeOperation(dim="x", fraction=0.5),
        CoarsenOperation(
            dim={"x": 2},
            boundary="trim",
            side="left",
            coord_func="mean",
            reducer="mean",
        ),
        ThinOperation(mode="global", factor=2),
        SymmetrizeOperation(dim="x", center=0.0),
        SymmetrizeNfoldOperation(
            fold=4,
            axes=("x", "y"),
            center={"x": 0.0, "y": 1.0},
        ),
        NormalizeOperation(dims=("x",), mode="area"),
        DivideByCoordOperation(coord_name="x"),
        GaussianFilterOperation(sigma={"x": 1.0}),
        BoxcarFilterOperation(size={"x": 3}),
        ImageDerivativeOperation(
            method="diffn",
            kwargs={"coord": "x", "order": 2},
        ),
        DenoiseOperation(along="x"),
        RemoveMeshOperation(
            first_order_peaks=((1, 1), (1, 2), (1, 0)),
            order=1,
            n_pad=0,
            roi_hw=1,
        ),
        SwapDimsOperation(mapping={"x": "kx"}),
        RenameDimsCoordsOperation(mapping={"x": "kx"}),
        AffineCoordOperation(coord_name="x", scale=1.0, offset=0.0),
        AssignCoordsOperation(coord_name="x", values=[0.0, 1.0]),
        AssignScalarCoordOperation(coord_name="temperature", value=20.0),
        DropScalarCoordsOperation(names=("temperature", "label")),
        AssignCoord1DOperation(
            coord_name="kx",
            dim="x",
            values=[0.0, 1.0],
        ),
        AssignAttrsOperation(attrs={"note": "edited"}),
    ],
)
def test_manager_provenance_structured_operations_have_edit_dialogs(
    operation: ToolProvenanceOperation,
) -> None:
    assert provenance_editors._dialog_class_for_operation(operation) is not None


def test_manager_provenance_operation_editor_contract_is_valid() -> None:
    provenance_editors._validate_operation_editor_contract()


def test_manager_provenance_editor_contract_cache_tracks_derived_state() -> None:
    class _MutableScriptDialog(imagetool_dialogs.DataTransformDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)

        def restore_transform_operation(
            self,
            operation: ToolProvenanceOperation,
        ) -> None:
            del operation

    try:
        initial_errors = provenance_editors._operation_editor_contract_errors()
        _MutableScriptDialog.grouped_operation_only = True
        grouped_errors = provenance_editors._operation_editor_contract_errors()
    finally:
        _MutableScriptDialog.operation_types = ()

    assert not any("_MutableScriptDialog declares" in error for error in initial_errors)
    assert any(
        "_MutableScriptDialog declares ScriptCodeOperation as a grouped editor" in error
        for error in grouped_errors
    )


def test_manager_provenance_editor_contract_cache_does_not_retain_dialogs() -> None:
    def validate_transient_dialog() -> weakref.ReferenceType[type[object]]:
        class _TransientScriptDialog(imagetool_dialogs.DataTransformDialog):
            __module__ = imagetool_dialogs.__name__
            operation_types = (ScriptCodeOperation,)

            def restore_transform_operation(
                self,
                operation: ToolProvenanceOperation,
            ) -> None:
                del operation

        dialog_ref = weakref.ref(_TransientScriptDialog)
        provenance_editors._operation_editor_contract_errors()
        _TransientScriptDialog.operation_types = ()
        return dialog_ref

    dialog_ref = validate_transient_dialog()
    gc.collect()

    assert dialog_ref() is None


def test_manager_provenance_editor_contract_rejects_group_without_matcher() -> None:
    class _MissingGroupMatcherDialog(imagetool_dialogs.DataTransformDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)
        grouped_operation_only = True

        def restore_transform_operations(
            self,
            operations: Sequence[ToolProvenanceOperation],
        ) -> None:
            del operations

    try:
        errors = provenance_editors._operation_editor_contract_errors()
    finally:
        _MissingGroupMatcherDialog.operation_types = ()

    assert (
        "_MissingGroupMatcherDialog declares ScriptCodeOperation as a grouped editor "
        "but does not override operation_group_for_edit"
    ) in errors


def test_group_editor_kind_is_unique_across_operation_types() -> None:
    class _OtherConversionDialog(imagetool_dialogs.KspaceConversionDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)

    try:
        errors = provenance_editors._operation_editor_contract_errors()
        assert any(
            "_OtherConversionDialog" in error and "KspaceConversionDialog" in error
            for error in errors
        )
    finally:
        _OtherConversionDialog.operation_group_kind = None
        _OtherConversionDialog.operation_types = ()


def test_manager_provenance_editor_contract_rejects_mixed_editors() -> None:
    class _StandaloneScriptDialog(imagetool_dialogs.DataTransformDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)

        def restore_transform_operation(
            self,
            operation: ToolProvenanceOperation,
        ) -> None:
            del operation

    class _GroupedScriptDialog(imagetool_dialogs.DataTransformDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)
        grouped_operation_only = True

        @classmethod
        def operation_group_for_edit(
            cls,
            operations: Sequence[ToolProvenanceOperation],
            operation_index: int,
        ) -> tuple[int, int] | None:
            del cls, operations, operation_index
            return (0, 1)

        def restore_transform_operations(
            self,
            operations: Sequence[ToolProvenanceOperation],
        ) -> None:
            del operations

    try:
        errors = provenance_editors._operation_editor_contract_errors()
    finally:
        _StandaloneScriptDialog.operation_types = ()
        _GroupedScriptDialog.operation_types = ()

    assert (
        "ScriptCodeOperation has both standalone and grouped editors: "
        "_StandaloneScriptDialog; _GroupedScriptDialog"
    ) in errors


def test_manager_provenance_editor_contract_rejects_ambiguous_editors() -> None:
    class _StandaloneScriptDialogA(imagetool_dialogs.DataTransformDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)

        def restore_transform_operation(
            self,
            operation: ToolProvenanceOperation,
        ) -> None:
            del operation

    class _StandaloneScriptDialogB(imagetool_dialogs.DataTransformDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)

        def restore_transform_operation(
            self,
            operation: ToolProvenanceOperation,
        ) -> None:
            del operation

    try:
        errors = provenance_editors._operation_editor_contract_errors()
        with pytest.raises(RuntimeError, match="Multiple standalone"):
            provenance_editors._standalone_editor_dialog_class_for_operation_type(
                ScriptCodeOperation
            )
    finally:
        _StandaloneScriptDialogA.operation_types = ()
        _StandaloneScriptDialogB.operation_types = ()

    assert (
        "ScriptCodeOperation has multiple standalone editors: "
        "_StandaloneScriptDialogA, _StandaloneScriptDialogB"
    ) in errors


def test_manager_provenance_editor_contract_rejects_multiple_grouped_editors() -> None:
    class _GroupedScriptDialogA(imagetool_dialogs.DataTransformDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)
        grouped_operation_only = True

        @classmethod
        def operation_group_for_edit(
            cls,
            operations: Sequence[ToolProvenanceOperation],
            operation_index: int,
        ) -> tuple[int, int] | None:
            del cls, operations, operation_index
            return (0, 1)

        def restore_transform_operations(
            self,
            operations: Sequence[ToolProvenanceOperation],
        ) -> None:
            del operations

    class _GroupedScriptDialogB(imagetool_dialogs.DataTransformDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)
        grouped_operation_only = True

        @classmethod
        def operation_group_for_edit(
            cls,
            operations: Sequence[ToolProvenanceOperation],
            operation_index: int,
        ) -> tuple[int, int] | None:
            del cls, operations, operation_index
            return (0, 1)

        def restore_transform_operations(
            self,
            operations: Sequence[ToolProvenanceOperation],
        ) -> None:
            del operations

    try:
        errors = provenance_editors._operation_editor_contract_errors()
    finally:
        _GroupedScriptDialogA.operation_types = ()
        _GroupedScriptDialogB.operation_types = ()

    assert (
        "ScriptCodeOperation has multiple grouped editors: "
        "_GroupedScriptDialogA, _GroupedScriptDialogB"
    ) in errors


def test_manager_provenance_editor_contract_rejects_missing_editor() -> None:
    class _ScriptDialogWithoutRestore(imagetool_dialogs.DataTransformDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)

    class _ScriptFilterWithoutRestore(imagetool_dialogs.DataFilterDialog):
        __module__ = imagetool_dialogs.__name__
        operation_types = (ScriptCodeOperation,)

    try:
        errors = provenance_editors._operation_editor_contract_errors()
        with pytest.raises(RuntimeError, match="Invalid ImageTool"):
            provenance_editors._validate_operation_editor_contract()
    finally:
        _ScriptDialogWithoutRestore.operation_types = ()
        _ScriptFilterWithoutRestore.operation_types = ()

    assert "ScriptCodeOperation has no provenance editor" in errors


@pytest.mark.parametrize(
    "operation",
    [
        SelOperation(kwargs={"x": slice(0.0, 1.0)}),
        IselOperation(kwargs={"x": slice(0, 1)}),
        QSelOperation(kwargs={"x": 1.0}),
    ],
)
def test_manager_provenance_selection_operations_use_selection_dialog(
    operation: ToolProvenanceOperation,
) -> None:
    assert provenance_editors._dialog_class_for_operation(operation) is SelectionDialog


def test_manager_provenance_loader_kwargs_parser_and_file_dialog_branches(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    parse = provenance_edit_files._parse_loader_kwargs

    assert parse("") == {}
    assert parse("(none)") == {}
    assert parse("{'engine': 'h5netcdf'}") == {"engine": "h5netcdf"}
    assert parse("engine='h5netcdf', chunks={'x': 1}") == {
        "engine": "h5netcdf",
        "chunks": {"x": 1},
    }
    with pytest.raises(TypeError, match="dictionary"):
        parse("{'not-a-dict'}")
    with pytest.raises(TypeError, match="string keys"):
        parse("{1: 'bad'}")
    with pytest.raises(TypeError, match="keyword arguments"):
        parse("'bad'")
    with pytest.raises(TypeError, match="unpacking"):
        parse("**kwargs")

    load_source = FileLoadSource(
        path=str(tmp_path / "old.h5"),
        loader_label="Load Function",
        loader_text="xarray.load_dataarray",
        kwargs_text="(none)",
        replay_call=None,
    )
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_edit_files._FileLoadEditDialog(load_source, parent)
    qtbot.addWidget(dialog)
    assert dialog.loader_options.checked_filter()[2] == {"engine": "h5netcdf"}

    new_path = tmp_path / "new.h5"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: (str(new_path), ""),
    )
    dialog._browse()
    assert dialog.file_path() == new_path

    warnings: list[object] = []
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *_args, **_kwargs: warnings.append(object()),
    )
    dialog.kwargs_edit.setText("'bad'")
    dialog.accept()
    assert len(warnings) == 1


def test_manager_provenance_dialog_class_lookup_skips_base_restore_hooks() -> None:
    class _NoRestoreTransformDialog(imagetool_dialogs.DataTransformDialog):
        operation_types = (ScriptCodeOperation,)

    class _NoRestoreFilterDialog(imagetool_dialogs.DataFilterDialog):
        operation_types = (ScriptCodeOperation,)

    assert (
        provenance_editors._dialog_class_for_operation(
            ScriptCodeOperation(label="script", code="derived = data")
        )
        is None
    )

    del _NoRestoreTransformDialog, _NoRestoreFilterDialog


def _trust_required_script_spec() -> ToolProvenanceSpec:
    return script(
        ScriptCodeOperation(
            label="User code",
            code="import os\nderived = data_0 + int(os.path.exists(os.devnull))",
        ),
        start_label="Run user code",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="Input"),),
    )


def test_manager_selection_provenance_edit_restores_from_high_dimensional_source(
    qtbot: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_data = xr.DataArray(
        np.zeros((2, 3, 4, 5, 6)),
        dims=("scan", "eV", "kx", "ky", "temperature"),
    )
    spec = full_data(IselOperation(kwargs={"scan": 1}))
    node = _fake_edit_node(spec)
    node.replay_source_data = parent_data
    node.has_replay_source = True

    manager = QtWidgets.QWidget()
    qtbot.addWidget(manager)
    manager._metadata_node_uid = "node"
    manager._tool_graph = types.SimpleNamespace(nodes={"node": node})
    manager._selected_imagetool_targets = lambda: ()
    manager._node_for_target = lambda target: manager._tool_graph.nodes[target]
    manager._parent_node = lambda _node: pytest.fail("parent data should be detached")
    manager._extensions = types.SimpleNamespace(
        replay_loader=lambda *_args, **_kwargs: pytest.fail(
            "built-in provenance must not use extension loader execution"
        ),
        execution=types.SimpleNamespace(
            routine_source=lambda *_args, **_kwargs: pytest.fail(
                "built-in provenance must not use extension execution"
            ),
            capture_replay_sources=lambda: contextlib.nullcontext(
                types.SimpleNamespace(
                    require_current_for_publication=lambda: None,
                    publish=lambda: None,
                )
            ),
        ),
    )
    manager._lineage_controller = types.SimpleNamespace(
        _script_input_unavailable_reason=lambda *_args, **_kwargs: None,
        _rebuild_script_provenance=lambda *_args, **_kwargs: pytest.fail(
            "selection edit should not rebuild script provenance"
        ),
        _authorize_provenance_execution=lambda *_args, **_kwargs: None,
        _apply_provenance=lambda provenance, data, **_kwargs: provenance.apply(data),
    )
    manager._update_info = lambda **_kwargs: None
    controller = provenance_edit_controller._ProvenanceEditController(
        typing.cast("typing.Any", manager)
    )

    monkeypatch.setattr(
        erlab.interactive.imagetool,
        "ImageTool",
        lambda *_args, **_kwargs: pytest.fail(
            "selection provenance edits should not create a temporary ImageTool"
        ),
    )

    captured: dict[str, typing.Any] = {}

    def exec_dialog(dialog: SelectionDialog) -> int:
        scan_row = next(row for row in dialog.rows if row.dim == "scan")
        captured["parent"] = dialog.parent()
        captured["dims"] = dialog.public_data.dims
        captured["scan_checked"] = scan_row.use_check.isChecked()
        captured["scan_method"] = scan_row.method
        captured["scan_index"] = int(scan_row.index_start_spin.value())
        return int(QtWidgets.QDialog.DialogCode.Accepted)

    monkeypatch.setattr(SelectionDialog, "exec", exec_dialog)

    row = spec.display_rows(parent_data=parent_data)[1]
    assert row.edit_ref is not None
    dialog_match = provenance_editors._dialog_match_for_operation_ref(
        spec,
        row.edit_ref,
    )
    assert dialog_match is not None

    replacements = controller._edited_native_operations(
        node,
        row,
        spec,
        row.edit_ref,
        dialog_match,
    )

    assert captured == {
        "parent": manager,
        "dims": parent_data.dims,
        "scan_checked": True,
        "scan_method": "isel",
        "scan_index": 1,
    }
    assert replacements == [IselOperation(kwargs={"scan": 1})]


def test_manager_source_bound_derivation_rows_are_metadata_only(
    manager_context, monkeypatch
) -> None:
    from erlab.interactive.imagetool import itool

    def unexpected_read(*_args, **_kwargs):
        pytest.fail("History rows must not read or recompute the source")

    data = xr.DataArray(np.zeros((3, 4)), dims=("x", "y"))
    source_spec = full_data(
        SymmetrizeNfoldOperation(fold=4, axes=("x", "y")),
        KspaceConvertOperation(),
    )
    with manager_context() as manager:
        root = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        child = manager.add_imagetool_child(
            itool(data, manager=False, execute=False),
            root,
            source_spec=source_spec,
            show=False,
        )
        monkeypatch.setattr(
            manager._node_for_target(root), "current_source_data", unexpected_read
        )
        for operation in (SymmetrizeNfoldOperation, KspaceConvertOperation):
            monkeypatch.setattr(operation, "apply", unexpected_read)
        node = manager._node_for_target(child)
        node._mark_provenance_changed()
        rows = [row for row in node.derivation_display_rows if row.edit_ref]
        assert [row.edit_ref for row in rows] == [
            _ProvenanceStepRef("operation", operation_index=i) for i in (0, 1)
        ]
        assert [row.entry for row in rows] == [
            operation.derivation_entry() for operation in source_spec.operations
        ]


def test_manager_derivation_cache_key_supports_deep_lineages() -> None:
    nodes: dict[str, _LineageKeyNode] = {}

    def parent_node(node: _LineageKeyNode) -> _LineageKeyNode:
        if node.parent_uid is None:
            raise RuntimeError("root node has no parent")
        return nodes[node.parent_uid]

    manager = types.SimpleNamespace(
        _parent_node=parent_node,
        _tool_graph=types.SimpleNamespace(structure_generation=0),
    )
    parent_uid: str | None = None
    for generation in range(1_200):
        uid = str(generation)
        nodes[uid] = _LineageKeyNode(manager, uid, parent_uid, generation)
        parent_uid = uid

    if parent_uid is None:
        raise RuntimeError("deep lineage was not constructed")
    cache_key = nodes[parent_uid]._derivation_display_rows_lineage_generation

    assert len(cache_key) == 2_401
    assert cache_key[:4] == (0, 0, 1, 0)
    assert cache_key[-5:] == (1_198, 0, 1_199, 0, 0)


def test_manager_derivation_cache_key_rejects_lineage_cycles() -> None:
    nodes: dict[str, _LineageKeyNode] = {}

    def parent_node(node: _LineageKeyNode) -> _LineageKeyNode:
        if node.parent_uid is None:
            raise RuntimeError("root node has no parent")
        return nodes[node.parent_uid]

    manager = types.SimpleNamespace(
        _parent_node=parent_node,
        _tool_graph=types.SimpleNamespace(structure_generation=0),
    )
    nodes["first"] = _LineageKeyNode(manager, "first", "second", 0)
    nodes["second"] = _LineageKeyNode(manager, "second", "first", 0)

    with pytest.raises(RuntimeError, match="cycle"):
        _ = nodes["first"]._derivation_display_rows_lineage_generation


def test_manager_script_replay_uses_workspace_document_trust() -> None:
    trust_checks: list[typing.Any] = []
    capability = object()
    workspace_controller = types.SimpleNamespace(
        issue_code_execution_capability=lambda entries, **_kwargs: (
            trust_checks.append(entries) or capability
        ),
    )
    manager = types.SimpleNamespace(_workspace_controller=workspace_controller)
    controller = manager_lineage._LineageController(typing.cast("typing.Any", manager))
    entries = (object(),)

    assert (
        controller._authorize_provenance_execution(entries, reason="reload")
        is capability
    )
    assert len(trust_checks) == 1
    assert trust_checks[0] is entries


def test_manager_script_replay_stops_when_workspace_code_is_untrusted() -> None:
    manager = types.SimpleNamespace(
        _workspace_controller=types.SimpleNamespace(
            issue_code_execution_capability=lambda _entries, **_kwargs: None,
        )
    )
    controller = manager_lineage._LineageController(typing.cast("typing.Any", manager))
    entries = (object(),)

    with pytest.raises(manager_widgets._TrustedProvenanceReplayCancelled):
        controller._authorize_provenance_execution(entries, reason="reload this result")
    assert (
        controller._authorize_provenance_execution(
            entries,
            reason="reload this result",
            raise_on_block=False,
        )
        is None
    )


def test_manager_provenance_authorization_forwards_exact_entries() -> None:
    trust_checks: list[typing.Any] = []
    trust_options: list[dict[str, typing.Any]] = []
    capability = object()

    def issue_code_execution_capability(entries, **kwargs) -> object:
        trust_checks.append(entries)
        trust_options.append(kwargs)
        return capability

    manager = types.SimpleNamespace(
        _workspace_controller=types.SimpleNamespace(
            issue_code_execution_capability=issue_code_execution_capability,
        )
    )
    controller = manager_lineage._LineageController(typing.cast("typing.Any", manager))
    entries = (object(),)

    assert (
        controller._authorize_provenance_execution(
            entries,
            reason="reload this result",
        )
        is capability
    )
    assert len(trust_checks) == 1
    assert trust_checks[0] is entries
    assert trust_options == [{"focus_on_block": True, "allow_partial": True}]


def test_manager_provenance_lightweight_helper_edges() -> None:
    parent = types.SimpleNamespace(
        uid="parent",
        parent_uid=None,
        _childtool_indices=(),
        is_imagetool=True,
        type_badge_text="",
        name="",
    )
    child = types.SimpleNamespace(
        uid="child",
        parent_uid="parent",
        is_imagetool=True,
        type_badge_text="",
        name="",
    )
    manager = types.SimpleNamespace(
        _tool_graph=types.SimpleNamespace(
            nodes={"parent": parent},
            root_wrappers={},
            node_path=lambda _node: None,
        ),
        _provenance_revisions=_ProvenanceRevisionStore(),
    )
    panel = manager_details_panel._DetailsPanelController(
        typing.cast("typing.Any", manager)
    )
    assert panel._script_input_current_node_label(child) == "ImageTool child"

    script_input_row = _ProvenanceDisplayRow(
        DerivationEntry("Use data_0 from Input", None),
        replay_ref=_ProvenanceStepRef(
            "script_input",
            script_input_index=0,
        ),
        script_input_path=(0,),
    )
    assert (
        panel._script_input_for_row(
            full_data(),
            script_input_row,
        )
        is None
    )
    assert (
        panel._script_input_for_row(
            script(
                start_label="Run script",
                active_name="derived",
                script_inputs=(ScriptInput(name="data_0", label="Input"),),
            ),
            script_input_row,
        )
        is None
    )


def test_manager_trust_required_script_can_reload_and_rebuilds_trusted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    original_spec = _trust_required_script_spec()
    source_path = tmp_path / "source.h5"
    source_path.touch()
    spec = original_spec.model_copy(
        update={
            "script_inputs": (
                original_spec.script_inputs[0].model_copy(
                    update={
                        "provenance_spec": _manager_replay_file_spec(
                            source_path
                        ).model_dump(mode="json")
                    }
                ),
            )
        }
    )
    ensured: list[str] = []
    trusted_flags: list[bool] = []
    manager = types.SimpleNamespace(
        _extensions=types.SimpleNamespace(
            unavailable_reason_for_node=lambda _uid: None,
            capability_status=lambda *_args, **_kwargs: None,
            replay_loader=lambda *_args, **_kwargs: pytest.fail(
                "built-in provenance must not use extension loader execution"
            ),
            execution=types.SimpleNamespace(
                routine_source=lambda *_args, **_kwargs: pytest.fail(
                    "built-in provenance must not use extension execution"
                )
            ),
        ),
        _tool_graph=types.SimpleNamespace(nodes={}),
    )
    manager._provenance_revisions = _ProvenanceRevisionStore()
    controller = manager_lineage._LineageController(typing.cast("typing.Any", manager))
    entries = provenance_code_trust_entries(spec, location_prefix="runtime")
    assert entries
    _trust, capability = issue_complete_execution_capability(
        new_document_trust(), entries
    )
    assert capability is not None
    controller._authorize_provenance_execution = (  # type: ignore[method-assign]
        lambda _entries, *, reason, **_kwargs: ensured.append(reason) or capability
    )
    monkeypatch.setattr(
        controller,
        "_node_reload_unavailable_reason",
        lambda *_args, **_kwargs: None,
    )
    node = types.SimpleNamespace(
        is_imagetool=True,
        imagetool=object(),
        tool_window=None,
        slicer_area=types.SimpleNamespace(_direct_reloadable=lambda: False),
        provenance_spec=spec,
        uid="node",
    )
    manager._tool_graph.nodes[node.uid] = node

    def rebuild_script_provenance(
        spec_arg: ToolProvenanceSpec,
        **kwargs: typing.Any,
    ) -> tuple[xr.DataArray, ToolProvenanceSpec]:
        trusted_flags.append(kwargs["authorize"](entries) is capability)
        return xr.DataArray([2.0], dims=("x",)), spec_arg

    monkeypatch.setattr(
        manager_lineage,
        "rebuild_script_provenance",
        rebuild_script_provenance,
    )

    assert controller._node_can_reload_script_inputs(typing.cast("typing.Any", node))
    result = controller._rebuild_script_provenance(spec)

    assert ensured == ["reload this result"]
    assert trusted_flags == [True]
    xr.testing.assert_identical(result.data, xr.DataArray([2.0], dims=("x",)))


def test_manager_provenance_edit_file_load_helper_edges(
    tmp_path: pathlib.Path,
) -> None:
    source_path = tmp_path / "scan.nc"
    replacement_path = tmp_path / "replacement.nc"
    script_spec = script(
        start_label="Load script",
        seed_code=f"loaded = xr.load_dataarray({str(source_path)!r})",
        active_name="loaded",
        file_load_source=FileLoadSource(
            path=str(source_path),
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
    replacement = _manager_provenance_file_spec(replacement_path)

    assert provenance_edit_files._file_load_edit_active_name(script_spec) == "loaded"
    replaced = provenance_edit_files._replace_file_load_fields(
        script_spec,
        replacement,
    )
    assert replaced.kind == "script"
    assert replaced.start_label == replacement.start_label
    assert replaced.seed_code == replacement.seed_code
    assert replaced.file_load_source == replacement.file_load_source
    nested_missing = FileNotFoundError(2, "No such file", str(source_path))
    wrapper = RuntimeError("wrapped")
    wrapper.__cause__ = nested_missing
    assert (
        provenance_edit_files._file_not_found_path_from_exception(wrapper)
        == source_path
    )


def test_manager_script_code_edit_dialog_uses_python_code_editor(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    dialog = provenance_editors._ScriptCodeEditDialog(
        ScriptCodeOperation(
            label="Evaluate console expression",
            code="derived = data_0 + 1",
        ),
        parent,
    )
    qtbot.addWidget(dialog)

    code_edit = dialog.findChild(
        erlab.interactive.utils.PythonCodeEditor,
        "managerProvenanceScriptCodeEditor",
    )
    assert code_edit is not None
    assert isinstance(code_edit.highlighter, erlab.interactive.utils.PythonHighlighter)
    assert code_edit.lineWrapMode() == QtWidgets.QTextEdit.LineWrapMode.NoWrap

    warnings: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *_args: warnings.append("warning"),
    )
    code_edit.setPlainText("derived =")
    dialog.accept()

    assert warnings == ["warning"]
    assert dialog.result() != int(QtWidgets.QDialog.DialogCode.Accepted)


def test_manager_edit_script_code_row_replaces_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = script(
        ScriptCodeOperation(
            label="Evaluate console expression",
            code="derived = data_0 + 1",
        ),
        start_label="Run ImageTool manager console code",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="Input"),),
    )
    controller = _fake_edit_controller(_fake_edit_node(spec))
    candidates: list[ToolProvenanceSpec] = []

    class FakeDialog:
        def __init__(
            self,
            operation: ScriptCodeOperation,
            _parent: QtWidgets.QWidget,
        ) -> None:
            assert operation.code == "derived = data_0 + 1"

        def exec(self) -> int:
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        def code(self) -> str:
            return "derived = data_0 + 2"

    monkeypatch.setattr(provenance_edit_controller, "_ScriptCodeEditDialog", FakeDialog)
    monkeypatch.setattr(
        controller,
        "_validate_and_replace",
        lambda _node, _scope, candidate, **_kwargs: candidates.append(candidate),
    )

    controller.edit_row(spec.display_rows()[2])

    assert len(candidates) == 1
    assert isinstance(candidates[0].operations[0], ScriptCodeOperation)
    assert candidates[0].operations[0].code == "derived = data_0 + 2"


def test_manager_edit_nested_script_code_row_replaces_nested_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nested = script(
        ScriptCodeOperation(label="Offset input", code="derived = data + 1"),
        start_label="Build nested",
        seed_code="data = xr.DataArray([1.0], dims=('x',))",
        active_name="derived",
    )
    spec = script(
        ScriptCodeOperation(label="Use nested", code="derived = data_0"),
        start_label="Run parent",
        active_name="derived",
        script_inputs=(
            ScriptInput(
                name="data_0",
                label="Nested",
                provenance_spec=nested,
            ),
        ),
    )
    controller = _fake_edit_controller(_fake_edit_node(spec))
    candidates: list[ToolProvenanceSpec] = []

    class FakeDialog:
        def __init__(self, *_args: typing.Any) -> None:
            pass

        def exec(self) -> int:
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        def code(self) -> str:
            return "derived = data + 3"

    monkeypatch.setattr(provenance_edit_controller, "_ScriptCodeEditDialog", FakeDialog)
    monkeypatch.setattr(
        controller,
        "_validate_and_replace",
        lambda _node, _scope, candidate, **_kwargs: candidates.append(candidate),
    )

    controller.edit_row(spec.display_rows()[1].children[1])

    nested_candidate = candidates[0].script_inputs[0].parsed_provenance_spec()
    assert nested_candidate is not None
    assert nested_candidate.operations[0].code == "derived = data + 3"


def test_manager_edit_script_code_trust_cancel_does_not_show_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = script(
        ScriptCodeOperation(label="User code", code="derived = data_0 + 1"),
        start_label="Run user code",
        active_name="derived",
        script_inputs=(ScriptInput(name="data_0", label="Input"),),
    )
    controller = _fake_edit_controller(_fake_edit_node(spec))
    failures: list[object] = []

    class FakeDialog:
        def __init__(self, *_args: typing.Any) -> None:
            pass

        def exec(self) -> int:
            return int(QtWidgets.QDialog.DialogCode.Accepted)

        def code(self) -> str:
            return "import os\nderived = data_0 + int(os.path.exists(os.devnull))"

    def cancel_validate(*_args: typing.Any, **_kwargs: typing.Any) -> None:
        raise manager_widgets._TrustedProvenanceReplayCancelled

    monkeypatch.setattr(provenance_edit_controller, "_ScriptCodeEditDialog", FakeDialog)
    monkeypatch.setattr(controller, "_validate_and_replace", cancel_validate)
    monkeypatch.setattr(controller, "_show_failed", lambda *args: failures.append(args))

    controller.edit_row(spec.display_rows()[2])

    assert failures == []


def _staged_replay_controller():
    store = _ProvenanceRevisionStore()
    raw_revision = store.add(
        xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    )
    inner = script(
        start_label="Recorded input",
        primary_input="raw",
        active_name="raw",
        script_inputs=(
            ScriptInput(name="raw", revision_id=raw_revision, follow_source=False),
        ),
    )
    spec = script(
        ScriptCodeOperation(label="Update", code="result = data + 1"),
        start_label="Update",
        active_name="result",
        script_inputs=(ScriptInput(name="data", provenance_spec=inner),),
    )
    manager = types.SimpleNamespace(
        _provenance_revisions=store,
        _tool_graph=types.SimpleNamespace(nodes={}),
        _extensions=types.SimpleNamespace(
            execution=types.SimpleNamespace(routine_source=None), replay_loader=None
        ),
        _workspace_controller=types.SimpleNamespace(
            issue_code_execution_capability=lambda *_args, **_kwargs: None
        ),
    )
    return manager_lineage._LineageController(manager), store, spec


def test_rebuild_discarded_captures_on_authorization_cancel() -> None:
    controller, store, spec = _staged_replay_controller()
    initial = store.revision_ids
    for _ in range(3):
        with pytest.raises(manager_widgets._TrustedProvenanceReplayCancelled):
            controller._rebuild_script_provenance(spec)
        assert store.revision_ids == initial


def test_rebuild_discarded_captures_on_execution_failure() -> None:
    from tests.interactive.imagetool.manager.provenance._common import (
        _authorize_execution,
    )

    controller, store, spec = _staged_replay_controller()
    controller._authorize_provenance_execution = lambda entries, **_kwargs: (
        _authorize_execution(entries)
    )
    spec = spec.model_copy(
        update={
            "steps": (
                spec.steps[0].model_copy(
                    update={
                        "operation": ScriptCodeOperation(
                            label="Fail", code="result = data.isel(missing=0)"
                        )
                    }
                ),
            )
        }
    )
    initial = store.revision_ids
    for _ in range(3):
        with pytest.raises(ValueError, match="missing"):
            controller._rebuild_script_provenance(spec)
        assert store.revision_ids == initial


def test_rebuild_denoise_from_split_checkpoint(monkeypatch):
    from erlab.analysis.image.ml import _denoise
    from tests.interactive.imagetool.manager.helpers import _exec_generated_code
    from tests.interactive.imagetool.manager.provenance._common import (
        _authorize_execution,
    )

    controller, store, _ = _staged_replay_controller()
    controller._authorize_provenance_execution = lambda entries, **_: (
        _authorize_execution(entries)
    )
    data = xr.DataArray(
        np.arange(120.0).reshape(5, 3, 8),
        coords={"alpha": np.arange(5), "hv": [20, 25, 30], "eV": np.arange(8)},
        name="scan",
    )
    data[0, 0, 0] = np.nan
    saved = data.chunk(alpha=3, hv=1, eV=2)
    revision = store.add(saved)
    spec = script(
        ScriptCodeOperation(label="Fill gaps", code="derived = scan.fillna(0)"),
        DenoiseOperation(resize=(6, 6), along="alpha", tta=True, restore_size=False),
        start_label="Scan",
        active_name="derived",
        script_inputs=(
            ScriptInput(name="scan", revision_id=revision, follow_source=False),
        ),
    )
    monkeypatch.setattr(_denoise, "_load_session", lambda *a, **kw: (None, None))
    monkeypatch.setattr(_denoise, "_predict", lambda session, image, *a, **kw: image)

    result = controller._rebuild_script_provenance(
        spec, prefer_recorded_revisions=True
    ).data
    code = spec.display_code(input_store=store)
    assert code
    copied = _exec_generated_code(code, {"scan": saved})["derived"]
    expected = erlab.analysis.image.ml.denoise(
        data.fillna(0),
        along="alpha",
        resize=(6, 6),
        tta=True,
        restore_size=False,
        num_threads=1,
    )
    for actual in (result, copied):
        assert actual.chunksizes["hv"] == (1, 1, 1)
        xr.testing.assert_identical(actual.compute(), expected)
    assert store.resolve_data(revision).chunks == saved.chunks


def test_rebuild_captures_commit_only_when_result_is_adopted() -> None:
    from tests.interactive.imagetool.manager.provenance._common import (
        _authorize_execution,
    )

    controller, store, spec = _staged_replay_controller()
    controller._authorize_provenance_execution = lambda entries, **_kwargs: (
        _authorize_execution(entries)
    )
    initial = store.revision_ids
    result = controller._rebuild_script_provenance(spec)
    assert store.revision_ids == initial
    assert result.revisions is not None
    captured = result.provenance_spec.script_inputs[0].revision_id
    assert captured is not None
    assert captured not in store
    xr.testing.assert_identical(
        result.data, xr.DataArray(np.arange(6.0).reshape(2, 3) + 1, dims=("x", "y"))
    )
    result.commit_revisions(store)
    assert captured in store
    xr.testing.assert_identical(store.resolve_data(captured), result.data - 1)
