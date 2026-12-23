(interactive-tool-authoring)=

# Authoring interactive tools

Use this guide to add an interactive analysis tool to {mod}`erlab.interactive`. It
assumes that you can write Qt widgets and work with {class}`xarray.DataArray` objects.
See {doc}`development` for repository setup and contribution checks.

Use {class}`ToolWindow <erlab.interactive.utils.ToolWindow>` when a window analyzes a
{class}`~xarray.DataArray` and must support save and restore, undo and redo, or
ImageTool Manager integration. A plain Qt window is sufficient for an internal utility
that does not need these features.

See the {ref}`Interactive-tool authoring API <interactive-tool-authoring-api>` for the
protected extension-point signatures.

## Required tool interface

A {class}`ToolWindow <erlab.interactive.utils.ToolWindow>` subclass must provide these
members:

| Member | Requirement |
| --- | --- |
| Constructor | Accept the primary `data` array as the first and only required positional argument. |
| {attr}`tool_name <erlab.interactive.utils.ToolWindow.tool_name>` | Use a stable, short name. |
| {attr}`StateModel <erlab.interactive.utils.ToolWindow.StateModel>` | Store the lightweight widget state required to restore the window. |
| {attr}`tool_data <erlab.interactive.utils.ToolWindow.tool_data>` | Return the primary input array. |
| {attr}`tool_status <erlab.interactive.utils.ToolWindow.tool_status>` | Return and apply a complete {attr}`~erlab.interactive.utils.ToolWindow.StateModel`. |

Define the class at module scope. Saved tools store its module and qualified name.

## Minimal implementation

The following tool displays a scaled two-dimensional array. It has persistent state and
undo history, but no optional Manager features.

```python
from __future__ import annotations

import pydantic
import pyqtgraph as pg
import xarray as xr
from qtpy import QtWidgets, QtCore

import erlab


class ScaleTool(erlab.interactive.utils.ToolWindow):
    tool_name = "scaletool"

    class StateModel(pydantic.BaseModel):
        scale: float = 1.0

    def __init__(self, data: xr.DataArray) -> None:
        super().__init__()
        self._data = self._validate_data(data)

        root = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(root)
        self.setCentralWidget(root)

        self.plot = pg.PlotWidget()
        self.image = erlab.interactive.utils.xImageItem(axisOrder="row-major")
        self.scale_spin = QtWidgets.QDoubleSpinBox()
        self.scale_spin.setRange(0.1, 100.0)
        self.scale_spin.setValue(1.0)

        self.plot.addItem(self.image)
        layout.addWidget(self.plot)
        layout.addWidget(self.scale_spin)

        self.scale_spin.valueChanged.connect(self._scale_changed)
        self._refresh()
        self._reset_history_stack()

    @staticmethod
    def _validate_data(data: xr.DataArray) -> xr.DataArray:
        parsed = erlab.interactive.utils.parse_data(data)
        if parsed.ndim != 2:
            raise ValueError("`data` must be two-dimensional")
        return parsed

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    @property
    def tool_status(self) -> StateModel:
        return self.StateModel(scale=float(self.scale_spin.value()))

    @tool_status.setter
    def tool_status(self, status: StateModel) -> None:
        with QtCore.QSignalBlocker(self.scale_spin):
            self.scale_spin.setValue(status.scale)
        self._refresh()

    def _scale_changed(self, _value: float) -> None:
        self._refresh()
        self._write_state()

    def _refresh(self) -> None:
        self.image.setDataArray(self.tool_data * self.scale_spin.value())
```

Use {meth}`ToolWindow.setCentralWidget()
<erlab.interactive.utils.ToolWindow.setCentralWidget>`, not the base
`QMainWindow` implementation. The override retains the status area used for source
updates.

Call {meth}`_write_state() <erlab.interactive.utils.ToolWindow._write_state>` after an
undoable user action. Do not call it from the
{attr}`tool_status <erlab.interactive.utils.ToolWindow.tool_status>` setter. The setter
can update dependent displays, but it must not record a user action.

Call `_reset_history_stack()` after the initial widget state is complete. The saved state model must
contain enough information for its setter to reproduce the visible tool state.

Add a public launcher beside the class:

```python
def scaletool(data: xr.DataArray, *, execute: bool | None = None) -> ScaleTool:
    """Open the scale tool."""
    with erlab.interactive.utils.setup_qapp(execute):
        window = ScaleTool(data)
        window.show()
        window.raise_()
        window.activateWindow()
    return window
```

For example:

```python
from erlab.io.exampledata import generate_data_angles

data = generate_data_angles(shape=(101, 3, 101)).qsel(beta=0.0)
window = scaletool(data)
```

(interactive-tool-state-notifications)=
## State notifications

Use the narrowest notification that describes the change.

| Change | Action |
| --- | --- |
| An undoable control changes | Call {meth}`_write_state() <erlab.interactive.utils.ToolWindow._write_state>`. |
| A saved setting changes without an undo step | Emit {attr}`sigStateChanged <erlab.interactive.utils.ToolWindow.sigStateChanged>`. |
| Only {attr}`preview_imageitem <erlab.interactive.utils.ToolWindow.preview_imageitem>` or {attr}`info_text <erlab.interactive.utils.ToolWindow.info_text>` changes | Emit {attr}`sigInfoChanged <erlab.interactive.utils.ToolWindow.sigInfoChanged>`. |
| A callback tool accepts new data | Call {meth}`_notify_data_changed() <erlab.interactive.utils.ToolWindow._notify_data_changed>`. |
| A tool accepts or discards a graph result | Use `_install_calculation(request)`. See {ref}`interactive-tool-accepted-results`. |
| A setting changes one output of an existing calculation | Call `_notify_output_settings_changed(output_id, edit)` when the control changes. |

{meth}`_notify_data_changed() <erlab.interactive.utils.ToolWindow._notify_data_changed>`
updates Manager information and output data. During a source refresh, the base class
publishes the result only after the complete input update succeeds.
When restoring a saved calculation, redraw its results without reporting a new run.

## Input updates

Implement input updates only when an existing window must follow data from ImageTool.
The framework passes one complete mapping of declared input names. For a tool
that supplies results through callbacks, override `update_inputs()` as shown below.

```python
from collections.abc import Mapping


def validate_update_inputs(
    self, inputs: Mapping[str, xr.DataArray]
) -> Mapping[str, xr.DataArray]:
    validated = dict(super().validate_update_inputs(inputs))
    validated["data"] = self._validate_data(validated["data"])
    return validated


def update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
    self._data = inputs["data"]
    self._refresh()
    self._reset_history_stack()
    return True
```

For a tool that declares a `result_key` or implements `_graph_preview()`,
implement `_update_inputs()` for standalone use. Leave `update_inputs()` to
`ToolWindow`. When the tool joins the Manager, use `_bind_calculation_inputs()`
to replace the caller's arrays with the supplied arrays. Include additional
inputs such as fit weights in `_calculation_inputs()`. Finish or cancel any
standalone run before calling `manager.add_childtool()`.

For a displayed input, apply the declared selection to
`window.slicer_area.displayed_data` when constructing the tool. ImageTool can
convert integer data to floating point or load a small Dask array into
memory. The Manager checks that the values, name, coordinates, data types
and chunk sizes match the selected input.

Update the existing window. Return the same input names from
`validate_update_inputs()`. Return `False` if the update did not finish.

For a tool with background work, override
{meth}`_cancel_background_work()
<erlab.interactive.utils.ToolWindow._cancel_background_work>` so an update cannot
replace data while an old worker still uses it.

If a callback tool updates its inputs asynchronously, keep the previous
result available for Save until the update succeeds.

1. Call {meth}`_defer_source_refresh()
   <erlab.interactive.utils.ToolWindow._defer_source_refresh>` before
   returning `False` from `update_inputs()`.
2. Call {meth}`finalize_source_refresh()
   <erlab.interactive.utils.ToolWindow.finalize_source_refresh>` on success or
   {meth}`abort_source_refresh() <erlab.interactive.utils.ToolWindow.abort_source_refresh>`
   on failure or cancellation.

For a managed graph result, Refresh, Auto and Reload run the recorded
calculation even if the editor is closed. Put the numerical work in the
operation or in `erlab._provenance._calculation`. An open editor receives
the result in `_install_graph_preview()` for a replayed preview or
`_install_graph_calculation()` for a retained result. Use the supplied
`undo.callback()` to restore the previous display if another view fails
to update. The Manager sends notifications after the whole group succeeds.

## Persistence

{meth}`to_dataset() <erlab.interactive.utils.ToolWindow.to_dataset>` stores
{attr}`tool_data <erlab.interactive.utils.ToolWindow.tool_data>` separately from
{attr}`tool_status <erlab.interactive.utils.ToolWindow.tool_status>`. Keep arrays,
fit results, and other large values out of the state model so history snapshots stay
small.

Use extra persistence hooks only when the default data and state are insufficient.

| Requirement | Hooks |
| --- | --- |
| Additional {class}`~xarray.DataArray` inputs or plot data | {meth}`_persistence_data_items() <erlab.interactive.utils.ToolWindow._persistence_data_items>` and {meth}`_restore_persistence_data_items() <erlab.interactive.utils.ToolWindow._restore_persistence_data_items>` |
| Accepted arrays that open in ImageTool | Declare a `result_key` for each {ref}`accepted result <interactive-tool-accepted-results>`. Read the arrays in `_restore_persistence_data_items()`. |
| Other save-only values | {meth}`_append_persistence_payload() <erlab.interactive.utils.ToolWindow._append_persistence_payload>` and {meth}`_restore_persistence_payload() <erlab.interactive.utils.ToolWindow._restore_persistence_payload>` |
| Optional expensive restore work | {meth}`_run_or_defer_restore_work() <erlab.interactive.utils.ToolWindow._run_or_defer_restore_work>` |

When you override `_persistence_data_items()`, retain the items returned by `super()`.
Add each additional input under its declared input name. A multi-input tool must also
be constructible from its primary `data` argument alone so saved state can restore the
remaining inputs.

Direct {meth}`from_dataset() <erlab.interactive.utils.ToolWindow.from_dataset>` calls
restore optional work immediately. Manager workspace loading can defer work for hidden
tools. Put validation and state required for a usable object outside the deferred
callback.

Do not start optional restore calculations unconditionally in the constructor. A
queued callback can be discarded if the user closes the hidden tool before it is
needed.

## Manager presentation

These properties are optional:

- {attr}`preview_imageitem <erlab.interactive.utils.ToolWindow.preview_imageitem>`
  supplies the Manager thumbnail.
- {attr}`info_text <erlab.interactive.utils.ToolWindow.info_text>` supplies a short HTML
  summary for the Details view.

Emit {attr}`sigInfoChanged <erlab.interactive.utils.ToolWindow.sigInfoChanged>` when
either value changes. For data changes, see {ref}`interactive-tool-state-notifications`.

## Figure Composer sources

Override `figure_source_providers()` to expose a captured output directly to Figure
Composer. A provider declares a stable ID and payload kind, checks readiness without
capturing data, and returns a `FigureSourceCapture` when selected.

Register a `SourceSpec` in `_figurecomposer._sources` for a new payload kind. It defines
copying, storage, safe values, and optional model execution and trust inspection. Store
arrays in the codec's native array slots. Keep generated code in the operation spec and
use public Python APIs. Each operation declares the source kinds and evaluation it
requires.

## Generated code

Connect the tool's {guilabel}`Copy Code` action to
{meth}`copy_code() <erlab.interactive.utils.ToolWindow.copy_code>` and set
{attr}`COPY_PROVENANCE <erlab.interactive.utils.ToolWindow.COPY_PROVENANCE>`.
For a built-in calculation, return the native operation or sequence of
operations from `operations_method`. The same operations can produce Python
and describe how to update the result.

For example, {class}`MeshTool <erlab.interactive._mesh.MeshTool>` uses the
following declaration for the corrected data.

```python
COPY_PROVENANCE = erlab.interactive.utils.ToolScriptProvenanceDefinition(
    start_label="Start from current meshtool input data",
    operations_method="_corrected_provenance",
    active_name="corrected",
    seed_code_method="_provenance_seed_code",
)
```

`_corrected_provenance()` returns the `RemoveMeshOperation` for the
corrected data. `_provenance_seed_code()` supplies the initial assignment
for the copied code. Both methods accept `primary_input` and `data` as
keyword arguments.

For an action that supplies a Python expression directly, use
`expression_method` with `label` and `assign`. Keep generated code readable
and use public APIs. See {doc}`imagetool-transforms` for the operation
interface.

## ImageTool outputs

Declare `IMAGE_TOOL_OUTPUTS` for results that users can open and refresh
in the Manager. Give each output a stable, tool-qualified ID. Workspaces
store these IDs. This entry from MeshTool reuses the calculation declared
for {guilabel}`Copy Code`.

```python
IMAGE_TOOL_OUTPUTS = {
    "meshtool.corrected_output": erlab.interactive.utils.ToolImageOutputDefinition(
        data_method="_corrected_output",
        provenance=COPY_PROVENANCE,
        result_key="corrected",
    ),
}
```

Connect a button or menu action to a method that calls
{meth}`_launch_output_imagetool()
<erlab.interactive.utils.ToolWindow._launch_output_imagetool>` with
`output_id=` set to the declared ID. MeshTool defines its IDs in a
`StrEnum`. The Manager opens the recorded result. A standalone tool
calls the declared data method.

An extension that supplies only a data callback can still call
`_launch_output_imagetool(data, output_id=...)`. Refresh calls its
data method again. Once a tool supplies a native calculation, open
the output by ID alone.

For an independent ImageTool window, use
{meth}`_launch_detached_output_imagetool()
<erlab.interactive.utils.ToolWindow._launch_detached_output_imagetool>`. If that window
needs generated code, pass the result of
{meth}`detached_output_imagetool_provenance()
<erlab.interactive.utils.ToolWindow.detached_output_imagetool_provenance>` explicitly.
The launch helper does not call the provenance hook.

### Calculation ownership

The graph keeps the result of the last accepted run and the recipe for
the next refresh. In the Manager's {guilabel}`Provenance` tab, a user can
edit one output independently of the others. Each output must remain usable
when its editor is closed.

| Action | Effect on the calculation |
| --- | --- |
| Open, hide, show or redraw a window | None |
| Restore controls or change the preview | None |
| Inspect recorded steps, copy code or save a workspace | None |
| Create an output | Record the operations and bind the inputs once. |
| Edit a calculation setting | Change only that setting in each linked output's pending recipe. |
| Accept a result | Record the arrays, inputs and settings of that run. Keep independent edits to the outputs. |
| Refresh or Auto | Evaluate the pending recipe in the graph. |
| Edit a recorded step | Change the selected calculation through the graph. |
| Undo or Redo | Restore the settings that changed in each affected output. Keep independent edits. |

Send edits immediately. You can delay drawing the preview and running
Auto. For a background job, capture its inputs and settings when it
starts. Discard its result if the job or its input revisions have changed.

(interactive-tool-accepted-results)=

### Saving an accepted calculation

If the output is an array from the last successful run, give it a stable
`result_key` in `ToolImageOutputDefinition`. Its data method must return the
accepted array or `None` before the first run. Opening or saving the result
must not start a calculation. Call `_launch_output_imagetool(output_id=...)`
without a data argument.

MeshTool saves the corrected scan under `result_key="corrected"`. For the
mesh from the same run, it sets `result_key="mesh"` and `additional_result=True`.
Both outputs must use the same inputs and preparation steps. Each
`operations_method` specifies which array to return from the final step.

When the user starts a calculation in the editor, call `_calculation_request()`.
A managed tool receives the input revisions and execution settings. A
standalone tool receives `None`. Install all results from the run inside
`with self._install_calculation(request) as undo:`. Register the actions
that restore the previous results with `undo.callback()`. The context
manager publishes the results before it sends notifications. See
{class}`MeshTool <erlab.interactive._mesh.MeshTool>` for a synchronous run.

For background work, keep the request with the job. Check
`_request_current(request)` before installing the result. Call
`_abort_calculation(request)` if the job stops without publishing a result.
See {class}`DenoiseTool <erlab.interactive._dntool.DenoiseTool>`.

Return the execution settings from `_accepted_result_settings()`. The graph
keeps the arrays as checkpoints if it cannot reproduce them from operations.

Workspaces store accepted results in the graph. Standalone files embed
the arrays. Both paths supply the same keys to `_restore_persistence_data_items()`.
Reserve `_persistence_data_items()` for inputs and editor data such as the
mask. Reusing a result key there causes an error.

### Opening a view of a result

When several outputs select part of one array, return a `_ToolPreview`
from `_graph_preview()`. Include the accepted array, operations, execution
settings and any fit report. The graph takes the input bindings from the
request. Return `None` before the first calculation or after discarding
the result. Leave `result_key` unset on the views.

The graph keeps the result with its report or any additional arrays from
the same run. For a single array without a report, set `retain=True` if
you need to keep the values after the editor closes. Otherwise the graph
can replay the recorded operations.

{class}`Fit2DTool <erlab.interactive._fit2d.Fit2DTool>` keeps one table of
fit parameters with the fit report. Its `_graph_output_step()` selects a
parameter or its standard error without repeating the fit.

A view needs an explicit operation even if the tool also declares stored
arrays. For several steps, return the initial operations from
`_graph_output_operations()`. For an editable
output, declare the allowed edit in `tool_edit_type()` on the last native
operation. The graph rejects other edits. The edit's `apply()` method
receives the current operation or group for each linked output. Its
`history(before, after)` method yields the setting key, the edit that
restores the old value and the edit that applies the new value. Derive the
tool's state model from `_OutputEditState` so Undo can restore each output's
previous value.

For example, `GoldShiftEdit` applies {guilabel}`Shift coords` to the
corrected spectrum. The fitted edge stays the same.

For a calculation performed only when the output opens, see
{class}`KspaceTool <erlab.interactive.kspace.KspaceTool>`. It returns the
original angle scan from `_graph_preview()` and the conversion steps from
`_graph_output_operations()`.

## Public integration

For a built-in ERLabPy tool:

1. Add the runtime module under `src/erlab/interactive/`.
2. Export the public launcher from `src/erlab/interactive/__init__.pyi`.
3. Add an IPython line magic in `src/erlab/interactive/_magic.py` when notebook users
   need one.
4. Add ImageTool or Manager actions only where the tool applies to the visible data.
5. Add the public launcher to the API reference. Add user documentation for the tasks
   that the tool supports.

An external package must register each restorable tool class:

```toml
[project.entry-points."erlab.interactive.tool_windows"]
scale-tool = "my_package.tools:ScaleTool"
```

The entry-point value must match the class module and qualified name. A class defined
only in a notebook or script cannot be discovered by a fresh Manager process.

## Tests

The core test must cover state and data restoration:

```python
def test_scale_tool_roundtrip(qtbot):
    data = xr.DataArray(
        [[0.0, 1.0], [2.0, 3.0]],
        dims=("alpha", "eV"),
        name="example",
    )
    tool = ScaleTool(data)
    qtbot.addWidget(tool)
    tool.scale_spin.setValue(2.5)
    tool.undo()
    assert tool.tool_status.scale == 1.0
    tool.redo()
    assert tool.tool_status.scale == 2.5

    restored = erlab.interactive.utils.ToolWindow.from_dataset(tool.to_dataset())
    qtbot.addWidget(restored)

    assert isinstance(restored, ScaleTool)
    assert restored.tool_status == tool.tool_status
    xr.testing.assert_identical(restored.tool_data, data)
```

Add only the tests that match the features that the tool implements:

| Feature | Required coverage |
| --- | --- |
| Source updates | Validate and apply the complete input mapping. Confirm that the existing window and its settings remain valid. |
| Background work | Cover cancellation, stale results, failure, and close behavior. Test both Qt bindings for lifetime-sensitive code. |
| Extra persisted values | Round-trip each persistence hook. |
| Generated code | Execute the code in an explicit namespace and compare the result with the tool output. |
| Graph calculations | Run Refresh in `test_tool_ownership.py` with Qt imports blocked. Check the result and report against an independent calculation. |
| Declared ImageTool outputs | Check each output and its copied code after closing the editor. |
| Dialogs | Cover accepted and cancelled paths. |

If you add a top-level test module, update `scripts/_ci_test_groups.py`. See
{doc}`development` for the full test and pull-request workflow.

## Production examples

Use current tools as implementation references:

| Requirement | Example |
| --- | --- |
| Synchronous calculations and source updates | {class}`DerivativeTool <erlab.interactive.derivative.DerivativeTool>` |
| Multiple arrays from one calculation | {class}`MeshTool <erlab.interactive._mesh.MeshTool>` |
| Coordinate conversion and a declared ImageTool output | {class}`KspaceTool <erlab.interactive.kspace.KspaceTool>` |
| Asynchronous work and source refresh | {class}`GoldTool <erlab.interactive.fermiedge.GoldTool>` |
| Multiple inputs and several declared outputs | {class}`Fit2DTool <erlab.interactive._fit2d.Fit2DTool>` |

The launcher functions are the public user interfaces. Treat the classes above as
implementation examples.
