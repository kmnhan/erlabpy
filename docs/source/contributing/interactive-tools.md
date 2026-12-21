(interactive-tool-authoring)=

# Authoring interactive tools

An energy distribution curve (EDC) shows the photoemission intensity as a
function of energy at fixed momentum. Here you will build a window that
shows one EDC from an energy–momentum cut. After a user finds a peak of
interest, they should be able to undo a change and recover the same
spectrum when they reopen the workspace.

Use {class}`ToolWindow <erlab.interactive.utils.ToolWindow>` for a tool
that needs its own state and history. If you only need to transform an
array, see {doc}`imagetool-transforms` or
{doc}`../how-to/gui/extensions`.

## A window for one cut

Save this class in `edc_tool.py`. The cut has two coordinates, `kx` in
inverse ångströms and `eV` in eV relative to the Fermi level. The spin
box selects a momentum **index**. The plot title shows the corresponding
momentum.

```python
from __future__ import annotations

import pydantic
import pyqtgraph as pg
import xarray as xr
from qtpy import QtCore, QtWidgets

from erlab.interactive import utils


class EdcTool(utils.ToolWindow):
    tool_name = "edctool"

    class StateModel(pydantic.BaseModel):
        index: int

    def __init__(self, data: xr.DataArray) -> None:
        super().__init__()
        self._data = self._validate_cut(data)
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        self.setCentralWidget(panel)

        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Energy relative to the Fermi level", units="eV")
        self.plot.setLabel("left", "Intensity")
        self.index = QtWidgets.QSpinBox()
        self.index.setRange(0, data.sizes["kx"] - 1)
        layout.addWidget(self.plot)
        layout.addWidget(self.index)
        self.index.valueChanged.connect(self._select)
        self._draw()
        self._reset_history_stack()

    @staticmethod
    def _validate_cut(data: xr.DataArray) -> xr.DataArray:
        if set(data.dims) != {"kx", "eV"} or not data.size:
            raise ValueError("Select a nonempty energy–momentum cut")
        if not {"kx", "eV"} <= set(data.coords):
            raise ValueError("The cut needs momentum and energy coordinates")
        return data

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data

    @property
    def tool_status(self) -> StateModel:
        return self.StateModel(index=self.index.value())

    @tool_status.setter
    def tool_status(self, state: StateModel) -> None:
        with QtCore.QSignalBlocker(self.index):
            self.index.setValue(state.index)
        self._draw()

    def _select(self, _index: int) -> None:
        self._write_state()
        self._draw()

    def edc(self) -> xr.DataArray:
        return self.tool_data.isel(kx=self.index.value())

    def _draw(self) -> None:
        curve = self.edc()
        self.plot.setTitle(f"kx = {curve.kx.item():.3f} Å⁻¹")
        self.plot.plot(curve.eV.values, curve.values, clear=True)
        self._notify_data_changed()
```

The window has two kinds of state. {attr}`tool_data
<erlab.interactive.utils.ToolWindow.tool_data>` returns the original cut.
The {attr}`StateModel <erlab.interactive.utils.ToolWindow.StateModel>`
stores only the index. Each undo step can therefore restore the curve
without copying the cut.

The spin box calls {meth}`_write_state()
<erlab.interactive.utils.ToolWindow._write_state>` on a user edit. During
undo, the {attr}`tool_status <erlab.interactive.utils.ToolWindow.tool_status>`
setter blocks that signal and draws the curve again. Otherwise undo
could record another edit. Call {meth}`_reset_history_stack()
<erlab.interactive.utils.ToolWindow._reset_history_stack>` once the initial
controls have their values.

Add the launcher below the class. Keep `data` as the only required
constructor argument. The Manager recreates the window from that array
before it restores the index.

```python
def edctool(data: xr.DataArray, *, execute: bool | None = None) -> EdcTool:
    with utils.setup_qapp(execute):
        window = EdcTool(data)
        window.show()
    return window
```

Try the window on the same simulated scan as in the
{ref}`ImageTool selection example <how-to-gui-copy-imagetool-code>`.
Use {func}`~erlab.io.exampledata.generate_data` and select the
energy–momentum cut at $k_y = 0.30$ Å$^{-1}$.

```python
from erlab.io.exampledata import generate_data

from edc_tool import edctool

scan = generate_data(shape=(101, 101, 181), krange=0.6, noise=False)
cut = scan.sel(ky=0.3, method="nearest")
window = edctool(cut)
```

Set the spin box to 90. The title should show `kx = 0.480 Å⁻¹` and
the EDC should peak near $-0.108$ eV. Pause, then set the index to 92.
The peak moves toward the Fermi level, to about $-0.051$ eV. Choose
{menuselection}`Edit --> Undo`. The title and the peak should return
to their first values. The pause matters because the window groups
rapid changes into one edit.

## A test for undo and reopen

Put this test in `test_edc.py` beside the module. At the second momentum
the EDC should contain `[4, 5, 6]`. If undo draws the right curve but
reopening draws the wrong one, check which index the getter saved and
when the setter ran.

```python
import xarray as xr

from edc_tool import EdcTool


def test_edc(qtbot):
    cut = xr.DataArray(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        dims=("kx", "eV"),
        coords={"kx": [-0.1, 0.1], "eV": [-0.02, -0.01, 0.0]},
        name="intensity",
    )
    tool = EdcTool(cut)
    qtbot.addWidget(tool)
    tool.index.setValue(1)
    tool.undo()
    xr.testing.assert_identical(tool.edc(), cut.isel(kx=0))
    tool.redo()

    saved = tool.to_dataset()
    restored = EdcTool.from_dataset(saved)
    qtbot.addWidget(restored)
    xr.testing.assert_identical(restored.tool_data, cut)
    xr.testing.assert_identical(restored.edc(), cut.isel(kx=1))
```

Run `uv run pytest test_edc.py`. The test compares the coordinates, name
and attributes as well as the intensity. See {meth}`to_dataset()
<erlab.interactive.utils.ToolWindow.to_dataset>` and
{meth}`from_dataset() <erlab.interactive.utils.ToolWindow.from_dataset>`
for the save and restore interface.

## The same EDC in Python and ImageTool

A user can take the selected curve to a notebook or open it in ImageTool.
Both actions need the same selection. Add these members inside `EdcTool`,
indented one level. The name `edctool.edc` identifies the output in saved
workspaces. Keep it stable.

```python
COPY_PROVENANCE = utils.ToolScriptProvenanceDefinition(
    start_label="Start from the cut",
    label="Select an EDC",
    expression_method="_expression",
    assign="edc",
)
IMAGE_TOOL_OUTPUTS = {
    "edctool.edc": utils.ToolImageOutputDefinition(
        data_method="edc", provenance=COPY_PROVENANCE
    )
}


def _expression(self, *, primary_input: str | None, data: xr.DataArray | None) -> str:
    source = primary_input or "cut"
    return f"{source}.isel(kx={self.index.value()})"


def open_edc(self) -> None:
    self._launch_output_imagetool(self.edc(), output_id="edctool.edc")
```

{attr}`COPY_PROVENANCE <erlab.interactive.utils.ToolWindow.COPY_PROVENANCE>`
describes the Python expression. The {class}`ToolImageOutputDefinition
<erlab.interactive.utils.ToolImageOutputDefinition>` uses that same
description and calls `edc()` for the array. Add the buttons in `__init__`
after `layout.addWidget(self.index)`.

```python
copy_button = QtWidgets.QPushButton("Copy Code")
copy_button.clicked.connect(self.copy_code)
layout.addWidget(copy_button)
open_button = QtWidgets.QPushButton("Open in ImageTool")
open_button.clicked.connect(self.open_edc)
layout.addWidget(open_button)
```

Append these lines to `test_edc` and run it again. They check the result
of running the code a user would paste into a notebook.

```python
namespace = {"cut": cut}
exec(restored.copy_code(), namespace)
xr.testing.assert_identical(namespace["edc"], cut.isel(kx=1))
```

For a tool with several calculation steps, see
{class}`DerivativeTool <erlab.interactive.derivative.DerivativeTool>`.
For a window that should remain independent of subsequent changes, use
{meth}`_launch_detached_output_imagetool()
<erlab.interactive.utils.ToolWindow._launch_detached_output_imagetool>`.
Pass its provenance explicitly if it needs copied code.

## A replacement scan

Suppose the user loads a second cut in the original ImageTool. Reusing
the index is safe only if it points to the same momentum. Add the next
two methods to `EdcTool` to accept a different energy axis but reject a
changed momentum grid.

```python
def validate_update_inputs(self, inputs):
    checked = dict(super().validate_update_inputs(inputs))
    cut = self._validate_cut(checked["data"])
    if not cut.get_index("kx").equals(self.tool_data.get_index("kx")):
        raise ValueError("Select a cut with the same momentum grid")
    return checked


def update_inputs(self, inputs):
    self._data = inputs["data"]
    self._draw()
    self._reset_history_stack()
    return True
```

{meth}`validate_update_inputs()
<erlab.interactive.utils.ToolWindow.validate_update_inputs>` receives all
inputs together. Check them before changing the window and return the
same names. {meth}`update_inputs()
<erlab.interactive.utils.ToolWindow.update_inputs>` applies the replacement
in the existing window. Test both paths. A rejected grid must leave the
first EDC intact.

{meth}`_notify_data_changed()
<erlab.interactive.utils.ToolWindow._notify_data_changed>` tells the
Manager that the tool accepted a new result. During an input update the base class
waits for the complete update to succeed. For a change to the thumbnail
or summary alone, emit {attr}`sigInfoChanged
<erlab.interactive.utils.ToolWindow.sigInfoChanged>`. For a saved setting
without an undo step, emit {attr}`sigStateChanged
<erlab.interactive.utils.ToolWindow.sigStateChanged>`.

(interactive-tool-accepted-results)=

## Results from a completed calculation

Selecting an EDC is cheap. A fit or a detector mesh correction can take
much longer. A user who changes a setting and saves before running the
calculation again expects to reopen the **last completed result**.

{class}`MeshTool <erlab.interactive._mesh.MeshTool>` returns the corrected
scan and the mesh from one run. Follow the data from calculation to reopen.

1. Give the primary output `result_key="corrected"` and the mesh
   `result_key="mesh", additional_result=True`. Each data method returns
   its stored array, or `None` before the first successful run.
2. Set all the arrays before you notify the Manager. Return the settings
   captured during that run from `_accepted_result_settings()`. Use
   `operations_method` to describe how each array was calculated. Both
   operations must use the same recorded inputs. Open a
   result with {meth}`_launch_output_imagetool()
   <erlab.interactive.utils.ToolWindow._launch_output_imagetool>` and
   just its `output_id`. Saving or opening it must never start another run.
3. Restore the arrays by their keys in {meth}`_restore_persistence_data_items()
   <erlab.interactive.utils.ToolWindow._restore_persistence_data_items>`.
   The workspace graph supplies the accepted arrays. Standalone files
   embed them. Reserve {meth}`_persistence_data_items()
   <erlab.interactive.utils.ToolWindow._persistence_data_items>` for
   inputs and editor data such as the mask. Keep the entries from `super()`
   and give each extra input its declared name.

Several plots can also share one result. For example,
{class}`Fit2DTool <erlab.interactive._fit2d.Fit2DTool>` stores one table
of fit parameters. Its `_graph_preview()` returns the table with its
operations, inputs and settings. The preview uses `retain=True` so the table
survives closing the editor. Each `_graph_output_step()` selects a
parameter or its standard error. Leave `result_key` unset on these views.

How should a setting change just one result? In GoldTool, **Shift coords**
changes the energy axis of the corrected spectrum. The fitted Fermi edge
stays the same. Call `_notify_output_settings_changed(output_id, operations)`
with the correction steps. The graph can then apply the new correction
and repeat any later steps, such as cropping the angular range. This also
works if the user moved the spectrum to the top level. When you restore
the editor, redraw the saved fit without announcing a new result.

## Slow calculations and figures

For a background fit, follow {class}`GoldTool
<erlab.interactive.fermiedge.GoldTool>`. Stop work on an old input in
{meth}`_cancel_background_work()
<erlab.interactive.utils.ToolWindow._cancel_background_work>`. If the
replacement will finish later, call {meth}`_defer_source_refresh()
<erlab.interactive.utils.ToolWindow._defer_source_refresh>` before
returning `False` from `update_inputs()`. Check that the result still
belongs to the current request before you publish it and call
{meth}`finalize_source_refresh()
<erlab.interactive.utils.ToolWindow.finalize_source_refresh>`.
Call {meth}`abort_source_refresh()
<erlab.interactive.utils.ToolWindow.abort_source_refresh>` if the work
stops first. Test cancellation, failure and closing the window.

For expensive optional work on reopen, use
{meth}`_run_or_defer_restore_work()
<erlab.interactive.utils.ToolWindow._run_or_defer_restore_work>`. A hidden
window may close before this callback runs. Keep validation outside it.

To supply a completed result directly to Figure Composer, implement
`figure_source_providers()`. A provider checks availability without copying
the result and returns a `FigureSourceCapture` on request. A new kind of
source needs a `SourceSpec` in `_figurecomposer._sources` for copying,
saving and checking code approval. Store arrays in the array fields.

## Making the tool available

For a built-in tool, put the module in `src/erlab/interactive/` and
export the launcher from `__init__.pyi`. Add the launcher to the API
reference and expose the action where the user has suitable input.
See the {ref}`interactive-tool-authoring-api` and {doc}`development`
for the remaining hooks and checks.

For a separate package, register the class in `pyproject.toml` so a new
Manager process can find it without running the original notebook.

```toml
[project.entry-points."erlab.interactive.tool_windows"]
edc-tool = "my_package.edc_tool:EdcTool"
```

Use the actual module and qualified class name. Check a saved tool in a
fresh process with the package installed.
