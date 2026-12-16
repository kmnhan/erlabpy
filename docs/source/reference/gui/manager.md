(imagetool-manager)=

# ImageTool Manager

```{image} ../../images/manager_light.png
:align: center
:alt: ImageToolManager window screenshot
:class: only-light
:width: 600px
```

:::{only} format_html

```{image} ../../images/manager_dark.png
:align: center
:alt: ImageToolManager window screenshot
:class: only-dark
:width: 600px
```

:::

{class}`ImageToolManager <erlab.interactive.imagetool.manager.ImageToolManager>` is an
application for managing multiple ImageTool windows, analysis tools, and Matplotlib
figures in one place. It is designed to keep your workflow organized when you are
working with many windows at once. It also provides saving and loading sessions,
synchronization with Jupyter notebooks, and a built-in IPython console for quick
calculations and data exploration.

(imagetool-manager-overview)=

## Why use the manager?

- Launch and watch many ImageTool windows simultaneously without interrupting your
  notebook or script.
- Keep nested ImageTool windows organized in a tree that shows their relationships and
  provenance.
- Update tools and ImageTool windows automatically when the ImageTool or tool that
  created them changes.
- Link multiple ImageTools, duplicate them, or update their data in place in case of
  real-time data acquisition.
- Save multiple windows and full hierarchies to a file, share them with collaborators,
  and reload them later to pick up right where you left off.
- Keep track of the code and steps that led to the data in each ImageTool window.
- Integration with Jupyter notebooks through the `%watch` magic, which creates windows
  that stay synchronized with notebook variables.
- Create Matplotlib figures from ImageTool data without writing code using the built-in
  {ref}`Figure Composer <figure-composer>`.
- Add lab-specific analysis routines and file loaders with Python extension scripts.
- Drag-and-drop files to open them quickly, or use the integrated data explorer to
  browse preview data.

For startup and file-opening procedures, see {ref}`how-to-gui-manager-open`.

For metadata procedures, see {ref}`how-to-gui-correct-manager-metadata`.

For workspace procedures, see {ref}`how-to-gui-save-manager-workspace`. For
derived-result procedures, see {ref}`how-to-gui-update-derived-results`.

For extension controls and states, see {ref}`imagetool-manager-extensions`. For
extension procedures, see {ref}`how-to-gui-manager-extensions`.

(imagetool-manager-tutorial)=

## Tutorial

Select {menuselection}`Help --> Tutorial` to start the Manager tutorial. Follow the
instructions in the application. See {ref}`manager-tutorial` for the launch steps.

## Keyboard shortcuts

Select {menuselection}`Help --> Keyboard Shortcuts` to open the searchable shortcut
reference. It includes shortcuts for Manager, ImageTool, Data Explorer, and Figure
Composer. The dialog shows the keys for your operating system.

(imagetool-manager-organize)=

## Data and tool tree

The left pane lists ImageTool windows, analysis tools, figures, and derived ImageTool
windows. Top-level ImageTools show an index and optional data name. A row produced by
another row appears below its source. Selecting a row fills the right pane with its
details, recorded steps, and preview.

The primary input history forms the main sequence of recorded steps. Other inputs
appear below the operation that uses them. {guilabel}`Open Input` opens recorded input
data. Reverting a main step restores its saved data when available and drops later
steps. Editing an earlier step repeats the later operations. Input labels show the
current ImageTool index, a source file name, {guilabel}`Saved`, or {guilabel}`Missing`.

The toolbar and row context menu provide these actions:

- {guilabel}`Show`, {guilabel}`Hide`, and {guilabel}`Remove` control the selected
  windows. Removing a row also removes its managed window.
- {guilabel}`Rename` changes displayed row names. {guilabel}`Duplicate` copies selected
  windows and their current state.
- {guilabel}`Arrange Selected Windows…` places selected windows in a grid.
- {guilabel}`Reset Index` renumbers top-level ImageTools from zero.
- {guilabel}`Link` and {guilabel}`Unlink` control shared cursors, slices, bins, and plot
  layout proportions. {guilabel}`Link` leaves color settings independent by default.
  Notebook and API calls keep color linking enabled by default.
- {guilabel}`Offload to Workspace` replaces in-memory data with a Dask-backed array from
  the saved workspace. {menuselection}`Dask --> Load Into Memory` in ImageTool reverses
  this operation.
- {guilabel}`Concatenate` passes the selected source arrays to {func}`xarray.concat`
  in the order shown in the dialog. Display filters do not change these inputs.
  {guilabel}`Replace Source Tool` selects the destination and keeps the input order.
  {guilabel}`Remove Source Tools` closes the other sources after success. It keeps
  the replacement, its children and any ancestor needed to keep it open.
- {guilabel}`Open in ftool…` opens a weighted fit from two selected ImageTool rows.
  The dialog assigns one row to {guilabel}`Data` and one to
  {guilabel}`Standard uncertainty`; use {guilabel}`Swap` to exchange them. The data
  row remains the parent, and the uncertainty row remains a named `ftool` dependency.
  The uncertainty must align with and broadcast to the data. Its values must be finite
  and positive where the data is finite. If it is missing or incompatible, Manager
  does not open an unweighted `ftool`.
- {guilabel}`New Empty Figure` creates a Figure Composer window without data sources or
  recipe steps.
- {guilabel}`Add to Figure…` creates or updates a Figure Composer figure.
- {guilabel}`Reload Data` reads the source files again and repeats the recorded
  operations. The Manager checks the selected results for missing files first.
  Stored Python remains paused until you review an unverified workspace.
- {guilabel}`Edit Note` and {guilabel}`Copy Note` manage the plain-text note stored with
  a workspace row.

Tree badges describe live state:

- A colored badge identifies linked ImageTools. Its tooltip reports whether color
  linking is on or off. Click the badge to open {guilabel}`Link Settings`. The
  {guilabel}`Link color settings` checkbox enables or disables color linking for the
  whole group. Select {guilabel}`OK` to apply the choice to subsequent changes without
  replacing current color settings, or {guilabel}`Cancel` to keep the previous choice.
  {guilabel}`Unlink This Window` removes only that window from the group. A saved
  workspace preserves each group's color linking setting.
- The Dask icon identifies chunked arrays.
- A variable-name badge identifies a watched notebook variable.
- {guilabel}`Stale`, {guilabel}`Unavailable`, and {guilabel}`Auto` describe update state
  for child results.
- {guilabel}`Changed` means an input or a calculation has changed.
  {guilabel}`Missing` means an input window has closed. Click the badge to check
  whether you can reload the result.

```{versionchanged} 3.28.0
Manager's {guilabel}`Link` action leaves color linking off by default. The link badge
opens settings for the group.
```

Enable {menuselection}`View --> Preview on Hover` to show row previews while moving the
pointer over the tree.

(imagetool-manager-nested-results)=

### Parent and child rows

An ImageTool or analysis tool opened from another managed row appears below the row that
created it. The child stores the source selection or operation needed to reproduce its
data. Compatible source changes can mark the child as stale or update it automatically.

Suppose you interpolate a scan onto a grid from a second ImageTool. You then
close the grid window and change the scan. In the {guilabel}`Provenance` tab,
{guilabel}`Inputs used` identifies the revisions that produced the displayed
result. {guilabel}`Inputs for next update` shows which values will change.
{guilabel}`Refresh` uses the current scan and the last grid from the closed
window. If the grid came from a file, {guilabel}`Reload Data` can read a new
grid from disk. A closed calculation can be rebuilt this way only if all its
inputs lead to closed files. An input fixed at an earlier revision stays fixed.

```{versionchanged} 3.31.0
Suppose you open an older workspace after the scan file has changed.
The Manager shows the saved scan and its results. If the workspace
identifies the file, the selected array and the steps that produced a slice,
{guilabel}`Refresh` can repeat the selection on the scan in memory.
{guilabel}`Reload Data` reads the file again. The Manager does not guess
which variable to load from its position in a Dataset. If a saved operation
is no longer available, the Manager keeps the saved values and shows the
operation name in the history.

Suppose an older script doubles a scan and you add the scan to that result
in the console. {guilabel}`Refresh` calculates the sum from the current scan.
{guilabel}`Reload Data` reads the file once for both calculations. If a change
to the scan would reset cursors, the Manager lists the affected windows in
one dialog. Cancel keeps the previous data in all three windows. The same
applies if a calculation fails. If you select only the sum and choose
{guilabel}`Open as New`, the new window keeps its own copy of the script
result and the original windows stay unchanged.

When a watched notebook variable changes, the Manager reapplies the metadata
edits and accepted display filter to the new scan. If the scan lacks an axis
that the filter needs, the previous result stays visible. Correct the scan or
reset the filter, then update the variable again. Reload uses the last scan
the Manager accepted from the notebook.
```

(imagetool-manager-result-placement)=

### Result placement

ImageTool transformation dialogs use {guilabel}`Result Placement`:

- {guilabel}`Open Child Window` preserves the source and records a child result.
- {guilabel}`Open Top-Level Window` preserves the source and creates a top-level row.
- {guilabel}`Replace Current` replaces the data in the active ImageTool and retains
  the earlier data and recorded steps in its history.

For the following operations, child and top-level results both follow the
displayed input, including accepted filters.

- {guilabel}`Rotate`, {guilabel}`Symmetrize` and {guilabel}`Rotational Symmetrize`
- {guilabel}`Sort By`, {guilabel}`Thin`, {guilabel}`Aggregate`, {guilabel}`Leading Edge`
  and {guilabel}`Coarsen`
- {guilabel}`Divide by Coordinate`, {guilabel}`Squeeze Dimensions` and
  {guilabel}`Swap Dimensions`
- {guilabel}`Rename Coordinates and Dimensions`, {guilabel}`Coordinate Editor`
  and {guilabel}`Attribute Editor`
- {guilabel}`Select Data`, {guilabel}`Crop Between Cursors` and
  {guilabel}`Crop to View`
- {guilabel}`Interpolate` with {guilabel}`Custom Grid` and
  {guilabel}`Interpolate Uniform Grid`
- {guilabel}`Image Derivative`, {guilabel}`Denoise`, {guilabel}`Remove Mesh`
  and {guilabel}`Convert to kspace`

Refresh uses the current input with the recorded settings. For example,
if a scan's temperature coordinates change, {guilabel}`Sort By` uses the new
temperatures in the original sort direction.

To apply one of these transforms to several rows, select the rows and
choose {menuselection}`Edit --> Batch Operation…`. Each result uses the data
shown in its own window when you start the operation. For {guilabel}`Aggregate`
and {guilabel}`Leading Edge`, select dimensions that all inputs have in common.
Leave at least one dimension in each result. For {guilabel}`Leading Edge`,
each scan can have its own coordinate grid. The coordinate values must be
real, finite and unique within each scan.

To compare scans at the same energies, use {guilabel}`Custom Grid`.
Every scan uses the specified energies, including after Refresh.
To keep each scan's energy range, use {guilabel}`Interpolate Uniform Grid`
and specify a point count. Each selected source axis must have distinct,
finite, real coordinates. If a scan fails this check, the Manager identifies
it before interpolating any scan. To follow the grid of another ImageTool,
open {guilabel}`Interpolate` on a single scan and select {guilabel}`From ImageTool`.

For {guilabel}`Remove Mesh`, use a batch only when the Fourier peaks have
the same indices in all scans. Each result keeps the selected output.
For {guilabel}`Denoise`, keep a custom model file at its recorded path
so that Refresh can load it again.

For {guilabel}`Convert to kspace`, each scan supplies its own input
coordinates unless you edit them. For example, leave the photon energy
unchanged to convert scans taken at different photon energies. The Manager
checks the output grid for every scan before conversion. The setup steps and
conversion form one group in history. Editing or deleting a member applies
to the whole group.

The {guilabel}`Filters` group in {guilabel}`Batch Operation` includes
{guilabel}`Normalize`, {guilabel}`Gaussian Filter` and {guilabel}`Boxcar Filter`.
Each filter replaces the active filter on each selected scan. If a scan
cannot use the settings, the Manager identifies the scan and keeps all
previous displays.

A filter preview leaves existing results unchanged. When you accept,
replace or reset a filter, results that follow the display, such as
{guilabel}`Select Data`, become stale or update automatically. Results
that use the source data, such as {guilabel}`Shift`, stay current.

In {guilabel}`Coordinate Editor`, choose {guilabel}`Edit Existing` and
{guilabel}`Scale/Offset` to apply a formula to each scan. For example,
if you subtract the scalar coordinate `hv`, each scan uses its own photon
energy. Refresh reads the current value of `hv`. Entering replacement values
or adding a 1D coordinate instead records the displayed values. All selected
scans must fit those values. A new coordinate name must be unused in each
scan, including when you refresh the result.

For a batch crop, set the cursors or zoom in the first selected window.
The Manager reuses those bounds for every scan and on Refresh. On a
uniform axis, each scan contributes the points in the recorded coordinate
range. On a nonuniform axis, the same indices can correspond to different
coordinates in each scan. Use {guilabel}`Select Data` with `sel` to specify
a coordinate range on a monotonic nonuniform axis. A selection can have
several steps in the history. The Manager displays only the final result.

The Manager checks the settings against each selected row. For example,
{guilabel}`Divide by Coordinate` uses each scan's own coordinate values.
If a scan has a zero divisor, the error identifies that scan. Choose a different
coordinate or remove the scan from the selection. If a check, calculation or
window update fails, the Manager keeps all selected rows unchanged.

(imagetool-manager-workspace-properties)=

## Workspace properties

Open {menuselection}`File --> Workspace Properties` to inspect the active workspace.
The dialog shows its path, file type, size, modification time, stored-code status,
unsaved-change status, and number of open top-level windows.

(imagetool-manager-code-trust)=

### Stored code

A `.itws` workspace can contain Python used by recorded operations, Figure Composer
recipes, saved lmfit models or results, and parameter expressions. Manager restores
data, window state, and other non-executable content before it allows stored code to
run.

When stored code is paused:

| Stored content | Effect |
| --- | --- |
| Recorded Python operations | Operations that require Python do not replay. |
| Figure Composer Python and custom transforms | The preview can be incomplete, and export is unavailable for that incomplete figure. |
| Saved fitting code and parameter expressions | The related restoration, replay, or fitting operation does not run. |

The {guilabel}`Stored code` field has these values:

| Value | Meaning |
| --- | --- |
| `No stored executable content` | The workspace has no stored Python that requires review. |
| `Stored executable content is paused` | The workspace contains code that ERLab has not verified. |
| `Trusted by saved signature` | The executable content matches a workspace that you previously approved and saved. |
| `Trusted location` | The workspace is in a configured trusted folder. |
| `Trusted local document` | The executable content belongs to the current local workspace session. |

When review is available, the warning banner and Workspace Properties dialog show
{guilabel}`Review and Trust…`. Approval applies to all executable content listed in the
review dialog. If executable content in a saved workspace no longer matches its saved
approval, ERLab pauses it again. When you add or change code in an ERLab editor, ERLab
treats only that explicit edit as local work.

A standalone ImageTool does not replay stored Python from provenance. Open the original
workspace in Manager to review and replay it.

Use {ref}`how-to-gui-review-workspace-code` for the review procedure. The {ref}`Security
settings <options-trusted-workspace-folders>` describe trusted folders and saved
approvals.

## Data Explorer and Console

(imagetool-manager-data-explorer)=

### Data Explorer

Open the explorer from {menuselection}`File --> Data Explorer` or {kbd}`Ctrl+E`.

Use it when you want to browse folders, preview metadata, queue batch loads, and then
open selected files into the manager without writing code.

The explorer can also be launched standalone from Python or the command line for browsing
and previewing. Opening selected files into ImageTool analysis still requires a running
ImageTool manager, which is why launching it from the manager is the recommended path.

When launched from the manager, loader options are shared with the manager's
file-loading dialogs and across all Data Explorer tabs. This includes configured
spreadsheet metadata.

For supported general file formats and standalone launch paths, see
{ref}`guide-data-explorer`.

### Angle calculator

Open the calculator from {menuselection}`Apps --> Angle calculator`.
Use it to compare angular coverage with Brillouin-zone sections from a three-dimensional
lattice, model pockets, and a reference image. The Manager reuses the calculator window
and saves its state in the workspace. See {ref}`guide-angle-calculator`.

### Periodic Table

Open the periodic table from {menuselection}`Apps --> Periodic Table` or {kbd}`Ctrl+Shift+P`.

Use it when you want quick reference for core-level energies photoionization cross
sections.

For the standalone tool page, see {ref}`guide-ptable`.

### Console

For quick calculations and data exploration without leaving the manager, the embedded
IPython console is useful.

Toggle the embedded IPython console with {kbd}`Ctrl+J` or via the {guilabel}`View` menu.
Enter `tools` to list the open windows and their indices. Each entry, such as
`tools[0]`, is a handle to a window. A calculation reads the data that the window
displays at that time, including any accepted filter.

  ```python
  # Read the displayed DataArray of the first window
  tools[0].data

  # Inspect the child rows under the first window
  tools[0].children

  # Create an ImageTool containing the difference of the first two windows
  tools[0] - tools[1]

  # Select an angle range and average over energy
  tools[0].qsel(alpha=slice(-1, 1)).qsel.mean("eV")

  # Rotate the displayed scan
  era.transform.rotate(tools[0], 2.0, axes=("alpha", "eV"), reshape=False)

  # Use a child ImageTool in a similar calculation
  tools[0].children[0] - tools[1]

  # Stack two windows in the specified order
  xr.concat([tools[0], tools[1]], dim="scan")


  # Simple helper functions defined in the console can receive tool handles directly
  def normalize(data):
      return data / data.max()


  normalize(tools[0])

  # Keep the result in the console, then open it later
  diff = tools[0] - tools[1]
  diff.qshow(manager=True)

  # Edit one element and record the change in Manager history
  tools[0][0, 0] = 0.0
  ```

Assigning `result = tools[0] + 1` leaves window 0 unchanged. If the window changes
before you open `result`, the result still contains the values you calculated.
Use {guilabel}`Copy Full Code` to reproduce those values. Use {guilabel}`Refresh`
to repeat the calculation with the current input.

To replace window 1 with that result, use `result.qshow(replace=1)`. To add 1 to
each value in window 0 and keep the calculation in its history, use `replace`.

```python
tools[0].replace(tools[0] + 1)
```

Use `snapshot()` on a handle or a calculated result when you need an editable
{class}`xarray.DataArray`. A snapshot has independent values, coordinates and
attributes. The Manager records the array you pass to `replace` as a new
starting point. It cannot reconstruct the edits you made to that array.

```python
edited = tools[0].snapshot()
edited[-1] = 0
tools[0].replace(edited)
```

For Dask arrays, `snapshot()` keeps the data lazy. When you pass a plain array to
`replace()`, the Manager reads the values and preserves the chunk sizes.

Python functions can work directly with handles, as in `normalize` above.
The Manager records the array operations that run. If a function uses an
`if` statement, Refresh repeats the operations in the branch you took.
It keeps any numbers you obtained with `.item()` fixed.

Use the supplied `xr` and `era` names for supported library calls. If you import a
function yourself, use `tools.apply` to record the same call. For example, after
`from xarray import concat`, use
`tools.apply(concat, [tools[0], tools[1]], dim="scan")`. For an unsupported
operation or a callback that needs an ordinary {class}`xarray.DataArray`, pass
`tools[0].snapshot()` to the function.

```{versionchanged} 3.31.0
The console now records supported calculations in the Manager graph. It no
longer saves the source code of Python helpers for replay. Existing code that assigns
`tools[0].data = value` uses the same replacement path as `tools[0].replace(value)`.
A managed ImageTool captures incoming NumPy values and coordinates. An acquisition
program can reuse its input buffer after the window opens. To publish the next
scan to the same row, call {func}`erlab.interactive.imagetool.manager.replace_data`.
Code that wrote to `slicer_area.data.values` or `tools[0].data.values` must use
one of these edit paths so the Manager can record the change.
```

:::{tip}
Drag one row from the {guilabel}`Data/Tools` tree into the console to insert its
`tools[...]` expression where you drop it. Nested rows insert their full
`.children[...]` path automatically.
:::

Run standard Python, `%magic` commands, or inspect objects with `?` exactly as you would
in a notebook.

For notebook integration procedures, see {ref}`working-with-notebooks`.

(imagetool-manager-notebook-synchronization)=

### Notebook synchronization commands

The `%watch` IPython magic connects DataArray variables to managed ImageTools. Its main
forms are:

```text
%watch data1 data2       Start or refresh watches
%watch                   List watched names
%watch --restore         Reconnect saved rows by variable name
%watch -d data1          Stop watching and keep the row
%watch -x data1          Stop watching and close the row
%watch -z                Stop all watches
%watch -xz               Stop all watches and close their rows
```

The public {func}`watch <erlab.interactive.imagetool.manager.watch>` function provides
the same operations outside IPython. Non-IPython environments use polling. The
`poll_interval_s` argument controls the interval. Use
{func}`maybe_push <erlab.interactive.imagetool.manager.maybe_push>` for an immediate
check and {func}`shutdown <erlab.interactive.imagetool.manager.shutdown>` to stop watcher
threads.

(imagetool-manager-automation)=

## Automation APIs

If you wish to integrate the manager into custom workflows, you can programmatically load data and control ImageTool windows in the manager. Use the public functions exported from {mod}`erlab.interactive.imagetool.manager`:

```python
from erlab.interactive.imagetool.manager import (
    load_in_manager,
    replace_data,
    show_in_manager,
)

# Open raw files and let the manager choose the loader interactively
load_in_manager(["scan1.pxt", "scan2.pxt"])

# Open raw files with temporary loader extensions
load_in_manager(
    ["scan1.pxt", "scan2.pxt"],
    "merlin",
    loader_extensions={"coordinate_attrs": ("scan_number",)},
)

# Open two ImageTools and link their cursors
show_in_manager([data_a, data_b], link=True, target=1)

# Replace the dataset at index 3 with a new result
replace_data(3, new_data, target=1)
```

Additional functions and objects such as {data}`managers <erlab.interactive.imagetool.manager.managers>`, {func}`replace_data <erlab.interactive.imagetool.manager.replace_data>`, {func}`watch <erlab.interactive.imagetool.manager.watch>`, and {func}`manager_selection_info <erlab.interactive.imagetool.manager.manager_selection_info>` give you finer control when building custom acquisition pipelines or editor integrations.

These functions use ZeroMQ to communicate with the GUI. The manager uses a user-specific
live registry for discovery. Normal routing is for Python processes in the same user
session as the manager. See the API documentation for details.

(imagetool-manager-selection)=

### Manager selection

Manager indexes are 0-based. The {data}`manager registry
<erlab.interactive.imagetool.manager.managers>` lists live Manager windows and their
indexes.

ERLabPy selects the only live Manager automatically. It also uses the default Manager
that the current Python process selected. An operation raises an error when several
Manager windows are live and neither rule selects one.

The public interfaces provide these selection forms:

- A registry handle provides `show`, `load`, `replace`, `fetch`, and `watch` methods for
  one index. Its `use` method sets the process default.
- Manager functions such as {func}`show_in_manager
  <erlab.interactive.imagetool.manager.show_in_manager>` accept a `target` index.
- {meth}`xarray.DataArray.qshow` accepts a Manager index in `manager`.
- `%itool` and `%watch` accept a Manager index with `-m`.
- `%manager list`, `%manager use INDEX`, `%manager current`, and `%manager clear` inspect
  or change the process default.

Use {ref}`how-to-gui-select-manager-instance` for one task sequence.

For standalone installation procedures, see {ref}`imagetool-manager-standalone`.
