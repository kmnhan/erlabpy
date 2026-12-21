(imagetool-manager)=

# ImageTool Manager

```{image} ../../images/manager_light.png
:align: center
:alt: List of scans with metadata and a preview of the selected scan
:class: only-light
:width: 600px
```

:::{only} format_html

```{image} ../../images/manager_dark.png
:align: center
:alt: List of scans with metadata and a preview of the selected scan
:class: only-dark
:width: 600px
```

:::

The {class}`ImageTool Manager <erlab.interactive.imagetool.manager.ImageToolManager>`
keeps ImageTool windows, analysis tools, and figures in one workspace.

(imagetool-manager-overview)=

## Why use the manager?

The Manager lets you work with several datasets while your notebook or
script keeps running. You can {ref}`link windows <how-to-gui-compare-linked-data>`
to compare scans, {ref}`follow a notebook variable <working-with-notebooks>`,
or {ref}`build a figure <figure-composer>` from the results.

The Manager records the inputs and operations for each result. You can
{ref}`repeat an analysis <how-to-gui-update-derived-results>` after a change,
copy the calculation as Python, or {ref}`save the workspace
<how-to-gui-save-manager-workspace>` to continue later.

For file loading and metadata, see {doc}`../../how-to/gui/loading-and-saving`.
To add a loader or a lab routine, see {ref}`how-to-gui-manager-extensions`.

(imagetool-manager-tutorial)=

## Tutorial

Choose {menuselection}`Help --> Tutorial` to start the
{ref}`Manager tutorial <manager-tutorial>`.

## Keyboard shortcuts

Select {menuselection}`Help --> Keyboard Shortcuts` to open the searchable shortcut
reference. It includes shortcuts for Manager, ImageTool, Data Explorer, and Figure
Composer. The dialog shows the keys for your operating system.

(imagetool-manager-organize)=

## Data and tool tree

The tree on the left shows where each window belongs. Select a row to
see its details, preview, and recorded steps on the right. Enable
{menuselection}`View --> Preview on Hover` to preview rows in the tree.
To compare windows side by side, select two or more rows and choose
{menuselection}`View --> Arrange Selected Windows…`.

Top-level ImageTools have a numeric index. {guilabel}`Reset Index`
renumbers them from zero. Check the indices before using them in the
console. Hiding a window keeps its row. Removing the row closes the
managed window. Row notes belong to the workspace and leave the array's
attributes unchanged.

| Mark beside a row | Meaning |
| --- | --- |
| Colored link | The group shares cursor positions, bin widths and plot proportions. Select the link to change the group settings. |
| Dask icon | The array is split into chunks. A scan {ref}`offloaded to a workspace <how-to-gui-reduce-manager-memory>` needs that file. |
| Variable name | A {ref}`notebook watch <working-with-notebooks>` connects the row to a Python variable. |
| {guilabel}`Changed` or {guilabel}`Missing` | An input or calculation changed, or an input window closed. Select the badge to check the available updates. |
| {guilabel}`Stale` | The displayed result still uses an earlier input or setting. |
| {guilabel}`Unavailable` | The Manager cannot currently repeat the calculation. Check its inputs. |
| {guilabel}`Auto` | The result follows compatible input changes automatically. |

{guilabel}`Link` in the Manager leaves colors independent by default.
{func}`erlab.interactive.itool` with `link=True` links colors by default.
Select the colored badge and change {guilabel}`Link color settings`
to synchronize subsequent adjustments. Each window keeps its current
colors. {guilabel}`Unlink This Window` removes only the selected window
from the group.

(imagetool-manager-nested-results)=

### Parent and child rows

A child usually appears below its primary input. A calculation can use
several windows even though it has one parent. For example, a
{ref}`weighted fit <how-to-gui-weighted-fit>` appears below the measured
data. The uncertainty array is a second input.

The {guilabel}`Provenance` tab follows the primary input. Expand a step
to see its other inputs. {guilabel}`Open Input` opens the recorded data
when available.

| In {guilabel}`Provenance` | Which data the Manager uses |
| --- | --- |
| {guilabel}`Inputs used` | The inputs that produced the displayed result. {guilabel}`Copy Full Code` uses this history. |
| {guilabel}`Inputs for next update` | {guilabel}`Refresh` uses the current values of linked inputs and keeps fixed inputs at their recorded values. |
| {guilabel}`Reload Data` | Reads the recorded files again and repeats the operations. A watched input uses the last array accepted from the notebook. |

A closed window can still supply its recorded data. Reloading from disk
requires enough information to identify the files, arrays, and steps.
If an older workspace lacks that information, you can still inspect
the saved result.

{guilabel}`Edit Step…` repeats later steps with the new settings.
{guilabel}`Revert to This Step…` discards those later steps.
{guilabel}`Reorder Steps…` changes their order. To edit a calculation
that belongs to a linked input window, select that window first.

{guilabel}`Duplicate` copies the selected branch. A copied child follows
its copied parent. Inputs outside that branch still refer to the original
windows.

(imagetool-manager-result-placement)=

### Result placement

| {guilabel}`Result Placement` | Effect |
| --- | --- |
| {guilabel}`Open Child Window` | Keep the input and show the result below it. |
| {guilabel}`Open Top-Level Window` | Keep the input and give the result its own index. Its recorded inputs still apply. |
| {guilabel}`Replace Current` | Show the result in the current window and keep the preceding steps in its history. |

A filter preview leaves existing results unchanged. Accepting, replacing
or resetting a filter affects results that use displayed values, such as
{guilabel}`Select Data`. {guilabel}`Shift` and {guilabel}`Concatenate`
use the source arrays.

For {guilabel}`Concatenate`, the order in the dialog sets the input order
for {func}`xarray.concat`. {guilabel}`Replace Source Tool` selects the
destination without changing that order. {guilabel}`Remove Source Tools`
closes the other sources after success and keeps any ancestors the
replacement needs.

### Batch operations

{menuselection}`Edit --> Batch Operation…` applies one set of controls to
the selected scans. The Manager checks all the scans before it accepts
the results. If a check or calculation fails, all selected windows keep their
previous data.

| Operation | How the settings apply to each scan |
| --- | --- |
| {guilabel}`Crop Between Cursors` and {guilabel}`Crop to View` | Bounds come from the first selected window. On nonuniform axes they can be indices. For physical limits on a monotonic axis, use {guilabel}`Select Data` with `sel`. |
| Interpolation | {guilabel}`Custom Grid` uses the same coordinates. {guilabel}`Interpolate Uniform Grid` can use the same point count over each scan's own range. |
| {guilabel}`Coordinate Editor` | {guilabel}`Scale/Offset` applies a formula to each scan. Entered values are fixed and must fit every scan. |
| {guilabel}`Convert to kspace` | Edited settings apply to all scans. Leave photon energy unchanged to use each scan's own `hv`. |
| {guilabel}`Filters` | The selected filter replaces the active filter in each window. |
| {guilabel}`Remove Mesh` | The Fourier peak indices must correspond to the same mesh peaks in all scans. |
| {guilabel}`Aggregate` and {guilabel}`Leading Edge` | Choose dimensions common to all scans. Each result must retain at least one dimension. {guilabel}`Leading Edge` needs real, finite, distinct coordinate values on each scan. |

To follow the grid of another ImageTool, use {guilabel}`Interpolate`
on a single scan and select {guilabel}`From ImageTool`. To combine
several scans along a dimension, use {guilabel}`Concatenate`.

(imagetool-manager-workspace-properties)=

## Workspace properties

{menuselection}`File --> Workspace Properties` shows the path, file type,
size, modification time, number of top-level windows, unsaved changes,
and code approval. For interrupted saves, see
{ref}`imagetool-manager-workspace-recovery`.

(imagetool-manager-code-trust)=

### Stored code

A workspace can contain Python operations, figure scripts, serialized fit
models and parameter expressions. While code is paused, you can inspect
saved data. A fit or recalculation that needs the code must wait. An
incomplete figure preview cannot be exported.

| {guilabel}`Stored code` | Reason |
| --- | --- |
| No stored executable content | Nothing in the workspace requires code review. |
| Stored executable content is paused | The code has no applicable approval. |
| Trusted by saved signature | The executable content matches a previously approved and saved workspace. |
| Trusted location | The file is in a {ref}`trusted folder <options-trusted-workspace-folders>`. |
| Trusted local document | The code belongs to the current local session. |

{guilabel}`Review and Trust…` covers all the code listed in the review.
A saved approval no longer applies if that content changes. Editing one
item locally leaves other unapproved code paused. A standalone ImageTool
cannot replay stored Python from its history. Use the
{ref}`original workspace <how-to-gui-review-workspace-code>` for review.

## Data Explorer and Console

(imagetool-manager-data-explorer)=

### Data Explorer

Open {ref}`Data Explorer <guide-data-explorer>` with
{menuselection}`File --> Data Explorer` or {kbd}`Ctrl+E`. The explorer
shares loader options and spreadsheet metadata across its tabs and
with the Manager's file dialogs.

### Angle calculator

Open the calculator from {menuselection}`Apps --> Angle calculator`.
Use it to compare angular coverage with Brillouin zone sections from a three-dimensional
lattice, model pockets, and a reference image. The Manager reuses the calculator window
and saves its state in the workspace. See {ref}`guide-angle-calculator`.

### Periodic Table

Choose {menuselection}`Apps --> Periodic Table` ({kbd}`Ctrl+Shift+P`)
to look up {ref}`core-level energies and photoionization cross sections
<guide-ptable>`.

### Console

Open the IPython console from {guilabel}`View` or press {kbd}`Ctrl+J`.
Enter `tools` to list the windows. Dragging a row into the console
inserts its address, including the path to a child such as
`tools[0].children[0]`.

Each handle reads the displayed data, including accepted filters. For
two scans on the same grid, the following example opens their difference
in an ImageTool.

```python
difference = tools[0] - tools[1]
difference.qshow(manager=True)
```

The difference keeps the values used in the calculation even if a scan
changes before you open it. {guilabel}`Refresh` uses the current inputs.
For a Python helper, the Manager records the array operations that ran.
A branch chosen by an `if` statement and numbers obtained with `.item()`
stay fixed on refresh.

| Intent | Console expression |
| --- | --- |
| Inspect the displayed array | `tools[0].data` |
| Select an angular range and average over energy | `tools[0].qsel(alpha=slice(-1, 1)).qsel.mean("eV")` |
| Rotate a cut | `era.transform.rotate(tools[0], 2.0, axes=("alpha", "eV"), reshape=False)` |
| Replace row 0 and retain the calculation | `tools[0].replace(difference)` |
| Combine two scans in order | `xr.concat([tools[0], tools[1]], dim="scan")` |
| Use a supported function imported with `from xarray import concat` | `tools.apply(concat, [tools[0], tools[1]], dim="scan")` |
| Record an edit to one pixel | `tools[0][0, 0] = 0.0` |

For a function that needs a writable {class}`xarray.DataArray`, use
`snapshot()`. A snapshot has independent values, coordinates and
attributes. Writing directly to `tools[0].data.values` is unsupported.

```python
edited = tools[0].snapshot()
edited[-1] = 0
tools[0].replace(edited)
```

Passing a plain array to `replace` starts a new history. The Manager
cannot reproduce edits made outside the recorded calculation. A Dask
snapshot stays lazy until replacement reads its values.

(imagetool-manager-notebook-synchronization)=

### Notebook synchronization commands

The {ref}`%watch magic <working-with-notebooks>` connects
{class}`xarray.DataArray` variables to managed ImageTools.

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

Use {mod}`erlab.interactive.imagetool.manager` to load files, open arrays,
and send new data to an existing ImageTool. These calls are independent.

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

{func}`replace_data <erlab.interactive.imagetool.manager.replace_data>`
removes the link to the previous file. To read an updated file and keep
the link, use {guilabel}`Reload Data`. When you send a NumPy array, the
Manager captures its values and coordinates so an acquisition program
can reuse its input buffer.

(imagetool-manager-selection)=

### Manager selection

The {data}`manager registry <erlab.interactive.imagetool.manager.managers>`
lists live windows in the same user session. Indices start at zero.
ERLabPy uses the process default or the only running Manager. If several
are running, {ref}`choose one <how-to-gui-select-manager-instance>` or
set a default for the current Python process.

| Interface | Selecting Manager 1 |
| --- | --- |
| Registry | `managers[1].show(scan)` or `managers[1].use()` to set the default |
| Manager functions | `show_in_manager(scan, target=1)` |
| {meth}`xarray.DataArray.qshow` | `scan.qshow(manager=1)` |
| IPython | `%itool -m 1 scan` or `%watch -m 1 scan` |
| IPython default | `%manager list` shows the indices. Set the default with `%manager use 1`. Inspect it with `%manager current` and clear it with `%manager clear`. |

A registry handle provides `show`, `load`, `replace`, `fetch`, and `watch`
for a single Manager. See {func}`manager_selection_info
<erlab.interactive.imagetool.manager.manager_selection_info>` for the
current selection.
