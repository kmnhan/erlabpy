(imagetool-manager)=

# ImageTool Manager

(imagetool-manager-overview)=

{class}`ImageTool Manager <erlab.interactive.imagetool.manager.ImageToolManager>`
keeps scans, analysis windows and figures in one workspace. The tree on
the left shows where each window belongs. Select a result and open
{guilabel}`Provenance` on the right to see which data produced it. A
calculation can use several scans even though its window has only one
parent.

```{image} ../../images/manager_light.png
:align: center
:alt: ImageTool Manager with the window tree and details pane
:class: only-light
:width: 600px
```

:::{only} format_html

```{image} ../../images/manager_dark.png
:align: center
:alt: ImageTool Manager with the window tree and details pane
:class: only-dark
:width: 600px
```

:::

(imagetool-manager-tutorial)=

For a first session, choose {menuselection}`Help --> Tutorial` or
{ref}`open your own scan <how-to-gui-manager-open>`. The searchable list
under {menuselection}`Help --> Keyboard Shortcuts` shows the shortcuts
for your operating system.

(imagetool-manager-organize)=

## Data and tool tree

Top-level ImageTools have a numeric index. {guilabel}`Reset Index`
renumbers them from zero. Check these numbers before you use them in
the console. Hiding a window keeps its row. Removing the row closes the
managed window.

| Mark beside a row | Meaning |
| --- | --- |
| Colored link | The group shares cursor positions, bin widths and plot proportions. Select the link to change the group settings. |
| Dask icon | The data are in chunks. A scan {ref}`offloaded to a workspace <how-to-gui-reduce-manager-memory>` needs that file. |
| Variable name | A {ref}`notebook watch <working-with-notebooks>` connects the row to a Python variable. |
| {guilabel}`Changed` or {guilabel}`Missing` | An input or calculation changed, or an input window closed. Select the badge to check the available updates. |
| {guilabel}`Stale` | The displayed result still uses an earlier input or setting. |
| {guilabel}`Unavailable` | The Manager cannot currently repeat the calculation. Check its inputs. |
| {guilabel}`Auto` | The result follows compatible input changes automatically. |

{guilabel}`Link` in the Manager leaves colors independent by default.
{func}`erlab.interactive.itool` with `link=True` links colors by default.
Changing {guilabel}`Link color settings` affects subsequent adjustments
and preserves the current colors in each window.

(imagetool-manager-nested-results)=

## Parent and child rows

A child usually appears under its primary input. For example, a
{ref}`weighted fit <how-to-gui-weighted-fit>` appears under the intensity
array. The uncertainty array is a second input. If it becomes incompatible,
the Manager cannot repeat the weighted fit.

In {guilabel}`Provenance`, the main sequence follows the primary input.
Expand a step to see its other inputs. {guilabel}`Open Input` opens the
recorded data when available. Editing an earlier step repeats the later
steps. Reverting to it discards those later steps.

| Question | Where to look |
| --- | --- |
| Which scans produced the result on screen? | {guilabel}`Inputs used`. {guilabel}`Copy Full Code` uses this history. |
| What happens if I recalculate? | {guilabel}`Inputs for next update`. {guilabel}`Refresh` uses current inputs and keeps any fixed inputs. |
| Has a file on disk changed? | {guilabel}`Reload Data` can read the file again and repeat the recorded operations. A watched input uses the last array accepted from the notebook. |

A closed window can still supply its last saved values. To reload a
calculation after closing its inputs, the Manager needs enough information
to identify the files, arrays and operations. If an older workspace lacks
that information, you can still inspect the saved result. See
{ref}`how-to-gui-update-derived-results` for an example with two inputs.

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
use the source arrays. For concatenation, the order in the dialog sets
the input order to {func}`xarray.concat`. Choosing which window to replace
keeps that order.

### Batch operations

{menuselection}`Edit --> Batch Operation…` applies one set of controls to
the selected scans. The Manager checks all the scans before it accepts
the results. If a scan fails, correct the input or remove it from the
selection and repeat the operation.

| Operation | What stays fixed across scans |
| --- | --- |
| Crop | Bounds come from the first selected window. On nonuniform axes they can be indices. For physical limits on a monotonic axis, use {guilabel}`Select Data` with `sel`. |
| Interpolation | {guilabel}`Custom Grid` uses the same coordinates. {guilabel}`Interpolate Uniform Grid` can use the same point count over each scan's own range. |
| {guilabel}`Coordinate Editor` | {guilabel}`Scale/Offset` applies a formula to each scan. Entered values are fixed and must fit every scan. |
| {guilabel}`Convert to kspace` | Edited settings apply to all scans. Leave photon energy unchanged to use each scan's own `hv`. |
| {guilabel}`Filters` | The selected filter replaces the active filter in each window. |
| {guilabel}`Remove Mesh` | The Fourier peak indices must correspond to the same mesh peaks in all scans. |

(imagetool-manager-workspace-properties)=

## Workspace properties

{menuselection}`File --> Workspace Properties` shows the file path, size,
modification time, unsaved changes and code approval. For interrupted
writes, see {ref}`imagetool-manager-workspace-recovery`.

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

(imagetool-manager-data-explorer)=

## Data Explorer and related tools

{menuselection}`File --> Data Explorer` shares loader options and
spreadsheet metadata with the Manager's file dialogs and other explorer
tabs. See {ref}`guide-data-explorer` for file types. The
{ref}`angle calculator <guide-angle-calculator>` and
{ref}`periodic table <guide-ptable>` are in the {guilabel}`Apps` menu.
For lab routines, see {ref}`imagetool-manager-extensions`.

## Console

Open the IPython console from {guilabel}`View` or press {kbd}`Ctrl+J`.
Enter `tools` to list the windows. Dragging a row into the console
inserts its address, including the path to a child such as
`tools[0].children[0]`.

Each handle reads the displayed data, including accepted filters. For
two scans on the same grid with comparable normalization, calculate the
difference and open it in ImageTool.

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

## Notebook synchronization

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

## Python access

Use {func}`load_in_manager <erlab.interactive.imagetool.manager.load_in_manager>`
for files and {func}`show_in_manager
<erlab.interactive.imagetool.manager.show_in_manager>` for arrays. Use
{func}`replace_data <erlab.interactive.imagetool.manager.replace_data>`
to send a new scan to an existing row. This removes the previous file
link. Use {guilabel}`Reload Data` to keep following that file.

(imagetool-manager-selection)=

### Manager selection

The {class}`registry <erlab.interactive.imagetool.manager.ImageToolManagerRegistry>`
`managers` lists the live Managers in the same user session. If several
are running, choose one explicitly or set a default for the current
Python process.
{ref}`how-to-gui-select-manager-instance` shows an example.

| Interface | Selecting Manager 1 |
| --- | --- |
| Registry | `managers[1].show(scan)` or `managers[1].use()` to set the default |
| Manager functions | `show_in_manager(scan, target=1)` |
| {meth}`xarray.DataArray.qshow` | `scan.qshow(manager=1)` |
| IPython | `%itool -m 1 scan` or `%watch -m 1 scan` |
| IPython default | `%manager use 1`. Inspect it with `%manager current` and clear it with `%manager clear`. |
