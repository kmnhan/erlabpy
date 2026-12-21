# Python integration

Use {func}`erlab.interactive.itool` to open an array,
{ref}`fetch <imagetool-manager-fetch>` to retrieve one, or
{ref}`%watch <how-to-gui-watch-notebook-variables>` to keep a variable
and a window synchronized. See {doc}`../../explanation/python-and-gui-workflows`
for choosing between Python and the GUI.

(how-to-gui-open-data-in-imagetool)=

## Opening Python data in ImageTool

Pass a {class}`xarray.DataArray` from your current Python session.

```python
import erlab.interactive as eri

eri.itool(data)
```

To open the array in a running Manager, use `eri.itool(data, manager=True)`.
For synchronized cursors and bins, {ref}`open several arrays together
<how-to-gui-compare-linked-data>`. See {ref}`imagetool-entry-points` for other
ways to open ImageTool.

(how-to-gui-load-imagetool-magic)=

(imagetool-ipython)=

## Loading ImageTool commands when a VS Code notebook starts

To make `%itool` and `%watch` available when the VS Code Jupyter extension
starts a kernel, add `jupyter.runStartupCommands` to `settings.json`.
If you already have startup commands, append this one to the list.

```json
{
    "jupyter.runStartupCommands": ["%load_ext erlab.interactive"]
}
```

Restart the kernel and check that `%itool --help` lists the options.

(how-to-gui-copy-imagetool-code)=

(imagetool-round-trip)=

## Continuing an ImageTool operation in Python

To repeat a selection, right-click the plot and choose
{guilabel}`Copy selection code`. If the text starts with a dot, paste it
after the array name in Python. For a watched variable, ImageTool
includes the name. Hold {kbd}`Alt` while the menu is open to include
a crop to the visible range.

For a transformation, use {guilabel}`Copy Code` in its dialog.
To include the recorded inputs and preceding operations, select the
result in the Manager and choose {guilabel}`Copy Full Code`.
See {ref}`workflow-bridge-operations` for the corresponding Python calls.

(how-to-gui-watch-notebook-variables)=

(working-with-notebooks)=
(imagetool-manager-watching)=

## Synchronizing a notebook variable with ImageTool

In IPython or Jupyter, load the extension and start a watch.

```ipython
%load_ext erlab.interactive
%watch my_data
```

The Manager creates or reconnects an ImageTool row labeled `my_data`. Reassigning a
{class}`DataArray <xarray.DataArray>` to `my_data` updates the row after the notebook
cell finishes. Compatible ImageTool edits update the notebook variable.

Run `%watch my_data` again to force a refresh. Use `%watch -d my_data`
to stop synchronization and keep the row, or `%watch -x my_data` to
close the row too. Deleting the variable or assigning a different type
of object ends the watch and keeps the row. See
{ref}`imagetool-manager-notebook-synchronization` for all `%watch` forms.

(imagetool-manager-reconnect-watches)=

### Reconnecting variables after restarting

1. Open the saved Manager workspace.
2. Run the notebook cells that recreate the watched
   {class}`DataArray <xarray.DataArray>` variables.
3. Reconnect all matching names with the following command.

   ```ipython
   %watch --restore
   ```

The workspace stores the variable names. A row stays disconnected if the
variable is missing or is no longer a {class}`xarray.DataArray`. Resolve
duplicate names before reconnecting. When sharing a workflow, include
both the notebook and the `.itws` workspace.

### Using a non-IPython environment

Pass the namespace that contains the variable to
{func}`watch <erlab.interactive.imagetool.manager.watch>`.

```python
from erlab.interactive.imagetool.manager import watch

watch("my_data", namespace=globals(), poll_interval_s=0.5)
```

Use `watch("my_data", stop=True)` to stop one watch, `watch(stop_all=True)`
to stop all watches, or `watch(restore=True)` to reconnect rows from the
open workspace. Call {func}`shutdown <erlab.interactive.imagetool.manager.shutdown>`
before the application exits.

(how-to-gui-copy-manager-data-to-python)=

(imagetool-manager-fetch)=

## Copying Manager data into Python

Pass the ImageTool row index to
{func}`fetch <erlab.interactive.imagetool.manager.fetch>`.

```python
from erlab.interactive.imagetool.manager import fetch

data = fetch(0)
```

This retrieves the full array with its applied filters. When Python and
the Manager run in the same process, the values can be read-only. Use
`data = data.copy(deep=True)` before editing them in place.

If `fetch` returns `None`, check the row index. If several Managers are
running, {ref}`select the target Manager <how-to-gui-select-manager-instance>`.

(how-to-gui-transfer-data-between-notebooks)=

## Transferring Manager data between notebooks

1. Select the ImageTool rows in the Manager and choose
   {menuselection}`File --> Store with IPython`.
2. In a notebook running under the same user account and IPython
   profile, restore the variable by name.

   ```ipython
   %store -r my_data
   ```

The restored array is independent of the Manager row. To keep changes
synchronized, use {ref}`%watch <how-to-gui-watch-notebook-variables>`.

For different IPython profiles, {ref}`save an HDF5 file
<how-to-gui-export-data-from-imagetool>` and open it with
{func}`xarray.load_dataarray`.

```python
import xarray as xr

my_data = xr.load_dataarray("my-data.h5", engine="h5netcdf")
```

(how-to-gui-select-manager-instance)=

(imagetool-manager-multiple-instances)=

## Sending data to a specific Manager window

Check the {class}`Manager registry
<erlab.interactive.imagetool.manager.ImageToolManagerRegistry>` for
the index of the window that holds your analysis.

```python
import erlab.interactive.imagetool.manager as itm

itm.managers
```

For example, to send `data` to Manager `1`, use
`itm.managers[1].show(data)`. To retrieve row `0` from that window, use
`itm.managers[1].fetch(0)`. See {ref}`imagetool-manager-selection` for
setting a default.
