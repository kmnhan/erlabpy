# Python integration

You can use ImageTool to find a cut through a band and keep the selection
in your notebook. Decide what you need from the window. You can copy the
selection as code, retrieve the array once or keep a notebook variable
synchronized with the Manager.

(how-to-gui-open-data-in-imagetool)=

## Opening a scan

Suppose `scan` is an {class}`xarray.DataArray` with dimensions `kx`, `ky`
and `eV`. Open it with {func}`erlab.interactive.itool`.

```python
import erlab.interactive as eri

eri.itool(scan)
```

In a standalone window, the cell can wait until you close the window.
To continue working with the window open, start the Manager and use
`eri.itool(scan, manager=True)`. If several Managers are running,
{ref}`select one <how-to-gui-select-manager-instance>` first.

(how-to-gui-copy-imagetool-code)=

(imagetool-round-trip)=

## Repeating the selection in Python

Display the $k_x$–$k_y$ map and move the cursor to the Fermi level.
Right-click the map and choose {guilabel}`Copy selection code`. If the
text starts with a dot, paste it after the variable name. For a single
energy channel at $E-E_F=0$, the result can look like this.

```python
fermi_map = scan.qsel(eV=0.0)
```

Now widen the energy bin and copy the selection again. Check which
energy interval the expression averages. Hold {kbd}`Alt` when you copy
to include a crop to the visible range.

This expression assumes that `scan` already contains the data shown in
the window. If you first converted emission angles to momentum, choose
{guilabel}`Copy Full Code` on the converted result in the Manager to get
the preceding steps. Check the input names and paths before you run them.
See {ref}`workflow-bridge-operations` for the corresponding Python calls.

(how-to-gui-copy-manager-data-to-python)=

(imagetool-manager-fetch)=

## Retrieving the array once

If the scan is already open in the Manager, use
{func}`fetch <erlab.interactive.imagetool.manager.fetch>` with its row
index. For row `0`, run the following in a notebook or script.

```python
from erlab.interactive.imagetool.manager import fetch

scan = fetch(0)
```

This retrieves the array with its accepted filters. It includes the other
energies even if the window shows only one map. If the result is `None`,
check the row index and the selected Manager.

(how-to-gui-watch-notebook-variables)=

(working-with-notebooks)=
(imagetool-manager-watching)=

## Following changes in a notebook

If you are still refining the momentum conversion, start a watch on the
converted array. In IPython or Jupyter, run these commands.

```ipython
%load_ext erlab.interactive
%watch scan
```

After you assign a new {class}`xarray.DataArray` to `scan`, the Manager
updates the row when the cell finishes. Compatible edits in ImageTool
also update `scan`. Keep the raw data in a separate variable.

Run `%watch -d scan` to stop synchronization and keep the row. If you
delete `scan` or assign a different type of object to it, the row also
becomes independent.

(imagetool-manager-reconnect-watches)=

### After a kernel restart

Open the saved workspace and run the cells that recreate `scan`. Load
the extension again, then run `%watch --restore`. The Manager matches
rows by variable name. A missing array stays disconnected. Resolve
duplicate names before reconnecting.

In a script without IPython, use
{func}`watch <erlab.interactive.imagetool.manager.watch>` with the
namespace that contains the variable.

```python
from erlab.interactive.imagetool.manager import watch

watch("scan", namespace=globals(), poll_interval_s=0.5)
```

Call {func}`shutdown <erlab.interactive.imagetool.manager.shutdown>`
before the application exits.

(how-to-gui-transfer-data-between-notebooks)=

## Moving a result to another notebook

To keep a copy after the Manager closes, select the rows and choose
{menuselection}`File --> Store with IPython`. In a notebook running under
the same user account and IPython profile, restore the name you chose.

```ipython
%store -r scan
```

If the notebooks use different profiles, {ref}`save an HDF5 file
<how-to-gui-export-data-from-imagetool>` and open it with
{func}`xarray.load_dataarray`.

```python
import xarray as xr

scan = xr.load_dataarray("scan.h5", engine="h5netcdf")
```

(how-to-gui-select-manager-instance)=

(imagetool-manager-multiple-instances)=

## Choosing a Manager

Check the {class}`Manager registry
<erlab.interactive.imagetool.manager.ImageToolManagerRegistry>` for
the index of the window that holds your analysis.

```python
import erlab.interactive.imagetool.manager as itm

itm.managers
```

For example, to send `scan` to Manager `1`, use
`itm.managers[1].show(scan)`. To retrieve row `0` from that window, use
`itm.managers[1].fetch(0)`. See {ref}`imagetool-manager-selection` for
setting a default.

(how-to-gui-load-imagetool-magic)=

(imagetool-ipython)=

## Loading the commands in VS Code

To make `%itool` and `%watch` available when the VS Code Jupyter extension
starts a kernel, add `jupyter.runStartupCommands` to `settings.json`.
If you already have startup commands, append this one to the list.

```json
{
    "jupyter.runStartupCommands": ["%load_ext erlab.interactive"]
}
```

Restart the kernel and check that `%itool --help` lists the options.
