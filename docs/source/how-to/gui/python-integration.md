# Python integration

You can use ImageTool to locate a peak and reproduce the selection
in a notebook. If the scan is already in the Manager, you can also
{ref}`retrieve the array <how-to-gui-copy-manager-data-to-python>` or
{ref}`keep a variable synchronized <how-to-gui-watch-notebook-variables>`.

(how-to-gui-open-data-in-imagetool)=

## Opening a scan

Start with an {class}`xarray.DataArray` with dimensions `kx`, `ky` and
`eV`. Here we use {func}`~erlab.io.exampledata.generate_data` to simulate
a scan and open it with {func}`erlab.interactive.itool`.

```python
import erlab.interactive as eri
from erlab.io.exampledata import generate_data

scan = generate_data(shape=(101, 101, 181), krange=0.6, noise=False)
eri.itool(scan)
```

In a standalone window, the cell can wait until you close the window.
To continue working with the window open, start the Manager and use
`eri.itool(scan, manager=True)`. If several Managers are running,
{ref}`select one <how-to-gui-select-manager-instance>` first.

(how-to-gui-copy-imagetool-code)=

(imagetool-round-trip)=

## Repeating the selection in Python

Display the $k_x$–$k_y$ map and set the energy cursor to $E-E_F=0$.
Right-click the map and choose {guilabel}`Copy selection code`. Paste
the text starting with the dot after `scan` to select the same energy
channel with {meth}`~xarray.DataArray.qsel`.

```python
fermi_map = scan.qsel(eV=0.0)
```

Set $k_y$ to $0.30$ Å$^{-1}$ and find the two peaks in the $k_x$ profile.
Move the energy cursor to $-0.108$ eV. The peaks move closer together.
Right-click the profile and copy the selection again. This time you get
a momentum distribution curve (MDC).

```python
mdc = scan.qsel(ky=0.3, eV=-0.108)
```

The peaks are now near $k_x = \pm 0.48$ Å$^{-1}$. To follow one peak
over a range of energies, {doc}`fit a series of MDCs <curve-fitting>`.

Try widening the energy bin to five channels. The copied selection now
includes `eV_width=0.015` because the channels are 3 meV apart. Hold
{kbd}`Alt` when you copy to include a crop to the visible range.

These expressions assume that `scan` already contains the data shown in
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
