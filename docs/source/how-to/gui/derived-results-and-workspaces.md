# Derived results and workspaces

Suppose you measured the same energy–momentum cut at two temperatures.
The scans cover the same band, but the energy steps differ. You want to
compare the spectra on a common grid and repeat the comparison if you revise
the Fermi level of one scan.

(how-to-gui-keep-source-after-transform)=

## Keeping both measurements

First check that the two scans use the same energy zero, momentum direction and
units. Interpolation changes the sampling. It cannot correct an offset in the
energy calibration.

1. Open both scans in ImageTool Manager. Keep the low temperature scan as the
   reference. In the other ImageTool, choose {menuselection}`Edit --> Interpolate…`.
2. On the {guilabel}`From ImageTool` tab, select the reference window. Select
   just `eV` if only the energy grids differ.
3. Set {guilabel}`Result Placement` to {guilabel}`Open Child Window`.

Look below the second scan in the Manager. The new row contains its intensity
on the reference grid. Compare a peak in the original and interpolated spectra
over their common energy range. A smaller energy step gives more points across
the peak without improving the experimental resolution.

(how-to-gui-update-derived-results)=

(imagetool-manager-refresh)=

## Updating the comparison

Select the interpolated result and open the {guilabel}`Provenance` tab in the
side panel. Turn off {guilabel}`Auto` if you want to inspect a change before
recalculating the result.

(imagetool-manager-derived-data)=

### Which scan will change?

Suppose you now correct the energy calibration in the reference window.
The interpolated spectrum still uses the previous energy grid. This is why
the result can look unchanged and carry a {guilabel}`Stale` badge.

- Read {guilabel}`Inputs used` to find the two scans that produced the
  spectrum on screen.
- Check {guilabel}`Inputs for next update` to see which scan and grid the
  Manager will use when you select {guilabel}`Refresh`.

Refresh the result and compare its energy coordinates with those of the
corrected reference. If you closed the reference window, the Manager can
reuse its last grid. To use a new version of a file on disk, choose
{guilabel}`Reload Data`. If a view would lose its cursor positions, choose
{guilabel}`Open as New` to compare the new data with the old view.

If the result is {guilabel}`Unavailable`, inspect the inputs first. For
example, a scan that lost its `eV` dimension cannot supply the energy grid.
If a file moved, edit the file load in the history and select the new path.
Repeat the calculation after correcting the input.

(how-to-gui-reuse-manager-operations)=

(imagetool-manager-replay-code)=

## Repeating the analysis on another scan

For a third temperature, select the interpolation step in the result's
{guilabel}`Provenance` tab. Right-click the step and choose {guilabel}`Copy`.
Select the third scan and choose {guilabel}`Paste` in its history. Check that
the new scan supplies the intensity and that the reference still supplies
the grid.

If you want to compare two interpolation methods on the *same* scan,
duplicate the scan and its child together. Edit the interpolation in the
copy. The copied child follows the copied scan. Both branches still use
the reference outside the copy.

To reproduce the displayed result in a notebook, choose
{guilabel}`Copy Full Code`. The code uses the recorded inputs. If a source
file has changed and the Manager still holds the original array, the dialog
can supply a `tools.checkpoint(...)` command. Run it in the Manager console
with the variable name you chose. See {ref}`how-to-gui-copy-imagetool-code`.

(how-to-gui-save-manager-workspace)=

(imagetool-manager-workspace)=

## Returning to the comparison later

Add a note to the reference row to record why you chose that grid. Then press
{kbd}`Ctrl+S` in a managed window and save the session as an `.itws` file.
Notes belong to the workspace and leave the measurement metadata unchanged.

When you reopen the workspace, check the interpolated result and its recorded
inputs before you refresh anything. You can inspect the saved comparison even
if a scan file has since changed. Keep the raw files and a record of your
Python environment separately. If a scan came from a watched notebook variable,
{ref}`reconnect the watch <imagetool-manager-reconnect-watches>` after recreating
the variable.

To compare with an earlier run, use
{menuselection}`File --> Add Windows From Workspace…`. To keep an original
workspace readable in an older release, use
{menuselection}`File --> Save Workspace As…` and give the new file a different name.

(how-to-gui-review-workspace-code)=

## Opening a workspace from a colleague

You can inspect saved data while stored code is paused. If a calculation
needs that code, choose {guilabel}`Review and Trust…` in the banner or in
{menuselection}`File --> Workspace Properties`.

Approval covers **every item in the review**, including code unrelated to
the selected result. Check the source of the file and read the listed code.
A digest alone cannot tell you what a serialized model does. If you cannot
verify an item, cancel and leave the code paused. Otherwise, choose
{guilabel}`Trust Workspace and Run Code` and repeat the blocked action.
See {ref}`imagetool-manager-code-trust` for the approval states.

(how-to-gui-reduce-manager-memory)=

## Freeing memory or disk space

**Memory.** After saving, select scans you use infrequently and choose
{guilabel}`Offload to Workspace`. The Dask badge indicates that the window
can read slices on demand. Keep the file available. For a scan you use
frequently, choose {menuselection}`Dask --> Load Into Memory` in ImageTool.

**Disk space.** Deleting windows can leave unused space in the file.
Reopen the workspace and choose {menuselection}`File --> Compact Workspace`
to reclaim it.

(imagetool-manager-workspace-recovery)=

## Recovering an interrupted save

Try opening the workspace normally first. If the latest save is incomplete,
the Manager can open an earlier complete save. Check the most recent change
you remember, then save a copy under a new name.

If HDF5 reports that the file is **still open for writing** after a crash,
a write marker may remain. Close all applications using the file. Make a
copy and work only on the copy.

The [HDF5 tools](https://www.hdfgroup.org/download-hdf5/) include
[`h5clear`](https://support.hdfgroup.org/documentation/hdf5/latest/_h5_t_o_o_l__c_r__u_g.html).
In the folder containing the copy, run the following command with its filename.

```sh
h5clear -s "workspace-copy.itws"
```

This clears the marker. It cannot repair damaged data or recover unsaved
edits. Open the copy and check the restored scans. If it still fails to
open, restore a known good backup.
