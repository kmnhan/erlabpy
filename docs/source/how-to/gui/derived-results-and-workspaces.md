# Derived results and workspaces

(how-to-gui-keep-source-after-transform)=

## Keeping source data during a transformation

1. In a managed ImageTool, choose a transformation from the
   {guilabel}`Edit` menu and set its parameters.
2. Set {guilabel}`Result Placement` to {guilabel}`Open Child Window`.

The Manager adds the result below its source and records the operation.
Choose {guilabel}`Open Top-Level Window` to give the result its own index.
Both placements keep the original data and the link to the input.
See {ref}`imagetool-manager-result-placement`.

(how-to-gui-update-derived-results)=

(imagetool-manager-refresh)=

## Repeating an analysis after an input change

1. Select the result in the Manager and open {guilabel}`Provenance`.
   A {guilabel}`Stale` result still shows the previous calculation.
2. Check {guilabel}`Inputs for next update`. Choose {guilabel}`Refresh` to
   repeat the calculation with those inputs. Enable {guilabel}`Auto`
   to follow future changes automatically.

If the result is {guilabel}`Unavailable`, check for missing inputs or
dimensions that the operation needs. The previous result stays visible
until the update succeeds.

For an analysis tool, click its status badge or update banner and choose
{guilabel}`Update Now`. In ftool, goldtool, and restool, enable
{guilabel}`Refit after update` to repeat the fit on the new data.

(imagetool-manager-derived-data)=

### Updating a result with several inputs

Expand the operation in {guilabel}`Provenance`. {guilabel}`Inputs used`
lists the data that produced the displayed result. Compare this list with
{guilabel}`Inputs for next update` before refreshing. For example, an
interpolation can follow a scan in one window and a grid in another.

- Choose {guilabel}`Refresh` to use the current input arrays. If you
  closed the grid window, the Manager can still use its recorded grid.
- Choose {guilabel}`Reload Data` to read the source files again. If a
  file moved, edit its load step. Enable {guilabel}`Also relink selected
  file loads` to change related paths together.

If an update would reset cursor positions, the Manager lists the affected
views. Choose {guilabel}`Open as New` to keep all current views or
{guilabel}`Replace and Reset View` to reset only the incompatible ones.
If a source file changes during the update, wait for the write to finish
and try again.

(how-to-gui-reuse-manager-operations)=

(imagetool-manager-replay-code)=

## Applying recorded operations to other data

1. Select the result in the Manager and open {guilabel}`Provenance`.
2. Select the steps to reuse, right-click them, and choose {guilabel}`Copy`.
3. Select the target ImageTool and choose {guilabel}`Paste` in its history.

The target must have compatible dimensions, coordinates, and metadata.
When you paste a Python step from another Manager, the target supplies
the primary input. The other inputs keep their recorded sources.

To reproduce the displayed result in Python, choose {guilabel}`Copy Full Code`.
The code uses the recorded inputs and checks file versions when available.
For a disconnected notebook variable, supply the array that produced the
result.

If a file changed and the Manager still has the original array, the dialog
can offer a `tools.checkpoint(...)` command. Choose a distinct variable
name and run the assignment in the Manager console before using the copied
code. To use the new file instead, reload the source and refresh the result.

(how-to-gui-save-manager-workspace)=

(imagetool-manager-workspace)=

## Saving and reopening a workspace

Press {kbd}`Ctrl+S` in the Manager or a managed window to save the session
as an `.itws` file. A workspace keeps the windows, notes, recorded inputs,
analysis history, and figure recipes together. Keep the original measurements
and a record of the Python environment separately.

- To reopen a workspace, choose {menuselection}`File --> Open Workspace…`
  ({kbd}`Ctrl+O`) or drag the file into the Manager.
- To import selected windows into the current session, choose
  {menuselection}`File --> Add Windows From Workspace…`.
- If you still need to open the original workspace in an earlier release,
  choose {menuselection}`File --> Save Workspace As…` and save a copy
  under a different name.

Watched rows reopen disconnected. Recreate the notebook variables and
{ref}`reconnect the watches <imagetool-manager-reconnect-watches>`.

Ordinary saves reuse unchanged data. Removing windows can leave unused
space in the file. To reclaim it, reopen the workspace and choose
{menuselection}`File --> Compact Workspace`.

(imagetool-manager-workspace-recovery)=

### Opening a workspace after an interrupted write

Try opening the workspace normally first. If the latest save was
interrupted, the Manager can open an earlier complete save when one is
available. Check the last changes you made and save a copy under a new name.

If HDF5 still reports that the file is **open for writing** after a crash,
a write marker may remain. The
[HDF5 tools](https://www.hdfgroup.org/download-hdf5/) include
[`h5clear`](https://support.hdfgroup.org/documentation/hdf5/latest/_h5_t_o_o_l__c_r__u_g.html).
It can clear the marker. It cannot repair damaged data or recover unsaved edits.

1. Close all applications using the workspace.
2. Make a copy of the file. Keep the original unchanged.
3. In the folder containing the copy, run the following command with the
   **copy's** file name.

   ```sh
   h5clear -s "workspace-copy.itws"
   ```

4. Open the copy in the Manager and check the restored data. If the file
   still fails to open, restore a known good backup.

(how-to-gui-review-workspace-code)=

## Reviewing stored workspace code

You can inspect saved data while stored code is paused. If a calculation
needs that code, review the workspace first.

1. Choose {guilabel}`Review and Trust…` in the banner or in
   {menuselection}`File --> Workspace Properties`.
2. Verify the source of the file and review **every item** in the list.
   Approval covers the whole list. A digest alone cannot tell you what
   a serialized fit model does. If you cannot verify an item, cancel
   and leave the code paused.
3. If you trust all listed content, choose {guilabel}`Trust Workspace and Run Code`
   and repeat the blocked action.

See {ref}`imagetool-manager-code-trust` for approval states and
{ref}`options-trusted-workspace-folders` for folder settings.

(how-to-gui-reduce-manager-memory)=

## Reducing Manager memory use

1. Save the workspace.
2. Select the ImageTool rows to offload and choose {guilabel}`Offload to Workspace`.

Keep the workspace file available. ImageTool reads slices from it as needed.
To load the array back into memory, choose {menuselection}`Dask --> Load Into Memory`
in ImageTool.
