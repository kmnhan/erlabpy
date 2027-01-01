# Derived results and workspaces

Use these guides to preserve source data, update derived results, reuse operations, and
manage workspaces.

(how-to-gui-keep-source-after-transform)=

## Keeping source data during a transformation

1. In a managed ImageTool, choose a transformation from the
   {guilabel}`Edit` menu and set its parameters.
2. Set {guilabel}`Result Placement` to {guilabel}`Open Child Window`.

The Manager adds the result below its source and records the operation.
Choose {guilabel}`Open Top-Level Window` to give the result its own index.
Both placements keep the original data and the link to the input.
See {ref}`imagetool-editing` for the available operations and
{ref}`imagetool-manager-result-placement` for all placement states.

(how-to-gui-update-derived-results)=

(imagetool-manager-refresh)=

## Repeating an analysis after an input change

1. Select the result in the Manager and open {guilabel}`Provenance`.
   A {guilabel}`Stale` result still shows the previous calculation.
2. Check which input changed. Choose {guilabel}`Update` to repeat
   the calculation with the current data in the Manager.
3. To follow later changes automatically, select the checkbox below
   the steps.

If the result is {guilabel}`Unavailable`, check for missing inputs or
dimensions that the operation needs. The previous result stays visible
until the update succeeds.

For an analysis tool, click its status badge or update banner and choose
{guilabel}`Update Now`.
For ftool, goldtool, or restool, enable {guilabel}`Refit after update` only when the same
fit model and settings remain valid for the changed input. Inspect the repeated fit
before using its parameters.

(imagetool-manager-derived-data)=

### Updating a result with several inputs

Check the sources at the top of {guilabel}`Provenance`. For example, an
interpolation can follow a scan in one window and a grid in another.
Expand an input to see how the Manager obtained the data used in the
displayed result.

- Choose {guilabel}`Update` to use the current input arrays. If you
  closed the grid window, the Manager can still use its recorded grid.
- Choose {guilabel}`Reload from disk…` to read the source files again.
  Check the list of files and affected windows. If a file moved, edit
  its load step. Enable {guilabel}`Also relink selected file loads`
  to change related paths together.

When you reload several results that share a calculation, the Manager
updates them together. If you cancel a fit, the group keeps its previous
values. Independent groups can finish separately.

If an update would reset cursor positions, the Manager lists the affected
views. Choose {guilabel}`Open as New` to keep all current views or
{guilabel}`Replace and Reset View` to reset only the incompatible ones.
If a source file changes during the update, wait for the write to finish
and try again.

Use {ref}`how-to-gui-reuse-manager-operations` when the recorded steps must be applied
to a different open dataset.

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
code. To use the new file instead, reload the source and update the result.

(how-to-gui-save-manager-workspace)=

(imagetool-manager-workspace)=

## Saving and reopening a workspace

Press {kbd}`Ctrl+S` in the Manager or a managed window to save the session
as an `.itws` file.

The workspace stores managed windows, their state, row notes, recorded input data,
analysis history, derived relationships, and Figure Composer recipes. Row notes remain
workspace metadata and do not modify the
underlying {class}`DataArray <xarray.DataArray>` attributes.

To reclaim space from obsolete saved data, reopen the workspace and choose
{menuselection}`File --> Compact Workspace`. Ordinary saves reuse unchanged data;
they do not rewrite the complete file to remove unused space.

{menuselection}`File --> Save Workspace As…` creates an independent workspace.
Use a different filename to keep the original available to earlier releases.

:::{important}
Keep the original measurement files and record the software environment separately. A
workspace restores the Manager session. It does not reproduce a notebook kernel or
install the packages used by the analysis.
:::

To reopen the session, choose {menuselection}`File --> Open Workspace…`, press
{kbd}`Ctrl+O`, or drag the `.itws` file into Manager. Inspect the restored windows and
derived rows before continuing work.

Use {menuselection}`File --> Add Windows From Workspace…` when selected windows from
another workspace must be added without replacing the current session.

Watched notebook rows reopen disconnected. Recreate their variables and follow
{ref}`imagetool-manager-reconnect-watches` to reconnect them.

(imagetool-manager-workspace-recovery)=

### Opening a workspace after an interrupted write

Try opening the workspace normally first. If the latest save was
interrupted, the Manager can open an earlier complete save when one is
available. If the Manager opens an earlier save, check your latest changes.
Use {guilabel}`Save As` to keep the recovered session in a separate file.
The original file may still contain newer data.

If HDF5 still reports that the file is **open for writing** after a crash,
a write marker may remain.

The [HDF5 `h5clear` utility](https://support.hdfgroup.org/documentation/hdf5/latest/_h5_t_o_o_l__c_r__u_g.html)
can clear this marker so you can inspect the file. HDF5 is the file format used by
`.itws` workspaces. `h5clear` does not repair damaged data or restore unsaved changes.

1. Close all applications that may have the workspace open.
2. Duplicate the workspace and keep the original unchanged. Use a distinct name,
   such as `workspace-copy.itws`, for the copy.
3. If `h5clear` is not available, install the HDF5 tools from the
   [HDF Group download page](https://www.hdfgroup.org/download-hdf5/).
   On macOS, if you already use Homebrew, you can instead install its
   [HDF5 package](https://formulae.brew.sh/formula/hdf5) with `brew install hdf5`.
4. Open a terminal and use `cd` to enter the folder that contains the copy. Then run
   the following command, with the name of your copied file:

   ```sh
   h5clear -s "workspace-copy.itws"
   ```

5. Open the copied file in Manager and inspect the restored windows and data before
   continuing work. If it still does not open, restore a known good backup.

(how-to-gui-review-workspace-code)=

## Reviewing stored workspace code

Use this procedure when Manager shows the warning that stored executable content is
paused.

1. Confirm who created the `.itws` file and how you received it.
2. Select {guilabel}`Review and Trust…` in the warning banner. You can also open
   {menuselection}`File --> Workspace Properties` and select
   {guilabel}`Review and Trust…` there.
3. Inspect every item in the review details. The approval applies to the complete
   workspace code listing, not only to the operation that was blocked.
4. If a serialized fitting payload shows only a digest and you cannot verify its
   source, cancel the review.
5. If you accept all listed content, select
   {guilabel}`Trust Workspace and Run Code`.
6. Repeat the blocked action, such as {guilabel}`Reload from disk…` or a
   Figure Composer render.

If you cancel, data and other non-executable workspace state remain available. Manager
keeps stored code paused.

After a successful save, an unchanged approved workspace normally opens without another
review on the same computer. If its executable content no longer matches the stored
approval, review the workspace again.

{ref}`Stored code <imagetool-manager-code-trust>` lists the content that Manager can
keep paused. Use the {ref}`Security settings <options-trusted-workspace-folders>` only
for a controlled analysis folder.

(how-to-gui-reduce-manager-memory)=

## Reducing Manager memory use

1. Save the workspace.
2. Select the ImageTool rows to offload and choose {guilabel}`Offload to Workspace`.

Keep the workspace file available. ImageTool reads slices from it as needed.
To load the array back into memory, choose {menuselection}`Dask --> Load Into Memory`
in ImageTool.
