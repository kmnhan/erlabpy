# Derived results and workspaces

Use these guides to preserve source data, update derived results, reuse operations, and
manage workspaces.

(how-to-gui-keep-source-after-transform)=

## Keeping source data during a transformation

Use a managed child result when an ImageTool transformation must preserve the source
data and record how the result was made.

1. Open the source data in ImageTool Manager.
2. Open the required transformation from the ImageTool {guilabel}`Edit` menu.
3. Enter the transformation parameters.
4. Set {guilabel}`Result Placement` to {guilabel}`Open Child Window`.
5. Open the result and inspect it before continuing the analysis.

The Manager places the result below its source and records the operation. Use
{guilabel}`Copy Code` in the dialog or {guilabel}`Copy Full Code` in the Manager to
reproduce it in Python.

Use {guilabel}`Replace Current` only when replacing the current ImageTool is intended.
See {ref}`imagetool-editing` for the available operations and
{ref}`imagetool-manager-result-placement` for all placement states.

(how-to-gui-update-derived-results)=

(imagetool-manager-refresh)=

## Repeating an analysis after an input change

When a source row changes, select its derived row and check the state badge:

- {guilabel}`Stale` means the recorded operation can be repeated with the current
  source.
- {guilabel}`Unavailable` means the current source no longer satisfies the recorded
  selection or operation.
- {guilabel}`Auto` means automatic updates are enabled and the row is current.

Click the badge or the update banner in the tool window. Choose
{guilabel}`Update Now` to repeat the operation once. To change future behavior, enable
or disable automatic updates and choose {guilabel}`Save`. Saving the preference does
not update the current result.

For ftool, goldtool, or restool, enable {guilabel}`Refit after update` only when the same
fit model and settings remain valid for the changed input. Inspect the repeated fit
before using its parameters.

(imagetool-manager-derived-data)=

### Updating a result with several inputs

For an interpolation from another ImageTool, the history records the scan and
target grid used for the displayed result. You can edit the interpolation method
after a later step such as Transpose. The Manager repeats that step and keeps the
input windows and Auto setting for the next update.
To edit a calculation owned by a live input window, select that window in the
Manager and edit its history there. If a source-linked input is stale, refreshing
the interpolation updates that input first.

Use {guilabel}`Duplicate` to try a change on a copy. Duplicating a scan and its
child interpolation makes the copy follow the copied scan. It still follows
the original target grid if that grid is outside the copied branch. Both
interpolations retain the calculation that produced their displayed data.

After reopening a saved interpolation, use {guilabel}`Copy Full Code` to reproduce
its recorded values and calculation settings. If two steps use the same
recorded input, the code loads it once. Each step can still apply its own
selection. The Manager can verify a file if the workspace recorded its version.

If the file changes during a reload or a batch edit, the Manager cancels the
update and keeps the previous results. Wait until the file has finished
saving. Then repeat the update.

Reloading a result can also update its inputs. For example, the target grid
of an interpolation can stay the same while a recalibrated scan loses some of
its original axis values. If an affected ImageTool cannot keep its cursor
positions, the Manager identifies the affected views before replacing data.
Choose {guilabel}`Open as New` to inspect the result and keep the original
windows unchanged. Choose {guilabel}`Replace and Reset View` to update the
windows and reset only the incompatible views. {guilabel}`Cancel` discards
the update.

For a concatenation, choose {guilabel}`Refresh` to use the current source
arrays without reading the files again. If you closed a file window,
{guilabel}`Reload Data` can read its recorded file for this result. Other
results that used the closed window keep their original data.

To reload a concatenation or console expression made from several ImageTools:

1. Confirm whether the badge is {guilabel}`Changed` or {guilabel}`Missing`.
2. Check whether a closed input has recorded data or an available source file.
3. Choose {guilabel}`Reload Data`.
4. Inspect the recomputed result and its input list.

If a recorded file moved, edit the file-load step and enable
{guilabel}`Also relink selected file loads` to update related inputs together. Only
replay console expressions from workspaces you trust.

Use {ref}`how-to-gui-reuse-manager-operations` when the recorded steps must be applied
to a different open dataset.

(how-to-gui-reuse-manager-operations)=

(imagetool-manager-replay-code)=

## Applying recorded operations to other data

1. Select the derived ImageTool row whose operation sequence must be reused.
2. In the side panel, inspect the recorded inputs and steps.
3. Right-click the step list and copy the required steps.
4. Select the target ImageTool row.
5. Choose {guilabel}`Paste` and inspect the generated result.

Use {guilabel}`Reorder Steps…` before copying when the recorded order must change. A
step can be reused only when the target data contains compatible dimensions,
coordinates, and metadata.

When you paste a Python step from another Manager, the selected ImageTool
supplies the primary input. Other inputs keep their recorded sources. For
example, if the step subtracts a reference scan from a sample, paste it
onto the new sample. Check the reference file in the step list.

To continue in Python, copy the selected steps or choose {guilabel}`Copy Full Code`.
Inspect file paths, variable names, and operation parameters before running the code.
For a connected watch, the code can use the current notebook variable.
After disconnection, supply the array that originally produced the result.
For a file with a recorded version, the copied Python checks that version
before it reads the data. To use a changed file, choose {guilabel}`Reload Data`
on the source and {guilabel}`Refresh` on the result.

To reproduce the old result, use the saved array if the Manager still has
an independent copy. When {guilabel}`Copy Full Code` asks for a notebook
variable, enter a distinct Python name. In the Manager console, assign the
result of the `tools.checkpoint(...)` call shown in the dialog to that name
before you run the copied code.

(how-to-gui-save-manager-workspace)=

(imagetool-manager-workspace)=

## Saving and reopening a workspace

1. In Manager or any managed child window, press {kbd}`Ctrl+S`.
2. Choose a `.itws` path and save the workspace.
3. Confirm the active path with {menuselection}`File --> Workspace Properties`.

The workspace stores managed windows, their state, row notes, recorded input data,
analysis history, derived relationships, and Figure Composer recipes. Row notes remain
workspace metadata and do not modify the
underlying {class}`DataArray <xarray.DataArray>` attributes.

Reloading data and refreshing derived results retain the exact historical inputs
needed by saved analyses. Superseded refresh arrays are released when no analysis
needs them. Recorded operations and their restore checkpoints remain available.
Identical arrays saved together share storage while keeping separate window and
revision metadata.
Older workspaces keep their existing checkpoints when the Manager cannot
identify the inputs for Refresh.

```{versionchanged} 3.31.0
Saving a workspace writes the new file format. If you need to reopen the
original in an earlier release, choose {menuselection}`File --> Save Workspace As…`
and give the copy a different name.
```

To reclaim space from obsolete saved data, reopen the workspace and choose
{menuselection}`File --> Compact Workspace`. Ordinary saves reuse unchanged data;
they do not rewrite the complete file to remove unused space.

{menuselection}`File --> Save Workspace As…` creates an independent workspace.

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

After a crash or forced quit, a workspace can retain a marker that says a write is
in progress. The file may also be incomplete or damaged. Manager does not clear
this marker automatically.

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
6. Repeat the blocked action, such as {guilabel}`Reload Data` or a Figure Composer
   render.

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

1. Save the current Manager session as a workspace.
2. Select the ImageTool rows whose data can be read from the workspace on demand.
3. Choose {guilabel}`Offload to Workspace`.
4. Confirm that the rows show the Dask badge and that their ImageTools still display
   the required slices.

Offloaded data uses less memory but responds more slowly because slices are read from
the workspace file. Keep the workspace file available at its saved path.

To restore selected data to memory, use {menuselection}`Dask --> Load Into Memory` in
ImageTool.
