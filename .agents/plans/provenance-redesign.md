# ImageTool provenance redesign

A user with a stale result needs to know which inputs produced the data on
screen, which inputs Update will use, and which windows it may change.
The Manager must show these answers even after a workspace is reopened. A
contributor should be able to add an ordinary calculation without deciding
those rules again.

**Status.** [Phase 58](#58-input-identity-and-replay-correctness) completed
the first migration of the supported Manager workflows. Independent review
of [PR #682](https://github.com/kmnhan/erlabpy/pull/682) at `bea13844e`
found differences between the recorded calculation, the exported Python
and the arrays retained by the Manager. The [six follow-up phases](#native-graph-ownership)
address these differences. A second review at `b2bef41bd` found six
remaining failures when a script consumes graph data, a reader changes
inputs or a batch fails. All six changes are in place. The
[mixed workflow results](#mixed-workflow-results) and
[ownership rules](#ownership-after-migration) supersede the earlier
migration notes.
Use the [workflow evidence](#workflow-coverage), the
[developer guide](../../docs/source/contributing/imagetool-transforms.md)
and the [new performance measurements](#measurements-for-the-six-follow-up-phases).
The [milestones](#milestones) record the changes and checks at each step.
[Display saves](#60-display-saves) reuse the saved calculation and its
data when only the window layout changes. [Graph ownership and workspace
recovery](#61-graph-ownership-and-workspace-recovery) defines when this
reuse is safe. [Tool calculations and workspace integrity](#62-tool-calculations-and-workspace-integrity)
covers the interactions found in the review at `29a89a744`.
[Editing and recovering calculations](#63-editing-and-recovering-calculations)
defines which actions can change a tool result and how to test that boundary.
[Section 64](#64-enforcing-graph-ownership) covers publication, Undo and
recovery. [Section 65](#65-calculations-independent-of-editors) supersedes
its assumptions about editor inputs, background jobs and saved fit reports.
[Section 66](#66-graph-owned-execution-and-atomic-publication) makes the
complete command the unit of publication, including when a worker runs.
[Section 67](#67-execution-isolation-and-atomic-publication) separates
calculation settings from the Manager process and defers publication
until Reload has resolved every destination.
[Section 68](#68-enforced-publication-and-execution-boundaries) covers
the first observable change, independent branches, custom models, registered
loaders and concurrent deferred work.
[Section 71](#71-local-native-calculations) supersedes the earlier xarray
settings policy. The graph runs native operations locally.
[Section 72](#72-edge-correction-and-mixed-replay) defines how to publish
edge corrections and which uses of approved fit objects can run locally.
[Section 73](#73-inputs-and-approval-across-workflows) keeps the inputs
of a replaced calculation and the approval of unchanged code.
[Section 75](#75-dependency-ownership-from-the-first-load) registers
dependencies before opening a window. [Section 76](#76-freshness-before-first-use)
defines when a result needs an update, including before its first read.
[Section 77](#77-accepted-results-and-window-layout) separates a change
to the accepted array's layout from accepting a new calculation.
[Section 78](#78-graph-ownership-and-editable-imagetool-history) covers
incoming scans and editable history. [Section 79](#79-graph-ownership-at-publication)
defines how the graph enforces those rules when it publishes a change.
[Section 80](#80-graph-ownership-from-request-to-installation) extends that
boundary to the original request, the arrays read by calculations and the
values installed in the windows.
[Section 81](#81-single-ownership-of-calculation-semantics) removes the
remaining differences between equivalent workflows.

**Workspace compatibility runs in one direction.** The current Manager
must open workspaces from supported releases and reopen its own saves.
Older versions do not have to open workspaces saved by newer versions.
Files from development builds have no compatibility guarantee.

**Scope.** A graph application records the revisions used to produce a
result. A recipe selects inputs for the next update. For example, changing
the target grid of Interpolate with Auto off leaves the displayed values
and Copy Full Code on the original grid. Refresh uses the new grid.
Moving the result in the tree does not choose either grid.

## Native inputs to scripts

Python can consume a native result at a particular revision. In the Manager,
the script names that revision. A portable file contains the selected
revisions and their ancestors in a single table. The script owns the Python
that the user supplied. The graph owns every native step, including the
original file version. An alias names an input and a live binding controls
its next update. Neither can change the recorded calculation.

### Implementation and checks

1. **Tests and isolated snapshots.** Reproduce the failures before changing
   each path. Mutate a returned loader argument and an operation in a saved
   document. Check the accepted result, exported history and next recipe.
   Isolate mutable settings once per snapshot. Keep scientific buffers shared.
2. **Input identity.** Bind scripts to native revision IDs. Keep a separate
   resolved revision when the input has a selection. Use the recorded edges
   for labels, dependencies, code review and extension discovery. Reserve
   the public description of a step for readers that need that interface.
3. **Replay and export.** Compile all referenced roots in the same replay
   graph. Keep each ordered slot and one calculation per shared revision.
   After nine self-additions and a Python step, find the file through ten
   distinct native revisions. Check file versions in mixed Python, rebuild
   a stored script twice and verify both portable and clipboard export.
4. **Publication.** Keep all installations reversible through the last
   approval and file check. Commit the affected references together. Then
   notify observers and run Auto. Inject a failure during installation,
   manifest finalization and UI refresh. Repeat with a batch of scripts,
   a batch of native steps and a mixed batch. Check retry in each case.
5. **Reader lifetime.** Replace the retained input set of each owner when
   its new binding takes effect. A rejected update must keep the old inputs.
   Six scan changes and a hundred repeated updates must each leave only the
   current scan and result when the last independent reader releases its
   old data. Check a second reader, closed inputs and lazy workspace restore.
6. **File consistency and retirement.** Compare each new read with the
   version already accepted for that path in the command. Reject a batch
   if the file changes between reads. Preserve independent selections and
   explicit historical pins. Remove redundant projections and global reader
   cleanup from routine updates. Repeat the released workspace and mixed
   workflow checks under both Qt bindings and measure the affected work.

Keep readers for released workspaces and clipboards, the public tool API,
stored Python and its approval records. Keep a checkpoint when a released
file cannot identify the original calculation. Update schema 8 and clipboard
version 4 directly. No intermediate development format requires a reader.

### Mixed workflow results

The graph records each accepted calculation once. Two arguments can refer
to the same revision ID. The Manager presents a description to the step editor
only when the editor requests it. Replay, export and code approval follow
the recorded inputs. A paste between Managers rebinds the primary input
and retains the other recorded inputs. After a standalone result is opened,
later operations retain the earlier calculations even if only the final
array is available. The workspace can reopen this history without reading
the original data. A detached copy owns its selection settings. When a
document host approves a reload, the Python step uses the new file revision
and applies the recorded selection once.

The [history tests](../../tests/interactive/imagetool/manager/provenance/test_restore_transforms.py)
execute the copied code and compare it with the displayed values. The
[batch tests](../../tests/interactive/imagetool/manager/provenance/test_operation_editing.py)
check rollback, retry, file changes and the state seen by observers.
The [graph tests](../../tests/test_provenance_graph.py) change the settings
in a returned snapshot and check that the original calculation is intact.

Two local checks used a 12 by 16 scan and PyQt6 on an Apple M1 Pro.

- After 100 replacements of a scan followed by an update of its result
  and reader, `b2bef41bd` retained 202 arrays. The same workflow now retains
  two. All 200 superseded arrays were released. The
  [reader test](../../tests/interactive/imagetool/manager/test_mainwindow.py)
  checks the release after each change.
- Starting with `scan + 1`, each stage doubled the previous result in Python
  and added it to the previous result in the graph. At 10, 20 and 30 stages
  the portable history had 22, 42 and 62 revisions. Its JSON occupied
  14,609, 28,479 and 42,349 bytes. Each stage contributed one Python step.
  No step contained a second table. The copied code reproduced all three
  results.

The graph benchmark still visited five entries and evaluated four operations
for both 1,000 and 10,000 entries. The array benchmark read no signal data
to capture metadata for either the 64 MiB or the 32 GiB source. Reading the
requested plane took four signal chunks in each case.

## Native graph ownership

The graph owns each accepted native calculation. History, editing and Python
export read the displayed revision and follow its recorded operands. Refresh
and Reload read the live recipe. A checkpoint supplies values. The Manager
tree owns window placement. A portable document can outlive the Manager
without retaining a reference to a window or an open workspace.

### Implementation sequence

1. **Regression tests and numerical correctness.** Reproduce each finding
   before changing its implementation. Use one typed representation of
   numerical array literals for saved calculations and copied Python.
   Preserve the data and coordinate dtypes, including timestamp units.
   Promote integer values before normalization can overflow.
2. **Portable recorded history.** Share the graph document's calculation
   and revision records. Export the selected roots and their exact ancestors
   once. Preserve ordered slots, settings, names and verified file origins.
   Use this representation for standalone windows, detached previews, full
   and selected Python, and clipboard version 4. Offer a named checkpoint
   when the original file has changed and independent data are available.
3. **Native history consumers.** Read history rows and edit targets from
   revision IDs. Keep labels and aliases as presentation metadata. Record
   selections once on the path from raw input to selected values. Retire
   native script projections, history comparisons and recursive expansion
   as their consumers move to the graph. Preserve the released public API.
4. **Checkpoint lifetime.** Use one graph decision for runtime retention
   and workspace writes. Keep the current roles, independent origins,
   accepted results that need exact storage, and the inputs of actual
   readers. Release replayable intermediate values after the last reader.
   On Refresh, advance earlier steps to the accepted inputs while preserving
   shared producer identity, pending edits and explicit pins.
5. **Publication.** Stage affected entries, dependencies, stale transitions
   and Manager changes together. Complete fallible installation with rollback
   before issuing notifications and scheduling Auto. Apply the same rule to
   accepted filters, adopted values and mixed batches. Bound the work by the
   affected entries.
6. **Workspace format and cleanup.** Write schema 8. Save native history
   and bindings once, and use the checkpoint index for lazy reads and
   compaction. Keep parent and order in the Manager tree. Read released
   workspace, standalone and clipboard records at their import boundaries.
   Do not migrate intermediate development formats. Preserve opaque scripts,
   code approval, unavailable inputs and tool results whose original
   calculation cannot be established. Migrate parent-controlled actions
   only where their actual inputs are known.

### Acceptance cases

| Action | Required evidence |
| --- | --- |
| Select samples 400 ns after each whole second | The displayed first row, executed Python and Refresh after reopen all give `[1, 3, 5, 7]`. |
| Normalize signed 16-bit values −30000, 0 and 30000 | Min–max normalization gives 0, 0.5 and 1. |
| Add offset grids under outer alignment | Both Python exports retain the four coordinates under inner alignment. |
| Replace a file after export | Python verifies the version. A new copy can use independently retained original values. |
| Add a shared array to itself nine times | Store nine additions. Check both slots of each addition and execute the Python. |
| Add one in place eight times | Keep the original and final arrays. Revert and editing still work. |
| Replace a scan, refresh and extend its calculation six times | Release the six superseded scans unless another reader needs them. |
| Open a clean workspace | Read the staging group. Request write access only if an interrupted save left entries to remove. |
| Save a note on a schema 7 scan and its slice | Check that each window and its graph revision share the unchanged HDF5 datasets for the signal and coordinates. Do not read the signal or calculate a checksum for a note. Reopen both and check the data. |
| Fail installation or a notification | Check the windows, graph, store, follower state and subsequent retry together. |

Repeat the released and mixed workspace cases, including partial imports,
duplicate and hidden rows, approved code and closed inputs. Check the first
save after migration even when it reuses immutable array objects. Measure
retained buffers, serialized records, update latency and unrelated reads
against the [performance criteria](#performance-and-large-workspaces).

### Follow-up results

1. The regression cases reproduced signed overflow, timestamp loss, the
   difference between detached and Manager Python, an unchecked file read,
   repeated operands, extra checkpoints, old Refresh inputs and a failed
   notification. Signed subtraction now preserves the full count range.
   A shared array codec keeps data and coordinates in their original
   dtype. It replaces the two private interpolation formats. The graph and
   transform checks passed (374 tests), as did the provenance and replay
   checks (1,213 tests), mypy, Ruff and the test partition check.
2. Standalone windows and clipboard version 4 use the recorded operands
   and calculation table. The repeated addition stores nine operations.
   Copying one step with five shared earlier additions stores six operations
   instead of 32. Python and Paste retain each step's xarray settings.
   A pasted transpose displays the new calculation order. A changed file
   invalidates the previously copied load. The Manager can use an independent
   checkpoint to copy the original data. Clipboard and standalone checks
   passed on both bindings, including 106 checks on PySide6. Ruff, mypy
   and the test partition check passed.
3. The Manager reads the recorded operands for history, including accepted
   tool results. Rows identify the exact operation and group. Displaying a
   long history does not require a nested script. The public script view
   is available on request. An imported fixed selection uses one recorded
   operation. A signed fallback stays with its original script. The tutorial
   exposed a missing input when pasting a named calculation onto a script.
   Paste now binds the current input explicitly. The 200 graph checks for
   this phase and the 1,213 provenance and replay checks passed. Both Qt
   bindings passed the preview, released workspace and tutorial cases.
   Ruff, mypy, the test partition check and the HTML build passed.
4. Replace now keeps two arrays after eight increments, including after
   save and reopen. A temporary reader keeps its values without adding a
   saved checkpoint. An independent window retains its exact input and
   history even after the producing windows close. Refresh advances earlier
   steps to the accepted revisions. Six scan changes now leave nine history
   records instead of 36. An imported window can reorder its own unary steps
   by revision ID. Reorder preserves each call's settings and its live input.
   The 202 graph checks passed, as did 26 targeted checks on PyQt6 and 33
   on PySide6. Ruff, mypy and the test partition check passed.
5. A failed installation now restores the previous windows, their revision
   bindings and the filter undo history. A mixed edit also releases the
   abandoned checkpoints. Observer failures are logged after publication
   and Auto still runs. Reopen resolves every follower before it releases
   unused outputs from a closed tool. The 207 graph checks and 81 checks
   on each Qt binding passed. Ruff, mypy and the partition check passed.
6. Schema 8 stores the calculation, its bindings and update settings in
   the graph. The Manager tree records placement. A checkpoint index locates
   immutable arrays without opening them. Compaction preserves the original
   format until a save upgrades it. Import checks that the incoming file
   supplies the required checkpoints even when the destination has a copy.
   Reopened editors find their output windows through the Manager tree,
   including hidden outputs. A standalone editor tracks its own windows.
   The 76 file and reload cases and the 19 release and conflict cases
   passed on each Qt binding. Ruff, mypy and the test partition check passed.

   Replace uses one submission for single targets, batches and known live
   selections. A pending child reads the checkpoint of the original selection.
   A failed publication releases the temporary selection and restores the
   previous windows. If the parent changed, Refresh must first confirm the
   input. The graph records Auto together with the accepted operation.

   Paste and data layout changes now use the same submission. Each pasted
   operation retains its execution settings, including on a live child.
   Changing chunks preserves the filter above the source. The graph checks
   passed (207 tests). Both Qt bindings passed the 90 layout, paste and
   refresh checks and the four cases for per-operation settings. Ruff,
   mypy and the partition check passed.

   Recovered file edits release the old primary revision link. A second
   import of the released workspace uses its own records to identify the
   original scan before Transpose and Rename. Reload on the first copy
   leaves the second copy unchanged. The 308 workspace, clipboard and
   duplication checks passed on each binding. Ruff, mypy and the partition
   check passed.

   CI identified a duplicate description of the refreshed DerivativeTool
   preview. The installer now publishes only the calculated values and
   labels. A raw input needs no script lookup. The public history of a
   transposed file resolves its original load through the graph. All three
   cases passed locally on both bindings.

   A standalone result keeps its input revisions when a user adds an
   operation, replaces the final name or appends an approved script.
   File selection checks the recorded version before and after the read.
   If the file changes, the reader closes. Explicit Reload accepts the
   new file and publishes the new history with the data. A rejected
   replacement leaves the previous history and values in place. Filter
   export uses the settings accepted with the filter. The 210 graph tests,
   1,214 provenance and replay tests and 240 cases on each Qt binding
   passed. Ruff, mypy and the partition check passed.

   A standalone scan imported into the Manager now retains its original
   load and each calculation. A later edit uses that history after save
   and reopen. Import reads no scan values. A notebook input stays an
   external input unless its values are available. Two imports have
   independent revision IDs. The Manager offers a checkpoint only when
   it can supply the values. A released 3.21 script whose loader call
   was not recorded cannot use Reload, even after code approval. The
   210 graph tests and the affected suites passed on PyQt6 and PySide6.
   Ruff, mypy and the partition check passed.

   The Manager registration test now checks group colors on actual
   nodes. The checkpoint test runs the suggested console command and
   checks the copied Python. Twelve tests now share the same loader
   and verify which NetCDF files the Manager accepted. All 33 affected
   cases passed on each Qt binding.

   A test run after a clipboard shortcut exposed an empty selection
   after promotion. With Control held, setting the current row toggled
   the previous selection off. Promotion now selects the new root and
   sets the current row together. It keeps the same revision, recipe
   and child tools. Both bindings reproduced the failure and then
   passed all 26 promotion and clipboard cases. The 165 cases in the
   original PySide6 test order also passed after the fix.

   The reorder tests now use the Manager and its dialog. A cancelled
   update leaves the data unchanged and allows a second attempt. A live
   child can use only operations that accept the parent's data. When a
   detached result contains Python and its input is available, the Manager
   binds the script to the saved input revision. Editing and reordering
   use the usual script approval and replay path. The editor no longer
   creates a second script from the displayed steps. The 11 focused checks
   passed on both Qt bindings, including edits after reopening workspaces
   in schemas 7 and 8.

   Reload tests use a separate copy of the Qt utility module. This keeps
   the dialog classes used by other tests intact. Previously, opening an
   invalid fit in a later test could start a modal dialog offscreen.

### Ownership after migration

| Question | Owner | Removed path |
| --- | --- | --- |
| What produced these values? | [Graph revisions](../../src/erlab/_provenance/_graph.py) record the operation, settings and ordered inputs. [History rows](../../src/erlab/interactive/imagetool/manager/_revision_history.py) use the revision IDs. | Storing a generated script for each native result, comparing it with a reconstructed script and rebuilding it on open. |
| What changes on Refresh? | The graph plans the work from the recipe, tool operands and Auto settings. The Manager tree specifies placement. | A second parent link and a prerequisite search through open editors. |
| Which fit is current? | The [graph](#65-calculations-independent-of-editors) accepts the complete report and result for the active request. | Saving a fit from mutable editor state and the parameter plot from a different revision. |
| Which arrays must survive? | The graph retains displayed values, independent inputs, required results and active readers. The [checkpoint index](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py) locates the saved arrays. | Keeping a checkpoint for every replayable step or using the checkpoint index to infer a second history. |
| What can leave the Manager? | [Recorded history](../../src/erlab/_provenance/_document.py) exports selected roots with their shared ancestors. The public tool interface can describe a result on request. | Recursively expanding each native input into a separate script tree. |
| How does an edit take effect? | [Manager submissions](../../src/erlab/interactive/imagetool/manager/_operation_graph.py) stage values and bindings before publication. | Separate installation paths for pasted operations, data layout and replacement of known selections. |

The [released workspace reader](../../src/erlab/interactive/imagetool/manager/_workspace/_migration.py)
uses the facts in the incoming file. It keeps saved values when it cannot
identify the exact inputs. The Manager still needs original records for
unresolved tools, stored code and approval. The clipboard reads versions
1 through 3 and writes version 4. No reader converts an intermediate
development graph to schema 8.

On the first save, a recovered checkpoint can share the variables of an
unchanged ImageTool object. The [writer](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py)
matches the original file and group against the objects in the save.
Each owner keeps its own attributes. The loader gives a visible ImageTool
the same read-only buffer used to check the saved layout. Hidden scans
stay deferred. When the saved layout differs or the
window has new data, the checkpoint keeps the original input in the layout
the calculation used. The [released workspace tests](../../tests/interactive/imagetool/manager/workspace/test_released.py)
cover these cases for hidden and visible scans, import and Save As.

## Migration status

The table separates the calculation used for execution and Python export
from the Manager action that selects inputs and publishes the result.

| Action | Calculation and export | Manager action |
| --- | --- | --- |
| Interpolate → From ImageTool | One public `interp_like` call | Submits the displayed scan and target to the graph. |
| Interpolate → Custom Grid | `era.interpolate.interp` keeps the target values and their order. | Submits each displayed scan. Refresh uses the same target grid. |
| Interpolate Uniform Grid | `era.interpolate.interp_uniform` keeps the point count for each axis. | Refresh uses the first and last coordinates of each current scan. |
| Shift | One call uses the recorded scalar or the signed offset array. | A scalar shifts the displayed scan. An offset ImageTool binds both source arrays before display filtering. |
| Concatenate | One ordered `xr.concat` call | Submits each unfiltered input in order. The destination is independent of that order. |
| Rotate, Symmetrize and Rotational Symmetrize | Each uses one public transform call | The dialog submits each displayed input. A batch publishes together. Replacing a fresh child records its selection and keeps the live parent input. |
| Sort By | One `DataArray.sortby` call keeps key order and direction | Submits each displayed input. Refresh sorts the current coordinates. |
| Thin | One `DataArray.thin` call uses a global factor or a mapping of dimensions to factors | Submits each displayed input. A missing dimension stops the whole batch. |
| Aggregate | One `qsel` call uses the selected dimensions and reducer | Submits each displayed input. Each result must have at least one dimension. |
| Leading Edge | One `era.interpolate.leading_edge` call keeps the dimension, fraction and direction | Checks each scan's coordinate before calculating a batch. Refresh uses the current grid. |
| Coarsen | `DataArray.coarsen` with a dimension mapping followed by the selected reduction | Checks window sizes and boundary rules on every scan. |
| Divide by Coordinate | `era.transform.divide_by_coord` checks the divisor and keeps the array name | Each scan supplies its own real, nonzero coordinate. |
| Squeeze | `DataArray.squeeze` records the dimensions and whether to drop their coordinates | Batch Operation now offers Squeeze. Each chosen dimension must have size one. At least one axis must remain. |
| Swap Dimensions | `era.transform.swap_to_coords` requires the selected coordinates. Older records retain `DataArray.swap_dims`. | A missing calibration stops the batch or Refresh. |
| Rename Coordinates and Dimensions | `DataArray.rename` uses a mapping | Checks that each source exists and all final names are unique per scan. |
| Attribute Editor | `DataArray.assign_attrs` records the changed keys and values | Each scan keeps its other attributes. |
| Coordinate Editor | Five operations share four public calls for replacement, scale and offset, scalar and 1D addition, and scalar removal. | Each scan supplies its own calibration for a formula. The Manager checks names, shapes and scalar offsets before a batch. |
| Select Data | Applies `isel`, `sel` and `qsel` in that order, skipping unused methods. | Records the bin center and width. Checks that every selected scan retains two to four dimensions. |
| Crop and Crop to View | Use `sel` for uniform axes and `isel` for nonuniform axes. | Record the cursor or view bounds once. Publish one result per scan and keep each step in history. |
| Normalize, Gaussian Filter and Boxcar Filter | Each uses one public analysis call with the recorded dimensions and settings. | Preview affects only the view. Accepting a filter replaces the display on the same source. Reset restores that source. A batch publishes all displays together. |
| Image Derivative | Calls the selected public image function with the recorded parameters. | Checks dimensions and sampling on each displayed scan. |
| Denoise | Uses `era.image.ml.denoise` with the selected model, grid and execution provider. | Checks each energy and angle plane and its chunks before inference. |
| Remove Mesh | Uses `era.mesh.remove_mesh` and selects the corrected data or extracted mesh. | Checks the Fourier indices on each scan. Editing the output also changes the variable in copied Python. |
| Convert to kspace | Applies coordinate assignments, geometry, calibration and conversion in order. | Resolves each scan separately. Keeps the steps together for editing and checks available memory before conversion. |
| Slice Along ROI Path | `era.interpolate.slice_along_path` uses the recorded vertices, step size and path dimension. | Uses the displayed data. A closed path returns to the first vertex. |
| Mask Data with ROI | `era.mask.mask_with_polygon` keeps the axis order, vertices, inversion and trimming options. | Applies the same polygon to the current grid on Refresh. |
| New Window | A plot uses the saved selection, bin widths and optional crop. A whole plot uses a source view. | The child follows the displayed revision, including accepted filters. It inherits the parent color settings and file path. |
| Open Associated Coordinate | `era.transform.select_coord` checks the plot axes and selects a real numeric coordinate. | Full Coordinate uses the entire coordinate. Displayed Profile applies the saved selection first. |
| Chunk and Auto Chunk | One call records explicit sizes, automatic sizes or a mix of both. | Refresh and copied Python reuse the recorded Dask settings for automatic sizes. |
| Load Into Memory | Computes the source without modifying the previous revision. | The result stays in memory after Refresh. A stale result keeps its original inputs until Refresh. |
| DerivativeTool | The preview records missing value replacement with `DataArray.fillna`, interpolation, each smoothing pass and the derivative as needed. | Open in ImageTool follows the accepted preview and restores the plot axis order. |
| Fit2D parameter outputs | `era.fit.fit_parameter` can return all parameters. `era.fit.select_parameter` selects values, standard errors or values for a weighted fit. | The graph accepts the complete batch of rows with its report and table. Each plot can refresh independently. |
| Fit2D parameter plots | `era.fit.parameter_dataset` reads fitted values and valid standard errors from the same table. | Figure Composer saves a numeric copy and the accepted fit recipe when available. Refresh replaces the copy. |
| Fit1D and ResolutionTool | The graph keeps the fitted curve and report. | Each fit has its own recorded inputs and freshness even without an output window. |
| DenoiseTool | The graph records the input, applied settings and execution options. | The result window follows the last accepted array. Editing its history leaves the tool unchanged. |
| MeshTool | One call returns the corrected scan and the two-dimensional mesh. | The two windows follow different results of the same run. Each keeps its own Refresh and Auto settings. |
| KspaceTool | The editor and Convert to kspace use the same calibration and conversion steps. | The output follows the full input. Refresh applies any changes to the calibration or conversion grid. |
| GoldTool | A polynomial or spline describes the fitted edge. Evaluation and correction use the same numerical model. | The correction can follow a separate sample or keep its fixed revision. Changing that sample leaves the fit current. |
| Correct With Edge | `era.gold.correct_with_edge` evaluates the recorded edge on the input angle grid. | The graph publishes coefficients, plain datasets and approved fit results through the same path. Serialized models cannot supply copied Python. |
| Console calculations | Operators, NumPy functions and supported xarray and ERLab calls use shared operations. | Each read captures a displayed revision. A result can use two revisions of the same window. |
| Console publication | A window can receive an existing result, a recorded item assignment or an independent array. | A calculation opens or replaces a window without running again. A plain array starts a checkpoint. |
| Older workspaces | Recover a calculation only from saved operations and identifiable inputs. | Save the recovered graph with the workspace. Keep explicit live inputs separate from the revisions used to produce the displayed data. |
| External replacement | Apply the retained metadata assignments to one incoming scan. | An explicit replacement clears the old file origin. A watched update also reapplies the accepted display filter. |
| Special records | Stored Python requires code approval. Coordinate order cleanup belongs to the schema-v2 reader. | Neither needs another transform dialog or a new graph operation. |

The [operation inventory](../../tests/interactive/imagetool/provenance_ports.csv)
lists 62 operations and the `source_view` marker. Of the 62 operations,
60 use the shared call or assignment classes. Thirty-seven Manager actions use
[`submit` or `submit_many`](../../src/erlab/interactive/imagetool/manager/_operation_graph.py).
All 23 transforms in Batch Operation use this path. Coordinate Editor and
Convert to kspace each count as one action. The count includes Correct With Edge
for reproducible polynomial fits and one action for each tool with
declared ImageTool outputs. These are DerivativeTool, Fit2D, DenoiseTool,
MeshTool, KspaceTool and GoldTool. Three more actions use
[`set_display_operations`](../../src/erlab/_provenance/_graph.py) for one
window or a batch. They keep the source revision and its Refresh recipe.
The three Dask menu actions use
[`append_operations`](../../src/erlab/_provenance/_graph.py) on the source
revision. Chunk and Auto Chunk share one operation.
The console uses [`publish_calculation`](../../src/erlab/_provenance/_graph.py)
because the value already exists when the user chooses a window.

### Workflow coverage

| Workflow | Verified behavior and evidence |
| --- | --- |
| Transforms | [Thin and Aggregate](#41-recorded-history-for-thin-and-aggregate) and the [other single-input transforms](#42-recorded-history-for-single-input-transforms) use recorded inputs for editing and export. The [schema-v2 reader](../../src/erlab/_provenance/_operations/_selection.py) alone needs the old coordinate order step. |
| Selections, filters and metadata | [Plot actions](#17-new-window-and-open-associated-coordinate-complete) keep the original selection and bin widths. [Grouped edits](#43-recorded-history-for-grouped-operations) and [accepted filters](#44-recorded-history-for-accepted-display-filters) keep their order after copy or reopen. Preview leaves the result unchanged. |
| File, notebook, server and watched inputs | [File selection](#55-mixed-workspace-review) preserves the chosen variable or array. [Replacement](#57-external-replacement-and-contributor-guide) captures one scan. [Watched updates](../../tests/interactive/imagetool/manager/provenance/test_watched_tools.py) reapply the filter. The [live measurements](#growing-scans-and-target-grids) cover growing grids. |
| Console and replay | [Console checks](../../tests/interactive/imagetool/manager/test_console.py) compare the recorded input, the display, executed Python and Refresh for a changing scan. [Phase 58](#58-input-identity-and-replay-correctness) also covers selections, replacement and sampling factors. |
| Tools and Figure Composer | [Accepted results](#25-shared-result-declarations-complete) outlive their editors. [KspaceTool](#26-kspacetool-conversion-complete) tracks conversion settings independently of overlays. [Fit2D figures](#22-fit2d-parameter-plots-in-figure-composer-complete-for-supported-fits) use the accepted parameter table until Refresh. |
| Fits and extensions | [Fit2D](../../tests/interactive/test_fit2d.py) and [GoldTool](../../tests/interactive/test_fermiedge.py) reject obsolete results. [Extension jobs](../../tests/interactive/imagetool/manager/test_extensions.py) check inputs and script identity before publication. [Approval](#46-recorded-input-labels-and-code-approval) stays with the recorded owner. |
| History, status and workspaces | [Dependencies](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py) and [Auto](#40-child-imagetool-update-settings) use the recipe. [Copies](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py) retain the correct inputs, file versions and layout. [Failed replacements](../../tests/interactive/imagetool/manager/workspace/test_loading.py) restore queued updates. |

### Intentional boundaries

- The graph checks the active request, inputs and execution settings
  before it publishes a result. A worker can cancel the run. The
  [Manager transaction](#31-publishing-mixed-calculations-together-verified-paths)
  cannot undo external effects of approved Python.
- The [released workspace reader](#35-released-workspace-compatibility-verified-paths)
  restores only the history the file can support. A missing operation
  leaves saved values and a label. An unresolved live input keeps its
  existing binding. Recovering a parent from the current tree could
  point a calculation at an unrelated scan.
- [Standalone files](#52-remaining-compatibility-retirement-review) keep
  their data and accepted results. Editors, exports and code review still
  need the original records for calculations that the graph cannot
  reconstruct. See the [current boundaries](#ownership-after-migration).
- With the tested xarray version, Squeeze can fail on a dimension named
  `drop`. Rename the axis before squeezing it. The
  [review notes](#review-priorities) also cover numerical limits.

## Milestones

### 1. Reload and cursor positions (complete)

When a scan is recalibrated, an interpolation can keep its target grid while
the scan loses cursor coordinates. The [graph](../../src/erlab/_provenance/_graph.py)
now passes all staged displays to the
[Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
before publication. The Manager applies the existing
[cursor compatibility rule](../../src/erlab/interactive/imagetool/slicer.py)
to each view. One prompt names the affected views and explains each reset.

- **Replace and Reset View** publishes the approved changes together and
  resets only the incompatible views.
- **Open as New** opens the requested result with its new inputs. All original
  windows, bindings and cursors stay intact, including with Auto enabled.
- **Cancel** leaves the graph and views unchanged. A compatible update needs
  no prompt.

The PyQt6 tests cover the file window, the upstream scan, the result grid, the
menu and the Changed badge. They also check that a new file window can
reload again. Section 31 extends the same decision to older inputs.

### 2. Concatenate (complete)

[`_ConcatDialog.accept`](../../src/erlab/interactive/imagetool/manager/_dialogs.py)
submits ordered source bindings to [`ConcatOperation`](../../src/erlab/_provenance/_operations/_analysis.py).
The graph evaluates and publishes once. The dialog retains option validation,
the choice of destination and removal of sources after success. It protects
the replacement, its descendants and its ancestors. It no longer assembles
a second recipe, names notebook variables or publishes each placement itself.

- Tests compare the result with an independent `xr.concat` on three source
  arrays. One input has a display filter. The tests cover replacement of
  the second row, source removal, repeated operands, cancellation, invalid
  options, failure to open a result, executed Python and Refresh after
  closing an input and reopening the workspace.
- Refresh uses the last accepted values of closed inputs. Reload can read a
  closed file once and keep its new revision with the requesting branch.
  Pins and other results retain their data. A plain, replayable older xarray
  record without a file version still needs a checkpoint for Python export.
  A closed calculation that depends on other live windows retains its last
  displayed result.
- Reopening an isolated workspace preserves closed input IDs so a signed
  script keeps its approved revisions. Imports reserve IDs already in use.
  The trust rules are unchanged.

The old multi-input builders and their main window delegate are gone.
Only [test helpers](../../tests/interactive/imagetool/manager/helpers.py)
construct these legacy scripts to check import, Reload and code approval.

### 3. Rotate and symmetry operations (complete)

Rotate, Symmetrize and Rotational Symmetrize each supply one public call for
execution and Python export. Their managed dialogs bind the displayed input
once, including accepted filters. They share
[`DataTransformDialog._submit_transform`](../../src/erlab/interactive/imagetool/dialogs.py)
with bound Interpolate and Shift. The latter two still specify their own input
roles and validation.

All three placements use the same operation. Tests cover one evaluation per
result, settings, history edits, workspace reopen, Auto and executed Python.
Replacing a filtered interpolation with Rotational Symmetrize retains the
interpolation and its input bindings. For a legacy child whose parent still
controls its data, a unary replacement uses the previous handler to preserve
that live link. Remove this exception when the graph owns that binding.
Milestone 6 covers batches. Grouped edits and standalone windows retain
their handlers.

The third transform needed one dialog declaration for the Python output name
in addition to its call and tests. It needed no special case for placement,
history, traversal, Refresh, Reload, storage or export. Keep this explicit
opt-in while other single-input dialogs still have different behavior.

### 4. Cost of the ports

The following counts use `git diff --numstat` against the previous milestone.
The baseline is `94bb5bbab`. Reload is `bdab3eb22` and Concatenate is
`14391ca73`. The single-window transforms are `e4846bc48` and Shift is
`4a4433ac8`. Batch rotation and symmetry are `1124ef186`. Sort By and Thin
are `6f1fc796f`. Aggregate is `33172aace` and Leading Edge is `48901a6dd`.
Phase 1 is `cf618823b`, Phase 2 is `da07b1e27` and Phase 3 is `1fd9de7e0`.
Phase 4 is `99b885ccb`, Phase 5 is `23c7efbe5` and Phase 6 is `0df64fa9c`.
The two ROI actions are `1de85f707`. The plot actions are `afc89aca3` and
their color test update is `57e9bcdc2`. The Dask menu is `5e7bc8e6e` and
its replacement test update is `a3375ee93`. DerivativeTool is `f25eceb13`
and its Manager test update is `2b48d3a4e`. Model fits and fitted edge
correction are `7930e1b3e`. Fit2D parameter outputs are `05c88c8f7`.
Fit2D parameter plots are `4e013189d`. DenoiseTool and MeshTool outputs
are `5ce8ca963`. Workspace result storage is `a7264dc87`. Shared result
declarations are `d677f91f5`. KspaceTool conversion is `5264a7dbb`.
GoldTool is `8ec16a398`. The KspaceTool tutorial update is `b48f60fc4`.
Documentation counts exclude this plan.

| Change | Source added / removed | Tests added / removed | User guides added / removed |
| --- | ---: | ---: | ---: |
| Reload | 58 / 46 | 151 / 6 | 9 / 0 |
| Concatenate, closed files and workspace IDs | 143 / 171 | 266 / 94 | 11 / 3 |
| Three transforms and common submission | 86 / 82 | 232 / 22 | 6 / 2 |
| Shift direction | 37 / 57 | 70 / 51 | 0 / 0 |
| Batch rotation and symmetry | 467 / 152 | 345 / 34 | 5 / 0 |
| Sort By and Thin | 48 / 49 | 138 / 22 | 14 / 8 |
| Aggregate and saved averages | 58 / 110 | 622 / 469 | 10 / 6 |
| Leading Edge | 60 / 75 | 147 / 32 | 14 / 9 |
| Phase 1, six single-input transforms | 236 / 203 | 556 / 207 | 35 / 9 |
| Phase 2, Coordinate Editor | 383 / 241 | 657 / 181 | 28 / 11 |
| Phase 3, Select Data and both crops | 186 / 186 | 576 / 70 | 19 / 3 |
| Phase 4, display filters | 406 / 292 | 666 / 53 | 26 / 6 |
| Phase 5, custom and uniform interpolation | 285 / 201 | 429 / 20 | 16 / 0 |
| Phase 6, specialized transforms | 758 / 654 | 1003 / 66 | 29 / 0 |
| ROI paths and polygon masks | 261 / 117 | 488 / 82 | 18 / 3 |
| Plot windows and associated coordinates | 234 / 54 | 444 / 42 | 19 / 2 |
| Plot window color tests | 0 / 0 | 46 / 59 | 0 / 0 |
| Dask menu | 170 / 34 | 473 / 5 | 13 / 3 |
| Dask replacement test | 0 / 0 | 2 / 1 | 0 / 0 |
| DerivativeTool | 440 / 128 | 398 / 40 | 19 / 6 |
| DerivativeTool Manager tests | 0 / 0 | 17 / 10 | 0 / 0 |
| Model fits and fitted edges | 484 / 471 | 508 / 114 | 15 / 3 |
| Fit2D outputs | 581 / 163 | 426 / 52 | 25 / 8 |
| Fit2D parameter plots | 129 / 56 | 215 / 1 | 6 / 0 |
| DenoiseTool and MeshTool outputs | 490 / 100 | 502 / 11 | 25 / 6 |
| Accepted results in workspaces | 201 / 31 | 170 / 0 | 13 / 3 |
| Shared result declarations | 215 / 120 | 235 / 6 | 33 / 25 |
| KspaceTool conversion | 227 / 91 | 135 / 8 | 9 / 3 |
| GoldTool model and outputs | 662 / 205 | 358 / 19 | 28 / 3 |
| KspaceTool tutorial | 16 / 44 | 20 / 60 | 0 / 0 |
| Console snapshots and replacement | 44 / 11 | 118 / 3 | 29 / 6 |
| Console calculations and publication | 1405 / 1531 | 1385 / 982 | 30 / 11 |

The Concatenate dialog no longer chooses input revisions or constructs a
parallel recipe. Graph planning now handles a closed file without changing
its other consumers. Workspace restore reserves closed IDs. The transform
family replaces three independent Python emitters with shared calls and
combines two window factories.
The common dialog still handles input roles, colors and placement. A new
managed result draws its first image before the controls connect. This avoids
both a second ownership transfer and an extra update of the controls.
Hidden windows still defer rendering.

### 5. Shift direction (complete)

Both Shift operations define one call to `erlab.analysis.transform.shift`.
For an offset ImageTool, the operation selects the offset input or its
negative once. The call uses the same operand for execution and export,
including parentheses for a compound offset expression. The checkbox,
coordinate convention and saved fields are unchanged.

The 125 focused PyQt6 checks include both signs, Dask, a filtered offset,
and executed Copy Full Code after a source change, Refresh and workspace
reopen. The prior [rotation and symmetry CI](https://github.com/kmnhan/erlabpy/actions/runs/49086408098)
also passed.

### 6. Batch rotation and symmetry (complete)

Previously, a late installation failure could leave some windows changed.
Replacing a derived result could also lose its live inputs. Rotate, Symmetrize
and Rotational Symmetrize now submit all targets together. Each result uses
the input displayed at the start of the command, including accepted filters.
Each new window uses its own source's color settings.

The [graph](../../src/erlab/_provenance/_graph.py) checks the proposed
dependencies together, captures the inputs before calculation and publishes
once. A selected child can therefore use its previous display even when its
parent is also selected. After publication, Auto determines whether that
child follows the changed parent immediately or waits for Refresh.

The [Manager](../../src/erlab/interactive/imagetool/manager/_actions.py)
checks the results before changing windows. If it cannot install the last
result, it removes the new windows and restores the previous data, history
and bindings. A child still controlled by its parent joins the same rollback.
This exception needs its own checkpoints until the graph owns those links.
Phase 6 removed the previous batch handler when momentum conversion moved.

Tests cover all nine combinations of transform and placement, executed
Python, one evaluation per input, cancellation, invalid axes, failed window
registration and checkpoint failures. They also cover editing one filtered
interpolation, reopening the workspace and changing its scan while another
result waits for manual Refresh.

The final PyQt6 selections passed 171 graph and transform tests and 64
dialog and batch tests. These selections overlap. The [Shift](https://github.com/kmnhan/erlabpy/actions/runs/49087327595)
and [batch transform](https://github.com/kmnhan/erlabpy/actions/runs/49088411901)
CI runs passed on both bindings.

### 7. Sort By and Thin (complete)

[Sort By](../../src/erlab/_provenance/_operations/_selection.py) and
[Thin](../../src/erlab/_provenance/_operations/_analysis.py) now define one
xarray method call each. This removes two separate execution methods and
two Python emitters. Each [dialog](../../src/erlab/interactive/imagetool/dialogs.py)
needed only its result name. Both reuse the existing graph, batch rollback,
workspace storage and Refresh rules. The saved operation fields are unchanged.

Sort By preserves the order of keys that break ties. A tuple can name one
coordinate. Thin distinguishes a global factor from a factor for one axis.
For example, `data.thin(indexers=2)` thins every dimension. A dimension
named `indexers` requires `data.thin({"indexers": 2})`. The same call now
controls execution and export, including when Python would change the
spelling of a dimension used as a keyword.

Tests cover both dialogs in all three placements, single and batch actions,
a missing key on the last input, lazy data and executed console and Manager
code. After Sort By followed by Thin, reopening a stale result preserves
the original order until Refresh reads the changed coordinates.

Local PyQt6 runs passed 1,209 graph, provenance and replay tests, 391
Manager and dialog tests and 48 focused checks. The groups overlap. Ruff,
import checks, mypy, partition checks and the HTML build passed.
[CI](https://github.com/kmnhan/erlabpy/actions/runs/49089349086) passed on
both Qt bindings after a retry of the Manager job. The tutorial had timed
out waiting for a window to become active.

### 8. Aggregate and saved averages (complete)

[Aggregate](../../src/erlab/_provenance/_operations/_analysis.py) uses the
same `qsel` call for calculation, replay and Python export. Mean, minimum,
maximum and sum keep the mean of dependent numeric coordinates. Editing
the reducer keeps the recorded dimension order, even if the window now
shows the axes in a different order.

The [reader](../../src/erlab/_provenance/_model.py) converts a saved
`average` operation to `QSelAggregationOperation` with `func="mean"`.
The console recognizes `qsel.average` as the same calculation. The public
alias still works. New histories store only `qsel_aggregate`. Removing
`AverageOperation` also makes Aggregate available in Batch Operation. The
launcher previously excluded the dialog because one of its two operation
types did not support batches.

The Manager checks every input for the selected dimensions before it
calculates a batch. A spectrum with one remaining dimension is valid.
If any result would be a scalar, the message identifies the affected row
and the Manager leaves all rows unchanged. Child and top-level results
both follow the displayed input. Promoting a child keeps the same inputs.
Replacing a result with a plain array starts an independent history.

Tests cover saved histories, clipboard steps, the console alias and native
graph documents. They exercise all placements, Auto, manual Refresh, Reload
and executed Copy Full Code. The Interpolate → Aggregate → Interpolate
test uses both a graph result and an older child with a parent binding,
before and after workspace reopen.

Local PyQt6 runs passed 1,213 graph, replay, module and workspace tests,
537 Manager provenance tests and 96 focused dialog, batch and console
tests. These selections overlap. Ruff, import checks, mypy, partition checks
and the HTML build passed. [Aggregate CI](https://github.com/kmnhan/erlabpy/actions/runs/49090796527)
passed on both Qt bindings.

### 9. Leading Edge (complete)

[Leading Edge](../../src/erlab/_provenance/_operations/_analysis.py) now uses
the same public function call for calculation, replay and Python export.
The saved operation fields are unchanged. A negative direction searches
from the peak toward smaller coordinate values, even on a descending grid.
The graph records the displayed input, including accepted filters. Refresh
uses the current input and the recorded dimension, fraction and direction.

Previously the [dialog](../../src/erlab/interactive/imagetool/dialogs.py)
checked only the first scan. A duplicate coordinate on a later scan could
produce missing edge values. The Manager now checks every target before
the first calculation. Each input must contain the selected dimension
with real, finite and distinct coordinate values. Removing that dimension
must leave at least one dimension. The scans can use different grids.
These checks apply to the coordinate. The analysis function still ignores
nonfinite intensity samples and returns `NaN` for an unresolved edge.

Tests cover all placements, single and batch actions, filtered input,
one-dimensional results and executed Copy Full Code. A second scan uses a
descending nonuniform grid. After the grid changes, Refresh uses the new
coordinates and keeps the requested direction. A missing dimension,
duplicate value or nonfinite coordinate on the final scan stops the batch
before any calculation. For a transposed Dask input, the saved operation
and exported Python preserve the chunks on the remaining axis.

Local PyQt6 runs passed 1,283 analysis, graph, provenance and replay checks
and 118 focused UI checks. All six Leading Edge placement cases passed again
with the changed grids. Ruff, import checks, mypy, partition checks and the
HTML build passed. [Leading Edge CI](https://github.com/kmnhan/erlabpy/actions/runs/49092278108)
passed on both Qt bindings.

### 10. Phase 1, six single-input transforms (complete)

The six [dialogs](../../src/erlab/interactive/imagetool/dialogs.py) submit
the displayed input, including accepted filters. They use the existing
placement, history and batch rules. A batch checks the settings against
each row before calculating any results. An invalid last row identifies
the affected scan and leaves the entire selection unchanged.

Three cases needed changes to preserve the selected calculation.

- Coarsen could lose a window size when a dimension was named `boundary`.
  A [reduction](../../src/erlab/_provenance/_calls.py) applies the recorded
  reducer to the same window definition in both paths. The mapping keeps
  dimension names separate from options. Figure Composer uses it too.
- Division in copied Python could lose the scan name and skip the zero
  check. The [public function](../../src/erlab/analysis/transform.py)
  checks the coordinate and keeps the name. Dask spectra remain lazy.
- The dialog offers existing coordinates for Swap Dimensions. A direct
  xarray swap can also create a dimension without a coordinate. A new
  dialog selection records `require_coords=True` so a missing calibration
  stops Refresh and copied Python. An older record or a direct xarray call
  still has its original meaning.

The [placement tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
cover each operation alone and in a batch, in all three placements. One
workflow squeezes a scan, divides by the monitor reading, uses calibrated
angles, renames the energy axis, coarsens it and sets the units. It reopens
a stale workspace. A zero divisor and a missing angle coordinate each
leave the previous revision in place. After correction, Refresh and
executed Copy Full Code agree.

Squeeze uses xarray's own dimension handling. In the tested version, names
that conflict with `isel` arguments, such as `drop`, can raise an error.
Rename the axis before squeezing it. Recheck this when updating xarray.

Local PyQt6 runs passed 1,352 analysis, graph, provenance and replay tests,
579 Manager provenance tests and 51 focused ImageTool tests. The final
102 checks covered all 90 placement cases, ten invalid batches, the
reopened workflow and Figure Composer. These groups overlap. Ruff, import
checks, mypy, test partition, plan links and the HTML build passed.
[Phase 1 CI](https://github.com/kmnhan/erlabpy/actions/runs/49093616119)
passed on both Qt bindings.

### 11. Phase 2, Coordinate Editor (complete)

The [editor](../../src/erlab/interactive/imagetool/dialogs.py) submits the
displayed scan, including accepted filters, for all five operations. The
[operation definitions](../../src/erlab/_provenance/_operations/_coordinates.py)
use the same [public functions](../../src/erlab/analysis/transform.py) for
calculation, Refresh and Python export. Scale/Offset already had a shared
call. The other four operations now use that framework too.

- **Edit Existing** records the supplied values. **Scale/Offset** records
  the formula. For example, subtracting `hv` uses each scan's current photon
  energy. Both edits keep coordinate order and attributes. Fractional
  edits to an integer coordinate retain the fractional part.
- **Add Coordinate** records a scalar or the displayed 1D values, including
  text labels. A 1D addition must fit the chosen dimension on each scan.
  The editor records `add_only=True` so a new name cannot overwrite an
  existing coordinate or dimension. Older assignments, metadata edits
  and momentum conversion can still replace values.
- **Remove Coordinates** checks that every selected name still identifies
  a scalar coordinate. A coordinate that now varies along an axis stops
  the operation.

Each operation checks the selected scans before the Manager calculates
any result. The same checks run in the public functions when the inputs
change. A direct console call to `DataArray.assign_coords` keeps xarray's
ordering and attribute rules. Export uses a compact grid expression only
when it reproduces the recorded values exactly.

The [placement tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
add 30 cases for the five operations, three placements and single or
batch use. Fourteen invalid batches identify the last scan before any
calculation. In a reopened workspace, a new name conflict leaves the
previous revision and its Copy Full Code intact. After the user removes
the conflict, Refresh reads the new photon energy.

Local PyQt6 runs passed 1,375 analysis, graph, provenance and replay tests,
610 Manager provenance tests, 107 batch, metadata and acquisition tests,
53 editor and dialog tests and 41 momentum conversion tests. A final run
passed all 45 placement, invalid batch and workspace cases for Coordinate
Editor. These selections overlap. Ruff, import checks, mypy, test partition,
plan links and the HTML build passed.
[Phase 2 CI](https://github.com/kmnhan/erlabpy/actions/runs/49094789812)
passed on both Qt bindings.

### 12. Phase 3, Select Data, Crop and Crop to View (complete)

A selection can require several calculations. The
[dialogs](../../src/erlab/interactive/imagetool/dialogs.py) now use the
recorded operations for preview and execution. The
[Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
binds the displayed input once, including any accepted filter. The
[graph](../../src/erlab/_provenance/_graph.py) captures the remaining
steps before it starts. Each step takes the preceding result as its only
input. Each has a revision and an editable history row. Only the final
result gets a window. A failed step leaves all selected windows unchanged.

- **Select Data** applies index selections first, then exact labels or
  ranges, then nearest points, ranges or bins. Each submitted scan must
  retain two to four dimensions. The dialog no longer calculates a bin
  again to validate acceptance. Refresh uses the recorded center and
  width with the current coordinates. The public `qsel` rules still apply.
  A bin with no samples can produce missing values.
- **Crop** uses two cursor positions. **Crop to View** uses the manual
  limits. The first selected window supplies the bounds for a batch.
  The [slicer](../../src/erlab/interactive/imagetool/slicer.py) converts
  nonuniform display axes to indices on the original dimensions. Reusing
  indices on another scan can select different physical coordinates.
  To keep a coordinate range on a monotonic axis, use Select Data with
  `sel`. When editing a crop of a 1D profile in history, keep a nonempty
  range on its physical axis. The editor hides the extra display axis.

The [three selection operations](../../src/erlab/_provenance/_operations/_selection.py)
share a [call definition](../../src/erlab/_provenance/_calls.py) with Thin
and with the selections on uncertainty arrays for weighted fits. A
dimension named `method` could bind an xarray option in copied Python and
leave the array unsliced. Calls now pass a mapping when a keyword could
change the meaning or spelling of a dimension name.

The [placement tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
add 18 cases for single and batch use across the three placements.
They check the order and number of calls, reversed cursors, fractional
view limits, descending coordinates and binning. Eleven invalid batches
identify the last scan and keep every result intact. A
[workspace test](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
reopens a stale selection with a missing photon energy axis. The last
step fails. Executed Copy Full Code reproduces the previous result.
After recovery, Refresh and copied Python agree on the new grid.

Local PyQt6 runs passed 1,260 graph, provenance, replay and module tests,
134 ImageTool and slicer tests and 118 batch, metadata and acquisition
tests. Of 877 Manager provenance tests, 876 passed initially. The remaining
test passed after restoring the compact two-argument form of `slice` in
copied Python. Focused checks also passed for edits after Refresh, parent
and child replacement with Auto on and off, Figure Composer, the console
and weighted fits. Ruff, import checks, mypy, test partition, plan links
and the HTML build passed.
[Phase 3 CI](https://github.com/kmnhan/erlabpy/actions/runs/49095927471)
passed on both Qt bindings.

### 13. Phase 4, display filters (complete)

Normalize, Gaussian Filter and Boxcar Filter each use one public call for
calculation, replay and Python export. Normalize already used a shared
call. The other two now preserve literal dimension names such as `|eV|`
in copied Python. The console records supported settings as typed
operations. Use a snapshot for unsupported calls such as Gaussian
derivatives. Older scripts retain their approval checks.
Boxcar Filter is available in View and Batch Operation as well
as the history editor.

Preview changes the rendered values only. Cancel restores the current
accepted display, including when a source replacement cleared the filter
while the dialog was open. OK reuses an unchanged preview. Each filter
starts from the source, so accepting a second filter replaces the first.
Reset returns to the source revision. Neither action changes the source
recipe. Undo and Redo restore the recorded filter settings.

The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
tries each display before recording the group. For a batch, it stages
eager arrays on disk and keeps Dask results lazy during staging.
A failure during calculation,
rendering or graph validation leaves the previous displays and undo
histories intact. The graph binds all new displays before it schedules
automatic updates. A selected child that uses its parent's display can
still become stale. Consumers of the source alone stay current.

The [dialog tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
compare Select Data and Shift on the same filtered result. They check
preview reuse, cancellation, replacement, a source change during preview,
workspace reopen, Refresh, executed Copy Full Code and reset.
The [batch tests](../../tests/interactive/imagetool/manager/test_mainwindow.py)
cover different coordinate spacings, eager and Dask arrays and a failure
after the second display changes. The [graph tests](../../tests/test_provenance_graph.py)
check revision conflicts and dependencies between selected entries.

Local checks passed for 1,277 graph, provenance, replay and module tests,
90 analysis tests, 57 ImageTool tests, 138 Manager tests, 83 Manager
provenance tests, 108 console tests and 13 workspace tests. GUI tests
used PyQt6. The workspace checks include hidden windows, Dask data and
the execution settings at acceptance. Ruff, import checks, mypy, test
partition, plan links and the HTML build passed.
[Phase 4 CI](https://github.com/kmnhan/erlabpy/actions/runs/49097864617)
passed on both Qt bindings.

### 14. Phase 5, custom and uniform interpolation (complete)

Use **Interpolate → Custom Grid** to compare scans at the same energies.
The operation records the target values in order. If a new scan covers a
smaller range, points outside that range have missing values. Use
**Interpolate Uniform Grid** to keep a point count on each scan. Refresh
uses its current first and last coordinates, even when they are not the
minimum and maximum. A descending scan keeps its direction.

Both actions use the displayed scan, including accepted filters. The
Manager checks every requested axis on every selected row before it
interpolates the first scan. Each axis must exist and have real, finite,
unique coordinates. **From ImageTool** remains a single-window choice.
It follows both the displayed scan and the displayed target.

The [analysis functions](../../src/erlab/analysis/interpolate.py) and
[operation definitions](../../src/erlab/_provenance/_operations/_analysis.py)
serve the dialogs, console, Refresh and Python export. Labeled targets can
trace a path through several dimensions. Editing the method keeps the
target precision. DerivativeTool uses the same uniform grid for calculation
and export. A saved script can still use `processed_data` for an intermediate
grid. A Manager result uses `interpolated`.

The [placement tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
cover both grids, three destinations and single or batch submission.
The [batch tests](../../tests/interactive/imagetool/manager/test_mainwindow.py)
check the last scan for an invalid second axis. The
[workspace tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
reopen a stale result with duplicate source coordinates. A failed Refresh
leaves the display and executed Copy Full Code in agreement. After a
correction, both use the new scan and the recorded grid rule.

Local checks passed for 1,283 graph, provenance, replay and module tests,
80 analysis tests, 149 ImageTool and DerivativeTool tests, 211 Manager
provenance tests and 233 batch and console tests. The checks include
12 placement cases and 10 invalid batches. GUI tests used PyQt6. Ruff,
import checks, mypy, test partition, plan links and the HTML build passed.
[Phase 5 CI](https://github.com/kmnhan/erlabpy/actions/runs/49099765057)
passed on both Qt bindings.

### 15. Phase 6, specialized transforms (complete)

Image Derivative, Denoise, Remove Mesh and Convert to kspace use the
displayed data for all three result placements. The first three actions
are now available from Edit and Batch Operation. The separate analysis
tools retain their existing controls and output paths.

- **Image Derivative** records the method and its arguments. Each scan
  supplies its own coordinate spacing. The Manager checks the selected
  dimensions and the number of samples needed by the derivative.
- **Denoise** checks energy and angle coordinates and Dask chunks before
  model inference. The result retains the name from the analysis function.
  A custom model must remain available at the recorded path.
- **Remove Mesh** records the center, two peak indices, filter settings and
  selected output. Refresh and Copy Full Code use the same tuple member.
  A batch needs the same Fourier peak positions in every scan.
- **Convert to kspace** resolves missing geometry, scalar input coordinates
  and angle scales for each scan. Edited coordinates stay fixed. For
  example, an unedited photon energy follows the scan on Refresh. The
  [memory check](../../src/erlab/_provenance/_kspace_memory.py) runs before
  any scan is converted and again on the prepared data during execution.
  Refresh can therefore reject a larger grid and keep the previous result.

The [Manager](../../src/erlab/interactive/imagetool/manager/_actions.py)
now submits a separate sequence for each row in one graph transaction.
The [graph](../../src/erlab/_provenance/_graph.py) captures every sequence
before calculation. The previous batch path that installed windows one
at a time is gone. A legacy child with a parent binding still joins the
same rollback when replaced.

Momentum setup and conversion keep separate input revisions. The
[history editor](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py)
edits or deletes the complete group from any member. Adding or removing
a scalar override can change the number of steps. Later operations and
the binding for the next Refresh survive the edit. Revert is available
on the last member. The group must be complete, with a single input for
each step. Stored programs and fits retain their approval checks.

The [placement tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
and [Manager tests](../../tests/interactive/imagetool/manager/test_mainwindow.py)
cover 30 combinations of output, placement and batch or single submission.
They compare the display with executed Copy Full Code, switch mesh outputs
and check an invalid last scan. The
[editing tests](../../tests/interactive/imagetool/manager/provenance/test_operation_editing.py)
reopen a stale conversion followed by Thin, edit its setup, refresh it
and delete the conversion while keeping Thin. Workspace tests also reopen
both mesh outputs followed by a derivative on a changed energy grid.

Local checks passed for 1,297 graph, provenance, replay and module tests,
149 ImageTool tests, 185 momentum tests, 319 selected Manager tests and
150 image tool and editor tests. Of the image analysis tests, 135 passed
and five CUDA tests were skipped because CUDA was unavailable. GUI tests
used PyQt6. The new Denoise dialog tests substitute the inference step.
Ruff, import checks, mypy, test partition, plan links and the HTML build
passed. [Phase 6 CI](https://github.com/kmnhan/erlabpy/actions/runs/49101335684)
passed on both Qt bindings.

### 16. ROI paths and polygon masks (complete)

The [ROI dialogs](../../src/erlab/interactive/imagetool/dialogs.py) capture
the named axes and physical vertices when they open. On a nonuniform axis,
the [plot](../../src/erlab/interactive/imagetool/plot_items.py) converts
each handle position to an axis value, including any translation of the
ROI. Both actions submit the displayed scan to the graph for a child,
top-level window or replacement. They stay on the ROI menu because each
uses a particular drawing. Moving or deleting it leaves the result intact.

The [recorded operations](../../src/erlab/_provenance/_operations/_kspace.py)
use one public call each for calculation and Python export. The history
editor reads the saved vertices directly. A closed path stores its first
vertex again at the end. Editing that vertex also updates the endpoint.
The polygon keeps its column order even if the scan is transposed.

- A descending axis now supplies a positive default step. The path dialog
  checks the [sample counts](../../src/erlab/analysis/interpolate.py)
  before accepting or copying a path. Reduce the step if it would skip
  a vertex. The new dimension name must be unused.
- A new polygon needs three distinct vertices. Earlier two-point masks
  can still select a line. Older records with tuple vertices also replay.
- Each new result records which axes had explicit coordinates. If a
  calibration disappears, Refresh keeps the last result until the user
  restores the coordinate. Axes that originally used positions still work.
  Older records lack this information and retain their original behavior.

The [placement tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
exercise both menu actions with an accepted filter. They cover cancellation,
all three placements, executed Copy Full Code and edits on a stale result.
The [workspace tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
remove the drawing and reopen both results with a missing dimension or
coordinate. After recovery, each result refreshes independently on a
transposed scan with a new nonuniform grid. The
[operation tests](../../tests/interactive/imagetool/test_provenance.py)
also compare execution and copied Python on NumPy and Dask arrays.

Local checks passed for 1,314 graph, provenance, replay and module tests,
99 analysis tests, 33 ImageTool tests and 83 Manager tests. GUI tests used
PyQt6. Ruff, import checks, mypy, the test partition, plan links and the
HTML build passed. [ROI CI](https://github.com/kmnhan/erlabpy/actions/runs/49102408524)
passed on both Qt bindings.

### 17. New Window and Open Associated Coordinate (complete)

The [plot menu](../../src/erlab/interactive/imagetool/plot_items.py) now
submits the selection to the Manager before creating a child. Previously,
the plot calculated the result and the Manager attached a separate source
description. The child now follows the parent's displayed revision through
Refresh and workspace reopen. A standalone window applies the same selection
to the public data.

- **New Window** records the current cursor cut, bin and optional Alt or
  Option crop. For a uniform grid the slicer can record the physical center
  and width with `qsel`. If a hidden axis is nonuniform, it records indices
  and averages the binned axes. A whole plot with no cuts uses a shallow
  view of the protected input. It still has a recorded parent.
- **Open Associated Coordinate** opens a one-dimensional coordinate directly.
  For a multidimensional coordinate, **Full Coordinate** ignores the cursor,
  bin and crop. **Displayed Profile** uses all three. The
  [public call](../../src/erlab/analysis/transform.py) checks the coordinate
  name and expected plot dimensions. It keeps float32 values and converts
  other real values to float64 for ImageTool. A missing label cannot silently
  become an index. Older records without plot dimensions keep the original
  xarray lookup.
- **Copy Full Code** keeps the output name when a nested tool starts from
  a whole plot. For a connected [watched input](../../src/erlab/interactive/imagetool/manager/_details_panel.py),
  it can use the notebook variable and repeat the original cast and rename.
  The recorded revision and the current variable must match. A stale input,
  disconnected watch or name conflict requires a named checkpoint.

The [Manager tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
reopen a selection and both coordinate results after the coordinate disappears.
The selection can refresh independently. Each failed coordinate update keeps
the last result and its copied Python until the coordinate returns. Other
tests cover filters, integer coordinates, a shifted grid, nested tools,
[watched inputs](../../tests/interactive/imagetool/manager/provenance/test_watched_tools.py),
literal coordinate names and lazy Dask arrays.

Local checks passed for 1,321 graph, provenance, replay and module tests,
136 analysis tests, 32 ImageTool tests and 41 Manager and slicer tests.
GUI tests used PyQt6. Ruff, import checks, mypy, the test partition, plan
links and the HTML build passed.
[Plot window CI](https://github.com/kmnhan/erlabpy/actions/runs/49103725282)
found eight [color tests](../../tests/interactive/test_colors.py) that still
called the old window helper. They now use the plot actions in standalone
windows and in the Manager. All 110 color tests passed locally with PyQt6.

### 18. Chunk, Auto Chunk and Load Into Memory (complete)

Previously, the [Dask menu](../../src/erlab/interactive/imagetool/viewer.py)
recorded a change only if the Manager already had a recipe for the window.
Other windows could lose the chunk sizes on Reload. Loading data into memory
could also modify the input array in place.

The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
now records each change on the source revision before it applies the accepted
filter. A stale result keeps the inputs that produced it. Refresh repeats the
change on the updated inputs. The view keeps its axes, cursor and limits.
An unfiltered figure can keep its reference to the same values. Calculations
use a new revision because chunk boundaries can affect reductions.

- **Chunk** and **Auto Chunk** use the same
  [operation](../../src/erlab/_provenance/_operations/_selection.py). Automatic
  axes use the saved Dask settings in the application and in Copy Full Code.
  A different input shape can give different chunk sizes. Automatic sizes
  require both `array.chunk-size` and `array.chunk-size-tolerance`, even
  for one automatic axis. Explicit sizes need neither setting.
- **Load Into Memory** computes a separate result. If the Manager cannot
  install it, the previous source, chunks and filter remain available.
  A verified file can stay lazy during chunking. For a lazy input without
  a reproducible origin, the first [checkpoint](../../src/erlab/_provenance/_checkpoint.py)
  can require a full read to preserve the original values.
- Standalone windows record the same calls for Reload. Older live children,
  scripts and loaders keep their existing Refresh bindings. Changing the
  chunks does not execute a stored script or grant permission to run it.

The [menu tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
compare the displayed array and its chunks with executed Copy Full Code
before and after Refresh. They cover cancellation and failed installations.
The [file tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
save and reopen a workspace, replace the file and verify that old code
rejects the new file. Reload then records the new version.

Local checks passed for 1,326 graph, provenance, replay and module tests,
41 ImageTool tests and 101 Manager tests. GUI tests used PyQt6. Ruff,
import checks, mypy, the test partition, plan links and the HTML build
passed. [Dask menu CI](https://github.com/kmnhan/erlabpy/actions/runs/49105619820)
found a replacement test double that rejected the `auto_compute` argument.
The test now checks the argument and passes locally.

### 19. DerivativeTool and missing values (complete)

Previously, [DerivativeTool](../../src/erlab/interactive/derivative.py)
could replace missing values before it recorded the input. The preview
and its exported calculation also used separate implementations.

The tool keeps the original input. When the input contains missing values,
[`FillNaOperation`](../../src/erlab/_provenance/_operations/_analysis.py)
calls `DataArray.fillna(0.0)` before interpolation or smoothing. Refresh
checks the new input again. The tool reuses the preprocessed data when
only the derivative changes. A successful calculation records the steps
and xarray settings together. A failure leaves the last result intact.

The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
records the selection and accepted preview without repeating the calculation.
Open in ImageTool follows that preview and transposes it back to plot order.
Copy Full Code on the tool reproduces the preview. On an output it reproduces
the displayed result, even if the input or smoothing has since changed.
Connected notebook variables and verified file loads can supply the input.
If the input cannot be verified, the user supplies a name for the recorded
array. Workspaces preserve axes that had no coordinate labels.

The Manager still updates the tool's named input. The graph records the
accepted result and controls its ImageTool output. Other ToolWindows and
the separate plot context menu retain their existing behavior. A later
step must check when restoring previous settings can clear a stale state.

Local checks passed for 1,329 graph, provenance, replay and module tests,
96 DerivativeTool and ImageTool tests, six ToolWindow tests, 55 Manager
tests and 275 workspace array and format tests. GUI tests used PyQt6.
The tests cover stale and current results after reopen, failed publication,
Auto, repeated smoothing, missing values and replay after the editor closes.
Ruff, import checks, mypy, the test partition, plan links and the HTML build
passed. [DerivativeTool CI](https://github.com/kmnhan/erlabpy/actions/runs/49108098664)
found three outdated tests. They now supply the checkpoint name, provide
a graph on the test Manager and check both labeled and unlabeled axes.
All 390 affected cases passed locally with PyQt6.

### 20. Model fits and fitted edge correction (operation definitions complete)

Previously, the fit operation and its generated Python each implemented
normalization, weights and output masks. One Fit2D output still used a
script for a supported fit. The edge dialog calculated the correction
separately and could load a stored model before asking for approval.

- [ModelFitOperation](../../src/erlab/_provenance/_operations/_core.py)
  now calls [`era.fit.fit_parameter`](../../src/erlab/analysis/fit/_parameter.py).
  The call records the model, initial values, constraints, method and
  evaluation limit. A weighted fit applies the recorded selections to
  the uncertainty input. If the curve is normalized, the uncertainty
  scales by the absolute value of the same factor. The output for a
  subsequent weighted fit excludes nonfinite values and nonpositive or
  nonfinite errors. This also works when the first fit was unweighted.
- [CorrectWithEdgeOperation](../../src/erlab/_provenance/_operations/_analysis.py)
  uses one public call for the dialog, Refresh and copied Python.
  [Correct With Edge](../../src/erlab/interactive/imagetool/dialogs.py)
  records the coefficients of a single recognized ERLab polynomial or
  2D Fermi edge. Refresh evaluates them at the new angles. With Shift
  Coordinates off, the correction keeps the original energy grid.
- [File review](../../src/erlab/interactive/utils.py) checks the selected
  bytes before model decoding. Replacing the file during review cannot
  change the model that runs. Approval applies only to that load.
  Both recorded operations check the owner's permission before evaluating
  stored expressions or decoding a serialized model. Copy Full Code
  leaves serialized models unavailable. A custom model can use the same
  parameter names as a polynomial, so those names cannot establish its type.

Milestone 21 covers publication of the parameter outputs. Previously saved
serialized edge fits retain their existing approval and replay rules.

Local checks passed for 1,332 graph, provenance, replay and module tests,
111 analysis tests, 257 Fit2D tests, 101 utility and Fit1D tests and
196 ImageTool and Manager tests. GUI tests used PyQt6. The tests execute
copied Python, change the uncertainty input and check all three placements
with both coordinate settings. They also reopen a stale correction before
Refresh and reject approval for changed content. Ruff, import checks,
mypy, the test partition, plan links and the HTML build passed.
[Fit and edge correction CI](https://github.com/kmnhan/erlabpy/actions/runs/49110979812)
passed on both Qt bindings.

### 21. Fit2D parameter outputs (complete for supported fits)

A fit can produce several ImageTools. For example, the slope values and
their standard errors must stay paired when the user selects the intercept
in the plot. A second fit can change every column. With Auto off, each
window must keep its original data and copied code until the user updates it.

- [Fit2D](../../src/erlab/interactive/_fit2d.py) starts and cancels workers
  and accepts each completed curve. It checks the target curve, configuration
  and both input bindings before accepting a result. The recorded starting
  values come from each fit, including values propagated from an earlier
  curve. Later edits to the controls cannot change those starting values.
- The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
  records the scan and any uncertainty as separate inputs with their own
  revisions and selections. The [graph](../../src/erlab/_provenance/_graph.py)
  keeps one table per accepted revision while a result needs it. An output
  can still read this table after promotion, closure of the editor or
  [workspace reopen](../../src/erlab/_provenance/_document.py).
- [Each output](../../src/erlab/_provenance/_operations/_core.py) follows
  the table by parameter name and quantity. A subsequent weighted fit reuses
  the two input windows without prompting. Its values exclude points without
  a finite, positive standard error. Copy Full Code on an output reproduces
  that column. Copy Full Code on the editor still produces the fit dataset.
- A partial fit leaves gaps in the table. For missing rows, mixed settings
  or unverified input bindings, keep the accepted data as a checkpoint.
  A single fit of all curves would give a different result. Older fits,
  custom models and direct weights retain the previous publication path.

The [Manager tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
block fitting during publication, workspace reopen and Refresh. They execute
the copied Python for the original and updated outputs. The
[weighted fit test](../../tests/interactive/imagetool/manager/provenance/test_watched_tools.py)
also checks the exact input revisions, error mask and window reuse.
Local checks passed for 1,333 graph, provenance, replay and module tests,
116 analysis tests, 260 Fit2D tests, 80 DerivativeTool tests and 249
ImageTool, Manager and utility tests. GUI tests used PyQt6. Ruff, import
checks, mypy, the test partition, plan links and the HTML build passed.
[CI](https://github.com/kmnhan/erlabpy/actions/runs/49240556683) passed
on both Qt bindings.

### 22. Fit2D parameter plots in Figure Composer (complete for supported fits)

A parameter plot must show the values and errors from the fit the user
added to the figure. After a new fit, Copy Full Code must still reproduce
the original plot until the user refreshes its source.

- The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
  supplies a copy of the accepted table and a recipe with its recorded
  inputs. Standalone [Fit2D](../../src/erlab/interactive/_fit2d.py) uses
  the same table calculation. Neither path fits the curves again.
- [Figure Composer](../../docs/source/reference/gui/figure-composer.md#sources)
  keeps the numeric snapshot with the figure. The link to Fit2D lets the
  user refresh the source explicitly. It adds no calculation to the graph.
  A partial fit leaves gaps. Mixed settings or missing inputs can prevent
  replay even when the plotted values are available.
- [Copy Full Code](../../src/erlab/interactive/_figurecomposer/_codegen.py)
  reuses the recorded model fit. Both the figure and the generated Python
  use [`era.fit.parameter_dataset`](../../src/erlab/analysis/fit/_parameter.py)
  to read the values and keep only finite, positive standard errors.
  This removes the separate row extraction and script
  step for supported Fit2D plots. Standalone plotting code still accepts
  a dataset. Fit1D, older fits, custom models and direct weights keep
  their existing replay paths.

The [Manager test](../../tests/interactive/imagetool/manager/figurecomposer/test_fit_manager.py)
compares both parameter windows with a weighted fit and executes the
figure code before and after workspace reopen and Refresh. The
[standalone test](../../tests/interactive/imagetool/manager/figurecomposer/test_source_types.py)
checks partial and mixed fits, edits after fitting and a scan dimension
named `param` without a coordinate. A
[file input test](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
executes the saved source recipe after the Manager closes.

Local checks passed for 598 Figure Composer tests, 549 Fit1D and Fit2D
tests, 205 Manager provenance tests and 116 analysis tests. GUI tests
used PyQt6. Ruff, import checks, mypy, the test partition, plan links and
the HTML build passed.
[Figure Composer CI](https://github.com/kmnhan/erlabpy/actions/runs/49257874320)
passed on both Qt bindings.

### 23. DenoiseTool and MeshTool outputs (complete)

The tools decide when a result is ready. The Manager records the arrays,
input revisions and settings from that run. Changing a control leaves
the existing windows and their copied Python unchanged. After the next
successful run, Refresh or Auto updates each window independently.

- [DenoiseTool](../../src/erlab/interactive/_dntool.py) discards a late
  completion if the input binding has changed. Undo can leave the tool
  without a result. An existing window keeps its last array and waits for
  a new result. Viewing the saved array does not require the custom model
  file. Running inference or executing the copied Python requires that file.
- [MeshTool](../../src/erlab/interactive/_mesh.py) calls
  `era.mesh.remove_mesh` once for **Go!**. The full corrected scan and
  the two-dimensional mesh have different output IDs. The saved tool
  includes both arrays and the plots from that calculation. Changing
  padding updates the input FFT. It leaves the accepted results intact.
  After a change of input or a restore from a file without results, select
  **Go!** to calculate them. Shifted or averaged plot views and FFT images
  remain snapshots when opened from the plot menu.
- The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
  publishes the pair together. The [graph](../../src/erlab/_provenance/_graph.py)
  keeps the selected output through duplication, close and workspace
  restore. A mesh window alone does not keep the full corrected scan
  after the tool closes. Editing a calculation in an output history starts
  from its recorded operands and leaves the editor and siblings unchanged.

The [DenoiseTool tests](../../tests/interactive/imagetool/manager/provenance/test_watched_tools.py)
cover Undo, Redo, Auto and independent history edits. The
[MeshTool tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
reopen two stale windows, refresh only the mesh, execute both Python
exports and count the calls to mesh removal. The
[graph tests](../../tests/test_provenance_graph.py) check named outputs
after duplication, close and restore.

Local checks passed for 1,334 graph, provenance, replay and module tests,
187 tool and Figure Composer tests, 390 workspace tests and 723
Manager provenance tests. The focused run after the retention change
passed 29 tests. Local GUI tests used PyQt6. Manager tests use a substitute
for model inference and run the mesh calculation. Ruff, import checks,
mypy, the test partition, plan links and the HTML build passed.
[DenoiseTool and MeshTool CI](https://github.com/kmnhan/erlabpy/actions/runs/49268138990)
passed on both Qt bindings.

### 24. Accepted results in workspaces (complete)

Previously the graph saved a checkpoint for each accepted result and
the tool embedded the same array in its own dataset. The graph now
owns the denoised image, corrected scan and extracted mesh in a managed
workspace. This change adds no Manager action or operation type.

- The [workspace writer](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py)
  records completed results before it captures the graph, even if the
  user has never opened an output. Each saved tool item refers to its
  primary or named result. The FFT plots, mask and optional shift stay
  with MeshTool. A standalone [tool file](../../src/erlab/interactive/utils.py)
  still embeds the input and accepted results.
- The [reader](../../src/erlab/interactive/imagetool/manager/_workspace/_loading.py)
  uses the incoming graph for a visible editor. A hidden editor uses its
  own graph entry when it opens, including after import assigns new IDs.
  A missing checkpoint gives an error. Opening a result never starts
  inference or mesh removal. Older embedded results remain readable and
  migrate when the opened editor is saved. Hidden older tools can stay
  unchanged until opened.
- A direct output uses the [recorded input](../../src/erlab/_provenance/_graph.py)
  of its own revision. The [HDF5 writer](../../src/erlab/interactive/imagetool/manager/_workspace/_arrays.py)
  can link its variables to an existing checkpoint on a later save.
  Window metadata stays separate. Other arrays still require matching
  data, dimensions and metadata. A stale window retains the older result.
  Lazy arrays are not read to look for matches.

Measured file sizes with compression disabled for a synthetic 64 × 256 × 256
float64 scan. The corrected scan was 32 MiB and the mesh was 0.5 MiB.
Both versions used the same data and mesh settings.

| Open outputs | Before (`5ce8ca963`) | Graph storage |
| --- | ---: | ---: |
| Corrected scan | 98.1 MiB | 65.6 MiB |
| Corrected scan and mesh | 98.1 MiB | 65.6 MiB |

The [workspace tests](../../tests/interactive/imagetool/manager/workspace/test_saving.py)
count physical datasets after first save, Save As and an incremental
save. They also check an older embedded result and import with conflicting
IDs. The [DenoiseTool](../../tests/interactive/imagetool/manager/provenance/test_watched_tools.py)
and [MeshTool](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
tests reopen standalone files after the Manager closes.

Local checks passed for 1,334 graph and replay tests, 1,539 workspace
tests and 671 tool, utility and Manager tests, including the new cases.
GUI tests used PyQt6. Ruff, import checks, mypy, the test partition,
plan links and the HTML build passed. The
[PR checks](https://github.com/kmnhan/erlabpy/pull/682/checks) cover
both Qt bindings.

### 25. Shared result declarations (complete)

The first implementation asked each editor to declare its ImageTool
outputs, build the graph preview and list the arrays to save. These lists
could diverge. A contributor could accidentally save a second copy or
restore an output from the wrong revision.

- [ToolWindow](../../src/erlab/interactive/utils.py) now uses one
  `ToolImageOutputDefinition` per direct result. Its `result_key` identifies
  the saved array. One result is primary. The others set
  `additional_result=True` and use their stable output IDs. Declaration
  order has no effect. The same data methods supply the graph, standalone
  exports and Save As recovery.
- The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
  publishes the complete set with its accepted inputs and execution
  settings. The [graph](../../src/erlab/_provenance/_graph.py) keeps a
  checkpoint for each array even without a replay recipe. Clearing the
  set leaves earlier output windows on their recorded revisions. The
  [writer](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py)
  checks the result keys before saving references. Existing workspace
  markers and standalone files keep their format. Version 3.30.1 stored
  the result in the editor. After the user opens the editor, the next
  save moves that result into the graph without running the tool again.
- [DenoiseTool](../../src/erlab/interactive/_dntool.py) and
  [MeshTool](../../src/erlab/interactive/_mesh.py) now use this shared
  path. The [contributor guide](../../docs/source/contributing/interactive-tools.md)
  distinguishes direct results from views and calculations made on demand.
  A Fit2D parameter selection still reads the shared table. DerivativeTool
  still transposes its preview. Fit models, FFT diagnostics and independent
  figure snapshots remain with their editors.

The [workspace test](../../tests/interactive/imagetool/manager/workspace/test_saving.py)
uses a separate calibration tool with two accepted arrays and a plot
calculated on demand. It checks the empty state, physical dataset counts,
workspace restore, clearing the results and opening an export after deleting
the workspace. The [declaration tests](../../tests/interactive/test_utils.py)
reject ambiguous keys and incomplete results.

Local checks passed for 1,335 graph and replay tests, 1,545 workspace
tests, 679 tool, utility and Manager tests and 629 derivative and fit
tests. Five file copy tests require Linux or Windows. Local GUI checks
used PyQt6. Ruff, import checks, mypy, the test partition, plan links
and the HTML build passed. The
[PR checks](https://github.com/kmnhan/erlabpy/pull/682/checks) cover
both Qt bindings.

### 26. KspaceTool conversion (complete)

[KspaceTool](../../src/erlab/interactive/kspace.py) records the input
coordinates, analyzer configuration, work function, inner potential,
normal emission angles, angle scales, target grid and Jacobian setting.
The preview can show one slice while the output uses the full scan.
The editor keeps the original scales so a reset to one survives reopening.

The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
stages changes to the output recipe after the editor has finished a series
of changes. With Auto off, the output and Copy Full Code keep the last
conversion. Refresh checks the memory budget before conversion. Reverting
an edit can reuse the displayed result if the input is still current.
The [graph tests](../../tests/test_provenance_graph.py) check a pending
edit across save and restore, reversion and replacement of the input.
The [Manager tests](../../tests/interactive/imagetool/manager/test_mainwindow.py)
check the conversion group, copied Python and updates to an open output.
The [first CI run](https://github.com/kmnhan/erlabpy/actions/runs/49300826653)
passed those tests and found two tutorial failures. The tutorial still
expected a separate input row for the coordinate correction. The
[tutorial](../../src/erlab/interactive/imagetool/manager/_tutorial/controller.py)
now shows the correction and both conversion steps together. The
[workflow test](../../tests/interactive/imagetool/manager/test_tutorial_controller.py)
checks the types and order of the three operations on the clipboard.

### 27. GoldTool model and outputs (complete)

[GoldTool](../../src/erlab/interactive/fermiedge.py) records the input
and settings when the user starts fitting the energy distribution curves.
Closing the tool, cancelling the fit or replacing its input invalidates
the job. Changing the region or controls while the job runs does not
rewrite the settings that produced the accepted edge centers.

The [fit operation](../../src/erlab/_provenance/_operations/_analysis.py)
records the polynomial or spline fitted to those centers. The graph
retains the coefficients and, for a spline, the knots. The editor needs
the centers and their uncertainties for residuals and for changes to the
model. Standalone files include these data and the submitted settings.
An older file without fit settings can supply a result as a checkpoint.

The polynomial model can still supply parameters when the optimizer
reports a convergence failure and the summary table contains NaNs.
Use the parameters of the displayed curve when the fit object is available.
The [numerical tests](../../tests/analysis/test_gold.py) check both the
evaluated edge and the corrected spectrum on another grid after a file
round trip.

Each output follows the fit and uses an exact target revision. Shift
coords affects only the corrected spectrum. Opening or refreshing the
edge and correction does not repeat the fits of individual spectra.
The [Python guide](../../docs/source/how-to/python/fermi-edge-correction.md)
shows how to reuse the same model on a different grid.

The [replay tests](../../tests/interactive/imagetool/test_replay_graph.py)
execute both operations for polynomial and spline fits. The
[Manager tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
exercise separate targets and independent updates across workspace restore.
The [tool tests](../../tests/interactive/test_fermiedge.py) cover worker
completion, cancellation, input replacement and standalone files.

### 28. Console snapshots and replacement (API complete)

In the [console](../../src/erlab/interactive/imagetool/manager/_console.py),
`tools` lists the available windows and their indices. The startup examples
use `tools[0]` directly. Assigning `result = tools[0] + 1` leaves window 0
unchanged. Calling `tools[0].replace(result)` updates that window and
keeps the calculation. The input stays bound to the revision used for
the calculation, so the result cannot depend on itself.

Use `tools[0].snapshot()` or `result.snapshot()` to edit an independent DataArray.
For Dask arrays this preserves lazy evaluation. Passing a plain DataArray
to `tools[0].replace` starts a new history with a checkpoint. The Manager captures
the values at replacement and preserves the chunk sizes. This prevents a
later change to a delayed input from changing the displayed result.
The existing `tools[0].data` getter remains available. The setter delegates
to `replace`. Use `tools[0][key] = value` to record an item edit directly.

The [console tests](../../tests/interactive/imagetool/manager/test_console.py)
check editable copies, filtered inputs, executed Python, failed replacement,
delayed inputs and Reload. The [workspace tests](../../tests/interactive/imagetool/manager/workspace/test_pending.py)
cover both methods on a hidden window after reopening a workspace.
The [Manager guide](../../docs/source/reference/gui/manager.md) shows when
to use each method.

### 29. Console calculations and publication (complete for supported calls)

A handle reads the window when the operation runs. A result retains the
values it used. For example, to compare a scan with an earlier calculation,
keep the result in a variable and edit the window.

```python
earlier = tools[0] * 2
tools[0][0, 0] = 0
difference = tools[0] - earlier
difference.qshow()
```

- The [console](../../src/erlab/interactive/imagetool/manager/_console.py)
  captures the displayed revision, including the accepted filter. A saved
  method such as `select = tools[0].isel` reads the current revision when
  called. A coarsening operation keeps the input selected before reduction.
- The [graph](../../src/erlab/_provenance/_graph.py) keeps operand order,
  repetitions, shared intermediate calculations and the xarray options for
  each step. Refresh follows the current read of window 0 and keeps the
  earlier read fixed. When the window has changed again, the most recent
  read follows it. A result opened after its input closed keeps that input.
- The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
  commits a bare expression, `itool`, `qshow`, `replace` and item assignment
  through the same installation path. A replacement keeps the window and
  its children. Replacing a tool output releases its output ID. The tool
  can open a new output without overwriting the console result.
- ImageTool displays a Boolean mask as numbers. Recording this conversion
  keeps addition of two displayed masks consistent on Refresh. Selecting
  axes in the reduction dialog also becomes part of the calculation.
- A Python helper receives ordinary handles. The graph records the operations
  that ran, including the chosen branch and any scalar settings. The console
  no longer replaces function objects or records their source. The supplied
  `xr` and `era` aliases and `tools.apply` share one dispatch path. An
  unsupported operation asks for `snapshot()` before it runs.
- A [workspace](../../src/erlab/_provenance/_document.py) saves revisions
  reachable from its windows and retained inputs. An unpublished variable
  alone cannot add a closed input to the file. Refresh keeps a closed
  calculation's last values. Reload can rebuild it if all its inputs lead
  to closed files. A pin, a live input or an in-memory checkpoint keeps
  the closed calculation fixed.

The [console tests](../../tests/interactive/imagetool/manager/test_console.py)
execute copied Python. The [dependency tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
check delayed publication, replacement through a descendant, repeated inputs
and workspace restore. The [trust tests](../../tests/interactive/imagetool/manager/workspace/test_trust.py)
check that a native calculation grants no permission to run an older script.

Local checks passed for 1,373 graph and operation cases, 979 Manager
provenance cases and 1,651 console and workspace cases. Five file tests
need Linux or Windows. The GUI runs used PyQt6. The HTML build, Ruff,
mypy, package import check and test partition passed.

### 30. Refresh and Reload with mixed inputs (verified paths)

Suppose a script doubles a scan and a console calculation adds the scan
again. If the file changes, Reload must use the new scan three times.
Previously the script could read the old scan before the graph read the
new one. Refresh could also miss a stale calculation upstream of the
script because the displayed values had not changed yet.

- The former dependency index (superseded in section 75)
  asks the graph which windows a result follows and which results follow it.
  After an input edit, history still identifies the values on screen.
  The input summary, badges and cycle checks use the next bindings.
  Older named inputs keep their own index. A stale calculation blocks
  Auto across this boundary until the older input has updated.
- The [Manager](../../src/erlab/interactive/imagetool/manager/_lineage.py)
  shares completed file reads between the script and the graph. It checks
  the files needed by selected graph results before starting a grouped
  Reload. A missing grid file stops that command. Refresh can still use
  the grid saved when its window closed.
- The [graph](../../src/erlab/_provenance/_graph.py) rebuilds a closed
  calculation from its recorded file inputs. A duplicate can still follow
  a different live input, even if both windows last showed the same revision.
  A fixed revision, a live input or a checkpoint in memory keeps the
  closed calculation fixed.
- Replacing an older child with Shift or Interpolate preserves its parent
  selection, axis order, name and Auto setting. The child must be current
  and its selection must be reproducible from built-in steps. Otherwise
  refresh it first or open a new result. Paste in the same Manager keeps
  the other window as an input. The [saved recipe](../../src/erlab/_provenance/_document.py)
  keeps the choice of data for a later Paste. The Shift dialog uses source
  data and a console Shift uses displayed data. If an older replacement
  recorded neither choice, Paste retains the previous default of displayed
  data.
- A [watched update](../../src/erlab/interactive/imagetool/manager/_actions.py)
  reads a delayed scan once, converts it to the display type, then applies
  the metadata edits and accepted filter. A rejected update keeps the old
  result and history. Copy Full Code can use the notebook variable again
  after the Manager accepts a new scan.

The [graph tests](../../tests/test_provenance_graph.py) distinguish a closed
branch from a live copy. The [dependency tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
cover a shared file, an upstream change, an imported hidden input and a
pending change of input. The [dialog tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
and [clipboard tests](../../tests/interactive/imagetool/manager/provenance/test_clipboard.py)
check replacement, Paste, workspace reopen and executed Python.
The [watch tests](../../tests/interactive/imagetool/manager/provenance/test_watched_tools.py)
combine notebook scans with open and closed files.

The shared file test writes a new scan to disk. It checks that Refresh
reads no files and that Reload reads the file once. Both the script output
and the final sum must agree with the same scan. A second test changes a
window upstream of the script with Auto off. Both results must become
stale before Refresh and show the new values afterwards.

Section 31 covers publication of older inputs and the result together.
The missing file check covers known paths. A file can still change while
the command runs.

Local checks passed for 666 graph, replay and module cases, 1,010 Manager
provenance cases, 572 Manager and console cases and 1,547 workspace cases.
Five file tests need Linux or Windows. The GUI tests used PyQt6. The HTML
build, Ruff, mypy, package import check and test partition passed.

### 31. Publishing mixed calculations together (verified paths)

Suppose a script doubles a scan and the console adds the scan again.
Previously a failed sum or a cancelled Reload could leave the first two
windows on a new scan and the sum on the previous scan. All three windows
now keep their data until the complete calculation succeeds and the user
accepts any cursor resets.

- The [graph](../../src/erlab/_provenance/_graph.py) plans the live inputs
  of older steps before evaluation. A script or parent selection uses the
  proposed source or display revision. The graph shares the calculation
  across input roles and applies the accepted display filter once. Refresh
  uses the scan in memory. Reload reads the shared file once.
- The [Manager](../../src/erlab/interactive/imagetool/manager/_lineage.py)
  groups related selected calculations and lists the affected views in one
  dialog. Replace installs the proposed results together. Cancel discards
  them. Open as New keeps the original windows and stores the older input
  at the revision used for the new calculation. Selecting a source with
  its dependents opens the selected source. Selecting only two results that
  share an input opens both results.
- The [installer](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
  checks for changes to the input bindings and extension approvals after
  the dialog. It retains the previous windows, revisions and code approval
  until all window and workspace changes succeed. An older script still
  requires permission to run.
- [DerivativeTool](../../src/erlab/interactive/derivative.py) prepares its
  preview from the proposed scan. A scan with missing values can add a
  fill step. A failure restores the previous preview, inputs and undo history.
  A background job still owns acceptance of its result. An explicit update
  of its output can wait for that job. A calculation that needs an unavailable
  result must wait until the tool has accepted one.

The [graph tests](../../tests/test_provenance_graph.py) cover shared inputs,
cancellation, failure and retry. The [Manager tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
check the same decisions after a file change, including a failed workspace
approval update. They reopen a workspace and execute Copy Full Code for
the independent result. The [dialog tests](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
check an edited selection during confirmation, filtered slices, disabled
and enabled Auto, and failures after a derivative preview is ready.

The transaction covers Manager data and provenance for the requested
calculation. Independent requests and background jobs have separate
decisions. The Manager cannot reverse external effects of approved Python
code, such as writing a file.

Across the local runs, 673 graph, replay and module tests, 1,022 Manager
provenance tests, 569 Manager and console tests, 80 derivative tests and
1,547 workspace tests passed. The GUI tests used PyQt6. Five file tests
need Linux or Windows. The HTML build, Ruff, mypy, package import check,
test partition and local plan links passed.

### 32. Recovering calculations from older workspaces (verified paths)

Suppose you interpolate a scan onto a second window's grid and then crop
the result. The grid changes before you save the workspace. On import,
the crop still shows the values calculated with the old grid. Copy Full
Code uses that grid. Refresh uses the new grid and keeps the original
scan fixed. Importing the workspace twice gives each copy its own grid
and result. Refreshing one copy leaves the other stale.

- The [workspace loader](../../src/erlab/interactive/imagetool/manager/_workspace/_loading.py)
  reassigns colliding window and revision IDs before it restores the
  dependencies. A saved graph takes precedence. For older documents,
  the [importer](../../src/erlab/interactive/imagetool/manager/_workspace/_migration.py)
  checks the recorded operations, input roles, revision IDs and snapshot
  tokens. It processes parents first. Tree placement alone creates no edge.
- The [conversion](../../src/erlab/_provenance/_migration.py) supplies
  the same [document reader](../../src/erlab/_provenance/_document.py)
  used for native graphs. An `Application` records the actual operands.
  Its `Recipe` follows an explicit live window, pins a fixed input or
  rebuilds an earlier step. A fixed input uses its resolved checkpoint if
  one survives. Otherwise its recorded selection runs once on the raw input.
  A fresh child with an explicit parent selection uses the graph for
  subsequent updates. A stale child without its earlier parent revision
  keeps its old binding.
- A supported xarray load must identify one array, a Dataset variable or
  a DataTree node and variable. A position in a Dataset cannot establish
  the variable name. A transformed file needs its original checkpoint and
  a matching chain of edits. The current file cannot prove the contents
  of an earlier revision. Opening the document neither reads that file
  nor claims a verified file version.
- A hidden ImageTool can supply its
  [checkpoint](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py)
  from the saved payload. No window or signal array is needed to register it.
  Save writes an independent revision. Revert binds the original revision
  before publishing the change, so Save As can release the old workspace.
- An unrecognized operation in an older history leaves the saved data
  and a label with the operation name. It provides no executable recipe.
  The same rule applies to an unknown producer inside a named input.
  Stored Python, extensions, operations that require approval, and legacy
  replay contexts retain their existing review and execution paths.
  A live input outside the supported set stays on the compatibility path.
  It must never silently become a fixed input.

The [loading tests](../../tests/interactive/imagetool/manager/workspace/test_loading.py)
change a file before opening the old document, then compare saved values,
operation order, Refresh and Reload across a second save. The
[dependency tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
execute copied Python before and after Refresh, check independent imports
and shared inputs, and deny execution of an older script. The
[pending window tests](../../tests/interactive/imagetool/manager/workspace/test_pending.py)
check deferred reads. The [approval tests](../../tests/interactive/imagetool/manager/workspace/test_trust.py)
check that Save As preserves the locations of stored code. They also check
Revert with and without an outstanding save snapshot.

The broad local runs passed 673 graph, replay and module tests, 1,024
Manager provenance tests, 569 Manager and console tests and 1,555 workspace
tests. Five file tests require Linux or Windows. The GUI tests used PyQt6.
After the changes to approval handling and fixed selections, 25 focused
cases and a further run of 173 workspace and wrapper checks passed.
The HTML build, Ruff, mypy, package import check, test partition and
all 187 local plan links passed.

### 33. Dependency tracking and workspace snapshots (verified paths)

Suppose a result sits under scan A. You change its input to scan B and
leave the old result on screen. A change to scan A must not make a later
selection unavailable. A calculation that depends on this result must
check for cycles through scan B, even before Refresh.

- The former dependency tracker (superseded in section 75)
  uses the current recipe for cycle checks, input labels, status and reverse
  lookups. It follows earlier steps and stops at fixed inputs. It removes
  old index entries when the graph takes over. It no longer builds script
  input records or copies pending edits for these queries.
- The [Manager](../../src/erlab/interactive/imagetool/manager/_lineage.py)
  reads a parent array only when a loaded legacy selection needs it.
  Siblings share that read. A hidden child can become stale without opening
  a window. An older tool can supply its own output. The graph still
  notifies legacy descendants of a stale result.
- The [workspace writer](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py)
  uses the saved graph's revision IDs for both the manifest and the data
  writes. It walks the graph once during serialization. The separate code
  approval check can inspect the graph before serialization. The writer
  [shares captured values](../../src/erlab/_provenance/_checkpoint.py)
  with the graph and owns a private copy of the metadata. A save snapshot
  keeps Dask arrays lazy. A request for editable data still gives the
  caller an independent copy. The [coordinate writer](../../src/erlab/interactive/imagetool/_serialization.py)
  checks variable names and dimensions before it constructs any coordinate
  arrays. It skips coordinates that belong to another variable.

#### Remaining uses of compatibility records

| Reader or writer | Information still needed |
| --- | --- |
| [Older workspace importer](../../src/erlab/interactive/imagetool/manager/_workspace/_migration.py) | A filtered window can have different source and displayed values. A window ID alone cannot establish both revisions or the layout used by the filter. Keep the saved input role and selection. |
| [History and clipboard](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py) | The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py) still supplies editable rows and portable input descriptions for Paste. Keep recorded operands separate from the next update. |
| [Import and Reload](../../src/erlab/interactive/imagetool/manager/_lineage.py) | A closed graph producer has retained revisions. A missing legacy producer can instead have a recorded file or a saved selection. Keep its identity separate on each import. Never infer a fixed input from an absent window. |
| [Tool outputs](../../src/erlab/interactive/imagetool/manager/_wrapper.py) | An output ID identifies what to request from an older editor. It cannot identify which preview was accepted. Keep the callback for outputs without a graph recipe. |
| [Revision writer](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py) | Include legacy references, selections and tool inputs along with graph checkpoints. Exclude revisions held only by temporary console calculations. |

The [dependency tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
disable input detail expansion during index and cycle checks. They rebind a
result, change the old parent's availability and add a child to an already
stale branch. The [snapshot tests](../../tests/interactive/imagetool/manager/workspace/test_store.py)
check two generations while a console expression holds the old scan.
They also change nested metadata on a custom index and release a graph
entry while a save still uses its arrays.

Across local runs, 673 graph, replay and module tests, 1,026 Manager
provenance tests, 571 Manager, console and tool tests and 1,560 workspace
tests passed. Five file tests require Linux or Windows. The GUI tests
used PyQt6. After the fixes for detached nodes, custom indexes and the
manifest test double, all 410 save, store, wrapper and tool cases in the
focused rerun passed. After the coordinate change, 458 checks passed,
including file round trips with spaces in coordinate names. Ruff, mypy,
the package import check, test partition and local plan links passed.

### 34. Filtered displays and recorded inputs (verified paths)

Normalize a scan, then use Aggregate to replace the window with a mean.
The mean still depends on the normalized scan. The graph can reproduce
that scan from the original values and the recorded filter. Previously
the Manager also kept the full filtered array and wrote it to disk.

- The [graph](../../src/erlab/_provenance/_graph.py) tracks the lifetime
  of the displayed values separately from the history. The last window
  to release a replayable filter lets the [revision store](../../src/erlab/interactive/imagetool/manager/_revisions.py)
  release its checkpoint. A second window or a temporary rollback owner
  can still hold the data. A permanent source or accepted tool result
  keeps its own checkpoint.
- History and Paste keep the revision ID, operation, settings and recorded
  inputs. Checking an action reads no array. Open Input can request an
  editable copy from the graph. Revert makes the selected values available
  as a checkpoint again. A legacy window that needs an independent history
  can claim an existing checkpoint or capture a replayed filter before
  the last graph owner closes.
- On reopen, the [loader](../../src/erlab/interactive/imagetool/manager/_workspace/_loading.py)
  checks which other windows, selections and tool inputs need the saved
  values. A native follower's description of the same graph edge does not
  give it a second claim. This check uses metadata and the imported IDs.
  The workspace format is unchanged.

The [editing tests](../../tests/interactive/imagetool/manager/provenance/test_operation_editing.py)
cover Open Input, Revert, repeated replacement, legacy ownership, editing
Aggregate, Paste on a stale result, execution of Copy Full Code and
Refresh after reopen. The [shared display tests](../../tests/interactive/imagetool/manager/provenance/test_restore_transforms.py)
check that releasing the second window and a rollback reference starts
no Dask work. The [placement tests](../../tests/interactive/imagetool/manager/test_mainwindow.py)
check that Nest and Detach retain the original filtered display.

Across local runs, 673 graph, replay and module cases, 1,033 Manager
provenance cases, 569 Manager and console cases and 1,560 workspace
cases passed. Five file tests require Linux or Windows. After the changes
to legacy capture and restore, all 830 cases in the focused rerun passed.
The GUI tests used PyQt6. Ruff, mypy, the package import check, the test
partition and all 205 local plan links passed.

### 35. Released workspace compatibility (verified paths)

Duplicate a scan with a refreshed slice in 3.30.1. Interpolate the second
slice onto the first slice's grid. The older writer used a single revision
ID for both slices. On import the second recipe overwrote the first.
Refreshing either slice could then use the second scan.

The [workspace importer](../../src/erlab/interactive/imagetool/manager/_workspace/_migration.py)
now resolves the saved window IDs before it builds each calculation.
The [revision store](../../src/erlab/interactive/imagetool/manager/_revisions.py)
keeps the original owner's revision and gives another calculation its own
ID over the same checkpoint. The importer associates a named input with
the copy only when the live window and the recorded revision both match.
Fixed inputs and earlier reads keep their recorded values. The importer
uses the available records without branching on the release number.

The [compatibility tests](../../tests/interactive/imagetool/manager/workspace/test_released.py)
open [five files from released writers](../../tests/interactive/imagetool/manager/workspace/released/README.md).
They check the saved values and bindings again after Save As and reopen.

| Saved workspace | Behavior |
| --- | --- |
| 3.27.3 Shift with a closed edge window | The edge has no checkpoint. Reload identifies the missing input. Copy Full Code reproduces the displayed shift when given the original edge. |
| 3.29.1 slice with a missing scan file | The saved scan and slice remain available. When the file returns with a different grid, cancelling Reload preserves both revisions. Retrying updates both windows. |
| 3.30.1 duplicated scan and slices | The parents can change independently. After a second save and reopen, the stale interpolation keeps its old values. Refresh uses the second slice as data and the first as its target. |
| 3.30.1 interpolation with a closed grid | The saved grid supports editing, Copy Full Code and Reload. The missing window stays visible in the dependency status. Importing another copy keeps the scans separate. |
| 3.30.1 MeshTool with changed settings | Both outputs keep their values and copied code. Opening the workspace runs no mesh removal. The [source dialog](../../src/erlab/interactive/imagetool/manager/_wrapper.py) explains that the parent needs a result. After recalculation, each output can update independently. |

On the duplicate fixture, section 34 and section 35 both opened the
original and saved files with zero checkpoint reads and zero arrays in
the revision cache. On local HDF5 storage, Save As kept one slice dataset
for the two revisions. The file grew from 98,233 to 100,426 bytes for
the separate history. This small example checks sharing only.

The local workspace run passed 1,566 cases. Five file tests require Linux
or Windows. All seven released workspace cases passed in the final focused
run, including the additional interpolation edit. Another 986 Manager and
utility cases and 673 graph, replay and module cases passed. The GUI tests
used PyQt6. Ruff, mypy, the import checks, test partition and all 210
local file links in this plan passed.

### 36. Performance and memory (measured workloads)

Opening a versioned 32 GiB scan and inspecting its coordinates read no
signal chunks. Selecting a single 16 MiB plane read four storage chunks.
At 10,000 rows a dependency lookup took 1.13 µs. Updating the same small
branch at 1,000 and 10,000 rows ran four calculations in both cases.
No unrelated checkpoint opened.

The [measurements](#measurements-for-section-36) cover these paths, live
input pairs, workspace recovery after a failed save and registered routines.
The [probes](../../scripts/benchmarks/provenance/README.md) run outside
the test suite. They check results and resource use without imposing a
timing threshold on CI. They use the existing reader and writer.
The ranges for live throughput overlap. Keep the occasional long cursor
gaps and peak process memory visible when changing the update path.

Ten focused tests passed for graph updates, file-backed reads, cancellation
and retry. The local GUI runs used PyQt6. Ruff, mypy, the import and test
partition checks, all 217 local file links in this plan and the seven
links in the probe instructions passed.

### 37. Compatibility retirement audit

A scan has five planes along `z`. Thin keeps every second plane. Aggregate
then replaces the result with the mean along `x`. Save the workspace, reopen
it and copy the steps to another Manager. The new scan must keep three
planes. With only the intermediate revision's history omitted, Refresh and
Copy Full Code still reproduced the original result. Copying the selected
steps lost Thin. Both the copied Python and Paste kept all five planes.
Reopening the destination and refreshing it kept the wrong calculation.

The [clipboard test](../../tests/interactive/imagetool/manager/provenance/test_clipboard.py)
executes the selected Python and sends the structured steps to a fresh
Manager after the first one closes. The other omission checks below used
temporary files or writers. They do not change the workspace format.

#### Decisions on smaller records

| Change | Evidence and limit |
| --- | --- |
| Omit `source` inside new Figure Composer `manager_node` references. Completed in section 38. | The recipe and variable key identify the source. The independent fit parameter snapshot stays fixed until the user refreshes the figure. |
| Use one ImageTool history attribute when a window needs its own description. Completed in sections 38 and 49. | Older writers repeated the same JSON in `manager_node_provenance_spec` and `itool_provenance_spec`. Removing both hid all three history rows before the window opened. The reader can now restore an exact match from the saved source. |
| Omit a node's `current_revision_id` only when the saved graph restores the same ImageTool source. Completed in section 39. | The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py) binds both source and displayed revisions on restore. Import must also remap the recorded inputs before it binds the windows. The [importer for older files](../../src/erlab/interactive/imagetool/manager/_workspace/_migration.py) still uses the saved revision ID to match a captured source. Keep the runtime binding. |
| Omit `manager_node_source_state` and `manager_node_source_auto_update` only on children that retain their recipe. Completed in section 40. | The [wrapper](../../src/erlab/interactive/imagetool/manager/_wrapper.py) reads stale state and Auto from the graph. A child that uses an editor callback still needs its own settings. Preserve them in exports without a graph and when a callback takes over again. |

#### Records with active readers

| Writer and saved information | Consequence of removal or required replacement |
| --- | --- |
| [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py) and [revision writer](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py) · `provenance_spec` | Sections 41 to 45 read transforms, groups, accepted display filters and named inputs from the graph for editing and [Copy and Paste](../../src/erlab/interactive/imagetool/manager/_details_panel.py). Section 46 records input labels separately. Sections 47 and 48 remove exact duplicates from the workspace and revision store. Keep descriptions that supply a calculation, a selection or a signed code location. |
| [Workspace revisions](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py) · `provenance_revisions` and `checkpoint_object_id` | This table indexes the saved arrays, including native graph checkpoints. Without the object IDs, [graph restore](../../src/erlab/_provenance/_document.py) rejected the file. The [store](../../src/erlab/interactive/imagetool/manager/_workspace/_store.py) also uses them during compaction. Keep the index and lazy reads when separating history from storage. |
| Revision owner, primary input and retention rule | Omitting `source_owner_uid`, `primary_revision_id` or `primary_checkpoint_required` separately allowed a single open. Importing the original alongside that copy failed the metadata check for a shared revision ID. Preserve ownership, input identity and checkpoint retention across both encodings before merging records. Keep rejecting genuine conflicts. |
| [Selection and file inputs](../../src/erlab/interactive/imagetool/manager/_workspace/_migration.py) · source role, filter, selection, producer and saved operand | Without the closed grid's checkpoint, Reload became unavailable in the 3.30.1 interpolation. Keep missing followers distinct from fixed inputs. Apply each selection once. A filtered display can differ from the source. A Dataset or DataTree variable needs an unambiguous name. [Import](../../src/erlab/interactive/imagetool/manager/_lineage.py) must remap closed inputs separately for each copy. |
| [Tool results](../../src/erlab/interactive/utils.py) · `manager_node_output_id`, `graph_result` references and accepted settings | Omitting the output ID removed the corrected scan from Update Existing. Omitting both result references skipped MeshTool during load. Omitting the [accepted operation and execution settings](../../src/erlab/interactive/_mesh.py) left its restored editor without a result. Preserve older callbacks and self-contained standalone files. |
| [Code approval](../../src/erlab/interactive/imagetool/manager/_workspace/_trust.py) · node, source, revision and graph locations | A workspace with two recorded scripts and one native console calculation had five signed script locations. Omitting the closed intermediate revision's description left four, even with the script visible elsewhere. Section 46 uses the same order and retained revisions for saved and live checks. Import checks approval at each new location. |

#### Verification

The normal writer passed 43 focused workspace and editing cases and all
71 clipboard cases on PyQt6. Two further runs each checked 40 cases with
one change to the writer. The Manager history attribute was omitted in
27 cases and the redundant node revision ID in 14. The other cases served
as controls. Both runs passed. Omitting the Thin description instead
made the clipboard test fail with five planes instead of three.

A save that changed only metadata dropped the duplicate attribute from
the active manifest and reused all five payload objects. The workspace
reopened with the same history without reading a checkpoint.
The mixed script example kept the same approval data after removing the
duplicate, opening a hidden window and saving again.

Nine Figure Composer cases passed with the reference name omitted.
The 3.24.0 and 3.30.1 writers and readers each passed two more checks
with that field omitted. These tests used each release's own files.

The section 36 local type check covered `src`. CI also checked the
benchmark scripts and found import and fixture errors. The
[updated commands](../../scripts/benchmarks/provenance/README.md) run
the same probes as modules inside each revision's archive. All five ran
against both revisions. Repository-wide mypy, Ruff, the package import
check and the test partition check passed.

### 38. One ImageTool history and shorter figure references

When a window needs an explicit history, workspace saves use
`itool_provenance_spec` for both the ImageTool window and the Manager.
Section 49 describes when the graph supplies this history instead.
The [writer](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py)
applies the same rule to visible windows, hidden windows and DataTree
exports. For a reused array, the [manifest update](../../src/erlab/interactive/imagetool/manager/_workspace/_format.py)
removes the old Manager copy without decoding unrelated attributes or
rewriting the array. The original HDF5 object and older generations can
still contain both copies. The active manifest supplies the current history.

The [reader](../../src/erlab/interactive/imagetool/manager/_workspace/_loading.py)
accepts either name. If an older file contains both, a valid Manager
history still takes precedence. An invalid Manager value falls back to
the ImageTool value. [Code approval](../../src/erlab/interactive/imagetool/manager/_workspace/_trust.py)
checks both saved descriptions independently of that choice. An import
with conflicting scripts cannot use the earlier signature to run code.
Revision descriptions and live source selections remain separate.

[Figure Composer](../../src/erlab/interactive/_figurecomposer/_tool.py)
and [workspace repair](../../src/erlab/interactive/imagetool/manager/_workspace/_figure_repair.py)
omit the repeated `source` name in new `manager_node` references. The
recipe identifies the primary source. Each additional array uses its
variable name. The node ID, data role and snapshot token still identify
the correct data. Older references with the extra name remain readable.

#### Verification

- The [save tests](../../tests/interactive/imagetool/manager/workspace/test_saving.py)
  cover identical, conflicting and invalid older copies. The
  [approval tests](../../tests/interactive/imagetool/manager/workspace/test_trust.py)
  check the signature before and after a hidden window opens and deny
  execution after a conflicting import. The [figure tests](../../tests/interactive/imagetool/manager/figurecomposer/test_manager_gallery.py)
  cover primary and additional sources, older references and repair.
- A hidden Thin and Aggregate result reopened and saved
  with no checkpoint reads. Its encoded manifest attributes went from
  3,523 to 2,704 bytes. The payload object ID stayed the same.
  These sizes describe the attributes of one result only.
- Six [workspace cycles](../../scripts/benchmarks/provenance/persistence.py)
  included a failed save and retry in each cycle. No tracked signal arrays,
  jobs or cached revision arrays remained after close.
- All 895 local cases passed on PyQt6, including all seven cases with
  released workspaces. Ruff, repository-wide mypy, the package import
  and test partition checks and all 243 local links in this plan passed.

### 39. ImageTool source revisions in saved graphs

The [workspace writer](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py)
omits `current_revision_id` from an ImageTool node when its value equals
`source` in the saved graph entry. A filtered display can have a different
revision. Tools, exports without a matching graph entry and nodes with a
different source keep the explicit ID. The schema version stays the same.
The [loader](../../src/erlab/interactive/imagetool/manager/_workspace/_loading.py)
still validates explicit IDs in older files.

Two workspaces can assign the same window ID to different scans. For
example, run Thin, replace its result with Aggregate and save. When
importing into a workspace with matching window IDs, both history and
Refresh must use the imported scan.

The [Manager](../../src/erlab/interactive/imagetool/manager/_lineage.py)
now assigns the same window IDs to recorded inputs and graph bindings,
including inputs that the user leaves closed. The
[revision store](../../src/erlab/interactive/imagetool/manager/_revisions.py)
uses the incoming graph to find the affected histories before the Manager
binds the windows. The [import path](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
also keeps a second copy of a recipe from claiming the first copy's
filtered input. That filter can stay deferred.

#### Verification

- The [hidden window test](../../tests/interactive/imagetool/manager/workspace/test_pending.py)
  checks both roles and their values through Save, Save As and two opens.
  None of these steps reads a checkpoint array.
- The [import tests](../../tests/interactive/imagetool/manager/workspace/test_loading.py)
  check the recorded Thin input before and after opening the result and
  compare Refresh with the public calculation. The
  [save tests](../../tests/interactive/imagetool/manager/workspace/test_saving.py)
  check a second import with a deferred filter.
- The [released workspace tests](../../tests/interactive/imagetool/manager/workspace/test_released.py)
  import a scan, a slice and an interpolation from a migrated duplicate.
  The target slice stays closed. Both shared and unrelated revisions keep
  the correct inputs through a second save, reopen and Refresh.
- Omitting the duplicate source IDs reduced the two node records from
  5,498 to 5,384 bytes in compact JSON.
  These sizes exclude the arrays and other workspace records.
- Six [workspace cycles](../../scripts/benchmarks/provenance/persistence.py)
  each included a failed save and a retry. No tracked signal arrays, jobs
  or cached revision arrays remained after close.
- All 1,538 local cases passed on PyQt6. Ruff, repository-wide mypy, the
  package import and test partition checks and all 253 local links in
  this plan passed.

### 40. Child ImageTool update settings

The corrected scan and the mesh from one MeshTool can use different
update settings. With Auto enabled for the corrected scan only, a new
calculation updates the correction and leaves the previous mesh visible
until Refresh. Saving and reopening must preserve both decisions.

The [workspace writer](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py)
checks the recipe in the saved graph for each child ImageTool. The graph
entry already stores `auto` and `stale`. For these children the
[metadata writer](../../src/erlab/interactive/imagetool/manager/_workspace/_format.py)
removes the two duplicate attributes from new payloads and from the active
manifest when reusing an older array. The original immutable object can
still contain the old attributes. The output ID stays available for
Update Existing. A checkpoint without a recipe, an editor callback and
an export without a graph still need explicit settings.

Replacing the corrected scan's data can remove its recipe and return
updates to MeshTool. The [loader](../../src/erlab/interactive/imagetool/manager/_workspace/_loading.py)
initializes the callback from the saved graph before import assigns new
window IDs. A failed workspace
replacement uses the backup's settings even if the rejected file has
matching window IDs.

#### Verification

- The [released workspace cases](../../tests/interactive/imagetool/manager/workspace/test_released.py)
  check both MeshTool arrays, independent Auto settings, a manual Refresh,
  a second save and the next editor update after data replacement. They
  also cover a hidden output, a selected import with matching window IDs,
  an export of one child and rollback. A test injects conflicting Auto
  and stale attributes to check that the graph controls the child.
- The [selection test](../../tests/interactive/imagetool/manager/workspace/test_saving.py)
  verifies that a child with only a checkpoint retains both settings
  through Save As and follows the next change to its parent.
- A workspace reopened and saved with both MeshTool outputs
  hidden. The save reused both array objects and read no checkpoint
  arrays. The encoded attributes of the two outputs took 5,546 bytes in
  compact JSON, down from 5,891. These sizes exclude the data arrays.
  The next MeshTool calculation updated the corrected scan after data
  replacement.
- Six [workspace cycles](../../scripts/benchmarks/provenance/persistence.py)
  included a failed save and retry in each cycle. No tracked signal
  arrays, jobs or cached revision arrays remained after close.
- The local PyQt6 runs passed 1,582 workspace cases and 187 dependency
  and module checks. Five file tests require Linux or Windows. Ruff,
  repository-wide mypy, the package import and test partition checks
  and all 259 local links in this plan passed.

### 41. Recorded history for Thin and Aggregate

Thin keeps three of five planes. Aggregate then takes the mean along
`x`. If the next Refresh will take the sum, the reopened history and
both forms of Copy still describe the mean. Paste applies both steps
to the receiving scan. Section 37 describes how a missing intermediate
description used to drop Thin.

The [operations](../../src/erlab/_provenance/_operations/_analysis.py)
declare the names `thinned` and `aggregated`. The dialogs use the same
names. For an ungrouped step with one data input, the
[history reader](../../src/erlab/interactive/imagetool/manager/_revisions.py)
uses the recorded operation and input revision. It can reuse a window
label and snapshot for the same input. The reader uses the recorded
output name or the operation's default. It keeps the exact saved
input without creating a new live link to a window.

The [editor](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py)
can look up a selected operation by revision ID. The
[clipboard](../../src/erlab/interactive/imagetool/manager/_details_panel.py)
includes the selected calculations so that another Manager can use
them after the sender closes. The Manager still writes the compatibility
descriptions. The workspace format and code approval checks are unchanged.

#### Verification

- The [clipboard cases](../../tests/interactive/imagetool/manager/provenance/test_clipboard.py)
  omit the intermediate description or all compatibility history in a
  test workspace. The tests execute the Python from Copy Full Code and
  Copy on a different scan. The result window stays hidden.
  A pasted calculation in a second workspace still follows its own input
  after reopening and refreshing.
- The [editing case](../../tests/interactive/imagetool/manager/provenance/test_operation_editing.py)
  supplies conflicting descriptions. Changing the Thin factor from two
  to three uses the original scan. Refresh then uses the changed scan.
- Six [save and retry cycles](../../scripts/benchmarks/provenance/persistence.py)
  released all tracked signal arrays, jobs and cached revision arrays
  after close.
- Local checks passed on PyQt6 across 1,393 graph and replay cases,
  1,582 workspace cases and 1,170 Manager cases, including focused
  reruns after updating the test fixtures. Five file tests require
  Linux or Windows. Ruff, repository-wide mypy, the package import and
  test partition checks and all 266 local links in this plan passed.

### 42. Recorded history for single-input transforms

Apply a filter to a scan, sort the original values and average adjacent
points. Duplicate the scan and its result. The copy must still use the
original values. If the user chose the filtered values instead, the copy
must apply the filter once. Refresh follows the copied scan in both cases.

The [history reader](../../src/erlab/interactive/imagetool/manager/_revisions.py)
reads the operation, input revision and choice of source or displayed
values from the recorded [application](../../src/erlab/_provenance/_records.py).
An edit can change what Refresh will do while the old result stays on
screen. The [graph document](../../src/erlab/_provenance/_document.py)
stores the input role on the revision. An omitted role means displayed
values. The recipe independently selects the input for the next Refresh.
The [importer](../../src/erlab/_provenance/_migration.py) reads the
original role from a released workspace when it builds the graph.

- Of the 62 [operation types](../../tests/interactive/imagetool/provenance_ports.csv),
  48 supply a default name. Mesh removal and fit parameter selection use
  the selected output. Edge correction checks for a serialized fit before
  it supplies a name. The [graph](../../src/erlab/_provenance/_graph.py)
  checks for one data input, an independent operation and a recipe.
  A console calculation can use Normalize as a transform. A display
  filter and an accepted tool preview keep their own history.
- The [dialogs](../../src/erlab/interactive/imagetool/dialogs.py) use
  the operation's name where possible. Crop and Select can use the same
  selection operation. A new [revision record](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py)
  stores an optional output name only when it differs from the default.
  For a workspace without a graph, checkpoint creation and import use
  the same rule to read the name once from the saved transform. Native
  history reads the name directly.
- [Paste](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py)
  keeps a copied workflow's result name. Appending plain steps preserves
  the destination name. An older script can contain a whole interpolation
  and selection with two named inputs. Its last selection alone cannot
  describe that calculation. The reader keeps the complete script.

#### Verification

- The [dialog cases](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
  check the operation, exact input revision and result name across the
  transform matrix, both ROI actions, scalar Shift and edge correction.
  The [graph cases](../../tests/test_provenance_graph.py) change a pending
  input between source and displayed in both directions. They edit Thin
  and reopen the workspace before Refresh.
- The [clipboard cases](../../tests/interactive/imagetool/manager/provenance/test_clipboard.py)
  execute both forms of copied Python on a different scan. Paste repeats
  the coordinate edit and sort without the unselected reduction.
  The [transfer cases](../../tests/interactive/imagetool/manager/workspace/test_loading.py)
  remove the child's old descriptions, duplicate or import it and refresh
  only the new branch. Both input roles and the custom name survive.
  The [import test](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
  checks two hidden selections from a workspace without a graph. One
  already has a checkpoint. Both retain the name `cropped` and the
  original source role through a second save and reopen.
- Six [save and retry cycles](../../scripts/benchmarks/provenance/persistence.py)
  released all four tracked signal arrays, all background jobs and all
  cached revision arrays after each close.
- Local checks passed for 1,395 graph and replay cases, 1,264 Manager
  cases, 1,591 workspace cases and 119 standalone ImageTool cases.
  Qt tests used PyQt6. The counts include focused reruns after updating
  the rollback tests to pass the optional output name. Five file tests
  require Linux or Windows. Ruff, repository-wide mypy, the package
  import and test partition checks passed.
- After removing support for unreleased graph layouts, 1,396 graph and
  replay cases, 483 Manager cases and 844 workspace cases passed locally.
  These include all 12 cases that use workspaces from released versions.
  The totals count each case once, including focused reruns.

### Released formats and recovery

- [Figure Composer](../../tests/interactive/imagetool/manager/figurecomposer/test_source_types.py)
  in 3.27 saved arrays directly and copied the base array with a selection.
  Version 3.28 introduced fit sources with a source manifest and version 2
  of the clipboard format. Fit restoration and code approval read the
  same manifest. The version 1 clipboard reader handles arrays only.
- [DenoiseTool](../../tests/interactive/test_denoise.py) in 3.29 copied
  input attributes to the result. An inherited `denoising_provider` cannot
  identify how that result was calculated. Use the applied provider saved
  since 3.30 and the default `auto` when the setting is absent.
- [GoldTool](../../tests/interactive/test_fermiedge.py) in 3.24.0 stored
  fitted centers and errors inside the tool state. Version 3.24.1 wrote
  separate array variables. Both formats restore the saved values. Neither
  records enough settings to repeat the fit.
- [File history](../../tests/interactive/imagetool/manager/provenance/test_restore_transforms.py)
  can lack a separate Manager record when the user transposes a file in
  a standalone ImageTool before adding it to the Manager. The graph keeps
  the original File Load available for Edit and Revert.
- The [public replay constructors](../../src/erlab/interactive/imagetool/provenance.py)
  still accept schema 2 `ReplayStage` objects. The [file loader](../../src/erlab/_provenance/_files.py)
  builds current steps. [Script validation](../../src/erlab/_provenance/_replay.py)
  reads each step's context names directly.

Local checks passed for 1,404 graph and replay cases, 287 Figure Composer
cases, 199 tool and integration cases and 151 ImageTool, Manager and
workspace cases. The Qt tests used PyQt6. Ruff, mypy, package imports,
the test partition and all 287 local file links in this plan passed.

### 43. Recorded history for grouped operations

Convert to kspace records the calibration and the conversion separately.
After a user applied Thin, reopening a workspace without the redundant
descriptions could show only Thin. Selecting a photon energy override
could also open the standalone coordinate editor.

The [graph](../../src/erlab/_provenance/_graph.py) now resolves the group
from the recorded data inputs. It follows the steps back from the final
member and checks the group kind, ID, size and position of every member.
Two branches can use the same group ID. A link to a separate window cannot
join them. The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
uses this rule when it publishes results. The [history reader](../../src/erlab/interactive/imagetool/manager/_revisions.py)
and the [editor](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py)
use it again after reopening a workspace. Reading the group requires no
array access.

- History shows one row per step. Edit and Delete apply to the whole
  group. Revert can retain the complete group at its last row when later
  steps exist. The [dialog](../../src/erlab/interactive/imagetool/dialogs.py)
  validates the scientific settings, focuses the selected control and
  builds the replacement operations. It cannot change which recorded
  steps belong to the group.
- The [editing cases](../../tests/interactive/imagetool/manager/provenance/test_operation_editing.py)
  change the photon energy override while the scan is stale. Adding or
  removing a step preserves Thin and the input for the next Refresh.
  The [graph tests](../../tests/test_provenance_graph.py) also cover a
  Refresh while the editor is open, independent branches with the same
  markers and incomplete groups. When a tool adds or removes setup steps
  before Refresh, Edit still starts from the displayed group. The next
  Refresh uses the new input exactly once.
- The [clipboard cases](../../tests/interactive/imagetool/manager/provenance/test_clipboard.py)
  execute the copied Python on a different scan. Copying only the
  calibration steps removes their group markers. Copying the whole
  conversion keeps it editable after Paste in a second Manager. Refresh
  then uses the new scan's photon energy.
- [Duplicate and import](../../tests/interactive/imagetool/manager/workspace/test_loading.py)
  keep the input role and custom result name. Refresh updates only the
  copied branch. A [released script](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
  can have a two-input interpolation before the group. Keep the full
  script when its intermediate inputs have no separate history records.
  The workspace format stays the same.

Local checks covered 1,409 graph and replay cases, 931 Manager cases,
382 workspace cases and 197 momentum conversion and integration cases.
Qt tests used PyQt6. CI runs both Qt bindings. Ruff, mypy, package
imports, the test partition and all 297 local links in this plan passed.

### 44. Recorded history for accepted display filters

Apply Thin, accept a Gaussian Filter and then use Coarsen on the displayed
scan. Copy Full Code followed the recorded calculations. Copying all the
history rows could omit Thin and the filter when the saved descriptions
were missing. Even with those descriptions, the Manager could find two
different calculations for the same selection and reject the copy.

The [history reader](../../src/erlab/interactive/imagetool/manager/_revisions.py)
now links Normalize, Gaussian Filter and Boxcar Filter to the exact source
revision that each filter used. The [graph](../../src/erlab/_provenance/_graph.py)
reads these steps without opening arrays. A following operation can use
the source directly or include the accepted filter once. Preview does
not create a revision. Reset leaves the source and its recipe intact.
An earlier result can still refer to the filtered values after Reset.

- **Axis order.** Filtering a two-dimensional float32 scan along its
  axes in reverse order can change the rounded result. After a transpose,
  the [history rows](../../src/erlab/_provenance/_model.py) show the
  user's transpose separately. The [clipboard](../../src/erlab/interactive/imagetool/manager/_details_panel.py)
  includes both axis changes needed to replay the filter when the user
  selects just that row. A layout change keeps a named result such as
  `interpolated` in Copy Full Code.
- **Editing.** The [editor](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py)
  identifies an active filter by revision. Opening history keeps a hidden
  window unloaded. Edit opens its [filter dialog](../../src/erlab/interactive/imagetool/dialogs.py)
  with the accepted settings. Preview and OK use the original axis order.
  When Replace Current has used a filter, the filter belongs to the
  earlier calculation. Revert keeps both axis changes with it. Delete
  removes both. Edit and Refresh retain the order for later steps.
- **Verification.** The [Manager cases](../../tests/interactive/imagetool/manager/provenance/test_derivation_ui.py)
  cover missing and conflicting descriptions, Preview, Undo, Redo and
  Reset. The [clipboard cases](../../tests/interactive/imagetool/manager/provenance/test_clipboard.py)
  execute copied Python on a different scan and paste the selection into
  a second Manager. The [graph cases](../../tests/test_provenance_graph.py)
  check the calculation order after Refresh and reject checkpoint reads
  during history inspection.

The workspace format is unchanged. Keep the reader for released filtered
windows that lack a recoverable graph and keep the source descriptions
needed for standalone ImageTool files.

Local checks passed for 2,971 distinct cases. These include 1,413 graph
and replay cases, 1,053 Manager cases, 445 workspace cases and 60
standalone ImageTool cases. The two transpose cases that failed in
[Phase 43 CI](https://github.com/kmnhan/erlabpy/actions/runs/49744287865/job/153240218102)
passed unchanged. Qt tests used PyQt6. CI covers both Qt bindings.
Ruff, mypy, package imports, the test partition and all 306 local links
in this plan passed.

### 45. Recorded history for named inputs

Thin two different scans, concatenate them and copy all three steps.
Both Thin steps called their input `data`. Copied Python could use the
first scan twice. The [clipboard](../../src/erlab/interactive/imagetool/manager/_details_panel.py)
now passes the input revision of each selected branch to the
[code generator](../../src/erlab/_provenance/_replay.py).
Different scans get distinct names, such as `data` and `data_2`. A
repeated use of the same scan keeps its place in the argument list.

- **Recorded inputs.** Each [application](../../src/erlab/_provenance/_records.py)
  records the revision, the choice of source or displayed values and the
  window ID for each input that followed a window. A fixed input has no
  window ID. Closing a window leaves its recorded ID intact. The recipe
  separately determines which inputs Refresh will use. A pending change
  can select a different grid or a different view of the same scan.
- **Editing.** The [editor](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py)
  uses the original coordinates and offsets for Interpolate and Shift,
  including after reopening a hidden result. Selecting the same ImageTool
  again uses its current grid. Editing Concatenate preserves its recipe.
  When Delete connects an earlier input directly to another operation,
  the [graph](../../src/erlab/_provenance/_graph.py) preserves the input
  view for both the displayed calculation and the next Refresh.
- **Copy and Paste.** Pasting Concatenate onto a filtered scan uses the
  source or the displayed values according to the copied step. The
  [clipboard tests](../../tests/interactive/imagetool/manager/provenance/test_clipboard.py)
  run copied Python for separate branches, successive shifts with
  different offsets and a stack with a repeated scan. The
  [editor tests](../../tests/interactive/imagetool/manager/provenance/test_operation_editing.py)
  replace the second scan, close the third and change the stack dimension.
  Refresh retains the fixed second scan and uses the last values from
  the closed window.
- **Storage.** The [graph document](../../src/erlab/_provenance/_document.py)
  replaces the single input role in the development format with per-input
  records. The [released workspace reader](../../src/erlab/_provenance/_migration.py)
  imports the same information from older scripts. The
  [history reader](../../src/erlab/interactive/imagetool/manager/_revisions.py)
  and writer share one conversion to named inputs. Section 46 records
  variable names, labels and window snapshots separately. An
  older script can be the only record of how the user selected a grid.
  Keep that script when it matches the fixed checkpoint. Refresh uses
  the selected grid once. The code approval path stays in place.

The [graph tests](../../tests/test_provenance_graph.py) copy and import a
calculation with a pending input change. Reading the recorded inputs
opens no checkpoints. With 1,000 and 10,000 entries, the section 36
graph probe visited five inputs and ran four calculations per update.
Six save, reopen, Refresh and retry cycles released all tracked signal
arrays, jobs and cached revision arrays after close.

Local checks covered 3,152 distinct cases, including 1,416 graph and
replay cases and 1,736 Manager, console and workspace cases. The
[input tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
include a grid selected in an older script and two imports of a stale
interpolation. Qt tests used PyQt6. CI covers both bindings. Ruff,
mypy, package imports, the test partition and all 318 local links in
this plan passed.

### 46. Recorded input labels and code approval

Interpolate a scan on a grid, change the grid with Auto off and edit the
interpolation method. Edit used the original coordinates but could show
the new grid's label and snapshot. The result now keeps the label and
snapshot of the original grid until Refresh uses the changed coordinates.

- **Input history.** The [revision store](../../src/erlab/interactive/imagetool/manager/_revisions.py)
  keeps the Python name, window label and snapshot token for each named
  input that needs them. The graph supplies the revision, window ID and
  choice of source or displayed values. During an edit or Refresh the
  [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
  matches each input against the previous calculation. An imported name
  such as `coordinates` stays with the argument when its values change.
  The console captures the label when it reads the window. Publishing
  the result later cannot substitute a newer snapshot.
- **Workspace import.** The [reader](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py)
  checks saved names against the operation's arguments before import.
  A released script can supply its original input names. Keep the script
  if it is the only record of a fixed selection.
  [Import](../../src/erlab/interactive/imagetool/manager/_lineage.py)
  also maps closed windows that appear only in an earlier calculation
  after the user selects another input.
- **Code approval.** A live review could skip a closed script when only
  the graph retained its result. It could also list windows in a different
  order from the saved document. The [review](../../src/erlab/interactive/imagetool/manager/_workspace/_trust.py)
  now uses the writer's window order and retained revisions. Both checks
  use the same rules for revision and graph code. The
  [approval tests](../../tests/interactive/imagetool/manager/workspace/test_trust.py)
  verify that a closed script and a pending fit appear in review after
  reopen. Review opens no hidden windows and reads no checkpoints. Import
  into an untrusted workspace requires approval for both copies of the script.

The section 36 graph probe visited five inputs and ran four calculations
at both 1,000 and 10,000 entries. Six save, reopen, Refresh and retry
cycles released all tracked signal arrays, jobs and cached revision
arrays after close.

Local checks covered 3,290 distinct cases, including 1,416 graph and
replay cases and 1,874 Manager, console and workspace cases. Qt tests
used PyQt6. CI covers both bindings. Ruff, mypy, package imports, the
test partition and all 324 local links in this plan passed.

### 47. Smaller workspace revision records

Thin a scan along `z`, take the mean along `x` and save the result as
`profile`. The workspace used to repeat both operations in the revision
table. The saved graph already identifies each calculation and its inputs.
The table now supplies the names, labels, snapshots and checkpoint
references. On import, each copy can follow its own scan and still show
the original calculation.

- **Save.** The [writer](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py)
  omits `provenance_spec` from a revision only if the
  [shared conversion](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py)
  reproduces its serialized description exactly and the description
  owns no signed code. An explicit null still means the revision has no
  description. A workspace without a graph keeps its descriptions.
  Section 49 applies the same check to window history. Array storage
  is unchanged.
- **Reopen and import.** The [graph document](../../src/erlab/_provenance/_document.py)
  reads the recorded inputs before the Manager assigns new IDs. A group
  uses the same membership and order checks as live history. A display
  filter includes its source and any axis changes around the filter.
  The reader restores the descriptions in memory before comparing shared
  revisions. This lets the original Manager import its own saved file.
  A different calculation under the same ID still fails the comparison.
- **Code approval.** A filter over a stored script can have its own signed
  copy of that script. Both locations stay in the file. The
  [approval tests](../../tests/interactive/imagetool/manager/workspace/test_trust.py)
  remove the signed filter description and verify that reopening fails
  before the Manager installs a window or a revision.

In a chain of five interpolations, each result used the previous two
windows. The revision table contained seven records. Omitting the five
duplicate descriptions reduced its compact JSON from 6,729 to 1,945
bytes. Reopening and saving again gave the same sizes. This comparison
excludes arrays and window settings. The
[save tests](../../tests/interactive/imagetool/manager/workspace/test_saving.py)
check the direct input revisions and execute the copied Python.

The section 36 persistence probe ran six cycles after warm-up in each
of six processes per version. We alternated the versions and reversed
the starting order halfway through. Each time below is the median of
the six process medians. Each memory value is the median of the six
process peaks. Parentheses give the range across processes.

| Measurement | Phase 46 | Phase 47 |
| --- | ---: | ---: |
| Save (ms) | 107.10 (102.82–109.36) | 106.94 (104.23–111.82) |
| Reopen (ms) | 309.59 (302.79–318.20) | 313.14 (302.51–322.29) |
| Refresh (ms) | 11.30 (10.77–12.00) | 11.76 (10.97–12.28) |
| Retry (ms) | 29.88 (28.76–31.56) | 29.76 (28.85–30.70) |
| Peak resident memory (MiB) | 507.28 (485.42–606.22) | 507.05 (500.12–511.84) |

Both versions released all 144 tracked signal arrays. No jobs or cached
revision arrays remained after close. The graph probe visited five inputs
and ran four calculations at both 1,000 and 10,000 entries. Capturing the
32 GiB scan read no signal chunks. Selecting one 16 MiB plane read four.

Local checks passed for 4,095 distinct cases. The 1,610 workspace cases
included all 12 checks of released files. Five other file tests require
Linux or Windows and were skipped on macOS. Qt tests used PyQt6. CI
covers both bindings. Ruff, mypy, package imports, the test partition
and all 329 local links in this plan passed.

### 48. Shared revision history in memory

Interpolate a scan onto a grid. Keep a copy of the result, change the
grid and refresh the original. Even after both windows close, the copy
must still identify the first grid. Looking up the current grid would
give the wrong answer. The graph can also release the entire branch
before the copy needs its history.

- **Publication.** The [revision store](../../src/erlab/interactive/imagetool/manager/_revisions.py)
  shares the accepted applications after the graph commits. These records
  contain the operations and their ordered inputs. They hold no windows
  or checkpoint arrays. The store keeps the original names, labels and
  information about which inputs have their own history.
- **Equivalence.** The [same conversion](../../src/erlab/interactive/imagetool/manager/_revision_history.py)
  checks live history and workspace records. A group uses its first
  member's inputs. An intermediate member can still describe its own
  operation. A display shares the source history and appends the filter
  and any changes of axis order. A description with additional information
  or signed code stays intact. If conversion fails after publication, the
  full description remains available and normal cleanup continues.
- **Copies and imports.** Import compares complete descriptions before
  assigning new IDs. Only the calculations attached to the destination
  graph can share their history. A partial import can keep a full
  description for an input outside that graph. A missing description
  that the saved graph cannot reconstruct still prevents import.
- **Snapshots.** Collecting checkpoints follows input IDs directly. An
  ordinary save checks shared operations, names and edges without building
  the full recipe again. A reader that needs the description receives
  independent parameters. The [store tests](../../tests/interactive/imagetool/manager/workspace/test_store.py)
  check this boundary and inject a failed conversion. The
  [Manager tests](../../tests/interactive/imagetool/manager/test_mainwindow.py)
  check the retained result and an independent copy after eight updates.

#### Cost of sharing history

The metadata probe created 1,000 independent Thin results from a single
16-element scan. Each result kept every second element. With the graph
already built, the probe added each description to a fresh revision store.
It measured retained Python allocations with `tracemalloc` after garbage
collection. A separate pass timed registration, ten walks of the required
checkpoint IDs and one snapshot of all reachable records. These numbers
exclude the graph, signal arrays and windows.

| Median of four processes | Phase 47 | Phase 48 |
| --- | ---: | ---: |
| Python memory retained by the store (bytes) | 3,954,752 | 539,752 |
| Register 1,000 descriptions (ms) | 102.65 | 165.24 |
| Find required checkpoint IDs (ms per walk) | 0.95 | 0.74 |
| Collect the revision snapshot (ms) | 16.86 | 0.69 |

The equivalence check added about 63 µs per result during registration.
The store retained 86% less metadata in this example. A snapshot can
still supply full descriptions after the graph closes. The snapshot time
excludes requesting each of those descriptions individually.

We also alternated the versions in the section 36 probes and reversed
the starting order twice. Each persistence process ran six cycles after
warm-up. The table gives the median and range across four processes per
version. Each process supplied its median times and peak resident memory.

| Measurement | Phase 47 | Phase 48 |
| --- | ---: | ---: |
| Save (ms) | 106.93 (104.90–110.05) | 106.07 (105.06–107.71) |
| Reopen (ms) | 311.48 (306.33–313.86) | 309.42 (307.41–313.49) |
| Refresh (ms) | 11.55 (11.03–11.95) | 11.25 (11.05–11.56) |
| Retry (ms) | 29.22 (28.83–30.45) | 29.63 (29.37–29.97) |
| Peak resident memory (MiB) | 506.84 (486.12–621.11) | 507.74 (496.78–510.89) |

Both versions released all 96 tracked signal arrays. No jobs or cached
revision arrays remained after close. For growing scans, Auto handled a
median of 10.47 and 10.25 input pairs per second respectively. With a
filter, the rates were 9.96 and 9.97. The largest interval between cursor
moves across all six modes was 269 ms in Phase 47 and 137 ms in Phase 48.
These maxima describe individual events. Both versions published only
the last result after a burst of three input pairs.

Local checks covered 4,180 distinct passing cases, including 1,612
workspace cases and all 12 checks of released files. Five file tests
require Linux or Windows. After the snapshot change, we repeated the
affected save, import, edit, clipboard, console and history tests. Qt
tests used PyQt6. All six colorbar drag cases passed locally after
one failed in the Phase 47 CI run. CI covers both Qt bindings. Ruff,
mypy, package imports, the test partition and 333 local links passed.

### 49. ImageTool history from the saved source

Sort a scan, coarsen the sorted array and apply a Gaussian display filter.
Close both input windows, hide the result and save the workspace. The
graph records the sort and the coarsening. The filter belongs to the
display. Reopening the workspace must preserve both steps and apply the
filter once. A standalone copy also needs the sort after the Manager exits.

- **Save.** The [writer](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py)
  sets `history_from_source` on a window only when section 47 can restore
  the source description and the window has the same serialized history.
  A different revision binding, a custom label or signed code keeps its
  own description. A window with no history stays empty. A hidden window
  can use the same rule without loading its array.
- **Storage.** The [manifest](../../src/erlab/interactive/imagetool/manager/_workspace/_format.py)
  and new data objects omit the matching window attribute. Saving only a
  note can reuse the array. An older object can still contain an earlier
  description. The active manifest determines what the reader uses.
- **Import.** The [revision reader](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py)
  checks the reference against the incoming file before merging records.
  An existing revision in the destination cannot supply a missing source.
  A conflicting window ID or a second explicit history stops the import.
  The [loader](../../src/erlab/interactive/imagetool/manager/_workspace/_loading.py)
  restores the source before assigning new window IDs. The window can
  then restore its filter without repeating it in the calculation.
- **Export.** The [standalone test](../../tests/interactive/imagetool/manager/workspace/test_loading.py)
  compares the original export, the reopened file and a duplicate after
  Manager shutdown. The [save tests](../../tests/interactive/imagetool/manager/workspace/test_saving.py)
  also execute copied Python for five linked interpolations after an
  input changes. The [approval tests](../../tests/interactive/imagetool/manager/workspace/test_trust.py)
  check that a stored script keeps its original review location. After
  conversion to structured Concatenate, the graph supplies the operation.

#### Window metadata and persistence

With two input windows and five linked interpolations, the seven window
records occupied 21,003 bytes in Phase 48 and 15,201 bytes in Phase 49.
This saves 5,802 bytes (28%) in compact JSON, including the five new
references. The counts held after reopening and saving again. They
exclude signal arrays and HDF5 storage overhead.

We alternated the two versions in the section 36 persistence probe.
Each version ran in four processes with six measured cycles per process.
The table gives the median and range of the process medians for time
and the process peaks for resident memory.

| Measurement | Phase 48 | Phase 49 |
| --- | ---: | ---: |
| Save (ms) | 107.76 (105.55–108.05) | 106.84 (104.30–109.05) |
| Reopen (ms) | 315.73 (306.73–316.85) | 311.42 (303.50–315.62) |
| Refresh (ms) | 11.73 (11.62–11.95) | 11.69 (11.34–11.92) |
| Retry (ms) | 29.84 (28.96–30.19) | 30.68 (29.99–32.68) |
| Peak resident memory (MiB) | 505.86 (490.44–512.86) | 508.09 (500.39–512.20) |

The ranges overlap for each measurement. Each version released all 96
tracked arrays. No jobs or cached revision arrays remained after close.

Local checks covered 4,350 distinct passing cases, including 1,618
workspace cases and all 12 checks of released files. Five file tests
require Linux or Windows. The checks included targeted reruns after
the fixtures changed. Qt tests used PyQt6. CI covers both bindings.
Ruff, mypy, package imports, the test partition and 340 local links passed.

### 50. Consistent file versions during Reload

Add two variables from one Dataset and close both input windows. The
first file contains 1 and 2 at the first pixel. A replacement contains
10 and 20. If the file changes between reads, each read can succeed
individually. The Manager previously accepted 21 as current. The two
valid sums are 3 and 30.

The [graph](../../src/erlab/_provenance/_graph.py) now compares the
[file versions](../../src/erlab/_provenance/_checkpoint.py) already
captured by the [reader](../../src/erlab/interactive/imagetool/manager/_operation_graph.py).
The first versioned read in a Reload starts a table keyed by absolute
file path. A different version of the same path stops evaluation before
the Manager offers a destination or publishes any of the staged results.
The table belongs to that evaluation. A retry starts with no entries.

- The [Manager test](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
  replaces the file just before the second read. With both inputs closed,
  the result keeps its data, revision, snapshot and update status. Retry
  reads each variable once and gives 30.
- The [graph test](../../tests/test_provenance_graph.py) checks two
  selected results together. Independent files can have different
  versions. A pinned input keeps its original values even when Reload
  reads a newer version for a live input.
- The comparison applies to new reads that supply a file version in
  the same graph evaluation. Refresh uses accepted data. An unversioned
  loader cannot provide this check. No file contents are hashed.

#### Cost of the version check

We alternated Phases 49 and 50 in six pairs of processes and reversed
the order in three pairs. Each process used one local HDF5 Dataset
with two 4 × 64 × 64 float64 variables. We timed Reload of one variable
and of their sum, then repeated the sum with Dask storage chunks.
Each process ran three warmups and 36 measured updates per case. The
table gives the median and range of the six process medians in ms.

| Reload | Phase 49 | Phase 50 |
| --- | ---: | ---: |
| One variable | 4.818 (4.747–4.920) | 4.818 (4.760–5.308) |
| Sum of two variables | 9.828 (9.734–9.868) | 9.879 (9.794–9.959) |
| Lazy sum | 8.692 (8.645–8.799) | 8.711 (8.564–9.361) |

The timing ranges overlap. A separate count found the same number of
loader calls, file status checks and HDF5 reads in both versions.
The lazy sum read no signal values until requested. The check retains
one version reference per distinct path and copies no arrays.

Local checks passed for 1,836 distinct cases, including the graph,
Manager dependencies, file relinking, console calculations and all 12
released workspace cases. Qt tests used PyQt6. CI covers both bindings.
Ruff, mypy, package imports, the test partition and 345 local links passed.

### 51. File Load editing

Open an HDF5 scan with `chunks={"x": 1}` and edit File Load. The
[editor](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_files.py)
used to report that the loader was unavailable because the Open menu
suggested `chunks="auto"`. The editor now matches the reader and engine
separately from the chunk settings. Explicit sizes, automatic sizes,
an empty mapping and an omitted argument keep their distinct meanings.
Accepting the same settings keeps the same revision.

The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
uses the same selection rule for graph edits and for file origins from
older records. A Dataset variable keeps its name. A DataTree variable
also keeps its group path. If the Open menu lacks the recorded reader,
the editor can use that exact function from the graph's built-in readers.
It does not import a function named by a workspace.

When editing an older load, you can still select an enabled extension.
If checked graph rows will share the loader, the editor disables
incompatible choices. Rows that only change their path keep their own
loader. When the recorded loader is unavailable, the
[controller](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py)
explains how to enable it or open the file separately. Opening a graph
edit and typing a path require no scan reads or extension script checks.

The [Manager test](../../tests/interactive/imagetool/manager/provenance/test_operation_editing.py)
reproduced the original error. After the change, editing a four-row array
from one to two rows per chunk kept it lazy and preserved its values.
The [dialog tests](../../tests/interactive/imagetool/manager/provenance/test_editor_foundations.py)
cover replacement paths, loader availability and mixed batches.

**Verification.** All 2,482 local cases passed. They covered graph
replay, editing, relinking, dependencies, extensions and released
workspaces. Qt tests used PyQt6. CI covers both bindings. Ruff, mypy,
package imports, the test partition and 350 local plan links passed.

### 52. Remaining compatibility retirement review

**Decision.** Keep the records that current workflows still use. Sections
47 to 49 already share history that the graph can reproduce exactly.
The remaining records support operations such as standalone export and
code review. Section 53 addresses both failures found in this review.
Section 54 removes one redundant field.

#### Failures reproduced before section 53

1. **A label can erase a Python step.** In a saved script, double
   `[1, 2]` and then add one. Executing the generated Python gives
   `[3, 5]`. Change only the first label to `Sort coordinates to parent order`.
   The [parser](../../src/erlab/_provenance/_model.py) drops the multiplication
   before [code review](../../src/erlab/_provenance/_trust.py).
   Only the addition remains and the result is `[2, 3]`. The ignored
   Python does not execute. The 3.30.1 reader also uses this label check.
   The [3.24.1 display helper](https://github.com/kmnhan/erlabpy/blob/a77c185fb01c61cbe7311073130f93a066cdcd7d/src/erlab/interactive/imagetool/_provenance_framework.py#L480-L484)
   compared both the label and the generated assignment.
2. **Refresh changes the inputs to standalone Python.** A temporary
   workspace written with the [3.30.1 Manager](https://github.com/kmnhan/erlabpy/blob/dde71605a2ceea84b85d63781606a5f5dbc5c23f/src/erlab/interactive/imagetool/manager/_lineage.py#L742-L755)
   interpolated `counts` onto `coordinates.isel(x=slice(1, None))`.
   The scan had values and coordinates 0 to 4. The fixed grid had
   coordinates `[0, 2, 4]`. On import, after Refresh and after a second
   save and reopen, the displayed result and executed Manager **Copy Full
   Code** with the recorded checkpoints both gave `[2, 4]`.

   The [importer](../../src/erlab/interactive/imagetool/manager/_workspace/_migration.py)
   pins the selected checkpoint. The [history reader](../../src/erlab/interactive/imagetool/manager/_revisions.py)
   initially keeps the raw input and selection together. On Refresh the
   [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
   rebuilds the input from the selected revision and its label. After
   closing both Managers and deleting the workspaces, the first standalone
   export still ran with `counts` and `coordinates`. Later exports selected
   from `data` instead. With the same two inputs this raised `NameError`.
   With an unrelated `data` bound to the full scan, it produced
   `[1, 2, 3, 4]`. In a separate [recovery case](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
   with no producer for the selected checkpoint, the selection disappeared
   and the original grid gave `[0, 2, 4]`.

#### Last readers and omission checks

| Record | Evidence and decision |
| --- | --- |
| File origin and window history | Load HDF5, Thin along `x`, close the scan, save the hidden result and reopen it. The [standalone test](../../tests/interactive/imagetool/manager/workspace/test_loading.py) deletes the workspace and runs the exported Python with only the scan file available. Setting the file revision's description to null kept the displayed values but left `data.thin(x=2)` without a definition of `data`. Omitting only a raw window's history left the hidden window without history until it opened. Keep both readers. |
| Revision identity and arrays | The [import tests](../../tests/interactive/imagetool/manager/workspace/test_store.py) remove the owner, primary revision or explicit false checkpoint requirement one at a time. Each omission changes the meaning of a shared ID. Import must reject it before adopting any records. An optional checkpoint can still arrive later. Keep the object index for lazy reads and compaction. |
| Distinct descriptions and approvals | Keep explicit null, custom labels and input producer flags that differ from a new projection. A later import can supply a previously missing producer. The [save tests](../../tests/interactive/imagetool/manager/workspace/test_saving.py) distinguish empty history from a matching history. The [trust tests](../../tests/interactive/imagetool/manager/workspace/test_trust.py) check the original signed locations, including closed inputs. |
| Tool and figure data | The [released MeshTool cases](../../tests/interactive/imagetool/manager/workspace/test_released.py) need the output ID and accepted settings to update each result independently. A graph result reference selects a saved array. A standalone tool still needs that array. A [figure snapshot](../../src/erlab/interactive/_figurecomposer/_tool.py) can deliberately differ from the live tool until the user refreshes it. |
| Tool input name | The [save validator](../../src/erlab/interactive/imagetool/manager/_workspace/_controller.py) uses `input_name` to find the approval for a selected input. Removing it before validation lost the reference in a signed child tool. Section 54 checks pending saves and imports and removes the duplicate **after** validation. |

**Recovery only.** At this point the [standalone reader](../../src/erlab/interactive/imagetool/_mainwindow.py)
treated an injected position of 1 as the only DataArray. The Manager
declined to infer a graph origin. No known release wrote a nonzero
position. [Section 55](#55-mixed-workspace-review) fixes this discrepancy.

**Verification.** 1,077 distinct repository cases passed locally on
PyQt6, including all 12 released workspace cases. Separate temporary
probes used the 3.30.1 writer, altered one record at a time or ran
generated Python with independent inputs. The failures described above
are outside the passing test count. CI covers both Qt bindings.

### 53. Custom Python and fixed selections

**Saved Python.** The [parser](../../src/erlab/_provenance/_model.py)
recognizes the old coordinate cleanup only when both the label and the
generated assignment match. The schema-v2 reader still recognizes the
typed coordinate sort. The script normalizer now updates only script steps.
The [parser tests](../../tests/interactive/imagetool/test_provenance.py)
check the code presented for approval and execute the generated Python.
With either label, doubling `[1, 2]` and adding one gives `[3, 5]`. A custom
step that uses the same assignment under another label also stays in review.

**Fixed inputs.** A scan named `counts` uses the grid
`coordinates.isel(x=slice(1, None))`. The graph reads the selected
checkpoint. Standalone Python needs the original `coordinates` and the
selection. The [revision store](../../src/erlab/interactive/imagetool/manager/_revisions.py)
checks the saved operations and operands against the recorded calculation.
The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
keeps the raw revision, selection and selected revision together only
while the same argument and data role still use that fixed checkpoint.
The [history description](../../src/erlab/interactive/imagetool/manager/_revision_history.py)
uses the current operation settings. Changing the interpolation method
keeps the selection. Choosing the live grid uses all its coordinates.

A released script can append a crop or a group to the interpolation.
Refresh can reuse the original interpolation recipe on each update.
The [importer](../../src/erlab/interactive/imagetool/manager/_workspace/_migration.py)
records its named inputs on that first calculation when the file supplies
only a final description. This record contains no array. Reviewed inline
Python stays on its original window. If a fixed selection and later steps
would put that Python on a separate revision, the Manager retains the
original script and its update path. The workspace format is unchanged.

**Verification.** The [Manager tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
cover a selected checkpoint with and without its own producer, repeated
Refresh, a grouped crop and transpose, Edit, rebinding and Save As.
They compare approval records for a filtered input and run the exported
Python with different counts and grid coordinates after Manager shutdown
and workspace deletion. In a workspace written by 3.30.1, the displayed
interpolation, Manager **Copy Full Code** and standalone Python all gave
`[2, 4]` before and after Refresh and after reopening. Defining an unrelated
`data` did not change the result. Two more 3.30.1 workspaces confirmed
that cropped exports kept both names with and without the fixed selection.

All 2,792 distinct local cases passed. They covered the graph and replay
(1,420), editing and history (558), dependencies, clipboard and restored
transforms (335), and workspaces (479). Qt tests used PyQt6. CI covers
both bindings. Ruff, mypy, package imports, the test partition and all
372 local links in this plan passed.

### 54. Tool input references

When a tool uses a selection from a scan, the Manager can save a
reference to that scan instead of another array. The [writer](../../src/erlab/interactive/utils.py)
now omits `input_name` from new `manager_node` references after the
Manager validates the selection. The script input still owns its name.
The reference keeps the parent ID, snapshot token, data role and selection.

For a fit with an input named `counts`, validation looks up approval
under `tool-inputs/0:counts/source`. On reopen, the [3.30.1 reader](https://github.com/kmnhan/erlabpy/blob/dde71605a2ceea84b85d63781606a5f5dbc5c23f/src/erlab/interactive/utils.py#L6048-L6061)
and the current reader use `tool-data-references/<item key>/source`.
Both locations stay in the signed record. [Save As](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py)
can still copy an unchanged hidden tool without opening it. A copied
record from a released version can retain the extra field.

**Verification.** The [signed workspace tests](../../tests/interactive/imagetool/manager/workspace/test_trust.py)
restore the fitted values for both open and hidden tools. The approval
record is identical after Save As. The [import test](../../tests/interactive/imagetool/manager/workspace/test_pending_persistence.py)
uses two different scans with the same shape and the same original ID.
After the original workspace is deleted, the copy restores the selection
from the imported scan.

Separate checks used a DerivativeTool saved by 3.30.1. Save As kept the
hidden reference intact, including on import with a conflicting parent ID.
Saving the open tool removed only the duplicate name from the reference.
Both versions reopened the new file and restored the same 5 × 6 selection
from the 7 × 9 scan.

Locally, 1,624 workspace cases and 715 utility and Figure Composer cases
passed. Five file tests require Linux or Windows and were skipped on
macOS. Qt tests used PyQt6. CI covers both bindings. Ruff, mypy, package
imports, the test partition and 375 local links in this plan passed.

### 55. Mixed workspace review

A figure can show the correct saved image and still refresh from the
wrong scan. To expose this error, give two scans the same window ID and
shape, but different values. Import the second workspace with its figure
hidden. Save the combined workspace, delete the imported file and reopen.
Change the imported scan to 20 through 31, then refresh the figure.
Before the fix, Refresh returned 100 through 111 from the other scan.

**Workspace import.** The [Manager](../../src/erlab/interactive/imagetool/manager/_lineage.py)
now updates the [figure recipe](../../src/erlab/interactive/_figurecomposer/_model/_state.py)
and the references to its saved arrays together. It reserves IDs for
missing sources even if only an embedded snapshot refers to them. An
unrelated import can no longer make a closed source available for Refresh.
The [figure tests](../../tests/interactive/imagetool/manager/figurecomposer/test_manager_gallery.py)
cover both referenced and embedded data. Import must leave a hidden
figure's saved revisions on disk. The [released workspace tests](../../tests/interactive/imagetool/manager/workspace/test_released.py)
check both import orders with a missing input from 3.30.1.

**Closing a workspace.** Saving a hidden MeshTool can leave resize events
for its plot buttons. Replacing the workspace could then call a deleted
Qt view. [MeshTool](../../src/erlab/interactive/_mesh.py) clears the plots
while the view is still available. The [regression test](../../tests/interactive/test_mesh.py)
delivers deferred deletions after saving the hidden tool.

**Opening and reloading a file.** The [file reader](../../src/erlab/_provenance/_files.py)
and [variable picker](../../src/erlab/interactive/imagetool/viewer_state.py)
use the same variable order and dimension checks. The picker reuses the
prepared inputs. Reload returns the selected variable and its name
together. For a known xarray DataArray reader, position 0 identifies
the only array without opening the file. Any other saved position stays
unresolved. The [recovery cases](../../tests/interactive/imagetool/test_imagetool.py)
check that a failed Reload closes the reader and keeps the saved values.
A different file, loader, selection or set of arguments in the recorded
history prevents the reader from replacing that history.

**Schema version.** The [3.21 writer](https://github.com/kmnhan/erlabpy/blob/9437485807b365bad566ee84f3f27edd3942f4a3/src/erlab/interactive/imagetool/manager/_mainwindow.py#L2498)
saved schema 3 with [h5netcdf](https://github.com/kmnhan/erlabpy/blob/9437485807b365bad566ee84f3f27edd3942f4a3/src/erlab/interactive/imagetool/manager/_mainwindow.py#L2746).
That writer can store one integer as a one-element array. Treating
NumPy's conversion warning as an error also prevented a reconstructed
schema 4 file with a pending fit from reopening. The [format reader](../../src/erlab/interactive/imagetool/manager/_workspace/_format.py)
now extracts the value once per lookup. Opening, saving, importing and
repairing a figure use the same rule. The [format test](../../tests/interactive/imagetool/manager/workspace/test_format.py)
checks the array form and rejects a version with more than one value.

**Shift.** [PR #687](https://github.com/kmnhan/erlabpy/pull/687)
keeps valid samples beside a NaN. Its implementation also retains the
name of the scan when a named array supplies the offsets. This removes
the need to rename the result again. The [replay test](../../tests/interactive/imagetool/test_replay_graph.py)
shifts the first dimension by zero and minus one sample in two different
columns. It compares both the replay and the exported Python with
explicit values, coordinates, dimension order, name and units.

**Saving and compaction.** The [workspace writer](../../src/erlab/interactive/imagetool/manager/_workspace/_arrays.py)
uses a checksum to find matching arrays within one save. It checks
the dimensions, coordinates, data types and variable attributes before
sharing storage. Two views with the same start address, shape, data
type and strides already refer to the same bytes. For other views,
the writer compares the bytes in bounded blocks. The [storage tests](../../tests/interactive/imagetool/manager/workspace/test_storage.py)
force checksum collisions, including signed zeros, different NaN
payloads, transposed views and overlapping slices. No checksum goes
into the file or affects code approval.

The [revision reader](../../src/erlab/interactive/imagetool/manager/_workspace/_revisions.py)
can retain a displayed calculation's inputs without rebuilding its
description. Editors still receive a private copy. The [store tests](../../tests/interactive/imagetool/manager/workspace/test_store.py)
use the same snapshot of exported readers as Compact Workspace. If a
second reader needs the data after the snapshot, the data stays in the file.

**Retired paths.** Excluding changes from main, this review removed
1,608 lines and added 442 in `src/`. The history panel now walks selected
Qt rows once in tree order. It leaves unopened branches unloaded. Tests
use the real history, clipboard, console, operation dialogs and Figure
Composer providers. The socket tests disable local dispatch in their
fixture. The application no longer needs a switch for tests. The
storage tests check NumPy arrays directly.

The [fit plot tests](../../tests/interactive/imagetool/manager/figurecomposer/test_fit_plot.py)
enter invalid values in both plots before changing one source. They check
that only errors for removed fit components disappear. The [details panel](../../src/erlab/interactive/imagetool/manager/_metadata.py)
always schedules updates through the Manager's idle queue.
The [refresh tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
check the links on both sides of a tool that has to wait for an input.

The [extension controller](../../src/erlab/interactive/imagetool/manager/_extensions/_execution.py)
retains the worker and checks its job when Qt delivers the result.
The [extension tests](../../tests/interactive/imagetool/manager/test_extensions.py)
exercise shutdown, input reuse and delayed delivery. The controller
no longer holds a separate reference to each active job. It also drops
the unused command to remove one queued job.

**Mixed checks.** All 32 temporary integration cases passed. The cases
used both import orders and [five files](../../tests/interactive/imagetool/manager/workspace/released/README.md)
written by 3.27.3, 3.29.1 and 3.30.1. They included missing inputs,
a slice, duplicate IDs and tool outputs. Each workflow checked
the values or the approval decision.

- Close the scan behind a filtered Sort By and Coarsen group. Delete the
  original workspace files. Reopen the combined result twice and run
  Copy Full Code. Export an ImageTool, delete the combined files and run
  its Python with the original scan.
- Compare the accepted mesh and corrected scan before and after reopening.
  Check the exported calculations after moving the outputs to the top
  level. Check Fit2D parameters and standard errors in Figure Composer
  before and after Refresh.
- Import open and hidden figures. Check the next source as well as the
  saved image. Remove a source and repeat with an unrelated scan.
- Check signed and unsigned scripts in both orders before and after
  Save As. Verify that review covers the new locations and that saving
  after approval lets the combined file reopen without another review.

The [approval tests](../../tests/interactive/imagetool/manager/workspace/test_trust.py)
check a script on a closed input. When the signed workspace opens first,
adding the data from 3.30.1 leaves the script at its approved location.
In reverse order, the imported script receives a new revision ID. That
changes the signed record, so the Manager requires review. Unsigned code
stays paused in both orders. This review leaves the approval rules intact.

**Verification.** 8,773 repository cases passed locally. The Qt cases
used PyQt6. Five file cases require Linux or Windows. This count
excludes the temporary checks and repeated runs. Ruff, mypy, package imports,
the test partition and 402 local links passed. CI checks PyQt6 and
PySide6. See the [measurements](#measurements-for-section-55).

### 56. Workspace backup and restore

The [workspace loader](../../src/erlab/interactive/imagetool/manager/_workspace/_loading.py)
can take a temporary snapshot of the open windows before replacing a
workspace. If loading fails, it can restore unsaved changes from that
snapshot. The [saver](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py)
uses a DataTree for this backup. At this milestone, new workspace files
used schema 7. Follow-up phase 6 introduces schema 8.

The backup includes each window's saved children. Taking the snapshot
leaves the windows open. Only a test used the option to close them.
The [figure test](../../tests/interactive/imagetool/manager/figurecomposer/test_manager_gallery.py)
now saves two figures with different input values, opens the file in a
new Manager and checks their order and source data. Tests of older files
call the workspace loader directly. This cleanup also removes four
unused private methods that forwarded calls to the workspace controller.

**Verification.** 1,309 local tests passed with PyQt6, including the
[replacement and rollback cases](../../tests/interactive/imagetool/manager/workspace/test_loading.py)
and the [released workspaces](../../tests/interactive/imagetool/manager/workspace/test_released.py).
One native painting test requires Windows. Ruff, mypy, the import
checks and the test partition passed.

### 57. External replacement and contributor guide

A delayed acquisition returned a different frame on each read. With a
saved metadata edit, the Manager recorded the first frame for replay and
displayed the second. When a tracked scan stayed chunked, plotting could
read the acquisition again even without a metadata edit.

The [input actions](../../src/erlab/interactive/imagetool/manager/_actions.py)
now prepare the display and the metadata replay input from one frame.
The [window](../../src/erlab/interactive/imagetool/manager/_wrapper.py)
shares an already captured array with the graph in the public layout.
An untracked window without metadata edits keeps ImageTool's normal
loading policy. An explicit replacement drops the previous file origin
and updates the input type and dimension count before publication.
A child with a live parent keeps its binding. Only an array with an
extra axis from 1D promotion needs the history marker. Physical 1D data
now reach analysis tools without that private attribute.

The [replacement tests](../../tests/interactive/imagetool/manager/test_mainwindow.py)
check a changing integer scan with automatic loading off, both with and
without a saved coordinate. They also check replacement of a file and a
1D scan, and release of old inputs after the last follower closes.
The [dependency tests](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
exercise a file change with Reload. Two results that use separate
selections from the same file share one read of the new version.
The [history test](../../tests/interactive/imagetool/manager/provenance/test_restore_transforms.py)
checks that two manually replaced windows show no steps. Adding a
window with Aggregate steps to the selection shows a difference.

The [contributor guide](../../docs/source/contributing/imagetool-transforms.md)
traces Thin from the operation and dialog to history, editing, Refresh,
workspace restoration and Python export. The operation defines one public
call. The dialog reads and restores the settings. The shared Manager code
selects the displayed input and publishes the result. The
[dialog instructions](../../src/erlab/interactive/imagetool/dialogs.py)
previously asked authors to override standalone execution separately.
That could make the calculation differ from Refresh.

**Two workspace checks** used a delayed 10 × 12 integer scan in 5 × 6
chunks. The reader would raise an error on a second call. Each check
replaced a scan, saved a workspace with a stale console result and
reopened it. The result still showed twice the original values. Refresh
produced twice the replacement values. The reader ran once in each
case, with and without a saved coordinate edit.

**Local verification** covered 3,438 distinct cases across the graph,
Manager, dialog and workspace suites. All passed after correcting two
tests that assumed a replacement kept the previous history. The Qt tests
used PyQt6. Ruff, mypy, package import checks, the test partition,
local plan links and the HTML build passed. The new guide's links
resolved. Linkcheck received HTTP 403 for 11 existing bibliography
links and two existing Stack Overflow links. CI covers both Qt bindings.

### 58. Input identity and replay correctness

Two failures could silently change the data. A scan could acquire a second
scale factor when a workspace reopened. A console expression could record
one frame and calculate with the next. The checks below compare the values
seen by a user with the input recorded by the graph.

**Workspace values.** A scan with `scale_factor=2` and `add_offset=4`
already contains the values that the window displays. A NetCDF reader
could apply those attributes again to the saved graph input. Thin then
returned 4, 8, 12 instead of 0, 2, 4 after Refresh. The
[workspace writer](../../src/erlab/interactive/imagetool/manager/_workspace/_format.py)
stores decoding attributes separately from the instructions for reading
the file. The reader decodes the stored variable before it restores the
user attributes. [Reopen checks](../../tests/interactive/imagetool/manager/workspace/test_saving.py)
cover both eager and chunked arrays, including coordinate attributes.

**Delayed inputs.** The [console](../../src/erlab/interactive/imagetool/manager/_console.py)
gets the data and revision from the same graph entry. At the first capture,
the [viewer](../../src/erlab/interactive/imagetool/viewer.py) adopts that
frame, retains its chunk sizes and rebuilds any active preview separately
from the accepted filter. Opening the hidden test window does no acquisition
work. Each of seven cases reads one frame across capture, calculation,
publication, copied Python and Refresh. They cover new, replaced and watched
scans, two ways of applying a filter, an existing filter and an open preview.
Directly opened file arrays remain lazy. Versioned files retain their
existing read checks.

**Other console actions.** The [console tests](../../tests/interactive/imagetool/manager/test_console.py)
exercise three more corrections.

- Integer scalar arrays and Python ranges work with both brackets and
  `isel`. Save, reopen, Refresh and Copy Full Code preserve the selection.
  A range stores only its start, stop and step.
- `tools[0].replace(scan)` records the new dimension count and dtype before
  dependents can update. Replacing a 1D input with a 2D scan and exporting
  the refreshed result to NetCDF no longer carries a synthetic axis marker.
- Thin and Coarsen reject fractional factors before they can truncate
  them. They use the same integer check as interpolation and boxcar sizes.

**Fits and figures.** With **Refit after update**, a worker starts before
the new input binding becomes current. [Fit1D and Fit2D](../../tests/interactive/test_fit2d.py)
now record the inputs submitted to that worker. The curve in Figure
Composer and the Fit2D parameter table identify the replacement revision.
The test executes the table's Python after the automatic refit.

The [fit helper](../../src/erlab/analysis/fit/_parameter.py) and fit tools
require uncertainty dimensions to belong to the data and shared indexes
to match exactly. An unrelated axis could silently change a weighted fit.
A curve dimension named `param` also works when requesting one coefficient
directly. [Fit checks](../../tests/analysis/fit/test_models.py) compare the
direct result with the table and an independent weighted polynomial fit.

**Local verification** passed 5,152 distinct tests. These included 1,631
workspace cases, 1,834 provenance cases, 671 Manager and graph cases,
669 fit cases, 291 Figure Composer cases and 56 display cases. The Qt
tests used PyQt6. Five file handling tests require Linux or Windows.
Ruff, mypy, the test partition, the plan links and a fresh HTML build
passed. The fit tool guide links to the updated uncertainty requirements.
CI covers both Qt bindings.

#### Numerical limit of the review

One separate stress case depends on the summation order. A Fortran-ordered
4 × 6 × 65 `float32` array had 10⁸, −10⁸ and 63 ones along its last axis.
With both `use_numbagg` and `use_bottleneck` disabled in xarray, the mean
was 0.96923. Reopening preserved every input and the saved mean. Refresh
on the contiguous last axis gave 0.75385. Direct NumPy reductions on the
two layouts reproduce the difference. With both options enabled, both
layouts gave 0.96923 in this check. The workspace stores values and
dimensions without a guarantee about memory order. Assess this separately
with representative scans before adding copies to every save or refresh.

### 59. Repeated inputs and visibility saves

One measured workspace has six concatenated maps from 154 scans. Its
earlier and later map states use different input IDs for identical arrays.
A visibility change retains 327 revisions and triggers four inspections of
the same executable content. A regression test must distinguish an unchanged
input from a new measurement at the same path.

- On replay, compare an input with its own previous checkpoint. Preserve
  the producer, independent selections and earlier results. Let the native
  graph own the identity and lifetime of its results.
- Keep approval checks at the code boundary. Separate the conversion of
  approved older fit payloads from ordinary saves. Reuse inspections only
  for unchanged inputs. Check the exact saved content, its locations and
  the order of its owners. Keep approval decisions separate from inspection.
- Test changed and unchanged inputs, edits to signed content, partial
  approval and repeated saves. Measure the Save action on a copy of the
  original workspace and vary the number of revisions independently of
  array size. Verify the saved contents after reopening.

Replay now compares a rebuilt input only with its own earlier checkpoint.
For a selection, each step must also have the same accepted parent. A changed
input gets a new checkpoint. Shared slots keep one raw scan and their own
selections. This comparison runs when a replay already needs the incoming
values. It does not run when a window is shown, hidden or saved.

Existing revisions retain their IDs. In the measured file, different map
states still refer to both sets of scans. Merging those IDs would change
recorded input bindings and could change the signed locations of code.

The Manager converts older fit payloads on load or approval. A full save
walks the reachable revisions and the native graph. The writer returns the
verified manifest of the committed generation. The Manager uses it for
the next delta and checks its executable content in document order.
Each Manager retains one set of inspection results. An unchanged program
at the same location can reuse its entries. A change to the program,
its nested inputs or its location requires inspection. Tool hooks still
run on the saved metadata. The full signed content determines approval.

On Python 3.15.1 with offscreen PyQt6, the median time for 18 visibility
saves fell from 1,368 ms at `db3719304` to 92 ms. All 327 revisions and
340 stored objects kept their IDs. Six separate instrumented saves each
required zero replay compilations. With 1,536 synthetic scan inputs in
64 windows, the median fell from 3,847 ms to 308 ms. The same workspace
without a stored signature took 311 ms. These are local measurements.

Compare reopened inputs with the same eager reader used by ImageTool.
Use xarray when a checkpoint needs NetCDF decoding. Ordinary reopening
and saving still defer checkpoint reads. A change in calculation chunks
on the signal or a coordinate also needs a new checkpoint. Compare nested
metadata arrays as values, including their shape and data type.

With 24 NetCDF files, four reloads each followed by a save and a reopen
created 96 new scan revisions at `db3719304`. Only one scan changed.
The new implementation created one new scan revision for that change.
Each result kept its accepted input IDs and the saved signature remained
valid after each reopen.

As a control, the 154 pairs of stored scans were compared. All matched.
The comparison took 1.09 s with the eager reader and 4.74 s with the lazy
reader. Neither run kept the arrays in the revision store. This check
excludes loading the incoming scans.

### 60. Display saves

After a user hides an ImageTool, Save records the window change without
visiting unrelated inputs. The native graph owns the calculation. The
accepted revisions, the next recipe, the array references and the approval
of each program stay the same.

At `1852ae668`, a save with 64 windows and 1,536 scan inputs made 3,072
file path resolutions and 3,264 HDF5 object checks for the inputs. It
wrote no new arrays. Code trust took about 25 ms of the 308 ms in
section 59. The Manager also built every window label twice and the
worker serialized the entire manifest twice.

#### Storage and compatibility

Development schema 8 uses one compact display table per generation. A
generation is a complete, independently readable save. It requires no
edit log. The Manager reads supported releases through schema 7 and
converts them on save. Opening a released file leaves its bytes unchanged.
Earlier development layouts and the paging prototype have no reader.

| Owner | Saved fields |
| --- | --- |
| Immutable metadata body | Native graph, retained revisions, scripts, tool results, bindings, node order and paths, payload references, notes, filters and other settings |
| Display table | ImageTool visibility and geometry by stable window ID (UID), Manager window geometry and splitter positions |
| Generation manifest | Schema version, body checksum and the display table, protected by the manifest checksum |

The body keeps a slot for each ImageTool window state. The value occurs
only in the display table. This preserves the order of the attributes when
the reader restores the complete manifest. Save writes no window state to
new array objects. Existing array objects can retain older attributes.
The manifest supplies the current values.

#### Implementation and checks

1. **Regression tests.** The workspace tests check both writers after
   reopen. A reverted note, a show and hide with unchanged geometry, and
   an identical full plan leave the bytes and sequence unchanged. A match
   starts no write session or cleanup. A missing object, damaged newest
   generation or required migration still needs repair or a reported error.

2. **One encoding.** The store encodes each part once. For a full save
   it compares the proposed manifest bytes with the actual newest
   generation. An exact match also requires a valid body, valid objects
   and current file attributes. The reader rejects missing, duplicate and
   foreign window IDs and unknown display fields. The loader, importer
   and compactor use the same restored manifest. The loader and importer
   read the schema version of the recovered generation. A file drop
   checks only the workspace marker in the root attributes before Open.
   If all generations are damaged, the Manager reports the failure
   without scanning a legacy tree on any of these paths.

3. **Edit ownership.** Visibility and geometry use the existing list of
   dirty events. A note and a hide on the same window require a full save
   in either order. The color selector only restores a preview after its
   popup opens. Hiding the parent used to emit an extra color change.
   A link color setting changes saved state. Only a change of link group
   requires new badge colors.

4. **Capture.** After a complete load or full save the Manager indexes the
   verified manifest by UID and records which windows can hold readers
   of this file. It checks the document, store, approval, window order,
   graph, revision records and bindings before reusing that body.
   It drains queued events and captures the changed windows and Manager
   settings. A first show can normalize cursor values or replace an older
   writer version. If any other saved field would change, the Manager uses
   the full writer. Cursor, color, filter and code edits stay on that path.
   The same rule applies to migration, recovery, Save As, mixed edits,
   extensions, unfinished tool results and embedded figure repairs.

5. **Publication and recovery.** The worker checks the file identity,
   workspace ID, sequence and manifest checksum under the store lock.
   It verifies staged metadata before publication and flushes the file
   before reporting success. The first display save after a body change
   can need a second verified copy of the body. Once both copies match,
   the next generation links the older independent copy before removing
   its previous link. The two retained generations always use separate
   body datasets. The store can retire matching links directly. It runs
   ordinary collection when a different body leaves retention and
   preserves leased objects and pinned readers. The tests damage each
   copy in turn and also exercise the file copy fallback without locking.

6. **Completion.** Only the captured edits in the same document become
   clean. A later edit to the same UID stays dirty. A queued save retains
   the cleanup request even if its own changes were reverted. On failure
   the Manager keeps the previous baseline and revalidates through the
   full writer on retry. This covers failure on either side of publication.
   Display saves update only the affected modified flags. They skip label
   construction, revision rebinding, code inspection and signing. When
   the workspace is already first in Open Recent, Save leaves the list
   in place and avoids resolving paths to other files.
   A checksum never grants approval. Open and full save still inspect
   executable content. Tests cover changed recipes, moved and reordered
   owners, partial approval and unapproved code.

#### Measurements

Local tests ran on an M1 Pro with Python 3.14.3 and offscreen PyQt6.
Timing started at the Manager Save call and ended at its completion
callback. This includes publication and excludes drawing the window
and later cleanup. Section 59 used a different Python environment.

**Signed files from main.** Main (`1e1a65303`) wrote a signed schema 7 file
for each size. Each build opened two fresh copies with 64 hidden ImageTools.
After the first show and hide, each trial toggled one window eight times.
All saved signatures and data passed the reopen checks.

| Inputs | Main median | `1852ae668` median | Section 60 median | Section 60 95th percentile |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 281 ms | 31 ms | 2.76 ms | 3.27 ms |
| 384 | 1,009 ms | 85 ms | 2.86 ms | 3.39 ms |
| 1,536 | 3,577 ms | 275 ms | 2.90 ms | 3.53 ms |

For 1,536 inputs the first save converted the file in 243 ms. The next
save took 8.2 ms. Reopening each build's output took 6.98 s on main,
4.27 s at `1852ae668` and 4.29 s here. These last figures use only two
opens each and leave all 64 ImageTools deferred.

**Number of edits.** Two runs reversed the build order. Both used files
with 64 ImageTools and 1,536 inputs. Each input was a 32 × 32 `float32`
array. The median of 20 saves for 1, 8, 32 and 64 changed windows was
2.8, 4.7, 8.6 and 13.8 ms. For one change the GUI returned in 0.59 ms.
A separate instrumented save wrote 10,511 bytes, down from 3,226,648.
It read no body or array, resolved no scan paths and did no graph capture,
payload checks, label construction, code inspection or workspace cleanup.

**Restored windows.** The two builds opened copies of a 0.96 GiB file
with identical logical manifests and arrays. Seven of the 12 ImageTools
needed a full save the first time they appeared. With 300 ms between the
edit and Save to let the plots settle, the median of 144 repeat saves
across two runs fell from 94.9 to 9.9 ms. The 95th percentile fell
from 105.4 to 16.8 ms.
Reopening preserved all 12 arrays, 327 revisions, 340 object references
and 17 code entries. Unapproved code stayed unapproved.

**File drops.** On the same 0.96 GiB workspace, the earlier file check
at `b15cf80c2` opened 349 groups before loading the workspace. Two drops
in fresh sessions took 8.96 and 8.94 s. Checking the root marker took
2.4 and 2.2 ms including dispatch. The full drops took 1.11 and 1.07 s.
Each run used a fresh copy. The saved manifest, the values of all 12
ImageTools and the approval state matched in all four runs.

**Other edits.** In six cycles with 1,536 inputs, a note took 251 ms,
a recipe change 288 ms and a data replacement 265 ms. The previous
medians were 292, 286 and 273 ms. After 50 visibility changes, however,
a replacement took 332 ms here and 279 ms before. A trace showed
59 ms of Python garbage collection during that save. The earlier build
had similar pauses during visibility saves. The first display save
after a note took 9.5 ms with background cleanup complete at 53 ms.
The next took 3.7 ms. A full save with no edits still took 247 ms to
prepare and verify. Save As took 401 ms and reopen took 4.37 s.

**Scale and recovery.** One ImageTool with 1, 64 and 256 native additions
took 2.67, 2.41 and 2.57 ms per display save. At fixed history, files of
0.27, 13.2 and 209 MiB took 2.66, 2.72 and 2.75 ms. The tests opened five
released fixtures and three files from main six times each. Opening a
file preserved its size and modification time. The first note save read no
ImageTool signal datasets. A separate check traced 27–28 ms pauses in two small
fixtures to Python garbage collection. They affected the medians only
when the test forced a collection between Manager sessions.

With 64 windows and 1,536 inputs, 1,024 consecutive saves retained two
independent body datasets at the same addresses. After the first save,
peak additional growth was 11.1 KiB. The median was 2.81 ms and the 95th
percentile was 3.43 ms. The two generations retained all 1,600 objects
and 64 code entries. Closing the workspace released all readers and leases.

**Limit on window count.** The worker rewrites one display table. In a
storage test with a shared payload, changing one row took 1.37 ms at
64 windows, 3.96 ms at 1,024 and 25.41 ms at 8,192. At 8,192 windows,
64 adjacent changes took 25.89 ms and 64 scattered changes took 25.99 ms.
This excludes the GUI. Pages of 32 took 2.05 ms at 8,192 windows in the
earlier prototype. Defer an index until end-to-end measurements on real
workspaces justify another storage format.

### 61. Graph ownership and workspace recovery

Save must protect the document that the user selected. A complete save
must supply the values for each required graph revision. A window edit
can reuse those values without checking every input again. The graph owns
accepted filters and decides which checkpoints are necessary. The Manager
owns edits and document selection. The store owns recovery and publication.

#### Changes and regression cases

The review at `aebaaa891` found seven failures. These tests exercise the
file or the restored windows after the operation.

| Trigger | Result |
| --- | --- |
| [A required checkpoint is lost](../../tests/interactive/imagetool/manager/workspace/test_saving.py) | Open selects the newest complete generation. The store checks for real groups at the paths declared by the graph and windows. A dataset or symbolic link cannot supply a checkpoint. Missing optional extension sources still permit recovery. |
| [A read fails during cleanup](../../tests/interactive/imagetool/manager/workspace/test_store.py) | An unexpected error stops cleanup before any unlink. A missing checksum and a failed checksum read have different outcomes. With no usable generation, cleanup keeps the objects. |
| [Open Recent runs during Save](../../tests/interactive/imagetool/manager/workspace/test_saving.py) | Save, Save As and Compact protect the document before status signals, dialogs and queued events. The Manager checks the document, path and store before writing. Later edits stay dirty. |
| [File synchronization fails after publication](../../tests/interactive/imagetool/manager/workspace/test_store.py) | The error reaches the user. Retry synchronizes the matching commit and resumes pending cleanup. An ordinary unchanged save opens no writer. A failed copy on write leaves the original file intact. |
| [A window has an accepted display filter](../../tests/interactive/imagetool/manager/workspace/test_pending.py) | Python, dialogs and batches publish the accepted operation to the graph. The saved application supplies its arguments and execution settings. The graph also records its input axis order. Hidden windows, copies, figures and code export use that calculation. Previews remain temporary. |
| [A reader starts using an intermediate result](../../tests/test_provenance_graph.py) | The graph chooses the checkpoints on save and checks them on restore. Replacing, releasing or rolling back persistent inputs changes the workspace version. A reader change during a full save prevents reuse of its body. Temporary calculations do not change the checkpoint set. |
| [Migration stops between publication and the header update](../../tests/interactive/imagetool/manager/workspace/test_released.py) | The selected generation determines the schema, including recovery of a released save. Open leaves the file untouched. Save repairs a stale header before a display save can reuse the body. |

The [graph document](../../src/erlab/_provenance/_document.py) contains each
accepted calculation once. Workspace viewer settings omit the filter. The
[importer](../../src/erlab/interactive/imagetool/manager/_workspace/_migration.py)
reads released viewer settings once and captures the source and displayed
values. Standalone ImageTool files still carry their filters. The prior
development layout of schema 8 has no compatibility reader.

The [history editor](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
reads the displayed revision even when its input has no recorded producer.
Replaying a filter on a hidden scan uses the settings from acceptance
without opening its window. The
[metadata editor](../../src/erlab/interactive/imagetool/manager/_metadata_editor.py)
changes the source before the filter. On a
[watched scan](../../tests/interactive/imagetool/manager/provenance/test_watched_tools.py),
the next frame keeps assignments made before or after the filter. A
delayed scan with a filter supplies one frame on first use, including
when that first use is a metadata edit.

When a linked child reads a native result, its
[input](../../src/erlab/interactive/imagetool/manager/_wrapper.py)
names the displayed parent revision. The child keeps its own selection
and the live link for Refresh. Apply the same Gaussian filter to a scan
and its linked copy. The
[batch test](../../tests/interactive/imagetool/manager/test_mainwindow.py)
checks that the child's history contains the parent's revision and that
Copy Full Code reproduces both filters from the raw scan, before and
after reopening. For a cut from a mesh correction, the generated selection
acts directly on `corrected` or `mesh`. The
[output test](../../tests/interactive/imagetool/manager/provenance/test_dependencies.py)
executes both versions and checks the selected values. If a proposed edit
has no executable code, its approval check needs no parent data.

In MeshTool, **Undo edge correction** updates the input preview. On
PySide6 the checkbox could also pass its checked state as the flag
that initializes the four result images. This replaced the accepted
images with placeholders until the next calculation or reopen. The
flag now requires a keyword. The [preview test](../../tests/interactive/test_mesh.py)
checks the four images immediately after the edit and again after
reopening the tool.

A visible child can open before its hidden parent joins the graph. The
[loader](../../src/erlab/interactive/imagetool/manager/_workspace/_loading.py)
checks the parent's saved ID against the import mapping and reads the
display checkpoint from the incoming graph.

Importing a second copy of a workspace can change a scan's ID. Until
the first save, a hidden figure still reads its recorded spectrum from
the original file. It retains the original ID for that lookup. If the
scan changes or closes, the figure reads the saved snapshot, including
the filter result in the saved graph. If the snapshot is unavailable,
the figure cannot substitute another scan. Refresh uses the imported
window. Saving the combined workspace retires the old ID mapping.
Released files with these references already identify the source in
the manifest. Looking up the position of a window in the live tree
cannot recover a missing reference.

A malformed window table can resemble an empty workspace. Recovery
checks that the table is a list before applying window settings. If the
newest save fails this check, the previous complete save stays available.
A full save validates the groups required by its manifest. During one
cleanup pass the [store](../../src/erlab/interactive/imagetool/manager/_workspace/_store.py)
checks a shared physical group once. This check verifies the group type
and presence. It does not read the scientific arrays or test every chunk
for corruption. Both independent metadata bodies retain their checksums.

#### Save and load measurements

The comparison used offscreen PyQt6 on an M1 Pro with Python 3.14.3.
Main (`1e1a65303`) wrote each signed schema 7 file. Both PR versions
opened fresh copies. Two runs reversed the build order. Each run opened
64 hidden ImageTools, showed and hid one window, then saved eight more
visibility changes. Every build reopened the saved data with its 64
programs still signed. Times run from the Manager call to its completion
callback. They exclude plotting and later cleanup.

| Inputs | File (MiB) | Main median | Section 60 (`aebaaa891`) | Section 61 | Section 61 95th percentile |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.22 | 244 ms | 2.88 ms | 3.17 ms | 3.67 ms |
| 384 | 3.49 | 986 ms | 2.69 ms | 2.76 ms | 3.32 ms |
| 1,536 | 10.38 | 3,641 ms | 3.08 ms | 2.84 ms | 3.38 ms |

Each median uses 16 saves. The small differences between sections 60
and 61 changed direction with the input count. The repeat save stayed
near 3 ms on both builds. At 1,536 inputs the GUI returned in 0.54 ms
here. A separate instrumented save read 9,287 bytes from the small
manifests, wrote 2,322 bytes of metadata and synchronized the file once.
It read no body or scientific array, checked no checkpoint or program
and did no graph capture.

| Operation with 1,536 inputs | Main | Section 60 | Section 61 |
| --- | ---: | ---: | ---: |
| Open the released format | 6.04 s | 3.52 s | 3.43 s |
| First save, including migration on the PR | 3,617 ms | 236 ms | 258 ms |
| Second save | 3,689 ms | 7.82 ms | 7.70 ms |
| Reopen the saved file | 6.05 s | 3.32 s | 3.35 s |

These four rows use two observations per build. That is too few to
resolve a small difference in migration time. A separate trace showed
that Python garbage collection could add about 46 ms to the first save.

**Changes to more windows.** At 1,536 inputs, saving changes to 1, 8, 32
and 64 windows took 3.02, 4.62, 7.56 and 10.90 ms here. Section 60 took
3.25, 4.76, 7.75 and 11.66 ms. Each median uses 20 saves. The worker
still writes one display table for all windows.

**File size and history.** One window with an uncompressed array took
2.40, 2.69 and 2.75 ms for files of 0.27, 13.19 and 208.57 MiB.
One window with 1, 64 and 256 native additions took 2.47, 2.51 and
2.64 ms. Each median uses ten saves. Reopening checked all the recorded
steps, both graph checkpoints and the final values.

**Sustained use.** For 1,024 consecutive visibility changes with 64 windows
and 1,536 inputs, the median was 2.86 ms here and 2.77 ms on section 60.
The first and last 128 saves took 2.78 and 2.77 ms here. The 95th
percentile over the whole run was 3.64 ms. The file varied by 2,322
bytes and never exceeded its size after the first measured save. Both
bodies kept their original addresses at each check. The two generations
retained all 1,600 objects. Closing released the readers and leases.

**Restored windows.** A 0.96 GiB file used an earlier development format.
The comparison converted the metadata of temporary copies for each build.
After each edit, the test allowed 300 ms for drawing before timing Save.
Seven of the 12 ImageTools needed a full save when first shown. The median
of 144 repeat saves was 14.22 ms here and 14.13 ms on section 60. All
used the display table. Reopening preserved the 12 signal arrays, the
graph, 327 revision IDs, 340 object references and 17 unapproved code
entries.

**Full saves.** A note change took 223 ms and an explicit Save without
edits took 217 ms at 1,536 inputs. An unchanged save checks the document
without opening a writer. The two visibility changes after a note took
7.89 and 3.45 ms. Save As took 323 ms and Compact took 979 ms. The first
four measurements use 12 saves each. Save As and Compact use two each.

### 62. Tool calculations and workspace integrity

Correct a spectrum with a gold reference, crop it to four angles and
open the saved workspace. Showing the fit must leave all four angles
unchanged. Changing **Shift coords** can extend the energy axis. Refresh
must still apply the crop. Moving the window to the top level must have
no effect on either calculation.

The graph owns the accepted applications, the next recipes, their input
roles and the identity of each tool output. An editor submits a completed
calculation or a change to an output setting. The Manager supplies windows,
requests updates and installs results. The tree controls placement.
Only the graph determines which calculations a change affects.

Run selection, fitting, editing, export and restore in a process that
rejects imports of Qt and `erlab.interactive`. Keep data conversion,
notebook code and checks on stored fit content in the shared Python
modules. The Manager owns the open document, approval prompts and window
installation. It must never supply a second recipe or cached Auto state.

#### Implementation sequence

1. Reproduce the six findings across workflows. Combine editing, promotion,
   Auto, delayed restore and save. Check the recorded inputs and next
   calculation separately. Damage an array inside a physical checkpoint
   and check what survives another save.
2. Publish accepted tool operations, settings and ordered input revisions
   directly. Carry the chosen source or displayed role through selections
   and all results of the same run. Construct Python descriptions at the
   export boundary. Preserve independent labels and approved programs.
3. Bind a tool output in its graph recipe. An edit changes only its
   operation or complete group. Preserve later operations, pins, settings
   and display filters. Opening a restored editor must leave the saved
   calculation intact. Use the same bindings for promoted and nested rows.
4. Check the physical structure that the checkpoint reader requires before
   accepting a generation. Use the same checks for recovery, publication
   and cleanup. Avoid reading numerical values. An unexpected read error
   must stop cleanup before deletion.
5. Reuse a verified display base when all accepted tool results have been
   committed. A new result or a pending repair must take the full save
   path. Retain the document, approval and reader checks from sections
   60 and 61.
6. Bound cleanup work and give a queued Save priority. Recheck leases and
   reader pins before removal. Measure visibility changes with completed
   tools, full saves, reopen and bulk cleanup separately.

Keep the released workspace readers and standalone exports. Schema 8
is still in development. It needs no reader for an earlier development
layout.

#### Boundaries and regression cases

The [graph](../../src/erlab/_provenance/_graph.py) accepts data, operations
and ordered revision IDs. It can run without a window. The
[Manager adapter](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
captures the inputs of a completed run and installs the results. A Python
step or a released callback can still supply a checkpoint. Neither can
supply a second recipe for a native result.

For an edit to both a native calculation and a Python step, the host gives
the graph the protected checkpoints and a review function. The graph
makes the proposed records available during review. If review fails, it
restores its records before the host undoes the window changes. After
approval, the graph publishes both results together. Only then do the
windows and Auto receive notifications. The graph keeps its transaction
private.

| Workflow | Guarantee |
| --- | --- |
| [Record a tool run](../../tests/interactive/test_mesh.py) | A filter distinguishes the source scan from the displayed scan. Both results of mesh removal use the chosen input. Opening a result or saving the workspace needs no generated script. |
| [Edit a tool output](../../tests/test_provenance_graph.py) | A binding identifies a view of a shared result or a second array. The graph changes the specified step or complete group. It keeps later steps, pinned operands, filters and the settings used by each step. A deleted step cannot transfer control of the next operation to the editor. |
| [Move and restore a corrected spectrum](../../tests/interactive/imagetool/manager/workspace/test_saving.py) | Opening the fit again leaves the accepted correction intact. **Shift coords** changes the correction alone. With Auto off, **Copy Full Code** reproduces the displayed values before and after Refresh. This works for both nested and promoted windows. |
| [Recover a damaged save](../../tests/interactive/imagetool/manager/workspace/test_store.py) | Check the physical arrays, dimensions, coordinate names and chunk layout of each required revision. A missing item disqualifies the generation. A read error stops cleanup. An unrestricted writer invalidates previous checks, including for operations nested in that writer. |
| [Save a display change](../../tests/interactive/test_mesh.py) | A completed tool can use the display table when the saved references point to its accepted results. A new calculation, a changed reader or an unrepaired document still requires a full check. |
| [Retire old checkpoints](../../tests/interactive/imagetool/manager/workspace/test_store.py) | With file locking, each worker unlinks at most 64 objects. It reuses the remaining candidates only for the same file and generations. It checks active readers again before deletion and yields to a queued Save. Without locking, cleanup uses one file copy for all removals. |

[Import tests](../../tests/interactive/imagetool/test_module_split.py)
load every native module. The [workflow test](../../tests/test_provenance_graph.py)
blocks imports of Qt and `erlab.interactive` in a fresh interpreter.
It exercises selection, fitting, approval checks, file loading, edits,
Auto, copy, restore and Python export. The application still owns the
approval prompt and decides which document can authorize execution.

A [released output](../../tests/interactive/imagetool/manager/workspace/test_released.py)
without a graph recipe can still use its original callback. Once it has
a graph binding, only the graph controls updates. Replacing that result
with unrelated values detaches it. Reopening the workspace cannot
reactivate the old callback.

If the label `sample angle` belongs to the second axis of a square
image, the first axis has the same length. The reader checks the saved
dimension names against the attached scales before restoring the label.
For byte strings, NetCDF adds a character axis. It chooses the disk
layout. The saved calculation still specifies the Dask chunks for
each original axis.

#### Save and recovery measurements

On an M1 Pro with Python 3.14.3 and offscreen PyQt6, main
(`1e1a65303`) saved 64 hidden ImageTools. Each window had a signed
Python step that added 1, 6 or 24 separate 12 × 12 float32 arrays.
This workload uses different files from section 61. Use the main and
PR measurements from the same table for comparison.

Each run opened a fresh copy, showed and hid one window, then saved
14 more visibility changes (four on main). Five note edits forced full
document saves. Each run reopened the file and checked the sum in the
first window, the note, the retained revisions and all 64 signatures.
The table shows the time from Save to its completion callback. It
excludes drawing and subsequent cleanup.

| Inputs | File (MiB) | Main | Before section 62 (`29a89a744`) | Section 62 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.77 | 101 ms | 3.68–5.64 ms | 3.80–10.19 ms |
| 384 | 1.71 | 156 ms | 3.70–4.36 ms | 4.23–7.85 ms |
| 1,536 | 4.51 | 448 ms | 3.94–5.23 ms | 3.99–5.71 ms |

The ranges give the median repeat save in each of two processes with
the build order reversed. Main ran once. Background load varied. These
times cannot resolve small differences between the PR builds.

Both PR builds converted the document on the first save. A note edit
also required a full save. Showing a window for the first time can
change its cursor positions. The individual open and migration times
varied too much to identify small regressions.

| Operation with 1,536 inputs | Main | Before section 62 | Section 62 |
| --- | ---: | ---: | ---: |
| Open the schema 7 file | 9.51 s | 9.17–14.54 s | 9.98–19.03 s |
| First save | 395 ms | 111–193 ms | 84–213 ms |
| Second save | 395 ms | 5.25–13.27 ms | 5.80–8.60 ms |
| Median note edit | 446 ms | 108–157 ms | 69–78 ms |
| Reopen the saved file | 9.02 s | 8.68–14.85 s | 9.94–12.24 s |

**Cost of recovery checks.** Four reads per file isolated the cost of
opening the newest valid generation, without building windows. At
64, 384 and 1,536 inputs, the median rose from 19, 20 and 29 ms to
39, 131 and 482 ms. The reader now checks the physical array headers
and dimensions once. It still has to visit every required checkpoint.

A separate trace of the final build checked all 1,536 headers at open,
none during 16 visibility saves and five note edits, and all 1,536
again at reopen. The median repeat save took 7.57 ms. The first save
in this trace took 1.23 s. Python garbage collection accounted for
1.07 s of it. A display save still writes a table for all windows.
Neither the file size nor the number of steps alone predicts latency.

**Completed tool.** Run MeshTool on a scan. Show or hide another
ImageTool, first with no history and then with 256 scalar additions.
Reopen and check the final array. The two runs for each build used ten
saves after four warmups.

| Median visibility save | Before section 62 | Section 62 |
| --- | ---: | ---: |
| No extra steps | 5.81–5.97 ms | 3.10–3.42 ms |
| 256 additions | 31.65–34.15 ms | 3.26–3.64 ms |

With 256 additions, the GUI returned in 0.63–0.74 ms compared with
16.81–18.08 ms before the change.

**Cleanup.** Each trial published three generations with local
32 × 32 float32 arrays and dimension scales. The last two generations
shared the same inputs. The oldest also held an equal number of
unreferenced inputs. On a volume with file locking, the test timed
the store calls through the last deletion. It checked the two remaining
generations and the number of retained objects.

| Objects removed | Main | Before section 62 | Section 62 |
| ---: | ---: | ---: | ---: |
| 128 | 123 ms | 251 ms | 8.7 ms |
| 512 | 1,106 ms | 2,990 ms | 34.0 ms |

Each value is the median of three trials. Removing 512 objects used
eight batches here. The first batch checked the retained manifests and
took 13.8–14.8 ms. No later batch took more than 3.9 ms. These trials
used recently published, verified checkpoints. They exclude worker
scheduling and the cost of opening a file for the first time.

### 63. Editing and recovering calculations

KspaceTool shows a work function of 4.7 eV. Select one converted
spectrum in the Manager and change the work function to 4.1 eV in
**Provenance**. Saving and reopening the workspace must preserve the
momentum coordinates calculated at 4.1 eV. Changing the resolution in
the editor must preserve the work function in each linked conversion.
An explicit work function edit applies to the linked conversions.

The native graph owns both the accepted calculation and the next recipe.
The Manager installs results and schedules work. The same rules apply to
nested and promoted windows, including while an editor is closed or its
controls are waiting to be restored.

| Action | Effect on the calculation |
| --- | --- |
| Open, hide, show or redraw a window | None |
| Restore controls or change the preview | None |
| Inspect recorded steps, copy code or save a workspace | None |
| Create an output | Record the operations and bind the inputs once. |
| Edit a calculation setting | Change only that setting in each linked output's pending recipe. |
| Accept a result | Record the arrays, inputs and settings of that run. Keep independent edits to the outputs. |
| Refresh or Auto | Evaluate the pending recipe in the graph. |
| Edit a recorded step | Change the selected calculation through the graph. |
| Undo or Redo | Apply the specific calculation or display change. |

An editor that enters the Manager with a completed run can supply it once.
This also applies to embedded results in released workspaces that have no
graph record. A saved graph entry takes precedence on every later read.
A background result is valid only for the job and input revisions that
started it.

#### Implementation sequence

1. Reproduce the six failures on `222d7ce0c`. Save before and after
   processing events. Edit a linked calculation in the tool and in
   **Provenance**, with Auto on and off. Revert changes in a chain of followers.
   Reload an unchanged Dask scan shared by two results. Damage a coordinate
   association and a separate ImageTool payload in temporary workspaces.
2. Submit setting edits when they occur. Defer expensive computation and
   drawing. A completion supplies the inputs and settings of that run.
   Discard superseded jobs. Restore and redraw cannot submit edits.
3. Use the graph's existing bindings for each output. Preserve unrelated
   settings, later operations, input roles, pins and filters. Save and
   export recorded results without polling the editor. Keep initial
   adoption for standalone tools and migration of released workspaces.
4. Reconcile freshness in dependency order on affected branches. Compare
   the applied operation and its inputs with the next recipe. Reverting
   one edit must preserve any other reason to refresh.
5. Check that the reader can reconstruct the recorded coordinates. Use
   the same interpretation of attributes for lazy access and comparison.
   Preserve scalars and one-element arrays as distinct metadata.
6. Validate required window payloads as well as graph checkpoints before
   publication, recovery and cleanup. Fall back to a complete generation.
   A partial recovery must leave the original file available for salvage.
   Stop deletion on an unexpected read error.

#### Ownership checks

The operation in the graph declares the type of edit that it accepts.
An edit applies to that output's current operations. For example, a change
to the lower limit of `kx` keeps the upper limit, the `ky` grid and any
later steps. When the angle scale changes, each scan keeps its own normal
emission offsets. Compute the raw angles from the calibrated angles and the
new scale. Preserve the order of the recorded operations. Moving a
coordinate assignment across the normal emission calibration can change
the offsets. Only a newly explicit setting needs a position in the group.
The same rules apply to Undo and Redo. Publishing a new run can change
the operands of a view. It cannot replace its operations.

The [3.30.1 contributor guide](https://github.com/kmnhan/erlabpy/blob/dde71605a2ceea84b85d63781606a5f5dbc5c23f/docs/source/contributing/interactive-tools.md#imagetool-outputs)
lets an extension supply an array to a callback output. Keep this interface
only for tools without native calculations. After a prompt, recheck the
binding before using a callback. A new calculation made while the prompt
is open can give the window its own native recipe. Replacing the original
data releases an output callback, including before a released tool has
run again.

The Manager reads live dependencies from the graph. A tool can also have
named inputs for its next run. A figure uses the sources of its enabled
plotting operations. The Manager indexes these bindings and checks the
current input revisions when it needs a status. This lets a hidden figure
detect changes to its source before the window list redraws.

[Tool workflows](../../tests/interactive/imagetool/manager/provenance/test_tool_ownership.py)
compare the test cases with the saved tool registry. The ten outputs
cover six tools. The tests block publication and editor calculation
getters during passive actions. They check the records and values after
editing a recorded step, execute copied code and refresh promoted
results after removing the editor. The denoising test doubles the
intensity in place of model inference. It checks that copied code uses
the settings of the accepted run even after the user changes a control.
[Native workflows](../../tests/test_provenance_graph.py) also run in a
separate interpreter that rejects Qt and Manager imports.

#### Recovery checks

Window and revision readers share the rules for dimension scales,
auxiliary coordinates and private coordinate names. An empty figure has
its own dimension. An empty array that represents a reference uses the
reference dimension or the compact encoding without a dimension scale.
The generation must supply exactly the references its payload needs.

If a complete generation survives, open it. If only individual images
survive, ask before recovering them as independent data. Omit calculations
and executable content from these images. Require Save As for a partial
load and preserve the original file. Unexpected storage errors stop
cleanup.

#### Save and load measurements

An M1 Pro ran Python 3.14.3 and PyQt6 offscreen. Main (`39ada7d36`)
wrote each workspace with 64 signed Python calculations. Each calculation
added 1, 6 or 24 separate 12 × 12 float32 arrays. Main, the previous
PR (`222d7ce0c`) and section 63 each used two fresh copies of every file.
The second run reversed the build order.

The first table gives the median time in milliseconds from Save to its
completion callback. It excludes drawing and later cleanup. Each row
uses 32 visibility changes per build after two initial saves per copy.
The first save on the PR includes migration. All 64 signatures survived
reopening.

| Inputs | File (MiB) | Main median | Previous PR | Section 63 | Section 63 95th percentile |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.77 | 92.87 | 3.65 | 4.10 | 4.83 |
| 384 | 1.71 | 167.87 | 3.85 | 4.02 | 5.28 |
| 1,536 | 4.51 | 438.01 | 3.87 | 3.65 | 4.55 |

| At 1,536 inputs | Main | Previous PR | Section 63 |
| --- | ---: | ---: | ---: |
| Open the original file (s) | 9.34 | 9.35 | 9.96 |
| First save (ms) | 408.51 | 98.34 | 70.21 |
| Save a changed note (ms) | 431.07 | 69.47 | 68.10 |
| Reopen the saved file (s) | 9.53 | 8.65 | 9.24 |
| Read and validate a generation (ms) | 30.04 | 533.80 | 609.78 |

Open, first save and reopen use two observations per build. They cannot
resolve small differences. Each note change writes full metadata and
reuses the arrays. The 12 separate generation reads per build exclude
window creation. The PR checks that the reader can reconstruct each
array. These checks increase the time to open a workspace.

Four additional runs per build profiled Open at 1,536 inputs. The median
metadata stage took 12 ms on main, 473 ms on the previous PR and 537 ms
in section 63. The median total times were 9.65, 9.61 and 10.24 s.
Restoring the 64 ImageTools took 6.77–7.08 s, including about 4.1–4.2 s
for the secondary plots. The metadata check explains only part of the
variation in total time.

A separate trace recorded eight display saves at each input count.
They used display publication alone. They did not capture the graph,
check freshness, validate arrays or start cleanup. Reopening the largest
case checked each of its 64 windows and 1,536 inputs once. The payload
checks also passed with HDF5 dataset reads and Dask tasks blocked for
all three signed files and the 982.4 MiB workspace.

| Other cases (median ms) | Main | Previous PR | Section 63 |
| --- | ---: | ---: | ---: |
| Show or hide a window beside MeshTool | 6.88 | 3.78 | 4.31 |
| Same with 256 more recorded steps | — | 3.85 | 3.92 |
| Show or hide one of 12 images in a large workspace | — | 5.70 | 5.42 |
| Save after reloading the shared Dask scan | 43.35 | 42.42 | 24.20 |

Both PR versions restored the corrected scan and the mesh. On main the
editor reopened without either array.

The 982.4 MiB file was a temporary copy of an older development
workspace. Only the copy's metadata was converted to the current
layout. Main cannot open it. Each PR version saved 144 repeat
visibility changes. Section 63 took 5.42 ms at the median and 10.03 ms
at the 95th percentile. The slowest repeat took 67.72 ms. The median
first save per window took 62.69 ms. In a separate trace, the writer
version and the setting for robust color limits differed in seven
windows. Their first save wrote full metadata. All 72 subsequent
changes after two warmups per window used the display table on each
build. Reopening preserved the 12 signal arrays, the graph, 327
revision IDs and the approval state of all 17 code entries.

Two results shared a 768 × 256 float64 Dask scan with scalar temperature
metadata. After four reloads of one result, section 63 retained the
original input ID for both results and one physical copy. Main and the
previous PR stored three copies.

#### Verification of section 63

All six regressions failed on `222d7ce0c` before the fixes. The local
macOS runs accounted for all 13,352 tests collected on each binding.
PyQt6 passed 13,337 and skipped 15. PySide6 passed 13,335 and skipped
17. The common skips required other platform features or optional
dependencies. Two more tests required PyQt6. All 34 tool ownership
cases passed on each binding.

The wheel passed all 247 native graph tests with Qt, pyqtgraph and
`erlab.interactive` imports blocked. Separate runs of all four DenoiseTool
cases with the CPU model passed on each binding. A separate check compared
freshness after 19,338 edits and reversals in 100 generated graphs with
an independent calculation. All comparisons matched. The repository's
graph probe visited five entries and evaluated four operations at both
1,000 and 10,000 entries.

### 64. Enforcing graph ownership

After a calculation, close its editor. The graph must still identify the
accepted values, the inputs that produced them and the next calculation.
History, export and saving read those records. A new fit can require a
tool or a file. The graph must be able to say that the result needs that
fit even when the editor is hidden.

| Decision | Owner |
| --- | --- |
| Accepted operations, values and operands | Native graph |
| Live input bindings, pending edits, their inverses and freshness | Native graph |
| Unapplied controls, plots and ordering of Undo actions | Editor |
| Window placement, scheduling, approval and installation | Manager |
| Required physical variables and calculation layouts | Workspace store |

#### Implementation sequence

1. Reproduce the failures on `7da3c40d7` before changing production code.
   Use the registered output workflows, actual fitting, Undo, Auto,
   deferred restore, Copy Full Code and temporary workspaces. Count
   visits to earlier operations on repeated input publication.
2. Publish completed runs, output edits and invalidations explicitly.
   Commit the inputs, settings and all arrays of a run before notifying
   observers. Reject superseded work. Fit2D selects rows from accepted
   fits without rerunning them. Undo restores the selected rows for all
   parameter outputs. Transpose invalidates the discarded fits.
3. Have the graph record the effective changes to each linked output.
   Keep that record with the editor's existing history entry. Undo and
   Redo change only those fields in the affected calculations, including
   previously implicit settings. Preserve independent edits, pending
   work, pins, filters and subsequent operations. A new or detached
   output must not inherit another output's Undo action.
4. Bind native tool inputs in the graph, including inputs of retained
   results without an executable recipe. Compare the exact source or
   displayed revision used by each slot. A reverted filter must restore
   freshness across editors and followers without clearing any fits.
   Preserve other reasons to refresh. Keep callbacks for released
   extensions and support genuine Python calculations at their boundary.
5. Stop ordinary invalidation at an already stale follower. Reconcile
   the affected branch if an earlier revision, recipe or available
   input returns. A newly allocated input cannot be an earlier operand.
6. Record which variables an immutable workspace object requires before
   writing it. Include fit reports and the calculation chunk layout of
   each new checkpoint. Use one check for publication, recovery, reuse
   and cleanup. Reuse verified objects on a display save. Confirmed
   damage disqualifies a generation. An unexpected read error stops
   cleanup. Preserve partial recovery through Save As.
7. Decode attributes according to the writer of the object. Preserve
   scalar and array shapes when opening, linking, comparing or rewriting
   released scans. Import released checkpoints that predate calculation
   layouts. Schema 8 needs no compatibility with earlier development
   builds.

#### Acceptance checks

- Drive the same filter change and reversal through every registered
  native output. Compare displayed values, accepted revisions, pending
  calculations and status before and after saving. Check synchronous
  observers, cancellation, rollback, promotion, duplication and closure.
- Change a linked work function from independent values of 4.1 and
  4.7 eV to 4.3 eV. Undo must recover both momentum grids with Auto on
  or off. Test combined edits and intervening changes to other fields.
- Select two of three fitted rows and undo the selection. Compare the
  editor, new outputs, refreshed results and executed notebook code.
- Remove a required fit variable or calculation layout in the newest
  save. Open, change the layout, save, clean up and reopen. Verify the
  last complete calculation and its numerical results.
- Test both Qt bindings and run native workflows without Qt or the
  Manager. Check the declared outputs against the tool registry.
- Compare repeated input publication with `222d7ce0c` and `7da3c40d7`.
  Repeat the section 60 visibility saves with 64, 384 and 1,536 inputs.
  Measure migration, full saves, reopening and cleanup separately.

#### Implementation and verification

The first regression tests failed on `7da3c40d7`. The fixes use the
existing graph publication, editor history and workspace generation.

- A tool can retain a fit without a recipe to run it again. Each live
  input records its name, source window, role and accepted revision in
  the graph. The same index serves these inputs and recipe bindings.
  The Manager schedules work and reports availability. It cannot change
  a binding through saved editor settings or a delayed status update.
  Undoing a filter preserves a request to refit, whether it came before
  or after the filter change.
- The graph checks the input revisions when a job finishes. During a
  refit, Save uses the last accepted inputs and fit report. Cancellation
  restores them. Changing the selected Fit2D rows publishes the parameter
  table once. Missing rows remain NaN. Transpose discards the fit.
- Undo stores the graph's inverse for each changed setting in the
  existing editor history. The tests compare both converted spectra
  after Undo and Redo, including automatic sampling on one axis and an
  explicit spacing on the other. An independent edit survives Undo.
- Each new tool object records its required variables before writing.
  A missing fit report or checkpoint layout rules out that generation.
  The store uses the same requirements when saving, opening, reusing
  objects and cleaning up. Only retained checkpoints from released
  layouts can omit the calculation layout.
- Direct HDF5 writes preserve single-element array attributes. For
  older netCDF files, a numeric scalar and a one-element vector can
  have identical storage. The reader follows the netCDF scalar convention
  in that case. Hard links use the format of the physical scan.

The tests check the ten named outputs of six tools against the registry.
They compare accepted data, status and the results of running copied
Python. A separate model agreed with the graph on 240,000 freshness
checks across 150 random graphs. These trials included 2,009 graph
document round trips. Both Qt bindings also passed the eight DenoiseTool
cases with the bundled CPU model.

On macOS the complete suite collected 13,402 tests on each binding.
PyQt6 passed 13,387 and skipped 15. PySide6 passed 13,385 and skipped
17. The skips need a different platform, backend, binding or optional
dependency. One earlier focused PyQt6 run stopped while drawing a curve
during test setup. Repeating the three state cases eight times on each
binding and running both full suites did not reproduce it.

The wheel passed 259 graph tests with Qt, pyqtgraph and
`erlab.interactive` imports blocked. Ruff, mypy, the CI partition check
and the HTML and Markdown builds passed. All five repository probes
passed. The graph probe visited five inputs and ran four calculations
with either 1,000 or 10,000 unrelated entries.

#### Publication and save times

On an M1 Pro with Python 3.14.3, each trial published a new 4 × 4 scan
to results that were already stale. Each result had a chain of renames.
The table gives the median time in microseconds for 101 calls to
`adopt_checkpoint`. The first two builds were `222d7ce0c` and `7da3c40d7`.
The timer excluded setup, ID allocation and the first invalidation.

| Results | Steps per result | Section 62 | Section 63 | Section 64 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 7.0 | 22.0 | 8.1 |
| 3 | 32 | 6.9 | 146.4 | 8.0 |
| 3 | 512 | 7.0 | 2,178.1 | 8.1 |
| 64 | 32 | 11.5 | 3,093.0 | 12.8 |

A new input ID cannot match a previous operand. The graph skips the
history of stale results for that case. When an earlier input becomes
current again, the graph checks the affected branch and its joins.

**Signed workspaces.** Each file from main (`39ada7d36`) contained 64
hidden ImageTools. Each Python calculation used 1, 6 or 24 separate
12 × 12 float32 arrays. Main, section 63 (`7da3c40d7`) and section 64
each opened two fresh copies of each file under offscreen PyQt6. The
second pass reversed the build and size order. All signatures, input
IDs and window counts survived reopening.

The table gives milliseconds from Save to its completion callback.
It excludes painting and subsequent cleanup. Each row uses 32 visibility
changes per build after two initial saves per copy.

| Inputs | File (MiB) | Main median | Section 63 | Section 64 | Section 64 95th percentile |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.89 | 83.05 | 3.04 | 2.90 | 3.15 |
| 384 | 2.35 | 137.48 | 3.10 | 3.06 | 3.31 |
| 1,536 | 7.60 | 363.81 | 3.42 | 3.35 | 3.56 |

| At 1,536 inputs | Main | Section 63 | Section 64 |
| --- | ---: | ---: | ---: |
| Open the original (s) | 8.39 | 8.76 | 8.61 |
| First save (ms) | 361.43 | 62.93 | 62.59 |
| Save a note (ms) | 365.04 | 71.06 | 64.12 |
| Write a new file (s) | 2.39 | 2.71 | 2.61 |
| Reopen the saved file (s) | 9.57 | 9.87 | 9.74 |
| Read and verify a generation (ms) | 4.17 | 475.67 | 478.05 |
| Cleanup and events after a repeat save (ms) | 19.92 | 0.20 | 0.19 |

Open, first save, note change, full write and reopen have only two
observations per build. The first save on the PR includes migration.
Full writes use a new destination. The separate generation reads omit
the GUI and use 12 observations per build. The last row includes processing
Qt events until cleanup finished. Verifying the structure of each array
costs more than reading the manifest on main. A display save reuses the
verified generation.

A separate trace counted eight display publications at each size. They
did no graph capture, freshness checks, payload validation, code approval
updates or cleanup. The same path handled ImageTool visibility with
completed tool results. Changing an editor window still writes full
metadata.

**Large workspace.** A 984.6 MiB temporary copy used the current
metadata layout. The original used an older development layout of
schema 8. Only the benchmark copy was converted. Each PR build used
two fresh copies and six repeat saves per ImageTool after a show and
hide. The median of 144 saves was 3.33 ms here and 3.40 ms on section 63.
The 95th percentiles were 4.16 and 4.03 ms. The median first save after
showing each window was 52.84 ms here. It can write full metadata.
A separate trace counted 72 display publications in 72 repeat saves.
Reopening preserved all 12 signal arrays, the graph, 327 revision IDs
and the unapproved state of all 17 code entries.

### 65. Calculations independent of editors

The review of `dfc99ba0d` found a saved Fit2D report that disagreed with
its parameter plot. Both appeared current. GoldTool could refit the gold
reference when only the sample changed. The unit of ownership is a
calculation. One editor can run several calculations. A calculation can
have several views or none.

#### Ownership and execution

The native graph resolves each input, including its selection, binding
and accepted revision. It records the settings and operands of a run.
An editor supplies unapplied controls and displays progress. The Manager
schedules work, obtains approval and installs views. The workspace stores
the committed state. Removing an editor must leave enough information to
inspect the result, explain its status, save it and plan the next update.

Use the existing graph planner and publication mechanism. Give the
worker the resolved inputs and settings. Check that the request and its
operands are still valid when it returns. Commit the results, reports
and their dependencies together. Emit public notifications after that
commit. Cancellation, failure and superseded work must leave the last
accepted calculation intact. Refresh that needs an unavailable fit must
stop before changing the editor or any result.

#### Implementation order

1. Add failing regression tests against `dfc99ba0d` first. Drive the
   actions and workers that exposed the failures. Compare numerical
   results and execute copied Python.
2. **Fit2D.** Pause an 18-row refit after seven rows. Save and reopen.
   The report, parameter plots and copied Python must describe the last
   completed run. Incomplete rows are temporary. Test success, failure,
   cancellation and supersession. Duplicate a derived input and change
   the row selection. Preserve the calculation and its replay inputs.
3. **GoldTool.** Separate the reference fit from the sample correction.
   Change the sample alone. A followed sample must update the correction
   without refitting the edge. A fixed sample must keep its value.
   Verify the dependency display, cancellation, save and reopen.
4. **Check both tools before migrating any others.** Test the two
   workflows under PyQt6 and PySide6. Check the graph without a live
   editor. Resolve discrepancies before continuing.
5. Cover Fit1D and ResolutionTool without requiring a named ImageTool
   output. Migrate KspaceTool, DerivativeTool, DenoiseTool and MeshTool.
   Exercise manual and automatic updates through the same graph plan,
   including deferred restore and operations downstream of a tool.
6. Remove independent Manager input resolution, editor binding and
   freshness decisions, direct replacement of managed inputs and
   duplicate scheduling for native calculations. Keep adapters for
   standalone tools, released extensions and released workspaces.
   Change the development format directly.

#### Verification

- Save from synchronous observers during an update. Reopen and compare
  the inputs, results and executed code. Attempt a conflicting direct
  input replacement and verify that it cannot change the calculation.
- Check every built-in tool, including those without image outputs.
  Exercise filter reversal, Undo and Redo, cancellation, promotion,
  duplication, closing editors, hidden restore, Auto and manual Refresh.
  Check that native workflows cannot invoke the old callback path.
- Run graph checks without Qt, the affected suites on both bindings,
  released workspace and recovery tests, and the repository checks.
- Compare display saves at 64, 384 and 1,536 signed inputs with main
  and `dfc99ba0d`. Count work on unrelated entries and already stale
  branches. Preserve indexed invalidation and section 60 display saves.
  Check migration, full writes, reopen and cleanup separately.

#### Fit2D and GoldTool checks before migration

The new tests failed on the section 64 branch. After the first two
ports, 388 tests passed on each Qt binding. A further 36 focused checks
passed on each binding after tightening operand checks and report loading.
The groups overlap. All 264 graph tests passed.

- After seven of 18 rows, the saved report, parameter plot and executed
  Python gave a slope of 1.00. A completed refit gave 1.08. Cancellation,
  supersession, a worker error or a report error kept the accepted fit.
- The reference fit stayed current when only the sample changed. The
  correction followed the sample or retained its fixed revision, as selected.
- A hidden fit reopened without an editor. The graph supplied its report
  and planned a downstream update. Save As survived removal of the source
  file with the editor visible or hidden. A worker could not replace a
  requested revision, selection or role.

#### Implemented boundaries

- A `ToolInput` records the selection, role, binding and revision.
  At registration the Manager compares the data from the tool with the
  selection resolved by the graph. Check the name, data types, chunks,
  coordinates and exact values. Equal values in single and double
  precision gave different derivatives. A fit can also have fixed
  weights or uncertainties supplied without a window.
- A running standalone worker must finish or be cancelled before attachment.
  A Dask task can read a buffer that changes between the run and
  attachment. A standalone calculation captures the input values, including
  weights, and keeps their chunk sizes. This can read the full scan once.
  Input verification can skip the read when two collections use the same
  task in the same Dask graph.
- The graph records the xarray settings of a selection before the first
  calculation. An edit can use other options for its own steps. Restore
  verifies both the selection and its options against the accepted run.
  Extension calls use the same effective options in the worker and in
  the recorded history.
- The editor holds a weak reference to its window node, as ImageTool
  does. Removing the default Manager from a test used to make Fit2D,
  GoldTool and DerivativeTool ask the editor for accepted data. Each
  now opens results through the attached workspace. This removes the
  separate calculation binding and the callbacks for window actions.
  Opening the File menu asks the graph for the reload status once.
- Registration rejects a second owner and rejects a calculation in the
  figure collection before it can change the workspace. Deferred restore
  uses the same checks as opening an editor.
- An edit uses the accepted inputs. Only the graph planner can select newer
  revisions. It checks all prerequisites before starting a worker. An edit
  cannot displace a pending refresh. A checkpoint, filter or window recipe
  cannot replace a tool calculation. Restore uses the same checks for
  conflicting window and calculation records.
- A worker supplies the result and report together. The graph retains all
  arrays from a run with a report or multiple outputs. Replaying one array
  would lose the other results. A reversible installation precedes the
  commit. Public notifications follow it. Incomplete Fit2D rows are lost
  if the application exits during a fit.
- Fit1D and ResolutionTool retain the fitted curve and report without a
  named output. Fit2D binds the export to its recorded input after copying
  or importing a branch. GoldTool records a separate sample binding for
  the correction. Supplied edge positions are checkpoints. They do not
  imply a fit with the current controls.
- DerivativeTool and KspaceTool can replay a recorded preview without
  opening the editor. For an explicit worker run, the Manager can load a
  hidden editor to start the job. It uses the graph's plan for Refresh,
  Auto and Reload, including results several operations downstream.

Removed the separate preview input record, saved editor bindings for native
runs, copied input IDs in fit reports and the Manager's prerequisite search
for these calculations. Standalone tools and callback tools keep their
input interface. A released editor without graph operands imports them on
first use. A released output without a recorded calculation keeps its data
until a successful refresh. Earlier development layouts have no adapter.

#### Copying a calculation after a scan changes

After the first pass at `d5d7e3284`, two more checks failed. The graph
copied a calculation without a Manager and asked the checkpoint reader
for a new revision ID that did not exist in storage. In Fit2D, updating
a derived scan and copying the stale fit could leave the copy without
the input values the fit used. Copying a current fit passed.

1. Test both shared and copied checkpoints. Discard the original branch.
   Read the accepted input, result, second output and displayed view.
   Verify that copying reads no arrays and that closing the last reader
   releases the old input.
2. Keep the storage key with the lazy reader. A new calculation ID alone
   must not change that key. Only an explicit storage remap can change it.
   Hold the copied input even when no window displays it.
3. Reopen a stale Fit2D branch, duplicate it and remove the source.
   Save As, delete the original file and reopen the copy. Check the
   accepted scan and execute the exported Python for the parameter plot.

#### Checks without editors

A temporary test put all eight built-in calculations in one workspace.
It used the bundled CPU model for denoising. Closing the Manager, opening
the file, using Save As and reopening the copy left all eight editors
unloaded. The graph contained 26 entries, 30 revisions, 27 checkpoints,
four reports and ten output views. The test ran on PyQt6 and PySide6.

A separate process restored each graph from its document, checkpoints
and reports using the built wheel. It blocked imports of Qt, pyqtgraph
and `erlab.interactive`. Changing one input invalidated only its own
calculation and views. The update plans identified the prerequisites.
Removing the change made the same revisions current again. Python
generated from the recorded histories reproduced all ten output arrays.
The maximum absolute and relative errors across 108,636 finite values
were zero in each run. Names, dimensions, coordinates, data types and
attributes also matched.

On each binding, the same workspace underwent eight visibility changes
and saves per scan after showing and hiding it once. All 64 saves used
the display table. None opened a fit report, serialized a fit, captured
the graph, checked freshness, updated code approval or requested garbage
collection. The reopened graph and all reports matched.

A separate test requested Save inside a Qt notification for each of the
eight editors. Each copy reopened with the same operand revisions, result
and report as the graph at that notification. During Fit1D and Fit2D
updates, an earlier progress notification still showed the previous
complete fit as stale. Both an immediate snapshot and a normal Save at
that point reopened with that fit. These checks used separate temporary
copies on both bindings.

In the native graph test I changed one of the eight sources at a time
and restored the graph after each change. Both sets of saved data passed
all 256 combinations. The stale calculations and views matched the
changed sources. Reverting all changes restored the original 30 revisions.

I also copied a stale calculation 1,024 times and closed each previous
branch. The graph held six revisions and six checkpoints throughout.
Copying read no arrays. Closing the final branch released both temporary
checkpoints and left no revisions. With both Qt bindings, I duplicated
all eight tools in the Manager, removed the original branches and
reopened the copy after deleting its source file.

#### Scope and validation

At `d759f1730` the implementation added 2,154 source lines net over
`dfc99ba0d`. The graph accounts for 1,115, the Manager for 120, the tool
interface for 310, the editors for 580 and other changes for 29.
Integration code grew despite removal of the extra binding, callbacks
and default Manager lookup. The added code handles pending workers,
rollback, fit reports, array ownership and restore checks. It uses the
existing Manager controller.

The macOS runs used Python 3.14.3 and test data at `5c9d8c643`.
PyQt6 passed 13,579 and skipped 15 in one process.
PySide6 passed 13,577 and skipped 17 in the CI groups.
Both runs accounted for all 13,594 collected tests, including the
211 tests in `test_tool_ownership.py` on each binding.

Early PySide6 runs stalled or crashed. Some traces showed Qt object
cleanup. The exact cause of the crash remains uncertain. The affected
fit tests collect cycles before a refit. The checkpoint tests collect
cycles only if a reference remains. These changes apply only to tests.

A separate run at `d5d7e3284` passed all 13,575 applicable PySide6 tests
in one process. Two tutorial tests and a checkpoint release test each
took over 70 s. A separate check on main, section 64 and this branch
found 812 hidden pyqtgraph menus after opening and removing 29 ImageTools
on PySide6. PyQt6 retained none. The windows were released on both
bindings. This check does not establish the cause of the long run times.

The built wheel passed 294 graph tests with GUI imports blocked. Ruff,
mypy, the CI partition check and the documentation build passed.
The graph, array, live update, extension and persistence probes passed.

#### Workspace and refresh performance

I used Python 3.14.3 and PyQt6 offscreen on the same Mac. A PySide6
test run was active during these measurements. Each of four rounds
started with fresh copies of the same signed workspaces from main
(`39ada7d36`). I rotated the order of the builds and input counts. Each
file contained 64 windows with one, six or 24 inputs per window. Times
are medians from Save until its completion callback. They exclude
drawing and subsequent cleanup. The first save on the PR includes
migration. Each round included a second visibility change before 16
timed repeats.

| Inputs | File size | Main (ms) | Section 64 (ms) | Section 65 (ms) | Section 65 p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.89 MiB | 89.27 | 3.81 | 3.90 | 5.31 |
| 384 | 2.35 MiB | 152.82 | 3.82 | 3.88 | 5.33 |
| 1,536 | 7.60 MiB | 398.78 | 4.55 | 4.50 | 5.95 |

There were 64 repeat saves per cell. The 95th percentile at 1,536 inputs
was 526.53 ms on main and 6.21 ms in section 64. Eight additional changes
at each size produced eight calls to `publish_display`. They made no
freshness checks, graph captures, trust updates or cleanup requests.
Reopening verified visibility, notes, input IDs and code signatures.

| Operation with 1,536 inputs | Main | Section 64 | Section 65 |
| --- | ---: | ---: | ---: |
| Open the original (s) | 9.75 | 10.11 | 10.52 |
| First save (ms) | 397.11 | 77.36 | 81.75 |
| Save a note (ms) | 389.69 | 72.10 | 75.70 |
| Write a new file (s) | 2.70 | 3.17 | 3.14 |
| Reopen the saved file (s) | 11.06 | 11.59 | 11.44 |
| Read and verify a generation (ms) | 4.68 | 529.24 | 540.53 |
| Cleanup and events after a repeat save (ms) | 23.02 | 0.28 | 0.30 |

First saves at 64 and 384 inputs took 31.11 and 36.36 ms in section 65.
Opening, first saves, note edits, full writes and reopening each had four
observations per build. I also measured `8a2c82105` before the reader
change. At 1,536 inputs, repeat saves took 4.16 ms, full writes took
3.34 s and reopening took 11.76 s. Small differences can be run variation.

The separate generation check used 24 reads per build. It checks every
array header. An explicit first cleanup on a separate store also checks
the retained generations. At 1,536 inputs the three builds took 14, 580
and 638 ms respectively. The next two calls took about 14–15 ms.
A visibility save does neither of these checks.

In a longer test I alternated sections 64 and 65 at 1,536 inputs.
Each build saved 128 visibility changes on each of four fresh copies.
Section 65 took 4.16 ms at the median and 5.35 ms at the 95th percentile.
Section 64 took 4.12 and 5.23 ms. After each set of 128 changes, the file
was 10,386 bytes smaller than after the two initial saves. Neither build
showed file growth in this test.

For a separate check I adapted the metadata of a temporary copy of
a workspace from an earlier development build. The original file was
byte identical after the test. The 984.60 MiB copy opened with 12
ImageTools, 327 revisions and 17 unapproved code entries. Two rounds
tested each window twice and then six more times. The first save per
window took 56.53 ms at the median and up to 117.01 ms in this run. The
second took 6.09 ms at the median. For the 144 repeats the median was
3.91 ms and the 95th percentile was 4.86 ms. Section 64 took 4.16 and
5.70 ms respectively. One section 64 repeat took 647 ms. All 72 saves
in a separate trace used the display table. Reopening preserved the
graph, the 12 arrays and the approval state.

Updating a source with three already stale views took 9.56, 9.31 and
9.21 µs at history depths of one, 32 and 512. With 64 stale views at
depth 32 it took 14.71 µs. The section 64 medians were 8.54, 8.58,
8.17 and 13.38 µs. Each median covers 202 updates. The probe failed
if an update read an earlier recipe.

### 66. Graph-owned execution and atomic publication

Review of `68f3a5cea` found that two copies of the same graph could run
different fits. The worker read draft controls. Each completed worker
also published its own prerequisites before the next calculation started.
Cancelling the second worker in one Reload could leave the scan and the
first fit updated, with the other fit and both plots still on old data.

#### Contract

Given the same graph, inputs, environment and command, the scientific
request is independent of the editor. Fit and Apply submit new settings.
Refresh, Auto and Reload use the graph's accepted operations and explicit
pending edits. The editor owns drafts, progress, plot state and the
order of Undo actions. A hidden editor need not exist to run a fit.
An imported checkpoint without sufficient information to repeat a run
keeps its values until the user submits a calculation.

One command includes all its dependencies. For Reload and Replace the
boundary is the group of selected results sharing a calculation. Independent
groups can finish separately. Evaluate each shared input once. Keep new
values, reports, file reads, approvals and bindings private through every
worker pause. Save, export and duplication see the last committed state.
Recheck inputs, file versions, approvals and targets before committing.
Install all views reversibly, publish once and then notify observers.
Discard the pending changes on cancellation, failure or supersession.
Open as New must preserve the original branch.

#### Implementation order

1. **Regressions first.** Reproduce the seven cases below. Use independent
   numerical expectations and execute exported Python. A comparison
   with another view of the same result cannot establish correctness.
2. **Command execution.** Keep one ordered plan, evaluation and set of
   resources across worker pauses. Resume at the next step. Remove
   per-worker publication, prefix replanning and manual continuations
   through Auto. Deliver the outcome to the originating action.
3. **Scientific inputs.** Freeze the operations, named operands, effective
   settings, coverage and expected results at submission. Workers return
   values and reports. The graph supplies the identities and dependencies.
   Keep code approval at the execution boundary. Restore and inspection
   must not execute stored code.
4. **Fit2D and GoldTool first.** Preserve the actual fitted rows, ranges,
   initialization, weighting and parameter constraints. A cursor move or
   a different plot range does not request a different fit. Keep the
   reference fit independent of the sample. Resolve each correction
   target and its revision together, including in standalone exports.
   Prove both workflows without constructing editors and cancel one
   of two workers before migrating the other tools.
5. **Remaining tools.** Cover Fit1D and ResolutionTool without image
   outputs, DenoiseTool, both MeshTool results, DerivativeTool and
   KspaceTool. Keep explicit-run requirements. Share numerical operations
   with standalone tools. Remove native use of callback input transactions
   and editor reconstruction during execution. Keep the released import
   boundary and genuine standalone and extension interfaces.
6. **Layout and storage.** Reuse an immutable operand for an unchanged
   view. Preserve its history, file checks and chunk layout. Handle split
   core dimensions in the public momentum conversion. Avoid loading the
   whole scan when opening or refreshing an angle preview.
7. **Enforcement.** Require each registered calculation to pass graph
   checks without Qt and exercise its real workflow on both Qt bindings.
   Check Undo, rebind, copy, close, Save As, recovery and generated code.
   Compare workspace and graph probes with main and `68f3a5cea`.

#### Regression checks

| Action | Required result |
| --- | --- |
| Double a scan with three fitted rows and change the selected row | Refresh, Auto and Reload give slopes `[2, -2, 2]`. Intentional gaps stay distinct from failed or missing work. |
| Change an unapplied polynomial degree or gold fit region | Restoring the same graph gives the same request and numbers with or without an editor. |
| Pause the second worker of a grouped Reload | Save during the pause sees the old group. Cancel, fail, change inputs or replace the file and check every revision, report and plot. Success publishes the group once. |
| Triple a separate correction target | A followed sample changes the correction once. A fixed sample and the edge fit stay unchanged. Check dataset, standalone file, duplicate, workspace and copied code. |
| Convert a file with split energy or angular chunks | The GUI and executed Python agree. Preserve independent batch chunks. |
| Add KspaceTool windows to a shared scan | No additional physical signal arrays. Count reads, HDF5 objects, retained buffers and peak memory separately. |
| Fail a downstream step after a worker returns | The first manual request reports the error once. Auto records the failure without repeated dialogs. |

Measure display saves with 64, 384 and 1,536 signed inputs. Preserve the
section 60 path without graph capture, signal reads, trust recalculation
or cleanup on eligible saves. Measure full writes, migration, reopening,
live updates, shared inputs and resource release separately.

#### Execution and publication

The graph holds one ordered plan, its inputs and a private set of
revisions until the command finishes. A worker runs the calculation
supplied by the graph. It cannot supply a replacement result when it
reports completion. The graph checks the complete report, installs the
views with rollback and releases the workers before it sends notifications.
A listener can save the workspace from the first notification.

The graph binds the primary scan and the additional operands to the
recorded arguments. The names and order used by the editor can differ.
Fit2D records the fitted rows and their initial parameters. GoldTool
records the reference fit separately from each correction target.
The same calculation can refresh a saved editor that has never opened.

A Refresh or Reload requested during a fit waits for the editor to
release the calculation. The graph then uses the accepted settings and
the current inputs. The Manager posts this work to the event loop so
that cleanup of an earlier fit cannot cancel the update or enable a
second fit. Tests cover a single fit, a repeated fit, a batch of rows
and a gold reference. A grouped Reload also checks that waiting for an
edit on the second fit requires only one file read. When a scan changes
during an update, a new manual Refresh can wait for the obsolete worker.
Cancelling a current update discards the whole group.

For a refit, the graph selects and reads one saved fit report. Approval
and execution use the same bytes, including for a deferred report. The
graph rejects conflicting single fit and row fit reports before it asks
for approval.

Momentum conversion uses the block interpolation from #690. A Dask task
needs the full interpolation axes for both intensity and coordinates.
Joining only these axes preserves the chunks of independent scans.
Allowing Dask to choose all chunks split a batch of two scans into
separate tasks in the regression test.

#### Workspace measurements

I compared main (`1c6baf62e`), section 65 (`68f3a5cea`) and section 66
(`402b80887`) on the same Mac with Python 3.14.3 and PyQt6 offscreen.
Each of four rounds used fresh copies of the same signed files from main.
I varied the order of the builds and sizes. Each file had 64 hidden
ImageTools. Each tool had one, six or 24 inputs with a saved array and
instructions to load it from a file. The extra instructions make these
files larger than the ones in the section 65 comparison.

I measured Save through its completion callback after showing or hiding
one window. Drawing and later cleanup were outside the interval. After
two initial changes, each build saved 16 more changes per file and round.
Each median and 95th percentile covers 64 repeat saves.

| Inputs | File (MiB) | Main (ms) | Section 65 (ms) | Section 66 (ms) | Section 66 p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.07 | 271.45 | 4.08 | 4.00 | 4.66 |
| 384 | 3.84 | 1,097.58 | 3.95 | 3.89 | 4.98 |
| 1,536 | 13.58 | 4,001.64 | 4.12 | 4.08 | 5.18 |

At 1,536 inputs the section 65 p95 was 5.08 ms. Nine additional changes
at each size made nine calls to `publish_display`. They read no signals,
checked no array headers and requested no graph capture, trust update
or cleanup. Reopening checked the saved visibility, note, revision IDs
and signature.

The first save converted the metadata and captured the graph. The
second used the display table and scheduled cleanup. Editing a note
still writes workspace metadata. These medians cover four observations
per build.

| Operation at 1,536 inputs | Main | Section 65 | Section 66 |
| --- | ---: | ---: | ---: |
| Open the original (s) | 7.31 | 5.28 | 5.03 |
| First save (ms) | 3,966 | 256 | 259 |
| Second save (ms) | 3,899 | 9.74 | 9.87 |
| Save a note (ms) | 3,986 | 254 | 273 |
| Write a new file (s) | 6.84 | 3.28 | 3.28 |
| Reopen the saved file (s) | 17.80 | 4.73 | 4.55 |

A separate trace on main explains why the file instructions matter.
One visibility save with 384 inputs built the trust manifest four times
and compiled 1,792 replay graphs. With only the saved arrays it still
built the manifest four times but compiled 256 graphs. In one control
run at 1,536 inputs without file instructions (7.75 MiB), the median
of 16 repeat saves fell to 527 ms on main. Sections 65 and 66 took
3.96 and 3.64 ms. On this file a full write took 2.77 s on main and
2.81 s in section 66.

I also used four temporary copies per build of a 985.69 MiB workspace
with 12 ImageTools and 327 revisions. I adjusted the metadata of the
old development format for this comparison. Main cannot open this format.
On the first change to each window the median was 60.7 ms in section 65
and 62.7 ms in section 66. Across 288 repeat saves per build, the medians
were 7.66 and 8.21 ms. The 95th percentiles were 11.43 and 12.19 ms.
On reopen, the graph, revision IDs and all 12 signals matched. All 17
code entries still required approval.

#### Shared scans

I opened two KspaceTool windows on a file with one 96 × 64 intensity
plane per HDF5 chunk. I replaced the parent with a different file,
refreshed both tools, checked the new values and saved a new workspace.
I repeated this with 8, 64, 256 and 512 planes in three orders.
I reran all 12 cases after the change to chunked storage. These are
the final measurements. Section 66 read two planes to open each editor
and four to refresh both, at every size. The table gives medians for
the 512-plane scan (12 MiB).

| Measurement | Main | Section 65 | Section 66 |
| --- | ---: | ---: | ---: |
| Plane reads to open both tools | 524 | 3,076 | 4 |
| Plane reads to refresh both tools | 2,572 | 1,024 | 4 |
| Refresh both tools (ms) | 1,704 | 972 | 171 |
| Resident NumPy signal buffers after Refresh (MiB) | 48 | 72 | 0 |
| Peak rise in process memory through Save As (MiB) | 83.5 | 158.9 | 10.6 |
| Physical signal arrays in the file | 2 | 3 | 2 |

The buffer count covers the parent, editors and stored graph values.
Process memory also includes plots and temporary arrays. I sampled
resident memory every 5 ms. Section 66 peaks ranged from 5.0 to
106.8 MiB, so the median alone is a poor estimate of peak memory.
After closing the tools and collecting deferred deletions, no tracked
editor, buffer or revision survived on section 66.

The initial parent load and Save As still read 1,024 planes each in
sections 65 and 66, compared with 512 each on main. Replacing the
parent read 2,048 planes on all three builds. Save As took 1.47 s
in section 66, 1.43 s in section 65 and 0.75 s on main.

A separate test counted physical arrays with zero, one and two
KspaceTool windows. The first tool used to add a copy of a chunked
in-memory scan. The writer now shares the variables of the accepted
source when the Dask tasks, layout, coordinates and attributes match.
Two task graphs with the same names do not establish shared values.
For a window saved before it became a graph input, the new checkpoint
can link to its saved variables. The window and checkpoint keep their
own group attributes.

The in-memory scan used one array at all three counts, including after
reopening the parent. The file, replacement and derived cases each
used two at all three counts. The two arrays in those cases already
existed before opening a tool.

#### Update and release checks

I ran the five provenance benchmarks three times on each build.
With 1,000 and 10,000 unrelated entries, Refresh visited five inputs
and ran four calculations in both sections. The medians were 0.50 and
0.49 ms in section 65 and 0.49 and 0.50 ms in section 66. Both builds
captured a 32 GiB logical scan without reading the signal. Main stopped
at the check for an unrelated signal read.

Updating once per pair of live inputs processed 9.84 pairs/s on main,
9.61 in section 65 and 10.16 in section 66. Auto processed 9.67 and
9.72 pairs/s in sections 65 and 66. Across 18 save and reopen cycles
in section 66, the median times were 107 ms for Save, 312 ms for Open
and 11.4 ms for Refresh. All 72 tracked buffers were released. No jobs
remained pending.

#### Follow-up on replay failures

An edit to the last step of an imported calculation reported a reload
failure and suggested reverting later steps. The Manager had already
found the recorded input. Its file split each energy–angle plane across
storage chunks. The saved revision lacked a calculation layout. Denoise
rejected this input before reading the option that had changed.

1. Reproduce the failure with a small split array and a saved history.
   Cover a different failing operation after an edit, a worker error,
   native and imported histories, and successful replay from Python.
2. Keep storage and calculation layouts separate. At each array operation
   that needs complete axes, use its declared core dimensions to join
   only split axes. Keep other dimensions lazy and preserve the input,
   explicit Chunk steps and checkpoint metadata. Do not retry a failed
   operation or combine the entire scan on workspace load.
3. Preserve the failing operation and cause through execution. Show them
   in the visible message. Keep the traceback in Details. Give recovery
   advice only for a recognized condition. Preserve cancellation, missing
   file repair, trust checks and atomic publication.
4. Verify the original workspace on an isolated copy. Check lazy reads,
   values and coordinates, generated Python, both Qt bindings and the
   display save path.

The regression tests reproduced both failures. The same split-axis error
also affected Rotate, Shift, rotational symmetrization, Leading Edge and
curve fitting. Array kernels now use their declared core dimensions.
For xarray-lmfit, the fit dimension applies to the curve and its weights.
Lazy coordinates retain the same chunk boundaries as the result.

A saved-history edit now reports the downstream `isel` error and retains
the original result. Worker and Auto failures identify the calculation
that failed. If a lazy task fails only when installing the result, the
dialog identifies the edit and shows the reason. It does not attribute
the failure to an unverified step.

The Denoise replay test executes copied Python on the same split input.
On a separate recorded scan, both averaging settings gave
identical results to an explicit rechunk of the two image axes. The scan
kept its photon energy coordinates and original chunk layout.

### 67. Execution isolation and atomic publication

Review of `585770155` found three failures. Two concurrent Denoise runs
could change the coordinate alignment of an unrelated calculation.
Opening a reloaded gold edge separately could replace the original fit
in the graph while its editor still displayed the old one. Reload could
also reset a cursor without asking when the source retained its original
coordinates but a resampled result did not.

#### Contract

The graph records the calculation and its settings at submission. A
calculation must not install process-wide xarray options in the Manager.
Keep ordinary numerical work local. Use explicit arguments where possible
and a private interpreter when execution requires global options. Include
imports and deferred computation in the isolation boundary. Keep code
approval tied to the exact work that runs.

Only evaluation can span a worker pause. It owns the proposed revisions,
operands, arrays and reports. Determine the destinations before preparing
any changes to graph entries, readers, dependencies or windows. Derive
the reversible installation and the graph commit from the same results.
Open as New must leave every original result, report and editor intact,
including after Save and reopen. A decision about an incompatible scan
covers only the views reviewed so far.

#### Implementation order

1. **Regressions.** Reproduce the three failures first. Use barriers for
   concurrent execution. Compare coordinates, values and attributes with
   independent expectations. Exercise the actual Reload choices and reopen
   a workspace with a closed reference and a separate correction target.
2. **Publication.** Remove the publication held by a suspended command.
   Share construction of tool results between edits and updates. Bind only
   the final entries, retain their required ancestors, check inputs, files,
   approval and cancellation, install reversibly and commit once. Notify
   observers only after the group is current.
3. **Reload.** Keep an early choice for incompatible inputs. Check new
   results through the end of evaluation, including filtered displays.
   Recheck the plan after dialogs. Cancel discards the group. Opening
   separately creates only the selected new roots and their history.
4. **Execution.** Measure local and isolated calls before choosing the
   boundary. Remove shared option scopes. Reuse the existing interpreter
   and deferred task support for work that needs it. Preserve lazy input
   layouts, cancellation and the protection for native reductions in Qt.
5. **Workflows.** Apply the same rules to initial runs, Refresh, Auto,
   Reload, selections, filters, history edits, fits, stored Python and
   extensions. Check generated Python and deferred results under different
   ambient settings.
6. **Enforcement and performance.** Check both completion orders, errors,
   cancellation, supersession, a second worker and installation failure.
   Save while paused and from the first notification. Compare against
   `585770155` and main. Check large lazy scans, worker startup and reuse,
   memory and section 60 display saves with 64, 384 and 1,536 signed inputs.
   Run the affected workflows on both Qt bindings.

#### Publication after Reload

The graph keeps the evaluation private across worker pauses. A decision
about the original scan covers only the views available at that point.
The graph checks the remaining grids together after the last worker.
It checks the inputs and files again after the user makes a choice.
Only the selected destinations get new bindings. A checkpoint acquires
its readers at commit, so a rejected history edit leaves the saved inputs
and workspace version unchanged.

The same rule covers a window's first history edit. The graph reviews
its checkpoint with the rest of the selection. The Manager marks the
affected windows as modified only after commit. File checks include
recorded inputs read by stored Python and by pasted steps. If a scan
changes during review, the previous code approval remains in effect.

When two windows restore the same revision together, their entries retain
one graph record. Imported copies of a script can refer to different scans.
Each copy gets its own input bindings and shares the saved array. A
metadata edit retains the preceding checkpoint needed for Revert. Using
that checkpoint in a duplicate does not transfer ownership. The workspace
can discard it once no history or active reader needs it.

The regression tests reproduced all three failures on `585770155`.
They now check both completion orders for concurrent calculations and
exercise Reload with two workers, cancellation and a file change during
review. The GoldTool test closes the reference window and keeps a
different scan as the correction target. It opens the new edge separately
and checks the original fit, report and editor before and after reopening
the workspace. The Denoise test checks the resampled grid even when the
input coordinates still match.

#### Calculation settings

Native calls use explicit arguments where possible. A native call that
depends on xarray options runs locally when the submitted settings match.
When they differ, the existing private interpreter builds the result.
Native Dask arrays keep their task keys so two branches can share a read.
Fit2D uses the submitted settings for every row. GoldTool tracks the
progress of its own fit.

The Manager checks the approved extension source before dispatch.
The private interpreter runs stored Python, imports each registered script
for the call and runs its deferred Python with the same settings. Changing
the import context or calculation settings starts a new interpreter.
Ruff rejects calls to `xarray.set_options` in the application outside
the private interpreter. Copied Python still records the required options.

I ran the bundled CPU denoiser concurrently with eight-direction averaging
on and off. Each job used a different coordinate alignment option on two
synthetic spectra with chunks along both energy and angle. Both results
matched separate calculations on the unchunked data. The maximum absolute
error and the maximum relative error at nonzero values were zero. The
coordinates and attributes matched. All 336 checks of unrelated arithmetic
during these jobs kept the caller's alignment and attributes.

#### Section 67 workspace measurements

I compared main (`1c6baf62e`), the previous revision (`585770155`) and
section 67 (`ba7586c76`) on an Apple M1 Pro with Python 3.14.3 and
PyQt6 offscreen. Each of four rounds used fresh copies of three signed
files saved by main. Each file held 64 hidden ImageTools. Each tool
averaged one, six or 24 inputs with saved arrays and file instructions.
I varied the order of the builds and file sizes.

After two initial saves, I timed 16 changes to one window's visibility
per copy. Each column gives the median or 95th percentile of 64 saves
through the completion callback. Drawing and later cleanup took place
outside the timer.

| Inputs | MiB | Main (ms) | Before (ms) | Section 67 (ms) | Section 67 p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.96 | 217.72 | 2.70 | 2.76 | 3.11 |
| 384 | 3.58 | 813.29 | 2.75 | 2.79 | 3.82 |
| 1,536 | 12.60 | 2,916.65 | 2.76 | 2.88 | 3.75 |

I repeated the largest case with 128 saves on each of four more copies
per PR revision, alternating the order. The median was 2.73 ms previously
and 2.67 ms in section 67. The 95th percentiles were 3.41 and 3.03 ms.

At each size eight extra saves made eight calls to `publish_display`.
They read no signals, captured no graph, rebuilt no trust manifest and
scheduled no cleanup. Reopening checked the visibility, note, revision
and signature. The first save of a file from main and changes to a note
still write workspace metadata. These medians cover four copies per build.

| Operation at 1,536 inputs | Main | Before | Section 67 |
| --- | ---: | ---: | ---: |
| Open the original (s) | 5.82 | 4.57 | 4.64 |
| First save (ms) | 2,974 | 279 | 264 |
| Second save (ms) | 2,881 | 7.98 | 8.23 |
| Save a note (ms) | 2,906 | 255 | 232 |
| Write a new file (s) | 5.00 | 2.81 | 2.84 |
| Reopen the new file (s) | 6.00 | 4.70 | 4.70 |

#### Isolation costs

I ran the [provenance probes](../../scripts/benchmarks/provenance/README.md)
in three orders with xarray 2026.7.0 and Dask 2026.8.0. A Refresh with
1,000 or 10,000 entries visited five inputs and ran four calculations.
It took 0.48 ms at both sizes on both PR revisions.

Adding one to a 2,048 × 2,048 float32 array took 0.59 ms on both PR
revisions when the recorded options matched. With `keep_attrs=True`
recorded and `False` in the caller, the previous revision changed the
caller's options during the calculation. Section 67 runs this call in
a private interpreter.
Starting the interpreter with a small array took 714 ms (707–831 ms).
The 16 MiB array took 6.80 ms (6.59–8.19 ms) per call with the interpreter
running. Each warm measurement used the median of 25 calls.

With conflicting options on a 32 GiB chunked HDF5 scan, building the
lazy calculation took 2.57 ms with a warm interpreter. The previous revision
took 0.45 ms. Capture and coordinate access read no signal chunks.
Computing one plane read four chunks and took 11.77 ms, compared with
11.87 ms previously. On main the read guard stopped capture at the
first request for an unrelated plane.

For a registered mean over a 256 × 256 array, validation now includes
interpreter startup. I measured validation and the first call together
in each run. The active interpreter added about 153 MiB over the idle
footprint. It exited after 5.32 s of inactivity or 0.26 s after closing
the controller.

| Median time (ms) | Main | Before | Section 67 |
| --- | ---: | ---: | ---: |
| Validate the script | 4.96 | 5.15 | 393 |
| Validate and run once | 12.43 | 932 | 878 |
| Run again | 2.10 | 2.90 | 3.15 |

#### Live updates and recovery

I repeated the live grid comparison four more times in alternating
order after one cursor delay of 249 ms with Auto. The longest delay
in those four runs with Auto was 114 ms. The cause of the original
delay is unknown. The table gives medians across seven runs per PR
revision. Each run updated 24 pairs of inputs. The last column gives
the worst cursor delay across all seven runs.

| Updates | Previous pairs/s | Section 67 pairs/s | Cursor median (ms) | Cursor p95 (ms) | Maximum (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Refresh at the end | 17.18 | 17.25 | 54.6 | 76.1 | 83.1 |
| Refresh each pair | 11.67 | 11.59 | 76.4 | 116.3 | 129.9 |
| Auto | 11.10 | 11.26 | 15.2 | 104.3 | 249.1 |
| Auto with a filter | 10.69 | 10.94 | 15.1 | 104.8 | 114.8 |

Main processed 17.42 pairs/s with a single Refresh and 11.56 pairs/s
with a Refresh for each pair in the original three runs. On both PR
revisions a burst of three input pairs queued one result and published
only the last pair.

I also ran three processes per build with 18 cycles of saving a nested
aggregate, reopening, refreshing, cancelling a save and retrying a failed
write. Every section 67 cycle released the tracked buffers, jobs and
revisions after close. Each process ended with 37 open file descriptors.
One full save took 324 ms in the first run. The next slowest took 128 ms.
The 95th percentile was 108 ms over 54 saves.

| Median | Main | Before | Section 67 |
| --- | ---: | ---: | ---: |
| Save (ms) | 96.58 | 96.48 | 97.16 |
| Reopen (ms) | 284.99 | 284.70 | 283.60 |
| Refresh (ms) | 14.90 | 9.84 | 10.00 |
| Retry (ms) | 28.02 | 26.07 | 27.15 |
| Peak resident memory (MiB) | 521 | 536 | 537 |
| Final footprint after close (MiB) | 387 | 402 | 403 |

#### Verification

The four affected test groups passed 5,714 tests on each of PyQt6
and PySide6. All 317 graph tests passed against the wheel with Qt,
pyqtgraph and `erlab.interactive` imports blocked. The analysis tests,
Ruff, mypy, test partition check and HTML build passed. All 30 GitHub
checks passed on `ba7586c76`.

### 68. Enforced publication and execution boundaries

Review of `f0ade7e4f` found seven failures. Saving from an ImageTool
notification could mix two generations. Rollback lost Undo and Redo.
Open as New could omit a selected window or leave a new result unable to
read its file again. A custom fit could change another calculation's
alignment. Registered loaders lost their settings and combined lazy
results could start a new interpreter for every few tasks.

The native graph owns the submitted work, the destinations and the
commit. The Manager supplies user choices, scheduling and reversible
window changes. Store each scientific decision once. Keep the work
proportional to the inputs and windows used by the command.

#### Implementation order

1. **Regressions.** Reproduce each failure on the reviewed revision.
   Use real signals, controlled worker pauses, independent numerical
   expectations, executed notebook code and reopened workspaces.
2. **Publication.** Keep installation private through the last validation.
   Retain history for touched windows and discard pending notifications on
   rollback. Complete graph bindings and dirty state before observers run.
   Defer reentrant saves during installation. A save during evaluation
   still sees the last accepted state. Exercise filters, edits and batches.
3. **Reload.** Keep the selected roots separate from the grids that need
   review. Keep executable ancestry, settings, output selections and
   explicit pins when branching. Test both selection orders and a second
   Reload after closing the original editor and reopening. Check Denoise,
   GoldTool and Fit2D as well as the graph without Qt.
4. **Interpreter reuse.** Reuse a bounded number of private interpreters
   keyed by execution and import context. Keep cancellation, expiry,
   cleanup and lazy chunk selection. Count starts with interleaved tasks,
   including more contexts than available interpreters.
5. **Execution.** Keep known native work local when its settings permit.
   Execute custom model code and recorded Python in the private process.
   Capture loader options before queueing and carry them through validation,
   history, Reload and Copy Full Code. Check approval against the work run.
6. **Enforcement and performance.** Exercise initial runs, Refresh, Auto,
   Reload, editing, independent results and recovery on both Qt bindings.
   Compare with `f0ade7e4f` and main. Recheck signed display saves with 64,
   384 and 1,536 inputs, lazy reads, warm and cold workers and live updates.
   A visibility change must not visit the graph or rebuild the trust manifest.

#### CI duration

Use observed job and step durations to divide the slow test groups. Include
checkout, dependency installation, collection, reporting and cleanup in
the five-minute job target. Keep the platform and binding coverage and
verify that the groups partition the tests. Measure the new jobs on the PR.

A local worker held 532 Manager log files open. Each test Manager
added a file handler to the root logger. In a separate run, opening and
closing 32 Managers left 32 handlers. The Manager fixture now leaves
process logging to pytest. The same run held 14 file descriptors
throughout and added no handlers. The warning test checks both the
alerts and the handlers left after close.

#### Publication and execution

The regression tests reproduced the seven failures on `f0ade7e4f`.
The [graph](../../src/erlab/_provenance/_graph.py) checks the dependencies
of every selected result before it asks the user about an incompatible
scan. If every result needs a worker, the user can open the scan before a
long refit. If the selection also contains a direct result, the graph
waits for all results before asking. Selection order has no effect.

An independent result keeps the operations and file inputs that produced
it. The graph retains explicit pins and other live sources. A later Reload
can repeat an expensive step on a worker after the original editor closes.
The tests close the source, reopen the workspace, change the file again
and compare the result with the public calculation.

The [Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
keeps new windows hidden until commit. For existing windows it retains the
previous data, filter and history until the last check succeeds. On
failure it restores the views and discards their notifications. The graph
commits the results together. The Manager then marks the windows
as modified and publishes the rows and signals. Save waits for an active
installation to commit or roll back. Requesting Save from the first row
insertion records the final visibility of every result. Saving while a
worker is still calculating records the previously accepted data.

Tree and cursor observers also need this boundary. During installation
the viewer keeps the old plot slices until it can publish the new ones.
Rollback retains the source in its original dimension order and reuses
the accepted filter result. Tests reject each of three replacements and
check the displayed pixels, a transposed view, multiple cursors and both
history directions. They also read the graph and windows from the first
row and view notifications.

Replacing data preserves the slicer and reconnects only the plots. A
source update also draws its filter. Before this change, five successive
filtered Reloads on a small scan triggered 3, 4, 5, 6 and 7 refreshes.
Both Qt bindings now refresh once per Reload. The regression test counts
image reads and checks the filtered values and the dependent result.

Custom fit calculations run in a private interpreter even when the caller
has the same xarray options. Section 72 clarifies how the GUI can use an
approved model or result.
Registered loaders retain the options from submission through history,
Reload and Copy Full Code. A private interpreter can serve another
request with the same options, working directory and import path.
Two contexts can stay warm. A third can evict the least recently used
idle interpreter. An active calculation keeps its interpreter.

A full PySide6 run also exposed an operating system limit in the
cancellation check. On macOS, `select()` rejected a worker socket with a
descriptor above 1,023. The worker now uses the platform's default
selector. The regression test opens a socket with a high descriptor
number and checks that the next calculation reuses the interpreter.

On PySide6, the alignment actions kept closed plots and their signal
arrays alive. I reproduced this on main, in section 67 and after the
publication changes. Assigning an action to a group left its lifetime
independent of the plot. The existing group now owns the actions. The
Manager test checks that Qt releases a rendered image when it destroys
a hidden window.

Over 18 save, reopen, refresh and close cycles, the PySide6 process
grew from 514 to 715 MiB before the fix. It grew from 506 to 516 MiB
after the fix. Neither Qt binding held any of the four tracked arrays,
background jobs or cached revisions after each close. Both processes
used 37 file descriptors.

#### Signed workspace saves

I compared main (`1c6baf62e`), section 67 (`f0ade7e4f`) and section 68
(`9a115ad1c`) on macOS with Python 3.14.3, PyQt6 offscreen, xarray
2026.7.0 and Dask 2026.8.0. Main wrote and signed 64 windows. Each
averaged 1, 6 or 24 distinct file inputs. I alternated the builds and
the file sizes. After two warm-ups per copy I changed the visibility
of one window and timed Save through its completion callback. The table
gives medians over 16 saves on each of four copies per build. The last
column gives the 95th percentile.

| Inputs | MiB | Main (ms) | Section 67 (ms) | Section 68 (ms) | Section 68 p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.99 | 263.17 | 3.34 | 3.31 | 4.13 |
| 384 | 3.83 | 1,031.20 | 3.48 | 3.49 | 4.23 |
| 1,536 | 13.58 | 3,805.59 | 3.50 | 3.47 | 4.54 |

Eight additional saves per copy called `publish_display` eight times.
They captured no graph, read no signal arrays, rebuilt no trust manifest
and scheduled no cleanup. Reopening checked the visibility, note,
current revision and signature.

The first save converted the document from main. At 1,536 inputs this
took 277 ms in section 68. Editing a note also wrote metadata and took
273 ms. Opening the original took 4.74 s and reopening took 4.55 s.

I repeated the largest case on `8649dc403` with four more copies per
PR revision and 128 saves per copy. The median was 3.16 ms in section 68
and 3.23 ms in section 67. The 95th percentiles were 3.97 and 6.95 ms.
The first two visibility saves after reopening the converted file used
the display path on every copy. They took 12.48 and 3.79 ms in section 68.

#### Execution and recovery

I ran the [provenance probes](../../scripts/benchmarks/provenance/README.md)
in three orders against the same builds, using `8649dc403` for section 68.
At both 1,000 and 10,000 entries a Refresh visited five inputs and ran
four calculations. The median times were 0.49 and 0.48 ms in section 68,
and 0.48 ms at both sizes in section 67.

With the 32 GiB chunked scan, capture read no signal data. Computing one
plane read four chunks and took 8.96 ms in section 68 and 9.19 ms in
section 67. On main the read guard stopped capture at the first request
for an unrelated plane.

The nested aggregate test ran 54 save and reopen cycles on each build.
Each cycle refreshed the result, cancelled a save and retried an injected
write failure. After close, each section 68 process held 37 open file
descriptors and no tracked buffers, workers or revisions. The table shows
the median time across all cycles.

| Action | Main (ms) | Section 67 (ms) | Section 68 (ms) |
| --- | ---: | ---: | ---: |
| Save | 102.0 | 101.9 | 103.1 |
| Reopen | 297.6 | 300.0 | 297.6 |
| Refresh | 15.5 | 10.7 | 10.2 |
| Retry | 29.6 | 28.5 | 28.4 |

After a cursor delay of more than 250 ms on each PR revision, I repeated
the 24-pair live update test four more times per revision in both orders.
The table gives median throughput across all seven runs. For section 68,
it also gives the median of the per-run 95th percentiles and the longest
gap between cursor updates. In the original three runs, main processed
16.49 pairs/s with one Refresh and 10.65 pairs/s with Refresh on each pair.

| Action | Section 67 pairs/s | Section 68 pairs/s | Cursor p95 (ms) | Maximum (ms) |
| --- | ---: | ---: | ---: | ---: |
| Refresh at the end | 16.37 | 16.47 | 81 | 101 |
| Refresh each pair | 10.86 | 11.16 | 118 | 258 |
| Auto | 10.61 | 10.70 | 108 | 129 |
| Auto with a filter | 10.34 | 10.24 | 113 | 163 |

The longest gap during Refresh on each pair was 298 ms in section 67.
The cause of these occasional delays is unknown. Both revisions published
only the last pair after a burst of three updates with Auto.

For the lazy test, I combined two registered routines that read different
values of `keep_attrs` inside each Dask block. Two threads computed the sum
and I checked every element. Each run used four chunks per input, then
16 chunks per input. The table lists the number of interpreter starts
during computation and the median time over three runs.

| Chunks per input | Section 67 starts | Section 68 starts | Section 67 (s) | Section 68 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 17–18 | 0 | 9.18 | 0.086 |
| 16 | 62–63 | 0 | 33.29 | 0.015 |

Preparing the first pair of results started two interpreters in section 68
and took 1.35 s. The second pair reused both and took 4 ms to prepare.
In a separate test I alternated two contexts four times on a 256 × 256
array. The physical footprint rose by 155 MiB with one interpreter and
307 MiB with two. Both exited after the last owner closed. The parent
remained 3.5 MiB above the initial measurement. Workloads that alternate
between more than two contexts can still pay for restarts.

For a single registered mean over 256 × 256 values, validation took
406 ms and the first call took 500 ms in section 68. Seven runs of
25 warm calls gave medians of 3.28 ms in section 68 and 3.07 ms in
section 67. I repeated the comparison with 240 calls per process
and three processes per build. The medians were 3.01 and 2.96 ms.
Alternating request serializers in the same interpreter added about
0.003 ms to serialization. The differences in the shorter runs do
not establish a sustained slowdown. Main ran the extension in the
caller and took 2.09 ms per warm call.

#### Verification

The longest job on the [reviewed revision](https://github.com/kmnhan/erlabpy/actions/runs/51369151577)
took 11 min 50 s. All 64 jobs passed twice with the new partitions.
The longest job took [4 min 23 s](https://github.com/kmnhan/erlabpy/actions/runs/51500592699)
on `8649dc403` and [4 min 16 s](https://github.com/kmnhan/erlabpy/actions/runs/51503411527)
on `107b2f1cf`, including setup, reporting and cleanup. The two workflows
took 8 min 42 s and 8 min 26 s from creation to completion. At most 39
jobs ran concurrently. Splitting the groups repeated setup. Total runner
time rose from 112 to 184 minutes on the latter run.

The coverage reports contained 14,304 distinct cases across 52 groups.
I compared them with all 14,276 cases from the reviewed revision,
accounting for one renamed test and one parameterized test. No cases
were missing, duplicated or newly skipped. The second run moved the
longest group to the start of the matrix. Both runs covered the same cases.

All 321 graph tests passed against the built wheel with Qt, pyqtgraph
and `erlab.interactive` imports blocked. The focused window tests passed
under both PyQt6 and PySide6. They request Save from the first insertion
of a root or child and check every result after reopening.

### 69. Stable calculations and linked commands

A separate experiment on `fa9717a4a` reproduced three failures in the
Manager. A concurrent change of xarray options changed the coordinates of
a sum. A deferred Python routine gave different values for the same
revision after worker eviction. Saving from the first linked Transpose
notification wrote only part of the command. Removing older publishers
alone reproduced all three failures.

Keep the existing graph, batch submission, worker pool and workspace
format. Make the following changes in place.

1. Reproduce each failure with real operations. Check the graph, the first
   notification, the displayed result and the saved document. Include a
   failed last block and a rejected last window.
2. Use the recorded options throughout native alignment. A temporary
   change by another thread can escape entry and exit checks. Verify
   the coordinates against replay, including a lazy input.
3. Complete arbitrary Python work that supplies a managed result before
   accepting it. Keep the chunk layout, fail before publication and leave
   ordinary lazy array operations and public lazy calls alone. Check reads
   after the original interpreter exits and reuse warm workers. Let an
   independent command use the second interpreter while a fit with the same
   options runs. Keep deferred blocks of a public routine together.
4. Submit the whole linked action, including Undo and Redo. Finish history
   and restore link synchronization before the next request starts.
   Preserve cursor positions, bin widths, filters and live input bindings.
   Keep standalone ImageTool behavior and loading released workspaces.
5. Exercise Save, reopen, nested commands and failure on both Qt bindings.
   Verify partial native reads, warm calls and signed display saves.
   Record concrete limitations below.

#### Linked windows

Transpose, Undo and Redo use one graph submission. The graph applies the
operation to each accepted source. The Manager stages the views, including
their history and annotations, before it releases the first notification.
A linked window that is still on disk joins the command without being shown.
A single untracked scan can change its view without first reading a complete
acquisition. Rename of a recorded scan changes its graph revision even if
the window is hidden.

On macOS, all 434 selected cases passed on each Qt binding. An independent
probe also passed 22 observer scenarios on PyQt6. These included a request
from the first signal, three linked windows, a rejected peer and Save
followed by reopen. The checks apply to these commands.

#### Extension results

Large worker requests intermittently failed on macOS with `ENOBUFS`.
Limit the size of a single socket write in each direction. Keep the
pickle stream intact. Do not retry an operation after a partial transfer.
The direct and queued paths both preserved all 33,554,432 values of a
256 MiB array after worker eviction, Save and reopen on each Qt binding.

The same probe found that a queued job still wrote a separate history
description. Check the graph revision at first publication and after reopen.
Capture the exact input when queuing. Use the existing graph transaction
for a completed calculation. Recheck the input and the approved script
after window construction and before commit. Keep the queue, including
cancellation, and verify that publication does not run the script twice.

### 70. Execution and publication contracts

A command that accepts a description and an independent result can record
values that the description never produced. The extension queue used a
second history writer. The console evaluated operations outside the graph
and supplied the description and values separately. The editor interface
also accepts arrays on completion. Fix the interfaces that make these
states possible. Keep one graph in the application.

1. Write negative tests at each boundary. Try to supply different values
   for the same request, change a captured input, revoke permission during
   installation, and read or save from the first notification. Check the
   input revisions, the next Refresh and recovery in a fresh graph.
2. Let the graph capture a revision and its value together. Evaluate each
   expression once from those operands and the recorded settings. Retain
   the expression and its final value together. Publication accepts only
   that result. Do not retain every intermediate array. Keep console
   expressions usable after a source changes or closes.
3. Run queued routines against the captured operand and the approved
   bytes. Reuse the same publication method. Reject stale jobs, also after
   window construction. Make recovery bytes available to the first observer.
   Remove the separate script history and window insertion code.
4. Audit live editor calculations, filters, tool outputs and group commands.
   Separate admission of external data and restore from computed results.
   Close places where a caller can change the operation, values or report
   independently. Use the existing execution and commit paths. Preserve
   stale edit inputs, background cancellation, reusable fits and partial reads.
5. Test the contracts across the affected workflows. Check code export,
   Save and reopen, failures, reentrant commands and both Qt bindings.
   Compare display saves and the cost of execution with the branch before
   these changes. Record the remaining boundaries explicitly.

#### Evaluated expressions and registered routines

An expression now evaluates its operands when the step runs. The host
can read a protected copy, publish the expression or use it again. It
cannot supply replacement values for publication. The dimension dialog
validates the reduced array from that same calculation.

The extension queue captures the graph input at submission. The native
application uses the approved bytes. For synchronous execution the graph
uses the Manager's catalog. Both routes validate new routine steps after
constructing the windows. This includes steps without a window. The first
row notification can read the revision and the verified source. A closing
document can still discard a hidden window. Failure to install one result
does not block the next job.

On macOS, 419 graph and extension tests passed. The console, clipboard and
dimension selection checks passed 248 cases per Qt binding. The extension
and replay checks passed 246 cases per binding. A 256 MiB result retained
all values and its native operation after worker exit and reopen on both
routes and both bindings. A separate small array check verifies the exact
revision ID and counts one invocation across publication and reopen.

#### Editor execution and result views

Use the existing graph plan for Apply, Refresh, Auto and the first editor
calculation. An edit pins the accepted input revisions. Refresh follows the
bindings. The editor supplies operations and can schedule a callback. The
graph owns its completion, checks permissions and publishes the values,
fit report and secondary outputs together. Reuse numerical fit results
only when the input revisions and relevant settings match.

Treat completed work from outside the graph as an import. Check the input
values before binding an existing result. Do not infer an operation from
a fit report or attach unrelated values to a new operation. Keep supported
standalone fits, supplied edge positions and declared third-party results.

Prepare the view before commit. Update widgets only after the document and
the workspace state agree. A nested edit waits for the current notifications.
Test a Save from the first signal and a failed or superseded calculation.
Apply the same ownership check to single and batch display filters.

The eight built-in editors now submit typed operations. A managed
calculation uses the same evaluator for an edit, an update and a refresh
with its editor closed. An edit reads the last accepted revisions. It
cannot silently switch to a newer scan. Clearing a result cancels the
pending run and leaves existing views on the last accepted values.

Fit2D records each fitted row and its starting values, including a
dependency on a preceding row when the fit uses Previous or Extrapolate.
A refresh recalculates those starting values from the new scan. A change
to the plot range selects from the accepted table. GoldTool reuses the
measured edge positions and uncertainties for a model change. MeshTool
gets both outputs from one run.

A standalone run can supply its private result when the operation,
settings and input arrays match. A tool cannot supply a recipe for an
external array. Binding the inputs of a new editor can reject admission.
The Manager registers all accepted windows before sending result signals.
A drawing failure leaves the accepted calculation intact and disables
the affected display until it can redraw the current revision.

The regression cases include a failed initial binding and a retry, a
Save from a result listener, a child control that starts another edit,
a stale scan, nonconvergence, cancellation and a failed group update.
They also check a graph without the original Qt windows. A released
checkpoint without a calculation layout now supplies in-memory values
when read for calculation. Its storage chunks do not define the input
layout.

Include each type in the operation catalog tests. Check the stored form
and execute the Python for an accepted curve and an energy resolution
fit. The calculation and the Python must select the same input range and
use the same fit parameters.

#### Display filters and automatic chunks

The graph must calculate a display from its accepted source. Submit the
filter, dimension order and execution settings for each selected window.
The view can show a preview. Its pixels cannot become an accepted result.
Use the same command for one window and a selection. Stage the views and
their undo entries before commit. On failure, restore the old views and
discard the staged revisions. Notify the selection together. Test an
altered preview, a failure in a later window, a nested edit and a Save
during notification. Keep lazy arrays lazy and bound the working memory
of large selections.

The same rule applies to a prefiltered window, a history edit and Undo.
Capture the original source once. A file view can specify its name and
axis order. Reconstruct these reversible changes in the graph. A host
cannot attach a second array to the filter or supply arbitrary operations
for a file view. Preserve an open preview when binding the accepted view.

Chunk selection is also part of replay. Resolve automatic chunks without
changing Dask settings in the calling process. Check simultaneous jobs
with different recorded settings and verify that a lazy source is not
read to determine its chunk sizes.

A staged result now reserves its cleanup before the first write. An
error after the second window has installed its data must leave no
unclaimed checkpoint or undo entry. A failed Redo keeps the entry for
another attempt. Rechunking uses the previous block sizes and the
recorded tolerance in a private worker. The worker receives geometry
and dtypes for the array and auxiliary coordinates. It never needs the
detector values.

#### Isolation of reused numerical work

A subsequent edit can use accepted fit results. Check that a view of
one result cannot alter the next calculation. Change a fitted parameter
and a previous value from the installation callback, then fit another
row. Check the report and the parameter table. Repeat after rejecting
the view. Keep the private fit objects in the graph and pass the editor
only the detached values it needs. Verify that rows still fit once.

Keep a filter preview private to the graph while the window shows it.
Use that value once if the source revision, arguments, axis order and
execution settings still match. Test that changing the plot pixels
cannot change a result and changing the source or settings invalidates
it. Canceling a preview must release its data without publishing a step.

#### Editor changes that clear a result

Check actions that change the editor and discard a result together. A
Save from the first notification must reopen with the new axis order
and no current fit. A rejected reset must preserve the previous fit
and its parameters. Submit these actions in the same order as other
graph edits. Keep widget state in the view. Install it only for the
accepted change and before the first notification. Include nested edits
and verify that a failed redraw cannot apply a transpose twice.

Check the same boundary when Undo clears the result of a worker. If
installation fails, the controls, displayed result and Undo and Redo
positions must still agree. A retry must clear exactly the intended
result. Keep this command independent of the editor and its widgets.

The graph has distinct commands for applying an operation and clearing
a result. A clear can restore the refit setting with the same edit. The
editor prepares its controls for the normal draw phase. The graph holds
no widget or view callback. A retry checks the window token because two
layout changes can keep the same data revision. Reset All can discard
a pending, unapproved fit without running its model.

#### One dispatch policy for array calculations

The same sum had two coordinates as a derived result and four through
an editor or stored replay when xarray options changed during alignment.
Test an operator and a NumPy function through all three routes. Keep
the recorded inputs lazy for graph operations. Check the values on the
first evaluation and on replay. Centralize the dispatch decision for
each operation, including any additional operands. Keep authorization
and the schema v2 parent argument at the existing boundaries. Do not
serialize an entire scan to handle an ordinary unary calculation.

A temporary change to the attribute option can remove the units of a
signal or a coordinate. Check the same case for a scalar operator, a
NumPy function, clipping, averaging and coarsening. Compare the array
with the direct call under the recorded settings. Respect an explicit
argument to the call. Check that the source retains its units and that
a lazy calculation does not read its inputs. Measure the cost on a
16 MiB scan before choosing which calls require a worker.

The first comparison passed the effective attribute option to xarray
for clipping, reduction and coarsening. Only clipping still uses this
shortcut. The numerical backend checks below explain why. For an
elementwise operation that preserves attributes, keep
the signal and coordinate attributes on the result. Let a worker
resolve ambiguous defaults or coordinate handling when attributes
can be dropped. Binary array operators still require isolated alignment.

I compared 180 operations with direct calls, using eager and lazy
arrays, three attribute settings and xarray 2024.10, 2025.11, 2026.7
and 2026.12. All 4,320 results matched, including coordinate attributes.
For 16 MiB of float64 values with a signal unit and the default settings
in xarray 2026.7, the median time for scalar addition was 0.59 ms,
compared with 0.58 ms for a direct call and 8.36 ms in a warm worker.
Clipping took 0.98 ms. The local mean took 3.72 ms before the change
to isolate averaging. Each median used nine calls after two warmups.

#### Editor registration

Check a failure after reserving the child in the Manager and a failure
while attaching its window. An unsuccessful attachment must leave the
editor standalone. It must have no graph entry, row, shortcut, signal
connection or access to the workspace's approval decisions. Attach the
same instance again and check the first notification and Save. Keep
fallible registration work inside the reversible installation. Once
the graph commits, a fault in a view must not skip dirty tracking or
delivery to the other views.

The first failing probes left a child ID after rollback or reported
success without a connected window. A Reload action then exposed an
accepted revision before its approval policy and dirty state. The first
approval callback still read the standalone policy. Exercise those
observers directly. Reserve cleanup before registration and share the
signal list with teardown. After graph acceptance, set the input owner
before checking the workspace manifest. Record dirty state for the
whole selection before drawing. Deliver the first approval through the
new host before exposing the controls.

#### Workspace approval during publication

An approval callback for a change to an existing editor still saw the
previous graph revision. Use one installation contract for native results
and history peers. Review the proposed entries together while the host can
still roll back. Verify the source files again after review. Install the
resulting approval decision and notify views only after graph acceptance.
Test the revision visible during review and during delivery, rejection
by a reviewer, a source changing during review and an observer failure.
Skip review work for commands that have no reviewer.

#### Operation test groups

The editor checks increased the work in the Manager operation groups.
Two jobs took 5 min 6 s and 4 min 57 s. Their test steps took 265 s
and 262 s. Keep the same test selection and distribute it over 14 jobs.
Project the load from the durations of both test modules, then check
the collected cases and the time in CI. Keep Qt tests from each module
on the same worker within a job. Collecting each group separately
found all 714 cases exactly once. The other groups are unchanged.

#### Execution of native calls

A thread can change the xarray options and restore them before a native
function returns. A wider check reproduced lost units in normalization
and leading edge extraction. It also made division by a coordinate and
symmetrization fail when they needed broadcasting.

Test the default for a new operation, then use one call site for graph
evaluation, live selection and replay, including a released parent
argument. Run calculations that can depend on ambient options in a
worker with the recorded settings. Keep structural operations and
operations that take their options explicitly local. Verify attributes,
coordinates, values, partial reads and the cost of an active filter.

Include multi-output calculations and NumPy scalar operands. Check both
outputs of MeshTool and the fitted Fermi edge. Keep fit progress and
cancellation working. Measure the cold call as well as repeated calls.

The graph, live selection and replay now call `apply_operation`. A new
operation uses the worker by default. A local operation must bind the
settings it needs or be independent of them. Resolve an old operation's
arguments before dispatch. A live selection of a coordinate must not
transfer an unrelated signal or its open resources to a worker.

A thread that changed and restored the options during a call no longer
affected any of the four cases above. Across four xarray versions,
4,320 operator comparisons covered eager and lazy inputs. Another
1,728 comparisons checked normalization against the earlier implementation,
including nonadjacent axes, extreme counts and missing values. All matched
in values, names, coordinates, attributes and chunks. The 48 comparisons
of Fermi edge positions and uncertainties also matched. The maximum
absolute and relative errors were both zero. Read the sample temperature
before binning, so discarding metadata cannot erase a fit input.

#### Numerical backends

A second overlap check changed the optional averaging backend during a
call. For a float32 row with large terms of opposite signs, the mean
changed from 0.753846 to 0.969231. The memory layout stayed the same.
Passing the attribute policy to a reduction does not bind its numerical
backend.

Check averaging, binning, coordinate selection, normalization and the
averages used in fits. Run backend-dependent operations with the recorded
settings. Keep selection and display updates cheap. Compare the cold and
warm cost before selecting the local calculations. Verify that the
Manager checks permission before dispatch and that a permitted fit
returns the constrained coefficient in a real worker.

Recorded reductions now use the private interpreter. This includes
binned selections, normalization by area, mean offsets for shifts and
the averages for GoldTool and ResolutionTool. Keep the fitting loop in
the host for progress and cancellation. A half pixel offset test checks
the selected shift, in addition to the numerical comparisons above.
Point selections stay local when unrelated settings change. Only the
selected data reach the next calculation.

A new operation must declare its own local policy, even if its base
class can run locally. Live operations and replay dispatch registered
routines in the same function. A filter edit requires its original
display. Closing the window cannot switch the edit to a direct call in
the Manager.

#### Choosing a tool output

A direct graph test requested the mesh as a result. The tool calculation
returned the corrected scan and recorded a mesh selection. Replay then
returned the mesh. The MeshTool window normally requests the corrected
scan and a second output, so testing the window alone missed this error.

Compare each requested output with a direct call and replay. Verify
both initial registration and a change to the selection. Use the
specialized calculation only for the concrete operation and output
that it implements. Use the ordinary call for a single selected array.
Count applications in the graph whether the back end runs locally or in
a worker.

The graph now publishes both arrays when the tool requests the corrected
scan. A request for the mesh alone uses the same selector as replay. Specialized
tool calculations apply only to the concrete operations they implement.
A subclass with a different call previously ran the parent fit and
requested a sample temperature. It now runs its recorded call. The graph
passes its catalog to the same routine dispatch as live edits and replay.

On each Qt binding, 28 focused tests passed. They include changing the
requested output twice, dispatch to a worker, fit averages and a filter
that closes during an edit. All 23 batch filter tests passed on each
binding. In a separate run, 152 comparisons across 38 local cases
matched with eager and lazy data and both attribute policies. The
22 linked window and observer checks passed on each Qt binding.

#### Registered routine sources

A test pool could complete a synchronous replay by returning an array
without running the recorded routine. Although the normal controller
used the native operation, the interface still let the host supply
values. Remove this route.

1. Test the graph with a recorded routine and an approved source. Check
   that an unrelated result, different script bytes, a disabled script
   and a catalog change during the call cannot publish a revision.
2. Let the Manager supply the registered path and approved bytes for a
   script name, source hash and routine ID. The graph owns the operands,
   parameters, settings and return value. Recheck the capability after
   evaluation. Capture the source for recovery only on success.
3. Use the same native routine for synchronous replay, live selection
   and queued execution. Keep the queue for background submissions.
   Remove the synchronous queue result and the separate completion event.
   Verify busy, shutdown and failure handling and reopen the result.

The Manager now supplies a source and checks that it is still approved
when execution finishes. The graph binds one call before dispatch for
both immediate and scheduled work. A context manager that suppresses
an execution error cannot trigger another attempt with the default
catalog. The registered source also applies to filter validation,
saved input selections, delayed restore and Save As. Tests use a
routine that only the owning Manager can resolve. All 34 focused cases
passed on each Qt binding. The headless test blocks imports of the
Manager and Qt and runs the same graph calculations in a fresh process.

#### Input and result types for captured calculations

An editor cannot supply an altered subclass of a completed calculation.
The same check was missing for captured expressions. A subclass that
added 1,000 in its data property published 1,005 from an input of 5.
Refresh returned 5. A second calculation could also consume the altered
value. Reject substitute inputs before evaluation and substitute results
before publication. Keep custom computation in the operation.

#### Settings used during local execution

A local operation can consume a nested argument while preparing a call.
A probe removed the factor from its options and returned 15 from an
input of 5. Refresh then used the default factor and returned 5. Both
captured expressions and derived results lost the argument.

1. Exercise a local call that consumes one indexer. Compare the first
   result, the recorded call and Refresh for each route into the graph.
   Make the call fail and check the previous revision.
2. Keep the recorded operation separate from the instance that runs.
   Use the shared dispatch function. Avoid copying the input array and
   avoid extra transfers to a private interpreter.
3. Check the cost of small local calls, sparse graph updates and saves.

#### Local operands

A failed local call changed nested attributes of the original signal
and its coordinates through a derived result and a display preview.
The graph already protected numeric storage, but the operation still
received the stored array object. A new operation can also call a
function that consumes metadata.

1. Change the signal and coordinate metadata, then fail. Check the
   source and the published revision after a derived result, editor
   update, filter preview and live selection. Test repeated inputs.
2. Give a read-only operation its own array and index metadata. Share
   numeric storage during the call and keep deferred variables lazy.
   Use a private writable operand for operations that edit their input.
   Bind repeated reads of one revision to a single operand in the
   initial expression as well as on Refresh.
   Apply this policy in the common dispatcher and protect checkpoint
   inputs passed to the host. The dialog that chooses where to open
   reloaded results receives a separate view. Setting the preview to
   another array cannot replace the result in either destination.
3. Verify object arrays, partial reads and the cost of the common
   selection and Refresh paths. Avoid another copy for a worker that
   already receives isolated data.

The common dispatcher now protects the settings, array metadata and
indexes of local calls. Dask inputs keep their task keys and use
separate array objects. A routine that assigns a value to one of those
arrays cannot replace the caller’s tasks. The built-in point selectors
still read their operand directly. A test places a lock in the metadata
of a scan and checks that only the selected coordinate goes to the
worker.

On a 16 MiB scan, point selection took about 12 µs and cropping took
about 13 µs. Both results shared the numeric storage. Making metadata
private added about 10 µs to Rename and Assign Attributes. A branch
with four calculations still visited five entries at 1,000 and 10,000
entries. The median Refresh time was about 0.56 ms in the local check.
All 58 focused cases passed on both Qt bindings. The failure tests check
the accepted values and settings again after a retry.

#### Partial transfers between the graph and the worker

A 256 MiB call failed on macOS after several successful writes.
Limiting each write to 1 MiB did not prevent `ENOBUFS`. Retrying after
a socket error also produced an invalid pickle in a repeat of this
test. Only a successful short write tells us how many bytes to skip.

1. Force a short write during a real request. Verify the exact result,
   one execution and reuse of the same worker. Then let the socket
   accept some data and raise an error without reporting the count.
   Reject the partial request and start a new worker on the next call.
2. Bound the macOS send buffer at both ends of the existing connection.
   Let the blocking stream handle short writes. Do not retry failed
   writes or restart a calculation.
3. Test direct and queued calls on 256 MiB, evict the worker and verify
   every value after Save and reopen. Measure small and large transfers
   separately.

The worker now limits the macOS send queue to 1 MiB. An injected error
after 4,093 bytes reproduced the broken stream with retries enabled.
The final test rejects that request and verifies a fresh connection.
A successful short write preserves the whole result and the worker.

On each Qt binding, four direct and four queued runs checked all
33,554,432 values on reopen. Two warm round trip tests timed NumPy
negation on contiguous arrays while other tests were running. Median
times were 0.14 to 0.18 ms at 64 KiB and 9.6 to 10.5 ms at 16 MiB.
The previous version took 0.15 to 0.17 ms and 8.6 to 9.8 ms respectively.
The send limit trades some throughput for bounded memory in the socket.

#### Last check before publication

A cancellation during the final workspace review reached the graph
after its last check of the request. Submit, replace, a captured
expression, Refresh and Reload all sent an update after cancellation.
The graph checked for a changed file at this point, but a valid file
alone does not mean the request is current.

1. Cancel each command from the review callback. Check that the host
   rolls back, the revisions and stale state stay the same and no
   observer receives an update. Repeat with approval withdrawn.
2. Put the final request and file checks together after review. Run
   them while every view is still reversible. Keep file checks out of
   individual request callbacks and avoid another scan of the workspace.
3. Check successful publication, cancellation and failures during
   installation in headless and managed workflows. Check the work done
   on a branch with unrelated entries and on a display save.

The graph now uses the same validation before installation and after
the last review. Approval, request identity, cancellation and file
versions must still match before the host releases its rollback actions.
A failed review leaves the previous fit and its report visible. The
Manager test also checks that the next Refresh succeeds.

A separate full-suite failure came from the packaged macOS launch
test. It left Python and Matplotlib cache paths set to a temporary
directory. The following GoldTool tests waited for a new interpreter.
The Windows and macOS cases now share one isolated environment.
Both cases and five GoldTool tests pass with the original timeout.

#### Cost of execution and saves

Compare main at `1c6baf62e`, the PR before this work at `fa9717a4a` and
the revised PR at `14503890a`. Each run uses a fresh copy of a workspace
that main saved with 64 windows and 64 code trust entries. Show or hide
one window and time Save through completion. Exclude the first save and
two warmups. The table shows the median of 16 saves in milliseconds.

| Inputs | Size (MB) | Main | Earlier PR | Revised PR | Revised 95th percentile |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.91 | 253.49 | 3.49 | 3.23 | 3.47 |
| 384 | 2.98 | 953.91 | 3.74 | 3.19 | 3.51 |
| 1,536 | 10.49 | 3,479.98 | 3.15 | 3.17 | 3.57 |

Six more saves per size wrote only display changes. Main rebuilt both
the workspace and code trust manifests on each save. The window visibility
and trust checks passed on reopen. At 1,536 inputs the first save, including
migration, took 407 ms on the revised PR and 401 ms on the earlier PR.

Refreshing a branch with four calculations visited five entries at
both 1,000 and 10,000 entries. The median stayed near 0.5 ms. A separate
process has a cost for calculations that depend on numerical settings.
Across two runs the first 64 KiB mean took 976 to 984 ms. With the worker
running, a 16 MiB mean took 6.4 to 8.6 ms, up from 3.1 to 4.7 ms.
Area normalization took 14.5 to 17.9 ms, up from 8.0 to 9.2 ms.
Point selection and scalar arithmetic remained local.

### 71. Local native calculations

Accepting **Aggregate Over Dimensions** on a 64 KiB scan took about 1.2 s
at `62fe0ed66`. The first call started an interpreter. A pause of five
seconds could incur the same cost again. Comparing every xarray option
also sent work to that interpreter when an unrelated default changed.
The same value of `keep_attrs="default"` gave different results across
xarray releases.

Keep one owner for each calculation. The graph selects the inputs, runs
the operation and publishes the result. A local calculation can use a
background thread. Process isolation depends on whether an action runs
user code. The Manager still owns the windows and approval decisions.

1. **Start with regression tests.** Block process dispatch and option
   capture for native calculations. Exercise initial execution, an edit,
   Refresh, filters, selections, tool fits, Save and reopen. Execute copied
   Python and compare it with the public operation. Check both sides of
   the boundary with a real user routine and an executable model.
2. **Simplify execution.** Use the same local call for a built-in operation
   in the graph, a tool and replay. Remove option comparisons and the list
   of operations allowed to run locally. Preserve private operands, read
   lazily and keep cancellation and atomic publication. Resolve automatic
   chunks locally without changing process settings. Keep approval and
   process isolation for stored Python, registered routines and loaders,
   and user fit calculations. See section 72 for approved fit objects.
3. **Remove native settings from the records.** Remove xarray snapshots
   from native steps, recipes, editor state, file records, workspace
   documents and generated Python. Keep explicit arguments such as the
   dimensions, reducer and attribute policy. Use the public operation's
   behavior in the installed environment. Do not change global options
   to replay a step. Concurrent external changes to those options are
   unsupported. Keep the execution context with user code. Preserve
   released workspace imports and omit development-only compatibility paths.
4. **Reuse the existing worker for user code.** When a user starts working
   with extensions, prepare the interpreter in the background with a tiny
   built-in array. Do not run user code to warm it. Allow a longer idle
   interval and release it when the last owner closes. Avoid startup
   work in a session that uses only native tools.
5. **Verify the boundary and cost.** Test both Qt bindings, headless use,
   mixed native and scripted history, code approval, recovery, cancellation
   and failed publication. Compare cold and repeated Mean, normalization,
   a registered routine, sparse Refresh and display saves with the starting
   revision. Separate window construction and optional numerical library
   initialization from execution. Update the contributor guidance and PR.

Keep the plot construction and numerical library warmup experiments
separate. They change the lifetime of GUI objects or the startup work
of all users and need independent evaluation.

#### Execution and restore

The first tests caught both the extra interpreter and option capture in
native tools. Native applications now store only the operation, input
revisions and their origins. A registered routine or loader carries its
own execution settings. A fit row can carry them only if it runs user code.
Auto Chunk passes the target size to Dask when it resolves each grid.

An additional test exposed a difference after a change of numerical
backend. A hidden window read the saved filter result. Opening or duplicating
the window recalculated it. Both now read the accepted checkpoint. An
explicit replay uses the installed defaults. In particular, changing a
reduction backend can change a floating-point result.

The first CI run exposed two more places where the distinction matters.
A filter that calls a registered routine must bind the routine's options
before its first use. A local fit must release the optimizer callback
before copying the result. Otherwise the result retains the fit thread's
cancellation lock. Fit1D, Fit2D and ResolutionTool now use the same
completion check. The console also leaves omitted `xr.concat` arguments
to xarray. Editing the dimension keeps these arguments omitted.

#### Paired measurements

The two runs used the same Python 3.14 environment on macOS and reversed
the order of the checkouts. Each operation matched the direct call. The
first row excludes numerical library initialization. The dialog timings
include it and any new window construction.

| Action | `62fe0ed66` | Local native calculations |
| --- | ---: | ---: |
| First recorded mean, 64 KiB | 964–968 ms | 0.17–0.18 ms |
| First Aggregate, new child, 64 KiB | 1078–1086 ms | 229–240 ms |
| First Aggregate, replace, 64 KiB | 1006–1152 ms | 155–265 ms |
| Repeated mean, 16 MiB | 10.1–10.2 ms | 3.1–3.4 ms |
| Repeated area normalization, 16 MiB | 18.5 ms | 7.8–8.2 ms |

The first registered scale routine took 771 ms from a cold start.
Preparing the interpreter took 741–767 ms and used 147–149 MiB of private
memory. After preparation the first 64 KiB call took 1.3 ms. The same
worker handled the next call after a six-second pause.
Transferring large arrays still costs time. With a warm worker, the 64 MiB
routine took 28 ms compared with 2.6 ms in the host.

The [registered routine benchmark](../../scripts/benchmarks/provenance/extensions.py)
also checks the process lifetime after replay. On main (`1c6baf62e`) the
routine ran in the Manager. The worker exited after 5.33 s of inactivity
at `62fe0ed66` and 30.33 s in section 71. Closing the extension controller
after the next call released the worker in 0.32 s and 0.31 s, respectively.

Sparse Refresh visited five entries and evaluated four at both 1,000
and 10,000 entries. After migration, we timed 128 visibility saves per
workspace in two runs in opposite order. At 64, 384 and 1,536 inputs,
the medians were 3.55, 4.07 and 3.56 ms. At `62fe0ed66` they were 3.65,
4.10 and 4.19 ms. Six additional saves per run published only the display
changes. They made no graph captures, trust scans or data reads.

Across 594 cases, the recorded call, Refresh and copied Python each
matched the direct calculation. The inputs included counts, signed
values and missing samples in float32 and float64, two memory layouts
and Dask chunks. Both maximum absolute and relative errors were zero.

### 72. Edge correction and mixed replay

At `ba2c64460`, a failed **Replace** with a saved custom edge fit could
leave the correction in history. After Save and reopen, Refresh could
apply the rejected correction. In a separate case, adding a Python step
after a reduction changed the numerical backend used during replay.

1. **Start with regression tests.** Reject installation of a correction
   on a derived window. Check its data, history and next Refresh through
   Save and reopen. Check successful correction and rejected approval.
   Compare a reduction between Python steps with the direct operation
   and executed notebook code under both backend settings.
2. **Publish through the graph.** Submit the reviewed edge operation with
   the displayed input and chosen placement. Keep the approval specific
   to the fit. Use the existing reversible installation for the values,
   history and input bindings. Keep standalone ImageTool working. Code
   export availability must have no effect on publication.
3. **Use the caller's reduction backend.** Remove the implicit
   `use_numbagg=False` override for Python blocks. Keep a shared script
   namespace when later statements need earlier variables. Do not add
   native option snapshots or start a process for a native reduction.
4. **Verify and document the boundary.** Check both Qt bindings, replay,
   workspace recovery, approval and cancellation. Update the contributor
   guide and PR with the resulting behavior and checks.

Approval still precedes use of stored executable content. Run stored
Python, registered routines and loaders, and user fit calculations in
the existing worker. The GUI can use approved lmfit objects locally for
model loading, parameter handling, serialization, previews and plotting.
These actions can evaluate expressions. Process isolation applies to the
calculation and does not guarantee that every interaction with an approved
object occurs in a separate process.

**Implementation and checks.** Replaying a float32 mean between Python
steps gave 0.514706 while the copied Python gave 0.632353. The worker
now inherits the caller's reduction backend. Both results match the
direct operation exactly with `use_numbagg` on and off. The Dask case
also checks the settings when deferred work runs.

Across 96 scans, replay and executed notebook code matched the direct
mean and background subtraction. The maximum absolute and relative
errors were zero. The checks covered float32 and float64, 17, 129 and
1,025 sweeps, both memory layouts, missing values, NumPy and Dask, and
both backend settings.

The graph checks the executable content of direct operations and keeps
the approval until the final publication check. The Manager includes
only the file reviewed for the current submission in the proposed edit.
Serializing a loaded Python function again can change its code identity.
The recorded correction keeps the approved bytes. A check with a custom
function saved in another process preserved the reviewed identity and
matched the directly corrected scan.

The regression tests cover all three window placements. They reject the
file review, fail after data installation and fail during review of the
proposed history. Each failure preserves the original calculation through
Save, reopen and Refresh. Withdrawing approval blocks the next Refresh.

When a workspace contains paused code, the Manager checks the recorded
locations of the fit against the workspace manifest. Two scans can use
the same reviewed fit while an unrelated script stays paused. If an
older copy of the same executable content is paused, Refresh requires
workspace approval. The approval of a file cannot authorize that copy.

### 73. Inputs and approval across workflows

At `e2632b8a3`, replacing a result created in the v3.30.1 console can
silently disconnect the result from its source. Refresh then succeeds
with the old values. In a separate case, a change in the order of saved
calculations can revoke approval of an unchanged edge fit.

Enforce two rules in the graph and the workspace code inventory.

- **Replace preserves the previous calculation.** Keep its exact applied
  inputs for history and its declared live or fixed inputs for Refresh.
  An independent array stays fixed. The absence of a native recipe alone
  cannot make a calculation independent. If the graph cannot retain the
  declared inputs, reject the change before publication.
- **Approval follows the owner and the executable content.** Refresh,
  unrelated edits, Save and reopen must preserve approval of unchanged
  code. A different owner or different code must have its own approval.
  A reviewed file cannot authorize a paused copy in another calculation.

1. **Write failing tests first.** Start with a workspace saved by the
   released Manager. Exercise Replace from a dialog, the console, batch
   actions and pasted steps. Change the source, refresh, save, reopen
   and repeat. Compare the values, history and links with the native
   workflow. Force a change of calculation order for an approved fit.
   Cover a signed document and a document with unrelated paused code.
2. **Keep one rule for previous inputs.** Use the recorded calculation
   and bindings when the graph composes or edits a recipe. Use the
   existing approved Python replay path for stored Python. Leave graph
   decisions out of the Manager and keep staged results reversible.
3. **Use stable owners.** Use the same owner for execution, approval and
   persistence. Remove searches for a matching fit by value or position.
   Check changed code, identical independent copies, rejected changes and
   withdrawal of approval. Preserve the section 72 isolation policy.
4. **Verify the workflows and cost.** Run the affected graph, Manager,
   trust, workspace and recovery tests under both Qt bindings. Compare
   sparse Refresh and visibility saves with `e2632b8a3` through 1,536
   inputs. Keep graph capture, code scans and array reads out of display
   saves. Record the evidence and any limits here and in the PR.

#### Applied inputs and approval

The graph keeps the inputs used for the displayed value separate from
the bindings for its next update. The graph records the named inputs of a
stored Python calculation when it first accepts the calculation. Replace
keeps the calculation as an earlier step. The graph selects its inputs
the same way before and after Replace. The Manager supplies the data and
sends approved Python to the existing worker.

Refresh follows live windows and uses the saved values of fixed inputs.
Reload can read a file again after its window closes. Duplicate copies
both source and displayed revisions. Calculations in the copy follow the
copied windows. If the graph cannot preserve a live input, it rejects
Replace before the window changes.

The graph assigns a stable owner to each calculation that can contain
a fit. Tool selections, execution and the saved inventory use that owner.
The inventory also retains the owner of a Python step across revisions.
Changing the executable content invalidates the old approval. Import
assigns a new owner even when an identical calculation is already open.
The graph checks approval again before it publishes the results.

This removes the section 72 restriction on identical fits. Refresh
can run the approved fit while a separate copy stays paused. A local
approval in a partly reviewed workspace lasts for the session. Save
can sign the workspace only when all its code has approval. The
execution policy and the section 60 display table are unchanged.

#### Regression checks

The release test starts with a console calculation saved by v3.30.1.
After a change to the input, Refresh kept the old maximum of 376 for
dialog, batch and console Replace. Paste produced the correct values
through a separate path. All four now follow the same source as the
native calculation. Refresh gives 1,128. After Save and reopen, the test
changes the source again and checks the values and the input revision.

A separate check changed the input to four linked Python calculations
in signed v3.30.1 workspaces. Refresh now updates the last result from
177 to 529. The tests also cover a fixed array, a missing file, a failed
replay, a change in storage order, an edited expression, withdrawal of
approval during publication and an unsigned copy of reviewed code.

At `08509be27`, 5,598 tests passed under each Qt binding. On macOS,
pytest skipped five Linux and Windows file tests per binding. After the
Import optimization, 1,506 affected tests passed under each binding.
Ruff, mypy, the partition check and
[CI](https://github.com/kmnhan/erlabpy/actions/runs/51947375870) passed.

#### Display saves and Refresh

I compared `e2632b8a3` with `40fc5e361` on macOS and Python 3.14.
The first four cases used 64 ImageTools saved by `main` (`1c6baf62e`).
Each window showed the mean of 1, 6 or 24 separate 2 × 3 arrays. Each
array had its own recorded file input. This kept the window count and
displayed shape constant as the files grew from 1.01 to 3.25 and
10.99 MB. The editor case used 16 DerivativeTool windows and 16
DenoiseTool windows with a fit expression in each input selection.

I toggled the first ImageTool, processed Qt events and waited for the
Manager to mark the workspace as modified. I timed the call to
`save(native=True)` through its completion callback. I measured the
first save separately and excluded two warmup saves. The builds
alternated in blocks of four saves. I reversed the order in the second
run. The table gives the median and 95th percentile in milliseconds.

| Workspace | Saves per build | Before | Section 73 |
| --- | ---: | ---: | ---: |
| Signed, 64 inputs | 288 | 3.58 / 4.34 | 3.57 / 4.36 |
| Signed, 384 inputs | 288 | 3.58 / 4.31 | 3.57 / 4.26 |
| Signed, 1,536 inputs | 288 | 3.36 / 4.17 | 3.35 / 4.13 |
| Partly reviewed, 1,536 inputs | 144 | 3.29 / 4.02 | 3.32 / 4.00 |
| 32 editors with fit expressions | 144 | 3.29 / 4.06 | 3.25 / 4.16 |
| 1.03 GB development copy | 288 | 3.79 / 4.49 | 3.80 / 4.50 |

The first save includes migration. At 1,536 inputs it took 344–347 ms
before and 342–346 ms after the change. A separate check blocked graph
capture, code scans and array reads during visibility saves. Each save
published one display table.

In the partly reviewed workspace, only one of 64 identical Python
programs could run. Reopening cleared its session approval. With 32
editors, the inventory now includes 32 fit entries. It previously
included 48.

The 1.03 GB file used an earlier development layout. I prepared temporary
copies with the current display table and checkpoint metadata. Reversing
the metadata changes reproduced both original manifests. All 17 code
entries stayed paused. The timings exclude this conversion. Neither
build reads this development layout directly.

The [Refresh benchmark](../../scripts/benchmarks/provenance/graph.py)
changes one source shared by two branches and updates their combined
result. It visited five inputs and ran four calculations. With 1,000
entries the median went from 0.505 to 0.513 ms. With 10,000 entries it
was 0.506 ms on both builds. Each value is the median of six runs.

#### Open and Import

The first Import profile showed repeated parsing of unrelated file
inputs. Import now checks the recorded revision IDs before it rewrites a
calculation. With 1,536 inputs this reduced the calls to
`parse_tool_provenance_spec` from 42,181 to 30,013.

I ran `tools[0].replace(tools[0].thin(y=2))` in each signed workspace
and saved the file. I then opened or imported it into an empty Manager.
I stopped the timer after processing pending work and Qt events.
I reversed both the order of the workspace sizes and the launch order of
the two processes. The table gives the median of 16 runs per case, in
seconds.

| Inputs | Open before | Open after | Import before | Import after |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.692 | 0.685 | 0.801 | 0.842 |
| 384 | 1.381 | 1.409 | 1.629 | 1.655 |
| 1,536 | 3.949 | 3.949 | 4.376 | 4.390 |

Import now assigns separate owners to incoming calculations. With 64
inputs, restoring dependencies took 3.8 ms before and 13.4 ms after
under the profiler. The total Import difference varied. In a second set
of 16 pairs with garbage collection times recorded, the medians were
0.815 s before and 0.803 s after. The extra work occurs on Import.
A visibility save does not reassign owners.

### 74. Restoring calculations and approving their code

At `7bc295abc`, Replace preserves a recorded calculation while its windows
remain open. Closing the inputs, deleting the last operation or reverting to
the calculation can still change its next inputs. Restoring the calculation
can also lose approval. Reindex can give that approval to an imported copy.

Keep the two guarantees in section 73 through the entire calculation history.
An earlier step retains its applied values, its next bindings and its code
owner. The graph decides when to use each input. The Manager supplies stored
values, runs approved Python and presents the result.

1. **Reproduce the failures first.** Use the released console workspace
   with dialog, batch, paste and console Replace. Change the scan, Delete
   or Revert, save, reopen and refresh twice. Check the intermediate
   history, approval and values. Reload a sum of a scan and a calculation
   of that same scan after closing both inputs. Move an unreviewed copy
   into a reviewed row and Reindex. Count inventory scans during a data
   update in a signed workspace.
2. **Use the recorded calculation.** Resolve closed file branches through
   the graph, including named Python inputs. Retain explicit pins and
   independent checkpoints. Restore a recorded calculation through the
   same graph decision for Delete and Revert. Derive staleness from the
   applied and current inputs. Remove decisions based on the display of
   history. Keep failed and cancelled updates reversible.
3. **Keep approval with the code owner.** Use stable identities for
   review, execution, import and persistence. Reordering windows cannot
   transfer a grant. Showing or retaining a recorded program cannot add
   a second approval requirement. Check changed code, independent imports,
   partial approval and withdrawal.
4. **Limit work on data changes.** Update only the affected inputs and
   results when executable content and ownership stay unchanged. Keep
   the section 60 display save path. Check source replacement, watched
   updates and Manager Refresh separately with 64, 384 and 1,536 unrelated
   inputs. Compare with this section's starting commit and main.
5. **Try to break the result before handoff.** Test mixed native and
   recorded branches, opposite close orders, repeated updates, duplicates,
   hidden windows, failed publication and Save and reopen. Check actual
   execution as well as the inventory. Run the affected suites under
   both Qt bindings. Review the diff against the guarantees, record the
   evidence and report any remaining limits.

#### History and approval

Delete and Revert now use the previous calculation in the graph.
Its applied inputs determine the restored values and whether they
are stale. Its live bindings select the next inputs. Two operands
can use the same array and only one can follow changes to that array.

ImageTool and the Manager use the same graph update for Reload Data.
Dependency tracking and Reload follow the inputs of nested scripts
until they reach a window, a fixed input or an existing graph step.
During Open the graph supplies the IDs of the steps it is about to
restore. The reader keeps each of those calculations separate. The
graph follows their inputs when a scan changes, including through a
mixture of native calculations and saved scripts.

If a window closed before the first update, the graph can still read
its input links without loading its array. Reload rebuilds a closed
calculation when all its inputs lead to closed files. A live window,
a pin or an independent array keeps that closed calculation fixed.
Copy Full Code uses the recorded inputs, including the original scan
when a closed calculation still depends on it.

The displayed and retained copies of a program share its graph owner.
Approval for a tool or a program outside the graph uses its window ID.
Reindex only changes the row. For released workspaces, Open verifies
the saved locations before assigning approval to the loaded windows.
Partial approval still lasts only for the session.

A recorded program can enter the graph when a user reads a console
variable or first uses an input for an editor, a filter, Replace or
Refresh. During that command, replay checks the program at its
original window. The Manager publishes the new approval only when
the graph accepts the read or the command. The graph can release a
plain array after its last reader closes. An open calculation keeps
its own revision and its inputs.

#### Regression checks

The first nine cases failed at `7bc295abc`. In a v3.30.1 console
workspace all four Replace commands now preserve the live input through
both Delete and Revert. After a threefold change to the scan, Refresh
gives a maximum of 1,128. After Save and reopen, a fivefold change
gives 1,880. An unreviewed copy stays paused after Reindex.

A second check added the scan to twice that scan from another window.
After both inputs closed, Reload read the file once and gave a maximum
of 63. Closing only the intermediate window gave 43 because its saved
maximum was 22. The checks compare the arrays, the calculation owners
in the reload plan and the output of Copy Full Code. They also cover
an inline file input, a file referenced by revision, a nested script
and a pinned input. A failed deferred read or a rejected editor
attachment leaves the previous result and bindings intact.

I also reloaded a program that used a native calculation and then
closed the program. A subsequent Reload of its output used to resolve
the old file version even though the graph had already read the new
scan. The program now uses the result selected by the graph. In 12
checks with native and recorded outputs, each Reload read the scan
once. Copy Full Code produced the same array before and after reopen.

At `f6b9aad5c` the first use of a signed script notified other tools
of an approval change even if the command later failed. Tests reject
the first use and retry it. They also close a calculation's last
output and reject a later replacement. Both actions used to remove
the open calculation's revision. The checks now verify its next
Refresh and the code inventory. With two identical scripts, only
the approved script runs, in either order.

The first console read also used to publish two owners before the
graph accepted the input. A rejected review now leaves the program
in its window. A retry publishes one owner with its revision. If a
listener queues another Replace, that command reviews its own inputs.
Each notification identifies one owner for each program.

Momentum conversion uses the coordinates shown in the prompt. Cancel
does not read a delayed scan. On acceptance, the editor and graph
share one read. If the scan changes during the prompt, the command
stops. A rejected editor closes without publishing a revision.

I also repeated Reload ten times for each of six combinations of
Replace and window closure, reopening twice in each case. Each run kept
the same number of revisions and checkpoints (three to five) and two
code entries. The arrays matched after all 60 updates.

#### Cost of a data change

On macOS with Python 3.14 and PyQt6, I saved and reopened signed
workspaces with a 4 × 6 scan and a DerivativeTool. Another 64 hidden
windows each took the mean of 1, 6 or 24 independent 2 × 3 arrays with
file inputs. The workspace sizes were 0.93, 3.16 and 11.22 MB on main
and 0.74, 2.32 and 8.05 MB on the PR. These small arrays isolate the
cost of unrelated inputs.

Each cell gives the median in milliseconds on main (`1c6baf62e`),
before this section (`7bc295abc`) and after the changes in this
section, in that order.

| Unrelated inputs | Replace source data | Watched variable | DerivativeTool Refresh | Visibility save |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 2.13 / 10.92 / 1.40 | 210.62 / 20.74 / 2.64 | 219.34 / 13.05 / 2.66 | 278.36 / 3.15 / 3.16 |
| 384 | 2.09 / 24.98 / 1.48 | 869.96 / 48.40 / 2.63 | 861.99 / 26.72 / 3.00 | 1059.42 / 3.15 / 3.19 |
| 1,536 | 2.19 / 77.90 / 1.42 | 3181.58 / 150.01 / 3.30 | 3127.75 / 80.18 / 2.78 | 4113.78 / 3.15 / 3.19 |

I measured ten updates after one warmup. Source replacement and the
watched update include pending Manager work. I timed manual Refresh
separately, with automatic updates off. The displayed arrays matched
the new data. Before the change, source replacement and Refresh each
inspected all code twice. A watched update did so four times. These
updates now require no workspace code scan. Changes to executable
content or its owner still require review.

For visibility saves, I showed or hid one window, processed Qt events
and timed the native save through its completion callback. After four
warmups I measured 20 saves on main and 160 per PR build, reversing
the build order for the second run. Neither PR build captured the graph
or inspected the code. At 1,536 inputs the 95th percentile went from
3.69 to 3.61 ms.

The [graph benchmark](../../scripts/benchmarks/provenance/graph.py)
visited five inputs and ran four calculations for both 1,000 and
10,000 entries. Across four runs per build the median Refresh time
went from 0.507 to 0.504 ms and from 0.502 to 0.499 ms, respectively.

### 75. Dependency ownership from the first load

At `67dec70ff`, open the v3.30.1 console workspace. Window 1 shows
twice the scan in window 0. Apply a three point boxcar filter along
`alpha` in window 0, remove it and reload window 1. The maximum is
376. If you first apply and reset a filter in window 1, the maximum
is 362. Only the second sequence uses the last displayed scan.

The graph must know the live inputs of every calculation as soon as
it enters the document. Loading an array, opening a window, evaluating
Python and approving code can all wait. None of these actions may
change which inputs a calculation follows.

1. **Start with regression tests.** Repeat both sequences, with and
   without Save and reopen. Check the full arrays and both directions
   of the dependency before the first command. Include multiple inputs,
   fixed revisions, hidden windows and a source shared with another
   result. Establish a performance baseline on the starting commit.
2. **Register bindings with the graph.** Read the declared inputs at
   creation, Open, Import and Duplicate. Keep the source or displayed
   role, the revision used and the next live or fixed input separate.
   Include tools, figures and older child selections. Reuse the graph's
   source and follower indexes. Replace bindings together with their
   owner and restore them on failure. A source that closes retains its
   last required values until the last reader goes away.
3. **Remove `_ManagerDependencyTracker`.** Use one graph for input
   lookup, cycle checks, staleness, closure and update ordering. Keep
   window placement, Qt scheduling and presentation in the Manager.
   Remove the fallback indexes and their invalidation paths. A saved
   Python program can require approval to run. Its links must be known
   even when approval is absent.
4. **Test the boundaries.** Verify mixed native and recorded results,
   edits, undo, removal in either order, rejected commands, Auto,
   recovery and repeated saves. Check that registering inputs needs
   neither a data read nor a code review. Run the affected suites under
   PyQt6 and PySide6 and inspect the remaining dependency decisions.
5. **Measure the cost.** Compare Open, updates and visibility saves
   with 64, 384 and 1,536 inputs. Keep section 60's incremental save
   path. Verify that an update visits the affected branch and leaves
   unrelated arrays, code approvals and windows alone. Record the
   results and any limits here and in the PR.

#### Registration and first use

The [graph](../../src/erlab/_provenance/_graph.py) registers each
reader when its input IDs become known. A declaration gives the source
window and data role or named output, together with the version used.
It needs no array. A reference to an earlier calculation follows that
calculation's inputs even if its window has closed. A fixed input keeps
the recorded value without subscribing to later changes.

One walk of the named inputs defines these bindings for both registration
and execution. When the graph accepts a calculation, its recipe takes
over the same edges. A failed first read restores the declaration. The
Manager supplies the current version of an uncaptured array and handles
Qt signals. It has no dependency index to rebuild.

Duplicate copies these bindings with the branch. It redirects inputs
inside the copy and keeps the same external sources. A graph test
copies a reader before and after its first checkpoint, then closes
the original reader and the external source. The copy keeps that
source until it closes.

The branch includes earlier calculations held by a reader, even
when the calculation no longer has a window. In one test, a program
uses a doubled scan by revision. Duplicate the scan and program
after closing the doubled scan. Changing the copy updates only the
copied program. The test runs before and after the first read and
after Save and reopen, with both live and fixed inputs.

In the released workspace, both sequences now give 362, with the same
values at every point, including after Save and reopen. A second test
keeps a doubled scan by revision, removes its window, changes the scan
and refreshes a saved program. The live input follows the new scan and
the fixed input keeps the original array. Revert uses the recorded scan
even when the source file has changed or disappeared. Only an explicit
Reload reads the current file.

The graph identifies the source of a selection and the tool output
that an image follows. Changing a named input leaves the old window
in its original row. Refresh uses the new input and leaves the old
branch alone. Detaching the image removes the last subscription.
A test with the real Manager checks both changes without opening
the output window.

One Reload can revisit two selections from the same scan after both
windows close. The graph marks repeated file paths for that command.
The recorded loader, arguments and selection determine which reads
can share a scan. The next Reload reads the file again. Tests use
two polarizations and distinct NetCDF scaling options to check the
read count and values.

#### Closed inputs of a tool

A callback tool can read a scan and a second array, such as a set
of weights. Change the weights, close their window and refresh the
tool. The graph supplies the last weights shown in that window. A
fixed input keeps the original weights. Neither action reads newer
values from disk.

Reload can read a new file. The graph prepares the same file and
calculation steps for callback tools as for image results. The tool
receives its own history only when it accepts the update. Rejecting
an update leaves the previous input available. Tests repeat Reload
after Save and reopen for a scan, an arithmetic operation and a
saved Python program. A weighted fit also checks that Copy Full
Code uses the primary input of the accepted calculation.

Opening a derivative of the tool's output can save that output as a
checkpoint. At `8b6f1c8cc`, Open discarded the closed weights before
it assigned the tool's inputs. The graph now resolves the inputs of
every window without a calculation before it releases closed data.
The test checks the saved weights before the tool opens and checks
the result after two updates.

A tool can also read an earlier calculation by revision while the
scan is still open. Refresh and Auto repeat the calculation with the
current scan. If a tool uses the scan both directly and through that
calculation, Reload reads the file once. Both inputs use that version.
The graph keeps each new scan until it has connected all readers in
the command, including readers of more than one result.

#### Rejected inputs

At `5ce5db4b4`, connect a tool to one of its own results. Save can
write that cycle, but Open cannot restore it. The graph now checks
the proposed inputs before the window changes its history or code
approval. It also checks inputs first supplied by a checkpoint.
When several windows change together, the check uses their combined
bindings. Tests reject direct and indirect cycles and reopen the
workspace with the original inputs.

#### Resetting a display filter

When the original scan returns, a callback and its readers can use
their original results again. The graph compares the versions of
the inputs separately from a tool's request for a new calculation.
The request belongs to the reader. A failed first read restores it.
Duplicate copies it and Save records only the IDs with pending requests.
This also covers a tool whose output has never been read.

Tests apply and reset a filter on a scan. A tool reads either the
displayed scan or twice that scan. With and without a derivative of
the tool output, Reset restores the original status without running
the callback. An independent request for a new calculation remains
pending, including after Open.

#### Measurements

On an M1 Pro with Python 3.14.3 and offscreen PyQt6, compare
`67dec70ff` with `e04b22bf7`. The first number in each pair is
the previous build. The second is section 75. Run both orders
in fresh processes and reverse the workspace sizes on the second pass.

The [graph benchmark](../../scripts/benchmarks/provenance/graph.py)
checks the readers of one scan, follows the result back to the scan
and checks its status. At 10,000 windows, these three queries together
took 2.19 / 1.49 µs. Registration took 31.26 / 32.08 ms. Peak allocated
memory was 3.85 / 3.58 MB and retained memory was 3.56 / 3.58 MB.
At 1,000 and 10,000 entries, Refresh visited five inputs and ran four
calculations. An unrelated read would fail the test. Median Refresh
times over four runs per build were 0.502 / 0.517 ms and 0.498 / 0.507 ms.

**Signed workspaces.** A 4 × 6 scan feeds a DerivativeTool. Another
64 hidden windows each average 1, 6 or 24 small arrays. The first
group uses separate recorded file inputs. The second uses live links
to 1, 6 or 24 windows from a shared set of 24. Time Save from the
Manager call to the completion callback. Show or hide one window,
process Qt events and save immediately. Times are medians in milliseconds.

| Inputs | Size (MB) | First save | Open | Visibility save | 95th percentile of visibility saves | DerivativeTool Refresh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 recorded | 0.85 | 1,087 / 1,088 | 872 / 873 | 2.93 / 2.96 | 3.53 / 3.54 | 2.79 / 2.82 |
| 384 recorded | 2.53 | 1,516 / 1,502 | 1,546 / 1,558 | 2.97 / 2.95 | 3.42 / 3.39 | 2.76 / 2.79 |
| 1,536 recorded | 8.21 | 2,905 / 2,965 | 4,130 / 3,980 | 3.01 / 2.97 | 3.62 / 3.51 | 2.87 / 2.78 |
| 64 live | 0.64 | 1,350 / 1,362 | 929 / 913 | 2.91 / 2.89 | 3.31 / 3.34 | 2.79 / 2.71 |
| 384 live | 0.88 | 1,364 / 1,366 | 963 / 948 | 3.03 / 2.96 | 3.73 / 3.39 | 2.83 / 2.73 |
| 1,536 live | 1.58 | 1,521 / 1,468 | 1,063 / 1,043 | 2.93 / 2.93 | 3.39 / 3.31 | 2.77 / 2.73 |

Each row includes two first saves per build. After warmup, each
build also ran ten opens, 128 visibility saves and 128 refreshes.
The two first saves give only a rough comparison. With 1,536 recorded
inputs, replacing the scan and processing the queued updates took
7.43 / 7.27 ms. A watched variable took 9.00 / 9.01 ms. With 1,536
live inputs, changing one shared scan and marking all 64 results
changed took 1.56 / 1.59 ms over 64 updates per build. This excludes
recalculating the means.
The refreshed tool data matched the new scan after each run.

**Large workspace.** Both builds rejected the metadata of an older
development workspace. For this test only, I adapted the metadata of
both generations on a private copy. Each run used a fresh copy of
this 1.03 GB file with all saved code unapproved. I tested all 12
ImageTools in both orders. After each visibility change, I allowed
300 ms for the plots to settle before timing Save. The 12 arrays,
327 revision IDs, graph and 17 code entries matched after reopen.

Open took 985 / 983 ms over two runs per build. Seven windows needed
a full metadata save on the first change in both builds. The first
save per window took 72.48 / 72.93 ms across 24 changes. All later
changes used the display path. After the first two changes per window,
144 saves per build took 14.21 / 13.91 ms at the median and 17.95 /
17.88 ms at the 95th percentile.

A separate trace on section 75 alternated immediate saves with saves
after the 300 ms pause. Each case included 12 shows and 12 hides. On
the same window in the large file, the medians were 4.95 and 13.99 ms.
The 8.21 MB workspace gave 4.79 and 12.75 ms with the same timing.
The difference included both preparation and the write. In the large
file, the median time in `fsync` increased from 0.36 to 1.33 ms.
All 96 saves used the display path. The pause itself was outside
the timer. Compare the builds at the same interval between saves.

The signed workspace test checks the actual window IDs passed to
the store for each Save. In a separate check, I supplied both windows
on each visibility change. The earlier test passed because this still
reused the saved code. The new assertion caught the extra window
with and without a display filter.

#### Verification

The graph, Manager, provenance and utility selection passed 7,493
tests on PySide6 with six platform skips. An earlier PyQt6 run passed
7,491 tests with six skips and one timeout while waiting for a scan.
The affected group passed on both bindings. On `e04b22bf7`, 681 graph,
dependency and workspace cases passed on PyQt6. Ruff, mypy and the
test partition check passed.

A separate randomized check compared the graph with sets of live
sources and readers, including each data role and indirect dependencies.
It covered 3,794 input edits, 152 first reads, 747 copied windows,
316 removals and 370 changes to update requests. The graph rejected
all 898 attempted cycles.

### 76. Freshness before first use

At `9e9427d35`, a scan feeds a saved calculation, a tool and a native
result in sequence. Filter the scan. The graph reports that the first
two readers need an update and the last result is current. Read the
saved calculation before filtering and all three need an update.
The same graph has the same edges in both cases. In the Manager,
Automatic Updates can hide Update Now until the user opens the editor.

**Rule.** Opening a window or reading a value can supply data for a
calculation. It must leave the accepted input versions, outstanding
requests and update decisions unchanged. The graph owns these decisions
from registration through removal. A standalone tool keeps its own state.

1. **Test the failing sequences first.** Compare each transition with
   an independent calculation of freshness on small graphs. Vary which
   windows have been read. Include joins, fixed inputs and changes to
   the display alone. Use released workspaces to exercise the actual
   Manager controls. Request a calculation both before and during an
   input change. Check the result after Reset and after Save and Open.
2. **Use one propagation rule.** Register the inputs used by each
   reader and follow the existing reverse index through unopened
   calculations. Include readers that join an already stale branch.
   Publish state changes together. Recheck only the affected branch
   on reversion. Remove the separate recursive status calculation.
3. **Preserve input identity.** A source and its unfiltered display
   can have different stored checkpoint IDs for the same snapshot.
   Recognize this during migration and first capture. Keep the role
   of each live input, exact historical values and code approval.
   A filtered display, another window and a new scan stay distinct.
4. **Separate a request from the input comparison.** A tool can
   request an update when its inputs already need one. Only accepting
   the requested result or withdrawing the request clears it. Preserve
   the request on failure, cancellation, duplication and reopen.
   A missing source can still have a usable recorded value.
5. **Remove Manager freshness decisions.** Use graph state for badges,
   Update Now, Refresh, Auto and saved results. The Manager supplies
   changes to external inputs, schedules Qt work and shows the outcome.
   Remove the feedback from status notifications to graph invalidation.
6. **Verify the boundary.** Compare unopened and opened paths for
   native results, saved programs, callback tools, selections and
   figures. Check complete arrays, notifications and available actions
   under both Qt bindings. Exercise import, duplication, close, failed
   first reads and recovery. Compare with `9e9427d35` on fixed branches
   and workspaces with 64, 384 and 1,536 inputs. A status query must
   not load an array or approve code. A visibility save must still
   write only the changed window. When a scan supplies a new snapshot,
   compare it only with readers of that scan. A new frame must not
   query unrelated windows in a calculation with several inputs.
   When the original snapshot returns, check the other inputs before
   clearing the update. Updating a badge must leave an unopened
   window's title and file history alone. A read can retain its
   accepted frame. It must not start recording each subsequent
   acquisition. Check the retained arrays before and after Open.

#### Implementation

The graph now follows the same input index before and after a window
supplies its first array. Reload can supply a new scan before the graph
ever saw the old array. At first publication the graph compares each
existing reader's accepted input with the incoming version. Reading the
same version leaves the reader alone. When a scan returns to an earlier
revision, the graph checks only the affected branch. A request
from the tool survives that comparison. The graph publishes all changes
before notifying observers. Auto retries a waiting calculation when
the last blocking input becomes current, even if Reset produced no new
data in the intervening window.

The workspace graph stores outstanding requests and the input version
of each live image selection. Named inputs already supply their versions.
A released workspace can identify the same unfiltered snapshot by two
IDs. Recovery keeps the original IDs for history and code approval. It
accepts the match only for the same owner and source snapshot. The
graph checks restored calculations after it binds their inputs. The
workspace importer no longer decides which calculations are stale.

After replacement or a change to the public dimension order, the source
and its unfiltered display again share one snapshot. A filter gives the
display its own snapshot. Reset restores the current source snapshot.

Reading a scan keeps the frame the calculation used. It leaves later
frames alone. A window that starts editing can use the same frame as
the first step of its history. For a window outside the graph, the
workspace marks a checkpoint held only for reading with `snapshot_only`.
Open, Import, Duplicate and Promote keep that distinction. A graph
entry already supplies its own history.

A window reads its badge from the graph. A request made while the badge
already says stale must still enable Save. Duplicate copies the request
with the branch. Changing the chunk layout leaves it alone. Window
attributes supply the old badge only when the workspace has no graph.

A standalone ImageTool connects a tool to its source and closes the
tool with the window. When the Manager accepts that tool, the ImageTool
disconnects the source signal and releases the window. The callback and
native paths finish the same ownership change. If registration fails,
the tool keeps its standalone inputs and the original window can still
update it.

#### Regression checks

At `9e9427d35`, the graph and Manager tests reproduced the missed
downstream update, the hidden Update Now button and the lost request.
Four workspaces saved by v3.30.1 exercise a console calculation feeding
DerivativeTool, both orders of Console and Concatenate, and Interpolate
followed by Concatenate. The last case used to mark an unchanged result
stale on Open. The tests check the complete result after filtering,
opening and updating. They reject checkpoint reads and approval prompts
during the status check. Selection and figure tests also exercise Reset
after transposing the image or replacing a filtered scan.

A graph test checks the first publication with the original and a new
scan. Reading either checkpoint fails the test. Two Manager tests
exercise the same transition when a file reload starts a deferred tool
update. A replacement signal without an array must capture a new scan.

With a callback tool and Auto on, replacing the original scan could
replace the managed result and remove the graph link. With Auto off,
it could mark the result stale. A native editor stayed on the original
window's close list. Tests change and close that window, then check
the full result after changing the managed scan. They also reject a
native input and interrupt callback registration after connection.

A separate model tracked the accepted input versions, active filters
and requests on 100 graphs with joins, both data roles and native
results. It matched 400,000 status comparisons and 15,554 notifications.
The sequences included 10,737 filter changes, 3,904 request changes,
1,013 scan replacements, 1,972 changes of bindings, 1,145 first reads
and 1,273 rolled back reads. Six additional checks used the released
interpolation workspace. After Duplicate, full import or partial import,
Reset on the copy left the original branch unchanged.

A second model used windows that had supplied only snapshot tokens.
It matched 350,000 comparisons and 14,328 notifications on 100 graphs.
It included cases where a source disappeared, returned to its original
snapshot or supplied another frame.

With 64 results sharing 24 live scans, replacing one scan at `d40dec362`
queried the 24 windows for each result. This increased the median time
from 1.74 to 2.61 ms. The graph now checks the affected role once
per new frame and follows its readers through the same index used
for a new revision. A trace of three replacements showed one lookup
per frame instead of 1,536. A regression test counts the lookups and
checks that returning one input to its original version does not
clear a change to another input.

The first update of 64 unopened results also built 64 file labels
for window titles. The Manager now skips this work when the window
does not exist. The workspace still records the change.

A second trace found that sharing an unfiltered display checkpoint
could also start a history on the source. Each subsequent frame was
copied even when no calculation used it. Tests replace the scan
several times, check the set of retained revisions, read the original
array and update from the latest frame. They repeat the sequence
after Save and Open and after Import. A separate test checks that a
first edit can still recover the frame a calculation read. Six delta
save checks covered both roles before and after a scan change and
after the first explicit edit. Reopening preserved the original array,
the current scan and the expected update state in each case.

During an edit the graph still owns the previous result. At
`c43938b69` the workspace could miss the new checkpoint when checking
which program held approval. Revert then stopped even though the
user had approved the required code. The window now retains the new
checkpoint through that check and releases it when the graph takes
over. Reusing a graph checkpoint leaves the graph's history alone.
A mixed Revert test restores one target from its checkpoint and
replays only the other. Without approval it runs no code and leaves
both targets unchanged. An unrelated window with the same code
keeps its original approval state.

With Auto on, live interpolation produced one result for each of
24 pairs of input changes. A burst of three pairs produced only the
last result. The checks compared the full arrays with and without
a filter on both Qt bindings. In 12 save and reopen cycles, a forced
write failure kept the previous generation current and the changes
unsaved. Each retry succeeded. No tracked arrays, jobs or revisions
remained after close.

#### Measurements

The values in each pair are section 75 (`9e9427d35`) and section 76
(`63c149af4`). Both used Python 3.14.3 and offscreen PyQt6 on the same
M1 Pro. The runs used both build orders and reversed the order of
workspace sizes on the return pass.

For a fixed calculation with two paths that join, Refresh visited
five inputs and ran four operations at both sizes. Reading any
unrelated checkpoint would fail the check. With 1,000 and 10,000
entries, Refresh took 0.507 / 0.505 ms and 0.511 / 0.493 ms.
Registering 10,000 entries took 31.4 / 33.8 ms. Registration now
checks the accepted input versions. Checking the followers,
ancestry and input state of one entry took 1.51 / 1.41 µs.

The signed test workspaces use the same 64 averages and DerivativeTool
as in section 75. The averages use either recorded scans or live
inputs from a shared set of 24 windows. The times are medians in
milliseconds, except for the 95th percentile. Visibility measures
Save through its completion callback after showing or hiding one
window.

| Inputs | Size (MB) | First save | Open | Visibility save | 95th percentile of visibility saves | DerivativeTool Refresh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 recorded | 0.85 | 1,053 / 1,041 | 885 / 862 | 3.06 / 2.93 | 3.70 / 3.71 | 2.83 / 2.74 |
| 384 recorded | 2.53 | 1,546 / 1,506 | 1,554 / 1,508 | 3.08 / 3.05 | 4.00 / 4.14 | 2.94 / 2.75 |
| 1,536 recorded | 8.21 | 3,038 / 3,039 | 4,155 / 3,935 | 2.97 / 3.01 | 3.37 / 3.87 | 2.78 / 2.83 |
| 64 live | 0.64 | 1,326 / 1,335 | 936 / 930 | 2.93 / 2.95 | 3.32 / 3.39 | 2.87 / 2.89 |
| 384 live | 0.88 | 1,330 / 1,316 | 965 / 952 | 3.01 / 2.92 | 3.54 / 3.45 | 2.83 / 2.75 |
| 1,536 live | 1.58 | 1,459 / 1,403 | 1,064 / 1,045 | 3.05 / 2.88 | 3.70 / 3.38 | 2.79 / 2.77 |

Each row includes two first saves per build, so those times are
approximate. After warmup each build ran ten opens, 128 visibility
saves and 128 refreshes per row. Across 768 visibility saves per
build, the median was 3.01 / 2.97 ms. The 95th percentile was
3.69 / 3.67 ms. The first change to a scan shared by 64 windows
took 1.90 / 3.38 ms. Section 76 now notifies all affected readers,
including unopened windows. Later frames took 1.63 / 1.65 ms over
192 updates per build. These times include queued work and exclude
recomputing the means. The test checked the status of all 64 readers
after every frame.

A separate check alternated the builds on the same input. With 1,536
live inputs, the first and last scans each supplied 64 results.
The median time for a frame, including queued work, was
1.16 / 1.15 ms and 1.15 / 1.19 ms respectively. The profiler
found 172 checkpoint copies for 172 frames at `0d143d904` and none
at `63c149af4`. With 512 × 512 arrays in a 19.1 MB workspace, the
times were 1.20 / 1.22 ms and 1.20 / 1.25 ms. Both builds kept
27 revisions across 320 frame replacements.

**Large workspace.** I added an embedded 1,200 × 512 × 512 Dask
array of 32-bit floats to the 1,536 live input case. Both files were
1.02 GB. First save took 4.91 and 3.68 s on section 75 and 3.79 and
3.64 s on section 76. Median Open took 1.18 / 1.19 s over six warm
opens each. For these visibility saves I allowed 160 ms for the
plots to settle before starting the timer. With 32 timed saves per
window and build, the small scan took 13.39 / 13.05 ms and the large
volume took 13.03 / 12.60 ms. After 36 saves per workspace, each
file grew by about 0.73 MB. All 27 revision IDs, both arrays and
the status of the 64 live results matched after Open.

On section 76 I also alternated immediate saves with saves after
the same 160 ms pause. Each case included 12 shows and 12 hides
after warmup. For the small scan the medians were 4.98 and
12.56 ms. For the volume they were 4.58 and 10.09 ms. Both timers
started at Save and stopped at the completion callback. The wait
itself was outside the measurement.

#### Full test runs

At `63c149af4`, PyQt6 passed 14,683 tests and skipped 15. PySide6
passed 14,681 and skipped 17 in the 54 CI groups. I compared the
results with a separate collection. Each of the 14,698 tests had
exactly one outcome on PySide6. All 73 GitHub checks passed.

Two earlier PySide6 runs on this commit stopped in native code on
macOS. One worker crashed when adding a cursor in the clipboard test.
The other crashed when painting a curve during a GoldTool save.
Both used PySide6 6.12.0, the offscreen platform and four workers.
The cause is unresolved. All 95 clipboard tests passed together.
The four clipboard cases passed 16 times each. The affected GoldTool
case passed 16 times. A single Manager completed 16 cycles of both
workflows on each build. Closing the tools released every tracked
window and revision. I made no changes to Qt cleanup for these crashes.

### 77. Accepted results and window layout

At `4fc4afd49`, Rename can clear a pending update. Refresh through a
selection can leave the graph comparing its previous input. After Reset,
the Manager then shows a filtered result as current. A connected output
can also reject Transpose because the Manager tries to replace its source.

**Rule.** The graph records the inputs a calculation actually used.
Only a successful calculation can accept new input versions and complete
its request. Withdrawing a request or returning to the accepted inputs
can remove the corresponding reason for an update. Reading a checkpoint,
opening an editor or changing a layout does none of these.

1. **Regression tests first.** Use released workspaces and Manager
   actions. Check the complete arrays after Rename and downstream Refresh,
   then after Filter, downstream Refresh and Reset. Include Auto and
   Save and Open. Transpose a released tool output and a linked scan.
   Open an unchanged editor. Restore a missing dimension before and after
   a first read. Count the frames a watched variable keeps.
2. **Accept results in the graph.** Use the existing publication for
   calculation results, checkpoint observations and view changes. Record
   the exact selected operands, including unnamed image inputs, during
   evaluation. A direct update and one requested through a descendant
   must commit the same versions. Remove input repairs from the installer.
3. **Derive update decisions once.** Reconcile changed inputs, requests
   and availability through the graph's existing follower index. Use
   that decision for the badge, Update Now, Refresh and Auto. Include
   readers that have supplied only snapshot tokens. Remove independent
   Manager decisions and recursive propagation. Keep Qt scheduling and
   callbacks at the host boundary.
4. **Edit the layout of the accepted result.** Keep the source binding,
   applied inputs, pending recipe, requests, Auto and filter. Record
   public name and axis changes for downstream readers, history, replay
   and copied Python. Use one reversible installation for linked windows
   and Undo. Retain the guard against a destructive data replacement.
   Keep untracked lazy scans lazy. Prove these rules with a selection,
   DerivativeTool and both MeshTool outputs before continuing.
5. **Restore without accepting a calculation.** Keep the saved identity
   when an editor opens. Preserve the recorded arrays and live links of
   released outputs whose original settings are unknown. Use the next
   successful calculation to bind an executable recipe. Restore the graph
   after resolving input identities, including on Import and Duplicate.
6. **Separate acquisition from history.** Keep the current watched
   frame, inputs retained by calculations and deliberate history. An
   unused frame must not retain its predecessor. Check this before and
   after the first reader, edits and Save and Open.
7. **Verify the boundary.** Exercise failed and superseded publications,
   joins, missing inputs, partial figure refresh, closed windows and
   worker completion. Check both Qt bindings. Compare with `4fc4afd49`
   using 64, 384 and 1,536 recorded and live inputs. A visibility save
   must write only the changed window. A new scan must check only its
   affected readers. Status queries must not load arrays or approve code.

#### Results

At `4fc4afd49`, the new tests reproduced a lost update on Rename, the
rejected Transpose, incorrect data after Reset, a false update on opening
an editor, failed recovery when a dimension returned and retained scan
frames. The tests compare the arrays as well as the update state.

The graph now accepts the versions read by a successful calculation.
This includes a selection evaluated while updating a later result.
A checkpoint read can give the same input a revision ID. It cannot
complete the update. The graph checks affected readers after it installs
all bindings and before it notifies the Manager. The Manager schedules
Qt work and refreshes the affected rows.

Rename and Transpose use the accepted source and filtered arrays.
They keep the next calculation and any request to update. A linked
change and its Undo each use one reversible installation. A released
tool output retains its saved values until a calculation supplies a
recipe. Code for export cannot take over the live input.

CI exposed an edit that required a new selection input for a scalar
assignment. The graph now applies that edit to the accepted image.
The tests edit the same coordinate twice, revert it, save, reopen
and refresh. The writer rebuilds the coordinate links when an edit
changes them. The reader still checks those links.

Opening an unchanged editor preserves its saved binding. Watched scans
keep the current frame, inputs used by calculations and deliberate
history. The tests check retention before workspace cleanup and after
Open.

#### Checks

At `b0110eb76`, all 73 GitHub checks passed. Ruff, mypy and the test
partition check passed locally. Each local run covered all 14,736 test
IDs once. PyQt6 passed 14,721 and skipped 15. PySide6 passed 14,719
and skipped 17.

Additional local probes used an independent model to check 800,000
input states across 200 graphs. The probe rolled back 1,990 reads.
All 22,976 notifications saw the final update state. On each Qt
binding, six sequences of 64 Manager actions checked both the selection
and a result that used it. The sequences included 36 saves followed
by Open. Nine more cases combined a filter on the parent with another
on the selection, including Undo, Auto and Open.

#### Measurements

Each pair compares section 76 (`4fc4afd49`) with section 77
(`b0110eb76`). The same M1 Pro ran both builds with Python 3.14.3
and offscreen PyQt6. The return pass reversed the order of builds and
workspace sizes. Each signed workspace contained 64 averages and a
DerivativeTool. Each average used 1, 6 or 24 recorded or live inputs.

Times are medians in milliseconds, except for the 95th percentile.
Each row includes two full saves, ten warm opens and 128 refreshes
per build. The first visibility save follows opening the saved editor.
The repeated times cover 128 saves after warmup. Visibility measurements
start at Save and stop at the completion callback.

| Inputs | MB | Full save | Open | First visibility save | Repeated visibility save | 95th percentile | Refresh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 recorded | 0.84 | 1,108 / 1,095 | 969 / 951 | 59.5 / 36.9 | 3.35 / 3.21 | 4.12 / 3.94 | 3.23 / 3.26 |
| 384 recorded | 2.45 | 1,601 / 1,521 | 1,667 / 1,612 | 105.6 / 36.6 | 3.37 / 3.25 | 4.20 / 3.75 | 3.23 / 3.17 |
| 1,536 recorded | 7.90 | 3,200 / 3,126 | 4,355 / 4,183 | 254.3 / 44.1 | 3.67 / 3.44 | 4.42 / 4.21 | 3.19 / 3.17 |
| 64 live | 0.64 | 1,404 / 1,392 | 1,002 / 1,012 | 54.7 / 36.5 | 3.45 / 3.24 | 4.04 / 3.92 | 3.21 / 3.17 |
| 384 live | 0.88 | 1,391 / 1,402 | 1,035 / 1,049 | 59.4 / 36.1 | 3.27 / 3.32 | 3.96 / 3.98 | 3.13 / 3.20 |
| 1,536 live | 1.58 | 1,486 / 1,517 | 1,129 / 1,163 | 72.3 / 38.0 | 3.27 / 3.86 | 3.97 / 4.71 | 3.13 / 3.38 |

All 12 first visibility saves used a full snapshot on section 76.
Section 77 captured only the changed window from the first save
onward. The revision IDs stayed the same. Across 768 repeated saves
per build the median was 3.39 / 3.36 ms and the 95th percentile was
4.14 / 4.21 ms.

The 1,536 live input case took longer on section 77 in separate runs.
I repeated it by alternating builds on copies of the same signed file.
For 384 repeated saves per build, the median was 3.20 / 3.19 ms with
the editor loaded and 3.16 / 3.18 ms with it unopened. A second check
measured the save stages. With the editor loaded, the store took
2.18 / 2.18 ms of the total 3.74 / 3.72 ms. Neither build read the
metadata body, checked every object or requested window inputs during
those repeated saves. The first save can still verify the metadata body.

**Live inputs.** A change to the first of 24 scans took 1.83 / 1.68 ms
and a change to the last took 1.86 / 1.71 ms in the alternating runs.
Each scan supplied 64 results. These times include queued work and
exclude recomputing the averages. The check read the update status of
every result after each frame. Across the six workspace sizes, a watched
frame took 9.83 / 9.72 ms and DerivativeTool Refresh took 3.18 / 3.22 ms.

**Large workspace.** Adding a 1,200 × 512 × 512 Dask array of 32-bit
floats to the 1,536 live input case produced a 1.02 GB file. The two
full saves took 5.61 and 4.11 s on section 76 and 4.16 and 4.22 s on
section 77. Four warm opens per build took a median 1.31 / 1.28 s.

Immediate visibility saves took 3.87 / 4.00 ms for the small scan and
4.03 / 4.19 ms for the volume. Starting the timer after 160 ms for
the plots to settle gave 9.04 / 8.40 ms and 8.25 / 8.34 ms. Each
measurement used 28 saves per build. After 64 saves each file grew by
0.73 MB. Open preserved the signature, all 27 revisions and the status
of all 64 results. Both arrays matched the originals in full.

**Graph costs.** Refresh of two branches that join visited five inputs
and ran four operations at both sizes. Across 1,024 timed updates per
build and size, the median was 0.521 / 0.520 ms with 1,000 graph
entries and 0.513 / 0.512 ms with 10,000. Registering 10,000 entries
took 36.7 / 38.3 ms and retained 3.58 / 3.66 MB. Checking followers,
ancestry and input state for one entry took 1.44 / 1.21 µs.

### 78. Graph ownership and editable ImageTool history

At `14127dd00`, a window can still change its dependencies, backing or
history according to whether a reader has opened it. The Manager also
uses its list of dialogs to decide which calculations the user can edit.

**Rule.** The graph can identify the inputs that produced a result, the
inputs an update would use, and the calculation an edit would change
before opening a window. A reader supplies values for a known source.
Only an explicit command can change its binding. Qt collects user choices,
supplies adapters, schedules work and installs accepted results.

1. **Regression tests first.** Send a new watched frame and a replacement
   after setting photon energy, renaming, transposing and changing chunks.
   Replace a connected child. Undo a linked transpose from either end
   after an automatic update. Change storage on a pending released selection.
   Count offscreen Dask reads. Exercise status actions. Count retained
   corrected frames. Execute copied Python before and after a new watched
   frame. Rename a hidden source before first use. Repeat Transpose and
   Undo 100 times. Check the arrays, graph inputs and available actions.
2. **Register inputs once.** Keep declared roles and accepted versions
   through the first read. Resolve released selections, tools, programs
   and files during attachment or import. Use the same follower index
   for hidden and open sources. Remove Manager discovery of live links
   from window placement, history text and the presence of an editor.
   A tool must follow a live input directly. Reject a hidden live link
   during registration or restore. A closed file can still supply an
   earlier step. Show a pending file as the next source until Reload
   accepts it as the recorded input.
3. **Publish changes through the graph.** Distinguish a new scan, a
   connected override, a deliberate detach, a view edit and a successful
   calculation. Apply current metadata corrections once to each new
   frame. Release unused frames. Keep pending edits and automatic update
   choices. Keep a linked edit and its inverse atomic through redraw.
4. **Separate layout from analysis.** Compose public name and axis changes.
   Keep the exact order consumed by an earlier calculation. Preserve
   logical chunking independently of deferred workspace reads and HDF5
   storage. Use the same policy for Open, Reload and derived results.
   Compare hidden and shown parents, explicit chunks and in-memory data.
   Keep large lazy inputs lazy.
5. **Make every calculation editable.** Use one title and editor for
   equivalent operations. Use the existing dialog or edit the step's
   Python with its recorded inputs bound. Match exact native edits with
   the operation catalog. Run user Python through the existing approval
   and isolation path. Check every visible calculation starting from
   publishable operations. Include missing values, negation, clipping,
   arithmetic, reductions, multiple inputs and grouped edits.
6. **Simplify the Qt inspector.** Show the source, current state and local
   steps. Expand recorded inputs on demand. Use normal text, brief settings
   and a visible edit action. Show storage with Size in Details. Keep
   dimension names and lengths in the array summary.
   Use the graph's plan for badges, menus and automatic updates. Update
   uses loaded inputs. Reload from disk requires a file. Remove the
   separate next-input box, revision prefixes and synthetic routing rows.
7. **Prove the boundary.** Start with a watched scan, a released selection
   and a linked result. Use a small synthetic branch with a shared earlier
   view, denoising, a Gaussian filter, curvature and a clipped negative.
   Repeat the contract with files, console inputs, tools, multiple outputs,
   figures and extensions. Check rollback, superseded workers, closed
   inputs, Save, Open, Import, Duplicate and recovery. Test both Qt
   bindings. Compare with section 77 at 64, 384 and 1,536 recorded and
   live inputs and with a large lazy volume. Keep visibility saves local
   and avoid reading arrays or checking code when inspecting status.

### 79. Graph ownership at publication

At `5fd9d1ae8`, a transpose after Duplicate can reconnect a copied slice
to its original parent while Auto still follows the copy. An integer file
with acquisition settings can replay with a different dtype from the one
first displayed. Both errors can produce incorrect results marked current.

**Rule.** The accepted revision identifies the exact operands of the
displayed result. The entry defines the next update. The graph derives
the reverse index from the final staged bindings before installation.
A layout command cannot change those bindings or accept a calculation.
The Manager collects choices, supplies values and installs accepted changes.

1. **Regression tests first.** Duplicate a transposed slice, change the
   copied parent's photon energy from 20 to 35 eV and check Update and
   Auto. Edit an integer scan's acquisition settings and multiply 2,000
   by 100. Copy and paste arithmetic with Python between the steps.
   Run copied code after renaming a watched input. Replace a transposed
   image with a volume. Distinguish recorded A − B from pending A − C.
   Check visible history after a new frame and reopen. Count reads when
   renaming a hidden lazy array.
2. **Derive dependencies once.** Remove caller-supplied edge maps from
   publication, Duplicate and restore. Resolve staged declarations, tool
   inputs, outputs, recipes and checkpoints together. Check changed edges
   for cycles before installation. Query recorded operands independently
   of pending bindings. Preserve slot order, repeated operands and roles.
3. **Record operation purpose.** Compose adjacent GUI changes from the
   actual branch. Remove the layout cache's recipe. Distinguish calculations,
   acquisition corrections, layout and storage at creation. Preserve
   compatible named axes across frames. Keep explicit Python operations
   editable and strict. Check filtered Undo and bounded view history.
   Before proceeding, verify the copied branch through Update, Auto, Save,
   Open and Import. Reject an inconsistent batch before exposing changes.
4. **Admit each source once.** Normalize the selected array before applying
   acquisition settings. Retain its original metadata, name and conversion
   facts for replay and code generation. Keep live kernel connections
   session-local. Apply the same frame rules before and after the first
   read. Keep deferred data lazy.
5. **Resolve selections once.** Use the recorded applications, including
   intermediate layout changes, for selected Python and clipboard steps.
   Preserve all selected calculations or explain why copying failed.
   Require approval and isolation for pasted user code.
6. **Install only what changed.** Update labels and graph identities on
   Rename without opening hidden windows, reading pixels or redrawing the
   image. Keep the existing atomic installation and rollback mechanism.

Exercise the same contracts with files, watched and console inputs,
linked windows, tools with multiple outputs, figures, extensions, closed
sources, recovery, cancelled approval and superseded work. Execute generated
Python. Test both Qt bindings. Compare visibility-only saves with
`5fd9d1ae8` at 64, 384 and 1,536 recorded and live inputs. Keep graph
work local to changed entries. Preserve section 60's display saves and
section 71's execution policy.

#### Publication checks

Regression tests reproduced all eight cases on `5fd9d1ae8`. The graph now
derives subscriptions from the proposed entries and declarations. It
checks the complete batch before installation. If the graph changes during
installation, it checks the bindings again while it can still roll back.
Save, Open, Import and Duplicate retain the recorded input slots and
roles, including repeated inputs. A manual override can display a new
scan without changing the inputs for the next Update.

- The copied slice follows its own parent at 35 eV through Update and
  Auto. The original stays at 20 eV. In the integer scan test, multiplying
  2,000 by 100 gives 200,000 in the window, on replay and in copied code.
  Reload converts the angles on the new grid before filtering.
- Copy Steps includes intervening Python. Paste requires approval to
  run it. Copied code uses a watched variable only when it still identifies
  the recorded scan. Rename reads no pixels in a hidden image.
- The graph combines adjacent layout changes and preserves explicit
  calculations. After 32 cycles of Transpose and manual replacement the
  test graph retained five revisions, down from 563 during development.
  Undo restores a filtered revision if a reader still holds it. Reverting
  a transpose restores the original axis order as well as the history.

A separate check ran 18,000 actions on 100 generated graphs, including
200 branch copies, 500 document round trips and 5,108 updates. It checked
the recorded and next inputs and the subscriptions for each role. It
compared current values with independent NumPy calculations. All
343,860 entry checks passed.

The focused suite passed 1,014 cases under each Qt binding. An additional
check compared the next inputs of each changed window with its actual
subscriptions immediately after publication. All 17,495 publications
per binding agreed.

#### Workspace timings

Each pair gives times in milliseconds before (`5fd9d1ae8`) and after
(`a94c3ab87`) section 79 on an M1 Pro with Python 3.14 and PyQt6.
Each row uses 64 derived windows with one, six or 24 inputs per window.
Recorded inputs have separate saved arrays. Live inputs share up to 24
source windows. Size is the median new file size in MB.

The benchmark reversed the build order in the second set of runs.
Each build had four runs per case. Each run saved a new file, opened
it twice, then alternated Show and Hide. The columns give
medians for each action and the 95th percentile for visibility saves.
Each visibility result uses 112 samples per build and case after four
warmup saves per run.

| Inputs | MB | Full save | First open | Reopen | Visibility | Visibility p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recorded, 64 | 0.84 | 1,185 / 1,294 | 1,980 / 2,248 | 998 / 1,124 | 3.90 / 4.32 | 4.50 / 12.50 |
| Recorded, 384 | 2.47 | 1,907 / 1,803 | 3,339 / 2,742 | 1,752 / 1,864 | 4.21 / 4.46 | 8.10 / 5.94 |
| Recorded, 1,536 | 7.97 | 3,905 / 3,529 | 5,624 / 5,550 | 4,685 / 4,556 | 4.65 / 4.19 | 9.80 / 5.76 |
| Live, 64 | 0.64 | 1,600 / 1,589 | 3,088 / 2,802 | 1,288 / 1,186 | 4.51 / 4.42 | 9.06 / 7.70 |
| Live, 384 | 0.88 | 1,618 / 1,529 | 2,728 / 2,634 | 1,187 / 1,269 | 4.45 / 4.04 | 5.95 / 18.14 |
| Live, 1,536 | 1.58 | 1,714 / 1,728 | 2,953 / 2,773 | 1,438 / 1,371 | 4.80 / 4.23 | 10.38 / 5.45 |

All visibility saves in these cases used the incremental path. The final
visibility in the file matched the window in every run. With 384 live
inputs, the four runs on section 79 gave visibility medians of 10.10,
4.12, 3.78 and 3.73 ms. Open and watched updates also took longer on
the first run.

In a 3.70 GB workspace with 54 windows, the first save after Open still
checked embedded figure data. It took 3.17 and 3.03 s on fresh copies.
After that check the Manager can reuse historical figure data. All 34
subsequent visibility saves used the incremental path, up from zero.
The median fell from 1,471 to 4.81 ms and the new 95th percentile was
15.63 ms. Median Open times were 1.47 and 1.48 s.

#### Update costs

Refreshing a four-operation branch in graphs with 1,000 and 10,000
entries took 0.54 / 0.57 ms and 0.52 / 0.56 ms respectively. These
are the medians of two runs of 512 timed updates each. The graph
visited five inputs and evaluated four operations in both sizes. No
unrelated checkpoint was opened. Registering 10,000 entries took
38.8 / 44.1 ms. Retained memory differed by 232 bytes.

With 64 stale readers, replacing the source 60 times required 240
Manager row lookups, down from 7,800. The live benchmark published
one result per Auto burst with at most one pending update. In 12
save, reopen, failure and retry cycles, no tracked array, job or
revision remained after close.

### 80. Graph ownership from request to installation

At `2bd47e622` a consistent publication can still describe the wrong
calculation. Paste can discard an input role before submission. ImageTool
can convert the result after a dependent calculation has already read it.
Reload and editing still have a second way to choose and evaluate inputs.

**Rule.** The Manager collects explicit user choices, supplies resources,
requests approval and installs the graph's accepted values. The native
graph owns each calculation from the request through publication. Changing
a window's placement, visibility or cached description cannot change the
calculation. Keep the existing evaluation, publication and rollback paths.

1. **Regression tests first.** Reproduce all seven cases before changing
   production code. Compare with independent numerical results and execute
   copied Python in the user's namespace.
   - Paste A − B on a filtered result. Expect −1 instead of 119. Follow
     the target's original inputs through Update, Auto and reopen. Check
     nested expressions, repeated operands and both roles.
   - Reload a float32 file with int16 data. Multiply 2,001 by 100 and
     expect 200,100. Edit code to return a mask and add the two published
     masks. Check the dtype and values within the same update and on replay.
   - Promote a native slice, a selection supplied by an extension and a
     callback output. Close the parent, Save As, Open and Import.
   - Use a watched scan in Figure Composer and as a second Paste input
     before and after its first calculation.
   - Change dimensions after a GUI transpose. Update, Auto, Reload and
     watched frames must keep compatible filters and allow further edits.
   - Write a filtered scan back to the notebook. Copy Full Code must
     reproduce the displayed data with one application of the filter.
   - Count Dask tasks on successive unread frames, first capture and
     subsequent updates with automatic computation disabled.
2. **Bind requests in the graph.** Use selected operations, entries and
   explicit choices. Resolve ordered slots and replace the primary operand
   with the same role of the destination. Keep its ancestry and the live or
   recorded auxiliary operands. Use the same selection of applications for
   Python and the clipboard. Reuse portable recorded history between
   Managers. Traverse shared steps once and preserve each operand occurrence.
   Keep recorded inputs distinct from the next bindings. Remove special
   Paste dispatch and reconstruction of native calculations from scripts.
   Prove arithmetic, Shift, Interpolate, Concatenate and approved Python in
   a mixed workflow before proceeding.
3. **Prepare ImageTool values in the graph.** At each image boundary,
   including a result consumed in the same evaluation, keep float32 and
   float64 and convert other supported image dtypes to float64. Record the
   conversion for this revision. Reconsider it on each new result. Leave
   intermediate expressions, indices, masks and reports in their native
   dtype. Remove compensating console, frame and viewer conversions. Apply
   compatible GUI layout and chunk choices by dimension name. Reconcile
   filter input order once. Keep explicit calculations strict. Preserve the
   accepted result on failure or cancellation.
4. **Own source identity and lifetime.** Declare inputs before the first
   read. Store complete live declarations in the graph document. Use the
   same graph decision for the Promote prompt and publication. Preserve
   native inputs and Auto. Detach external selections and callback outputs
   with their recorded inputs and remove subscriptions. Restore and remap
   graph records independently of tree placement. Use a watched variable
   only for its exact incoming frame. Revoke that association before
   write-back. Preserve two-way updates, polling and IPython. Keep unread
   frames lazy and freeze mutable inputs when retaining historical values.
5. **Delete competing paths.** Remove Manager recipe construction, native
   input planning and evaluation, native replacement by an array and a
   script, window-derived dependencies and synthetic watch scripts. Keep
   explicit admission of external data, authored Python, callback results
   and supported released workspaces. Retain section 71's execution policy.
   Remove superseded development formats. Reduce production complexity.
6. **Enforce the boundary.** Audit commands forward to publication and
   writers backward to their callers. Guard imports and exercise actual
   actions with obsolete Manager information missing or contradictory.
   Extend the operation and built-in tool checks. Adding an ordinary
   multi-input operation must require no Manager calculation, Paste, replay,
   dependency, persistence or export changes. Validate ordered operands,
   subscriptions, numerical values, dtype, coordinates, generated Python,
   history edits, linked windows, tool outputs, Duplicate, Open, Import,
   recovery, cancellation and late workers under both Qt bindings.
7. **Measure and review.** Compare with `2bd47e622` at 64, 384 and 1,536
   recorded and live inputs. Preserve section 60's incremental display
   saves (about 4–5 ms median here), five visits and four evaluations for a
   four-operation branch at 1,000 and 10,000 entries, no hidden Rename
   reads and at most one pending Auto update per burst. Avoid extra array
   scans, processes and workspace traversals. Review the final diff and
   evidence independently before recommending merge.

#### Implementation and verification

The plan landed in `78cb4dba7`. The tests in `0e4a37d72` reproduced the
seven failures on `2bd47e622` before the first production change.

- **Copy and Paste** use the same selection of operations. The graph
  identifies each use by its input path and position. It evaluates
  shared steps once. Two uses of one array can have different sources
  or roles. Paste requests approval only for programs it will run.
  Changing an input during review invalidates the plan. A mixed test
  runs copied Python for arithmetic, Shift, Interpolate, Concatenate
  and approved Python. It pastes the steps, reopens the workspace and
  changes the offsets.
- **ImageTool** and dependent calculations receive the same image values.
  The graph records the conversion for replay and copied Python,
  including when it reuses a preview. After Reload, 2,001 × 100 gave
  200,100. Adding two published masks gave 2. An intermediate mask
  stayed Boolean. New frames keep compatible filters and discard
  obsolete axis orders from the viewer.
- **Promote** uses one graph decision for the prompt and the change.
  The graph records inputs before the first read. A native slice retains
  its inputs and Auto. External selections and callback outputs keep
  their recorded data when detached. Open retains the saved identities.
  Import remaps them, including references to closed windows. Open Input
  keeps the native selection editable and uses the saved values when
  available.
- **Watch** associates the notebook variable with one incoming frame.
  Writing back revokes that reference. Two unread Dask frames ran no
  tasks. The first capture ran 65 and the second read ran none. The
  graph freezes a new frame once when a reader needs to retain it.
- The **Manager** supplies resources, asks for approval and installs
  the accepted values. The graph plans calculations, edits, metadata
  changes and reloads. A test operation takes three ordered inputs
  including two roles of one file. Copy, Paste, Duplicate, Update,
  Open and Import work without adding a branch for the operation in
  the Manager.

At `5e12e7996`, 1,218 graph and provenance cases passed. A separate
set of 414 cases passed under each Qt binding, including the clipboard
and released workspace suites. An additional check permuted the selected
rows in 192 cases with shared and separate scans, both input roles and
float32 and float64 data. It compared executed Python, Paste,
subscriptions and Update across 384 document round trips. Another
32 cases used portable file inputs in a different graph.

The final review found that Edit File Load could lose the recorded owner
after the user chose another interpolation grid for the next Update.
The test in `1f4abdfc3` reproduced it. At `820734009` the graph follows
the recorded inputs to the owner. Editing that file leaves the current
interpolation intact and Update still uses the new grid. All 76 file and
editor cases passed under PyQt6 and PySide6. Ruff, mypy on `src` and
`scripts`, and the test partition check passed. All 73 remote checks
passed on that commit, including 92.87% patch coverage.

Workspaces through schema 7 and clipboard versions 1–3 retain their
readers. Clipboard version 4 carries selected applications. Development
schema 8 stores complete input declarations in place of selection versions.
Workspaces with the earlier development record require separate conversion.

Compared with `2bd47e622`, production code shrank by 147 lines overall.
The graph module grew by 2,738 lines as calculation decisions moved out
of the Manager. Its size remains a maintenance cost.

#### Workspace timings

Each pair compares `2bd47e622` / `820734009`. Both ran on an M1 Pro
with 16 GB of memory, Python 3.14.3 and PyQt6 offscreen. Use the
[benchmark setup](../../scripts/benchmarks/provenance/README.md)
with an archive for each build. Copy only `display.py` from the new
build to the old one. In each archive, run
`python -P -m scripts.benchmarks.provenance.display recorded 24`.
Use both `recorded` and `live` with widths 1, 6 and 24.
Each signed workspace contains 64 Python results. Recorded inputs
have separate arrays. Live inputs share source windows. The window
setup and inputs differ from the measurements in section 79.

Each case used four fresh processes per build and reversed the order for
two trials. Each run measured Save As, Open, Reopen and 32 saves after
alternating Show and Hide. All runs here used the final code. An earlier
comparison overlapped local tests and is excluded. Visibility measures
Save through completion. GUI measures the time to return control to
the event loop. Both use 112 saves after four warmup saves per process.
Times are medians in ms except the 95th percentile (p95). File sizes
are in MB.

| Inputs | MB | Save As | Open | Reopen | Visibility | p95 | GUI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recorded, 64 | 0.97 / 0.97 | 200 / 202 | 12,219 / 13,278 | 11,804 / 12,692 | 4.44 / 4.46 | 7.49 / 6.48 | 0.91 / 0.89 |
| Recorded, 384 | 4.11 / 4.11 | 686 / 730 | 12,049 / 17,831 | 11,671 / 14,947 | 4.45 / 7.27 | 18.43 / 38.51 | 0.91 / 1.14 |
| Recorded, 1,536 | 13.71 / 13.71 | 2,387 / 2,205 | 15,188 / 12,165 | 14,403 / 17,704 | 7.42 / 6.52 | 19.21 / 18.11 | 1.28 / 1.12 |
| Live, 64 | 0.48 / 0.51 | 125 / 143 | 11,868 / 12,637 | 11,970 / 11,677 | 3.89 / 4.50 | 4.99 / 9.18 | 0.78 / 0.87 |
| Live, 384 | 0.79 / 0.88 | 173 / 153 | 12,764 / 12,449 | 12,329 / 12,450 | 4.40 / 4.59 | 13.31 / 16.94 | 0.88 / 0.92 |
| Live, 1,536 | 1.71 / 2.08 | 509 / 568 | 32,930 / 25,974 | 23,171 / 24,241 | 6.72 / 5.18 | 41.03 / 48.45 | 1.16 / 1.05 |

All 768 visibility saves per build used the incremental path, including
the warmup saves. The final visibility and data matched the window.
System load varied. For example, at 384 recorded inputs the section 80
medians were 16.71, 10.66, 5.26 and 4.37 ms. The four runs on the
previous build gave 12.06, 4.14, 4.21 and 4.40 ms.

#### Paired visibility saves

To compare the builds under similar loads, keep one process per build
open. In each process run the same probe with 132 saves. Pause before
each Save and let one process finish before the other starts. Alternate
which process saves first. Repeat with fresh processes in reverse order.
Exclude four warmup saves per process. Each row uses 256 pairs.

All values are in ms. CPU measures process time from submission through
completion. For the last two columns, subtract the previous build's time
from the section 80 time in each pair, then take the median. A positive
value means that section 80 took longer.

| Case | Visibility | p95 | GUI | CPU | Paired wall change | Paired CPU change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recorded, 64 | 5.10 / 5.04 | 6.85 / 6.68 | 0.94 / 0.87 | 4.89 / 4.81 | -0.11 | +0.14 |
| Recorded, 384 | 5.05 / 5.18 | 6.21 / 6.39 | 0.88 / 0.89 | 4.85 / 4.81 | +0.62 | -0.40 |
| Recorded, 1,536 | 5.51 / 5.56 | 7.10 / 7.23 | 0.97 / 0.96 | 5.13 / 5.23 | +0.79 | -0.05 |
| Live, 64 | 4.90 / 4.98 | 6.68 / 6.43 | 0.85 / 0.95 | 4.64 / 4.77 | -0.47 | -0.45 |
| Live, 384 | 5.62 / 5.62 | 7.55 / 8.05 | 0.98 / 1.00 | 5.32 / 5.35 | +0.65 | +0.37 |
| Live, 1,536 | 5.77 / 5.69 | 9.41 / 9.84 | 1.00 / 1.02 | 5.37 / 5.36 | -0.15 | +0.07 |
| 54 entries, 3.70 GB | 6.07 / 6.07 | 7.05 / 6.94 | 1.38 / 1.35 | 5.76 / 5.71 | +0.08 | +0.02 |

With 1,536 recorded inputs, section 80 took longer in 131 of 256 pairs.
The middle half of the changes ranged from −1.95 to +1.90 ms. The mean
change was +0.04 ms. With 1,536 live inputs, section 80 took longer in
124 pairs. The mean change was −0.51 ms. These results support the same
incremental save cost within the variation of this test. They do not
establish a time limit for an individual save.

Complete live declarations increase the size of the initial workspace.
With 1,536 live inputs, the file also grew by 0.76 / 1.10 MB during the
first four saves as the store established independent recovery copies.
After warmup, each synthetic file ended one byte smaller, and the
3.70 GB files ended at the same size. Every file had zero net growth
over its last 64 saves.

For the largest synthetic cases, repeat the test with one Manager
running at a time and `--saves 100`. Each build ran once per case.
Start with the previous build for recorded inputs and section 80 for
live inputs. These times in ms use 96 saves per build after warmup.

| Inputs | Save As | Open | Reopen | Visibility | p95 | GUI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recorded, 1,536 | 2,082 / 2,028 | 13,097 / 11,566 | 11,635 / 10,835 | 3.84 / 3.56 | 4.29 / 4.21 | 0.76 / 0.70 |
| Live, 1,536 | 278 / 294 | 16,109 / 16,365 | 15,158 / 15,569 | 3.45 / 3.75 | 4.24 / 4.87 | 0.67 / 0.74 |

The 3.70 GB workspace has 54 entries. Each run used a fresh copy. For
section 80 the benchmark converted the input declarations on a private
copy of the earlier development file. The probe checked the signature
and blocked stored Python. No code from the workspace ran. An older
1.03 GB file had no readable generation on either build and is excluded.

In four runs per build under varying load, median Open took 2.66 / 3.97 s
and the first Save took 5.21 / 5.24 s. The next 68 saves per build took
6.50 / 10.56 ms with p95 of 16.06 / 26.53 ms. In the paired check, Open
took 2.09 and 1.94 s before section 80 and 2.09 and 1.98 s after it.
The first Save still checked embedded figure data. It took 4.86 and
3.02 s before and 3.24 and 2.84 s after. Only this first Save used the
full path. The paired table gives the results after warmup.

#### Graph cost and live updates

For `graph`, change the refresh loop from 17 to 513 iterations. The
first refresh counts the work. Time the remaining 512 refreshes. Both
builds visited five inputs and evaluated four operations per update.
The two branches shared their parent. Neither build opened an unrelated
dataset. Two runs gave these median refresh times in ms.

| Entries | Before | Section 80 | Retained bytes before / after |
| ---: | ---: | ---: | ---: |
| 1,000 | 0.62, 0.57 | 0.67, 0.59 | 388,992 / 369,345 |
| 10,000 | 0.60, 0.65 | 0.64, 0.69 | 3,738,448 / 3,538,801 |

The probe starts with 24 integers. Section 80 now converts the first
image to float64. A separate comparison at 1,000 entries varied dtype
and reversed the order of the builds. Median CPU time on the calling
thread over four runs was 0.603 / 0.614 ms for int64, 0.606 / 0.605 ms
for float64 and 0.578 / 0.616 ms for float32. Disabling conversion in
a disposable control gave 0.589 ms for int64 and left the output in
the wrong dtype. This test measures a small, fixed branch. It does not
bound the cost of converting an arbitrary image.

Run `live` four times with the build order reversed twice. Values below
are for pre-redesign main (`9b62b1e34`) / `2bd47e622` / `820734009`.
The probe grows both inputs over 24 measured pairs. It checks the result
after each pair or once at the end. The columns show median throughput
and the median of each timing statistic over the four runs. Worst is
the longest observed cursor gap. All times are in ms.

| Update | Pairs/s | Time per pair | Cursor gap | Gap p95 | Worst |
| --- | ---: | ---: | ---: | ---: | ---: |
| End | 11.8 / 20.7 / 24.3 | 77.4 / 48.4 / 41.6 | 48.7 / 38.8 / 37.4 | 133.0 / 48.9 / 41.6 | 205.6 / 70.9 / 149.0 |
| Each pair | 7.5 / 13.9 / 16.4 | 122.2 / 71.0 / 60.1 | 81.7 / 58.5 / 54.7 | 152.1 / 77.2 / 61.5 | 601.2 / 153.9 / 156.2 |
| Auto | – / 14.3 / 15.2 | – / 69.5 / 66.1 | – / 24.9 / 19.8 | – / 61.7 / 54.2 | – / 296.4 / 285.4 |
| End, filtered | 12.4 / 19.3 / 18.1 | 77.8 / 43.3 / 47.4 | 41.0 / 37.9 / 39.1 | 106.0 / 63.2 / 53.7 | 320.3 / 297.4 / 222.4 |
| Each pair, filtered | 8.9 / 13.5 / 15.5 | 112.3 / 70.0 / 64.0 | 74.5 / 55.8 / 57.8 | 136.3 / 85.8 / 65.7 | 236.5 / 174.3 / 229.6 |
| Auto, filtered | – / 14.2 / 15.2 | – / 69.0 / 65.3 | – / 37.0 / 18.3 | – / 56.8 / 54.2 | – / 341.9 / 231.0 |

With and without a filter, Auto queued at most one update and published
one result per burst of three pairs. With 64 stale readers, replacing
one scan 60 times required 360 row lookups on both builds. None of
those lookups visited a stale reader. Renaming a hidden window
read no signal values.

#### Arrays and resource use

Use the same three builds in the same order.

- `arrays` measured a 64 MiB scan and a sparse 32 GiB scan. Main read
  all 16 signal chunks in the small scan at capture. The probe stopped
  its larger run at the first unrelated read. Both PR builds read zero
  signal chunks at capture or metadata inspection and four for one
  plane. On the large scan, reading the plane took 10.97 / 10.94 ms and
  rendering it took 7.67 / 8.18 ms on the two PR builds.
- `persistence` ran twice with six measured cycles and twice with
  `--cycles 12 --footprint`. Each process first completed one warmup
  cycle. The median Save, Reopen, Refresh and retry times in ms were
  113 / 112 / 114, 322 / 329 / 330, 17.4 / 10.3 / 10.9 and
  33.3 / 32.5 / 33.4. Each compacted file kept four payloads and was
  about 2.34 MB. The probe tracked 8 / 4 / 4 unique signal buffers.
  No tracked arrays, jobs or cached revisions remained after close
  in any of the 36 cycles per build.
- Maximum resident memory was 512 / 539 / 509 MiB. The median after
  close was 465 / 462 / 446 MiB and median handle counts were
  37 / 36 / 36. In the two longer runs the section 80 process used
  405 and 395 MiB of physical memory after warmup and 405 and 391 MiB
  after the last close.
- `extensions` checked validation, one cold call and 25 warm calls
  in two processes per build. Pre-redesign main ran the routine in the
  Manager process. Both PR builds run user code in a separate process.
  Median validation times were 7 / 576 / 605 ms. Cold calls took
  9 / 547 / 615 ms and warm calls took 2.69 / 2.25 / 2.28 ms. The first
  calls on section 80 took 554 and 676 ms. The increase in active
  memory was 62 / 238 / 245 MiB.
  On section 80 the worker exited after 30.3 s idle or within 0.44 s of
  shutdown. Cold startup is still expensive. Native calculations do not
  start this process.

### 81. Single ownership of calculation semantics

Review at `a7c3d1279` found five cases where a second interpretation
changed the accepted array, the exported result or the scope of Reload.
Decide once per incoming frame, selected operand, published revision or
execution request. A new evaluation can make a new decision. A reader of
an accepted result must use the recorded decision.

1. **Start with failing tests.** Commit the five regressions before changing
   production code. Give each case a working control. Use actual Manager
   commands and independent xarray expressions. Execute the copied Python.
   - Overwrite the backing file after replacing a small Dask frame. Expect
     101 after reopening and 202 in the first dependent result. Compare
     Open, Replace and watched updates with and without an existing reader.
   - Paste A − B on C. Expect −28, including across Managers and from a
     released workspace. Change the original and auxiliary inputs separately.
   - Add two published masks. Expect 2 for native and external selections
     and after promotion. For a released integer image expect 35,000
     instead of −30,536. Keep a mask inside an expression Boolean.
   - Reload two results of one calculation after a file loses a slice.
     One reader fails. Both keep their revisions with the source open,
     closed and closed before saving and reopening.
   - Normalize along x, transpose and paste an operation. Add a dimension.
     Compare with transposing before normalization for Update, Auto,
     watched frames and Reload. An explicit transpose remains strict.
2. **Admit frames and images once.** Use the same preparation for Open,
   Replace and Watch. Honor automatic computation and explicit chunks.
   Retaining a checkpoint must not choose the displayed storage policy.
   Move the image conversion from the application to the revision.
   Prepare images before dependent calculations read them. Replay and
   export consume the recorded conversion at each image boundary. Retain
   a checkpoint if a released producer cannot be recovered reliably.
3. **Bind one selection.** Keep ordered arguments, roles and repeated uses
   in the recorded selection. Use it for Python and Paste. Recover a
   known released expression once. Preserve authored Python and its
   approval. Require an explicit choice for an ambiguous input. Remove
   native reconstruction through scripts and the second Manager dispatch.
4. **Plan Reload once.** Resolve the selected targets together, including
   closed inputs. Derive confirmation, shared work and transaction groups
   from the steps to execute. Keep independent groups separate. Recheck
   after approval and before publication. Reuse the evaluator, workers and
   rollback. Delete the parallel grouping and file discovery traversals.
5. **Retain a filter as one operation.** Record its input order. Resolve
   compatible axes when evaluating the filter, including after Replace.
   Remove synthetic transposes, their sentinel and reconstruction.
6. **Check ownership.** Audit requests forward and readers backward.
   Delete redundant paths. Keep released readers at admission. Add no
   execution engine, dependency index, persistent plan cache or development
   format fallback. Reduce production code overall.
7. **Verify across workflows.** Combine origins, lifecycle, history,
   persistence, update mode and storage in targeted pairs under both Qt
   bindings. Check values, dtype, coordinates, names, attributes, recorded
   and next inputs, Auto, errors, cancellation and superseded work. Include
   Duplicate, Import, recovery and cases outside the original reproductions.
   Review the diff and run the full checks and CI.

Compare visibility saves at 64, 384 and 1,536 inputs against `a7c3d1279`
and the section 80 baseline. Preserve incremental saves and comparable
median and p95. A four-operation branch at 1,000 and 10,000 entries takes
five visits and four evaluations. Require no hidden Rename reads, no
unread Dask work with automatic computation disabled, no cursor tasks
after a small automatic load, at most one pending Auto request per burst
and a single evaluation of each shared Reload step.

#### Results for section 81

The first [workflow tests](../../tests/interactive/imagetool/manager/provenance/test_equivalent_workflows.py)
at `7130b08f7` reproduced all five failures on the section 80 code.
Of 24 cases, 15 failed and nine controls passed. All 64 cases passed
at `45705cafb`. The tests execute exported Python and compare results
with independent xarray expressions. They check dtype, values, dimensions,
coordinates, names and attributes.

| Decision | Check |
| --- | --- |
| Prepare the incoming frame | Open, Replace and Watch kept the first value at 101 after the file changed. The first reader returned 202. Moving the cursor started no Dask tasks. Duplicate kept explicit chunks with and without a prior reader. |
| Bind the operands | Pasting A − B on C gave C − B (−28). Changing A left the result current. Changing the linked B made it stale. For ambiguous Python, Copy prompted once for the input to replace. |
| Publish the image | Adding two published masks gave 2. The same comparison inside an expression stayed Boolean. Exporting a watched or released integer scan gave 35,000 instead of −30,536. |
| Reload a selection | Removing a slice preserved both related results. The independent file still reloaded. Open, closed and restored calculations read each shared file once. Cancelling or changing the request during confirmation prevented file reads. |
| Apply the display filter | Both transpose orders agreed after adding an axis for Update, Auto, Watch and Reload. An explicit transpose rejected a mismatched dimension list. |

Open and Reload each chose the integer conversion once. Copy and
restore reused that choice. Reload checked two files once each for
twelve results, down from 24 checks. Renaming a hidden image read
no signal data. With automatic computation disabled, unused watched frames
started no Dask tasks.

The full PyQt6 run passed 15,039 tests and skipped 15 platform, CUDA
or optional dependency cases. Both bindings passed the same 5,119 tests
in the 22 changed test modules. One extended PySide6 run crashed while
Qt changed focus during garbage collection. The GoldTool test now uses
the existing cleanup before fitting. All 1,030 tests passed in the same
order. Ruff, mypy for source and scripts, the CI partition check, the
HTML build and all 74 GitHub checks passed at `45705cafb`.

The graph binds the selected operands for both Copy and Paste. Reload
uses the same resolved steps for confirmation, grouping and execution.
A filter records its input order without synthetic transposes.
The clipboard reader converts versions 1–3 on input. Version 4 carries
the bound selection. Compared with `a7c3d1279`, the Manager has 61 fewer lines,
`_graph.py` has 107 fewer and production code has five fewer overall.

#### Visibility saves

The [display benchmark](../../scripts/benchmarks/provenance/display.py)
ran on an M1 Pro with 16 GB of memory, Python 3.14.3 and offscreen
PyQt6. Each row compares `2bd47e622` / `a7c3d1279` / `45705cafb`.
The three builds took turns running first, second and third. Each
process reopened the signed workspace twice, changed one window's
visibility and saved 68 times. The table combines 192 observations
per build and case after four warmup saves per process. Times measure
Save through completion in ms. The last column gives the 95th percentile.

| Inputs | Median | p95 |
| --- | ---: | ---: |
| Live, 64 | 3.17 / 3.24 / 3.34 | 3.73 / 3.84 / 4.62 |
| Live, 384 | 3.32 / 3.63 / 3.59 | 3.95 / 4.64 / 4.59 |
| Live, 1,536 | 3.47 / 3.67 / 3.62 | 4.44 / 4.90 / 4.64 |
| Recorded, 64 | 3.21 / 3.41 / 3.51 | 3.78 / 4.10 / 4.28 |
| Recorded, 384 | 3.54 / 3.46 / 3.51 | 5.04 / 5.11 / 5.11 |
| Recorded, 1,536 | 3.47 / 3.23 / 3.31 | 4.82 / 3.76 / 4.07 |

All 3,672 saves used the incremental path, including warmup. Compared
with `a7c3d1279`, the median changed by −0.05 to +0.10 ms. The largest
increase in p95 was about 0.8 ms for 64 live inputs.

#### Paired saves for section 81

The paired comparison used one process per build and alternated
which build saved first. A second run used fresh processes in reverse
order. Each row includes 256 pairs after warmup and compares
`a7c3d1279` / `45705cafb` in ms. The last column gives the median of
the differences within each pair. A positive change means section 81
took longer.

| Inputs | Median | p95 | Paired change |
| --- | ---: | ---: | ---: |
| Live, 64 | 4.00 / 3.95 | 7.27 / 6.62 | −0.05 |
| Live, 384 | 4.00 / 3.96 | 5.05 / 4.74 | 0.00 |
| Live, 1,536 | 4.08 / 4.18 | 6.63 / 5.59 | −0.02 |
| Recorded, 64 | 3.79 / 3.75 | 4.55 / 4.57 | −0.02 |
| Recorded, 384 | 3.74 / 3.74 | 4.44 / 4.35 | +0.03 |
| Recorded, 1,536 | 3.70 / 3.71 | 4.88 / 4.64 | +0.03 |

All 3,168 saves used the incremental path. The increase in p95 for
64 live inputs did not repeat in the paired comparison. The median
paired change stayed between −0.05 and +0.03 ms across all six cases.
These measurements apply to visibility changes on this machine.

#### Work and memory

The [graph benchmark](../../scripts/benchmarks/provenance/graph.py) visited five
entries and ran four calculations at both sizes. Across three runs the
median refresh times were 0.58 ms at 1,000 entries and 0.55 ms at 10,000
on both `a7c3d1279` and `45705cafb`. The [live probe](../../scripts/benchmarks/provenance/live.py)
queued one Auto update and published once per burst with and without
a filter. Both builds read zero signal chunks at capture and four for
one plane of the 64 MiB and sparse 32 GiB arrays. In 12 measured
[persistence cycles](../../scripts/benchmarks/provenance/persistence.py)
per build, closing the workspace released all tracked arrays, jobs
and cached revisions.

### 82. Independent windows and shared calculations

At `26db0e71b`, Reload can normalize a transposed duplicate even though
only the original has a filter. Sharing a calculation must preserve the
logical inputs, accepted history, destinations and failure boundaries.
Duplicate can retain immutable arrays. Each entry owns its bindings and
display. A copied subtree redirects internal references and retains
external references and pins.

0. **Independent regression tests.** Have independent test authors exercise
   all nine findings before production changes. Use ordinary xarray
   expressions as references, generated combinations of actions and real
   menus. Record failing cases and working controls. Review each phase
   before proceeding. Challenge the tests with deliberately incorrect
   sharing, input selection and publication in an isolated test run.
1. **Share the calculation explicitly.** Give equal requests for the same
   producer a common raw step in the plan. Never substitute a window for
   another operand. Keep real input edges for ancestry and Open as New.
   A shared calculation can join a transaction without making its readers
   depend on one another. Apply each display separately. Check both row
   orders, repeated Reload, Update, Auto, Watch, persistence, failure and
   independent opens. Verify ImageTool, Fit2D and GoldTool before continuing.
2. **Bind a selection and publish a batch.** Preserve the identities of
   repeated and distinct operands across native, released and external
   branches. Bind one primary for Python and Paste. Prepare all destinations
   before writing any. Reuse the graph's batch publication. With B = 5
   and C = −23, pasting A − B on B and C must first publish 0 and −28 in
   either order. C retains its live link to B. A later Update or Auto
   uses the new B. Preserve partial failure reporting for independent
   destinations and reject intervening changes.
3. **Export authored Python in its own scope.** Use the existing statement
   emitter even for a single expression. Execute both copies of a clip
   with an output buffer followed by addition of the original. Expect
   6 and an unchanged source. Keep native expressions direct.
4. **Separate automatic computation from user choices.** Decide storage
   once per incoming frame, including a fresh read. Retain the accepted
   decision for exact replay. Keep explicit Chunk and Load into Memory.
   Cross the size threshold in both directions and check disabled
   computation, Duplicate, delayed inputs, Save and reopen.
5. **Resolve Reload from the inputs.** Include callback operands in the
   graph's preview and request. Confirm the files and affected windows
   before derived reads, including detached results. Check both menus,
   cancellation and superseded requests. Keep callback acceptance separate
   from the graph's atomic installation of native results.
6. **Limit preflight to the request.** Inspect extension routines and
   loaders once per distinct requirement on the reached steps. Avoid
   workspace scans and repeated selection previews. Time short branches and
   chains of 16, 32 and 64 results through confirmation. Target a median
   below 10 ms for 64 without extensions. Check real missing extensions.

Compare numerical results, roles, recorded and next inputs, freshness and
destinations under permutations. Verify shared read and execution counts
separately. Keep one evaluator and no persistent plan cache. Compare graph
work at 1,000 and 10,000 entries and incremental visibility saves at 64,
384 and 1,536 inputs against the starting commit. Run the changed workflows
under PyQt6 and PySide6, the repository checks and CI.

#### Section 82 results

The independent tests reproduced all nine failures on `26db0e71b`.
The tests compare results with xarray and execute the exported code. In
separate copies, applying one view's filter to both copies failed 36
cases, dropping a destination failed four, and exchanging two operands
failed four. Repeating those checks on `6de783a77` gave 17, four and
four failures respectively. All 145 unmodified controls passed.
A further 256 combinations of edits, live and pinned inputs,
filters, axis order and update commands matched the reference.

Review added checks for partial Paste when two targets would create a
cycle, edits before a file reduction, and confirmation of mixed selections.
A five-dimensional HDF5 scan reads only the selected plane. Editing the
selection leaves the input lazy. The tests also check that a superseded
request reads no files and that an obsolete loader does not block Reload.
A separate Manager export to `.itool` exposed a stale storage choice in
standalone Reload. Both paths now apply the same size test to each new
input before downstream calculations. The tests change the threshold in
both directions and verify the chunks in the displayed and exported result.

On macOS with PyQt6 offscreen, one file supplied branches of four additions
or one chain. The timings below run from the Manager action to the request
for confirmation. Cancel prevented I/O. Values are medians in ms for
`26db0e71b` (three trials) and `911ce6fb2` (eleven trials). The number
of workspace scans fell from one per selected result to zero.

| Results | Branches before | Branches after | Chain before | Chain after |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 15.83 | 0.23 | 43.10 | 0.23 |
| 32 | 61.38 | 0.42 | 322.72 | 0.40 |
| 64 | 260.14 | 0.75 | 2,426.22 | 0.76 |

The [graph benchmark](../../scripts/benchmarks/provenance/graph.py)
visited five entries and evaluated four at 1,000 and at 10,000 entries
on both builds. The [visibility benchmark](../../scripts/benchmarks/provenance/display.py)
used 64 signed results, four warmup saves and 64 timed saves per case.
Every save took the incremental path. These medians include completion
of the write.

| Inputs | Recorded before (ms) | Recorded after (ms) | Live before (ms) | Live after (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 3.51 | 3.86 | 3.54 | 3.87 |
| 384 | 4.40 | 2.97 | 3.89 | 4.10 |
| 1,536 | 3.73 | 3.22 | 4.34 | 4.09 |

The p95 for 64 live inputs rose from 4.16 to 14.44 ms in this run.
In a second comparison with 128 pairs and alternating save order, the
corresponding p95 values were 6.46 and 6.52 ms. A third run synchronized
each pair before the next visibility change and alternated which build
went first for both Show and Hide. The median paired difference ranged
from −0.07 to +0.16 ms across the six cases. The workload and machine
affect these timings. The tests enforce the work counts.

#### Shared file inputs and confirmed Reload selections

Independent checks at `00c38e3f9` exposed two gaps in the preceding results.
The first regression run reproduced 11 failures and passed five controls
on each Qt binding. The follow-up checks include the next Update, a second
Reload, nested callbacks and a pending worker.

- A file revision can supply a complete image to one operand and the input
  to Chunk on another. Keep the raw array for local layout operations.
  When these uses meet, give the complete image its own source view. Apply
  the size threshold to that view. Record the choice so Update and exported
  Python use the same chunks. Check both operand orders with open and
  closed inputs, after reopening a workspace and in a standalone ImageTool.
- Keep the confirmed files and window IDs for the duration of the request.
  Check the entire native plan after the dialog. After each callback, check
  the next plan against the confirmed selection before reading. This also
  applies to retained calculations and additional callbacks. A changed
  selection stops further work. An editor that has already accepted an
  update keeps it. Wait for any pending calculation in the selection
  before asking for confirmation.

### 83. Exclusive graph ownership

Baseline `c8805b1f2`. The native graph binds operands, evaluates calculations
and accepts revisions. Consumers supply external inputs, choose destinations
and present accepted values. The notebook renderer cannot execute a graph.
Released documents and public replay functions enter through adapters.

0. **Independent tests first.** Reproduce all eight problems before changing
   production code. Compare with independent array expressions and passing
   controls. Save the baseline work counts and timings. Review each milestone
   before starting the next and record the evidence below.
1. **A. Ordered operands.** Keep each input origin and applied revision
   together. Select the same ordered uses for Paste and Python, including
   distinct windows that share a revision, repeated names and fixed values.
   Admit a live auxiliary selection as operations on the raw input. A
   resolved fallback already supplies the selected array. Check a reversed
   correction, a selected plane, and A − B + C after B and C diverge.
   Remove revision-only binding and redundant code generation.
2. **B. Incoming images and standalone Reload.** Use one image policy for
   fresh frames, including dropped layouts and explicit storage. Stage
   each shared raw read once. Give an eager branch a view where another
   branch needs the raw chunks. Keep independent opens distinct. Admit
   portable calculations to the native evaluator without a Manager. Retire
   the standalone history rewrite and value observer. Verify 2,001 × 100
   after a float32 file becomes int16, the reverse conversion, consecutive
   reloads, storage, read counts, closed windows and workspace restoration.
3. **C. One executable graph.** Retain the public replay functions and
   released readers. Admit their calculations and opaque Python blocks
   with their approved owners, namespace and operand order. Remove the
   second graph interpreter, rebuild pass and execution through emitted
   notebook code. Preserve multiline literals in copied Python. Verify
   exclusion of both bad detector channels, isolation, cancellation,
   authorization, intermediate lifetime, migration and exact replay.
4. **D. Callback inputs.** Resolve all named inputs, including closed
   inputs, in the graph. Supply the values to a callback together. Remove
   per-operand dispatch and separate retained evaluation. Preserve Reload
   intent and confirmed scope across real callback and worker pauses.
   Check participating file versions before invocation and acceptance.
   Keep unrelated groups independent. A rejected callback cannot publish
   descendants. Arbitrary external side effects cannot be rolled back.
   Verify nested closed weights, a file replacement between reads,
   deferred completion, failure, Auto and manual requests through both menus.
5. **E. Ownership and performance.** Restrict consumers to permitted
   interfaces and test the boundary with unavailable alternative paths.
   Exercise deliberately incorrect implementations in temporary copies.
   Have independent reviewers challenge the corrected workflows. Compare
   the combined production diff including replacements. Target at least
   600 net lines removed without moving the complexity to another module.
   Add no persistent cache, parallel operand registry or second scheduler.

Measure Reload through confirmation on branches and chains of 16, 32 and
64. Keep the graph work at five visits and four evaluations for 1,000 and
10,000 entries. Compare signed incremental visibility saves at 64, 384
and 1,536 inputs. Check live acquisition, eager and lazy arrays, memory
and file opens. Alternate baseline and candidate runs under the same
conditions. Use both Qt bindings for affected workflows. Run repository
checks and check CI on the pushed head.

**Review of the regressions and A.** The independent cases reproduced 13
failures with 10 controls. Baseline signed display saves used the fast path
192 times out of 192. The review caught two more selector cases. A resolved
fallback can accompany a raw live input. Two operands can select different
planes of the same stack. Test both providers, including a reversed axis,
and serialize the two planes before Paste. The 25 focused cases and 610
graph and generated-code cases passed. The shared revision check also
distinguishes repeated reads, different windows, roles and pins.

**Review of B.** Reload now uses one plan for the Manager and an exported
history. The review found a missing selection after a saved program used a
temporary store. Standalone evaluation now binds the actual input revisions
without that store. In a three-window sum, losing one chunk axis must leave
the surviving sibling's chunks intact. Check the display and execute the
copied code before and after the axis returns. The 26 focused cases passed
on PySide6. Both dtype directions and the new branch cases passed on PyQt6.
A slice counter measured three reads per reload after dropping an axis,
down from six. A nested branch retained six records across three reloads.
The review also found that a portable chain retains intermediate arrays.
Use the same last-use release for portable and Python plans in C.

**Review of C.** Public replay, restored programs and native operations
use the same ordered evaluator. The notebook representation has no executor.
The review found a returned slice that could mutate a shared file cache and
nested programs that captured unused arrays. Protect borrowed outputs and
capture only requested operands. The graph and equivalent workflow set
passed 786 cases. Replay and trust passed 709 on PyQt6. Replay and module
boundaries passed 505 on PySide6. The selected code checks passed 342 on
PyQt6 and 34 on PySide6. Ruff, mypy and partition checks passed.

**Review of D.** The graph stages open and closed operands together and
keeps the reviewed request through workers and opaque callbacks. File
versions follow the participating results. A review of multi-selection
found a mixed scan, incorrect owners and a lost continuation. Independent
tests reproduced all three. Also reject a replaced binding, an aborted
worker and a file changed during deferred acceptance. The 12 worker and
deferred cases passed on PyQt6. Earlier focused sets passed 95 on PyQt6
and 97 on PySide6. The graph and workflow set passed 787 cases.
One long PyQt6 run aborted during widget cleanup. Rerun the module in
groups. The affected reopen case passed separately.

The review also found that Copy Steps could silently read a notebook
variable when an average separated two Python statements. Keep both
statements in one scope and pass the average as a typed operation.
Check partial approval, hostile payloads, the editor and a trailing
independent step. The 361 broader PyQt6 and 27 focused PySide6 cases
passed. Ruff, mypy and the partition check passed.

**Review of E.** Two independent reviewers found failures with a busy
editor, a replaced binding, mixed Python and native steps, and borrowed
coordinates and metadata. The corrected paths preserve the confirmed
Reload, reject a changed input, keep the Python namespace and protect
shared arrays. The eight-scan probe released all raw buffers before
the last sums on both revisions. The file, script, rebuild and input
tests work without the notebook graph and fail if native evaluation
stops. All five deliberate changes to input identity, frame policy,
renderer use or file verification failed their tests in temporary copies.
The 19 controls passed.

Replay, provenance and clipboard checks passed 1,416 cases on PyQt6.
Earlier dependency checks passed 422 cases in five groups on PyQt6
and 420 cases together on PySide6. Both bindings passed the 36
focused cases and the three batch file replacement cases. CI on the
intermediate push identified two old test patches and one benchmark
constructor. Updated all three. Ruff, mypy and the partition check passed.

The single-process dependency run then exposed a test that requested
a disk Reload on two in-memory arrays while a tool was busy. It passed
only when the queue lost the Reload request. Use Update on the dependent
window for that case. Test disk Reload separately through both the
busy tool and its child with Auto off. Verify two reads, the changed
weights and one child update. All 12 affected cases passed on both
Qt bindings.

**Performance against the baseline.** With 1,000 and 10,000 entries,
both revisions made five visits and four evaluations. Retained bytes
were identical. Mean refresh time at 10,000 went from 0.56 to 0.61 ms.
The mean of two median times for the Reload action through confirmation
on 16, 32 and 64 windows was 0.24, 0.41 and 0.78 ms before and 0.24,
0.43 and 0.80 ms after on branches. Chains took 0.24, 0.42 and 0.84 ms
before and 0.26, 0.45 and 0.84 ms after. Neither revision scanned
workspace requirements. Auto acquisition took 58.5 and 58.2 ms per
pair. Both 64 MiB and 32 GiB lazy arrays had zero signal reads during
capture and four reads for one plane. Across two runs of 250 copies
each, the mean Copy Steps median went from 1.99 to 1.87 ms.

All 192 signed visibility saves per revision used the incremental path
with 64, 384 and 1,536 recorded or live inputs. At 1,536 recorded inputs
the median changed from 4.22 to 3.83 ms. For live inputs it went from
3.43 to 4.41 ms in the short run. Repeating with 128 saves per
revision in the opposite order gave 3.43 and 3.39 ms respectively.
The 95th percentiles were 4.08 and 4.00 ms. Both used the incremental
path for every save. These are local timings, including normal variation.

**Size.** The second interpreter, standalone rebuild and separate
per-input callback path are gone. The production diff adds 1,856 lines
and removes 1,516. This misses the target of 600 net lines removed.
The native graph now stages raw and eager views, tracks callback
completion and releases temporary operands. Mixed Python steps also
need an explicit representation so they can run without executing
generated notebook code.

### 84. Single ownership of calculation decisions

Start at `521ad1a05`. Give each decision one owner in the native graph.
Keep exact replay distinct from a deliberate read of a new file version.
Do not add a scheduler, persistent cache, second graph or compatibility
path for development builds. Reduce the combined production code.

0. **Independent regressions first.** Reproduce the six failures before
   production changes. Use public calculations, executed Python and actual
   windows as controls. Compare with main where it supports the workflow.
   Review each milestone before moving on.
1. **A. Fresh images.** Admit recorded files to the same frame plan on
   standalone Reload and Manager Reload. Convert incoming image data before
   scientific operations. Adapt layout and storage once, at the affected
   step. Remove the viewer correction and fresh reads through exact replay.
   Check integer Gaussian filtering followed by thinning, dropped chunk
   axes, repeated reads, failed Reload, import, save and reopen. Keep
   original readers, selection, approval, exact replay and offline restore.
   Share raw and eager views within one evaluation.
2. **B. Operand binding.** Bind each external use once, including the
   choice of raw or already selected input. Apply a selector only to a raw
   value. Check live and closed sources, shared revisions, pins, reversals,
   distinct planes and repeated names. Use one ordered name walk for
   admission and Copy Steps. Bind every slot before rebinding an output.
   Remove the independent selection walk. Compare Paste, replay and
   executed Python for shadowed names, partial selections and mixed code.
   Keep explicit aliases within a private scope and protect caller inputs.
3. **C. Request completion.** Keep one confirmed request through workers,
   callbacks and dependent updates. Join a shared prerequisite within that
   request. Preserve later gestures and independent groups. Accept the
   inputs and revision and update the publication token before releasing
   dependents. Remove duplicate resume loops and request reconstruction.
   Check selected parents, siblings, mixed workers, both Auto settings,
   stale or closed inputs, failure and supersession. Count confirmations,
   reads, jobs and publications as well as checking values and freshness.
4. **D. Cost and deletion.** Remove discarded copies and repeated eager
   reads. Measure input capture, file reads, Copy Steps, Reload through
   confirmation at 16, 32 and 64 windows, live acquisition, lazy planes
   and graph work at 1,000 and 10,000 entries. Compare signed incremental
   saves at 64, 384 and 1,536 inputs. Alternate baseline and candidate.
   Check the combined diff and remaining callers.
5. **E. Independent challenge.** Review the corrected paths from both
   directions. In temporary copies break the cast, binding, selector,
   publication order and request identity. Check that the tests detect
   each change. Validate both Qt bindings and repository checks. Record
   measurements, limits and CI results on the PR.

**Review of the regressions and A.** The independent tests reproduced
the six failures before production changes. The unchanged integer scan
lost its Gaussian peak of 0.39894346935609776. A closed reversed correction
gave 57 instead of 49. A deferred reader used the prior parent and a
mixed selection asked twice. The tests also exposed repeated chunk reads
and a private Python alias that mutated its caller.

Use one frame plan for portable graphs and linear file histories. The
first review exposed a second Reload failure, a dtype change through a
registered reader and an unnecessary read of seven extra planes. The
corrected paths passed the reviewer’s custom reader, aggregation and
plane checks. The standalone and imported results now agree with Python
after Reload and reopen. A transposed duplicate reads three chunks and
two independent opens read six. The PySide6 selection passed 51 tests.
Recheck the cost of two closed selections in D.

**Review of B.** Copy Steps uses the ordered bindings from the program
compiler. A closed source keeps its graph link. Paste uses its raw
revision, so a later Reload can still read a changed file. Without that
link, a saved selection is already the operand. Plane and reversal tests
passed after closing the source and after changing the file.

Independent checks also exposed two aliases for one auxiliary input,
updates through array views and an alias interrupted by a native reversal.
The corrected compiler uses the same input identity in execution and
selection. Executed Python and replay now agree on these cases. The
generated code protects aliased inputs on visible writes. It cannot
infer arbitrary side effects inside a user function.

**Review of C.** The graph now keeps the confirmation, pending callbacks
and accepted reads for one request. A second visit to a deferred parent
waits for its result. A later gesture can still request a new read.
The publication context finishes after the input revision and token
are installed. The Manager no longer runs a second queue of readers.

The first review repeated Reload through a sibling and allowed Auto to
run during a deferred callback. Both cases started extra work. A new
callback now consumes its pending Auto notification and the latest
publication releases the waiting children. A retained editor can finish
in its current workspace after a rebind. The 27 focused PyQt6 checks,
87 PySide6 checks and 15 rebind and deferred cases on each binding
passed. Continue with cost measurements and independent challenges.

**Review of D and E.** Resolving an input now stops after capturing its
private value. A 64 MiB input used 64 MiB of peak traced allocations,
down from 128 MiB. Two readers of one small reduction now read three
source chunks instead of six. A contiguous file can still serve less
than one block. Restrict sharing to a single reduction block below the
compute threshold. Direct selections read planes 0 and 1 only. Split
planes stay lazy. No cache survives the evaluation.

Use the same operation compiler for named and positional steps. Hiding
an empty selection or whole-array view must preserve the Python scope on
each side. A retained callback now finishes publication inside the same
command queue as native steps. A nested dialog cannot release children
early. If the file changes between two confirmed requests, reject the
old read and allow the later request to finish. Check all other inputs
against their original file versions.

The independent challenge changed one decision at a time in temporary
copies. The tests detected a missing cast, stale bindings in both replay
and Paste, a skipped selector, caller mutation, early publication and
a new request after a worker pause. Early publication broke seven of
18 cases. Losing the request started duplicate jobs in three. All 18
passed with a modal dialog on both Qt bindings after the correction.
The PR records the final paired timings and CI results.

### 85. Notebook Python

Start at `1f863b002`. Copy Steps and Copy Full Code should produce the
public calculation a user can paste into a notebook. The native graph
continues to isolate execution, keep independent inputs and protect the
original data. This replaces the requirement in section 84 to reproduce
private execution state in notebook code.

1. **Regressions first.** Execute copied code for a repeated scan, a
   shared selection and a Python block that inspects its input. Check
   values, coordinates and metadata. Check for a single read, meaningful
   names and no redundant copies or assignments. Exercise Copy Steps
   and Copy Full Code. Verify isolation separately through native replay.
2. **Simplify emission.** Use the existing bindings and public names.
   Inline simple aliases and one-use expressions where clear. Keep a
   name for a reused result or a useful intermediate step. Remove
   speculative copies, temporary names and cleanup passes made redundant
   by this change. Keep explicit user code and copies required by the
   calculation, for example when a visible write would change another
   input used in the result. Do not predict side effects in user functions
   or reproduce the graph's object identity in notebook code.
3. **Clean up and verify.** Remove duplicate cases and assertions that
   prescribe internal variable names, defensive copies or object identity
   in pasted code. Retain independent numerical checks for mutations,
   rebinding, selections and shared inputs. Inspect and execute examples
   from the actual clipboard paths. Check both Qt bindings, the repository
   checks and the final production diff. Keep the graph and workspace
   save paths unchanged.

**Implementation review.** Before changing the emitter, 17 of 28 focused
cases failed. A read-only sum copied a scan twice. Pasting the same sum
could add a function, two copies and a second name for each input.
The notebook now loads the scan once. Straight-line calculations use
their operands directly. A block that rebinds several names or defines a
function can retain its local scope.

Independent examples exposed three cases where the shorter code must
preserve a binding. Saving an intermediate before reassigning `result`
must retain its earlier value. A write through a view must preserve the
original for another branch. Reassigning both outputs of `xr.broadcast`
must retain the full coordinate range. All 34 focused checks passed
after these corrections. The native evaluator and workspace code are
unchanged. The PR records the wider checks.

### 86. Shared notebook inputs and Reload

Start at `965210d94`. Keep section 85's notebook contract. The native
graph isolates execution. Pasted Python must preserve the values used by
the calculation and the requested outputs. Review each milestone before
starting the next one.

1. **Independent regressions.** Have independent agents write the tests
   first. Execute both clipboard paths for repeated operands, writes
   through views, independent selected branches in either order and a
   work function update after an inspection or selection. Check local
   names that shadow builtins and a named output followed by a mask.
   Replace the test that requires mixed inputs to fail on Reload. Compare
   callbacks and native results with either input order and after a rename.
   Confirm the failures against the starting revision.
2. **Sharing before naming.** Use the existing notebook bindings to count
   independent consumers across the entire selection. Distinguish revisions
   and intentional aliases. Carry sharing through possible views before
   assigning names. Remove the late updates during emission. Keep namespace
   collision checks separate from data sharing.
3. **Explicit writes.** Inspect the existing syntax trees for writes through
   local names, unpacked views and assignment targets, including `out=`.
   Protect only shared operands that a visible write can affect. Preserve
   explicit copies. Use the existing shallow copy for independent metadata.
   Keep read-only expressions direct and leave hidden side effects in user
   functions outside the notebook contract.
4. **Public names.** Use the same protected names for Python inlining and
   validation. Keep conflicting locals in the existing function scope. Pass
   the requested output aliases to cleanup so that it preserves the result.
5. **Reload per calculation.** Review the file sources of the complete
   operand plan. Reread file inputs and retain valid memory values. Require
   a file for the requested result. Remove separate eligibility checks for
   each live input and the retained inputs. Keep preview free of data reads,
   check missing sources, and revalidate approval after callbacks.
6. **Verification.** Compare executed code with independent expected
   values, coordinates and metadata. Check native isolation separately.
   Measure long histories, repeated inputs and selected branches against
   the starting revision. Check reads, updates and cancellation for Reload.
   Run the affected tests under both Qt bindings and the repository checks.
   Review the diff for duplicate decisions and redundant tests. Keep the
   workspace and native calculation paths unchanged.

**Implementation review.** Independent tests reproduced all six findings.
At `965210d94`, 18 of 38 cases failed. For example, a write through a view
added 10 twice when a second operand still needed the original scan.
Copy Steps and Copy Full Code now account for all uses before assigning
names. Renaming an input preserves its recorded revision. A visible write
can require a working copy. Side effects hidden inside a user function
remain outside the notebook contract.

Reload reviews each requested result. It follows a file through a callback
even when only the file changed. A worker keeps its input observations
until it finishes. The callback then binds the accepted revisions. Tests
cover changed and unchanged memory inputs, source and displayed values,
rejected updates, and cancellation before any file read. Memory-only
calculations use Update. Disk tests use real files.

Median times in milliseconds on the same machine, with alternating runs
against the starting revision, were as follows.

| Operation | Before | After |
| --- | ---: | ---: |
| Generate Python for 64 successive operations | 32.69 | 32.56 |
| Generate Python for 32 operations using the same scan | 13.17 | 13.28 |
| Generate Python for 24 selected branches | 9.64 | 10.40 |
| Review Reload for 64 branches through confirmation | 0.81 | 0.90 |
| Review Reload for a chain of 64 results through confirmation | 0.86 | 0.95 |

All three notebook examples ran with the expected arrays and no copies.
Both Reload checks stopped at confirmation with zero file reads.
The native numerical evaluator and workspace storage are unchanged.

### 87. Separate presentation from calculation

Start at `d92915972`. Supersede the viewer axis order requirements of
sections 77–81. Review the tests and each subsequent milestone before
continuing. Keep released workspace support and remove superseded paths.

1. **Data and presentation.** The graph owns physical source arrays and
   accepted filters. The viewer owns axis order, cursors and annotations.
   Swapping axes, restoring orientation and linked Undo or Redo change
   presentation only. Retain the revision, inputs, freshness and Auto
   state. Use physical names for selections. Capture an order required
   by a new analysis in its own inputs. Explicit array transposition and
   a change of fit axis remain calculations.
2. **Independent regressions first.** Have independent agents exercise
   the nine findings on the starting revision. Use Manager commands,
   released data, executed clipboard output and independent xarray results.
   Review failures and working controls before production changes.
3. **Safe recovery.** Distinguish the newest valid commit from fallback
   to an older save. Warn and require Save As after fallback. Keep the
   original file and its recoverable arrays intact through cleanup. Encode
   user metadata separately from coordinate links. Accept dimension
   references in released files and reject missing coordinate data.
4. **Viewer and publication.** Remove graph edits for axis swaps and
   reconstruction from saved slicer order. Preserve compatible views and
   linked transactions across updates. Clear incompatible history safely.
   Submit a requested filter with the calculation and install its accepted
   array once. Check console options, state assignment, selection, hidden
   windows, Duplicate, Watch, Reload and reopen. Deliver cursor and bin
   notifications only when the display is coherent.
5. **Notebook Python.** Keep the recorded image conversion before arithmetic
   on raw named inputs, including selected steps. Keep a converted checkpoint
   usable. Retain authored result assignments and useful locals. Protect
   shared values from visible writes through views, including container
   access and array mutation methods. Keep simple expressions direct.
   Leave native isolation in the evaluator. Execute both clipboard commands.
6. **Reload.** Derive work and confirmation from the same dependency plan.
   Read file sources and recompute changed branches. Retain fresh memory
   calculations and callbacks. Review shared dependencies once per request,
   including fileless branches. Preserve input roles and cycle checks.
   Revalidate after confirmation and deferred work. Keep cancellation and
   publication groups intact. Add no persistent cache or dependency index.
7. **Verification.** Check both Qt bindings. Compare alternating baseline
   and candidate runs for visibility saves with 64, 384 and 1,536 inputs,
   notebook generation and Reload. Check callback visit counts, unchanged
   revisions, Dask reads, workspace writes and latency. Review the net
   production diff for redundant decisions. Run repository checks and CI.

**Implementation review.** Independent tests reproduced the nine findings
before the corresponding changes. The viewer now saves its axis order
separately. A hidden window and an open window return the same array in
stored dimension order. The graph accepts an initial display filter with
the calculation. The review also covered linked 1D views, nonuniform
coordinates, Undo, pending windows and Watch updates.

Recovery tests damaged the latest save after migration and after a fit.
Save As kept the original bytes intact. Reopening the copy restored the
earlier scan or fit report. An interrupted header update with a complete
latest save still permits Save.

Both clipboard commands ran on raw and converted scans. Copy Steps also
ran on an integer scan after selection on a float32 image. Multiplication
by two gave 40,000 for an input of 20,000. Conversion belongs at the image
boundary. A visible write through a view preserves other branches. The
notebook contract still excludes side effects hidden in user functions.

Reload reuses the same fresh revision for a live input and its matching
earlier step. An edited recipe still runs separately. In a chain of ten
callbacks, preview made ten reviews instead of 512 with both file and
memory inputs. Cancelling a request for 64 results caused no reads or
publications. The [PR](https://github.com/kmnhan/erlabpy/pull/682) records
the timings for these checks, notebook generation and visibility saves.

## Review priorities

Report the triggering action, the observable consequence and the code
that owns the decision. Reuse passing evidence for unchanged paths.

| Finding | Response |
| --- | --- |
| A supported workflow silently changes scientific data, loses history, resets a view without consent, bypasses code approval or has a reproducible resource regression | Correct the responsible path before calling that workflow complete. If several actions share the faulty rule, fix it once at that boundary. |
| One editor rejects a valid choice or offers an unsupported one | Fix the editor and its capability check locally. |
| A failure needs special timing or an extreme input | Record the trigger, impact and next occasion to revisit it. Assess any risk of silent corruption explicitly. |

The following limits apply to the verified workflows.

- **Numerical limits.** Keep `chunks="auto"` automatic. Distinguish differences
  due to automatic chunk selection, integer conversion above 2⁵³ or small
  filter rounding from a change in the operation, input or explicit settings.
  Escalate a reproducible scientific error with a representative example.
- **Older imports.** Sections 32 and 35 cover recorded inputs, independent
  copies and cancellation with a restored file. Keep the compatibility
  path for a tool output if its parent did not save the accepted result.
  An output ID and the current editor settings cannot prove its origin.

## Behavior to preserve

### Records and window placement

The [core records](../../src/erlab/_provenance/_records.py) separate a window
from the history of its data.

| Record | Responsibility |
| --- | --- |
| Operation | Defines a calculation with named inputs and validated parameters. |
| Application | Records the operation and the exact revision in each ordered slot. Repeated inputs are valid. |
| Data revision | Identifies an immutable array state. Its producer or a stored array (checkpoint) can supply the value when no window displays it. Such a revision is virtual. |
| Recipe | Defines the next evaluation. `Follow` tracks a window's source or displayed array, `Pin` fixes a revision and `EarlierStep` rebuilds an earlier producer when required. |
| ImageTool entry | Keeps its identity across replacement. Holds source and displayed revisions, the next recipe and Auto. The Manager tree supplies parent and order. |

A file identifies an origin. Its load operation records the loader, arguments,
selected output and any cast. Retain the verified file version on the revision.
An incoming array without a reproducible origin needs an owned checkpoint.
Protect it before the caller reuses its buffer.

Child and top-level results have identical dependencies. Tree placement controls
where the row appears. Replace Current moves the same entry to a new revision.
For example, replacing a cropped scan with a smoothed result must retain the
crop for the next update. Check for cycles among live bindings independently
of recorded history.

### A stale result

Set A₀ = [10, 20], B₀ = [1, 2] and C₀ = 2 × B₀. Turn off automatic updates for C.

| Action | B displays | C displays | Inputs used by C | Input for next update |
| --- | --- | --- | --- | --- |
| Create C | [1, 2] | [2, 4] | B₀ | B₀ |
| Replace B with B + A | [11, 22] | [2, 4] | B₀ | B₁ |
| Update C | [11, 22] | [22, 44] | B₁ | B₁ |

Save and reopen in the middle row. History, editing and executed **Copy Full
Code** must still explain C₀ even if the caller overwrote B₀. The source
link identifies B. The status reports that B changed. Expanding the input
shows B₀. **Open copy** opens that recorded input if B has changed or closed.
**Update** uses B₁. Name a different source under **On update** only when
the binding changes. A failed update leaves C₀ available.
[Graph examples](../../tests/test_provenance_graph.py) ·
[Manager examples](../../tests/interactive/imagetool/manager/test_mainwindow.py)

### Update commands

| Command | Input and publication rule |
| --- | --- |
| History, Copy Full Code and workspace reopen | Use recorded applications and settings. A settings-only edit keeps recorded operands. An explicit edit can rebind an input and rebuild later steps on the selected branch. |
| Update | Resolve current bindings and stale prerequisites in dependency order. Use the loaded file versions. Respect pins and evaluate shared producers once per request. |
| Automatic updates | Schedule eligible updates. Wait at a stale prerequisite with automatic updates off. Resume when the blocker clears. |
| Reload from disk | Show the files and affected results before a derived reload. Allow requested file origins to advance. Require new versioned reads of each path to agree. Stage all affected graph revisions and publish approved updates together. Use the same policy from the menu and dependency badge. |
| Open as New | Keep the advanced inputs with the new calculation. Leave existing revisions and bindings intact. |
| Cancel, failure or superseded work | Discard the staged changes. Preserve the last successful data, history and followers. |

Editing a file load with unchanged settings keeps its revision. Changing loader
settings on the same path requires the recorded version. Choosing another file
rebinds the origin. A retained independent array can still restore an old view.
When replay needs the file, verify its version at read time, including deferred
reads and exported Python. Request a named checkpoint if the source cannot be
verified.

### Defining a calculation

Use [one public call](../../src/erlab/_provenance/_calls.py), a call with a
reduction or an assignment for execution and notebook export. The ordered
slots below produce `xr.concat([a, b, a], ...)` when the same revision
occupies two slots.

```python
def invocation(self) -> Call:
    slots = ("data", *self.input_slots())
    arrays = [InputRef(slot) for slot in slots]
    return Call.function(xr.concat, args=(arrays,), kwargs=self.kwargs)
```

Keep the stable operation type, typed fields and input roles. Resolve references
explicitly. Preserve literal types. Store numerical decisions in ordinary
public functions in the relevant domain module. This includes arithmetic order,
normalization guards and output selection. Keep interactive choices in Qt.
The core must import and run without Qt.

Use ordinary Python control flow and absolute imports. Avoid expression strings
for built-ins, generated Python for live execution, frame inspection, operator
overloading to build expressions and runtime patching. A helper must remove a
repeated decision or isolate a real difference in calling convention.
[Repository conventions](../../AGENTS.md) · [Copied code](../generated-code.md)

Capture inputs and explicit arguments before dispatch. Share owned read-only
buffers. Isolate mutable operands and nested metadata once per distinct
revision. Recheck affected inputs before publication. Preserve authorization
for stored programs, fit expressions and extension loaders. Exporting must
never execute stored code. Registered routines need the recorded context at
import, invocation, worker reuse and deferred computation.
[Code trust](../../src/erlab/_provenance/_trust.py)

## Maintenance

### Changes to a supported action

Use the [contributor guide](../../docs/source/contributing/imagetool-transforms.md)
for an ordinary transform. Check the real UI or API action through to
publication. Check History, the next inputs and exported Python separately.
Keep the [module boundaries](../../tests/interactive/imagetool/test_module_split.py)
intact. Require a released file or a current workflow to justify a
compatibility path. A recovery test that injects damaged fields should
state which behavior it protects.

### Reading released workspaces and writing new ones

When a released workspace has no graph, recover its entries in memory.
Keep the original binding whenever the available records cannot prove
what a calculation used. A subsequent save stores the recovered entries
in the current format. Standalone exports must contain their own data
and accepted results.

Use the [first audit](#37-compatibility-retirement-audit) and the
[remaining reader review](#52-remaining-compatibility-retirement-review)
to check each field against a current workflow. For example, the Manager
needs checkpoint IDs to load arrays on demand and compact a workspace.
Write native history only in the graph. Keep independent labels, output
names and records required for code review. Reading a field from a
released file does not require writing it back.

Use the [mixed workspace review](#55-mixed-workspace-review) to verify
changes to the writer. Open a released file and a new save in either
order with the current Manager. Save the combined workspace, close the
originals and reopen the new file. Check the affected results, history,
exports, code approval and resource use.

## Verification and handoff

Follow [repository checks](../../AGENTS.md#checks). Select cases that
distinguish the old behavior from the new one. Reuse unchanged checks and
exercise Qt lifetime and compatibility paths under both bindings.

- Start from a saved typed record. Compare the calculation and executed Python
  on independent inputs with an independent expected result. Check dimensions,
  coordinates, dtype, values, name and attributes. Include settings or chunk
  boundaries when they affect the calculation.
- For a shared handler, exercise the lifecycle through a representative real
  dialog. Use smaller cases for differences between operations. Include a mixed
  chain such as Interpolate → Aggregate → Interpolate.
  Verify that a stale input cannot make a downstream result appear current.
- Review [input identity and replay](#58-input-identity-and-replay-correctness)
  alongside [external replacement](#57-external-replacement-and-contributor-guide)
  and the [mixed workspace checks](#55-mixed-workspace-review). The
  supported workflows have no open migration decisions. Reopen a shared
  rule only when a concrete action exposes a gap.

### Performance and large workspaces

Compare the affected workloads with pre-redesign main (`9b62b1e34`). Use the
same hardware, dependencies, backend, arrays, chunking, settings and retained
history. Verify results and completed updates. Alternate baseline and candidate
runs after the same warm-up. Record the commits, commands and variation. A
reproducible increase in latency, peak memory or retained memory for a built-in
keeps that workload open. Measure new behavior by scaling and work performed.

| Workload | Evidence |
| --- | --- |
| Large graphs | Grow the workspace from 1,000 to 10,000 entries while keeping the affected branch fixed. Count visits, evaluations and opened datasets. A shared ancestor runs once. Unrelated pending arrays stay unloaded. |
| Large arrays | Include chunked arrays larger than RAM. Count reads and copies at capture. Metadata reads no signal chunks. A plane or coordinate-only input reads only the chunks it needs. Measure rendering separately. |
| Live updates | Grow both grids with filtering and Auto on and off. Report throughput, median, tail and worst cursor gaps. Coalesce superseded work and bound queued data. |
| Persistence and release | Repeat save, reopen, refresh, cancel, failure and close in one process. Count unique buffers, reachable payloads, compacted file size, jobs and handles. Check peak and settled memory across processes. Retained resources must stabilize and release with the last owner. |
| Registered extensions | Measure cold startup, warm reuse, active footprint and release separately. Prepare the worker when the user opens a menu with available routines. Reuse it while settings match. Release it after 30 idle seconds or when its last owner closes. |

### Measurements for the six follow-up phases

Compare main (`1e1a65303`), the reviewed PR (`bea13844e`) and the updated
PR (`2b909d355`). Use the [benchmark commands](../../scripts/benchmarks/provenance/README.md)
with the same probes in all three source archives. Run `graph`, `arrays`,
`persistence` and `live` three times in reverse order and three times in
forward order. Each run starts a new Python 3.14.3 process on an Apple
M1 Pro with 16 GiB of memory and offscreen PyQt6. The tables give the
median and range across processes. A dash indicates an unavailable
measurement.

**Graph and array access.** With either graph size, both PR revisions
visited five inputs, ran four calculations and opened no unrelated
checkpoints. Main read 16 signal chunks at capture for the 64 MiB array.
The read guard stopped main on the 32 GiB array. At both sizes, the two
PR revisions read no signal chunks at capture and four for one plane.

| Workload | Main | Reviewed PR | Updated PR |
| --- | ---: | ---: | ---: |
| Dependency query, 1,000 entries, µs | 1.78 (1.75–1.82) | 1.12 (1.09–1.13) | 1.11 (1.10–1.15) |
| Refresh, 1,000 entries, ms | — | 0.469 (0.441–0.571) | 0.455 (0.444–0.500) |
| Dependency query, 10,000 entries, µs | 7.84 (7.74–8.03) | 1.12 (1.10–1.14) | 1.12 (1.10–1.14) |
| Refresh, 10,000 entries, ms | — | 0.444 (0.440–0.491) | 0.455 (0.450–0.466) |
| Capture 64 MiB, ms | 40.9 (31.1–43.6) | 4.6 (4.2–4.9) | 4.3 (4.1–4.6) |
| Capture 32 GiB, ms | — | 4.7 (4.2–4.9) | 4.3 (4.2–5.0) |
| Read one plane, ms | — | 9.3 (8.6–11.0) | 9.0 (8.8–11.1) |
| Render one plane, ms | — | 6.7 (6.7–7.1) | 6.7 (6.6–7.0) |

**Workspace lifetime.** Save a 4 × 256 × 256 scan and its mean over the
first axis. Reopen, replace the scan, refresh the mean, discard a snapshot,
reject a publication, retry, close and compact. Each process runs one
warm-up and six measured cycles. For times, take the median per process.
Peak resident set size (RSS) includes startup.

| Workload | Main | Reviewed PR | Updated PR |
| --- | ---: | ---: | ---: |
| Save, ms | 102.0 (97.2–104.8) | 99.6 (97.5–106.3) | 101.9 (96.1–104.2) |
| Reopen, ms | 301.3 (288.8–308.9) | 299.4 (294.4–309.4) | 293.0 (285.2–308.3) |
| Refresh, ms | 15.9 (15.0–16.5) | 11.3 (10.6–11.9) | 10.2 (9.8–11.3) |
| Save after failure, ms | 29.6 (29.3–30.7) | 27.2 (26.9–27.8) | 27.4 (27.0–29.8) |
| Peak RSS, MiB | 502.5 (473.9–508.2) | 506.8 (502.8–508.9) | 509.0 (500.3–550.1) |

All 108 cycles kept four objects in the saved workspace. After close, no
tracked signal buffers, cached revision arrays or background jobs remained.
The process used 37 to 39 file descriptors. Compacted sizes were 2,343,141
to 2,343,197 bytes on main, 2,336,593 to 2,336,643 on the reviewed PR and
2,336,371 to 2,336,419 on the updated PR. The Refresh times were lower
on the updated PR. Save and reopen ranges overlapped.

**Memory after close.** Repeat `persistence --cycles 18 --footprint`
in three fresh processes per revision. Rotate the order so each revision
runs first, second and last. Use the macOS physical footprint after
each close. The peak row measures RSS separately.

| Workload | Main | Reviewed PR | Updated PR |
| --- | ---: | ---: | ---: |
| Peak RSS, MiB | 501.8 (498.6–503.4) | 502.2 (482.6–509.3) | 476.6 (469.3–506.9) |
| After close 1, MiB | 370.0 (367.0–370.1) | 372.2 (370.8–374.5) | 369.7 (369.6–373.0) |
| After close 6, MiB | 372.6 (367.4–372.9) | 377.9 (373.7–378.5) | 376.3 (373.4–376.7) |
| After close 12, MiB | 374.9 (369.1–379.8) | 378.6 (377.5–380.5) | 376.3 (376.1–378.3) |
| After close 18, MiB | 375.0 (373.5–379.9) | 380.6 (377.6–382.6) | 378.3 (377.0–380.2) |

The long runs released the same resources in all 162 measured cycles.
The higher peak in one short run did not recur in the long runs.
After 18 closes the median footprint on the updated PR was 3.3 MiB
above main and 2.3 MiB below the reviewed PR. The ranges overlap.
The absence of retained signal buffers does not establish a limit
on memory use in other workloads.

**Live updates.** Replace both growing grids 24 times per process. In
Manual mode, refresh once at the end. In Per pair mode, refresh after
each pair. In Auto mode, let the Manager publish the result. Three more
pairs before the next event turn queued one result and produced one
publication. Main did not have this Auto path.

Each rate is the median and range in pairs per second. Cursor gaps are
in milliseconds. The three values are the median, 95th percentile and
largest observed gap. For the first two, use the median across processes.

| Mode | Main rate | Reviewed rate | Updated rate | Main gaps | Reviewed gaps | Updated gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Manual | 15.8 (14.3–17.0) | 16.2 (15.1–17.0) | 16.6 (16.0–17.5) | 48 / 79 / 252 | 50 / 81 / 103 | 50 / 78 / 89 |
| Manual, filtered | 14.8 (14.4–16.4) | 15.3 (13.8–15.6) | 15.7 (14.7–15.8) | 50 / 83 / 99 | 52 / 83 / 96 | 50 / 82 / 94 |
| Per pair | 10.6 (9.5–11.3) | 10.9 (10.3–11.2) | 10.9 (9.3–11.5) | 78 / 123 / 266 | 74 / 121 / 140 | 73 / 119 / 176 |
| Per pair, filtered | 10.6 (9.6–10.9) | 10.2 (8.9–10.6) | 10.7 (9.8–10.9) | 78 / 127 / 142 | 72 / 125 / 186 | 73 / 124 / 143 |
| Auto | — | 10.4 (10.1–11.0) | 10.5 (10.3–10.9) | — | 79 / 126 / 140 | 77 / 121 / 130 |
| Auto, filtered | — | 10.1 (9.5–10.6) | 10.3 (9.6–10.5) | — | 76 / 126 / 153 | 73 / 126 / 159 |

The ranges for the two PR revisions overlap for each mode. Refreshing
after each unfiltered pair gave the same median rate on both PR revisions.
These offscreen timings do not measure physical display latency.

### Measurements for section 55

Compare main (`1e1a65303`), section 54 (`53231cc5b`) and the
reviewed code (`8cf63844a`) before the schema attribute fix. Use the
[benchmark setup](../../scripts/benchmarks/provenance/README.md)
on the M1 Pro with 16 GiB of memory, Python 3.14.3 and offscreen PyQt6.
The tables give the median and range across fresh processes.

**History.** Create 800 items in the Manager history widget. Start a
new root every fifth item and add the other four as successive children.
Select the first 1, 5 or 800 items in reverse order. Check that
`_selected_derivation_items()` returns those items in tree order. Time
only that call with `timeit.repeat`. Use three repeats of 20 calls for
the smaller selections and three single calls for all rows. Take the
median per call. Repeat in three processes per revision. The
[selection test](../../tests/interactive/imagetool/manager/provenance/test_clipboard.py)
also checks that selecting a row does not load its children.

| Selection | Main | Section 54 | Section 55 |
| --- | ---: | ---: | ---: |
| Order 1 row, ms | 0.1907 (0.1886–0.2020) | 0.1901 (0.1883–0.2017) | 0.0005 (0.0005–0.0005) |
| Order 5 rows, ms | 0.9629 (0.9447–1.0245) | 0.9588 (0.9484–0.9743) | 0.0188 (0.0187–0.0188) |
| Order 800 rows, ms | 158.63 (156.56–169.67) | 157.16 (155.35–164.80) | 0.22 (0.22–0.23) |

**Workspace.** Run the [persistence probe](../../scripts/benchmarks/provenance/persistence.py)
with `--cycles 18 --footprint`. Alternate the three revisions in the order
55, 54, main three times, then repeat in reverse order. Each process
contributes its median time over 18 cycles after warm-up, its peak
resident set size (RSS) and its final physical footprint after close.

| Workload | Main | Section 54 | Section 55 |
| --- | ---: | ---: | ---: |
| Save, ms | 107.01 (100.34–110.73) | 108.17 (101.24–118.13) | 108.55 (101.64–113.73) |
| Reopen, ms | 310.79 (297.59–324.48) | 307.49 (292.24–326.36) | 315.33 (289.55–327.74) |
| Refresh, ms | 16.86 (15.54–17.55) | 11.85 (10.74–12.59) | 11.86 (10.63–12.33) |
| Retry, ms | 30.99 (30.39–31.66) | 31.09 (28.27–32.24) | 27.66 (26.33–30.76) |
| Peak RSS, MiB | 490.74 (469.97–565.02) | 466.23 (464.94–508.61) | 481.12 (464.78–503.19) |
| Final footprint, MiB | 379.14 (376.45–489.20) | 379.66 (371.14–386.89) | 379.76 (376.67–383.00) |
| Compacted bytes, range | 2,343,141–2,343,197 | 2,336,593–2,336,643 | 2,336,593–2,336,643 |

Across the 324 measured cycles, each close released all tracked
arrays, revisions and jobs. Each compacted file kept four objects.
Section 55 ended every cycle with 37 open file descriptors. The
median footprint after close differed from section 54 by 0.10 MiB.

Median reopen time rose by 7.84 ms and median peak RSS rose by 14.89 MiB
from section 54. The ranges overlap for both measures, as they do
for save time. These runs cannot establish a slowdown or an increase
in retained memory. Refresh remained faster than on main in every
process. The history timings cover selection order alone.

After the schema reader change (`a9a3668e2`), three more processes
completed 18 cycles each. The median times were 100.16 ms to save,
288.85 ms to reopen, 10.80 ms for Refresh and 27.26 ms to retry.
The median footprint after close was 376.20 MiB. All 54 cycles
released the tracked arrays, revisions and jobs. These extra runs
are separate from the paired comparison.

**Extension lifecycle.** Alternate sections 54 and 55 three times with
the [extension probe](../../scripts/benchmarks/provenance/extensions.py).
Each process checks the first calculation and 25 warm calls, then checks
worker exit after idle time and when the last owner closes.

| Measurement | Section 54 | Section 55 |
| --- | ---: | ---: |
| First call, ms | 1020.03 (993.50–1091.53) | 963.95 (958.06–989.62) |
| Warm call, ms | 3.72 (3.53–4.26) | 3.08 (2.94–3.35) |
| Active footprint increase, MiB | 153.55 (152.08–153.80) | 153.27 (153.13–153.41) |
| Footprint change after close, MiB | −0.03 (−10.75 to −0.02) | 0.20 (−10.94 to 0.22) |
| Exit while idle, s | 5.31 (5.28–5.33) | 5.32 (5.28–5.33) |
| Exit on close, s | 0.28 (0.28–0.31) | 0.31 (0.28–0.33) |

### Measurements for section 36

The [commands and probes](../../scripts/benchmarks/provenance/README.md)
compare pre-redesign main (`9b62b1e34`) with section 35 (`aa69a2c8f`).
For each workload, alternate the versions three times in fresh processes.
Repeat the live and six-cycle persistence runs in reverse order. The
tables give the median and range across processes unless indicated.
The machine was an M1 Pro with 16 GiB of memory. Both versions used
Python 3.14.3, NumPy 2.3.5, xarray 2026.7.0, Dask 2026.8.0, pyqtgraph
0.14.0 and PyQt6 with Qt 6.11.0 on the offscreen backend.

#### Dependency lookup and Refresh

The [graph probe](../../scripts/benchmarks/provenance/graph.py) repeats
the index workload in section 33. Each query checks direct dependents,
transitive dependence and status. The storage numbers cover the index
alone. Both versions already have their window records and inputs.

| Measurement | Main | Section 35 |
| --- | ---: | ---: |
| Index 1,000 rows, ms | 15.18 (15.17–17.95) | 0.51 (0.50–0.52) |
| Index 10,000 rows, ms | 26.96 (26.34–26.97) | 5.59 (5.50–5.80) |
| Query at 1,000 rows, µs | 1.85 (1.84–1.96) | 1.14 (1.13–1.15) |
| Query at 10,000 rows, µs | 8.14 (8.11–8.21) | 1.13 (1.13–1.15) |
| Peak and retained index memory at 10,000 rows, KiB | 3,817 and 3,738 | 434 and 103 |

For the native graph, crop a scan, take the even and odd rows of the
crop and concatenate them. Change the scan and refresh the result.
At either workspace size the planner visited five distinct inputs.
The shared crop ran once. No unrelated checkpoint opened. After an
instrumented warm-up, the median of 16 updates took 0.45 ms (0.44–0.52)
at 1,000 rows and 0.47 ms (0.45–0.47) at 10,000 rows.

#### File-backed arrays

The [array probe](../../scripts/benchmarks/provenance/arrays.py) opens a
chunked float32 HDF5 volume and captures a Manager revision. The file
stores one plane of a sparse volume. Each plane contains four 1,024 ×
1,024 chunks. Inspecting the angle coordinate reads no additional signal
chunks. Rendering measures conversion of the loaded plane to a Qt image.

| Measurement | Main, 64 MiB | Section 35, 64 MiB | Section 35, 32 GiB |
| --- | ---: | ---: | ---: |
| Open and capture, ms | 45.34 (37.96–48.68) | 4.70 (4.32–4.71) | 5.27 (4.61–6.20) |
| Signal chunks read at capture | 16 | 0 | 0 |
| Signal stored eagerly, MiB | 64 | 0 | 0 |
| Additional signal chunks for one plane | 0 | 4 | 4 |
| Select and load the plane, ms | 0.05 (0.05–0.18) | 7.97 (7.92–10.08) | 11.58 (10.27–15.54) |
| Render the plane, ms | 7.57 (7.17–7.90) | 7.15 (7.13–7.16) | 7.22 (7.04–7.30) |

Main already held the entire small volume when the user selected the
plane. On the large file a guard stopped main at a request outside the
selected plane. There is no baseline timing for that size. The branch
uses the captured file version to defer reads safely. Unversioned inputs
still need a stable snapshot. This comparison excludes an initial cold
disk read and a full-volume computation.

#### Growing scans and target grids

The [live probe](../../scripts/benchmarks/provenance/live.py) replaces
both inputs of an interpolation in visible windows. After one warm-up,
the scan grows from 49 × 32 to 72 × 32 and the grid from 33 × 16 to
56 × 16. The filtered case subtracts the minimum along `x`. The probe
compares the displayed values and coordinates with xarray after each
pair. It requests a cursor move every 5 ms and measures the actual
interval between moves.

With Auto off, the result either waits for one final untimed update or
updates explicitly after each pair. Main uses Reload and the branch uses
Refresh. Both use data in memory. Only the branch has Auto for this
detached result. Each Auto run published 24 correct updates. Sending
three more pairs before processing events queued one result ID and
published the last pair once.

The rate includes replacing both inputs and dispatching Qt events.
The last column gives the median gap, the 95th percentile and the worst
gap in milliseconds. The first two are medians across six processes.
The worst gap is the maximum across all six.

| Update | Filter | Version | Pairs/s | Cursor gaps, ms |
| --- | --- | --- | ---: | ---: |
| At end | Off | Main | 16.0 (15.4–16.4) | 53.1 / 82.7 / 91.5 |
| At end | Off | Section 35 | 15.8 (14.9–16.5) | 51.5 / 82.7 / 115.6 |
| At end | On | Main | 15.3 (14.6–16.0) | 51.1 / 83.8 / 92.8 |
| At end | On | Section 35 | 15.2 (14.6–15.5) | 47.7 / 84.0 / 108.5 |
| Each pair | Off | Main | 10.7 (10.4–10.9) | 81.3 / 123.2 / 139.3 |
| Each pair | Off | Section 35 | 10.3 (10.0–11.1) | 77.6 / 124.1 / 198.8 |
| Each pair | On | Main | 10.2 (9.7–10.5) | 74.8 / 125.3 / 142.5 |
| Each pair | On | Section 35 | 10.2 (9.5–10.6) | 75.0 / 125.0 / 229.1 |
| Auto | Off | Section 35 | 10.4 (10.0–11.1) | 77.0 / 123.6 / 134.0 |
| Auto | On | Section 35 | 10.1 (9.7–10.5) | 75.4 / 123.9 / 144.0 |

The 198.8 and 229.1 ms gaps occurred in separate explicit updates.
Repeating the comparison with the branch first gave maxima of 134.0
and 132.2 ms in those modes. The cause of the two longer gaps is unknown.
The offscreen probe cannot measure physical display latency.

#### Workspace persistence and release

The [persistence probe](../../scripts/benchmarks/provenance/persistence.py)
opens a 4 × 256 × 256 float64 scan and nests an Aggregate mean along
`z` with Auto off. Save and reopen, replace the source and refresh the
child. Discard an unpublished save snapshot. Force one publication to fail,
verify the previous generation and retry. Close the windows, collect
garbage and compact the file. The cancellation check covers snapshot
release. It does not drive a Cancel button.

| Median of six cycles after warm-up | Main | Section 35 |
| --- | ---: | ---: |
| Save, ms | 102.62 (94.93–111.02) | 104.74 (99.49–126.61) |
| Reopen, ms | 301.91 (286.67–328.32) | 307.01 (288.86–346.66) |
| Refresh, ms | 16.15 (14.80–17.92) | 11.21 (10.42–13.53) |
| Save after failure, ms | 29.95 (28.24–32.45) | 29.68 (28.92–35.99) |
| Compacted bytes, range | 2,343,141–2,343,197 | 2,343,149–2,343,219 |

Repeat in three new processes per version with 18 cycles after warm-up.
Measure peak resident set size (RSS) over the process lifetime. Sample
RSS and macOS physical footprint after close. The footprint includes
memory that can leave the resident set under pressure.

| Memory, MiB | Main | Section 35 |
| --- | ---: | ---: |
| Peak RSS, 6 cycles | 500.55 (497.95–508.09) | 503.79 (477.47–506.28) |
| Final RSS, 6 cycles | 460.94 (452.92–497.78) | 503.66 (447.92–506.16) |
| Peak RSS, 18 cycles | 476.44 (475.56–507.34) | 507.89 (507.09–511.86) |
| Final RSS, 18 cycles | 472.52 (459.27–473.55) | 473.30 (454.36–511.72) |
| Final footprint, 18 cycles | 378.89 (376.25–382.61) | 381.63 (381.10–384.78) |
| Footprint change from warm-up, 18 cycles | 11.36 (6.52–16.39) | 9.61 (6.36–14.05) |

Each cycle retained four workspace objects on disk. Across the two
sampling points per cycle, the probe tracked eight NumPy array owners
on main and four on the branch. Across 90 measured cycles per version,
all 720 and 360 weak references respectively had expired after close.
Both versions had 37 file descriptors, zero cached revision arrays and
zero active save or collection jobs. The footprint varied by at most
1.45 MiB on main and 0.55 MiB on the branch in the last five cycles.
The branch had a higher median peak RSS in the long runs. The difference
was smaller in the six-cycle runs and the ranges overlap. The measurements
do not establish a reduction in total memory.

#### Registered routines

The [extension probe](../../scripts/benchmarks/provenance/extensions.py)
computes the mean of a 256 × 256 float64 array along `x`. Main runs the
routine in the Manager. The branch starts a separate interpreter on the
first call and reuses it for the next 25 calls. The cost of isolation is
visible at startup and while the worker remains active.

| Measurement | Main | Section 35 |
| --- | ---: | ---: |
| First call, ms | 7.43 (6.84–10.33) | 1,025 (927–1,035) |
| Warm median, ms | 3.05 (2.29–3.18) | 3.44 (3.30–3.46) |
| Added active footprint, MiB | 0.20 (0.19–0.27) | 153.00 (152.94–153.53) |

The worker exited 5.303 s (5.296–5.304) after the last call. The next call
started another worker. Closing the execution controller released it in
0.25 s (0.25–0.30). After either exit the Manager footprint was within
−8.52 to +0.53 MiB of its initial value.

### Dependency and save measurements for section 33

These measurements compare main (`9b62b1e34`), section 32 (`4635328c3`)
and the section 33 changes. Each column gives the median and range of
three runs in fresh processes on one M1 Pro. Runs alternated between
versions. They used Python 3.14.3, NumPy 2.3.5, xarray 2026.7.0,
PyQt6 with Qt 6.11, `QT_QPA_PLATFORM=offscreen`, `PYTHONHASHSEED=0`,
`OPENBLAS_NUM_THREADS=1` and `NUMBA_NUM_THREADS=2`.

| Work | Main | Section 32 | Section 33 |
| --- | --- | --- | --- |
| Index 1,000 rows, ms | 16.72 (16.56–16.98) | 1.19 (1.19–1.22) | 0.47 (0.46–0.47) |
| Index 10,000 rows, ms | 27.34 (27.01–27.58) | 12.03 (11.96–12.14) | 4.83 (4.82–4.88) |
| Check one branch at 1,000 rows, µs | 1.73 (1.72–1.79) | 4.13 (4.12–4.17) | 1.09 (1.08–1.10) |
| Check one branch at 10,000 rows, µs | 7.64 (7.64–7.69) | 10.22 (10.21–10.30) | 1.08 (1.08–1.10) |
| Index peak and retained memory at 10,000 rows, KiB | 3,817 and 3,734 | 435 and 305 | 434 and 102 |
| Prepare one 32 MiB checkpoint, µs | 24.13 (23.33–25.58) | 798.79 (798.50–801.29) | 21.00 (20.75–22.38) |
| Checkpoint peak and retained memory, bytes | 4,956 and 4,190 | 33,560,877 and 33,560,055 | 4,273 and 3,551 |

For the index, use independent source and result pairs with one live
input each. Use a shared 4 × 4 array and lightweight window records.
Prepare the script inputs on main or the graph entries on the branch
before timing. Register the rows with `note_uid` and request the first
source's dependents. Then check its dependents, the result's dependency
on the source and its status 10,000 times. Warm up once and repeat five
times. The Manager now skips the drained queue on subsequent lookups.
The index numbers exclude creation of the graph, windows and arrays.

For the checkpoint, use one 2,048 × 2,048 float64 array without coordinates.
Prepare a revision write 15 times after one warm-up. Main uses its revision
store. The two branch versions use a checkpoint held only by the graph.
Main and section 33 shared the captured buffer. Section 32 copied the
buffer. Memory figures use `tracemalloc` in a separate
pass after capture. Retained memory includes the live index or pending
write. Collection after release left 64 traced bytes in each case.

For the Manager check, open a 512 × 512 float64 scan and publish the
scan plus one from the console. Prepare four save snapshots. Close both
windows, process deferred events and collect garbage. Repeat 12 times
after one warm-up in each of three processes. The median snapshot time
was 2.005 ms (1.895–2.098) in section 32 and 1.911 ms (1.806–1.929)
in section 33. All 72 measured buffers per version were released.
Resident memory growth after the final close ranged from 3.39 to
4.11 MiB and 0.61 to 5.50 MiB respectively.

Repeat with 36 cycles. In the first three processes per version, resident
memory growth from warm-up was higher in section 33 (4.39–8.47 MiB)
than in section 32 (1.08–2.64 MiB). Three more processes per version
recorded absolute resident memory before opening the windows, during
the save and after close. The difference reversed. In those runs,
section 32 peaked at 500.66–503.28 MiB and ended at 500.66–503.27 MiB.
Section 33 peaked at 497.39–499.34 MiB and ended at 497.38–499.33 MiB.
All 432 tracked buffers per version were released across the 36-cycle
runs. Process memory varied too much to claim a general reduction.
The snapshot measurements exclude disk writes, live acquisition and
arrays larger than available RAM.

### Filtered replacement measurements for section 34

Use the same machine and environment as section 33. Open a 4 × 384 × 384
float64 scan of random values. Normalize along the last dimension by
subtracting the minimum. In the Aggregate dialog, select the mean over
the first dimension and replace the window. Save a new workspace, close
the window and save a new empty workspace. Repeat with Dask chunks of
4 × 128 × 128 and automatic loading disabled.

Each version ran in three fresh processes. The order of the versions
rotated. Each process discarded the first run for each backend.
The table gives the median of the three process medians. Each process
ran six measured cycles per backend. Times in parentheses give the range
of the three medians. Replacement includes the dialog's acceptance and
publication. Saving includes writing a new file.

| Measurement | Main `9b62b1e34` | Section 33 `3208be05f` | Section 34 |
| --- | --- | --- | --- |
| NumPy replacement, ms | 24.38 (22.48–24.84) | 23.34 (23.17–25.79) | 23.35 (22.71–24.83) |
| NumPy save, ms | 41.81 (40.42–45.67) | 66.33 (64.76–73.37) | 42.80 (42.54–45.70) |
| NumPy workspace, MiB | 4.845 | 8.713 | 4.844 |
| Dask replacement, ms | 104.18 (98.85–106.85) | 98.91 (98.42–108.70) | 98.48 (96.52–106.95) |
| Dask save, ms | 86.88 (83.56–89.69) | 91.94 (88.89–103.15) | 81.99 (74.30–88.65) |
| Dask workspace, MiB | 5.779 | 9.485 | 5.688 |

The revision store held 5.625 MiB of array values on main, 10.125 MiB
in section 33 and 5.625 MiB in section 34 after each replacement.
The 4.5 MiB difference is one filtered scan. Main stored eager arrays for
both backends. Sections 33 and 34 kept Dask checkpoints chunked. For Dask
these sizes describe the logical arrays. They do not measure resident
memory. All three versions started eight Dask computations per Dask
replacement and none per NumPy replacement.

After save and close, all 252 tracked array objects across the three
versions were released. Each store held zero array bytes and each new
empty workspace occupied 9,242 bytes. An existing workspace can still
contain older generations. These measurements do not cover compaction,
the cost of explicitly replaying a filter or long acquisition sessions.

### Verification of the first three milestones

The local PyQt6 runs passed 1,291 tests in the broader selection, 412 in the
workspace and update selection and 133 in the final window and dialog
selection. These groups overlap. Ruff, package and test import checks, mypy,
test partition and the HTML build passed. [CI on the Reload commit](https://github.com/kmnhan/erlabpy/actions/runs/49084638073)
passed. Use the [current PR checks](https://github.com/kmnhan/erlabpy/pull/682/checks)
for both bindings at the latest revision.

### New top-level results

On macOS with Python 3.14 and PyQt6 offscreen, the table shows the median
time in milliseconds from accepting the dialog through processing pending
Qt events. Parentheses give the range of process medians. Compare main
(`9b62b1e34`) with the transform milestone in this PR. The middle column is
a separate control from the branch before these changes (`94bb5bbab`).

| Action | Main | Before these ports | After these ports |
| --- | ---: | ---: | ---: |
| Concatenate | 152.6 (139.4–153.2) | 146.6 (145.2–152.4) | 150.7 (136.7–151.7) |
| Rotate | 138.4 (131.4–142.8) | 134.8 (133.5–136.0) | 133.3 (123.0–140.9) |
| Symmetrize | 139.2 (135.9–149.6) | 138.9 (136.3–141.1) | 137.5 (124.9–144.1) |
| Rotational Symmetrize | 138.8 (134.1–145.2) | 134.9 (133.8–139.6) | 136.8 (124.1–140.6) |

Use `QT_API=pyqt6 QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2`.
Open three 256 × 256 float32 ramps with offsets of 0, 1,000 and 2,000 and
both axes from −1 to 1. Concatenate all three. For each transform, use the
first row. Rotate by 24°, use a fold of three and keep other defaults.
Time `dialog.accept()` and three Qt event processing passes. Check each
array against the public calculation and close the result. Warm up each
action once, then repeat six times per process. Alternate main and the
candidate in both orders for four processes each. The earlier control used
three processes.

The timing ranges overlap. All 96 measured result buffers per side were
released after close and collection. Peak resident memory above warm-up
varied by 26.0–45.7 MiB on main and 43.9–45.4 MiB after the ports. Settled
growth was 15.9–45.7 MiB and 43.9–45.4 MiB respectively. These short runs
do not establish a memory plateau or a speedup. Keep long sessions, large
lazy arrays and batch updates in the performance work above.

### Earlier evidence

These measurements describe specific earlier workloads. They provide
references for future comparisons.

- A fixed one-edge Refresh took about 0.185 ms with 1,000 and 10,000 entries.
  Refresh with 10,000 pending rows opened no unrelated datasets.
- An 11-step interpolation with two original inputs stored 13 revisions.
  Executed Copy Full Code reproduced the displayed result after reopen.
- The growing-grid workload retained 85,056 bytes unfiltered and 90,688 bytes
  filtered. Earlier Auto runs recorded cursor gaps of up to 140 ms. Keep
  measuring responsiveness separately from numerical throughput.
- In the accepted macOS worker comparison, the first job took 928 ms and the
  warm median was 2.31 ms. The active worker added about 153 MiB. That memory
  was released after the last owner closed.

The [earlier record](https://github.com/kmnhan/erlabpy/blob/0a6490f4a315dbd807dcceb1a3633c914c1df38b/.agents/plans/provenance-redesign.md)
preserves the [integration cases](https://github.com/kmnhan/erlabpy/blob/0a6490f4a315dbd807dcceb1a3633c914c1df38b/.agents/plans/provenance-redesign.md#manager-operation-contract),
[measurements](https://github.com/kmnhan/erlabpy/blob/0a6490f4a315dbd807dcceb1a3633c914c1df38b/.agents/plans/provenance-redesign.md#performance-and-large-workspaces)
and [caller inventory](https://github.com/kmnhan/erlabpy/blob/0a6490f4a315dbd807dcceb1a3633c914c1df38b/.agents/plans/provenance-redesign.md#finding-and-retiring-the-old-paths).
For the Stage 3 prototype's console behavior matrix, see
`git show 71ee41ee:.agents/plans/provenance-redesign.md`, lines 233–289.
