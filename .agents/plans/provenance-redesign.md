# ImageTool provenance redesign

A user with a stale result needs to know which inputs produced the data on
screen, which inputs Refresh will use, and which windows an update may change.
The Manager must show these answers even after a workspace is reopened. A
contributor should be able to add an ordinary calculation without deciding
those rules again.

The next steps for [PR #682](https://github.com/kmnhan/erlabpy/pull/682) are
to protect cursor positions during Reload, submit Concatenate through the
graph, then move a family of ordinary transforms together. Review what code
these changes remove before expanding the framework again.

## Starting point

At `0a6490f4a` the Qt-free graph, shared call definitions and Manager commands
are in use. Migration is partial. Track two decisions separately for each
action. What defines the calculation for execution and Python export? Who
selects its inputs and publishes the result?

| Action | Calculation and export | Manager action |
| --- | --- | --- |
| Interpolate → From ImageTool | One public `interp_like` call | Submits the displayed scan and target to the graph. |
| Shift with an offset ImageTool | Separate execution and Python methods still implement the sign choice | Submits both source arrays to the graph. |
| Concatenate | One ordered `xr.concat` call | The dialog still gathers arrays, computes the result and builds a legacy record. |
| Ordinary transforms | Many still define execution and export separately | The common dialog can append some replacements to a graph recipe. Other paths still compute first and compose history afterward. |

The [operation inventory](../../tests/interactive/imagetool/provenance_ports.csv)
lists 53 operations and the `source_view` marker at this revision. Twelve use
the shared call or assignment classes. Two production dialogs call
[`submit`](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
directly. Track adoption separately at each level. A dialog, editor or worker
can still choose its own inputs after its operation has a shared definition.

Native workspaces preserve recorded applications and future bindings for
migrated paths. The Manager still exports compatibility records and accepts
legacy inputs. A legacy prerequisite can publish separately during an update.
Keep that limit explicit until its last caller moves.

## Next milestones

### 1. Protect every view affected by Reload

Reload an interpolation on a fixed target grid after recalibrating the scan
so that its old axis values are missing. The interpolation still fits its
old view. The scan can lose its cursor positions without warning. Reloading
the file window directly also bypasses the current check.

Have the [graph](../../src/erlab/_provenance/_graph.py) identify all existing
windows the staged command would replace. Let the
[Manager](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
apply the existing [cursor compatibility rule](../../src/erlab/interactive/imagetool/slicer.py)
to each one before publication. Identify the views that would reset and why.
Keep the prompt and the user's choice in Qt.

- **Replace and Reset View** publishes the approved changes together. Preserve
  compatible cursors and reset only the incompatible views.
- **Open as New** opens the requested result with its new inputs. Preserve all
  original windows, bindings and cursors, including with Auto enabled.
- **Cancel** leaves the graph and views unchanged. A compatible update needs
  no prompt.

Cover the upstream case and direct file Reload through the applicable menu
and badge actions. Check the affected windows and revision IDs. Reuse the
existing result-grid coverage. Continue to Concatenate once these cases work.

### 2. Submit Concatenate through the graph

[`ConcatOperation`](../../src/erlab/_provenance/_operations/_analysis.py)
already describes the calculation. Change
[`_ConcatDialog.accept`](../../src/erlab/interactive/imagetool/manager/_dialogs.py)
to submit ordered source bindings and a separate destination. Remove its
precomputation, notebook naming, provenance assembly and duplicate publication
paths. Preserve the existing options and code approvals.

- Select three distinct rows with a filter that makes source and display
  differ. Open a new result, then repeat with **Replace Source Tool** on the
  second row. Compare both with one independent `xr.concat` expectation in
  selection order. Check repeated inputs A, B, A at the binding level.
- Exercise **Keep Source Tools** and **Remove Source Tools**. Only remove
  sources after success. Protect the replacement, its descendants and any
  ancestor needed to keep it. Failure or cancellation must leave inputs intact.
- Check the recorded operands, executed Copy Full Code and the next update
  after reopen. Include a retained input after its window closes.

Replace test fixtures that still call `_multi_input_operation_provenance`.
Remove the builder from
[`_lineage.py`](../../src/erlab/interactive/imagetool/manager/_lineage.py)
and its [main window delegate](../../src/erlab/interactive/imagetool/manager/_mainwindow.py).
Keep `_show_multi_input_result` while scripts use it. Search for remaining
callers before removing a helper.

### 3. Move one family through the common dialog

Start with **Rotate**, **Symmetrize** and **Rotational Symmetrize**. Each
already has typed options, one public transform and the same
[`DataTransformDialog.accept`](../../src/erlab/interactive/imagetool/dialogs.py)
path. Replace each `apply` and `expression_code` pair with one call definition.
For managed single-window actions, bind the displayed input once and use the
same submission path for child, top-level and replacement results.

Keep validation, names, color settings, axis order and center coordinates,
including a center supplied by dimension name. Preserve console recognition,
batch availability and standalone behavior. Leave batch execution and grouped
edits with their existing handlers until their own migrations.

Use a filtered input and a derived input with Auto enabled. Check one
evaluation per requested result, the displayed array, executed notebook
Python and the next Refresh after a history edit and workspace reopen.
Verify that Replace Current retains the earlier producer and Auto.

Once the common path works, adding Rotational Symmetrize should require
only its operation definition and fixtures. It must add
no operation-specific branch to submission, graph traversal, placement,
Refresh, Reload, history, workspace storage or export.

### 4. Review the cost of the ports

At `0a6490f4a` the branch has added 11,123 lines and removed 2,351 lines in
`src/` since `9b62b1e34`. This includes the graph and new capabilities.
Compare each port with the commit immediately before it to isolate its cost.
Use `git diff --stat <before>..<after> -- src` and inspect the actual callers.
In the PR, name the decisions that disappeared, the shared code added, and
any remaining duplicate path with its consumer and removal condition. Count
tests and documentation separately. A smaller diff alone cannot establish
simpler behavior.

Continue by family if the last transform reuses the same path and the old
decision is gone. If either port needs a new operation-specific branch in
shared code, isolate the missing behavior with a concrete example. Revise
the smallest interface that owns it and retry the same port. Moving the
old decision into a new adapter leaves the port incomplete.

## Review priorities

Review the real action being moved, its inputs and the downstream results it
can change. Reuse passing evidence for unchanged paths. A new finding should
identify the user action, observable consequence and owner of the decision.
Once the acceptance cases for a port hold and the old decision is retired,
move to the next group. Reopen a shared rule only when a concrete workflow
shows it is insufficient.

| Finding | Response |
| --- | --- |
| A supported workflow silently changes scientific data, loses history, resets a view without consent, bypasses code approval or has a reproducible resource regression | Correct the responsible path before calling that workflow complete. If several actions share the faulty rule, fix it once at that boundary. |
| One editor rejects a valid choice or offers an unsupported one | Fix the editor and its capability check locally. Continue independent ports. |
| A failure needs special timing or an extreme input | Record the trigger, impact and next occasion to revisit it. Assess any risk of silent corruption explicitly. Keep independent work moving. |

The cursor reset is the immediate shared issue. Track the following separately
from the next two ports.

- **File Load editor.** Match recorded loaders with explicit chunk sizes.
  Offer only choices the graph can apply. Explain how to proceed when the
  selected loader is unavailable. Check both cases when editing File Load.
- **Concurrent file replacement.** Two reads of different variables in one
  Reload can see different versions of the same file if it changes between
  reads. When revisiting file loading, check that staged reads of one origin
  agree or discard the update. Independent files and pinned inputs are distinct.
- **Numerical limits.** Keep `chunks="auto"` automatic. Distinguish differences
  due to automatic chunk selection, integer conversion above 2⁵³ or small
  filter rounding from a change in the operation, input or explicit settings.
  Escalate a reproducible scientific error with a representative example.
- **Mixed paths.** Revisit lost bindings on Paste of a bound Shift and grouped
  Reload through a legacy slice when migrating those callers. Cover the
  transition from legacy inputs to graph results explicitly.

## Behavior to preserve

### Records and window placement

The [core records](../../src/erlab/_provenance/_records.py) separate a window
from the history of its data.

| Record | Responsibility |
| --- | --- |
| Operation | Defines a calculation with named inputs and validated parameters. |
| Application | Records one execution, including effective settings and the exact revision in each ordered slot. Repeated inputs are valid. |
| Data revision | Identifies an immutable array state. Its producer or a stored array (checkpoint) can supply the value when no window displays it. Such a revision is virtual. |
| Recipe | Defines the next evaluation. `Follow` tracks a window's source or displayed array, `Pin` fixes a revision and `EarlierStep` rebuilds an earlier producer when required. |
| ImageTool entry | Keeps its identity across replacement. Holds source and displayed revisions, the next recipe, Auto, parent and order. |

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

Set A₀ = [10, 20], B₀ = [1, 2] and C₀ = 2 × B₀. Turn Auto off for C.

| Action | B displays | C displays | Inputs used by C | Input for next update |
| --- | --- | --- | --- | --- |
| Create C | [1, 2] | [2, 4] | B₀ | B₀ |
| Replace B with B + A | [11, 22] | [2, 4] | B₀ | B₁ |
| Refresh C | [11, 22] | [22, 44] | B₁ | B₁ |

Save and reopen in the middle row. History, editing and executed **Copy Full
Code** must still explain C₀ even if the caller overwrote B₀. **Inputs for next
update** must identify B₁ and show Auto. Explain an unavailable input and how
to restore or replace it. A failed update leaves C₀ available.
[Graph examples](../../tests/test_provenance_graph.py) ·
[Manager examples](../../tests/interactive/imagetool/manager/test_mainwindow.py)

### Update commands

| Command | Input and publication rule |
| --- | --- |
| History, Copy Full Code and workspace reopen | Use recorded applications and settings. A settings-only edit keeps recorded operands. An explicit edit can rebind an input and rebuild later steps on the selected branch. |
| Refresh | Resolve current bindings and stale prerequisites in dependency order. Use the loaded file versions. Respect pins and evaluate shared producers once per request. |
| Auto | Schedule eligible Refresh commands. Wait at a stale prerequisite with Auto off. Resume when the blocker clears. |
| Reload and Replace | Allow requested file origins to advance. Stage all affected graph revisions and publish approved updates together. Use the same policy from the menu and dependency badge. |
| Reload and Open as New | Keep the advanced inputs with the new calculation. Leave existing revisions and bindings intact. |
| Cancel, failure or superseded work | Discard the staged changes. Preserve the last successful data, history and followers. |

Editing a file load with unchanged settings keeps its revision. Changing loader
settings on the same path requires the recorded version. Choosing another file
rebinds the origin. A retained independent array can still restore an old view.
When replay needs the file, verify its version at read time, including deferred
reads and exported Python. Request a named checkpoint if the source cannot be
verified.

### Defining a calculation

Use [one public call](../../src/erlab/_provenance/_calls.py) or assignment
for execution and notebook export. For example, the ordered slots below
produce `xr.concat([a, b, a], ...)` when the same revision occupies two slots.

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

Capture inputs and execution settings before dispatch. Share owned read-only
buffers. Isolate mutable operands and nested metadata once per distinct
revision. Recheck affected inputs before publication. Preserve authorization
for stored programs, fit expressions and extension loaders. Exporting must
never execute stored code. Registered routines need the recorded context at
import, invocation, worker reuse and deferred computation.
[Code trust](../../src/erlab/interactive/imagetool/_provenance/_trust.py)

## Remaining migration

Move callers in groups that share an input or publication rule. Extend native
[workspace restoration](../../src/erlab/_provenance/_document.py) with each
group. Keep graph records shared by revision ID. A compatibility description
may serve a legacy reader. It must never choose the inputs for a migrated action.

| Group | Behavior that establishes completion |
| --- | --- |
| Other transforms and batch actions | Retire separate execution and export methods where a shared call applies, including the Shift sign choice. Validate all batch targets before publication. An invalid last target leaves the group unchanged. |
| Selections, filters and metadata | Preserve cursor selection, binning, associated coordinates and dimension order. Record accepted filters separately from source data. A preview leaves the accepted result intact. Restore an editable group from any member. Paste and edit affect only the selected branch. |
| File, notebook, server and watched inputs | Capture each replacement once with its effective metadata and display filter. Preserve file selections across Dataset, DataTree and sequence loads. A growing acquisition must remain responsive during slicing and publication. |
| Console | A window handle is live. A calculated result retains its inputs. Editing a `.data` snapshot is independent. Item assignment records an edit. Assigning a plain array creates a checkpoint. Assigning a recorded result preserves its history. Cover `xr`, `era`, repeated operands and `tools.apply`. |
| ToolWindows and figures | A tool edits durable recipes for its outputs. Changing a ktool conversion offset can make an output stale. Restoring it clears that cause. An overlay has no effect. Closing the editor preserves replay. Figure Composer can reference ftool without adding a data edge. |
| Fits and extension completion | Publish only a result that still matches its submitted inputs and settings. Cover out-of-order completion and deferred worker results. Keep approvals tied to the recorded owner. |
| History, status and workspace readers | Derive badges, availability and next inputs from the same graph. Preserve grouped edits, filter order, file versions, layout and Auto across save and reopen. A copied branch follows its own windows and retains external references. Restore a failed workspace replacement with its queued updates. |

### Retirement of legacy paths

For each group, follow the real UI or API action through to publication. Trace
back from the [wrapper](../../src/erlab/interactive/imagetool/manager/_wrapper.py),
[viewer](../../src/erlab/interactive/imagetool/viewer.py) and
[revision store](../../src/erlab/interactive/imagetool/manager/_revisions.py)
to find other writers. Include direct `set_data` and `replace_source_data` calls.
Check readers in the [dependency index](../../src/erlab/interactive/imagetool/manager/_dependency.py),
[history editor](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py)
and [exporter](../../src/erlab/interactive/imagetool/_provenance/_recorded_code.py).

Where an old decision still exists, disable or contradict it **before**
invoking the migrated action. Check the expected result, recorded inputs and
next bindings. Remove obsolete decisions in the same change. Keep explicitly
identified standalone, import or export consumers until their replacements
work. Check for new callers of retired paths in the existing
[module boundary tests](../../tests/interactive/imagetool/test_module_split.py).

### Older workspaces and the default switch

Implement one-way migration last. First verify the native round trip with a
stale result, shared ancestors, pending windows and separate copies of the
same imported workflow. Then import representative old workspaces. Recover
only evidenced file origins, operations, bindings, placement and checkpoints.
Preserve surviving values and descriptive history when a calculation is
unknown. Never infer a data dependency from tree placement.

Before switching the default reader and writer, verify legacy fixtures, trust
decisions and the complete performance comparison. Account for every remaining
managed writer and reader. Retire redundant projections, input planners and
revision bookkeeping as their final consumers move.

## Verification and handoff

Follow [repository checks](../../AGENTS.md#checks). Select cases that
distinguish the old behavior from the new one. Reuse unchanged checks and
exercise Qt lifetime and compatibility paths under both bindings.

- Start from a saved typed record. Compare the calculation and executed Python
  on independent inputs with an independent expected result. Check dimensions,
  coordinates, dtype, values, name and attributes. Include settings or chunk
  boundaries when they affect the calculation.
- For a shared handler, exercise the lifecycle through a representative real
  dialog. Use smaller cases for differences between operations. Keep a mixed
  chain such as Interpolate → Aggregate → Interpolate while the bridge exists.
  Verify that a stale input cannot make a downstream result appear current.
- Commit and push verified milestones to the PR. Summarize the behavior,
  removed paths, remaining limitations and checks at that revision. Link the
  CI results. Distinguish completion of a port from completion of the migration.
  Keep the next action and open decisions in this plan.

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
| Registered extensions | Measure cold startup, warm reuse, active footprint and release separately. Start the worker on demand. Reuse it while settings match. Release it after five idle seconds or when its last owner closes. |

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
