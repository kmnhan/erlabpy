# ImageTool provenance redesign

## Manager operation contract

These cases now run through the Manager before further operation ports.

- Each named input selects a window and its source or displayed data. Placement
  selects the parent or replacement window independently of operand order. Compare
  a submitted Shift with the existing dialog while a display filter is active.
  A hidden input must preserve both roles without opening its window. Replacing
  a current result must preserve its current status.
- A history row identifies the recorded calculation to edit. Edit interpolation
  after Transpose, then change an upstream input. The new method, Transpose, live
  inputs and Auto setting must all survive.
- A workspace preserves the recorded inputs, file versions and execution settings.
  Reopen a result, run Copy Full Code with different settings, and check it against
  the saved data. Replacing the source file must invalidate that copied code.
  Import the workflow twice with a pending method change. Each copy must display
  the old calculation and use its own inputs and new method on Refresh.

The next port also requires these six checks through the Manager.

1. Save an in-memory float32 reduction. Reopen it, run Refresh and execute
   Copy Full Code. Preserve the input's array backend and chunk boundaries.
2. Accept a filter, change the reduction settings, then interpolate and reopen.
   Compare the displayed values, the recorded revision and executed Python.
3. Duplicate a file-backed calculation. Its copied code must reproduce the
   saved data and reject a replaced file. A copied subtree follows its own
   windows and keeps references to inputs outside the subtree.
4. Delete or revert Transpose, edit two interpolation results together, and
   rebind the offset in a submitted Shift. Check the displayed dimensions,
   live operands and Auto after editing.
5. Refresh interpolation through a stale source-linked child. Resolve its
   prerequisites before publishing the new result.
6. Open two files and save before the first calculation. After reopening,
   interpolate with a hidden target and execute the version-checked file loads.

### Update commands

For graph-owned results, the graph resolves inputs and stages revisions before
the Manager publishes an update. The menu and dependency badge use the same
Reload path.

| Command | Input and publication rule |
| --- | --- |
| History edit, Copy Full Code, workspace reopen | Use the recorded revisions. Rebind an input only when the edit requests it. |
| Refresh and Auto | Use current window bindings and recompute stale derived inputs at the loaded file versions. |
| Reload and Replace | Advance the requested file origins and commit the approved result and upstream updates together. |
| Reload and Open as New | Publish a separate result. Its advanced inputs stay with that calculation, and existing windows keep their revisions and bindings. |
| Cancel | Discard the staged revisions and window updates. |

The transaction covers graph-managed updates. A legacy prerequisite can still
publish through its Manager handler.

Verify Shift with a replaced scan file and a changed offset. Refresh and Auto
must use the loaded scan. Reload must advance it, and later Refresh and workspace
reopen must retain that version. With Auto on, open a reloaded interpolation as a
new window and confirm that neither the original result nor its live grid changes.
Edit an earlier Shift after its live offset changes coordinates. Keep the recorded
offset when only the parameters change. Reload a transposed file and verify its
File Load row, Revert, and executable Copy Full Code after workspace reopen.
Submit unchanged file-load settings after the disk file changes and verify that
the result stays at its recorded revision. Changing loader settings on the same
path requires the recorded file version. Choosing a different file rebinds the
origin and replays the recorded operations in the same graph.

### Shared calculation lifecycle

A graph-owned result keeps its history through the Manager's normal commands.
Moving a window changes its placement. Editing a calculation publishes its data
and recorded dimensions together. Refresh and Reload resolve both graph and
source-linked inputs before they use the result.

- Filter an in-memory Dask scan, interpolate, save and reopen. Execute Copy Full
  Code with the saved checkpoints and compare the array to the original display.
  Repeat after duplicating the window and after changing the layout with Load
  into Memory or Set Chunks.
- Refresh through Interpolate, Aggregate and Interpolate after changing the
  original scan. Reload through an Aggregate child after replacing its source
  file. Repeat with hidden windows after reopening. A history edit to a stale
  result must leave the downstream steps stale until their inputs are current.
- Duplicate a file-backed interpolation and promote it. Verify its live bindings
  and Auto, then replace the file and run the copied code.
- Delete an accepted display filter, revert to a calculation before the filter,
  and paste a metadata step. Apply Aggregate with Replace Current. The remaining
  calculations must keep their live inputs and reproduce the displayed data.
- Delete Transpose from a file-backed scan. The viewer and recorded revision must
  restore the same dimensions. Verify input roles and result placement through
  the production Shift dialog.

## Framework fixes before further operation ports

- Replay an archived revision from its recorded application. Refresh uses its current
  recipe. Verify both values and execute the archived revision's notebook code.
- Resolve open and closed inputs consistently. Historical edits must report stale
  inputs, and closing the last blocking window must resume queued Auto work.
- Keep the producer when a managed result is transposed. Check the displayed array,
  its copied Python, Undo and Redo, the next Refresh and the Auto setting.
  A filter must keep the dimension order in which it was applied, including after
  reopening the result. Float32 Gaussian filtering exposes a change in that order.
- Keep one compatibility record per revision. Check shared interpolation operands,
  workspace reopen, clipboard transfer and standalone ImageTool files. Importing
  the same workspace twice must keep the two sets of window bindings independent.
  A console assignment that removes a self-reference must still track upstream
  inputs. Keep extension requirements and code approvals tied to the recorded owner.
- Use the original worker context when evaluating deferred extensions. Compute the
  same chunks after changing the caller's working directory and module search path.

An 11-step interpolation chain with two original file inputs saved 13 distinct
input and result revisions. The final producer occupied 987 bytes of compact
JSON and referred directly to its two operands. After an upstream signal changed,
Copy Full Code from the reopened workspace emitted 11 interpolation calls and
reproduced the original displayed array.

## Earlier framework milestones

The integrated review at `7de1ab29` found cases where the Manager, graph
and extension worker used different inputs for one action. The steps below
track the framework changes and the checks that exercise them together.

| Step | Contract | Verification |
| --- | --- | --- |
| 1. Own revisions and notebook names | A checkpoint owns its categorical labels. The name dialog and exporter use one Python identifier rule. | A producer overwrites its numeric labels. Copy Full Code is executed after the dialog rejects an invalid or reserved name. |
| 2. Compose the displayed result | An entry holds its raw and displayed revisions. Its source recipe and Auto setting survive an accepted filter. An edit declares which role it consumes. | Accept, change and clear a filter on a stale interpolation. Rename its raw source and edit its displayed values. Run the copied Python, Refresh, Auto and Reload → Open as New. Close one of two windows that share a revision. |
| 3. Record file ingress and edits | Keep the verified file read, selected array and subsequent typed operations in the graph. Publish the complete source and display together. | Execute copied code after a rename, transpose, filter and literal item assignment. Replace the file, Reload and check edited and untouched cells. An unsupported value uses the exact named checkpoint. Rejecting a staged edit leaves the former revision set intact. An in-memory source that arrives filtered keeps its raw checkpoint and the accepted operation, including when a different filter is being previewed. |
| 4. Replace a document as one transaction | The document owns its graph and revision store. A failed Replace restores both and resumes its queued work. Successful Replace releases the outgoing document. | Replace a workspace while a filtered interpolation has Auto queued. Check restored revision IDs, values, bindings and the next update. Check release of windows, scientific arrays and file handles. |
| 5. Unify extension requests | Source and packaged interpreters share one worker protocol. Working directory, module search order and execution settings take effect before decoding the job. Deferred work retains Dask scheduling annotations. | Run eager and deferred jobs in a real Manager. Exercise a distributed retry, a fork during a request, a daemon process and a startup failure followed by recovery. |
| 6. Verify the integrated contract | Verify the combined workflows on both Qt bindings, supported dependencies and shipped executables. Measure the affected workloads. | The [pull request](https://github.com/kmnhan/erlabpy/pull/682) tracks the full suite and checks on the current revision. The [package build](https://github.com/kmnhan/erlabpy/actions/runs/44991882732) computes an extension result on Windows and both macOS architectures. |
| 7. Bound streaming memory | One publisher records each new input. A consumer can keep an old result and the inputs used to make it. | Grow both grids 12 times. Count the retained arrays and bytes. Repeat with an old result held across eight target replacements and resolve its original values. |
| 8. Release checkpoints when the last owner finishes | A row keeps its displayed input after its last follower closes. A graph reader or a workspace transaction can retain the old input through a later change. | Replace the remaining source and check that its old array is freed. Hold the old grid across row closure. Refresh twice with a workspace transaction holding the original result and its inputs. |

The source and display ownership changes are in `f9ed5adb`, `8fc1bc3f` and
`99831790`. A pinned input used only by a pending edit survives closing its
window and making another edit. The file lineage and document transaction
changes are in `d7e14610` and `279b6b65`. The name dialog and checkpoint fix
is in `e566fb9a`. On PySide6, 1,127 Manager provenance, main window, console
and workspace checks passed. The file, filter and literal assignment tests
also passed on xarray 2024.10 and Dask 2024.4.1.

The worker in `4bafbc5e` enters the packaged Manager before constructing a
window. It shares the same startup, run and shutdown paths with the source
interpreter. A failed startup releases the process and permits a new request
in `d2c31655`. The extension module passed all 88 tests with subprocess
coverage. The full macOS ARM Manager ran an eager job and a deferred job.
A coverage run also identified a test that imported pytest’s copy of the test
module in a spawned daemon. The daemon now receives the executable command
as data and imports the installed library independently. The packaged build
at `e1ff30f9` passed on Windows, Apple silicon and Intel macOS. On each
platform the worker imported the bundled scientific libraries under the
recorded settings and computed the two expected Dask chunks.

The full PyQt6 run also found a store test double that described superseded
revision fields and a test tool that initialized itself through a reloaded
Qt class. The store test now consumes current bindings from the window.
The tool uses its own superclass. The store and wrapper modules passed
199 checks, and the sequence that reloads Qt utilities before exercising
the four tool outcomes passed. The corrected full local PyQt6 suite passed
11,911 tests, with 15 skipped.

At `8fee21a0`, initial observation uses the same source and displayed roles
for in-memory and file inputs. Copy Full Code on an already-filtered source
and on its interpolation child executes with the original raw input. Closing
the last child preserves the source’s export. A different active preview
leaves the accepted filter intact. The graph, Manager and rollback selection
passed 212 tests under each Qt binding.

The live acquisition benchmark exposed an ownership error in that change.
After 12 updates, the Manager retained 986,976 bytes of ordinary input and
result data. The graph now records new values for its live entries. A legacy
consumer of an old result keeps the source and target used to produce that
result. Each later target replacement publishes one new checkpoint.
Closing the last follower also exposed a 67,072-byte source checkpoint that
outlived a subsequent source replacement. The current source binding and
the legacy source history now have separate lifetimes. The first replacement
releases both the old DataArray and its signal buffer. With an old
interpolation held by a workspace reader, the same three historical
checkpoints survive all later inputs and still reproduce the original values.

### Measurements after the integrated review

- A fixed one-edge Refresh took a median of 0.185 ms before and 0.184 ms after
  the rewrite with 1,000 entries. With 10,000 entries it took 0.185 and
  0.186 ms. These are the medians of three alternating pairs.
- Both grids grew in 12 batches. In Auto, each raw and filtered publication
  matched an independent xarray calculation. Manual mode kept its first
  display until Refresh. The final filtered 44 × 16 float64 array required
  one extra 5,632-byte display buffer. Across 16 matched runs with 104
  checked publications, the final ordinary result retained 85,056 bytes in
  seven buffers. The filtered result retained 90,688 bytes in eight.
- A failed Replace with 128 hidden rows restored all three live revisions.
  Successful Replace released every outgoing scientific buffer. Across six
  additional accepted pairs, median peak physical footprint changed by
  −0.10 MiB. The median change through Manager shutdown was −0.15 MiB.
  Individual peak differences ranged from −0.88 to +3.02 MiB on this host.
- Against `7de1ab29`, 300 alternating warm Manager worker submissions gave
  median times of 2.538 and 2.637 ms and 90th percentiles of 3.203 and
  3.347 ms. A 32 MiB eager input took 15.36 and 14.04 ms. For a 64 MiB
  deferred output, constructing the graph took 11.05 and 12.78 ms. Computing
  an 8 MiB selection read one block and took 30.58 and 27.32 ms. Cold startup
  differences ranged from −320 to +118 ms under concurrent load. These runs
  do not establish a change in cold startup time.

## First milestone

Define and test the Qt-free contract for a provenance operation across the whole
catalog. A contributor should be able to read one operation definition and answer
three questions. Which inputs does it consume? What Python calculation does it
perform? Which DataArray does it return? Adding an operation should require no
changes to Refresh, Copy Full Code, window placement, or the graph traversal.
Built-in operations must stay as fast as the pre-redesign implementation or
get faster, with equal or lower peak and retained memory. Registered extension
routines have a separate [worker budget](#extension-measurements) because their
imports and deferred calculations must use the recorded settings. Apply the
[performance criteria](#performance-and-large-workspaces) from the first
milestone onward.

Stage 1 (`7d3f7541`) and Stage 2 (`d7c4329b`) provide the revision graph on
main `9b62b1e3`. The first Manager integration covers **Interpolate → From
ImageTool**. Other producer paths still use the existing provenance system. The
Stage 3 prototype is preserved at `71ee41ee`. Its tests and console behavior
matrix can be recovered from that commit.

## The model

| Concept | What it means |
| --- | --- |
| Operation | A reusable calculation with named input slots and validated parameters. It knows how to describe the calculation without access to a window, revision ID, or notebook variable name. |
| Application | One use of an operation with its effective parameters, execution settings, and exact revision in each ordered input slot. The result revision points to this application as its producer. Each slot is one incoming edge. Two slots can use the same revision. |
| Recipe | The operation and the bindings for its **next** evaluation. A slot can follow a live entry, pin a revision, or rebuild an earlier producer. Evaluating the recipe produces a new application. |
| ImageTool entry | A stable window identity with a displayed revision, pending recipe, Auto setting, and tree placement. A revision becomes virtual when no entry displays it. It can still supply data through its producer or a checkpoint. |

This is the existing distinction between `Recipe`, `Application`, and
`ImageToolEntry`. Extend these records in place. For ported operations, `Application.apply()` and `Application.code()` use the
same call description and the settings recorded when the recipe was created.
[Graph records](../../src/erlab/_provenance/_records.py) ·
[Graph commands](../../src/erlab/_provenance/_graph.py)

## How to define an operation

For a built-in transform, the definition constructs **one call** to a public
function or method. Its arguments are ordinary typed values and explicit input
references. References can occur inside lists, tuples, and mappings. Captured
literals retain their types. A string parameter stays a string even if its text
matches a slot or notebook name. The operation type registered by installed
code determines the callable. The saved record contains its stable type and
fields. The call description is derived from those fields.

The concatenation operation builds its call from the ordered slots. Constructing
the call performs no calculation. [Call definitions](../../src/erlab/_provenance/_calls.py)

```python
def invocation(self) -> Call:
    slots = ("data", *self.input_slots())
    arrays = [InputRef(slot) for slot in slots]
    return Call.function(xr.concat, args=(arrays,), kwargs=self.kwargs)
```

If the bindings are A₀, B₀, A₀, execution passes those three arrays to
`xr.concat` in order. Given notebook names `a` and `b`, Copy Full Code emits
`xr.concat([a, b, a], ...)` with the same keyword arguments. The ellipsis here
stands for the captured options. Name allocation, imports, and literal formatting
belong to the exporter. Validation, editor controls, and labels can continue to
use the existing typed fields. [Existing concat implementation](../../src/erlab/_provenance/_operations/_analysis.py)

Keep the call description small. For a calculation that requires branching,
numerical guards, multiple statements, or selection from a tuple or Dataset,
use an ordinary Qt-free Python function that returns the intended DataArray.
Reuse an existing public API when it already owns the behavior. For example,
normalization's near-zero denominator rule belongs in one numerical function
called by both live execution and exported Python. For an existing public
setter, describe its receiver, attribute, and value once. The executor applies
it to an isolated result and the exporter can show the same assignment directly.
Other compound mutations can return the updated array from a public function.
Use a sequence of graph applications when intermediate results
are themselves user-visible or editable steps. An editor may group those steps.

**Porting an existing transform.** Keep its stable type name, settings schema,
input roles, authoring behavior, and any code-trust requirements. Replace its
numerical `apply` and handwritten Python emitter with the call definition. Port
its existing public-behavior examples to the shared test described below. A
future built-in of the same form supplies only its definition and fixtures.
[Operation catalog](../../src/erlab/_provenance/_operations) ·
[Operation registration and serialization](../../src/erlab/_provenance/_model.py)

### Python readability is an acceptance criterion

Centralize the meaning of inputs, execution, and publication in
`erlab._provenance`. Keep numerical algorithms in their natural domain modules
and UI choices in ordinary Qt code. Use explicit parameters, named functions,
normal imports, and small typed records where they clarify ownership. A few
similar lines of UI wiring are acceptable. Each abstraction must remove a real
decision that callers would otherwise have to repeat.

For built-in operations, reject expression strings passed as arguments, overloaded
operators used to construct a hidden language, caller-frame inspection, runtime
monkey-patching, and generating Python text to execute the live calculation.
Stored user programs have their own explicit execution and trust boundary.
If a port needs branching, write a normal Python function with that branching.
If a backend has a genuinely different calling convention, use a small named
adapter with a direct call.

Review a representative port and its emitted notebook Python next to the
equivalent handwritten calculation. A reviewer must be able to follow the inputs,
the actual callable, its result, and its publication using ordinary Python
control flow. The exported code should be something a user could write with the
public API. A port that needs a private language or obscures these steps fails
review even if the tests pass. [Repository code contracts](../../AGENTS.md#code-contracts) ·
[Generated-code conventions](../generated-code.md)

**Imports.** Use explicit absolute imports in implementation and test `.py`
files touched by the rewrite. Prefer `import erlab` for public APIs exposed
through `lazy_loader`, and resolve the qualified callable when the operation
needs it. For private dependencies, import from the owning module by its full
name. Keep type-only dependencies under `typing.TYPE_CHECKING` where appropriate.
Qt adapters import top-level modules from `qtpy`, such as
`from qtpy import QtCore, QtWidgets`. The provenance core must import and run
with Qt blocked. Preserve Ruff's import sorting and the cold-import tests.
[Repository import conventions](../../AGENTS.md#code-contracts) ·
[Qt code standards](../../docs/source/contributing/development.md#code-standards)

Run `prek run absolute-package-imports --all-files` for package code. Run
`uv run ruff check --select TID252 --config 'lint.flake8-tidy-imports.ban-relative-imports="all"'`
with the affected rewrite test file paths as arguments. This also catches
single-dot sibling imports. The `__init__.pyi` files read by
`lazy_loader.attach_stub` use its required relative export declarations.

## Where inputs and execution come from

- **Arrays and files.** An incoming array establishes a source revision. A file
  node and load edge record the file identity, loader, arguments, and selected
  output, including a selection from a Dataset, DataTree, or sequence. Reload
  can reread the origin. Historical replay uses the recorded file version or an
  identified checkpoint. A value with incomplete history remains usable with its
  known origin visible.
- **Stored programs and extensions.** The recorded program text or identified
  routine is already the calculation. Give it explicit input bindings and an
  output. Retain authorization for stored code, fit expressions, and extension
  loaders. Exporting describes the program without executing it. Use the same
  program or versioned routine when the calculation actually runs.
  Bind the execution settings before module initialization, on re-use of a
  worker, and when a deferred task runs. Surface an unavailable dependency and
  the available recovery action. [Execution](../../src/erlab/interactive/imagetool/_provenance/_execution.py) · [Code trust](../../src/erlab/interactive/imagetool/_provenance/_trust.py)
- **Ownership and publication.** Protect a mutable source before its producer
  can reuse the buffer. Preserve stable lazy backing and validate recorded file
  versions when chunks are read. Read-only operations can share owned inputs.
  Isolate every operand a calculation can mutate, including its mutable
  metadata. Preserve repeated references to the same operand within that call.
  Capture operands and settings
  before dispatch. Evaluate once, verify the affected revisions at commit, then
  install the result and its application together. A failed, cancelled, or
  superseded installation preserves the previous result, history, and followers.
  These rules apply equally to a synchronous method and a worker result.

## Framework acceptance

1. **Account for the catalog.** On the rebased foundation there are 50 built-in
   operation types plus the internal `source_view` marker in the loaded registry.
   Check the registry and the separate source, setup, script, and replay dispatch
   paths. For each entry, identify the public call, existing program or source
   boundary, or presentation role that preserves its behavior. Record any case
   that needs another mechanism and why. Derive this coverage check from the
   registry so a future operation makes an omission visible.
2. **Exercise the same interface across different behaviors.** Build a small
   parameterized suite with real representatives of a method, a function with
   ordered or repeated inputs, a numerical helper, a mutating operation, and a
   fit or other calculation with a selected output. Cover file ingress and an
   authorized program or extension through their own execution boundaries. For
   each replayable case, start from the saved typed record, run the calculation,
   and execute its emitted Python on independent inputs without Qt or a Manager.
   Compare both results with an independently specified expectation, including
   dtype, dimensions, coordinates, values, name, and attributes.
3. **Test the boundaries that previously disagreed.** Include float32 cancelling
   offsets, guarded normalization, an extension that reads settings at import,
   reuse under a different setting, and deferred computation after ambient
   settings change. Check unchanged source buffers and metadata. Count reads and
   copies with a lazy input when only its coordinates are required. Stage 2's
   eager source checkpoint and per-operand copies are known starting points.
4. **Demonstrate the cost of a port.** Add a further existing operation using
   only its binding to the public calculation and its fixture. Review its diff.
   Its executor, notebook exporter, graph, and Manager command paths must require
   zero operation-specific branches. Show which former execution and code
   generation methods the port deletes. Complete this milestone when each
   execution form has evidence and every catalog entry has a porting route.
   Verify the affected workloads below before closing the milestone. Track
   the remaining production ports separately.

### Implemented paths

- The catalog check covers 51 operations and `source_view`. The [call
  definition](../../src/erlab/_provenance/_calls.py) supplies live execution
  and notebook export for the ported built-ins. Transpose adds one method
  binding to the existing operation. It removes its separate `apply` and
  `expression_code` implementations.
- The [headless parity tests](../../tests/test_provenance_graph.py) restore
  typed records, execute copied Python, and compare both results with an
  independent expectation. They cover rename, transpose, ordered concat,
  affine coordinates, guarded normalization, an accessor setter, both outputs
  of mesh removal, and a selected variable from a file. Mesh removal preserves
  the public tuple unpacking and chooses the recorded array as the result.
- The [Manager integration](../../src/erlab/interactive/imagetool/manager/_operation_graph.py)
  resolves both interpolation inputs from their selected entries. Child,
  top-level, and replacement displays use the same calculation. The historical
  editor and Copy Full Code use the displayed application. Refresh uses the
  current bindings. Both Reload actions open the recorded file once when a
  different, usable file loader is attached to the viewer. If the recorded
  file is missing, both actions identify it and preserve the displayed data.
  The Manager tests also exercise a rejected installation and release of the
  last owner.
- Copied Python for a versioned file calls the public
  [file reader](../../src/erlab/io/utils.py) with the recorded loader, selected
  array and local filesystem identity. Replacing the file after copying the
  code raises an error on the next read. A separate machine or a multi-file
  source without a complete version needs an independent named checkpoint.
- A mutable callback receives one isolated array per distinct input revision.
  It can edit object-valued index members and nested coordinate attributes or
  encoding without changing the source or an existing sibling result.
- The extension tests exercise module initialization, a second submission with
  different settings, deferred computation, and notebook export. The Manager and
  the exported call use the same isolated routine runner.

### Verification of the integration

The full PyQt6 suite passed 11,778 tests with 14 skips on the integrated
code at `e5ae4297`. This includes the corrected legacy Dataset selection,
historical file reads, callback ownership and deferred interpolation chooser.
The chooser and related workspace checks passed 73 tests under each binding.
The file-copy and extension-loader regressions also passed under PySide6.

The experimental branch passed 919 extension, graph, replay and clipboard
tests under each Qt binding. A minimal frozen macOS arm64 executable used the
Manager startup sequence and reproduced both an eager result and three deferred
chunks in a child process. A subsequent test at `229a98a8` built the full
macOS arm64 Manager app with the release spec and a non-editable install.
The packaged Manager loaded a file through IPC, queued both extensions, and
replayed their saved applications. The worker saw the recorded setting at
import, invocation and deferred evaluation. Eager and chunked results matched
the expected values and attributes. The Manager and worker both exited.
Windows and Intel macOS remain unverified.

After the file and chooser changes, 860 experimental extension, graph, replay
and I/O tests passed under PyQt6. All 81 graph tests then passed with the
final numeric ownership optimization. The resulting combined selection passed
861 tests under PySide6. Both branches passed Ruff, mypy, import checks, the
test partition check and the HTML documentation build.

At `2364f80a`, the file, replay and clipboard selection passed 644 tests
under each Qt binding. The experimental branch at `7ec66d52` passed 951
tests per binding with the Manager extension suite included. The workspace
suite passed 1,517 tests with five skips per binding on the initial rollback
change. The final rollback-specific selection passed again after restricting
capture to restorable branches. Both integrated branches passed Ruff, package
import checks, mypy, the test partition check and the HTML documentation build.

### Operation and replay inventory

The [porting inventory](../../tests/interactive/imagetool/provenance_ports.csv)
identifies the calculation or boundary for each registered type. The
`test_porting_routes_cover_the_registered_operations` test checks the inventory
against the loaded registry. A porting route describes work to do. Its numerical,
ownership, and replay tests establish when it works.

The registry excludes some decisions made by the [replay compiler](../../src/erlab/interactive/imagetool/_provenance/_graph.py)
and [replay executor](../../src/erlab/interactive/imagetool/_provenance/_execution.py).

| Existing replay input or node | Destination and evidence required |
| --- | --- |
| `full_data`, `public_data`, `selection` | Resolve the selected source view and its preparation steps when capturing the input. Test a filtered, transposed selection against its expected coordinates. |
| `file_load` | Preserve the loader kind, file version, arguments, selection, and optional cast. Exercise the ERLab loader, local callable, and extension loader. Cover Dataset and DataTree variables, sequence items, and old positional selections. |
| `caller_input`, `external_input`, `live_input` | Supply or request an operand at its declared boundary. Capture the revision before evaluation. Check an unavailable input, two names for one operand, and an editable caller buffer. |
| `operation`, `script` | Use the catalog binding or the authorized stored program, with the ordered inputs and named result. Check the recorded settings, selected output, and denied execution. |
| `setup`, `relay`, `source_view` | Preserve setup information and pass-through relationships during import and export. Check the notebook prologue and the visible source without creating an extra numerical result. |
| Schema-v2 parent context | Recover the saved parent revision or its checkpoint for operations that need it. Test a legacy coordinate operation with distinct parent and current data. |

## Performance and large workspaces

**Baseline.** Compare each migrated path with the same user action on
pre-redesign main (`9b62b1e3` for this branch). Use the same hardware, dependency
versions, backend, arrays, chunking, display settings, and retained history.
Verify the final arrays and completed updates in both runs. For new graph
behavior without a previous equivalent, measure scaling and operation counts.
Record both commits, the workload and the command so the comparison can be rerun.

| Workload | Acceptance |
| --- | --- |
| Many entries, small arrays | Grow a workspace from 1,000 to 10,000 entries, including pending rows, long chains, wide fan-out, and branches with shared ancestors. Hold the affected branch fixed while adding unrelated rows. A local edit, stale-state query, or Refresh should do work proportional to the dependencies it needs. Count entries and edges visited, numerical calls, and rows materialized. Each required shared producer runs once per request. Inspecting one row must leave unrelated pending windows unloaded. |
| Few entries, large arrays | Exercise eager volumes and chunked, file-backed data whose logical size exceeds RAM. Inspect metadata, preview a command, take a plane, and publish a derived result. Count chunks read and full-buffer copies, including coordinates. Metadata queries read zero data chunks. A slice or coordinate-only operand reads only the chunks it needs. Charge viewer rendering separately. Read-only paths reuse owned buffers. Include the cost of protecting an incoming mutable buffer that the producer immediately overwrites. |
| Interactive updates | During a growing acquisition grid, move the cursor while new frames arrive, with filtering and Auto both enabled and disabled. Measure throughput, end-to-end command latency, and cursor-event gaps through capture, calculation, and publication. Report the median, tail, and worst observed gap as well as the final displayed result. Coalesce superseded work and bound the queued frames and worker payloads. |
| Persistence and lifetime | Measure save and reopen time and peak memory with shared data and pending rows. Whole-workspace work should scale with records, edges, and unique payloads processed. Count shared buffers and stored payloads once. Record reachable stored bytes and physical file size after compaction separately. |

**Leak check.** In one long-lived process, hold the surviving windows, undo
history, pins, and active readers fixed. Repeat create → replace → refresh →
close and save → reopen cycles, including failure, cancellation, and superseded
worker results. After pending work drains, count live revisions, unique payload
bytes, queued jobs, open handles, and caches. They must settle with a fixed
workload. Then release the last owner and verify that representative arrays,
windows, and workers can be collected and file handles close. This catches a
leak even when a small test leaves process memory apparently flat.

**Comparison and sign-off.** Keep deterministic visit, copy, read, and lifetime
checks in the test suite. For timing and process memory, alternate repeated
baseline and candidate runs in fresh processes with the same warm-up. Measure
peak and settled process memory across the Manager and its workers as well as
live payload bytes. Record the process-memory metric and how shared pages were
counted. Repeat an inconclusive measurement and report the variation.
A reproducible slowdown or increase in peak or retained memory keeps the
affected milestone open. A gain in one metric cannot offset a regression in
another. Use the affected workloads for each port and the complete set before
switching the default implementation.

The foundation already tests a 1,100-entry chain and diamond, lazy status queries,
Auto coalescing, and release of retained revisions. Extend these checks through
the Manager and workspace so they also catch hidden work in the UI and storage.
On macOS arm64, eight alternating pairs on a 1,024 × 1,024 interpolation
gave 177.63 ms on main and 178.28 ms on the integration snapshot. Paired changes
ranged from −13.4% to +9.2%. Eight pairs on a 2,048 × 512 input gave 111.82 ms
and 114.52 ms. Both stores together retained two unique buffers, totaling
10 MiB, after each result window closed in the latter workload. Timing varied
between processes. A fixed one-edge refresh took about 0.17 ms with either
1,000 or 10,000 unrelated entries. This measurement covers graph evaluation.
A further eight pairs measured the macOS physical footprint, including compressed
pages. The median paired differences were +0.20 MiB for both peak and settled
memory and −0.03% for latency. The two versions retained the same six arrays
after window close in that workload.

The live Rename action measured 0.958 ms on main and 0.995 ms on the candidate
across eight process pairs. Paired changes ranged from −13.6% to +14.1%.
Direct replay of the small method had a measurable cost, 1.37 µs on main and
1.52 µs with the general positional method binding. Transpose measured 32.12 µs
and 31.76 µs. These direct measurements exclude window publication.

For registered routines, measure first use, warm reuse, active memory and
release separately as described in [Extension measurements](#extension-measurements).
[Graph tests](../../tests/test_provenance_graph.py) ·
[Pending previews](../../tests/interactive/imagetool/manager/workspace/test_pending_preview.py) ·
[Workspace storage](../../tests/interactive/imagetool/manager/workspace/test_storage.py)

### Pending windows and live inputs

A real workspace test on the ordinary integration used 1,000 and 10,000 pending
rows and one active interpolation. Each of four Refresh commands ran the
interpolation once, produced the expected data, and opened zero unrelated
datasets. Opening details for a pending row read its coordinates and its
16 × 16 preview. The other rows stayed unloaded.

A separate save and reopen test kept two inputs, one interpolated child and
1,000 hidden rows with shared data. Across six cycles per revision, median
save and reopen times were 0.97 s and 18.25 s on main and 0.93 s and 17.19 s
at `1e12fdbe`. Both stored 5,888 array bytes in 12 distinct datasets. Each
compacted file occupied about 7.34 MiB with its per-row metadata. Median
reopen peak RSS was 586 MiB on main and 585 MiB on the integration. Both
released all fixture file handles when the Manager closed.

Replacing an unassociated, dirty, or same-file document uses a separate
rollback backup. Its earlier serializer opened one window per pending image.
With 1,000 shared rows the run reached 3.42 GiB RSS and was stopped after
9 min 12 s. The revised backup reads shared HDF5 variables once, keeps the
per-row settings and can restore the captured arrays if their file changes.
At `38995b85`, a 1,000-row replacement completed in 21.00 s with a
14.67 MiB peak RSS increase. It read 2,304 array bytes and opened zero
pending windows. The 128-row case took 1.65 s and 5.08 MiB. On pre-redesign
main the same case took 24.00 s and 674.83 MiB. The native writer shares a
complete set of variables. Imported layouts that share only some variables
still require independent reads.

The interpolation chooser reads coordinates on demand. Rows that reference the
same saved payload and equivalent displayed coordinates share one eligibility
check per pass. With 10,000 differently named, unfiltered rows referencing one
payload, opening the popup took about 0.18 s and read one coordinate pair.
The original chooser exceeded 70 s for 10,000 shared rows. With 1,000 distinct
files, constructing the dialog took 24 ms and opening the popup took 6.42 s.
The popup read each coordinate pair, skipped the signal arrays and retained
zero datasets after the pass. The selected row is checked again before use.

Replacing both inputs during cursor activity exposed a second conversion to
public array layout during graph capture. The Manager now reuses the array
from the source-change signal and applies the same ownership and metadata
rules. Across 24 replacements it removed 24 conversions under each Qt binding.
Both versions still made the 24 copies needed to protect those input revisions.

Historical file replay now checks the version during notebook execution.
Against the unguarded export at `d86aa722`, six paired runs gave a median
elapsed difference of −0.02 ms for eager interpolation and +0.13 ms for
coordinate-only interpolation. Reading one 8 KiB tile cost 0.47 ms more.
Reading one cell cost 0.56 ms more and requested its 8 KiB tile from the
backend. The old code requested eight logical bytes. The largest increase
in traced peak allocation across the four workloads was 28 KiB. After closing
the result, the paired difference was at most 0.3 KiB. The full test suite
was active during these measurements. Two additional pairs used the actual
copied code from pre-redesign main at `9b62b1e3`. Both versions produced the
same result bytes. The main-branch eager export needed the notebook grid bound
as `target`. The median tile read took 6.36 ms on main and 7.31 ms on the
integration. Traced peak memory fell by about 1 MiB for both interpolation
workloads and rose by about 16 KiB for the selected tile.

Copied file selections now transfer the open Dataset, DataTree or sequence to
the returned DataArray. Calling `close()` on 16 results from 16 files released
all 16 file descriptors while the notebook still held the arrays. The earlier
export at `6c3545e7` retained all 16 until the arrays were dropped. Both
unchunked and chunked reads passed this check.

At `873afce6`, selecting one float64 cell in newly copied code requested eight
logical bytes. The file used 8 KiB HDF5 chunks. Two paired comparisons with
pre-redesign main measured 6.21 versus 7.14 ms for a complete tile and
6.19 versus 7.16 ms for a cell. Coordinate-only interpolation read no target
signal values and took 7.11 versus 6.58 ms. The verified reader distinguishes
variables and DataTree nodes even if both nodes use the same variable name.
Both the notebook exporter and its emitted code ran on xarray 2024.10.0 and
Dask 2024.4.1 at `1c1989cd`. A joint computation returned the correct value
from each group.

Four further process pairs compared the original Manager at `9b62b1e3`
with the integrated code at `38995b85`. Eager interpolation took 7.82 and
6.82 ms, respectively. The paired median difference for a tile was −0.08 ms
(range −0.32 to +0.97). For a cell it was +0.54 ms (−0.17 to +0.97).
Both returned eight logical bytes for a cell. Traced peak allocation for
the integration was 2.0 KiB higher for the cell and about 1 MiB lower
for both interpolations.

The live and notebook readers at `160a75c2` install the version check before
Dask constructs native xarray storage chunks or eligible automatic chunks.
A 16.25 GiB logical float32 file was larger than the host's 16 GiB of RAM.
Both the live viewer and executed notebook read 264,196 bytes for its
257 × 257 plane. With storage chunks, the previous live reader had requested
67,634,176 bytes for the same plane. Metadata, previews and publishing the
interpolation read zero signal values. Before the redesign, publishing that
result requested an eager load of all 16.25 GiB, which the harness stopped.

The built-in chunked HDF5 filter uses automatic chunking. With its default
128 MiB Dask setting, both the old and new renderers requested 877,205,520
signal bytes to open the viewer. A subsequent plane took 16 reads and returned
264,196 bytes. The new reader preserved the same normalized chunks across
two Dask size settings, retained no file handles after closing, and kept
different DataTree groups distinct on the minimum supported dependencies.
At `2364f80a`, xarray selects the automatic chunk sizes and opens mixed-type
files once. For a 128-variable file containing a string variable, three
paired runs measured 1.4–3.1% more CPU and 53,656 more bytes of peak traced
Python allocation than an unchecked native xarray open. Copying one selected
variable from a 128-variable file took 155.03 ms on the integration and
155.44 ms on the earlier checked reader at `873afce6`.
Non-native readers and arbitrary already-built Dask arrays keep their original
task graphs and verify the file after each block. A narrow slice of those
arrays can still read the full intersecting chunks.

The callback ownership benchmark compared mutable and numeric indexes at
`d86aa722` and `e5ae4297`.
With 32 mutable Python index labels, a correct derivation took 309 µs and
peaked at 31,914 traced bytes. The earlier code took 137 µs and 13,192 bytes
but changed the source and a sibling. Copying the 32 label objects alone
peaked at 14,026 bytes in the same Python runtime. Rebuilding the axis with
the public xarray constructor used more time in all four paired processes.
For three plain numeric workloads, peak, published and post-close allocation
counts matched the earlier code. The measured CPU time ranges overlapped.
Pre-redesign main has no corresponding graph command. Against the Stage 2
graph at `d7c4329b`, the integrated numeric derivations took about 9–13 µs
more CPU and 0.9–1.0 KiB more peak allocation. The two implementations each
retained 64 traced bytes after closing the complete graph. Stage 2 also let
the mutable callback change the caller's original index.

### Eager source ownership

A managed ImageTool captures mutable eager values and coordinates at admission or
source replacement. Reading a plane, inspecting metadata and binding the same
revision again share those buffers. In the Manager console, item assignment
(`tools[0][0, 0] = value`) and full source replacement record a new revision.
An accepted filter publishes its displayed data. A transient preview keeps the
previous accepted data available for operations and replay. Graph results
use the same protected values in the window and in both revision stores.

On macOS arm64, allocation tracing at `bbcb48b2` counted one 64 MiB signal
and one 16 MiB auxiliary coordinate at admission, with no further buffers of
either size on first or repeat interpolation, metadata inspection or plane
selection. The producer immediately overwrote its own arrays. The displayed
plane, historical data, Refresh and executed Copy Full Code kept the recorded
values and coordinates. The viewer, graph and revision store held the same
169,345,096 bytes in nine live arrays as the pre-redesign workload.

With the initial bytes-backed capture, four alternating pairs against
`9b62b1e3` showed admission times of 12.50 ms
versus 1.01 ms. First interpolation took 107.72 ms versus 114.90 ms.
Admission plus first interpolation changed by a paired median of +4.76 ms
(range −9.42 to +8.47 ms). Group peak RSS changed by +0.25 MiB and RSS after
close by +0.64 MiB. At the read-only stage, the baseline allocator could reuse
a freed 16 MiB producer allocation. Physical footprint differed by +17.25 MiB
when that allocation was free and +0.94 MiB when it was retained on both
versions. Live array sizes matched in both controls.

For numeric buffers of 1 MiB or more, the final implementation captures into
one exact-sized NumPy allocation. Smaller buffers use an owned bytes object.
A read-only view of a foreign array can share storage with a writable array
restored from pickle. The Manager captures foreign buffers once and shares
only storage that it already owns. In the small-array benchmark (32 bytes to
64 KiB), capturing three variables took an additional 0.52 to 1.97 µs.

Four alternating process runs lowered settled RSS after plane and metadata
reads by a paired median of 16.23 MiB relative to the initial capture.
Against pre-redesign main, admission took 9.27 ms versus 0.97 ms, and first
interpolation took 98.85 ms versus 105.68 ms. The paired median difference
for both steps together was +0.86 ms (range −4.42 to +7.28 ms). The paired
median difference was +1.43 MiB for settled RSS (−3.77 to +6.28 MiB) and
+1.51 MiB for peak RSS (−3.31 to +7.45 MiB). Both versions held the same
scientific data and coordinate bytes. All 11 tracked owners were released.

A growing-grid test submitted 12 source and target replacements while moving
the cursor. With a normalization filter, each burst also accepted the filter
on the new source. With Auto off, one manual Refresh reproduced the last
frame. With Auto on, all 36 published frames per filter condition matched an
independent calculation across three runs. The controls and axis labels read
layout metadata directly. In a profile of 12 unfiltered bursts this reduced
public array wrapper construction from 2,423 calls to 58. Relative to
`9b62b1e3`, the median manual cursor gap changed from 18.54 to 18.43 ms
without a filter and from 18.26 to 18.82 ms with a filter. Automatic
calculation still runs on the GUI thread. The worst observed cursor gaps with
Auto enabled were 136 ms unfiltered and 140 ms filtered.

### Extension measurements

On macOS arm64 with Python 3.14.3 and PyQt6, the benchmark queued one registered
routine that took the mean of a 256 × 256 float64 array. It checked each result.
Three fresh-process pairs ran one cold job and 25 warm jobs each. Run
`PYTHONPATH=<checkout>/src python bench_extension_worker.py <label>` for baseline
`9b62b1e3` and the candidate based on `0771e1d3` (extension source digest
`4c2336a8f473`). The table gives the median across the three process runs.
Memory is sampled RSS, summed across the caller and its children every 20 ms.
Shared resident pages can count once per process.

| Worker measurement | Baseline | Candidate |
| --- | ---: | ---: |
| First job | 4.07 ms | 944 ms |
| Warm median | 1.67 ms | 2.43 ms |
| Warm 90th percentile | 2.01 ms | 3.28 ms |
| Peak RSS | 304 MiB | 518 MiB |
| RSS increase after last owner closes | 0.43 MiB | 0.45 MiB |

Warm medians ranged from 1.48 to 1.70 ms on the baseline and 2.22 to 2.64 ms
on the candidate. One slice read one source chunk. A shared reduction read all four source chunks
once each on both paths. The private interpreter preserves xarray settings
through script imports and deferred callbacks. The worker culls its most recent
graph before sending the selected tasks. After worker replacement, the first
request sends the saved graph to the new interpreter. Changing the settings
starts a new interpreter because imported helpers can cache them. A read-only memory map
reduced the warm transfer time for a 32 MiB operand from 12.3 ms to 0.71 ms,
but required a 32 MiB file and 282 ms on the first transfer. It does not resolve
the interpreter cost.

The integrated worker starts one idle timer across 26 consecutive jobs.
Five alternating runs measured warm median times of 1.60 ms on main and
2.31 ms with this worker. The first job took 3.72 ms and 928 ms, respectively.
macOS also measured the physical footprint of the actual Manager worker group.
The active worker added about 153 MiB. The baseline added about 0.3 MiB.
Both released that memory after the last owner closed.

These measurements are the accepted comparison for registered routines. Start
the worker on demand, reuse it while settings match, and release it after five
idle seconds or when its last owner closes. Compare cold time, warm time,
active physical footprint and memory after close separately on the same host.
The ordinary time and memory criteria still apply to built-in transforms.

A separately spawned, single-threaded scientific interpreter on macOS could
fork a clean child before importing a user routine. This reduced the median
time to change settings from 906 ms to 242 ms. The first result took 870 ms,
and the template retained about 140 MiB after its child exited. NumPy could
not start in an isolated CPython subinterpreter on this installation.

## Finding and retiring the old paths

The operation registry covers *what* can run. To find *who else decides*,
trace the code in both directions during the framework milestone. Use that
inventory to check the command and query interfaces before migrating callers.

1. Start at user and API entry points. Follow actions, Qt signals, notebook and
   server ingress, ToolWindow and worker callbacks, workspace restore, and
   clipboard and code export through to the displayed or returned result.
   Trace read paths too, including enabled states, badges, and historical editors.
2. Work backward from where managed data is installed or replaced, dependencies
   are chosen, specs are read or written, and code is replayed or emitted.
   Search the repository beyond the provenance packages. Follow delegates and
   plugin callbacks to their callers. This direction also catches an action that
   changes an array without mentioning provenance.
3. Reconcile the two lists. For each distinct route, record the entry point,
   the decision and its current owner, its destination in the new design, and
   the public-behavior test. Group aliases only after verifying that they reach
   the same decision. Keep this short migration map in the plan or change under
   review. It is a work list and has no role in runtime dispatch.

The rebased foundation contains these two examples of independent decisions.

| Route | Current decision | Evidence needed to retire it |
| --- | --- | --- |
| Reload from an ImageTool or from the Manager | The viewer also checks availability and can choose a direct loader or its local provenance. | For a managed row, exercise both actions with a viable but conflicting local loader. Check that each action uses the graph-selected origin once and explains unavailability consistently. Exercise standalone Reload separately. [Viewer reload paths](../../src/erlab/interactive/imagetool/viewer.py) |
| Paste Provenance Steps | The edit controller branches on tree parent and displayed source spec to choose how to apply the pasted step. | Paste the same metadata edit into stale child and top-level results. Both must use the old displayed values, copy those values, and refresh from the new binding. [Paste controller](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py) |

The Manager tree's Rename editor updates the viewer arrays together. For
a graph-managed entry, it records the rename on the raw revision and keeps
any accepted filter on the renamed source. Copies of an earlier display use
its original name. Refresh follows the current inputs of the renamed entry.
[Window wrapper](../../src/erlab/interactive/imagetool/manager/_wrapper.py)

The following additional routes connect user entry points to the writers and
readers on the rebased foundation. The last column gives the observable test for
moving each decision. When a path has both managed and standalone callers, keep
the standalone case in the test.

| Entry point and present owner | Destination | Public behavior to test |
| --- | --- | --- |
| [Single transform](../../src/erlab/interactive/imagetool/dialogs.py), `DataTransformDialog.accept`, calls `process_data` and composes separate nested and detached specs. The [concat dialog](../../src/erlab/interactive/imagetool/manager/_dialogs.py) selects multiple rows and also builds a spec at publication. | Submit the operation and ordered operands before evaluating. Place its result through an entry command. | Apply the same transform in three placements. Concatenate A, B, A and execute the copied Python. |
| [Plot selection and associated coordinates](../../src/erlab/interactive/imagetool/plot_items.py), `open_in_new_window` passes current plot data and a separately built source spec. `open_associated_coord` applies a spec to the parent. | Submit the cursor selection, crop, binning, and view operations with the selected revision. | Open a transposed, binned profile and its coordinate. Move the cursor and execute each historical result’s copied code. |
| [Batch transform and filter](../../src/erlab/interactive/imagetool/manager/_actions.py), `apply_batch_transform_dialog` and `apply_batch_filter_dialog`, preflight each row and stage results. | Resolve each target's operands and validate the group before committing. | An invalid last target leaves the earlier targets and their history intact. Count evaluations on success. |
| [File Open in a viewer](../../src/erlab/interactive/imagetool/_mainwindow.py), `_open_file`, loads and selects an array before replacing the source. [Manager ingress](../../src/erlab/interactive/imagetool/manager/_io.py), `receive_data`, combines loader selections and preparation operations. | Register a file source and its selected output, or capture an incoming array as a source revision. | Open a multi-variable file through both actions. Replay the chosen variable after another variable changes order. |
| [Server and watched replacements](../../src/erlab/interactive/imagetool/manager/_actions.py), `_data_replace` and `_data_watched_update`, choose which metadata assignments to keep. The [viewer](../../src/erlab/interactive/imagetool/viewer.py) applies a display filter to replacement data. | Capture the incoming revision, applicable metadata edits, and filter separately. | Replace a watched array with a growing scan while slicing. Verify the displayed plane, filter output, old source, and accepted update count. |
| [Acquisition context](../../src/erlab/interactive/imagetool/manager/_acquisition_context.py), `apply_to_file_data`, applies accepted metadata assignments at file ingress. | Save the effective assignments with the selected file revision. | Load a file with an existing scalar coordinate. Check the keep and replace choices, their order, and the replayed result. |
| [Console](../../src/erlab/interactive/imagetool/manager/_console.py) handles both recorded calls and direct `slicer_area.replace_source_data` on assignment. | Bind a console calculation to its input revisions. Publish an array assignment as a source and an item assignment as an edit. | Overwrite a caller buffer, then inspect, show, assign, and copy a previously calculated result. |
| [Metadata table](../../src/erlab/interactive/imagetool/manager/_metadata_editor.py), `_plan_target_edit`, chooses a direct patch or validates a historical edit. [Historical editor](../../src/erlab/interactive/imagetool/manager/_provenance_edit/_controller.py), `_apply_validated_edit`, installs the result according to scope. | Edit the selected application on its branch. Commit the new data and history together. | Edit a stale child and a top-level result. Check the original coordinates, the next refresh, an unchanged sibling, and a rejected edit. |
| [ToolWindow output](../../src/erlab/interactive/utils.py), `_open_output_imagetool`, accepts calculated data and a spec, then resolves a named or detached result. [Figure Composer](../../src/erlab/interactive/imagetool/manager/_figurecomposer/_controller.py) refreshes a referenced source separately. | A tool authors a durable recipe. A figure consumes a reference for display. | Reuse a named output, close its editor, then refresh it. Reopen a figure that references an ftool parameter directly. |
| [Extension completion](../../src/erlab/interactive/imagetool/manager/_extensions/_execution.py), `_insert_if_current`, constructs the operation after the worker returns. | Capture inputs, version, settings, and parameters at submission. Verify the result is still current before publication. | Change settings across two jobs on one worker. Compute a deferred output later. Supersede a running job and check that it publishes nothing. |
| [Manager lineage](../../src/erlab/interactive/imagetool/manager/_lineage.py) plans live or recorded input resolution. The [dependency index](../../src/erlab/interactive/imagetool/manager/_dependency.py) reads specs and tool inputs to derive stale status and schedule updates. | Graph queries read applications for displayed data and recipes for future updates. | Stop Auto at a stale prerequisite, resume it, and count shared ancestors evaluated in a diamond. Check the badge and enabled actions at each step. |
| [Details and Copy Full Code](../../src/erlab/interactive/imagetool/manager/_details_panel.py), `_copy_full_derivation_code`, can walk tree parents to find a watched name. | Resolve the displayed application's historical operands. Assign notebook names at export. | Change the source with Auto off. Execute copied code on independent inputs for both a child and a top-level result. |
| [Duplicate](../../src/erlab/interactive/imagetool/manager/_actions.py), `_duplicate_subtree`, copies a managed subtree. [Workspace save](../../src/erlab/interactive/imagetool/manager/_workspace/_saving.py) writes per-row specs and [restore](../../src/erlab/interactive/imagetool/manager/_workspace/_loading.py) rebuilds source and displayed state for loaded and pending rows. | Duplicate entries with explicit bindings. Restore shared revisions before attaching windows. Import older specs once. | Duplicate a stale branch and refresh only the copy. Save and reopen with a pending row, then inspect both histories without loading unrelated arrays. |

The reverse trace starts at the wrapper's [data and history writers](../../src/erlab/interactive/imagetool/manager/_wrapper.py),
especially `_replace_imagetool_data`, `replace_with_detached_data`, and
`set_displayed_provenance`. Follow the [legacy revision store](../../src/erlab/interactive/imagetool/manager/_revisions.py)
when a wrapper binds a checkpoint, stores a metadata edit, or releases unreachable
revisions. Compare retained history and checkpoint lifetime across close and reopen.
Also trace `replace_source_data` and `set_data`
directly on the viewer. These reach console assignment and viewer File Open,
which can bypass a wrapper writer. Repeat both searches when switching each
route. Existing [Manager tests](../../tests/interactive/imagetool/manager)
cover the legacy behavior and supply fixtures for these comparisons.

For each migrated route, drive its real entry point with the legacy decision
disabled or contradicted *before* the action. Assert the expected data, recorded
inputs, and next bindings. Delete the old decision or name the remaining
standalone, import, or export consumer. Extend the existing dependency tests
with a narrow check for retired legacy entry points so a new caller cannot
quietly reintroduce them. Before switching the default, repeat the reverse
search and account for every remaining legacy decision and managed writer.
[Existing module-boundary tests](../../tests/interactive/imagetool/test_module_split.py)

## Manager integration

Dialogs, console calls, ToolWindows, batch actions, and paste submit the same
operation and operand choices. The Manager resolves entries to revisions once.
The graph supplies the evaluated result to each placement. Child and Top-Level
create identical lineage with different display parents. Replace retains the
entry and its earlier revision. Graph queries drive the inspector, editors, and
availability of actions. A migrated writer may export a projection for a legacy
reader. An existing row crosses through explicit import once. A saved spec or
tree parent cannot independently choose the input of a migrated command.

Use the original three-entry example as the integration test. Set A₀ = [10, 20],
B₀ = [1, 2], and C₀ = 2 × B₀. Turn Auto off for C.

| Action | B displays | C displays | Inputs used by C | Input for next update |
| --- | --- | --- | --- | --- |
| Create C | [1, 2] | [2, 4] | B₀ | B₀ |
| Replace B with B + A | [11, 22] | [2, 4] | B₀ | B₁ |
| Refresh C | [11, 22] | [22, 44] | B₁ | B₁ |

Drive actual Manager actions. While C is stale, its editor and executed Copy Full
Code use B₀. The separate **Inputs for next update** control shows B₁ and Auto.
Overwriting the caller's B₀ buffer leaves C₀ reproducible. Refresh evaluates
the current bindings. Reload rebuilds their origins and respects pins. Shared
producers run once per request. Auto waits at a stale prerequisite with Auto off.
A failed update leaves C's displayed revision available. Include a conflicting
legacy spec before registration, and verify the selected inputs in every placement.
Interpolation's existing two-input tests are one integration fixture. Apply the
same assertions to the other producer paths. [Foundation acceptance tests](../../tests/test_provenance_graph.py)

## Remaining work

| Milestone | Observable completion |
| --- | --- |
| Port the existing writers and readers | Convert operations by common call form and route producers through the shared submission path. Retire their independent source selection, precomputation, and emitters. Preserve file and watched ingress, display filters and transpose, rejected updates, batch rollback, metadata edits, and clipboard behavior. Grouped historical edits restore the complete group from any member and affect only the selected branch. |
| Console and ToolWindows | A console window handle is live, a calculated result retains its inputs, and `.data` is an independent editable snapshot. Item assignment records an edit. Assigning a plain array starts a checkpoint. Assigning a recorded result retains provenance. Preserve direct `xr` and `era` calls, repeated operands, and `tools.apply`. Use the console matrix in the prototype plan, lines 233–289. A ToolWindow edits durable output recipes. In ktool, a changed conversion offset can make an output stale and restoring it can clear the cause. Display overlays leave it current. Exercise editor close and out-of-order fit completion. Figure Composer can reference ftool directly without adding a data edge. |
| Workspace coverage for future ports | Native Manager operations now save and restore recorded applications and future input bindings. Extend the workspace round trip to grouped edits as those actions move to the graph, and repeat the persistence and lifetime comparisons above. |
| Legacy migration | After the native format round-trips, import representative old workspaces. Recover evidenced file origins, operations, bindings, placement, and checkpoints. Preserve available descriptions where only a value survives. Verify trust and legacy fixtures before switching the default reader and writer. |

Use one Qt binding locally and exercise binding-sensitive paths on both bindings
in CI. The rebased foundation passed 767 selected tests. The
[integration results](#verification-of-the-integration) give the current checks.
